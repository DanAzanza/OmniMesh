# pyright: reportInvalidTypeForm=none
"""Side-by-Side LOD tier inspection and alignment restoration operator."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import bpy
    from bpy.types import Operator
    from mathutils import Vector
else:
    try:
        import bpy
        from bpy.types import Operator
        from mathutils import Vector
    except ImportError:
        bpy = None
        Operator = object
        Vector = None

try:
    from ..core.simulator import _ensure_collection_visible
    from .utils import (
        get_asset_existing_lods,
        get_available_asset_names,
        is_object_valid,
        resolve_blend_data,
        resolve_effective_asset_name,
        resolve_lod_context,
        safe_report,
        tag_view3d_redraw,
    )
except (ImportError, ValueError):
    from core.simulator import _ensure_collection_visible
    from ui.utils import (
        get_asset_existing_lods,
        get_available_asset_names,
        is_object_valid,
        resolve_blend_data,
        resolve_effective_asset_name,
        resolve_lod_context,
        safe_report,
        tag_view3d_redraw,
    )

# Tracks asset names last spread by Side-by-Side so restore targets them even if active_asset changes.
_ACTIVE_SBS_ASSETS: list[str] = []


def _has_truthy_prop(obj: Any, *keys: str) -> bool:
    """Returns True if obj exposes an explicit truthy bool/int custom property for any key."""
    try:
        getter = obj.get
    except AttributeError:
        return False
    return bool(
        callable(getter) and any(isinstance((v := getter(key, False)), (bool, int)) and bool(v) for key in keys)
    )


def _append_obj_world_xy(obj: Any, xs: list[float], ys: list[float]) -> None:
    """Appends world-space X/Y bounding box corners of obj into xs/ys."""
    if Vector is None:
        return
    try:
        bbox, mw = obj.bound_box, obj.matrix_world
    except AttributeError:
        return
    if not bbox or mw is None:
        return
    for corner in bbox:
        try:
            w = mw @ Vector(corner)
        except (TypeError, ValueError, AttributeError):
            return
        if isinstance(w.x, (int, float)) and isinstance(w.y, (int, float)):
            xs.append(float(w.x))
            ys.append(float(w.y))


def _compute_tier_world_footprint(meshes: list[Any]) -> tuple[float, float]:
    """Computes composite world-space XY AABB extent across meshes, with mock fallback."""
    xs: list[float] = []
    ys: list[float] = []
    for obj in (o for o in meshes if is_object_valid(o)):
        _append_obj_world_xy(obj, xs, ys)
    if xs and ys:
        return max(xs) - min(xs), max(ys) - min(ys)

    dim_x = max((float(o.dimensions.x) for o in meshes if o.dimensions is not None), default=2.0)
    dim_y = max((float(o.dimensions.y) for o in meshes if o.dimensions is not None), default=2.0)
    return dim_x, dim_y


def _collect_shared_parents(existing: dict[int, Any]) -> set[Any]:
    """Returns parent objects referenced across two or more distinct LOD tiers."""
    parent_tiers: dict[Any, set[int]] = {}
    for tier_idx, info in existing.items():
        for obj in info.get("meshes", []):
            parent = obj.parent
            if parent is not None:
                parent_tiers.setdefault(parent, set()).add(tier_idx)
    return {parent for parent, tiers in parent_tiers.items() if len(tiers) >= 2}


def _resolve_sbs_transform_target(
    obj: Any,
    *,
    require_stored_orig: bool = False,
    shared_parents: set[Any] | None = None,
    tier_mesh_set: set[Any] | None = None,
) -> Any | None:
    """Returns the Pivot Empty or obj to translate in Side-by-Side, or None if moved by an ancestor mesh."""
    if tier_mesh_set:
        cur = obj.parent
        steps = 0
        while cur is not None and cur is not obj and steps < 32:
            if cur in tier_mesh_set:
                return None
            nxt = cur.parent
            if nxt is cur:
                break
            cur = nxt
            steps += 1

    parent = obj.parent
    if parent is None or parent.type != "EMPTY":
        return obj
    is_pivot_parent = "pivot" in parent.name.lower() or _has_truthy_prop(parent, "is_pivot", "_is_pivot")
    if (
        is_pivot_parent
        and (shared_parents is None or parent not in shared_parents)
        and (not require_stored_orig or "_om_sbs_orig_x" in parent)
    ):
        return parent
    return obj


def _try_invert_parent_3x3(target: Any) -> Any | None:
    """Attempts to compute the effective 3x3 parent transform matrix for target."""
    try:
        return (target.matrix_world @ target.matrix_basis.inverted()).to_3x3()
    except (ValueError, TypeError, AttributeError):
        parent = target.parent
        if parent is not None and target.parent_type == "OBJECT":
            try:
                return (parent.matrix_world @ target.matrix_parent_inverse).to_3x3()
            except (ValueError, TypeError, AttributeError):
                return None
    return None


def _world_delta_to_local_delta(target: Any, offset_x: float, offset_y: float) -> tuple[float, float, float]:
    """Converts a world-space XY offset into target.location's parent-local coordinate delta."""
    if target.parent is None or Vector is None:
        return offset_x, offset_y, 0.0
    eff_parent_3x3 = _try_invert_parent_3x3(target)
    if eff_parent_3x3 is None:
        return offset_x, offset_y, 0.0
    try:
        local_delta = eff_parent_3x3.inverted() @ Vector((offset_x, offset_y, 0.0))
    except (ValueError, TypeError, AttributeError):
        return offset_x, offset_y, 0.0
    lx, ly, lz = local_delta.x, local_delta.y, local_delta.z
    if isinstance(lx, (int, float)) and isinstance(ly, (int, float)) and isinstance(lz, (int, float)):
        return float(lx), float(ly), float(lz)
    return offset_x, offset_y, 0.0


def _restore_sbs_target_location(target: Any) -> None:
    """Restores and removes saved Side-by-Side origin coordinates from target."""
    for axis, prop_key in (("x", "_om_sbs_orig_x"), ("y", "_om_sbs_orig_y"), ("z", "_om_sbs_orig_z")):
        if prop_key not in target:
            continue
        try:
            setattr(target.location, axis, float(target[prop_key]))
            del target[prop_key]
        except (KeyError, ValueError, TypeError) as exc:
            logger.debug("Could not restore object %s location: %s", axis.upper(), exc)


def _apply_sbs_target_offset(target: Any, offset_x: float, offset_y: float) -> None:
    """Snapshots original location on target and applies a world-space XY offset."""
    loc = target.location
    if "_om_sbs_orig_x" not in target:
        target["_om_sbs_orig_x"] = float(loc.x)
    if "_om_sbs_orig_y" not in target:
        target["_om_sbs_orig_y"] = float(loc.y)
    if "_om_sbs_orig_z" not in target and isinstance(loc.z, (int, float)):
        target["_om_sbs_orig_z"] = float(loc.z)

    dx, dy, dz = _world_delta_to_local_delta(target, offset_x, offset_y)
    loc.x = float(target["_om_sbs_orig_x"]) + dx
    loc.y = float(target["_om_sbs_orig_y"]) + dy
    if "_om_sbs_orig_z" in target:
        loc.z = float(target["_om_sbs_orig_z"]) + dz


def _restore_asset_sbs(bdata: Any, context: Any, view_layer: Any, asset_name: str, restored_targets: set[Any]) -> int:
    """Restores original transforms and LOD0-only visibility for one asset."""
    existing = get_asset_existing_lods(context, asset_name)
    shared_parents = _collect_shared_parents(existing)
    cols_to_hide: list[Any] = []
    restored = 0
    for tier_idx, info in existing.items():
        coll = bdata.collections.get(info.get("collection_name", ""))
        is_lod0 = tier_idx == 0
        _ensure_collection_visible(coll, view_layer)
        if not is_lod0 and coll:
            cols_to_hide.append(coll)
        meshes = info.get("meshes", [])
        tier_mesh_set = set(meshes)
        for obj in (o for o in meshes if is_object_valid(o)):
            target = _resolve_sbs_transform_target(
                obj, require_stored_orig=True, shared_parents=shared_parents, tier_mesh_set=tier_mesh_set
            )
            if target is not None and target not in restored_targets:
                restored_targets.add(target)
                _restore_sbs_target_location(target)
            obj.hide_set(not is_lod0, view_layer=view_layer)
            restored += 1
    if view_layer is not None:
        view_layer.update()
    for coll in cols_to_hide:
        coll.hide_viewport = True
    return restored


def _restore_side_by_side(bdata: Any, context: Any, view_layer: Any, target_assets: list[str]) -> int:
    """Restores original object locations and LOD0-only visibility for target assets."""
    restored_targets: set[Any] = set()
    return sum(_restore_asset_sbs(bdata, context, view_layer, name, restored_targets) for name in target_assets)


def _arrange_asset_sbs(
    bdata: Any,
    view_layer: Any,
    asset_idx: int,
    existing: dict[int, Any],
    moved_targets: set[Any],
) -> int:
    """Reveals all LOD tiers of one asset and arranges them side-by-side along world X."""
    if len(existing) < 2:
        return 0
    for info in existing.values():
        coll = bdata.collections.get(info.get("collection_name", ""))
        _ensure_collection_visible(coll, view_layer)
        for obj in (o for o in info.get("meshes", []) if is_object_valid(o)):
            obj.hide_set(False, view_layer=view_layer)
    if view_layer is not None:
        view_layer.update()

    dim_x, dim_y = _compute_tier_world_footprint(existing[0].get("meshes", []) if 0 in existing else [])
    dim_x, dim_y = (2.0 if dim_x <= 0.05 else dim_x), (2.0 if dim_y <= 0.05 else dim_y)
    spacing_x, spacing_y = max(dim_x * 1.25, dim_x + 0.5, 1.5), max(dim_y * 1.25, dim_y + 0.5, 1.5)
    offset_y, shared_parents, arranged = float(asset_idx) * spacing_y, _collect_shared_parents(existing), 0
    for tier_order, tier_idx in enumerate(sorted(existing.keys())):
        offset_x = float(tier_order) * spacing_x
        meshes = existing[tier_idx].get("meshes", [])
        tier_mesh_set = set(meshes)
        for obj in (o for o in meshes if is_object_valid(o)):
            target = _resolve_sbs_transform_target(obj, shared_parents=shared_parents, tier_mesh_set=tier_mesh_set)
            if target is not None and target not in moved_targets:
                moved_targets.add(target)
                _apply_sbs_target_offset(target, offset_x, offset_y)
            arranged += 1
    return arranged


def _arrange_side_by_side(bdata: Any, view_layer: Any, asset_lods: dict[str, dict[int, Any]]) -> int:
    """Reveals all LOD tiers and arranges them side-by-side along world X per asset."""
    moved_targets: set[Any] = set()
    arranged = sum(
        _arrange_asset_sbs(bdata, view_layer, idx, existing, moved_targets)
        for idx, existing in enumerate(asset_lods.values())
    )
    if view_layer is not None:
        view_layer.update()
    return arranged


def _resolve_target_assets(context: Any, props: Any) -> list[str]:
    active_asset = getattr(props, "active_asset", "")
    if active_asset == "ALL":
        return get_available_asset_names(context)
    if active_asset and active_asset not in ("AUTO", "NONE"):
        return [active_asset]
    eff = resolve_effective_asset_name(context, props)
    return [eff] if eff else get_available_asset_names(context)


class LOD_OT_toggle_side_by_side(Operator):
    """Place all generated LOD tiers side-by-side along the X-axis for visual inspection, or restore original positions."""

    bl_idname = "omnimesh.toggle_side_by_side"
    bl_label = "Toggle Side-by-Side LOD View"
    bl_description = (
        "Place all generated LOD tiers side-by-side along the X-axis for simultaneous inspection, or restore alignment"
    )
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        props, _, _ = resolve_lod_context(context)
        if not props:
            scene = getattr(context, "scene", None)
            props = getattr(scene, "lod_tool", None) if scene is not None else None
        if props is None:
            return {"CANCELLED"}

        bdata = resolve_blend_data(context)
        if bdata is None:
            safe_report(self, {"ERROR"}, "BlendData is not available for side-by-side inspection.")
            return {"CANCELLED"}

        view_layer = getattr(context, "view_layer", None)
        is_active = bool(getattr(props, "is_side_by_side_active", False))
        target_assets = _resolve_target_assets(context, props)

        if is_active:
            restore_names = list(_ACTIVE_SBS_ASSETS) or target_assets
            if not restore_names:
                safe_report(self, {"WARNING"}, "No assets found in scene for side-by-side restoration.")
                return {"CANCELLED"}
            restored = _restore_side_by_side(bdata, context, view_layer, restore_names)
            _ACTIVE_SBS_ASSETS.clear()
            props.is_side_by_side_active = False
            for idx, tier in enumerate(props.lods or ()):
                tier.is_soloed = idx == 0
            safe_report(self, {"INFO"}, f"Restored LOD alignment to original positions ({restored} objects).")
            tag_view3d_redraw(context)
            return {"FINISHED"}

        if not target_assets:
            safe_report(self, {"WARNING"}, "No assets found in scene for side-by-side inspection.")
            return {"CANCELLED"}

        asset_lods = {name: lods for name in target_assets if len(lods := get_asset_existing_lods(context, name)) >= 2}
        if not asset_lods:
            safe_report(self, {"WARNING"}, "At least 2 generated LOD tiers are required for side-by-side inspection.")
            return {"CANCELLED"}

        from .simulator_ops import LOD_OT_toggle_simulator

        LOD_OT_toggle_simulator.stop_if_running(context)

        arranged = _arrange_side_by_side(bdata, view_layer, asset_lods)
        _ACTIVE_SBS_ASSETS.clear()
        _ACTIVE_SBS_ASSETS.extend(asset_lods.keys())
        props.is_side_by_side_active = True
        for tier in props.lods or ():
            tier.is_soloed = False
        safe_report(self, {"INFO"}, f"Side-by-side inspection active: arranged {arranged} objects across tiers.")
        tag_view3d_redraw(context)
        return {"FINISHED"}


SIDE_BY_SIDE_OPERATOR_CLASSES = (LOD_OT_toggle_side_by_side,)

__all__ = [
    "SIDE_BY_SIDE_OPERATOR_CLASSES",
    "LOD_OT_toggle_side_by_side",
    "_resolve_sbs_transform_target",
    "_arrange_side_by_side",
    "_restore_side_by_side",
]
