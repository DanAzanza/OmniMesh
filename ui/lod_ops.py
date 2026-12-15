# pyright: reportInvalidTypeForm=none
"""
Core LOD Generation, Configuration, Tier Preview, and Selection Synchronization Operators.
Generation engine logic is modularized in core.lod_generator; preset operators in ui.lod_preset_ops.
"""

# Blender RNA classes with bpy.props fields must evaluate annotations eagerly.
import logging
import math
from typing import TYPE_CHECKING, Any, cast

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
    from ..core.exceptions import OmniMeshError
    from ..core.lod_generator import generate_all_lods
    from ..core.metrics import (
        compute_distance_from_screen_size,
        compute_vertical_fov,
    )
    from ..core.simulator import _ensure_collection_visible
    from .lod_preset_ops import (
        LOD_OT_add_preset_tier,
        LOD_OT_apply_preset_tiers,
        LOD_OT_capture_scene_tiers,
        LOD_OT_remove_preset_tier,
        LOD_OT_save_preset_tiers,
    )
    from .properties import project_preset_tiers
    from .utils import (
        get_asset_base_meshes,
        get_asset_existing_lods,
        get_associated_armature,
        get_available_asset_names,
        get_selected_mesh_objects,
        is_object_valid,
        resolve_effective_asset_name,
        resolve_lod_context,
        safe_report,
        tag_view3d_redraw,
    )
except (ImportError, ValueError):
    from core.exceptions import OmniMeshError
    from core.lod_generator import generate_all_lods
    from core.metrics import (
        compute_distance_from_screen_size,
        compute_vertical_fov,
    )
    from core.simulator import _ensure_collection_visible

    from .lod_preset_ops import (
        LOD_OT_add_preset_tier,
        LOD_OT_apply_preset_tiers,
        LOD_OT_capture_scene_tiers,
        LOD_OT_remove_preset_tier,
        LOD_OT_save_preset_tiers,
    )
    from .properties import project_preset_tiers
    from .utils import (
        get_asset_base_meshes,
        get_asset_existing_lods,
        get_associated_armature,
        get_available_asset_names,
        get_selected_mesh_objects,
        is_object_valid,
        resolve_effective_asset_name,
        resolve_lod_context,
        safe_report,
        tag_view3d_redraw,
    )


class LOD_OT_reset_to_preset(Operator):
    """Reset LOD tiers and parameters to the active preset defaults."""

    bl_idname = "omnimesh.reset_to_preset"
    bl_label = "Reset to Preset"
    bl_description = "Resets all tier budgets and transition metrics back to the active preset defaults"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"FINISHED"}
        props, _, _ = resolve_lod_context(context)
        if not props:
            props = context.scene.lod_tool

        project_preset_tiers(props, context, ignore_cache=True)
        props.lod_preset_is_dirty = False
        tag_view3d_redraw(context)
        safe_report(self, {"INFO"}, "Reset tiers to preset defaults.")
        return {"FINISHED"}


class LOD_OT_analyze_and_configure(Operator):
    """Analyze mesh bounding envelope and initialize logarithmic LOD tiers."""

    bl_idname = "omnimesh.analyze_and_configure"
    bl_label = "Auto-Configure LOD Tiers"
    bl_description = "Analyze LOD0 bounding volume and compute default LOD tier budgets and switch distances"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: Any) -> bool:
        props, _, _ = resolve_lod_context(context)
        if not props:
            props = getattr(getattr(context, "scene", None), "lod_tool", None)
        asset_name = resolve_effective_asset_name(context, props)
        meshes = get_asset_base_meshes(context, asset_name) if asset_name else []
        return bool(context and (meshes or get_selected_mesh_objects(context)))

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"FINISHED"}
        props, target_obj, is_deriv = resolve_lod_context(context)
        if not props:
            props = context.scene.lod_tool

        project_preset_tiers(props, context)
        tag_view3d_redraw(context)
        safe_report(
            self,
            {"INFO"},
            f"Configured {len(props.lods)} LOD tiers for '{props.export_base_name}' "
            f"(Radius: {props.bounding_radius:.2f}m, Base Tris: {props.base_triangles:,})",
        )
        return {"FINISHED"}


class LOD_OT_generate_all(Operator):
    """Generate all configured LOD tiers as Sibling Collections with QEM simplification and normal reprojection."""

    bl_idname = "omnimesh.generate_all"
    bl_label = "Generate All LODs"
    bl_description = "Generate all configured LOD tier collections with QEM simplification and normal reprojection"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: Any) -> bool:
        props, _, _ = resolve_lod_context(context)
        if not props:
            props = getattr(getattr(context, "scene", None), "lod_tool", None)
        asset_name = resolve_effective_asset_name(context, props)
        meshes = get_asset_base_meshes(context, asset_name) if asset_name else []
        return bool(context and (meshes or get_selected_mesh_objects(context)) and props and len(props.lods) > 0)

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"FINISHED"}
        props, target_obj, is_deriv = resolve_lod_context(context)
        if not props:
            props = context.scene.lod_tool

        if props.is_side_by_side_active is True:
            try:
                cast("Any", bpy.ops).omnimesh.toggle_side_by_side()
            except (RuntimeError, AttributeError) as exc:
                logger.debug("Side-by-side reset skipped before generate_all: %s", exc)

        asset_name = resolve_effective_asset_name(context, props)
        mesh_objs = (get_asset_base_meshes(context, asset_name) if asset_name else []) or get_selected_mesh_objects(
            context
        )
        if not mesh_objs:
            safe_report(self, {"WARNING"}, f"No mesh objects found for asset '{asset_name}'.")
            return {"CANCELLED"}

        armature_obj = get_associated_armature(mesh_objs)
        fallback_name = context.active_object.name if context.active_object else mesh_objs[0].name
        base_name = (asset_name or props.export_base_name or fallback_name).split("_LOD")[0]

        bdata = getattr(context, "blend_data", None) or (bpy.data if bpy and hasattr(bpy, "data") else None)
        if bdata is None:
            return {"CANCELLED"}
        wm = getattr(context, "window_manager", None)
        has_wm_progress = bool(
            wm is not None
            and hasattr(wm, "progress_begin")
            and hasattr(wm, "progress_update")
            and hasattr(wm, "progress_end")
        )
        if has_wm_progress and wm is not None:
            wm.progress_begin(0, max(1, len(props.lods)))
        try:
            success, msg = generate_all_lods(
                context=context,
                props=props,
                mesh_objs=mesh_objs,
                armature_obj=armature_obj,
                base_name=base_name,
                blend_data=bdata,
                impostor_callback=lambda _ctx: cast("Any", bpy.ops).omnimesh.generate_impostor(use_lod_settings=True),
                progress_callback=(
                    (lambda step, _total: wm.progress_update(step)) if (has_wm_progress and wm is not None) else None
                ),
            )
        except OmniMeshError as exc:
            safe_report(self, {"ERROR"}, str(exc))
            return {"CANCELLED"}
        finally:
            if has_wm_progress and wm is not None:
                wm.progress_end()

        if not success:
            safe_report(self, {"ERROR"}, msg)
            return {"CANCELLED"}
        tag_view3d_redraw(context)
        safe_report(self, {"INFO"}, msg)
        return {"FINISHED"}


class LOD_OT_add_lod_tier(Operator):
    """Append a new LOD tier to the active configuration."""

    bl_idname = "omnimesh.add_lod_tier"
    bl_label = "Add LOD Tier"
    bl_description = "Appends a new LOD tier to the current configuration"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"FINISHED"}
        props, _, _ = resolve_lod_context(context)
        if not props:
            props = context.scene.lod_tool

        if len(props.lods) >= 8:
            safe_report(self, {"WARNING"}, "Maximum 8 LOD tiers supported.")
            return {"CANCELLED"}

        new_idx = len(props.lods)
        if new_idx > 0:
            if props.lod_ui_mode == "SIMPLE":
                r_tris = float(props.lod_simple_tris_ratio)
                r_screen = float(props.lod_simple_screen_ratio)
                s_pct = round(max(0.01, min(100.0, 100.0 * (r_screen**new_idx))), 2)
                tris_pct = round(max(0.01, min(100.0, 100.0 * (r_tris**new_idx))), 2)
            else:
                prev = props.lods[new_idx - 1]
                s_pct = max(1.0, round(prev.screen_size_pct * 0.5, 1))
                tris_pct = max(2.0, round(prev.target_tris_pct * 0.5, 1))
        else:
            s_pct = 100.0
            tris_pct = 100.0

        item = props.lods.add()
        item.name = f"LOD{new_idx}"
        item.lod_index = new_idx
        item.level_index = new_idx
        item.screen_size_pct = s_pct
        item.target_tris_pct = tris_pct
        item.is_soloed = False

        if props.base_triangles > 0:
            item.target_tris = max(12, int(props.base_triangles * (tris_pct / 100.0)))
            item.triangle_target = item.target_tris

        if props.bounding_radius > 0:
            render = context.scene.render
            cam = context.scene.camera
            cam_angle = cam.data.angle if cam and cam.type == "CAMERA" else math.radians(60.0)
            sensor_fit = cam.data.sensor_fit if cam and cam.type == "CAMERA" else "AUTO"
            aspect_ratio = render.resolution_x / max(1, render.resolution_y)
            fov_v = compute_vertical_fov(cam_angle, aspect_ratio, sensor_fit)
            dist = compute_distance_from_screen_size(props.bounding_radius, s_pct / 100.0, fov_v)
            item.distance_m = dist

        props.active_lod_index = new_idx
        tag_view3d_redraw(context)
        safe_report(self, {"INFO"}, f"Added {item.name}.")
        return {"FINISHED"}


class LOD_OT_remove_lod_tier(Operator):
    """Remove the active or specified LOD tier from configuration."""

    bl_idname = "omnimesh.remove_lod_tier"
    bl_label = "Remove LOD Tier"
    bl_description = "Removes the selected LOD tier from configuration"
    bl_options = {"REGISTER", "UNDO"}

    tier_index: bpy.props.IntProperty(name="Tier Index", default=-1) if bpy else -1

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"FINISHED"}
        props, _, _ = resolve_lod_context(context)
        if not props:
            props = context.scene.lod_tool

        if len(props.lods) <= 1:
            safe_report(self, {"WARNING"}, "Cannot remove base tier (LOD0).")
            return {"CANCELLED"}

        if 0 <= self.tier_index < len(props.lods):
            target_idx = self.tier_index
        elif props.active_lod_index > 0:
            target_idx = props.active_lod_index
        else:
            target_idx = len(props.lods) - 1

        if target_idx == 0:
            safe_report(self, {"WARNING"}, "Cannot remove base tier (LOD0).")
            return {"CANCELLED"}

        removed_name = props.lods[target_idx].name
        props.lods.remove(target_idx)

        for idx, itm in enumerate(props.lods):
            itm.lod_index = idx
            itm.level_index = idx
            if itm.name.startswith("LOD"):
                itm.name = f"LOD{idx}"

        props.active_lod_index = min(target_idx, len(props.lods) - 1)
        tag_view3d_redraw(context)
        safe_report(self, {"INFO"}, f"Removed {removed_name}.")
        return {"FINISHED"}


class LOD_OT_sync_selection_settings(Operator):
    """Copy LOD tool settings from active master mesh to all selected objects."""

    bl_idname = "omnimesh.sync_selection_settings"
    bl_label = "Copy Settings to Selection"
    bl_description = "Copy LOD settings from the active master object to all other selected mesh objects"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: Any) -> set[Any]:
        if not bpy:
            return {"FINISHED"}
        props, target_obj, _ = resolve_lod_context(context)
        if not props or not target_obj:
            return {"FINISHED"}

        copied = 0
        for obj in context.selected_objects:
            if obj != target_obj and getattr(obj, "type", "") == "MESH" and hasattr(obj, "lod_tool"):
                other_props = obj.lod_tool
                other_props.asset_category = props.asset_category
                other_props.progression_mode = props.progression_mode
                other_props.lod_count = props.lod_count
                other_props.tau_sse = props.tau_sse
                other_props.preserve_silhouette = props.preserve_silhouette
                other_props.pin_uv_seams = props.pin_uv_seams
                other_props.pin_material_borders = props.pin_material_borders
                other_props.enable_slender_culling = props.enable_slender_culling
                other_props.enable_occlusion_culling = props.enable_occlusion_culling
                other_props.occlusion_lod_start = props.occlusion_lod_start
                other_props.occlusion_ray_density = props.occlusion_ray_density
                other_props.occlusion_evaluate_alpha = props.occlusion_evaluate_alpha
                other_props.enable_impostor_lod = props.enable_impostor_lod
                other_props.impostor_mode = props.impostor_mode
                other_props.impostor_render_underside = props.impostor_render_underside
                other_props.impostor_grid_size = props.impostor_grid_size
                other_props.impostor_resolution = props.impostor_resolution
                other_props.impostor_replace_last_lod = props.impostor_replace_last_lod
                other_props.enable_spatial_chunking = props.enable_spatial_chunking
                other_props.chunk_cell_size = props.chunk_cell_size
                other_props.chunk_split_z = props.chunk_split_z
                other_props.chunk_cell_size_z = props.chunk_cell_size_z
                other_props.chunk_partitioning_mode = props.chunk_partitioning_mode
                other_props.adaptive_cluster_target_polys = props.adaptive_cluster_target_polys
                other_props.enable_hlod = props.enable_hlod
                other_props.hlod_start_tier = props.hlod_start_tier
                other_props.lod_preset = props.lod_preset
                other_props.lod_preset_budget_mode = props.lod_preset_budget_mode

                # Sync active preset tiers collection
                if hasattr(other_props, "lod_preset_active_tiers"):
                    other_props.lod_preset_active_tiers.clear()
                    for tier in props.lod_preset_active_tiers:
                        t = other_props.lod_preset_active_tiers.add()
                        t.name = tier.name
                        t.screen_size_pct = tier.screen_size_pct
                        t.target_tris_pct = tier.target_tris_pct
                        t.target_tris = tier.target_tris

                other_props.is_configured = True
                copied += 1

        safe_report(self, {"INFO"}, f"Synchronized settings across {copied} object(s).")
        return {"FINISHED"}


class LOD_OT_select_master_asset(Operator):
    """Select and focus root master asset in 3D Viewport."""

    bl_idname = "omnimesh.select_master_asset"
    bl_label = "Select Master Asset"
    bl_description = "Select and focus the active master asset or LOD0 objects in the 3D Viewport"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: Any) -> set[Any]:
        if not bpy:
            return {"FINISHED"}
        active_obj = context.active_object
        if not active_obj or not hasattr(active_obj, "lod_tool"):
            return {"CANCELLED"}

        master_val = active_obj.lod_tool.lod_root_object
        master_obj = None
        if isinstance(master_val, str):
            master_obj = bpy.data.objects.get(master_val)
        elif hasattr(master_val, "name") and master_val.name in bpy.data.objects:
            master_obj = master_val

        if master_obj:
            bpy.ops.object.select_all(action="DESELECT")
            master_obj.select_set(True)
            context.view_layer.objects.active = master_obj
            safe_report(self, {"INFO"}, f"Selected master asset: {master_obj.name}")
            return {"FINISHED"}

        return {"CANCELLED"}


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


def _world_delta_to_local_delta(target: Any, offset_x: float, offset_y: float) -> tuple[float, float, float]:
    """Converts a world-space XY offset into target.location's parent-local coordinate delta."""
    if target.parent is None or Vector is None:
        return offset_x, offset_y, 0.0
    world_delta = Vector((offset_x, offset_y, 0.0))
    eff_parent_3x3 = None
    try:
        eff_parent_3x3 = (target.matrix_world @ target.matrix_basis.inverted()).to_3x3()
    except (ValueError, TypeError, AttributeError):
        parent = target.parent
        if parent is not None and target.parent_type == "OBJECT":
            try:
                eff_parent_3x3 = (parent.matrix_world @ target.matrix_parent_inverse).to_3x3()
            except (ValueError, TypeError, AttributeError):
                eff_parent_3x3 = None
    if eff_parent_3x3 is None:
        return offset_x, offset_y, 0.0
    try:
        local_delta = eff_parent_3x3.inverted() @ world_delta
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


def _restore_asset_sbs(context: Any, view_layer: Any, asset_name: str, restored_targets: set[Any]) -> int:
    """Restores original transforms and LOD0-only visibility for one asset."""
    if not bpy:
        return 0
    existing = get_asset_existing_lods(context, asset_name)
    shared_parents = _collect_shared_parents(existing)
    cols_to_hide: list[Any] = []
    restored = 0
    for tier_idx, info in existing.items():
        coll = bpy.data.collections.get(info.get("collection_name", ""))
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


def _restore_side_by_side(context: Any, view_layer: Any, target_assets: list[str]) -> int:
    """Restores original object locations and LOD0-only visibility for target assets."""
    restored_targets: set[Any] = set()
    return sum(_restore_asset_sbs(context, view_layer, name, restored_targets) for name in target_assets)


def _arrange_asset_sbs(context: Any, view_layer: Any, asset_idx: int, asset_name: str, moved_targets: set[Any]) -> int:
    """Reveals all LOD tiers of one asset and arranges them side-by-side along world X."""
    if not bpy:
        return 0
    existing = get_asset_existing_lods(context, asset_name)
    if len(existing) < 2:
        return 0
    for info in existing.values():
        coll = bpy.data.collections.get(info.get("collection_name", ""))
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


def _arrange_side_by_side(context: Any, view_layer: Any, target_assets: list[str]) -> int:
    """Reveals all LOD tiers and arranges them side-by-side along world X per asset."""
    moved_targets: set[Any] = set()
    arranged = sum(
        _arrange_asset_sbs(context, view_layer, idx, name, moved_targets) for idx, name in enumerate(target_assets)
    )
    if view_layer is not None:
        view_layer.update()
    return arranged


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
            return {"FINISHED"}
        props, _, _ = resolve_lod_context(context)
        if not props:
            props = context.scene.lod_tool

        view_layer = context.view_layer
        is_active = bool(getattr(props, "is_side_by_side_active", False))

        # Mutual exclusion: stop Live Simulator when activating Side-by-Side
        if not is_active:
            from .simulator_ops import LOD_OT_toggle_simulator

            LOD_OT_toggle_simulator.stop_if_running(context)

        active_asset = getattr(props, "active_asset", "")
        if active_asset == "ALL":
            target_assets = get_available_asset_names(context)
        elif active_asset and active_asset not in ("AUTO", "NONE"):
            target_assets = [active_asset]
        else:
            eff = resolve_effective_asset_name(context, props)
            target_assets = [eff] if eff else get_available_asset_names(context)

        if not target_assets:
            safe_report(self, {"WARNING"}, "No assets found in scene for side-by-side inspection.")
            return {"CANCELLED"}

        if is_active:
            restored = _restore_side_by_side(context, view_layer, target_assets)
            props.is_side_by_side_active = False
            safe_report(self, {"INFO"}, f"Restored LOD alignment to original positions ({restored} objects).")
        else:
            total_tiers_found = sum(
                len(get_asset_existing_lods(context, name))
                for name in target_assets
                if len(get_asset_existing_lods(context, name)) >= 2
            )
            if total_tiers_found < 2:
                safe_report(
                    self, {"WARNING"}, "At least 2 generated LOD tiers are required for side-by-side inspection."
                )
                return {"CANCELLED"}

            arranged = _arrange_side_by_side(context, view_layer, target_assets)
            props.is_side_by_side_active = True
            safe_report(self, {"INFO"}, f"Side-by-side inspection active: arranged {arranged} objects across tiers.")

        tag_view3d_redraw(context)
        return {"FINISHED"}


LOD_OPERATOR_CLASSES = (
    LOD_OT_reset_to_preset,
    LOD_OT_analyze_and_configure,
    LOD_OT_generate_all,
    LOD_OT_add_lod_tier,
    LOD_OT_remove_lod_tier,
    LOD_OT_sync_selection_settings,
    LOD_OT_select_master_asset,
    LOD_OT_toggle_side_by_side,
)

__all__ = [
    "LOD_OPERATOR_CLASSES",
    "LOD_OT_reset_to_preset",
    "LOD_OT_analyze_and_configure",
    "LOD_OT_generate_all",
    "LOD_OT_add_lod_tier",
    "LOD_OT_remove_lod_tier",
    "LOD_OT_sync_selection_settings",
    "LOD_OT_select_master_asset",
    "LOD_OT_toggle_side_by_side",
    "LOD_OT_add_preset_tier",
    "LOD_OT_remove_preset_tier",
    "LOD_OT_save_preset_tiers",
    "LOD_OT_apply_preset_tiers",
    "LOD_OT_capture_scene_tiers",
]
