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
    from .lod_preset_ops import (
        LOD_OT_add_preset_tier,
        LOD_OT_apply_preset_tiers,
        LOD_OT_capture_scene_tiers,
        LOD_OT_remove_preset_tier,
        LOD_OT_save_preset_tiers,
    )
    from .properties import project_preset_tiers
    from .rna_helpers import mock_prop
    from .side_by_side_ops import (
        LOD_OT_toggle_side_by_side,
        _resolve_sbs_transform_target,
    )
    from .utils import (
        get_asset_base_meshes,
        get_associated_armature,
        get_selected_mesh_objects,
        resolve_blend_data,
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

    from .lod_preset_ops import (
        LOD_OT_add_preset_tier,
        LOD_OT_apply_preset_tiers,
        LOD_OT_capture_scene_tiers,
        LOD_OT_remove_preset_tier,
        LOD_OT_save_preset_tiers,
    )
    from .properties import project_preset_tiers
    from .rna_helpers import mock_prop
    from .side_by_side_ops import (
        LOD_OT_toggle_side_by_side,
        _resolve_sbs_transform_target,
    )
    from .utils import (
        get_asset_base_meshes,
        get_associated_armature,
        get_selected_mesh_objects,
        resolve_blend_data,
        resolve_effective_asset_name,
        resolve_lod_context,
        safe_report,
        tag_view3d_redraw,
    )

_SYNCED_LOD_SETTINGS: tuple[str, ...] = (
    "asset_category",
    "progression_mode",
    "lod_count",
    "tau_sse",
    "preserve_silhouette",
    "pin_uv_seams",
    "pin_material_borders",
    "enable_slender_culling",
    "enable_occlusion_culling",
    "occlusion_lod_start",
    "occlusion_ray_density",
    "occlusion_evaluate_alpha",
    "enable_impostor_lod",
    "impostor_mode",
    "impostor_render_underside",
    "impostor_grid_size",
    "impostor_resolution",
    "impostor_replace_last_lod",
    "enable_spatial_chunking",
    "chunk_cell_size",
    "chunk_split_z",
    "chunk_cell_size_z",
    "chunk_partitioning_mode",
    "adaptive_cluster_target_polys",
    "enable_hlod",
    "hlod_start_tier",
    "lod_preset",
    "lod_preset_budget_mode",
)


def _resolve_props(context: Any) -> Any | None:
    props, _, _ = resolve_lod_context(context)
    if props is not None:
        return props
    scene = getattr(context, "scene", None)
    return getattr(scene, "lod_tool", None) if scene is not None else None


def _copy_lod_settings(src_props: Any, dst_props: Any) -> None:
    for key in _SYNCED_LOD_SETTINGS:
        setattr(dst_props, key, getattr(src_props, key))
    dst_tiers = getattr(dst_props, "lod_preset_active_tiers", None)
    if dst_tiers is not None:
        dst_tiers.clear()
        for tier in src_props.lod_preset_active_tiers:
            t = dst_tiers.add()
            t.name = tier.name
            t.screen_size_pct = tier.screen_size_pct
            t.target_tris_pct = tier.target_tris_pct
            t.target_tris = tier.target_tris
    dst_props.is_configured = True


class LOD_OT_reset_to_preset(Operator):
    """Reset LOD tiers and parameters to the active preset defaults."""

    bl_idname = "omnimesh.reset_to_preset"
    bl_label = "Reset to Preset"
    bl_description = "Resets all tier budgets and transition metrics back to the active preset defaults"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        props = _resolve_props(context)
        if props is None:
            return {"CANCELLED"}

        _clear_lod_solo_state(context, props)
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
        if not context:
            return False
        props = _resolve_props(context)
        asset_name = resolve_effective_asset_name(context, props)
        meshes = get_asset_base_meshes(context, asset_name) if asset_name else []
        return bool(meshes or get_selected_mesh_objects(context))

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        props = _resolve_props(context)
        if props is None:
            return {"CANCELLED"}

        project_preset_tiers(props, context)
        tag_view3d_redraw(context)
        safe_report(
            self,
            {"INFO"},
            f"Configured {len(props.lods)} LOD tiers for '{props.export_base_name}' "
            f"(Radius: {props.bounding_radius:.2f}m, Base Tris: {props.base_triangles:,})",
        )
        return {"FINISHED"}


def _run_generation_with_progress(
    context: Any,
    props: Any,
    mesh_objs: list[Any],
    armature_obj: Any,
    base_name: str,
    bdata: Any,
) -> tuple[bool, str]:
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
        return generate_all_lods(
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
        return False, str(exc)
    finally:
        if has_wm_progress and wm is not None:
            wm.progress_end()


class LOD_OT_generate_all(Operator):
    """Generate all configured LOD tiers as Sibling Collections with QEM simplification and normal reprojection."""

    bl_idname = "omnimesh.generate_all"
    bl_label = "Generate All LODs"
    bl_description = "Generate all configured LOD tier collections with QEM simplification and normal reprojection"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: Any) -> bool:
        if not context:
            return False
        props = _resolve_props(context)
        asset_name = resolve_effective_asset_name(context, props)
        meshes = get_asset_base_meshes(context, asset_name) if asset_name else []
        return bool((meshes or get_selected_mesh_objects(context)) and props and len(props.lods) > 0)

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        props = _resolve_props(context)
        if props is None:
            return {"CANCELLED"}

        if props.is_side_by_side_active is True:
            try:
                cast("Any", bpy.ops).omnimesh.toggle_side_by_side()
            except (RuntimeError, AttributeError) as exc:
                logger.debug("Side-by-side reset skipped before generate_all: %s", exc)

        _clear_lod_solo_state(context, props)

        asset_name = resolve_effective_asset_name(context, props)
        mesh_objs = (get_asset_base_meshes(context, asset_name) if asset_name else []) or get_selected_mesh_objects(
            context
        )
        if not mesh_objs:
            safe_report(self, {"WARNING"}, f"No mesh objects found for asset '{asset_name}'.")
            return {"CANCELLED"}

        bdata = resolve_blend_data(context)
        if bdata is None:
            safe_report(self, {"ERROR"}, "BlendData is not available for LOD generation.")
            return {"CANCELLED"}

        armature_obj = get_associated_armature(mesh_objs)
        active_obj = getattr(context, "active_object", None)
        fallback_name = active_obj.name if active_obj is not None else mesh_objs[0].name
        base_name = (asset_name or props.export_base_name or fallback_name).split("_LOD")[0]
        success, msg = _run_generation_with_progress(context, props, mesh_objs, armature_obj, base_name, bdata)
        if not success:
            safe_report(self, {"ERROR"}, msg)
            return {"CANCELLED"}
        _isolate_lod0_collection(context, props, base_name=base_name, bdata=bdata)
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
            return {"CANCELLED"}
        props = _resolve_props(context)
        if props is None:
            return {"CANCELLED"}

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
            item.distance_m = compute_distance_from_screen_size(props.bounding_radius, s_pct / 100.0, fov_v)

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

    tier_index: (bpy.props.IntProperty if bpy else mock_prop)(name="Tier Index", default=-1)

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        props = _resolve_props(context)
        if props is None:
            return {"CANCELLED"}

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

        _clear_lod_solo_state(context, props)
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

    @classmethod
    def poll(cls, context: Any) -> bool:
        if not context:
            return False
        _, target_obj, _ = resolve_lod_context(context)
        return target_obj is not None and len(getattr(context, "selected_objects", None) or ()) > 1

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        props, target_obj, _ = resolve_lod_context(context)
        if not props or not target_obj:
            safe_report(self, {"WARNING"}, "No active master object found to copy settings from.")
            return {"CANCELLED"}

        copied = 0
        for obj in getattr(context, "selected_objects", None) or ():
            if obj == target_obj or obj.type != "MESH":
                continue
            other_props = getattr(obj, "lod_tool", None)
            if other_props is None:
                continue
            _copy_lod_settings(props, other_props)
            copied += 1

        safe_report(self, {"INFO"}, f"Synchronized settings across {copied} object(s).")
        return {"FINISHED"}


class LOD_OT_select_master_asset(Operator):
    """Select and focus root master asset in 3D Viewport."""

    bl_idname = "omnimesh.select_master_asset"
    bl_label = "Select Master Asset"
    bl_description = "Select and focus the active master asset or LOD0 objects in the 3D Viewport"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: Any) -> bool:
        active_obj = getattr(context, "active_object", None) if context else None
        return active_obj is not None and getattr(active_obj, "lod_tool", None) is not None

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        active_obj = getattr(context, "active_object", None)
        active_props = getattr(active_obj, "lod_tool", None) if active_obj is not None else None
        if active_props is None:
            return {"CANCELLED"}

        bdata = resolve_blend_data(context)
        if bdata is None:
            safe_report(self, {"ERROR"}, "BlendData is not available to select master asset.")
            return {"CANCELLED"}

        master_val = active_props.lod_root_object
        master_obj = None
        if isinstance(master_val, str):
            master_obj = bdata.objects.get(master_val)
        elif master_val is not None and master_val.name in bdata.objects:
            master_obj = master_val

        if master_obj is None:
            safe_report(self, {"WARNING"}, "Master asset object could not be found in scene.")
            return {"CANCELLED"}

        vl = getattr(context, "view_layer", None)
        if vl is None:
            return {"CANCELLED"}
        bpy.ops.object.select_all(action="DESELECT")
        master_obj.select_set(True)
        vl.objects.active = master_obj
        safe_report(self, {"INFO"}, f"Selected master asset: {master_obj.name}")
        return {"FINISHED"}


def _find_sibling_lod_collections(bdata: Any, base_name: str) -> tuple[dict[int, Any], Any | None]:
    """Finds ``{base_name}_LOD{k}`` collections and optional ``{base_name}_Impostor`` collection."""
    tier_colls: dict[int, Any] = {}
    impostor_coll: Any | None = None
    lod_prefix = f"{base_name}_LOD"
    impostor_name = f"{base_name}_Impostor"
    for coll in bdata.collections:
        name = coll.name
        if name == impostor_name:
            impostor_coll = coll
        elif name.startswith(lod_prefix):
            suffix = name[len(lod_prefix) :]
            if suffix.isdigit():
                tier_colls[int(suffix)] = coll
    return tier_colls, impostor_coll


def _unhide_layer_collection_for(layer_coll: Any, target_coll: Any) -> bool:
    """Recursively un-excludes and un-hides the LayerCollection path leading to ``target_coll``."""
    if layer_coll is None:
        return False
    is_target = layer_coll.collection == target_coll
    child_matched = False
    for child in list(layer_coll.children or ()):
        if _unhide_layer_collection_for(child, target_coll):
            child_matched = True
    if not is_target and not child_matched:
        return False
    if layer_coll.exclude:
        layer_coll.exclude = False
    if layer_coll.hide_viewport:
        layer_coll.hide_viewport = False
    return True


def _set_collection_viewport_hidden(coll: Any, *, hidden: bool, view_layer: Any) -> None:
    coll.hide_viewport = hidden
    if not hidden and view_layer is not None:
        root_lc = view_layer.layer_collection
        if root_lc is not None:
            _unhide_layer_collection_for(root_lc, coll)


def _isolate_lod0_collection(context: Any, props: Any, *, base_name: str, bdata: Any) -> None:
    """Hides LOD1+ and impostor sibling collections after generation so LOD0 displays without Z-fighting."""
    tier_colls, impostor_coll = _find_sibling_lod_collections(bdata, base_name)
    all_colls: list[Any] = list(tier_colls.values())
    if impostor_coll is not None and impostor_coll not in all_colls:
        all_colls.append(impostor_coll)
    lod0_coll = tier_colls.get(0)
    if lod0_coll is None or len(all_colls) <= 1 or not props.lods:
        return
    view_layer = context.view_layer
    for coll in all_colls:
        _set_collection_viewport_hidden(coll, hidden=(coll != lod0_coll), view_layer=view_layer)
    for idx, tier in enumerate(props.lods):
        tier.is_soloed = idx == 0


def _clear_lod_solo_state(context: Any, props: Any, *, base_name: str | None = None) -> None:
    """Restores visibility for all sibling LOD collections and clears ``is_soloed`` flags."""
    if not any(tier.is_soloed is True for tier in props.lods):
        return
    bdata = resolve_blend_data(context)
    if bdata is not None:
        active_obj = context.active_object
        fallback_name = active_obj.name if active_obj is not None else ""
        resolved = base_name or resolve_effective_asset_name(context, props) or props.export_base_name or fallback_name
        eff_base = resolved.split("_LOD")[0]
        if eff_base:
            tier_colls, impostor_coll = _find_sibling_lod_collections(bdata, eff_base)
            all_colls: list[Any] = list(tier_colls.values())
            if impostor_coll is not None and impostor_coll not in all_colls:
                all_colls.append(impostor_coll)
            view_layer = context.view_layer
            for coll in all_colls:
                _set_collection_viewport_hidden(coll, hidden=False, view_layer=view_layer)
    for tier in props.lods:
        tier.is_soloed = False


class LOD_OT_solo_lod_tier(Operator):
    """Toggle viewport solo isolation for a single LOD tier collection."""

    bl_idname = "omnimesh.solo_lod_tier"
    bl_label = "Solo LOD Tier"
    bl_description = "Isolate this LOD tier in the 3D Viewport, or click again to show all sibling LOD tiers"
    bl_options = {"REGISTER", "UNDO"}

    tier_index: (bpy.props.IntProperty if bpy else mock_prop)(name="Tier Index", default=0)

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        props = _resolve_props(context)
        if props is None or not (0 <= self.tier_index < len(props.lods)):
            safe_report(self, {"WARNING"}, "Invalid LOD tier index for solo toggle.")
            return {"CANCELLED"}

        bdata = resolve_blend_data(context)
        if bdata is None:
            safe_report(self, {"ERROR"}, "BlendData is not available for LOD solo toggle.")
            return {"CANCELLED"}

        active_obj = context.active_object
        asset_name = resolve_effective_asset_name(context, props)
        fallback_name = active_obj.name if active_obj is not None else ""
        base_name = (asset_name or props.export_base_name or fallback_name).split("_LOD")[0]
        if not base_name:
            safe_report(self, {"WARNING"}, "No active asset resolved for LOD solo toggle.")
            return {"CANCELLED"}

        tier_colls, impostor_coll = _find_sibling_lod_collections(bdata, base_name)
        all_colls: list[Any] = list(tier_colls.values())
        if impostor_coll is not None and impostor_coll not in all_colls:
            all_colls.append(impostor_coll)
        if not all_colls:
            safe_report(self, {"WARNING"}, f"No LOD collections found for asset '{base_name}'.")
            return {"CANCELLED"}

        view_layer = context.view_layer
        target_tier = props.lods[self.tier_index]
        if target_tier.is_soloed is True:
            for coll in all_colls:
                _set_collection_viewport_hidden(coll, hidden=False, view_layer=view_layer)
            for tier in props.lods:
                tier.is_soloed = False
            tag_view3d_redraw(context)
            return {"FINISHED"}

        target_coll = tier_colls.get(self.tier_index)
        if target_coll is None and bool(target_tier.is_impostor):
            target_coll = impostor_coll
        if target_coll is None:
            safe_report(self, {"WARNING"}, f"Collection for '{target_tier.name or f'LOD{self.tier_index}'}' not found.")
            return {"CANCELLED"}

        for coll in all_colls:
            _set_collection_viewport_hidden(coll, hidden=(coll != target_coll), view_layer=view_layer)
        for idx, tier in enumerate(props.lods):
            tier.is_soloed = idx == self.tier_index
        tag_view3d_redraw(context)
        return {"FINISHED"}


LOD_OPERATOR_CLASSES = (
    LOD_OT_reset_to_preset,
    LOD_OT_analyze_and_configure,
    LOD_OT_generate_all,
    LOD_OT_add_lod_tier,
    LOD_OT_remove_lod_tier,
    LOD_OT_solo_lod_tier,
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
    "LOD_OT_solo_lod_tier",
    "LOD_OT_sync_selection_settings",
    "LOD_OT_select_master_asset",
    "LOD_OT_toggle_side_by_side",
    "_resolve_sbs_transform_target",
    "LOD_OT_add_preset_tier",
    "LOD_OT_remove_preset_tier",
    "LOD_OT_save_preset_tiers",
    "LOD_OT_apply_preset_tiers",
    "LOD_OT_capture_scene_tiers",
]
