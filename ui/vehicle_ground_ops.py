# pyright: reportInvalidTypeForm=none
"""
Vehicle Airframe Geometry & Ground Level Alignment Operators.
Provides operators for auto-generating Class 2 scrape points and aligning
landing gear contact points to tire contact patches with static CG height calculation.
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    import bpy
    from bpy.types import Object, Operator
    from mathutils import Vector
else:
    try:
        import bpy
        from bpy.types import Object, Operator
        from mathutils import Vector
    except ImportError:
        bpy = None
        Object = object
        Operator = object
        Vector = None

try:
    from ..core.exceptions import OmniMeshError
    from ..core.msfs.cst_parser import MSFSCSTParser
    from ..core.msfs.transforms import METERS_TO_FEET
    from ..core.units import get_scene_unit_scale, vec_bu_to_meters, vec_meters_to_bu
    from ..core.vehicle_geometry import (
        collect_airframe_vertices,
        compute_static_cg_height_ft,
        detect_airframe_extrema,
        extract_world_vertices_numpy,
        find_wheel_contact_z,
        format_class_2_scrape_tokens,
    )
    from .rna_helpers import register_classes, unregister_classes
    from .utils import resolve_blend_data, safe_report
    from .vehicle_helpers import (
        acquire_updated_depsgraph,
        apply_object_parent,
        find_scene_datum,
        get_lod_tool_props,
        resolve_cfg_filepath,
    )
    from .vehicle_spatial_ops import (
        COLLECTION_NAME,
        find_spatial_collection,
        get_or_create_spatial_collection,
    )
except (ImportError, ValueError):
    from core.exceptions import OmniMeshError
    from core.msfs.cst_parser import MSFSCSTParser
    from core.msfs.transforms import METERS_TO_FEET
    from core.units import get_scene_unit_scale, vec_bu_to_meters, vec_meters_to_bu
    from core.vehicle_geometry import (
        collect_airframe_vertices,
        compute_static_cg_height_ft,
        detect_airframe_extrema,
        extract_world_vertices_numpy,
        find_wheel_contact_z,
        format_class_2_scrape_tokens,
    )
    from ui.rna_helpers import register_classes, unregister_classes
    from ui.utils import resolve_blend_data, safe_report
    from ui.vehicle_helpers import (
        acquire_updated_depsgraph,
        apply_object_parent,
        find_scene_datum,
        get_lod_tool_props,
        resolve_cfg_filepath,
    )
    from ui.vehicle_spatial_ops import (
        COLLECTION_NAME,
        find_spatial_collection,
        get_or_create_spatial_collection,
    )

logger = logging.getLogger(__name__)


def _safe_unit_scale(scene: Any) -> float:
    scale = get_scene_unit_scale(scene)
    return scale if scale > 0.0 else 1.0


def _world_bu_to_datum_local(world_pos_bu: tuple[float, float, float], datum_empty: Any) -> tuple[float, float, float]:
    """Converts a world-space BU point into datum_empty's local frame (supports rotation/scale)."""
    if datum_empty is None:
        return world_pos_bu
    mw = datum_empty.matrix_world
    if mw is None:
        return world_pos_bu
    if Vector is not None:
        try:
            local = mw.inverted() @ Vector(world_pos_bu)
            return (float(local.x), float(local.y), float(local.z))
        except (ValueError, TypeError, AttributeError):
            pass
    dpos = mw.translation
    return (world_pos_bu[0] - dpos.x, world_pos_bu[1] - dpos.y, world_pos_bu[2] - dpos.z)


def _next_contact_point_index(col: Any) -> int:
    indices: list[int] = []
    for obj in col.objects:
        key = str(obj.get("msfs_key", ""))
        if not key.startswith("point."):
            continue
        suffix = key.split(".", 1)[1]
        if suffix.isdigit():
            indices.append(int(suffix))
    return max(indices) + 1 if indices else 0


def _upsert_scrape_empty(
    bdata: Any,
    col: Any,
    datum_empty: Any,
    name_tag: str,
    world_pos_m: tuple[float, float, float],
    *,
    unit_scale: float,
    margin_ft: float,
    next_idx: int,
) -> int:
    target_empty = next((obj for obj in col.objects if obj.get("msfs_name_tag") == name_tag), None)
    world_pos_bu = vec_meters_to_bu(world_pos_m, unit_scale)
    local_pos_bu = _world_bu_to_datum_local(world_pos_bu, datum_empty)

    if target_empty is None:
        point_key = f"point.{next_idx}"
        next_idx += 1
        target_empty = bdata.objects.new(f"MSFS_CONT_{name_tag}", None)
        col.objects.link(target_empty)
        if datum_empty is not None:
            apply_object_parent(target_empty, datum_empty)
    else:
        point_key = str(target_empty.get("msfs_key"))

    target_empty.location = local_pos_bu
    target_empty.empty_display_type = "PLAIN_AXES"
    target_empty.empty_display_size = 0.2 / unit_scale

    lm_x, lm_y, lm_z = vec_bu_to_meters(local_pos_bu, unit_scale)
    coords_ft = (lm_y * METERS_TO_FEET, lm_x * METERS_TO_FEET, lm_z * METERS_TO_FEET)
    target_empty["msfs_id"] = f"CONTACT_POINTS:{point_key}"
    target_empty["msfs_section"] = "CONTACT_POINTS"
    target_empty["msfs_key"] = point_key
    target_empty["msfs_type"] = "CONTACT_POINT"
    target_empty["msfs_class"] = 2
    target_empty["msfs_name_tag"] = name_tag
    target_empty["msfs_raw_tokens"] = format_class_2_scrape_tokens(name_tag, coords_ft, margin_ft=margin_ft)
    target_empty["msfs_name_tag_fmt"] = f"Name:{name_tag}#Properties:"
    return next_idx


class OMNIMESH_OT_generate_vehicle_scrape_points(Operator):
    """Automatically analyzes airframe mesh geometry to detect extreme boundary points for Class 2 scrape points."""

    bl_idname = "omnimesh.generate_vehicle_scrape_points"
    bl_label = "Auto-Generate Scrape Points"
    bl_description = "Vectorized geometry analysis to compute Wingtips, Nose, Tail, Keel, and Fin scrape points"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: Any) -> bool:
        return bool(bpy and context and getattr(context, "scene", None) is not None)

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        bdata = resolve_blend_data(context)
        if bdata is None:
            safe_report(self, {"ERROR"}, "BlendData is not available for generating scrape points.")
            return {"CANCELLED"}
        props = get_lod_tool_props(context)
        margin_ft = float(getattr(props, "msfs_scrape_margin_m", 0.0) if props else 0.0) * METERS_TO_FEET

        mesh_objs: list[Object] = [
            obj for obj in (getattr(context, "selected_objects", None) or ()) if obj.type == "MESH"
        ]
        if not mesh_objs:
            mesh_objs = [obj for obj in context.scene.objects if obj.type == "MESH"]
        if not mesh_objs:
            safe_report(self, {"WARNING"}, "No mesh objects found in scene to analyze.")
            return {"CANCELLED"}

        unit_scale = _safe_unit_scale(context.scene)
        depsgraph = acquire_updated_depsgraph(context)
        verts_bu = collect_airframe_vertices(mesh_objs, depsgraph=depsgraph, filter_non_structural=True)
        if verts_bu.shape[0] < 4:
            safe_report(self, {"ERROR"}, "Insufficient airframe vertices found after filtering.")
            return {"CANCELLED"}
        try:
            extrema = detect_airframe_extrema(verts_bu * unit_scale)
        except (OmniMeshError, ValueError, RuntimeError) as exc:
            safe_report(self, {"ERROR"}, f"Extrema detection failed: {exc}")
            return {"CANCELLED"}

        col = get_or_create_spatial_collection(context)
        if not col:
            safe_report(self, {"ERROR"}, "Could not access spatial markers collection.")
            return {"CANCELLED"}
        datum_empty = find_scene_datum(context, bdata, preferred_col=col)
        next_idx = _next_contact_point_index(col)
        for name_tag, world_pos_m in extrema.items():
            next_idx = _upsert_scrape_empty(
                bdata,
                col,
                datum_empty,
                name_tag,
                world_pos_m,
                unit_scale=unit_scale,
                margin_ft=margin_ft,
                next_idx=next_idx,
            )
        if props is not None:
            props.msfs_spatial_status = f"Generated {len(extrema)} scrape points"
        safe_report(self, {"INFO"}, f"Generated {len(extrema)} scrape points across {len(mesh_objs)} airframe objects.")
        return {"FINISHED"}


def _snap_wheel_empty_to_nearest_tire(
    empty: Any, all_meshes: list[Any], depsgraph: Any, unit_scale: float
) -> float | None:
    empty_world = empty.matrix_world.translation
    best_mesh: Optional[Object] = None
    min_dist_sq = float("inf")
    for mesh_obj in all_meshes:
        dist_sq = (mesh_obj.matrix_world.translation - empty_world).length_squared
        if dist_sq < min_dist_sq:
            min_dist_sq = dist_sq
            best_mesh = mesh_obj
    if best_mesh is None:
        return None
    verts = extract_world_vertices_numpy(best_mesh, depsgraph=depsgraph)
    lowest_z_bu = find_wheel_contact_z(verts, (empty_world.x, empty_world.y), radius_m=0.6 / unit_scale)
    if lowest_z_bu is None:
        return None
    if empty.parent is not None:
        new_world = (empty_world.x, empty_world.y, lowest_z_bu)
        empty.location = _world_bu_to_datum_local(new_world, empty.parent)
    else:
        empty.location.z = lowest_z_bu
    return lowest_z_bu


def _persist_static_cg_height(
    op: Any,
    cfg_path: str,
    cg_height_ft: float,
    props: Any,
) -> None:
    if not cfg_path or not os.path.isfile(cfg_path):
        safe_report(op, {"INFO"}, f"Aligned wheels to ground. Calculated static_cg_height = {cg_height_ft:.2f} ft.")
        return
    try:
        config = MSFSCSTParser.parse_file(cfg_path)
        val_str = f"{cg_height_ft:.2f}"
        backup_path = MSFSCSTParser.update_scalar_param(
            config=config, section="CONTACT_POINTS", key="static_cg_height", value_str=val_str
        )
        backup_name = os.path.basename(str(backup_path))
        if props is not None:
            props.msfs_spatial_status = f"Updated static_cg_height = {val_str} ft (Backup: {backup_name})"
        safe_report(op, {"INFO"}, f"Updated static_cg_height = {val_str} ft in {os.path.basename(cfg_path)}")
    except (OmniMeshError, OSError, ValueError, RuntimeError) as exc:
        logger.error("Failed updating static_cg_height in %s: %s", cfg_path, exc)
        safe_report(op, {"WARNING"}, f"Ground aligned, but failed writing static_cg_height: {exc}")


class OMNIMESH_OT_align_gear_ground_level(Operator):
    """Snaps landing gear contact points to tire contact patch and calculates static_cg_height."""

    bl_idname = "omnimesh.align_gear_ground_level"
    bl_label = "Align Gear to Ground Level"
    bl_description = "Snaps gear wheel contact points to lowest tire vertices and updates static_cg_height in CFG"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: Any) -> bool:
        return bool(bpy and context and getattr(context, "scene", None) is not None)

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        bdata = resolve_blend_data(context)
        props = get_lod_tool_props(context)
        cfg_path = resolve_cfg_filepath("", props.msfs_spatial_cfg_path if props else "", context)
        gear_state = str(getattr(props, "msfs_gear_state", "STATIC_COMPRESSED") if props else "STATIC_COMPRESSED")
        compression_m = float(getattr(props, "msfs_gear_compression_m", 0.12) if props else 0.12)

        col = find_spatial_collection(context) or (
            bdata.collections.get(COLLECTION_NAME) if bdata is not None else None
        )
        if not col:
            safe_report(self, {"ERROR"}, "Spatial collection not found.")
            return {"CANCELLED"}
        wheel_empties = [
            obj for obj in col.objects if obj.get("msfs_type") == "CONTACT_POINT" and obj.get("msfs_class") == 1
        ]
        if not wheel_empties:
            safe_report(self, {"WARNING"}, "No Class 1 (Wheel) contact points found.")
            return {"CANCELLED"}

        unit_scale = _safe_unit_scale(context.scene)
        depsgraph = acquire_updated_depsgraph(context)
        all_meshes = [obj for obj in context.scene.objects if obj.type == "MESH"]
        lowest_z_bu = [
            z
            for empty in wheel_empties
            if (z := _snap_wheel_empty_to_nearest_tire(empty, all_meshes, depsgraph, unit_scale)) is not None
        ]
        cg_empty = next((obj for obj in col.objects if obj.get("msfs_type") == "CG"), None)
        if lowest_z_bu and cg_empty is not None:
            cg_height_ft = compute_static_cg_height_ft(
                [z * unit_scale for z in lowest_z_bu],
                float(cg_empty.matrix_world.translation.z) * unit_scale,
                gear_state,
                compression_m,
                METERS_TO_FEET,
            )
            if props is not None:
                props.msfs_calculated_cg_height_ft = cg_height_ft
            _persist_static_cg_height(self, cfg_path, cg_height_ft, props)
        else:
            safe_report(self, {"INFO"}, f"Aligned {len(wheel_empties)} gear contact points to tire contact patch.")
        return {"FINISHED"}


classes = (
    OMNIMESH_OT_generate_vehicle_scrape_points,
    OMNIMESH_OT_align_gear_ground_level,
)


def register() -> None:
    register_classes(bpy, classes, logger_inst=logger)


def unregister() -> None:
    unregister_classes(bpy, classes, logger_inst=logger)
