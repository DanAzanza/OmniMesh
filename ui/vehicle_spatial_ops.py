# pyright: reportInvalidTypeForm=none
"""
MSFS Spatial Configuration Operators for Blender.
Provides viewport operators for importing, visualizing, and synchronizing
MSFS 2024 aircraft contact points, fuel tanks, exits, engines, stations, and datum points.
"""

from __future__ import annotations

import logging
import os
import re
from typing import TYPE_CHECKING, Any, Optional, cast

try:
    from ..core.exceptions import OmniMeshError
    from ..core.msfs.cst_parser import MSFSCSTParser
    from ..core.msfs.models import SpatialPoint
    from ..core.msfs.transforms import blender_to_msfs, msfs_to_blender
    from ..core.units import get_scene_unit_scale, vec_meters_to_bu
    from .rna_helpers import (
        find_config_role_collection,
        get_or_create_config_role_collection,
        mock_prop,
        register_classes,
        unregister_classes,
    )
    from .utils import resolve_blend_data, safe_report
    from .vehicle_helpers import (
        DATUM_POINT_ID,
        acquire_updated_depsgraph,
        apply_object_parent,
        find_scene_datum,
        get_lod_tool_props,
        read_evaluated_euler_xyz,
        resolve_cfg_filepath,
    )
except (ImportError, ValueError):
    from core.exceptions import OmniMeshError
    from core.msfs.cst_parser import MSFSCSTParser
    from core.msfs.models import SpatialPoint
    from core.msfs.transforms import blender_to_msfs, msfs_to_blender
    from core.units import get_scene_unit_scale, vec_meters_to_bu
    from ui.rna_helpers import (
        find_config_role_collection,
        get_or_create_config_role_collection,
        mock_prop,
        register_classes,
        unregister_classes,
    )
    from ui.utils import resolve_blend_data, safe_report
    from ui.vehicle_helpers import (
        DATUM_POINT_ID,
        acquire_updated_depsgraph,
        apply_object_parent,
        find_scene_datum,
        get_lod_tool_props,
        read_evaluated_euler_xyz,
        resolve_cfg_filepath,
    )

if TYPE_CHECKING:
    import bpy
    from bpy.props import StringProperty
    from bpy.types import Collection, Object, Operator
else:
    try:
        import bpy
        from bpy.props import StringProperty
        from bpy.types import Collection, Object, Operator
    except ImportError:
        bpy = None
        Collection = object
        Object = object
        Operator = object
        StringProperty = mock_prop

logger = logging.getLogger(__name__)

COLLECTION_NAME = "Spatial_Config"
_LIGHT_META_KEYS: tuple[str, ...] = ("msfs_light_type", "msfs_light_index", "msfs_em_mesh", "msfs_effect_file")
_MIRROR_LR_RE = re.compile(r"_(L|R)(?=$|[_\d.])")
_MIRROR_WORD_RE = re.compile(r"(?<![A-Z])(Left|Right|Port|Stbd)(?![a-z])|(?<![a-zA-Z0-9])(left|right)(?![a-zA-Z0-9])")
_MIRROR_WORD_MAP = {
    "Left": "Right",
    "Right": "Left",
    "left": "right",
    "right": "left",
    "Port": "Stbd",
    "Stbd": "Port",
}


def find_spatial_collection(context: Any, asset_name: str = "") -> Optional[Collection]:
    """Finds existing spatial collection scoped by asset name or role tag."""
    return find_config_role_collection(bpy, context, role="SPATIAL", suffix="Spatial", asset_name=asset_name)


def get_or_create_spatial_collection(context: Any, asset_name: str = "") -> Optional[Collection]:
    """Finds or creates the dedicated spatial collection in the active scene."""
    return get_or_create_config_role_collection(
        bpy, context, role="SPATIAL", suffix="Spatial", asset_name=asset_name, logger_inst=logger
    )


def _safe_unit_scale(scene: Any) -> float:
    scale = get_scene_unit_scale(scene)
    return scale if scale > 0.0 else 1.0


def _marker_style_and_name(point: SpatialPoint) -> tuple[str, float, str]:
    suffix = point.key.split(".")[-1]
    if point.point_type == "CONTACT_POINT":
        if point.point_class == 1:
            return "CIRCLE", 0.35, f"Point_{suffix}_{point.name_tag or 'Wheel'}"
        if point.point_class == 2:
            return "PLAIN_AXES", 0.2, f"Scrape_{point.name_tag or suffix}"
        return "PLAIN_AXES", 0.25, f"Point_{suffix}_{point.name_tag or point.point_type}"
    if point.point_type == "FUEL_TANK":
        return "CUBE", 0.4, f"Fuel_{point.name_tag or point.key}"
    if point.point_type == "CG":
        return "SPHERE", 0.25, "CG"
    return "PLAIN_AXES", 0.25, f"{point.name_tag or point.key}"


def _dedup_spatial_points(config: Any) -> list[SpatialPoint]:
    all_pts = getattr(config, "all_spatial_points", None)
    raw = list(all_pts) if isinstance(all_pts, (list, tuple)) else list(config.points)
    seen: set[str] = set()
    result: list[SpatialPoint] = []
    for pt in raw:
        if pt.point_type == "DATUM" or pt.point_id in seen:
            continue
        seen.add(pt.point_id)
        result.append(pt)
    return result


def _reflect_rotation_xyz(src_obj: Any, dst_obj: Any) -> None:
    if getattr(src_obj, "rotation_mode", "XYZ") == "XYZ":
        rot = src_obj.rotation_euler
        rx, ry, rz = rot.x, rot.y, rot.z
    else:
        rx, ry, rz = read_evaluated_euler_xyz(src_obj)
    dst_obj.rotation_mode = "XYZ"
    dst_obj.rotation_euler = (rx, -ry, -rz)


class OMNIMESH_OT_import_msfs_spatial(Operator):
    """Parses flight_model.cfg and creates/updates visual empties for MSFS spatial markers."""

    bl_idname = "omnimesh.import_msfs_spatial"
    bl_label = "Import MSFS Spatial Config"
    bl_description = "Parse flight_model.cfg and spawn/update visual empties for contact points, fuel tanks, and datum"
    bl_options = {"REGISTER", "UNDO"}

    filepath: StringProperty(
        name="File Path",
        description="Path to flight_model.cfg",
        subtype="FILE_PATH",
        default="",
        options={"PATH_SUPPORTS_BLEND_RELATIVE"},
    )
    filter_glob: StringProperty(default="*.cfg", options={"HIDDEN"})

    def invoke(self, context: Any, event: Any) -> set[Any]:
        wm = getattr(context, "window_manager", None) if context else None
        if not bpy or wm is None:
            return {"CANCELLED"}
        props = get_lod_tool_props(context)
        existing = resolve_cfg_filepath("", props.msfs_spatial_cfg_path if props else "", context)
        if existing and os.path.isfile(existing):
            self.filepath = existing
        wm.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        props = get_lod_tool_props(context)
        target_file = resolve_cfg_filepath(self.filepath, props.msfs_spatial_cfg_path if props else "", context)
        if not target_file or not os.path.isfile(target_file):
            safe_report(self, {"ERROR"}, "Please select a valid flight_model.cfg file.")
            return {"CANCELLED"}
        bdata = resolve_blend_data(context)
        if bdata is None:
            safe_report(self, {"ERROR"}, "BlendData is not available for spatial import.")
            return {"CANCELLED"}
        try:
            config = MSFSCSTParser.parse_file(target_file)
        except (OmniMeshError, OSError, ValueError, RuntimeError) as exc:
            logger.error("Failed to parse MSFS config file %s: %s", target_file, exc)
            safe_report(self, {"ERROR"}, f"Failed to parse config: {exc}")
            return {"CANCELLED"}
        col = get_or_create_spatial_collection(context)
        if not col:
            safe_report(self, {"ERROR"}, "Failed to access spatial collection.")
            return {"CANCELLED"}

        unit_scale = _safe_unit_scale(context.scene)
        datum_pt = next((p for p in config.points if p.point_type == "DATUM"), None)
        datum_coords_m = datum_pt.coords_blender_m if datum_pt is not None else (0.0, 0.0, 0.0)
        datum_empty = self._ensure_empty(
            col=col,
            point_id=DATUM_POINT_ID,
            name="Datum",
            local_pos_m=vec_meters_to_bu(datum_coords_m, unit_scale),
            display_type="PLAIN_AXES",
            display_size=0.5 / unit_scale,
            point=datum_pt,
            parent=None,
            bdata=bdata,
        )
        vl = getattr(context, "view_layer", None)
        if vl is not None and hasattr(vl, "update"):
            vl.update()

        count = 0
        for point in _dedup_spatial_points(config):
            display_type, display_size, empty_name = _marker_style_and_name(point)
            local_pos = msfs_to_blender(*point.coords_msfs_rel_ft, unit_scale=unit_scale)
            self._ensure_empty(
                col=col,
                point_id=point.point_id,
                name=empty_name,
                local_pos_m=local_pos,
                display_type=display_type,
                display_size=display_size / unit_scale,
                point=point,
                parent=datum_empty,
                bdata=bdata,
            )
            count += 1
        if props is not None:
            props.msfs_spatial_cfg_path = target_file
            props.msfs_spatial_status = f"Imported {count + (1 if datum_pt else 0)} markers"
        safe_report(
            self, {"INFO"}, f"Successfully imported {count} spatial markers from {os.path.basename(target_file)}"
        )
        return {"FINISHED"}

    def _ensure_empty(
        self,
        col: Collection,
        point_id: str,
        name: str,
        local_pos_m: tuple[float, float, float],
        display_type: str,
        display_size: float,
        point: Optional[SpatialPoint],
        parent: Optional[Object],
        bdata: Any = None,
    ) -> Object:
        """Idempotently finds an existing empty by msfs_id or spawns a new one."""
        eff_bdata = bdata if bdata is not None else bpy.data
        existing = next(
            (
                obj
                for obj in col.objects
                if obj.get("msfs_id") == point_id
                or (point_id == DATUM_POINT_ID and obj.name in ("Datum", "MSFS_Datum"))
            ),
            None,
        )
        if existing is not None:
            empty = existing
            empty.name = name
        else:
            empty = eff_bdata.objects.new(name, None)
            col.objects.link(empty)
        if parent is not None and empty != parent and empty.parent != parent:
            apply_object_parent(empty, parent)
        empty.location = local_pos_m
        empty.empty_display_type = cast(Any, display_type)
        empty.empty_display_size = display_size
        empty["msfs_id"] = point_id
        if point is not None:
            empty["msfs_section"] = point.section
            empty["msfs_key"] = point.key
            empty["msfs_type"] = point.point_type
            empty["msfs_name_tag"] = point.name_tag
            empty["msfs_class"] = point.point_class
        return empty


class OMNIMESH_OT_export_msfs_spatial(Operator):
    """Syncs modified Blender empty positions back into flight_model.cfg with automatic backup."""

    bl_idname = "omnimesh.export_msfs_spatial"
    bl_label = "Sync Empties to CFG"
    bl_description = "Sync modified Blender empties losslessly back into flight_model.cfg with automatic backup"
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context: Any) -> bool:
        if not bpy or not context:
            return False
        props = get_lod_tool_props(context)
        cfg_path = resolve_cfg_filepath("", props.msfs_spatial_cfg_path if props else "", context)
        return bool(cfg_path and os.path.isfile(cfg_path))

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        props = get_lod_tool_props(context)
        cfg_path = resolve_cfg_filepath("", props.msfs_spatial_cfg_path if props else "", context)
        if not cfg_path or not os.path.isfile(cfg_path):
            safe_report(self, {"ERROR"}, "No valid flight_model.cfg selected to synchronize.")
            return {"CANCELLED"}
        try:
            config = MSFSCSTParser.parse_file(cfg_path)
        except (OmniMeshError, OSError, ValueError, RuntimeError) as exc:
            safe_report(self, {"ERROR"}, f"Failed reading source config: {exc}")
            return {"CANCELLED"}

        col = find_spatial_collection(context)
        candidate_objs = list(col.objects) if col else [o for o in context.scene.objects if o.get("msfs_id")]
        if not candidate_objs:
            safe_report(self, {"WARNING"}, "No spatial empties found in scene to synchronize.")
            return {"CANCELLED"}

        depsgraph = acquire_updated_depsgraph(context)
        unit_scale = _safe_unit_scale(context.scene)
        bdata = resolve_blend_data(context)
        datum_empty = find_scene_datum(context, bdata, preferred_col=col)
        active_datum = config.reference_datum_ft
        updated_coords: dict[str, tuple[float, float, float]] = {}
        if datum_empty is not None:
            dw = (datum_empty.evaluated_get(depsgraph) if depsgraph else datum_empty).matrix_world.translation
            active_datum = blender_to_msfs(dw.x, dw.y, dw.z, unit_scale=unit_scale)
            updated_coords[DATUM_POINT_ID] = active_datum
        for obj in candidate_objs:
            point_id = obj.get("msfs_id")
            if not point_id or not isinstance(point_id, str) or point_id == DATUM_POINT_ID:
                continue
            wp = (obj.evaluated_get(depsgraph) if depsgraph else obj).matrix_world.translation
            updated_coords[point_id] = blender_to_msfs(wp.x, wp.y, wp.z, active_datum, unit_scale=unit_scale)
        if not updated_coords:
            safe_report(self, {"WARNING"}, "No spatial empties found to synchronize.")
            return {"CANCELLED"}
        try:
            backup_path = MSFSCSTParser.serialize_and_save(config, updated_coords, target_path=cfg_path)
        except (OmniMeshError, OSError, ValueError, RuntimeError) as exc:
            logger.error("Failed writing spatial config back to %s: %s", cfg_path, exc)
            safe_report(self, {"ERROR"}, f"Failed saving config: {exc}")
            return {"CANCELLED"}
        backup_name = os.path.basename(backup_path)
        if props is not None:
            props.msfs_spatial_status = f"Synced {len(updated_coords)} markers (Backup: {backup_name})"
        safe_report(
            self,
            {"INFO"},
            f"Synced {len(updated_coords)} markers to {os.path.basename(cfg_path)} (Backup: {backup_name})",
        )
        return {"FINISHED"}


class OMNIMESH_OT_snap_vehicle_point_to_vertex(Operator):
    """Snaps the active marker empty directly to the nearest vertex of selected mesh geometry."""

    bl_idname = "omnimesh.snap_vehicle_point_to_vertex"
    bl_label = "Snap Marker to Nearest Vertex"
    bl_description = "Snap the active spatial marker empty to the nearest vertex of the active mesh object"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: Any) -> bool:
        active = getattr(context, "active_object", None) if (bpy and context) else None
        return bool(active and active.get("msfs_id"))

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        empty = getattr(context, "active_object", None)
        if empty is None or not empty.get("msfs_id"):
            safe_report(self, {"ERROR"}, "Active object is not an MSFS spatial marker.")
            return {"CANCELLED"}
        target_mesh = next((obj for obj in context.selected_objects if obj != empty and obj.type == "MESH"), None)
        if target_mesh is None:
            safe_report(self, {"WARNING"}, "Select a target mesh object alongside the marker to snap to.")
            return {"CANCELLED"}

        depsgraph = acquire_updated_depsgraph(context)
        eval_mesh_obj = target_mesh.evaluated_get(depsgraph) if depsgraph else target_mesh
        mesh_data = eval_mesh_obj.to_mesh()
        if mesh_data is None:
            safe_report(self, {"WARNING"}, "Could not evaluate target mesh.")
            return {"CANCELLED"}
        try:
            mat_world = eval_mesh_obj.matrix_world
            empty_pos = empty.matrix_world.translation
            closest_pos, min_dist_sq = _find_closest_vertex(mesh_data.vertices, mat_world, empty_pos)
            if closest_pos is None:
                safe_report(self, {"WARNING"}, "No vertices found in target mesh.")
                return {"CANCELLED"}
            if empty.parent is not None:
                try:
                    empty.location = empty.parent.matrix_world.inverted() @ closest_pos
                except ValueError:
                    safe_report(self, {"ERROR"}, "Parent transform is singular and cannot be inverted.")
                    return {"CANCELLED"}
            else:
                empty.location = closest_pos
            dist_m = (min_dist_sq**0.5) * _safe_unit_scale(context.scene)
            safe_report(self, {"INFO"}, f"Snapped {empty.name} to nearest vertex of {target_mesh.name} ({dist_m:.3f}m)")
            return {"FINISHED"}
        finally:
            eval_mesh_obj.to_mesh_clear()


def _find_closest_vertex(vertices: Any, mat_world: Any, empty_pos: Any) -> tuple[Any | None, float]:
    closest_world_pos = None
    min_dist_sq = float("inf")
    for v in vertices:
        v_world = mat_world @ v.co
        dist_sq = (v_world - empty_pos).length_squared
        if dist_sq < min_dist_sq:
            min_dist_sq = dist_sq
            closest_world_pos = v_world
    return closest_world_pos, min_dist_sq


class OMNIMESH_OT_mirror_vehicle_marker(Operator):
    """Reflects the active marker across the longitudinal symmetry plane (X=0) to its counterpart."""

    bl_idname = "omnimesh.mirror_vehicle_marker"
    bl_label = "Mirror Selected Marker (L ↔ R)"
    bl_description = "Reflects active contact point, tank, or light across the sagittal plane (X=0) to counterpart"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: Any) -> bool:
        active = getattr(context, "active_object", None) if (bpy and context) else None
        return bool(active and active.get("msfs_id"))

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        empty = getattr(context, "active_object", None)
        if empty is None or not empty.get("msfs_id"):
            safe_report(self, {"ERROR"}, "Active object is not an MSFS spatial marker.")
            return {"CANCELLED"}

        tol = 0.05 / _safe_unit_scale(context.scene)
        loc = empty.location
        if abs(loc.x) < tol:
            safe_report(self, {"WARNING"}, "Cannot mirror centerline marker (|X| < 0.05m).")
            return {"CANCELLED"}

        mir_pos = (-loc.x, loc.y, loc.z)
        col = empty.users_collection[0] if empty.users_collection else None
        search_objects = col.objects if col else context.scene.objects
        counterpart = next(
            (
                cand
                for cand in search_objects
                if cand != empty
                and cand.get("msfs_id")
                and cand.get("msfs_type") == empty.get("msfs_type")
                and abs(cand.location.x - mir_pos[0]) < tol
                and abs(cand.location.y - mir_pos[1]) < tol
                and abs(cand.location.z - mir_pos[2]) < tol
            ),
            None,
        )
        if counterpart is not None:
            counterpart.location = mir_pos
            _reflect_rotation_xyz(empty, counterpart)
            safe_report(self, {"INFO"}, f"Updated mirrored counterpart {counterpart.name}")
            return {"FINISHED"}

        bdata = resolve_blend_data(context)
        if bdata is None:
            safe_report(self, {"ERROR"}, "BlendData is not available for mirroring marker.")
            return {"CANCELLED"}
        new_obj = self._spawn_mirrored_marker(bdata, context, col, empty, mir_pos)
        safe_report(self, {"INFO"}, f"Created mirrored marker {new_obj.name}")
        return {"FINISHED"}

    def _spawn_mirrored_marker(
        self, bdata: Any, context: Any, col: Any, empty: Any, mir_pos: tuple[float, float, float]
    ) -> Any:
        mir_name = self._compute_mirrored_name(empty.name)
        new_data = empty.data.copy() if (empty.data is not None and hasattr(empty.data, "copy")) else None
        new_obj = bdata.objects.new(mir_name, new_data)
        target_col = col if col is not None else context.scene.collection
        target_col.objects.link(new_obj)
        if empty.parent is not None:
            parent_bone = getattr(empty, "parent_bone", "") if getattr(empty, "parent_type", "OBJECT") == "BONE" else ""
            apply_object_parent(new_obj, empty.parent, parent_bone or None)
        new_obj.location = mir_pos
        new_obj.empty_display_type = empty.empty_display_type
        new_obj.empty_display_size = empty.empty_display_size
        _reflect_rotation_xyz(empty, new_obj)
        orig_id = empty.get("msfs_id", "")
        new_obj["msfs_id"] = f"{orig_id}_MIRRORED"
        new_obj["msfs_section"] = empty.get("msfs_section", "")
        new_obj["msfs_key"] = f"{empty.get('msfs_key', '')}_mir"
        new_obj["msfs_type"] = empty.get("msfs_type", "")
        new_obj["msfs_class"] = empty.get("msfs_class", 0)
        new_obj["msfs_name_tag"] = self._compute_mirrored_name(str(empty.get("msfs_name_tag", "")))
        for key in _LIGHT_META_KEYS:
            if key in empty:
                new_obj[key] = empty[key]
        return new_obj

    @staticmethod
    def _compute_mirrored_name(name: str) -> str:
        """Mirrors lateral identifiers at token boundaries without corrupting words like 'Landing'."""
        if _MIRROR_LR_RE.search(name):
            return _MIRROR_LR_RE.sub(lambda m: "_R" if m.group(1) == "L" else "_L", name)
        if _MIRROR_WORD_RE.search(name):
            return _MIRROR_WORD_RE.sub(lambda m: _MIRROR_WORD_MAP[m.group(0)], name)
        return f"{name}_Mirrored"


classes = (
    OMNIMESH_OT_import_msfs_spatial,
    OMNIMESH_OT_export_msfs_spatial,
    OMNIMESH_OT_snap_vehicle_point_to_vertex,
    OMNIMESH_OT_mirror_vehicle_marker,
)


def register() -> None:
    register_classes(bpy, classes, logger_inst=logger)


def unregister() -> None:
    unregister_classes(bpy, classes, logger_inst=logger)
