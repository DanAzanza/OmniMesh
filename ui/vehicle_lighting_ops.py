# pyright: reportInvalidTypeForm=none
"""
MSFS Lighting Operators for Blender.
Provides viewport operators for importing, visualizing, and synchronizing
MSFS aircraft lights (Landing, Taxi, Nav, Strobe, Beacon) with accurate optical vectors.
"""

from __future__ import annotations

import logging
import math
import os
import re
from typing import TYPE_CHECKING, Any, Literal, Optional

try:
    from ..core.exceptions import OmniMeshError
    from ..core.msfs.cst_parser import MSFSCSTParser
    from ..core.msfs.models import CFGLineRecord, LightPoint
    from ..core.msfs.transforms import (
        blender_rotation_to_msfs_pbh,
        blender_to_msfs,
        format_coordinate_float,
        msfs_pbh_to_blender_rotation,
        msfs_to_blender,
    )
    from ..core.units import get_parent_world_scale, get_scene_unit_scale
    from ..exporters._msfs_cfg_helpers import light_rel_pos_bu, sanitize_tag_value
    from .rna_helpers import (
        find_config_role_collection,
        get_or_create_config_role_collection,
        mock_prop,
        register_classes,
        unregister_classes,
    )
    from .utils import resolve_blend_data, safe_report
    from .vehicle_helpers import (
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
    from core.msfs.models import CFGLineRecord, LightPoint
    from core.msfs.transforms import (
        blender_rotation_to_msfs_pbh,
        blender_to_msfs,
        format_coordinate_float,
        msfs_pbh_to_blender_rotation,
        msfs_to_blender,
    )
    from core.units import get_parent_world_scale, get_scene_unit_scale
    from exporters._msfs_cfg_helpers import light_rel_pos_bu, sanitize_tag_value
    from ui.rna_helpers import (
        find_config_role_collection,
        get_or_create_config_role_collection,
        mock_prop,
        register_classes,
        unregister_classes,
    )
    from ui.utils import resolve_blend_data, safe_report
    from ui.vehicle_helpers import (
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

_LIGHT_TYPE_LABELS: dict[int, str] = {
    1: "Beacon",
    2: "Strobe",
    3: "Nav",
    5: "Landing",
    6: "Taxi",
    7: "Recognition",
    8: "Wing",
    9: "Logo",
    10: "Cabin",
}


def find_lights_collection(context: Any, asset_name: str = "") -> Optional[Collection]:
    """Finds existing lights collection scoped by asset name or role tag."""
    return find_config_role_collection(bpy, context, role="LIGHTS", suffix="Lights", asset_name=asset_name)


def get_or_create_lights_collection(context: Any, asset_name: str = "") -> Optional[Collection]:
    """Finds or creates the dedicated lights collection in the active scene."""
    return get_or_create_config_role_collection(
        bpy, context, role="LIGHTS", suffix="Lights", asset_name=asset_name, logger_inst=logger
    )


def _compute_light_optics(
    light: LightPoint,
) -> tuple[Literal["POINT", "SPOT"], float, tuple[float, float, float], float]:
    if light.light_type in (5, 6):
        is_landing = light.light_type == 5
        return "SPOT", (1000.0 if is_landing else 500.0), (1.0, 0.98, 0.90), math.radians(35.0 if is_landing else 55.0)
    if light.light_type == 3:
        lat_ft = light.coords_msfs_rel_ft[1]
        color = (0.0, 1.0, 0.15) if lat_ft > 0.5 else ((1.0, 0.05, 0.05) if lat_ft < -0.5 else (1.0, 1.0, 1.0))
        return "POINT", 40.0, color, math.radians(45.0)
    if light.light_type == 2:
        return "POINT", 250.0, (1.0, 1.0, 1.0), math.radians(45.0)
    if light.light_type == 1:
        return "POINT", 100.0, (1.0, 0.05, 0.0), math.radians(45.0)
    return "POINT", 50.0, (1.0, 1.0, 1.0), math.radians(45.0)


def _next_light_index(config: Any) -> int:
    existing_indices = [
        int(m.group(0)) for r in config.lines if r.section == "LIGHTS" and (m := re.search(r"\d+", r.key)) is not None
    ]
    return max(existing_indices) + 1 if existing_indices else len(config.lights)


def _insert_mirrored_light_record(
    config: Any,
    obj: Any,
    coords_ft: tuple[float, float, float],
    rot_pbh: tuple[float, float, float],
) -> str:
    base_key = str(obj.get("msfs_key", "lightdef.99")).replace("_mir", "")
    next_idx = _next_light_index(config)
    new_key = f"lightdef.{next_idx}"
    actual_point_id = f"LIGHTS:{new_key}"

    s_long, s_lat, s_vert = (format_coordinate_float(c) for c in coords_ft)
    s_p, s_b, s_h = (format_coordinate_float(r) for r in rot_pbh)
    light_type = sanitize_tag_value(str(obj.get("msfs_light_type", 3)))
    em_mesh = sanitize_tag_value(str(obj.get("msfs_em_mesh", "")))
    effect_file = sanitize_tag_value(str(obj.get("msfs_effect_file", "")))
    em_tag = f"#EmMesh:{em_mesh}" if em_mesh else ""
    fx_tag = f"#EffectFile:{effect_file}" if effect_file else ""
    raw_line = (
        f"{new_key} = Type:{light_type}#Index:{next_idx}#LocalPosition:{s_long},{s_lat},{s_vert}"
        f"#LocalRotation:{s_p},{s_b},{s_h}{em_tag}{fx_tag}\n"
    )
    raw_tags: dict[str, str] = {
        "Type": light_type,
        "Index": str(next_idx),
        "LocalPosition": f"{s_long},{s_lat},{s_vert}",
        "LocalRotation": f"{s_p},{s_b},{s_h}",
    }
    if em_mesh:
        raw_tags["EmMesh"] = em_mesh
    if effect_file:
        raw_tags["EffectFile"] = effect_file
    MSFSCSTParser.insert_record_into_section(
        config,
        "LIGHTS",
        CFGLineRecord(
            raw_line=raw_line,
            section="LIGHTS",
            key=new_key,
            coordinates=coords_ft,
            rotation=rot_pbh,
            raw_tags=raw_tags,
            is_spatial=True,
        ),
        after_key=base_key,
    )
    obj["msfs_id"] = actual_point_id
    obj["msfs_key"] = new_key
    return actual_point_id


class OMNIMESH_OT_import_msfs_lights(Operator):
    """Parses [LIGHTS] from systems.cfg or light.cfg and spawns visual Point and Spot lights."""

    bl_idname = "omnimesh.import_msfs_lights"
    bl_label = "Import MSFS Lights"
    bl_description = "Parse [LIGHTS] from systems.cfg or light.cfg and spawn visual Point/Spot lights"
    bl_options = {"REGISTER", "UNDO"}

    filepath: StringProperty(
        name="File Path",
        description="Path to systems.cfg or light.cfg",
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
        existing = resolve_cfg_filepath("", props.msfs_systems_cfg_path if props else "", context)
        if existing and os.path.isfile(existing):
            self.filepath = existing
        elif props is not None:
            spatial_fp = resolve_cfg_filepath("", props.msfs_spatial_cfg_path, context)
            candidate = os.path.join(os.path.dirname(spatial_fp), "systems.cfg") if spatial_fp else ""
            if candidate and os.path.isfile(candidate):
                self.filepath = candidate
        wm.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        props = get_lod_tool_props(context)
        target_file = resolve_cfg_filepath(self.filepath, props.msfs_systems_cfg_path if props else "", context)
        if not target_file or not os.path.isfile(target_file):
            safe_report(self, {"ERROR"}, "Please select a valid systems.cfg or light.cfg file.")
            return {"CANCELLED"}
        bdata = resolve_blend_data(context)
        if bdata is None:
            safe_report(self, {"ERROR"}, "BlendData is not available for importing lights.")
            return {"CANCELLED"}
        try:
            config = MSFSCSTParser.parse_file(target_file)
        except (OmniMeshError, OSError, ValueError, RuntimeError) as exc:
            logger.error("Failed to parse MSFS lights config %s: %s", target_file, exc)
            safe_report(self, {"ERROR"}, f"Failed parsing config: {exc}")
            return {"CANCELLED"}
        if not config.lights:
            safe_report(self, {"WARNING"}, f"No [LIGHTS] definitions found in {os.path.basename(target_file)}.")
            return {"CANCELLED"}
        lights_col = get_or_create_lights_collection(context)
        if not lights_col:
            safe_report(self, {"ERROR"}, "Failed to access lights collection.")
            return {"CANCELLED"}

        datum_empty = find_scene_datum(context, bdata)
        for light in config.lights:
            self._ensure_light_object(col=lights_col, light=light, datum_empty=datum_empty, context=context)
        count = len(config.lights)
        if props is not None:
            props.msfs_systems_cfg_path = target_file
            props.msfs_spatial_status = f"Imported {count} lights"
        safe_report(self, {"INFO"}, f"Successfully imported {count} lights from {os.path.basename(target_file)}")
        return {"FINISHED"}

    @classmethod
    def _ensure_light_object(
        cls,
        col: Collection,
        light: LightPoint,
        datum_empty: Optional[Object],
        context: Any,
    ) -> Object:
        """Idempotently creates or updates a Blender Light object with accurate optics."""
        bdata = resolve_blend_data(context) or (bpy.data if bpy else None)
        if bdata is None:
            raise ValueError("BlendData is not available for light creation.")
        light_data_type, energy, color, spot_size_rad = _compute_light_optics(light)
        lbl = _LIGHT_TYPE_LABELS.get(light.light_type, f"Type{light.light_type}")
        light_name = f"Light_{light.em_mesh}" if light.em_mesh else f"Light_{lbl}_{light.light_index}"

        existing = next(
            (obj for obj in col.objects if obj.get("msfs_id") == light.point_id and obj.type == "LIGHT"),
            None,
        )
        if existing is not None:
            light_obj = existing
            light_obj.name = light_name
            light_data: Any = light_obj.data
            if light_data.type != light_data_type:
                light_data.type = light_data_type
        else:
            light_data = bdata.lights.new(name=light_name, type=light_data_type)
            light_obj = bdata.objects.new(name=light_name, object_data=light_data)
            col.objects.link(light_obj)

        light_data.energy = energy
        light_data.color = color
        if light_data_type == "SPOT":
            light_data.spot_size = spot_size_rad
            light_data.spot_blend = 0.2
            light_obj.rotation_mode = "XYZ"
            light_obj.rotation_euler = msfs_pbh_to_blender_rotation(*light.rotation_pbh_deg)
        else:
            light_obj.rotation_mode = "XYZ"
            light_obj.rotation_euler = (0.0, 0.0, 0.0)

        unit_scale = get_scene_unit_scale(context.scene if context else None)
        local_pos_bu = msfs_to_blender(*light.coords_msfs_rel_ft, unit_scale=unit_scale)
        parent_node = bdata.objects.get(light.em_mesh) if light.em_mesh else None
        if parent_node is None:
            parent_node = datum_empty
        if parent_node is not None and light_obj != parent_node and light_obj.parent != parent_node:
            apply_object_parent(light_obj, parent_node)
        psx, psy, psz = get_parent_world_scale(light_obj.parent)
        light_obj.location = (local_pos_bu[0] / psx, local_pos_bu[1] / psy, local_pos_bu[2] / psz)

        light_obj["msfs_id"] = light.point_id
        light_obj["msfs_key"] = light.key
        light_obj["msfs_type"] = "LIGHT"
        light_obj["msfs_light_type"] = light.light_type
        light_obj["msfs_light_index"] = light.light_index
        light_obj["msfs_em_mesh"] = light.em_mesh
        light_obj["msfs_effect_file"] = light.effect_file
        return light_obj


class OMNIMESH_OT_export_msfs_lights(Operator):
    """Syncs modified Blender light positions and orientations back to systems.cfg / light.cfg."""

    bl_idname = "omnimesh.export_msfs_lights"
    bl_label = "Sync Lights to CFG"
    bl_description = "Sync modified Blender lights losslessly back to systems.cfg / light.cfg with automatic backup"
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context: Any) -> bool:
        if not bpy or not context:
            return False
        props = get_lod_tool_props(context)
        cfg_path = resolve_cfg_filepath("", props.msfs_systems_cfg_path if props else "", context)
        return bool(cfg_path and os.path.isfile(cfg_path))

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        props = get_lod_tool_props(context)
        cfg_path = resolve_cfg_filepath("", props.msfs_systems_cfg_path if props else "", context)
        if not cfg_path or not os.path.isfile(cfg_path):
            safe_report(self, {"ERROR"}, "No valid systems.cfg or light.cfg selected.")
            return {"CANCELLED"}
        try:
            config = MSFSCSTParser.parse_file(cfg_path)
        except (OmniMeshError, OSError, ValueError, RuntimeError) as exc:
            safe_report(self, {"ERROR"}, f"Failed reading source config: {exc}")
            return {"CANCELLED"}

        lights_col = find_lights_collection(context)
        search_objs = (
            list(lights_col.objects)
            if lights_col
            else [o for o in context.scene.objects if str(o.get("msfs_id", "")).startswith("LIGHTS:")]
        )
        if not search_objs:
            safe_report(self, {"WARNING"}, "No lights found in scene to synchronize.")
            return {"CANCELLED"}

        depsgraph = acquire_updated_depsgraph(context)
        bdata = resolve_blend_data(context)
        datum_empty = find_scene_datum(context, bdata)
        unit_scale = get_scene_unit_scale(context.scene)
        updated_coords, updated_rotations = _collect_light_updates(
            config, search_objs, datum_empty, depsgraph, unit_scale
        )
        if not updated_coords:
            safe_report(self, {"WARNING"}, "No lights found to synchronize.")
            return {"CANCELLED"}
        try:
            backup_path = MSFSCSTParser.serialize_and_save(
                config, updated_points=updated_coords, updated_rotations=updated_rotations, target_path=cfg_path
            )
        except (OmniMeshError, OSError, ValueError, RuntimeError) as exc:
            logger.error("Failed writing lights back to %s: %s", cfg_path, exc)
            safe_report(self, {"ERROR"}, f"Failed saving lights: {exc}")
            return {"CANCELLED"}
        backup_name = os.path.basename(backup_path)
        if props is not None:
            props.msfs_spatial_status = f"Synced {len(updated_coords)} lights (Backup: {backup_name})"
        safe_report(
            self,
            {"INFO"},
            f"Synced {len(updated_coords)} lights to {os.path.basename(cfg_path)} (Backup: {backup_name})",
        )
        return {"FINISHED"}


def _collect_light_updates(
    config: Any,
    search_objs: list[Any],
    datum_empty: Any,
    depsgraph: Any,
    unit_scale: float,
) -> tuple[dict[str, tuple[float, float, float]], dict[str, tuple[float, float, float]]]:
    updated_coords: dict[str, tuple[float, float, float]] = {}
    updated_rotations: dict[str, tuple[float, float, float]] = {}
    for obj in search_objs:
        point_id = str(obj.get("msfs_id", ""))
        if not point_id.startswith("LIGHTS:"):
            continue
        rel_bu = light_rel_pos_bu(obj, datum_empty, depsgraph)
        coords_ft = blender_to_msfs(rel_bu[0], rel_bu[1], rel_bu[2], unit_scale=unit_scale)
        eval_obj = obj.evaluated_get(depsgraph) if depsgraph else obj
        rot_pbh = (0.0, 0.0, 0.0)
        if eval_obj.type == "LIGHT" and eval_obj.data.type == "SPOT":
            rot_pbh = blender_rotation_to_msfs_pbh(*read_evaluated_euler_xyz(obj, depsgraph))
        if point_id.endswith("_MIRRORED"):
            point_id = _insert_mirrored_light_record(config, obj, coords_ft, rot_pbh)
        updated_coords[point_id] = coords_ft
        updated_rotations[point_id] = rot_pbh
    return updated_coords, updated_rotations


classes = (
    OMNIMESH_OT_import_msfs_lights,
    OMNIMESH_OT_export_msfs_lights,
)


def register() -> None:
    register_classes(bpy, classes, logger_inst=logger)


def unregister() -> None:
    unregister_classes(bpy, classes, logger_inst=logger)
