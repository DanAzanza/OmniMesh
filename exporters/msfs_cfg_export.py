"""Automatic MSFS 2024 CFG Package Export Subsystem.

Serializes active asset ``_Config`` collections (``_Spatial``, ``_Lights``,
``_Cameras``, ``_Attachments``) into ``{package_root}/config/*.cfg`` during
``MSFSExporter.export_project_package()``. Supports both lossless roundtrip
updates of existing source ``.cfg`` files and greenfield synthesis from
Vehicle Configurator markers.
"""

from __future__ import annotations

import logging
import os
import re
from typing import TYPE_CHECKING, Protocol, cast
import uuid

try:
    from ..core.io_utils import atomic_write_text
    from ..core.msfs.attachments_cst import MSFSAttachmentsCST
    from ..core.msfs.cst_parser import MSFSCSTParser
    from ..core.msfs.models import AircraftSpatialConfig, CameraConfigFile, CameraDefinition, SimAttachmentPoint
    from ..core.msfs.transforms import (
        blender_empty_rotation_to_msfs_pbh,
        blender_focal_length_to_msfs_zoom,
        blender_rotation_to_msfs_pbh,
        blender_to_msfs,
        format_coordinate_float,
    )
    from ..core.units import get_parent_world_scale, get_scene_unit_scale, vec_bu_to_meters
except (ImportError, ValueError):
    from core.io_utils import atomic_write_text
    from core.msfs.attachments_cst import MSFSAttachmentsCST
    from core.msfs.cst_parser import MSFSCSTParser
    from core.msfs.models import AircraftSpatialConfig, CameraConfigFile, CameraDefinition, SimAttachmentPoint
    from core.msfs.transforms import (
        blender_empty_rotation_to_msfs_pbh,
        blender_focal_length_to_msfs_zoom,
        blender_rotation_to_msfs_pbh,
        blender_to_msfs,
        format_coordinate_float,
    )
    from core.units import get_parent_world_scale, get_scene_unit_scale, vec_bu_to_meters

if TYPE_CHECKING:
    from collections.abc import Sequence
    import bpy
    from bpy.types import BlendData
else:
    try:
        import bpy
    except ImportError:
        bpy = None
    BlendData = object

logger = logging.getLogger(__name__)

DATUM_POINT_ID = "WEIGHT_AND_BALANCE:reference_datum_position"
CG_POINT_ID = "WEIGHT_AND_BALANCE:empty_weight_CG_position"
EYEPOINT_IDS = ("VIEWS:eyepoint", "CAMERAS:eyepoint")


class MSFSAttachmentsPropsProtocol(Protocol):
    """Structural protocol for attachment configuration path properties."""

    attached_objects_cfg_path: str


class MSFSConfigPathsProtocol(Protocol):
    """Structural protocol for MSFS CFG file path properties."""

    msfs_spatial_cfg_path: str
    msfs_systems_cfg_path: str
    msfs_cameras_cfg_path: str
    msfs_configs: MSFSAttachmentsPropsProtocol | None


def _resolve_cfg_path(props: object, attr: str, fallback_path: str) -> str | None:
    """Resolves an existing source CFG path from ``props`` or falls back to ``fallback_path``."""
    val: object = ""
    if props is not None:
        try:
            typed_props = cast("MSFSConfigPathsProtocol", props)
            if attr == "msfs_spatial_cfg_path":
                val = typed_props.msfs_spatial_cfg_path
            elif attr == "msfs_systems_cfg_path":
                val = typed_props.msfs_systems_cfg_path
            elif attr == "msfs_cameras_cfg_path":
                val = typed_props.msfs_cameras_cfg_path
            elif attr == "attached_objects_cfg_path" and typed_props.msfs_configs is not None:
                val = typed_props.msfs_configs.attached_objects_cfg_path
        except AttributeError:
            val = ""
    prop_path = val.strip() if isinstance(val, str) else ""
    if prop_path and os.path.isfile(prop_path):
        return prop_path
    return fallback_path if fallback_path and os.path.isfile(fallback_path) else None


def _vec3_tuple(vec: object) -> tuple[float, float, float]:
    """Converts a Blender Vector/Euler or 3-sequence into a typed float 3-tuple."""
    if vec is None:
        return (0.0, 0.0, 0.0)
    if isinstance(vec, (tuple, list)):
        if len(vec) >= 3:
            return (float(vec[0]), float(vec[1]), float(vec[2]))
        return (0.0, 0.0, 0.0)
    try:
        seq = cast("Sequence[float]", vec)
        return (float(seq[0]), float(seq[1]), float(seq[2]))
    except (TypeError, IndexError, KeyError, AttributeError):
        return (0.0, 0.0, 0.0)


def _read_obj_local_pos(obj: bpy.types.Object) -> tuple[float, float, float]:
    """Reads object local position in Blender units safely across Blender and mock doubles."""
    try:
        return _vec3_tuple(obj.location)
    except AttributeError:
        return _read_obj_world_pos(obj)


def _read_obj_world_pos(obj: bpy.types.Object) -> tuple[float, float, float]:
    """Reads object world position in Blender units safely across Blender and mock doubles."""
    try:
        mw = obj.matrix_world
        if mw is not None:
            return _vec3_tuple(mw.translation)
    except AttributeError:
        return _read_obj_local_pos(obj)
    return _read_obj_local_pos(obj)


def _read_obj_euler_xyz(obj: bpy.types.Object) -> tuple[float, float, float]:
    """Reads object XYZ Euler rotation in radians safely."""
    try:
        return _vec3_tuple(obj.rotation_euler)
    except AttributeError:
        return (0.0, 0.0, 0.0)


def _world_delta_bu(obj: bpy.types.Object, ref_obj: bpy.types.Object) -> tuple[float, float, float]:
    """Computes world-space translation difference between ``obj`` and ``ref_obj``."""
    obj_pos = _read_obj_world_pos(obj)
    ref_pos = _read_obj_world_pos(ref_obj)
    return (obj_pos[0] - ref_pos[0], obj_pos[1] - ref_pos[1], obj_pos[2] - ref_pos[2])


def _relative_pos_bu(obj: bpy.types.Object, ref_obj: bpy.types.Object | None) -> tuple[float, float, float]:
    """Computes ``obj`` position relative to ``ref_obj`` in unscaled Blender scene units."""
    if ref_obj is None:
        return _read_obj_world_pos(obj)
    psx, psy, psz = get_parent_world_scale(ref_obj)
    if obj.parent == ref_obj:
        lx, ly, lz = _read_obj_local_pos(obj)
        return (lx * psx, ly * psy, lz * psz)
    try:
        ref_mw, obj_mw = ref_obj.matrix_world, obj.matrix_world
        if ref_mw is not None and obj_mw is not None:
            rx, ry, rz = _vec3_tuple((ref_mw.inverted() @ obj_mw).translation)
            return (rx * psx, ry * psy, rz * psz)
    except (AttributeError, ValueError, TypeError):
        return _world_delta_bu(obj, ref_obj)
    return _world_delta_bu(obj, ref_obj)


def _collect_role_objects(
    bdata: BlendData | None,
    clean_base: str,
    role: str,
    suffix: str,
    *,
    include_interior: bool = False,
) -> list[bpy.types.Object]:
    """Collects objects belonging to a model's ``_Config`` role collections."""
    if not bdata or bdata.collections is None:
        return []

    stems = [clean_base]
    if include_interior:
        stems.append(f"{clean_base}_Interior")

    matched_cols: list[bpy.types.Collection] = []
    for stem in stems:
        direct_col = cast("bpy.types.Collection | None", bdata.collections.get(f"{stem}_{suffix}"))
        if direct_col is not None and direct_col not in matched_cols:
            matched_cols.append(direct_col)
        cfg_col = cast("bpy.types.Collection | None", bdata.collections.get(f"{stem}_Config"))
        if cfg_col is not None and cfg_col.children is not None:
            for child in cfg_col.children:
                if (child.get("_omnimesh_role") == role or child.name.endswith(f"_{suffix}")) and (
                    child not in matched_cols
                ):
                    matched_cols.append(child)

    objs: list[bpy.types.Object] = []
    for col in matched_cols:
        for obj in col.objects:
            if obj is not None and obj not in objs:
                objs.append(obj)
    return objs


def _find_datum_empty(spatial_objs: Sequence[bpy.types.Object], clean_base: str) -> bpy.types.Object | None:
    """Locates the reference Datum empty among spatial config objects."""
    datum_names = ("Datum", "MSFS_Datum", f"{clean_base}_Datum")
    for obj in spatial_objs:
        if obj.get("msfs_id") == DATUM_POINT_ID or obj.get("msfs_type") == "DATUM" or obj.name in datum_names:
            return obj
    return None


def _is_eyepoint_obj(obj: bpy.types.Object) -> bool:
    """Returns True if ``obj`` represents the MSFS cockpit Eyepoint locator."""
    m_id = str(obj.get("msfs_id", "") or "")
    m_type = str(obj.get("msfs_type", "") or "")
    if m_id in EYEPOINT_IDS or m_type == "EYEPOINT":
        return True
    return obj.type != "CAMERA" and obj.name.endswith("Eyepoint")


def _extract_light_data_type(obj: bpy.types.Object) -> str:
    """Returns Blender light subtype (e.g., ``SPOT``, ``POINT``) or empty string."""
    if obj.type != "LIGHT" or obj.data is None:
        return ""
    try:
        return str(cast("bpy.types.Light", obj.data).type)
    except AttributeError:
        return ""


def _extract_camera_lens(obj: bpy.types.Object) -> float:
    """Returns camera focal length in mm, defaulting to 35.0mm."""
    if obj.type != "CAMERA" or obj.data is None:
        return 35.0
    try:
        lens_val = cast("bpy.types.Camera", obj.data).lens
        return float(lens_val) if isinstance(lens_val, (int, float)) else 35.0
    except AttributeError:
        return 35.0


def _first_prop_str(obj: bpy.types.Object, keys: tuple[str, ...], default: str) -> str:
    """Returns first non-empty string custom property from ``keys``."""
    for key in keys:
        val = obj.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return default


def _format_triple(vals: tuple[float, float, float], sep: str = ", ") -> str:
    """Formats a 3-tuple of coordinate/angle floats cleanly."""
    return sep.join(format_coordinate_float(v) for v in vals)


def _resolve_spatial_point_id(obj: bpy.types.Object, cfg: AircraftSpatialConfig) -> str:
    """Resolves canonical ``SECTION:key`` identifier for spatial roundtrip matching."""
    raw_id = obj.get("msfs_id")
    m_sec = str(obj.get("msfs_section", "") or "").strip()
    m_key = str(obj.get("msfs_key", "") or "").strip()
    if isinstance(raw_id, str) and raw_id.strip():
        clean_id = raw_id.strip()
        if ":" in clean_id:
            return clean_id
        if m_sec:
            return f"{m_sec}:{clean_id}"
        clean_lower = clean_id.lower()
        for pt in cfg.all_spatial_points:
            if pt.key.lower() == clean_lower:
                return pt.point_id
    if m_sec and m_key:
        return f"{m_sec}:{m_key}"
    return ""


def _synthesize_flight_model_cfg(
    dest_path: str,
    datum_ft: tuple[float, float, float],
    spatial_objs: Sequence[bpy.types.Object],
    datum_empty: bpy.types.Object | None,
    unit_scale: float,
) -> None:
    """Synthesizes a minimal valid MSFS 2024 ``flight_model.cfg`` from Blender markers."""
    nl = "\r\n"
    cg_ft: tuple[float, float, float] | None = None
    station_lines: list[str] = []
    contact_lines: list[str] = []
    fuel_lines: list[str] = []
    exit_lines: list[str] = []
    engine_lines: list[str] = []
    aero_lines: list[str] = []
    min_vert_ft = 0.0

    for obj in spatial_objs:
        if obj == datum_empty or obj.get("msfs_id") == DATUM_POINT_ID or obj.get("msfs_type") == "DATUM":
            continue
        world_pos = _read_obj_world_pos(obj)
        rel_ft = blender_to_msfs(world_pos[0], world_pos[1], world_pos[2], datum_ft, unit_scale=unit_scale)
        min_vert_ft = min(min_vert_ft, rel_ft[2])

        m_id = str(obj.get("msfs_id", "") or "")
        m_sec = str(obj.get("msfs_section", "") or "").upper()
        m_type = str(obj.get("msfs_type", "") or "").upper()
        m_key = str(obj.get("msfs_key", "") or "")

        if m_id == CG_POINT_ID or m_type == "CG":
            cg_ft = rel_ft
        elif m_type == "PAYLOAD_STATION" or m_key.lower().startswith("station_load."):
            idx = len(station_lines)
            key = m_key if m_key.lower().startswith("station_load.") else f"station_load.{idx}"
            weight = float(obj.get("msfs_weight_lbs", 170.0) or 170.0)
            st_name = str(obj.get("msfs_station_name", obj.name) or obj.name)
            st_type = int(obj.get("msfs_station_type", 0) or 0)
            station_lines.append(
                f'{key} = {format_coordinate_float(weight)}, {_format_triple(rel_ft)}, "{st_name}", {st_type}'
            )
        elif m_type == "FUEL_TANK" or m_sec == "FUEL":
            key = m_key or re.sub(r"[^\w]", "_", obj.name)
            fuel_lines.append(f"{key} = {_format_triple(rel_ft)}, 25.0, 0.0")
        elif m_type == "EXIT" or m_sec == "EXITS":
            idx = len(exit_lines)
            key = m_key if m_key.lower().startswith("exit.") else f"exit.{idx}"
            open_rate = float(obj.get("msfs_open_rate", 0.5) or 0.5)
            exit_type = int(obj.get("msfs_exit_type", 0) or 0)
            exit_lines.append(f"{key} = {format_coordinate_float(open_rate)}, {_format_triple(rel_ft)}, {exit_type}")
        elif m_type == "ENGINE" or m_sec == "GENERALENGINEDATA":
            eng_idx_raw = obj.get("msfs_engine_index")
            eng_idx = int(eng_idx_raw) if isinstance(eng_idx_raw, (int, float)) else len(engine_lines)
            key = m_key if m_key.lower().startswith("engine.") else f"Engine.{eng_idx}"
            engine_lines.append(f"{key} = {_format_triple(rel_ft)}")
        elif m_type == "AERO" or m_sec == "AERODYNAMICS":
            key = m_key or re.sub(r"[^\w]", "_", obj.name)
            aero_lines.append(f"{key} = {_format_triple(rel_ft)}")
        else:
            idx = len(contact_lines)
            key = m_key if m_key.lower().startswith("point.") else f"point.{idx}"
            pt_class_raw = obj.get("msfs_class")
            if pt_class_raw is None:
                pt_class_raw = obj.get("msfs_point_class", 1)
            pt_class = int(pt_class_raw or 1)
            raw_props = obj.get("msfs_raw_properties")
            extra_props = [str(p) for p in raw_props] if isinstance(raw_props, (list, tuple)) else []
            if len(extra_props) >= 2:
                # Preset default_properties may lead with point_class; avoid duplicating it
                tail = extra_props[1:] if extra_props[0] == str(pt_class) else extra_props
            else:
                tail = ["0.2", "0.6", "1.5", "0.0", "0.0", "0.0", "0.0", "0.5", "2.5", "0.8"]
            contact_lines.append(f"{key} = {pt_class}, {_format_triple(rel_ft)}, {', '.join(tail)}")

    lines: list[str] = [
        "[VERSION]",
        "major = 1",
        "minor = 0",
        "",
        "[WEIGHT_AND_BALANCE]",
        f"reference_datum_position = {_format_triple(datum_ft)}",
        f"empty_weight_CG_position = {_format_triple(cg_ft or (0.0, 0.0, 0.0))}",
        *station_lines,
        "",
        "[CONTACT_POINTS]",
        *contact_lines,
        f"static_cg_height = {format_coordinate_float(abs(min_vert_ft))}",
        "",
        "[FUEL]",
        *fuel_lines,
        "",
        "[EXITS]",
        f"number_of_exits = {len(exit_lines)}",
        *exit_lines,
        "",
    ]
    if engine_lines:
        lines.extend(["[GENERALENGINEDATA]", *engine_lines, ""])
    if aero_lines:
        lines.extend(["[AERODYNAMICS]", *aero_lines, ""])
    atomic_write_text(
        dest_path, nl.join(lines), encoding="utf-8", newline="", prefix="omnimesh_flight_model_", create_parents=True
    )


def _export_flight_model_cfg(
    bdata: BlendData | None,
    config_dir: str,
    clean_base: str,
    unit_scale: float,
    props: object,
) -> bool:
    """Exports ``{clean_base}_Spatial`` markers into ``{config_dir}/flight_model.cfg``."""
    spatial_objs = _collect_role_objects(bdata, clean_base, "SPATIAL", "Spatial")
    if not spatial_objs:
        return False

    dest_path = os.path.join(config_dir, "flight_model.cfg")
    src_path = _resolve_cfg_path(props, "msfs_spatial_cfg_path", dest_path)
    datum_empty = _find_datum_empty(spatial_objs, clean_base)

    if datum_empty is not None:
        dw = _read_obj_world_pos(datum_empty)
        active_datum = blender_to_msfs(dw[0], dw[1], dw[2], unit_scale=unit_scale)
    elif src_path is not None:
        active_datum = MSFSCSTParser.parse_file(src_path).reference_datum_ft
    else:
        active_datum = (0.0, 0.0, 0.0)

    if src_path is not None:
        cfg = MSFSCSTParser.parse_file(src_path)
        updated_coords: dict[str, tuple[float, float, float]] = {}
        if datum_empty is not None:
            updated_coords[DATUM_POINT_ID] = active_datum
        for obj in spatial_objs:
            if obj == datum_empty or obj.get("msfs_id") == DATUM_POINT_ID or obj.get("msfs_type") == "DATUM":
                continue
            point_id = _resolve_spatial_point_id(obj, cfg)
            if not point_id or point_id == DATUM_POINT_ID:
                continue
            wp = _read_obj_world_pos(obj)
            updated_coords[point_id] = blender_to_msfs(wp[0], wp[1], wp[2], active_datum, unit_scale=unit_scale)
        if not updated_coords:
            return False
        MSFSCSTParser.serialize_and_save(cfg, updated_coords, target_path=dest_path)
        return True

    _synthesize_flight_model_cfg(dest_path, active_datum, spatial_objs, datum_empty, unit_scale)
    return True


def _light_rel_pos_bu(obj: bpy.types.Object, datum_empty: bpy.types.Object | None) -> tuple[float, float, float]:
    """Computes a light's position relative to its parent (or datum) in unscaled Blender units."""
    if obj.parent is not None:
        lx, ly, lz = _read_obj_local_pos(obj)
        psx, psy, psz = get_parent_world_scale(obj.parent)
        return (lx * psx, ly * psy, lz * psz)
    return _relative_pos_bu(obj, datum_empty)


def _extract_camera_pose(
    obj: bpy.types.Object,
    eye_empty: bpy.types.Object | None,
    datum_empty: bpy.types.Object | None,
    unit_scale: float,
) -> tuple[str, tuple[float, float, float], tuple[float, float, float], float]:
    """Computes ``(origin, initial_xyz_m, initial_pbh_deg, initial_zoom)`` for a Blender camera."""
    origin = _first_prop_str(obj, ("msfs_camera_origin", "msfs_origin"), "Virtual Cockpit")
    ref_obj = eye_empty if (origin == "Virtual Cockpit" and eye_empty is not None) else datum_empty
    px_m, py_m, pz_m = vec_bu_to_meters(_relative_pos_bu(obj, ref_obj), unit_scale)
    euler = _read_obj_euler_xyz(obj)
    pbh = blender_rotation_to_msfs_pbh(euler[0], euler[1], euler[2])
    zoom = blender_focal_length_to_msfs_zoom(_extract_camera_lens(obj))
    return origin, (px_m, pz_m, py_m), pbh, zoom


def _export_systems_cfg(
    bdata: BlendData | None,
    config_dir: str,
    clean_base: str,
    unit_scale: float,
    props: object,
) -> bool:
    """Exports ``{clean_base}_Lights`` markers into ``{config_dir}/systems.cfg``."""
    light_objs = _collect_role_objects(bdata, clean_base, "LIGHTS", "Lights", include_interior=True)
    if not light_objs:
        return False

    spatial_objs = _collect_role_objects(bdata, clean_base, "SPATIAL", "Spatial")
    datum_empty = _find_datum_empty(spatial_objs, clean_base)
    dest_path = os.path.join(config_dir, "systems.cfg")
    src_path = _resolve_cfg_path(props, "msfs_systems_cfg_path", dest_path)

    if src_path is not None:
        cfg = MSFSCSTParser.parse_file(src_path)
        updated_coords: dict[str, tuple[float, float, float]] = {}
        updated_rotations: dict[str, tuple[float, float, float]] = {}
        for obj in light_objs:
            point_id = str(obj.get("msfs_id", "") or "")
            if not point_id.startswith("LIGHTS:"):
                continue
            rel_pos = _light_rel_pos_bu(obj, datum_empty)
            updated_coords[point_id] = blender_to_msfs(rel_pos[0], rel_pos[1], rel_pos[2], unit_scale=unit_scale)
            if _extract_light_data_type(obj) == "SPOT":
                euler = _read_obj_euler_xyz(obj)
                updated_rotations[point_id] = blender_rotation_to_msfs_pbh(euler[0], euler[1], euler[2])
            else:
                updated_rotations[point_id] = (0.0, 0.0, 0.0)
        if not updated_coords:
            return False
        MSFSCSTParser.serialize_and_save(
            cfg,
            updated_points=updated_coords,
            updated_rotations=updated_rotations,
            target_path=dest_path,
        )
        return True

    nl = "\r\n"
    lines = ["[VERSION]", "major = 1", "minor = 0", "", "[LIGHTS]"]
    for idx, obj in enumerate(light_objs):
        rel_pos = _light_rel_pos_bu(obj, datum_empty)
        coords_ft = blender_to_msfs(rel_pos[0], rel_pos[1], rel_pos[2], unit_scale=unit_scale)
        rot_pbh = (0.0, 0.0, 0.0)
        if _extract_light_data_type(obj) == "SPOT":
            euler = _read_obj_euler_xyz(obj)
            rot_pbh = blender_rotation_to_msfs_pbh(euler[0], euler[1], euler[2])
        light_type = int(obj.get("msfs_light_type", 3) or 3)
        light_idx = int(obj.get("msfs_light_index", idx) or idx)
        em_mesh = str(obj.get("msfs_em_mesh", "") or "")
        effect_file = str(obj.get("msfs_effect_file", "") or "")

        tags = (
            f"Type:{light_type}#Index:{light_idx}"
            f"#LocalPosition:{_format_triple(coords_ft, ',')}"
            f"#LocalRotation:{_format_triple(rot_pbh, ',')}"
        )
        if em_mesh:
            tags += f"#EmMesh:{em_mesh}"
        if effect_file:
            tags += f"#EffectFile:{effect_file}"
        lines.append(f"lightdef.{idx} = {tags}")

    lines.append("")
    atomic_write_text(
        dest_path, nl.join(lines), encoding="utf-8", newline="", prefix="omnimesh_systems_", create_parents=True
    )
    return True


def _export_cameras_cfg(
    bdata: BlendData | None,
    config_dir: str,
    clean_base: str,
    unit_scale: float,
    props: object,
) -> bool:
    """Exports ``{clean_base}_Cameras`` markers into ``{config_dir}/cameras.cfg``."""
    cam_objs = _collect_role_objects(bdata, clean_base, "CAMERAS", "Cameras", include_interior=True)
    if not cam_objs:
        return False

    spatial_objs = _collect_role_objects(bdata, clean_base, "SPATIAL", "Spatial")
    datum_empty = _find_datum_empty(spatial_objs, clean_base)
    eye_empty = next((o for o in cam_objs if _is_eyepoint_obj(o)), None)

    eyepoint_ft: tuple[float, float, float] | None = None
    if eye_empty is not None:
        eye_bu = _relative_pos_bu(eye_empty, datum_empty)
        eyepoint_ft = blender_to_msfs(eye_bu[0], eye_bu[1], eye_bu[2], unit_scale=unit_scale)

    dest_path = os.path.join(config_dir, "cameras.cfg")
    src_path = _resolve_cfg_path(props, "msfs_cameras_cfg_path", dest_path)

    camera_entries = [o for o in cam_objs if o != eye_empty]
    if src_path is not None:
        cam_cfg = MSFSCSTParser.parse_cameras_file(src_path)
        updated_cams: dict[str, CameraDefinition] = {}
        for obj in camera_entries:
            guid = _first_prop_str(obj, ("msfs_camera_guid", "msfs_guid"), "")
            idx = obj.get("msfs_camera_index")
            if not guid and idx is None:
                continue
            _, initial_xyz_m, pbh, zoom = _extract_camera_pose(obj, eye_empty, datum_empty, unit_scale)

            match_def: CameraDefinition | None = None
            for cam in cam_cfg.cameras:
                if (guid and cam.guid == guid) or (idx is not None and cam.index == idx):
                    match_def = cam
                    break
            if match_def is not None:
                match_def.initial_xyz_m = initial_xyz_m
                match_def.initial_pbh_deg = pbh
                match_def.initial_zoom = zoom
                ident = match_def.guid or match_def.title or f"Camera_{match_def.index}"
                updated_cams[ident] = match_def

        MSFSCSTParser.serialize_and_save_cameras(
            config=cam_cfg,
            updated_cameras=updated_cams,
            updated_eyepoint_ft=eyepoint_ft,
            target_path=dest_path,
        )
        return True

    nl = "\r\n"
    eye_val = eyepoint_ft or (0.0, 0.0, 0.0)
    preamble = [
        f"[VERSION]{nl}",
        f"major = 1{nl}",
        f"minor = 0{nl}",
        nl,
        f"[VIEWS]{nl}",
        f"eyepoint = {_format_triple(eye_val)}{nl}",
        nl,
    ]
    defs: list[CameraDefinition] = []
    for seq_idx, obj in enumerate(camera_entries):
        origin, initial_xyz_m, pbh, zoom = _extract_camera_pose(obj, eye_empty, datum_empty, unit_scale)
        defs.append(
            CameraDefinition(
                index=seq_idx,
                title=_first_prop_str(obj, ("msfs_camera_title", "msfs_title"), obj.name),
                guid=_first_prop_str(obj, ("msfs_camera_guid", "msfs_guid"), f"{{{str(uuid.uuid4()).upper()}}}"),
                origin=origin,
                category=_first_prop_str(obj, ("msfs_camera_category", "msfs_category"), "Cockpit"),
                subcategory=_first_prop_str(obj, ("msfs_camera_subcategory", "msfs_subcategory"), "Pilot"),
                initial_xyz_m=initial_xyz_m,
                initial_pbh_deg=pbh,
                initial_zoom=zoom,
            )
        )

    cam_cfg = CameraConfigFile(
        eyepoint_ft=eye_val,
        preamble_lines=preamble,
        cameras=defs,
        line_ending=nl,
    )
    MSFSCSTParser.serialize_and_save_cameras(config=cam_cfg, target_path=dest_path)
    return True


def _export_attached_objects_cfg(
    bdata: BlendData | None,
    config_dir: str,
    clean_base: str,
    unit_scale: float,
    props: object,
) -> bool:
    """Exports ``{clean_base}_Attachments`` empties into ``{config_dir}/attached_objects.cfg``."""
    raw_objs = _collect_role_objects(bdata, clean_base, "ATTACHMENTS", "Attachments", include_interior=True)
    att_objs = [o for o in raw_objs if o.get("msfs_type") == "ATTACHMENT"]
    if not att_objs:
        return False

    dest_path = os.path.join(config_dir, "attached_objects.cfg")
    src_path = _resolve_cfg_path(props, "attached_objects_cfg_path", dest_path)

    updated_points: dict[str, tuple[float, float, float]] = {}
    updated_rotations: dict[str, tuple[float, float, float]] = {}
    synthesized: list[SimAttachmentPoint] = []

    for idx, obj in enumerate(att_objs):
        section = str(obj.get("msfs_section") or f"sim_attachment.{idx}")
        point_id = str(obj.get("msfs_id") or f"ATTACHMENTS:{section}")
        local_bu = _relative_pos_bu(obj, obj.parent)
        offset_ft = blender_to_msfs(local_bu[0], local_bu[1], local_bu[2], unit_scale=unit_scale)
        euler = _read_obj_euler_xyz(obj)
        pbh = blender_empty_rotation_to_msfs_pbh(euler[0], euler[1], euler[2])

        updated_points[point_id] = offset_ft
        updated_points[section] = offset_ft
        updated_rotations[point_id] = pbh
        updated_rotations[section] = pbh

        synthesized.append(
            SimAttachmentPoint(
                point_id=point_id,
                section=section,
                key=section,
                point_type="ATTACHMENT",
                name_tag=str(obj.get("msfs_attach_to_node") or obj.name),
                attachment_path=str(obj.get("msfs_attachment_path") or ""),
                attachment_root=str(obj.get("msfs_attachment_root") or ""),
                attach_to_model=str(obj.get("msfs_attach_to_model") or "Interior"),
                attach_to_node=str(obj.get("msfs_attach_to_node") or ""),
                alias=str(obj.get("msfs_alias") or ""),
                attach_scale=float(obj.get("msfs_attach_scale") or 1.0),
                attach_offset_ft=offset_ft,
                attach_pbh_deg=pbh,
            )
        )

    if src_path is not None:
        cfg = MSFSAttachmentsCST.parse_attachments_file(src_path)
        MSFSAttachmentsCST.serialize_and_save(
            config=cfg,
            updated_points=updated_points,
            updated_rotations=updated_rotations,
            new_attachments=synthesized,
            target_path=dest_path,
        )
    else:
        cfg = MSFSAttachmentsCST.build_new_config(attachments=synthesized)
        MSFSAttachmentsCST.serialize_and_save(
            config=cfg,
            target_path=dest_path,
        )
    return True


def export_msfs_package_configs(
    context: bpy.types.Context | None,
    package_root: str,
    clean_base: str,
    *,
    blend_data: BlendData | None = None,
    props: object = None,
) -> tuple[list[str], list[str]]:
    """Exports active asset ``_Config`` collections into ``{package_root}/config/*.cfg``.

    Returns ``(written_filenames, warnings)``.
    """
    if not context:
        return [], []

    bdata = blend_data if blend_data is not None else context.blend_data
    config_dir = os.path.join(package_root, "config")
    try:
        scene = context.scene
    except AttributeError:
        scene = None
    unit_scale = get_scene_unit_scale(scene)
    written: list[str] = []
    warnings: list[str] = []

    jobs = (
        ("flight_model.cfg", _export_flight_model_cfg),
        ("systems.cfg", _export_systems_cfg),
        ("cameras.cfg", _export_cameras_cfg),
        ("attached_objects.cfg", _export_attached_objects_cfg),
    )

    for cfg_name, export_fn in jobs:
        try:
            if export_fn(bdata, config_dir, clean_base, unit_scale, props):
                written.append(cfg_name)
        except (OSError, ValueError, TypeError, AttributeError, LookupError, RuntimeError) as exc:
            msg = f"{cfg_name}: {exc}"
            warnings.append(msg)
            logger.warning("Failed exporting MSFS config '%s': %s", cfg_name, exc)

    return written, warnings
