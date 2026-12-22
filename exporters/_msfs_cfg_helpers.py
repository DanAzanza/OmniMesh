"""Shared evaluated-transform, property-reading, and greenfield synthesis helpers for MSFS CFG export."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import logging
import math
import os
import re
from typing import TYPE_CHECKING, Protocol, cast

try:
    from ..core.io_utils import atomic_write_text, resolve_blender_path
    from ..core.msfs._cst_common import quote_ini_value
    from ..core.msfs.models import AircraftSpatialConfig
    from ..core.msfs.transforms import blender_rotation_to_msfs_pbh, blender_to_msfs, format_coordinate_float
    from ..core.units import get_parent_world_scale
except (ImportError, ValueError):
    from core.io_utils import atomic_write_text, resolve_blender_path
    from core.msfs._cst_common import quote_ini_value
    from core.msfs.models import AircraftSpatialConfig
    from core.msfs.transforms import blender_rotation_to_msfs_pbh, blender_to_msfs, format_coordinate_float
    from core.units import get_parent_world_scale

if TYPE_CHECKING:
    import bpy
    from bpy.types import BlendData
else:
    BlendData = object

logger = logging.getLogger(__name__)

DATUM_POINT_ID = "WEIGHT_AND_BALANCE:reference_datum_position"
CG_POINT_ID = "WEIGHT_AND_BALANCE:empty_weight_CG_position"
EYEPOINT_IDS = ("VIEWS:eyepoint", "CAMERAS:eyepoint")
_DEFAULT_WHEEL_PROPS = ["0.2", "0.6", "1.5", "0.0", "0.0", "0.0", "0.0", "0.5", "2.5", "0.8"]


class MSFSAttachmentsPropsProtocol(Protocol):
    """Structural protocol for attachment configuration path properties."""

    attached_objects_cfg_path: str


class MSFSConfigPathsProtocol(Protocol):
    """Structural protocol for MSFS CFG file path properties."""

    msfs_spatial_cfg_path: str
    msfs_systems_cfg_path: str
    msfs_cameras_cfg_path: str
    msfs_configs: MSFSAttachmentsPropsProtocol | None


@dataclass
class _FlightSynthesisAcc:
    station_lines: list[str]
    contact_lines: list[str]
    fuel_lines: list[str]
    exit_lines: list[str]
    engine_lines: list[str]
    aero_lines: list[str]
    cg_ft: tuple[float, float, float] | None = None
    min_contact_z_ft: float | None = None


def read_opt_float(obj: bpy.types.Object, key: str, default: float) -> float:
    raw = obj.get(key)
    if raw is None or isinstance(raw, bool):
        return default
    try:
        val = float(raw) if isinstance(raw, (int, float, str)) else float(str(raw))
    except (TypeError, ValueError):
        return default
    return val if math.isfinite(val) else default


def read_opt_int(obj: bpy.types.Object, key: str, default: int) -> int:
    raw = obj.get(key)
    if raw is None or isinstance(raw, bool):
        return default
    try:
        fval = float(raw) if isinstance(raw, (int, float, str)) else float(str(raw))
        return int(fval) if math.isfinite(fval) else default
    except (TypeError, ValueError, OverflowError):
        return default


def sanitize_tag_value(val: str) -> str:
    return re.sub(r"[#;\r\n]+", "", val)


def _blend_filepath(bdata: BlendData | None) -> str:
    if bdata is None:
        return ""
    try:
        fp = bdata.filepath
        return fp if isinstance(fp, str) else ""
    except AttributeError:
        return ""


def resolve_cfg_path(props: object, attr: str, fallback_path: str, bdata: BlendData | None = None) -> str | None:
    """Resolves an existing source CFG path from ``props`` (handling ``//``) or falls back."""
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
    if prop_path.startswith("//"):
        prop_path = resolve_blender_path(
            prop_path, blend_filepath=_blend_filepath(bdata), fallback_raw_on_unsaved=False
        )
    if prop_path and os.path.isfile(prop_path):
        return prop_path
    return fallback_path if fallback_path and os.path.isfile(fallback_path) else None


def eval_obj(obj: bpy.types.Object, depsgraph: bpy.types.Depsgraph | None) -> bpy.types.Object:
    if depsgraph is None:
        return obj
    try:
        return obj.evaluated_get(depsgraph)
    except (AttributeError, RuntimeError, ReferenceError):
        return obj


def _vec3_tuple(vec: object) -> tuple[float, float, float]:
    if vec is None:
        return (0.0, 0.0, 0.0)
    if isinstance(vec, (tuple, list)) and len(vec) >= 3:
        return (float(vec[0]), float(vec[1]), float(vec[2]))
    try:
        seq = cast("Sequence[float]", vec)
        return (float(seq[0]), float(seq[1]), float(seq[2]))
    except (TypeError, IndexError, KeyError, AttributeError):
        return (0.0, 0.0, 0.0)


def _read_obj_local_pos(obj: bpy.types.Object) -> tuple[float, float, float]:
    try:
        return _vec3_tuple(obj.location)
    except AttributeError:
        return read_obj_world_pos(obj)


def read_obj_world_pos(
    obj: bpy.types.Object, depsgraph: bpy.types.Depsgraph | None = None
) -> tuple[float, float, float]:
    eff = eval_obj(obj, depsgraph)
    try:
        mw = eff.matrix_world
        if mw is not None:
            return _vec3_tuple(mw.translation)
    except AttributeError:
        return _read_obj_local_pos(eff)
    return _read_obj_local_pos(eff)


def _try_matrix_euler_xyz(eff: bpy.types.Object) -> tuple[float, float, float] | None:
    try:
        mw = eff.matrix_world
        if mw is None:
            return None
        euler_obj = mw.to_euler("XYZ")
        if isinstance(euler_obj[0], (int, float)):
            return (float(euler_obj[0]), float(euler_obj[1]), float(euler_obj[2]))
    except (AttributeError, TypeError, IndexError):
        return None
    return None


def read_obj_euler_xyz(
    obj: bpy.types.Object, depsgraph: bpy.types.Depsgraph | None = None
) -> tuple[float, float, float]:
    """Reads world/evaluated XYZ Euler rotation safely, supporting Quaternion and Euler modes."""
    eff = eval_obj(obj, depsgraph)
    mat_euler = _try_matrix_euler_xyz(eff)
    if mat_euler is not None:
        return mat_euler
    try:
        return _vec3_tuple(eff.rotation_euler)
    except AttributeError:
        return (0.0, 0.0, 0.0)


def _parent_type(obj: bpy.types.Object) -> str:
    try:
        return str(obj.parent_type)
    except AttributeError:
        return "OBJECT"


def _world_delta_bu(obj: bpy.types.Object, ref_obj: bpy.types.Object) -> tuple[float, float, float]:
    obj_pos = read_obj_world_pos(obj)
    ref_pos = read_obj_world_pos(ref_obj)
    return (obj_pos[0] - ref_pos[0], obj_pos[1] - ref_pos[1], obj_pos[2] - ref_pos[2])


def _try_matrix_relative_pos(
    eff_obj: bpy.types.Object,
    eff_ref: bpy.types.Object,
) -> tuple[float, float, float] | None:
    try:
        ref_mw = eff_ref.matrix_world
        obj_mw = eff_obj.matrix_world
        if ref_mw is None or obj_mw is None:
            return None
        rel_trans = (ref_mw.inverted() @ obj_mw).translation
        rx, ry, rz = rel_trans[0], rel_trans[1], rel_trans[2]
        if any(isinstance(c, bool) or not isinstance(c, (int, float)) for c in (rx, ry, rz)):
            return None
        return (float(rx), float(ry), float(rz))
    except (AttributeError, ValueError, TypeError, IndexError):
        return None


def relative_pos_bu(
    obj: bpy.types.Object,
    ref_obj: bpy.types.Object | None,
    depsgraph: bpy.types.Depsgraph | None = None,
) -> tuple[float, float, float]:
    """Computes ``obj`` position relative to ``ref_obj`` in unscaled Blender scene units."""
    if ref_obj is None:
        return read_obj_world_pos(obj, depsgraph)
    eff_obj = eval_obj(obj, depsgraph)
    eff_ref = eval_obj(ref_obj, depsgraph)
    psx, psy, psz = get_parent_world_scale(eff_ref)
    mat_rel = _try_matrix_relative_pos(eff_obj, eff_ref)
    if mat_rel is not None:
        return (mat_rel[0] * psx, mat_rel[1] * psy, mat_rel[2] * psz)
    if obj.parent == ref_obj and _parent_type(obj) != "BONE":
        lx, ly, lz = _read_obj_local_pos(eff_obj)
        return (lx * psx, ly * psy, lz * psz)
    return _world_delta_bu(eff_obj, eff_ref)


def light_rel_pos_bu(
    obj: bpy.types.Object,
    datum_empty: bpy.types.Object | None,
    depsgraph: bpy.types.Depsgraph | None = None,
) -> tuple[float, float, float]:
    if obj.parent is not None and _parent_type(obj) != "BONE":
        return relative_pos_bu(obj, obj.parent, depsgraph)
    return relative_pos_bu(obj, datum_empty, depsgraph)


def _append_cfg_role_children(
    cfg_col: bpy.types.Collection | None,
    role: str,
    suffix: str,
    matched_cols: list[bpy.types.Collection],
) -> None:
    if cfg_col is None or cfg_col.children is None:
        return
    for child in cfg_col.children:
        if (child.get("_omnimesh_role") == role or child.name.endswith(f"_{suffix}")) and child not in matched_cols:
            matched_cols.append(child)


def collect_role_objects(
    bdata: BlendData | None,
    clean_base: str,
    role: str,
    suffix: str,
    *,
    include_interior: bool = False,
) -> list[bpy.types.Object]:
    """Collects objects belonging to a model's ``_Config`` role collections."""
    if bdata is None or bdata.collections is None:
        return []
    stems = [clean_base, f"{clean_base}_Interior"] if include_interior else [clean_base]
    matched_cols: list[bpy.types.Collection] = []
    for stem in stems:
        direct_col = cast("bpy.types.Collection | None", bdata.collections.get(f"{stem}_{suffix}"))
        if direct_col is not None and direct_col not in matched_cols:
            matched_cols.append(direct_col)
        cfg_col = cast("bpy.types.Collection | None", bdata.collections.get(f"{stem}_Config"))
        _append_cfg_role_children(cfg_col, role, suffix, matched_cols)
    return list(dict.fromkeys(obj for col in matched_cols for obj in col.objects if obj is not None))


def find_datum_empty(spatial_objs: Sequence[bpy.types.Object], clean_base: str) -> bpy.types.Object | None:
    datum_names = ("Datum", "MSFS_Datum", f"{clean_base}_Datum")
    for obj in spatial_objs:
        if obj.get("msfs_id") == DATUM_POINT_ID or obj.get("msfs_type") == "DATUM" or obj.name in datum_names:
            return obj
    return None


def is_datum_obj(obj: bpy.types.Object, datum_empty: bpy.types.Object | None) -> bool:
    return obj == datum_empty or obj.get("msfs_id") == DATUM_POINT_ID or obj.get("msfs_type") == "DATUM"


def is_eyepoint_obj(obj: bpy.types.Object) -> bool:
    m_id = str(obj.get("msfs_id", "") or "")
    m_type = str(obj.get("msfs_type", "") or "")
    return m_id in EYEPOINT_IDS or m_type == "EYEPOINT" or (obj.type != "CAMERA" and obj.name.endswith("Eyepoint"))


def extract_light_data_type(obj: bpy.types.Object) -> str:
    if obj.type != "LIGHT" or obj.data is None:
        return ""
    try:
        return str(cast("bpy.types.Light", obj.data).type)
    except AttributeError:
        return ""


def extract_camera_lens(obj: bpy.types.Object) -> float:
    if obj.type != "CAMERA" or obj.data is None:
        return 35.0
    try:
        lens_val = cast("bpy.types.Camera", obj.data).lens
        return float(lens_val) if isinstance(lens_val, (int, float)) else 35.0
    except AttributeError:
        return 35.0


def first_prop_str(obj: bpy.types.Object, keys: tuple[str, ...], default: str) -> str:
    for key in keys:
        val = obj.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return default


def format_triple(vals: tuple[float, float, float], sep: str = ", ") -> str:
    return sep.join(format_coordinate_float(v) for v in vals)


def resolve_spatial_point_id(obj: bpy.types.Object, cfg: AircraftSpatialConfig) -> str:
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
    return f"{m_sec}:{m_key}" if (m_sec and m_key) else ""


def _classify_flight_marker(
    obj: bpy.types.Object, rel_ft: tuple[float, float, float], acc: _FlightSynthesisAcc
) -> None:
    m_id = str(obj.get("msfs_id", "") or "")
    m_sec = str(obj.get("msfs_section", "") or "").upper()
    m_type = str(obj.get("msfs_type", "") or "").upper()
    m_key = str(obj.get("msfs_key", "") or "")

    if m_id == CG_POINT_ID or m_type == "CG":
        acc.cg_ft = rel_ft
    elif m_type == "PAYLOAD_STATION" or m_key.lower().startswith("station_load."):
        key = m_key if m_key.lower().startswith("station_load.") else f"station_load.{len(acc.station_lines)}"
        weight = read_opt_float(obj, "msfs_weight_lbs", 170.0)
        st_name = quote_ini_value(str(obj.get("msfs_station_name", obj.name) or obj.name))
        st_type = read_opt_int(obj, "msfs_station_type", 0)
        acc.station_lines.append(
            f"{key} = {format_coordinate_float(weight)}, {format_triple(rel_ft)}, {st_name}, {st_type}"
        )
    elif m_type == "FUEL_TANK" or m_sec == "FUEL":
        key = m_key or re.sub(r"[^\w]", "_", obj.name)
        acc.fuel_lines.append(f"{key} = {format_triple(rel_ft)}, 25.0, 0.0")
    elif m_type == "EXIT" or m_sec == "EXITS":
        key = m_key if m_key.lower().startswith("exit.") else f"exit.{len(acc.exit_lines)}"
        open_rate = read_opt_float(obj, "msfs_open_rate", 0.5)
        exit_type = read_opt_int(obj, "msfs_exit_type", 0)
        acc.exit_lines.append(f"{key} = {format_coordinate_float(open_rate)}, {format_triple(rel_ft)}, {exit_type}")
    elif m_type == "ENGINE" or m_sec == "GENERALENGINEDATA":
        eng_idx = read_opt_int(obj, "msfs_engine_index", len(acc.engine_lines))
        key = m_key if m_key.lower().startswith("engine.") else f"Engine.{eng_idx}"
        acc.engine_lines.append(f"{key} = {format_triple(rel_ft)}")
    elif m_type == "AERO" or m_sec == "AERODYNAMICS":
        key = m_key or re.sub(r"[^\w]", "_", obj.name)
        acc.aero_lines.append(f"{key} = {format_triple(rel_ft)}")
    else:
        key = m_key if m_key.lower().startswith("point.") else f"point.{len(acc.contact_lines)}"
        pt_class = read_opt_int(obj, "msfs_class", read_opt_int(obj, "msfs_point_class", 1))
        raw_props = obj.get("msfs_raw_properties")
        extra_props = [str(p) for p in raw_props] if isinstance(raw_props, (list, tuple)) else []
        if extra_props:
            tail = extra_props[1:] if (len(extra_props) >= 2 and extra_props[0] == str(pt_class)) else extra_props
        else:
            tail = _DEFAULT_WHEEL_PROPS
        acc.contact_lines.append(f"{key} = {pt_class}, {format_triple(rel_ft)}, {', '.join(tail)}")
        acc.min_contact_z_ft = rel_ft[2] if acc.min_contact_z_ft is None else min(acc.min_contact_z_ft, rel_ft[2])


def synthesize_flight_model_cfg(
    dest_path: str,
    datum_ft: tuple[float, float, float],
    spatial_objs: Sequence[bpy.types.Object],
    datum_empty: bpy.types.Object | None,
    unit_scale: float,
    depsgraph: bpy.types.Depsgraph | None = None,
) -> None:
    """Synthesizes a minimal valid MSFS 2024 ``flight_model.cfg`` from Blender markers."""
    acc = _FlightSynthesisAcc([], [], [], [], [], [])
    for obj in spatial_objs:
        if is_datum_obj(obj, datum_empty):
            continue
        wp = read_obj_world_pos(obj, depsgraph)
        rel_ft = blender_to_msfs(wp[0], wp[1], wp[2], datum_ft, unit_scale=unit_scale)
        _classify_flight_marker(obj, rel_ft, acc)

    cg_ft = acc.cg_ft or (0.0, 0.0, 0.0)
    static_cg_z = max(0.0, -(acc.min_contact_z_ft - cg_ft[2])) if acc.min_contact_z_ft is not None else 0.0
    lines: list[str] = [
        "[VERSION]",
        "major = 1",
        "minor = 0",
        "",
        "[WEIGHT_AND_BALANCE]",
        f"reference_datum_position = {format_triple(datum_ft)}",
        f"empty_weight_CG_position = {format_triple(cg_ft)}",
        *acc.station_lines,
        "",
        "[CONTACT_POINTS]",
        *acc.contact_lines,
        f"static_cg_height = {format_coordinate_float(static_cg_z)}",
        "",
        "[FUEL]",
        *acc.fuel_lines,
        "",
        "[EXITS]",
        f"number_of_exits = {len(acc.exit_lines)}",
        *acc.exit_lines,
        "",
    ]
    if acc.engine_lines:
        lines.extend(["[GENERALENGINEDATA]", *acc.engine_lines, ""])
    if acc.aero_lines:
        lines.extend(["[AERODYNAMICS]", *acc.aero_lines, ""])
    atomic_write_text(
        dest_path,
        "\r\n".join(lines),
        encoding="utf-8",
        newline="",
        prefix="omnimesh_flight_model_",
        sync=True,
        create_parents=True,
    )


def light_rotation_pbh(
    obj: bpy.types.Object, depsgraph: bpy.types.Depsgraph | None = None
) -> tuple[float, float, float]:
    """Returns MSFS ``(pitch, bank, heading)`` for SPOT lights or zeroed tuple for others."""
    if extract_light_data_type(obj) != "SPOT":
        return (0.0, 0.0, 0.0)
    return blender_rotation_to_msfs_pbh(*read_obj_euler_xyz(obj, depsgraph))


def synthesize_systems_cfg(
    dest_path: str,
    light_objs: Sequence[bpy.types.Object],
    datum_empty: bpy.types.Object | None,
    unit_scale: float,
    depsgraph: bpy.types.Depsgraph | None = None,
) -> None:
    """Synthesizes a greenfield MSFS 2024 ``systems.cfg`` from Blender light markers."""
    lines = ["[VERSION]", "major = 1", "minor = 0", "", "[LIGHTS]"]
    for idx, obj in enumerate(light_objs):
        rel_pos = light_rel_pos_bu(obj, datum_empty, depsgraph)
        coords_ft = blender_to_msfs(rel_pos[0], rel_pos[1], rel_pos[2], unit_scale=unit_scale)
        rot_pbh = light_rotation_pbh(obj, depsgraph)
        light_type = read_opt_int(obj, "msfs_light_type", 3)
        light_idx = read_opt_int(obj, "msfs_light_index", idx)
        em_mesh = sanitize_tag_value(str(obj.get("msfs_em_mesh", "") or ""))
        effect_file = sanitize_tag_value(str(obj.get("msfs_effect_file", "") or ""))
        tags = (
            f"Type:{light_type}#Index:{light_idx}"
            f"#LocalPosition:{format_triple(coords_ft, ',')}"
            f"#LocalRotation:{format_triple(rot_pbh, ',')}"
        )
        if em_mesh:
            tags += f"#EmMesh:{em_mesh}"
        if effect_file:
            tags += f"#EffectFile:{effect_file}"
        lines.append(f"lightdef.{idx} = {tags}")

    lines.append("")
    atomic_write_text(
        dest_path,
        "\r\n".join(lines),
        encoding="utf-8",
        newline="",
        prefix="omnimesh_systems_",
        sync=True,
        create_parents=True,
    )


def acquire_updated_depsgraph(context: bpy.types.Context) -> bpy.types.Depsgraph | None:
    try:
        vl = context.view_layer
        if vl is not None:
            vl.update()
    except (AttributeError, RuntimeError, ReferenceError):
        return None
    try:
        return context.evaluated_depsgraph_get()
    except (AttributeError, RuntimeError, ReferenceError):
        return None
