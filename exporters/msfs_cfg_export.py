"""Automatic MSFS 2024 CFG Package Export Subsystem.

Serializes active asset ``_Config`` collections (``_Spatial``, ``_Lights``,
``_Cameras``, ``_Attachments``) into ``{package_root}/config/*.cfg`` during
``MSFSExporter.export_project_package()``. Supports both lossless roundtrip
updates of existing source ``.cfg`` files and greenfield synthesis from
Vehicle Configurator markers.
"""

from __future__ import annotations

from collections.abc import Sequence
import logging
import os
from typing import TYPE_CHECKING
import uuid

try:
    from ..core.msfs.attachments_cst import (
        MSFSAttachmentsCST,
        attachment_identity_key,
        build_unclaimed_attachment_identities,
    )
    from ..core.msfs.cst_parser import MSFSCSTParser
    from ..core.msfs.models import CameraConfigFile, CameraDefinition, SimAttachmentPoint
    from ..core.msfs.transforms import (
        blender_empty_rotation_to_msfs_pbh,
        blender_focal_length_to_msfs_zoom,
        blender_rotation_to_msfs_pbh,
        blender_to_msfs,
    )
    from ..core.units import get_scene_unit_scale, vec_bu_to_meters
except (ImportError, ValueError):
    from core.msfs.attachments_cst import (
        MSFSAttachmentsCST,
        attachment_identity_key,
        build_unclaimed_attachment_identities,
    )
    from core.msfs.cst_parser import MSFSCSTParser
    from core.msfs.models import CameraConfigFile, CameraDefinition, SimAttachmentPoint
    from core.msfs.transforms import (
        blender_empty_rotation_to_msfs_pbh,
        blender_focal_length_to_msfs_zoom,
        blender_rotation_to_msfs_pbh,
        blender_to_msfs,
    )
    from core.units import get_scene_unit_scale, vec_bu_to_meters

from ._msfs_cfg_helpers import (
    DATUM_POINT_ID,
    acquire_updated_depsgraph,
    collect_role_objects,
    extract_camera_lens,
    find_datum_empty,
    first_prop_str,
    format_triple,
    is_datum_obj,
    is_eyepoint_obj,
    light_rel_pos_bu,
    light_rotation_pbh,
    read_obj_euler_xyz,
    read_obj_world_pos,
    read_opt_float,
    relative_pos_bu,
    resolve_cfg_path,
    resolve_spatial_point_id,
    synthesize_flight_model_cfg,
    synthesize_systems_cfg,
)

if TYPE_CHECKING:
    import bpy
    from bpy.types import BlendData
else:
    BlendData = object

logger = logging.getLogger(__name__)


def _export_flight_model_cfg(
    bdata: BlendData | None,
    config_dir: str,
    clean_base: str,
    unit_scale: float,
    props: object,
    depsgraph: bpy.types.Depsgraph | None = None,
) -> bool:
    """Exports ``{clean_base}_Spatial`` markers into ``{config_dir}/flight_model.cfg``."""
    spatial_objs = collect_role_objects(bdata, clean_base, "SPATIAL", "Spatial")
    if not spatial_objs:
        return False

    dest_path = os.path.join(config_dir, "flight_model.cfg")
    src_path = resolve_cfg_path(props, "msfs_spatial_cfg_path", dest_path, bdata=bdata)
    datum_empty = find_datum_empty(spatial_objs, clean_base)

    if src_path is not None:
        cfg = MSFSCSTParser.parse_file(src_path)
        active_datum = (
            blender_to_msfs(*read_obj_world_pos(datum_empty, depsgraph), unit_scale=unit_scale)
            if datum_empty is not None
            else cfg.reference_datum_ft
        )
        updated_coords: dict[str, tuple[float, float, float]] = {}
        if datum_empty is not None:
            updated_coords[DATUM_POINT_ID] = active_datum
        for obj in spatial_objs:
            if is_datum_obj(obj, datum_empty):
                continue
            point_id = resolve_spatial_point_id(obj, cfg)
            if point_id and point_id != DATUM_POINT_ID:
                wp = read_obj_world_pos(obj, depsgraph)
                updated_coords[point_id] = blender_to_msfs(wp[0], wp[1], wp[2], active_datum, unit_scale=unit_scale)
        if not updated_coords:
            return False
        MSFSCSTParser.serialize_and_save(cfg, updated_coords, target_path=dest_path)
        return True

    active_datum = (
        blender_to_msfs(*read_obj_world_pos(datum_empty, depsgraph), unit_scale=unit_scale)
        if datum_empty is not None
        else (0.0, 0.0, 0.0)
    )
    synthesize_flight_model_cfg(dest_path, active_datum, spatial_objs, datum_empty, unit_scale, depsgraph)
    return True


def _export_systems_cfg(
    bdata: BlendData | None,
    config_dir: str,
    clean_base: str,
    unit_scale: float,
    props: object,
    depsgraph: bpy.types.Depsgraph | None = None,
) -> bool:
    """Exports ``{clean_base}_Lights`` markers into ``{config_dir}/systems.cfg``."""
    light_objs = collect_role_objects(bdata, clean_base, "LIGHTS", "Lights", include_interior=True)
    if not light_objs:
        return False

    spatial_objs = collect_role_objects(bdata, clean_base, "SPATIAL", "Spatial")
    datum_empty = find_datum_empty(spatial_objs, clean_base)
    dest_path = os.path.join(config_dir, "systems.cfg")
    src_path = resolve_cfg_path(props, "msfs_systems_cfg_path", dest_path, bdata=bdata)
    if src_path is None:
        synthesize_systems_cfg(dest_path, light_objs, datum_empty, unit_scale, depsgraph)
        return True

    cfg = MSFSCSTParser.parse_file(src_path)
    updated_coords: dict[str, tuple[float, float, float]] = {}
    updated_rotations: dict[str, tuple[float, float, float]] = {}
    for obj in light_objs:
        point_id = str(obj.get("msfs_id", "") or "")
        if not point_id.startswith("LIGHTS:"):
            continue
        rel_pos = light_rel_pos_bu(obj, datum_empty, depsgraph)
        updated_coords[point_id] = blender_to_msfs(rel_pos[0], rel_pos[1], rel_pos[2], unit_scale=unit_scale)
        updated_rotations[point_id] = light_rotation_pbh(obj, depsgraph)
    if not updated_coords:
        return False
    MSFSCSTParser.serialize_and_save(
        cfg, updated_points=updated_coords, updated_rotations=updated_rotations, target_path=dest_path
    )
    return True


def _extract_camera_pose(
    obj: bpy.types.Object,
    eye_empty: bpy.types.Object | None,
    datum_empty: bpy.types.Object | None,
    unit_scale: float,
    depsgraph: bpy.types.Depsgraph | None = None,
) -> tuple[str, tuple[float, float, float], tuple[float, float, float], float]:
    origin = first_prop_str(obj, ("msfs_camera_origin", "msfs_origin"), "Virtual Cockpit")
    ref_obj = eye_empty if (origin.lower() == "virtual cockpit" and eye_empty is not None) else datum_empty
    px_m, py_m, pz_m = vec_bu_to_meters(relative_pos_bu(obj, ref_obj, depsgraph), unit_scale)
    euler = read_obj_euler_xyz(obj, depsgraph)
    return (
        origin,
        (px_m, pz_m, py_m),
        blender_rotation_to_msfs_pbh(*euler),
        blender_focal_length_to_msfs_zoom(extract_camera_lens(obj)),
    )


def _match_camera_def(cameras: Sequence[CameraDefinition], guid: str, idx: object) -> CameraDefinition | None:
    if guid:
        for cam in cameras:
            if cam.guid == guid:
                return cam
    if idx is not None and not isinstance(idx, bool):
        for cam in cameras:
            if cam.index == idx:
                return cam
    return None


def _build_camera_definition(
    obj: bpy.types.Object,
    seq_idx: int,
    origin: str,
    xyz_m: tuple[float, float, float],
    pbh: tuple[float, float, float],
    zoom: float,
) -> CameraDefinition:
    return CameraDefinition(
        index=seq_idx,
        title=first_prop_str(obj, ("msfs_camera_title", "msfs_title"), obj.name),
        guid=first_prop_str(obj, ("msfs_camera_guid", "msfs_guid"), f"{{{str(uuid.uuid4()).upper()}}}"),
        origin=origin,
        category=first_prop_str(obj, ("msfs_camera_category", "msfs_category"), "Cockpit"),
        subcategory=first_prop_str(obj, ("msfs_camera_subcategory", "msfs_subcategory"), "Pilot"),
        initial_xyz_m=xyz_m,
        initial_pbh_deg=pbh,
        initial_zoom=zoom,
    )


def _write_greenfield_cameras_cfg(
    camera_entries: Sequence[bpy.types.Object],
    eye_empty: bpy.types.Object | None,
    datum_empty: bpy.types.Object | None,
    eyepoint_ft: tuple[float, float, float] | None,
    unit_scale: float,
    depsgraph: bpy.types.Depsgraph | None,
    dest_path: str,
) -> None:
    nl = "\r\n"
    eye_val = eyepoint_ft or (0.0, 0.0, 0.0)
    preamble = [
        f"[VERSION]{nl}",
        f"major = 1{nl}",
        f"minor = 0{nl}",
        nl,
        f"[VIEWS]{nl}",
        f"eyepoint = {format_triple(eye_val)}{nl}",
        nl,
    ]
    defs = [
        _build_camera_definition(obj, i, *_extract_camera_pose(obj, eye_empty, datum_empty, unit_scale, depsgraph))
        for i, obj in enumerate(camera_entries)
    ]
    cam_cfg = CameraConfigFile(eyepoint_ft=eye_val, preamble_lines=preamble, cameras=defs, line_ending=nl)
    MSFSCSTParser.serialize_and_save_cameras(config=cam_cfg, target_path=dest_path)


def _export_cameras_cfg(
    bdata: BlendData | None,
    config_dir: str,
    clean_base: str,
    unit_scale: float,
    props: object,
    depsgraph: bpy.types.Depsgraph | None = None,
) -> bool:
    """Exports ``{clean_base}_Cameras`` markers into ``{config_dir}/cameras.cfg``."""
    cam_objs = collect_role_objects(bdata, clean_base, "CAMERAS", "Cameras", include_interior=True)
    if not cam_objs:
        return False

    spatial_objs = collect_role_objects(bdata, clean_base, "SPATIAL", "Spatial")
    datum_empty = find_datum_empty(spatial_objs, clean_base)
    eye_empty = next((o for o in cam_objs if is_eyepoint_obj(o)), None)
    eyepoint_ft: tuple[float, float, float] | None = None
    if eye_empty is not None:
        eye_bu = relative_pos_bu(eye_empty, datum_empty, depsgraph)
        eyepoint_ft = blender_to_msfs(eye_bu[0], eye_bu[1], eye_bu[2], unit_scale=unit_scale)

    dest_path = os.path.join(config_dir, "cameras.cfg")
    src_path = resolve_cfg_path(props, "msfs_cameras_cfg_path", dest_path, bdata=bdata)
    camera_entries = [o for o in cam_objs if o != eye_empty]
    if src_path is None:
        _write_greenfield_cameras_cfg(
            camera_entries, eye_empty, datum_empty, eyepoint_ft, unit_scale, depsgraph, dest_path
        )
        return True

    cam_cfg = MSFSCSTParser.parse_cameras_file(src_path)
    updated_cams: dict[str, CameraDefinition] = {}
    for obj in camera_entries:
        guid = first_prop_str(obj, ("msfs_camera_guid", "msfs_guid"), "")
        idx = obj.get("msfs_camera_index")
        origin, initial_xyz_m, pbh, zoom = _extract_camera_pose(obj, eye_empty, datum_empty, unit_scale, depsgraph)
        match_def = _match_camera_def(cam_cfg.cameras, guid, idx)
        if match_def is not None:
            match_def.initial_xyz_m = initial_xyz_m
            match_def.initial_pbh_deg = pbh
            match_def.initial_zoom = zoom
            updated_cams[match_def.guid or match_def.title or f"Camera_{match_def.index}"] = match_def
        elif obj.type == "CAMERA":
            cam_cfg.cameras.append(
                _build_camera_definition(obj, len(cam_cfg.cameras), origin, initial_xyz_m, pbh, zoom)
            )

    MSFSCSTParser.serialize_and_save_cameras(
        config=cam_cfg, updated_cameras=updated_cams, updated_eyepoint_ft=eyepoint_ft, target_path=dest_path
    )
    return True


def _build_sim_attachment(
    idx: int,
    obj: bpy.types.Object,
    *,
    has_cfg: bool,
    unit_scale: float,
    depsgraph: bpy.types.Depsgraph | None,
) -> tuple[str, str, tuple[float, float, float], tuple[float, float, float], SimAttachmentPoint]:
    raw_section = str(obj.get("msfs_section", "") or "").strip()
    section = raw_section if raw_section else ("" if has_cfg else f"sim_attachment.{idx}")
    point_id = str(obj.get("msfs_id") or (f"ATTACHMENTS:{section}" if section else ""))
    local_bu = relative_pos_bu(obj, obj.parent, depsgraph)
    offset_ft = blender_to_msfs(local_bu[0], local_bu[1], local_bu[2], unit_scale=unit_scale)
    pbh = blender_empty_rotation_to_msfs_pbh(*read_obj_euler_xyz(obj, depsgraph))
    entry = SimAttachmentPoint(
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
        attach_scale=read_opt_float(obj, "msfs_attach_scale", 1.0),
        attach_offset_ft=offset_ft,
        attach_pbh_deg=pbh,
    )
    return point_id, section, offset_ft, pbh, entry


def _export_attached_objects_cfg(
    bdata: BlendData | None,
    config_dir: str,
    clean_base: str,
    unit_scale: float,
    props: object,
    depsgraph: bpy.types.Depsgraph | None = None,
) -> bool:
    """Exports ``{clean_base}_Attachments`` empties into ``{config_dir}/attached_objects.cfg``."""
    raw_objs = collect_role_objects(bdata, clean_base, "ATTACHMENTS", "Attachments", include_interior=True)
    att_objs = [o for o in raw_objs if o.get("msfs_type") == "ATTACHMENT"]
    if not att_objs:
        return False

    dest_path = os.path.join(config_dir, "attached_objects.cfg")
    src_path = resolve_cfg_path(props, "attached_objects_cfg_path", dest_path, bdata=bdata)
    cfg = MSFSAttachmentsCST.parse_attachments_file(src_path) if src_path is not None else None

    explicit_secs = {
        str(o.get("msfs_section", "") or "").strip().lower()
        for o in att_objs
        if str(o.get("msfs_section", "") or "").strip()
    }
    unclaimed_by_identity = (
        build_unclaimed_attachment_identities(cfg.attachments, explicit_secs) if cfg is not None else {}
    )
    updated_points: dict[str, tuple[float, float, float]] = {}
    updated_rotations: dict[str, tuple[float, float, float]] = {}
    synthesized: list[SimAttachmentPoint] = []
    for idx, obj in enumerate(att_objs):
        point_id, section, offset_ft, pbh, entry = _build_sim_attachment(
            idx, obj, has_cfg=cfg is not None, unit_scale=unit_scale, depsgraph=depsgraph
        )
        if cfg is not None and not section:
            ident = attachment_identity_key(entry)
            bucket = unclaimed_by_identity.get(ident) if ident is not None else None
            if bucket:
                matched_sec = bucket.pop(0)
                section = matched_sec
                point_id = f"ATTACHMENTS:{matched_sec}"
                entry.section = matched_sec
                entry.key = matched_sec
                entry.point_id = point_id
        if point_id:
            updated_points[point_id] = offset_ft
            updated_rotations[point_id] = pbh
        if section:
            updated_points[section] = offset_ft
            updated_rotations[section] = pbh
        synthesized.append(entry)

    if cfg is not None:
        MSFSAttachmentsCST.serialize_and_save(
            config=cfg,
            updated_points=updated_points,
            updated_rotations=updated_rotations,
            new_attachments=synthesized,
            target_path=dest_path,
        )
        return True
    new_cfg = MSFSAttachmentsCST.build_new_config(attachments=synthesized)
    MSFSAttachmentsCST.serialize_and_save(config=new_cfg, target_path=dest_path)
    return True


def export_msfs_package_configs(
    context: bpy.types.Context | None,
    package_root: str,
    clean_base: str,
    *,
    blend_data: BlendData | None = None,
    props: object = None,
) -> tuple[list[str], list[str]]:
    """Exports active asset ``_Config`` collections into ``{package_root}/config/*.cfg``."""
    if context is None:
        return [], []

    bdata = blend_data if blend_data is not None else context.blend_data
    config_dir = os.path.join(package_root, "config")
    try:
        scene = context.scene
    except AttributeError:
        scene = None
    unit_scale = get_scene_unit_scale(scene)
    depsgraph = acquire_updated_depsgraph(context)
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
            if export_fn(bdata, config_dir, clean_base, unit_scale, props, depsgraph):
                written.append(cfg_name)
        except (OSError, ValueError, TypeError, AttributeError, LookupError, RuntimeError) as exc:
            warnings.append(f"{cfg_name}: {exc}")
            logger.warning("Failed exporting MSFS config '%s': %s", cfg_name, exc)

    return written, warnings
