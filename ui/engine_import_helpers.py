"""
OmniMesh Engine Project Import Helpers.
Encapsulates sub-parsers for MSFS 2024 spatial markers, aviation lighting, cockpit cameras, and attached objects.
"""

from __future__ import annotations

import logging
import os
import re
from typing import TYPE_CHECKING, Any, Literal, Optional

if TYPE_CHECKING:
    import bpy
else:
    try:
        import bpy
    except ImportError:
        bpy = None

try:
    from ..core.msfs.camera_cst import parse_cameras_file
    from ..core.msfs.cst_parser import parse_file
    from ..core.msfs.transforms import (
        msfs_pbh_to_blender_rotation,
        msfs_to_blender,
        msfs_zoom_to_blender_focal_length,
    )
    from ..core.units import get_scene_unit_scale, vec_meters_to_bu
    from .utils import get_or_create_engine_import_collection
except (ImportError, ValueError):
    from core.msfs.camera_cst import parse_cameras_file
    from core.msfs.cst_parser import parse_file
    from core.msfs.transforms import (
        msfs_pbh_to_blender_rotation,
        msfs_to_blender,
        msfs_zoom_to_blender_focal_length,
    )
    from core.units import get_scene_unit_scale, vec_meters_to_bu
    from ui.utils import get_or_create_engine_import_collection

logger = logging.getLogger(__name__)

_EmptyDrawType = Literal["PLAIN_AXES", "CIRCLE", "SINGLE_ARROW", "CUBE", "SPHERE", "CONE"]
_CONTACT_CLASS_STYLES: dict[int, tuple[_EmptyDrawType, float, str]] = {
    1: ("CIRCLE", 0.35, "Point"),
    2: ("PLAIN_AXES", 0.2, "Scrape"),
    3: ("SINGLE_ARROW", 0.3, "Skid"),
    4: ("CUBE", 0.35, "Float"),
    5: ("SPHERE", 0.35, "WaterRudder"),
}


def _safe_update_view_layer(context: Any) -> None:
    vl = getattr(context, "view_layer", None)
    if vl is not None and hasattr(vl, "update"):
        vl.update()


def _resolve_spatial_marker_style(point: Any) -> tuple[_EmptyDrawType, float, str]:
    suffix = point.key.split(".")[-1]
    if point.point_type == "CONTACT_POINT":
        style = _CONTACT_CLASS_STYLES.get(point.point_class)
        if style is None:
            return "PLAIN_AXES", 0.25, f"ContactPoint_{suffix}"
        d_type, d_size, prefix = style
        tag = point.name_tag or ("Wheel" if point.point_class == 1 else suffix)
        name = f"Point_{suffix}_{tag}" if point.point_class == 1 else f"{prefix}_{tag}"
        return d_type, d_size, name
    if point.point_type == "FUEL_TANK":
        return "SPHERE", 0.3, f"Fuel_{point.name_tag or 'Tank'}"
    if point.point_type == "ENGINE":
        return "CONE", 0.4, f"Engine_{suffix}"
    if point.point_type == "PAYLOAD_STATION":
        return "CUBE", 0.25, f"Payload_{point.name_tag or f'Station_{suffix}'}"
    return "PLAIN_AXES", 0.25, f"Point_{point.key.replace('.', '_')}"


def _ensure_datum_empty(spatial_col: Any, asset_name: str, datum_coords: tuple[float, float, float]) -> Any:
    datum_empty = next(
        (o for o in spatial_col.objects if o.get("msfs_id") == "WEIGHT_AND_BALANCE:reference_datum_position"),
        None,
    )
    if datum_empty is None:
        d_name = "Datum" if "Datum" not in bpy.data.objects else f"{asset_name}_Datum"
        datum_empty = bpy.data.objects.new(d_name, None)
        spatial_col.objects.link(datum_empty)
    datum_empty.location = datum_coords
    datum_empty.empty_display_type = "PLAIN_AXES"
    datum_empty.empty_display_size = 0.5
    datum_empty["msfs_id"] = "WEIGHT_AND_BALANCE:reference_datum_position"
    return datum_empty


def import_spatial_points(
    context: Any,
    manifest: Any,
    asset_name: str,
    props: Any,
) -> tuple[int, Optional[Any]]:
    """Parses flight_model.cfg and creates datum and spatial locator empties."""
    if not manifest.flight_model_cfg_path or not os.path.isfile(manifest.flight_model_cfg_path):
        return 0, None
    bdata = bpy.data if bpy is not None else None
    spatial_col = get_or_create_engine_import_collection(context, asset_name, "SPATIAL")
    if bdata is None or not spatial_col:
        return 0, None

    spatial_count = 0
    datum_empty: Optional[Any] = None
    try:
        unit_scale = get_scene_unit_scale(getattr(context, "scene", None))
        cfg = parse_file(manifest.flight_model_cfg_path)
        datum_pt = next((p for p in cfg.points if p.point_type == "DATUM"), None)
        datum_coords = vec_meters_to_bu(datum_pt.coords_blender_m, unit_scale) if datum_pt else (0.0, 0.0, 0.0)
        datum_empty = _ensure_datum_empty(spatial_col, asset_name, datum_coords)
        _safe_update_view_layer(context)

        for point in cfg.points:
            if point.point_type == "DATUM":
                continue
            display_type, display_size, empty_name = _resolve_spatial_marker_style(point)
            p_empty = next(
                (o for o in spatial_col.objects if o.get("msfs_id") in (point.point_id, point.key)),
                None,
            )
            if p_empty is None:
                clean_name = re.sub(r"[^\w]", "_", empty_name).strip("_")
                p_empty = bdata.objects.new(clean_name, None)
                spatial_col.objects.link(p_empty)
            p_empty.empty_display_type = display_type
            p_empty.empty_display_size = display_size
            p_empty["msfs_id"] = point.point_id
            p_empty["msfs_section"] = point.section
            p_empty["msfs_key"] = point.key
            p_empty["msfs_type"] = point.point_type
            p_empty["msfs_class"] = point.point_class
            p_empty["msfs_tag"] = point.name_tag
            p_empty.parent = datum_empty
            p_empty.location = msfs_to_blender(*point.coords_msfs_rel_ft, unit_scale=unit_scale)
            spatial_count += 1

        if props is not None:
            props.msfs_spatial_cfg_path = str(manifest.flight_model_cfg_path)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError) as exc:
        logger.warning("Error ingesting spatial points: %s", exc)
    return spatial_count, datum_empty


def _has_interior_asset(manifest: Any, asset_name: str) -> bool:
    if manifest.interior_model is not None:
        return True
    colls = getattr(bpy.data, "collections", None)
    if colls is None:
        return False
    return f"{asset_name}_Interior" in colls or colls.get(f"{asset_name}_Interior_LOD0") is not None


def import_lighting_points(
    context: Any,
    manifest: Any,
    asset_name: str,
    datum_empty: Optional[Any],
    props: Any,
) -> int:
    """Parses systems.cfg and creates aviation light sources."""
    if not manifest.systems_cfg_path or not os.path.isfile(manifest.systems_cfg_path):
        return 0
    bdata = bpy.data if bpy is not None else None
    lights_col = get_or_create_engine_import_collection(context, asset_name, "LIGHTS")
    if bdata is None or not lights_col:
        return 0

    has_interior = _has_interior_asset(manifest, asset_name)
    inte_lights_col = (
        get_or_create_engine_import_collection(context, f"{asset_name}_Interior", "LIGHTS") if has_interior else None
    )
    lights_count = 0
    try:
        from .vehicle_lighting_ops import OMNIMESH_OT_import_msfs_lights

        cfg_lights = parse_file(manifest.systems_cfg_path)
        datum = datum_empty or bdata.objects.get("Datum") or bdata.objects.get("MSFS_Datum")
        for light in cfg_lights.lights:
            target_col = inte_lights_col if (inte_lights_col and light.light_type in (4, 10)) else lights_col
            OMNIMESH_OT_import_msfs_lights._ensure_light_object(
                col=target_col, light=light, datum_empty=datum, context=context
            )
            lights_count += 1
        if props is not None:
            props.msfs_systems_cfg_path = str(manifest.systems_cfg_path)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError) as exc:
        logger.warning("Error ingesting lights: %s", exc)
    return lights_count


def _ensure_eyepoint_empty(
    target_eye_col: Any, asset_name: str, datum: Any, eye_ft: tuple[float, float, float], unit_scale: float
) -> Optional[Any]:
    if target_eye_col is None:
        return None
    eye_empty = next(
        (o for o in target_eye_col.objects if o.get("msfs_id") == "VIEWS:eyepoint" or o.get("msfs_type") == "EYEPOINT"),
        None,
    )
    if eye_empty is None:
        e_name = "Eyepoint" if "Eyepoint" not in bpy.data.objects else f"{asset_name}_Eyepoint"
        eye_empty = bpy.data.objects.new(e_name, None)
        target_eye_col.objects.link(eye_empty)
    if datum is not None and eye_empty != datum:
        eye_empty.parent = datum
    eye_empty.location = msfs_to_blender(eye_ft[0], eye_ft[1], eye_ft[2], unit_scale=unit_scale)
    eye_empty.empty_display_type = "SINGLE_ARROW"
    eye_empty.empty_display_size = 0.3
    eye_empty["msfs_id"] = "VIEWS:eyepoint"
    eye_empty["msfs_type"] = "EYEPOINT"
    return eye_empty


def _upsert_camera_object(
    target_cam_col: Any,
    cam: Any,
    eye_empty: Optional[Any],
    datum: Optional[Any],
    unit_scale: float,
) -> None:
    clean_title = re.sub(r"[^\w]", "_", cam.title or cam.category or f"Cam_{cam.index}").strip("_")
    cam_name = f"Cam_{cam.index}_{clean_title}"
    cam_obj = next(
        (
            obj
            for obj in target_cam_col.objects
            if (cam.guid and obj.get("msfs_camera_guid") == cam.guid) or obj.get("msfs_camera_index") == cam.index
        ),
        None,
    )
    if cam_obj is None:
        camera_data = bpy.data.cameras.new(name=cam_name)
        cam_obj = bpy.data.objects.new(cam_name, camera_data)
        target_cam_col.objects.link(cam_obj)
    else:
        cam_obj.name = cam_name
        camera_data = cam_obj.data

    safe_scale = unit_scale if unit_scale > 0.0 else 1.0
    camera_data.lens = msfs_zoom_to_blender_focal_length(cam.initial_zoom)
    camera_data.clip_start = 0.05 / safe_scale
    camera_data.clip_end = 1000.0 / safe_scale
    cam_obj.rotation_euler = msfs_pbh_to_blender_rotation(*cam.initial_pbh_deg)

    init_x, init_y, init_z = cam.initial_xyz_m
    offset_bu = vec_meters_to_bu((init_x, init_z, init_y), safe_scale)
    if cam.origin == "Virtual Cockpit" and eye_empty is not None:
        cam_obj.parent = eye_empty
    elif datum is not None:
        cam_obj.parent = datum
    cam_obj.location = offset_bu
    cam_obj["msfs_camera_index"] = cam.index
    cam_obj["msfs_camera_guid"] = cam.guid
    cam_obj["msfs_camera_title"] = cam.title
    cam_obj["msfs_camera_origin"] = cam.origin
    cam_obj["msfs_camera_category"] = cam.category


def import_cameras(
    context: Any,
    manifest: Any,
    asset_name: str,
    datum_empty: Optional[Any],
    props: Any,
) -> int:
    """Parses cameras.cfg and creates eyepoint and camera objects."""
    if not manifest.cameras_cfg_path or not os.path.isfile(manifest.cameras_cfg_path):
        return 0
    bdata = bpy.data if bpy is not None else None
    if bdata is None:
        return 0

    cameras_count = 0
    try:
        unit_scale = get_scene_unit_scale(getattr(context, "scene", None))
        cam_cfg = parse_cameras_file(manifest.cameras_cfg_path)
        datum = datum_empty or bdata.objects.get("Datum") or bdata.objects.get("MSFS_Datum")
        has_interior = _has_interior_asset(manifest, asset_name)
        ext_cam_col = get_or_create_engine_import_collection(context, asset_name, "CAMERAS")
        inte_cam_col = (
            get_or_create_engine_import_collection(context, f"{asset_name}_Interior", "CAMERAS")
            if has_interior
            else None
        )
        eye_empty = _ensure_eyepoint_empty(
            inte_cam_col or ext_cam_col, asset_name, datum, cam_cfg.eyepoint_ft, unit_scale
        )
        _safe_update_view_layer(context)

        for cam in cam_cfg.cameras:
            target_cam_col = inte_cam_col if (cam.origin == "Virtual Cockpit" and inte_cam_col) else ext_cam_col
            if target_cam_col is None:
                continue
            _upsert_camera_object(target_cam_col, cam, eye_empty, datum, unit_scale)
            cameras_count += 1

        if props is not None:
            props.msfs_cameras_cfg_path = str(manifest.cameras_cfg_path)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError) as exc:
        logger.warning("Error ingesting cameras: %s", exc)
    return cameras_count


def import_attachments(context: Any, manifest: Any) -> int:
    """Parses and imports attached objects configuration."""
    if not manifest.attached_objects_cfg_path or not os.path.isfile(manifest.attached_objects_cfg_path):
        return 0
    try:
        from .vehicle_attachment_ops import import_msfs_attachments_file

        return import_msfs_attachments_file(context, manifest.attached_objects_cfg_path)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError) as exc:
        logger.warning("Error ingesting attachments: %s", exc)
    return 0
