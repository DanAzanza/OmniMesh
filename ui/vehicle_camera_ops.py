# pyright: reportInvalidTypeForm=none
"""
MSFS Camera Configuration Operators for Blender.
Provides operators for importing, visualizing, aligning, and synchronizing
MSFS 2024 cockpit and external cameras (cameras.cfg).
"""

from __future__ import annotations

import logging
import os
import re
from typing import TYPE_CHECKING, Any, Optional

try:
    from ..core.exceptions import OmniMeshError
    from ..core.msfs.cst_parser import MSFSCSTParser
    from ..core.msfs.models import CameraDefinition
    from ..core.msfs.transforms import (
        blender_focal_length_to_msfs_zoom,
        blender_rotation_to_msfs_pbh,
        blender_to_msfs,
        msfs_pbh_to_blender_rotation,
        msfs_to_blender,
        msfs_zoom_to_blender_focal_length,
    )
    from ..core.units import get_scene_unit_scale, vec_bu_to_meters, vec_meters_to_bu
    from .rna_helpers import (
        find_config_role_collection,
        get_or_create_config_role_collection,
        mock_prop,
        register_classes,
        resolve_config_target_asset,
        unregister_classes,
    )
    from .utils import resolve_blend_data, safe_report
    from .vehicle_helpers import (
        acquire_updated_depsgraph,
        apply_object_parent,
        find_scene_datum,
        get_lod_tool_props,
        iter_view3d_regions,
        read_evaluated_euler_xyz,
        read_relative_pos_bu,
        resolve_cfg_filepath,
    )
except (ImportError, ValueError):
    from core.exceptions import OmniMeshError
    from core.msfs.cst_parser import MSFSCSTParser
    from core.msfs.models import CameraDefinition
    from core.msfs.transforms import (
        blender_focal_length_to_msfs_zoom,
        blender_rotation_to_msfs_pbh,
        blender_to_msfs,
        msfs_pbh_to_blender_rotation,
        msfs_to_blender,
        msfs_zoom_to_blender_focal_length,
    )
    from core.units import get_scene_unit_scale, vec_bu_to_meters, vec_meters_to_bu
    from ui.rna_helpers import (
        find_config_role_collection,
        get_or_create_config_role_collection,
        mock_prop,
        register_classes,
        resolve_config_target_asset,
        unregister_classes,
    )
    from ui.utils import resolve_blend_data, safe_report
    from ui.vehicle_helpers import (
        acquire_updated_depsgraph,
        apply_object_parent,
        find_scene_datum,
        get_lod_tool_props,
        iter_view3d_regions,
        read_evaluated_euler_xyz,
        read_relative_pos_bu,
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


def _safe_unit_scale(scene: Any) -> float:
    scale = get_scene_unit_scale(scene)
    return scale if scale > 0.0 else 1.0


def find_cameras_collection(context: Any, asset_name: str = "") -> Optional[Collection]:
    """Finds existing cameras collection scoped by asset name or role tag."""
    return find_config_role_collection(bpy, context, role="CAMERAS", suffix="Cameras", asset_name=asset_name)


def get_or_create_cameras_collection(
    context: Any, asset_name: str = "", is_interior: bool = False
) -> Optional[Collection]:
    """Finds or creates the dedicated cameras collection in the active scene."""
    base_asset = asset_name or resolve_config_target_asset(context) or "Asset"
    target_asset = f"{base_asset}_Interior" if is_interior and not base_asset.endswith("_Interior") else base_asset
    return get_or_create_config_role_collection(
        bpy, context, role="CAMERAS", suffix="Cameras", asset_name=target_asset, logger_inst=logger
    )


def _ensure_eyepoint_marker(
    bdata: Any,
    target_eye_col: Any,
    datum_empty: Any,
    eyepoint_ft: tuple[float, float, float],
    unit_scale: float,
) -> Optional[Object]:
    eye_empty = next(
        (
            o
            for o in target_eye_col.objects
            if o.get("msfs_id") == "VIEWS:eyepoint" or o.name in ("Eyepoint", "MSFS_Eyepoint")
        ),
        None,
    )
    if eye_empty is None:
        eye_empty = bdata.objects.new("Eyepoint", None)
        target_eye_col.objects.link(eye_empty)
        if datum_empty is not None:
            apply_object_parent(eye_empty, datum_empty)
    else:
        eye_empty.name = "Eyepoint"
    if eye_empty is None:
        return None
    eye_empty.location = msfs_to_blender(*eyepoint_ft, unit_scale=unit_scale)
    eye_empty.empty_display_type = "SINGLE_ARROW"
    eye_empty.empty_display_size = 0.3 / unit_scale
    eye_empty["msfs_id"] = "VIEWS:eyepoint"
    eye_empty["msfs_type"] = "EYEPOINT"
    return eye_empty


def _upsert_vehicle_camera(
    bdata: Any,
    target_col: Any,
    cam: Any,
    eye_empty: Any,
    datum_empty: Any,
    unit_scale: float,
) -> bool:
    clean_title = re.sub(r"[^\w]", "_", cam.title or cam.category or f"Cam_{cam.index}").strip("_")
    cam_name = f"Cam_{cam.index}_{clean_title}"
    is_vc = cam.origin == "Virtual Cockpit"
    cam_obj = next(
        (
            obj
            for obj in target_col.objects
            if (bool(cam.guid) and obj.get("msfs_camera_guid") == cam.guid) or obj.get("msfs_camera_index") == cam.index
        ),
        None,
    )
    if cam_obj is None:
        camera_data = bdata.cameras.new(name=cam_name)
        cam_obj = bdata.objects.new(cam_name, camera_data)
        target_col.objects.link(cam_obj)
    else:
        cam_obj.name = cam_name
        camera_data = cam_obj.data
    if cam_obj is None or camera_data is None:
        return False

    camera_data.lens = msfs_zoom_to_blender_focal_length(cam.initial_zoom)
    camera_data.clip_start = 0.05 / unit_scale
    camera_data.clip_end = 1000.0 / unit_scale
    cam_obj.rotation_mode = "XYZ"
    cam_obj.rotation_euler = msfs_pbh_to_blender_rotation(*cam.initial_pbh_deg)

    init_x, init_y, init_z = cam.initial_xyz_m
    offset_bu = vec_meters_to_bu((init_x, init_z, init_y), unit_scale)
    if is_vc and eye_empty is not None:
        apply_object_parent(cam_obj, eye_empty)
    elif datum_empty is not None:
        apply_object_parent(cam_obj, datum_empty)
    else:
        cam_obj.parent = None
    cam_obj.location = offset_bu

    cam_obj["msfs_id"] = f"CAMERADEFINITION:{cam.index}"
    cam_obj["msfs_camera_index"] = cam.index
    cam_obj["msfs_camera_guid"] = cam.guid
    cam_obj["msfs_camera_title"] = cam.title
    cam_obj["msfs_camera_origin"] = cam.origin
    cam_obj["msfs_camera_category"] = cam.category
    cam_obj["msfs_camera_subcategory"] = cam.subcategory
    return True


def _collect_camera_candidates(context: Any, bdata: Any) -> list[Any]:
    candidates = [
        o
        for o in (getattr(context.scene, "objects", None) or ())
        if o.get("msfs_camera_index") is not None or o.get("msfs_id") == "VIEWS:eyepoint"
    ]
    if candidates or bdata is None or getattr(bdata, "objects", None) is None:
        return candidates
    return [o for o in bdata.objects if o.get("msfs_camera_index") is not None or o.get("msfs_id") == "VIEWS:eyepoint"]


def _collect_camera_updates(
    cam_config: Any,
    candidate_objs: list[Any],
    eye_empty: Any,
    datum_empty: Any,
    depsgraph: Any,
    unit_scale: float,
) -> dict[str, CameraDefinition]:
    updated_cams: dict[str, CameraDefinition] = {}
    for obj in candidate_objs:
        guid = obj.get("msfs_camera_guid")
        idx = obj.get("msfs_camera_index")
        if guid is None and idx is None:
            continue
        p_deg, b_deg, h_deg = blender_rotation_to_msfs_pbh(*read_evaluated_euler_xyz(obj, depsgraph))
        cam_data = obj.data
        focal_mm = float(cam_data.lens) if (cam_data is not None and isinstance(cam_data.lens, (int, float))) else 35.0
        zoom = blender_focal_length_to_msfs_zoom(focal_mm)
        origin = obj.get("msfs_camera_origin", "Virtual Cockpit")
        ref_obj = eye_empty if (origin == "Virtual Cockpit" and eye_empty is not None) else datum_empty
        pos_bu = read_relative_pos_bu(obj, ref_obj, depsgraph)
        px_m, py_m, pz_m = vec_bu_to_meters(pos_bu, unit_scale)

        match_def = next(
            (c for c in cam_config.cameras if (bool(guid) and c.guid == guid) or (idx is not None and c.index == idx)),
            None,
        )
        if match_def is None:
            continue
        match_def.initial_xyz_m = (px_m, pz_m, py_m)
        match_def.initial_pbh_deg = (p_deg, b_deg, h_deg)
        match_def.initial_zoom = zoom
        ident = match_def.guid or match_def.title or f"Camera_{match_def.index}"
        updated_cams[ident] = match_def
    return updated_cams


class OMNIMESH_OT_import_msfs_cameras(Operator):
    """Parses cameras.cfg and spawns Blender cameras for pilot and external views."""

    bl_idname = "omnimesh.import_msfs_cameras"
    bl_label = "Import MSFS Cameras"
    bl_description = "Parse cameras.cfg and create/update Blender cameras for pilot and external views"
    bl_options = {"REGISTER", "UNDO"}

    filepath: StringProperty(
        name="File Path",
        description="Path to cameras.cfg",
        subtype="FILE_PATH",
        default="",
        options={"PATH_SUPPORTS_BLEND_RELATIVE"},
    )

    @classmethod
    def poll(cls, context: Any) -> bool:
        return bool(bpy and context and getattr(context, "scene", None) is not None)

    def invoke(self, context: Any, event: Any) -> set[Any]:
        wm = getattr(context, "window_manager", None) if context else None
        if not bpy or wm is None:
            return {"CANCELLED"}
        props = get_lod_tool_props(context)
        target = resolve_cfg_filepath("", props.msfs_cameras_cfg_path if props else "", context)
        if target and os.path.isfile(target):
            self.filepath = target
            return self.execute(context)
        wm.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        props = get_lod_tool_props(context)
        target_file = resolve_cfg_filepath(self.filepath, props.msfs_cameras_cfg_path if props else "", context)
        if not target_file or not os.path.isfile(target_file):
            safe_report(self, {"ERROR"}, "Please select a valid cameras.cfg file.")
            return {"CANCELLED"}
        bdata = resolve_blend_data(context)
        if bdata is None:
            safe_report(self, {"ERROR"}, "BlendData is not available for importing cameras.")
            return {"CANCELLED"}
        try:
            cam_config = MSFSCSTParser.parse_cameras_file(target_file)
        except (OmniMeshError, OSError, ValueError, RuntimeError) as exc:
            logger.error("Failed parsing cameras.cfg from %s: %s", target_file, exc)
            safe_report(self, {"ERROR"}, f"Failed parsing cameras.cfg: {exc}")
            return {"CANCELLED"}

        base_asset = (props.export_base_name if props is not None else "") or "Asset"
        has_interior = (
            f"{base_asset}_Interior" in bdata.collections
            or bdata.collections.get(f"{base_asset}_Interior_LOD0") is not None
        )
        ext_col = get_or_create_cameras_collection(context, asset_name=base_asset, is_interior=False)
        inte_col = (
            get_or_create_cameras_collection(context, asset_name=base_asset, is_interior=True) if has_interior else None
        )
        target_eye_col = inte_col or ext_col
        if target_eye_col is None:
            safe_report(self, {"ERROR"}, "Could not create cameras collection.")
            return {"CANCELLED"}

        datum_empty = find_scene_datum(context, bdata, asset_name=base_asset)
        unit_scale = _safe_unit_scale(context.scene)
        eye_empty = _ensure_eyepoint_marker(bdata, target_eye_col, datum_empty, cam_config.eyepoint_ft, unit_scale)
        if eye_empty is None:
            safe_report(self, {"ERROR"}, "Failed to create Eyepoint empty.")
            return {"CANCELLED"}
        vl = getattr(context, "view_layer", None)
        if vl is not None and hasattr(vl, "update"):
            vl.update()

        count = 0
        for cam in cam_config.cameras:
            target_col = inte_col if (cam.origin == "Virtual Cockpit" and inte_col) else ext_col
            if target_col is not None and _upsert_vehicle_camera(
                bdata, target_col, cam, eye_empty, datum_empty, unit_scale
            ):
                count += 1
        if props is not None:
            props.msfs_cameras_cfg_path = target_file
            props.msfs_spatial_status = f"Imported {count} cameras"
        safe_report(self, {"INFO"}, f"Successfully imported {count} cameras from {os.path.basename(target_file)}")
        return {"FINISHED"}


class OMNIMESH_OT_export_msfs_cameras(Operator):
    """Synchronizes modified Blender camera transforms back into cameras.cfg losslessly."""

    bl_idname = "omnimesh.export_msfs_cameras"
    bl_label = "Sync Cameras to CFG"
    bl_description = "Reads current Blender camera transforms and writes back to cameras.cfg with atomic backup"
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context: Any) -> bool:
        if not bpy or not context:
            return False
        props = get_lod_tool_props(context)
        cfg_path = resolve_cfg_filepath("", props.msfs_cameras_cfg_path if props else "", context)
        return bool(cfg_path and os.path.isfile(cfg_path))

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        props = get_lod_tool_props(context)
        target_file = resolve_cfg_filepath("", props.msfs_cameras_cfg_path if props else "", context)
        if not target_file or not os.path.isfile(target_file):
            safe_report(self, {"ERROR"}, "Valid cameras.cfg path must be specified.")
            return {"CANCELLED"}
        try:
            cam_config = MSFSCSTParser.parse_cameras_file(target_file)
        except (OmniMeshError, OSError, ValueError, RuntimeError) as exc:
            safe_report(self, {"ERROR"}, f"Failed reading {target_file}: {exc}")
            return {"CANCELLED"}

        bdata = resolve_blend_data(context)
        candidate_objs = _collect_camera_candidates(context, bdata)
        if not candidate_objs:
            safe_report(self, {"WARNING"}, "No cameras found in scene to synchronize.")
            return {"CANCELLED"}

        depsgraph = acquire_updated_depsgraph(context)
        unit_scale = _safe_unit_scale(context.scene)
        target_asset = (
            ((props.export_base_name if props else "") or (props.active_asset if props else ""))
            if props is not None
            else ""
        )
        datum_empty = find_scene_datum(context, bdata, asset_name=target_asset)
        eye_empty = next(
            (
                o
                for o in candidate_objs
                if o.get("msfs_id") == "VIEWS:eyepoint" or o.name in ("Eyepoint", "MSFS_Eyepoint")
            ),
            None,
        )
        updated_eyepoint_ft: Optional[tuple[float, float, float]] = None
        if eye_empty is not None:
            ep_bu = read_relative_pos_bu(eye_empty, datum_empty, depsgraph)
            updated_eyepoint_ft = blender_to_msfs(ep_bu[0], ep_bu[1], ep_bu[2], unit_scale=unit_scale)

        updated_cams = _collect_camera_updates(
            cam_config, candidate_objs, eye_empty, datum_empty, depsgraph, unit_scale
        )
        try:
            backup_path = MSFSCSTParser.serialize_and_save_cameras(
                config=cam_config,
                updated_cameras=updated_cams,
                updated_eyepoint_ft=updated_eyepoint_ft,
                target_path=target_file,
            )
        except (OmniMeshError, OSError, ValueError, RuntimeError) as exc:
            logger.error("Failed syncing cameras to %s: %s", target_file, exc)
            safe_report(self, {"ERROR"}, f"Failed saving cameras.cfg: {exc}")
            return {"CANCELLED"}
        backup_name = os.path.basename(backup_path)
        if props is not None:
            props.msfs_spatial_status = f"Synced {len(updated_cams)} cameras (Backup: {backup_name})"
        safe_report(
            self,
            {"INFO"},
            f"Synced {len(updated_cams)} cameras to {os.path.basename(target_file)} (Backup: {backup_name})",
        )
        return {"FINISHED"}


class OMNIMESH_OT_look_through_vehicle_camera(Operator):
    """Switches Blender viewport to look through the active vehicle camera."""

    bl_idname = "omnimesh.look_through_vehicle_camera"
    bl_label = "Look Through Camera"
    bl_description = "Set active vehicle/config camera as active scene camera and view through it"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: Any) -> bool:
        active = getattr(context, "active_object", None) if (bpy and context) else None
        return bool(active and active.type == "CAMERA" and active.get("msfs_camera_index") is not None)

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        cam_obj = context.active_object
        scene = context.scene
        if scene.camera and scene.camera.get("msfs_camera_index") is None:
            scene["omnimesh_previous_scene_camera"] = scene.camera.name
        scene.camera = cam_obj
        for r3d in iter_view3d_regions(context):
            r3d.view_perspective = "CAMERA"
        safe_report(self, {"INFO"}, f"Looking through {cam_obj.name}")
        return {"FINISHED"}


class OMNIMESH_OT_restore_scene_camera(Operator):
    """Restores the previous original scene camera before MSFS camera switching."""

    bl_idname = "omnimesh.restore_scene_camera"
    bl_label = "Restore Original Camera"
    bl_description = "Restores the previous scene camera that was active before switching to an MSFS camera"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: Any) -> bool:
        if not bpy or not context or not getattr(context, "scene", None):
            return False
        has_prev = bool(context.scene.get("omnimesh_previous_scene_camera"))
        is_msfs_cam = bool(context.scene.camera and context.scene.camera.get("msfs_camera_index") is not None)
        return has_prev or is_msfs_cam

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context or not getattr(context, "scene", None):
            return {"CANCELLED"}
        bdata = resolve_blend_data(context)
        prev_name = context.scene.get("omnimesh_previous_scene_camera")
        if prev_name and bdata is not None and prev_name in bdata.objects:
            orig_cam = bdata.objects[prev_name]
            context.scene.camera = orig_cam
            safe_report(self, {"INFO"}, f"Restored active camera to {orig_cam.name}")
        else:
            context.scene.camera = None
            safe_report(self, {"INFO"}, "Exited camera view to free perspective.")
        if "omnimesh_previous_scene_camera" in context.scene:
            del context.scene["omnimesh_previous_scene_camera"]
        for r3d in iter_view3d_regions(context):
            r3d.view_perspective = "PERSP"
        return {"FINISHED"}


class OMNIMESH_OT_align_vehicle_camera_to_view(Operator):
    """Aligns the selected vehicle camera directly to current 3D viewport position and orientation."""

    bl_idname = "omnimesh.align_vehicle_camera_to_view"
    bl_label = "Align Camera to View"
    bl_description = "Copies current 3D viewport perspective and position into active vehicle camera"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: Any) -> bool:
        active = getattr(context, "active_object", None) if (bpy and context) else None
        return bool(active and active.type == "CAMERA" and active.get("msfs_camera_index") is not None)

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        cam_obj = context.active_object
        r3d = next(iter_view3d_regions(context), None)
        if r3d is None:
            safe_report(self, {"ERROR"}, "Could not access 3D Viewport perspective.")
            return {"CANCELLED"}
        try:
            view_matrix = r3d.view_matrix.inverted()
            if cam_obj.parent is not None:
                cam_obj.matrix_local = cam_obj.parent.matrix_world.inverted() @ view_matrix
            else:
                cam_obj.matrix_world = view_matrix
        except ValueError:
            safe_report(self, {"ERROR"}, "Viewport or parent matrix is singular and cannot be inverted.")
            return {"CANCELLED"}
        safe_report(self, {"INFO"}, f"Aligned {cam_obj.name} to 3D Viewport.")
        return {"FINISHED"}


classes = (
    OMNIMESH_OT_import_msfs_cameras,
    OMNIMESH_OT_export_msfs_cameras,
    OMNIMESH_OT_look_through_vehicle_camera,
    OMNIMESH_OT_restore_scene_camera,
    OMNIMESH_OT_align_vehicle_camera_to_view,
)


def register() -> None:
    register_classes(bpy, classes, logger_inst=logger)


def unregister() -> None:
    unregister_classes(bpy, classes, logger_inst=logger)
