# pyright: reportInvalidTypeForm=none
"""
OmniMesh Live Impostor Viewport Tracker Operator and Timer Service.
Blender 5.0+ & 5.2 LTS Compatible.
"""

from __future__ import annotations

import functools
import logging
from typing import TYPE_CHECKING, Any, Callable, Optional

logger = logging.getLogger(__name__)

try:
    from .utils import resolve_effective_asset_name, safe_report
except (ImportError, ValueError):
    from ui.utils import resolve_effective_asset_name, safe_report

if TYPE_CHECKING:
    import bpy
    from bpy.types import Operator
else:
    try:
        import bpy
        from bpy.types import Operator
    except ImportError:
        bpy = None
        Operator = object

_ACTIVE_TIMERS: dict[str, Callable[[], Optional[float]]] = {}


def _extract_area_region3d(area: Any) -> tuple[Any | None, str]:
    if area.type != "VIEW_3D":
        return None, "PERSP"
    for space in area.spaces:
        if space.type == "VIEW_3D" and getattr(space, "region_3d", None) is not None:
            r3d = space.region_3d
            return r3d, getattr(r3d, "view_perspective", "PERSP")
    return None, "PERSP"


def _find_viewport_region3d(wm: Any) -> tuple[Any | None, str]:
    """Returns the first VIEW_3D region_3d and its view_perspective from wm."""
    windows = getattr(wm, "windows", None) if wm is not None else None
    if not windows:
        return None, "PERSP"
    for window in windows:
        screen = window.screen
        if not screen:
            continue
        for area in screen.areas:
            r3d, persp = _extract_area_region3d(area)
            if r3d is not None:
                return r3d, persp
    return None, "PERSP"


def _resolve_impostor_targets(base_name: str) -> tuple[Any | None, list[Any]]:
    """Finds preview rig collection and active tracking target empties for base_name."""
    rig_coll = bpy.data.collections.get(f"{base_name}_Preview_Rig")
    rig_target = bpy.data.objects.get(f"{base_name}_Preview_Tracker_Target") if rig_coll else None

    imp_obj = bpy.data.objects.get(f"{base_name}_LOD_Impostor")
    if imp_obj is None:
        imp_obj = next(
            (
                o
                for o in bpy.data.objects
                if o.get("_is_impostor", False)
                and (o.get("_impostor_base_name") == base_name or o.name.startswith(f"{base_name}_LOD"))
            ),
            None,
        )
    billboard_target = bpy.data.objects.get(f"{base_name}_Impostor_ViewTarget") if imp_obj else None
    if billboard_target is None and rig_coll is None:
        billboard_target = bpy.data.objects.get(f"{base_name}_Impostor_ViewTarget")
    return rig_coll, [t for t in (rig_target, billboard_target) if t is not None]


def _resolve_eye_pose(region_3d: Any, view_persp: str, scene: Any) -> tuple[Any | None, Any | None]:
    """Resolves eye position and matrix/rotation source once (avoids redundant inversions)."""
    cam = scene.camera if scene is not None else None
    if view_persp == "CAMERA" and cam is not None:
        mw = cam.matrix_world
        return mw.translation.copy(), mw
    try:
        view_inv = region_3d.view_matrix.inverted()
    except (ValueError, AttributeError):
        return None, None
    return view_inv.translation.copy(), view_inv


def _sync_preview_camera(base_name: str, eye_pos: Any, pose_mat: Any) -> None:
    cam_obj = bpy.data.objects.get(f"{base_name}_Preview_Camera")
    if not cam_obj or cam_obj.animation_data:
        return
    if (eye_pos - cam_obj.location).length_squared >= 1e-4:
        cam_obj.location = eye_pos
    if pose_mat is not None and hasattr(pose_mat, "to_euler"):
        cam_obj.rotation_euler = pose_mat.to_euler()


def sync_rig_to_viewport(base_name: str) -> Optional[float]:
    """Syncs preview rig and octahedral impostor target empties to the active 3D Viewport eye."""
    if not bpy:
        return None
    rig_coll, targets = _resolve_impostor_targets(base_name)
    if not targets:
        _ACTIVE_TIMERS.pop(base_name, None)
        return None

    region_3d, view_persp = _find_viewport_region3d(getattr(bpy.context, "window_manager", None))
    if region_3d is None or not hasattr(region_3d, "view_matrix"):
        return 1.0 / 30.0

    try:
        eye_pos, pose_mat = _resolve_eye_pose(region_3d, view_persp, getattr(bpy.context, "scene", None))
        if eye_pos is None:
            return 1.0 / 30.0

        for target_empty in targets:
            if (eye_pos - target_empty.location).length_squared >= 1e-4:
                target_empty.location = eye_pos

        if rig_coll:
            _sync_preview_camera(base_name, eye_pos, pose_mat)
    except (ReferenceError, AttributeError) as exc:
        logger.debug("Impostor viewport sync skipped invalidated RNA ref: %s", exc)
        _ACTIVE_TIMERS.pop(base_name, None)
        return None
    return 1.0 / 30.0


def start_impostor_viewport_timer(base_name: str) -> bool:
    """Registers a persistent background timer to sync the impostor rig to the 3D Viewport."""
    if not bpy or getattr(bpy.app, "background", False):
        return False

    existing = _ACTIVE_TIMERS.get(base_name)
    if existing is not None:
        if bpy.app.timers.is_registered(existing):
            return True
        _ACTIVE_TIMERS.pop(base_name, None)

    timer_fn = functools.partial(sync_rig_to_viewport, base_name)
    _ACTIVE_TIMERS[base_name] = timer_fn
    try:
        bpy.app.timers.register(timer_fn, first_interval=0.01)
        logger.debug("Started impostor viewport sync timer for '%s'", base_name)
        return True
    except (RuntimeError, ValueError, TypeError) as exc:
        logger.debug("Failed registering impostor viewport timer: %s", exc)
        _ACTIVE_TIMERS.pop(base_name, None)
        return False


def stop_impostor_viewport_timer(base_name: str) -> bool:
    """Stops and unregisters the impostor viewport sync timer."""
    if not bpy:
        return False
    timer_fn = _ACTIVE_TIMERS.pop(base_name, None)
    if timer_fn and bpy.app.timers.is_registered(timer_fn):
        try:
            bpy.app.timers.unregister(timer_fn)
            logger.debug("Stopped impostor viewport sync timer for '%s'", base_name)
            return True
        except (RuntimeError, ValueError) as exc:
            logger.debug("Failed unregistering impostor viewport timer: %s", exc)
            return False
    return False


def stop_all_impostor_viewport_timers() -> None:
    """Stops and clears all active impostor viewport tracking timers (add-on teardown)."""
    for base_name in list(_ACTIVE_TIMERS.keys()):
        stop_impostor_viewport_timer(base_name)


def is_impostor_viewport_timer_running(base_name: str) -> bool:
    """Checks whether the viewport tracker timer is currently active for the given asset."""
    if not bpy or base_name not in _ACTIVE_TIMERS:
        return False
    timer_fn = _ACTIVE_TIMERS.get(base_name)
    if timer_fn and bpy.app.timers.is_registered(timer_fn):
        return True
    _ACTIVE_TIMERS.pop(base_name, None)
    return False


def _discover_tracker_base_name(context: Any) -> str:
    scene = getattr(context, "scene", None)
    props = getattr(scene, "lod_tool", None) if scene is not None else None
    if props is not None:
        for attr in ("active_asset", "export_base_name"):
            cand = getattr(props, attr, "")
            if isinstance(cand, str) and cand and cand not in {"AUTO", "ALL", "NONE"}:
                return cand
        resolved = resolve_effective_asset_name(context, props)
        if resolved not in {"AUTO", "ALL", "NONE", "Asset"}:
            return resolved
    for coll in bpy.data.collections:
        if coll.name.endswith("_Preview_Rig"):
            return coll.name[:-12]
    for obj in bpy.data.objects:
        if obj.name.endswith("_Impostor_ViewTarget"):
            return obj.name[:-20]
    return ""


class LOD_OT_impostor_viewport_tracker(Operator):
    """Dynamically synchronizes the preview rig to free 3D Viewport perspective navigation"""

    bl_idname = "omnimesh.impostor_viewport_tracker"
    bl_label = "Toggle Impostor Viewport Tracker"
    bl_description = "Continuously tracks free 3D Viewport camera navigation for the impostor preview rig"
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context: Any) -> bool:
        if not bpy or getattr(bpy.app, "background", False):
            return False
        return bool(context and getattr(context, "window_manager", None) is not None and context.scene is not None)

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}

        base_name = _discover_tracker_base_name(context)
        if not base_name:
            safe_report(self, {"WARNING"}, "No active Impostor Preview Rig found to track.")
            return {"CANCELLED"}

        if is_impostor_viewport_timer_running(base_name):
            stop_impostor_viewport_timer(base_name)
            safe_report(self, {"INFO"}, f"Stopped Viewport Tracker for '{base_name}'.")
        else:
            start_impostor_viewport_timer(base_name)
            safe_report(self, {"INFO"}, f"Started Viewport Tracker for '{base_name}'.")
        return {"FINISHED"}
