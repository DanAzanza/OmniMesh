# pyright: reportInvalidTypeForm=none
"""Modal Operators and Live Handlers for Viewport LOD Simulator."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, cast

logger = logging.getLogger(__name__)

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

try:
    from ..core.metrics import compute_vertical_fov
    from ..core.simulator import LODSimulatorEngine, extract_viewport_camera_params
    from .rna_helpers import register_classes, unregister_classes
    from .utils import resolve_blend_data, safe_report, tag_view3d_redraw
except (ImportError, ValueError):
    from core.metrics import compute_vertical_fov
    from core.simulator import LODSimulatorEngine, extract_viewport_camera_params
    from ui.rna_helpers import register_classes, unregister_classes
    from ui.utils import resolve_blend_data, safe_report, tag_view3d_redraw


def _extract_area_view3d(area: Any) -> tuple[Any | None, Any | None, Any | None]:
    if area.type != "VIEW_3D":
        return None, None, None
    space_3d = area.spaces.active
    for reg in area.regions:
        if reg.type == "WINDOW":
            return space_3d, reg.data, reg
    return space_3d, None, None


def _find_primary_view3d(wm: Any) -> tuple[Any | None, Any | None, Any | None]:
    """Returns (space_3d, region_3d, region) for the first VIEW_3D area in wm."""
    windows = getattr(wm, "windows", None) if wm is not None else None
    if not windows:
        return None, None, None
    for window in windows:
        screen = window.screen
        if not screen:
            continue
        for area in screen.areas:
            space_3d, region_3d, region = _extract_area_view3d(area)
            if space_3d is not None:
                return space_3d, region_3d, region
    return None, None, None


class LOD_OT_toggle_simulator(Operator):
    """Start or Stop Real-Time LOD Simulation in 3D Viewport"""

    bl_idname = "omnimesh.toggle_simulator"
    bl_label = "Toggle LOD Simulator"
    bl_description = "Start or stop live distance-based LOD visibility switching in the 3D Viewport"
    bl_options = {"REGISTER"}  # Omit UNDO for modal execution

    _active_timer: Any = None
    _active_wm: Any = None
    _running: bool = False
    _last_cam_sig: tuple[Any, ...] | None = None

    @classmethod
    def poll(cls, context: Any) -> bool:
        scene = getattr(context, "scene", None) if context else None
        return bool(bpy and scene is not None and getattr(scene, "lod_tool", None) is not None)

    @classmethod
    def stop_if_running(cls, context: Any) -> bool:
        """Cleanly stops an active simulation session from external operators (e.g. Side-by-Side)."""
        scene = getattr(context, "scene", None) if context else None
        props = getattr(scene, "lod_tool", None) if scene is not None else None
        was_running = bool(
            cls._running
            or (props is not None and (props.is_simulator_active is True or props.is_simulator_running is True))
        )
        if not was_running:
            return False

        cls._running = False
        cls._last_cam_sig = None
        if props is not None:
            props.is_simulator_active = False
            props.is_simulator_running = False
            props.last_scrub_status = ""

        wm = cls._active_wm or (getattr(context, "window_manager", None) if context else None)
        if cls._active_timer is not None and wm is not None:
            try:
                wm.event_timer_remove(cls._active_timer)
            except (RuntimeError, ValueError, AttributeError) as exc:
                logger.debug("Timer removal exception: %s", exc)
        cls._active_timer = None
        cls._active_wm = None

        if context:
            LODSimulatorEngine.restore_lod0_only_visibility(context)
        return True

    def modal(self, context: Any, event: Any) -> set[Any]:
        scene = getattr(context, "scene", None) if context else None
        props = getattr(scene, "lod_tool", None) if scene is not None else None
        if not props or not LOD_OT_toggle_simulator._running:
            return self.cancel_simulation(context, report_stop=False)
        if not props.is_simulator_active and not props.is_simulator_running:
            return self.cancel_simulation(context, report_stop=False)

        if event.type == "TIMER":
            try:
                self.tick_simulation(context, props)
            except Exception as exc:
                logger.debug("Simulation tick exception: %s", exc)
                return self.cancel_simulation(context)
        return {"PASS_THROUGH"}

    def tick_simulation(self, context: Any, props: Any) -> None:
        wm = getattr(context, "window_manager", None) if context else None
        if wm is None:
            return
        space_3d, region_3d, region = _find_primary_view3d(wm)
        scene = context.scene
        cam_pos, fov_v, is_persp = extract_viewport_camera_params(space_3d, region_3d, region, scene)

        if getattr(props, "simulator_camera_mode", "VIEWPORT") == "ACTIVE_SCENE" and scene.camera:
            cam = scene.camera
            cam_pos = cam.matrix_world.translation.copy()
            cam_data = cam.data
            if cam_data is not None:
                is_persp = cam_data.type == "PERSP"
                render = scene.render
                rx, ry, ang = render.resolution_x, render.resolution_y, cam_data.angle
                if isinstance(ang, (int, float)) and isinstance(rx, (int, float)) and isinstance(ry, (int, float)):
                    fov_v = compute_vertical_fov(float(ang), float(rx) / max(1.0, float(ry)), cam_data.sensor_fit)

        try:
            pos_key = (round(float(cam_pos[0]), 4), round(float(cam_pos[1]), 4), round(float(cam_pos[2]), 4))
        except (TypeError, IndexError):
            pos_key = (0.0, 0.0, 0.0)
        lods_sig = tuple(round(float(t.screen_size_pct), 2) for t in props.lods) if props.lods else ()
        cam_sig = (pos_key, round(float(fov_v), 4), bool(is_persp), lods_sig)
        if LOD_OT_toggle_simulator._last_cam_sig == cam_sig:
            return
        LOD_OT_toggle_simulator._last_cam_sig = cam_sig

        updates = LODSimulatorEngine.update_simulation_tick(
            context, cam_pos=cam_pos, fov_v_rad=fov_v, is_perspective=is_persp
        )
        if updates:
            primary = updates[0]
            props.last_scrub_status = (
                f"Distance: {primary['distance_m']:.1f} m  •  "
                f"LOD{primary['current_tier']} ({primary['active_tris']:,} tris)"
            )
        tag_view3d_redraw(context)

    def execute(self, context: Any) -> set[Any]:
        scene = getattr(context, "scene", None) if context else None
        props = getattr(scene, "lod_tool", None) if scene is not None else None
        if props is None:
            return {"CANCELLED"}
        if LOD_OT_toggle_simulator._running or props.is_simulator_active is True or props.is_simulator_running is True:
            return self.cancel_simulation(context)

        if props.is_side_by_side_active is True and bpy:
            try:
                cast(Any, bpy.ops).omnimesh.toggle_side_by_side()
            except (RuntimeError, AttributeError) as exc:
                logger.debug("Side-by-side reset skipped before simulator start: %s", exc)

        bdata = resolve_blend_data(context)
        if bdata is None:
            safe_report(self, {"ERROR"}, "BlendData is not available for LOD Simulator.")
            return {"CANCELLED"}
        tracked_count = LODSimulatorEngine.index_scene_assets(scene, blend_data=bdata)
        if tracked_count == 0:
            safe_report(self, {"WARNING"}, "No LOD collections found in scene. Generate LODs first.")
            props.is_simulator_active = False
            props.is_simulator_running = False
            return {"CANCELLED"}

        wm = getattr(context, "window_manager", None)
        if wm is None:
            safe_report(self, {"ERROR"}, "WindowManager is not available for modal simulation.")
            return {"CANCELLED"}

        props.is_simulator_active = True
        props.is_simulator_running = True
        LOD_OT_toggle_simulator._running = True
        LOD_OT_toggle_simulator._last_cam_sig = None
        LOD_OT_toggle_simulator._active_wm = wm
        try:
            LOD_OT_toggle_simulator._active_timer = wm.event_timer_add(0.1, window=context.window)
            wm.modal_handler_add(self)
            self.tick_simulation(context, props)
        except Exception as exc:
            logger.debug("Simulator startup exception: %s", exc)
            self.cancel_simulation(context, report_stop=False)
            safe_report(self, {"ERROR"}, f"LOD Simulator failed to start: {exc}")
            return {"CANCELLED"}

        safe_report(self, {"INFO"}, f"LOD Simulator started (Tracking {tracked_count} asset groups at 10Hz)")
        return {"RUNNING_MODAL"}

    def cancel(self, context: Any) -> None:
        """Blender external modal abort hook (e.g. File -> New or window close)."""
        LOD_OT_toggle_simulator.stop_if_running(context)

    def cancel_simulation(self, context: Any, *, report_stop: bool = True) -> set[str]:
        stopped = LOD_OT_toggle_simulator.stop_if_running(context)
        tag_view3d_redraw(context)
        if report_stop and stopped:
            safe_report(self, {"INFO"}, "LOD Simulator stopped. Restored LOD0 visibility.")
        return {"FINISHED"}


class LOD_OT_reset_virtual_distance(Operator):
    """Reset virtual distance override and restore default viewport LOD visibility"""

    bl_idname = "omnimesh.reset_virtual_distance"
    bl_label = "Reset Distance"
    bl_description = "Reset virtual inspection distance to 0m and restore LOD0 viewport visibility"
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context: Any) -> bool:
        scene = getattr(context, "scene", None) if context else None
        return bool(bpy and scene is not None and getattr(scene, "lod_tool", None) is not None)

    def execute(self, context: Any) -> set[Any]:
        scene = getattr(context, "scene", None) if context else None
        props = getattr(scene, "lod_tool", None) if scene is not None else None
        if props is None:
            return {"CANCELLED"}

        props.virtual_distance_override = 0.0
        props.last_scrub_status = ""
        bdata = resolve_blend_data(context)
        if bdata is None:
            safe_report(self, {"ERROR"}, "BlendData is not available to reset virtual distance.")
            return {"CANCELLED"}
        LODSimulatorEngine.reset_distance_scrub(context, blend_data=bdata)
        tag_view3d_redraw(context)
        return {"FINISHED"}


SIMULATOR_CLASSES = (
    LOD_OT_toggle_simulator,
    LOD_OT_reset_virtual_distance,
)


def register_simulator_ops() -> None:
    register_classes(bpy, SIMULATOR_CLASSES, logger_inst=logger)


def unregister_simulator_ops() -> None:
    ctx = bpy.context if bpy else None
    LOD_OT_toggle_simulator.stop_if_running(ctx)
    unregister_classes(bpy, SIMULATOR_CLASSES, logger_inst=logger)
