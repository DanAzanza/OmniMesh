# pyright: reportInvalidTypeForm=none
"""
Modal Operators and Live Handlers for Viewport LOD Simulator.
"""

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
    from ..core.simulator import LODSimulatorEngine, extract_viewport_camera_params
    from .rna_helpers import register_classes, unregister_classes
except (ImportError, ValueError):
    from core.simulator import LODSimulatorEngine, extract_viewport_camera_params
    from ui.rna_helpers import register_classes, unregister_classes


class LOD_OT_toggle_simulator(Operator):
    """Start or Stop Real-Time LOD Simulation in 3D Viewport"""

    bl_idname = "omnimesh.toggle_simulator"
    bl_label = "Toggle LOD Simulator"
    bl_description = "Start or stop live distance-based LOD visibility switching in the 3D Viewport"
    bl_options = {"REGISTER"}  # Omit UNDO for modal execution

    _active_timer: Any = None
    _running: bool = False
    _last_cam_sig: tuple[Any, ...] | None = None

    @classmethod
    def poll(cls, context: Any) -> bool:
        return bool(bpy and context and hasattr(context.scene, "lod_tool"))

    @classmethod
    def stop_if_running(cls, context: Any) -> bool:
        """Cleanly stops an active simulation session from external operators (e.g. Side-by-Side)."""
        props = getattr(context.scene, "lod_tool", None) if (context and context.scene) else None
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

        wm = getattr(context, "window_manager", None) if context else None
        if cls._active_timer is not None and wm is not None:
            try:
                wm.event_timer_remove(cls._active_timer)
            except (RuntimeError, ValueError, AttributeError) as exc:
                logger.debug("Timer removal exception: %s", exc)
        cls._active_timer = None

        if context:
            LODSimulatorEngine.restore_lod0_only_visibility(context)
        return True

    def modal(self, context: Any, event: Any) -> set[Any]:
        props = getattr(context.scene, "lod_tool", None) if (context and context.scene) else None
        if not props or not LOD_OT_toggle_simulator._running:
            return self.cancel_simulation(context)

        if not props.is_simulator_active and not props.is_simulator_running:
            return self.cancel_simulation(context)

        if event.type == "TIMER":
            try:
                self.tick_simulation(context, props)
            except Exception as exc:
                logger.debug("Simulation tick exception: %s", exc)
                return self.cancel_simulation(context)

        return {"PASS_THROUGH"}

    def tick_simulation(self, context: Any, props: Any) -> None:
        if not context or not context.window_manager:
            return

        space_3d = None
        region_3d = None
        region = None

        if hasattr(context.window_manager, "windows"):
            for window in context.window_manager.windows:
                if not window.screen:
                    continue
                for area in window.screen.areas:
                    if area.type == "VIEW_3D":
                        space_3d = area.spaces.active
                        for reg in area.regions:
                            if reg.type == "WINDOW":
                                region_3d = reg.data
                                region = reg
                                break
                        break
                if space_3d:
                    break

        cam_pos, fov_v, is_persp = extract_viewport_camera_params(space_3d, region_3d, region, context.scene)
        if getattr(props, "simulator_camera_mode", "VIEWPORT") == "ACTIVE_SCENE" and context.scene.camera:
            cam_pos = context.scene.camera.matrix_world.translation.copy()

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

        if hasattr(context, "screen") and context.screen:
            for area in context.screen.areas:
                if area.type == "VIEW_3D":
                    area.tag_redraw()

    def execute(self, context: Any) -> set[Any]:
        if not context or not context.scene:
            return {"CANCELLED"}
        props = getattr(context.scene, "lod_tool", None)
        if not props:
            return {"CANCELLED"}

        if LOD_OT_toggle_simulator._running or props.is_simulator_active is True or props.is_simulator_running is True:
            return self.cancel_simulation(context)

        # Mutual exclusion: deactivate Side-by-Side before starting simulator
        if getattr(props, "is_side_by_side_active", False) is True and bpy:
            try:
                cast(Any, bpy.ops).omnimesh.toggle_side_by_side()
            except (RuntimeError, AttributeError) as exc:
                logger.debug("Side-by-side reset skipped before simulator start: %s", exc)

        bdata = getattr(context, "blend_data", None) or (bpy.data if bpy and hasattr(bpy, "data") else None)
        if bdata is None:
            return {"CANCELLED"}
        tracked_count = LODSimulatorEngine.index_scene_assets(context.scene, blend_data=bdata)
        if tracked_count == 0:
            if hasattr(self, "report"):
                self.report({"WARNING"}, "No LOD collections found in scene. Generate LODs first.")
            props.is_simulator_active = False
            props.is_simulator_running = False
            return {"CANCELLED"}

        props.is_simulator_active = True
        props.is_simulator_running = True
        LOD_OT_toggle_simulator._running = True
        LOD_OT_toggle_simulator._last_cam_sig = None

        wm = context.window_manager
        timer = wm.event_timer_add(0.1, window=context.window)
        LOD_OT_toggle_simulator._active_timer = timer
        wm.modal_handler_add(self)

        # Evaluate initial tick immediately so UI status reflects current distance at once
        try:
            self.tick_simulation(context, props)
        except Exception as exc:
            logger.debug("Initial simulation tick exception: %s", exc)
            self.cancel_simulation(context)
            return {"CANCELLED"}

        if hasattr(self, "report"):
            self.report({"INFO"}, f"LOD Simulator started (Tracking {tracked_count} asset groups at 10Hz)")
        return {"RUNNING_MODAL"}

    def cancel(self, context: Any) -> None:
        """Blender external modal abort hook (e.g. File -> New or window close)."""
        LOD_OT_toggle_simulator.stop_if_running(context)

    def cancel_simulation(self, context: Any) -> set[str]:
        LOD_OT_toggle_simulator.stop_if_running(context)
        if context and hasattr(context, "screen") and context.screen:
            for area in context.screen.areas:
                if area.type == "VIEW_3D":
                    area.tag_redraw()

        if hasattr(self, "report"):
            self.report({"INFO"}, "LOD Simulator stopped. Restored LOD0 visibility.")
        return {"FINISHED"}


class LOD_OT_reset_virtual_distance(Operator):
    """Reset virtual distance override and restore default viewport LOD visibility"""

    bl_idname = "omnimesh.reset_virtual_distance"
    bl_label = "Reset Distance"
    bl_description = "Reset virtual inspection distance to 0m and restore LOD0 viewport visibility"
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context: Any) -> bool:
        return bool(bpy and context and hasattr(context.scene, "lod_tool"))

    def execute(self, context: Any) -> set[Any]:
        if not context or not context.scene:
            return {"CANCELLED"}
        props = getattr(context.scene, "lod_tool", None)
        if not props:
            return {"CANCELLED"}

        props.virtual_distance_override = 0.0
        props.last_scrub_status = ""
        bdata = getattr(context, "blend_data", None) or (bpy.data if bpy and hasattr(bpy, "data") else None)
        if bdata is not None:
            LODSimulatorEngine.reset_distance_scrub(context, blend_data=bdata)

        screen = getattr(context, "screen", None)
        if screen:
            for area in getattr(screen, "areas", []):
                if getattr(area, "type", "") == "VIEW_3D":
                    area.tag_redraw()

        return {"FINISHED"}


# Alias class for backward compatibility
class LOD_OT_toggle_live_simulator(Operator):
    """Alias operator for backward compatibility delegating to primary operator."""

    bl_idname = "omnimesh.toggle_live_simulator"
    bl_label = "Toggle LOD Simulator"
    bl_description = "Toggle real-time distance-based LOD visibility switching in the 3D Viewport"
    bl_options = {"INTERNAL"}

    def execute(self, context: Any) -> set[Any]:
        ops: Any = getattr(bpy, "ops", None)
        if ops and hasattr(ops.omnimesh, "toggle_simulator"):
            return ops.omnimesh.toggle_simulator()
        return {"CANCELLED"}


SIMULATOR_CLASSES = (
    LOD_OT_toggle_simulator,
    LOD_OT_toggle_live_simulator,
    LOD_OT_reset_virtual_distance,
)


def register_simulator_ops() -> None:
    register_classes(bpy, SIMULATOR_CLASSES, logger_inst=logger)


def unregister_simulator_ops() -> None:
    ctx = bpy.context if bpy else None
    LOD_OT_toggle_simulator.stop_if_running(ctx)
    unregister_classes(bpy, SIMULATOR_CLASSES, logger_inst=logger)
