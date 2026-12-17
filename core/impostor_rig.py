"""
OmniMesh Ephemeral Bake Scene Guard & Orthographic Camera Rig for Impostor Baking.
Blender 5.0+ & 5.2 LTS Compatible.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import logging
import math
from typing import TYPE_CHECKING, cast

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import bpy
    from bpy.types import BlendData
    from mathutils import Matrix, Vector
else:
    try:
        import bpy
        from mathutils import Matrix, Vector
    except ImportError:
        bpy = None
        Matrix = None
        from .impostor_math import Vector
    BlendData = object

from .compat import (
    get_scene_cycles,
    get_scene_eevee,
    remove_datablock_safe,
    run_cleanup_step,
    set_render_engine,
    set_socket_default_value,
)
from .exceptions import DependencyInjectionError, ImpostorBakeError
from .impostor_math import ImpostorMath
from .lod_protocols import CyclesSettingsProtocol
from .metrics import compute_bounding_sphere


def _apply_cycles_unlit_settings(cycles: CyclesSettingsProtocol, sample_count: int) -> None:
    """Applies minimal, noiseless unlit Cycles settings via typed protocol."""
    cycles.samples = sample_count
    cycles.use_adaptive_sampling = False
    cycles.use_denoising = False
    cycles.max_bounces = 0
    cycles.diffuse_bounces = 0
    cycles.glossy_bounces = 0
    cycles.transmission_bounces = 0
    cycles.volume_bounces = 0
    cycles.transparent_max_bounces = 16
    cycles.device = "CPU"


def _configure_bake_render_engine(bake_scene: bpy.types.Scene, is_bg: bool) -> None:
    """Selects Cycles for accurate multi-layer transparency compositing, falling back to EEVEE only if unavailable."""
    render = bake_scene.render
    if not render:
        return
    render.film_transparent = True
    render.dither_intensity = 0.0
    render.use_persistent_data = True
    cycles = get_scene_cycles(bake_scene)
    eevee = get_scene_eevee(bake_scene)
    sample_count = 4 if is_bg else 8
    engine_errors: list[str] = []
    for eng in ("CYCLES", "BLENDER_EEVEE"):
        try:
            set_render_engine(render, eng)
            if render.engine != eng:
                engine_errors.append(f"{eng}: engine assignment ignored")
                continue
            if eng == "CYCLES" and cycles is not None:
                _apply_cycles_unlit_settings(cycles, sample_count)
            elif eevee is not None:
                eevee.taa_render_samples = 1
            return
        except (TypeError, ValueError, AttributeError, RuntimeError) as eng_err:
            engine_errors.append(f"{eng}: {eng_err}")
    raise ImpostorBakeError(
        f"No compatible bake render engine could be configured ({'; '.join(engine_errors)})."
    )


class EphemeralBakeSceneGuard:
    """
    Context manager creating an isolated temporary Blender Scene.
    Guarantees that active user cameras, lighting, world settings, and render engines
    remain completely unpolluted during baking passes.
    """

    def __init__(
        self,
        scene_name: str = "OMNIMESH_TEMP_BAKE",
        orig_scene: bpy.types.Scene | None = None,
        context: bpy.types.Context | None = None,
        *,
        blend_data: BlendData,
    ):
        if blend_data is None:
            raise DependencyInjectionError("blend_data must not be None.")
        self.temp_scene_name = scene_name
        self.context = context
        self.orig_scene = orig_scene
        self.bake_scene: bpy.types.Scene | None = None
        self.blend_data = blend_data

    def _setup_black_world(self) -> None:
        """Creates and assigns an unlit pure-black world background on self.bake_scene."""
        if self.bake_scene is None:
            return
        bdata_worlds = self.blend_data.worlds
        if bdata_worlds is None:
            return
        world = bdata_worlds.new(f"{self.temp_scene_name}_World")
        world.use_nodes = True
        if world.node_tree and world.node_tree.nodes:
            bg = world.node_tree.nodes.get("Background")
            if bg and bg.inputs is not None and "Color" in bg.inputs:
                set_socket_default_value(bg.inputs["Color"], (0.0, 0.0, 0.0, 1.0))
        self.bake_scene.world = world

    def __enter__(self) -> bpy.types.Scene | None:
        ctx = self.context
        bdata = self.blend_data
        bdata_scenes = bdata.scenes
        if bdata_scenes is None:
            return None

        if self.orig_scene is None:
            ctx_scene = ctx.scene if ctx else None
            self.orig_scene = ctx_scene or (bdata_scenes[0] if len(bdata_scenes) > 0 else None)

        self.bake_scene = bdata_scenes.new(self.temp_scene_name)
        if self.bake_scene is None:
            return None

        setup_ok = False
        try:
            is_bg = bool(bpy.app.background) if bpy else False
            _configure_bake_render_engine(self.bake_scene, is_bg)
            self._setup_black_world()
            win = ctx.window if ctx else None
            if win is not None:
                win.scene = self.bake_scene
            setup_ok = True
            return self.bake_scene
        finally:
            if not setup_ok:
                self.__exit__(None, None, None)

    def __exit__(self, exc_type: type[BaseException] | None, exc_val: BaseException | None, exc_tb: object) -> None:
        ctx = self.context
        bdata = self.blend_data
        bdata_objs = bdata.objects
        bdata_cams = bdata.cameras
        bdata_worlds = bdata.worlds
        bdata_scenes = bdata.scenes
        bdata_actions = bdata.actions
        cleanup_warnings: list[str] = []

        win = ctx.window if ctx else None
        if self.orig_scene is not None and win is not None:
            orig_scene = self.orig_scene
            run_cleanup_step(cleanup_warnings, "restore_window_scene", lambda: setattr(win, "scene", orig_scene))

        if self.bake_scene is not None:
            cam_obj = self.bake_scene.camera
            if cam_obj is not None:
                cam_data = cast("bpy.types.Camera | None", cam_obj.data)
                cam_action = cam_obj.animation_data.action if cam_obj.animation_data else None
                self.bake_scene.camera = None
                if bdata_objs is not None:
                    remove_datablock_safe(bdata_objs, cam_obj, do_unlink=True, label="bake camera obj")
                if cam_data is not None and bdata_cams is not None:
                    remove_datablock_safe(bdata_cams, cam_data, do_unlink=True, label="bake camera data")
                if cam_action is not None and bdata_actions is not None:
                    remove_datablock_safe(bdata_actions, cam_action, only_if_unused=True, label="bake camera action")
            if self.bake_scene.world is not None:
                world = self.bake_scene.world
                self.bake_scene.world = None
                if bdata_worlds is not None:
                    remove_datablock_safe(bdata_worlds, world, do_unlink=True, label="bake world")
            if bdata_scenes is not None:
                remove_datablock_safe(bdata_scenes, self.bake_scene, do_unlink=True, label="bake scene")
            self.bake_scene = None

        if cleanup_warnings:
            logger.debug("Ephemeral bake scene cleanup notices: %s", "; ".join(cleanup_warnings))


class ImpostorCameraRig:
    """
    Manages an orthographic camera orbiting an asset bounding sphere center.
    Calculates exact frustum bounds to prevent clipping at any rotation angle.
    """

    @staticmethod
    def compute_rig_parameters(coords: Sequence[Sequence[float] | Vector]) -> tuple[Vector, float, float]:
        center, radius = compute_bounding_sphere(coords)
        radius = max(0.25, float(radius))
        # 4% margin ensures grazing silhouette edges are not clipped by orthographic frustum
        ortho_scale = 2.0 * radius * 1.04
        return Vector((center[0], center[1], center[2])), radius, ortho_scale

    @staticmethod
    def _ensure_scene_camera(
        scene: bpy.types.Scene,
        blend_data: BlendData,
    ) -> tuple[bpy.types.Object, bpy.types.Camera] | tuple[None, None]:
        """Returns or creates the orthographic bake camera and its datablock with rollback on failure."""
        bdata_cams = blend_data.cameras
        bdata_objs = blend_data.objects
        if scene.camera is not None and scene.camera.data is not None:
            return scene.camera, cast("bpy.types.Camera", scene.camera.data)
        if bdata_cams is None or bdata_objs is None:
            return None, None

        cam_data = cast("bpy.types.Camera", bdata_cams.new("OMNIMESH_Bake_Cam"))
        cam_linked = False
        try:
            cam_obj = bdata_objs.new("OMNIMESH_Bake_Cam_Obj", cam_data)
            if scene.collection and scene.collection.objects is not None:
                scene.collection.objects.link(cam_obj)
            scene.camera = cam_obj
            cam_linked = True
            return cam_obj, cam_data
        finally:
            if not cam_linked:
                remove_datablock_safe(bdata_cams, cam_data, do_unlink=True, label="bake camera data rollback")

    @classmethod
    def setup_camera(
        cls,
        scene: bpy.types.Scene | None,
        center: Sequence[float] | Vector,
        radius: float,
        ortho_scale: float,
        angle_rad: float = 0.0,
        pitch_rad: float = 0.0,
        *,
        blend_data: BlendData,
    ) -> bpy.types.Object | None:
        if blend_data is None:
            raise DependencyInjectionError("blend_data must not be None.")
        if scene is None:
            return None

        cam_obj, cam_data = cls._ensure_scene_camera(scene, blend_data)
        if cam_obj is None or cam_data is None:
            return None

        cam_data.type = "ORTHO"
        cam_data.ortho_scale = ortho_scale
        dist = radius * 2.5
        cam_data.clip_start = max(0.001, dist - radius * 1.5)
        cam_data.clip_end = dist + radius * 1.5

        cp = math.cos(pitch_rad)
        center_v = Vector((center[0], center[1], center[2]))
        offset = Vector((dist * cp * math.sin(angle_rad), -dist * cp * math.cos(angle_rad), dist * math.sin(pitch_rad)))
        cam_obj.location = center_v + offset
        if offset.length_squared >= 1e-12:
            right, up, forward = ImpostorMath.compute_camera_basis(offset)
            if Matrix is not None:
                basis_rows = (
                    (right.x, right.y, right.z),
                    (up.x, up.y, up.z),
                    (-forward.x, -forward.y, -forward.z),
                )
                cam_obj.rotation_euler = Matrix(basis_rows).transposed().to_euler()
            else:
                sy = max(-1.0, min(1.0, -float(right[2])))
                ry = math.asin(sy)
                if abs(abs(sy) - 1.0) > 1e-6:
                    rx = math.atan2(float(up[2]), -float(forward[2]))
                    rz = math.atan2(float(right[1]), float(right[0]))
                else:
                    rx = math.atan2(float(forward[1]), float(up[1]))
                    rz = 0.0
                cam_obj.rotation_euler = (rx, ry, rz)

        return cam_obj


def _restore_impostor_bake_state(
    *,
    muted_unbound_nodes: list[tuple[bpy.types.Node, bool]],
    nodes: bpy.types.Nodes | None,
    bake_slot: bpy.types.Node | None,
    orig_active_node: bpy.types.Node | None,
    temp_images: list[bpy.types.Image],
    bdata_imgs: bpy.types.BlendDataImages,
    orig_vis: list[tuple[bpy.types.Object, bool]],
    vl: bpy.types.ViewLayer | None,
    scene: bpy.types.Scene,
    orig_selected: list[bpy.types.Object],
    orig_active_obj: bpy.types.Object | None,
    restore_render_fn: Callable[[], object],
) -> None:
    """Restores scene, view-layer selection, material, and image state after impostor bake."""
    warnings: list[str] = []

    for n, orig_mute in muted_unbound_nodes:
        run_cleanup_step(warnings, "node_mute", lambda node=n, val=orig_mute: setattr(node, "mute", val))

    if nodes is not None:
        if bake_slot is not None:
            run_cleanup_step(warnings, "bake_slot", lambda: nodes.remove(bake_slot))
        run_cleanup_step(warnings, "active_node", lambda: setattr(nodes, "active", orig_active_node))

    for temp_img in temp_images:
        run_cleanup_step(warnings, "temp_image_buffers", lambda img=temp_img: img.buffers_free())
        run_cleanup_step(warnings, "temp_image", lambda img=temp_img: bdata_imgs.remove(img, do_unlink=True))

    for o, vis in orig_vis:
        run_cleanup_step(warnings, "hide_viewport", lambda obj=o, val=vis: setattr(obj, "hide_viewport", val))

    if vl is not None:
        orig_sel_set = set(orig_selected)
        for o in scene.objects:

            def _sync_select(obj: bpy.types.Object = o) -> None:
                desired = obj in orig_sel_set
                if obj.select_get(view_layer=vl) != desired:
                    obj.select_set(desired, view_layer=vl)

            run_cleanup_step(warnings, "select", _sync_select)
        if vl.objects is not None:
            run_cleanup_step(warnings, "active_obj", lambda: setattr(vl.objects, "active", orig_active_obj))

    run_cleanup_step(warnings, "render_state", restore_render_fn)
    if warnings:
        logger.warning("Impostor bake cleanup warnings (%d): %s", len(warnings), "; ".join(warnings))


__all__ = ["EphemeralBakeSceneGuard", "ImpostorCameraRig", "_restore_impostor_bake_state"]
