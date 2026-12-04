"""
OmniMesh PBR Billboard Impostor Baking Engine.
Blender 5.0+ & 5.2 LTS Compatible.

Provides:
- EphemeralBakeSceneGuard: 100% isolated temporary bake scene protecting user camera/render settings.
- ImpostorCameraRig: Orthographic bounding-sphere framing orbit with exact frustum bounds.
- ImpostorShaderHarness: Unlit Emission overrides for BaseColor, Camera-Space Tangent Normals, and ORM.
- ImpostorAtlasBaker: Sequenced multi-angle rendering, sub-tile local morphological dilation,
  atlas compositing, and direct PBR image file export.
"""

from __future__ import annotations

from collections.abc import Callable
import logging
import math
import os
import tempfile
from typing import TYPE_CHECKING, Any, Optional, cast

import numpy as np

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import bpy
    from bpy.types import BlendData
    import mathutils
    from mathutils import Matrix, Vector
else:
    try:
        import bpy
        import mathutils
        from mathutils import Matrix, Vector
    except ImportError:
        bpy = None
        mathutils = None
        Matrix = None
        from .impostor_math import Vector
    BlendData = object

from .compat import get_scene_cycles
from .exceptions import ImpostorBakeError
from .impostor_harness import ImpostorShaderHarness
from .impostor_math import ImpostorMath, normalize_impostor_grid_size
from .impostor_ortho_baker import (
    apply_override_materials,
    finalize_orm_tile,
    load_rendered_tile_u8,
    restore_override_materials,
)
from .impostor_rig import EphemeralBakeSceneGuard, ImpostorCameraRig
from .impostor_selected_baker import bake_selected_to_active_impostor
from .png_writer import write_png_direct


def _set_render_engine(scene: bpy.types.Scene, engine_name: str) -> None:
    """Assigns the scene render engine while isolating Blender stub typing quirks."""
    cast(Any, scene.render).engine = engine_name


def _set_cycles_device(scene: bpy.types.Scene | None, device: str) -> None:
    """Sets the Cycles render device ('GPU' or 'CPU') when scene Cycles settings are present."""
    cycles_settings = get_scene_cycles(scene)
    if cycles_settings is not None:
        cycles_settings.device = device


def _set_bake_view_transform(bake_scene: bpy.types.Scene, view_transform: str) -> None:
    """Configures view_transform ('Standard' or 'Raw') on an ephemeral bake scene."""
    if not bake_scene.view_settings:
        return
    try:
        cast(Any, bake_scene.view_settings).view_transform = view_transform
    except (TypeError, ValueError, AttributeError) as exc:
        logger.debug("Failed setting view_transform on bake scene: %s", exc)


def _render_bake_scene(
    bake_scene: bpy.types.Scene,
    ctx: bpy.types.Context | None,
    *,
    animation: bool = False,
) -> None:
    """Renders an ephemeral bake scene frame or animation cleanly with optional context override."""
    win = ctx.window if ctx else None
    if win and ctx:
        try:
            with cast(Any, ctx).temp_override(scene=bake_scene, window=win):
                bpy.ops.render.render(animation=animation, write_still=not animation, scene=bake_scene.name)
                return
        except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
            logger.debug("Render temp_override fallback: %s", exc)
    bpy.ops.render.render(animation=animation, write_still=not animation, scene=bake_scene.name)


class ImpostorAtlasBaker:
    """
    Orchestrates the Impostor atlas generation pipeline.
    Bakes BaseColor, Camera-Space Tangent Normal, and ORM maps across required views,
    applies tile-local morphological dilation, packs the atlas, and writes PNG files.
    """

    @classmethod
    def get_view_angles_for_mode(cls, mode: str, grid_size: int = 8) -> list[tuple[float, float, tuple[int, int]]]:
        angles: list[tuple[float, float, tuple[int, int]]] = []

        if mode in {"STAR_QUADS", "ORTHO_3_AXES"}:
            return [(0.0, 0.0, (0, 0)), (math.radians(90.0), 0.0, (1, 0)), (0.0, math.radians(90.0), (0, 1))]
        if mode not in {"OCTAHEDRAL_HEMI", "OCTAHEDRAL_SPHERE"}:
            return [(0.0, 0.0, (0, 0)), (math.radians(90.0), 0.0, (1, 0))]

        grid_n = normalize_impostor_grid_size(grid_size)
        fn = (
            ImpostorMath.hemi_octahedral_to_vector
            if mode == "OCTAHEDRAL_HEMI"
            else ImpostorMath.full_octahedral_to_vector
        )
        for row in range(grid_n):
            for col in range(grid_n):
                vec = fn((col + 0.5) / float(grid_n), (row + 0.5) / float(grid_n))
                angles.append(
                    (math.atan2(vec[0], -vec[1]), math.atan2(vec[2], max(1e-6, math.hypot(vec[0], vec[1]))), (col, row))
                )
        return angles

    @classmethod
    def get_grid_dimensions(cls, mode: str, grid_size: int = 8) -> tuple[int, int]:
        if mode in {"STAR_QUADS", "ORTHO_3_AXES"}:
            return 2, 2
        elif mode in {"OCTAHEDRAL_HEMI", "OCTAHEDRAL_SPHERE"}:
            grid_n = normalize_impostor_grid_size(grid_size)
            return grid_n, grid_n
        return 2, 1

    @classmethod
    def compose_atlas_array(
        cls,
        tiles: list[tuple[np.ndarray, tuple[int, int]]],
        grid_cols: int,
        grid_rows: int,
        tile_w: int,
        tile_h: int,
        dilation_iterations: int = 4,
    ) -> np.ndarray:
        atlas_w = grid_cols * tile_w
        atlas_h = grid_rows * tile_h
        atlas = np.zeros((atlas_h, atlas_w, 4), dtype=np.uint8)

        for tile_data, (col, row) in tiles:
            if dilation_iterations > 0 and tile_data.dtype == np.uint8:
                float_tile = tile_data.astype(np.float32) / 255.0
                dilated_float = ImpostorMath.morphological_dilate_rgb(float_tile, iterations=dilation_iterations)
                processed_tile = (dilated_float * 255.0 + 0.5).clip(0, 255).astype(np.uint8)
            else:
                processed_tile = tile_data

            y_start = row * tile_h
            x_start = col * tile_w
            h_clamp = min(tile_h, processed_tile.shape[0])
            w_clamp = min(tile_w, processed_tile.shape[1])
            atlas[y_start : y_start + h_clamp, x_start : x_start + w_clamp] = processed_tile[:h_clamp, :w_clamp]

        return atlas

    @classmethod
    def configure_cycles_compute_device(
        cls, scene: bpy.types.Scene | None, context: bpy.types.Context | None = None
    ) -> tuple[str, list[str]]:
        """
        Automatically probes and configures the optimal compute device for Cycles baking.
        Supports NVIDIA (OptiX, CUDA), Apple Silicon (Metal), AMD (HIP), Intel (oneAPI),
        and safely falls back to CPU if no compatible GPU hardware is detected.
        """
        if not bpy:
            return "CPU", ["CPU"]

        backend_priority = ["OPTIX", "METAL", "HIP", "ONEAPI", "CUDA"]
        try:
            ctx = context
            prefs = ctx.preferences if ctx else None
            addons = prefs.addons if prefs else None
            cycles_addon = addons.get("cycles") if addons else None
            if cycles_addon and cycles_addon.preferences:
                cpref = cast(Any, cycles_addon.preferences)
                try:
                    avail = {item[0] for item in cpref.get_device_types(ctx)} if ctx else set()
                except AttributeError:
                    avail = set()
                for backend in backend_priority:
                    if backend in avail:
                        try:
                            cpref.compute_device_type = backend
                            cpref.get_devices()
                            active_devs = [d for d in (cpref.devices or ()) if d.type == backend]
                            if active_devs:
                                for d in active_devs:
                                    d.use = True
                                _set_cycles_device(scene, "GPU")
                                dev_names = [str(d.name) for d in active_devs]
                                logger.info("Configured Cycles GPU baking: %s (%s)", backend, ", ".join(dev_names))
                                return backend, dev_names
                        except (RuntimeError, AttributeError, TypeError, ValueError) as b_err:
                            logger.debug("Cycles backend %s failed: %s", backend, b_err)
                cpref.compute_device_type = "NONE"
        except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
            logger.debug("Failed configuring Cycles compute device: %s", exc)

        _set_cycles_device(scene, "CPU")
        return "CPU", ["CPU"]

    @staticmethod
    def _collect_mesh_coords(mesh_objs: list[bpy.types.Object]) -> list[Vector]:
        """Collects world-space bounding-box corners or vertices across target objects."""
        all_coords: list[Vector] = []
        for obj in mesh_objs:
            obj_data = cast("bpy.types.Mesh | None", obj.data)
            if obj.bound_box:
                all_coords.extend([obj.matrix_world @ Vector(c) for c in obj.bound_box])
            elif obj_data and obj_data.vertices:
                all_coords.extend([obj.matrix_world @ v.co for v in obj_data.vertices])
        return all_coords or [Vector((-1.0, -1.0, -1.0)), Vector((1.0, 1.0, 1.0))]

    @staticmethod
    def _keyframe_octahedral_orbit(
        cam_obj: bpy.types.Object,
        center: Vector,
        dist: float,
        grid_size: int,
        fn_vec: Callable[[float, float], Vector],
    ) -> None:
        """Keyframes camera location and orientation across frames 1..grid_size^2."""
        total_frames = grid_size * grid_size
        for frame_idx in range(1, total_frames + 1):
            col, row = (frame_idx - 1) % grid_size, (frame_idx - 1) // grid_size
            u, v = (col + 0.5) / float(grid_size), (row + 0.5) / float(grid_size)
            dir_vec = fn_vec(u, v)
            cam_obj.location = (
                Vector((center[0], center[1], center[2])) + Vector((dir_vec[0], dir_vec[1], dir_vec[2])) * dist
            )
            right, up, forward = ImpostorMath.compute_camera_basis(dir_vec)
            basis_rows = (
                (right.x, right.y, right.z),
                (up.x, up.y, up.z),
                (-forward.x, -forward.y, -forward.z),
            )
            cam_obj.rotation_euler = Matrix(basis_rows).transposed().to_euler()
            cam_obj.keyframe_insert(data_path="location", frame=frame_idx)
            cam_obj.keyframe_insert(data_path="rotation_euler", frame=frame_idx)

    @staticmethod
    def _render_octahedral_passes(
        bake_scene: bpy.types.Scene,
        mesh_objs: list[bpy.types.Object],
        passes: list[tuple[str, str]],
        grid_size: int,
        radius: float,
        dist: float,
        target_engine: str,
        temp_dir: str,
        context: bpy.types.Context | None,
        *,
        blend_data: BlendData,
    ) -> dict[str, dict[tuple[int, int], np.ndarray]]:
        """Executes animation renders for each unlit shader harness pass and loads tile arrays."""
        total_frames = grid_size * grid_size
        raw_tiles: dict[str, dict[tuple[int, int], np.ndarray]] = {pname: {} for pname, _ in passes}
        bdata_imgs = blend_data.images if blend_data is not None else None

        for chan_name, harness_layer in passes:
            saved_materials = apply_override_materials(
                mesh_objs, harness_layer, target_engine, radius, dist, blend_data
            )
            try:
                chan_prefix = os.path.join(temp_dir, f"{chan_name}_")
                bake_scene.render.filepath = chan_prefix
                bake_scene.render.image_settings.file_format = "PNG"
                bake_scene.render.image_settings.color_mode = "RGBA"
                _set_bake_view_transform(bake_scene, "Standard" if chan_name == "BaseColor" else "Raw")
                try:
                    _render_bake_scene(bake_scene, context, animation=True)
                except (RuntimeError, ValueError) as render_exc:
                    raise ImpostorBakeError(
                        f"Octahedral animation render failed for pass '{chan_name}': {render_exc}"
                    ) from render_exc

                for frame_idx in range(1, total_frames + 1):
                    col, row = (frame_idx - 1) % grid_size, (frame_idx - 1) // grid_size
                    frame_file = f"{chan_prefix}{frame_idx:04d}.png"
                    loaded_tile = load_rendered_tile_u8(frame_file, bdata_imgs)
                    if loaded_tile is not None:
                        raw_tiles[chan_name][(col, row)] = loaded_tile
            finally:
                restore_override_materials(saved_materials, blend_data)

        return raw_tiles

    @staticmethod
    def _compose_octahedral_tiles(
        raw_tiles: dict[str, dict[tuple[int, int], np.ndarray]],
        grid_size: int,
        target_engine: str,
        dilation_iterations: int,
    ) -> dict[str, list[tuple[np.ndarray, tuple[int, int]]]]:
        """Merges Depth into Normal.A and applies opacity-masked dilation to every view tile."""
        composed_tiles: dict[str, list[tuple[np.ndarray, tuple[int, int]]]] = {
            "BaseColor": [],
            "Normal": [],
            "ORM": [],
        }
        total_frames = grid_size * grid_size

        for frame_idx in range(1, total_frames + 1):
            coord = ((frame_idx - 1) % grid_size, (frame_idx - 1) // grid_size)
            base_tile = raw_tiles["BaseColor"].get(coord)
            norm_tile = raw_tiles["Normal"].get(coord)
            if base_tile is None or norm_tile is None:
                continue

            depth_tile = raw_tiles["Depth"].get(coord)
            orm_tile = raw_tiles["ORM"].get(coord)
            opacity_mask = base_tile[:, :, 3] > 2

            if depth_tile is not None:
                norm_depth = np.dstack([norm_tile[:, :, :3], depth_tile[:, :, 0]])
                norm_depth[~opacity_mask, 3] = 255
            else:
                norm_depth = norm_tile

            if dilation_iterations > 0:
                dilate_fn = ImpostorMath.morphological_dilate_channels
                base_rgb = dilate_fn(base_tile[:, :, :3], opacity_mask, iterations=dilation_iterations)
                base_proc = np.dstack([base_rgb, base_tile[:, :, 3]])
                norm_proc = dilate_fn(norm_depth, opacity_mask, iterations=dilation_iterations)
            else:
                base_proc, norm_proc = base_tile, norm_depth

            orm_proc = (
                finalize_orm_tile(orm_tile, opacity_mask, target_engine, dilation_iterations)
                if orm_tile is not None
                else np.zeros_like(base_tile)
            )
            composed_tiles["BaseColor"].append((base_proc, coord))
            composed_tiles["Normal"].append((norm_proc, coord))
            composed_tiles["ORM"].append((orm_proc, coord))

        return composed_tiles

    @staticmethod
    def _export_ue5_impostor_guide(
        base_name: str,
        output_dir: str,
        grid_size: int,
        radius: float,
        center: Vector,
        mode: str,
    ) -> str | None:
        """Writes companion Unreal Engine 5 octahedral setup notes beside baked atlases."""
        try:
            try:
                from ..exporters.shaders.unreal_octahedral import generate_ue5_setup_guide
            except (ImportError, ValueError):
                from exporters.shaders.unreal_octahedral import generate_ue5_setup_guide

            center_tup = (float(center.x), float(center.y), float(center.z))
            guide_text = generate_ue5_setup_guide(
                base_name=base_name,
                grid_size=grid_size,
                sphere_radius=float(radius),
                sphere_center=center_tup,
                mode=mode,
            )
            guide_path = os.path.join(output_dir, f"README_{base_name}_UE5_SETUP.txt")
            with open(guide_path, "w", encoding="utf-8") as gf:
                gf.write(guide_text)
            return guide_path
        except (OSError, UnicodeError, ImportError, ValueError) as e:
            logger.warning("Could not generate UE5 setup guide: %s", e)
            return None

    @classmethod
    def bake_octahedral_animation_atlas(
        cls,
        mesh_objs: list[bpy.types.Object],
        base_name: str,
        output_dir: str,
        mode: str = "OCTAHEDRAL_HEMI",
        atlas_resolution: int = 2048,
        target_engine: str = "UE5",
        dilation_iterations: int = 4,
        grid_size: int = 8,
        context: bpy.types.Context | None = None,
        *,
        blend_data: BlendData,
    ) -> dict[str, str]:
        """
        Bakes an NxN Octahedral Impostor atlas using an ephemeral animation timeline render.
        Executes 4 unlit passes: BaseColor, Normal, Depth, and ORM.
        Packs normalized planar Z-depth into Normal.Alpha for UE5 Pixel Depth Offset (PDO).
        Applies BaseColor-mask-driven morphological dilation across all channels.
        Exports companion UE5 integration guide (README_UE5_SETUP.txt).
        """
        if not bpy or not mesh_objs:
            return {}

        from .impostor import resolve_impostor_export_dir

        bdata = blend_data
        output_dir = resolve_impostor_export_dir(output_dir, blend_data=bdata)
        results: dict[str, str] = {}

        all_coords = cls._collect_mesh_coords(mesh_objs)
        grid_size = normalize_impostor_grid_size(grid_size)
        center, radius, ortho_scale = ImpostorCameraRig.compute_rig_parameters(all_coords)
        tile_res = max(32, atlas_resolution // grid_size)
        total_frames = grid_size * grid_size
        dist = radius * 2.5

        fn_vec = (
            ImpostorMath.hemi_octahedral_to_vector
            if mode == "OCTAHEDRAL_HEMI"
            else ImpostorMath.full_octahedral_to_vector
        )

        with EphemeralBakeSceneGuard(
            scene_name=f"{base_name}_BakeScene", context=context, blend_data=bdata
        ) as bake_scene:
            if not bake_scene:
                return {}

            cls.configure_cycles_compute_device(bake_scene, context=context)
            for obj in mesh_objs:
                if obj.name not in bake_scene.collection.objects:
                    bake_scene.collection.objects.link(obj)

            cam_obj = ImpostorCameraRig.setup_camera(
                bake_scene, center, radius, ortho_scale, angle_rad=0.0, pitch_rad=0.0, blend_data=bdata
            )
            if not cam_obj:
                raise ImpostorBakeError("Failed to initialize bake camera.")

            cls._keyframe_octahedral_orbit(cam_obj, center, dist, grid_size, fn_vec)
            bake_scene.render.resolution_x, bake_scene.render.resolution_y = tile_res, tile_res
            bake_scene.render.resolution_percentage = 100
            bake_scene.frame_start, bake_scene.frame_end = 1, total_frames

            passes = [("BaseColor", "BASE_COLOR"), ("Normal", "NORMAL"), ("Depth", "DEPTH"), ("ORM", "ORM")]
            with tempfile.TemporaryDirectory() as temp_dir:
                raw_tiles = cls._render_octahedral_passes(
                    bake_scene,
                    mesh_objs,
                    passes,
                    grid_size,
                    radius,
                    dist,
                    target_engine,
                    temp_dir,
                    context,
                    blend_data=bdata,
                )

            composed_tiles = cls._compose_octahedral_tiles(raw_tiles, grid_size, target_engine, dilation_iterations)
            output_maps = [
                ("BaseColor", f"T_{base_name}_Impostor_BaseColor.png"),
                ("Normal", f"T_{base_name}_Impostor_Normal.png"),
                ("ORM", f"T_{base_name}_Impostor_ORM.png"),
            ]
            for chan_key, out_fname in output_maps:
                atlas_u8 = cls.compose_atlas_array(
                    composed_tiles[chan_key],
                    grid_cols=grid_size,
                    grid_rows=grid_size,
                    tile_w=tile_res,
                    tile_h=tile_res,
                    dilation_iterations=0,
                )
                out_path = os.path.join(output_dir, out_fname)
                write_png_direct(out_path, atlas_u8)
                results[chan_key] = out_path

        if target_engine.upper() in {"UE5", "ALL"}:
            guide_path = cls._export_ue5_impostor_guide(base_name, output_dir, grid_size, radius, center, mode)
            if guide_path:
                results["UE5_Guide"] = guide_path

        results["sphere_radius"] = str(radius)
        results["sphere_center"] = f"{center.x:.4f},{center.y:.4f},{center.z:.4f}"
        return results

    @classmethod
    def bake_impostor_textures(
        cls,
        mesh_objs: list[bpy.types.Object],
        base_name: str,
        output_dir: str,
        mode: str = "14_PLANES",
        atlas_resolution: int = 2048,
        target_engine: str = "UE5",
        dilation_iterations: int = 4,
        impostor_obj: Optional[bpy.types.Object] = None,
        context: bpy.types.Context | None = None,
        grid_size: int = 8,
        *,
        blend_data: BlendData,
    ) -> dict[str, str]:
        """
        Bakes BaseColor, Tangent Normal, and ORM (AO/Roughness/Metallic) maps using Cycles Selected-to-Active
        or NxN animation timeline rendering for Octahedral Impostors.
        """
        if not bpy or not mesh_objs:
            return {}

        bdata = blend_data
        norm_grid = normalize_impostor_grid_size(grid_size)
        if mode in {"OCTAHEDRAL_HEMI", "OCTAHEDRAL_SPHERE"}:
            return cls.bake_octahedral_animation_atlas(
                mesh_objs=mesh_objs,
                base_name=base_name,
                output_dir=output_dir,
                mode=mode,
                atlas_resolution=atlas_resolution,
                target_engine=target_engine,
                dilation_iterations=dilation_iterations,
                grid_size=norm_grid,
                context=context,
                blend_data=bdata,
            )

        from .impostor import resolve_impostor_export_dir

        output_dir = resolve_impostor_export_dir(output_dir, blend_data=bdata)

        bdata_objs = bdata.objects if bdata else None
        target_impostor = impostor_obj or (bdata_objs.get(f"{base_name}_LOD_Impostor") if bdata_objs else None)
        if not target_impostor:
            logger.warning("No target impostor object found for baking '%s'", base_name)
            return {}

        # Calculate bounding dimensions to set ray cast distance
        all_coords = []
        for obj in mesh_objs:
            obj_data = cast("bpy.types.Mesh | None", obj.data)
            if obj.bound_box:
                all_coords.extend([obj.matrix_world @ Vector(c) for c in obj.bound_box])
            elif obj_data and obj_data.vertices:
                all_coords.extend([obj.matrix_world @ v.co for v in obj_data.vertices])

        max_span = max((max(c[i] for c in all_coords) - min(c[i] for c in all_coords) for i in range(3)), default=4.0)

        imp_data = cast("bpy.types.Mesh | None", target_impostor.data)
        if (
            mode in {"ORTHO_3_AXES", "STAR_QUADS", "CROSS_QUADS"}
            and imp_data is not None
            and imp_data.polygons is not None
            and len(imp_data.polygons) == 6
            and imp_data.uv_layers is not None
            and len(imp_data.uv_layers) > 0
        ):
            from .impostor_ortho_baker import bake_ortho_quads_atlas

            return bake_ortho_quads_atlas(
                mesh_objs=mesh_objs,
                target_impostor=target_impostor,
                base_name=base_name,
                output_dir=output_dir,
                res=max(256, int(atlas_resolution)),
                max_span=max_span,
                target_engine=target_engine,
                dilation_iterations=dilation_iterations,
                configure_cycles_fn=cls.configure_cycles_compute_device,
                set_view_transform_fn=_set_bake_view_transform,
                render_still_fn=lambda sc, ctx: _render_bake_scene(sc, ctx, animation=False),
                context=context,
                blend_data=bdata,
            )

        return bake_selected_to_active_impostor(
            mesh_objs=mesh_objs,
            target_impostor=target_impostor,
            base_name=base_name,
            output_dir=output_dir,
            atlas_resolution=atlas_resolution,
            max_span=max_span,
            configure_cycles_fn=cls.configure_cycles_compute_device,
            set_render_engine_fn=_set_render_engine,
            context=context,
            blend_data=bdata,
            bpy_mod=bpy,
        )


__all__ = ["EphemeralBakeSceneGuard", "ImpostorCameraRig", "ImpostorShaderHarness", "ImpostorAtlasBaker"]
