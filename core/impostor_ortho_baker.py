"""
Cycles Multi-View Orthographic Camera Atlas Baker for Multi-Plane Impostors (ORTHO_3_AXES / STAR_QUADS).

Replaces Selected-to-Active first-hit raycasting with genuine Cycles orthographic camera
rendering per billboard face so semi-transparent materials (propellers, glass canopies)
composite cleanly over geometry behind them.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
import logging
import math
import os
import tempfile
from typing import TYPE_CHECKING, cast

import numpy as np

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
        from .compat import Vector
    BlendData = object

from .compat import free_image_buffers, remove_datablock_safe, run_cleanup_step, set_euler_rotation
from .exceptions import DependencyInjectionError, ImpostorBakeError
from .impostor_harness import ImpostorShaderHarness
from .impostor_math import ImpostorMath
from .impostor_rig import EphemeralBakeSceneGuard
from .png_writer import write_png_direct

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _OrthoFaceSpec:
    """Describes one billboard face's world-space camera frustum and atlas pixel rect."""

    cam_loc: Vector
    cam_rot_euler: object
    ortho_scale: float
    rect: tuple[int, int, int, int]


def _build_face_spec(
    mesh_data: bpy.types.Mesh,
    poly: bpy.types.MeshPolygon,
    uv_layer: bpy.types.MeshUVLoopLayer,
    mat_w: Matrix,
    res: int,
    cam_distance: float,
) -> _OrthoFaceSpec | None:
    """Computes an orthonormal orthographic camera spec for a single quad face, skipping degenerates."""
    loop_indices = list(poly.loop_indices)
    if len(loop_indices) < 4 or Matrix is None:
        return None

    v0, v1, _v2, v3 = (mesh_data.loops[loop_indices[i]].vertex_index for i in range(4))
    p0 = mat_w @ mesh_data.vertices[v0].co
    p1 = mat_w @ mesh_data.vertices[v1].co
    p2 = mat_w @ mesh_data.vertices[mesh_data.loops[loop_indices[2]].vertex_index].co
    p3 = mat_w @ mesh_data.vertices[v3].co

    right_vec = p1 - p0
    up_vec = p3 - p0
    if right_vec.length < 1e-6 or up_vec.length < 1e-6:
        return None

    cam_right = right_vec.normalized()
    cross_n = cam_right.cross(up_vec.normalized())
    if cross_n.length < 1e-6:
        return None
    face_normal = cross_n.normalized()
    cam_up = face_normal.cross(cam_right).normalized()
    cam_forward = -face_normal

    cam_loc = (p0 + p2) * 0.5 + face_normal * cam_distance
    basis_rows = (
        (cam_right.x, cam_right.y, cam_right.z),
        (cam_up.x, cam_up.y, cam_up.z),
        (-cam_forward.x, -cam_forward.y, -cam_forward.z),
    )
    cam_rot = Matrix(basis_rows).transposed().to_euler()

    us = [float(uv_layer.data[idx].uv[0]) for idx in loop_indices]
    vs = [float(uv_layer.data[idx].uv[1]) for idx in loop_indices]
    u_min, u_max = max(0.0, min(us)), min(1.0, max(us))
    v_min, v_max = max(0.0, min(vs)), min(1.0, max(vs))

    x0 = max(0, min(res - 1, int(math.floor(u_min * res))))
    x1 = max(x0 + 1, min(res, int(math.ceil(u_max * res))))
    y0 = max(0, min(res - 1, int(math.floor((1.0 - v_max) * res))))
    y1 = max(y0 + 1, min(res, int(math.ceil((1.0 - v_min) * res))))

    plane_w = max(0.01, float(right_vec.length))
    plane_h = max(0.01, float(up_vec.length))
    scale_by_h = plane_h * (float(x1 - x0) / float(max(1, y1 - y0)))
    return _OrthoFaceSpec(
        cam_loc=cam_loc, cam_rot_euler=cam_rot, ortho_scale=max(plane_w, scale_by_h), rect=(x0, y0, x1, y1)
    )


def _extract_face_specs(
    target_impostor: bpy.types.Object,
    res: int,
    cam_distance: float,
) -> list[_OrthoFaceSpec]:
    """Extracts 1:1 world-space orthographic camera specs and atlas rects from a 6-face billboard mesh."""
    if res <= 0:
        return []
    mesh_data = cast("bpy.types.Mesh | None", target_impostor.data)
    if mesh_data is None or mesh_data.polygons is None or mesh_data.uv_layers is None or len(mesh_data.uv_layers) == 0:
        return []

    uv_layer = mesh_data.uv_layers.active or mesh_data.uv_layers[0]
    mat_w = target_impostor.matrix_world
    return [
        spec
        for poly in mesh_data.polygons
        if (spec := _build_face_spec(mesh_data, poly, uv_layer, mat_w, res, cam_distance)) is not None
    ]


def _build_mesh_override_materials(
    obj_data: bpy.types.Mesh,
    channel_layer: str,
    target_engine: str,
    radius: float,
    cam_distance: float,
    inflight_overrides: list[bpy.types.Material],
    blend_data: BlendData,
) -> tuple[list[bpy.types.Material | None], list[bpy.types.Material]]:
    """Builds unlit override materials for each material slot on a single Mesh datablock."""
    mats = list(obj_data.materials)
    override_mats: list[bpy.types.Material] = []
    for mat in mats if mats else [None]:
        ov_m = ImpostorShaderHarness.create_unlit_override_material(
            mat,
            channel_layer=channel_layer,
            target_engine=target_engine,
            radius=radius,
            cam_distance=cam_distance,
            blend_data=blend_data,
        )
        if ov_m is not None:
            override_mats.append(ov_m)
            inflight_overrides.append(ov_m)
    return mats, override_mats


def _cleanup_inflight_overrides(
    blend_data: BlendData,
    inflight_overrides: list[bpy.types.Material],
) -> None:
    """Removes partially created override materials after an aborted swap."""
    if blend_data.materials is None:
        return
    for ov_m in inflight_overrides:
        remove_datablock_safe(blend_data.materials, ov_m, do_unlink=True, label="inflight override")


def apply_override_materials(
    mesh_objs: Sequence[bpy.types.Object],
    channel_layer: str,
    target_engine: str,
    radius: float,
    cam_distance: float,
    blend_data: BlendData,
) -> list[tuple[bpy.types.Mesh, list[bpy.types.Material | None], list[bpy.types.Material]]]:
    """Swaps materials once per unique Mesh datablock to unlit pass shaders, rolling back cleanly on failure."""
    if blend_data is None:
        raise DependencyInjectionError("blend_data must not be None.")

    seen_meshes: set[int] = set()
    saved_state: list[tuple[bpy.types.Mesh, list[bpy.types.Material | None], list[bpy.types.Material]]] = []
    inflight_overrides: list[bpy.types.Material] = []
    committed_ok = False
    try:
        for obj in mesh_objs:
            obj_data = cast("bpy.types.Mesh | None", obj.data)
            if obj_data is None or obj_data.materials is None or id(obj_data) in seen_meshes:
                continue
            seen_meshes.add(id(obj_data))
            mats, override_mats = _build_mesh_override_materials(
                obj_data, channel_layer, target_engine, radius, cam_distance, inflight_overrides, blend_data
            )
            saved_state.append((obj_data, mats, override_mats))
            obj_data.materials.clear()
            for ov_m in override_mats:
                obj_data.materials.append(ov_m)
            inflight_overrides.clear()
        committed_ok = True
        return saved_state
    finally:
        if not committed_ok:
            restore_override_materials(saved_state, blend_data)
            _cleanup_inflight_overrides(blend_data, inflight_overrides)


def restore_override_materials(
    saved_state: list[tuple[bpy.types.Mesh, list[bpy.types.Material | None], list[bpy.types.Material]]],
    blend_data: BlendData,
) -> None:
    """Restores original mesh materials saved before an unlit render pass and removes override datablocks."""
    if blend_data is None:
        raise DependencyInjectionError("blend_data must not be None.")

    warnings: list[str] = []
    override_mats_to_remove: list[bpy.types.Material] = []
    for mesh_data, mats, override_mats in saved_state:

        def _restore_mesh(md: bpy.types.Mesh = mesh_data, orig: list[bpy.types.Material | None] = mats) -> None:
            if md.materials is not None:
                md.materials.clear()
                for m in orig:
                    md.materials.append(m)

        run_cleanup_step(warnings, "restore_mesh_materials", _restore_mesh)
        override_mats_to_remove.extend(override_mats)

    bdata_mats = blend_data.materials
    if bdata_mats is not None:
        seen_ids: set[int] = set()
        for ov_mat in override_mats_to_remove:
            if id(ov_mat) in seen_ids:
                continue
            seen_ids.add(id(ov_mat))
            if ov_mat.name in bdata_mats:
                remove_datablock_safe(bdata_mats, ov_mat, do_unlink=True, label=f"override material {ov_mat.name}")

    if warnings:
        logger.warning("Material restoration notices: %s", "; ".join(warnings))


def load_rendered_tile_u8(filepath: str, bdata_imgs: bpy.types.BlendDataImages | None) -> np.ndarray | None:
    """Reads a rendered RGBA PNG from disk into a top-down uint8 NumPy array and always unlinks datablock."""
    if bdata_imgs is None or not os.path.exists(filepath):
        return None
    img = bdata_imgs.load(filepath)
    if img is None:
        return None
    try:
        sz = list(cast("Iterable[int]", img.size))
        if len(sz) < 2:
            return None
        w, h = int(sz[0]), int(sz[1])
        if w <= 0 or h <= 0:
            return None
        arr = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(arr)
        return np.ascontiguousarray((arr.reshape((h, w, 4))[::-1] * 255.0 + 0.5).clip(0, 255).astype(np.uint8))
    finally:
        free_image_buffers(img)
        remove_datablock_safe(bdata_imgs, img, do_unlink=True, label="rendered tile image")


def finalize_orm_tile(
    orm_tile: np.ndarray,
    opacity_mask: np.ndarray,
    target_engine: str,
    dilation_iterations: int,
) -> np.ndarray:
    """Packs Unity MaskMap smoothness (B->A) or UE5/MSFS ORM, fills background, and dilates channels."""
    proc = np.array(orm_tile, copy=True)
    is_unity = target_engine.upper() in {"UNITY", "UNITY_6"}
    if is_unity:
        proc[:, :, 3] = proc[:, :, 2]
        proc[:, :, 2] = 0
        proc[~opacity_mask] = (0, 255, 0, 128)
    else:
        proc[~opacity_mask] = (255, 128, 0, 255)
        proc[:, :, 3] = 255

    if dilation_iterations > 0:
        proc = ImpostorMath.morphological_dilate_channels(proc, opacity_mask, iterations=dilation_iterations)
        if not is_unity:
            proc[:, :, 3] = 255
    return proc


def _render_ortho_face_tile(
    *,
    bake_scene: bpy.types.Scene,
    cam_obj: bpy.types.Object,
    cam_data: bpy.types.Camera,
    spec: _OrthoFaceSpec,
    idx: int,
    chan_name: str,
    temp_dir: str,
    bdata_imgs: bpy.types.BlendDataImages,
    render_still_fn: Callable[[bpy.types.Scene, bpy.types.Context | None], None],
    context: bpy.types.Context | None,
) -> np.ndarray | None:
    """Renders one billboard face orthographic tile and reads its RGBA uint8 pixels."""
    x0, y0, x1, y1 = spec.rect
    bake_scene.render.resolution_x = x1 - x0
    bake_scene.render.resolution_y = y1 - y0
    cam_data.ortho_scale = spec.ortho_scale
    cam_obj.location = spec.cam_loc
    set_euler_rotation(cam_obj, spec.cam_rot_euler)

    out_tile_path = os.path.join(temp_dir, f"{chan_name}_face_{idx}.png")
    bake_scene.render.filepath = out_tile_path
    try:
        render_still_fn(bake_scene, context)
    except (RuntimeError, ValueError) as exc:
        raise ImpostorBakeError(f"Orthographic Cycles bake failed on pass '{chan_name}' face {idx}: {exc}") from exc
    return load_rendered_tile_u8(out_tile_path, bdata_imgs)


def _render_single_ortho_pass(
    *,
    bake_scene: bpy.types.Scene,
    mesh_objs: list[bpy.types.Object],
    face_specs: list[_OrthoFaceSpec],
    cam_obj: bpy.types.Object,
    cam_data: bpy.types.Camera,
    cam_distance: float,
    max_span: float,
    target_engine: str,
    chan_name: str,
    harness_layer: str,
    temp_dir: str,
    bdata_imgs: bpy.types.BlendDataImages,
    set_view_transform_fn: Callable[[bpy.types.Scene, str], None],
    render_still_fn: Callable[[bpy.types.Scene, bpy.types.Context | None], None],
    context: bpy.types.Context | None,
    blend_data: BlendData,
) -> list[np.ndarray | None]:
    """Overrides materials for one pass, renders every face tile, and restores materials cleanly."""
    set_view_transform_fn(bake_scene, "Standard" if chan_name == "BaseColor" else "Raw")
    saved_materials = apply_override_materials(
        mesh_objs, harness_layer, target_engine, max_span * 0.5, cam_distance, blend_data
    )
    try:
        return [
            _render_ortho_face_tile(
                bake_scene=bake_scene,
                cam_obj=cam_obj,
                cam_data=cam_data,
                spec=spec,
                idx=idx,
                chan_name=chan_name,
                temp_dir=temp_dir,
                bdata_imgs=bdata_imgs,
                render_still_fn=render_still_fn,
                context=context,
            )
            for idx, spec in enumerate(face_specs)
        ]
    finally:
        restore_override_materials(saved_materials, blend_data)


def _render_ortho_pass_tiles(
    *,
    bake_scene: bpy.types.Scene,
    mesh_objs: list[bpy.types.Object],
    face_specs: list[_OrthoFaceSpec],
    cam_obj: bpy.types.Object,
    cam_data: bpy.types.Camera,
    cam_distance: float,
    max_span: float,
    target_engine: str,
    bdata_imgs: bpy.types.BlendDataImages,
    set_view_transform_fn: Callable[[bpy.types.Scene, str], None],
    render_still_fn: Callable[[bpy.types.Scene, bpy.types.Context | None], None],
    context: bpy.types.Context | None,
    blend_data: BlendData,
) -> dict[str, list[np.ndarray | None]]:
    """Renders BaseColor, Normal, and ORM orthographic views across all billboard faces."""
    passes = (("BaseColor", "BASE_COLOR"), ("Normal", "NORMAL"), ("ORM", "ORM"))
    with tempfile.TemporaryDirectory() as temp_dir:
        return {
            chan_name: _render_single_ortho_pass(
                bake_scene=bake_scene,
                mesh_objs=mesh_objs,
                face_specs=face_specs,
                cam_obj=cam_obj,
                cam_data=cam_data,
                cam_distance=cam_distance,
                max_span=max_span,
                target_engine=target_engine,
                chan_name=chan_name,
                harness_layer=harness_layer,
                temp_dir=temp_dir,
                bdata_imgs=bdata_imgs,
                set_view_transform_fn=set_view_transform_fn,
                render_still_fn=render_still_fn,
                context=context,
                blend_data=blend_data,
            )
            for chan_name, harness_layer in passes
        }


def _composite_ortho_atlases(
    face_specs: list[_OrthoFaceSpec],
    raw_tiles: dict[str, list[np.ndarray | None]],
    res: int,
    target_engine: str,
    dilation_iterations: int,
) -> dict[str, np.ndarray]:
    """Dilates and composites per-face tiles into BaseColor, Normal, and ORM atlas arrays."""
    is_unity = target_engine.upper() in {"UNITY", "UNITY_6"}
    atlas_base = np.zeros((res, res, 4), dtype=np.uint8)
    atlas_norm = np.zeros((res, res, 4), dtype=np.uint8)
    atlas_norm[:, :, :4] = (128, 128, 255, 255)
    atlas_orm = np.zeros((res, res, 4), dtype=np.uint8)
    atlas_orm[:, :, :4] = (0, 255, 0, 128) if is_unity else (255, 128, 0, 255)

    for idx, spec in enumerate(face_specs):
        base_tile = raw_tiles["BaseColor"][idx]
        norm_tile = raw_tiles["Normal"][idx]
        orm_tile = raw_tiles["ORM"][idx]
        x0, y0, x1, y1 = spec.rect
        expected_shape = (y1 - y0, x1 - x0)
        if base_tile is None or base_tile.shape[:2] != expected_shape:
            continue

        opacity_mask = base_tile[:, :, 3] > 2
        if dilation_iterations > 0:
            dilate_fn = ImpostorMath.morphological_dilate_channels
            base_rgb = dilate_fn(base_tile[:, :, :3], opacity_mask, iterations=dilation_iterations)
            base_tile = np.dstack([base_rgb, base_tile[:, :, 3]])

        atlas_base[y0:y1, x0:x1] = base_tile
        if norm_tile is not None and norm_tile.shape[:2] == expected_shape:
            norm_proc = (
                ImpostorMath.morphological_dilate_channels(norm_tile, opacity_mask, iterations=dilation_iterations)
                if dilation_iterations > 0
                else norm_tile.copy()
            )
            norm_empty = norm_proc[:, :, 3] == 0
            norm_proc[norm_empty, :3] = (128, 128, 255)
            norm_proc[:, :, 3] = 255
            atlas_norm[y0:y1, x0:x1] = norm_proc
        if orm_tile is not None and orm_tile.shape[:2] == expected_shape:
            atlas_orm[y0:y1, x0:x1] = finalize_orm_tile(orm_tile, opacity_mask, target_engine, dilation_iterations)

    return {"BaseColor": atlas_base, "Normal": atlas_norm, "ORM": atlas_orm}


def _create_ortho_camera(
    bake_scene: bpy.types.Scene,
    base_name: str,
    cam_distance: float,
    bdata_cams: bpy.types.BlendDataCameras,
    bdata_objs: bpy.types.BlendDataObjects,
) -> tuple[bpy.types.Object, bpy.types.Camera]:
    """Creates and links the temporary orthographic camera inside bake_scene with rollback on failure."""
    cam_data = cast("bpy.types.Camera", bdata_cams.new(f"{base_name}_OrthoCamData"))
    cam_data.type = "ORTHO"
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.clip_start = 0.05
    cam_data.clip_end = cam_distance * 4.0 + 10.0

    linked_ok = False
    try:
        cam_obj = bdata_objs.new(f"{base_name}_OrthoCam", cam_data)
        bake_scene.collection.objects.link(cam_obj)
        bake_scene.camera = cam_obj
        linked_ok = True
        return cam_obj, cam_data
    finally:
        if not linked_ok:
            remove_datablock_safe(bdata_cams, cam_data, do_unlink=True, label="ortho camera data rollback")


def _write_ortho_atlases(
    atlases: dict[str, np.ndarray],
    base_name: str,
    output_dir: str,
) -> dict[str, str]:
    """Writes composited orthographic atlas PNGs and fails fast on I/O errors."""
    results: dict[str, str] = {}
    for chan_key, atlas_arr in atlases.items():
        out_path = os.path.join(output_dir, f"T_{base_name}_Impostor_{chan_key}.png")
        if not write_png_direct(out_path, atlas_arr):
            raise ImpostorBakeError(f"Failed writing orthographic atlas '{out_path}'.")
        results[chan_key] = out_path
    return results


def _setup_ortho_bake_scene(
    bake_scene: bpy.types.Scene,
    mesh_objs: list[bpy.types.Object],
    configure_cycles_fn: Callable[[bpy.types.Scene | None, bpy.types.Context | None], tuple[str, list[str]]],
    context: bpy.types.Context | None,
) -> None:
    """Configures Cycles RGBA PNG render settings and links target objects into bake_scene."""
    configure_cycles_fn(bake_scene, context)
    for obj in mesh_objs:
        if obj.name not in bake_scene.collection.objects:
            bake_scene.collection.objects.link(obj)
    bake_scene.render.resolution_percentage = 100
    bake_scene.render.image_settings.file_format = "PNG"
    bake_scene.render.image_settings.color_mode = "RGBA"


def _render_ortho_tiles_with_camera(
    bake_scene: bpy.types.Scene,
    mesh_objs: list[bpy.types.Object],
    face_specs: list[_OrthoFaceSpec],
    base_name: str,
    cam_distance: float,
    max_span: float,
    target_engine: str,
    configure_cycles_fn: Callable[[bpy.types.Scene | None, bpy.types.Context | None], tuple[str, list[str]]],
    set_view_transform_fn: Callable[[bpy.types.Scene, str], None],
    render_still_fn: Callable[[bpy.types.Scene, bpy.types.Context | None], None],
    context: bpy.types.Context | None,
    blend_data: BlendData,
    bdata_cams: bpy.types.BlendDataCameras,
    bdata_objs: bpy.types.BlendDataObjects,
    bdata_imgs: bpy.types.BlendDataImages,
) -> dict[str, list[np.ndarray | None]]:
    _setup_ortho_bake_scene(bake_scene, mesh_objs, configure_cycles_fn, context)
    cam_obj, cam_data = _create_ortho_camera(bake_scene, base_name, cam_distance, bdata_cams, bdata_objs)
    try:
        return _render_ortho_pass_tiles(
            bake_scene=bake_scene,
            mesh_objs=mesh_objs,
            face_specs=face_specs,
            cam_obj=cam_obj,
            cam_data=cam_data,
            cam_distance=cam_distance,
            max_span=max_span,
            target_engine=target_engine,
            bdata_imgs=bdata_imgs,
            set_view_transform_fn=set_view_transform_fn,
            render_still_fn=render_still_fn,
            context=context,
            blend_data=blend_data,
        )
    finally:
        bake_scene.camera = None
        remove_datablock_safe(bdata_objs, cam_obj, do_unlink=True, label="ortho camera obj")
        remove_datablock_safe(bdata_cams, cam_data, do_unlink=True, label="ortho camera data")


def bake_ortho_quads_atlas(
    *,
    mesh_objs: list[bpy.types.Object],
    target_impostor: bpy.types.Object,
    base_name: str,
    output_dir: str,
    res: int,
    max_span: float,
    target_engine: str,
    dilation_iterations: int,
    configure_cycles_fn: Callable[[bpy.types.Scene | None, bpy.types.Context | None], tuple[str, list[str]]],
    set_view_transform_fn: Callable[[bpy.types.Scene, str], None],
    render_still_fn: Callable[[bpy.types.Scene, bpy.types.Context | None], None],
    context: bpy.types.Context | None,
    blend_data: BlendData,
) -> dict[str, str]:
    """
    Bakes BaseColor, Tangent Normal, and ORM atlases for ORTHO_3_AXES via Cycles orthographic
    camera rendering aligned strictly to each billboard face, preserving semi-transparency.
    """
    if blend_data is None:
        raise DependencyInjectionError("blend_data must not be None.")
    if not bpy or Matrix is None:
        return {}

    cam_distance = max(2.0, max_span * 2.5)
    face_specs = _extract_face_specs(target_impostor, res, cam_distance)
    if not face_specs:
        return {}

    with EphemeralBakeSceneGuard(
        scene_name=f"{base_name}_OrthoBake", context=context, blend_data=blend_data
    ) as bake_scene:
        if bake_scene is None:
            return {}
        bdata_cams, bdata_objs, bdata_imgs = blend_data.cameras, blend_data.objects, blend_data.images
        if bdata_cams is None or bdata_objs is None or bdata_imgs is None:
            return {}

        raw_tiles = _render_ortho_tiles_with_camera(
            bake_scene,
            mesh_objs,
            face_specs,
            base_name,
            cam_distance,
            max_span,
            target_engine,
            configure_cycles_fn,
            set_view_transform_fn,
            render_still_fn,
            context,
            blend_data,
            bdata_cams,
            bdata_objs,
            bdata_imgs,
        )
        if all(tile is None for tile in raw_tiles.get("BaseColor", [])):
            raise ImpostorBakeError(f"Orthographic bake yielded 0 valid BaseColor tiles for '{base_name}'.")

        atlases = _composite_ortho_atlases(face_specs, raw_tiles, res, target_engine, dilation_iterations)
        return _write_ortho_atlases(atlases, base_name, output_dir)
