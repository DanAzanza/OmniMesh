"""
GPU-Accelerated Icosahedron Offscreen Occlusion Renderer for OmniMesh.
Renders flat per-face 24-bit IDs into an offscreen Z-buffer from uniform icosahedron
viewpoints around the asset bounding sphere, identifying visible exterior faces in O(views).
Falls back cleanly (returning None) in headless/background Blender environments.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
import logging
import math
from typing import TYPE_CHECKING, cast

import numpy as np
from numpy.typing import NDArray

from .compat import Matrix

logger = logging.getLogger(__name__)

_MAX_ENCODABLE_FACE_INDEX = 16_777_214

if TYPE_CHECKING:
    import bmesh
    import bpy
    import gpu
    from gpu.types import GPUBatch, GPUFrameBuffer, GPUOffScreen, GPUShader
    from gpu_extras.batch import batch_for_shader
else:
    try:
        import bpy
    except ImportError:
        bpy = None

    try:
        import bmesh
    except ImportError:
        bmesh = None

    try:
        import gpu
        from gpu.types import GPUBatch, GPUFrameBuffer, GPUOffScreen, GPUShader
        from gpu_extras.batch import batch_for_shader
    except ImportError:
        gpu = None
        GPUBatch = object
        GPUFrameBuffer = object
        GPUOffScreen = object
        GPUShader = object
        batch_for_shader = None


def generate_icosahedron_directions(*, include_face_centers: bool = True) -> list[tuple[float, float, float]]:
    """
    Returns unit direction vectors distributed across the unit sphere via a regular icosahedron:
    12 vertex directions, plus optionally 20 face-center directions (32 views total).
    """
    phi = (1.0 + math.sqrt(5.0)) * 0.5
    raw_verts = [
        (-1.0, phi, 0.0),
        (1.0, phi, 0.0),
        (-1.0, -phi, 0.0),
        (1.0, -phi, 0.0),
        (0.0, -1.0, phi),
        (0.0, 1.0, phi),
        (0.0, -1.0, -phi),
        (0.0, 1.0, -phi),
        (phi, 0.0, -1.0),
        (phi, 0.0, 1.0),
        (-phi, 0.0, -1.0),
        (-phi, 0.0, 1.0),
    ]
    verts = [_normalize3(v) for v in raw_verts]
    if not include_face_centers:
        return verts

    faces = (
        (0, 11, 5),
        (0, 5, 1),
        (0, 1, 7),
        (0, 7, 10),
        (0, 10, 11),
        (1, 5, 9),
        (5, 11, 4),
        (11, 10, 2),
        (10, 7, 6),
        (7, 1, 8),
        (3, 9, 4),
        (3, 4, 2),
        (3, 2, 6),
        (3, 6, 8),
        (3, 8, 9),
        (4, 9, 5),
        (2, 4, 11),
        (6, 2, 10),
        (8, 6, 7),
        (9, 8, 1),
    )
    centers = [
        _normalize3(
            (
                verts[a][0] + verts[b][0] + verts[c][0],
                verts[a][1] + verts[b][1] + verts[c][1],
                verts[a][2] + verts[b][2] + verts[c][2],
            )
        )
        for a, b, c in faces
    ]
    return verts + centers


def _normalize3(v: tuple[float, float, float]) -> tuple[float, float, float]:
    length = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if not math.isfinite(length) or length <= 1e-12:
        return (0.0, 0.0, 1.0)
    inv = 1.0 / length
    return (v[0] * inv, v[1] * inv, v[2] * inv)


def _cross3(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _dot3(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def build_ortho_look_at_arrays(
    center: tuple[float, float, float],
    direction: tuple[float, float, float],
    radius: float,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """
    Builds 4x4 row-major OpenGL (view, ortho_projection) float32 matrices looking from
    ``center + direction * (radius * 10.0)`` toward ``center``.
    """
    if not math.isfinite(radius):
        raise ValueError(f"Bounding sphere radius must be finite, got {radius!r}.")
    safe_r = max(1e-4, float(radius))
    z_axis = _normalize3(direction)
    ref_up = (0.0, 1.0, 0.0) if abs(z_axis[2]) > 0.99 else (0.0, 0.0, 1.0)
    x_axis = _normalize3(_cross3(ref_up, z_axis))
    y_axis = _cross3(z_axis, x_axis)

    dist = safe_r * 10.0
    eye = (center[0] + z_axis[0] * dist, center[1] + z_axis[1] * dist, center[2] + z_axis[2] * dist)

    view = np.array(
        [
            [x_axis[0], x_axis[1], x_axis[2], -_dot3(x_axis, eye)],
            [y_axis[0], y_axis[1], y_axis[2], -_dot3(y_axis, eye)],
            [z_axis[0], z_axis[1], z_axis[2], -_dot3(z_axis, eye)],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )

    half_w = safe_r * 1.05
    near = safe_r * 0.1
    far = safe_r * 20.0
    depth_span = far - near
    proj = np.array(
        [
            [1.0 / half_w, 0.0, 0.0, 0.0],
            [0.0, 1.0 / half_w, 0.0, 0.0],
            [0.0, 0.0, -2.0 / depth_span, -(far + near) / depth_span],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    return view, proj


def encode_face_ids_to_rgba(face_indices: Sequence[int]) -> NDArray[np.float32]:
    """Encodes 0-based face indices as 24-bit RGBA float32 colors (fid = idx + 1; 0 reserved for background)."""
    if not face_indices:
        return np.empty((0, 4), dtype=np.float32)
    raw = np.asarray(face_indices, dtype=np.int64)
    if np.any((raw < 0) | (raw > _MAX_ENCODABLE_FACE_INDEX)):
        raise ValueError(f"Face indices must lie in [0, {_MAX_ENCODABLE_FACE_INDEX}] for 24-bit RGBA face-ID encoding.")
    fids = raw.astype(np.uint32) + np.uint32(1)
    rgba = np.empty((len(fids), 4), dtype=np.float32)
    scale = np.float32(255.0)
    rgba[:, 0] = (fids & np.uint32(0xFF)).astype(np.float32) / scale
    rgba[:, 1] = ((fids >> np.uint32(8)) & np.uint32(0xFF)).astype(np.float32) / scale
    rgba[:, 2] = ((fids >> np.uint32(16)) & np.uint32(0xFF)).astype(np.float32) / scale
    rgba[:, 3] = 1.0
    return rgba


def compute_visibility_resolution(
    radius: float,
    delta_world: float,
    min_res: int = 32,
    max_res: int = 1024,
) -> int:
    """
    Computes dynamic offscreen orthographic raster resolution coupled to the tier's
    error tolerance ``delta_world`` and object bounding sphere ``radius`` (in matching units).
    """
    lo = max(1, int(min_res))
    hi = max(lo, int(max_res))
    if not math.isfinite(radius) or not math.isfinite(delta_world) or radius <= 0.0 or delta_world <= 0.0:
        return hi
    raw = (2.1 * float(radius)) / float(delta_world)
    if not math.isfinite(raw) or raw >= hi:
        return hi
    if raw <= lo:
        return lo
    return max(lo, min(hi, int(round(raw))))


def accumulate_rgba_buffer_face_hits(
    rgba_u8: NDArray[np.uint8],
    max_face_index: int,
    counts: NDArray[np.int64] | None = None,
) -> NDArray[np.int64]:
    """
    Decodes 24-bit 1-based face IDs from an RGBA8 buffer and accumulates per-face pixel
    hit counts via ``np.bincount``, ignoring background (0) and out-of-range values.
    """
    if rgba_u8.size % 4 != 0:
        raise ValueError(f"RGBA buffer length ({rgba_u8.size}) must be a multiple of 4 channels.")
    size = max(0, max_face_index + 1)
    if counts is not None and (counts.shape != (size,) or counts.dtype != np.int64):
        raise ValueError(
            f"Provided counts buffer has shape {counts.shape} / dtype {counts.dtype}; expected ({size},) / int64."
        )
    acc = counts if counts is not None else np.zeros(size, dtype=np.int64)
    if rgba_u8.size == 0 or max_face_index < 0:
        return acc
    flat = rgba_u8.reshape(-1, 4)
    r = flat[:, 0].astype(np.uint32)
    g = flat[:, 1].astype(np.uint32)
    b = flat[:, 2].astype(np.uint32)
    fids = r | (g << np.uint32(8)) | (b << np.uint32(16))
    valid = fids[(fids >= 1) & (fids <= (max_face_index + 1))]
    if valid.size > 0:
        acc += np.bincount(valid, minlength=max_face_index + 2)[1:].astype(np.int64, copy=False)
    return acc


def decode_rgba_buffer_to_face_indices(rgba_u8: NDArray[np.uint8], max_face_index: int) -> set[int]:
    """Decodes an RGBA8 pixel buffer into 0-based face indices, ignoring background (0) and out-of-range values."""
    hits = accumulate_rgba_buffer_face_hits(rgba_u8, max_face_index)
    if hits.size == 0:
        return set()
    return {int(idx) for idx in np.flatnonzero(hits > 0)}


@contextmanager
def _gpu_matrix_scope() -> Iterator[None]:
    """Saves and restores GPU modelview and projection matrices symmetrically."""
    gpu.matrix.push()
    try:
        gpu.matrix.push_projection()
        try:
            yield
        finally:
            gpu.matrix.pop_projection()
    finally:
        gpu.matrix.pop()


class GPUOcclusionRenderer:
    """Offscreen hardware rasterizer for multi-view icosahedron visibility detection."""

    DEFAULT_MIN_RESOLUTION: int = 32
    DEFAULT_MAX_RESOLUTION: int = 1024

    @classmethod
    def is_available(cls) -> bool:
        """Returns True only when Blender runs with an active GUI/GPU context."""
        if gpu is None or batch_for_shader is None or bmesh is None or Matrix is None:
            return False
        if bpy is None or bpy.app is None:
            return False
        return not bool(bpy.app.background)

    @classmethod
    def _resolve_resolution(cls, radius: float, delta_world: float | None, resolution: int | None) -> int:
        if resolution is not None:
            return max(1, int(resolution))
        if delta_world is not None:
            return compute_visibility_resolution(
                radius,
                delta_world,
                min_res=cls.DEFAULT_MIN_RESOLUTION,
                max_res=cls.DEFAULT_MAX_RESOLUTION,
            )
        return cls.DEFAULT_MAX_RESOLUTION

    @classmethod
    def render_visible_face_counts(
        cls,
        bm: bmesh.types.BMesh,
        center: tuple[float, float, float],
        radius: float,
        trans_slots: dict[int, bool],
        *,
        num_views: int = 32,
        delta_world: float | None = None,
        resolution: int | None = None,
    ) -> tuple[NDArray[np.int64], int] | None:
        """
        Renders triangulated face IDs from icosahedron viewpoints around ``(center, radius)``.
        Returns ``(face_hit_counts, used_resolution)``, or ``None`` if GPU rendering is unavailable.
        ``num_views > 12`` selects 32 icosahedron views (vertices + face centers); ``<= 12`` selects 12 vertex views.
        """
        if not cls.is_available() or len(bm.faces) == 0 or len(bm.faces) > _MAX_ENCODABLE_FACE_INDEX:
            return None

        bm.faces.index_update()
        max_idx = max((f.index for f in bm.faces if f.is_valid), default=-1)
        if max_idx < 0 or max_idx > _MAX_ENCODABLE_FACE_INDEX:
            return None

        opaque_pos, opaque_col, trans_pos, trans_col = cls._build_triangle_arrays(bm, trans_slots)
        if not opaque_pos:
            return None

        resolved_res = cls._resolve_resolution(radius, delta_world, resolution)
        shader = gpu.shader.from_builtin("FLAT_COLOR")
        offscreen = gpu.types.GPUOffScreen(resolved_res, resolved_res, format="RGBA8")
        try:
            try:
                opaque_batch = batch_for_shader(shader, "TRIS", {"pos": opaque_pos, "color": opaque_col})
                trans_batch = (
                    batch_for_shader(shader, "TRIS", {"pos": trans_pos, "color": trans_col}) if trans_pos else None
                )
                directions = generate_icosahedron_directions(include_face_centers=num_views > 12)
                counts = cls._render_all_views(
                    offscreen,
                    shader,
                    opaque_batch,
                    trans_batch,
                    directions,
                    center,
                    radius,
                    resolved_res,
                    max_face_index=max_idx,
                )
                return counts, resolved_res
            finally:
                gpu.state.depth_test_set("NONE")
                gpu.state.depth_mask_set(True)
                gpu.state.blend_set("NONE")
                gpu.state.face_culling_set("NONE")
        finally:
            offscreen.free()

    @classmethod
    def render_visible_face_indices(
        cls,
        bm: bmesh.types.BMesh,
        center: tuple[float, float, float],
        radius: float,
        trans_slots: dict[int, bool],
        *,
        num_views: int = 32,
        delta_world: float | None = None,
        resolution: int | None = None,
    ) -> set[int] | None:
        """
        Renders triangulated face IDs from icosahedron viewpoints around ``(center, radius)``.
        Returns the visible face-index set, or ``None`` if GPU rendering is unavailable/unsupported.
        """
        rendered = cls.render_visible_face_counts(
            bm,
            center,
            radius,
            trans_slots,
            num_views=num_views,
            delta_world=delta_world,
            resolution=resolution,
        )
        if rendered is None:
            return None
        counts, _ = rendered
        if counts.size == 0:
            return set()
        return {int(idx) for idx in np.flatnonzero(counts > 0)}

    @staticmethod
    def _build_triangle_arrays(
        bm: bmesh.types.BMesh,
        trans_slots: dict[int, bool],
    ) -> tuple[
        list[tuple[float, float, float]], list[list[float]], list[tuple[float, float, float]], list[list[float]]
    ]:
        """Extracts ear-clipped loop-triangulated vertex positions and 24-bit face-ID RGBA colors."""
        opaque_pts: list[tuple[float, float, float]] = []
        opaque_ids: list[int] = []
        trans_pts: list[tuple[float, float, float]] = []
        trans_ids: list[int] = []

        for lp0, lp1, lp2 in bm.calc_loop_triangles():
            face = lp0.face
            if not face.is_valid:
                continue
            is_trans = trans_slots.get(face.material_index, False)
            target_pts = trans_pts if is_trans else opaque_pts
            target_ids = trans_ids if is_trans else opaque_ids
            for lp in (lp0, lp1, lp2):
                co = lp.vert.co
                target_pts.append((float(co[0]), float(co[1]), float(co[2])))
            target_ids.extend((face.index, face.index, face.index))

        op_col = cast("list[list[float]]", encode_face_ids_to_rgba(opaque_ids).tolist()) if opaque_ids else []
        tr_col = cast("list[list[float]]", encode_face_ids_to_rgba(trans_ids).tolist()) if trans_ids else []
        return opaque_pts, op_col, trans_pts, tr_col

    @classmethod
    def _render_single_view(
        cls,
        fb: GPUFrameBuffer,
        shader: GPUShader,
        opaque_batch: GPUBatch,
        trans_batch: GPUBatch | None,
        center: tuple[float, float, float],
        direction: tuple[float, float, float],
        radius: float,
        resolution: int,
        *,
        max_face_index: int,
        counts: NDArray[np.int64],
    ) -> None:
        """Renders one orthographic icosahedron view into ``fb`` and accumulates pixel hits."""
        view_arr, proj_arr = build_ortho_look_at_arrays(center, direction, radius)
        gpu.matrix.load_projection_matrix(Matrix(proj_arr.tolist()))
        gpu.matrix.load_matrix(Matrix(view_arr.tolist()))

        gpu.state.depth_mask_set(True)
        fb.clear(color=(0.0, 0.0, 0.0, 0.0), depth=1.0)
        shader.bind()
        opaque_batch.draw(shader)
        buf = fb.read_color(0, 0, resolution, resolution, 4, 0, "UBYTE")
        accumulate_rgba_buffer_face_hits(np.asarray(buf, dtype=np.uint8), max_face_index, counts=counts)

        if trans_batch is not None:
            gpu.state.depth_mask_set(False)
            fb.clear(color=(0.0, 0.0, 0.0, 0.0))
            shader.bind()
            trans_batch.draw(shader)
            t_buf = fb.read_color(0, 0, resolution, resolution, 4, 0, "UBYTE")
            accumulate_rgba_buffer_face_hits(np.asarray(t_buf, dtype=np.uint8), max_face_index, counts=counts)

    @classmethod
    def _render_all_views(
        cls,
        offscreen: GPUOffScreen,
        shader: GPUShader,
        opaque_batch: GPUBatch,
        trans_batch: GPUBatch | None,
        directions: Sequence[tuple[float, float, float]],
        center: tuple[float, float, float],
        radius: float,
        resolution: int,
        *,
        max_face_index: int,
    ) -> NDArray[np.int64]:
        """Renders opaque and optional depth-tested transparent batches across all icosahedron directions."""
        counts = np.zeros(max(0, max_face_index + 1), dtype=np.int64)
        if Matrix is None:
            return counts

        offscreen.bind()
        try:
            fb: GPUFrameBuffer = gpu.state.active_framebuffer_get()
            gpu.state.blend_set("NONE")
            gpu.state.face_culling_set("NONE")
            gpu.state.depth_test_set("LESS_EQUAL")

            with _gpu_matrix_scope():
                for direction in directions:
                    cls._render_single_view(
                        fb,
                        shader,
                        opaque_batch,
                        trans_batch,
                        center,
                        direction,
                        radius,
                        resolution,
                        max_face_index=max_face_index,
                        counts=counts,
                    )
        finally:
            offscreen.unbind()

        return counts
