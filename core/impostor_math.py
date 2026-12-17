"""
Pure mathematical foundations for spherical and octahedral directional mappings in OmniMesh.
Blender-independent: operates with native math, NumPy, and mathutils.Vector (or headless Vector fallback).
"""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import TYPE_CHECKING, cast

import numpy as np

from .compat import Vector

if TYPE_CHECKING:
    from mathutils import Vector as _MathVector  # noqa: F401


class ImpostorMath:
    """Mathematical foundations for spherical/octahedral directional mappings."""

    @staticmethod
    def hemi_octahedral_to_vector(u: float, v: float) -> Vector:
        """
        Maps 2D normalized UV coords [0, 1]^2 to upper-hemisphere 3D unit direction vector (Z >= 0).
        """
        nx = u * 2.0 - 1.0
        ny = v * 2.0 - 1.0

        x = (nx + ny) * 0.5
        y = (nx - ny) * 0.5
        z = max(0.0, 1.0 - abs(x) - abs(y))

        vec = Vector((x, y, z))
        return vec.normalized()

    @staticmethod
    def vector_to_hemi_octahedral(vec: Sequence[float] | Vector) -> tuple[float, float]:
        """
        Projects 3D unit direction vector (Z >= 0) to 2D normalized UV coords [0, 1]^2.
        Guards against nadir singularity when |x| + |y| + z < 1e-9 by falling back to horizon (0.5, 0.0).
        """
        x, y, z = float(vec[0]), float(vec[1]), max(0.0, float(vec[2]))
        denom = abs(x) + abs(y) + z
        if denom < 1e-9:
            return (0.5, 0.0)

        nx = x / denom
        ny = y / denom

        u = (nx + ny) * 0.5 + 0.5
        v = (nx - ny) * 0.5 + 0.5
        return max(0.0, min(1.0, u)), max(0.0, min(1.0, v))

    @staticmethod
    def full_octahedral_to_vector(u: float, v: float) -> Vector:
        """
        Maps 2D normalized UV coords [0, 1]^2 to full 3D sphere unit direction vector.
        """
        px = u * 2.0 - 1.0
        py = v * 2.0 - 1.0

        x = px
        y = py
        z = 1.0 - abs(px) - abs(py)

        if z < 0.0:
            x_sign = 1.0 if px >= 0.0 else -1.0
            y_sign = 1.0 if py >= 0.0 else -1.0
            x = (1.0 - abs(py)) * x_sign
            y = (1.0 - abs(px)) * y_sign

        vec = Vector((x, y, z))
        return vec.normalized()

    @staticmethod
    def vector_to_full_octahedral(vec: Sequence[float] | Vector) -> tuple[float, float]:
        """
        Projects 3D unit direction vector across full sphere to 2D normalized UV coords [0, 1]^2.
        """
        x, y, z = float(vec[0]), float(vec[1]), float(vec[2])
        l1 = abs(x) + abs(y) + abs(z)
        if l1 < 1e-9:
            return (0.5, 0.5)

        nx = x / l1
        ny = y / l1

        if z < 0.0:
            x_sign = 1.0 if nx >= 0.0 else -1.0
            y_sign = 1.0 if ny >= 0.0 else -1.0
            ox = (1.0 - abs(ny)) * x_sign
            oy = (1.0 - abs(nx)) * y_sign
            nx, ny = ox, oy

        u = nx * 0.5 + 0.5
        v = ny * 0.5 + 0.5
        return max(0.0, min(1.0, u)), max(0.0, min(1.0, v))

    @staticmethod
    def compute_camera_basis(dir_vec: Sequence[float] | Vector) -> tuple[Vector, Vector, Vector]:
        """
        Computes an orthonormal camera basis (right, up, forward) for a camera positioned
        at dir_vec looking toward origin, immune to polar singularity.
        """
        raw = Vector((dir_vec[0], dir_vec[1], dir_vec[2]))
        if raw.length_squared < 1e-12:
            raise ValueError("dir_vec must be non-zero.")
        d = raw.normalized()
        forward = -d

        # World up is +Z in Blender
        if abs(forward.z) < 0.999:
            up_ref = Vector((0.0, 0.0, 1.0))
        else:
            # At polar zenith/nadir, use +Y as reference to avoid degenerate cross product
            up_ref = Vector((0.0, 1.0, 0.0))

        right = cast(Vector, up_ref.cross(-forward)).normalized()
        up = cast(Vector, (-forward).cross(right)).normalized()
        return right, up, forward

    @staticmethod
    def compute_camera_space_tangent_normal(
        n_world: Sequence[float] | Vector,
        cam_right: Sequence[float] | Vector,
        cam_up: Sequence[float] | Vector,
        cam_forward: Sequence[float] | Vector,
        flip_green: bool = False,
    ) -> tuple[float, float, float]:
        """
        Transforms world-space normal vector into Camera-Space Tangent coordinates.
        Guarantees that a surface facing directly toward the camera encodes to standard flat blue (0, 0, 1).
        """
        nx = (
            float(n_world[0]) * float(cam_right[0])
            + float(n_world[1]) * float(cam_right[1])
            + float(n_world[2]) * float(cam_right[2])
        )
        ny = (
            float(n_world[0]) * float(cam_up[0])
            + float(n_world[1]) * float(cam_up[1])
            + float(n_world[2]) * float(cam_up[2])
        )
        nz = -(
            float(n_world[0]) * float(cam_forward[0])
            + float(n_world[1]) * float(cam_forward[1])
            + float(n_world[2]) * float(cam_forward[2])
        )

        l_val = math.sqrt(nx * nx + ny * ny + nz * nz)
        if l_val > 1e-9:
            nx /= l_val
            ny /= l_val
            nz /= l_val
        else:
            nx, ny, nz = 0.0, 0.0, 1.0

        if flip_green:
            ny = -ny

        return nx, ny, nz

    @classmethod
    def morphological_dilate_rgb(cls, image_data: np.ndarray, iterations: int = 4) -> np.ndarray:
        """
        Vectorized push-pull morphological dilation to bleed RGB colors into transparent pixels.
        Prevents dark fringe mipmap bleeding at tile borders.
        """
        if image_data.ndim != 3 or image_data.shape[2] < 4 or image_data.size == 0 or iterations <= 0:
            return image_data.copy()

        result = image_data.copy()
        alpha = result[:, :, 3]
        valid_mask = (alpha > 2) if np.issubdtype(alpha.dtype, np.integer) else (alpha > 0.01)
        result[:, :, :3] = cls.morphological_dilate_channels(result[:, :, :3], valid_mask, iterations=iterations)
        return result

    @staticmethod
    def morphological_dilate_channels(
        image_data: np.ndarray,
        valid_mask: np.ndarray,
        iterations: int = 4,
    ) -> np.ndarray:
        """
        Vectorized push-pull morphological dilation for arbitrary N-channel arrays based on an explicit mask.
        Dilates all channels outward into invalid (mask=False) pixels with exact integer rounding.
        """
        if image_data.ndim != 3 or image_data.size == 0:
            return image_data.copy()

        mask = np.asarray(valid_mask, dtype=bool).copy()
        if mask.shape != image_data.shape[:2]:
            raise ValueError(f"valid_mask shape {mask.shape} does not match image {image_data.shape[:2]}.")

        result = image_data.copy()
        if iterations <= 0:
            return result

        h, w = mask.shape[:2]
        is_int = np.issubdtype(result.dtype, np.integer)
        int_info = np.iinfo(result.dtype) if is_int else None

        for _ in range(iterations):
            invalid_mask = ~mask
            if not np.any(invalid_mask):
                break

            shifted_sum = np.zeros_like(result, dtype=np.float32)
            shifted_count = np.zeros((h, w), dtype=np.float32)

            for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                src_y = slice(max(0, -dy), min(h, h - dy))
                dst_y = slice(max(0, dy), min(h, h + dy))
                src_x = slice(max(0, -dx), min(w, w - dx))
                dst_x = slice(max(0, dx), min(w, w + dx))

                sub_valid = mask[src_y, src_x]
                if not np.any(sub_valid):
                    continue

                shifted_sum[dst_y, dst_x] += result[src_y, src_x].astype(np.float32) * sub_valid[..., None]
                shifted_count[dst_y, dst_x] += sub_valid.astype(np.float32)

            fill_mask = invalid_mask & (shifted_count > 0)
            if not np.any(fill_mask):
                break

            avg = shifted_sum[fill_mask] / shifted_count[fill_mask, None]
            if int_info is not None:
                result[fill_mask] = np.rint(avg).clip(int_info.min, int_info.max).astype(result.dtype)
            else:
                result[fill_mask] = avg
            mask = mask | fill_mask

        return result


def normalize_impostor_grid_size(grid_size: int) -> int:
    """Clamps octahedral grid dimension N (NxN frames) to supported [2, 32] bounds."""
    return max(2, min(32, int(grid_size)))


def resolve_effective_impostor_mode(mode: str, render_underside: bool = False) -> str:
    """Resolves effective impostor projection mode taking underside capture into account."""
    if mode == "OCTAHEDRAL_SPHERE":
        return "OCTAHEDRAL_SPHERE"
    if mode == "OCTAHEDRAL_HEMI" and render_underside:
        return "OCTAHEDRAL_SPHERE"
    return mode


def compute_impostor_atlas_resolution(
    auto_resolution: bool,
    configured_resolution: str | int,
    final_screen_size_pct: float = 5.0,
) -> int:
    """Computes effective atlas resolution in [256, 4096] (power-of-2 when auto_resolution=True)."""
    if auto_resolution:
        try:
            pct = float(final_screen_size_pct)
        except (ValueError, TypeError):
            return 2048
        if not math.isfinite(pct):
            return 2048
        target_px = max(256, min(4096, int(2048 * (pct / 10.0))))
        calc_res = 1 << (target_px - 1).bit_length()
        return max(256, min(4096, calc_res))
    try:
        parsed = int(configured_resolution)
        return max(256, min(4096, parsed))
    except (ValueError, TypeError):
        return 2048


__all__ = [
    "ImpostorMath",
    "Vector",
    "compute_impostor_atlas_resolution",
    "normalize_impostor_grid_size",
    "resolve_effective_impostor_mode",
]
