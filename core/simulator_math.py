"""Pure mathematical and camera parameter helpers for live viewport LOD simulation."""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import TYPE_CHECKING, cast

from .compat import Vector, safe_invert_matrix

if TYPE_CHECKING:
    import bpy
    from mathutils import Matrix


def compute_virtual_screen_override_pct(
    radius: float,
    virtual_distance_m: float,
    fov_v_rad: float,
    is_perspective: bool,
) -> float:
    """Converts a virtual camera distance into a clamped screen-size percentage in [0.01, 100.0]."""
    try:
        r_val = float(radius)
        dist_val = float(virtual_distance_m)
        fov_val = float(fov_v_rad)
    except (TypeError, ValueError):
        return 0.01
    if not (math.isfinite(r_val) and math.isfinite(fov_val)):
        return 0.01
    safe_r = max(0.0, r_val)
    if is_perspective:
        if math.isnan(dist_val):
            return 0.01
        if math.isinf(dist_val):
            return 100.0 if dist_val < 0 else 0.01
        half_fov = max(1e-4, min(math.pi / 2.0 - 1e-4, fov_val / 2.0))
        denom = max(0.001, max(0.0, dist_val) * math.tan(half_fov))
        s_frac = safe_r / denom
        return min(100.0, max(0.01, s_frac * 100.0))

    s_frac = (2.0 * safe_r) / max(0.01, fov_val)
    return min(100.0, max(0.01, s_frac * 100.0))


def _extract_vec3_xyz(vec_like: object) -> tuple[float, float, float] | None:
    """Extracts finite (x, y, z) floats from a sequence or attribute-based Vector double."""
    try:
        seq = cast("Sequence[float]", vec_like)
        x, y, z = float(seq[0]), float(seq[1]), float(seq[2])
    except (IndexError, TypeError, KeyError, ValueError):
        try:
            vec = cast("Vector", vec_like)
            x, y, z = float(vec.x), float(vec.y), float(vec.z)
        except (AttributeError, TypeError, ValueError):
            return None
    if math.isfinite(x) and math.isfinite(y) and math.isfinite(z):
        return (x, y, z)
    return None


def calculate_effective_distance_pure(
    cam_pos: Sequence[float] | Vector | object,
    center: Sequence[float] | Vector | object,
    radius: float,
) -> float:
    """Computes near-point conservative distance d_eff = max(0.01, ||P_cam - C_A|| - 0.5 * r_A)."""
    try:
        r_val = float(radius)
        safe_radius = max(0.0, r_val) if math.isfinite(r_val) else 0.0
    except (TypeError, ValueError):
        safe_radius = 0.0

    c_xyz = _extract_vec3_xyz(center)
    p_xyz = _extract_vec3_xyz(cam_pos)
    if c_xyz is None or p_xyz is None:
        return 0.01

    try:
        dx = p_xyz[0] - c_xyz[0]
        dy = p_xyz[1] - c_xyz[1]
        dz = p_xyz[2] - c_xyz[2]
        d_center = math.sqrt(dx * dx + dy * dy + dz * dz)
    except (ValueError, TypeError, OverflowError):
        return 0.01
    if not math.isfinite(d_center):
        return 0.01
    return max(0.01, d_center - 0.5 * safe_radius)


def evaluate_lod_tier_index_pure(
    screen_size_pct: float,
    tier_thresholds_pct: list[float],
    current_tier: int = 0,
    hysteresis_pct: float = 2.0,
) -> int:
    """Selects active LOD tier index from descending switch-points with hysteresis deadband."""
    if not tier_thresholds_pct or len(tier_thresholds_pct) <= 1:
        return 0

    try:
        s_pct = float(screen_size_pct)
        if math.isnan(s_pct):
            s_pct = 0.0
    except (TypeError, ValueError):
        s_pct = 0.0

    num_tiers = len(tier_thresholds_pct)
    clamped_tier = max(0, min(num_tiers - 1, int(current_tier)))
    try:
        h_pct = float(hysteresis_pct)
        if not math.isfinite(h_pct):
            h_pct = 0.0
    except (TypeError, ValueError):
        h_pct = 0.0
    safe_hysteresis = max(0.0, min(50.0, h_pct))

    for i in range(num_tiers - 1):
        switch_threshold = float(tier_thresholds_pct[i + 1])
        if clamped_tier == i:
            effective_threshold = switch_threshold * (1.0 - safe_hysteresis / 100.0)
        elif clamped_tier == i + 1:
            effective_threshold = switch_threshold * (1.0 + safe_hysteresis / 100.0)
        else:
            effective_threshold = switch_threshold

        if s_pct >= effective_threshold:
            return i

    return num_tiers - 1


def _default_cam_pos() -> Vector | tuple[float, float, float]:
    """Returns fallback camera position when no viewport region is available."""
    return Vector((0.0, -5.0, 2.0)) if Vector else (0.0, -5.0, 2.0)


def _extract_scene_camera_params(
    cam: bpy.types.Object,
    scene: bpy.types.Scene,
) -> tuple[Vector | tuple[float, float, float], float, bool]:
    """Extracts position, vertical FOV (or ortho scale), and projection mode from a Scene/Local camera."""
    cam_pos = cam.matrix_world.translation.copy()
    cam_data = cast("bpy.types.Camera", cam.data)
    render = scene.render
    aspect = (render.resolution_x * render.pixel_aspect_x) / max(1.0, (render.resolution_y * render.pixel_aspect_y))
    sensor_fit = cam_data.sensor_fit
    if sensor_fit == "AUTO":
        sensor_fit = "HORIZONTAL" if aspect >= 1.0 else "VERTICAL"

    if cam_data.type != "PERSP":
        return cam_pos, max(1e-3, float(cam_data.ortho_scale)), False

    if sensor_fit == "VERTICAL":
        fov_v = float(cam_data.angle_y)
    else:
        fov_v = 2.0 * math.atan(math.tan(float(cam_data.angle) / 2.0) / max(1e-4, aspect))
    return cam_pos, max(1e-4, min(math.pi - 1e-4, fov_v)), True


def extract_viewport_camera_params(
    space_3d_in: bpy.types.SpaceView3D | object | None,
    region_3d_in: bpy.types.RegionView3D | object | None,
    region_in: bpy.types.Region | object | None,
    scene: bpy.types.Scene | None,
) -> tuple[Vector | tuple[float, float, float], float, bool]:
    """Extracts camera world position, vertical FOV (or ortho extent), and perspective status."""
    space_3d = cast("bpy.types.SpaceView3D | None", space_3d_in)
    region_3d = cast("bpy.types.RegionView3D | None", region_3d_in)
    region = cast("bpy.types.Region | None", region_in)
    if not region_3d:
        cam_pos = scene.camera.matrix_world.translation.copy() if (scene and scene.camera) else _default_cam_pos()
        return cam_pos, math.radians(60.0), True

    if region_3d.view_perspective == "CAMERA":
        use_local = bool(space_3d.use_local_camera) if space_3d else False
        cam = (space_3d.camera if (space_3d and use_local) else None) or (scene.camera if scene else None)
        if cam and cam.type == "CAMERA" and scene and cam.data is not None:
            return _extract_scene_camera_params(cam, scene)

    inv_view = safe_invert_matrix(cast("Matrix | None", region_3d.view_matrix), identity_fallback=False)
    cam_pos = inv_view.translation.copy() if inv_view is not None else _default_cam_pos()
    if not region_3d.is_perspective:
        return cam_pos, max(1e-3, float(region_3d.view_distance) * 2.0), False

    sensor_height = 24.0
    focal_mm = max(1.0, float(space_3d.lens) if space_3d else 50.0)
    h = max(1.0, float(region.height)) if region else 1080.0
    w = max(1.0, float(region.width)) if region else 1920.0
    aspect = w / h
    fov_v = 2.0 * math.atan((sensor_height / 2.0) / focal_mm)
    if aspect < 1.0:
        fov_v = 2.0 * math.atan(math.tan(fov_v / 2.0) / max(1e-4, aspect))
    return cam_pos, max(1e-4, min(math.pi - 1e-4, fov_v)), True
