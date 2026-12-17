"""
Mathematical & Screen-Space Error Metrics Engine.
Provides projection solvers, PCA bounding extents, and coupled SSE tolerances.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

from .compat import Vector


def _require_finite(val: float, name: str) -> float:
    """Validates that a numeric scalar argument is finite (rejecting bool, NaN, and Inf)."""
    if isinstance(val, bool):
        raise ValueError(f"{name} must be a finite number, got bool")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return fval


def compute_vertical_fov(camera_angle_rad: float, aspect_ratio: float, sensor_fit: str = "AUTO") -> float:
    """Computes vertical field of view (rad) from camera angle, aspect ratio, and sensor fit."""
    angle_val = _require_finite(camera_angle_rad, "camera_angle_rad")
    aspect_f = float(aspect_ratio) if not isinstance(aspect_ratio, bool) else 0.0
    if not math.isfinite(aspect_f) or aspect_f <= 0.0:
        aspect_f = 16.0 / 9.0

    angle_clamped = max(1e-4, min(math.pi - 1e-4, angle_val))
    resolved_fit = sensor_fit
    if resolved_fit == "AUTO":
        resolved_fit = "HORIZONTAL" if aspect_f >= 1.0 else "VERTICAL"

    if resolved_fit == "VERTICAL":
        return angle_clamped
    half_h = angle_clamped / 2.0
    tan_v = math.tan(half_h) / aspect_f
    return 2.0 * math.atan(max(1e-4, tan_v))


def compute_bounding_sphere(
    coords: Sequence[Sequence[float] | Vector | None],
) -> tuple[Vector | tuple[float, float, float], float]:
    """Computes symmetric AABB-centered bounding sphere center and radius from finite 3D points."""
    min_x = min_y = min_z = math.inf
    max_x = max_y = max_z = -math.inf
    valid_points: list[tuple[float, float, float]] = []

    for c in coords or ():
        if c is None:
            continue
        x, y, z = float(c[0]), float(c[1]), float(c[2])
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            continue
        min_x = min(min_x, x)
        max_x = max(max_x, x)
        min_y = min(min_y, y)
        max_y = max(max_y, y)
        min_z = min(min_z, z)
        max_z = max(max_z, z)
        valid_points.append((x, y, z))

    if not valid_points:
        return Vector((0.0, 0.0, 0.0)), 1.0

    cx = (min_x + max_x) * 0.5
    cy = (min_y + max_y) * 0.5
    cz = (min_z + max_z) * 0.5
    center = Vector((cx, cy, cz))
    radius = max(math.sqrt((px - cx) ** 2 + (py - cy) ** 2 + (pz - cz) ** 2) for px, py, pz in valid_points)
    return center, max(1e-4, radius)


def compute_distance_from_screen_size(radius: float, screen_size_fraction: float, vertical_fov_rad: float) -> float:
    """Calculates Euclidean camera distance d = r / (S * tan(theta_v / 2)) for screen fraction S in (0, 1]."""
    r_val = _require_finite(radius, "radius")
    s_val = _require_finite(screen_size_fraction, "screen_size_fraction")
    fov_val = _require_finite(vertical_fov_rad, "vertical_fov_rad")
    s_clamped = max(0.001, min(1.0, s_val))
    half_fov = max(1e-4, min(math.pi / 2.0 - 1e-4, fov_val / 2.0))
    return max(1e-4, r_val) / (s_clamped * math.tan(half_fov))


def compute_screen_size_from_distance(radius: float, distance: float, vertical_fov_rad: float) -> float:
    """Calculates clamped on-screen size fraction S in [0, 1] for a given Euclidean distance."""
    r_val = _require_finite(radius, "radius")
    dist_val = _require_finite(distance, "distance")
    fov_val = _require_finite(vertical_fov_rad, "vertical_fov_rad")
    dist_clamped = max(1e-4, dist_val)
    half_fov = max(1e-4, min(math.pi / 2.0 - 1e-4, fov_val / 2.0))
    s = max(0.0, r_val) / (dist_clamped * math.tan(half_fov))
    return max(0.0, min(1.0, s))


@dataclass(frozen=True, slots=True)
class CoupledTolerances:
    """Typed tolerance bundle derived from the Screen-Space Error bound."""

    delta_world: float
    epsilon_merge: float
    w_crit: float
    planar_angle_deg: float
    area_crit: float
    qem_ratio: float
    screen_size_fraction: float
    tau_sse_pct: float


def compute_screen_space_error_bound(
    radius: float,
    screen_size_fraction: float,
    tau_sse_pct: float = 0.08,
) -> float:
    """Computes allowable world-space error delta_world (m) so screen deviation <= tau_sse_pct."""
    r_val = _require_finite(radius, "radius")
    s_val = _require_finite(screen_size_fraction, "screen_size_fraction")
    tau_val = _require_finite(tau_sse_pct, "tau_sse_pct")
    if tau_val <= 0.0:
        raise ValueError("tau_sse_pct must be a finite positive percentage")

    s_clamped = max(0.001, min(1.0, s_val))
    r = max(1e-4, r_val)
    tau_frac = tau_val / 100.0
    return (2.0 * tau_frac * r) / s_clamped


def compute_coupled_tolerances(
    radius: float,
    screen_size_fraction: float,
    tau_sse_pct: float = 0.08,
    local_curvature_radius: float = 0.1,
) -> CoupledTolerances:
    """Derives all decimation and cleanup tolerances from the master Screen-Space Error bound."""
    r_val = _require_finite(radius, "radius")
    s_val = _require_finite(screen_size_fraction, "screen_size_fraction")
    tau_val = _require_finite(tau_sse_pct, "tau_sse_pct")
    curv_val = _require_finite(local_curvature_radius, "local_curvature_radius")

    s = max(0.001, min(1.0, s_val))
    r = max(1e-4, r_val)
    delta_world = compute_screen_space_error_bound(r, s, tau_val)
    epsilon_merge = max(1e-6, min(r * 0.05, delta_world / 8.0))
    w_crit = delta_world

    r_char = max(1e-3, curv_val)
    ratio_h = min(1.0, max(0.0, delta_world / r_char))
    cos_val = max(-1.0, min(1.0, 1.0 - ratio_h))
    planar_angle_deg = math.degrees(2.0 * math.acos(cos_val))
    planar_angle_clamped = max(0.5, min(45.0, planar_angle_deg))

    area_crit = (math.pi / 4.0) * (delta_world**2)
    gamma = 1.5 * math.sqrt(tau_val / 0.10)
    qem_ratio = max(0.005, min(1.0, math.pow(s, gamma)))

    return CoupledTolerances(
        delta_world=delta_world,
        epsilon_merge=epsilon_merge,
        w_crit=w_crit,
        planar_angle_deg=planar_angle_clamped,
        area_crit=area_crit,
        qem_ratio=qem_ratio,
        screen_size_fraction=s,
        tau_sse_pct=tau_val,
    )


def generate_logarithmic_screen_tiers(num_lods: int, cull_screen_size_pct: float = 0.5) -> list[float]:
    """Generates logarithmically distributed screen percentage thresholds from 100% down to cull_screen_size_pct."""
    cull_val = _require_finite(cull_screen_size_pct, "cull_screen_size_pct")
    if num_lods <= 1:
        return [100.0]

    cull_pct = max(0.01, min(50.0, cull_val))
    tiers: list[float] = []
    for k in range(num_lods):
        if k == 0:
            tiers.append(100.0)
        elif k == num_lods - 1:
            tiers.append(round(cull_pct, 2))
        else:
            fraction = k / float(num_lods - 1)
            pct = 100.0 * math.pow(cull_pct / 100.0, fraction)
            tiers.append(round(pct, 2))
    return tiers


def compute_distance_hysteresis_interval(distance: float, hysteresis_ratio: float = 0.05) -> tuple[float, float]:
    """Computes [dist_in, dist_out] hysteresis band around a nominal transition distance."""
    d_val = _require_finite(distance, "distance")
    h_val = _require_finite(hysteresis_ratio, "hysteresis_ratio")
    d = max(0.0, d_val)
    h = max(0.0, min(0.5, h_val))
    return max(0.0, d * (1.0 - h)), d * (1.0 + h)


def compute_recommended_lod_tiers(
    base_triangles: int,
    cull_screen_size_pct: float = 0.5,
    min_final_tris: int = 200,
    min_tiers: int = 2,
    max_tiers: int = 6,
) -> list[dict[str, float | int | str]]:
    """Computes asset-adaptive LOD tiers halving budgets logarithmically toward min_final_tris."""
    safe_min_tiers = max(2, int(min_tiers))
    safe_max_tiers = max(safe_min_tiers, int(max_tiers))
    if base_triangles <= 0:
        num_tiers = safe_min_tiers
    else:
        ratio_to_floor = max(1.0, float(base_triangles) / float(max(1, int(min_final_tris))))
        raw_steps = math.ceil(math.log2(ratio_to_floor))
        num_tiers = max(safe_min_tiers, min(safe_max_tiers, 1 + raw_steps))

    screen_tiers = generate_logarithmic_screen_tiers(num_tiers, cull_screen_size_pct)
    tiers: list[dict[str, float | int | str]] = []
    ref_tris = base_triangles if base_triangles > 0 else 10000
    for k in range(num_tiers):
        t_pct = 100.0 if k == 0 else max(0.5, round(100.0 * (0.5**k), 2))
        t_tris = max(12, int(round(ref_tris * (t_pct / 100.0))))
        tiers.append(
            {
                "name": f"LOD{k}",
                "screen_size_pct": screen_tiers[k],
                "target_tris_pct": t_pct,
                "target_tris": t_tris,
            }
        )
    return tiers
