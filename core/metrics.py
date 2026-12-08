"""
Mathematical & Screen-Space Error Metrics Engine.
Provides projection solvers, PCA bounding extents, and coupled SSE tolerances.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

from .compat import Vector

try:
    import mathutils
except ImportError:
    # Standalone test fallback without blender mathutils
    mathutils = None


def compute_vertical_fov(camera_angle_rad: float, aspect_ratio: float, sensor_fit: str = "AUTO") -> float:
    """
    Computes the exact vertical field of view (in radians) from camera angle,
    aspect ratio (width / height), and sensor fit setting.
    """
    if aspect_ratio <= 0.0:
        aspect_ratio = 16.0 / 9.0

    angle_clamped = max(1e-4, min(math.pi - 1e-4, camera_angle_rad))

    resolved_fit = sensor_fit
    if resolved_fit == "AUTO":
        resolved_fit = "HORIZONTAL" if aspect_ratio >= 1.0 else "VERTICAL"

    if resolved_fit == "VERTICAL":
        return angle_clamped
    else:  # HORIZONTAL
        # tan(theta_v / 2) = tan(theta_h / 2) / aspect_ratio
        half_h = angle_clamped / 2.0
        tan_v = math.tan(half_h) / aspect_ratio
        return 2.0 * math.atan(max(1e-4, tan_v))


def compute_bounding_sphere(
    coords: Sequence[Sequence[float] | Vector | None],
) -> tuple[Vector | tuple[float, float, float], float]:
    """
    Computes the bounding sphere center and radius for a collection of 3D points.
    Uses symmetric AABB extents to prevent dense vertex clusters (e.g. cockpits/bevels)
    from skewing the center and artificially inflating the radius.
    Works with mathutils.Vector or list/tuple of (x, y, z).
    """
    if not coords:
        return Vector((0.0, 0.0, 0.0)), 1.0

    valid_coords = [c for c in coords if c is not None]
    if not valid_coords:
        return Vector((0.0, 0.0, 0.0)), 1.0

    min_x = min(float(c[0]) for c in valid_coords)
    max_x = max(float(c[0]) for c in valid_coords)
    min_y = min(float(c[1]) for c in valid_coords)
    max_y = max(float(c[1]) for c in valid_coords)
    min_z = min(float(c[2]) for c in valid_coords)
    max_z = max(float(c[2]) for c in valid_coords)

    cx = (min_x + max_x) * 0.5
    cy = (min_y + max_y) * 0.5
    cz = (min_z + max_z) * 0.5

    center = Vector((cx, cy, cz))
    radius = max(
        math.sqrt((float(c[0]) - cx) ** 2 + (float(c[1]) - cy) ** 2 + (float(c[2]) - cz) ** 2) for c in valid_coords
    )

    return center, max(1e-4, radius)


def compute_distance_from_screen_size(radius: float, screen_size_fraction: float, vertical_fov_rad: float) -> float:
    """
    Calculates exact camera Euclidean distance for a given target on-screen size fraction S in (0, 1].
    Formula: d = r / (S * tan(theta_v / 2))
    """
    s_clamped = max(0.001, min(1.0, screen_size_fraction))
    half_fov = max(1e-4, min(math.pi / 2.0 - 1e-4, vertical_fov_rad / 2.0))
    r = max(1e-4, radius)
    return r / (s_clamped * math.tan(half_fov))


def compute_screen_size_from_distance(radius: float, distance: float, vertical_fov_rad: float) -> float:
    """
    Calculates on-screen size fraction S in [0, 1] for a given Euclidean distance.
    Formula: S = r / (d * tan(theta_v / 2))
    """
    dist_clamped = max(1e-4, distance)
    half_fov = max(1e-4, min(math.pi / 2.0 - 1e-4, vertical_fov_rad / 2.0))
    r = max(0.0, radius)
    s = r / (dist_clamped * math.tan(half_fov))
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
    """
    Computes the maximum allowable world-space error delta_world (in meters)
    to ensure screen-space deviation <= tau_sse_pct percent of screen height.

    Formula: delta_world = (2 * tau_fraction * r) / S
    where tau_fraction = tau_sse_pct / 100.0.
    Screen height H cancels out completely, making the bound resolution-independent.
    """
    if not math.isfinite(tau_sse_pct) or tau_sse_pct <= 0.0:
        raise ValueError("tau_sse_pct must be a finite positive percentage")

    s_clamped = max(0.001, min(1.0, screen_size_fraction))
    r = max(1e-4, radius)
    tau_frac = tau_sse_pct / 100.0

    return (2.0 * tau_frac * r) / s_clamped


def compute_coupled_tolerances(
    radius: float,
    screen_size_fraction: float,
    tau_sse_pct: float = 0.08,
    local_curvature_radius: float = 0.1,
) -> CoupledTolerances:
    """
    Derives all decimation and cleanup tolerances from the master Screen-Space Error bound.
    """
    s = max(0.001, min(1.0, screen_size_fraction))
    r = max(1e-4, radius)
    delta_world = compute_screen_space_error_bound(r, s, tau_sse_pct)

    # 1. Epsilon Merge Distance (clamped between 1µm and 5% of radius)
    epsilon_merge = max(1e-6, min(r * 0.05, delta_world / 8.0))

    # 2. Sub-pixel Feature Dissolution threshold
    w_crit = delta_world

    # 3. Planar Bevel Angle Limit (degrees, clamped to max 45°)
    r_char = max(1e-3, local_curvature_radius)
    ratio_h = min(1.0, max(0.0, delta_world / r_char))
    cos_val = max(-1.0, min(1.0, 1.0 - ratio_h))
    planar_angle_deg = math.degrees(2.0 * math.acos(cos_val))
    planar_angle_clamped = max(0.5, min(45.0, planar_angle_deg))

    # 4. Critical Surface Area for Material Consolidation (m²)
    area_crit = (math.pi / 4.0) * (delta_world**2)

    # 5. Power-Law QEM Decimation Ratio calibrated against nominal 0.10% baseline
    nominal_pct = 0.10
    gamma = 1.5 * math.sqrt(tau_sse_pct / nominal_pct)
    qem_ratio = max(0.005, min(1.0, math.pow(s, gamma)))

    return CoupledTolerances(
        delta_world=delta_world,
        epsilon_merge=epsilon_merge,
        w_crit=w_crit,
        planar_angle_deg=planar_angle_clamped,
        area_crit=area_crit,
        qem_ratio=qem_ratio,
        screen_size_fraction=s,
        tau_sse_pct=tau_sse_pct,
    )


def generate_logarithmic_screen_tiers(num_lods: int, cull_screen_size_pct: float = 0.5) -> list[float]:
    """
    Generates geometrically/logarithmically distributed screen percentage thresholds
    from 100% down to cull_screen_size_pct.
    """
    if num_lods <= 1:
        return [100.0]

    cull_pct = max(0.01, min(50.0, cull_screen_size_pct))
    tiers = []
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
    """
    Computes [dist_in, dist_out] hysteresis band around a nominal transition distance.
    Prevents camera popping/fluttering when moving near LOD boundary thresholds in real-time engines.

    Args:
        distance: Nominal transition distance in meters.
        hysteresis_ratio: Fractional deadband width (default 5% = 0.05).

    Returns:
        tuple[float, float]: (dist_in, dist_out) where dist_in < distance < dist_out.
    """
    d = max(0.0, float(distance))
    h = max(0.0, min(0.5, float(hysteresis_ratio)))
    dist_in = max(0.0, d * (1.0 - h))
    dist_out = d * (1.0 + h)
    return dist_in, dist_out


def compute_recommended_lod_tiers(
    base_triangles: int,
    cull_screen_size_pct: float = 0.5,
    min_final_tris: int = 200,
    min_tiers: int = 2,
    max_tiers: int = 6,
) -> list[dict[str, float | int | str]]:
    """
    Computes an asset-adaptive list of LOD tier dicts based on base_triangles.
    Halves triangle budgets logarithmically down toward min_final_tris within [min_tiers, max_tiers].
    """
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
