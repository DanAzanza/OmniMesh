"""
OmniMesh Vehicle Config Preset Anchor Geometry Positioning Engine.
Computes world-space anchor locations from normalized bounding box dimensions and detected wheel contact points.
"""

from __future__ import annotations

from collections.abc import Sequence
import math

from .compat import Vector

# Extrema dictionary key mapping: anchor_name -> extrema_dict_key
_EXTREMA_KEY_MAP: dict[str, str] = {
    "EXTREMA_NOSE": "Scrape_Nose",
    "EXTREMA_TAIL": "Scrape_Tail",
    "EXTREMA_WING_L": "Scrape_Wing_L",
    "EXTREMA_WING_R": "Scrape_Wing_R",
    "EXTREMA_FIN": "Scrape_Fin",
    "EXTREMA_BUMPER_F_L": "Scrape_Bumper_F_L",
    "EXTREMA_BUMPER_F_R": "Scrape_Bumper_F_R",
    "EXTREMA_BUMPER_R_L": "Scrape_Bumper_R_L",
    "EXTREMA_BUMPER_R_R": "Scrape_Bumper_R_R",
    "EXTREMA_ROOF": "Scrape_Roof",
}

# Declarative anchor coefficients: (x_ref, x_k, y_ref, y_k, z_ref, z_k)
# where ref in {"min", "center", "max", "zero"} and k scales (half_span, length, height).
_AnchorSpec = tuple[str, float, str, float, str, float]
_RELATIVE_ANCHORS: dict[str, _AnchorSpec] = {
    "EXTREMA_NOSE": ("center", 0.0, "max", 0.0, "center", 0.0),
    "EXTREMA_TAIL": ("center", 0.0, "min", 0.0, "center", 0.0),
    "EXTREMA_WING_L": ("min", 0.0, "center", 0.0, "center", 0.0),
    "EXTREMA_WING_R": ("max", 0.0, "center", 0.0, "center", 0.0),
    "EXTREMA_FIN": ("center", 0.0, "min", 0.0, "max", 0.0),
    "COCKPIT_ESTIMATE": ("center", 0.0, "center", 0.2, "center", 0.15),
    "EXTREMA_COCKPIT": ("center", 0.0, "center", 0.2, "center", 0.15),
    "AABB_MIN_Z": ("center", 0.0, "center", 0.0, "min", 0.0),
    "EXTREMA_BELLY": ("center", 0.0, "center", 0.0, "min", 0.0),
    "WHEEL_NOSE": ("center", 0.0, "center", 0.35, "min", 0.0),
    "WHEEL_FRONT": ("center", 0.0, "center", 0.35, "min", 0.0),
    "WHEEL_LEFT": ("center", -0.25, "center", -0.1, "min", 0.0),
    "WHEEL_RIGHT": ("center", 0.25, "center", -0.1, "min", 0.0),
    "WHEEL_FRONT_L": ("center", -0.35, "center", 0.3, "min", 0.0),
    "WHEEL_FRONT_R": ("center", 0.35, "center", 0.3, "min", 0.0),
    "WHEEL_REAR_L": ("center", -0.35, "center", -0.3, "min", 0.0),
    "WHEEL_REAR_R": ("center", 0.35, "center", -0.3, "min", 0.0),
    "WHEEL_TAIL": ("center", 0.0, "center", -0.45, "min", 0.0),
    "EXTREMA_BUMPER_F_L": ("min", 0.0, "max", 0.0, "min", 0.05),
    "EXTREMA_BUMPER_F_R": ("max", 0.0, "max", 0.0, "min", 0.05),
    "EXTREMA_BUMPER_R_L": ("min", 0.0, "min", 0.0, "min", 0.05),
    "EXTREMA_BUMPER_R_R": ("max", 0.0, "min", 0.0, "min", 0.05),
    "EXTREMA_ROOF": ("center", 0.0, "center", 0.0, "max", 0.0),
    "HEADLIGHT_L": ("min", 0.2, "max", 0.0, "min", 0.35),
    "HEADLIGHT_R": ("max", -0.2, "max", 0.0, "min", 0.35),
    "TAILLIGHT_L": ("min", 0.2, "min", 0.0, "min", 0.45),
    "TAILLIGHT_R": ("max", -0.2, "min", 0.0, "min", 0.45),
    "DRIVER_SEAT": ("center", -0.35, "center", -0.05, "min", 0.55),
    "PASSENGER_SEAT": ("center", 0.35, "center", -0.05, "min", 0.55),
    "CHASE_CAMERA": ("center", 0.0, "min", -0.4, "max", 0.3),
    "ROTOR_HUB_MAIN": ("center", 0.0, "center", 0.0, "max", 0.0),
    "ROTOR_HUB_TAIL": ("center", 0.0, "min", 0.0, "center", 0.2),
    "FLOAT_LEFT_KEEL": ("center", -0.25, "center", 0.0, "min", 0.0),
    "FLOAT_RIGHT_KEEL": ("center", 0.25, "center", 0.0, "min", 0.0),
    "TOW_HOOK": ("center", 0.0, "max", 0.0, "min", 0.1),
    "AABB_ORIGIN": ("zero", 0.0, "zero", 0.0, "zero", 0.0),
    "AABB_CENTER": ("center", 0.0, "center", 0.0, "center", 0.0),
}
_DEFAULT_SPEC: _AnchorSpec = ("center", 0.0, "center", 0.0, "center", 0.0)


def _extract_finite_vec3(vec: Sequence[float] | Vector, label: str) -> tuple[float, float, float]:
    """Extracts finite (x, y, z) floats from a Vector or 3-sequence."""
    coords = (float(vec[0]), float(vec[1]), float(vec[2]))
    if not all(math.isfinite(c) for c in coords):
        raise ValueError(f"{label} coordinates must be finite, got {coords!r}")
    return coords


def _eval_axis(ref: str, coeff: float, vmin: float, vcenter: float, vmax: float, extent: float) -> float:
    """Evaluates a single anchor axis expression."""
    if ref == "zero":
        base = 0.0
    elif ref == "min":
        base = vmin
    elif ref == "max":
        base = vmax
    else:
        base = vcenter
    return base + coeff * extent


def compute_preset_anchor_position(
    anchor_name: str,
    offset_norm: Sequence[float],
    extrema: dict[str, tuple[float, float, float]],
    bbox_min: Vector,
    bbox_max: Vector,
    detected_wheels: dict[str, tuple[float, float, float]] | None = None,
) -> Vector:
    """Computes world-space coordinate for a named anchor and normalized offset."""
    raw_min = _extract_finite_vec3(bbox_min, "bbox_min")
    raw_max = _extract_finite_vec3(bbox_max, "bbox_max")
    min_x, max_x = min(raw_min[0], raw_max[0]), max(raw_min[0], raw_max[0])
    min_y, max_y = min(raw_min[1], raw_max[1]), max(raw_min[1], raw_max[1])
    min_z, max_z = min(raw_min[2], raw_max[2]), max(raw_min[2], raw_max[2])

    cx, cy, cz = (min_x + max_x) * 0.5, (min_y + max_y) * 0.5, (min_z + max_z) * 0.5
    half_span = max(0.1, (max_x - min_x) * 0.5)
    length = max(0.1, max_y - min_y)
    height = max(0.1, max_z - min_z)

    ox = float(offset_norm[0]) if len(offset_norm) > 0 else 0.0
    oy = float(offset_norm[1]) if len(offset_norm) > 1 else 0.0
    oz = float(offset_norm[2]) if len(offset_norm) > 2 else 0.0
    if not (math.isfinite(ox) and math.isfinite(oy) and math.isfinite(oz)):
        raise ValueError(f"offset_norm components must be finite, got {offset_norm!r}")

    if detected_wheels and anchor_name in detected_wheels:
        wx, wy, wz = detected_wheels[anchor_name]
        return Vector((wx + ox * half_span, wy + oy * length, wz + oz * height))

    ext_key = _EXTREMA_KEY_MAP.get(anchor_name, "")
    if ext_key and ext_key in extrema:
        ex, ey, ez = extrema[ext_key]
    else:
        xr, xk, yr, yk, zr, zk = _RELATIVE_ANCHORS.get(anchor_name, _DEFAULT_SPEC)
        ex = _eval_axis(xr, xk, min_x, cx, max_x, half_span)
        ey = _eval_axis(yr, yk, min_y, cy, max_y, length)
        ez = _eval_axis(zr, zk, min_z, cz, max_z, height)

    return Vector((ex + ox * half_span, ey + oy * length, ez + oz * height))


__all__ = ["compute_preset_anchor_position"]
