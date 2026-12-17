"""Central Scene Unit Conversion Utilities for OmniMesh.

Provides pure, strictly typed helpers to convert between Blender scene units (BU)
and physical meters across non-meter scenes (millimeters, centimeters, inches).
"""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    import bpy

DEFAULT_UNIT_SCALE: float = 1.0
UNIT_SCALE_EPSILON: float = 1e-6


def _validate_finite_scalar(value: object, name: str = "value") -> float:
    """Validates that ``value`` is a finite real scalar (rejecting bool, NaN, and Inf)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Invalid {name} type: {type(value).__name__}")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return num


def _validate_unit_scale(unit_scale: float) -> float:
    """Validates that ``unit_scale`` is a finite positive float."""
    scale = _validate_finite_scalar(unit_scale, "unit_scale")
    if scale <= 0.0:
        raise ValueError(f"unit_scale must be > 0, got {unit_scale!r}")
    return scale


def _validate_vec3(coords: Sequence[float]) -> tuple[float, float, float]:
    """Validates a 3-element numeric vector, rejecting strings, wrong lengths, bools, and non-finite values."""
    if isinstance(coords, (str, bytes, bytearray)):
        raise ValueError(f"Expected 3-element coordinate sequence, got {type(coords).__name__}")
    if len(coords) != 3:
        raise ValueError(f"Expected 3 coordinates, got {len(coords)}")
    return (
        _validate_finite_scalar(coords[0], "coords[0]"),
        _validate_finite_scalar(coords[1], "coords[1]"),
        _validate_finite_scalar(coords[2], "coords[2]"),
    )


def get_scene_unit_scale(scene: bpy.types.Scene | None) -> float:
    """Returns the scene's ``unit_settings.scale_length`` if finite and > 0, else ``1.0``."""
    if scene is None:
        return DEFAULT_UNIT_SCALE
    try:
        unit_settings = scene.unit_settings
        if unit_settings is None:
            return DEFAULT_UNIT_SCALE
        raw_scale: object = unit_settings.scale_length
        return _validate_unit_scale(cast("float", raw_scale))
    except (AttributeError, ReferenceError, TypeError, ValueError):
        return DEFAULT_UNIT_SCALE


def is_non_meter_scene(unit_scale: float) -> bool:
    """Returns True when ``unit_scale`` differs meaningfully from 1.0 meter per BU."""
    scale = _validate_unit_scale(unit_scale)
    return abs(scale - DEFAULT_UNIT_SCALE) > UNIT_SCALE_EPSILON


def bu_to_meters(value: float, unit_scale: float = DEFAULT_UNIT_SCALE) -> float:
    """Converts a scalar distance from Blender Units (BU) to physical meters."""
    val = _validate_finite_scalar(value, "value")
    scale = _validate_unit_scale(unit_scale)
    return val * scale


def meters_to_bu(value: float, unit_scale: float = DEFAULT_UNIT_SCALE) -> float:
    """Converts a scalar distance from physical meters to Blender Units (BU)."""
    val = _validate_finite_scalar(value, "value")
    scale = _validate_unit_scale(unit_scale)
    return val / scale


def vec_bu_to_meters(coords: Sequence[float], unit_scale: float = DEFAULT_UNIT_SCALE) -> tuple[float, float, float]:
    """Converts a 3D vector from Blender Units (BU) to physical meters."""
    x, y, z = _validate_vec3(coords)
    scale = _validate_unit_scale(unit_scale)
    return (x * scale, y * scale, z * scale)


def vec_meters_to_bu(coords: Sequence[float], unit_scale: float = DEFAULT_UNIT_SCALE) -> tuple[float, float, float]:
    """Converts a 3D vector from physical meters to Blender Units (BU)."""
    x, y, z = _validate_vec3(coords)
    scale = _validate_unit_scale(unit_scale)
    return (x / scale, y / scale, z / scale)


def get_parent_world_scale(parent: bpy.types.Object | None) -> tuple[float, float, float]:
    """Returns positive world scale ``(sx, sy, sz)`` of ``parent``, or ``(1.0, 1.0, 1.0)``."""
    if parent is None:
        return (1.0, 1.0, 1.0)
    raw_scale: object = None
    try:
        mw = parent.matrix_world
        if mw is not None:
            raw_scale = mw.to_scale()
    except (AttributeError, ReferenceError, TypeError, ValueError, RuntimeError):
        raw_scale = None
    if raw_scale is None:
        try:
            raw_scale = parent.scale
        except (AttributeError, ReferenceError):
            return (1.0, 1.0, 1.0)
    try:
        seq = cast("Sequence[float]", raw_scale)
        if len(seq) < 3:
            return (1.0, 1.0, 1.0)
        vals: list[float] = []
        for idx in range(3):
            comp = _validate_finite_scalar(seq[idx], f"scale[{idx}]")
            mag = abs(comp)
            vals.append(mag if mag > 1e-9 else 1.0)
        return (vals[0], vals[1], vals[2])
    except (AttributeError, ReferenceError, TypeError, ValueError, IndexError):
        return (1.0, 1.0, 1.0)
