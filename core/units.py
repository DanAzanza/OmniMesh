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


def _validate_unit_scale(unit_scale: float) -> float:
    """Validates that ``unit_scale`` is a finite positive float."""
    if isinstance(unit_scale, bool) or not isinstance(unit_scale, (int, float)):
        raise ValueError(f"Invalid unit_scale type: {type(unit_scale).__name__}")
    scale = float(unit_scale)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"unit_scale must be finite and > 0, got {unit_scale!r}")
    return scale


def get_scene_unit_scale(scene: bpy.types.Scene | None) -> float:
    """Returns the scene's ``unit_settings.scale_length`` if finite and > 0, else ``1.0``."""
    if scene is None:
        return DEFAULT_UNIT_SCALE
    try:
        unit_settings = scene.unit_settings
        if unit_settings is None:
            return DEFAULT_UNIT_SCALE
        raw_scale: object = unit_settings.scale_length
    except AttributeError:
        return DEFAULT_UNIT_SCALE
    if isinstance(raw_scale, bool) or not isinstance(raw_scale, (int, float)):
        return DEFAULT_UNIT_SCALE
    scale = float(raw_scale)
    if not math.isfinite(scale) or scale <= 0.0:
        return DEFAULT_UNIT_SCALE
    return scale


def is_non_meter_scene(unit_scale: float) -> bool:
    """Returns True when ``unit_scale`` differs meaningfully from 1.0 meter per BU."""
    return abs(float(unit_scale) - DEFAULT_UNIT_SCALE) > UNIT_SCALE_EPSILON


def bu_to_meters(value: float, unit_scale: float = DEFAULT_UNIT_SCALE) -> float:
    """Converts a scalar distance from Blender Units (BU) to physical meters."""
    scale = _validate_unit_scale(unit_scale)
    return float(value) * scale


def meters_to_bu(value: float, unit_scale: float = DEFAULT_UNIT_SCALE) -> float:
    """Converts a scalar distance from physical meters to Blender Units (BU)."""
    scale = _validate_unit_scale(unit_scale)
    return float(value) / scale


def vec_bu_to_meters(coords: Sequence[float], unit_scale: float = DEFAULT_UNIT_SCALE) -> tuple[float, float, float]:
    """Converts a 3D vector from Blender Units (BU) to physical meters."""
    if len(coords) < 3:
        raise ValueError(f"Expected at least 3 coordinates, got {len(coords)}")
    scale = _validate_unit_scale(unit_scale)
    return (float(coords[0]) * scale, float(coords[1]) * scale, float(coords[2]) * scale)


def vec_meters_to_bu(coords: Sequence[float], unit_scale: float = DEFAULT_UNIT_SCALE) -> tuple[float, float, float]:
    """Converts a 3D vector from physical meters to Blender Units (BU)."""
    if len(coords) < 3:
        raise ValueError(f"Expected at least 3 coordinates, got {len(coords)}")
    scale = _validate_unit_scale(unit_scale)
    return (float(coords[0]) / scale, float(coords[1]) / scale, float(coords[2]) / scale)


def get_parent_world_scale(parent: bpy.types.Object | None) -> tuple[float, float, float]:
    """Returns positive world scale ``(sx, sy, sz)`` of ``parent``, or ``(1.0, 1.0, 1.0)``."""
    if parent is None:
        return (1.0, 1.0, 1.0)
    raw_scale: object = None
    try:
        mw = parent.matrix_world
        if mw is not None:
            raw_scale = mw.to_scale()
    except AttributeError:
        raw_scale = None
    if raw_scale is None:
        try:
            raw_scale = parent.scale
        except AttributeError:
            return (1.0, 1.0, 1.0)
    try:
        seq = cast("Sequence[float]", raw_scale)
        sx = abs(float(seq[0]))
        sy = abs(float(seq[1]))
        sz = abs(float(seq[2]))
    except (AttributeError, TypeError, ValueError, IndexError):
        return (1.0, 1.0, 1.0)
    return (
        sx if math.isfinite(sx) and sx > 1e-9 else 1.0,
        sy if math.isfinite(sy) and sy > 1e-9 else 1.0,
        sz if math.isfinite(sz) and sz > 1e-9 else 1.0,
    )
