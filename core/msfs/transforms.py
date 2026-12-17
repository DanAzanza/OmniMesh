"""
MSFS Mathematical Coordinate Transformations.
Handles unit conversions (Feet <-> Meters) and axis permutations between
MSFS aircraft body frame and Blender coordinate space without bpy dependencies.
"""

from __future__ import annotations

from collections.abc import Sequence
import logging
import math

from ..units import DEFAULT_UNIT_SCALE, bu_to_meters, meters_to_bu

logger = logging.getLogger(__name__)

FEET_TO_METERS: float = 0.3048
METERS_TO_FEET: float = 1.0 / 0.3048

type _Mat3 = list[list[float]]


def msfs_to_blender(
    long_ft: float,
    lat_ft: float,
    vert_ft: float,
    datum_ft: tuple[float, float, float] = (0.0, 0.0, 0.0),
    unit_scale: float = DEFAULT_UNIT_SCALE,
) -> tuple[float, float, float]:
    """Transforms MSFS (Long, Lat, Vert) in feet relative to datum into Blender world BU (X, Y, Z)."""
    abs_long = long_ft + datum_ft[0]
    abs_lat = lat_ft + datum_ft[1]
    abs_vert = vert_ft + datum_ft[2]

    blender_x = meters_to_bu(abs_lat * FEET_TO_METERS, unit_scale)
    blender_y = meters_to_bu(abs_long * FEET_TO_METERS, unit_scale)
    blender_z = meters_to_bu(abs_vert * FEET_TO_METERS, unit_scale)

    return (blender_x, blender_y, blender_z)


def blender_to_msfs(
    x_bu: float,
    y_bu: float,
    z_bu: float,
    datum_ft: tuple[float, float, float] = (0.0, 0.0, 0.0),
    unit_scale: float = DEFAULT_UNIT_SCALE,
) -> tuple[float, float, float]:
    """Transforms Blender world BU (X, Y, Z) into MSFS (Long, Lat, Vert) in feet relative to datum."""
    abs_lat = bu_to_meters(x_bu, unit_scale) * METERS_TO_FEET
    abs_long = bu_to_meters(y_bu, unit_scale) * METERS_TO_FEET
    abs_vert = bu_to_meters(z_bu, unit_scale) * METERS_TO_FEET

    return (abs_long - datum_ft[0], abs_lat - datum_ft[1], abs_vert - datum_ft[2])


def format_coordinate_float(val: float, precision: int = 4) -> str:
    """Formats a finite floating-point coordinate cleanly to prevent precision drift and git churn."""
    if not math.isfinite(val):
        raise ValueError(f"Non-finite coordinate value cannot be serialized: {val!r}")
    if abs(val) < 1e-6:
        return "0"

    formatted = f"{val:.{precision}f}"
    if "." in formatted:
        formatted = formatted.rstrip("0").rstrip(".")
    return "0" if formatted == "-0" else formatted


def _rot_matrix_x(angle_rad: float) -> _Mat3:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]]


def _rot_matrix_y(angle_rad: float) -> _Mat3:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]


def _rot_matrix_z(angle_rad: float) -> _Mat3:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]


def _mat_mul(a: _Mat3, b: _Mat3) -> _Mat3:
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def _matrix_to_euler_xyz(m: _Mat3) -> tuple[float, float, float]:
    """Extracts standard Blender XYZ Euler angles (radians) from a 3x3 rotation matrix M = Rz * Ry * Rx."""
    m20 = max(-1.0, min(1.0, m[2][0]))
    ry = math.asin(-m20)
    cos_y = math.cos(ry)
    if abs(cos_y) > 1e-6:
        rx = math.atan2(m[2][1], m[2][2])
        rz = math.atan2(m[1][0], m[0][0])
    else:
        # Gimbal lock at ry = +/- 90 deg (rz = 0 => m[1][1] = cos(rx), m[1][2] = -sin(rx))
        rx = math.atan2(-m[1][2], m[1][1])
        rz = 0.0
    return (rx, ry, rz)


def _euler_xyz_to_matrix(rx: float, ry: float, rz: float) -> _Mat3:
    """Constructs 3x3 rotation matrix M = Rz * Ry * Rx from Blender XYZ Euler angles (radians)."""
    return _mat_mul(_rot_matrix_z(rz), _mat_mul(_rot_matrix_y(ry), _rot_matrix_x(rx)))


def _msfs_pbh_to_matrix(pitch_deg: float, bank_deg: float, heading_deg: float) -> _Mat3:
    """Constructs aerospace rotation matrix R_msfs = Rz(-heading) * Rx(-pitch) * Ry(bank)."""
    r_heading = _rot_matrix_z(-math.radians(heading_deg))
    r_pitch = _rot_matrix_x(-math.radians(pitch_deg))
    r_bank = _rot_matrix_y(math.radians(bank_deg))
    return _mat_mul(_mat_mul(r_heading, r_pitch), r_bank)


def _matrix_to_msfs_pbh(r_msfs: _Mat3) -> tuple[float, float, float]:
    """Decomposes R_msfs = Rz(-h) * Rx(-p) * Ry(b) into (Pitch, Bank, Heading) in degrees."""
    m21 = max(-1.0, min(1.0, r_msfs[2][1]))
    pitch_rad = math.asin(-m21)
    pitch_deg = math.degrees(pitch_rad)
    cos_p = math.cos(pitch_rad)

    if abs(cos_p) > 1e-5:
        heading_deg = math.degrees(math.atan2(r_msfs[0][1], r_msfs[1][1]))
        bank_deg = math.degrees(math.atan2(-r_msfs[2][0], r_msfs[2][2]))
    else:
        # Gimbal lock at Pitch = +/- 90 deg
        heading_deg = math.degrees(math.atan2(-r_msfs[1][0], r_msfs[0][0]))
        bank_deg = 0.0

    return (pitch_deg, bank_deg, heading_deg)


def msfs_pbh_to_blender_rotation(
    pitch_deg: float,
    bank_deg: float,
    heading_deg: float,
) -> tuple[float, float, float]:
    """Transforms MSFS Light/Camera PBH (degrees) into Blender XYZ Euler angles (radians)."""
    r_msfs = _msfs_pbh_to_matrix(pitch_deg, bank_deg, heading_deg)
    # R_basis (+90 deg around X) maps local -Z optical/lamp axis to MSFS forward +Y
    r_basis = _rot_matrix_x(math.pi / 2.0)
    return _matrix_to_euler_xyz(_mat_mul(r_msfs, r_basis))


def blender_rotation_to_msfs_pbh(
    rx_rad: float,
    ry_rad: float,
    rz_rad: float,
) -> tuple[float, float, float]:
    """Inverts Blender spotlight/camera XYZ Euler angles (radians) back to MSFS PBH (degrees)."""
    m_blender = _euler_xyz_to_matrix(rx_rad, ry_rad, rz_rad)
    r_msfs = _mat_mul(m_blender, _rot_matrix_x(-math.pi / 2.0))
    return _matrix_to_msfs_pbh(r_msfs)


def msfs_zoom_to_blender_focal_length(zoom: float, base_focal_mm: float = 35.0) -> float:
    """Converts MSFS InitialZoom scalar to Blender camera focal length (mm)."""
    if not math.isfinite(base_focal_mm) or base_focal_mm <= 0.0:
        raise ValueError(f"base_focal_mm must be finite and > 0, got {base_focal_mm!r}")
    if not math.isfinite(zoom) or zoom <= 0.0:
        return float(base_focal_mm)
    clamped_zoom = max(0.1, min(10.0, zoom))
    return float(base_focal_mm * clamped_zoom)


def blender_focal_length_to_msfs_zoom(focal_mm: float, base_focal_mm: float = 35.0) -> float:
    """Converts Blender camera focal length (mm) back to MSFS InitialZoom scalar."""
    if not math.isfinite(base_focal_mm) or base_focal_mm <= 0.0:
        raise ValueError(f"base_focal_mm must be finite and > 0, got {base_focal_mm!r}")
    if not math.isfinite(focal_mm) or focal_mm <= 0.0:
        return 1.0
    raw_zoom = focal_mm / base_focal_mm
    return float(round(max(0.1, min(10.0, raw_zoom)), 3))


def mirror_pbh_rotation(
    pitch_deg: float,
    bank_deg: float,
    heading_deg: float,
) -> tuple[float, float, float]:
    """Reflects aerospace PBH orientation across the sagittal symmetry plane (X = 0)."""
    return (pitch_deg, -bank_deg, -heading_deg)


def mirror_spatial_coords(
    long_ft: float,
    lat_ft: float,
    vert_ft: float,
) -> tuple[float, float, float]:
    """Reflects an MSFS relative coordinate triplet across the sagittal symmetry plane (X = 0)."""
    return (long_ft, -lat_ft, vert_ft)


def msfs_pbh_to_blender_empty_rotation(
    pitch_deg: float,
    bank_deg: float,
    heading_deg: float,
) -> tuple[float, float, float]:
    """Transforms MSFS attachment PBH (degrees) into Blender XYZ Euler angles (radians) for Empties."""
    r_msfs = _msfs_pbh_to_matrix(pitch_deg, bank_deg, heading_deg)
    return _matrix_to_euler_xyz(r_msfs)


def blender_empty_rotation_to_msfs_pbh(
    rx_rad: float,
    ry_rad: float,
    rz_rad: float,
) -> tuple[float, float, float]:
    """Inverts Blender attachment Empty XYZ Euler angles (radians) back to MSFS PBH (degrees)."""
    r_msfs = _euler_xyz_to_matrix(rx_rad, ry_rad, rz_rad)
    return _matrix_to_msfs_pbh(r_msfs)


def parse_float_value(raw: str, context: str, *, warnings: list[str] | None = None) -> float | None:
    """Parses a single finite scalar float string, recording malformed or non-finite inputs."""
    try:
        val = float(raw)
        if not math.isfinite(val):
            raise ValueError("non-finite float value")
        return val
    except ValueError as exc:
        msg = f"Malformed numeric value '{raw}' in {context}: {exc}"
        logger.warning(msg)
        if warnings is not None:
            warnings.append(msg)
        return None


def parse_float_triple(
    tokens: Sequence[str],
    context: str,
    *,
    warnings: list[str] | None = None,
) -> tuple[float, float, float] | None:
    """Parses three comma-split finite float tokens, recording malformed or non-finite values."""
    if len(tokens) < 3:
        return None
    try:
        vals = (float(tokens[0]), float(tokens[1]), float(tokens[2]))
        if not all(math.isfinite(v) for v in vals):
            raise ValueError("non-finite coordinate value")
        return vals
    except ValueError as exc:
        msg = f"Skipping malformed 3-tuple in {context} ({list(tokens[:3])!r}): {exc}"
        logger.warning(msg)
        if warnings is not None:
            warnings.append(msg)
        return None
