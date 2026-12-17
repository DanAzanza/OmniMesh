# -----------------------------------------------------------------------------
# OmniMesh - Vehicle Geometry Analysis & Feature Extraction
# -----------------------------------------------------------------------------

"""Geometry processing routines for vehicle and airframe models.

Provides vectorized NumPy vertex extraction, semantic object filtering to ignore
propellers, antennas, and static wicks, extreme airframe and ground-vehicle boundary
detection, wheel submesh matching, and Class 2 scrape point formatting.
"""

from __future__ import annotations

from collections.abc import Sequence
import logging
import math
import re
from typing import TYPE_CHECKING, cast

import numpy as np

from .compat import Vector

if TYPE_CHECKING:
    import bpy

logger = logging.getLogger(__name__)

# Regex pattern to exclude non-structural elements (antennas, props, wicks, lights, interiors)
# Note negative lookbehind (?<!f) avoids matching "Flight" (e.g. Flight_Control_Wing).
EXCLUDED_OBJECT_PATTERN = re.compile(
    r"(?i)(prop|rotor|blade|spinner|antenna|wick|glass|interior|pilot|(?<!f)light|shadow|collider|hitbox)"
)

# Regex patterns for wheel/gear/tire submesh detection and false-positive exclusion
WHEEL_OBJECT_PATTERN = re.compile(r"(?i)(wheel|tire|gear)")
WHEEL_EXCLUDED_PATTERN = re.compile(
    r"(?i)(trim|lever|door|cockpit|indicator|handle|gearbox|prop|bay|well|switch|pedal|brake_disc)"
)

# Standard default parameter template for MSFS Class 2 (Scrape) contact points:
SCRAPE_CLASS_2_DEFAULTS = (
    2,
    0.0,
    0.0,
    0.0,
    1500.0,
    0,
    0.0,
    0.0,
    0.0,
    1.0,
    0.5,
    0.0,
    0.0,
    0.0,
    0,
    1,
)

_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")


def is_structural_airframe_object(obj_name: str) -> bool:
    """Checks whether an object name represents structural airframe skin rather than trim/props/lights."""
    return not bool(EXCLUDED_OBJECT_PATTERN.search(obj_name))


def extract_world_vertices_numpy(
    obj: bpy.types.Object | Sequence[bpy.types.Object] | None,
    depsgraph: bpy.types.Depsgraph | None = None,
) -> np.ndarray:
    """Extracts world-space vertex coordinates (N, 3) float32 using NumPy buffers."""
    if isinstance(obj, (str, bytes)):
        raise TypeError(f"Expected Blender Object or Sequence of Objects, got {type(obj).__name__}")
    if isinstance(obj, Sequence):
        return collect_airframe_vertices(list(obj), depsgraph=depsgraph, filter_non_structural=False)
    if obj is None or obj.type != "MESH" or obj.data is None:
        return np.empty((0, 3), dtype=np.float32)

    b_obj = cast("bpy.types.Object", obj)
    eval_obj: bpy.types.Object = b_obj.evaluated_get(depsgraph) if depsgraph is not None else b_obj
    eval_mesh: bpy.types.Mesh | None = None
    try:
        if depsgraph is not None:
            eval_mesh = eval_obj.to_mesh(preserve_all_data_layers=False, depsgraph=depsgraph)
            mesh_data = eval_mesh
        else:
            mesh_data = cast("bpy.types.Mesh | None", eval_obj.data)

        if mesh_data is None:
            return np.empty((0, 3), dtype=np.float32)
        num_verts = len(mesh_data.vertices)
        if num_verts == 0:
            return np.empty((0, 3), dtype=np.float32)

        local_coords = np.empty(num_verts * 3, dtype=np.float32)
        mesh_data.vertices.foreach_get("co", local_coords)
        local_coords = local_coords.reshape((num_verts, 3))

        world_matrix = np.array(eval_obj.matrix_world, dtype=np.float32)
        return local_coords @ world_matrix[:3, :3].T + world_matrix[:3, 3]
    finally:
        if eval_mesh is not None and depsgraph is not None:
            eval_obj.to_mesh_clear()


def collect_airframe_vertices(
    objects: list[bpy.types.Object],
    depsgraph: bpy.types.Depsgraph | None = None,
    filter_non_structural: bool = True,
) -> np.ndarray:
    """Collects world-space vertices across airframe objects into a combined (N, 3) float32 array."""
    coord_arrays: list[np.ndarray] = []
    for obj in objects:
        if filter_non_structural and not is_structural_airframe_object(obj.name):
            logger.debug("Excluding non-structural object: %s", obj.name)
            continue
        coords = extract_world_vertices_numpy(obj, depsgraph=depsgraph)
        if coords.shape[0] > 0:
            coord_arrays.append(coords)
    return np.vstack(coord_arrays) if coord_arrays else np.empty((0, 3), dtype=np.float32)


def _filter_finite_vertices(vertices: np.ndarray, *, min_verts: int, label: str) -> np.ndarray:
    """Validates a 2D (N, 3) vertex array and returns finite rows when count >= min_verts."""
    if not isinstance(vertices, np.ndarray) or vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError(f"Expected 2D (N, 3) vertex array for {label}")
    finite_verts = vertices[np.all(np.isfinite(vertices), axis=1)]
    if finite_verts.shape[0] < min_verts:
        raise ValueError(f"Insufficient vertices for {label}: {finite_verts.shape[0]}")
    return finite_verts


def _point_tuple(arr: np.ndarray, idx: int) -> tuple[float, float, float]:
    """Extracts a 3D float tuple from row idx of an (N, 3) array."""
    return (float(arr[idx, 0]), float(arr[idx, 1]), float(arr[idx, 2]))


def detect_airframe_extrema(
    vertices: np.ndarray,
    fuselage_width_tol_m: float = 0.4,
    percentile_clamp: float = 99.9,
) -> dict[str, tuple[float, float, float]]:
    """Detects extreme lateral wingtips and centerline nose/tail/keel/fin airframe points."""
    if isinstance(fuselage_width_tol_m, bool) or not math.isfinite(fuselage_width_tol_m) or fuselage_width_tol_m < 0.0:
        raise ValueError(f"fuselage_width_tol_m must be finite and >= 0, got {fuselage_width_tol_m!r}")
    if (
        isinstance(percentile_clamp, bool)
        or not math.isfinite(percentile_clamp)
        or not 50.0 <= percentile_clamp <= 100.0
    ):
        raise ValueError(f"percentile_clamp must be within [50.0, 100.0], got {percentile_clamp!r}")

    finite_verts = _filter_finite_vertices(vertices, min_verts=4, label="airframe extrema")
    x_min_threshold = float(np.percentile(finite_verts[:, 0], 100.0 - percentile_clamp, method="nearest"))
    x_max_threshold = float(np.percentile(finite_verts[:, 0], percentile_clamp, method="nearest"))

    left_candidates = finite_verts[finite_verts[:, 0] >= x_min_threshold]
    left_src = left_candidates if left_candidates.shape[0] > 0 else finite_verts
    right_candidates = finite_verts[finite_verts[:, 0] <= x_max_threshold]
    right_src = right_candidates if right_candidates.shape[0] > 0 else finite_verts

    centerline = finite_verts[np.abs(finite_verts[:, 0]) <= fuselage_width_tol_m]
    if centerline.shape[0] < 4:
        centerline = finite_verts

    return {
        "Scrape_Wing_L": _point_tuple(left_src, int(np.argmin(left_src[:, 0]))),
        "Scrape_Wing_R": _point_tuple(right_src, int(np.argmax(right_src[:, 0]))),
        "Scrape_Nose": _point_tuple(centerline, int(np.argmax(centerline[:, 1]))),
        "Scrape_Tail": _point_tuple(centerline, int(np.argmin(centerline[:, 1]))),
        "Scrape_Keel": _point_tuple(centerline, int(np.argmin(centerline[:, 2]))),
        "Scrape_Fin": _point_tuple(centerline, int(np.argmax(centerline[:, 2]))),
    }


def format_class_2_scrape_tokens(
    name_tag: str,
    coords_ft: tuple[float, float, float],
    margin_ft: float = 0.0,
) -> list[str]:
    """Formats a 16-parameter Class 2 contact point token list for MSFS flight_model.cfg."""
    long_ft, lat_ft, vert_ft = coords_ft
    if "Wing_L" in name_tag:
        lat_ft -= margin_ft
    elif "Wing_R" in name_tag:
        lat_ft += margin_ft
    elif "Nose" in name_tag:
        long_ft += margin_ft
    elif "Tail" in name_tag:
        long_ft -= margin_ft
    elif "Keel" in name_tag:
        vert_ft -= margin_ft
    elif "Fin" in name_tag:
        vert_ft += margin_ft

    tokens: list[object] = list(SCRAPE_CLASS_2_DEFAULTS)
    tokens[1] = f"{long_ft:.2f}"
    tokens[2] = f"{lat_ft:.2f}"
    tokens[3] = f"{vert_ft:.2f}"
    return [str(t) for t in tokens]


def _wheel_contact_from_object(
    obj: bpy.types.Object,
    depsgraph: bpy.types.Depsgraph | None,
) -> tuple[float, float, float] | None:
    """Computes bottom-center world contact point from wheel mesh vertices or bound_box."""
    coords = (
        extract_world_vertices_numpy(obj)
        if depsgraph is None
        else extract_world_vertices_numpy(obj, depsgraph=depsgraph)
    )
    if coords.shape[0] > 0:
        min_x, max_x = float(coords[:, 0].min()), float(coords[:, 0].max())
        min_y, max_y = float(coords[:, 1].min()), float(coords[:, 1].max())
        min_z = float(coords[:, 2].min())
        return ((min_x + max_x) * 0.5, (min_y + max_y) * 0.5, min_z)

    if obj.bound_box is None or obj.matrix_world is None:
        return None
    mw = obj.matrix_world
    if isinstance(mw, np.ndarray):
        mw_arr = np.array(mw, dtype=np.float32)
        bb = np.array(obj.bound_box, dtype=np.float32)
        world_pts = [tuple(float(v) for v in row) for row in (bb @ mw_arr[:3, :3].T + mw_arr[:3, 3])]
    else:
        world_pts = [mw @ Vector(pt) for pt in obj.bound_box]

    min_x = min(float(p[0]) for p in world_pts)
    max_x = max(float(p[0]) for p in world_pts)
    min_y = min(float(p[1]) for p in world_pts)
    max_y = max(float(p[1]) for p in world_pts)
    min_z = min(float(p[2]) for p in world_pts)
    max_z = max(float(p[2]) for p in world_pts)
    if min_x == max_x == min_y == max_y == min_z == max_z == 0.0:
        return None
    return ((min_x + max_x) * 0.5, (min_y + max_y) * 0.5, min_z)


def _assign_wheel_slot(
    name: str,
    pos: tuple[float, float, float],
    results: dict[str, tuple[float, float, float]],
) -> None:
    """Assigns a detected wheel contact position to its canonical semantic WHEEL_* key."""
    tokens = {tok for tok in _TOKEN_SPLIT_RE.split(name.lower()) if tok}
    is_nose = "nose" in tokens
    is_tail = "tail" in tokens
    is_front = bool(tokens & {"front", "f", "fl", "fr", "fwd"})
    is_rear = bool(tokens & {"rear", "back", "rl", "rr", "aft"})
    is_left = bool(tokens & {"left", "l", "fl", "rl", "lh", "port"})
    is_right = bool(tokens & {"right", "r", "fr", "rr", "rh", "stbd"})

    if is_nose:
        results["WHEEL_NOSE"] = pos
        results["WHEEL_FRONT"] = pos
        return
    if is_tail:
        results["WHEEL_TAIL"] = pos
        return
    if is_front and (is_left ^ is_right):
        key = "WHEEL_FRONT_L" if is_left else "WHEEL_FRONT_R"
        side = "WHEEL_LEFT" if is_left else "WHEEL_RIGHT"
        results[key] = pos
        results.setdefault(side, pos)
        return
    if is_rear and (is_left ^ is_right):
        key = "WHEEL_REAR_L" if is_left else "WHEEL_REAR_R"
        side = "WHEEL_LEFT" if is_left else "WHEEL_RIGHT"
        results[key] = pos
        results.setdefault(side, pos)
        return
    if is_left ^ is_right:
        results["WHEEL_LEFT" if is_left else "WHEEL_RIGHT"] = pos
        return

    cx, cy, _ = pos
    if abs(cx) < 0.25:
        if cy >= 0.0:
            results["WHEEL_NOSE"] = pos
            results["WHEEL_FRONT"] = pos
        else:
            results["WHEEL_TAIL"] = pos
    else:
        results["WHEEL_LEFT" if cx < 0.0 else "WHEEL_RIGHT"] = pos


def detect_wheel_submeshes(
    objects: list[bpy.types.Object],
    *,
    depsgraph: bpy.types.Depsgraph | None = None,
) -> dict[str, tuple[float, float, float]]:
    """Detects wheel/tire/gear submeshes by tokenized name heuristics and returns tire bottoms."""
    results: dict[str, tuple[float, float, float]] = {}
    for obj in objects or ():
        if not obj or obj.type != "MESH":
            continue
        if not WHEEL_OBJECT_PATTERN.search(obj.name) or WHEEL_EXCLUDED_PATTERN.search(obj.name):
            continue
        pos = _wheel_contact_from_object(obj, depsgraph)
        if pos is not None:
            _assign_wheel_slot(obj.name, pos, results)
    return results


def detect_ground_vehicle_extrema(vertices: np.ndarray) -> dict[str, tuple[float, float, float]]:
    """Detects bumper, roof, and rocker boundary extrema for ground vehicles."""
    finite_verts = _filter_finite_vertices(vertices, min_verts=4, label="ground vehicle extrema")
    min_x, max_x = float(finite_verts[:, 0].min()), float(finite_verts[:, 0].max())
    min_y, max_y = float(finite_verts[:, 1].min()), float(finite_verts[:, 1].max())
    min_z, max_z = float(finite_verts[:, 2].min()), float(finite_verts[:, 2].max())
    center_x = (min_x + max_x) * 0.5
    center_y = (min_y + max_y) * 0.5
    height = max(0.1, max_z - min_z)

    return {
        "Scrape_Bumper_F_L": (min_x, max_y, min_z + 0.05 * height),
        "Scrape_Bumper_F_R": (max_x, max_y, min_z + 0.05 * height),
        "Scrape_Bumper_R_L": (min_x, min_y, min_z + 0.05 * height),
        "Scrape_Bumper_R_R": (max_x, min_y, min_z + 0.05 * height),
        "Scrape_Roof": (center_x, center_y, max_z),
        "Scrape_Nose": (center_x, max_y, min_z + 0.08 * height),
        "Scrape_Tail": (center_x, min_y, min_z + 0.08 * height),
        "Scrape_Wing_L": (min_x, center_y, min_z + 0.15 * height),
        "Scrape_Wing_R": (max_x, center_y, min_z + 0.15 * height),
        "Scrape_Keel": (center_x, center_y, min_z),
        "Scrape_Fin": (center_x, center_y, max_z),
    }


def find_wheel_contact_z(
    vertices: np.ndarray,
    wheel_xy: tuple[float, float],
    radius_m: float = 0.6,
) -> float | None:
    """Returns lowest world-Z vertex near a wheel contact point within radius_m."""
    if not isinstance(vertices, np.ndarray) or vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError("vertices must be a 2D (N, 3) NumPy array")
    if isinstance(radius_m, bool) or not math.isfinite(radius_m) or radius_m < 0.0:
        raise ValueError(f"radius_m must be finite and >= 0, got {radius_m!r}")
    wx, wy = float(wheel_xy[0]), float(wheel_xy[1])
    if not (math.isfinite(wx) and math.isfinite(wy)):
        raise ValueError(f"wheel_xy coordinates must be finite, got {wheel_xy!r}")

    if vertices.shape[0] == 0:
        return None
    finite_verts = vertices[np.all(np.isfinite(vertices), axis=1)]
    if finite_verts.shape[0] == 0:
        return None

    r_sq = (finite_verts[:, 0] - wx) ** 2 + (finite_verts[:, 1] - wy) ** 2
    local_tire_verts = finite_verts[r_sq <= radius_m**2]
    target_verts = local_tire_verts if local_tire_verts.shape[0] > 0 else finite_verts
    return float(np.min(target_verts[:, 2]))


def compute_static_cg_height_ft(
    contact_z_values: Sequence[float],
    cg_world_z: float,
    gear_state: str,
    compression_m: float,
    meters_to_feet: float,
) -> float:
    """Computes MSFS static_cg_height (feet) from finite wheel contact heights and CG Z."""
    if not contact_z_values:
        raise ValueError("At least one wheel contact Z height is required to compute static CG height.")
    z_vals = [float(z) for z in contact_z_values]
    if not all(math.isfinite(z) for z in z_vals):
        raise ValueError("All contact_z_values must be finite.")
    for name, val in (("cg_world_z", cg_world_z), ("compression_m", compression_m), ("meters_to_feet", meters_to_feet)):
        if isinstance(val, bool) or not math.isfinite(float(val)):
            raise ValueError(f"{name} must be finite, got {val!r}")

    ground_plane_z = float(np.mean(z_vals))
    effective_ground_z = ground_plane_z + compression_m if gear_state == "UNCOMPRESSED_EXTENDED" else ground_plane_z
    return max(0.0, cg_world_z - effective_ground_z) * meters_to_feet
