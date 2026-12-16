"""
OmniMesh Unified Sub-Pixel & Slender Feature Culler.
Architected for Blender 5.0+ & Blender 5.2 LTS.
Features:
- Pure Screen-Space Error (SSE) Bound Coupling: 100% physically and geometrically grounded.
- Unified Sub-Pixel Geometry Culling:
  * Case A (Compact Micro-Parts): Culls islands with bounding extent d_max <= delta_world.
  * Case B (Slender Thin Features): Culls cables, railings, wires with hydraulic thickness t <= delta_world and AR >= 4.0.
- Hydraulic Caliper: Volume-to-surface invariant thickness (t = 4V / A) for curved cables, railings, and spiral wires without PCA axis distortions.
- Robust Silhouette Protection: Protects major load-bearing structural bodies while ensuring sub-pixel wires and micro-islands are cleanly eliminated.
"""

from __future__ import annotations

from collections.abc import Sequence
import logging
import math
from typing import TYPE_CHECKING

from .exceptions import TopologyError
from .sanitizer import MeshSanitizer
from .topology_repair import BMESH_OP_ERRORS, _refresh_bmesh_tables, find_connected_face_islands

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import bmesh
    from mathutils import Matrix
else:
    try:
        import bmesh
    except ImportError:
        bmesh = None
    Matrix = None


def _collect_island_bounds(
    face_group: Sequence[bmesh.types.BMFace],
    world_matrix: Matrix | None,
) -> tuple[
    dict[bmesh.types.BMVert, tuple[float, float, float]], tuple[float, float, float], tuple[float, float, float]
]:
    """Collects unique island vertex coordinates and AABB min/max bounds (world-space if ``world_matrix`` set)."""
    min_x = min_y = min_z = float("inf")
    max_x = max_y = max_z = float("-inf")
    vert_coords: dict[bmesh.types.BMVert, tuple[float, float, float]] = {}

    for f in face_group:
        if not f.is_valid:
            continue
        for v in f.verts:
            if v in vert_coords:
                continue
            raw_co = world_matrix @ v.co if world_matrix is not None else v.co
            cx, cy, cz = float(raw_co[0]), float(raw_co[1]), float(raw_co[2])
            vert_coords[v] = (cx, cy, cz)
            min_x, min_y, min_z = min(min_x, cx), min(min_y, cy), min(min_z, cz)
            max_x, max_y, max_z = max(max_x, cx), max(max_y, cy), max(max_z, cz)

    return vert_coords, (min_x, min_y, min_z), (max_x, max_y, max_z)


def _integrate_area_and_volume(
    face_group: Sequence[bmesh.types.BMFace],
    vert_coords: dict[bmesh.types.BMVert, tuple[float, float, float]],
    centroid: tuple[float, float, float],
    *,
    compute_world_area: bool,
) -> tuple[float, float]:
    """Integrates surface area and unsigned closed-mesh volume across valid faces of an island."""
    total_area = 0.0
    signed_volume = 0.0
    cx, cy, cz = centroid

    for f in face_group:
        if not f.is_valid:
            continue
        if not compute_world_area:
            total_area += f.calc_area()
        verts = f.verts
        if len(verts) < 3:
            continue
        p0 = vert_coords[verts[0]]
        v0 = (p0[0] - cx, p0[1] - cy, p0[2] - cz)
        for i in range(1, len(verts) - 1):
            p1 = vert_coords[verts[i]]
            p2 = vert_coords[verts[i + 1]]
            if compute_world_area:
                e1x, e1y, e1z = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
                e2x, e2y, e2z = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
                ax = e1y * e2z - e1z * e2y
                ay = e1z * e2x - e1x * e2z
                az = e1x * e2y - e1y * e2x
                total_area += 0.5 * math.sqrt(ax * ax + ay * ay + az * az)
            v1 = (p1[0] - cx, p1[1] - cy, p1[2] - cz)
            v2 = (p2[0] - cx, p2[1] - cy, p2[2] - cz)
            cr_x = v1[1] * v2[2] - v1[2] * v2[1]
            cr_y = v1[2] * v2[0] - v1[0] * v2[2]
            cr_z = v1[0] * v2[1] - v1[1] * v2[0]
            signed_volume += (1.0 / 6.0) * (v0[0] * cr_x + v0[1] * cr_y + v0[2] * cr_z)

    return total_area, abs(signed_volume)


def _extract_island_boundary_edges(face_group: Sequence[bmesh.types.BMFace]) -> list[bmesh.types.BMEdge]:
    """Returns boundary edges belonging strictly to one valid face within ``face_group``."""
    face_group_set = {f for f in face_group if f.is_valid}
    seen_edges: set[bmesh.types.BMEdge] = set()
    boundary_edges: list[bmesh.types.BMEdge] = []
    for f in face_group_set:
        for e in f.edges:
            if e in seen_edges:
                continue
            seen_edges.add(e)
            if sum(1 for lf in e.link_faces if lf in face_group_set) == 1:
                boundary_edges.append(e)
    return boundary_edges


def _enqueue_boundary_edge_neighbors(
    edge: bmesh.types.BMEdge,
    adj: dict[bmesh.types.BMVert, list[bmesh.types.BMEdge]],
    visited_edges: set[bmesh.types.BMEdge],
    stack: list[bmesh.types.BMEdge],
) -> None:
    """Pushes unvisited boundary edges sharing an endpoint with ``edge``."""
    for v in edge.verts:
        for nbr_e in adj.get(v, ()):
            if nbr_e not in visited_edges:
                visited_edges.add(nbr_e)
                stack.append(nbr_e)


def _count_boundary_loops(boundary_edges: Sequence[bmesh.types.BMEdge]) -> int:
    """Counts connected topological boundary loops formed by ``boundary_edges``."""
    if not boundary_edges:
        return 0
    adj: dict[bmesh.types.BMVert, list[bmesh.types.BMEdge]] = {}
    for e in boundary_edges:
        for v in e.verts:
            adj.setdefault(v, []).append(e)

    visited_edges: set[bmesh.types.BMEdge] = set()
    loops = 0
    for start_e in boundary_edges:
        if start_e in visited_edges:
            continue
        loops += 1
        stack = [start_e]
        visited_edges.add(start_e)
        while stack:
            _enqueue_boundary_edge_neighbors(stack.pop(), adj, visited_edges, stack)
    return loops


def _classify_open_tube_island(
    total_area: float,
    abs_vol: float,
    max_dim: float,
    boundary_edges: Sequence[bmesh.types.BMEdge],
    vert_coords: dict[bmesh.types.BMVert, tuple[float, float, float]],
    *,
    has_world_matrix: bool,
) -> dict[str, float] | None:
    """Evaluates open-ended cylindrical tube thickness from exact topological boundary loop count."""
    if not boundary_edges or total_area <= 1e-8:
        return None
    total_b_len = (
        sum(math.dist(vert_coords[e.verts[0]], vert_coords[e.verts[1]]) for e in boundary_edges)
        if has_world_matrix
        else sum(e.calc_length() for e in boundary_edges)
    )
    num_rings = max(1, _count_boundary_loops(boundary_edges))
    # Single perimeter loop spanning >= 1.8 * max_dim is a ribbon/panel perimeter, not a tube end-ring
    if num_rings == 1 and max_dim > 1e-6 and total_b_len >= 1.8 * max_dim:
        return None
    d_ring = (total_b_len / num_rings) / math.pi
    t_area = total_area / (math.pi * max_dim) if max_dim > 1e-6 else d_ring
    t_tube = max(d_ring, t_area)
    if not (1e-5 < t_tube < max_dim):
        return None
    ar_tube = max_dim / max(1e-6, t_tube)
    if ar_tube < SlenderFeatureCuller.MIN_ASPECT_RATIO:
        return None
    return {
        "thickness": t_tube,
        "aspect_ratio": ar_tube,
        "volume": abs_vol,
        "area": total_area,
        "max_dim": max_dim,
    }


def _classify_island_slenderness(
    total_area: float,
    abs_vol: float,
    max_dim: float,
    mid_dim: float,
    boundary_edges: Sequence[bmesh.types.BMEdge],
    vert_coords: dict[bmesh.types.BMVert, tuple[float, float, float]],
    *,
    has_world_matrix: bool,
) -> dict[str, float]:
    """Classifies island thickness and slenderness across watertight, open-tube, and ribbon regimes."""
    # 1. Watertight closed volume: max(hydraulic thickness, perimeter-equivalent plate width)
    if not boundary_edges and abs_vol > 1e-8 and total_area > 1e-8:
        t_hydro = SlenderFeatureCuller.compute_hydraulic_thickness(abs_vol, total_area)
        t_area = total_area / (math.pi * max_dim) if max_dim > 1e-6 else t_hydro
        t_eff = max(t_hydro, t_area)
        ar_eff = max_dim / t_eff if t_eff > 1e-9 else 0.0
        if t_eff > 0.0 and ar_eff > 0.0:
            return {
                "thickness": t_eff,
                "aspect_ratio": ar_eff,
                "volume": abs_vol,
                "area": total_area,
                "max_dim": max_dim,
            }

    # 2. Open cylindrical tube / cable
    tube_metrics = _classify_open_tube_island(
        total_area,
        abs_vol,
        max_dim,
        boundary_edges,
        vert_coords,
        has_world_matrix=has_world_matrix,
    )
    if tube_metrics is not None:
        return tube_metrics

    # 3. Open ribbon / flat sheet fallback: combine AABB mid-extent and area/length width to catch 45-deg ribbons
    t_area_ribbon = total_area / max_dim if (total_area > 1e-8 and max_dim > 1e-6) else mid_dim
    t_obb = min(mid_dim, t_area_ribbon)
    ar_obb = max_dim / t_obb if t_obb > 1e-9 else 0.0
    return {"thickness": t_obb, "aspect_ratio": ar_obb, "volume": abs_vol, "area": total_area, "max_dim": max_dim}


class SlenderFeatureCuller:
    """
    Detects and culls sub-pixel small parts and slender geometry
    strictly using the LOD tier's Screen-Space Error (SSE) tolerance bound.
    """

    MIN_ASPECT_RATIO = 4.0  # Length-to-thickness ratio for slender rods/wires
    MAX_RELATIVE_CULL_FRACTION = 0.03  # Never cull parts thicker than 3% of asset radius on far LODs

    @staticmethod
    def compute_hydraulic_thickness(volume: float, surface_area: float) -> float:
        """
        Computes the hydraulic cross-sectional thickness ``t = 4 * |V| / A``.
        Invariant on curved, sagging (catenary), or spiral trajectories.
        """
        if not math.isfinite(volume) or not math.isfinite(surface_area) or surface_area <= 1e-9:
            return 0.0
        return (4.0 * abs(volume)) / surface_area

    @staticmethod
    def compute_slenderness_aspect_ratio(surface_area: float, volume: float, max_dim: float = 0.0) -> float:
        """
        Computes the topological slenderness aspect ratio (Length / Diameter).
        If max_dim is provided: AR = max_dim / t_hydro.
        Dimensionless hydraulic cylinder formula: AR = A^3 / (16 * pi * V^2).
        """
        if not (math.isfinite(surface_area) and math.isfinite(volume) and math.isfinite(max_dim)):
            return 0.0
        abs_vol = abs(volume)
        if abs_vol <= 1e-9 or surface_area <= 1e-9:
            return 0.0
        if max_dim > 0.0:
            t_hydro = (4.0 * abs_vol) / surface_area
            return max_dim / max(1e-6, t_hydro)
        return (surface_area / abs_vol) * (surface_area / abs_vol) * (surface_area / (16.0 * math.pi))

    @staticmethod
    def compute_screen_projected_thickness(
        thickness_m: float, screen_size_pct: float, resolution_y: int, root_radius_m: float
    ) -> float:
        """
        Computes the projected thickness in screen pixels:
        w_proj (px) = t * ((S_i / 100) * R_y / (2 * R_root))
        """
        if not all(math.isfinite(val) for val in (thickness_m, screen_size_pct, float(resolution_y), root_radius_m)):
            return 0.0
        if thickness_m <= 0.0 or resolution_y <= 0:
            return 0.0
        if root_radius_m <= 1e-7:
            return 999.0
        s_frac = max(0.0001, screen_size_pct / 100.0)
        return thickness_m * (s_frac * resolution_y) / (2.0 * root_radius_m)

    @staticmethod
    def compute_world_tolerance(tau_sse: float, screen_size_pct: float, root_radius_m: float = 1.0) -> float:
        """
        Computes maximum allowable world-space thickness below which an element is sub-pixel:
        delta_world = (2 * tau_frac * R_root) / S_frac
        where tau_sse is expressed as a percentage of viewport height (tau_frac = tau_sse / 100.0).
        """
        if not (math.isfinite(tau_sse) and math.isfinite(screen_size_pct) and math.isfinite(root_radius_m)):
            return 0.0
        if root_radius_m <= 1e-6:
            return 0.0

        s_frac = max(0.0001, screen_size_pct / 100.0)
        tau_frac = max(0.0001, tau_sse / 100.0)
        return (tau_frac * 2.0 * root_radius_m) / s_frac

    @classmethod
    def analyze_island_geometry(
        cls,
        face_group: Sequence[bmesh.types.BMFace],
        world_matrix: Matrix | None = None,
    ) -> dict[str, float]:
        """
        Analyzes a connected face island's volume, area, bounding extents, and slenderness.
        Handles both watertight closed shells and open/uncapped cables, tubes, and ribbons.
        When world_matrix is provided, evaluates extents, area, and volume in world space.
        """
        empty = {"thickness": 0.0, "aspect_ratio": 0.0, "volume": 0.0, "area": 0.0, "max_dim": 0.0}
        if not face_group:
            return empty

        vert_coords, min_co, max_co = _collect_island_bounds(face_group, world_matrix)
        if not vert_coords:
            return empty

        n_verts = len(vert_coords)
        centroid = (
            sum(co[0] for co in vert_coords.values()) / n_verts,
            sum(co[1] for co in vert_coords.values()) / n_verts,
            sum(co[2] for co in vert_coords.values()) / n_verts,
        )
        total_area, abs_vol = _integrate_area_and_volume(
            face_group,
            vert_coords,
            centroid,
            compute_world_area=(world_matrix is not None),
        )
        dims = sorted([max(0.0, max_co[i] - min_co[i]) for i in range(3)])
        boundary_edges = _extract_island_boundary_edges(face_group)
        return _classify_island_slenderness(
            total_area,
            abs_vol,
            dims[2],
            dims[1],
            boundary_edges,
            vert_coords,
            has_world_matrix=(world_matrix is not None),
        )

    @classmethod
    def _select_slender_islands(
        cls,
        islands: list[list[bmesh.types.BMFace]],
        delta_world: float,
        world_matrix: Matrix | None,
    ) -> tuple[list[tuple[list[bmesh.types.BMFace], float]], list[tuple[list[bmesh.types.BMFace], float]]]:
        """Partitions ``islands`` into ``(all_with_area, cull_candidates_with_area)`` in world space."""
        analyzed: list[tuple[list[bmesh.types.BMFace], float]] = []
        candidates: list[tuple[list[bmesh.types.BMFace], float]] = []
        for island in islands:
            analysis = cls.analyze_island_geometry(island, world_matrix=world_matrix)
            area = analysis["area"]
            analyzed.append((island, area))
            is_small_part = 0.0 < analysis["max_dim"] <= delta_world
            is_slender_wire = (
                0.0 < analysis["thickness"] <= delta_world and analysis["aspect_ratio"] >= cls.MIN_ASPECT_RATIO
            )
            if is_small_part or is_slender_wire:
                candidates.append((island, area))
        return analyzed, candidates

    @classmethod
    def cull_slender_features(
        cls,
        bm: bmesh.types.BMesh | None,
        screen_size_pct: float,
        root_radius_m: float = 1.0,
        tau_sse: float = 0.08,
        world_matrix: Matrix | None = None,
    ) -> dict[str, int]:
        """
        Identifies and removes all sub-pixel small parts and slender face islands from BMesh.
        - Case A (Compact Micro-Parts): max_dim <= delta_world
        - Case B (Slender Thin Features): thickness <= delta_world AND aspect_ratio >= MIN_ASPECT_RATIO
        Returns: {"culled_islands": int, "culled_faces": int}
        """
        empty = {"culled_islands": 0, "culled_faces": 0}
        if not bmesh or not bm or bm.faces is None or len(bm.faces) == 0:
            return empty

        raw_delta = cls.compute_world_tolerance(
            tau_sse=tau_sse,
            screen_size_pct=screen_size_pct,
            root_radius_m=root_radius_m,
        )
        if raw_delta <= 0.0:
            return empty
        max_cull_delta = max(1e-4, float(root_radius_m) * cls.MAX_RELATIVE_CULL_FRACTION)
        delta_world = min(raw_delta, max_cull_delta)

        islands = find_connected_face_islands(bm)
        if len(islands) <= 1:
            return empty

        analyzed_islands, cull_candidates = cls._select_slender_islands(islands, delta_world, world_matrix)
        if not cull_candidates:
            return empty

        # Protect largest island (in world-space surface area) if all islands would be culled
        if len(cull_candidates) >= len(analyzed_islands):
            largest_island, _ = max(analyzed_islands, key=lambda item: item[1])
            cull_candidates = [(isl, area) for isl, area in cull_candidates if isl is not largest_island]

        culled_faces: list[bmesh.types.BMVert | bmesh.types.BMEdge | bmesh.types.BMFace] = [
            f for isl, _ in cull_candidates for f in isl
        ]
        if not culled_faces:
            return empty

        try:
            bmesh.ops.delete(bm, geom=culled_faces, context="FACES")
            MeshSanitizer.execute_tier0_pure_hygiene(bm)
            _refresh_bmesh_tables(bm, "cull_slender_features")
        except BMESH_OP_ERRORS as exc:
            raise TopologyError(
                f"Failed deleting slender geometry islands: {exc}. Verify BMesh faces are valid."
            ) from exc

        return {"culled_islands": len(cull_candidates), "culled_faces": len(culled_faces)}
