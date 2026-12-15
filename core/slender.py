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

import logging
import math
from typing import TYPE_CHECKING, Sequence

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import bmesh
    import bpy
    from mathutils import Matrix
else:
    try:
        import bmesh
        import bpy
        from mathutils import Matrix
    except ImportError:
        bpy = None
        bmesh = None
        Matrix = None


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
        Computes the hydraulic cross-sectional thickness:
        t = 4 * V / A
        For a cylinder of radius r: V = pi*r^2*L, A = 2*pi*r*L => 4*V/A = 2*r = Diameter.
        Invariant on curved, sagging (catenary), or spiral trajectories.
        """
        if surface_area <= 1e-9:
            return 0.0
        return (4.0 * abs(volume)) / surface_area

    @staticmethod
    def compute_slenderness_aspect_ratio(surface_area: float, volume: float, max_dim: float = 0.0) -> float:
        """
        Computes the topological slenderness aspect ratio (Length / Diameter).
        If max_dim is provided: AR = max_dim / t_hydro.
        Dimensionless hydraulic cylinder formula: AR = A^3 / (16 * pi * V^2).
        """
        abs_vol = abs(volume)
        if abs_vol <= 1e-9 or surface_area <= 1e-9:
            return 0.0
        if max_dim > 0.0:
            t_hydro = (4.0 * abs_vol) / surface_area
            return max_dim / max(1e-6, t_hydro)
        return (surface_area**3) / (16.0 * math.pi * (abs_vol**2))

    @staticmethod
    def compute_screen_projected_thickness(
        thickness_m: float, screen_size_pct: float, resolution_y: int, root_radius_m: float
    ) -> float:
        """
        Computes the projected thickness in screen pixels:
        w_proj (px) = t * ((S_i / 100) * R_y / (2 * R_root))
        """
        if root_radius_m <= 1e-7:
            return 999.0
        s_frac = max(0.0001, screen_size_pct / 100.0)
        return thickness_m * (s_frac * resolution_y) / (2.0 * root_radius_m)

    @staticmethod
    def compute_world_tolerance(
        tau_sse: float, screen_size_pct: float, resolution_y: int = 1080, root_radius_m: float = 1.0
    ) -> float:
        """
        Computes maximum allowable world-space thickness below which an element is sub-pixel:
        delta_world = (2 * tau_frac * R_root) / S_frac
        where tau_sse is expressed as a percentage of viewport height (tau_frac = tau_sse / 100.0).
        """
        del resolution_y
        s_frac = max(0.0001, screen_size_pct / 100.0)
        if not math.isfinite(root_radius_m) or root_radius_m <= 1e-6 or not math.isfinite(s_frac) or s_frac <= 0:
            return 0.0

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
        if not face_group:
            return {"thickness": 0.0, "aspect_ratio": 0.0, "volume": 0.0, "area": 0.0, "max_dim": 0.0}

        total_area = 0.0
        min_co = [float("inf"), float("inf"), float("inf")]
        max_co = [float("-inf"), float("-inf"), float("-inf")]

        # First pass: collect unique vertices (in world space if world_matrix given), bounding box, and centroid
        vert_coords: dict[bmesh.types.BMVert, tuple[float, float, float]] = {}
        for f in face_group:
            for v in f.verts:
                if v in vert_coords:
                    continue
                raw_co = world_matrix @ v.co if world_matrix is not None else v.co
                co = (float(raw_co[0]), float(raw_co[1]), float(raw_co[2]))
                vert_coords[v] = co
                for axis in range(3):
                    if co[axis] < min_co[axis]:
                        min_co[axis] = co[axis]
                    if co[axis] > max_co[axis]:
                        max_co[axis] = co[axis]

        if not vert_coords:
            return {"thickness": 0.0, "aspect_ratio": 0.0, "volume": 0.0, "area": 0.0, "max_dim": 0.0}

        n_verts = len(vert_coords)
        c_x = sum(co[0] for co in vert_coords.values()) / n_verts
        c_y = sum(co[1] for co in vert_coords.values()) / n_verts
        c_z = sum(co[2] for co in vert_coords.values()) / n_verts

        signed_volume = 0.0
        for f in face_group:
            verts = f.verts
            if world_matrix is None:
                total_area += f.calc_area()
            if len(verts) >= 3:
                p0 = vert_coords[verts[0]]
                v0 = (p0[0] - c_x, p0[1] - c_y, p0[2] - c_z)
                for i in range(1, len(verts) - 1):
                    p1 = vert_coords[verts[i]]
                    p2 = vert_coords[verts[i + 1]]
                    if world_matrix is not None:
                        e1x, e1y, e1z = p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]
                        e2x, e2y, e2z = p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]
                        ax = e1y * e2z - e1z * e2y
                        ay = e1z * e2x - e1x * e2z
                        az = e1x * e2y - e1y * e2x
                        total_area += 0.5 * math.sqrt(ax * ax + ay * ay + az * az)
                    v1 = (p1[0] - c_x, p1[1] - c_y, p1[2] - c_z)
                    v2 = (p2[0] - c_x, p2[1] - c_y, p2[2] - c_z)
                    # 1/6 * v0 . (v1 x v2)
                    cr_x = v1[1] * v2[2] - v1[2] * v2[1]
                    cr_y = v1[2] * v2[0] - v1[0] * v2[2]
                    cr_z = v1[0] * v2[1] - v1[1] * v2[0]
                    vol = (1.0 / 6.0) * (v0[0] * cr_x + v0[1] * cr_y + v0[2] * cr_z)
                    signed_volume += vol

        dx = max(0.0, max_co[0] - min_co[0])
        dy = max(0.0, max_co[1] - min_co[1])
        dz = max(0.0, max_co[2] - min_co[2])
        dims = sorted([dx, dy, dz])
        max_dim = dims[2]
        mid_dim = dims[1]

        abs_vol = abs(signed_volume)

        # Check topology: verify if the face group is a closed watertight shell
        face_group_set = set(face_group)
        seen_edges: set[bmesh.types.BMEdge] = set()
        boundary_edges = []
        for f in face_group:
            for e in f.edges:
                if e in seen_edges:
                    continue
                seen_edges.add(e)
                if sum(1 for lf in e.link_faces if lf in face_group_set) == 1:
                    boundary_edges.append(e)

        is_closed = len(boundary_edges) == 0

        # 1. Watertight closed volume: use max(hydraulic thickness, perimeter-equivalent plate width)
        # For 1D wires/cables t_area == d == t_hydro; for 2D solidified glass/plates t_area prevents false wire culling
        if is_closed and abs_vol > 1e-8 and total_area > 1e-8:
            t_hydro = cls.compute_hydraulic_thickness(abs_vol, total_area)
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

        # 2. Open cylindrical tube / cable (boundary edges form end rings): derive diameter from ring perimeter
        if boundary_edges and total_area > 1e-8:
            if world_matrix is not None:
                total_b_len = sum(math.dist(vert_coords[e.verts[0]], vert_coords[e.verts[1]]) for e in boundary_edges)
            else:
                total_b_len = sum(e.calc_length() for e in boundary_edges)
            # Typically 2 end rings for an open tube; floor by surface-area width so tiny pinholes never mimic tubes
            num_rings = 2 if len(boundary_edges) >= 6 else 1
            avg_ring_circ = total_b_len / num_rings
            d_ring = avg_ring_circ / math.pi
            t_area = total_area / (math.pi * max_dim) if max_dim > 1e-6 else d_ring
            t_tube = max(d_ring, t_area)
            if 1e-5 < t_tube < max_dim:
                ar_tube = max_dim / max(1e-6, t_tube)
                if ar_tube >= cls.MIN_ASPECT_RATIO:
                    return {
                        "thickness": t_tube,
                        "aspect_ratio": ar_tube,
                        "volume": abs_vol,
                        "area": total_area,
                        "max_dim": max_dim,
                    }

        # 3. Open ribbon / flat sheet fallback: use visible width (mid_dim), never zero-thickness min_dim
        t_obb = mid_dim
        ar_obb = max_dim / t_obb if t_obb > 1e-9 else 0.0
        return {
            "thickness": t_obb,
            "aspect_ratio": ar_obb,
            "volume": abs_vol,
            "area": total_area,
            "max_dim": max_dim,
        }

    @classmethod
    def cull_slender_features(
        cls,
        bm: bmesh.types.BMesh | None,
        screen_size_pct: float,
        resolution_y: int = 1080,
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
        if not bm or bm.faces is None or len(bm.faces) == 0:
            return {"culled_islands": 0, "culled_faces": 0}

        delta_world = cls.compute_world_tolerance(
            tau_sse=tau_sse,
            screen_size_pct=screen_size_pct,
            resolution_y=resolution_y,
            root_radius_m=root_radius_m,
        )
        max_cull_delta = max(1e-4, float(root_radius_m) * cls.MAX_RELATIVE_CULL_FRACTION)
        delta_world = min(delta_world, max_cull_delta)

        # 1. Extract connected face islands
        visited_faces: set[bmesh.types.BMFace] = set()
        islands: list[list[bmesh.types.BMFace]] = []

        for f in bm.faces:
            if f in visited_faces:
                continue

            island: list[bmesh.types.BMFace] = []
            queue = [f]
            visited_faces.add(f)

            while queue:
                curr = queue.pop()
                island.append(curr)

                for edge in curr.edges:
                    for neighbor in edge.link_faces:
                        if neighbor not in visited_faces:
                            visited_faces.add(neighbor)
                            queue.append(neighbor)

            islands.append(island)

        if len(islands) <= 1:
            return {"culled_islands": 0, "culled_faces": 0}

        # 2. Evaluate and cull sub-pixel small parts and slender islands
        culled_faces: list[bmesh.types.BMVert | bmesh.types.BMEdge | bmesh.types.BMFace] = []
        culled_islands_count = 0

        for island in islands:
            analysis = cls.analyze_island_geometry(island, world_matrix=world_matrix)
            thickness = analysis["thickness"]
            aspect_ratio = analysis["aspect_ratio"]
            max_dim = analysis["max_dim"]

            # Culling conditions:
            # 1. Small compact sub-pixel part (bolts, screws, micro-debris): max_dim <= delta_world
            is_small_part = max_dim <= delta_world and max_dim > 0

            # 2. Slender thin feature (cables, wires, railings): thickness <= delta_world AND aspect_ratio >= MIN_ASPECT_RATIO
            is_slender_wire = thickness <= delta_world and aspect_ratio >= cls.MIN_ASPECT_RATIO and thickness > 0

            if is_small_part or is_slender_wire:
                culled_faces.extend(island)
                culled_islands_count += 1

        # 3. Clean face deletion with total extinction protection
        if culled_faces and bmesh:
            if len(culled_faces) == len(bm.faces) and islands:
                # Protect against wiping out the entire mesh (which causes 0 polygons and fails export checks)
                largest_island = max(
                    islands,
                    key=lambda isl: sum(f.calc_area() for f in isl),
                )
                largest_set = set(largest_island)
                safe_to_cull = [f for f in culled_faces if f not in largest_set]
                culled_islands_count = max(0, culled_islands_count - 1)
                culled_faces = safe_to_cull

            if culled_faces:
                bmesh.ops.delete(bm, geom=culled_faces, context="FACES")
                from .sanitizer import MeshSanitizer

                MeshSanitizer.clean_loose_and_degenerates(bm)

        return {"culled_islands": culled_islands_count, "culled_faces": len(culled_faces)}
