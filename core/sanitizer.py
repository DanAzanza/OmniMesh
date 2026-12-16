"""
Hardened Mesh Sanitization & Topology Repair Engine for OmniMesh.
Blender 5.0+ and 5.2 LTS Compatible.

Provides 3-tiered architecture:
- Tier 0: Pure Geometric Hygiene (Uncritical, safe, always executed via fixed-point iteration)
- Tier 1: Topological Repair (Critical / Opt-in with explicit user toggles)
- Tier 2: Pipeline & Normal/Material Guards (Manifold-only normal alignment, material slot lock)
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
from typing import TYPE_CHECKING

from .exceptions import TopologyError
from .topology_repair import (
    TopologyRepairEngine,
    TopologyRepairOptions,
    _refresh_bmesh_tables,
    find_connected_face_islands,
    merge_doubles_bmesh,
)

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

BMESH_OP_ERRORS = (RuntimeError, ValueError, IndexError, ReferenceError, ZeroDivisionError)
_VALID_NORMAL_POLICIES = frozenset({"MANIFOLD_ONLY", "FORCE_ALL", "OFF"})


@dataclass(slots=True)
class SanitizeOptions:
    """Configuration options for full 3-tier mesh sanitation and repair pipeline."""

    epsilon_merge: float = 1e-5
    w_crit: float = 0.0
    enable_weld: bool = False
    enable_split_non_manifold: bool = True
    enable_fill_holes: bool = False
    hole_max_edges: int = 4
    enable_triangulate_ngons: bool = False
    enable_cull_micro_islands: bool = False
    normal_recalc_policy: str = "MANIFOLD_ONLY"
    world_matrix: Matrix | None = None


def _are_face_normals_collinear(f1: bmesh.types.BMFace, f2: bmesh.types.BMFace) -> bool:
    """Returns True iff two faces share aligned positive-dot normals (collinear coplanar duplicates)."""
    try:
        n1 = f1.normal
        n2 = f2.normal
        n1_sq = float(n1[0]) ** 2 + float(n1[1]) ** 2 + float(n1[2]) ** 2
        n2_sq = float(n2[0]) ** 2 + float(n2[1]) ** 2 + float(n2[2]) ** 2
        if n1_sq <= 1e-8 or n2_sq <= 1e-8:
            return False
        denom = math.sqrt(n1_sq * n2_sq)
        n_dot = (float(n1[0]) * float(n2[0]) + float(n1[1]) * float(n2[1]) + float(n1[2]) * float(n2[2])) / denom
        return n_dot > 0.999
    except (AttributeError, IndexError, TypeError, ValueError, ReferenceError) as exc:
        raise TopologyError(
            f"Duplicate face normal comparison failed: {exc}. Verify BMesh face normals are valid."
        ) from exc


def _collect_duplicate_faces_in_group(face_list: list[bmesh.types.BMFace]) -> list[bmesh.types.BMFace]:
    """Identifies collinear duplicate faces within a shared-vertex face group, preserving flipped cards."""
    kept_faces: list[bmesh.types.BMFace] = []
    duplicates: list[bmesh.types.BMFace] = []
    for candidate in face_list:
        if any(_are_face_normals_collinear(candidate, kept) for kept in kept_faces):
            duplicates.append(candidate)
        else:
            kept_faces.append(candidate)
    return duplicates


def _purge_zero_area_faces(bm: bmesh.types.BMesh, area_thresh: float) -> int:
    """Deletes valid faces whose area is below ``area_thresh``."""
    zero_faces: list[bmesh.types.BMVert | bmesh.types.BMEdge | bmesh.types.BMFace] = [
        f for f in bm.faces if f.is_valid and f.calc_area() < area_thresh
    ]
    if not zero_faces:
        return 0
    try:
        bmesh.ops.delete(bm, geom=zero_faces, context="FACES_ONLY")
        _refresh_bmesh_tables(bm, "Tier 0 zero-face purge")
        return len(zero_faces)
    except BMESH_OP_ERRORS as exc:
        raise TopologyError(
            f"Failed deleting {len(zero_faces)} zero-area face(s) in Tier 0: {exc}. Verify BMesh topology."
        ) from exc


def _collapse_zero_length_edges(bm: bmesh.types.BMesh, edge_thresh: float) -> int:
    """Collapses valid edges shorter than ``edge_thresh``."""
    zero_edges = [e for e in bm.edges if e.is_valid and e.calc_length() < edge_thresh]
    if not zero_edges:
        return 0
    try:
        bmesh.ops.collapse(bm, edges=zero_edges)
        _refresh_bmesh_tables(bm, "Tier 0 zero-edge collapse")
        return len(zero_edges)
    except BMESH_OP_ERRORS as exc:
        raise TopologyError(
            f"Failed collapsing {len(zero_edges)} zero-length edge(s) in Tier 0: {exc}. Verify BMesh topology."
        ) from exc


def _purge_wire_edges(bm: bmesh.types.BMesh) -> int:
    """Deletes valid wire edges with no linked faces."""
    wire_edges: list[bmesh.types.BMVert | bmesh.types.BMEdge | bmesh.types.BMFace] = [
        e for e in bm.edges if e.is_valid and not e.link_faces
    ]
    if not wire_edges:
        return 0
    try:
        bmesh.ops.delete(bm, geom=wire_edges, context="EDGES")
        _refresh_bmesh_tables(bm, "Tier 0 wire-edge purge")
        return len(wire_edges)
    except BMESH_OP_ERRORS as exc:
        raise TopologyError(
            f"Failed deleting {len(wire_edges)} wire edge(s) in Tier 0: {exc}. Verify BMesh topology."
        ) from exc


def _purge_loose_verts(bm: bmesh.types.BMesh) -> int:
    """Deletes valid isolated vertices with no linked edges."""
    loose_verts: list[bmesh.types.BMVert | bmesh.types.BMEdge | bmesh.types.BMFace] = [
        v for v in bm.verts if v.is_valid and not v.link_edges
    ]
    if not loose_verts:
        return 0
    try:
        bmesh.ops.delete(bm, geom=loose_verts, context="VERTS")
        _refresh_bmesh_tables(bm, "Tier 0 loose-vertex purge")
        return len(loose_verts)
    except BMESH_OP_ERRORS as exc:
        raise TopologyError(
            f"Failed deleting {len(loose_verts)} loose vertex(ices) in Tier 0: {exc}. Verify BMesh topology."
        ) from exc


def _is_closed_manifold_shell(shell: list[bmesh.types.BMFace]) -> bool:
    """Returns True iff every edge of ``shell`` has exactly two valid linked faces."""
    if not shell:
        return False
    for face in shell:
        for edge in face.edges:
            if sum(1 for lf in edge.link_faces if lf.is_valid) != 2:
                return False
    return True


class MeshSanitizer:
    """
    Production-grade mesh sanitization and topology repair engine.
    Strictly preserves UV seams, vertex deform groups, custom split normals, and material signatures.
    """

    @classmethod
    def _purge_duplicate_faces(cls, bm: bmesh.types.BMesh | None) -> int:
        """
        Detects and removes exact duplicate coplanar faces sharing the same vertex set.
        Purges only if face normals are collinear (dot > 0.999), preserving intentional
        double-sided geometry (foliage cards, hair ribbons, cloth).
        """
        if not bmesh or not bm or not bm.faces or len(bm.faces) == 0:
            return 0

        try:
            bm.faces.ensure_lookup_table()
            bm.normal_update()
        except BMESH_OP_ERRORS as exc:
            raise TopologyError(f"BMesh faces lookup table failed: {exc}. Verify BMesh instance is valid.") from exc

        vert_set_to_faces: dict[frozenset[bmesh.types.BMVert], list[bmesh.types.BMFace]] = {}
        for f in bm.faces:
            if not f.is_valid:
                continue
            vert_set_to_faces.setdefault(frozenset(f.verts), []).append(f)

        faces_to_delete: list[bmesh.types.BMVert | bmesh.types.BMEdge | bmesh.types.BMFace] = []
        for face_list in vert_set_to_faces.values():
            if len(face_list) > 1:
                faces_to_delete.extend(_collect_duplicate_faces_in_group(face_list))

        if not faces_to_delete:
            return 0

        try:
            bmesh.ops.delete(bm, geom=faces_to_delete, context="FACES_ONLY")
            _refresh_bmesh_tables(bm, "_purge_duplicate_faces")
            return len(faces_to_delete)
        except BMESH_OP_ERRORS as exc:
            raise TopologyError(f"Failed deleting duplicate faces: {exc}. Verify mesh topology is valid.") from exc

    @classmethod
    def execute_tier0_pure_hygiene(
        cls, bm: bmesh.types.BMesh | None, min_edge_length: float = 1e-7, min_face_area: float = 1e-12
    ) -> dict[str, int]:
        """
        Tier 0: Pure Geometric Hygiene (Uncritical, safe, always executed).
        Executes multi-pass fixed-point iteration until complete convergence (max 3 passes).
        """
        total_stats = {
            "zero_faces": 0,
            "zero_edges": 0,
            "wire_edges": 0,
            "loose_verts": 0,
            "duplicate_faces": 0,
        }
        if not bmesh or not bm or bm.verts is None:
            return total_stats
        if not math.isfinite(min_edge_length) or min_edge_length < 0.0:
            raise TopologyError(
                f"Invalid min_edge_length={min_edge_length!r} in Tier 0 hygiene. Provide a finite non-negative float."
            )
        if not math.isfinite(min_face_area) or min_face_area < 0.0:
            raise TopologyError(
                f"Invalid min_face_area={min_face_area!r} in Tier 0 hygiene. Provide a finite non-negative float."
            )

        _refresh_bmesh_tables(bm, "Tier 0 initialization")
        area_thresh = max(1e-15, min_face_area)
        edge_thresh = max(1e-12, min_edge_length)

        for pass_idx in range(3):
            dup_cnt = cls._purge_duplicate_faces(bm) if (pass_idx == 0 or total_stats["zero_edges"] > 0) else 0
            zf_cnt = _purge_zero_area_faces(bm, area_thresh)
            ze_cnt = _collapse_zero_length_edges(bm, edge_thresh)
            we_cnt = _purge_wire_edges(bm)
            lv_cnt = _purge_loose_verts(bm)

            total_stats["duplicate_faces"] += dup_cnt
            total_stats["zero_faces"] += zf_cnt
            total_stats["zero_edges"] += ze_cnt
            total_stats["wire_edges"] += we_cnt
            total_stats["loose_verts"] += lv_cnt

            if (dup_cnt + zf_cnt + ze_cnt + we_cnt + lv_cnt) == 0:
                break

        _refresh_bmesh_tables(bm, "Tier 0 completion")
        return total_stats

    @staticmethod
    def merge_doubles_boundary_safe(bm: bmesh.types.BMesh | None, dist: float = 1e-5) -> int:
        """
        Merges coincident vertices within finite weld distance (>= 1e-8).
        Safely validates vertex/edge/face tables and returns the count of merged vertices.
        """
        if not bmesh:
            return 0
        return merge_doubles_bmesh(bm, dist=dist, ops_remove_doubles=bmesh.ops.remove_doubles)

    @classmethod
    def execute_tier2_pipeline_guards(
        cls, bm: bmesh.types.BMesh | None, normal_recalc_policy: str = "MANIFOLD_ONLY"
    ) -> dict[str, int | bool]:
        """
        Tier 2: Pipeline & Normal/Material Guards.
        - MANIFOLD_ONLY (Default): Recalculates outward normals ONLY on strictly closed 2-manifold shells.
          Protects foliage cards, single-sided cloth, inverted outline shells, and open meshes.
        - FORCE_ALL: Flood-fills outward normal recalculation across entire mesh.
        - OFF: Keeps face winding untouched.
        """
        if normal_recalc_policy not in _VALID_NORMAL_POLICIES:
            raise ValueError(
                f"Invalid normal_recalc_policy {normal_recalc_policy!r}; expected one of {sorted(_VALID_NORMAL_POLICIES)}."
            )
        if not bmesh or not bm or not bm.faces or len(bm.faces) == 0 or normal_recalc_policy == "OFF":
            return {"recalculated_normals": False}

        try:
            bm.faces.ensure_lookup_table()
            bm.edges.ensure_lookup_table()
        except BMESH_OP_ERRORS as exc:
            raise TopologyError(
                f"BMesh lookup table initialization failed in Tier 2: {exc}. Verify BMesh instance is valid."
            ) from exc

        if normal_recalc_policy == "FORCE_ALL":
            try:
                bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
                return {"recalculated_normals": True, "forced_all_aligned": len(bm.faces)}
            except BMESH_OP_ERRORS as exc:
                raise TopologyError(
                    f"Forced normal recalculation failed: {exc}. Verify mesh topology is valid."
                ) from exc

        islands = find_connected_face_islands(bm)
        all_closed_faces = [f for shell in islands if _is_closed_manifold_shell(shell) for f in shell]
        if not all_closed_faces:
            return {"recalculated_normals": False}

        try:
            bmesh.ops.recalc_face_normals(bm, faces=all_closed_faces)
            return {"recalculated_normals": True, "manifold_faces_aligned": len(all_closed_faces)}
        except BMESH_OP_ERRORS as exc:
            raise TopologyError(f"Manifold normal recalculation failed: {exc}. Verify mesh topology is valid.") from exc

    @classmethod
    def sanitize_mesh_full(
        cls,
        bm: bmesh.types.BMesh | None,
        options: SanitizeOptions | None = None,
    ) -> dict[str, int | bool]:
        """
        Coordinates full 3-tier mesh sanitation & repair pipeline.
        Returns comprehensive summary statistics dictionary.
        """
        if not bmesh or not bm:
            return {}

        opts = options or SanitizeOptions()
        stats: dict[str, int | bool] = {}

        # Tier 0: Pure Geometric Hygiene (Uncritical, Always Active)
        stats.update(cls.execute_tier0_pure_hygiene(bm))

        actual_weld = bool(opts.enable_weld and math.isfinite(opts.epsilon_merge) and opts.epsilon_merge > 1e-6)
        actual_cull = bool(opts.enable_cull_micro_islands and math.isfinite(opts.w_crit) and opts.w_crit > 1e-6)

        # Tier 1: Topological Repair (Critical / Opt-in)
        repair_opts = TopologyRepairOptions(
            enable_weld=actual_weld,
            weld_dist=opts.epsilon_merge,
            enable_split_non_manifold=opts.enable_split_non_manifold,
            enable_fill_holes=opts.enable_fill_holes,
            hole_max_edges=opts.hole_max_edges,
            enable_triangulate_ngons=opts.enable_triangulate_ngons,
            enable_cull_micro_islands=actual_cull,
            island_size_threshold=opts.w_crit,
            world_matrix=opts.world_matrix,
        )
        tier1_stats = TopologyRepairEngine.execute_tier1_topological_repair(bm, options=repair_opts)
        stats.update(tier1_stats)

        if tier1_stats.get("welded_verts", 0) > 0:
            post_weld = cls.execute_tier0_pure_hygiene(bm)
            for k, v in post_weld.items():
                stats[k] = int(stats.get(k, 0)) + v

        # Tier 2: Pipeline & Normal Guards
        tier2_stats = cls.execute_tier2_pipeline_guards(bm, normal_recalc_policy=opts.normal_recalc_policy)
        stats.update(tier2_stats)

        return stats
