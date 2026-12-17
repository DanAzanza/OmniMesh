"""
Pure geometric decomposition solver for multi-convex collision generation in OmniMesh.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, cast

import numpy as np

from .compat import Vector, run_cleanup_step, safe_free_bmesh
from .exceptions import TopologyError

if TYPE_CHECKING:
    import bmesh
    import bpy
    from mathutils.bvhtree import BVHTree
else:
    try:
        import bmesh
        from mathutils.bvhtree import BVHTree
    except ImportError:
        bmesh = None
        BVHTree = None


logger = logging.getLogger(__name__)

BMESH_OP_ERRORS = (RuntimeError, ValueError, IndexError, ReferenceError)


def _add_axis_offset_verts(
    bm: bmesh.types.BMesh,
    coords: np.ndarray,
    axis_vec: Vector,
    half_thickness: float,
) -> None:
    """Appends symmetric positive and negative offset vertices along a principal normal axis."""
    ox = axis_vec.x * half_thickness
    oy = axis_vec.y * half_thickness
    oz = axis_vec.z * half_thickness
    for co in coords:
        cx, cy, cz = float(co[0]), float(co[1]), float(co[2])
        bm.verts.new((cx + ox, cy + oy, cz + oz))
        bm.verts.new((cx - ox, cy - oy, cz - oz))


def _extrude_degenerate_dimensions(
    bm: bmesh.types.BMesh,
    coords: np.ndarray,
    s: np.ndarray,
    vh: np.ndarray,
    effective_thickness: float,
) -> None:
    """Thickens 2D planar sheets or 1D collinear needles symmetrically before 3D hull computation."""
    s_max = float(s[0])
    rel_s1 = float(s[1]) / s_max
    rel_s2 = float(s[2]) / s_max
    half_thick = 0.5 * effective_thickness

    if rel_s2 < 1e-3:
        normal = Vector((float(vh[2][0]), float(vh[2][1]), float(vh[2][2]))).normalized()
        if normal.length < 1e-8:
            normal = Vector((0.0, 0.0, 1.0))
        _add_axis_offset_verts(bm, coords, normal, half_thick)

        if rel_s1 < 1e-3:
            normal_sec = Vector((float(vh[1][0]), float(vh[1][1]), float(vh[1][2]))).normalized()
            if normal_sec.length < 1e-8:
                normal_sec = Vector((0.0, 1.0, 0.0))
            _add_axis_offset_verts(bm, coords, normal_sec, half_thick)


def _avg_scale_from_vec(s: object) -> float:
    """Computes clamped mean absolute axis scale from a 3-element scale vector."""
    seq = cast("tuple[float, float, float]", s)
    return max(1e-4, (abs(float(seq[0])) + abs(float(seq[1])) + abs(float(seq[2]))) / 3.0)


def _compute_world_scale_factor(source_obj: bpy.types.Object | None) -> float:
    """Computes average world-space object scale factor with safe fallback."""
    if source_obj is None:
        return 1.0
    try:
        if source_obj.matrix_world is not None:
            return _avg_scale_from_vec(source_obj.matrix_world.to_scale())
    except (AttributeError, TypeError, ValueError):
        return _avg_scale_from_vec(source_obj.scale)
    return _avg_scale_from_vec(source_obj.scale)


def _load_source_bmesh(
    source_obj: bpy.types.Object | None,
    bm_source: bmesh.types.BMesh | None,
    context: bpy.types.Context | None,
) -> bmesh.types.BMesh | None:
    """Builds the initial decomposition BMesh from bm_source or evaluated source_obj."""
    if bmesh is None:
        return None
    if bm_source is not None:
        return bm_source.copy()
    if source_obj is None or source_obj.data is None:
        return None

    eval_mesh = None
    eval_obj = None
    bm_master = bmesh.new()
    try:
        try:
            from .modifiers import ModifierManager

            eval_mesh, eval_obj = ModifierManager.get_evaluated_mesh(
                source_obj, preserve_armature=True, context=context
            )
        except (RuntimeError, ValueError, AttributeError) as exc:
            eval_mesh = None
            logger.debug("Failed evaluating modifier mesh for collision: %s", exc)
        src_mesh = eval_mesh if eval_mesh is not None else cast("bpy.types.Mesh", source_obj.data)
        bm_master.from_mesh(src_mesh)
        return bm_master
    except BMESH_OP_ERRORS as exc:
        safe_free_bmesh(bm_master)
        raise TopologyError(
            f"Failed loading mesh '{source_obj.name}' into collision decomposition BMesh: {exc}."
        ) from exc
    finally:
        if eval_obj is not None:
            eval_obj.to_mesh_clear()


class CollisionDecomposer:
    """Core mathematical and geometric decomposition solver for multi-convex collision generation."""

    @staticmethod
    def compute_pca_splitting_plane(coords: np.ndarray) -> tuple[Vector, Vector]:
        """Calculates geometric centroid and primary principal axis (normal) via SVD."""
        arr = np.asarray(coords, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) == 0:
            return Vector((0.0, 0.0, 0.0)), Vector((0.0, 0.0, 1.0))

        finite_mask = np.all(np.isfinite(arr), axis=1)
        arr = arr[finite_mask]
        if len(arr) == 0:
            return Vector((0.0, 0.0, 0.0)), Vector((0.0, 0.0, 1.0))

        if len(arr) > 8192:
            step = max(1, len(arr) // 8192)
            arr = arr[::step]

        centroid_np = np.mean(arr, axis=0)
        centered = arr - centroid_np
        centroid_vec = Vector((float(centroid_np[0]), float(centroid_np[1]), float(centroid_np[2])))

        if len(arr) < 3:
            return centroid_vec, Vector((0.0, 0.0, 1.0))

        try:
            _, _, vh = np.linalg.svd(centered, full_matrices=False)
            normal_vec = Vector((float(vh[0][0]), float(vh[0][1]), float(vh[0][2]))).normalized()
            if normal_vec.length < 1e-8:
                normal_vec = Vector((0.0, 0.0, 1.0))
            return centroid_vec, normal_vec
        except (np.linalg.LinAlgError, ValueError) as exc:
            logger.warning("SVD decomposition failed (%s); falling back to default Z-axis splitting plane.", exc)
            return centroid_vec, Vector((0.0, 0.0, 1.0))

    @staticmethod
    def measure_hull_concavity(bm_source: bmesh.types.BMesh | None, bm_hull: bmesh.types.BMesh | None) -> float:
        """Measures maximum surface deviation between source mesh geometry and its candidate convex hull."""
        if not bm_source or not bm_hull or not BVHTree:
            return 0.0
        n_faces = len(bm_source.faces)
        if n_faces == 0 or len(bm_hull.faces) == 0:
            return 0.0

        try:
            hull_bvh = BVHTree.FromBMesh(bm_hull, epsilon=1e-5)
            if not hull_bvh:
                return 0.0

            if n_faces <= 500:
                test_faces = list(bm_source.faces)
            else:
                bm_source.faces.ensure_lookup_table()
                step = max(1, n_faces // 450)
                indices = set(range(0, n_faces, step)) | {0, n_faces - 1}
                test_faces = [bm_source.faces[i] for i in indices if i < n_faces and bm_source.faces[i].is_valid]

            max_dist = 0.0
            for f in test_faces:
                _, _, _, dist = hull_bvh.find_nearest(f.calc_center_median())
                if dist is not None and dist > max_dist:
                    max_dist = float(dist)
            return max_dist
        except (RuntimeError, ValueError, AttributeError, ReferenceError) as exc:
            raise TopologyError(
                f"BVH concavity measurement failed: {exc}. Verify source and hull BMesh state."
            ) from exc

    @staticmethod
    def _farthest_point_sample(pts: np.ndarray, k: int) -> np.ndarray:
        """Selects ``k`` spatially extreme vertices via vectorized greedy Farthest-Point Sampling."""
        n_pts = len(pts)
        if k <= 0:
            return pts[:0]
        if n_pts <= k:
            return pts

        centroid = np.mean(pts, axis=0)
        first = int(np.argmax(np.sum((pts - centroid) ** 2, axis=1)))
        selected: list[int] = [first]
        min_dist2 = np.sum((pts - pts[first]) ** 2, axis=1)

        for _ in range(k - 1):
            nxt = int(np.argmax(min_dist2))
            if float(min_dist2[nxt]) <= 1e-18 or nxt in selected:
                break
            selected.append(nxt)
            dist2 = np.sum((pts - pts[nxt]) ** 2, axis=1)
            np.minimum(min_dist2, dist2, out=min_dist2)

        return pts[selected]

    @staticmethod
    def _compute_clean_convex_hull(bm: bmesh.types.BMesh) -> None:
        """Replaces existing faces/edges with a closed manifold 3D convex hull over ``bm.verts``."""
        if not bmesh:
            return

        existing_ef: list[bmesh.types.BMVert | bmesh.types.BMEdge | bmesh.types.BMFace] = []
        existing_ef.extend(bm.edges)
        existing_ef.extend(bm.faces)
        if existing_ef:
            bmesh.ops.delete(bm, geom=existing_ef, context="EDGES_FACES")

        hull_input: list[bmesh.types.BMVert | bmesh.types.BMEdge | bmesh.types.BMFace] = list(bm.verts)
        res_hull = bmesh.ops.convex_hull(bm, input=hull_input, use_existing_faces=False)
        raw_unused = res_hull.get("geom_unused", []) + res_hull.get("geom_interior", [])
        verts_to_del: list[bmesh.types.BMVert | bmesh.types.BMEdge | bmesh.types.BMFace] = list(
            dict.fromkeys(v for v in raw_unused if isinstance(v, bmesh.types.BMVert) and v.is_valid)
        )
        if verts_to_del:
            bmesh.ops.delete(bm, geom=verts_to_del, context="VERTS")

        bm.verts.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        bm.edges.ensure_lookup_table()

    @classmethod
    def harden_convex_hull(
        cls,
        bm: bmesh.types.BMesh | None,
        max_verts: int = 32,
        min_thickness: float = 0.02,
        scale_factor: float = 1.0,
    ) -> bool:
        """Hardens BMesh into a closed manifold 3D convex hull within vertex budget."""
        if not bmesh or not bm or len(bm.verts) < 3:
            return False

        bm.verts.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        bm.edges.ensure_lookup_table()

        coords = np.array([v.co for v in bm.verts], dtype=np.float64)
        try:
            svd_coords = coords[:: max(1, len(coords) // 8192)] if len(coords) > 8192 else coords
            centered = svd_coords - np.mean(svd_coords, axis=0)
            _, s, vh = np.linalg.svd(centered, full_matrices=False)
            if float(s[0]) < 1e-8:
                return False
            effective_thickness = max(1e-4, float(min_thickness) / max(1e-4, scale_factor))
            _extrude_degenerate_dimensions(bm, coords, s, vh, effective_thickness)
        except (np.linalg.LinAlgError, RuntimeError, ValueError) as exc:
            raise TopologyError(f"Planar hull extrusion failed: {exc}. Verify mesh geometry is valid.") from exc

        try:
            cls._compute_clean_convex_hull(bm)
        except BMESH_OP_ERRORS as exc:
            raise TopologyError(
                f"BMesh convex hull operation failed: {exc}. Verify mesh has >= 3 non-degenerate vertices."
            ) from exc

        cls._clamp_hull_vertex_budget(bm, max_verts=max_verts)
        return len(bm.verts) >= 4 and len(bm.faces) >= 4

    @classmethod
    def _clamp_hull_vertex_budget(cls, bm: bmesh.types.BMesh | None, max_verts: int = 32) -> None:
        """Clamps convex hull vertices to ``max_verts`` via FPS sampling and clean re-hull."""
        if max_verts < 4:
            raise ValueError(f"max_verts must be >= 4 for a closed 3D convex hull, got {max_verts}.")
        if not bmesh or not bm or len(bm.verts) <= max_verts:
            return

        try:
            pts = np.array([v.co for v in bm.verts], dtype=np.float64)
            sampled = cls._farthest_point_sample(pts, max_verts)
            existing_verts: list[bmesh.types.BMVert | bmesh.types.BMEdge | bmesh.types.BMFace] = list(bm.verts)
            if existing_verts:
                bmesh.ops.delete(bm, geom=existing_verts, context="VERTS")
            for p in sampled:
                bm.verts.new((float(p[0]), float(p[1]), float(p[2])))
            cls._compute_clean_convex_hull(bm)
        except BMESH_OP_ERRORS as exc:
            raise TopologyError(
                f"Convex hull FPS vertex budget clamping failed: {exc}. Verify BMesh topology."
            ) from exc

    @classmethod
    def _measure_cluster_concavity(cls, cl: bmesh.types.BMesh) -> float:
        """Computes concavity deviation of cluster against its convex hull."""
        if len(cl.verts) < 8 or bmesh is None:
            return 0.0
        bm_test = bmesh.new()
        try:
            cl.verts.ensure_lookup_table()
            n_v = len(cl.verts)
            step = max(1, n_v // 4096) if n_v > 4096 else 1
            for i in range(0, n_v, step):
                co = cl.verts[i].co
                bm_test.verts.new((float(co[0]), float(co[1]), float(co[2])))
            cls._compute_clean_convex_hull(bm_test)
            return cls.measure_hull_concavity(cl, bm_test)
        finally:
            safe_free_bmesh(bm_test)

    @classmethod
    def _bisect_cluster_by_pca(
        cls,
        target_cluster: bmesh.types.BMesh,
    ) -> tuple[bmesh.types.BMesh, bmesh.types.BMesh] | None:
        """Splits target_cluster along its primary PCA axis, returning (child_a, child_b) or None if degenerate."""
        if bmesh is None:
            return None
        target_cluster.verts.ensure_lookup_table()
        n_target = len(target_cluster.verts)
        step = max(1, n_target // 8192) if n_target > 8192 else 1
        coords = np.array([target_cluster.verts[i].co for i in range(0, n_target, step)], dtype=np.float64)

        split_origin, split_normal = cls.compute_pca_splitting_plane(coords)
        origin_co = (split_origin.x, split_origin.y, split_origin.z)
        normal_pos = (split_normal.x, split_normal.y, split_normal.z)
        normal_neg = (-split_normal.x, -split_normal.y, -split_normal.z)

        child_a = target_cluster.copy()
        child_b = target_cluster.copy()
        try:
            bmesh.ops.bisect_plane(
                child_a,
                geom=child_a.verts[:] + child_a.edges[:] + child_a.faces[:],
                plane_co=origin_co,
                plane_no=normal_pos,
                clear_outer=True,
            )
            bmesh.ops.bisect_plane(
                child_b,
                geom=child_b.verts[:] + child_b.edges[:] + child_b.faces[:],
                plane_co=origin_co,
                plane_no=normal_neg,
                clear_outer=True,
            )
        except BMESH_OP_ERRORS as exc:
            safe_free_bmesh(child_a)
            safe_free_bmesh(child_b)
            raise TopologyError(f"PCA bisect split failed: {exc}. Verify cluster BMesh topology.") from exc

        if len(child_a.verts) >= 4 and len(child_b.verts) >= 4:
            return child_a, child_b
        safe_free_bmesh(child_a)
        safe_free_bmesh(child_b)
        return None

    @classmethod
    def _harden_clusters(
        cls,
        clusters: list[bmesh.types.BMesh],
        max_verts_per_hull: int,
        scale_factor: float,
    ) -> list[bmesh.types.BMesh]:
        """Hardens remaining clusters into convex hulls without double-freeing on error."""
        final_hulls: list[bmesh.types.BMesh] = []
        current_cluster: bmesh.types.BMesh | None = None
        succeeded = False
        try:
            while clusters:
                current_cluster = clusters.pop(0)
                if cls.harden_convex_hull(current_cluster, max_verts=max_verts_per_hull, scale_factor=scale_factor):
                    final_hulls.append(current_cluster)
                else:
                    safe_free_bmesh(current_cluster)
                current_cluster = None
            succeeded = True
            return final_hulls
        finally:
            if not succeeded:
                if current_cluster is not None:
                    safe_free_bmesh(current_cluster)
                for cl in clusters:
                    safe_free_bmesh(cl)
                for hull in final_hulls:
                    safe_free_bmesh(hull)

    @classmethod
    def _split_worst_cluster_step(
        cls,
        active_clusters: list[tuple[bmesh.types.BMesh, float | None]],
        completed_clusters: list[bmesh.types.BMesh],
        effective_threshold: float,
    ) -> bool:
        """Evaluates concavity and splits the worst active cluster; returns False when within threshold."""
        for idx, (cl, cached_err) in enumerate(active_clusters):
            if cached_err is None:
                active_clusters[idx] = (cl, cls._measure_cluster_concavity(cl))

        worst_idx, (_, worst_concavity) = max(
            enumerate(active_clusters),
            key=lambda item: item[1][1] if item[1][1] is not None else -1.0,
        )
        if worst_concavity is None or worst_concavity <= effective_threshold:
            return False

        target_cluster, _ = active_clusters.pop(worst_idx)
        split_done = False
        try:
            children = cls._bisect_cluster_by_pca(target_cluster)
            if children is None:
                completed_clusters.append(target_cluster)
            else:
                safe_free_bmesh(target_cluster)
                active_clusters.append((children[0], None))
                active_clusters.append((children[1], None))
            split_done = True
            return True
        finally:
            if not split_done:
                safe_free_bmesh(target_cluster)

    @classmethod
    def decompose_mesh_to_hulls(
        cls,
        source_obj: bpy.types.Object | None = None,
        k_target: int = 4,
        max_verts_per_hull: int = 32,
        concavity_threshold: float = 0.05,
        bm_source: bmesh.types.BMesh | None = None,
        context: bpy.types.Context | None = None,
    ) -> list[bmesh.types.BMesh]:
        """Hierarchical Concavity-Driven Convex Decomposition returning closed convex hull BMeshes."""
        if not bmesh or k_target <= 0:
            return []

        scale_factor = _compute_world_scale_factor(source_obj) if bm_source is None else 1.0
        effective_threshold = float(concavity_threshold) / scale_factor

        bm_master = _load_source_bmesh(source_obj, bm_source, context)
        if bm_master is None:
            return []
        if len(bm_master.verts) < 4:
            safe_free_bmesh(bm_master)
            return []

        active_clusters: list[tuple[bmesh.types.BMesh, float | None]] = [(bm_master, None)]
        completed_clusters: list[bmesh.types.BMesh] = []
        decomposition_succeeded = False
        try:
            while (len(active_clusters) + len(completed_clusters)) < k_target and active_clusters:
                if not cls._split_worst_cluster_step(active_clusters, completed_clusters, effective_threshold):
                    break

            all_clusters = [cl for cl, _ in active_clusters] + completed_clusters
            active_clusters.clear()
            completed_clusters.clear()
            final_hulls = cls._harden_clusters(all_clusters, max_verts_per_hull, scale_factor)
            decomposition_succeeded = True
            return final_hulls
        finally:
            if not decomposition_succeeded:
                warnings: list[str] = []
                for idx, bm_item in enumerate([*(cl for cl, _ in active_clusters), *completed_clusters]):
                    run_cleanup_step(warnings, f"bmesh_{idx}", lambda b=bm_item: safe_free_bmesh(b))
                if warnings:
                    logger.debug("Convex decomposition BMesh cleanup notices: %s", "; ".join(warnings))
