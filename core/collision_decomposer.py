"""
Pure geometric decomposition solver for multi-convex collision generation in OmniMesh.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, List, Tuple, cast

import numpy as np

from .compat import Vector, run_cleanup_step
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


class CollisionDecomposer:
    """
    Core mathematical and geometric decomposition solver for multi-convex collision generation.
    """

    @staticmethod
    def compute_pca_splitting_plane(coords: np.ndarray) -> Tuple[Vector, Vector]:
        """
        Calculates geometric centroid and primary principal axis (normal) via SVD.
        Stride-samples large point clouds (> 8192 vertices) for sub-millisecond PCA.
        """
        if len(coords) == 0:
            return Vector((0.0, 0.0, 0.0)), Vector((0.0, 0.0, 1.0))

        if len(coords) > 8192:
            step = max(1, len(coords) // 8192)
            coords = coords[::step]

        centroid_np = np.mean(coords, axis=0)
        centered = coords - centroid_np
        centroid_vec = Vector((float(centroid_np[0]), float(centroid_np[1]), float(centroid_np[2])))

        if len(coords) < 3:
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
        """
        Measures maximum surface deviation between source mesh geometry and its candidate convex hull.
        Uses stratified sampling on large meshes to bound computation time while guaranteeing coverage.
        """
        if not bm_source or not bm_hull:
            return 0.0
        n_faces = len(bm_source.faces)
        if n_faces == 0 or len(bm_hull.faces) == 0:
            return 0.0
        if not BVHTree:
            return 0.0

        try:
            hull_bvh = BVHTree.FromBMesh(bm_hull, epsilon=1e-5)
            if not hull_bvh:
                return 0.0

            max_dist = 0.0
            if n_faces <= 500:
                test_faces = bm_source.faces
            else:
                bm_source.faces.ensure_lookup_table()
                step = max(1, n_faces // 450)
                indices = set(range(0, n_faces, step))
                indices.add(0)
                indices.add(n_faces - 1)
                test_faces = [bm_source.faces[i] for i in indices if i < n_faces and bm_source.faces[i].is_valid]

            for f in test_faces:
                center = f.calc_center_median()
                _, _, _, dist = hull_bvh.find_nearest(center)
                if dist and dist > max_dist:
                    max_dist = dist
            return float(max_dist)
        except (RuntimeError, ValueError, AttributeError, ReferenceError) as exc:
            raise TopologyError(
                f"BVH concavity measurement failed: {exc}. Verify source and hull BMesh state."
            ) from exc

    @staticmethod
    def _farthest_point_sample(pts: np.ndarray, k: int) -> np.ndarray:
        """
        Selects ``k`` spatially extreme vertices via vectorized greedy Farthest-Point Sampling.
        Preserves the outer silhouette of convex hulls while bounding vertex count.
        """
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
            if nxt in selected:
                break
            selected.append(nxt)
            dist2 = np.sum((pts - pts[nxt]) ** 2, axis=1)
            np.minimum(min_dist2, dist2, out=min_dist2)

        return pts[selected]

    @staticmethod
    def _compute_clean_convex_hull(bm: bmesh.types.BMesh) -> None:
        """
        Replaces any existing faces/edges with a closed, manifold 3D convex hull over ``bm.verts``.
        Pre-purging existing edges/faces prevents original concave faces from surviving inside the hull,
        and deduplicating unused/interior vertices prevents BMesh duplicate-element delete errors.
        """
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
        """
        Hardens BMesh into a closed, manifold 3D convex hull:
        1. SVD Relative Eccentricity Check: If thin 2D sheet or 1D needle, adds thickness vertices.
        2. Computes a clean convex hull over vertices without retaining original concave faces.
        3. Clamps vertex budget to ``max_verts`` via Farthest-Point Sampling + clean re-hull.
        """
        if not bmesh or not bm or len(bm.verts) < 3:
            return False

        bm.verts.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        bm.edges.ensure_lookup_table()

        coords = np.array([v.co for v in bm.verts], dtype=np.float64)
        if len(coords) < 3:
            return False

        # 1. Check for 2D Planar / 1D Collinear Degeneracy via SVD with relative eccentricity
        try:
            svd_coords = coords[:: max(1, len(coords) // 8192)] if len(coords) > 8192 else coords
            centered = svd_coords - np.mean(svd_coords, axis=0)
            _, s, vh = np.linalg.svd(centered, full_matrices=False)
            s_max = max(1e-12, float(s[0]))
            rel_s1 = float(s[1]) / s_max
            rel_s2 = float(s[2]) / s_max

            effective_thickness = max(1e-4, float(min_thickness) / max(1e-4, scale_factor))

            if rel_s2 < 1e-3:
                # Planar 2D sheet detected: append offset vertices along tertiary normal axis vh[2]
                normal = Vector((float(vh[2][0]), float(vh[2][1]), float(vh[2][2]))).normalized()
                if normal.length < 1e-8:
                    normal = Vector((0.0, 0.0, 1.0))
                ox, oy, oz = (
                    normal.x * effective_thickness,
                    normal.y * effective_thickness,
                    normal.z * effective_thickness,
                )
                for co in coords:
                    bm.verts.new((float(co[0] + ox), float(co[1] + oy), float(co[2] + oz)))

                # If also 1D collinear needle: append offset vertices along secondary axis vh[1]
                if rel_s1 < 1e-3:
                    normal_sec = Vector((float(vh[1][0]), float(vh[1][1]), float(vh[1][2]))).normalized()
                    if normal_sec.length < 1e-8:
                        normal_sec = Vector((0.0, 1.0, 0.0))
                    sx, sy, sz = (
                        normal_sec.x * effective_thickness,
                        normal_sec.y * effective_thickness,
                        normal_sec.z * effective_thickness,
                    )
                    for co in coords:
                        bm.verts.new((float(co[0] + sx), float(co[1] + sy), float(co[2] + sz)))
        except (np.linalg.LinAlgError, RuntimeError, ValueError) as exc:
            raise TopologyError(f"Planar hull extrusion failed: {exc}. Verify mesh geometry is valid.") from exc

        # 2. Compute clean 3D Convex Hull
        try:
            cls._compute_clean_convex_hull(bm)
        except BMESH_OP_ERRORS as exc:
            raise TopologyError(
                f"BMesh convex hull operation failed: {exc}. Verify mesh has >= 3 non-degenerate vertices."
            ) from exc

        # 3. Vertex Budget Clamping
        cls._clamp_hull_vertex_budget(bm, max_verts=max_verts)
        return len(bm.verts) >= 4

    @classmethod
    def _clamp_hull_vertex_budget(cls, bm: bmesh.types.BMesh | None, max_verts: int = 32) -> None:
        """
        Clamps convex hull vertices to ``max_verts`` using Farthest-Point Sampling and a single
        clean convex hull rebuild so the result remains strictly convex, closed, and triangulated.
        """
        if not bmesh or not bm or max_verts < 4 or len(bm.verts) <= max_verts:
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
    def decompose_mesh_to_hulls(
        cls,
        source_obj: bpy.types.Object | None = None,
        k_target: int = 4,
        max_verts_per_hull: int = 32,
        concavity_threshold: float = 0.05,
        bm_source: bmesh.types.BMesh | None = None,
    ) -> List[bmesh.types.BMesh]:
        """
        Hierarchical Concavity-Driven Convex Decomposition (ACD).
        Returns list of hardened BMesh objects representing convex collision hulls.
        Accepts either source_obj (with .data) or a pre-assembled bm_source BMesh.
        """
        if not bmesh:
            return []

        scale_factor = 1.0
        if source_obj is not None and bm_source is None:
            s = source_obj.scale
            scale_factor = max(1e-4, (abs(s[0]) + abs(s[1]) + abs(s[2])) / 3.0)
        effective_threshold = float(concavity_threshold) / scale_factor

        eval_obj = None
        if bm_source is not None:
            bm_master = bm_source.copy()
        elif source_obj and source_obj.data:
            eval_mesh = None
            try:
                from .modifiers import ModifierManager

                eval_mesh, eval_obj = ModifierManager.get_evaluated_mesh(source_obj, preserve_armature=True)
            except (RuntimeError, ValueError, AttributeError) as exc:
                eval_mesh = None
                logger.debug("Failed evaluating modifier mesh for collision: %s", exc)
            bm_master = bmesh.new()
            try:
                if eval_mesh:
                    bm_master.from_mesh(eval_mesh)
                else:
                    src_mesh = cast("bpy.types.Mesh", source_obj.data)
                    bm_master.from_mesh(src_mesh)
            except BMESH_OP_ERRORS:
                bm_master.free()
                raise
            finally:
                if eval_obj:
                    eval_obj.to_mesh_clear()
        else:
            return []

        if len(bm_master.verts) < 4:
            bm_master.free()
            return []

        clusters: List[bmesh.types.BMesh] = [bm_master]
        completed_clusters: List[bmesh.types.BMesh] = []
        target_cluster = None
        child_a = None
        child_b = None

        concavity_cache: dict[int, float] = {}

        def _get_concavity(cl: bmesh.types.BMesh) -> float:
            c_key = id(cl)
            if c_key in concavity_cache:
                return concavity_cache[c_key]
            if len(cl.verts) < 8:
                concavity_cache[c_key] = 0.0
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
                c_err = cls.measure_hull_concavity(cl, bm_test)
                concavity_cache[c_key] = c_err
                return c_err
            finally:
                bm_test.free()

        decomposition_succeeded = False
        try:
            while (len(clusters) + len(completed_clusters)) < k_target:
                worst_idx = -1
                worst_concavity = -1.0

                for idx, cluster in enumerate(clusters):
                    c_err = _get_concavity(cluster)
                    if c_err > worst_concavity:
                        worst_concavity = c_err
                        worst_idx = idx

                if worst_idx == -1 or worst_concavity <= effective_threshold:
                    break  # Sufficiently convex or no more splittable clusters

                target_cluster = clusters.pop(worst_idx)
                concavity_cache.pop(id(target_cluster), None)
                target_cluster.verts.ensure_lookup_table()
                n_target = len(target_cluster.verts)
                if n_target > 8192:
                    pca_step = max(1, n_target // 8192)
                    coords = np.array(
                        [target_cluster.verts[i].co for i in range(0, n_target, pca_step)], dtype=np.float64
                    )
                else:
                    coords = np.array([v.co for v in target_cluster.verts], dtype=np.float64)
                split_origin, split_normal = cls.compute_pca_splitting_plane(coords)
                origin_co = (split_origin.x, split_origin.y, split_origin.z)
                normal_pos = (split_normal.x, split_normal.y, split_normal.z)
                normal_neg = (-split_normal.x, -split_normal.y, -split_normal.z)

                child_a = target_cluster.copy()
                child_b = target_cluster.copy()

                # Slice child A
                bmesh.ops.bisect_plane(
                    child_a,
                    geom=child_a.verts[:] + child_a.edges[:] + child_a.faces[:],
                    plane_co=origin_co,
                    plane_no=normal_pos,
                    clear_outer=True,
                )
                # Slice child B (inverted plane normal)
                bmesh.ops.bisect_plane(
                    child_b,
                    geom=child_b.verts[:] + child_b.edges[:] + child_b.faces[:],
                    plane_co=origin_co,
                    plane_no=normal_neg,
                    clear_outer=True,
                )

                # Validate child clusters
                if len(child_a.verts) >= 4 and len(child_b.verts) >= 4:
                    target_cluster.free()
                    target_cluster = None
                    clusters.extend([child_a, child_b])
                    child_a = None
                    child_b = None
                else:
                    # Slice resulted in degenerate empty side; rollback and preserve intact target_cluster
                    child_a.free()
                    child_b.free()
                    child_a = None
                    child_b = None
                    completed_clusters.append(target_cluster)
                    target_cluster = None
                    continue

            # Merge all clusters for final hull conversion
            clusters.extend(completed_clusters)
            completed_clusters = []

            # Convert all clusters into hardened 3D convex hulls
            final_hulls: List[bmesh.types.BMesh] = []
            for c in clusters:
                success = cls.harden_convex_hull(c, max_verts=max_verts_per_hull, scale_factor=scale_factor)
                if success:
                    final_hulls.append(c)
                else:
                    c.free()

            # Transfer ownership of successfully created final_hulls
            clusters = []
            decomposition_succeeded = True
            return final_hulls

        finally:
            if not decomposition_succeeded:
                free_warnings: list[str] = []
                bms_to_free = [child_a, child_b, target_cluster, *clusters, *completed_clusters]
                for idx, bm_item in enumerate(bms_to_free):
                    if bm_item is not None:
                        run_cleanup_step(free_warnings, f"bmesh_{idx}", bm_item.free)
                if free_warnings:
                    logger.debug("Convex decomposition BMesh cleanup notices: %s", "; ".join(free_warnings))
