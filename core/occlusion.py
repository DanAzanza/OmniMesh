"""
Hardened Occlusion & Interior Geometry Removal Engine for OmniMesh.
Detects and strips interior/occluded polygons from lower LOD tiers while evaluating
material transparency (Transmission, Glass/Transparent BSDFs, and Alpha texture cutouts).
Blender 5.0+ & 5.2 LTS Compatible.
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Dict, List, Sequence, Set, cast

import numpy as np

from .compat import Vector, free_image_buffers
from .exceptions import MaterialError
from .gpu_occlusion import GPUOcclusionRenderer

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import bmesh
    import bpy
    import mathutils
    from mathutils.bvhtree import BVHTree
else:
    try:
        import bmesh
        import bpy
        import mathutils
        from mathutils.bvhtree import BVHTree
    except ImportError:
        bmesh = None
        bpy = None
        mathutils = None
        BVHTree = None


from .metrics import compute_bounding_sphere
from .sanitizer import MeshSanitizer


class RobustTransparencyEvaluator:
    """
    Evaluates material and texture transparency across Blender 5.0+ and 5.2 LTS,
    including EEVEE Next dithered transparency, node graph inspection, and fast
    strided C-buffer alpha evaluation without memory allocation bloat.
    """

    @classmethod
    def is_material_transparent(cls, mat: bpy.types.Material | None) -> bool:
        """Determines if a material permits light/view transmission."""
        if not mat:
            return False

        # 1. Inspect Blender 5.0+ EEVEE Next surface render method
        if mat.surface_render_method == "BLENDED":
            return True

        # If material doesn't use nodes, check diffuse color alpha
        if not mat.use_nodes or not mat.node_tree:
            diff_col = list(cast("Sequence[float]", mat.diffuse_color)) if mat.diffuse_color is not None else None
            if diff_col is not None and len(diff_col) >= 4:
                return float(diff_col[3]) < 0.99
            return False

        # 2. Recursive Node Graph Walker (depth <= 4)
        return cls._evaluate_node_tree(mat.node_tree, depth=0)

    @classmethod
    def _evaluate_node_tree(cls, node_tree: bpy.types.NodeTree | None, depth: int) -> bool:
        if not node_tree or node_tree.nodes is None or depth > 4:
            return False

        for node in node_tree.nodes:
            # Direct transparent shaders
            node_type = node.type
            if node_type in {
                "BSDF_TRANSPARENT",
                "BSDF_GLASS",
                "BSDF_REFRACTION",
                "BSDF_TRANSLUCENT",
                "EEVEE_SPECULAR",
            }:
                return True

            # Recursively inspect node groups
            if node_type == "GROUP":
                sub_tree = cast("bpy.types.ShaderNodeGroup", node).node_tree
                if sub_tree and cls._evaluate_node_tree(sub_tree, depth + 1):
                    return True

            # Inspect Principled BSDF
            if node_type == "BSDF_PRINCIPLED":
                # Transmission Weight (Blender 4.0+) or Transmission (Legacy)
                trans_socket = node.inputs.get("Transmission Weight") or node.inputs.get("Transmission")
                if trans_socket:
                    if trans_socket.is_linked:
                        return True
                    if isinstance(trans_socket.default_value, (int, float)) and trans_socket.default_value > 0.001:
                        return True

                # Alpha Socket
                alpha_socket = node.inputs.get("Alpha")
                if alpha_socket:
                    if not alpha_socket.is_linked and isinstance(alpha_socket.default_value, (int, float)):
                        if alpha_socket.default_value < 0.999:
                            return True
                    elif alpha_socket.is_linked:
                        from_node = alpha_socket.links[0].from_node
                        if from_node and from_node.type == "TEX_IMAGE":
                            from_img = cast("bpy.types.ShaderNodeTexImage", from_node).image
                            if from_img and cls.fast_sample_image_alpha(from_img):
                                return True

        return False

    @staticmethod
    def fast_sample_image_alpha(img: bpy.types.Image | None) -> bool:
        """
        Fast strided C-array alpha evaluation without Python tuple allocations.
        Distinguishes genuine alpha cutouts from opaque 32-bit textures.
        """
        if not img or img.channels != 4:
            return False
        if img.alpha_mode == "NONE":
            return False

        size = list(cast("Sequence[int]", img.size))
        w, h = size[0], size[1]
        if w == 0 or h == 0:
            return False

        # Sample up to 1024 points across texture
        total_pixels = w * h
        step = max(1, total_pixels // 1024)

        try:
            total_floats = total_pixels * 4
            buf = np.empty(total_floats, dtype=np.float32)
            img.pixels.foreach_get(buf)
            # Alpha is channel index 3 in RGBA float buffer
            alpha_samples = buf[3 :: 4 * step]
            return bool(np.any(alpha_samples < 0.98))
        except (RuntimeError, ValueError, AttributeError) as exc:
            raise MaterialError(f"Failed sampling image alpha channel: {exc}.") from exc
        finally:
            buf = None
            alpha_samples = None
            free_image_buffers(img)


class HardenedOcclusionCuller:
    """
    High-performance occlusion culling engine utilizing Dual-BVH spatial indexing,
    Fibonacci sphere ingress screening, adaptive crease egress, and topological hole sealing.
    """

    _HIGH_POLY_FACE_THRESHOLD = 25_000
    _MAX_SAMPLED_FACES = 16_000

    @classmethod
    def cull_interior_faces(
        cls,
        obj: bpy.types.Object | None,
        bm: bmesh.types.BMesh | None,
        ray_density: int = 16,
        evaluate_alpha: bool = True,
        delta_world: float = 0.05,
        mode: str = "ISLAND_ONLY",
    ) -> Dict[str, int]:
        """
        Detects and strips interior/occluded faces from BMesh.
        Returns dictionary with 'culled_faces' and 'culled_islands' counts.
        """
        if not bmesh or not bm or len(bm.faces) == 0:
            return {"culled_faces": 0, "culled_islands": 0}

        bm.faces.ensure_lookup_table()
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.index_update()
        bm.normal_update()
        total_initial_faces = len(bm.faces)

        # 1. Evaluate Material Transparency Table
        trans_slots: Dict[int, bool] = {}
        if evaluate_alpha and obj and obj.material_slots is not None:
            for idx, slot in enumerate(obj.material_slots):
                if slot and slot.material:
                    trans_slots[idx] = RobustTransparencyEvaluator.is_material_transparent(slot.material)

        # 2. Island-Level Decomposition (Connected Components)
        islands = cls._find_connected_islands(bm)

        # 3. Compute Bounding Sphere & Verify Opaque Geometry
        center, radius = compute_bounding_sphere([v.co for v in bm.verts])
        if radius < 1e-6 or not any(not trans_slots.get(f.material_index, False) for f in bm.faces):
            return {"culled_faces": 0, "culled_islands": 0}

        # 4. Primary Hardware GPUOffScreen Icosahedron Pass (falls back cleanly to BVH in headless mode)
        gpu_visible: Set[int] | None = None
        try:
            gpu_visible = GPUOcclusionRenderer.render_visible_face_indices(
                bm,
                (float(center[0]), float(center[1]), float(center[2])),
                radius,
                trans_slots,
                num_views=32 if ray_density >= 12 else 12,
            )
        except (RuntimeError, OSError) as exc:
            logger.warning("GPUOffScreen occlusion unavailable (%s); using BVH fallback", exc)
            gpu_visible = None
        if gpu_visible is not None:
            visible_face_indices = gpu_visible
            candidate_set: Set[int] | None = None
            is_high_poly = False
        else:
            bvh_res = cls._compute_bvh_visibility(
                bm,
                islands,
                trans_slots,
                (float(center[0]), float(center[1]), float(center[2])),
                radius,
                ray_density,
                delta_world,
            )
            if bvh_res is None:
                return {"culled_faces": 0, "culled_islands": 0}
            visible_face_indices, candidate_set, is_high_poly = bvh_res

        # 5. Island Quorum & Clean Removal (enforce island-only in high-poly sampled mode)
        effective_mode = "ISLAND_ONLY" if is_high_poly else mode
        faces_to_delete: List[bmesh.types.BMVert | bmesh.types.BMEdge | bmesh.types.BMFace] = []
        culled_islands_count = 0

        for island in islands:
            eval_faces = [f for f in island if f.index in candidate_set] if candidate_set is not None else island
            if not eval_faces:
                continue
            total_eval_area = 0.0
            vis_eval_area = 0.0
            for f in eval_faces:
                area = f.calc_area()
                total_eval_area += area
                if f.index in visible_face_indices:
                    vis_eval_area += area
            vis_ratio = vis_eval_area / max(1e-9, total_eval_area)

            if vis_ratio < 0.02:  # Less than 2% visible -> Purge entire island cleanly
                faces_to_delete.extend(island)
                culled_islands_count += 1
            elif effective_mode != "ISLAND_ONLY":
                faces_to_delete.extend(f for f in island if f.index not in visible_face_indices)

        # 6. Execute Deletion & Post-Cull Hole Sealing
        culled_count = len(faces_to_delete)
        if culled_count > 0 and culled_count < total_initial_faces:
            bmesh.ops.delete(bm, geom=faces_to_delete, context="FACES")
            bm.faces.ensure_lookup_table()
            bm.edges.ensure_lookup_table()
            bm.verts.ensure_lookup_table()

            if effective_mode != "ISLAND_ONLY":
                # Seal severed boundary holes only when face-level culling can open interior seams
                from .topology_repair import TopologyRepairEngine

                TopologyRepairEngine.fill_small_boundary_holes(bm, max_edges=6)

            MeshSanitizer.clean_loose_and_degenerates(bm)

        return {"culled_faces": culled_count, "culled_islands": culled_islands_count}

    @classmethod
    def _compute_bvh_visibility(
        cls,
        bm: bmesh.types.BMesh,
        islands: Sequence[Sequence[bmesh.types.BMFace]],
        trans_slots: Dict[int, bool],
        center: tuple[float, float, float],
        radius: float,
        ray_density: int,
        delta_world: float,
    ) -> tuple[Set[int], Set[int] | None, bool] | None:
        """Dual-BVH CPU raycast fallback when GPU offscreen rendering is unavailable."""
        if not BVHTree:
            return None

        opaque_faces = [f for f in bm.faces if not trans_slots.get(f.material_index, False)]
        if not opaque_faces:
            return None

        if len(opaque_faces) == len(bm.faces):
            bvh_opaque = BVHTree.FromBMesh(bm, epsilon=0.0)
            opaque_face_map: list[int] = [f.index for f in bm.faces]
        else:
            bvh_opaque, opaque_face_map = cls._build_opaque_subset_bvh(opaque_faces)

        if not bvh_opaque:
            return None

        candidate_faces, is_high_poly = cls._select_candidate_faces(
            islands,
            len(bm.faces),
            cls._HIGH_POLY_FACE_THRESHOLD,
            cls._MAX_SAMPLED_FACES,
        )

        num_views = max(16, min(64, ray_density * 2))
        num_egress_rays = max(8, min(32, ray_density))
        if is_high_poly:
            num_views = min(num_views, 24)
            num_egress_rays = min(num_egress_rays, 8)

        center_v = Vector(center)
        viewpoints = cls._generate_fibonacci_sphere(center_v, radius * 1.6, num_views)

        visible_face_indices = cls._mark_exterior_visibility(
            candidate_faces,
            viewpoints,
            bvh_opaque,
            opaque_face_map,
            trans_slots,
            delta_world,
            radius,
        )
        cls._mark_egress_visibility(
            candidate_faces,
            bvh_opaque,
            visible_face_indices,
            num_egress_rays,
            radius,
        )
        candidate_set = {f.index for f in candidate_faces} if is_high_poly else None
        return visible_face_indices, candidate_set, is_high_poly

    @staticmethod
    def _build_opaque_subset_bvh(opaque_faces: Sequence[bmesh.types.BMFace]) -> tuple[BVHTree, list[int]]:
        """Builds an isolated BVHTree over opaque faces while preserving original face indices."""
        temp_bm = bmesh.new()
        try:
            vert_map: dict[bmesh.types.BMVert, bmesh.types.BMVert] = {}
            opaque_face_map: list[int] = []
            for f in opaque_faces:
                new_verts = []
                for v in f.verts:
                    if v not in vert_map:
                        vert_map[v] = temp_bm.verts.new(v.co)
                    new_verts.append(vert_map[v])
                if len(set(new_verts)) >= 3 and temp_bm.faces.get(new_verts) is None:
                    temp_bm.faces.new(new_verts)
                    opaque_face_map.append(f.index)
            temp_bm.faces.ensure_lookup_table()
            temp_bm.faces.index_update()
            return BVHTree.FromBMesh(temp_bm, epsilon=0.0), opaque_face_map
        finally:
            temp_bm.free()

    @staticmethod
    def _select_candidate_faces(
        islands: Sequence[Sequence[bmesh.types.BMFace]],
        total_initial_faces: int,
        high_poly_threshold: int,
        max_sampled_faces: int,
    ) -> tuple[List[bmesh.types.BMFace], bool]:
        """Selects all faces below threshold, or a bounded per-island strided sample for high-poly meshes."""
        if total_initial_faces <= high_poly_threshold:
            return [f for island in islands for f in island], False

        per_island_cap = max(4, max_sampled_faces // max(1, len(islands)))
        sampled_faces: List[bmesh.types.BMFace] = []
        for island in islands:
            if len(island) <= per_island_cap:
                sampled_faces.extend(island)
                continue
            step = len(island) / per_island_cap
            sampled_faces.extend(island[int(k * step)] for k in range(per_island_cap))
        return sampled_faces, True

    @staticmethod
    def _mark_exterior_visibility(
        candidate_faces: Sequence[bmesh.types.BMFace],
        viewpoints: Sequence[Vector],
        bvh_opaque: BVHTree,
        opaque_face_map: Sequence[int],
        trans_slots: Dict[int, bool],
        delta_world: float,
        radius: float,
    ) -> Set[int]:
        """Pass A: Fibonacci exterior raycast visibility with early candidate pruning."""
        visible_face_indices: Set[int] = set()
        ray_eps = max(1e-4, min(float(delta_world) * 0.25, 0.01 * radius))
        candidates = [
            (
                face.index,
                face.calc_center_median(),
                face.normal,
                trans_slots.get(face.material_index, False),
            )
            for face in candidate_faces
        ]

        for view_pos in viewpoints:
            for f_idx, face_center, face_normal, is_transparent in candidates:
                if f_idx in visible_face_indices:
                    continue
                if not is_transparent and (view_pos - face_center).dot(face_normal) <= 0.0:
                    continue

                ray_vec = face_center - view_pos
                dist_to_face = ray_vec.length
                if dist_to_face < 1e-8:
                    continue

                hit_loc, _, hit_idx, _ = bvh_opaque.ray_cast(view_pos, ray_vec / dist_to_face)
                if is_transparent:
                    if hit_idx is None or hit_loc is None or (hit_loc - view_pos).length >= dist_to_face - ray_eps:
                        visible_face_indices.add(f_idx)
                elif hit_idx is not None and hit_idx < len(opaque_face_map):
                    visible_face_indices.add(opaque_face_map[hit_idx])

            candidates = [c for c in candidates if c[0] not in visible_face_indices]
            if not candidates:
                break

        return visible_face_indices

    @classmethod
    def _mark_egress_visibility(
        cls,
        candidate_faces: Sequence[bmesh.types.BMFace],
        bvh_opaque: BVHTree,
        visible_face_indices: Set[int],
        num_egress_rays: int,
        radius: float,
    ) -> None:
        """Pass B: Stratified hemisphere egress checks from candidate faces not yet marked visible."""
        for face in candidate_faces:
            if face.index in visible_face_indices or face.normal.length_squared < 1e-8:
                continue

            c = face.calc_center_median()
            eps = min(1e-4 * radius, 0.02 * math.sqrt(max(1e-9, face.calc_area())))
            for r_dir in cls._stratified_hemisphere_dirs(face.normal, num_egress_rays):
                origin = c + (r_dir * eps)
                hit_loc, _, hit_idx, _ = bvh_opaque.ray_cast(origin, r_dir)
                if hit_idx is None or hit_loc is None or (hit_loc - origin).length > (2.0 * radius):
                    visible_face_indices.add(face.index)
                    break

    @staticmethod
    def _find_connected_islands(bm: bmesh.types.BMesh) -> List[List[bmesh.types.BMFace]]:
        """Segments BMesh faces into topologically connected islands."""
        visited: Set[int] = set()
        islands: List[List[bmesh.types.BMFace]] = []
        for face in bm.faces:
            if face.index in visited:
                continue
            island = []
            queue = [face]
            visited.add(face.index)
            while queue:
                f = queue.pop()
                island.append(f)
                for edge in f.edges:
                    for neighbor in edge.link_faces:
                        if neighbor.index not in visited:
                            visited.add(neighbor.index)
                            queue.append(neighbor)
            islands.append(island)
        return islands

    @staticmethod
    def _generate_fibonacci_sphere(center: Vector, radius: float, num_pts: int) -> List[Vector]:
        """Generates uniformly distributed viewpoints on a bounding sphere."""
        points = []
        phi = math.pi * (math.sqrt(5.0) - 1.0)
        for i in range(num_pts):
            y = 1.0 - (i / float(num_pts - 1)) * 2.0
            r_at_y = math.sqrt(max(0.0, 1.0 - y * y))
            theta = phi * i
            x = math.cos(theta) * r_at_y
            z = math.sin(theta) * r_at_y
            points.append(center + Vector((x, y, z)) * radius)
        return points

    @staticmethod
    def _stratified_hemisphere_dirs(normal: Vector, count: int) -> List[Vector]:
        """Generates cosine-weighted stratified hemisphere directions oriented along normal."""
        if normal.length_squared < 1e-8:
            return []
        dirs = []
        n = normal.normalized()
        up = Vector((0.0, 0.0, 1.0)) if abs(n.z) < 0.9 else Vector((1.0, 0.0, 0.0))
        tangent = cast(Vector, n.cross(up)).normalized()
        bitangent = cast(Vector, n.cross(tangent)).normalized()

        for i in range(count):
            u = (i + 0.5) / count
            v = (i * 0.6180339887) % 1.0
            theta = math.acos(math.sqrt(max(0.0, min(1.0, 1.0 - u))))
            phi = 2.0 * math.pi * v
            local_dir = Vector(
                (
                    math.sin(theta) * math.cos(phi),
                    math.sin(theta) * math.sin(phi),
                    math.cos(theta),
                )
            )
            dirs.append((tangent * local_dir.x + bitangent * local_dir.y + n * local_dir.z).normalized())
        return dirs
