"""
Hardened Occlusion & Interior Geometry Removal Engine for OmniMesh.
Detects and strips interior/occluded polygons from lower LOD tiers while evaluating
material transparency (Transmission, Glass/Transparent BSDFs, and Alpha texture cutouts).
Blender 5.0+ & 5.2 LTS Compatible.
"""

from __future__ import annotations

from collections.abc import Sequence
import logging
import math
from typing import TYPE_CHECKING, Protocol, cast

import numpy as np
from numpy.typing import NDArray

from .compat import Vector, free_image_buffers
from .exceptions import MaterialError
from .gpu_occlusion import GPUOcclusionRenderer
from .metrics import compute_bounding_sphere
from .sanitizer import MeshSanitizer
from .topology_repair import find_connected_face_islands
from .units import get_parent_world_scale

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import bmesh
    import bpy
    from mathutils.bvhtree import BVHTree
else:
    try:
        import bmesh
        import bpy
        from mathutils.bvhtree import BVHTree
    except ImportError:
        bmesh = None
        bpy = None
        BVHTree = None

_VALID_CULL_MODES = frozenset({"ISLAND_ONLY", "FACE_LEVEL"})
_TRANSPARENT_SHADER_TYPES = frozenset({"BSDF_TRANSPARENT", "BSDF_GLASS", "BSDF_REFRACTION", "BSDF_TRANSLUCENT"})


def _is_positive_nonbool_float(value: object, threshold: float) -> bool:
    """Returns True when ``value`` is a finite non-bool number strictly above ``threshold``."""
    return (
        isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > threshold
    )


class _SocketValueProto(Protocol):
    default_value: object
    is_linked: bool
    links: Sequence[bpy.types.NodeLink]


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

        if mat.surface_render_method == "BLENDED":
            return True

        if not mat.use_nodes or not mat.node_tree:
            diff_col = list(cast("Sequence[float]", mat.diffuse_color)) if mat.diffuse_color is not None else None
            if diff_col is not None and len(diff_col) >= 4:
                return float(diff_col[3]) < 0.99
            return False

        return cls._evaluate_node_tree(mat.node_tree, depth=0)

    @classmethod
    def _is_alpha_socket_transparent(cls, alpha_socket: bpy.types.NodeSocket | None) -> bool:
        """Evaluates an Alpha socket for non-opaque defaults, image cutouts, or procedural alpha links."""
        if alpha_socket is None:
            return False
        if not alpha_socket.is_linked:
            val = cast("_SocketValueProto", alpha_socket).default_value
            return (
                isinstance(val, (int, float))
                and not isinstance(val, bool)
                and math.isfinite(val)
                and float(val) < 0.999
            )
        if not alpha_socket.links:
            return False
        from_node = alpha_socket.links[0].from_node
        if from_node is None:
            return False
        if from_node.type == "TEX_IMAGE":
            from_img = cast("bpy.types.ShaderNodeTexImage", from_node).image
            return bool(from_img and cls.fast_sample_image_alpha(from_img))
        # Linked procedural alpha (Math, ColorRamp, SeparateColor, etc.) indicates potential cutout
        return True

    @classmethod
    def _is_principled_transparent(cls, node: bpy.types.Node) -> bool:
        """Evaluates Principled BSDF transmission weight and alpha inputs."""
        trans_socket = node.inputs.get("Transmission Weight")
        if trans_socket is not None:
            if trans_socket.is_linked or _is_positive_nonbool_float(
                cast("_SocketValueProto", trans_socket).default_value, 0.001
            ):
                return True
        return cls._is_alpha_socket_transparent(node.inputs.get("Alpha"))

    @staticmethod
    def _is_eevee_specular_transparent(node: bpy.types.Node) -> bool:
        """Evaluates EEVEE Specular BSDF Transparency socket instead of treating opaque specs as glass."""
        trans_socket = node.inputs.get("Transparency")
        if trans_socket is None:
            return False
        return trans_socket.is_linked or _is_positive_nonbool_float(
            cast("_SocketValueProto", trans_socket).default_value, 1e-3
        )

    @classmethod
    def _evaluate_node_tree(
        cls,
        node_tree: bpy.types.NodeTree | None,
        depth: int,
        visited_trees: set[int] | None = None,
    ) -> bool:
        """Recursively inspects shader nodes up to depth 4 for transparency-inducing BSDFs or alpha cutouts."""
        if not node_tree or node_tree.nodes is None or depth > 4:
            return False
        seen = visited_trees if visited_trees is not None else set()
        tree_id = id(node_tree)
        if tree_id in seen:
            return False
        seen.add(tree_id)

        for node in node_tree.nodes:
            node_type = node.type
            if node_type in _TRANSPARENT_SHADER_TYPES:
                return True
            if node_type == "EEVEE_SPECULAR" and cls._is_eevee_specular_transparent(node):
                return True
            if node_type == "GROUP":
                sub_tree = cast("bpy.types.ShaderNodeGroup", node).node_tree
                if sub_tree and cls._evaluate_node_tree(sub_tree, depth + 1, seen):
                    return True
            elif node_type == "BSDF_PRINCIPLED" and cls._is_principled_transparent(node):
                return True

        return False

    @staticmethod
    def fast_sample_image_alpha(img: bpy.types.Image | None) -> bool:
        """
        Fast 2D-strided C-array alpha evaluation without Python tuple allocations.
        Distinguishes genuine alpha cutouts from opaque 32-bit textures across power-of-two widths.
        """
        if not img or img.channels != 4 or img.alpha_mode == "NONE":
            return False

        size = list(cast("Sequence[int]", img.size))
        if len(size) < 2 or size[0] <= 0 or size[1] <= 0:
            return False
        w, h = int(size[0]), int(size[1])

        row_step = max(1, h // 32)
        col_step = max(1, w // 32)

        try:
            buf = np.empty(w * h * 4, dtype=np.float32)
            img.pixels.foreach_get(buf)
            alpha_samples = buf.reshape(h, w, 4)[::row_step, ::col_step, 3]
            return bool(np.any(alpha_samples < 0.98))
        except (RuntimeError, ValueError, AttributeError) as exc:
            raise MaterialError(
                f"Failed sampling image '{img.name}' alpha channel: {exc}. Verify image data is loaded and readable."
            ) from exc
        finally:
            buf = None
            alpha_samples = None
            free_image_buffers(img)


def _is_rigged_or_skinned(obj: bpy.types.Object | None) -> bool:
    """Returns True when ``obj`` has an Armature modifier or is directly parented to an Armature."""
    if obj is None:
        return False
    if obj.modifiers is not None and any(mod.type == "ARMATURE" for mod in obj.modifiers):
        return True
    return obj.parent is not None and obj.parent.type == "ARMATURE"


class HardenedOcclusionCuller:
    """
    High-performance occlusion culling engine utilizing GPUOffScreen face-ID rasterization
    with Dual-BVH spatial indexing fallback and connected-island quorum filtering.
    """

    _HIGH_POLY_FACE_THRESHOLD = 25_000
    _MAX_SAMPLED_FACES = 16_000

    @staticmethod
    def _empty_result() -> dict[str, int]:
        return {"culled_faces": 0, "culled_islands": 0, "used_gpu_subpixel": 0}

    @staticmethod
    def _build_transparency_table(obj: bpy.types.Object | None, *, evaluate_alpha: bool) -> dict[int, bool]:
        """Builds a slot-index -> is_transparent lookup dictionary for ``obj``."""
        trans_slots: dict[int, bool] = {}
        if not evaluate_alpha or obj is None or obj.material_slots is None:
            return trans_slots
        for idx, slot in enumerate(obj.material_slots):
            if slot and slot.material:
                trans_slots[idx] = RobustTransparencyEvaluator.is_material_transparent(slot.material)
        return trans_slots

    @classmethod
    def _evaluate_visibility(
        cls,
        bm: bmesh.types.BMesh,
        islands: Sequence[Sequence[bmesh.types.BMFace]],
        trans_slots: dict[int, bool],
        center_tuple: tuple[float, float, float],
        radius: float,
        ray_density: int,
        gpu_delta_local: float | None,
    ) -> tuple[set[int], set[int] | None, NDArray[np.int64] | None, bool, bool] | None:
        """Runs GPU offscreen visibility detection first, falling back to Dual-BVH raycasting."""
        try:
            gpu_result = GPUOcclusionRenderer.render_visible_face_counts(
                bm,
                center_tuple,
                radius,
                trans_slots,
                num_views=32 if ray_density >= 12 else 12,
                delta_world=gpu_delta_local,
            )
        except (RuntimeError, OSError) as exc:
            logger.warning("GPUOffScreen occlusion unavailable (%s); using BVH fallback", exc)
            gpu_result = None

        if gpu_result is not None:
            gpu_face_hits, used_res = gpu_result
            visible_face_indices = (
                {int(idx) for idx in np.flatnonzero(gpu_face_hits > 0)} if gpu_face_hits.size > 0 else set()
            )
            dynamic_subpixel_active = (
                gpu_delta_local is not None and used_res < GPUOcclusionRenderer.DEFAULT_MAX_RESOLUTION
            )
            return visible_face_indices, None, gpu_face_hits, False, dynamic_subpixel_active

        bvh_delta_local = gpu_delta_local if gpu_delta_local is not None else 0.05
        bvh_res = cls._compute_bvh_visibility(
            bm,
            islands,
            trans_slots,
            center_tuple,
            radius,
            ray_density,
            bvh_delta_local,
        )
        if bvh_res is None:
            return None
        visible_face_indices, candidate_set, is_high_poly = bvh_res
        return visible_face_indices, candidate_set, None, is_high_poly, False

    @staticmethod
    def _prepare_bmesh_tables(bm: bmesh.types.BMesh) -> int:
        bm.faces.ensure_lookup_table()
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.index_update()
        bm.normal_update()
        return len(bm.faces)

    @staticmethod
    def _delete_culled_and_sanitize(
        bm: bmesh.types.BMesh,
        faces_to_delete: list[bmesh.types.BMVert | bmesh.types.BMEdge | bmesh.types.BMFace],
        effective_mode: str,
    ) -> None:
        bmesh.ops.delete(bm, geom=faces_to_delete, context="FACES")
        bm.faces.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.verts.ensure_lookup_table()
        bm.faces.index_update()
        bm.edges.index_update()
        if effective_mode != "ISLAND_ONLY":
            from .topology_repair import TopologyRepairEngine

            TopologyRepairEngine.fill_small_boundary_holes(bm, max_edges=6)
        MeshSanitizer.execute_tier0_pure_hygiene(bm)

    @staticmethod
    def _compute_gpu_delta_local(obj: bpy.types.Object | None, delta_world: float | None) -> float | None:
        if delta_world is None or not math.isfinite(delta_world) or delta_world <= 0.0:
            return None
        return float(delta_world) / max(get_parent_world_scale(obj))

    @classmethod
    def cull_interior_faces(
        cls,
        obj: bpy.types.Object | None,
        bm: bmesh.types.BMesh | None,
        *,
        ray_density: int = 16,
        evaluate_alpha: bool = True,
        delta_world: float | None = None,
        mode: str = "ISLAND_ONLY",
        min_island_pixels: int = 4,
    ) -> dict[str, int]:
        """Strips interior/occluded faces from BMesh; returns culled face/island counts and GPU flag."""
        if mode not in _VALID_CULL_MODES:
            raise ValueError(f"Invalid occlusion culling mode {mode!r}; expected 'ISLAND_ONLY' or 'FACE_LEVEL'.")
        if not bmesh or not bm or len(bm.faces) == 0:
            return cls._empty_result()
        if _is_rigged_or_skinned(obj):
            logger.debug("Skipping interior/visibility culling on rigged/skinned object '%s'", obj.name if obj else "")
            return cls._empty_result()

        total_initial_faces = cls._prepare_bmesh_tables(bm)
        islands = cls._find_connected_islands(bm)
        if len(islands) <= 1 and mode == "ISLAND_ONLY":
            return cls._empty_result()
        trans_slots = cls._build_transparency_table(obj, evaluate_alpha=evaluate_alpha)
        center, radius = compute_bounding_sphere([v.co for v in bm.verts])
        if radius < 1e-6 or not any(not trans_slots.get(f.material_index, False) for f in bm.faces):
            return cls._empty_result()

        c_xyz = (float(center[0]), float(center[1]), float(center[2]))
        vis_res = cls._evaluate_visibility(
            bm, islands, trans_slots, c_xyz, radius, ray_density, cls._compute_gpu_delta_local(obj, delta_world)
        )
        if vis_res is None:
            return cls._empty_result()
        vis_idx, cand_set, gpu_hits, is_high_poly, dyn_subpixel = vis_res
        eff_mode = "ISLAND_ONLY" if (is_high_poly or dyn_subpixel) else mode
        faces_to_del, culled_islands = cls._select_culled_faces(
            islands,
            vis_idx,
            cand_set,
            gpu_hits,
            effective_mode=eff_mode,
            total_initial_faces=total_initial_faces,
            dynamic_subpixel_active=dyn_subpixel,
            min_island_pixels=max(1, int(min_island_pixels)),
        )
        if not faces_to_del or len(faces_to_del) >= total_initial_faces:
            return {"culled_faces": 0, "culled_islands": 0, "used_gpu_subpixel": 1 if dyn_subpixel else 0}
        cls._delete_culled_and_sanitize(bm, faces_to_del, eff_mode)
        return {
            "culled_faces": len(faces_to_del),
            "culled_islands": culled_islands,
            "used_gpu_subpixel": 1 if dyn_subpixel else 0,
        }

    @staticmethod
    def _compute_island_visibility(
        island: Sequence[bmesh.types.BMFace],
        visible_face_indices: set[int],
        candidate_set: set[int] | None,
        gpu_face_hits: NDArray[np.int64] | None,
        hits_len: int,
        min_island_pixels: int,
    ) -> tuple[float, int] | None:
        """Computes ``(visibility_area_ratio, gpu_pixel_hits)`` for ``island``, or None if un-evaluated."""
        eval_faces = [f for f in island if f.index in candidate_set] if candidate_set is not None else island
        if not eval_faces:
            return None
        total_eval_area = 0.0
        vis_eval_area = 0.0
        for f in eval_faces:
            area = f.calc_area()
            total_eval_area += area
            if f.index in visible_face_indices:
                vis_eval_area += area
        vis_ratio = vis_eval_area / max(1e-9, total_eval_area)
        island_hits = (
            sum(int(gpu_face_hits[f.index]) for f in island if 0 <= f.index < hits_len)
            if gpu_face_hits is not None
            else min_island_pixels
        )
        return vis_ratio, island_hits

    @classmethod
    def _select_culled_faces(
        cls,
        islands: Sequence[Sequence[bmesh.types.BMFace]],
        visible_face_indices: set[int],
        candidate_set: set[int] | None,
        gpu_face_hits: NDArray[np.int64] | None,
        *,
        effective_mode: str,
        total_initial_faces: int,
        dynamic_subpixel_active: bool,
        min_island_pixels: int,
    ) -> tuple[list[bmesh.types.BMVert | bmesh.types.BMEdge | bmesh.types.BMFace], int]:
        """Selects faces/islands to purge via area visibility ratio, GPU pixel hits, and extinction safety."""
        faces_to_delete: list[bmesh.types.BMVert | bmesh.types.BMEdge | bmesh.types.BMFace] = []
        culled_island_ids: set[int] = set()
        hits_len = len(gpu_face_hits) if gpu_face_hits is not None else 0

        for island in islands:
            metrics = cls._compute_island_visibility(
                island,
                visible_face_indices,
                candidate_set,
                gpu_face_hits,
                hits_len,
                min_island_pixels,
            )
            if metrics is None:
                continue
            vis_ratio, island_hits = metrics
            below_pixel_quorum = dynamic_subpixel_active and island_hits < min_island_pixels
            if vis_ratio < 0.02 or below_pixel_quorum:
                faces_to_delete.extend(island)
                culled_island_ids.add(id(island))
            elif effective_mode != "ISLAND_ONLY":
                faces_to_delete.extend(f for f in island if f.index not in visible_face_indices)

        culled_islands_count = len(culled_island_ids)
        if len(faces_to_delete) >= total_initial_faces and len(islands) > 1:
            # Preserve the largest island by surface area so far-LOD sub-pixel culling never empties a mesh
            largest_island = max(islands, key=lambda isl: sum(f.calc_area() for f in isl))
            largest_set = set(largest_island)
            faces_to_delete = [f for f in faces_to_delete if f not in largest_set]
            if id(largest_island) in culled_island_ids:
                culled_islands_count = max(0, culled_islands_count - 1)

        return faces_to_delete, culled_islands_count

    @classmethod
    def _compute_bvh_visibility(
        cls,
        bm: bmesh.types.BMesh,
        islands: Sequence[Sequence[bmesh.types.BMFace]],
        trans_slots: dict[int, bool],
        center: tuple[float, float, float],
        radius: float,
        ray_density: int,
        delta_world: float,
    ) -> tuple[set[int], set[int] | None, bool] | None:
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
        egress_visible = cls._mark_egress_visibility(
            candidate_faces,
            bvh_opaque,
            visible_face_indices,
            num_egress_rays,
            radius,
        )
        visible_face_indices.update(egress_visible)
        candidate_set = {f.index for f in candidate_faces} if is_high_poly else None
        return visible_face_indices, candidate_set, is_high_poly

    @staticmethod
    def _copy_face_to_bmesh(
        temp_bm: bmesh.types.BMesh,
        face: bmesh.types.BMFace,
        vert_map: dict[bmesh.types.BMVert, bmesh.types.BMVert],
    ) -> int | None:
        """Copies ``face`` into ``temp_bm`` reusing mapped vertices, returning its original face index or None."""
        new_verts = []
        for v in face.verts:
            mapped = vert_map.get(v)
            if mapped is None:
                mapped = temp_bm.verts.new(v.co)
                vert_map[v] = mapped
            new_verts.append(mapped)
        if len(new_verts) < 3 or len(set(new_verts)) != len(new_verts) or temp_bm.faces.get(new_verts) is not None:
            return None
        temp_bm.faces.new(new_verts)
        return face.index

    @classmethod
    def _build_opaque_subset_bvh(cls, opaque_faces: Sequence[bmesh.types.BMFace]) -> tuple[BVHTree, list[int]]:
        """Builds an isolated BVHTree over opaque faces while preserving original face indices."""
        temp_bm = bmesh.new()
        try:
            vert_map: dict[bmesh.types.BMVert, bmesh.types.BMVert] = {}
            opaque_face_map: list[int] = []
            for f in opaque_faces:
                orig_idx = cls._copy_face_to_bmesh(temp_bm, f, vert_map)
                if orig_idx is not None:
                    opaque_face_map.append(orig_idx)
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
    ) -> tuple[list[bmesh.types.BMFace], bool]:
        """Selects all faces below threshold, or a bounded per-island sample (min 4 per island) for high-poly."""
        if total_initial_faces <= high_poly_threshold:
            return [f for island in islands for f in island], False

        per_island_cap = max(4, max_sampled_faces // max(1, len(islands)))
        sampled_faces: list[bmesh.types.BMFace] = []
        for island in islands:
            if len(island) <= per_island_cap:
                sampled_faces.extend(island)
                continue
            step = len(island) / per_island_cap
            sampled_faces.extend(island[int(k * step)] for k in range(per_island_cap))
        return sampled_faces, True

    @staticmethod
    def _trace_exterior_ray(
        view_pos: Vector,
        f_idx: int,
        face_center: Vector,
        face_normal: Vector,
        *,
        is_transparent: bool,
        bvh_opaque: BVHTree,
        opaque_face_map: Sequence[int],
        ray_eps: float,
    ) -> int | None:
        """Casts one exterior ray toward ``face_center``, returning the visible face index or None."""
        if not is_transparent and (view_pos - face_center).dot(face_normal) <= 0.0:
            return None
        ray_vec = face_center - view_pos
        dist_to_face = ray_vec.length
        if dist_to_face < 1e-8:
            return None

        hit_loc, _, hit_idx, _ = bvh_opaque.ray_cast(view_pos, ray_vec / dist_to_face)
        if is_transparent:
            if hit_idx is None or hit_loc is None or (hit_loc - view_pos).length >= dist_to_face - ray_eps:
                return f_idx
            return None
        if hit_idx is not None and 0 <= hit_idx < len(opaque_face_map):
            return opaque_face_map[hit_idx]
        return None

    @classmethod
    def _mark_exterior_visibility(
        cls,
        candidate_faces: Sequence[bmesh.types.BMFace],
        viewpoints: Sequence[Vector],
        bvh_opaque: BVHTree,
        opaque_face_map: Sequence[int],
        trans_slots: dict[int, bool],
        delta_world: float,
        radius: float,
    ) -> set[int]:
        """Pass A: Fibonacci exterior raycast visibility with early candidate pruning."""
        visible_face_indices: set[int] = set()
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
                hit_face = cls._trace_exterior_ray(
                    view_pos,
                    f_idx,
                    face_center,
                    face_normal,
                    is_transparent=is_transparent,
                    bvh_opaque=bvh_opaque,
                    opaque_face_map=opaque_face_map,
                    ray_eps=ray_eps,
                )
                if hit_face is not None:
                    visible_face_indices.add(hit_face)

            candidates = [c for c in candidates if c[0] not in visible_face_indices]
            if not candidates:
                break

        return visible_face_indices

    @classmethod
    def _mark_egress_visibility(
        cls,
        candidate_faces: Sequence[bmesh.types.BMFace],
        bvh_opaque: BVHTree,
        visible_face_indices: set[int],
        num_egress_rays: int,
        radius: float,
    ) -> set[int]:
        """Pass B: Stratified hemisphere egress checks returning newly discovered visible face indices."""
        newly_visible: set[int] = set()
        for face in candidate_faces:
            if face.index in visible_face_indices or face.normal.length_squared < 1e-8:
                continue

            c = face.calc_center_median()
            eps = max(1e-6 * radius, min(1e-4 * radius, 0.02 * math.sqrt(max(1e-9, face.calc_area()))))
            normal_offset = face.normal.normalized() * eps
            origin = c + normal_offset
            for r_dir in cls._stratified_hemisphere_dirs(face.normal, num_egress_rays):
                hit_loc, _, hit_idx, _ = bvh_opaque.ray_cast(origin, r_dir)
                if hit_idx is None or hit_loc is None or (hit_loc - origin).length > (2.0 * radius):
                    newly_visible.add(face.index)
                    break
        return newly_visible

    @staticmethod
    def _find_connected_islands(bm: bmesh.types.BMesh) -> list[list[bmesh.types.BMFace]]:
        """Segments BMesh faces into topologically connected islands via shared BMesh BFS helper."""
        return find_connected_face_islands(bm)

    @staticmethod
    def _generate_fibonacci_sphere(center: Vector, radius: float, num_pts: int) -> list[Vector]:
        """Generates uniformly distributed viewpoints on a bounding sphere."""
        if num_pts <= 0:
            return []
        if num_pts == 1:
            return [center + Vector((0.0, 1.0, 0.0)) * radius]
        points: list[Vector] = []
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
    def _stratified_hemisphere_dirs(normal: Vector, count: int) -> list[Vector]:
        """Generates cosine-weighted stratified hemisphere directions oriented along normal."""
        if count <= 0 or normal.length_squared < 1e-8:
            return []
        dirs: list[Vector] = []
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
