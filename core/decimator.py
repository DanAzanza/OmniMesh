"""
Decimation and Simplification Engine for OmniMesh.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
import contextlib
import logging
import math
from typing import TYPE_CHECKING, Literal, cast

import numpy as np

from .compat import ensure_unique_mesh_data, run_cleanup_step, safe_free_bmesh
from .exceptions import DecimationError

DecimateDelimit = Literal["NORMAL", "MATERIAL", "SEAM", "SHARP", "UV"]

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import bmesh
    import bpy
else:
    try:
        import bmesh
        import bpy
    except ImportError:
        bpy = None
        bmesh = None

UV_SEAM_EPSILON: float = 1e-4
_VECTORIZED_CURVATURE_VERT_THRESHOLD: int = 2000
_NORMAL_LEN_EPS: float = 1e-6


def _remove_vertex_group_safe(obj: bpy.types.Object | None, group_name: str) -> None:
    """Removes a named vertex group using safe cleanup guards without raising on teardown failure."""
    if not obj or not group_name or obj.vertex_groups is None:
        return
    vg = obj.vertex_groups.get(group_name)
    if vg is None:
        return
    cleanup_warnings: list[str] = []
    run_cleanup_step(
        cleanup_warnings,
        f"remove_vg:{group_name}",
        lambda: obj.vertex_groups.remove(vg),
    )
    if cleanup_warnings:
        logger.debug("Vertex group cleanup warnings: %s", "; ".join(cleanup_warnings))


def _apply_with_object_override(
    context: bpy.types.Context | None,
    obj: bpy.types.Object,
    action: Callable[[], object],
) -> None:
    """Runs an object operator callback under obj's temp_override when context is provided."""
    if context is not None:
        with context.temp_override(active_object=obj, object=obj, selected_objects=[obj]):
            action()
        return
    action()


def _is_structural_boundary_edge(
    edge: bmesh.types.BMEdge,
    *,
    pin_sharp_edges: bool,
    pin_material_borders: bool,
) -> bool:
    """Returns True if an edge is an open boundary, non-manifold junction, sharp/seam, or material border."""
    num_faces = len(edge.link_faces)
    if edge.is_boundary or num_faces != 2:
        return True
    if pin_sharp_edges and (edge.seam or not edge.smooth):
        return True
    if pin_material_borders:
        f1, f2 = edge.link_faces[0], edge.link_faces[1]
        return f1.material_index != f2.material_index
    return False


def _loop_uv_distance(
    lp1: bmesh.types.BMLoop,
    lp2: bmesh.types.BMLoop,
    uv_layer: bmesh.types.BMLayerItem,
) -> float:
    """Computes Euclidean UV delta between two loops on the same vertex and layer."""
    try:
        uv1 = lp1[uv_layer].uv
        uv2 = lp2[uv_layer].uv
        return math.hypot(float(uv1[0] - uv2[0]), float(uv1[1] - uv2[1]))
    except (KeyError, IndexError, AttributeError, TypeError) as exc:
        raise DecimationError(f"UV seam check failed on edge loop: {exc}. Verify UV layer integrity.") from exc


def _edge_has_uv_seam(edge: bmesh.types.BMEdge, uv_layers: list[bmesh.types.BMLayerItem]) -> bool:
    """Returns True if any UV layer diverges across a two-face manifold edge."""
    f1, f2 = edge.link_faces[0], edge.link_faces[1]
    v0, v1 = edge.verts[0], edge.verts[1]
    for uv_layer in uv_layers:
        for vert in (v0, v1):
            lp1 = next((lp for lp in f1.loops if lp.vert == vert), None)
            lp2 = next((lp for lp in f2.loops if lp.vert == vert), None)
            if lp1 is None or lp2 is None:
                continue
            dist = _loop_uv_distance(lp1, lp2, uv_layer)
            if not math.isfinite(dist) or dist > UV_SEAM_EPSILON:
                return True
    return False


def _compute_edge_dihedral_rad(edge: bmesh.types.BMEdge) -> float:
    """Computes the dihedral angle in radians across a two-face manifold edge, or 0.0 otherwise."""
    link_faces = edge.link_faces
    if len(link_faces) != 2:
        return 0.0
    n1 = link_faces[0].normal
    n2 = link_faces[1].normal
    n1_len_sq = float(n1[0] * n1[0] + n1[1] * n1[1] + n1[2] * n1[2])
    n2_len_sq = float(n2[0] * n2[0] + n2[1] * n2[1] + n2[2] * n2[2])
    min_len_sq = _NORMAL_LEN_EPS * _NORMAL_LEN_EPS
    if n1_len_sq <= min_len_sq or n2_len_sq <= min_len_sq:
        return 0.0
    try:
        return float(n1.angle(n2, 0.0))
    except (AttributeError, TypeError):
        dot_val = max(
            -1.0,
            min(1.0, (n1[0] * n2[0] + n1[1] * n2[1] + n1[2] * n2[2]) / math.sqrt(n1_len_sq * n2_len_sq)),
        )
        return math.acos(dot_val)


def _compute_curvature_weights_vectorized(bm: bmesh.types.BMesh, num_verts: int) -> np.ndarray:
    """Computes normalized [0, 1] per-vertex dihedral weights via vectorized NumPy scatter-max."""
    num_faces = len(bm.faces)
    manifold_edges = [e for e in bm.edges if e.is_valid and len(e.link_faces) == 2]
    if num_faces == 0 or not manifold_edges:
        return np.zeros(num_verts, dtype=np.float32)

    face_normals = np.array(
        [(float(f.normal[0]), float(f.normal[1]), float(f.normal[2])) for f in bm.faces],
        dtype=np.float32,
    )
    lengths = np.linalg.norm(face_normals, axis=1, keepdims=True)
    valid_face_mask_global = lengths[:, 0] > _NORMAL_LEN_EPS
    unit_normals = np.zeros_like(face_normals)
    unit_normals[valid_face_mask_global] = face_normals[valid_face_mask_global] / lengths[valid_face_mask_global]

    n_edges = len(manifold_edges)
    f1_idx = np.fromiter((e.link_faces[0].index for e in manifold_edges), dtype=np.int32, count=n_edges)
    f2_idx = np.fromiter((e.link_faces[1].index for e in manifold_edges), dtype=np.int32, count=n_edges)
    v0_idx = np.fromiter((e.verts[0].index for e in manifold_edges), dtype=np.int32, count=n_edges)
    v1_idx = np.fromiter((e.verts[1].index for e in manifold_edges), dtype=np.int32, count=n_edges)

    valid_face_mask = valid_face_mask_global[f1_idx] & valid_face_mask_global[f2_idx]
    dots = np.clip(np.sum(unit_normals[f1_idx] * unit_normals[f2_idx], axis=1), -1.0, 1.0)
    dihedral_angles = np.zeros(n_edges, dtype=np.float32)
    dihedral_angles[valid_face_mask] = np.arccos(dots[valid_face_mask])

    vert_max_angles = np.zeros(num_verts, dtype=np.float32)
    np.maximum.at(vert_max_angles, v0_idx, dihedral_angles)
    np.maximum.at(vert_max_angles, v1_idx, dihedral_angles)
    return np.clip(vert_max_angles / np.float32(math.pi), 0.0, 1.0)


def _compute_curvature_weights_scalar(bm: bmesh.types.BMesh, num_verts: int) -> list[float]:
    """Computes normalized [0, 1] per-vertex dihedral curvature weights in pure BMesh scalar loops."""
    weights = [0.0] * num_verts
    for vert in bm.verts:
        max_dihedral = 0.0
        for edge in vert.link_edges:
            angle = _compute_edge_dihedral_rad(edge)
            if angle > max_dihedral:
                max_dihedral = angle
        weights[vert.index] = min(1.0, max(0.0, max_dihedral / math.pi))
    return weights


def _write_deform_weights(
    bm: bmesh.types.BMesh,
    dvert_lay: bmesh.types.BMLayerItem,
    vg_idx: int,
    weights: list[float] | np.ndarray,
    pinned_vert_indices: set[int],
) -> None:
    """Writes final protection weights (1.0 for pinned verts) into the BMesh deform layer."""
    for vert in bm.verts:
        final_weight = 1.0 if vert.index in pinned_vert_indices else float(weights[vert.index])
        try:
            dvert = vert[dvert_lay]
            dvert[vg_idx] = final_weight
        except (RuntimeError, ValueError, TypeError, KeyError) as exc:
            raise DecimationError(
                f"Deform weight assignment failed for vertex {vert.index}: {exc}. "
                "Verify BMesh deform layers and vertex indices are up to date."
            ) from exc


def _configure_decimate_modifier(
    obj: bpy.types.Object,
    dec_mod: bpy.types.DecimateModifier,
    clamped_ratio: float,
    *,
    delimit: set[DecimateDelimit] | None,
    use_curvature_weight: bool,
    group_name: str,
    vertex_group_factor: float,
) -> None:
    """Configures a QEM Collapse DecimateModifier with optional delimiters and weight protection."""
    dec_mod.decimate_type = "COLLAPSE"
    dec_mod.ratio = clamped_ratio
    dec_mod.use_symmetry = False
    dec_mod.use_collapse_triangulate = True
    if delimit is not None:
        dec_mod.delimit = delimit
    if use_curvature_weight and obj.vertex_groups.get(group_name):
        dec_mod.vertex_group = group_name
        dec_mod.invert_vertex_group = True
        dec_mod.vertex_group_factor = max(0.0, min(1.0, float(vertex_group_factor)))


def _apply_qem_modifier_pipeline(
    obj: bpy.types.Object,
    dec_mod: bpy.types.DecimateModifier,
    clamped_ratio: float,
    context: bpy.types.Context | None,
) -> None:
    """Positions, applies, and validates a configured QEM decimate modifier with DecimationError rollback."""

    def _move_and_apply() -> None:
        if len(obj.modifiers) > 1:
            bpy.ops.object.modifier_move_to_index(modifier=dec_mod.name, index=0)
        bpy.ops.object.modifier_apply(modifier=dec_mod.name)

    try:
        _apply_with_object_override(context, obj, _move_and_apply)
        mesh_data = cast("bpy.types.Mesh | None", obj.data)
        if mesh_data is not None:
            mesh_data.validate()
    except (RuntimeError, ValueError, AttributeError) as exc:
        obj_name = obj.name or "Unnamed"
        if dec_mod.name in obj.modifiers:
            run_cleanup_step([], "remove_failed_decimate", lambda: obj.modifiers.remove(dec_mod))
        raise DecimationError(
            f"Failed applying QEM decimate modifier on '{obj_name}' (target_ratio={clamped_ratio:.4f}): {exc}. "
            "Verify the mesh object has valid geometry and no conflicting active modifiers."
        ) from exc


def _disable_armature_modifiers(obj: bpy.types.Object) -> dict[bpy.types.Modifier, bool]:
    """Temporarily disables Armature modifiers in viewport and returns their prior states."""
    orig_states: dict[bpy.types.Modifier, bool] = {}
    for mod in obj.modifiers:
        if mod.type == "ARMATURE":
            orig_states[mod] = mod.show_viewport
            mod.show_viewport = False
    return orig_states


@contextlib.contextmanager
def temporary_vertex_group(obj: bpy.types.Object | None, group_name: str) -> Iterator[None]:
    """RAII context manager guaranteeing clean removal of temporary vertex groups upon completion."""
    try:
        yield
    finally:
        _remove_vertex_group_safe(obj, group_name)


class MeshDecimator:
    @staticmethod
    def tag_boundaries_and_uv_seams(
        bm: bmesh.types.BMesh | None,
        *,
        pin_uv_seams: bool = True,
        pin_material_borders: bool = True,
        pin_sharp_edges: bool = True,
    ) -> set[int]:
        """Identifies open boundaries, non-manifold junctions, sharp/seam edges, material borders, and UV seams."""
        pinned_vert_indices: set[int] = set()
        if not bm or bm.verts is None or bm.edges is None:
            return pinned_vert_indices

        try:
            bm.verts.ensure_lookup_table()
            bm.edges.ensure_lookup_table()
            bm.faces.ensure_lookup_table()
            bm.verts.index_update()
        except (RuntimeError, ValueError, AttributeError) as exc:
            raise DecimationError(
                f"Failed to initialize BMesh lookup tables for boundary tagging: {exc}. "
                "Verify BMesh geometry is still valid and not freed."
            ) from exc

        uv_layers: list[bmesh.types.BMLayerItem] = []
        if pin_uv_seams and bm.loops is not None and bm.loops.layers is not None and bm.loops.layers.uv is not None:
            uv_layers = list(bm.loops.layers.uv.values())

        for edge in bm.edges:
            if not edge.is_valid:
                continue
            if _is_structural_boundary_edge(
                edge,
                pin_sharp_edges=pin_sharp_edges,
                pin_material_borders=pin_material_borders,
            ):
                for v in edge.verts:
                    pinned_vert_indices.add(v.index)
                continue
            if not uv_layers or len(edge.link_faces) != 2:
                continue
            if edge.verts[0].index in pinned_vert_indices and edge.verts[1].index in pinned_vert_indices:
                continue
            if _edge_has_uv_seam(edge, uv_layers):
                pinned_vert_indices.add(edge.verts[0].index)
                pinned_vert_indices.add(edge.verts[1].index)

        return pinned_vert_indices

    @staticmethod
    def apply_planar_limited_dissolve(
        bm: bmesh.types.BMesh | None,
        angle_limit_rad: float,
        delimit: set[DecimateDelimit] | None = None,
    ) -> None:
        """Executes coplanar face decimation up to angle_limit_rad, preserving seam/sharp/material borders."""
        if not bmesh or not bm or isinstance(angle_limit_rad, bool):
            return
        if not math.isfinite(angle_limit_rad) or angle_limit_rad < 1e-4:
            return
        if bm.faces is None or bm.edges is None:
            return
        if len(bm.faces) <= 1 or len(bm.edges) == 0:
            return

        active_delimit: set[DecimateDelimit] = (
            set(delimit) if delimit is not None else {"SEAM", "SHARP", "MATERIAL", "UV"}
        )

        try:
            bm.verts.ensure_lookup_table()
            bm.edges.ensure_lookup_table()
            bm.faces.ensure_lookup_table()

            bmesh.ops.dissolve_limit(
                bm,
                angle_limit=min(math.radians(89.0), max(1e-4, angle_limit_rad)),
                use_dissolve_boundaries=False,
                delimit=active_delimit,
                edges=bm.edges[:],
                verts=bm.verts[:],
            )

            bm.verts.ensure_lookup_table()
            bm.edges.ensure_lookup_table()
            bm.faces.ensure_lookup_table()
            bm.verts.index_update()
            bm.edges.index_update()
            bm.faces.index_update()
            bm.normal_update()
        except (RuntimeError, ValueError, AttributeError) as exc:
            raise DecimationError(
                f"Planar limited dissolve operation failed: {exc}. "
                "Verify BMesh faces are valid and free of corrupted topology before dissolving."
            ) from exc

    @staticmethod
    def inject_curvature_weights(
        obj: bpy.types.Object | None,
        bm: bmesh.types.BMesh | None,
        pinned_vert_indices: set[int],
        group_name: str = "OmniMesh_Protection",
    ) -> None:
        """Computes maximum dihedral angle per vertex and writes normalized protection weights to deform layer.

        Note: Updates the BMesh deform layer in place; callers operating on a Mesh datablock must flush via
        ``bm.to_mesh(mesh)`` before executing modifier-based QEM decimation.
        """
        if not obj or not bm or bm.verts is None or obj.vertex_groups is None:
            return

        vg = obj.vertex_groups.get(group_name)
        if vg is None:
            vg = obj.vertex_groups.new(name=group_name)

        try:
            bm.verts.index_update()
            bm.edges.index_update()
            bm.faces.index_update()
            bm.verts.ensure_lookup_table()
            bm.edges.ensure_lookup_table()
            bm.faces.ensure_lookup_table()
            bm.normal_update()
        except (RuntimeError, ValueError, AttributeError) as exc:
            raise DecimationError(
                f"Failed to initialize BMesh tables for curvature weights: {exc}. "
                "Ensure BMesh vertices and faces are writable."
            ) from exc

        if bm.verts.layers is None or bm.verts.layers.deform is None:
            return

        num_verts = len(bm.verts)
        if num_verts == 0:
            return

        dvert_lay = bm.verts.layers.deform.verify()
        if num_verts > _VECTORIZED_CURVATURE_VERT_THRESHOLD:
            try:
                weights: list[float] | np.ndarray = _compute_curvature_weights_vectorized(bm, num_verts)
            except (ValueError, TypeError, IndexError) as exc:
                logger.debug("Vectorized curvature fallback to scalar BMesh: %s", exc)
                weights = _compute_curvature_weights_scalar(bm, num_verts)
        else:
            weights = _compute_curvature_weights_scalar(bm, num_verts)

        _write_deform_weights(bm, dvert_lay, vg.index, weights, pinned_vert_indices)

    @staticmethod
    def lock_chunk_boundaries(obj: bpy.types.Object | None, group_name: str = "OMNIMESH_SEAM_LOCKED") -> set[int]:
        """Tags all open boundary vertices into the specified vertex group with weight 1.0."""
        tagged_indices: set[int] = set()
        if not obj or obj.type != "MESH" or not obj.data or obj.vertex_groups is None:
            return tagged_indices

        mesh = cast("bpy.types.Mesh", obj.data)
        if not mesh.edges or not mesh.vertices or bmesh is None:
            return tagged_indices

        _remove_vertex_group_safe(obj, group_name)
        bm = bmesh.new()
        try:
            bm.from_mesh(mesh)
            bm.verts.index_update()
            bm.edges.ensure_lookup_table()
            bm.verts.ensure_lookup_table()
            tagged_indices = {v.index for edge in bm.edges if edge.is_valid and edge.is_boundary for v in edge.verts}
        except (RuntimeError, ValueError, AttributeError) as exc:
            raise DecimationError(
                f"Failed scanning chunk boundaries on '{obj.name}': {exc}. "
                "Verify mesh geometry is readable before locking boundary vertices."
            ) from exc
        finally:
            safe_free_bmesh(bm)

        if tagged_indices:
            vg = obj.vertex_groups.new(name=group_name)
            vg.add(sorted(tagged_indices), 1.0, "REPLACE")

        return tagged_indices

    @staticmethod
    def execute_decimate_qem(
        obj: bpy.types.Object | None,
        target_ratio: float,
        *,
        use_curvature_weight: bool = True,
        group_name: str = "OmniMesh_Protection",
        vertex_group_factor: float = 0.5,
        cleanup_group: bool = True,
        delimit: set[DecimateDelimit] | None = None,
        context: bpy.types.Context | None = None,
    ) -> None:
        """Applies QEM edge-collapse decimation using a temporary Collapse Decimate modifier."""
        if not obj or obj.type != "MESH":
            return
        if isinstance(target_ratio, bool) or not math.isfinite(target_ratio):
            raise DecimationError(
                f"Invalid non-finite target_ratio={target_ratio!r} on '{obj.name or 'Unnamed'}'. "
                "Provide a finite ratio within [0.001, 1.0]."
            )

        clamped_ratio = max(0.001, min(1.0, float(target_ratio)))
        if clamped_ratio >= 0.999:
            if cleanup_group:
                _remove_vertex_group_safe(obj, group_name)
            return
        if not bpy:
            return

        ensure_unique_mesh_data(obj)
        dec_mod = cast("bpy.types.DecimateModifier", obj.modifiers.new(name="OmniMesh_Decimate", type="DECIMATE"))
        orig_armature_states: dict[bpy.types.Modifier, bool] = {}
        try:
            _configure_decimate_modifier(
                obj,
                dec_mod,
                clamped_ratio,
                delimit=delimit,
                use_curvature_weight=use_curvature_weight,
                group_name=group_name,
                vertex_group_factor=vertex_group_factor,
            )
            orig_armature_states = _disable_armature_modifiers(obj)
            _apply_qem_modifier_pipeline(obj, dec_mod, clamped_ratio, context)
        finally:
            restore_warnings: list[str] = []
            for mod, orig_state in orig_armature_states.items():
                run_cleanup_step(
                    restore_warnings,
                    "armature_show_viewport",
                    lambda m=mod, s=orig_state: setattr(m, "show_viewport", s),
                )
            if restore_warnings:
                logger.debug("Restoring armature show_viewport warnings: %s", "; ".join(restore_warnings))
            if cleanup_group:
                _remove_vertex_group_safe(obj, group_name)

    @staticmethod
    def reset_shape_keys_to_basis(obj: bpy.types.Object | None) -> None:
        """Resets all shape key evaluation values to 0.0 (neutral Basis pose)."""
        mesh_data = cast("bpy.types.Mesh | None", obj.data) if obj else None
        shape_keys = mesh_data.shape_keys if mesh_data else None
        if not obj or not shape_keys:
            return

        key_blocks = shape_keys.key_blocks or []
        reset_errors = 0
        for kb in key_blocks:
            try:
                kb.value = 0.0
            except (TypeError, ValueError, AttributeError) as exc:
                reset_errors += 1
                logger.debug("Failed resetting shape key value: %s", exc)
        if reset_errors > 0:
            logger.warning("Failed resetting %d shape key block(s) to basis", reset_errors)

    @classmethod
    def purge_all_shape_keys(cls, obj: bpy.types.Object | None, context: bpy.types.Context | None = None) -> None:
        """Purges all shape keys after isolating shared mesh data and resetting keys to Basis."""
        mesh_data = cast("bpy.types.Mesh | None", obj.data) if obj else None
        if not obj or not mesh_data or not mesh_data.shape_keys or not bpy:
            return

        ensure_unique_mesh_data(obj)
        cls.reset_shape_keys_to_basis(obj)
        unique_mesh = cast("bpy.types.Mesh | None", obj.data)

        def _clear_keys() -> None:
            obj.shape_key_clear()
            if unique_mesh is not None and unique_mesh.shape_keys is not None:
                bpy.ops.object.shape_key_remove(all=True)

        try:
            _apply_with_object_override(context, obj, _clear_keys)
        except (RuntimeError, AttributeError, TypeError) as exc:
            raise DecimationError(
                f"Failed purging shape keys on '{obj.name}': {exc}. "
                "Verify the mesh datablock is local and unlocked before purging shape keys."
            ) from exc
