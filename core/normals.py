"""
Blender 5.2+ Normal Management Module.
"""

from __future__ import annotations

from collections.abc import Sequence
import logging
import math
from typing import TYPE_CHECKING, cast

import numpy as np

from .compat import Vector, ensure_unique_mesh_data, set_armature_pose_position
from .exceptions import TopologyError

if TYPE_CHECKING:
    import bpy
    from mathutils import Matrix, Vector as MathutilsVector
    from mathutils.kdtree import KDTree
else:
    try:
        import bpy
        from mathutils.kdtree import KDTree
    except ImportError:
        bpy = None
        KDTree = None
    Matrix = None
    MathutilsVector = None

logger = logging.getLogger(__name__)


def _validate_reproject_pair(
    lod_obj: bpy.types.Object | None,
    source_lod0: bpy.types.Object | None,
) -> tuple[bpy.types.Mesh, bpy.types.Mesh] | None:
    """Validates source/target mesh pair and returns ``(src_mesh, tgt_mesh)`` if reprojection is warranted."""
    if not bpy or not source_lod0 or not lod_obj or source_lod0 == lod_obj:
        return None
    if lod_obj.type != "MESH" or source_lod0.type != "MESH":
        return None
    if lod_obj.data is None or source_lod0.data is None:
        return None

    src_mesh = cast("bpy.types.Mesh", source_lod0.data)
    tgt_mesh = cast("bpy.types.Mesh", lod_obj.data)
    if len(src_mesh.vertices) == 0 or len(tgt_mesh.vertices) == 0:
        return None
    if len(src_mesh.polygons) == 0 or len(tgt_mesh.polygons) == 0:
        return None

    # Pure flat-shaded sources without custom normals keep crisp geometric face normals
    if not bool(src_mesh.has_custom_normals) and not NormalManager._has_any_smooth_polygon(src_mesh):
        return None
    return src_mesh, tgt_mesh


def _resolve_armature_data(
    lod_obj: bpy.types.Object,
    source_lod0: bpy.types.Object,
    armature_obj: bpy.types.Object | None,
) -> bpy.types.Armature | None:
    """Resolves a valid Armature datablock from explicit argument or object modifiers/parents."""
    arm = armature_obj or source_lod0.find_armature() or lod_obj.find_armature()
    if arm is None or arm.type != "ARMATURE" or arm.data is None:
        return None
    return cast("bpy.types.Armature", arm.data)


def _compute_source_normal_matrix(src_mat: Matrix | None) -> Matrix | None:
    """Computes world-space inverse-transpose 3x3 normal matrix from ``src_mat``, or None if singular."""
    if src_mat is None:
        return None
    src_rot = src_mat.to_3x3()
    if abs(src_rot.determinant()) <= 1e-9:
        return None
    try:
        return cast("Matrix", src_rot.inverted().transposed())
    except (ValueError, AttributeError, ReferenceError):
        return None


def _build_world_kdtree(
    src_verts: Sequence[bpy.types.MeshVertex],
    src_mat: Matrix | None,
) -> KDTree:
    """Builds a balanced world-space KDTree indexed by source mesh vertex indices."""
    if KDTree is None:
        raise TopologyError("mathutils.kdtree.KDTree is unavailable in the current environment.")
    kd = KDTree(len(src_verts))
    for i, v in enumerate(src_verts):
        world_co = src_mat @ v.co if src_mat is not None else v.co
        kd.insert((float(world_co[0]), float(world_co[1]), float(world_co[2])), i)
    kd.balance()
    return kd


def _transform_normal_to_target_local(
    src_norm: MathutilsVector | Sequence[float],
    src_norm_to_world: Matrix | None,
    tgt_rot: Matrix | None,
) -> object:
    """Transforms a source local normal into target local unit normal, guarding zero-length vectors."""
    v_src = Vector((float(src_norm[0]), float(src_norm[1]), float(src_norm[2])))
    world_norm = src_norm_to_world @ cast("MathutilsVector", v_src) if src_norm_to_world is not None else v_src
    tgt_norm = tgt_rot.transposed() @ cast("MathutilsVector", world_norm) if tgt_rot is not None else world_norm
    vec = Vector((float(tgt_norm[0]), float(tgt_norm[1]), float(tgt_norm[2])))
    if vec.length_squared <= 1e-12:
        return Vector((0.0, 0.0, 1.0))
    return vec.normalized()


class NormalManager:
    _HIGH_POLY_NORMAL_THRESHOLD = 100_000

    @staticmethod
    def ensure_sharp_edge_attribute(mesh: bpy.types.Mesh | None) -> bpy.types.Attribute | None:
        """
        Ensures the 'sharp_edge' boolean edge attribute exists on the mesh datablock,
        required in Blender 5.x for custom normal and auto-smooth shading.
        """
        if not bpy or not mesh or mesh.attributes is None:
            return None
        try:
            sharp_attr = mesh.attributes.get("sharp_edge")
            if sharp_attr is None:
                sharp_attr = mesh.attributes.new(name="sharp_edge", type="BOOLEAN", domain="EDGE")
            return sharp_attr
        except (RuntimeError, ValueError, AttributeError) as exc:
            raise TopologyError(
                f"Failed to create 'sharp_edge' attribute on mesh '{mesh.name}': {exc}. "
                "Verify the mesh datablock is local and editable."
            ) from exc

    @classmethod
    def reproject_custom_split_normals(
        cls,
        lod_obj: bpy.types.Object | None,
        source_lod0: bpy.types.Object | None,
        delta_world: float = 0.1,
        armature_obj: bpy.types.Object | None = None,
        context: bpy.types.Context | None = None,
    ) -> bool:
        """
        Transfers custom split normals from LOD0 source to decimated LOD using Data Transfer modifier
        with POLYINTERP_LNORPROJ loop mapping in Blender 5.2+.
        Falls back to spatial KDTree normal interpolation if modifier transfer fails,
        and temporarily locks any associated armature to REST pose inside a try/finally block.
        """
        if lod_obj is None or source_lod0 is None or _validate_reproject_pair(lod_obj, source_lod0) is None:
            return False

        ensure_unique_mesh_data(lod_obj)
        arm_data = _resolve_armature_data(lod_obj, source_lod0, armature_obj)
        orig_pose_pos = arm_data.pose_position if arm_data is not None else None
        if arm_data is not None:
            set_armature_pose_position(arm_data, "REST")
            if context is not None and context.view_layer is not None:
                context.view_layer.update()

        try:
            return cls._apply_normal_transfer_modifier(lod_obj, source_lod0, delta_world, context)
        finally:
            if arm_data is not None and orig_pose_pos is not None:
                set_armature_pose_position(arm_data, orig_pose_pos)

    @classmethod
    def _create_data_transfer_modifier(
        cls,
        lod_obj: bpy.types.Object,
        source_lod0: bpy.types.Object,
        mod_name: str,
        delta_world: float,
    ) -> bpy.types.DataTransferModifier | None:
        """Creates and configures a DATA_TRANSFER modifier, cleaning it up if configuration fails."""
        if lod_obj.modifiers is None:
            return None
        existing_mod = lod_obj.modifiers.get(mod_name)
        if existing_mod is not None:
            lod_obj.modifiers.remove(existing_mod)

        src_polys = cast("bpy.types.Mesh", source_lod0.data).polygons
        dt_mod = cast("bpy.types.DataTransferModifier", lod_obj.modifiers.new(name=mod_name, type="DATA_TRANSFER"))
        try:
            safe_delta = float(delta_world) if math.isfinite(delta_world) else 0.1
            d = max(1e-4, safe_delta)
            dt_mod.object = source_lod0
            dt_mod.use_loop_data = True
            dt_mod.data_types_loops = {"CUSTOM_NORMAL"}
            dt_mod.loop_mapping = (
                "POLYINTERP_NEAREST" if len(src_polys) > cls._HIGH_POLY_NORMAL_THRESHOLD else "POLYINTERP_LNORPROJ"
            )
            dt_mod.use_max_distance = True
            dt_mod.max_distance = max(2.0 * d, 0.05)
            dt_mod.ray_radius = 0.0
            return dt_mod
        except (RuntimeError, ValueError, AttributeError):
            stale_mod = lod_obj.modifiers.get(mod_name)
            if stale_mod is not None:
                lod_obj.modifiers.remove(stale_mod)
            raise

    @classmethod
    def _apply_normal_transfer_modifier(
        cls,
        lod_obj: bpy.types.Object,
        source_lod0: bpy.types.Object,
        delta_world: float,
        context: bpy.types.Context | None,
    ) -> bool:
        """Applies DATA_TRANSFER custom split normals or falls back to KDTree interpolation."""
        if not bpy:
            return False
        mod_name = "__LOD_NORMAL_TRANSFER__"
        try:
            dt_mod = cls._create_data_transfer_modifier(lod_obj, source_lod0, mod_name, delta_world)
        except (RuntimeError, ValueError, AttributeError) as exc:
            logger.debug("Failed to initialize DATA_TRANSFER modifier: %s", exc)
            return cls._kdtree_normal_transfer_fallback(lod_obj, source_lod0)

        if dt_mod is None:
            return cls._kdtree_normal_transfer_fallback(lod_obj, source_lod0)

        try:
            if context is not None:
                with context.temp_override(active_object=lod_obj, object=lod_obj, selected_objects=[lod_obj]):
                    bpy.ops.object.modifier_move_to_index(modifier=dt_mod.name, index=0)
                    bpy.ops.object.modifier_apply(modifier=dt_mod.name)
            else:
                bpy.ops.object.modifier_apply(modifier=dt_mod.name)
        except (RuntimeError, ValueError, AttributeError) as exc:
            logger.debug("DATA_TRANSFER modifier failed (%s), attempting KDTree normal transfer fallback", exc)
            if lod_obj.modifiers is not None:
                existing = lod_obj.modifiers.get(mod_name)
                if existing is not None:
                    lod_obj.modifiers.remove(existing)
            return cls._kdtree_normal_transfer_fallback(lod_obj, source_lod0)

        lod_data = cast("bpy.types.Mesh | None", lod_obj.data)
        cls._sanitize_transferred_normals(lod_data)
        cls.ensure_sharp_edge_attribute(lod_data)
        if lod_data is not None:
            lod_data.update()
        return True

    @staticmethod
    def _has_any_smooth_polygon(mesh: bpy.types.Mesh) -> bool:
        """Returns True if at least one polygon uses smooth shading."""
        polys = mesh.polygons
        n_polys = len(polys)
        if n_polys == 0:
            return False
        smooth_buf = np.empty(n_polys, dtype=bool)
        polys.foreach_get("use_smooth", smooth_buf)
        return bool(np.any(smooth_buf))

    @staticmethod
    def _sanitize_transferred_normals(mesh: bpy.types.Mesh | None) -> None:
        """Restores flat geometric normals on non-smooth faces and fixes inverted/NaN loops after DATA_TRANSFER."""
        if mesh is None:
            return
        polys = mesh.polygons
        loops = mesh.loops
        n_polys = len(polys)
        n_loops = len(loops)
        if n_polys == 0 or n_loops == 0 or len(mesh.corner_normals) != n_loops:
            return

        ln = np.empty(n_loops * 3, dtype=np.float32)
        mesh.corner_normals.foreach_get("vector", ln)
        ln = ln.reshape(n_loops, 3)

        pn = np.empty(n_polys * 3, dtype=np.float32)
        polys.foreach_get("normal", pn)
        pn = pn.reshape(n_polys, 3)

        smooth = np.empty(n_polys, dtype=bool)
        polys.foreach_get("use_smooth", smooth)

        ltot = np.empty(n_polys, dtype=np.int32)
        polys.foreach_get("loop_total", ltot)

        poly_idx = np.repeat(np.arange(n_polys, dtype=np.int32), ltot)
        if poly_idx.size != n_loops:
            return

        geom_ln = pn[poly_idx]
        invalid_ln = ~np.all(np.isfinite(ln), axis=1)
        dots = np.einsum("ij,ij->i", ln, geom_ln)
        bad_mask = (~smooth[poly_idx]) | invalid_ln | (dots < 0.1)
        if not np.any(bad_mask):
            return

        fixed = ln.copy()
        geom_valid = np.all(np.isfinite(geom_ln), axis=1) & (np.einsum("ij,ij->i", geom_ln, geom_ln) > 1e-8)
        replacement = np.where(geom_valid[:, None], geom_ln, np.array([0.0, 0.0, 1.0], dtype=np.float32))
        fixed[bad_mask] = replacement[bad_mask]
        mesh.normals_split_custom_set(cast("Sequence[Sequence[float]]", fixed))

    @classmethod
    def _kdtree_normal_transfer_fallback(
        cls, lod_obj: bpy.types.Object | None, source_lod0: bpy.types.Object | None
    ) -> bool:
        """Spatial KDTree nearest-vertex surface normal interpolation fallback in world space."""
        if not KDTree or not lod_obj or not source_lod0:
            return False
        if lod_obj.type != "MESH" or source_lod0.type != "MESH":
            return False
        if source_lod0.data is None or lod_obj.data is None:
            return False

        try:
            src_mesh = cast("bpy.types.Mesh", source_lod0.data)
            tgt_mesh = cast("bpy.types.Mesh", lod_obj.data)
            src_verts = src_mesh.vertices
            tgt_loops = tgt_mesh.loops
            tgt_verts = tgt_mesh.vertices
            if len(src_verts) == 0 or len(tgt_loops) == 0:
                return False

            ensure_unique_mesh_data(lod_obj)
            tgt_mesh = cast("bpy.types.Mesh", lod_obj.data)
            tgt_loops = tgt_mesh.loops
            tgt_verts = tgt_mesh.vertices

            src_mat = source_lod0.matrix_world
            tgt_mat = lod_obj.matrix_world
            kd = _build_world_kdtree(cast("Sequence[bpy.types.MeshVertex]", src_verts), src_mat)
            src_norm_to_world = _compute_source_normal_matrix(src_mat)
            tgt_rot = tgt_mat.to_3x3() if tgt_mat is not None else None

            custom_normals = []
            for loop in tgt_loops:
                v_co = tgt_verts[loop.vertex_index].co
                world_tgt_co = tgt_mat @ v_co if tgt_mat is not None else v_co
                _, src_idx, _ = kd.find((float(world_tgt_co[0]), float(world_tgt_co[1]), float(world_tgt_co[2])))
                if src_idx is not None:
                    custom_normals.append(
                        _transform_normal_to_target_local(src_verts[int(src_idx)].normal, src_norm_to_world, tgt_rot)
                    )
                else:
                    custom_normals.append(Vector((0.0, 0.0, 1.0)))

            tgt_mesh.normals_split_custom_set(custom_normals)
            cls.ensure_sharp_edge_attribute(tgt_mesh)
            tgt_mesh.update()
            return True
        except (RuntimeError, ValueError, AttributeError, TypeError) as exc:
            raise TopologyError(
                f"KDTree normal transfer fallback failed on '{lod_obj.name}': {exc}. "
                "Verify both meshes have valid geometry and non-degenerate transforms."
            ) from exc

    @classmethod
    def transfer_boundary_loop_normals_kdtree(
        cls, chunk_obj: bpy.types.Object | None, source_obj: bpy.types.Object | None
    ) -> bool:
        """Transfers custom normals to chunk mesh by world-space KDTree sampling from source."""
        return cls._kdtree_normal_transfer_fallback(chunk_obj, source_obj)
