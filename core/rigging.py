"""
Rigging, Weight Sanitization & Kinematic Bone Pruning Engine for LOD Tool.
"""

from __future__ import annotations

from contextlib import contextmanager
import logging
import math
from typing import TYPE_CHECKING, Protocol, Self, TypeVar, cast

from .compat import (
    MatrixLike,
    run_cleanup_step,
    safe_free_bmesh,
    safe_invert_matrix as _safe_invert_matrix,
    set_armature_pose_position,
)
from .exceptions import RiggingError

if TYPE_CHECKING:
    import bmesh
    import bpy
    from mathutils import Vector
else:
    try:
        import bmesh
        import bpy
        from mathutils import Vector
    except ImportError:
        bpy = None
        bmesh = None
        Vector = None

logger = logging.getLogger(__name__)


class _MultipliableMatrixLike(MatrixLike, Protocol):
    """Structural matrix protocol supporting chained `@` multiplication without `Any`."""

    def __matmul__(self, other: Self, /) -> Self: ...


_MM = TypeVar("_MM", bound=_MultipliableMatrixLike)


def _sanitize_int_param(value: object, minimum: int, default: int) -> int:
    """Validates a finite non-boolean numeric integer parameter."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return default
    return max(minimum, int(value))


def _sanitize_float_param(value: object, minimum: float, default: float) -> float:
    """Validates a finite non-boolean numeric float parameter."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return default
    return max(minimum, float(value))


def _filter_valid_raw_weights(weights: dict[int, float]) -> dict[int, float]:
    """Filters finite, non-boolean, non-negative-index, strictly positive deform weights."""
    valid_raw: dict[int, float] = {}
    for idx, w in weights.items():
        if (
            not isinstance(idx, bool)
            and isinstance(idx, int)
            and idx >= 0
            and not isinstance(w, bool)
            and isinstance(w, (int, float))
            and math.isfinite(w)
            and w > 0.0
        ):
            valid_raw[idx] = float(w)
    return valid_raw


def normalize_weights_pure(
    weights: dict[int, float], max_influences: int = 4, micro_epsilon: float = 0.01, anchor_idx: int = 0
) -> dict[int, float]:
    """
    Pure algorithmic weight normalizer testable outside Blender:
    filters invalid entries, prunes below micro_epsilon, clamps to max_influences,
    normalizes strictly to 1.0, and guards singularities with anchor fallback.
    """
    safe_anchor_idx = _sanitize_int_param(anchor_idx, 0, 0)
    if not weights or not isinstance(weights, dict):
        return {safe_anchor_idx: 1.0}

    max_inf = _sanitize_int_param(max_influences, 1, 4)
    safe_epsilon = _sanitize_float_param(micro_epsilon, 0.0, 0.01)

    valid_raw = _filter_valid_raw_weights(weights)
    if not valid_raw:
        return {safe_anchor_idx: 1.0}

    valid = [(idx, w) for idx, w in valid_raw.items() if w >= safe_epsilon]
    if not valid:
        best_idx = max(valid_raw.items(), key=lambda x: x[1])[0]
        return {best_idx: 1.0}

    valid.sort(key=lambda x: x[1], reverse=True)
    clamped = valid[:max_inf]
    weight_sum = sum(w for _, w in clamped)
    if weight_sum < 1e-6 or not math.isfinite(weight_sum):
        return {safe_anchor_idx: 1.0}

    result = {idx: round(w / weight_sum, 6) for idx, w in clamped}
    discrepancy = round(1.0 - sum(result.values()), 6)
    if abs(discrepancy) > 1e-7 and clamped:
        top_idx = clamped[0][0]
        result[top_idx] = max(0.0, min(1.0, round(result[top_idx] + discrepancy, 6)))

    final_sum = sum(result.values())
    if not math.isfinite(final_sum) or final_sum < 1e-6:
        return {safe_anchor_idx: 1.0}
    return result


@contextmanager
def armature_rest_pose_context(armature_obj: bpy.types.Object | None, context: bpy.types.Context | None = None):
    """
    Context manager to safely lock an armature to REST pose during operations
    (decimation, normal transfer, mesh consolidation) and restore the original pose state.
    """
    if not armature_obj or armature_obj.type != "ARMATURE":
        yield
        return
    data = cast("bpy.types.Armature | None", armature_obj.data)
    if not data:
        yield
        return
    orig_pose_pos = data.pose_position

    ctx = context
    vl = ctx.view_layer if ctx else None

    try:
        data.pose_position = "REST"
        if vl:
            vl.update()
    except (RuntimeError, AttributeError, TypeError) as exc:
        raise RiggingError(f"Failed to set armature '{armature_obj.name}' to REST pose: {exc}.") from exc

    try:
        yield
    finally:
        cleanup_warnings: list[str] = []
        arm_data_restore = cast("bpy.types.Armature | None", armature_obj.data)
        if arm_data_restore is not None and orig_pose_pos is not None:

            def _restore_pose() -> None:
                set_armature_pose_position(arm_data_restore, orig_pose_pos)
                if vl:
                    vl.update()

            run_cleanup_step(cleanup_warnings, "restore_armature_pose", _restore_pose)
        if cleanup_warnings:
            logger.debug("Failed to restore armature pose position: %s", "; ".join(cleanup_warnings))


def compute_rest_pose_inverted_matrix(
    armature_world: _MM | None,
    bone_rest_local: _MM | None,
    prop_parent_inverse: _MM | None,
    prop_basis: _MM | None,
    target_mesh_rest_world: _MM | None = None,
) -> _MM | None:
    """
    Computes the World/Local Transform of a static object in the Armature's REST pose:
    M_{S -> M_rest} = M_{M_rest_world}^-1 @ M_{Arm_world} @ M_{B_bone_local} @ M_{S_parent_inv} @ M_{S_basis}.
    """
    if armature_world is None or bone_rest_local is None or prop_parent_inverse is None or prop_basis is None:
        return target_mesh_rest_world or armature_world

    try:
        rest_world = armature_world @ bone_rest_local @ prop_parent_inverse @ prop_basis
    except (ValueError, TypeError, AttributeError) as exc:
        logger.error("Matrix multiplication failed in compute_rest_pose_inverted_matrix: %s", exc)
        return target_mesh_rest_world or armature_world

    if target_mesh_rest_world is None:
        return rest_world

    inverted_target = _safe_invert_matrix(target_mesh_rest_world)
    if inverted_target is None:
        logger.warning("Target mesh rest matrix is singular; returning un-inverted rest transform.")
        return rest_world

    try:
        return inverted_target @ rest_world
    except (ValueError, TypeError, AttributeError) as exc:
        logger.error("Failed to multiply inverted target mesh matrix: %s", exc)
        return rest_world


def _write_vert_weights(dvert: object, cleaned: dict[int, float], vg_count: int) -> None:
    """Replaces vertex deform weights in place from normalized dictionary."""
    dvert_map = cast("dict[int, float]", dvert)
    dvert_map.clear()
    for idx, w in cleaned.items():
        if 0 <= idx < vg_count:
            dvert_map[idx] = w


class WeightSanitizer:
    @staticmethod
    def _resolve_anchor_vg_index(obj: bpy.types.Object, anchor_vg_name: str) -> int:
        """Resolves fallback anchor vertex group index case-insensitively."""
        anchor_vg = obj.vertex_groups.get(anchor_vg_name)
        if not anchor_vg and anchor_vg_name:
            target_lower = anchor_vg_name.lower()
            anchor_vg = next((vg for vg in obj.vertex_groups if vg.name.lower() == target_lower), None)
        if not anchor_vg and len(obj.vertex_groups) > 0:
            anchor_vg = obj.vertex_groups[0]
        return anchor_vg.index if anchor_vg else 0

    @classmethod
    def _normalize_bmesh_weights(
        cls,
        bm: bmesh.types.BMesh,
        obj: bpy.types.Object,
        mesh: bpy.types.Mesh,
        max_influences: int,
        micro_weight_epsilon: float,
        anchor_vg_name: str,
    ) -> tuple[int, int]:
        """Normalizes per-vertex deform weights in BMesh and writes back to mesh."""
        dvert_lay = bm.verts.layers.deform.verify()
        anchor_idx = cls._resolve_anchor_vg_index(obj, anchor_vg_name)
        vg_count = len(obj.vertex_groups)
        normalized_count = 0
        singularities_fixed = 0

        for vert in bm.verts:
            dvert = vert[dvert_lay]
            raw_weights = dict(dvert.items()) if dvert else {}
            sanitized_raw = {k: v for k, v in raw_weights.items() if 0 <= k < vg_count}
            cleaned = normalize_weights_pure(
                sanitized_raw,
                max_influences=max_influences,
                micro_epsilon=micro_weight_epsilon,
                anchor_idx=anchor_idx,
            )
            finite_pos_sum = sum(
                float(v)
                for v in sanitized_raw.values()
                if not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v) and v > 0.0
            )
            if not sanitized_raw or finite_pos_sum < 1e-5:
                singularities_fixed += 1

            if dvert is not None:
                _write_vert_weights(dvert, cleaned, vg_count)
            normalized_count += 1

        bm.to_mesh(mesh)
        mesh.update()
        return normalized_count, singularities_fixed

    @staticmethod
    def _collect_protected_bone_names(obj: bpy.types.Object) -> set[str]:
        """Collects active armature bone names so zero-weight bone groups are preserved."""
        try:
            armature = obj.find_armature()
        except (RuntimeError, AttributeError) as exc:
            raise RiggingError(f"Armature lookup failed on '{obj.name}': {exc}.") from exc
        if not armature and obj.modifiers:
            arm_mods = (cast("bpy.types.ArmatureModifier", m) for m in obj.modifiers if m.type == "ARMATURE")
            armature = next((am.object for am in arm_mods if am.object is not None), None)
        arm_data = cast("bpy.types.Armature | None", armature.data if armature else None)
        return {b.name for b in arm_data.bones} if (arm_data and arm_data.bones) else set()

    @staticmethod
    def _purge_unused_vertex_groups(obj: bpy.types.Object, mesh: bpy.types.Mesh, protected_names: set[str]) -> int:
        """Removes vertex groups neither used by any vertex nor bound to protected armature bones."""
        vg_count = len(obj.vertex_groups)
        used_vg_names = {
            obj.vertex_groups[g.group].name
            for v in mesh.vertices
            for g in v.groups
            if g.weight > 0.0001 and 0 <= g.group < vg_count
        }
        to_purge = [
            vg for vg in list(obj.vertex_groups) if vg.name not in used_vg_names and vg.name not in protected_names
        ]
        purged_count = 0
        for vg in to_purge:
            try:
                obj.vertex_groups.remove(vg)
                purged_count += 1
            except (RuntimeError, ReferenceError, AttributeError) as exc:
                raise RiggingError(f"Failed to remove unused vertex group '{vg.name}': {exc}.") from exc
        return purged_count

    @classmethod
    def normalize_and_clamp_weights(
        cls,
        obj: bpy.types.Object | None,
        max_influences: int = 4,
        micro_weight_epsilon: float = 0.01,
        anchor_vg_name: str = "Root",
    ) -> dict[str, int]:
        """Clamps vertex influences, prunes micro-weights, fixes singularities, and purges dead groups."""
        if not bpy or not bmesh or not obj or obj.type != "MESH":
            return {"normalized": 0, "singularities_fixed": 0, "purged_vgs": 0}
        mesh = cast("bpy.types.Mesh | None", obj.data)
        if not obj.vertex_groups or len(obj.vertex_groups) == 0 or not mesh or len(mesh.vertices) == 0:
            return {"normalized": 0, "singularities_fixed": 0, "purged_vgs": 0}

        bm = bmesh.new()
        try:
            bm.from_mesh(mesh)
            normalized_count, singularities_fixed = cls._normalize_bmesh_weights(
                bm, obj, mesh, max_influences, micro_weight_epsilon, anchor_vg_name
            )
        except (RuntimeError, ValueError, IndexError, ReferenceError, TypeError) as exc:
            logger.error("Weight normalization failed on '%s': %s", obj.name, exc)
            raise RiggingError(f"Weight normalization failed on '{obj.name}': {exc}") from exc
        finally:
            safe_free_bmesh(bm)

        protected_names = cls._collect_protected_bone_names(obj)
        purged_count = cls._purge_unused_vertex_groups(obj, mesh, protected_names)
        return {
            "normalized": normalized_count,
            "singularities_fixed": singularities_fixed,
            "purged_vgs": purged_count,
        }


class KinematicBonePruner:
    @staticmethod
    def _sanitize_prune_params(
        screen_distance_m: float,
        fov_v_rad: float,
        resolution_y: int,
        pixel_threshold: float,
    ) -> tuple[float, float, int, float]:
        """Validates view-dependent pruning thresholds with boolean guards."""
        return (
            _sanitize_float_param(screen_distance_m, 0.001, 10.0),
            _sanitize_float_param(fov_v_rad, 1e-4, math.radians(60.0)),
            _sanitize_int_param(resolution_y, 1, 1080),
            _sanitize_float_param(pixel_threshold, 0.0, 1.5),
        )

    @staticmethod
    def _compute_bounding_radius(assigned_coords: list[Vector]) -> float:
        """Computes world-space bounding sphere radius around assigned vertex centroid."""
        mins_c = [min(float(c[i]) for c in assigned_coords) for i in range(3)]
        maxs_c = [max(float(c[i]) for c in assigned_coords) for i in range(3)]
        center_c = [(mins_c[i] + maxs_c[i]) * 0.5 for i in range(3)]
        radius = max(math.sqrt(sum((float(co[i]) - center_c[i]) ** 2 for i in range(3))) for co in assigned_coords)
        return 0.0 if (not math.isfinite(radius) or radius < 0.0) else radius

    @classmethod
    def _evaluate_and_collapse_bone(
        cls,
        bone: bpy.types.Bone,
        lod_obj: bpy.types.Object,
        vg_map: dict[str, int],
        bone_verts: dict[int, list[Vector]],
        collapsed_bones: set[str],
        params: tuple[float, float, int, float],
    ) -> tuple[bool, int]:
        """Evaluates one leaf bone and collapses it into its parent when below pixel threshold.

        Returns ``(changed_flag, collapsed_weight_count_delta)``.
        """
        if bone.name in collapsed_bones or not bone.parent:
            return False, 0
        if any(c.name not in collapsed_bones for c in bone.children):
            return False, 0

        vg_idx = vg_map.get(bone.name)
        assigned_coords = bone_verts.get(vg_idx, []) if vg_idx is not None else []
        if not assigned_coords:
            collapsed_bones.add(bone.name)
            return True, 0

        safe_dist, safe_fov, safe_res_y, safe_thresh = params
        radius = cls._compute_bounding_radius(assigned_coords)
        screen_px = (2.0 * math.atan(radius / safe_dist) / safe_fov) * safe_res_y
        if screen_px >= safe_thresh:
            return False, 0

        parent_name = bone.parent.name
        cls._transfer_weights(lod_obj, source_name=bone.name, target_name=parent_name)
        parent_vg = lod_obj.vertex_groups.get(parent_name)
        if parent_vg:
            parent_idx = parent_vg.index
            vg_map[parent_name] = parent_idx
            bucket = bone_verts.setdefault(parent_idx, [])
            if vg_idx is not None and vg_idx in bone_verts:
                bucket.extend(bone_verts[vg_idx])
                bone_verts[vg_idx] = []
        collapsed_bones.add(bone.name)
        return True, 1

    @classmethod
    def prune_kinematic_subtrees(
        cls,
        lod_obj: bpy.types.Object | None,
        armature_obj: bpy.types.Object | None,
        screen_distance_m: float,
        fov_v_rad: float,
        resolution_y: int,
        pixel_threshold: float = 1.5,
    ) -> int:
        """Collapses leaf bones whose screen-space bounding sphere is smaller than pixel_threshold."""
        if not bpy or not lod_obj or not armature_obj or lod_obj.type != "MESH":
            return 0
        mesh = cast("bpy.types.Mesh | None", lod_obj.data)
        arm_data = cast("bpy.types.Armature | None", armature_obj.data)
        if not mesh or len(mesh.vertices) == 0 or not arm_data or len(arm_data.bones) == 0:
            return 0

        vg_map = {vg.name: vg.index for vg in lod_obj.vertex_groups}
        m_world = lod_obj.matrix_world
        vert_coords = [m_world @ v.co for v in mesh.vertices] if m_world is not None else [v.co for v in mesh.vertices]
        bone_verts: dict[int, list[Vector]] = {vg_idx: [] for vg_idx in vg_map.values()}
        for v in mesh.vertices:
            for g in v.groups:
                if g.weight > 0.01 and g.group in bone_verts:
                    bone_verts[g.group].append(vert_coords[v.index])

        params = cls._sanitize_prune_params(screen_distance_m, fov_v_rad, resolution_y, pixel_threshold)
        bones = arm_data.bones
        collapsed_bones: set[str] = set()
        total_collapsed = 0
        changed = True
        while changed:
            changed = False
            for bone in bones:
                bone_changed, delta = cls._evaluate_and_collapse_bone(
                    bone, lod_obj, vg_map, bone_verts, collapsed_bones, params
                )
                changed = changed or bone_changed
                total_collapsed += delta
        return total_collapsed

    @staticmethod
    def _transfer_weights(obj: bpy.types.Object, source_name: str, target_name: str):
        if not bpy or not obj or not obj.data:
            return
        src_vg = obj.vertex_groups.get(source_name)
        if not src_vg:
            return

        tgt_vg = obj.vertex_groups.get(target_name)
        if not tgt_vg:
            try:
                tgt_vg = obj.vertex_groups.new(name=target_name)
            except (RuntimeError, AttributeError, ValueError) as exc:
                raise RiggingError(f"Failed to create vertex group '{target_name}': {exc}.") from exc

        src_idx = src_vg.index
        tgt_idx = tgt_vg.index

        mesh = cast("bpy.types.Mesh", obj.data)
        for v in mesh.vertices:
            src_weight = 0.0
            tgt_weight = 0.0
            for g in v.groups:
                if g.group == src_idx:
                    src_weight = g.weight
                elif g.group == tgt_idx:
                    tgt_weight = g.weight

            if src_weight > 0.0:
                combined_weight = min(1.0, max(0.0, tgt_weight + src_weight))
                tgt_vg.add([v.index], combined_weight, "REPLACE")
                src_vg.remove([v.index])
