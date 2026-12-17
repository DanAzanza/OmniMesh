"""
OmniMesh Animation, NLA Track & Kinematic Constraint Baker.
Performs automated evaluated dependency graph matrix baking on deforming hierarchies,
stripping IK controllers, sanitizing timecodes, and isolating root motion for UE5/Unity.
"""

from __future__ import annotations

from collections.abc import Sequence
import logging
import math
import re
from typing import TYPE_CHECKING, NotRequired, Protocol, TypedDict, cast, runtime_checkable

from .compat import (
    ensure_action_fcurve,
    extract_action_fcurves,
    remove_datablock_safe,
    run_cleanup_step,
    safe_invert_matrix as _safe_invert_matrix,
    set_pose_bone_rotation_mode,
)
from .exceptions import AnimationError, DependencyInjectionError


@runtime_checkable
class QuaternionLike(Protocol):
    w: float
    x: float
    y: float
    z: float


class ActionBoundsResult(TypedDict):
    """Typed boundary and subframe-drift summary for an Action."""

    valid: bool
    error: NotRequired[str]
    start_frame: int
    end_frame: int
    start_frame_raw: float
    end_frame_raw: float
    total_keys: int
    subframe_drift_keys: int
    has_subframe_drift: bool


def _invalid_action_bounds(error: str) -> ActionBoundsResult:
    """Builds a typed invalid ActionBoundsResult with zeroed fallback metrics."""
    return {
        "valid": False,
        "error": error,
        "start_frame": 0,
        "end_frame": 0,
        "start_frame_raw": 0.0,
        "end_frame_raw": 0.0,
        "total_keys": 0,
        "subframe_drift_keys": 0,
        "has_subframe_drift": False,
    }


if TYPE_CHECKING:
    import bpy
    from bpy.types import BlendData
    from mathutils import Matrix, Quaternion, Vector
else:
    try:
        import bpy
        from mathutils import Matrix, Quaternion, Vector
    except ImportError:
        bpy = None
        Matrix = None
        Quaternion = None
        Vector = None
    BlendData = object

logger = logging.getLogger(__name__)


def _count_subframe_keys(fcurves: list[bpy.types.FCurve]) -> tuple[int, int]:
    """Counts total keyframe points and subframe-drifted keys across fcurves."""
    total_keys = 0
    subframe_keys = 0
    for fc in fcurves:
        for kp in fc.keyframe_points:
            total_keys += 1
            if math.isfinite(kp.co.x) and abs(kp.co.x - round(kp.co.x)) > 1e-3:
                subframe_keys += 1
    return total_keys, subframe_keys


def _snap_fcurve_keyframes(fc: bpy.types.FCurve, safe_threshold: float) -> int:
    """Quantizes drifted subframe keyframes and shifts bezier handles on one FCurve."""
    snapped_count = 0
    for kp in fc.keyframe_points:
        if not math.isfinite(kp.co.x):
            continue
        raw_x = kp.co.x
        target_x = round(raw_x)
        dx = target_x - raw_x
        if abs(dx) > 1e-4 and abs(dx) <= safe_threshold:
            if math.isfinite(kp.handle_left.x):
                kp.handle_left.x += dx
            if math.isfinite(kp.handle_right.x):
                kp.handle_right.x += dx
            kp.co.x = float(target_x)
            snapped_count += 1
    try:
        fc.update()
    except (RuntimeError, ReferenceError, AttributeError) as exc:
        raise AnimationError(f"FCurve update failed after frame snap: {exc}.") from exc
    return snapped_count


def _sanitize_positive_float(value: object, minimum: float, default: float) -> float:
    """Returns finite non-boolean float clamped to >= minimum."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return default
    return max(minimum, float(value))


class AnimationRigSanitizer:
    """Hardened Animation & Kinematic Rig Baker for Enterprise Game Engine Export."""

    @staticmethod
    def sanitize_action_name(name: str) -> str:
        """Sanitizes action names to conform with strict engine identifiers: ^[A-Za-z0-9_]+$."""
        if not name or not isinstance(name, str):
            return "Anim_Action"
        clean = re.sub(r"[^A-Za-z0-9_]", "_", name).strip("_")
        return clean or "Anim_Action"

    @classmethod
    def get_deform_bone_names(cls, armature: bpy.types.Object | None) -> list[str]:
        """Returns list of bone names marked for mesh deformation (`use_deform == True`)."""
        if armature is None:
            return []
        try:
            if armature.type != "ARMATURE":
                return []
        except AttributeError:
            return []
        arm_data = cast("bpy.types.Armature | None", armature.data)
        if arm_data is None:
            return []
        return [b.name for b in arm_data.bones if b.use_deform]

    @classmethod
    def get_action_fcurves(cls, action: bpy.types.Action | None) -> list[bpy.types.FCurve]:
        """Extracts all F-Curves from an Action, supporting legacy and Blender 5.x Slotted Actions."""
        return extract_action_fcurves(action)

    @classmethod
    def create_action_fcurve(
        cls, action: bpy.types.Action | None, data_path: str, index: int, slot_name: str = "ArmatureSlot"
    ) -> bpy.types.FCurve | None:
        """Creates an FCurve on an Action, supporting both legacy and Blender 5.x Slotted Actions."""
        return ensure_action_fcurve(action, data_path=data_path, index=index, slot_name=slot_name)

    @classmethod
    def validate_action_bounds(cls, action: bpy.types.Action | None) -> ActionBoundsResult:
        """Validates keyframe boundaries, subframe quantization, and frame bounds."""
        if not action:
            return _invalid_action_bounds("No action provided.")

        fcurves = [fc for fc in cls.get_action_fcurves(action) if fc and len(fc.keyframe_points) > 0]
        if not fcurves:
            return _invalid_action_bounds("Action has no keyframes.")

        min_frames: list[float] = []
        max_frames: list[float] = []
        for fc in fcurves:
            try:
                r = fc.range()
                if math.isfinite(r[0]) and math.isfinite(r[1]):
                    min_frames.append(r[0])
                    max_frames.append(r[1])
            except (RuntimeError, ValueError, AttributeError) as exc:
                raise AnimationError(f"FCurve range extraction failed for action '{action.name}': {exc}.") from exc

        if not min_frames or not max_frames:
            return _invalid_action_bounds("Action has invalid keyframe ranges.")

        start_frame_raw = min(min_frames)
        end_frame_raw = max(max_frames)
        total_keys, subframe_keys = _count_subframe_keys(fcurves)
        return {
            "valid": True,
            "start_frame": int(round(start_frame_raw)),
            "end_frame": int(round(end_frame_raw)),
            "start_frame_raw": float(start_frame_raw),
            "end_frame_raw": float(end_frame_raw),
            "total_keys": total_keys,
            "subframe_drift_keys": subframe_keys,
            "has_subframe_drift": subframe_keys > 0,
        }

    @classmethod
    def snap_action_to_integer_frames(cls, action: bpy.types.Action | None, drift_threshold: float = 0.5) -> int:
        """Quantizes drifted subframe keyframes to exact integer frames, preserving tangents."""
        if not action:
            return 0
        safe_threshold = _sanitize_positive_float(drift_threshold, 0.0, 0.5)
        snapped_count = 0
        for fc in cls.get_action_fcurves(action):
            if fc:
                snapped_count += _snap_fcurve_keyframes(fc, safe_threshold)
        return snapped_count

    @staticmethod
    def functional_rdp_reduce(
        points: list[tuple[float, float]],
        epsilon: float,
    ) -> list[tuple[float, float]]:
        """Iterative 1D functional Ramer-Douglas-Peucker reduction (time t -> value v)."""
        n_pts = len(points)
        if n_pts <= 2 or isinstance(epsilon, bool) or not math.isfinite(epsilon) or epsilon <= 1e-7:
            return list(points)

        keep = [False] * n_pts
        keep[0] = True
        keep[-1] = True
        stack: list[tuple[int, int]] = [(0, n_pts - 1)]

        while stack:
            start_idx, end_idx = stack.pop()
            if end_idx - start_idx <= 1:
                continue
            t0, v0 = points[start_idx]
            tn, vn = points[end_idx]
            dt = tn - t0
            if abs(dt) < 1e-6:
                continue

            dv = vn - v0
            max_err = 0.0
            split_idx = start_idx
            for i in range(start_idx + 1, end_idx):
                ti, vi = points[i]
                v_interp = v0 + ((ti - t0) / dt) * dv
                err = abs(vi - v_interp)
                if err > max_err:
                    max_err = err
                    split_idx = i

            if max_err > epsilon:
                keep[split_idx] = True
                stack.append((start_idx, split_idx))
                stack.append((split_idx, end_idx))

        return [pt for pt, flag in zip(points, keep, strict=True) if flag]

    @staticmethod
    def enforce_quaternion_continuity(
        rot: Quaternion | Sequence[float] | None, prev_rot: Quaternion | Sequence[float] | None
    ) -> Quaternion | Sequence[float] | None:
        """Enforces shortest-arc quaternion sign continuity (S^3) between successive frames."""
        if rot is None or prev_rot is None:
            return rot
        if isinstance(rot, QuaternionLike) and isinstance(prev_rot, QuaternionLike):
            w1, x1, y1, z1 = float(rot.w), float(rot.x), float(rot.y), float(rot.z)
            w2, x2, y2, z2 = float(prev_rot.w), float(prev_rot.x), float(prev_rot.y), float(prev_rot.z)
            if w1 * w2 + x1 * x2 + y1 * y2 + z1 * z2 < 0.0:
                neg_q = (-w1, -x1, -y1, -z1)
                return Quaternion(neg_q) if Quaternion else neg_q
            return rot
        if (
            isinstance(rot, (tuple, list))
            and isinstance(prev_rot, (tuple, list))
            and len(rot) == 4
            and len(prev_rot) == 4
        ):
            dot = sum(rot[i] * prev_rot[i] for i in range(4))
            if dot < 0.0:
                neg_vals = [-x for x in rot]
                return tuple(neg_vals) if isinstance(rot, tuple) else neg_vals
        return rot

    @classmethod
    def _allocate_bake_fcurves(
        cls, baked_action: bpy.types.Action, deform_bones: list[str]
    ) -> dict[tuple[str, str, int], bpy.types.FCurve | None]:
        """Pre-allocates location, quaternion rotation, and scale FCurves for all deform bones."""
        curves: dict[tuple[str, str, int], bpy.types.FCurve | None] = {}
        for b_name in deform_bones:
            escaped = b_name.replace("\\", "\\\\").replace('"', '\\"')
            for i in range(3):
                curves[(b_name, "loc", i)] = cls.create_action_fcurve(
                    baked_action, data_path=f'pose.bones["{escaped}"].location', index=i
                )
                curves[(b_name, "scale", i)] = cls.create_action_fcurve(
                    baked_action, data_path=f'pose.bones["{escaped}"].scale', index=i
                )
            for i in range(4):
                curves[(b_name, "rot", i)] = cls.create_action_fcurve(
                    baked_action, data_path=f'pose.bones["{escaped}"].rotation_quaternion', index=i
                )
        return curves

    @staticmethod
    def _compute_pose_bone_basis_matrix(pose_bone: bpy.types.PoseBone) -> Matrix:
        """Computes evaluated local basis matrix relative to parent rest pose with singularity guards."""
        if pose_bone.parent:
            parent_rest_inv = _safe_invert_matrix(pose_bone.parent.bone.matrix_local)
            rest_local = parent_rest_inv @ pose_bone.bone.matrix_local if parent_rest_inv else Matrix.Identity(4)
            parent_eval_rest = pose_bone.parent.matrix @ rest_local
            parent_eval_rest_inv = _safe_invert_matrix(parent_eval_rest)
            return parent_eval_rest_inv @ pose_bone.matrix if parent_eval_rest_inv else Matrix.Identity(4)
        root_rest_inv = _safe_invert_matrix(pose_bone.bone.matrix_local)
        return root_rest_inv @ pose_bone.matrix if root_rest_inv else Matrix.Identity(4)

    @classmethod
    def _sanitize_baked_trs(
        cls,
        matrix_basis: Matrix,
        prev_rot: Quaternion | Sequence[float] | None,
    ) -> tuple[list[float], list[float], list[float], Quaternion | Sequence[float]]:
        """Decomposes matrix_basis into finite TRS channels and enforces quaternion continuity."""
        loc, rot, scale = matrix_basis.decompose()
        rot_len_sq = rot.w * rot.w + rot.x * rot.x + rot.y * rot.y + rot.z * rot.z
        if not math.isfinite(rot_len_sq) or rot_len_sq < 1e-8:
            if Quaternion:
                rot = Quaternion((1.0, 0.0, 0.0, 0.0))
        else:
            rot.normalize()

        rot_cont = cls.enforce_quaternion_continuity(rot, prev_rot) or rot
        saved_rot: Quaternion | Sequence[float] = (
            rot_cont.copy()
            if Quaternion is not None and isinstance(rot_cont, Quaternion)
            else tuple(cast("Sequence[float]", rot_cont))
        )
        safe_loc = [loc[i] if math.isfinite(loc[i]) else 0.0 for i in range(3)]
        safe_scale = [scale[i] if math.isfinite(scale[i]) and abs(scale[i]) > 1e-6 else 1.0 for i in range(3)]
        safe_rot = [rot_cont[i] if math.isfinite(rot_cont[i]) else (1.0 if i == 0 else 0.0) for i in range(4)]
        return safe_loc, safe_rot, safe_scale, saved_rot

    @classmethod
    def _sample_frame_to_curves(
        cls,
        curr_f: float,
        eval_pose: bpy.types.Pose,
        deform_bones: list[str],
        curves: dict[tuple[str, str, int], bpy.types.FCurve | None],
        prev_rotations: dict[str, Quaternion | Sequence[float] | None],
    ) -> None:
        """Samples all deform bone basis transforms at ``curr_f`` into pre-allocated FCurves."""
        for b_name in deform_bones:
            pose_bone = eval_pose.bones.get(b_name)
            if not pose_bone:
                continue
            matrix_basis = cls._compute_pose_bone_basis_matrix(pose_bone)
            safe_loc, safe_rot, safe_scale, saved_rot = cls._sanitize_baked_trs(
                matrix_basis, prev_rotations.get(b_name)
            )
            prev_rotations[b_name] = saved_rot

            for i in range(3):
                c_loc = curves.get((b_name, "loc", i))
                if c_loc is not None:
                    c_loc.keyframe_points.insert(curr_f, safe_loc[i])
                c_scale = curves.get((b_name, "scale", i))
                if c_scale is not None:
                    c_scale.keyframe_points.insert(curr_f, safe_scale[i])
            for i in range(4):
                c_rot = curves.get((b_name, "rot", i))
                if c_rot is not None:
                    c_rot.keyframe_points.insert(curr_f, safe_rot[i])

    @classmethod
    def _reduce_single_fcurve(cls, curve: bpy.types.FCurve, tolerance: float) -> None:
        """Applies iterative functional RDP keyframe reduction to a single FCurve."""
        raw_pts = [(kp.co[0], kp.co[1]) for kp in curve.keyframe_points]
        reduced_pts = cls.functional_rdp_reduce(raw_pts, tolerance)
        if len(reduced_pts) >= len(raw_pts):
            return
        while len(curve.keyframe_points) > 0:
            curve.keyframe_points.remove(curve.keyframe_points[-1])
        for f, v in reduced_pts:
            curve.keyframe_points.insert(f, v)

    @classmethod
    def _apply_rdp_reduction_to_curves(
        cls,
        curves: dict[tuple[str, str, int], bpy.types.FCurve | None],
        tolerance: float,
    ) -> None:
        """Reduces baked keyframes via iterative functional RDP and updates all FCurves."""
        apply_rdp = not isinstance(tolerance, bool) and math.isfinite(tolerance) and tolerance > 0.0
        for c in curves.values():
            if c is None:
                continue
            if apply_rdp and len(c.keyframe_points) > 2:
                cls._reduce_single_fcurve(c, tolerance)
            try:
                c.update()
            except (RuntimeError, ReferenceError, AttributeError) as exc:
                raise AnimationError(f"F-Curve update failed after bake: {exc}.") from exc

    @staticmethod
    def _save_and_set_quaternion_modes(
        source_armature: bpy.types.Object, deform_bones: list[str]
    ) -> list[tuple[bpy.types.PoseBone, str]]:
        """Switches deform pose bones to QUATERNION rotation mode and returns originals."""
        orig_rot_modes: list[tuple[bpy.types.PoseBone, str]] = []
        if not source_armature.pose:
            return orig_rot_modes
        for b_name in deform_bones:
            pb = source_armature.pose.bones.get(b_name)
            if pb:
                orig_rot_modes.append((pb, pb.rotation_mode))
                pb.rotation_mode = "QUATERNION"
        return orig_rot_modes

    @staticmethod
    def _bind_source_action(source_armature: bpy.types.Object, action: bpy.types.Action) -> bpy.types.Action | None:
        """Assigns action to armature animation_data and returns the previous active action."""
        if not source_armature.animation_data:
            source_armature.animation_data_create()
        anim_data = source_armature.animation_data
        orig_action = anim_data.action if anim_data else None
        if anim_data:
            anim_data.action = action
        return orig_action

    @staticmethod
    def _restore_bake_state(
        scene: bpy.types.Scene,
        source_armature: bpy.types.Object,
        orig_action: bpy.types.Action | None,
        orig_rot_modes: list[tuple[bpy.types.PoseBone, str]],
        orig_frame: int,
        orig_subframe: float,
        bdata_actions: object,
        baked_action: bpy.types.Action,
        bake_succeeded: bool,
    ) -> None:
        """Restores armature pose/action/timeline state and unlinks orphaned action on failure."""
        cleanup_warnings: list[str] = []
        if not bake_succeeded and bdata_actions:
            remove_datablock_safe(bdata_actions, baked_action, do_unlink=True, label="orphaned action")
        for pb, orig_mode in orig_rot_modes:
            run_cleanup_step(
                cleanup_warnings,
                "restore_bone_rotation_mode",
                lambda bone=pb, mode=orig_mode: set_pose_bone_rotation_mode(bone, mode),
            )
        if source_armature.animation_data:

            def _restore_action() -> None:
                if source_armature.animation_data is not None:
                    source_armature.animation_data.action = orig_action

            run_cleanup_step(cleanup_warnings, "restore_armature_action", _restore_action)
        if cleanup_warnings:
            logger.debug("Animation bake cleanup notices: %s", "; ".join(cleanup_warnings))
        scene.frame_set(orig_frame, subframe=orig_subframe)

    @classmethod
    def bake_deform_animation(
        cls,
        context: bpy.types.Context | None,
        source_armature: bpy.types.Object | None,
        action: bpy.types.Action | None,
        bake_step: float = 1.0,
        keyframe_reduction_tolerance: float = 0.0,
        *,
        blend_data: BlendData,
    ) -> bpy.types.Action | None:
        """Bakes evaluated depsgraph matrices of deform bones into a clean FK Action."""
        if blend_data is None:
            raise DependencyInjectionError(
                "blend_data must be provided explicitly to AnimationRigSanitizer.bake_deform_animation."
            )
        if not bpy or not context or not source_armature or not action or source_armature.type != "ARMATURE":
            return None
        scene = context.scene
        deform_bones = cls.get_deform_bone_names(source_armature)
        bounds = cls.validate_action_bounds(action)
        bdata_actions = cast("bpy.types.BlendData", blend_data).actions
        if not scene or not deform_bones or not bounds.get("valid") or not bdata_actions:
            return None

        orig_action = cls._bind_source_action(source_armature, action)
        orig_rot_modes = cls._save_and_set_quaternion_modes(source_armature, deform_bones)

        baked_action = bdata_actions.new(name=cls.sanitize_action_name(f"{action.name}_Baked_Deform"))
        curves = cls._allocate_bake_fcurves(baked_action, deform_bones)
        orig_frame, orig_subframe = scene.frame_current, scene.frame_subframe
        start_f, end_f = float(bounds.get("start_frame", 0)), float(bounds.get("end_frame", 0))
        step = _sanitize_positive_float(bake_step, 0.01, 1.0)
        prev_rotations: dict[str, Quaternion | Sequence[float] | None] = {}
        bake_succeeded = False

        try:
            step_idx = 0
            while True:
                curr_f = start_f + step_idx * step
                if curr_f > end_f + 1e-4:
                    break
                step_idx += 1
                frame_int = math.floor(curr_f)
                scene.frame_set(frame_int, subframe=curr_f - frame_int)
                eval_armature = source_armature.evaluated_get(context.evaluated_depsgraph_get())
                if eval_armature.pose:
                    cls._sample_frame_to_curves(curr_f, eval_armature.pose, deform_bones, curves, prev_rotations)

            cls._apply_rdp_reduction_to_curves(curves, keyframe_reduction_tolerance)
            bake_succeeded = True
            return baked_action
        finally:
            cls._restore_bake_state(
                scene,
                source_armature,
                orig_action,
                orig_rot_modes,
                orig_frame,
                orig_subframe,
                bdata_actions,
                baked_action,
                bake_succeeded,
            )

    @classmethod
    def setup_clean_nla_export(cls, armature: bpy.types.Object | None, baked_action: bpy.types.Action | None) -> bool:
        """Pushes baked action to a pristine solo NLA track for FBX/glTF multi-engine export."""
        if not bpy or not armature or not baked_action:
            return False

        try:
            anim_data = armature.animation_data or armature.animation_data_create()
            if not anim_data:
                return False

            for track in list(anim_data.nla_tracks):
                anim_data.nla_tracks.remove(track)

            track = anim_data.nla_tracks.new()
            track.name = "NLA_Export_Track"
            track.is_solo = True
            frame_range = baked_action.frame_range
            raw_start = float(frame_range[0]) if frame_range is not None and len(frame_range) > 0 else 1.0
            start_frame = int(round(raw_start)) if math.isfinite(raw_start) else 1
            track.strips.new(baked_action.name, start_frame, baked_action)
            anim_data.action = None
            return True
        except (RuntimeError, AttributeError, TypeError) as exc:
            raise AnimationError(f"Failed to setup clean NLA export on '{armature.name}': {exc}.") from exc
