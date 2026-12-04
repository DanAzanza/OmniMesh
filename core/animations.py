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
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Protocol, Tuple, cast, runtime_checkable

from .compat import (
    ensure_action_fcurve,
    extract_action_fcurves,
    remove_datablock_safe,
    run_cleanup_step,
    safe_invert_matrix as _safe_invert_matrix,
    set_pose_bone_rotation_mode,
)
from .exceptions import AnimationError


@runtime_checkable
class QuaternionLike(Protocol):
    w: float
    x: float
    y: float
    z: float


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
    def get_deform_bone_names(cls, armature: bpy.types.Object | None) -> List[str]:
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
    def get_action_fcurves(cls, action: bpy.types.Action | None) -> List[bpy.types.FCurve]:
        """Extracts all F-Curves from an Action, supporting legacy Actions and Blender 5.2+ Slotted/Layered Actions."""
        return extract_action_fcurves(action)

    @classmethod
    def create_action_fcurve(
        cls, action: bpy.types.Action | None, data_path: str, index: int, slot_name: str = "ArmatureSlot"
    ) -> bpy.types.FCurve | None:
        """Creates an FCurve on an Action, supporting both legacy Actions and Blender 5.2+ Slotted/Layered Actions."""
        return ensure_action_fcurve(action, data_path=data_path, index=index, slot_name=slot_name)

    @classmethod
    def validate_action_bounds(cls, action: bpy.types.Action | None) -> Dict[str, Any]:
        """Validates keyframe boundaries, subframe quantization, and frame bounds."""
        if not action:
            return {"valid": False, "error": "No action provided."}

        all_fcurves = cls.get_action_fcurves(action)
        fcurves = [fc for fc in all_fcurves if fc and len(fc.keyframe_points) > 0]
        if not fcurves:
            return {"valid": False, "error": "Action has no keyframes."}

        min_frames = []
        max_frames = []
        for fc in fcurves:
            try:
                r = fc.range()
                if math.isfinite(r[0]) and math.isfinite(r[1]):
                    min_frames.append(r[0])
                    max_frames.append(r[1])
            except (RuntimeError, ValueError, AttributeError) as exc:
                raise AnimationError(f"FCurve range extraction failed for action '{action.name}': {exc}.") from exc

        if not min_frames or not max_frames:
            return {"valid": False, "error": "Action has invalid keyframe ranges."}

        start_frame_raw = min(min_frames)
        end_frame_raw = max(max_frames)

        subframe_keys = 0
        total_keys = 0

        for fc in fcurves:
            for kp in fc.keyframe_points:
                total_keys += 1
                if math.isfinite(kp.co.x):
                    if abs(kp.co.x - round(kp.co.x)) > 1e-3:
                        subframe_keys += 1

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
        """
        Detects and quantizes drifted subframe keyframes to exact integer frames.
        Adjusts bezier handles proportionally to preserve curve shapes and tangents.
        Returns the total number of snapped keyframe points.
        """
        if not action:
            return 0

        safe_threshold = (
            max(0.0, float(drift_threshold))
            if isinstance(drift_threshold, (int, float)) and math.isfinite(drift_threshold)
            else 0.5
        )

        all_fcurves = cls.get_action_fcurves(action)
        snapped_count = 0
        for fc in all_fcurves:
            if not fc:
                continue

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

    @staticmethod
    def functional_rdp_reduce(
        points: List[Tuple[float, float]],
        epsilon: float,
    ) -> List[Tuple[float, float]]:
        """
        Ramer-Douglas-Peucker reduction for 1D functional curves (time t -> value v).
        Evaluates vertical interpolation residual error |v_i - v_interp(t_i)| rather than 2D Euclidean distance,
        preventing dimensional mixing errors between frame counts and spatial/quaternion units.
        """
        if len(points) <= 2 or epsilon <= 1e-7:
            return points

        t0, v0 = points[0]
        tn, vn = points[-1]
        dt = tn - t0
        if abs(dt) < 1e-6:
            return [points[0], points[-1]]

        dv = vn - v0
        max_err = 0.0
        idx = 0

        for i in range(1, len(points) - 1):
            ti, vi = points[i]
            v_interp = v0 + ((ti - t0) / dt) * dv
            err = abs(vi - v_interp)
            if err > max_err:
                max_err = err
                idx = i

        if max_err > epsilon:
            left = AnimationRigSanitizer.functional_rdp_reduce(points[: idx + 1], epsilon)
            right = AnimationRigSanitizer.functional_rdp_reduce(points[idx:], epsilon)
            return left[:-1] + right

        return [points[0], points[-1]]

    @staticmethod
    def enforce_quaternion_continuity(
        rot: Quaternion | Sequence[float] | None, prev_rot: Quaternion | Sequence[float] | None
    ) -> Quaternion | Sequence[float] | None:
        """
        Enforces quaternion sign continuity (shortest arc on S^3) between successive frames.
        Flips the quaternion sign if dot(rot, prev_rot) < 0, eliminating 360-degree spin flips.
        """
        if rot is None or prev_rot is None:
            return rot
        if isinstance(rot, QuaternionLike) and isinstance(prev_rot, QuaternionLike):
            w1, x1, y1, z1 = float(rot.w), float(rot.x), float(rot.y), float(rot.z)
            w2, x2, y2, z2 = float(prev_rot.w), float(prev_rot.x), float(prev_rot.y), float(prev_rot.z)
            dot = w1 * w2 + x1 * x2 + y1 * y2 + z1 * z2
            if dot < 0.0:
                if Quaternion:
                    return Quaternion((-w1, -x1, -y1, -z1))
                return (-w1, -x1, -y1, -z1)
        elif (
            isinstance(rot, (tuple, list))
            and isinstance(prev_rot, (tuple, list))
            and len(rot) == 4
            and len(prev_rot) == 4
        ):
            dot = rot[0] * prev_rot[0] + rot[1] * prev_rot[1] + rot[2] * prev_rot[2] + rot[3] * prev_rot[3]
            if dot < 0.0:
                neg_vals = [-x for x in rot]
                return tuple(neg_vals) if isinstance(rot, tuple) else neg_vals
        return rot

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
    ) -> Optional[bpy.types.Action]:
        """Bakes evaluated depsgraph world matrices of all deforming bones into a clean FK Action.

        Eliminates IK constraints, Spline IK, and Copy Transforms for pristine UE5/Unity export.
        Guarantees timeline frame restoration, matrix singularity safety, quaternion sign continuity,
        and optional functional RDP keyframe reduction.
        """
        if not bpy or not context or not source_armature or not action:
            return None

        if source_armature.type != "ARMATURE":
            return None

        scene = context.scene if context else None
        if not scene:
            return None

        deform_bones = cls.get_deform_bone_names(source_armature)
        if not deform_bones:
            return None

        bounds = cls.validate_action_bounds(action)
        if not bounds["valid"]:
            return None

        if not blend_data:
            return None
        bdata_actions = cast("bpy.types.BlendData", blend_data).actions
        if not bdata_actions:
            return None

        # Bind action to armature (preserving original action & pose rotation modes for rollback)
        if not source_armature.animation_data:
            source_armature.animation_data_create()
        orig_action = source_armature.animation_data.action if source_armature.animation_data else None
        if source_armature.animation_data:
            source_armature.animation_data.action = action

        start_f = bounds["start_frame"]
        end_f = bounds["end_frame"]
        step = max(0.01, float(bake_step)) if isinstance(bake_step, (int, float)) and math.isfinite(bake_step) else 1.0

        # Ensure all deform pose bones use Quaternion rotation mode (saving originals)
        orig_rot_modes: list[tuple[bpy.types.PoseBone, str]] = []
        src_pose = source_armature.pose
        if src_pose:
            for b_name in deform_bones:
                pb = src_pose.bones.get(b_name)
                if pb:
                    orig_rot_modes.append((pb, pb.rotation_mode))
                    pb.rotation_mode = "QUATERNION"

        # Create clean target action
        clean_name = cls.sanitize_action_name(f"{action.name}_Baked_Deform")
        baked_action = bdata_actions.new(name=clean_name)

        # Pre-allocate curve channels
        curves: Dict[Tuple[str, str, int], bpy.types.FCurve | None] = {}
        for b_name in deform_bones:
            data_path_loc = f'pose.bones["{b_name}"].location'
            data_path_rot = f'pose.bones["{b_name}"].rotation_quaternion'
            data_path_scale = f'pose.bones["{b_name}"].scale'

            for i in range(3):
                curves[(b_name, "loc", i)] = cls.create_action_fcurve(baked_action, data_path=data_path_loc, index=i)
                curves[(b_name, "scale", i)] = cls.create_action_fcurve(
                    baked_action, data_path=data_path_scale, index=i
                )
            for i in range(4):
                curves[(b_name, "rot", i)] = cls.create_action_fcurve(baked_action, data_path=data_path_rot, index=i)

        orig_frame = scene.frame_current
        orig_subframe = scene.frame_subframe

        # Track previous frame rotations for quaternion sign continuity (prevents 360-degree spin flips)
        prev_rotations: dict[str, Quaternion | Sequence[float] | None] = {}
        bake_succeeded = False

        try:
            # Frame-by-frame Depsgraph Evaluation
            curr_f = float(start_f)
            while curr_f <= float(end_f) + 1e-4:
                scene.frame_set(int(curr_f), subframe=curr_f - int(curr_f))
                depsgraph = context.evaluated_depsgraph_get()
                eval_armature = source_armature.evaluated_get(depsgraph)
                eval_pose = eval_armature.pose
                if not eval_pose:
                    curr_f += step
                    continue

                for b_name in deform_bones:
                    pose_bone = eval_pose.bones.get(b_name)
                    if not pose_bone:
                        continue

                    # Extract true matrix_basis (local channel transform relative to rest pose) with singularity guards
                    if pose_bone.parent:
                        parent_rest_inv = _safe_invert_matrix(pose_bone.parent.bone.matrix_local)
                        rest_local = (
                            parent_rest_inv @ pose_bone.bone.matrix_local if parent_rest_inv else Matrix.Identity(4)
                        )
                        parent_eval_rest = pose_bone.parent.matrix @ rest_local
                        parent_eval_rest_inv = _safe_invert_matrix(parent_eval_rest)
                        matrix_basis = (
                            parent_eval_rest_inv @ pose_bone.matrix if parent_eval_rest_inv else Matrix.Identity(4)
                        )
                    else:
                        root_rest_inv = _safe_invert_matrix(pose_bone.bone.matrix_local)
                        matrix_basis = root_rest_inv @ pose_bone.matrix if root_rest_inv else Matrix.Identity(4)

                    loc, rot, scale = matrix_basis.decompose()

                    # Finite-float and degenerate quaternion sanitization
                    rot_len_sq = rot.w * rot.w + rot.x * rot.x + rot.y * rot.y + rot.z * rot.z
                    if not math.isfinite(rot_len_sq) or rot_len_sq < 1e-8:
                        if Quaternion:
                            rot = Quaternion((1.0, 0.0, 0.0, 0.0))
                    else:
                        rot.normalize()

                    # Enforce quaternion sign continuity (shortest arc on S^3)
                    rot_cont = cls.enforce_quaternion_continuity(rot, prev_rotations.get(b_name))
                    if rot_cont is None:
                        rot_cont = rot
                    prev_rotations[b_name] = (
                        rot_cont.copy()
                        if Quaternion is not None and isinstance(rot_cont, Quaternion)
                        else tuple(cast("Sequence[float]", rot_cont))
                    )

                    # Sanitize location
                    safe_loc = [loc[i] if math.isfinite(loc[i]) else 0.0 for i in range(3)]
                    # Sanitize scale
                    safe_scale = [
                        scale[i] if math.isfinite(scale[i]) and abs(scale[i]) > 1e-6 else 1.0 for i in range(3)
                    ]
                    # Sanitize rotation
                    safe_rot = [
                        rot_cont[i] if math.isfinite(rot_cont[i]) else (1.0 if i == 0 else 0.0) for i in range(4)
                    ]

                    # Add keyframe points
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

                curr_f += step

            # Optional functional Ramer-Douglas-Peucker (RDP) curve reduction
            if keyframe_reduction_tolerance > 0.0:
                for c in curves.values():
                    if not c or len(c.keyframe_points) <= 2:
                        continue
                    raw_pts = [(kp.co[0], kp.co[1]) for kp in c.keyframe_points]
                    reduced_pts = cls.functional_rdp_reduce(raw_pts, keyframe_reduction_tolerance)
                    if len(reduced_pts) < len(raw_pts):
                        while len(c.keyframe_points) > 0:
                            c.keyframe_points.remove(c.keyframe_points[0])
                        for f, v in reduced_pts:
                            c.keyframe_points.insert(f, v)

            # Update all F-Curves to calculate internal indices and tangents
            for c in curves.values():
                if c is not None:
                    try:
                        c.update()
                    except (RuntimeError, ReferenceError, AttributeError) as exc:
                        raise AnimationError(f"F-Curve update failed after bake: {exc}.") from exc
            bake_succeeded = True
        finally:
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

        return baked_action

    @classmethod
    def setup_clean_nla_export(cls, armature: bpy.types.Object | None, baked_action: bpy.types.Action | None) -> bool:
        """Pushes baked action to a pristine solo NLA track for FBX/glTF multi-engine export."""
        if not bpy or not armature or not baked_action:
            return False

        try:
            anim_data = armature.animation_data
            if not anim_data:
                anim_data = armature.animation_data_create()
            if not anim_data:
                return False

            # Clear existing tracks
            for track in list(anim_data.nla_tracks):
                anim_data.nla_tracks.remove(track)

            # Create solo track
            track = anim_data.nla_tracks.new()
            track.name = "NLA_Export_Track"
            track.is_solo = True
            frame_range = baked_action.frame_range
            raw_start = frame_range[0] if (isinstance(frame_range, (list, tuple)) and len(frame_range) > 0) else 1.0
            start_frame = int(round(raw_start)) if math.isfinite(raw_start) else 1
            track.strips.new(baked_action.name, start_frame, baked_action)
            anim_data.action = None  # Ensure NLA evaluation takes precedence

            return True
        except (RuntimeError, AttributeError, TypeError) as exc:
            raise AnimationError(f"Failed to setup clean NLA export on '{armature.name}': {exc}.") from exc
