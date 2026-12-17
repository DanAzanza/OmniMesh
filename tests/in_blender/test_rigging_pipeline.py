"""In-Blender Integration Tests for Skeletal Rigging, Weight Sanitization, and Deform Animation Baking."""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Any, cast
import unittest

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import bpy
    from tests.in_blender.fixtures import create_skinned_mesh, in_blender_sandbox
else:
    try:
        import bpy
        from tests.in_blender.fixtures import create_skinned_mesh, in_blender_sandbox
    except ImportError:
        bpy = None
        create_skinned_mesh = None  # type: ignore
        in_blender_sandbox = None  # type: ignore


class TestRiggingPipeline(unittest.TestCase):
    """Verify skeletal deformation pipelines, weight clamping, bone pruning, and animation baking in live Blender."""

    def setUp(self) -> None:
        if not bpy:
            self.skipTest("Blender bpy runtime not available.")

    def test_weight_sanitizer_normalizes_and_clamps(self) -> None:
        """Verify WeightSanitizer clamps influences to max 4 and normalizes vertex group weights."""
        from core.rigging import WeightSanitizer

        with in_blender_sandbox() as scene:
            if scene is None or bpy is None:
                return
            mesh_obj, _ = create_skinned_mesh("SM_SkinTest")

            # Initially each vertex has 6 weights of 1/6
            res = WeightSanitizer.normalize_and_clamp_weights(mesh_obj, max_influences=4)
            self.assertTrue(res.get("normalized", 0) > 0)

            # Check that vertex weights on any vertex sum to ~1.0 and influences <= 4
            mesh: Any = mesh_obj.data
            for v in mesh.vertices:
                total_w = sum(g.weight for g in v.groups)
                self.assertAlmostEqual(total_w, 1.0, places=3)
                self.assertLessEqual(len(v.groups), 4)

    def test_kinematic_bone_pruning_and_bake_nla(self) -> None:
        """Verify KinematicBonePruner and AnimationRigSanitizer bake deform action and setup clean NLA."""
        from core.animations import AnimationRigSanitizer
        from core.rigging import KinematicBonePruner

        with in_blender_sandbox() as scene:
            if scene is None or bpy is None:
                return
            mesh_obj, arm_obj = create_skinned_mesh("SM_PruneTest")

            # Animate root bone
            arm_obj.animation_data_create()
            assert arm_obj.animation_data is not None
            action = bpy.data.actions.new(name="Action_TestRun")
            arm_obj.animation_data.action = action

            # Insert keyframe on armature
            arm_obj.keyframe_insert(data_path="location", frame=1)
            arm_obj.location.z = 1.0
            arm_obj.keyframe_insert(data_path="location", frame=10)

            # Prune kinematic subtrees for distant tier
            pruned = KinematicBonePruner.prune_kinematic_subtrees(
                lod_obj=mesh_obj,
                armature_obj=arm_obj,
                screen_distance_m=50.0,
                fov_v_rad=math.radians(60.0),
                resolution_y=1080,
                pixel_threshold=1.5,
            )
            self.assertIsInstance(pruned, int)

            # Bake deform animation
            baked = AnimationRigSanitizer.bake_deform_animation(
                context=bpy.context,
                source_armature=arm_obj,
                action=action,
                blend_data=bpy.data,
            )
            self.assertIsNotNone(baked)
            if baked:
                AnimationRigSanitizer.setup_clean_nla_export(arm_obj, baked)
                assert arm_obj.animation_data is not None
                self.assertIsNotNone(arm_obj.animation_data.nla_tracks)

            # Ensure active action is attached to armature for UI operator execution
            assert arm_obj.animation_data is not None
            arm_obj.animation_data.action = action
            bpy.context.view_layer.objects.active = arm_obj
            res = cast(Any, bpy.ops).omnimesh.bake_rig_animation()
            self.assertEqual(res, {"FINISHED"})

    def test_prune_distal_leaf_bone_and_non_unit_start_nla(self) -> None:
        """Verify small distal leaf bones collapse into their parent and NLA strip keeps non-1 start frame."""
        import bmesh
        from core.animations import AnimationRigSanitizer
        from core.rigging import KinematicBonePruner

        with in_blender_sandbox() as scene:
            if scene is None or bpy is None:
                return

            arm_data = bpy.data.armatures.new("DistalTest_ArmData")
            arm_obj = bpy.data.objects.new("DistalTest_Arm", arm_data)
            scene.collection.objects.link(arm_obj)
            bpy.context.view_layer.objects.active = arm_obj
            bpy.ops.object.mode_set(mode="EDIT")
            root_b = arm_data.edit_bones.new("Root")
            root_b.head = (0.0, 0.0, 0.0)
            root_b.tail = (0.0, 0.0, 1.0)
            root_b.use_deform = True
            tip_b = arm_data.edit_bones.new("TinyTip")
            tip_b.head = (0.0, 0.0, 1.0)
            tip_b.tail = (0.0, 0.0, 1.02)
            tip_b.parent = root_b
            tip_b.use_deform = True
            bpy.ops.object.mode_set(mode="OBJECT")

            mesh = bpy.data.meshes.new("DistalMesh_Data")
            bm = bmesh.new()
            bmesh.ops.create_cube(bm, size=1.0)
            bm.to_mesh(mesh)
            bm.free()
            mesh_obj = bpy.data.objects.new("DistalMesh", mesh)
            scene.collection.objects.link(mesh_obj)
            mesh_obj.parent = arm_obj
            vg_root = mesh_obj.vertex_groups.new(name="Root")
            vg_tip = mesh_obj.vertex_groups.new(name="TinyTip")
            # Large sphere on Root, tiny 0.01m cluster on TinyTip -> TinyTip < 1.5px at 50m -> pruned
            for idx in range(len(mesh.vertices)):
                mesh.vertices[idx].co = (0.002 * (idx % 2), 0.002 * ((idx // 2) % 2), 1.0 + 0.002 * (idx // 4))
                if idx < 4:
                    vg_root.add([idx], 1.0, "REPLACE")
                else:
                    vg_tip.add([idx], 1.0, "REPLACE")

            pruned = KinematicBonePruner.prune_kinematic_subtrees(
                mesh_obj, arm_obj, screen_distance_m=50.0, fov_v_rad=math.radians(60.0), resolution_y=1080
            )
            self.assertEqual(pruned, 1)

            # Bake an action starting at frame 5 and ensure solo NLA strip preserves start=5
            act = bpy.data.actions.new("OffsetAction")
            arm_obj.animation_data_create()
            assert arm_obj.animation_data is not None
            arm_obj.animation_data.action = act
            assert arm_obj.pose is not None
            arm_obj.pose.bones["Root"].location = (0.0, 0.0, 0.0)
            arm_obj.pose.bones["Root"].keyframe_insert("location", frame=5)
            arm_obj.pose.bones["Root"].location = (1.0, 0.0, 0.0)
            arm_obj.pose.bones["Root"].keyframe_insert("location", frame=12)

            baked = AnimationRigSanitizer.bake_deform_animation(bpy.context, arm_obj, act, blend_data=bpy.data)
            self.assertIsNotNone(baked)
            assert baked is not None
            self.assertTrue(AnimationRigSanitizer.setup_clean_nla_export(arm_obj, baked))
            nla_tracks = arm_obj.animation_data.nla_tracks
            self.assertEqual(len(nla_tracks), 1)
            self.assertEqual(int(round(nla_tracks[0].strips[0].frame_start)), 5)


if __name__ == "__main__":
    unittest.main()
