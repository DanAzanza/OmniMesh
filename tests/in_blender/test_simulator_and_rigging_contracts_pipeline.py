"""In-Blender Integration Tests for Rigging, LODSimulatorEngine & Side-by-Side Contracts.

Exercises real Armature POSE/REST context management, real vertex-group weight transfers,
nested LayerCollection un-hiding, simulator tick/scrub/reset lifecycle, and real
Side-by-Side pivot empty / shared-parent / solo-flag synchronization.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, cast
import unittest

if TYPE_CHECKING:
    import bmesh
    import bpy
    from mathutils import Vector
    from tests.in_blender.fixtures import in_blender_sandbox
else:
    try:
        import bmesh
        import bpy
        from mathutils import Vector
        from tests.in_blender.fixtures import in_blender_sandbox
    except ImportError:
        bmesh = None
        bpy = None
        Vector = None
        in_blender_sandbox = None  # type: ignore[assignment]

try:
    from core import rigging, simulator
    from ui import side_by_side_ops as sbs_mod
except (ImportError, ValueError):
    from ...core import rigging, simulator
    from ...ui import side_by_side_ops as sbs_mod


def _ensure_coll(
    scene: bpy.types.Scene, name: str, *, parent: bpy.types.Collection | None = None
) -> bpy.types.Collection:
    assert bpy is not None
    coll = cast("bpy.types.Collection | None", bpy.data.collections.get(name))
    if coll is None:
        coll = bpy.data.collections.new(name)
    target = parent if parent is not None else scene.collection
    if coll.name not in {c.name for c in target.children}:
        target.children.link(coll)
    return coll


def _create_cube(
    name: str,
    coll: bpy.types.Collection,
    *,
    size: float = 2.0,
    subdivisions: int = 0,
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> bpy.types.Object:
    assert bpy is not None and bmesh is not None
    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    bm = bmesh.new()
    try:
        bmesh.ops.create_cube(bm, size=size)
        if subdivisions > 0:
            bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=subdivisions, use_grid_fill=True)
        bm.to_mesh(mesh)
    finally:
        bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    coll.objects.link(obj)
    return obj


def _find_layer_collection(
    root_lc: bpy.types.LayerCollection, target: bpy.types.Collection
) -> bpy.types.LayerCollection | None:
    if root_lc.collection == target:
        return root_lc
    for child in root_lc.children:
        found = _find_layer_collection(child, target)
        if found is not None:
            return found
    return None


class TestSimulatorAndRiggingContractsPipeline(unittest.TestCase):
    """Real Blender integration tests for rigging, simulator engine, and Side-by-Side operator."""

    def test_rigging_rest_pose_context_and_transfer_weights_in_blender(self) -> None:
        """Restores Armature POSE mode across exceptions and merges vertex group weights cleanly."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None:
                return

            arm_data = bpy.data.armatures.new("QA_ArmData")
            arm_data.pose_position = "POSE"
            arm_obj = bpy.data.objects.new("QA_Arm", arm_data)
            scene.collection.objects.link(arm_obj)

            with self.assertRaisesRegex(ValueError, "boom"):
                with rigging.armature_rest_pose_context(arm_obj, bpy.context):
                    self.assertEqual(arm_data.pose_position, "REST")
                    raise ValueError("boom")
            self.assertEqual(arm_data.pose_position, "POSE")

            coll = _ensure_coll(scene, "QA_RigColl")
            mesh_obj = _create_cube("QA_Weighted", coll)
            vg_src = mesh_obj.vertex_groups.new(name="Bone_Tip")
            vg_tgt = mesh_obj.vertex_groups.new(name="Bone_Parent")
            vg_src.add([0], 0.4, "REPLACE")
            vg_tgt.add([0], 0.5, "REPLACE")

            rigging.KinematicBonePruner._transfer_weights(mesh_obj, "Bone_Tip", "Bone_Parent")
            self.assertAlmostEqual(vg_tgt.weight(0), 0.9, places=4)
            with self.assertRaises(RuntimeError):
                vg_src.weight(0)

    def test_simulator_indexing_tick_scrub_and_ancestor_unhide_in_blender(self) -> None:
        """Indexes nested LOD collections, un-hides ancestor LayerCollections, ticks, scrubs, and resets."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None or Vector is None:
                return

            parent_coll = _ensure_coll(scene, "QA_SimParent")
            c0 = _ensure_coll(scene, "QA_SimHero_LOD0", parent=parent_coll)
            c1 = _ensure_coll(scene, "QA_SimHero_LOD1", parent=parent_coll)
            o0 = _create_cube("QA_SimHero_Body_LOD0", c0, size=2.0, subdivisions=2)
            o1 = _create_cube("QA_SimHero_Body_LOD1", c1, size=2.0, subdivisions=0)

            view_layer = bpy.context.view_layer
            assert view_layer is not None
            parent_lc = _find_layer_collection(view_layer.layer_collection, parent_coll)
            child_lc = _find_layer_collection(view_layer.layer_collection, c0)
            assert parent_lc is not None and child_lc is not None
            parent_lc.exclude = True
            parent_lc.hide_viewport = True
            child_lc.hide_viewport = True
            c0.hide_viewport = True

            simulator.LODSimulatorEngine._tracked_assets.clear()
            simulator.LODSimulatorEngine._visibility_snapshot.clear()
            try:
                simulator._ensure_collection_visible(c0, view_layer)
                self.assertFalse(parent_lc.exclude)
                self.assertFalse(parent_lc.hide_viewport)
                self.assertFalse(child_lc.hide_viewport)
                self.assertFalse(c0.hide_viewport)

                count = simulator.LODSimulatorEngine.index_scene_assets(scene, blend_data=bpy.data)
                self.assertGreaterEqual(count, 1)
                rec = simulator.LODSimulatorEngine.get_tracked_assets()["QA_SimHero"]
                rec.tier_screen_pcts = [100.0, 30.0]

                # Virtual override selects LOD1
                ups_virt = simulator.LODSimulatorEngine.update_simulation_tick(
                    bpy.context, Vector((0.0, -10.0, 0.0)), math.radians(60.0), True, virtual_override_pct=15.0
                )
                self.assertEqual(ups_virt[0]["current_tier"], 1)
                self.assertTrue(o0.hide_get(view_layer=view_layer))
                self.assertFalse(o1.hide_get(view_layer=view_layer))

                # Close perspective selects LOD0
                ups_persp = simulator.LODSimulatorEngine.update_simulation_tick(
                    bpy.context, Vector((0.0, -2.0, 0.0)), math.radians(60.0), True
                )
                self.assertEqual(ups_persp[0]["current_tier"], 0)

                # Far ortho selects LOD1 with finite distance
                ups_ortho = simulator.LODSimulatorEngine.update_simulation_tick(
                    bpy.context, Vector((0.0, -50.0, 0.0)), 40.0, False
                )
                self.assertEqual(ups_ortho[0]["current_tier"], 1)
                self.assertTrue(math.isfinite(float(ups_ortho[0]["distance_m"])))

                # Distance scrub & reset
                scrub = simulator.LODSimulatorEngine.evaluate_distance_scrub(bpy.context, 25.0, blend_data=bpy.data)
                self.assertEqual(scrub["root_name"], "QA_SimHero")
                simulator.LODSimulatorEngine.reset_distance_scrub(bpy.context, blend_data=bpy.data)
                self.assertEqual(simulator.LODSimulatorEngine._visibility_snapshot, {})

                simulator.LODSimulatorEngine.restore_lod0_only_visibility(bpy.context)
                self.assertFalse(o0.hide_get(view_layer=view_layer))
                self.assertTrue(o1.hide_get(view_layer=view_layer))
            finally:
                simulator.LODSimulatorEngine._tracked_assets.clear()
                simulator.LODSimulatorEngine._visibility_snapshot.clear()

    def test_side_by_side_pivot_nested_child_shared_parent_and_solo_sync_in_blender(self) -> None:
        """Resolves Pivot Empties, skips nested children/shared parents, and syncs solo flags on Side-by-Side."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None:
                return

            c0 = _ensure_coll(scene, "QA_SBS_LOD0")
            c1 = _ensure_coll(scene, "QA_SBS_LOD1")

            pivot_empty = bpy.data.objects.new("QA_SBS_Pivot", None)
            group_empty = bpy.data.objects.new("QA_SBS_Group", None)
            shared_empty = bpy.data.objects.new("QA_Shared_Pivot", None)
            for emp, coll in ((pivot_empty, c1), (group_empty, c1), (shared_empty, c0)):
                coll.objects.link(emp)

            lod0_mesh = _create_cube("QA_SBS_Body_LOD0", c0)
            lod0_shared = _create_cube("QA_SBS_Shared_LOD0", c0)
            lod0_shared.parent = shared_empty

            mesh_a = _create_cube("QA_SBS_A_LOD1", c1)
            mesh_b = _create_cube("QA_SBS_B_LOD1", c1)
            mesh_a.parent = pivot_empty
            mesh_b.parent = pivot_empty
            mesh_c = _create_cube("QA_SBS_C_LOD1", c1)
            mesh_c.parent = group_empty
            lod1_parent = _create_cube("QA_SBS_Shared_LOD1", c1)
            lod1_parent.parent = shared_empty
            lod1_child = _create_cube("QA_SBS_Child_LOD1", c1, size=0.5, location=(1.0, 0.0, 0.0))
            lod1_child.parent = lod1_parent

            existing = {
                0: {"collection_name": c0.name, "meshes": [lod0_mesh, lod0_shared]},
                1: {"collection_name": c1.name, "meshes": [mesh_a, mesh_b, mesh_c, lod1_parent, lod1_child]},
            }
            shared_parents = sbs_mod._collect_shared_parents(existing)
            self.assertIn(shared_empty, shared_parents)
            lod1_set = set(existing[1]["meshes"])

            self.assertIs(sbs_mod._resolve_sbs_transform_target(mesh_a), pivot_empty)
            self.assertIs(sbs_mod._resolve_sbs_transform_target(mesh_c), mesh_c)
            self.assertIs(sbs_mod._resolve_sbs_transform_target(mesh_a, require_stored_orig=True), mesh_a)
            self.assertIsNone(
                sbs_mod._resolve_sbs_transform_target(lod1_child, shared_parents=shared_parents, tier_mesh_set=lod1_set)
            )
            self.assertIs(
                sbs_mod._resolve_sbs_transform_target(
                    lod1_parent, shared_parents=shared_parents, tier_mesh_set=lod1_set
                ),
                lod1_parent,
            )

            # Live Side-by-Side operator roundtrip with solo eye-icon sync
            c_op0 = _ensure_coll(scene, "QA_OpSBS_LOD0")
            c_op1 = _ensure_coll(scene, "QA_OpSBS_LOD1")
            _create_cube("QA_OpSBS_Body_LOD0", c_op0, size=2.0)
            op_pivot = bpy.data.objects.new("QA_OpSBS_Pivot", None)
            c_op1.objects.link(op_pivot)
            op_m1 = _create_cube("QA_OpSBS_Body_LOD1", c_op1, size=2.0)
            op_m1.parent = op_pivot

            props = getattr(scene, "lod_tool", None)
            self.assertIsNotNone(props)
            assert props is not None
            props.lods.clear()
            t0 = props.lods.add()
            t0.name = "LOD0"
            t0.is_soloed = True
            t1 = props.lods.add()
            t1.name = "LOD1"
            t1.is_soloed = False
            props.active_asset = "QA_OpSBS"
            props.is_side_by_side_active = False
            sbs_mod._ACTIVE_SBS_ASSETS.clear()

            ops = cast("Any", bpy.ops).omnimesh
            try:
                self.assertEqual(ops.toggle_side_by_side(), {"FINISHED"})
                self.assertTrue(props.is_side_by_side_active)
                self.assertIn("_om_sbs_orig_x", op_pivot.keys())
                self.assertGreater(op_pivot.location.x, 0.0)
                self.assertFalse(any(t.is_soloed for t in props.lods))

                self.assertEqual(ops.toggle_side_by_side(), {"FINISHED"})
                self.assertFalse(props.is_side_by_side_active)
                self.assertAlmostEqual(op_pivot.location.x, 0.0, places=4)
                self.assertNotIn("_om_sbs_orig_x", op_pivot.keys())
                self.assertTrue(t0.is_soloed)
                self.assertFalse(t1.is_soloed)
                self.assertFalse(c_op0.hide_viewport)
                self.assertTrue(c_op1.hide_viewport)
            finally:
                sbs_mod._ACTIVE_SBS_ASSETS.clear()
