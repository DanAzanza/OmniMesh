"""
In-Blender Integration Tests for Viewport Camera Parameter Extraction and Real-time LOD Simulation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import unittest

if TYPE_CHECKING:
    import bpy
    from core.simulator import LODSimulatorEngine, extract_viewport_camera_params
    from tests.in_blender.fixtures import create_hierarchy_fixture, in_blender_sandbox
else:
    try:
        import bpy
        from core.simulator import LODSimulatorEngine, extract_viewport_camera_params
        from tests.in_blender.fixtures import create_hierarchy_fixture, in_blender_sandbox
    except ImportError:
        bpy = None
        LODSimulatorEngine = None  # type: ignore
        extract_viewport_camera_params = None  # type: ignore
        create_hierarchy_fixture = None  # type: ignore
        in_blender_sandbox = None  # type: ignore


class TestSimulatorPipeline(unittest.TestCase):
    """Verify scene indexing, camera distance tracking, and LOD tier visibility switching."""

    def setUp(self) -> None:
        if not bpy:
            self.skipTest("Blender bpy runtime not available.")
        LODSimulatorEngine._tracked_assets.clear()

    def tearDown(self) -> None:
        LODSimulatorEngine._tracked_assets.clear()

    def test_simulator_index_scene_assets(self) -> None:
        """Verify LODSimulatorEngine indexes sibling collections accurately."""
        with in_blender_sandbox() as scene:
            if scene is None:
                return
            mesh_objs = create_hierarchy_fixture("SM_SimAsset")
            for obj in mesh_objs:
                obj.select_set(True)
            bpy.context.view_layer.objects.active = mesh_objs[0]

            props: Any = getattr(scene, "lod_tool", None)
            if props:
                props.export_base_name = "SM_SimAsset"

            cast(Any, bpy.ops).omnimesh.analyze_and_configure()
            cast(Any, bpy.ops).omnimesh.generate_all()

            # Index scene assets
            tracked_count = LODSimulatorEngine.index_scene_assets(scene, blend_data=bpy.context.blend_data)
            self.assertEqual(tracked_count, 1, "Must index exactly 1 asset hierarchy.")

            tracked = LODSimulatorEngine.get_tracked_assets()
            self.assertIn("SM_SimAsset", tracked)
            record = tracked["SM_SimAsset"]
            self.assertEqual(len(record.tier_objects), len(props.lods) if props else 0)

    def test_extract_viewport_camera_params(self) -> None:
        """Verify extract_viewport_camera_params returns safe camera parameters in all view modes."""
        with in_blender_sandbox() as scene:
            if scene is None:
                return
            # Create a scene camera
            cam_data = bpy.data.cameras.new("TestCamera")
            cam_obj = bpy.data.objects.new("TestCamera", cam_data)
            scene.collection.objects.link(cam_obj)
            cam_obj.location = (0.0, -10.0, 2.0)
            scene.camera = cam_obj

            cam_pos, fov_v_rad, is_perspective = extract_viewport_camera_params(None, None, None, scene)
            self.assertIsNotNone(cam_pos)
            self.assertGreater(fov_v_rad, 0.0)
            self.assertTrue(is_perspective)

    def test_side_by_side_with_auto_asset_and_lod0_restore(self) -> None:
        """Verify side-by-side works with default active_asset='AUTO' and restores alignment and visibility."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None:
                return
            mesh_objs = create_hierarchy_fixture("SM_SbsAsset")
            for obj in mesh_objs:
                obj.select_set(True)
            bpy.context.view_layer.objects.active = mesh_objs[0]

            props: Any = getattr(scene, "lod_tool", None)
            if props is None:
                return
            props.export_base_name = "SM_SbsAsset"
            props.active_asset = "AUTO"

            ops: Any = cast(Any, bpy.ops).omnimesh
            self.assertEqual(ops.analyze_and_configure(), {"FINISHED"})
            self.assertEqual(ops.generate_all(), {"FINISHED"})

            lod1_coll = bpy.data.collections.get("SM_SbsAsset_LOD1")
            self.assertIsNotNone(lod1_coll)
            if lod1_coll is None:
                return
            lod1_obj = next(o for o in list(cast(Any, lod1_coll.objects)) if o.type == "MESH")
            orig_x = float(lod1_obj.matrix_world.translation.x)

            # Activate Side-by-Side
            self.assertEqual(ops.toggle_side_by_side(), {"FINISHED"})
            self.assertTrue(props.is_side_by_side_active)
            bpy.context.view_layer.update()
            self.assertGreater(float(lod1_obj.matrix_world.translation.x), orig_x)
            self.assertFalse(lod1_obj.hide_get())
            self.assertFalse(lod1_coll.hide_viewport)

            # Reset Side-by-Side
            self.assertEqual(ops.toggle_side_by_side(), {"FINISHED"})
            self.assertFalse(props.is_side_by_side_active)
            bpy.context.view_layer.update()
            self.assertAlmostEqual(float(lod1_obj.matrix_world.translation.x), orig_x, places=4)
            self.assertTrue(lod1_obj.hide_get())
            self.assertTrue(lod1_coll.hide_viewport)

    def test_simulator_indexes_lod0_suffix_and_restores_lod0_only(self) -> None:
        """Verify simulator indexes {Asset}_LOD0 collections and restore_lod0_only_visibility hides LOD1+."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None:
                return
            import bmesh

            c0 = bpy.data.collections.new("SM_SplitRoot_LOD0")
            c1 = bpy.data.collections.new("SM_SplitRoot_LOD1")
            scene.collection.children.link(c0)
            scene.collection.children.link(c1)

            def _make_box(name: str, coll: Any) -> Any:
                m = bpy.data.meshes.new(f"{name}_Mesh")
                bm = bmesh.new()
                bmesh.ops.create_cube(bm, size=2.0)
                bm.to_mesh(m)
                bm.free()
                o = bpy.data.objects.new(name, m)
                coll.objects.link(o)
                return o

            o0 = _make_box("SM_SplitRoot_LOD0", c0)
            o1 = _make_box("SM_SplitRoot_LOD1", c1)
            c1.hide_viewport = True

            count = LODSimulatorEngine.index_scene_assets(scene, blend_data=bpy.data)
            self.assertEqual(count, 1)
            self.assertIn("SM_SplitRoot", LODSimulatorEngine.get_tracked_assets())

            # Far tick switches to LOD1 and unhides LOD1 collection
            LODSimulatorEngine.update_simulation_tick(
                bpy.context, cam_pos=(0.0, -500.0, 0.0), fov_v_rad=1.0, is_perspective=True
            )
            self.assertFalse(c1.hide_viewport)
            self.assertTrue(o0.hide_get())
            self.assertFalse(o1.hide_get())

            # Stopping restores LOD0-only visibility
            LODSimulatorEngine.restore_lod0_only_visibility(bpy.context)
            self.assertFalse(o0.hide_get())
            self.assertTrue(o1.hide_get())

    def test_side_by_side_rotated_scaled_skel_and_nested_meshes(self) -> None:
        """Verify Side-by-Side shifts all meshes uniformly along world X despite rotated/scaled parents and nesting."""
        import math
        import bmesh
        from mathutils import Quaternion, Vector

        with in_blender_sandbox() as scene:
            if scene is None or bpy is None:
                return
            c0 = bpy.data.collections.new("SM_PlaneSbs_LOD0")
            c1 = bpy.data.collections.new("SM_PlaneSbs_LOD1")
            scene.collection.children.link(c0)
            scene.collection.children.link(c1)

            skel_door = bpy.data.objects.new("skel_Door_L", None)
            skel_door.location = Vector((0.15, -1.7, -0.6))
            skel_door.scale = Vector((0.85, 0.85, 0.85))
            skel_door.rotation_mode = "QUATERNION"
            skel_door.rotation_quaternion = Quaternion((0.0, 1.0, 0.0), math.radians(90.0))
            scene.collection.objects.link(skel_door)

            skel_gear = bpy.data.objects.new("skel_Gear", None)
            skel_gear.location = Vector((-2.0, 0.3, -0.4))
            skel_gear.scale = Vector((0.85, 0.85, 0.85))
            scene.collection.objects.link(skel_gear)

            skel_tire = bpy.data.objects.new("skel_Tire", None)
            skel_tire.parent = skel_gear
            skel_tire.rotation_mode = "QUATERNION"
            skel_tire.rotation_quaternion = Quaternion((1.0, 0.0, 0.0), math.radians(45.0))
            scene.collection.objects.link(skel_tire)

            def _make_part(name: str, coll: Any, loc: tuple[float, float, float], parent: Any = None) -> Any:
                m = bpy.data.meshes.new(f"{name}_Mesh")
                bm = bmesh.new()
                bmesh.ops.create_cube(bm, size=1.0)
                bm.to_mesh(m)
                bm.free()
                o = bpy.data.objects.new(name, m)
                o.parent = parent
                o.location = Vector(loc)
                coll.objects.link(o)
                return o

            lod0_parts = [
                _make_part("Fuselage", c0, (0.0, 0.0, 0.0)),
                _make_part("Wing_L", c0, (4.5, 0.0, 0.0)),
                _make_part("Wing_R", c0, (-4.5, 0.0, 0.0)),
                _make_part("Door_L", c0, (0.1, 0.2, 0.3), skel_door),
                _make_part("Tire", c0, (0.05, 0.1, -0.2), skel_tire),
            ]
            lod0_parent_m = _make_part("ParentMesh", c0, (0.0, 1.0, 0.0))
            lod0_child_m = _make_part("ChildMesh", c0, (0.0, 0.5, 0.0), lod0_parent_m)
            lod0_parts.extend([lod0_parent_m, lod0_child_m])

            lod1_parent_m = _make_part("ParentMesh_LOD1", c1, (0.0, 1.0, 0.0))
            lod1_child_m = _make_part("ChildMesh_LOD1", c1, (0.0, 0.5, 0.0), lod1_parent_m)
            lod1_parts = [
                _make_part("Fuselage_LOD1", c1, (0.0, 0.0, 0.0)),
                _make_part("Wing_L_LOD1", c1, (4.5, 0.0, 0.0)),
                _make_part("Wing_R_LOD1", c1, (-4.5, 0.0, 0.0)),
                _make_part("Door_L_LOD1", c1, (0.1, 0.2, 0.3), skel_door),
                _make_part("Tire_LOD1", c1, (0.05, 0.1, -0.2), skel_tire),
                lod1_parent_m,
                lod1_child_m,
            ]
            bpy.context.view_layer.update()
            orig_mw = {o.name: o.matrix_world.copy() for o in lod1_parts}

            for o in lod1_parts:
                o.hide_set(True)
            c1.hide_viewport = True

            props: Any = getattr(scene, "lod_tool", None)
            props.active_asset = "SM_PlaneSbs"
            ops: Any = cast(Any, bpy.ops).omnimesh

            # 1. Activate Side-by-Side
            self.assertEqual(ops.toggle_side_by_side(), {"FINISHED"})
            self.assertTrue(props.is_side_by_side_active)
            bpy.context.view_layer.update()

            shifts = [o.matrix_world.translation - orig_mw[o.name].translation for o in lod1_parts]
            expected_dx = shifts[0].x
            self.assertGreater(expected_dx, 10.0)
            for o, delta in zip(lod1_parts, shifts, strict=True):
                self.assertAlmostEqual(delta.x, expected_dx, places=3, msg=f"X shift mismatch on {o.name}")
                self.assertAlmostEqual(delta.y, 0.0, places=3, msg=f"Y drift on {o.name}")
                self.assertAlmostEqual(delta.z, 0.0, places=3, msg=f"Z drift on {o.name}")

            # Verify no X-AABB overlap between LOD0 and LOD1
            lod0_max_x = max((o.matrix_world @ Vector(b)).x for o in lod0_parts for b in o.bound_box)
            lod1_min_x = min((o.matrix_world @ Vector(b)).x for o in lod1_parts for b in o.bound_box)
            self.assertGreater(lod1_min_x, lod0_max_x)

            # 2. Reset Side-by-Side
            self.assertEqual(ops.toggle_side_by_side(), {"FINISHED"})
            self.assertFalse(props.is_side_by_side_active)
            bpy.context.view_layer.update()

            for o in lod1_parts:
                for row in range(4):
                    for col in range(4):
                        self.assertAlmostEqual(o.matrix_world[row][col], orig_mw[o.name][row][col], places=4)
                for key in ("_om_sbs_orig_x", "_om_sbs_orig_y", "_om_sbs_orig_z"):
                    self.assertNotIn(key, o)
                self.assertTrue(o.hide_get())
            self.assertTrue(c1.hide_viewport)


if __name__ == "__main__":
    unittest.main()
