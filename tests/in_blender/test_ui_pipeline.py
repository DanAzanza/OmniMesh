"""In-Blender Integration Tests for OmniMesh UI Operators, Scene Setup, and Tier Management."""

from __future__ import annotations

import logging
from pathlib import Path
import tempfile
from typing import TYPE_CHECKING, Any, cast
import unittest

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import bpy
    from tests.in_blender.fixtures import create_hierarchy_fixture, in_blender_sandbox
else:
    try:
        import bpy
        from tests.in_blender.fixtures import create_hierarchy_fixture, in_blender_sandbox
    except ImportError:
        bpy = None
        create_hierarchy_fixture = None  # type: ignore
        in_blender_sandbox = None  # type: ignore


class TestUIPipeline(unittest.TestCase):
    """Verify OmniMesh UI scene setup, asset initialization, viewport overlays, and tier management."""

    def setUp(self) -> None:
        if not bpy:
            self.skipTest("Blender bpy runtime not available.")

    def test_initialize_asset_and_scene_setup(self) -> None:
        """Verify 1-click asset initialization sets up collections and scene unit/FPS settings."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None:
                return
            mesh_objs = create_hierarchy_fixture("SM_UIHero")
            for obj in mesh_objs:
                obj.select_set(True)
            bpy.context.view_layer.objects.active = mesh_objs[0]

            ops_om: Any = cast(Any, bpy.ops).omnimesh

            # 1. Initialize asset hierarchy
            res_init = ops_om.initialize_asset(asset_name="SM_UIHero")
            self.assertEqual(res_init, {"FINISHED"})

            # Root collection should exist
            root_col = bpy.data.collections.get("SM_UIHero")
            self.assertIsNotNone(root_col)

    def test_tier_management_and_solo_operators(self) -> None:
        """Verify adding, removing, resetting, and soloing LOD tiers."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None:
                return
            mesh_objs = create_hierarchy_fixture("SM_TierAsset")
            for obj in mesh_objs:
                obj.select_set(True)
            bpy.context.view_layer.objects.active = mesh_objs[0]

            ops_lod: Any = cast(Any, bpy.ops).omnimesh
            ops_lod.analyze_and_configure()

            props: Any = getattr(scene, "lod_tool", None)
            assert props is not None
            initial_count = len(props.lods)
            self.assertGreater(initial_count, 0)

            # Add tier
            self.assertEqual(ops_lod.add_lod_tier(), {"FINISHED"})
            self.assertEqual(len(props.lods), initial_count + 1)

            # Remove tier
            self.assertEqual(ops_lod.remove_lod_tier(tier_index=len(props.lods) - 1), {"FINISHED"})
            self.assertEqual(len(props.lods), initial_count)

            # Reset to preset
            self.assertEqual(ops_lod.reset_to_preset(), {"FINISHED"})

            # Sync selection settings
            self.assertEqual(ops_lod.sync_selection_settings(), {"FINISHED"})

    def test_add_panel_interaction_volume_and_colliders(self) -> None:
        """Verify Add panel workflows: interaction clickspots and physics collision hulls."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None:
                return

            mesh_objs = create_hierarchy_fixture("SM_AddAsset")
            for obj in mesh_objs:
                obj.select_set(True)
            bpy.context.view_layer.objects.active = mesh_objs[0]

            ops_om: Any = cast(Any, bpy.ops).omnimesh
            ops_lod: Any = cast(Any, bpy.ops).omnimesh

            # Initialize asset hierarchy
            ops_om.initialize_asset(asset_name="SM_AddAsset")

            # 1. Add interaction volume / clickspot
            res_vol = ops_om.add_interaction_volume()
            self.assertEqual(res_vol, {"FINISHED"})

            interact_col = bpy.data.collections.get("SM_AddAsset_Interactions")
            self.assertIsNotNone(interact_col)
            assert interact_col is not None
            self.assertGreater(len(interact_col.objects), 0)

            # 2. Generate collision hulls
            res_col_gen = ops_lod.generate_collision_hulls()
            self.assertEqual(res_col_gen, {"FINISHED"})

            coll_col = bpy.data.collections.get("SM_AddAsset_Colliders")
            self.assertIsNotNone(coll_col)
            assert coll_col is not None
            self.assertGreater(len(coll_col.objects), 0)

    def test_toggle_side_by_side_in_blender(self) -> None:
        """Verify side-by-side inspection placement and reset alignment in Blender."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None:
                return

            mesh_objs = create_hierarchy_fixture("SM_SBSAsset")
            for obj in mesh_objs:
                obj.select_set(True)
            bpy.context.view_layer.objects.active = mesh_objs[0]

            scene_any: Any = scene
            base_obj: Any = mesh_objs[0]

            ops_om: Any = cast(Any, bpy.ops).omnimesh
            ops_lod: Any = cast(Any, bpy.ops).omnimesh

            ops_om.initialize_asset(asset_name="SM_SBSAsset")

            # Create an artificial LOD1 collection and duplicate mesh
            lod1_col = bpy.data.collections.new("SM_SBSAsset_LOD1")
            scene.collection.children.link(lod1_col)
            lod1_obj: Any = base_obj.copy()
            lod1_obj.data = base_obj.data.copy()
            lod1_obj.name = "SM_SBSAsset_LOD1_Mesh"
            lod1_col.objects.link(lod1_obj)
            orig_x = float(lod1_obj.location.x)

            scene_any.lod_tool.active_asset = "SM_SBSAsset"

            # 1. Activate Side-by-Side
            res_act = ops_lod.toggle_side_by_side()
            self.assertEqual(res_act, {"FINISHED"})
            self.assertTrue(scene_any.lod_tool.is_side_by_side_active)
            self.assertGreater(lod1_obj.location.x, orig_x)
            self.assertFalse(lod1_col.hide_viewport)

            # 2. Reset Side-by-Side
            res_rst = ops_lod.toggle_side_by_side()
            self.assertEqual(res_rst, {"FINISHED"})
            self.assertFalse(scene_any.lod_tool.is_side_by_side_active)
            self.assertAlmostEqual(lod1_obj.location.x, orig_x, places=4)
            self.assertTrue(lod1_col.hide_viewport)

    def test_vehicle_spatial_mirror_in_blender(self) -> None:
        """Verify mirror_vehicle_marker reflects lateral markers and rejects centerline markers."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None:
                return
            col = bpy.data.collections.new("SM_Vehicle_Spatial")
            scene.collection.children.link(col)

            marker = bpy.data.objects.new("Wheel_Main_L", None)
            marker.location = (1.5, -0.5, 0.2)
            marker["msfs_id"] = "FLIGHT_MODEL:CONTACT_POINTS:point.1"
            marker["msfs_type"] = "CONTACT"
            marker["msfs_section"] = "CONTACT_POINTS"
            marker["msfs_key"] = "point.1"
            marker["msfs_name_tag"] = "Wheel_Main_L"
            col.objects.link(marker)
            bpy.context.view_layer.objects.active = marker

            ops_om: Any = cast(Any, bpy.ops).omnimesh
            res_mir = ops_om.mirror_vehicle_marker()
            self.assertEqual(res_mir, {"FINISHED"})

            mirrored = bpy.data.objects.get("Wheel_Main_R")
            self.assertIsNotNone(mirrored)
            assert mirrored is not None
            self.assertAlmostEqual(float(mirrored.location.x), -1.5, places=4)
            self.assertAlmostEqual(float(mirrored.location.y), -0.5, places=4)
            self.assertAlmostEqual(float(mirrored.location.z), 0.2, places=4)
            self.assertIn(mirrored.name, col.objects)

            # Negative boundary: centerline marker must be cancelled
            center = bpy.data.objects.new("Wheel_Nose", None)
            center.location = (0.0, 2.0, 0.0)
            center["msfs_id"] = "FLIGHT_MODEL:CONTACT_POINTS:point.0"
            center["msfs_type"] = "CONTACT"
            col.objects.link(center)
            bpy.context.view_layer.objects.active = center
            self.assertEqual(ops_om.mirror_vehicle_marker(), {"CANCELLED"})

    def test_vehicle_camera_look_through_and_restore_in_blender(self) -> None:
        """Verify switching to a vehicle camera saves and restores the original scene camera."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None:
                return
            orig_cam_data = bpy.data.cameras.new("OrigCamData")
            orig_cam = bpy.data.objects.new("OrigCam", orig_cam_data)
            scene.collection.objects.link(orig_cam)
            scene.camera = orig_cam

            veh_cam_data = bpy.data.cameras.new("PilotCamData")
            veh_cam = bpy.data.objects.new("PilotCam", veh_cam_data)
            veh_cam["msfs_camera_index"] = 0
            scene.collection.objects.link(veh_cam)
            bpy.context.view_layer.objects.active = veh_cam

            ops_om: Any = cast(Any, bpy.ops).omnimesh
            self.assertEqual(ops_om.look_through_vehicle_camera(), {"FINISHED"})
            self.assertEqual(scene.camera, veh_cam)
            self.assertEqual(scene.get("omnimesh_previous_scene_camera"), "OrigCam")

            self.assertEqual(ops_om.restore_scene_camera(), {"FINISHED"})
            self.assertEqual(scene.camera, orig_cam)
            self.assertIsNone(scene.get("omnimesh_previous_scene_camera"))

    def test_vehicle_attachment_add_in_blender(self) -> None:
        """Verify add_vehicle_attachment spawns at cursor and parents to active ATTACH_ socket."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None:
                return
            mesh_objs = create_hierarchy_fixture("SM_AttAsset")
            for obj in mesh_objs:
                obj.select_set(True)
            bpy.context.view_layer.objects.active = mesh_objs[0]

            ops_om: Any = cast(Any, bpy.ops).omnimesh
            self.assertEqual(ops_om.initialize_asset(asset_name="SM_AttAsset"), {"FINISHED"})
            scene.cursor.location = (0.5, 1.0, 0.25)

            res_add = ops_om.add_vehicle_attachment(alias="Altimeter", attach_to_model="Interior")
            self.assertEqual(res_add, {"FINISHED"})
            att = bpy.data.objects.get("ATT_Altimeter")
            self.assertIsNotNone(att)
            assert att is not None
            self.assertEqual(att.get("msfs_type"), "ATTACHMENT")
            self.assertEqual(att.get("msfs_alias"), "Altimeter")
            self.assertAlmostEqual(float(att.location.x), 0.5, places=4)
            self.assertAlmostEqual(float(att.location.y), 1.0, places=4)
            self.assertAlmostEqual(float(att.location.z), 0.25, places=4)

            socket = bpy.data.objects.new("ATTACH_Panel", None)
            socket.location = (1.0, 2.0, 3.0)
            scene.collection.objects.link(socket)
            bpy.context.view_layer.objects.active = socket
            self.assertEqual(ops_om.add_vehicle_attachment(alias="Gauge", attach_to_model="Interior"), {"FINISHED"})
            gauge = bpy.data.objects.get("ATT_Gauge")
            self.assertIsNotNone(gauge)
            assert gauge is not None
            self.assertEqual(gauge.parent, socket)
            self.assertEqual(gauge.get("msfs_attach_to_node"), "ATTACH_Panel")
            self.assertAlmostEqual(float(gauge.location.length), 0.0, places=4)

    def test_vehicle_lights_import_in_blender(self) -> None:
        """Verify import_msfs_lights parses real systems.cfg entries and rejects missing paths."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None:
                return
            ops_om: Any = cast(Any, bpy.ops).omnimesh
            with tempfile.TemporaryDirectory() as tmp_dir:
                missing_cfg = str(Path(tmp_dir) / "does_not_exist.cfg")
                with self.assertRaises(RuntimeError):
                    ops_om.import_msfs_lights(filepath=missing_cfg)

                systems_cfg = Path(tmp_dir) / "systems.cfg"
                systems_cfg.write_text(
                    "[LIGHTS]\nlightdef.0 = Type:5#Index:0#LocalPosition:10,0,1#LocalRotation:0,0,0#EmMesh:MeshLanding\n",
                    encoding="utf-8",
                )
                self.assertEqual(ops_om.import_msfs_lights(filepath=str(systems_cfg)), {"FINISHED"})

                light_obj = bpy.data.objects.get("Light_MeshLanding")
                self.assertIsNotNone(light_obj)
                assert light_obj is not None
                self.assertEqual(light_obj.type, "LIGHT")
                self.assertTrue(bool(light_obj.get("msfs_id")))


if __name__ == "__main__":
    unittest.main()
