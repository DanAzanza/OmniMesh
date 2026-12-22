"""In-Blender Integration Tests for MSFS Scaled-Parent, Quaternion, BONE & Camera GUID Edge Contracts."""

from __future__ import annotations

from pathlib import Path
import tempfile
from typing import TYPE_CHECKING
import unittest

if TYPE_CHECKING:
    import bpy
    import mathutils
    from tests.in_blender.fixtures import in_blender_sandbox
else:
    try:
        import bpy
        import mathutils
        from tests.in_blender.fixtures import in_blender_sandbox
    except ImportError:
        bpy = None
        mathutils = None
        in_blender_sandbox = None  # type: ignore[assignment]

try:
    from core.msfs.attachments_cst import MSFSAttachmentsCST
    from core.msfs.cst_parser import MSFSCSTParser
    from core.msfs.transforms import FEET_TO_METERS
    from exporters._msfs_cfg_helpers import read_obj_euler_xyz, relative_pos_bu
    from exporters.msfs_cfg_export import _export_attached_objects_cfg, _export_cameras_cfg
    from exporters.msfs_export import MSFSExporter
    from tests.in_blender.test_msfs_export_contracts_pipeline import (
        _assert_triple_close,
        _create_cube,
        _create_empty,
        _ensure_coll,
        _update_view_layer,
    )
except (ImportError, ValueError):
    from ...core.msfs.attachments_cst import MSFSAttachmentsCST
    from ...core.msfs.cst_parser import MSFSCSTParser
    from ...core.msfs.transforms import FEET_TO_METERS
    from ...exporters._msfs_cfg_helpers import read_obj_euler_xyz, relative_pos_bu
    from ...exporters.msfs_cfg_export import _export_attached_objects_cfg, _export_cameras_cfg
    from ...exporters.msfs_export import MSFSExporter
    from .test_msfs_export_contracts_pipeline import (
        _assert_triple_close,
        _create_cube,
        _create_empty,
        _ensure_coll,
        _update_view_layer,
    )


def _create_bone_parented_empty(
    scene: bpy.types.Scene,
    coll: bpy.types.Collection,
) -> tuple[bpy.types.Object, bpy.types.Object]:
    assert bpy is not None and mathutils is not None
    arm_data = bpy.data.armatures.new("WingArmData")
    arm_obj = bpy.data.objects.new("WingArm", arm_data)
    arm_obj.location = (10.0, 0.0, 0.0)
    coll.objects.link(arm_obj)
    vl = bpy.context.view_layer
    assert vl is not None
    for existing in bpy.data.objects:
        existing.select_set(False)
    arm_obj.select_set(True)
    vl.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        bone = arm_data.edit_bones.new("WingBone")
        bone.head = (0.0, 0.0, 0.0)
        bone.tail = (0.0, 1.0, 0.0)
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")

    att_child = _create_empty("WingBeacon", coll, location=(12.5, 3.0, -1.0))
    att_child.parent = arm_obj
    att_child.parent_type = "BONE"
    att_child.parent_bone = "WingBone"
    att_child.matrix_world = mathutils.Matrix.Translation((12.5, 3.0, -1.0))
    _update_view_layer()
    _ = scene
    return arm_obj, att_child


class TestMSFSCfgEdgeExportContractsPipeline(unittest.TestCase):
    """Real Blender integration tests verifying MSFS CFG parenting, rotation, GUID, and append edge cases."""

    def setUp(self) -> None:
        if not bpy:
            self.skipTest("Blender bpy runtime not available.")

    def test_msfs_scaled_parent_quaternion_bone_parent_camera_guid_and_unsectioned_attach(self) -> None:
        """Verify 100x parent scale in cm, quaternion camera read, BONE parent delta, GUID priority, and attach append."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None or mathutils is None:
                return
            props = getattr(scene, "lod_tool", None)
            self.assertIsNotNone(props)
            assert props is not None
            props.asset_category = "HERO_CHARACTER"
            scene.unit_settings.system = "METRIC"
            scene.unit_settings.scale_length = 0.01

            # 1. 100x-scaled parent in cm scene
            _create_cube("ScaledMesh", _ensure_coll(scene, "Scaled_LOD0"), size=100.0)
            scaled_parent = _create_empty("ATTACH_POINT_Gauge", _ensure_coll(scene, "Scaled_Spatial"))
            scaled_parent.scale = (100.0, 100.0, 100.0)
            li_obj = _create_empty(
                "Light_Node",
                _ensure_coll(scene, "Scaled_Lights"),
                location=(0.0, 5.0 * FEET_TO_METERS, 0.0),
                props={"msfs_id": "LIGHTS:lightdef.0", "msfs_type": "LIGHT", "msfs_light_type": 3},
            )
            li_obj.parent = scaled_parent
            att_obj = _create_empty(
                "ATT_Gauge",
                _ensure_coll(scene, "Scaled_Attachments"),
                location=(1.0 * FEET_TO_METERS, 2.0 * FEET_TO_METERS, 0.5 * FEET_TO_METERS),
                props={
                    "msfs_id": "ATTACHMENTS:sim_attachment.0",
                    "msfs_section": "sim_attachment.0",
                    "msfs_type": "ATTACHMENT",
                    "msfs_attach_to_node": "ATTACH_POINT_Gauge",
                },
            )
            att_obj.parent = scaled_parent
            _update_view_layer()

            with tempfile.TemporaryDirectory(prefix="om_msfs_edge_") as tmp_dir:
                pkg_scaled = Path(tmp_dir, "Pkg_Scaled")
                ok, msg = MSFSExporter.export_project_package(bpy.context, str(pkg_scaled), "Scaled")
                self.assertTrue(ok, msg)
                sys_p = MSFSCSTParser.parse_file(str(pkg_scaled / "config" / "systems.cfg"))
                _assert_triple_close(self, sys_p.lights[0].coords_msfs_rel_ft, (5.0, 0.0, 0.0))
                att_p = MSFSAttachmentsCST.parse_attachments_file(str(pkg_scaled / "config" / "attached_objects.cfg"))
                _assert_triple_close(self, att_p.attachments[0].attach_offset_ft, (2.0, 1.0, 0.5))

                # 2. Quaternion camera read
                target_euler = (0.25, -0.4, 0.75)
                q_cam_data = bpy.data.cameras.new("QCamData")
                q_cam = bpy.data.objects.new("CamQuat", q_cam_data)
                q_cam.rotation_mode = "QUATERNION"
                q_cam.rotation_quaternion = mathutils.Euler(target_euler, "XYZ").to_quaternion()
                scene.collection.objects.link(q_cam)
                _update_view_layer()
                _assert_triple_close(self, read_obj_euler_xyz(q_cam), target_euler, tol=1e-4)

                # 3. BONE-parented empty relative_pos_bu uses world delta to armature
                bone_coll = _ensure_coll(scene, "BoneTest")
                arm_obj, att_child = _create_bone_parented_empty(scene, bone_coll)
                delta = relative_pos_bu(att_child, arm_obj)
                _assert_triple_close(self, delta, (2.5, 3.0, -1.0), tol=1e-3)

                # 4. Camera roundtrip GUID priority over conflicting index + append new camera
                scene.unit_settings.scale_length = 1.0
                cfg_dir = Path(tmp_dir, "cfg_guid")
                cfg_dir.mkdir()
                cam_cfg = cfg_dir / "cameras.cfg"
                cam_cfg.write_text(
                    "[VERSION]\r\nmajor = 1\r\nminor = 0\r\n\r\n"
                    "[VIEWS]\r\neyepoint = 0.0, 0.0, 0.0\r\n\r\n"
                    '[CAMERADEFINITION.0]\r\nTitle = "Zero"\r\n'
                    'Guid = "{00000000-0000-0000-0000-000000000000}"\r\n'
                    'Origin = "Virtual Cockpit"\r\nInitialXyz = 0.0, 0.0, 0.0\r\n'
                    "InitialPbh = 0.0, 0.0, 0.0\r\nInitialZoom = 0.35\r\n\r\n"
                    '[CAMERADEFINITION.1]\r\nTitle = "Target"\r\n'
                    'Guid = "{11111111-1111-1111-1111-111111111111}"\r\n'
                    'Origin = "Virtual Cockpit"\r\nInitialXyz = 0.0, 0.0, 0.0\r\n'
                    "InitialPbh = 0.0, 0.0, 0.0\r\nInitialZoom = 0.35\r\n",
                    encoding="utf-8",
                )
                cam_col = _ensure_coll(scene, "C172_Cameras")
                c1 = bpy.data.objects.new("TargetCam", bpy.data.cameras.new("TC1"))
                c1.location = (1.0, 2.0, 3.0)
                c1["msfs_camera_guid"] = "{11111111-1111-1111-1111-111111111111}"
                c1["msfs_camera_index"] = 0  # conflicting index; GUID must win
                cam_col.objects.link(c1)
                c2 = bpy.data.objects.new("BrandNewCam", bpy.data.cameras.new("TC2"))
                c2.location = (0.5, -1.0, 2.0)
                c2["msfs_camera_title"] = "BrandNewCam"
                cam_col.objects.link(c2)
                props.msfs_cameras_cfg_path = str(cam_cfg)
                _update_view_layer()
                self.assertTrue(_export_cameras_cfg(bpy.data, str(cfg_dir), "C172", 1.0, props))
                cam_out = cam_cfg.read_text(encoding="utf-8")
                cam0_blk, _, cam1_rest = cam_out.partition("[CAMERADEFINITION.1]")
                self.assertIn("InitialXyz = 0, 0, 0", cam0_blk)
                self.assertIn("InitialXyz = 1, 3, 2", cam1_rest)
                self.assertIn("[CAMERADEFINITION.2]", cam_out)
                self.assertIn("BrandNewCam", cam_out)

                # 5. Unsectioned attachment appended cleanly as [sim_attachment.1] with falsy attach_scale=0.0
                att_path = cfg_dir / "attached_objects.cfg"
                att_path.write_text(
                    "[sim_attachment.0]\r\n"
                    "attachment_root = SimObjects\\Airplanes\\C172\\attachments\r\n"
                    "attachment_file = existing.xml\r\n"
                    "attach_to_model = Interior\r\n"
                    "attach_offset = 0.0, 0.0, 0.0\r\n"
                    "attach_pbh = 0.0, 0.0, 0.0\r\n",
                    encoding="utf-8",
                )
                att_col = _ensure_coll(scene, "C172_Attachments")
                _create_empty(
                    "UnsectionedBeacon",
                    att_col,
                    location=(1.0, 2.0, 3.0),
                    props={
                        "msfs_type": "ATTACHMENT",
                        "msfs_section": "",
                        "msfs_attachment_path": "new_beacon.xml",
                        "msfs_attach_scale": 0.0,
                    },
                )
                props.msfs_configs.attached_objects_cfg_path = str(att_path)
                _update_view_layer()
                self.assertTrue(_export_attached_objects_cfg(bpy.data, str(cfg_dir), "C172", 1.0, props))
                att_out = att_path.read_text(encoding="utf-8")
                self.assertIn("existing.xml", att_out)
                self.assertIn("new_beacon.xml", att_out)
                self.assertIn("[sim_attachment.1]", att_out)
                self.assertTrue("attach_scale = 0.0" in att_out or "attach_scale = 0" in att_out)
