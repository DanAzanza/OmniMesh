"""In-Blender Integration Tests for MSFS 2024 Export, XML, Armature & CFG Contracts.

Replaces heavy host mock harnesses from legacy MSFS export test files with real
Blender collections, objects, armatures, cameras, quaternion/bone parenting,
and real io_scene_gltf2 exports.
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
from typing import TYPE_CHECKING, cast
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

if TYPE_CHECKING:
    import bmesh
    import bpy
    from tests.in_blender.fixtures import in_blender_sandbox
else:
    try:
        import bmesh
        import bpy
        from tests.in_blender.fixtures import in_blender_sandbox
    except ImportError:
        bmesh = None
        bpy = None
        in_blender_sandbox = None  # type: ignore[assignment]

try:
    from core.msfs.attachments_cst import MSFSAttachmentsCST
    from core.msfs.cst_parser import MSFSCSTParser
    from core.msfs.transforms import (
        FEET_TO_METERS,
        msfs_pbh_to_blender_empty_rotation,
        msfs_pbh_to_blender_rotation,
    )
    from exporters.msfs_cfg_export import _export_flight_model_cfg
    from exporters.msfs_export import MSFSExporter
except (ImportError, ValueError):
    from ...core.msfs.attachments_cst import MSFSAttachmentsCST
    from ...core.msfs.cst_parser import MSFSCSTParser
    from ...core.msfs.transforms import (
        FEET_TO_METERS,
        msfs_pbh_to_blender_empty_rotation,
        msfs_pbh_to_blender_rotation,
    )
    from ...exporters.msfs_cfg_export import _export_flight_model_cfg
    from ...exporters.msfs_export import MSFSExporter


def _ensure_coll(
    scene: bpy.types.Scene, name: str, *, parent: bpy.types.Collection | None = None, role: str = ""
) -> bpy.types.Collection:
    assert bpy is not None
    coll = cast("bpy.types.Collection | None", bpy.data.collections.get(name))
    if coll is None:
        coll = bpy.data.collections.new(name)
    target_parent = parent if parent is not None else scene.collection
    if coll.name not in {c.name for c in target_parent.children}:
        target_parent.children.link(coll)
    if role:
        coll["_omnimesh_role"] = role
    return coll


def _create_cube(
    name: str,
    coll: bpy.types.Collection,
    *,
    size: float = 1.0,
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> bpy.types.Object:
    assert bpy is not None and bmesh is not None
    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    bm = bmesh.new()
    try:
        bmesh.ops.create_cube(bm, size=size)
        bm.to_mesh(mesh)
    finally:
        bm.free()
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    coll.objects.link(obj)
    return obj


def _create_empty(
    name: str,
    coll: bpy.types.Collection,
    *,
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rotation_euler: tuple[float, float, float] = (0.0, 0.0, 0.0),
    props: dict[str, object] | None = None,
) -> bpy.types.Object:
    assert bpy is not None
    obj = bpy.data.objects.new(name, None)
    obj.location = location
    obj.rotation_euler = rotation_euler
    for key, val in (props or {}).items():
        obj[key] = val
    coll.objects.link(obj)
    return obj


def _update_view_layer() -> None:
    assert bpy is not None
    vl = bpy.context.view_layer
    if vl is not None:
        vl.update()


def _assert_triple_close(
    tc: unittest.TestCase,
    actual: tuple[float, float, float],
    expected: tuple[float, float, float],
    *,
    tol: float = 1e-3,
    label: str = "",
) -> None:
    for axis, a, e in zip(("x", "y", "z"), actual, expected, strict=True):
        tc.assertAlmostEqual(a, e, delta=tol, msg=f"{label} {axis}: actual={actual} expected={expected}")


def _build_aircraft_cfg_markers(
    scene: bpy.types.Scene,
    base_name: str,
    *,
    unit_scale: float,
) -> None:
    assert bpy is not None
    lod0 = _ensure_coll(scene, f"{base_name}_LOD0")
    _create_cube(f"{base_name}_Fuselage", lod0, size=1.0 / unit_scale)

    cfg_root = _ensure_coll(scene, f"{base_name}_Config")
    spatial = _ensure_coll(scene, f"{base_name}_Spatial", parent=cfg_root, role="SPATIAL")
    lights = _ensure_coll(scene, f"{base_name}_Lights", parent=cfg_root, role="LIGHTS")
    cameras = _ensure_coll(scene, f"{base_name}_Cameras", parent=cfg_root, role="CAMERAS")
    atts = _ensure_coll(scene, f"{base_name}_Attachments", parent=cfg_root, role="ATTACHMENTS")

    datum_bu = (0.0, (2.0 * FEET_TO_METERS) / unit_scale, (1.0 * FEET_TO_METERS) / unit_scale)
    datum = _create_empty(
        f"{base_name}_Datum",
        spatial,
        location=datum_bu,
        props={"msfs_id": "WEIGHT_AND_BALANCE:reference_datum_position", "msfs_type": "DATUM"},
    )
    wheel = _create_empty(
        "Point_0_Wheel",
        spatial,
        location=(
            (-3.0 * FEET_TO_METERS) / unit_scale,
            (4.0 * FEET_TO_METERS) / unit_scale,
            (-2.0 * FEET_TO_METERS) / unit_scale,
        ),
        props={
            "msfs_id": "CONTACT_POINTS:point.0",
            "msfs_section": "CONTACT_POINTS",
            "msfs_key": "point.0",
            "msfs_type": "CONTACT_POINT",
            "msfs_point_class": 1,
        },
    )
    wheel.parent = datum
    fuel = _create_empty(
        "Fuel_Center",
        spatial,
        location=(0.0, 0.0, 0.0),
        props={"msfs_id": "FUEL:Center1", "msfs_section": "FUEL", "msfs_key": "Center1", "msfs_type": "FUEL_TANK"},
    )
    fuel.parent = datum

    light_data = bpy.data.lights.new("LandingLight", type="SPOT")
    light_obj = bpy.data.objects.new("Light_Landing_0", light_data)
    light_obj.location = (0.0, (5.0 * FEET_TO_METERS) / unit_scale, 0.0)
    light_obj.rotation_euler = msfs_pbh_to_blender_rotation(15.0, 0.0, -10.0)
    light_obj["msfs_id"] = "LIGHTS:lightdef.0"
    light_obj["msfs_key"] = "lightdef.0"
    light_obj["msfs_type"] = "LIGHT"
    light_obj["msfs_light_type"] = 5
    light_obj["msfs_light_index"] = 0
    lights.objects.link(light_obj)
    light_obj.parent = datum

    eye = _create_empty(
        f"{base_name}_Eyepoint",
        cameras,
        location=(0.0, (1.0 * FEET_TO_METERS) / unit_scale, (2.0 * FEET_TO_METERS) / unit_scale),
        props={"msfs_id": "VIEWS:eyepoint", "msfs_type": "EYEPOINT"},
    )
    cam_data = bpy.data.cameras.new("PilotCamData")
    cam_data.lens = 70.0
    cam_obj = bpy.data.objects.new("Pilot_Camera", cam_data)
    cam_obj.location = (0.5 / unit_scale, 0.3 / unit_scale, 0.2 / unit_scale)
    cam_obj.rotation_euler = msfs_pbh_to_blender_rotation(-5.0, 0.0, 12.0)
    cam_obj["msfs_camera_index"] = 0
    cam_obj["msfs_camera_guid"] = "{11111111-2222-3333-4444-555555555555}"
    cam_obj["msfs_camera_title"] = "Pilot"
    cam_obj["msfs_camera_origin"] = "Virtual Cockpit"
    cam_obj["msfs_camera_category"] = "Cockpit"
    cam_obj["msfs_camera_subcategory"] = "Pilot"
    cameras.objects.link(cam_obj)
    cam_obj.parent = eye

    _create_empty(
        "ATT_Instrument",
        atts,
        location=(
            (1.0 * FEET_TO_METERS) / unit_scale,
            (2.0 * FEET_TO_METERS) / unit_scale,
            (0.5 * FEET_TO_METERS) / unit_scale,
        ),
        rotation_euler=msfs_pbh_to_blender_empty_rotation(0.0, 0.0, 90.0),
        props={
            "msfs_id": "ATTACHMENTS:sim_attachment.0",
            "msfs_section": "sim_attachment.0",
            "msfs_type": "ATTACHMENT",
            "msfs_attach_to_model": "Interior",
            "msfs_attach_to_node": "ATTACH_POINT_Gauge",
            "msfs_attachment_path": "SimAttachments/Gauge/model/Gauge.xml",
            "msfs_alias": "Gauge",
            "msfs_attach_scale": 1.0,
        },
    )
    _update_view_layer()


class TestMSFSExportContractsPipeline(unittest.TestCase):
    """Real Blender integration tests verifying MSFS 2024 export, XML, armature, and CFG contracts."""

    def setUp(self) -> None:
        if not bpy:
            self.skipTest("Blender bpy runtime not available.")

    def test_msfs_package_exterior_interior_variants_and_exclusions(self) -> None:
        """Verify base/interior/variant package layout, exclusions, _Interior stripping, and model.custom paths."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None:
                return
            props = getattr(scene, "lod_tool", None)
            self.assertIsNotNone(props)
            assert props is not None
            props.asset_category = "HERO_CHARACTER"

            airframe = _ensure_coll(scene, "Airframe")
            _create_cube("Hull", _ensure_coll(scene, "Airframe_LOD0", parent=airframe))
            _create_cube(
                "IntMesh",
                _ensure_coll(scene, "Airframe_Interior_LOD0", parent=_ensure_coll(scene, "Airframe_Interior")),
            )
            _create_cube(
                "FloatsMesh", _ensure_coll(scene, "Airframe_Floats_LOD0", parent=_ensure_coll(scene, "Airframe_Floats"))
            )
            _create_cube(
                "PodMesh",
                _ensure_coll(scene, "Airframe_Cargo:Pod_LOD0", parent=_ensure_coll(scene, "Airframe_Cargo:Pod")),
            )
            _create_cube("ClickBox", _ensure_coll(scene, "Airframe_Interactions", parent=airframe))
            _create_cube("HelperRef", _ensure_coll(scene, "Airframe_Helpers", parent=airframe))
            _update_view_layer()

            with tempfile.TemporaryDirectory(prefix="om_msfs_pkg_") as tmp_dir:
                pkg_dir = Path(tmp_dir, "Pkg")
                ok, msg = MSFSExporter.export_project_package(bpy.context, str(pkg_dir), "Airframe")
                self.assertTrue(ok, msg)

                base_cfg = (pkg_dir / "model" / "model.cfg").read_text(encoding="utf-8")
                self.assertIn("normal=Airframe.xml", base_cfg)
                self.assertIn("interior=Airframe_Interior.xml", base_cfg)

                floats_cfg = (pkg_dir / "model.floats" / "model.cfg").read_text(encoding="utf-8")
                self.assertIn("normal=Airframe_Floats.xml", floats_cfg)
                self.assertIn("interior=../model/Airframe_Interior.xml", floats_cfg)
                self.assertNotIn("\\", floats_cfg)

                pod_cfg = (pkg_dir / "model.cargo_pod" / "model.cfg").read_text(encoding="utf-8")
                self.assertIn("[model.options]", pod_cfg)
                self.assertIn("normal=Airframe_Cargo_Pod.xml", pod_cfg)

                self.assertFalse((pkg_dir / "model.interactions").exists())
                self.assertFalse((pkg_dir / "model.helpers").exists())

                # Trailing _Interior stripped; basename "my_model" must still create "my_model/model"
                _create_cube("CraftMesh", _ensure_coll(scene, "Craft_LOD0"))
                my_model_dir = Path(tmp_dir, "my_model")
                ok_strip, msg_strip = MSFSExporter.export_project_package(
                    bpy.context, str(my_model_dir), "Craft_Interior"
                )
                self.assertTrue(ok_strip, msg_strip)
                self.assertTrue((my_model_dir / "model" / "Craft.xml").is_file())

                # Mid-string _Interior preserved; .../model.custom exports directly into model.custom/
                _create_cube("MidMesh", _ensure_coll(scene, "My_Interior_Craft_LOD0"))
                custom_dir = Path(tmp_dir, "custom_pkg", "model.custom")
                ok_mid, msg_mid = MSFSExporter.export_project_package(bpy.context, str(custom_dir), "My_Interior_Craft")
                self.assertTrue(ok_mid, msg_mid)
                self.assertTrue((custom_dir / "My_Interior_Craft.xml").is_file())

    def test_msfs_scenery_suppresses_model_options_and_cfgs(self) -> None:
        """Scenery packages omit [model.options], interior=, and config/*.cfg files."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None:
                return
            props = getattr(scene, "lod_tool", None)
            self.assertIsNotNone(props)
            assert props is not None
            props.asset_category = "BUILDING"

            _build_aircraft_cfg_markers(scene, "Prop_Crate", unit_scale=1.0)
            _create_cube(
                "IntCrate",
                _ensure_coll(scene, "Prop_Crate_Interior_LOD0", parent=_ensure_coll(scene, "Prop_Crate_Interior")),
            )
            _create_cube(
                "AltCrate", _ensure_coll(scene, "Prop_Crate_Alt_LOD0", parent=_ensure_coll(scene, "Prop_Crate_Alt"))
            )
            _update_view_layer()

            with tempfile.TemporaryDirectory(prefix="om_msfs_scenery_") as tmp_dir:
                pkg = Path(tmp_dir, "Pkg_Scenery")
                ok, msg = MSFSExporter.export_project_package(bpy.context, str(pkg), "Prop_Crate")
                self.assertTrue(ok, msg)
                self.assertFalse((pkg / "config").exists())
                base_cfg = (pkg / "model" / "model.cfg").read_text(encoding="utf-8")
                var_cfg = (pkg / "model.alt" / "model.cfg").read_text(encoding="utf-8")
                self.assertNotIn("[model.options]", base_cfg)
                self.assertNotIn("interior=", base_cfg)
                self.assertNotIn("[model.options]", var_cfg)
                self.assertNotIn("interior=", var_cfg)

    def test_msfs_xml_v11_merge_shifted_minsize_and_ampersand_escaping(self) -> None:
        """Verify v1.1 XML creation, shifted minSize, <Behaviors> preservation, and '&' escaping."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None:
                return
            props = getattr(scene, "lod_tool", None)
            self.assertIsNotNone(props)
            assert props is not None
            props.lods.clear()
            for idx, pct in enumerate((100.0, 25.0, 8.0)):
                tier = props.lods.add()
                tier.name = f"LOD{idx}"
                tier.screen_size_pct = pct
            props.cull_screen_size_pct = 1.5

            for idx in range(3):
                _create_cube(f"Plane_LOD{idx}", _ensure_coll(scene, f"TestPlane_LOD{idx}"))
            _update_view_layer()

            with tempfile.TemporaryDirectory(prefix="om_msfs_xml_") as tmp_dir:
                out_dir = Path(tmp_dir, "xml_new")
                ok, msg = MSFSExporter.export_asset(bpy.context, str(out_dir), "TestPlane")
                self.assertTrue(ok, msg)
                xml_path = out_dir / "TestPlane.xml"
                root_new = ET.fromstring(xml_path.read_text(encoding="utf-8"))
                self.assertEqual(root_new.attrib["version"], "1.1")
                self.assertTrue(root_new.attrib["guid"].startswith("{"))
                lods_el = root_new.find("LODS")
                assert lods_el is not None
                lods_new = lods_el.findall("LOD")
                self.assertEqual([el.attrib["minSize"] for el in lods_new], ["25", "8", "1.5"])
                self.assertEqual(
                    [el.attrib["ModelFile"] for el in lods_new],
                    ["TestPlane_LOD0.gltf", "TestPlane_LOD1.gltf", "TestPlane_LOD2.gltf"],
                )

                # Merge over existing XML carrying <Behaviors>
                xml_path.write_text(
                    '<?xml version="1.0" encoding="utf-8"?>\n'
                    '<ModelInfo guid="{AAAAAAAA-BBBB-CCCC-DDDD-EEEEEEEEEEEE}">\n'
                    "    <LODS>\n"
                    '        <LOD minSize="99" ModelFile="Old.gltf"/>\n'
                    "    </LODS>\n"
                    '    <Behaviors><Include ModelBehaviorFile="Asobo\\Generic.xml"/></Behaviors>\n'
                    "</ModelInfo>\n",
                    encoding="utf-8",
                )
                ok_merge, msg_merge = MSFSExporter.export_asset(bpy.context, str(out_dir), "TestPlane")
                self.assertTrue(ok_merge, msg_merge)
                merged_text = xml_path.read_text(encoding="utf-8")
                self.assertIn("<Behaviors>", merged_text)
                self.assertIn("{AAAAAAAA-BBBB-CCCC-DDDD-EEEEEEEEEEEE}", merged_text)
                lods_merged_el = ET.fromstring(merged_text).find("LODS")
                assert lods_merged_el is not None
                self.assertEqual([el.attrib["minSize"] for el in lods_merged_el.findall("LOD")], ["25", "8", "1.5"])

                # Ampersand escaping without double-escaping
                _create_cube("AmpMesh", _ensure_coll(scene, "A&B_LOD0"))
                amp_dir = Path(tmp_dir, "amp")
                amp_dir.mkdir(parents=True)
                amp_xml = amp_dir / "A&B.xml"
                amp_xml.write_text(
                    '<?xml version="1.0" encoding="utf-8"?>\n'
                    '<ModelInfo version="1.1" guid="{12345678-1234-1234-1234-1234567890AB}">\n'
                    "    <LODS>\n"
                    '        <LOD minSize="10" ModelFile="Old.gltf"/>\n'
                    "    </LODS>\n"
                    "</ModelInfo>\n",
                    encoding="utf-8",
                )
                ok_amp, msg_amp = MSFSExporter.export_asset(bpy.context, str(amp_dir), "A&B")
                self.assertTrue(ok_amp, msg_amp)
                amp_content = amp_xml.read_text(encoding="utf-8")
                self.assertIn("A&amp;B_LOD0.gltf", amp_content)
                self.assertNotIn("&amp;amp;", amp_content)

    def test_msfs_single_lod_armature_visibility_and_multiscene_isolation(self) -> None:
        """Hidden armature is restored after glTF export and meshes in other scenes never leak into glTF."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None:
                return
            scene.unit_settings.system = "METRIC"
            scene.unit_settings.scale_length = 0.01

            lod0 = _ensure_coll(scene, "C172_LOD0")
            arm_data = bpy.data.armatures.new("Hero_Arm_Data")
            arm_obj = bpy.data.objects.new("Hero_Arm", arm_data)
            arm_obj.location = (1.0, 0.0, 0.0)
            lod0.objects.link(arm_obj)
            mesh_obj = _create_cube("Hero_Mesh", lod0, size=100.0, location=(2.0, 4.0, 6.0))
            mesh_obj.parent = arm_obj
            arm_mod = cast("bpy.types.ArmatureModifier", mesh_obj.modifiers.new(name="Arm", type="ARMATURE"))
            arm_mod.object = arm_obj

            vl = bpy.context.view_layer
            assert vl is not None
            arm_obj.hide_viewport = True
            arm_obj.hide_set(True, view_layer=vl)

            # Second scene with decoy object that must never appear in exported glTF
            other_scene = bpy.data.scenes.new("Decoy_Scene")
            _create_cube("Decoy_OtherScene", _ensure_coll(other_scene, "Decoy_Coll"))
            _update_view_layer()
            try:
                with tempfile.TemporaryDirectory(prefix="om_msfs_iso_") as tmp_dir:
                    ok, msg = MSFSExporter.export_asset(bpy.context, tmp_dir, "C172")
                    self.assertTrue(ok, msg)
                    gltf_path = Path(tmp_dir, "C172_LOD0.gltf")
                    self.assertTrue(gltf_path.is_file())
                    gltf_raw = gltf_path.read_text(encoding="utf-8")
                    self.assertNotIn("Decoy_OtherScene", gltf_raw)
                    gltf_json = json.loads(gltf_raw)
                    self.assertTrue(len(gltf_json.get("meshes", [])) >= 1)

                self.assertTrue(arm_obj.hide_viewport)
                self.assertTrue(arm_obj.hide_get(view_layer=vl))
                _assert_triple_close(
                    self,
                    (float(arm_obj.location.x), float(arm_obj.location.y), float(arm_obj.location.z)),
                    (1.0, 0.0, 0.0),
                )
            finally:
                decoy_obj = bpy.data.objects.get("Decoy_OtherScene")
                if decoy_obj is not None:
                    bpy.data.objects.remove(decoy_obj, do_unlink=True)
                bpy.data.scenes.remove(other_scene, do_unlink=True)

    def test_msfs_cfg_cm_roundtrip_and_greenfield_synthesis(self) -> None:
        """Verify cm-scene comment-preserving roundtrip, bare-key single parse, and greenfield synthesis."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None:
                return
            props = getattr(scene, "lod_tool", None)
            self.assertIsNotNone(props)
            assert props is not None
            props.asset_category = "HERO_CHARACTER"
            scene.unit_settings.system = "METRIC"
            scene.unit_settings.scale_length = 0.01

            _build_aircraft_cfg_markers(scene, "Airframe", unit_scale=0.01)

            with tempfile.TemporaryDirectory(prefix="om_msfs_cfg_rt_") as tmp_dir:
                src_dir = Path(tmp_dir, "src_cfg")
                src_dir.mkdir()
                src_fm = src_dir / "flight_model.cfg"
                src_fm.write_text(
                    "[WEIGHT_AND_BALANCE]\r\n"
                    "reference_datum_position = 0, 0, 0 ; preserve datum comment\r\n"
                    "[CONTACT_POINTS]\r\n"
                    "point.0 = 1, 0, 0, 0, 1500, 0, 0.5, 30, 0.2, 2.5, 0.8 ; nose gear\r\n"
                    "[FUEL]\r\n"
                    "Center1 = 0, 0, 0, 40, 2\r\n",
                    encoding="utf-8",
                )
                src_sys = src_dir / "systems.cfg"
                src_sys.write_text(
                    "[LIGHTS]\r\n"
                    "lightdef.0 = Type:5#Index:0#LocalPosition:0,0,0#LocalRotation:0,0,0#EffectFile:LIGHT_ASOBO_Landing\r\n",
                    encoding="utf-8",
                )
                src_cam = src_dir / "cameras.cfg"
                src_cam.write_text(
                    "[VERSION]\r\nmajor = 1\r\nminor = 0\r\n\r\n"
                    "[VIEWS]\r\neyepoint = 0, 0, 0 ; pilot eye\r\n\r\n"
                    "[CAMERADEFINITION.0]\r\n"
                    'Title = "Pilot"\r\n'
                    'Guid = "{11111111-2222-3333-4444-555555555555}"\r\n'
                    'Origin = "Virtual Cockpit"\r\n'
                    'Category = "Cockpit"\r\n'
                    'SubCategory = "Pilot"\r\n'
                    "InitialZoom = 1.00 ; custom zoom comment\r\n"
                    "InitialXyz = 0, 0, 0\r\n"
                    "InitialPbh = 0, 0, 0\r\n",
                    encoding="utf-8",
                )
                src_att = src_dir / "attached_objects.cfg"
                src_att.write_text(
                    "[VERSION]\r\nmajor = 1\r\nminor = 0\r\n\r\n"
                    "[sim_attachment.0]\r\n"
                    'attachment = "SimAttachments/Gauge/model/Gauge.xml"\r\n'
                    'attach_to_model = "Interior"\r\n'
                    'attach_to_node = "ATTACH_POINT_Gauge"\r\n',
                    encoding="utf-8",
                )

                props.msfs_spatial_cfg_path = str(src_fm)
                props.msfs_systems_cfg_path = str(src_sys)
                props.msfs_cameras_cfg_path = str(src_cam)
                props.msfs_configs.attached_objects_cfg_path = str(src_att)

                pkg_rt = Path(tmp_dir, "Pkg_RT")
                with patch.object(MSFSCSTParser, "parse_file", wraps=MSFSCSTParser.parse_file) as spy_parse:
                    ok_rt, msg_rt = MSFSExporter.export_project_package(bpy.context, str(pkg_rt), "Airframe")
                self.assertTrue(ok_rt, msg_rt)
                self.assertGreaterEqual(spy_parse.call_count, 1)

                cfg_dir = pkg_rt / "config"
                fm_text = (cfg_dir / "flight_model.cfg").read_text(encoding="utf-8")
                self.assertIn("; preserve datum comment", fm_text)
                self.assertIn("; nose gear", fm_text)
                fm_parsed = MSFSCSTParser.parse_file(str(cfg_dir / "flight_model.cfg"))
                _assert_triple_close(self, fm_parsed.reference_datum_ft, (2.0, 0.0, 1.0))
                pt0 = fm_parsed.get_point_by_id("CONTACT_POINTS:point.0")
                assert pt0 is not None
                _assert_triple_close(self, pt0.coords_msfs_rel_ft, (4.0, -3.0, -2.0))

                sys_text = (cfg_dir / "systems.cfg").read_text(encoding="utf-8")
                self.assertIn("EffectFile:LIGHT_ASOBO_Landing", sys_text)
                sys_parsed = MSFSCSTParser.parse_file(str(cfg_dir / "systems.cfg"))
                _assert_triple_close(self, sys_parsed.lights[0].coords_msfs_rel_ft, (5.0, 0.0, 0.0))
                _assert_triple_close(self, sys_parsed.lights[0].rotation_pbh_deg, (15.0, 0.0, -10.0), tol=1e-2)

                cam_text = (cfg_dir / "cameras.cfg").read_text(encoding="utf-8")
                self.assertIn("; pilot eye", cam_text)
                self.assertIn("; custom zoom comment", cam_text)
                cam_parsed = MSFSCSTParser.parse_cameras_file(str(cfg_dir / "cameras.cfg"))
                _assert_triple_close(self, cam_parsed.eyepoint_ft, (-1.0, 0.0, 1.0))
                _assert_triple_close(self, cam_parsed.cameras[0].initial_xyz_m, (0.5, 0.2, 0.3), tol=1e-4)
                _assert_triple_close(self, cam_parsed.cameras[0].initial_pbh_deg, (-5.0, 0.0, 12.0), tol=1e-2)
                self.assertAlmostEqual(cam_parsed.cameras[0].initial_zoom, 2.0, delta=1e-2)

                att_parsed = MSFSAttachmentsCST.parse_attachments_file(str(cfg_dir / "attached_objects.cfg"))
                _assert_triple_close(self, att_parsed.attachments[0].attach_offset_ft, (2.0, 1.0, 0.5))
                _assert_triple_close(self, att_parsed.attachments[0].attach_pbh_deg, (0.0, 0.0, 90.0), tol=1e-2)

                # Greenfield synthesis with ENGINE, AERO, falsy zeros, quoting, and tag sanitization
                props.msfs_spatial_cfg_path = ""
                props.msfs_systems_cfg_path = ""
                props.msfs_cameras_cfg_path = ""
                props.msfs_configs.attached_objects_cfg_path = ""
                scene.unit_settings.scale_length = 1.0
                sp_gf = _ensure_coll(scene, "GF_Spatial")
                li_gf = _ensure_coll(scene, "GF_Lights")
                _create_cube("GF_Mesh", _ensure_coll(scene, "GF_LOD0"))
                gf_datum = _create_empty(
                    "GF_Datum", sp_gf, props={"msfs_id": "WEIGHT_AND_BALANCE:reference_datum_position"}
                )
                for obj in (
                    _create_empty(
                        "GF_Pilot",
                        sp_gf,
                        location=(0.0, 1.0, 0.5),
                        props={
                            "msfs_type": "PAYLOAD_STATION",
                            "msfs_weight_lbs": 0.0,
                            "msfs_station_name": 'Pilot "Left"',
                            "msfs_station_type": 0,
                        },
                    ),
                    _create_empty(
                        "GF_Door",
                        sp_gf,
                        location=(1.0, 0.0, 1.0),
                        props={"msfs_type": "EXIT", "msfs_open_rate": 0.0, "msfs_exit_type": 1},
                    ),
                    _create_empty("GF_Wheel", sp_gf, location=(0.0, 0.0, -2.0), props={"msfs_class": 0}),
                    _create_empty(
                        "GF_Engine",
                        sp_gf,
                        location=(0.0, 6.0 * FEET_TO_METERS, 0.5 * FEET_TO_METERS),
                        props={"msfs_type": "ENGINE", "msfs_engine_index": 0},
                    ),
                    _create_empty(
                        "GF_Aero",
                        sp_gf,
                        location=(0.0, 1.5 * FEET_TO_METERS, 0.25 * FEET_TO_METERS),
                        props={"msfs_type": "AERO", "msfs_key": "wing_apex_pos"},
                    ),
                ):
                    obj.parent = gf_datum
                _create_empty("GF_L0", li_gf, props={"msfs_light_index": 5})
                _create_empty(
                    "GF_L1",
                    li_gf,
                    location=(1.0, 0.0, 0.0),
                    props={
                        "msfs_light_index": 0,
                        "msfs_em_mesh": "NAV_MESH#BAD;TXT\r\n",
                        "msfs_effect_file": "FX_BEACON\n#EVIL",
                    },
                )
                _update_view_layer()

                pkg_gf = Path(tmp_dir, "Pkg_GF")
                ok_gf, msg_gf = MSFSExporter.export_project_package(bpy.context, str(pkg_gf), "GF")
                self.assertTrue(ok_gf, msg_gf)
                gf_fm_text = (pkg_gf / "config" / "flight_model.cfg").read_text(encoding="utf-8")
                self.assertIn("station_load.0 = 0,", gf_fm_text)
                self.assertIn("\"Pilot 'Left'\"", gf_fm_text)
                self.assertIn("exit.0 = 0,", gf_fm_text)
                self.assertIn("point.0 = 0,", gf_fm_text)
                self.assertIn("[GENERALENGINEDATA]", gf_fm_text)
                self.assertIn("Engine.0 = 6, 0, 0.5", gf_fm_text)
                self.assertIn("wing_apex_pos = 1.5, 0, 0.25", gf_fm_text)
                self.assertIn("static_cg_height = 6.56", gf_fm_text)
                gf_sys_text = (pkg_gf / "config" / "systems.cfg").read_text(encoding="utf-8")
                self.assertIn("lightdef.1 = Type:3#Index:0#", gf_sys_text)
                self.assertIn("#EmMesh:NAV_MESHBADTXT", gf_sys_text)
                self.assertIn("#EffectFile:FX_BEACONEVIL", gf_sys_text)

                # Bare-key roundtrip invokes parse_file exactly once
                bare_fm = src_dir / "bare_fm.cfg"
                bare_fm.write_text(
                    "[WEIGHT_AND_BALANCE]\r\nreference_datum_position = 0, 0, 0\r\n"
                    "[CONTACT_POINTS]\r\npoint.0 = 1, 0, 0, 0, 1500, 0, 0.5, 30, 0.2, 2.5, 0.8\r\n",
                    encoding="utf-8",
                )
                bare_sp = _ensure_coll(scene, "Bare_Spatial")
                bare_d = _create_empty(
                    "Bare_D", bare_sp, props={"msfs_id": "WEIGHT_AND_BALANCE:reference_datum_position"}
                )
                bare_w = _create_empty(
                    "Bare_W",
                    bare_sp,
                    location=(0.0, 3.0 * FEET_TO_METERS, -1.0 * FEET_TO_METERS),
                    props={"msfs_id": "point.0", "msfs_type": "CONTACT_POINT"},
                )
                bare_w.parent = bare_d
                props.msfs_spatial_cfg_path = str(bare_fm)
                _update_view_layer()
                bare_cfg_dir = Path(tmp_dir, "bare_out")
                bare_cfg_dir.mkdir()
                with patch.object(MSFSCSTParser, "parse_file", wraps=MSFSCSTParser.parse_file) as spy_once:
                    self.assertTrue(_export_flight_model_cfg(bpy.data, str(bare_cfg_dir), "Bare", 1.0, props))
                self.assertEqual(spy_once.call_count, 1)
                bare_pt = MSFSCSTParser.parse_file(str(bare_cfg_dir / "flight_model.cfg")).get_point_by_id(
                    "CONTACT_POINTS:point.0"
                )
                assert bare_pt is not None
                _assert_triple_close(self, bare_pt.coords_msfs_rel_ft, (3.0, 0.0, -1.0))
