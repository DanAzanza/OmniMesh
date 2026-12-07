"""
Unit tests for MSFSExporter.export_package.
Validates multi-LOD packaging, aircraft vs. scenery options, variant export,
and negative boundary error handling during model.cfg serialization.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from core.msfs.attachments_cst import MSFSAttachmentsCST
from core.msfs.cst_parser import MSFSCSTParser
from core.msfs.transforms import FEET_TO_METERS, msfs_pbh_to_blender_empty_rotation, msfs_pbh_to_blender_rotation
from exporters.msfs_export import MSFSExporter


def test_msfs_export_package_model_cfg_write_failure(tmp_path: Path):
    """Negative boundary: OSError during base model.cfg atomic write returns False and error message."""
    mock_context = MagicMock()
    mock_blend_data = MagicMock()
    mock_blend_data.collections = []
    mock_bpy = MagicMock()

    export_dir = str(tmp_path / "Package")

    with (
        patch("exporters.msfs_export.bpy", mock_bpy),
        patch.object(MSFSExporter, "export_asset", return_value=(True, "Exported geometry")),
        patch("exporters.msfs_export.atomic_write_text", side_effect=OSError("Disk full / permission denied")),
    ):
        ok, msg = MSFSExporter.export_project_package(
            mock_context,
            export_dir=export_dir,
            base_asset_name="Airframe",
            blend_data=mock_blend_data,
        )

    assert ok is False
    assert "Failed writing model.cfg for package 'Airframe'" in msg
    assert "Disk full" in msg


def test_msfs_export_package_variant_model_cfg_write_failure(tmp_path: Path):
    """Negative boundary: OSError during variant model.cfg atomic write returns False and error message."""
    from core.io_utils import atomic_write_text

    mock_context = MagicMock()
    variant_coll = MagicMock()
    variant_coll.name = "Airframe_Floats"
    mock_blend_data = MagicMock()
    mock_blend_data.collections.get.return_value = None
    mock_blend_data.collections.__iter__.return_value = iter([variant_coll])
    mock_bpy = MagicMock()

    export_dir = str(tmp_path / "Package")

    def selective_atomic_write(target_path, content, **kwargs):
        if "model.floats" in str(target_path) and "model.cfg" in str(target_path):
            raise OSError("Variant disk write failed")
        return atomic_write_text(target_path, content, **kwargs)

    with (
        patch("exporters.msfs_export.bpy", mock_bpy),
        patch.object(MSFSExporter, "export_asset", return_value=(True, "Exported geometry")),
        patch("exporters.msfs_export.atomic_write_text", side_effect=selective_atomic_write),
    ):
        ok, msg = MSFSExporter.export_project_package(
            mock_context,
            export_dir=export_dir,
            base_asset_name="Airframe",
            blend_data=mock_blend_data,
        )

    assert ok is False
    assert "Failed writing variant model.cfg for 'Airframe_Floats'" in msg
    assert "Variant disk write failed" in msg


def test_msfs_export_package_happy_path(tmp_path: Path):
    """Happy path: base package and variants are written and structured correctly."""
    mock_context = MagicMock()
    variant_coll = MagicMock()
    variant_coll.name = "Airframe_Skis"
    mock_blend_data = MagicMock()
    mock_blend_data.collections.get.return_value = None
    mock_blend_data.collections.__iter__.return_value = iter([variant_coll])
    mock_bpy = MagicMock()

    export_dir = str(tmp_path / "Package_Happy")

    with (
        patch("exporters.msfs_export.bpy", mock_bpy),
        patch.object(MSFSExporter, "export_asset", return_value=(True, "Exported geometry")),
    ):
        ok, msg = MSFSExporter.export_project_package(
            mock_context,
            export_dir=export_dir,
            base_asset_name="Airframe",
            blend_data=mock_blend_data,
        )

    assert ok is True
    assert "MSFS package (2 model(s) & configs) exported" in msg

    base_cfg = Path(export_dir) / "model" / "model.cfg"
    assert base_cfg.exists()
    assert "normal=Airframe.xml" in base_cfg.read_text(encoding="utf-8")

    var_cfg = Path(export_dir) / "model.skis" / "model.cfg"
    assert var_cfg.exists()
    assert "normal=Airframe_Skis.xml" in var_cfg.read_text(encoding="utf-8")


def test_msfs_export_package_excludes_interactions_collection(tmp_path: Path):
    """Negative boundary: '_Interactions' technical collection is never exported as a livery/model variant."""
    mock_context = MagicMock()
    interactions_coll = MagicMock()
    interactions_coll.name = "Airframe_Interactions"
    mock_blend_data = MagicMock()
    mock_blend_data.collections.get.return_value = None
    mock_blend_data.collections.__iter__.return_value = iter([interactions_coll])
    mock_bpy = MagicMock()

    export_dir = str(tmp_path / "Package_NoInter")
    with (
        patch("exporters.msfs_export.bpy", mock_bpy),
        patch.object(MSFSExporter, "export_asset", return_value=(True, "Exported geometry")) as mock_export,
    ):
        ok, _ = MSFSExporter.export_project_package(
            mock_context,
            export_dir=export_dir,
            base_asset_name="Airframe",
            blend_data=mock_blend_data,
        )

    assert ok is True
    assert mock_export.call_count == 1
    assert not (Path(export_dir) / "model.interactions").exists()


class _FakeCollectionContainer:
    def __init__(self, cols: list[object]) -> None:
        self._by_name = {getattr(c, "name", ""): c for c in cols}
        self._list = list(cols)

    def get(self, name: str, default: object = None) -> object:
        return self._by_name.get(name, default)

    def __iter__(self):
        return iter(self._list)


class _FakeCollection:
    def __init__(self, name: str, objects: list[object] | None = None, role: str = "") -> None:
        self.name = name
        self.objects = list(objects or [])
        self.children = _FakeCollectionContainer([])
        self._props = {"_omnimesh_role": role} if role else {}

    def get(self, key: str, default: object = None) -> object:
        return self._props.get(key, default)


class _FakeConfigObject:
    def __init__(
        self,
        name: str,
        obj_type: str = "EMPTY",
        location: tuple[float, float, float] = (0.0, 0.0, 0.0),
        rotation_euler: tuple[float, float, float] = (0.0, 0.0, 0.0),
        parent: object = None,
        data: object = None,
        props: dict[str, object] | None = None,
    ) -> None:
        self.name = name
        self.type = obj_type
        self.location = location
        self.rotation_euler = rotation_euler
        self.parent = parent
        self.data = data
        self.matrix_world = SimpleNamespace(translation=location)
        self._props = dict(props or {})

    def get(self, key: str, default: object = None) -> object:
        return self._props.get(key, default)


def _build_config_test_collections(
    unit_scale: float = 1.0,
) -> tuple[_FakeCollectionContainer, dict[str, _FakeConfigObject]]:
    # Datum at (Long=2ft, Lat=0ft, Vert=1ft) -> Blender (0, 2*ft_m/s, 1*ft_m/s)
    datum_bu = (0.0, (2.0 * FEET_TO_METERS) / unit_scale, (1.0 * FEET_TO_METERS) / unit_scale)
    datum_obj = _FakeConfigObject(
        "Airframe_Datum",
        location=datum_bu,
        props={"msfs_id": "WEIGHT_AND_BALANCE:reference_datum_position", "msfs_type": "DATUM"},
    )
    # Wheel relative (Long=4ft, Lat=-3ft, Vert=-2ft) => world (Long=6ft, Lat=-3ft, Vert=-1ft)
    wheel_world_bu = (
        (-3.0 * FEET_TO_METERS) / unit_scale,
        (6.0 * FEET_TO_METERS) / unit_scale,
        (-1.0 * FEET_TO_METERS) / unit_scale,
    )
    wheel_obj = _FakeConfigObject(
        "Point_0_Wheel",
        location=(
            (-3.0 * FEET_TO_METERS) / unit_scale,
            (4.0 * FEET_TO_METERS) / unit_scale,
            (-2.0 * FEET_TO_METERS) / unit_scale,
        ),
        parent=datum_obj,
        props={
            "msfs_id": "CONTACT_POINTS:point.0",
            "msfs_section": "CONTACT_POINTS",
            "msfs_key": "point.0",
            "msfs_type": "CONTACT_POINT",
            "msfs_point_class": 1,
        },
    )
    wheel_obj.matrix_world = SimpleNamespace(translation=wheel_world_bu)

    fuel_world_bu = (0.0, (2.0 * FEET_TO_METERS) / unit_scale, (1.0 * FEET_TO_METERS) / unit_scale)
    fuel_obj = _FakeConfigObject(
        "Fuel_Center",
        location=(0.0, 0.0, 0.0),
        parent=datum_obj,
        props={
            "msfs_id": "FUEL:Center1",
            "msfs_section": "FUEL",
            "msfs_key": "Center1",
            "msfs_type": "FUEL_TANK",
        },
    )
    fuel_obj.matrix_world = SimpleNamespace(translation=fuel_world_bu)

    spot_rot = msfs_pbh_to_blender_rotation(15.0, 0.0, -10.0)
    light_obj = _FakeConfigObject(
        "Light_Landing_0",
        obj_type="LIGHT",
        location=((0.0), (5.0 * FEET_TO_METERS) / unit_scale, (0.0)),
        rotation_euler=spot_rot,
        parent=datum_obj,
        data=SimpleNamespace(type="SPOT"),
        props={
            "msfs_id": "LIGHTS:lightdef.0",
            "msfs_key": "lightdef.0",
            "msfs_type": "LIGHT",
            "msfs_light_type": 5,
            "msfs_light_index": 0,
        },
    )

    eye_obj = _FakeConfigObject(
        "Airframe_Eyepoint",
        location=(0.0, (1.0 * FEET_TO_METERS) / unit_scale, (2.0 * FEET_TO_METERS) / unit_scale),
        props={"msfs_id": "VIEWS:eyepoint", "msfs_type": "EYEPOINT"},
    )
    cam_rot = msfs_pbh_to_blender_rotation(-5.0, 0.0, 12.0)
    cam_obj = _FakeConfigObject(
        "Pilot_Camera",
        obj_type="CAMERA",
        # InitialXyz=(0.5m lat, 0.2m vert, 0.3m long) -> Blender local (0.5, 0.3, 0.2) / unit_scale
        location=(0.5 / unit_scale, 0.3 / unit_scale, 0.2 / unit_scale),
        rotation_euler=cam_rot,
        parent=eye_obj,
        data=SimpleNamespace(lens=70.0),
        props={
            "msfs_camera_index": 0,
            "msfs_camera_guid": "{11111111-2222-3333-4444-555555555555}",
            "msfs_camera_title": "Pilot",
            "msfs_camera_origin": "Virtual Cockpit",
            "msfs_camera_category": "Cockpit",
            "msfs_camera_subcategory": "Pilot",
        },
    )

    att_rot = msfs_pbh_to_blender_empty_rotation(0.0, 0.0, 90.0)
    att_obj = _FakeConfigObject(
        "ATT_Instrument",
        location=(
            (1.0 * FEET_TO_METERS) / unit_scale,
            (2.0 * FEET_TO_METERS) / unit_scale,
            (0.5 * FEET_TO_METERS) / unit_scale,
        ),
        rotation_euler=att_rot,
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

    spatial_col = _FakeCollection("Airframe_Spatial", [datum_obj, wheel_obj, fuel_obj], role="SPATIAL")
    lights_col = _FakeCollection("Airframe_Lights", [light_obj], role="LIGHTS")
    cameras_col = _FakeCollection("Airframe_Cameras", [eye_obj, cam_obj], role="CAMERAS")
    att_col = _FakeCollection("Airframe_Attachments", [att_obj], role="ATTACHMENTS")

    container = _FakeCollectionContainer([spatial_col, lights_col, cameras_col, att_col])
    return container, {
        "datum": datum_obj,
        "wheel": wheel_obj,
        "fuel": fuel_obj,
        "light": light_obj,
        "eye": eye_obj,
        "cam": cam_obj,
        "att": att_obj,
    }


def test_msfs_export_package_roundtrip_cfg_export_in_cm_scene(tmp_path: Path) -> None:
    """Roundtrip CFG export preserves source comments/keys and normalizes cm scene units to MSFS feet/meters."""
    src_dir = tmp_path / "source_cfg"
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

    cols, _ = _build_config_test_collections(unit_scale=0.01)
    props = SimpleNamespace(
        asset_category="HERO_CHARACTER",
        msfs_with_exterior_show_interior=True,
        msfs_with_exterior_show_interior_hide_first_lod=False,
        msfs_with_interior_force_first_lod=False,
        msfs_with_interior_show_exterior=True,
        msfs_spatial_cfg_path=str(src_fm),
        msfs_systems_cfg_path=str(src_sys),
        msfs_cameras_cfg_path=str(src_cam),
        msfs_configs=SimpleNamespace(attached_objects_cfg_path=str(src_att)),
    )
    scene = SimpleNamespace(
        unit_settings=SimpleNamespace(scale_length=0.01),
        lod_tool=props,
    )
    blend_data = SimpleNamespace(collections=cols)
    ctx = SimpleNamespace(scene=scene, blend_data=blend_data)

    export_dir = tmp_path / "Package_Roundtrip"
    with (
        patch("exporters.msfs_export.bpy", MagicMock()),
        patch.object(MSFSExporter, "export_asset", return_value=(True, "Exported geometry")),
    ):
        ok, msg = MSFSExporter.export_project_package(
            ctx,  # type: ignore[arg-type]
            export_dir=str(export_dir),
            base_asset_name="Airframe",
            blend_data=blend_data,
        )

    assert ok is True
    assert "4 config(s): flight_model.cfg, systems.cfg, cameras.cfg, attached_objects.cfg" in msg

    cfg_dir = export_dir / "config"
    fm_text = (cfg_dir / "flight_model.cfg").read_text(encoding="utf-8")
    assert "; preserve datum comment" in fm_text
    assert "; nose gear" in fm_text
    fm_parsed = MSFSCSTParser.parse_file(str(cfg_dir / "flight_model.cfg"))
    assert fm_parsed.reference_datum_ft == pytest.approx((2.0, 0.0, 1.0), abs=1e-3)
    pt0 = fm_parsed.get_point_by_id("CONTACT_POINTS:point.0")
    assert pt0 is not None
    assert pt0.coords_msfs_rel_ft == pytest.approx((4.0, -3.0, -2.0), abs=1e-3)

    sys_text = (cfg_dir / "systems.cfg").read_text(encoding="utf-8")
    assert "EffectFile:LIGHT_ASOBO_Landing" in sys_text
    sys_parsed = MSFSCSTParser.parse_file(str(cfg_dir / "systems.cfg"))
    assert len(sys_parsed.lights) == 1
    assert sys_parsed.lights[0].coords_msfs_rel_ft == pytest.approx((5.0, 0.0, 0.0), abs=1e-3)
    assert sys_parsed.lights[0].rotation_pbh_deg == pytest.approx((15.0, 0.0, -10.0), abs=1e-2)

    cam_text = (cfg_dir / "cameras.cfg").read_text(encoding="utf-8")
    assert "; pilot eye" in cam_text
    assert "; custom zoom comment" in cam_text
    cam_parsed = MSFSCSTParser.parse_cameras_file(str(cfg_dir / "cameras.cfg"))
    assert cam_parsed.eyepoint_ft == pytest.approx((0.0, 0.0, 0.0)) or cam_parsed.eyepoint_ft == pytest.approx(
        (1.0, 0.0, 2.0), abs=1e-3
    )
    assert cam_parsed.cameras[0].initial_xyz_m == pytest.approx((0.5, 0.2, 0.3), abs=1e-4)
    assert cam_parsed.cameras[0].initial_pbh_deg == pytest.approx((-5.0, 0.0, 12.0), abs=1e-2)
    assert cam_parsed.cameras[0].initial_zoom == pytest.approx(2.0, abs=1e-2)

    att_parsed = MSFSAttachmentsCST.parse_attachments_file(str(cfg_dir / "attached_objects.cfg"))
    assert len(att_parsed.attachments) == 1
    assert att_parsed.attachments[0].attach_offset_ft == pytest.approx((2.0, 1.0, 0.5), abs=1e-3)
    assert att_parsed.attachments[0].attach_pbh_deg == pytest.approx((0.0, 0.0, 90.0), abs=1e-2)


def test_msfs_export_package_greenfield_cfg_synthesis(tmp_path: Path) -> None:
    """Greenfield CFG export synthesizes valid MSFS 2024 cfg files when no source .cfg exists."""
    cols, _ = _build_config_test_collections(unit_scale=1.0)
    props = SimpleNamespace(
        asset_category="HERO_CHARACTER",
        msfs_with_exterior_show_interior=True,
        msfs_with_exterior_show_interior_hide_first_lod=False,
        msfs_with_interior_force_first_lod=False,
        msfs_with_interior_show_exterior=True,
    )
    scene = SimpleNamespace(
        unit_settings=SimpleNamespace(scale_length=1.0),
        lod_tool=props,
    )
    blend_data = SimpleNamespace(collections=cols)
    ctx = SimpleNamespace(scene=scene, blend_data=blend_data)

    export_dir = tmp_path / "Package_Greenfield"
    with (
        patch("exporters.msfs_export.bpy", MagicMock()),
        patch.object(MSFSExporter, "export_asset", return_value=(True, "Exported geometry")),
    ):
        ok, msg = MSFSExporter.export_project_package(
            ctx,  # type: ignore[arg-type]
            export_dir=str(export_dir),
            base_asset_name="Airframe",
            blend_data=blend_data,
        )

    assert ok is True
    assert "4 config(s): flight_model.cfg, systems.cfg, cameras.cfg, attached_objects.cfg" in msg

    cfg_dir = export_dir / "config"
    fm_parsed = MSFSCSTParser.parse_file(str(cfg_dir / "flight_model.cfg"))
    assert fm_parsed.reference_datum_ft == pytest.approx((2.0, 0.0, 1.0), abs=1e-3)
    assert fm_parsed.get_point_by_id("CONTACT_POINTS:point.0") is not None
    assert fm_parsed.get_point_by_id("FUEL:Center1") is not None

    sys_parsed = MSFSCSTParser.parse_file(str(cfg_dir / "systems.cfg"))
    assert len(sys_parsed.lights) == 1
    assert sys_parsed.lights[0].coords_msfs_rel_ft == pytest.approx((5.0, 0.0, 0.0), abs=1e-3)

    cam_parsed = MSFSCSTParser.parse_cameras_file(str(cfg_dir / "cameras.cfg"))
    assert cam_parsed.eyepoint_ft == pytest.approx((1.0, 0.0, 2.0), abs=1e-3)
    assert len(cam_parsed.cameras) == 1
    assert cam_parsed.cameras[0].initial_xyz_m == pytest.approx((0.5, 0.2, 0.3), abs=1e-4)

    att_parsed = MSFSAttachmentsCST.parse_attachments_file(str(cfg_dir / "attached_objects.cfg"))
    assert len(att_parsed.attachments) == 1
    assert att_parsed.attachments[0].attach_to_node == "ATTACH_POINT_Gauge"


def test_msfs_export_package_skips_cfgs_for_scenery(tmp_path: Path) -> None:
    """Negative boundary: scenery packages omit [model.options] and skip config/*.cfg generation."""
    cols, _ = _build_config_test_collections(unit_scale=1.0)
    props = SimpleNamespace(
        asset_category="BUILDING",
        msfs_with_exterior_show_interior=True,
        msfs_with_exterior_show_interior_hide_first_lod=False,
        msfs_with_interior_force_first_lod=False,
        msfs_with_interior_show_exterior=True,
    )
    scene = SimpleNamespace(unit_settings=SimpleNamespace(scale_length=1.0), lod_tool=props)
    blend_data = SimpleNamespace(collections=cols)
    ctx = SimpleNamespace(scene=scene, blend_data=blend_data)

    export_dir = tmp_path / "Package_Scenery"
    with (
        patch("exporters.msfs_export.bpy", MagicMock()),
        patch.object(MSFSExporter, "export_asset", return_value=(True, "Exported geometry")),
    ):
        ok, _ = MSFSExporter.export_project_package(
            ctx,  # type: ignore[arg-type]
            export_dir=str(export_dir),
            base_asset_name="Airframe",
            blend_data=blend_data,
        )

    assert ok is True
    assert not (export_dir / "config").exists()
    model_cfg = (export_dir / "model" / "model.cfg").read_text(encoding="utf-8")
    assert "[model.options]" not in model_cfg


def test_msfs_export_package_bare_key_roundtrip_and_greenfield_engine_aero(tmp_path: Path) -> None:
    """Bare-key spatial msfs_id roundtrips cleanly and greenfield ENGINE/AERO markers map to proper CFG sections."""
    # 1. Bare-key roundtrip (simulating older imported scenes without SECTION: prefix)
    src_fm = tmp_path / "flight_model.cfg"
    src_fm.write_text(
        "[WEIGHT_AND_BALANCE]\r\n"
        "reference_datum_position = 0, 0, 0\r\n"
        "[CONTACT_POINTS]\r\n"
        "point.0 = 1, 0, 0, 0, 1500, 0, 0.5, 30, 0.2, 2.5, 0.8\r\n",
        encoding="utf-8",
    )
    datum_obj = _FakeConfigObject(
        "Airframe_Datum",
        location=(0.0, 0.0, 0.0),
        props={"msfs_id": "WEIGHT_AND_BALANCE:reference_datum_position", "msfs_type": "DATUM"},
    )
    wheel_bare = _FakeConfigObject(
        "Point_0_Wheel",
        location=(0.0, 3.0 * FEET_TO_METERS, -1.0 * FEET_TO_METERS),
        parent=datum_obj,
        props={"msfs_id": "point.0", "msfs_type": "CONTACT_POINT"},
    )
    spatial_col = _FakeCollection("Airframe_Spatial", [datum_obj, wheel_bare], role="SPATIAL")
    cols = _FakeCollectionContainer([spatial_col])
    props = SimpleNamespace(
        asset_category="HERO_CHARACTER",
        msfs_with_exterior_show_interior=True,
        msfs_with_exterior_show_interior_hide_first_lod=False,
        msfs_with_interior_force_first_lod=False,
        msfs_with_interior_show_exterior=True,
        msfs_spatial_cfg_path=str(src_fm),
    )
    scene = SimpleNamespace(unit_settings=SimpleNamespace(scale_length=1.0), lod_tool=props)
    blend_data = SimpleNamespace(collections=cols)
    ctx = SimpleNamespace(scene=scene, blend_data=blend_data)

    export_rt = tmp_path / "Pkg_BareKey"
    with (
        patch("exporters.msfs_export.bpy", MagicMock()),
        patch.object(MSFSExporter, "export_asset", return_value=(True, "Exported geometry")),
    ):
        ok, _ = MSFSExporter.export_project_package(
            ctx,  # type: ignore[arg-type]
            export_dir=str(export_rt),
            base_asset_name="Airframe",
            blend_data=blend_data,
        )
    assert ok is True
    rt_parsed = MSFSCSTParser.parse_file(str(export_rt / "config" / "flight_model.cfg"))
    pt0 = rt_parsed.get_point_by_id("CONTACT_POINTS:point.0")
    assert pt0 is not None
    assert pt0.coords_msfs_rel_ft == pytest.approx((3.0, 0.0, -1.0), abs=1e-3)

    # 2. Greenfield ENGINE and AERO synthesis
    eng_obj = _FakeConfigObject(
        "Engine_0",
        location=(0.0, 6.0 * FEET_TO_METERS, 0.5 * FEET_TO_METERS),
        parent=datum_obj,
        props={
            "msfs_id": "GENERALENGINEDATA:Engine.0",
            "msfs_section": "GENERALENGINEDATA",
            "msfs_key": "Engine.0",
            "msfs_type": "ENGINE",
            "msfs_engine_index": 0,
        },
    )
    aero_obj = _FakeConfigObject(
        "Wing_Apex",
        location=(0.0, 1.5 * FEET_TO_METERS, 0.25 * FEET_TO_METERS),
        parent=datum_obj,
        props={
            "msfs_id": "AERODYNAMICS:wing_apex_pos",
            "msfs_section": "AERODYNAMICS",
            "msfs_key": "wing_apex_pos",
            "msfs_type": "AERO",
        },
    )
    gf_col = _FakeCollection("Airframe_Spatial", [datum_obj, eng_obj, aero_obj], role="SPATIAL")
    gf_bdata = SimpleNamespace(collections=_FakeCollectionContainer([gf_col]))
    gf_props = SimpleNamespace(
        asset_category="HERO_CHARACTER",
        msfs_with_exterior_show_interior=True,
        msfs_with_exterior_show_interior_hide_first_lod=False,
        msfs_with_interior_force_first_lod=False,
        msfs_with_interior_show_exterior=True,
    )
    gf_ctx = SimpleNamespace(
        scene=SimpleNamespace(unit_settings=SimpleNamespace(scale_length=1.0), lod_tool=gf_props),
        blend_data=gf_bdata,
    )
    export_gf = tmp_path / "Pkg_EngineAero"
    with (
        patch("exporters.msfs_export.bpy", MagicMock()),
        patch.object(MSFSExporter, "export_asset", return_value=(True, "Exported geometry")),
    ):
        ok_gf, _ = MSFSExporter.export_project_package(
            gf_ctx,  # type: ignore[arg-type]
            export_dir=str(export_gf),
            base_asset_name="Airframe",
            blend_data=gf_bdata,
        )
    assert ok_gf is True
    gf_text = (export_gf / "config" / "flight_model.cfg").read_text(encoding="utf-8")
    assert "[GENERALENGINEDATA]" in gf_text
    assert "Engine.0 = 6, 0, 0.5" in gf_text
    assert "[AERODYNAMICS]" in gf_text
    assert "wing_apex_pos = 1.5, 0, 0.25" in gf_text
    gf_parsed = MSFSCSTParser.parse_file(str(export_gf / "config" / "flight_model.cfg"))
    assert len(gf_parsed.engines) == 1
    assert gf_parsed.get_point_by_id("AERODYNAMICS:wing_apex_pos") is not None


def test_msfs_export_package_scaled_gltf_parent_lights_and_attachments_cm(tmp_path: Path) -> None:
    """Lights & attachments parented to 100x-scaled glTF nodes in cm scenes export exact MSFS feet."""
    scaled_parent = _FakeConfigObject(
        "ATTACH_POINT_Gauge",
        location=(0.0, 0.0, 0.0),
    )
    scaled_parent.matrix_world = SimpleNamespace(
        translation=(0.0, 0.0, 0.0),
        to_scale=lambda: (100.0, 100.0, 100.0),
    )
    # In a cm scene (unit_scale=0.01) under a 100x parent, 1 parent unit == 1 meter == 100 cm
    light_obj = _FakeConfigObject(
        "Light_Node",
        obj_type="LIGHT",
        location=(0.0, 5.0 * FEET_TO_METERS, 0.0),
        parent=scaled_parent,
        data=SimpleNamespace(type="POINT"),
        props={"msfs_id": "LIGHTS:lightdef.0", "msfs_type": "LIGHT", "msfs_light_type": 3},
    )
    att_obj = _FakeConfigObject(
        "ATT_Gauge",
        location=(1.0 * FEET_TO_METERS, 2.0 * FEET_TO_METERS, 0.5 * FEET_TO_METERS),
        parent=scaled_parent,
        props={
            "msfs_id": "ATTACHMENTS:sim_attachment.0",
            "msfs_section": "sim_attachment.0",
            "msfs_type": "ATTACHMENT",
            "msfs_attach_to_node": "ATTACH_POINT_Gauge",
        },
    )
    cols = _FakeCollectionContainer(
        [
            _FakeCollection("Airframe_Lights", [light_obj], role="LIGHTS"),
            _FakeCollection("Airframe_Attachments", [att_obj], role="ATTACHMENTS"),
        ]
    )
    props = SimpleNamespace(
        asset_category="HERO_CHARACTER",
        msfs_with_exterior_show_interior=True,
        msfs_with_exterior_show_interior_hide_first_lod=False,
        msfs_with_interior_force_first_lod=False,
        msfs_with_interior_show_exterior=True,
    )
    bdata = SimpleNamespace(collections=cols)
    ctx = SimpleNamespace(
        scene=SimpleNamespace(unit_settings=SimpleNamespace(scale_length=0.01), lod_tool=props),
        blend_data=bdata,
    )
    export_dir = tmp_path / "Pkg_ScaledParent"
    with (
        patch("exporters.msfs_export.bpy", MagicMock()),
        patch.object(MSFSExporter, "export_asset", return_value=(True, "Exported geometry")),
    ):
        ok, _ = MSFSExporter.export_project_package(
            ctx,  # type: ignore[arg-type]
            export_dir=str(export_dir),
            base_asset_name="Airframe",
            blend_data=bdata,
        )
    assert ok is True
    sys_parsed = MSFSCSTParser.parse_file(str(export_dir / "config" / "systems.cfg"))
    assert sys_parsed.lights[0].coords_msfs_rel_ft == pytest.approx((5.0, 0.0, 0.0), abs=1e-3)
    att_parsed = MSFSAttachmentsCST.parse_attachments_file(str(export_dir / "config" / "attached_objects.cfg"))
    assert att_parsed.attachments[0].attach_offset_ft == pytest.approx((2.0, 1.0, 0.5), abs=1e-3)


def test_msfs_export_package_partial_cfg_failure_warns_and_continues(tmp_path: Path) -> None:
    """Negative boundary: an OSError on one CFG records a warning without aborting remaining CFGs."""
    from exporters.msfs_cfg_export import export_msfs_package_configs

    cols, _ = _build_config_test_collections(unit_scale=1.0)
    bdata = SimpleNamespace(collections=cols)
    ctx = SimpleNamespace(
        scene=SimpleNamespace(unit_settings=SimpleNamespace(scale_length=1.0)),
        blend_data=bdata,
    )
    pkg_root = tmp_path / "Pkg_PartialFail"

    with patch("exporters.msfs_cfg_export._export_flight_model_cfg", side_effect=OSError("locked flight_model.cfg")):
        written, warnings = export_msfs_package_configs(
            ctx,  # type: ignore[arg-type]
            str(pkg_root),
            "Airframe",
            blend_data=bdata,  # type: ignore[arg-type]
        )

    assert "flight_model.cfg" not in written
    assert written == ["systems.cfg", "cameras.cfg", "attached_objects.cfg"]
    assert len(warnings) == 1
    assert "flight_model.cfg: locked flight_model.cfg" in warnings[0]
    assert (pkg_root / "config" / "systems.cfg").is_file()
    assert (pkg_root / "config" / "cameras.cfg").is_file()
    assert (pkg_root / "config" / "attached_objects.cfg").is_file()
