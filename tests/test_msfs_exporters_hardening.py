"""Wave 4B hardening tests for MSFS glTF and CFG exporters."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import math
import os
from pathlib import Path
from typing import TYPE_CHECKING, cast
from unittest.mock import MagicMock, patch

if TYPE_CHECKING:
    import bpy

    _ObjT = bpy.types.Object
    _BDataT = bpy.types.BlendData
else:
    _ObjT = object
    _BDataT = object


def _as_obj(obj: object) -> _ObjT:
    return cast("_ObjT", obj)


def _as_bdata(bdata: object) -> _BDataT:
    return cast("_BDataT", bdata)


from exporters._msfs_cfg_helpers import (
    read_obj_euler_xyz,
    relative_pos_bu,
    synthesize_flight_model_cfg,
    synthesize_systems_cfg,
)
from exporters.msfs_cfg_export import (
    _export_attached_objects_cfg,
    _export_cameras_cfg,
    _export_flight_model_cfg,
)
from exporters.msfs_export import MSFSExporter


class _FakeMatrix:
    def __init__(
        self, tx: float = 0.0, ty: float = 0.0, tz: float = 0.0, rx: float = 0.0, ry: float = 0.0, rz: float = 0.0
    ) -> None:
        self.translation: tuple[float, float, float] = (tx, ty, tz)
        self._euler: tuple[float, float, float] = (rx, ry, rz)
        self.scale: tuple[float, float, float] = (1.0, 1.0, 1.0)

    def to_euler(self, order: str = "XYZ") -> tuple[float, float, float]:
        _ = order
        return self._euler

    def to_scale(self) -> tuple[float, float, float]:
        return self.scale

    def inverted(self) -> _FakeMatrix:
        return _FakeInvMatrix(*self.translation)


class _FakeDelta:
    def __init__(self, x: float, y: float, z: float) -> None:
        self.translation = (x, y, z)


class _FakeInvMatrix(_FakeMatrix):
    def __matmul__(self, other: _FakeMatrix) -> _FakeDelta:
        ox, oy, oz = other.translation
        ix, iy, iz = self.translation
        return _FakeDelta(ox - ix, oy - iy, oz - iz)


class _FakeObj:
    def __init__(
        self,
        name: str,
        obj_type: str = "EMPTY",
        *,
        location: tuple[float, float, float] = (0.0, 0.0, 0.0),
        euler: tuple[float, float, float] = (0.0, 0.0, 0.0),
        matrix_euler: tuple[float, float, float] | None = None,
        world_pos: tuple[float, float, float] | None = None,
        rotation_mode: str = "XYZ",
        props: dict[str, object] | None = None,
        parent: _FakeObj | None = None,
        parent_type: str = "OBJECT",
        data: object = None,
    ) -> None:
        self.name = name
        self.type = obj_type
        self.location = list(location)
        self.rotation_euler = list(euler)
        self.rotation_mode = rotation_mode
        self.scale = (1.0, 1.0, 1.0)
        self.parent = parent
        self.parent_type = parent_type
        self.data = data
        self.hide_viewport = False
        self._hidden_layer = False
        self._selected = False
        self.users_collection: list[object] = []
        self.modifiers: list[object] = []
        self.constraints: list[object] = []
        self._props: dict[str, object] = dict(props or {})
        wx, wy, wz = world_pos if world_pos is not None else location
        rx, ry, rz = matrix_euler if matrix_euler is not None else euler
        self.matrix_world = _FakeMatrix(wx, wy, wz, rx, ry, rz)

    def get(self, key: str, default: object = None) -> object:
        return self._props.get(key, default)

    def hide_get(self, view_layer: object = None) -> bool:
        _ = view_layer
        return self._hidden_layer

    def hide_set(self, val: bool, view_layer: object = None) -> None:
        _ = view_layer
        self._hidden_layer = val

    def select_set(self, val: bool) -> None:
        self._selected = val


@dataclass
class _FakeColDict:
    items_map: dict[str, _FakeCol] = field(default_factory=dict)

    def get(self, key: str, default: object = None) -> object:
        return self.items_map.get(key, default)

    def __iter__(self):
        return iter(self.items_map.values())

    def __contains__(self, key: str) -> bool:
        return key in self.items_map


@dataclass
class _FakeCol:
    name: str
    objects: list[object] = field(default_factory=list)
    children: _FakeColDict = field(default_factory=_FakeColDict)
    props: dict[str, object] = field(default_factory=dict)

    def get(self, key: str, default: object = None) -> object:
        return self.props.get(key, default)


@dataclass
class _FakeBlendData:
    collections: _FakeColDict
    objects: list[object] = field(default_factory=list)
    filepath: str = ""


class _FakeProps:
    def __init__(self, **overrides: object) -> None:
        self.asset_category: str = "AIRCRAFT"
        self.lods: list[object] = []
        self.cull_screen_size_pct: float = 0.5
        self.msfs_with_exterior_show_interior: bool = True
        self.msfs_with_exterior_show_interior_hide_first_lod: bool = False
        self.msfs_with_interior_force_first_lod: bool = False
        self.msfs_with_interior_show_exterior: bool = True
        self.msfs_spatial_cfg_path: str = ""
        self.msfs_systems_cfg_path: str = ""
        self.msfs_cameras_cfg_path: str = ""
        self.msfs_configs: object = None
        for k, v in overrides.items():
            setattr(self, k, v)


# ---------------------------------------------------------------------------
# msfs_export.py tests
# ---------------------------------------------------------------------------


def test_compute_msfs_lod_entries_tiny_equal_and_invalid_tiers() -> None:
    tiers: list[Mapping[str, object]] = [
        {"index": 0, "screen_size_pct": 100.0},
        {"index": 1, "screen_size_pct": 0.01},
        {"index": 2, "screen_size_pct": 0.01},
        {"index": 3, "screen_size_pct": 0.01},
    ]
    entries = MSFSExporter._compute_msfs_lod_entries("C172", tiers, cull_screen_size_pct=0.0)
    min_sizes = [float(cast(float, e["min_size"])) for e in entries]
    assert len(min_sizes) == 4
    assert all(min_sizes[i] > min_sizes[i + 1] for i in range(len(min_sizes) - 1)), min_sizes

    dirty_tiers: list[Mapping[str, object]] = [
        {"index": 0, "screen_size_pct": -5.0},
        {"index": 1, "screen_size_pct": math.nan},
        {"index": 2, "screen_size_pct": math.inf},
    ]
    dirty_entries = MSFSExporter._compute_msfs_lod_entries("C172", dirty_tiers, cull_screen_size_pct=-10.0)
    assert all(math.isfinite(float(cast(float, e["min_size"]))) for e in dirty_entries)
    assert all(float(cast(float, e["min_size"])) >= 0.0 for e in dirty_entries)


def test_export_asset_merge_xml_does_not_double_escape_ampersand(tmp_path: Path) -> None:
    mesh_data = MagicMock()
    mesh_data.polygons = [1]
    mesh_obj = _FakeObj("Hero_LOD0", "MESH", data=mesh_data)
    lod_col = _FakeCol("A&B_LOD0", objects=[mesh_obj])
    root_col = _FakeCol("A&B", children=_FakeColDict({"A&B_LOD0": lod_col}))
    bdata = _FakeBlendData(collections=_FakeColDict({"A&B": root_col, "A&B_LOD0": lod_col}))

    xml_path = tmp_path / "A&B.xml"
    xml_path.write_text(
        '<?xml version="1.0" encoding="utf-8" ?>\n'
        '<ModelInfo version="1.1" guid="{12345678-1234-1234-1234-1234567890AB}">\n'
        "    <LODS>\n"
        '        <LOD minSize="10" ModelFile="Old.gltf"/>\n'
        "    </LODS>\n"
        "</ModelInfo>\n",
        encoding="utf-8",
    )

    mock_bpy = MagicMock()
    mock_bpy.context.mode = "OBJECT"
    ctx = MagicMock()
    ctx.blend_data = bdata
    ctx.scene = MagicMock()
    ctx.scene.objects = None
    ctx.scene.unit_settings.scale_length = 1.0
    ctx.scene.lod_tool = _FakeProps()

    with patch("exporters.msfs_export.bpy", mock_bpy):
        ok, msg = MSFSExporter.export_asset(ctx, str(tmp_path), "A&B", blend_data=bdata)

    assert ok, msg
    content = xml_path.read_text(encoding="utf-8")
    assert "A&amp;B_LOD0.gltf" in content
    assert "&amp;amp;" not in content


def test_single_lod_tier_gltf_and_export_asset_armature_visibility_selection(tmp_path: Path) -> None:
    mesh_data = MagicMock()
    mesh_data.polygons = [1]
    arm_obj = _FakeObj("Hero_Arm", "ARMATURE", location=(1.0, 0.0, 0.0))
    arm_obj.hide_viewport = True
    arm_obj._hidden_layer = True
    arm_mod = MagicMock(type="ARMATURE", object=arm_obj)
    mesh_obj = _FakeObj("Hero_Mesh", "MESH", location=(2.0, 4.0, 6.0), parent=arm_obj, data=mesh_data)
    mesh_obj.modifiers = [arm_mod]

    lod_col = _FakeCol("C172_LOD0", objects=[mesh_obj, arm_obj])
    root_col = _FakeCol("C172", children=_FakeColDict({"C172_LOD0": lod_col}))
    bdata = _FakeBlendData(collections=_FakeColDict({"C172": root_col, "C172_LOD0": lod_col}))

    arm_was_visible_during_gltf: list[bool] = []
    mock_bpy = MagicMock()
    mock_bpy.context.mode = "OBJECT"

    def record_gltf(**kw: object) -> None:
        _ = kw
        arm_was_visible_during_gltf.append(
            (not arm_obj.hide_viewport) and (not arm_obj._hidden_layer) and arm_obj._selected
        )

    mock_bpy.ops.export_scene.gltf.side_effect = record_gltf
    ctx = MagicMock()
    ctx.blend_data = bdata
    ctx.view_layer = MagicMock()
    ctx.scene.objects = None
    ctx.scene.unit_settings.scale_length = 0.01
    ctx.scene.lod_tool = _FakeProps()

    with patch("exporters.msfs_export.bpy", mock_bpy):
        ok, msg = MSFSExporter.export_asset(ctx, str(tmp_path), "C172", blend_data=bdata)

    assert ok, msg
    assert arm_was_visible_during_gltf == [True]
    # Restored hidden state and unit scale after export
    assert arm_obj.hide_viewport is True
    assert arm_obj._hidden_layer is True
    export_call = mock_bpy.ops.export_scene.gltf.call_args.kwargs
    assert export_call["export_apply"] is False
    assert export_call["use_active_scene"] is True
    assert export_call["use_selection"] is True
    assert tuple(mesh_obj.location) == (2.0, 4.0, 6.0)
    assert tuple(arm_obj.location) == (1.0, 0.0, 0.0)
    assert tuple(arm_obj.scale) == (1.0, 1.0, 1.0)


def test_export_project_package_paths_interior_strip_variants_and_oserror(tmp_path: Path) -> None:
    captured_dirs: list[str] = []

    def fake_export(ctx: object, out_dir: str, name: str, **kw: object) -> tuple[bool, str]:
        _ = (ctx, kw)
        captured_dirs.append(os.path.normpath(out_dir))
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        Path(out_dir, f"{name}.xml").write_text("<ModelInfo/>", encoding="utf-8")
        return True, "ok"

    def make_ctx(category: str = "AIRCRAFT") -> MagicMock:
        ctx = MagicMock()
        ctx.scene.lod_tool = _FakeProps(asset_category=category)
        ctx.blend_data = _FakeBlendData(collections=_FakeColDict())
        return ctx

    with (
        patch("exporters.msfs_export.bpy", MagicMock()),
        patch.object(MSFSExporter, "export_asset", side_effect=fake_export),
    ):
        # 1. Basename "my_model" must NOT match "model" -> creates my_model/model
        my_model_dir = tmp_path / "my_model"
        ok1, _ = MSFSExporter.export_project_package(make_ctx(), str(my_model_dir), "Craft_Interior")
        assert ok1
        assert captured_dirs[-1] == os.path.normpath(str(my_model_dir / "model"))
        assert (my_model_dir / "model" / "Craft.xml").is_file()  # trailing _Interior stripped

        # 2. Mid-string _Interior preserved; .../model.custom used directly
        custom_dir = tmp_path / "pkg" / "model.custom"
        ok2, _ = MSFSExporter.export_project_package(make_ctx(), str(custom_dir), "My_Interior_Craft")
        assert ok2
        assert captured_dirs[-1] == os.path.normpath(str(custom_dir))
        assert (custom_dir / "My_Interior_Craft.xml").is_file()

        # 3. Aircraft variant emits [model.options] + sanitized normal=, while Scenery suppresses interior= & [model.options]
        pkg_ac = tmp_path / "pkg_ac"
        cols_ac = _FakeColDict(
            {
                "Plane_Interior": _FakeCol("Plane_Interior"),
                "Plane_Cargo:Pod": _FakeCol("Plane_Cargo:Pod"),
            }
        )
        ctx_ac = make_ctx("AIRCRAFT")
        ctx_ac.blend_data = _FakeBlendData(collections=cols_ac)
        ok3, _ = MSFSExporter.export_project_package(ctx_ac, str(pkg_ac), "Plane", blend_data=ctx_ac.blend_data)
        assert ok3
        var_ac_cfg = (pkg_ac / "model.cargo_pod" / "model.cfg").read_text(encoding="utf-8")
        assert "[model.options]" in var_ac_cfg
        assert "normal=Plane_Cargo_Pod.xml" in var_ac_cfg
        assert "interior=../model/Plane_Interior.xml" in var_ac_cfg

        pkg_sc = tmp_path / "pkg_sc"
        cols_sc = _FakeColDict(
            {
                "Prop_Crate_Interior": _FakeCol("Prop_Crate_Interior"),
                "Prop_Crate_Alt": _FakeCol("Prop_Crate_Alt"),
            }
        )
        ctx_sc = make_ctx("SCENERY")
        ctx_sc.blend_data = _FakeBlendData(collections=cols_sc)
        ok4, _ = MSFSExporter.export_project_package(ctx_sc, str(pkg_sc), "Prop_Crate", blend_data=ctx_sc.blend_data)
        assert ok4
        base_sc_cfg = (pkg_sc / "model" / "model.cfg").read_text(encoding="utf-8")
        var_sc_cfg = (pkg_sc / "model.alt" / "model.cfg").read_text(encoding="utf-8")
        assert "[model.options]" not in base_sc_cfg and "interior=" not in base_sc_cfg
        assert "[model.options]" not in var_sc_cfg and "interior=" not in var_sc_cfg

    # 4. os.makedirs OSError on model directory creation returns descriptive failure
    with (
        patch("exporters.msfs_export.bpy", MagicMock()),
        patch("exporters.msfs_export.os.makedirs", side_effect=OSError("disk full")),
    ):
        ok5, msg5 = MSFSExporter.export_project_package(make_ctx(), str(tmp_path / "nope"), "Craft")
    assert not ok5
    assert "Failed creating MSFS model directory" in msg5


# ---------------------------------------------------------------------------
# msfs_cfg_export.py & _msfs_cfg_helpers.py tests
# ---------------------------------------------------------------------------


def test_quat_rotation_and_bone_parent_relative_pos() -> None:
    quat_euler = (0.25, -0.4, 0.75)
    cam_obj = _FakeObj(
        "CamQuat",
        "CAMERA",
        euler=(0.0, 0.0, 0.0),
        matrix_euler=quat_euler,
        rotation_mode="QUATERNION",
    )
    assert read_obj_euler_xyz(_as_obj(cam_obj)) == quat_euler

    bone_parent = _FakeObj("Armature", "ARMATURE", world_pos=(10.0, 0.0, 0.0))
    att_child = _FakeObj(
        "WingBeacon",
        "EMPTY",
        location=(0.5, 0.5, 0.5),
        world_pos=(12.5, 3.0, -1.0),
        parent=bone_parent,
        parent_type="BONE",
    )
    delta = relative_pos_bu(_as_obj(att_child), _as_obj(bone_parent))
    assert delta == (2.5, 3.0, -1.0)


def test_greenfield_falsy_zeros_sanitization_and_quoting(tmp_path: Path) -> None:
    datum = _FakeObj(
        "Datum", world_pos=(0.0, 0.0, 0.0), props={"msfs_id": "WEIGHT_AND_BALANCE:reference_datum_position"}
    )
    station = _FakeObj(
        "Pilot",
        world_pos=(0.0, 1.0, 0.5),
        props={
            "msfs_type": "PAYLOAD_STATION",
            "msfs_weight_lbs": 0.0,
            "msfs_station_name": 'Pilot "Left"',
            "msfs_station_type": 0,
        },
    )
    door = _FakeObj(
        "DoorL",
        world_pos=(1.0, 0.0, 1.0),
        props={"msfs_type": "EXIT", "msfs_open_rate": 0.0, "msfs_exit_type": 1},
    )
    skid = _FakeObj(
        "MainWheel",
        world_pos=(0.0, 0.0, -2.0),
        props={"msfs_class": 0},
    )
    fm_dest = tmp_path / "flight_model.cfg"
    synthesize_flight_model_cfg(
        str(fm_dest),
        (0.0, 0.0, 0.0),
        [_as_obj(datum), _as_obj(station), _as_obj(door), _as_obj(skid)],
        _as_obj(datum),
        1.0,
    )
    fm_text = fm_dest.read_text(encoding="utf-8")
    assert "station_load.0 = 0," in fm_text
    assert "\"Pilot 'Left'\"" in fm_text
    assert "exit.0 = 0," in fm_text
    assert "point.0 = 0," in fm_text
    # station z=+0.5 should not pull static_cg_height; only contact z=-2.0m (~-6.56ft) counts
    assert "static_cg_height = 6.56" in fm_text

    # Light falsy-zero msfs_light_index=0 at idx=1 + tag sanitization (#;\r\n stripped)
    l0 = _FakeObj("L0", "LIGHT", world_pos=(0.0, 0.0, 0.0), props={"msfs_light_index": 5})
    l1 = _FakeObj(
        "L1",
        "LIGHT",
        world_pos=(1.0, 0.0, 0.0),
        props={
            "msfs_light_index": 0,
            "msfs_em_mesh": "NAV_MESH#BAD;TXT\r\n",
            "msfs_effect_file": "FX_BEACON\n#EVIL",
        },
    )
    sys_dest = tmp_path / "systems.cfg"
    synthesize_systems_cfg(str(sys_dest), [_as_obj(l0), _as_obj(l1)], _as_obj(datum), 1.0)
    sys_text = sys_dest.read_text(encoding="utf-8")
    assert "lightdef.1 = Type:3#Index:0#" in sys_text
    assert "#EmMesh:NAV_MESHBADTXT" in sys_text
    assert "#EffectFile:FX_BEACONEVIL" in sys_text


def test_camera_roundtrip_guid_priority_and_append(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir()
    cam_cfg = cfg_dir / "cameras.cfg"
    cam_cfg.write_text(
        "[VERSION]\r\nmajor = 1\r\nminor = 0\r\n\r\n"
        "[VIEWS]\r\neyepoint = 0.0, 0.0, 0.0\r\n\r\n"
        "[CAMERADEFINITION.0]\r\n"
        'Title = "Zero"\r\n'
        'Guid = "{00000000-0000-0000-0000-000000000000}"\r\n'
        'Origin = "Virtual Cockpit"\r\n'
        "InitialXyz = 0.0, 0.0, 0.0\r\n"
        "InitialPbh = 0.0, 0.0, 0.0\r\n"
        "InitialZoom = 0.35\r\n\r\n"
        "[CAMERADEFINITION.1]\r\n"
        'Title = "Target"\r\n'
        'Guid = "{11111111-1111-1111-1111-111111111111}"\r\n'
        'Origin = "Virtual Cockpit"\r\n'
        "InitialXyz = 0.0, 0.0, 0.0\r\n"
        "InitialPbh = 0.0, 0.0, 0.0\r\n"
        "InitialZoom = 0.35\r\n",
        encoding="utf-8",
    )

    cam_data_1 = MagicMock()
    cam_data_1.lens = 50.0
    # Has conflicting msfs_camera_index=0, but exact GUID matches CAMERADEFINITION.1!
    cam1 = _FakeObj(
        "TargetCam",
        "CAMERA",
        world_pos=(1.0, 2.0, 3.0),
        matrix_euler=(0.0, 0.0, 0.0),
        props={
            "msfs_camera_guid": "{11111111-1111-1111-1111-111111111111}",
            "msfs_camera_index": 0,
        },
        data=cam_data_1,
    )
    cam_data_2 = MagicMock()
    cam_data_2.lens = 35.0
    cam_new = _FakeObj(
        "BrandNewCam",
        "CAMERA",
        world_pos=(0.5, -1.0, 2.0),
        props={"msfs_camera_title": "BrandNewCam"},
        data=cam_data_2,
    )
    cam_col = _FakeCol("C172_Cameras", objects=[cam1, cam_new])
    bdata = _FakeBlendData(collections=_FakeColDict({"C172_Cameras": cam_col}))
    props = _FakeProps(msfs_cameras_cfg_path=str(cam_cfg))

    ok = _export_cameras_cfg(_as_bdata(bdata), str(cfg_dir), "C172", 1.0, props)
    assert ok
    out = cam_cfg.read_text(encoding="utf-8")
    cam0_block, _, cam1_rest = out.partition("[CAMERADEFINITION.1]")
    assert "InitialXyz = 0, 0, 0" in cam0_block
    assert "InitialXyz = 1, 3, 2" in cam1_rest
    assert "[CAMERADEFINITION.2]" in out
    assert "BrandNewCam" in out


def test_flight_model_single_parse_and_unsectioned_attachment_no_collision(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir()
    fm_path = cfg_dir / "flight_model.cfg"
    fm_path.write_text(
        "[VERSION]\r\nmajor = 1\r\nminor = 0\r\n\r\n"
        "[WEIGHT_AND_BALANCE]\r\nreference_datum_position = 0.0, 0.0, 0.0\r\n"
        "empty_weight_CG_position = 0.0, 0.0, 0.0\r\n",
        encoding="utf-8",
    )
    cg = _FakeObj("CG", world_pos=(0.0, 1.0, 0.0), props={"msfs_id": "WEIGHT_AND_BALANCE:empty_weight_CG_position"})
    sp_col = _FakeCol("C172_Spatial", objects=[cg])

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
    new_att = _FakeObj(
        "UnsectionedBeacon",
        "EMPTY",
        world_pos=(1.0, 2.0, 3.0),
        props={
            "msfs_type": "ATTACHMENT",
            "msfs_section": "",
            "msfs_attachment_path": "new_beacon.xml",
            "msfs_attach_scale": 0.0,
        },
    )
    att_col = _FakeCol("C172_Attachments", objects=[new_att])
    bdata = _FakeBlendData(collections=_FakeColDict({"C172_Spatial": sp_col, "C172_Attachments": att_col}))
    att_holder = _FakeProps(attached_objects_cfg_path=str(att_path))
    props = _FakeProps(msfs_spatial_cfg_path=str(fm_path), msfs_configs=att_holder)

    from core.msfs.cst_parser import MSFSCSTParser

    with patch.object(MSFSCSTParser, "parse_file", wraps=MSFSCSTParser.parse_file) as spy_parse:
        ok_fm = _export_flight_model_cfg(_as_bdata(bdata), str(cfg_dir), "C172", 1.0, props)
    assert ok_fm
    assert spy_parse.call_count == 1

    ok_att = _export_attached_objects_cfg(_as_bdata(bdata), str(cfg_dir), "C172", 1.0, props)
    assert ok_att
    att_out = att_path.read_text(encoding="utf-8")
    assert "existing.xml" in att_out
    assert "new_beacon.xml" in att_out
    assert "[sim_attachment.1]" in att_out
    assert "attach_scale = 0.0" in att_out or "attach_scale = 0" in att_out
