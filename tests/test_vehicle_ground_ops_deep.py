"""Deep headless test suite for ui/vehicle_ground_ops.py and Wave 6D vehicle hardening."""

from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.msfs.models import CFGLineRecord, LightPoint, SpatialPoint
from ui import (
    vehicle_attachment_ops,
    vehicle_camera_ops,
    vehicle_ground_ops,
    vehicle_helpers,
    vehicle_lighting_ops,
    vehicle_spatial_ops,
)


class _Vec3:
    def __init__(self, x: float = 0.0, y: float = 0.0, z: float = 0.0) -> None:
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)

    def __sub__(self, other: _Vec3) -> _Vec3:
        return _Vec3(self.x - other.x, self.y - other.y, self.z - other.z)

    @property
    def length_squared(self) -> float:
        return self.x * self.x + self.y * self.y + self.z * self.z

    def __iter__(self) -> Any:
        yield self.x
        yield self.y
        yield self.z


class _Mat4:
    """Affine 4x4 stub supporting translation, rotation (Z), and uniform scale."""

    def __init__(
        self,
        tx: float = 0.0,
        ty: float = 0.0,
        tz: float = 0.0,
        scale: float = 1.0,
    ) -> None:
        self.translation = _Vec3(tx, ty, tz)
        self.scale = float(scale)

    def inverted(self) -> _Mat4:
        inv_s = 1.0 / self.scale if self.scale != 0.0 else 1.0
        return _Mat4(
            -self.translation.x * inv_s,
            -self.translation.y * inv_s,
            -self.translation.z * inv_s,
            scale=inv_s,
        )

    def __matmul__(self, other: Any) -> Any:
        if isinstance(other, _Mat4):
            return _Mat4(
                self.translation.x + self.scale * other.translation.x,
                self.translation.y + self.scale * other.translation.y,
                self.translation.z + self.scale * other.translation.z,
                scale=self.scale * other.scale,
            )
        return _Vec3(
            self.translation.x + self.scale * other.x,
            self.translation.y + self.scale * other.y,
            self.translation.z + self.scale * other.z,
        )

    def to_translation(self) -> _Vec3:
        return self.translation

    def to_euler(self, _order: str = "XYZ") -> _Vec3:
        return _Vec3(0.0, 0.0, 0.0)


class _FakeColList(list[Any]):
    def get(self, name: str, default: Any = None) -> Any:
        return next((item for item in self if getattr(item, "name", None) == name), default)

    def link(self, item: Any) -> None:
        if item not in self:
            self.append(item)


class _FakeCollection:
    def __init__(self, name: str) -> None:
        self.name = name
        self.objects = _FakeColList()
        self.children = _FakeColList()


class _FakeDataBlock:
    def __init__(self, name: str) -> None:
        self.name = name
        self.copied = False

    def copy(self) -> _FakeDataBlock:
        clone = _FakeDataBlock(f"{self.name}_copy")
        clone.copied = True
        return clone


class _FakeObject(dict[str, Any]):
    def __init__(self, name: str, data: Any = None, obj_type: str | None = None) -> None:
        super().__init__()
        self.name = name
        self.data = data
        self.type = obj_type or ("MESH" if data is not None and not isinstance(data, _FakeDataBlock) else "EMPTY")
        self.parent: Any = None
        self.parent_type = "OBJECT"
        self.parent_bone = ""
        self._location = _Vec3()
        self._rotation_euler = _Vec3()
        self.rotation_mode = "XYZ"
        self.empty_display_type = "PLAIN_AXES"
        self.empty_display_size = 1.0
        self.matrix_world = _Mat4()
        self.matrix_local = _Mat4()
        self.scale = (1.0, 1.0, 1.0)
        self.pose: Any = None
        self.users_collection: list[Any] = []
        self.selected = False

    def __bool__(self) -> bool:
        return True

    def __eq__(self, other: object) -> bool:
        return self is other

    @property
    def location(self) -> _Vec3:
        return self._location

    @location.setter
    def location(self, value: Any) -> None:
        self._location = value if isinstance(value, _Vec3) else _Vec3(*value)

    @property
    def rotation_euler(self) -> _Vec3:
        return self._rotation_euler

    @rotation_euler.setter
    def rotation_euler(self, value: Any) -> None:
        self._rotation_euler = value if isinstance(value, _Vec3) else _Vec3(*value)

    def evaluated_get(self, _deps: Any) -> _FakeObject:
        return self

    def select_set(self, state: bool) -> None:
        self.selected = state


class _FakeStore(list[Any]):
    def get(self, name: str, default: Any = None) -> Any:
        return next((item for item in self if getattr(item, "name", None) == name), default)

    def new(self, name: str, data: Any = None) -> _FakeObject:
        obj = _FakeObject(name, data)
        self.append(obj)
        return obj


def _make_fake_bpy(blend_filepath: str = "") -> SimpleNamespace:
    objs = _FakeStore()
    cols = _FakeStore()
    cams = _FakeStore()
    lights = _FakeStore()

    def _new_cam(name: str) -> SimpleNamespace:
        cam = SimpleNamespace(name=name, lens=35.0, clip_start=0.1, clip_end=100.0)
        cams.append(cam)
        return cam

    def _new_light(name: str, type: str = "POINT") -> SimpleNamespace:
        li = SimpleNamespace(name=name, type=type, energy=0.0, color=(1.0, 1.0, 1.0), spot_size=0.0, spot_blend=0.0)
        lights.append(li)
        return li

    cams.new = _new_cam  # type: ignore[attr-defined]
    lights.new = _new_light  # type: ignore[attr-defined]

    def _abspath(p: str) -> str:
        if p.startswith("//") and blend_filepath:
            return str(Path(blend_filepath).parent / p[2:])
        return p

    return SimpleNamespace(
        data=SimpleNamespace(objects=objs, collections=cols, cameras=cams, lights=lights, filepath=blend_filepath),
        path=SimpleNamespace(abspath=_abspath),
        types=SimpleNamespace(Armature=type("Armature", (), {})),
        ops=SimpleNamespace(object=SimpleNamespace(select_all=lambda action="DESELECT": None)),
        utils=SimpleNamespace(register_class=lambda _c: None, unregister_class=lambda _c: None),
    )


def _make_ctx(fake_bpy: Any, *, unit_scale: float = 1.0, cfg_path: str = "") -> SimpleNamespace:
    props = SimpleNamespace(
        msfs_scrape_margin_m=0.05,
        msfs_spatial_cfg_path=cfg_path,
        msfs_systems_cfg_path=cfg_path,
        msfs_cameras_cfg_path=cfg_path,
        msfs_gear_state="STATIC_COMPRESSED",
        msfs_gear_compression_m=0.12,
        msfs_calculated_cg_height_ft=0.0,
        msfs_spatial_status="",
        export_base_name="Plane",
        active_asset="Plane",
        msfs_configs=SimpleNamespace(attached_objects_cfg_path=cfg_path, attachment_status=""),
    )
    scene_settings = SimpleNamespace(scale_length=unit_scale)
    scene = SimpleNamespace(
        lod_tool=props,
        objects=[],
        collection=_FakeCollection("Scene Collection"),
        unit_settings=scene_settings,
        cursor=SimpleNamespace(location=_Vec3()),
        camera=None,
    )
    return SimpleNamespace(
        scene=scene,
        selected_objects=[],
        active_object=None,
        active_pose_bone=None,
        screen=None,
        view_layer=SimpleNamespace(update=lambda: None, objects=SimpleNamespace(active=None)),
        evaluated_depsgraph_get=lambda: object(),
    )


def _bind_op(cls: Any) -> tuple[Any, list[tuple[set[str], str]]]:
    op = object.__new__(cls)
    reports: list[tuple[set[str], str]] = []
    op.report = lambda lvl, msg: reports.append((set(lvl), str(msg)))
    op.filepath = ""
    return op, reports


def test_vehicle_helpers_contracts(tmp_path: Path) -> None:
    """Validate resolve_cfg_filepath, find_scene_datum, apply_object_parent, bone matrix, and viewport iterator."""
    blend_file = tmp_path / "model.blend"
    fake_bpy = _make_fake_bpy(str(blend_file))
    ctx = _make_ctx(fake_bpy)

    with patch("ui.utils.bpy", fake_bpy):
        assert vehicle_helpers.resolve_cfg_filepath("", "", ctx) == ""
        resolved = vehicle_helpers.resolve_cfg_filepath("//flight_model.cfg", "", ctx)
        assert Path(resolved) == tmp_path / "flight_model.cfg"

    datum = _FakeObject("CustomOrigin")
    datum["msfs_id"] = vehicle_helpers.DATUM_POINT_ID
    pref_col = _FakeCollection("Spatial")
    pref_col.objects.link(datum)
    with patch.object(vehicle_helpers, "bpy", fake_bpy):
        assert vehicle_helpers.find_scene_datum(ctx, preferred_col=pref_col) is datum

    child = _FakeObject("Child")
    parent = _FakeObject("Parent")
    vehicle_helpers.apply_object_parent(child, parent, "BoneA")
    assert child.parent is parent and child.parent_type == "BONE" and child.parent_bone == "BoneA"
    vehicle_helpers.apply_object_parent(child, parent, None)
    assert child.parent_type == "OBJECT" and child.parent_bone == ""

    # BONE-parented local matrix includes pose bone transform
    arm = _FakeObject("Arm", obj_type="ARMATURE")
    arm.matrix_world = _Mat4(1.0, 0.0, 0.0)
    arm.pose = SimpleNamespace(bones={"BoneA": SimpleNamespace(matrix=_Mat4(0.0, 2.0, 0.0))})
    child.parent = arm
    child.parent_type = "BONE"
    child.parent_bone = "BoneA"
    child.matrix_world = _Mat4(4.0, 5.0, 6.0)
    local_mat = vehicle_helpers.read_attachment_local_matrix(child, object())
    assert (local_mat.to_translation().x, local_mat.to_translation().y, local_mat.to_translation().z) == (
        3.0,
        3.0,
        6.0,
    )

    # iter_view3d_regions skips None region_3d cleanly
    r3d = SimpleNamespace(view_perspective="PERSP")
    ctx.screen = SimpleNamespace(
        areas=[
            SimpleNamespace(type="TEXT_EDITOR", spaces=[]),
            SimpleNamespace(
                type="VIEW_3D",
                spaces=[
                    SimpleNamespace(type="VIEW_3D", region_3d=None),
                    SimpleNamespace(type="VIEW_3D", region_3d=r3d),
                ],
            ),
        ]
    )
    assert list(vehicle_helpers.iter_view3d_regions(ctx)) == [r3d]


def test_ground_ops_scrape_and_align_meter_and_cm_scenes(tmp_path: Path) -> None:
    """Verify scrape generation, gear alignment, unit scaling (1.0 & 0.01), datum transform, and // CFG resolution."""
    blend_file = tmp_path / "aircraft.blend"
    cfg_file = tmp_path / "flight_model.cfg"
    cfg_file.write_text("[CONTACT_POINTS]\nstatic_cg_height = 5.0\n", encoding="utf-8")

    for unit_scale in (1.0, 0.01):
        fake_bpy = _make_fake_bpy(str(blend_file))
        ctx = _make_ctx(fake_bpy, unit_scale=unit_scale, cfg_path="//flight_model.cfg")
        col = _FakeCollection("Plane_Spatial")
        datum = _FakeObject("Datum")
        datum["msfs_id"] = vehicle_helpers.DATUM_POINT_ID
        datum.matrix_world = _Mat4(0.0, 1.0 / unit_scale, 0.5 / unit_scale, scale=2.0)
        col.objects.link(datum)

        mesh_obj = _FakeObject("Fuselage", obj_type="MESH")
        mesh_obj.matrix_world = _Mat4(0.0, 0.0, 0.0)
        ctx.scene.objects = [mesh_obj]
        ctx.selected_objects = [mesh_obj]

        verts_m = np.array(
            [[-5.0, 0.0, 0.0], [5.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, -6.0, 0.0], [0.0, 0.0, -1.5], [0.0, 0.0, 2.5]],
            dtype=np.float32,
        )
        verts_bu = verts_m / unit_scale

        wheel = _FakeObject("Wheel_0")
        wheel["msfs_type"] = "CONTACT_POINT"
        wheel["msfs_class"] = 1
        wheel.parent = datum
        wheel.matrix_world = _Mat4(0.0, 0.0, -1.0 / unit_scale)
        col.objects.link(wheel)

        cg = _FakeObject("CG")
        cg["msfs_type"] = "CG"
        cg.matrix_world = _Mat4(0.0, 0.0, 0.5 / unit_scale)
        col.objects.link(cg)

        scrape_op, _ = _bind_op(vehicle_ground_ops.OMNIMESH_OT_generate_vehicle_scrape_points)
        gear_op, _ = _bind_op(vehicle_ground_ops.OMNIMESH_OT_align_gear_ground_level)
        saved_heights: list[str] = []

        with (
            patch("ui.utils.bpy", fake_bpy),
            patch.object(vehicle_ground_ops, "bpy", fake_bpy),
            patch.object(vehicle_ground_ops, "Vector", _Vec3),
            patch.object(vehicle_ground_ops, "get_or_create_spatial_collection", return_value=col),
            patch.object(vehicle_ground_ops, "find_spatial_collection", return_value=col),
            patch.object(vehicle_ground_ops, "collect_airframe_vertices", return_value=verts_bu),
            patch.object(vehicle_ground_ops, "extract_world_vertices_numpy", return_value=verts_bu),
            patch.object(vehicle_ground_ops, "parse_file", return_value=object()),
            patch.object(
                vehicle_ground_ops,
                "update_scalar_param",
                side_effect=lambda _out=saved_heights, **kw: _out.append(kw["value_str"]) or str(cfg_file) + ".bak",
            ),
        ):
            assert scrape_op.execute(ctx) == {"FINISHED"}
            assert gear_op.execute(ctx) == {"FINISHED"}

        # Both meter and cm scenes must compute identical real-world static_cg_height (2.0m = 6.56ft)
        assert saved_heights == ["6.56"]
        assert abs(ctx.scene.lod_tool.msfs_calculated_cg_height_ft - 6.56168) < 0.01
        scrapes = [o for o in col.objects if o.get("msfs_class") == 2]
        assert len(scrapes) >= 4
        assert all(abs(s.empty_display_size - (0.2 / unit_scale)) < 1e-6 for s in scrapes)


def test_ground_ops_negative_and_error_boundaries(tmp_path: Path) -> None:
    """Verify scrape & align cancel cleanly on missing meshes, too few verts, no wheels, no col, and CFG errors."""
    fake_bpy = _make_fake_bpy()
    ctx = _make_ctx(fake_bpy)
    scrape_op, scrape_rep = _bind_op(vehicle_ground_ops.OMNIMESH_OT_generate_vehicle_scrape_points)
    gear_op, gear_rep = _bind_op(vehicle_ground_ops.OMNIMESH_OT_align_gear_ground_level)

    with patch.object(vehicle_ground_ops, "bpy", fake_bpy):
        assert scrape_op.execute(None) == {"CANCELLED"}
        assert scrape_op.execute(ctx) == {"CANCELLED"}  # no mesh objects
        assert scrape_rep[-1][0] == {"WARNING"}

        mesh_obj = _FakeObject("Mesh", obj_type="MESH")
        ctx.scene.objects = [mesh_obj]
        with patch.object(
            vehicle_ground_ops, "collect_airframe_vertices", return_value=np.zeros((2, 3), dtype=np.float32)
        ):
            assert scrape_op.execute(ctx) == {"CANCELLED"}
            assert scrape_rep[-1][0] == {"ERROR"}

        with patch.object(vehicle_ground_ops, "find_spatial_collection", return_value=None):
            assert gear_op.execute(ctx) == {"CANCELLED"}
            assert gear_rep[-1][0] == {"ERROR"}

        empty_col = _FakeCollection("Plane_Spatial")
        with patch.object(vehicle_ground_ops, "find_spatial_collection", return_value=empty_col):
            assert gear_op.execute(ctx) == {"CANCELLED"}
            assert gear_rep[-1][0] == {"WARNING"}

        # CFG write failure emits WARNING rather than crashing
        cfg_file = tmp_path / "flight_model.cfg"
        cfg_file.write_text("[CONTACT_POINTS]\n", encoding="utf-8")
        with patch.object(vehicle_ground_ops, "parse_file", side_effect=OSError("locked")):
            vehicle_ground_ops._persist_static_cg_height(gear_op, str(cfg_file), 5.0, ctx.scene.lod_tool)
        assert gear_rep[-1][0] == {"WARNING"}


def test_wave6d_spatial_lighting_camera_attachment_hardening(tmp_path: Path) -> None:
    """Cover Wave 6D fixes: mirror names, datablock copy, Z check, explicit DATUM, light tags, cam GUID/clip, scale=0."""
    # 1. Spatial mirror naming & Z-mismatch & datablock isolation
    mir_fn = vehicle_spatial_ops.OMNIMESH_OT_mirror_vehicle_marker._compute_mirrored_name
    assert mir_fn("Light_Landing_0") == "Light_Landing_0_Mirrored"
    assert mir_fn("Wing_L") == "Wing_R"
    assert mir_fn("WingLeft") == "WingRight"
    assert mir_fn("Portable") == "Portable_Mirrored"
    assert mir_fn("Nav_Port_1") == "Nav_Stbd_1"

    fake_bpy = _make_fake_bpy(str(tmp_path / "a.blend"))
    ctx = _make_ctx(fake_bpy, unit_scale=0.01)
    src = _FakeObject("WingLight_L", data=_FakeDataBlock("LightData"))
    src["msfs_id"] = "LIGHTS:lightdef.0"
    src["msfs_type"] = "LIGHT"
    src["msfs_light_type"] = 3
    src["msfs_em_mesh"] = "MeshL"
    src["msfs_effect_file"] = "fx_navred"
    src.location = _Vec3(-200.0, 0.0, 100.0)
    src.rotation_mode = "QUATERNION"
    other_z = _FakeObject("WingLight_R")
    other_z["msfs_id"] = "LIGHTS:lightdef.1"
    other_z["msfs_type"] = "LIGHT"
    other_z.location = _Vec3(200.0, 0.0, 500.0)  # Z mismatch -> must NOT match
    col = _FakeCollection("Spatial")
    col.objects.extend([src, other_z])
    src.users_collection = [col]
    ctx.active_object = src

    mir_op, _ = _bind_op(vehicle_spatial_ops.OMNIMESH_OT_mirror_vehicle_marker)
    with patch.object(vehicle_spatial_ops, "bpy", fake_bpy):
        assert mir_op.execute(ctx) == {"FINISHED"}
    spawned = next(o for o in fake_bpy.data.objects if o.name == "WingLight_R")
    assert spawned.data is not src.data and spawned.data.copied is True
    assert spawned["msfs_effect_file"] == "fx_navred"
    assert spawned.rotation_mode == "XYZ"

    # 2. _dedup_spatial_points prefers config.all_spatial_points and drops DATUM
    p_datum = SpatialPoint(vehicle_helpers.DATUM_POINT_ID, "W", "k", "DATUM")
    p_cg = SpatialPoint("W:cg", "W", "cg", "CG")
    cfg_ns = SimpleNamespace(all_spatial_points=[p_datum, p_cg, p_cg], points=[p_datum])
    assert vehicle_spatial_ops._dedup_spatial_points(cfg_ns) == [p_cg]

    # 3. Lighting _insert_mirrored_light_record preserves EffectFile & sanitizes EmMesh
    lit_cfg = SimpleNamespace(
        lines=[CFGLineRecord("lightdef.0 = Type:3\n", "LIGHTS", "lightdef.0", is_spatial=True)],
        lights=[LightPoint("LIGHTS:lightdef.0", "LIGHTS", "lightdef.0", "LIGHT")],
    )
    src["msfs_em_mesh"] = "Bad#Mesh\nName"
    src["msfs_effect_file"] = "fx_nav"
    with patch.object(vehicle_lighting_ops, "insert_record_into_section") as ins_mock:
        new_id = vehicle_lighting_ops._insert_mirrored_light_record(lit_cfg, src, (1.0, 2.0, 3.0), (0.0, 0.0, 0.0))
    assert new_id == "LIGHTS:lightdef.1"
    inserted_rec = ins_mock.call_args.args[2]
    assert "#EffectFile:fx_nav" in inserted_rec.raw_line
    assert "\n" not in inserted_rec.raw_line.rstrip("\n")
    assert inserted_rec.raw_tags["EmMesh"] == "BadMeshName"

    # 4. Camera clip scaling for cm scene + empty GUID non-collision
    cam_col = _FakeCollection("Cams")
    existing_cam = _FakeObject("Cam_0_A")
    existing_cam["msfs_camera_guid"] = ""
    existing_cam["msfs_camera_index"] = 0
    cam_col.objects.link(existing_cam)
    cam_def = SimpleNamespace(
        index=1,
        guid="",
        title="B",
        origin="Center",
        category="External",
        subcategory="",
        initial_zoom=0.5,
        initial_xyz_m=(0.0, 0.0, 0.0),
        initial_pbh_deg=(0.0, 0.0, 0.0),
    )
    with patch.object(vehicle_camera_ops, "bpy", fake_bpy):
        assert vehicle_camera_ops._upsert_vehicle_camera(cam_col, cam_def, None, None, 0.01) is True
    created_cam = fake_bpy.data.objects.get("Cam_1_B")
    assert created_cam is not None and created_cam.data.clip_end == 100000.0

    # 5. Attachment scale=0.0 is preserved (not overwritten with 1.0) & uppercase SIM_ATTACHMENT index assigned
    att_obj = _FakeObject("ATT_Zero")
    att_obj["msfs_attach_scale"] = 0.0
    att_obj["msfs_section"] = "SIM_ATTACHMENT.Custom"
    att_obj["msfs_id"] = "ATTACHMENTS:[SIM_ATTACHMENT.Custom]"
    up_pts, up_rots, synth = vehicle_attachment_ops._collect_attachment_export_data([att_obj], object(), 1.0)
    assert synth[0][1].attach_scale == 0.0
    att_cfg = SimpleNamespace(attachments=[SimpleNamespace(section="sim_attachment.2")])
    vehicle_attachment_ops._assign_sequential_attachment_indices(att_cfg, synth, up_pts, up_rots)
    assert att_obj["msfs_section"] == "sim_attachment.3"
    assert att_obj["msfs_id"] == "ATTACHMENTS:sim_attachment.3"
