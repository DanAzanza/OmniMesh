"""Unit and negative-boundary tests for Wave 6C PBR, preset, export, and engine import operators."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

from core.exceptions import OmniMeshError
from core.pbr_map_templates import MAP_TEMPLATE_DEFINITIONS, TEMPLATE_ITEMS


def test_resolve_ui_path_unsaved_blend_relative_safety() -> None:
    """Verify resolve_ui_path avoids UNC stalls on // paths when blend file is unsaved."""
    from ui import utils as ui_utils

    ctx_unsaved = SimpleNamespace(blend_data=SimpleNamespace(filepath=""))
    with patch.object(ui_utils, "bpy", MagicMock()):
        assert ui_utils.resolve_ui_path("//Export/", ctx_unsaved) == ""
        assert ui_utils.resolve_ui_path("//Export/", ctx_unsaved, fallback_raw_on_unsaved=True) == "Export"

    ctx_saved = SimpleNamespace(blend_data=SimpleNamespace(filepath="C:/Proj/scene.blend"))
    with patch.object(ui_utils, "bpy", MagicMock()):
        resolved = ui_utils.resolve_ui_path("//Textures/a.png", ctx_saved)
        assert resolved.replace("\\", "/").endswith("Proj/Textures/a.png")


def test_pbr_map_templates_pure_domain_and_unique_map_ids() -> None:
    """Verify core map templates contain expected definitions and duplicate additions get unique map_id."""
    from ui import pbr_map_ops

    assert "BASE_COLOR" in MAP_TEMPLATE_DEFINITIONS
    assert len(TEMPLATE_ITEMS) == len(MAP_TEMPLATE_DEFINITIONS)
    assert pbr_map_ops.MAP_TEMPLATE_DEFINITIONS is MAP_TEMPLATE_DEFINITIONS

    maps = [SimpleNamespace(map_id="base_color"), SimpleNamespace(map_id="base_color_2")]
    assert pbr_map_ops._generate_unique_map_id(maps, "base_color") == "base_color_3"
    assert pbr_map_ops._generate_unique_map_id(maps, "orm") == "orm"


def test_pbr_preset_ops_reset_uses_reset_builtin_and_delete_preserves_import() -> None:
    """Verify reset_pbr_preset calls reset_builtin_preset and delete_export_preset does not touch pbr_import_preset."""
    from ui import pbr_preset_ops

    assert not hasattr(pbr_preset_ops, "LOD_OT_duplicate_export_preset")
    props = SimpleNamespace(
        pbr_import_preset="my_import",
        pbr_export_preset="my_custom_export",
        target_engine="UE5",
    )
    ctx = SimpleNamespace(scene=SimpleNamespace(lod_tool=props), window_manager=None)

    op_rst: Any = pbr_preset_ops.LOD_OT_reset_pbr_preset()
    with (
        patch.object(pbr_preset_ops, "resolve_lod_context", return_value=(props, None, False)),
        patch.object(pbr_preset_ops.PBRImportPresetManager, "reset_builtin_preset", return_value=True) as m_rst,
        patch.object(pbr_preset_ops.PBRImportPresetManager, "get_preset", return_value={"maps": []}),
        patch.object(pbr_preset_ops, "sync_maps_from_preset"),
    ):
        assert op_rst.execute(ctx) == {"FINISHED"}
        m_rst.assert_called_once_with("my_import")

    op_del: Any = pbr_preset_ops.LOD_OT_delete_export_preset()
    with (
        patch.object(pbr_preset_ops, "bpy", MagicMock()),
        patch.object(pbr_preset_ops, "resolve_lod_context", return_value=(props, None, False)),
        patch.object(pbr_preset_ops.PBRExportPresetManager, "is_builtin", return_value=False),
        patch.object(pbr_preset_ops.PBRExportPresetManager, "delete_custom_preset", return_value=True),
        patch.object(pbr_preset_ops.PBRExportPresetManager, "get_preset", return_value={"maps": []}),
        patch.object(pbr_preset_ops, "sync_export_maps_from_preset"),
        patch.object(pbr_preset_ops, "_assign_preset_field_guarded") as m_assign,
    ):
        assert op_del.execute(ctx) == {"FINISHED"}
        assert props.pbr_import_preset == "my_import"
        assert all(call.args[1] != "pbr_import_preset" for call in m_assign.call_args_list)

    # Failed delete rolls back the preset ID
    with (
        patch.object(pbr_preset_ops, "bpy", MagicMock()),
        patch.object(pbr_preset_ops, "resolve_lod_context", return_value=(props, None, False)),
        patch.object(pbr_preset_ops.PBRExportPresetManager, "is_builtin", return_value=False),
        patch.object(pbr_preset_ops.PBRExportPresetManager, "delete_custom_preset", return_value=False),
        patch.object(pbr_preset_ops, "_assign_preset_field_guarded") as m_assign,
    ):
        assert op_del.execute(ctx) == {"CANCELLED"}
        assert m_assign.call_args_list[-1].args[2] == "my_custom_export"


def test_pbr_ops_caches_dir_scan_and_updates_summary_on_error(tmp_path: Path) -> None:
    """Verify import_pbr_set scans each object once and overwrites stale summary on error."""
    from ui import pbr_ops

    mat_a = SimpleNamespace(name="MatA", use_nodes=True, node_tree=SimpleNamespace(nodes=[]))
    mat_b = SimpleNamespace(name="MatB", use_nodes=True, node_tree=SimpleNamespace(nodes=[]))
    slot_a = SimpleNamespace(name="MatA", material=mat_a)
    slot_b = SimpleNamespace(name="MatB", material=mat_b)
    obj = SimpleNamespace(name="Hero_LOD0", type="MESH", material_slots=[slot_a, slot_b])
    props = SimpleNamespace(
        pbr_import_directory=str(tmp_path),
        engine_import_directory="",
        export_base_name="Hero",
        pbr_import_preset="standard_pbr_split",
        pbr_import_ao_mode="MULTIPLY",
        pbr_import_preserve_existing=False,
        pbr_import_path_mode="ABSOLUTE",
        last_pbr_import_summary="OLD OK",
    )
    with (
        patch.object(
            pbr_ops.BatchMaterialSlotMatcher, "match_directory_to_slots", return_value={"MatA": {"BaseColor": "a.png"}}
        ) as m_match,
        patch.object(pbr_ops.ShaderGraphBuilder, "build_pbr_graph", return_value=True) as m_build,
    ):
        assert pbr_ops._populate_empty_material_slots([obj], str(tmp_path), {}, props, MagicMock()) == 1
        m_match.assert_called_once()
        assert m_build.call_args.kwargs["preserve_existing"] is False
        assert m_build.call_args.kwargs["path_mode"] == "ABSOLUTE"

    ctx = SimpleNamespace(scene=SimpleNamespace(lod_tool=props), blend_data=SimpleNamespace(filepath=""))
    op: Any = pbr_ops.LOD_OT_import_pbr_set()
    op.directory = str(tmp_path)
    with (
        patch.object(pbr_ops, "bpy", MagicMock()),
        patch.object(pbr_ops, "resolve_lod_context", return_value=(props, None, False)),
        patch.object(pbr_ops, "_resolve_target_lod0_meshes", return_value=[obj]),
        patch.object(pbr_ops.PBRTextureResolver, "resolve_material_textures", side_effect=OmniMeshError("bad root")),
    ):
        assert op.execute(ctx) == {"CANCELLED"}
    assert "bad root" in props.last_pbr_import_summary


def test_config_preset_ops_builtin_guard_and_rollback() -> None:
    """Verify delete_config_preset rejects built-ins in execute() and rolls back on failure."""
    from ui import config_preset_ops

    cfg_props = SimpleNamespace(config_preset="plane_general_aviation")
    ctx = SimpleNamespace(scene=SimpleNamespace(lod_tool=SimpleNamespace(config_presets=cfg_props)))
    op: Any = config_preset_ops.OMNIMESH_OT_delete_config_preset()

    with patch.object(config_preset_ops.ConfigPresetManager, "is_builtin", return_value=True):
        assert op.execute(ctx) == {"CANCELLED"}

    cfg_props.config_preset = "custom_plane"
    with (
        patch.object(config_preset_ops.ConfigPresetManager, "is_builtin", return_value=False),
        patch.object(config_preset_ops.ConfigPresetManager, "delete_preset", return_value=False),
        patch.object(config_preset_ops, "_assign_config_preset") as m_assign,
    ):
        assert op.execute(ctx) == {"CANCELLED"}
        assert m_assign.call_args_list[-1].args == (cfg_props, "custom_plane")


def test_export_ops_unsaved_path_failed_pack_and_none_active(tmp_path: Path) -> None:
    """Verify export_ops rejects unsaved // export dir, returns CANCELLED when packing fails, and guards None active."""
    from ui import export_ops

    props = SimpleNamespace(
        export_directory="//Export/",
        target_engine="UE5",
        texture_max_resolution="1024",
        export_base_name="Asset",
        lods=[],
        pbr_export_texture_strategy="CONVERT_PNG",
        pbr_export_bit_depth="8",
        pbr_export_naming_pattern="{asset}_{material}{suffix}{udim}",
    )
    ctx_unsaved = SimpleNamespace(blend_data=SimpleNamespace(filepath=""))
    op_pack: Any = export_ops.LOD_OT_pack_pbr_textures()
    with (
        patch.object(export_ops, "bpy", MagicMock()),
        patch.object(export_ops, "resolve_lod_context", return_value=(props, None, False)),
    ):
        assert op_pack.execute(ctx_unsaved) == {"CANCELLED"}

    props.export_directory = str(tmp_path)
    mat = MagicMock(name="Body")
    mat.name = "Body"
    mat.get.side_effect = lambda k, d=None: d
    obj = SimpleNamespace(name="Mesh", material_slots=[SimpleNamespace(material=mat)], get=lambda k, d=None: d)
    ctx_ok = SimpleNamespace(
        blend_data=SimpleNamespace(filepath="", objects=[]),
        selected_objects=[obj],
        active_object=obj,
    )
    with (
        patch.object(export_ops, "bpy", MagicMock()),
        patch.object(export_ops, "resolve_lod_context", return_value=(props, None, False)),
        patch.object(export_ops, "get_lod0_mesh_objects", return_value=[obj]),
        patch.object(export_ops, "resolve_active_pbr_preset", return_value=("ue5", {"name": "UE5"})),
        patch.object(export_ops.TextureChannelPacker, "pack_material_preset", side_effect=OmniMeshError("pack fail")),
        patch.object(export_ops, "_repack_asset_impostor_if_present", return_value=0),
    ):
        assert op_pack.execute(ctx_ok) == {"CANCELLED"}

    op_bake: Any = export_ops.LOD_OT_bake_rig_animation()
    with patch.object(export_ops, "bpy", MagicMock()):
        assert op_bake.execute(SimpleNamespace(active_object=None)) == {"CANCELLED"}


def test_engine_import_helpers_datum_guid_and_orphan_eyepoint(tmp_path: Path) -> None:
    """Verify helpers find explicit DATUM, ignore empty GUID collision, and avoid orphan Eyepoint."""
    from ui import engine_import_helpers

    cfg_path = tmp_path / "flight_model.cfg"
    cfg_path.write_text("", encoding="utf-8")
    cam_path = tmp_path / "cameras.cfg"
    cam_path.write_text("", encoding="utf-8")

    # points[0] is NOT DATUM; Datum is points[1]
    pt_wheel = SimpleNamespace(
        point_type="CONTACT_POINT",
        point_class=1,
        point_id="CONTACT_POINTS:point.0",
        section="CONTACT_POINTS",
        key="point.0",
        name_tag="Nose",
        coords_blender_m=(1.0, 2.0, 3.0),
        coords_msfs_rel_ft=(0.0, 1.0, 0.0),
    )
    pt_datum = SimpleNamespace(
        point_type="DATUM",
        point_class=0,
        point_id="WEIGHT_AND_BALANCE:reference_datum_position",
        section="WEIGHT_AND_BALANCE",
        key="reference_datum_position",
        name_tag="Datum",
        coords_blender_m=(10.0, 20.0, 30.0),
        coords_msfs_rel_ft=(0.0, 0.0, 0.0),
    )
    created_objs: dict[str, Any] = {}

    class FakeObjs:
        def get(self, name: str) -> Any:
            return created_objs.get(name)

        def __contains__(self, name: object) -> bool:
            return name in created_objs

        def new(self, name: str, data: Any) -> Any:
            o = SimpleNamespace(name=name, data=data, location=None, parent=None)
            o_dict: dict[str, Any] = {}
            o.__setitem__ = lambda k, v: o_dict.__setitem__(k, v)  # type: ignore[attr-defined]
            o.get = lambda k, d=None: o_dict.get(k, d)  # type: ignore[attr-defined]
            created_objs[name] = o
            return o

    # Actually use dicts cleanly via MagicMock to support item assignment
    def _make_obj(name: str, data: Any = None) -> Any:
        store: dict[str, Any] = {}
        o = MagicMock(name=name, data=data)
        o.name = name
        o.get.side_effect = lambda k, d=None: store.get(k, d)
        o.__setitem__.side_effect = store.__setitem__
        o.__getitem__.side_effect = store.__getitem__
        created_objs[name] = o
        return o

    bdata = MagicMock()
    bdata.objects.new.side_effect = _make_obj
    bdata.objects.get.side_effect = lambda k: created_objs.get(k)
    bdata.objects.__contains__.side_effect = lambda k: k in created_objs
    bdata.collections = {}
    spatial_col = MagicMock()
    spatial_col.objects = []
    spatial_col.objects = MagicMock()
    col_list: list[Any] = []
    spatial_col.objects.__iter__.side_effect = lambda: iter(col_list)
    spatial_col.objects.link.side_effect = col_list.append

    manifest = SimpleNamespace(
        flight_model_cfg_path=str(cfg_path),
        cameras_cfg_path=str(cam_path),
        interior_model=None,
    )
    ctx = SimpleNamespace(blend_data=bdata, view_layer=None, scene=None)
    with (
        patch.object(engine_import_helpers, "get_or_create_engine_import_collection", return_value=spatial_col),
        patch.object(
            engine_import_helpers.MSFSCSTParser, "parse_file", return_value=SimpleNamespace(points=[pt_wheel, pt_datum])
        ),
    ):
        count, datum = engine_import_helpers.import_spatial_points(ctx, manifest, "Plane", None)
    assert count == 1
    assert datum is not None
    assert datum.location == (10.0, 20.0, 30.0)

    # Empty GUID must NOT match existing camera with empty GUID and different index
    cam_col_list: list[Any] = []
    cam_col = MagicMock()
    cam_col.objects.__iter__.side_effect = lambda: iter(cam_col_list)
    cam_col.objects.link.side_effect = cam_col_list.append
    cam0 = _make_obj("Cam_0_Pilot", MagicMock())
    cam0["msfs_camera_guid"] = ""
    cam0["msfs_camera_index"] = 0
    cam_col_list.append(cam0)
    cam1_def = SimpleNamespace(
        index=1,
        guid="",
        title="Copilot",
        category="Cockpit",
        origin="Exterior",
        initial_zoom=0.5,
        initial_pbh_deg=(0.0, 0.0, 0.0),
        initial_xyz_m=(0.0, 0.0, 0.0),
    )
    engine_import_helpers._upsert_camera_object(bdata, cam_col, cam1_def, None, None, 1.0)
    assert len(cam_col_list) == 2

    # No orphan Eyepoint when target_eye_col is None
    assert engine_import_helpers._ensure_eyepoint_empty(bdata, None, "Plane", None, (0.0, 0.0, 0.0), 1.0) is None
