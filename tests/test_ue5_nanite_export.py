"""Unit tests for UE5 Enable Nanite static export mode, skeletal fallback, and UI wiring."""

from __future__ import annotations

import ast
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from exporters import ue5_export
from exporters.engine_export import AssetExportPayload
from ui import export_ops, panel, popover_presets


def _make_mesh_obj(name: str) -> MagicMock:
    obj = MagicMock()
    obj.name = name
    obj.type = "MESH"
    obj.parent = None
    obj.hide_viewport = False
    obj.hide_render = False
    obj.matrix_world = MagicMock()
    obj.matrix_world.copy.return_value = obj.matrix_world
    obj.matrix_parent_inverse = MagicMock()
    obj.matrix_parent_inverse.copy.return_value = obj.matrix_parent_inverse
    obj.get.return_value = None
    return obj


def _make_mock_ctx(tmp_path: Path) -> tuple[MagicMock, MagicMock]:
    ctx = MagicMock()
    ctx.mode = "OBJECT"
    ctx.scene.unit_settings.scale_length = 1.0
    ctx.scene.collection.objects = []
    ctx.view_layer.objects.active = None
    ctx.blend_data = MagicMock()
    ctx.blend_data.objects = MagicMock()
    ctx.blend_data.objects.get.return_value = None
    ctx.blend_data.objects.__iter__.return_value = iter([])
    bdata = ctx.blend_data
    _ = tmp_path
    return ctx, bdata


def test_generate_import_script_py_nanite_flag_modes() -> None:
    """Import script toggles build_nanite and import_mesh_lods cleanly across modes."""
    nanite_script = ue5_export.UE5Exporter.generate_import_script_py("SM_Rock", is_skeletal=False, enable_nanite=True)
    ast.parse(nanite_script)
    assert "ENABLE_NANITE = True" in nanite_script
    assert "IS_SKELETAL = False" in nanite_script
    assert 'sm_data.set_editor_property("build_nanite", ENABLE_NANITE)' in nanite_script
    assert 'sm_data.set_editor_property("import_mesh_lods", not ENABLE_NANITE)' in nanite_script
    assert 'sm_data.set_editor_property("auto_generate_collision", False)' in nanite_script
    assert 'sm_data.set_editor_property("combine_meshes", False)' in nanite_script

    classic_script = ue5_export.UE5Exporter.generate_import_script_py("SM_Rock", is_skeletal=False, enable_nanite=False)
    ast.parse(classic_script)
    assert "ENABLE_NANITE = False" in classic_script
    assert 'sm_data.set_editor_property("import_mesh_lods", not ENABLE_NANITE)' in classic_script

    skel_script = ue5_export.UE5Exporter.generate_import_script_py("SK_Hero", is_skeletal=True, enable_nanite=True)
    ast.parse(skel_script)
    assert "IS_SKELETAL = True" in skel_script
    assert "ENABLE_NANITE = False" in skel_script


def test_ue5_export_nanite_exports_lod0_and_ucx_without_lod_group(tmp_path: Path) -> None:
    """Nanite static export selects only LOD0 + UCX colliders, skips LODGroup, and writes ENABLE_NANITE=True."""
    lod0 = _make_mesh_obj("Rock_LOD0")
    lod1 = _make_mesh_obj("Rock_LOD1")
    lod2 = _make_mesh_obj("Rock_LOD2")
    impostor = _make_mesh_obj("Rock_LOD3_Impostor")
    impostor.get.side_effect = lambda key, default=None: True if key == "_is_impostor" else default
    collider = _make_mesh_obj("Rock_Col01")

    payload = AssetExportPayload(
        asset_name="SM_Rock",
        lod_tiers={0: [lod0], 1: [lod1], 2: [lod2], 3: [impostor]},
        collider_objects=[collider],
        armature_obj=None,
    )
    ctx, bdata = _make_mock_ctx(tmp_path)
    mock_bpy = MagicMock()
    renamed_during_fbx: dict[str, str] = {}

    def _capture_fbx(**kwargs: object) -> None:
        renamed_during_fbx["collider"] = collider.name
        renamed_during_fbx["bake_space"] = str(kwargs.get("bake_space_transform"))

    mock_bpy.ops.export_scene.fbx.side_effect = _capture_fbx

    with (
        patch.object(ue5_export, "bpy", mock_bpy),
        patch.object(ue5_export.AssetMeshResolver, "resolve_payload", return_value=payload),
    ):
        ok, msg = ue5_export.UE5Exporter.export_asset(
            ctx,
            str(tmp_path),
            "SM_Rock",
            blend_data=bdata,
            enable_nanite=True,
        )

    assert ok is True
    assert "(Nanite, LOD0 only)" in msg
    lod0.select_set.assert_any_call(True)
    collider.select_set.assert_any_call(True)
    lod1.select_set.assert_not_called()
    lod2.select_set.assert_not_called()
    impostor.select_set.assert_not_called()
    bdata.objects.new.assert_not_called()
    assert renamed_during_fbx["collider"] == "UCX_SM_Rock_01"
    assert renamed_during_fbx["bake_space"] == "True"
    assert collider.name == "Rock_Col01"

    script_text = (tmp_path / "SM_Rock_ue5_import.py").read_text(encoding="utf-8")
    assert "ENABLE_NANITE = True" in script_text


def test_ue5_export_nanite_uses_lowest_tier_when_lod0_missing(tmp_path: Path) -> None:
    """When tier 0 is absent, Nanite static export selects only the lowest available tier index."""
    lod1 = _make_mesh_obj("Prop_LOD1")
    lod2 = _make_mesh_obj("Prop_LOD2")
    payload = AssetExportPayload(
        asset_name="SM_Prop",
        lod_tiers={1: [lod1], 2: [lod2]},
        collider_objects=[],
        armature_obj=None,
    )
    ctx, bdata = _make_mock_ctx(tmp_path)
    mock_bpy = MagicMock()

    with (
        patch.object(ue5_export, "bpy", mock_bpy),
        patch.object(ue5_export.AssetMeshResolver, "resolve_payload", return_value=payload),
    ):
        ok, msg = ue5_export.UE5Exporter.export_asset(
            ctx,
            str(tmp_path),
            "SM_Prop",
            blend_data=bdata,
            enable_nanite=True,
        )

    assert ok is True
    assert "(Nanite, LOD0 only)" in msg
    lod1.select_set.assert_any_call(True)
    lod2.select_set.assert_not_called()
    bdata.objects.new.assert_not_called()


def test_ue5_export_nanite_falls_back_on_skeletal_assets(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Skeletal assets ignore enable_nanite=True, log an INFO note, and export full tiers."""
    arm = MagicMock()
    arm.name = "Hero_Rig"
    arm.type = "ARMATURE"
    lod0 = _make_mesh_obj("Hero_LOD0")
    lod1 = _make_mesh_obj("Hero_LOD1")
    payload = AssetExportPayload(
        asset_name="SK_Hero",
        lod_tiers={0: [lod0], 1: [lod1]},
        collider_objects=[],
        armature_obj=arm,
    )
    ctx, bdata = _make_mock_ctx(tmp_path)
    mock_bpy = MagicMock()

    with (
        caplog.at_level(logging.INFO, logger="exporters.ue5_export"),
        patch.object(ue5_export, "bpy", mock_bpy),
        patch.object(ue5_export.AssetMeshResolver, "resolve_payload", return_value=payload),
    ):
        ok, msg = ue5_export.UE5Exporter.export_asset(
            ctx,
            str(tmp_path),
            "SK_Hero",
            blend_data=bdata,
            enable_nanite=True,
        )

    assert ok is True
    assert "(Nanite, LOD0 only)" not in msg
    assert "static meshes only" in caplog.text
    arm.select_set.assert_any_call(True)
    lod0.select_set.assert_any_call(True)
    lod1.select_set.assert_any_call(True)

    script_text = (tmp_path / "SK_Hero_ue5_import.py").read_text(encoding="utf-8")
    assert "IS_SKELETAL = True" in script_text
    assert "ENABLE_NANITE = False" in script_text


def test_export_operator_forwards_ue5_enable_nanite(tmp_path: Path) -> None:
    """LOD_OT_export_engine_package forwards ue5_enable_nanite safely as a strict bool."""
    op: Any = export_ops.LOD_OT_export_engine_package.__new__(export_ops.LOD_OT_export_engine_package)
    op.report = MagicMock()

    props_true = SimpleNamespace(
        export_directory=str(tmp_path),
        target_engine="UE5",
        export_packed_textures=False,
        bake_animations=False,
        msfs_export_full_package=False,
        ue5_enable_nanite=True,
        lods=[SimpleNamespace()],
    )
    props_missing = SimpleNamespace(
        export_directory=str(tmp_path),
        target_engine="UE5",
        export_packed_textures=False,
        bake_animations=False,
        msfs_export_full_package=False,
        lods=[SimpleNamespace()],
    )
    ctx = SimpleNamespace(blend_data=MagicMock())

    with (
        patch.object(export_ops, "bpy", MagicMock()),
        patch.object(export_ops, "resolve_ui_path", return_value=str(tmp_path)),
        patch.object(export_ops, "resolve_export_asset_name", return_value="SM_Rock"),
        patch.object(export_ops.PreFlightValidator, "run_checks", return_value=[]),
        patch.object(export_ops.ExporterManager, "export_asset", return_value=(True, "OK")) as mock_export,
    ):
        with patch.object(export_ops, "resolve_lod_context", return_value=(props_true, None, None)):
            assert op.execute(ctx) == {"FINISHED"}
        assert mock_export.call_args.kwargs["enable_nanite"] is True

        with patch.object(export_ops, "resolve_lod_context", return_value=(props_missing, None, None)):
            assert op.execute(ctx) == {"FINISHED"}
        assert mock_export.call_args.kwargs["enable_nanite"] is False


def test_ue5_enable_nanite_shown_only_for_ue5_in_export_ui() -> None:
    """Export panel and export popover render ue5_enable_nanite strictly when target_engine is UE5."""

    def _collect_prop_names(target_engine: str) -> tuple[list[str], list[str]]:
        panel_props: list[str] = []
        popover_props: list[str] = []

        class _RecLayout:
            def __init__(self, sink: list[str]) -> None:
                self._sink = sink
                self.use_property_split = False
                self.use_property_decorate = False
                self.scale_y = 1.0

            def box(self) -> _RecLayout:
                return self

            def row(self, **_kwargs: object) -> _RecLayout:
                return self

            def column(self, **_kwargs: object) -> _RecLayout:
                return self

            def label(self, **_kwargs: object) -> None:
                return None

            def separator(self, **_kwargs: object) -> None:
                return None

            def operator(self, *_args: object, **_kwargs: object) -> None:
                return None

            def popover(self, *_args: object, **_kwargs: object) -> None:
                return None

            def template_list(self, *_args: object, **_kwargs: object) -> None:
                return None

            def prop(self, _data: object, prop_name: str, **_kwargs: object) -> None:
                self._sink.append(prop_name)

        props = SimpleNamespace(
            target_engine=target_engine,
            pbr_export_preset="unreal_engine_5" if target_engine == "UE5" else "msfs_2024_comp",
            pbr_export_texture_strategy="SMART_AUTO",
            texture_max_resolution="2048",
            pbr_export_bit_depth="8",
            pbr_export_naming_pattern="{asset}_{material}{suffix}{udim}",
            export_directory="C:/tmp",
            export_packed_textures=False,
            bake_animations=False,
            ue5_enable_nanite=False,
            pbr_export_active_maps=[],
            pbr_export_active_map_index=0,
        )
        panel._draw_tab_export(_RecLayout(panel_props), MagicMock(), props)

        pop: Any = popover_presets.OMNIMESH_PT_popover_export_preset.__new__(
            popover_presets.OMNIMESH_PT_popover_export_preset
        )
        pop.layout = _RecLayout(popover_props)
        with (
            patch.object(popover_presets, "bpy", MagicMock()),
            patch.object(popover_presets, "_get_popover_props", return_value=props),
            patch.object(popover_presets.PBRExportPresetManager, "get_preset", return_value={"name": "Test"}),
        ):
            pop.draw(MagicMock())
        return panel_props, popover_props

    ue5_panel_props, ue5_popover_props = _collect_prop_names("UE5")
    assert "ue5_enable_nanite" in ue5_panel_props
    assert "ue5_enable_nanite" in ue5_popover_props

    msfs_panel_props, msfs_popover_props = _collect_prop_names("MSFS_2024")
    assert "ue5_enable_nanite" not in msfs_panel_props
    assert "ue5_enable_nanite" not in msfs_popover_props


def test_export_operator_poll_allows_empty_lods_for_ue5_nanite() -> None:
    """LOD_OT_export_engine_package.poll allows empty LOD lists strictly for UE5 + Enable Nanite."""
    props_ue5_nanite = SimpleNamespace(target_engine="UE5", ue5_enable_nanite=True, lods=[])
    props_ue5_classic = SimpleNamespace(target_engine="UE5", ue5_enable_nanite=False, lods=[])
    props_msfs = SimpleNamespace(target_engine="MSFS_2024", ue5_enable_nanite=True, lods=[])
    ctx = SimpleNamespace()

    with patch.object(export_ops, "bpy", MagicMock()):
        with patch.object(export_ops, "resolve_lod_context", return_value=(props_ue5_nanite, None, None)):
            assert export_ops.LOD_OT_export_engine_package.poll(ctx) is True
        with patch.object(export_ops, "resolve_lod_context", return_value=(props_ue5_classic, None, None)):
            assert export_ops.LOD_OT_export_engine_package.poll(ctx) is False
        with patch.object(export_ops, "resolve_lod_context", return_value=(props_msfs, None, None)):
            assert export_ops.LOD_OT_export_engine_package.poll(ctx) is False
