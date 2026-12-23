"""Targeted hardening tests for Wave 4A exporters, shaders, base visibility, manager, and preflight."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from core.exceptions import ExportPipelineError
from exporters import ue5_export, unity_export
from exporters.base import (
    resolve_export_directory,
    safe_rename_objects,
    scoped_export_visibility,
    scoped_object_mode_and_selection,
)
from exporters.engine_export import AssetMeshResolver, PreFlightValidator
from exporters.manager import ExporterManager
from exporters.shaders import (
    _pick_repacked_filename,
    export_companion_shaders,
    export_octahedral_companion_bundle,
    resolve_shader_engine_for_preset,
)
from exporters.shaders.unity_octahedral import generate_unity_octahedral_hlsl
from exporters.shaders.unreal_octahedral import generate_ue5_setup_guide, generate_unreal_octahedral_hlsl
from tests.conftest import MockBlendData, MockMeshObject, MockVector


def test_shaders_nan_guard_bundle_confinement_and_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify normalize(0) NaN guard, filename sanitization/confinement, UNITY_6 support, and input validation."""
    unity_code = generate_unity_octahedral_hlsl("Car", grid_size=8, mode="OCTAHEDRAL_SPHERE")
    unreal_code = generate_unreal_octahedral_hlsl("Car", grid_size=8, mode="OCTAHEDRAL_HEMI")
    assert "dot(dir, dir) < 1e-12" in unity_code
    assert "dot(LocalViewDir, LocalViewDir) > 1e-12" in unreal_code

    guide = generate_ue5_setup_guide(
        "Car",
        grid_size=8,
        sphere_radius=2.0,
        normal_filename="///",
        orm_filename="Custom_ORM.png",
        base_color_filename="Custom_BC.png",
    )
    assert "T_Car_Impostor_Normal.png" in guide
    assert "Custom_ORM.png" in guide
    assert "Custom_BC.png" in guide

    with pytest.raises(ValueError):
        generate_unity_octahedral_hlsl("Car", grid_size=True)
    with pytest.raises(ValueError):
        generate_unreal_octahedral_hlsl("Car", mode="ORTHO_BAD")
    with pytest.raises(ValueError):
        generate_ue5_setup_guide("Car", sphere_radius=0.0)
    with pytest.raises(ValueError):
        generate_ue5_setup_guide("Car", sphere_center=(1.0, float("nan"), 0.0))

    assert resolve_shader_engine_for_preset("unity_urp", "UE5") == "UNITY"
    assert resolve_shader_engine_for_preset("unreal_engine_5", "UNITY_6") == "UE5"
    assert resolve_shader_engine_for_preset("pbr", "UNITY_6") == "UNITY"
    assert _pick_repacked_filename({"norm": "/a/b/T_N.png"}, ("normal", "norm")) == "T_N.png"
    assert _pick_repacked_filename(None, ("normal",)) == ""

    # Path traversal base_name is sanitized and confined inside output_dir
    res = export_octahedral_companion_bundle(
        base_name="../../evil",
        output_dir=str(tmp_path),
        target_engine="ALL",
        packed_maps={"normal": str(tmp_path / "T_Norm.png"), "orm": str(tmp_path / "T_ORM.png")},
    )
    assert Path(res["UNITY"]).resolve().is_relative_to(tmp_path.resolve())
    assert Path(res["UE5"]).resolve().is_relative_to(tmp_path.resolve())
    assert Path(res["UE5_Guide"]).resolve().is_relative_to(tmp_path.resolve())

    # UNITY_6 alias works directly
    u6_res = export_companion_shaders("Plane", str(tmp_path / "u6"), target_engine="UNITY_6")
    assert "UNITY" in u6_res and Path(u6_res["UNITY"]).is_file()

    monkeypatch.setattr("exporters.shaders.atomic_write_text", lambda *_a, **_k: (_ for _ in ()).throw(OSError("ro")))
    with pytest.raises(ExportPipelineError):
        export_companion_shaders("Plane", str(tmp_path), target_engine="UE5")


def test_exporter_base_visibility_selection_and_manager_boundaries(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Verify hidden ancestor Collection restore, partial selection resilience, two-phase swap, and ExporterManager."""

    # Hidden ancestor Collection datablock unhidden and restored
    class _HashCol:
        def __init__(self, name: str, hide_viewport: bool) -> None:
            self.name = name
            self.hide_viewport = hide_viewport

    class _HashLC:
        def __init__(self, name: str, col: Any, children: list[Any]) -> None:
            self.name = name
            self.collection = col
            self.hide_viewport = False
            self.exclude = False
            self.children = children

    class _HashObj:
        def __init__(self, name: str, users_collection: list[Any], constraints: list[Any]) -> None:
            self.name = name
            self.hide_viewport = False
            self.users_collection = users_collection
            self.constraints = constraints
            self.rotation_euler = (0.3, 0.2, 0.1)

        def hide_get(self, view_layer: object = None) -> bool:
            _ = view_layer
            return False

        def hide_set(self, _v: bool, view_layer: object = None) -> None:
            _ = view_layer

    leaf_col = _HashCol("Asset_LOD0", False)
    ancestor_col = _HashCol("Asset", True)
    leaf_lc = _HashLC("Asset_LOD0", leaf_col, [])
    ancestor_lc = _HashLC("Asset", ancestor_col, [leaf_lc])
    root_lc = _HashLC("Scene Collection", _HashCol("Scene", False), [ancestor_lc])
    bb_con = SimpleNamespace(name="OmniMesh_Viewport_Billboard", mute=False)
    mesh: Any = _HashObj("Mesh0", [leaf_col], [bb_con])
    vl = SimpleNamespace(layer_collection=root_lc, objects=SimpleNamespace(active=mesh), update=MagicMock())
    ctx: Any = SimpleNamespace(view_layer=vl, mode="EDIT_MESH", selected_objects=[mesh])

    with scoped_export_visibility(ctx, [mesh]):
        assert ancestor_col.hide_viewport is False
        assert bb_con.mute is True
    assert ancestor_col.hide_viewport is True
    assert bb_con.mute is False
    assert vl.update.call_count == 2

    # Partial ReferenceError resilience + active restore even without select_all_fn
    stale_obj = SimpleNamespace(select_set=lambda _s: (_ for _ in ()).throw(ReferenceError("gone")))
    good_selected: list[bool] = []
    healthy_obj = SimpleNamespace(select_set=lambda s: good_selected.append(s))
    ctx_sel: Any = SimpleNamespace(mode="OBJECT", view_layer=vl, selected_objects=[stale_obj, healthy_obj])
    vl.objects.active = healthy_obj
    with scoped_object_mode_and_selection(ctx_sel, [], select_all_fn=MagicMock()):
        vl.objects.active = None
    assert good_selected == [True]
    assert vl.objects.active is healthy_obj

    with scoped_object_mode_and_selection(ctx_sel, [], select_all_fn=None):
        vl.objects.active = None
    assert vl.objects.active is healthy_obj

    # Two-phase swap prevents .001 collision on swapped names
    class _NamedObj:
        def __init__(self, name: str) -> None:
            self.name = name

    a: Any = _NamedObj("UCX_Prop_02")
    b: Any = _NamedObj("UCX_Prop_01")
    orig = safe_rename_objects([(a, "UCX_Prop_01"), (b, "UCX_Prop_02")])
    assert (a.name, b.name) == ("UCX_Prop_01", "UCX_Prop_02")
    assert orig == {a: "UCX_Prop_02", b: "UCX_Prop_01"}

    # resolve_export_directory + ExporterManager error handling
    with pytest.raises(ExportPipelineError):
        resolve_export_directory("   ", ctx)
    ctx_unsaved: Any = SimpleNamespace()
    with pytest.raises(ExportPipelineError):
        resolve_export_directory("//Export", ctx_unsaved)

    assert ExporterManager.get_exporter(" UE5 ") is ue5_export.UE5Exporter
    ok_bad_eng, _ = ExporterManager.export_asset(None, "GODOT", str(tmp_path), "Asset")
    assert ok_bad_eng is False
    ok_bad_dir, _ = ExporterManager.export_asset(None, "UE5", "   ", "Asset")
    assert ok_bad_dir is False

    with patch.object(ue5_export.UE5Exporter, "export_asset", side_effect=ExportPipelineError("missing data")):
        ok_di, msg_di = ExporterManager.export_asset(ctx_unsaved, "UE5", str(tmp_path), "Asset")
        assert ok_di is False and "missing data" in msg_di

    _ = caplog


def test_resolver_cross_asset_isolation_and_preflight_nan_checks(tmp_path: Path) -> None:
    """Verify AssetMeshResolver isolates sibling assets and PreFlightValidator catches NaN/unsaved // paths."""
    bdata = MockBlendData()
    main_col = bdata.collections.new("Airplane")
    lod0_col = bdata.collections.new("Airplane_LOD0")
    att_col = bdata.collections.new("Airplane_Attachments")
    sib_col = bdata.collections.new("Airplane_Interior")
    main_col.children.link(lod0_col)

    m0 = MockMeshObject("Fuselage_LOD0")
    lod0_col.objects.link(m0)
    bdata.objects._items[m0.name] = m0

    # Empty named UCX_ must NOT be picked up as collider; sibling interior impostor/collider must NOT be stolen
    ucx_empty = SimpleNamespace(name="UCX_Airplane_Fake", type="EMPTY", get=lambda _k, d=None: d)
    bdata.objects._items["UCX_Airplane_Fake"] = ucx_empty
    sib_imp = MockMeshObject("Airplane_Interior_Impostor")
    sib_imp["_is_impostor"] = True
    sib_col.objects.link(sib_imp)
    bdata.objects._items[sib_imp.name] = sib_imp

    sock = SimpleNamespace(
        name="ATTACH_POINT_Pilot", type="EMPTY", get=lambda _k, d=None: d, users_collection=[att_col]
    )
    att_col.objects.link(sock)
    bdata.objects._items[sock.name] = sock

    with patch("exporters.engine_export.bpy", MagicMock(data=bdata)):
        payload = AssetMeshResolver.resolve_payload(None, "Airplane")
        assert payload.impostor_object is None
        assert payload.collider_objects == []
        assert sock in payload.attachment_nodes

        # PreFlightValidator rejects NaN scale, unsaved // export_directory, and invalid active_asset
        m0.scale = MockVector(1.0, float("nan"), 1.0)
        m0.matrix_world.translation = MockVector(0.0, 0.0, 0.0)
        bdata.filepath = ""
        props = SimpleNamespace(
            lods=[SimpleNamespace(generated_obj=m0)],
            active_asset="Bad<Asset>",
            export_base_name="",
            export_directory="//Export",
        )
        ctx: Any = SimpleNamespace(
            scene=SimpleNamespace(lod_tool=props, objects=None, unit_settings=SimpleNamespace(scale_length=1.0)),
        )
        errors = PreFlightValidator.run_checks(ctx)
    assert any("unapplied scale" in e for e in errors)
    assert any("invalid characters" in e for e in errors)
    assert any("saving the .blend file" in e for e in errors)


def test_unity_impostor_normal_linear_and_write_script_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Unity C# postprocessor linear _impostor_normal rule and fail-fast script write OSError."""
    cs_code = unity_export.UnityExporter.generate_postprocessor_cs()
    assert 'NormalTexPattern.IsMatch(lowerPath) && !lowerPath.Contains("_impostor_normal")' in cs_code
    assert 'lowerPath.Contains("_impostor_normal")' in cs_code
    assert "NormalTexPattern = new Regex" in cs_code

    assert math.isfinite(1.0)
    monkeypatch.setattr(unity_export, "atomic_write_text", lambda *_a, **_k: (_ for _ in ()).throw(OSError("denied")))
    with pytest.raises(ExportPipelineError):
        unity_export.UnityExporter._write_postprocessor_helper(str(tmp_path))

    monkeypatch.setattr(ue5_export, "atomic_write_text", lambda *_a, **_k: (_ for _ in ()).throw(OSError("denied")))
    with pytest.raises(ExportPipelineError):
        ue5_export.UE5Exporter._write_ue5_import_script(str(tmp_path), "SM_Jet", is_skeletal=False)
