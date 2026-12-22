"""
Unit and integration boundary tests for exporters/msfs_gltf_patcher.py.
Covers explicit metadata precedence, the explicit STANDARD guard, name-based
fallbacks, untouched STANDARD-only glTFs, malformed JSON/error boundaries, and
wiring inside MSFSExporter._export_single_lod_tier_gltf.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock, patch

import pytest

from core.exceptions import ExportPipelineError
from exporters.msfs_export import MSFSExporter
from exporters.msfs_gltf_patcher import (
    MSFSPatchKind,
    classify_material_for_gltf_patch,
    collect_tier_materials,
    patch_msfs_gltf_materials,
)


class _FakeMaterial:
    def __init__(
        self,
        name: str,
        props: dict[str, object] | None = None,
        *,
        rna_type: object | None = None,
    ) -> None:
        self.name = name
        self._props: dict[str, object] = dict(props or {})
        if rna_type is not None:
            self.msfs_material_type = rna_type

    def get(self, key: str, default: object = None) -> object:
        return self._props.get(key, default)


def _write_gltf(path: Path, payload: dict[str, object]) -> Path:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def test_explicit_tags_and_types_patch_all_core_extensions(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Explicit msfs_material_type and _omnimesh_* tags patch core ASOBO extensions cleanly."""
    gltf_path = _write_gltf(
        tmp_path / "explicit.gltf",
        {
            "asset": {"version": "2.0"},
            "extensionsUsed": ["KHR_materials_emissive_strength"],
            "materials": [
                {"name": "Hull_Collision_Box"},
                {
                    "name": "Warning_Stencil",
                    "extensions": {"EXISTING_vendor_ext": {"flag": 1}},
                },
                {
                    "name": "Canopy_Front",
                    "pbrMetallicRoughness": {
                        "baseColorFactor": [0.9, 0.95, 1.0, 0.35],
                        "roughnessFactor": 0.08,
                    },
                },
                {
                    "name": "Cabin_Window_Tint",
                    "pbrMetallicRoughness": {
                        "baseColorFactor": [0.7, 0.8, 0.9, 0.5],
                        "roughnessFactor": 0.12,
                    },
                },
                {
                    "name": "Nav_Beacon_Light",
                    "emissiveFactor": [1.0, 0.2, 0.1],
                    "extensions": {"KHR_materials_emissive_strength": {"emissiveStrength": 5.0}},
                },
                {"name": "Warning_Stencil_Duplicate"},
            ],
        },
    )
    materials = [
        _FakeMaterial("Hull_Collision_Box", {"msfs_material_type": 12}),
        _FakeMaterial("Warning_Stencil", {"msfs_material_type": 2}),
        _FakeMaterial("Warning_Stencil_Duplicate", {"_omnimesh_decal": True}),
        _FakeMaterial("Canopy_Front", {"msfs_material_type": 4}),
        _FakeMaterial("Cabin_Window_Tint", {"_omnimesh_translucent": True}),
        # Matches create_or_update_material_preset("EMISSIVE_LIGHT") which sets type=1 + tag.
        _FakeMaterial("Nav_Beacon_Light", {"_omnimesh_emissive": True, "msfs_material_type": 1}),
    ]

    with caplog.at_level(logging.INFO, logger="exporters.msfs_gltf_patcher"):
        summary = patch_msfs_gltf_materials(gltf_path, materials)

    assert summary.patched_count == 6
    assert all(rec.source == "explicit" for rec in summary.records)
    assert "MSFS glTF patched material 'Warning_Stencil' -> DECAL" in caplog.text

    data = json.loads(gltf_path.read_text(encoding="utf-8"))
    mats = {m["name"]: m for m in data["materials"]}

    inv = mats["Hull_Collision_Box"]
    assert inv["alphaMode"] == "BLEND"
    assert inv["extensions"]["ASOBO_material_invisible"] == {"enabled": True}

    decal = mats["Warning_Stencil"]
    assert decal["alphaMode"] == "BLEND"
    assert decal["extensions"]["EXISTING_vendor_ext"] == {"flag": 1}
    assert decal["extensions"]["ASOBO_material_blend_gbuffer"] == {"enabled": True}
    assert decal["extensions"]["ASOBO_material_draw_order"] == {"drawOrderOffset": 0}

    windshield = mats["Canopy_Front"]
    assert windshield["alphaMode"] == "BLEND"
    assert windshield["extensions"]["ASOBO_material_windshield"] == {
        "enabled": True,
        "glassReflectionMaskFactor": 0.92,
        "opacity": 0.35,
    }

    glass = mats["Cabin_Window_Tint"]
    assert glass["alphaMode"] == "BLEND"
    assert glass["extensions"]["ASOBO_material_glass"] == {
        "enabled": True,
        "glassReflectionMaskFactor": 0.88,
        "opacity": 0.5,
    }

    emissive = mats["Nav_Beacon_Light"]
    assert emissive["extensions"]["KHR_materials_emissive_strength"] == {"emissiveStrength": 5.0}
    assert emissive["extensions"]["ASOBO_material_day_night_switch"] == {"enabled": True}
    assert "alphaMode" not in emissive

    # Deduplicated and preserves pre-existing extension ordering.
    used = data["extensionsUsed"]
    assert used == [
        "KHR_materials_emissive_strength",
        "ASOBO_material_invisible",
        "ASOBO_material_blend_gbuffer",
        "ASOBO_material_draw_order",
        "ASOBO_material_windshield",
        "ASOBO_material_glass",
        "ASOBO_material_day_night_switch",
    ]
    assert len(used) == len(set(used))


def test_explicit_standard_guard_blocks_name_heuristic_false_positives(tmp_path: Path) -> None:
    """Explicit STANDARD (1 / 'msfs_standard') prevents name heuristics from misclassifying metal frames."""
    frame_int = _FakeMaterial("Cockpit_Glass_Frame_Metal", {"msfs_material_type": 1})
    frame_str = _FakeMaterial("Fuselage_Decal_Backing", {"msfs_material_type": "msfs_standard"})
    frame_rna = _FakeMaterial("Switch_Clickspot_Housing", rna_type=1)
    aniso_mat = _FakeMaterial("Propeller_Blur_Metal", {"msfs_material_type": "msfs_anisotropic"})

    assert classify_material_for_gltf_patch(frame_int) == (MSFSPatchKind.STANDARD, "explicit")
    assert classify_material_for_gltf_patch(frame_str) == (MSFSPatchKind.STANDARD, "explicit")
    assert classify_material_for_gltf_patch(frame_rna) == (MSFSPatchKind.STANDARD, "explicit")
    assert classify_material_for_gltf_patch(aniso_mat) == (MSFSPatchKind.STANDARD, "explicit")

    gltf_path = _write_gltf(
        tmp_path / "standard_guarded.gltf",
        {
            "asset": {"version": "2.0"},
            "materials": [
                {"name": "Cockpit_Glass_Frame_Metal"},
                {"name": "Fuselage_Decal_Backing"},
                {"name": "Switch_Clickspot_Housing"},
                {"name": "Propeller_Blur_Metal"},
            ],
        },
    )
    original_text = gltf_path.read_text(encoding="utf-8")

    summary = patch_msfs_gltf_materials(gltf_path, [frame_int, frame_str, frame_rna, aniso_mat])

    assert summary.patched_count == 0
    assert summary.extensions_used_added == ()
    assert gltf_path.read_text(encoding="utf-8") == original_text
    assert "extensionsUsed" not in json.loads(original_text)


def test_name_fallback_classifies_untagged_materials_and_logs_source(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Untagged materials fall back cleanly to name heuristics and report source='name_fallback'."""
    gltf_path = _write_gltf(
        tmp_path / "fallback.gltf",
        {
            "asset": {"version": "2.0"},
            "materials": [
                {"name": "Fuselage_Decal"},
                {"name": "Cockpit_Windshield"},
                {"name": "Trigger_Clickspot"},
                {"name": "Panel_Emissive", "emissiveTexture": {"index": 0}},
                {"name": "Inactive_Emissive", "emissiveFactor": [0.0, 0.0, 0.0]},
            ],
        },
    )
    materials = [
        _FakeMaterial("Fuselage_Decal"),
        _FakeMaterial("Cockpit_Windshield"),
        _FakeMaterial("Trigger_Clickspot"),
        _FakeMaterial("Panel_Emissive"),
        _FakeMaterial("Inactive_Emissive"),
    ]

    with caplog.at_level(logging.INFO, logger="exporters.msfs_gltf_patcher"):
        summary = patch_msfs_gltf_materials(gltf_path, materials)

    assert summary.patched_count == 4
    by_name = {r.material_name: r for r in summary.records}
    assert by_name["Fuselage_Decal"].kind == MSFSPatchKind.DECAL
    assert by_name["Fuselage_Decal"].source == "name_fallback"
    assert by_name["Cockpit_Windshield"].kind == MSFSPatchKind.WINDSHIELD
    assert by_name["Cockpit_Windshield"].source == "name_fallback"
    assert by_name["Trigger_Clickspot"].kind == MSFSPatchKind.INVISIBLE
    assert by_name["Trigger_Clickspot"].source == "name_fallback"
    assert by_name["Panel_Emissive"].kind == MSFSPatchKind.EMISSIVE
    assert by_name["Panel_Emissive"].source == "name_fallback"
    assert "Inactive_Emissive" not in by_name
    assert "source=name_fallback" in caplog.text


def test_standard_only_gltf_remains_untouched(tmp_path: Path) -> None:
    """STANDARD-only glTF files are not rewritten and receive no extensionsUsed key."""
    gltf_path = _write_gltf(
        tmp_path / "plain.gltf",
        {"asset": {"version": "2.0"}, "materials": [{"name": "Airframe_Paint"}]},
    )
    raw_before = gltf_path.read_text(encoding="utf-8")

    summary = patch_msfs_gltf_materials(gltf_path, [_FakeMaterial("Airframe_Paint")])

    assert summary.patched_count == 0
    assert summary.records == ()
    assert summary.extensions_used_added == ()
    assert gltf_path.read_text(encoding="utf-8") == raw_before


def test_explicit_string_enum_variants_and_bool_flag_guards() -> None:
    """Explicit string enum IDs resolve cleanly while string/bool noise is handled safely."""
    assert classify_material_for_gltf_patch(_FakeMaterial("X", {"msfs_material_type": "msfs_geo_decal"})) == (
        MSFSPatchKind.DECAL,
        "explicit",
    )
    assert classify_material_for_gltf_patch(_FakeMaterial("X", {"msfs_material_type": "msfs_glass"})) == (
        MSFSPatchKind.GLASS,
        "explicit",
    )
    assert classify_material_for_gltf_patch(_FakeMaterial("X", {"msfs_material_type": "msfs_porthole"})) == (
        MSFSPatchKind.WINDSHIELD,
        "explicit",
    )
    assert classify_material_for_gltf_patch(_FakeMaterial("X", {"msfs_material_type": "12"})) == (
        MSFSPatchKind.INVISIBLE,
        "explicit",
    )
    assert classify_material_for_gltf_patch(_FakeMaterial("X", {"msfs_material_type": "9"})) == (
        MSFSPatchKind.STANDARD,
        "explicit",
    )
    assert classify_material_for_gltf_patch(_FakeMaterial("X", {"msfs_material_type": "unknown_type"})) == (
        MSFSPatchKind.STANDARD,
        "name_fallback",
    )
    assert classify_material_for_gltf_patch(_FakeMaterial("Cockpit_Windshield", {"msfs_material_type": True})) == (
        MSFSPatchKind.WINDSHIELD,
        "name_fallback",
    )
    assert classify_material_for_gltf_patch(None) == (MSFSPatchKind.STANDARD, "explicit")


def test_error_boundaries_and_material_collection(tmp_path: Path) -> None:
    """Malformed JSON, missing files, and non-dict roots raise ExportPipelineError."""
    with pytest.raises(ExportPipelineError, match="Failed to read glTF file"):
        patch_msfs_gltf_materials(tmp_path / "missing.gltf", [_FakeMaterial("A")])

    bad_json = tmp_path / "bad.gltf"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ExportPipelineError, match="Invalid glTF JSON"):
        patch_msfs_gltf_materials(bad_json, [_FakeMaterial("A")])

    list_root = tmp_path / "list_root.gltf"
    list_root.write_text("[]", encoding="utf-8")
    with pytest.raises(ExportPipelineError, match="Expected top-level JSON object"):
        patch_msfs_gltf_materials(list_root, [_FakeMaterial("A")])

    shared_mat = _FakeMaterial("Shared_Mat")
    other_mat = _FakeMaterial("Other_Mat")
    mesh_a = SimpleNamespace(
        type="MESH",
        material_slots=[SimpleNamespace(material=shared_mat), SimpleNamespace(material=None)],
    )
    mesh_b = SimpleNamespace(
        type="MESH",
        material_slots=[SimpleNamespace(material=shared_mat), SimpleNamespace(material=other_mat)],
    )
    empty_obj = SimpleNamespace(type="EMPTY", material_slots=[])
    collected = collect_tier_materials(cast("list[object]", [None, empty_obj, mesh_a, mesh_b]))  # pyright: ignore[reportArgumentType]
    assert collected == [shared_mat, other_mat]


def test_msfs_exporter_invokes_patcher_after_gltf_export(tmp_path: Path) -> None:
    """MSFSExporter._export_single_lod_tier_gltf patches the freshly exported glTF file."""
    decal_mat = _FakeMaterial("Fuselage_Logo_Decal", {"msfs_material_type": 2})
    mesh_obj = MagicMock()
    mesh_obj.type = "MESH"
    mesh_obj.material_slots = [SimpleNamespace(material=decal_mat)]

    mock_bpy = MagicMock()

    def _fake_export_gltf(**kwargs: object) -> None:
        out_path = Path(str(kwargs["filepath"]))
        _write_gltf(
            out_path,
            {"asset": {"version": "2.0"}, "materials": [{"name": "Fuselage_Logo_Decal"}]},
        )

    mock_bpy.ops.export_scene.gltf.side_effect = _fake_export_gltf
    mock_ctx = SimpleNamespace(
        scene=SimpleNamespace(unit_settings=SimpleNamespace(scale_length=1.0)),
        view_layer=MagicMock(),
    )

    with patch("exporters.msfs_export.bpy", mock_bpy):
        err = MSFSExporter._export_single_lod_tier_gltf(
            context=mock_ctx,  # pyright: ignore[reportArgumentType]
            tier_idx=0,
            tier_objs=[mesh_obj],
            attachment_nodes=(),
            export_dir=str(tmp_path),
            clean_name="Airframe",
            is_skeletal=False,
        )

    assert err is None
    exported = json.loads((tmp_path / "Airframe_LOD0.gltf").read_text(encoding="utf-8"))
    assert exported["extensionsUsed"] == ["ASOBO_material_blend_gbuffer", "ASOBO_material_draw_order"]
    assert exported["materials"][0]["alphaMode"] == "BLEND"
    assert exported["materials"][0]["extensions"]["ASOBO_material_blend_gbuffer"] == {"enabled": True}
