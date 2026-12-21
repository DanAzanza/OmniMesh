"""
Unit tests for OmniMesh LOD Presets Subsystem (JSON storage, schema validation, atomic writes).
"""

from __future__ import annotations

from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import pytest


from core.exceptions import OmniMeshError
from core.lod_presets import (
    DEFAULT_LOD_PRESET_ID,
    LODPresetManager,
)
from ui.properties.lod_properties import sync_preset_tiers_from_preset, sync_preset_tiers_to_preset


def test_builtin_lod_presets_discovery_and_schema():
    """Verify all shipped JSON presets in presets/lod_presets/ are discovered and pass schema validation."""
    presets = LODPresetManager.load_presets(force_reload=True)
    expected_builtins = {
        "standard_4tier",
        "msfs_2024",
        "msfs_aircraft_huge_ext",
        "msfs_aircraft_big_ext",
        "msfs_aircraft_medium_ext",
        "msfs_aircraft_small_ext",
        "msfs_aircraft_interior",
        "mobile_vr",
    }
    for pid in expected_builtins:
        assert pid in presets, f"Expected built-in LOD preset '{pid}' not found in presets."
        pdata = presets[pid]
        assert pdata.get("name"), f"Preset '{pid}' must have a valid non-empty name."
        assert pdata.get("version", 0) >= 1, f"Preset '{pid}' must have schema version >= 1."
        assert pdata.get("_is_builtin") is True, f"Preset '{pid}' must be marked as built-in."
        assert "target_engine" not in pdata, f"Preset '{pid}' must remain engine-agnostic without 'target_engine'."
        assert pdata.get("budget_mode") in {"PERCENTAGE", "ABSOLUTE"}, f"Invalid budget_mode in '{pid}'."
        tiers = pdata.get("tiers", [])
        assert len(tiers) >= 2, f"Preset '{pid}' must define at least two LOD tiers."
        for idx, t in enumerate(tiers):
            assert t.get("name"), f"Tier {idx} in '{pid}' missing name."
            assert 0.01 <= t.get("screen_size_pct", 0) <= 100.0, f"Invalid screen_size_pct in tier {idx} of '{pid}'."
            if pdata.get("budget_mode") == "ABSOLUTE":
                assert t.get("target_tris", 0) >= 1, (
                    f"Missing or invalid target_tris in absolute tier {idx} of '{pid}'."
                )
            else:
                assert 0.01 <= t.get("target_tris_pct", 0) <= 100.0, (
                    f"Invalid target_tris_pct in tier {idx} of '{pid}'."
                )


def test_validate_lod_preset_schema_rejections():
    """Verify malformed LOD presets are rejected by schema validation."""
    assert LODPresetManager.validate_preset_schema(None) is None
    assert LODPresetManager.validate_preset_schema({}) is None
    assert LODPresetManager.validate_preset_schema({"name": ""}) is None
    assert LODPresetManager.validate_preset_schema({"name": "Valid", "tiers": []}) is None
    assert LODPresetManager.validate_preset_schema({"name": "Valid", "tiers": "not-a-list"}) is None

    # Tiers with non-dict or unparseable values
    bad_tiers = {"name": "Test", "tiers": [{"screen_size_pct": "invalid"}]}
    assert LODPresetManager.validate_preset_schema(bad_tiers) is None


def test_sanitize_id():
    """Verify ID sanitization strips invalid characters and guards DOS device names."""
    assert LODPresetManager.sanitize_id("My Custom LOD! 123") == "my_custom_lod_123"
    assert LODPresetManager.sanitize_id("../../../etc/passwd") == "etc_passwd"
    assert LODPresetManager.sanitize_id("CON") == "con_preset"
    assert LODPresetManager.sanitize_id("   ") == "custom_preset"


def test_save_and_delete_custom_lod_preset():
    """Verify custom LOD preset saving and deletion without mutating built-in presets."""
    with tempfile.TemporaryDirectory() as tmp_user_dir:
        tmp_path = Path(tmp_user_dir)
        with patch.object(LODPresetManager, "get_user_dir", return_value=tmp_path):
            custom_data = {
                "name": "Custom Mobile Flight",
                "version": 1,
                "description": "Custom aggressive curve for flight simulator mobile port",
                "target_engine": "MSFS_2024",
                "tiers": [
                    {"name": "LOD0", "screen_size_pct": 100.0, "target_tris_pct": 100.0},
                    {"name": "LOD1", "screen_size_pct": 45.0, "target_tris_pct": 40.0},
                    {"name": "LOD2", "screen_size_pct": 15.0, "target_tris_pct": 10.0},
                ],
            }

            custom_id = LODPresetManager.save_custom_preset(custom_data)
            assert custom_id == "custom_mobile_flight"

            # Verify saved file exists on disk
            json_file = tmp_path / f"{custom_id}.json"
            assert json_file.is_file()

            # Verify loaded through manager
            presets = LODPresetManager.load_presets(force_reload=True)
            assert custom_id in presets
            loaded = presets[custom_id]
            assert loaded["name"] == "Custom Mobile Flight"
            assert loaded["_is_builtin"] is False
            assert len(loaded["tiers"]) == 3

            # Test saving over built-in template stamps override metadata without turning it into a removable user preset
            override_id = LODPresetManager.save_custom_preset(custom_data, custom_id=DEFAULT_LOD_PRESET_ID)
            assert override_id == DEFAULT_LOD_PRESET_ID
            override_file = tmp_path / f"{DEFAULT_LOD_PRESET_ID}.json"
            assert override_file.is_file()
            assert LODPresetManager.has_user_override(DEFAULT_LOD_PRESET_ID) is True
            assert LODPresetManager.is_user_preset(DEFAULT_LOD_PRESET_ID) is False

            # Deleting override restores factory template
            assert LODPresetManager.delete_custom_preset(DEFAULT_LOD_PRESET_ID) is True
            assert not override_file.exists()
            assert LODPresetManager.has_user_override(DEFAULT_LOD_PRESET_ID) is False
            assert LODPresetManager.is_user_preset(DEFAULT_LOD_PRESET_ID) is False
            reloaded = LODPresetManager.load_presets(force_reload=True)
            assert reloaded[DEFAULT_LOD_PRESET_ID]["_is_builtin"] is True

            # Deleting again returns False since no user file exists
            assert LODPresetManager.delete_custom_preset(DEFAULT_LOD_PRESET_ID) is False

            # Delete custom preset
            assert LODPresetManager.delete_custom_preset(custom_id) is True
            assert not json_file.exists()
            assert custom_id not in LODPresetManager.load_presets(force_reload=True)


def test_duplicate_lod_preset():
    """Verify cloning an existing preset produces a unique user custom preset."""
    with tempfile.TemporaryDirectory() as tmp_user_dir:
        tmp_path = Path(tmp_user_dir)
        with patch.object(LODPresetManager, "get_user_dir", return_value=tmp_path):
            LODPresetManager.load_presets(force_reload=True)
            new_id = LODPresetManager.duplicate_preset("standard_4tier")
            assert new_id == "standard_4-tier_balanced_copy"

            presets = LODPresetManager.load_presets(force_reload=True)
            assert new_id in presets
            assert presets[new_id]["_is_builtin"] is False
            assert len(presets[new_id]["tiers"]) == 4


def test_get_enum_items():
    """Verify get_enum_items returns 3-tuples suitable for Blender EnumProperty."""
    items = LODPresetManager.get_enum_items()
    assert len(items) >= 5
    for item in items:
        assert len(item) == 3
        pid, name, desc = item
        assert pid and name


def test_chunking_preset_schema_validation():
    """Verify chunking dictionary validation with defaults and boundary clamping."""
    data = {
        "name": "Terrain Preset",
        "tiers": [{"name": "LOD0", "screen_size_pct": 100.0, "target_tris_pct": 100.0}],
        "chunking": {
            "enabled": True,
            "cell_size": 64.0,
            "split_z": True,
            "cell_size_z": 16.0,
            "partitioning_mode": "ADAPTIVE_CLUSTERING",
            "adaptive_target_polys": 25000,
            "enable_hlod": True,
            "hlod_start_tier": 3,
        },
    }
    validated = LODPresetManager.validate_preset_schema(data)
    assert validated is not None
    chunk = validated.get("chunking")
    assert chunk is not None
    assert chunk["enabled"] is True
    assert chunk["cell_size"] == 64.0
    assert chunk["split_z"] is True
    assert chunk["cell_size_z"] == 16.0
    assert chunk["partitioning_mode"] == "ADAPTIVE_CLUSTERING"
    assert chunk["adaptive_target_polys"] == 25000
    assert chunk["enable_hlod"] is True
    assert chunk["hlod_start_tier"] == 3


def test_impostor_culling_pinning_preset_schema():
    """Verify impostor, culling, and pinning validation, default fallbacks, and resolution 512."""
    data = {
        "name": "Full Feature Preset",
        "tiers": [{"name": "LOD0", "screen_size_pct": 100.0, "target_tris_pct": 100.0}],
        "impostor": {
            "enabled": True,
            "mode": "ORTHO_3_AXES",
            "resolution": "512",
            "replace_last_lod": True,
            "screen_size_pct": 2.0,
        },
        "culling": {
            "occlusion_enabled": True,
            "occlusion_lod_start": 2,
            "occlusion_ray_density": 32,
            "occlusion_evaluate_alpha": False,
            "slender_enabled": True,
        },
        "pinning": {
            "pin_uv_seams": False,
            "pin_material_borders": True,
        },
    }
    val = LODPresetManager.validate_preset_schema(data)
    assert val is not None

    imp = val["impostor"]
    assert imp["enabled"] is True
    assert imp["mode"] == "ORTHO_3_AXES"
    assert imp["resolution"] == "512"
    assert imp["replace_last_lod"] is True
    assert imp["screen_size_pct"] == 2.0

    cull = val["culling"]
    assert cull["occlusion_enabled"] is True
    assert cull["occlusion_lod_start"] == 2
    assert cull["occlusion_ray_density"] == 32
    assert cull["occlusion_evaluate_alpha"] is False
    assert cull["slender_enabled"] is True

    pin = val["pinning"]
    assert pin["pin_uv_seams"] is False
    assert pin["pin_material_borders"] is True

    # Test fallback defaults for legacy preset lacking these blocks
    legacy_data = {
        "name": "Legacy Preset",
        "tiers": [{"name": "LOD0", "screen_size_pct": 100.0, "target_tris_pct": 100.0}],
    }
    val_legacy = LODPresetManager.validate_preset_schema(legacy_data)
    assert val_legacy is not None
    assert val_legacy["impostor"]["enabled"] is False
    assert val_legacy["impostor"]["resolution"] == "2048"
    assert val_legacy["culling"]["occlusion_enabled"] is True
    assert val_legacy["culling"]["occlusion_lod_start"] == 1
    assert val_legacy["pinning"]["pin_uv_seams"] is True


def test_lod_preset_create_new_and_rename(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Verify LODPresetManager.create_new_preset and rename_custom_preset lifecycle and negative boundaries."""
    monkeypatch.setattr(LODPresetManager, "get_user_dir", classmethod(lambda cls: tmp_path))
    LODPresetManager.load_presets(force_reload=True)

    new_id = LODPresetManager.create_new_preset("My Custom LOD", template_id="minimal")
    assert new_id == "my_custom_lod"
    assert not LODPresetManager.is_builtin(new_id)
    preset = LODPresetManager.get_preset(new_id)
    assert preset["name"] == "My Custom LOD"
    assert "description" not in preset
    assert len(preset["tiers"]) == 1

    # Rename custom preset
    renamed_id = LODPresetManager.rename_custom_preset(new_id, "Renamed Custom LOD")
    assert renamed_id == "renamed_custom_lod"
    assert not (tmp_path / f"{new_id}.json").exists()
    assert (tmp_path / f"{renamed_id}.json").exists()
    assert LODPresetManager.get_preset(renamed_id)["name"] == "Renamed Custom LOD"

    # Negative: cannot rename built-in preset
    with pytest.raises(PermissionError, match="Cannot rename built-in factory preset"):
        LODPresetManager.rename_custom_preset("standard_4tier", "Hacked Standard")

    # Negative: empty name rejected
    with pytest.raises(ValueError, match="Preset name cannot be empty"):
        LODPresetManager.create_new_preset("   ")


def test_impostor_underside_and_grid_size_preset_schema_and_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Verify preset schema clamping/defaults and UI hydrate/serialize round-trip for underside & grid_size."""
    monkeypatch.setattr(LODPresetManager, "get_user_dir", classmethod(lambda cls: tmp_path))
    LODPresetManager.load_presets(force_reload=True)

    data = {
        "name": "Octahedral Sphere Preset",
        "tiers": [{"name": "LOD0", "screen_size_pct": 100.0, "target_tris_pct": 100.0}],
        "impostor": {
            "enabled": True,
            "mode": "OCTAHEDRAL_SPHERE",
            "render_underside": True,
            "grid_size": 12,
            "resolution": "4096",
        },
    }
    validated = LODPresetManager.validate_preset_schema(data)
    assert validated is not None
    assert validated["impostor"]["mode"] == "OCTAHEDRAL_SPHERE"
    assert validated["impostor"]["render_underside"] is True
    assert validated["impostor"]["grid_size"] == 12

    # Boundary clamping & invalid / bool rejection
    bad_low = LODPresetManager.validate_preset_schema(
        {"name": "LowGrid", "tiers": data["tiers"], "impostor": {"mode": "OCTAHEDRAL_HEMI", "grid_size": 1}}
    )
    bad_high = LODPresetManager.validate_preset_schema(
        {"name": "HighGrid", "tiers": data["tiers"], "impostor": {"mode": "OCTAHEDRAL_HEMI", "grid_size": 99}}
    )
    bad_bool = LODPresetManager.validate_preset_schema(
        {"name": "BoolGrid", "tiers": data["tiers"], "impostor": {"mode": "OCTAHEDRAL_HEMI", "grid_size": True}}
    )
    bad_str = LODPresetManager.validate_preset_schema(
        {"name": "StrGrid", "tiers": data["tiers"], "impostor": {"mode": "OCTAHEDRAL_HEMI", "grid_size": "abc"}}
    )
    assert bad_low is not None and bad_low["impostor"]["grid_size"] == 4
    assert bad_high is not None and bad_high["impostor"]["grid_size"] == 32
    assert bad_bool is not None and bad_bool["impostor"]["grid_size"] == 8
    assert bad_str is not None and bad_str["impostor"]["grid_size"] == 8

    # Hydrate & serialize round-trip via sync_preset_tiers_from_preset / sync_preset_tiers_to_preset
    class _TierList(list):
        def add(self):
            item = SimpleNamespace(name="", screen_size_pct=100.0, target_tris_pct=100.0, target_tris=1000)
            self.append(item)
            return item

    custom_id = LODPresetManager.save_custom_preset(validated, custom_id="octahedral_sphere_preset")
    props = SimpleNamespace(
        lod_preset=custom_id,
        lod_preset_active_tiers=_TierList(),
        lod_preset_active_id="",
        lod_preset_budget_mode="PERCENTAGE",
        lod_preset_active_tier_index=0,
        lod_preset_is_dirty=False,
        enable_impostor_lod=False,
        impostor_mode="ORTHO_3_AXES",
        impostor_render_underside=False,
        impostor_grid_size=8,
        impostor_resolution="2048",
        impostor_replace_last_lod=True,
        lods=[],
    )
    sync_preset_tiers_from_preset(props, validated)
    assert props.enable_impostor_lod is True
    assert props.impostor_mode == "OCTAHEDRAL_HEMI"
    assert props.impostor_render_underside is True
    assert props.impostor_grid_size == 12

    props.impostor_grid_size = 16
    saved_id = sync_preset_tiers_to_preset(props, preset_id=custom_id)
    reloaded = LODPresetManager.get_preset(saved_id)
    assert reloaded["impostor"]["mode"] == "OCTAHEDRAL_SPHERE"
    assert reloaded["impostor"]["render_underside"] is True
    assert reloaded["impostor"]["grid_size"] == 16


def test_delete_custom_preset_raises_on_unlink_error() -> None:
    """Verify delete_custom_preset surfaces OSError via OmniMeshError instead of swallowing."""
    import pytest
    from core.exceptions import OmniMeshError

    with tempfile.TemporaryDirectory() as tmp_user_dir:
        tmp_path = Path(tmp_user_dir)
        with patch.object(LODPresetManager, "get_user_dir", return_value=tmp_path):
            custom_id = LODPresetManager.duplicate_preset("standard_4tier", "Locked Preset")
            with (
                patch.object(Path, "unlink", side_effect=PermissionError("locked")),
                pytest.raises(OmniMeshError, match="Failed deleting LOD preset"),
            ):
                LODPresetManager.delete_custom_preset(custom_id)


def test_builtin_preset_user_override_and_reset_cycle() -> None:
    """Verify BasePresetManager saves built-in overrides cleanly and restores factory defaults on reset."""
    with tempfile.TemporaryDirectory() as tmp_user_dir:
        tmp_path = Path(tmp_user_dir)
        with patch.object(LODPresetManager, "get_user_dir", return_value=tmp_path):
            LODPresetManager.load_presets(force_reload=True)
            assert LODPresetManager.has_user_override(DEFAULT_LOD_PRESET_ID) is False
            assert LODPresetManager.reset_builtin_preset(DEFAULT_LOD_PRESET_ID) is False
            assert LODPresetManager.reset_builtin_preset("nonexistent_custom_id") is False

            orig = dict(LODPresetManager.get_preset(DEFAULT_LOD_PRESET_ID))
            orig_tau = float(orig["tau_sse"])
            modified = dict(orig)
            modified["tau_sse"] = 0.25
            modified["tau_sse_pct"] = 0.25
            modified["ui_mode"] = "ADVANCED"
            modified["simple_tris_ratio"] = 0.35

            saved_id = LODPresetManager.save_user_override(modified, DEFAULT_LOD_PRESET_ID)
            assert saved_id == DEFAULT_LOD_PRESET_ID
            assert LODPresetManager.is_builtin(DEFAULT_LOD_PRESET_ID) is True
            assert LODPresetManager.has_user_override(DEFAULT_LOD_PRESET_ID) is True
            overlaid = LODPresetManager.get_preset(DEFAULT_LOD_PRESET_ID)
            assert overlaid["tau_sse"] == 0.25
            assert overlaid["ui_mode"] == "ADVANCED"

            assert LODPresetManager.reset_builtin_preset(DEFAULT_LOD_PRESET_ID) is True
            assert LODPresetManager.has_user_override(DEFAULT_LOD_PRESET_ID) is False
            restored = LODPresetManager.get_preset(DEFAULT_LOD_PRESET_ID)
            assert restored["tau_sse"] == orig_tau
            assert restored["ui_mode"] == "SIMPLE"


def test_shipped_presets_ui_mode_and_ratio_validation() -> None:
    """Verify MSFS presets use ADVANCED while generic presets use SIMPLE with clamped dual ratios."""
    LODPresetManager.load_presets(force_reload=True)
    presets = LODPresetManager.load_presets()
    for pid, pdata in presets.items():
        if not pdata.get("_is_builtin"):
            continue
        if pid.startswith("msfs_"):
            assert pdata["ui_mode"] == "ADVANCED", f"{pid} must default to ADVANCED mode"
        else:
            assert pdata["ui_mode"] == "SIMPLE", f"{pid} must default to SIMPLE mode"
            assert pdata["simple_tris_ratio"] == 0.5
            assert pdata["simple_screen_ratio"] == 0.5

    # Schema boundary validation clamps ratios and invalid enum strings safely
    clamped = LODPresetManager.validate_preset_schema(
        {
            "name": "Clamped Ratio",
            "ui_mode": "BOGUS",
            "simple_tris_ratio": 0.01,
            "simple_screen_ratio": 5.0,
            "hierarchy_mode": "MERGE_AT_TIER",
            "merge_start_tier": 2,
            "consolidate_hierarchy": True,
            "rigging": {"max_bone_influences": "16", "enable_bone_pruning": False},
            "tiers": [{"name": "LOD0", "screen_size_pct": 100.0, "target_tris_pct": 100.0}],
        }
    )
    assert clamped is not None
    assert clamped["ui_mode"] == "SIMPLE"
    assert clamped["simple_tris_ratio"] == 0.10
    assert clamped["simple_screen_ratio"] == 0.95
    assert "hierarchy_mode" not in clamped
    assert "merge_start_tier" not in clamped
    assert "consolidate_hierarchy" not in clamped
    assert clamped["rigging"]["max_bone_influences"] == "4"
    assert clamped["rigging"]["enable_bone_pruning"] is False


def test_lod_presets_security_traversal_and_malformed_json_boundaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify path traversal rejection, forged override immunity, NaN/None schema coercion, and persistence."""
    import json

    monkeypatch.setattr(LODPresetManager, "get_user_dir", classmethod(lambda cls: tmp_path))
    monkeypatch.setattr(
        LODPresetManager, "get_pipeline_state", classmethod(lambda cls: {"last_lod_preset": "mobile_vr"})
    )

    saved_calls: list[tuple[str, str]] = []
    monkeypatch.setattr(
        LODPresetManager,
        "set_pipeline_setting",
        classmethod(lambda cls, k, v: saved_calls.append((k, v))),
    )

    # 1. Path traversal / reserved DOS device names rejected on delete and is_user_preset
    assert LODPresetManager.delete_custom_preset("../user_state") is False
    assert LODPresetManager.delete_custom_preset("CON") is False
    assert LODPresetManager.delete_custom_preset("   ") is False
    assert LODPresetManager.is_user_preset("../user_state") is False

    # 2. Forged _is_builtin_override on non-builtin stem cannot escalate to built-in status
    forged_path = tmp_path / "forged_custom.json"
    forged_path.write_text(
        json.dumps(
            {
                "name": "Forged",
                "_is_builtin_override": True,
                "tiers": [{"name": "LOD0", "screen_size_pct": 100.0, "target_tris_pct": 100.0}],
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "corrupt.json").write_text("{bad json", encoding="utf-8")

    presets = LODPresetManager.load_presets(force_reload=True)
    assert "forged_custom" in presets
    assert presets["forged_custom"]["_is_builtin"] is False
    assert "_has_user_override" not in presets["forged_custom"]

    # 3. Null, bool, NaN, Inf fields across schema blocks fail safe without TypeError/ValueError
    validated_abs = LODPresetManager.validate_preset_schema(
        {
            "name": "NullHardened",
            "budget_mode": "ABSOLUTE",
            "version": None,
            "tau_sse": float("nan"),
            "cull_screen_size_pct": True,
            "_is_builtin": True,
            "_has_user_override": True,
            "_filepath": "leak",
            "tiers": [
                {"name": "BadNull", "screen_size_pct": None, "target_tris_pct": 50.0},
                {"name": "Good", "screen_size_pct": 100.0, "target_tris_pct": 100.0, "target_tris": None},
            ],
            "chunking": {"cell_size": None, "hlod_start_tier": False, "adaptive_target_polys": float("inf")},
            "impostor": {"screen_size_pct": True, "grid_size": None},
            "culling": {"occlusion_lod_start": None, "occlusion_ray_density": "nan"},
        }
    )
    assert validated_abs is not None
    assert len(validated_abs["tiers"]) == 1
    assert validated_abs["tiers"][0]["target_tris"] == 1000
    assert validated_abs["tau_sse"] == 0.08
    assert validated_abs["cull_screen_size_pct"] == 0.5
    assert validated_abs["chunking"]["cell_size"] == 32.0
    assert validated_abs["chunking"]["hlod_start_tier"] == 2
    assert validated_abs["chunking"]["adaptive_target_polys"] == 50000
    assert validated_abs["impostor"]["screen_size_pct"] == 1.5
    assert validated_abs["culling"]["occlusion_lod_start"] == 1
    assert validated_abs["culling"]["occlusion_ray_density"] == 16
    assert "_is_builtin" not in validated_abs
    assert "_filepath" not in validated_abs

    # 4. Persistence helpers strip whitespace and validate cached preset IDs
    assert LODPresetManager.get_last_active_preset() == "mobile_vr"
    LODPresetManager.set_last_active_preset("   ")
    assert saved_calls == []
    LODPresetManager.set_last_active_preset("  standard_4tier  ")
    assert saved_calls == [("last_lod_preset", "standard_4tier")]


def test_lod_presets_symlink_confinement_tris_parsing_and_hijack_protection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Enforces symlink confinement on load/save/delete, safe _parse_positive_tris, and non-override hijack guard."""
    import json
    import os
    from core.lod_presets import _parse_positive_tris

    for bad_tris in ("+-5", "--5", "²", "0", "-10", float("inf"), float("nan"), True, None):
        assert _parse_positive_tris(bad_tris) is None
    assert _parse_positive_tris("250") == 250
    assert _parse_positive_tris(42.9) == 42

    assert LODPresetManager.validate_preset_schema({"name": None, "tiers": [{"screen_size_pct": 100.0}]}) is None
    val_null = LODPresetManager.validate_preset_schema(
        {
            "name": "NullFlags",
            "preserve_slot_indexing": None,
            "tiers": [{"name": None, "screen_size_pct": 100.0, "target_tris_pct": 100.0}],
            "culling": {"occlusion_enabled": None},
        }
    )
    assert val_null is not None
    assert val_null["preserve_slot_indexing"] is True
    assert val_null["tiers"][0]["name"] == "LOD0"
    assert val_null["culling"]["occlusion_enabled"] is True

    user_dir = tmp_path / "user"
    outside_dir = tmp_path / "outside"
    user_dir.mkdir()
    outside_dir.mkdir()

    # Non-override user file using built-in stem must NOT overwrite factory built-in
    (user_dir / "standard_4tier.json").write_text(
        json.dumps(
            {
                "name": "User Attempted Hijack",
                "tiers": [{"name": "LOD0", "screen_size_pct": 100.0, "target_tris_pct": 100.0}],
            }
        ),
        encoding="utf-8",
    )
    outside_file = outside_dir / "outside.json"
    outside_file.write_text(
        json.dumps(
            {"name": "Escaped", "tiers": [{"name": "LOD0", "screen_size_pct": 100.0, "target_tris_pct": 100.0}]}
        ),
        encoding="utf-8",
    )
    real_custom = user_dir / "victim.json"
    real_custom.write_text(
        json.dumps({"name": "Victim", "tiers": [{"name": "LOD0", "screen_size_pct": 100.0, "target_tris_pct": 100.0}]}),
        encoding="utf-8",
    )
    try:
        os.symlink(outside_file, user_dir / "ext_link.json")
        os.symlink(real_custom, user_dir / "intra_link.json")
        has_symlink = True
    except (OSError, NotImplementedError):
        has_symlink = False

    monkeypatch.setattr(LODPresetManager, "get_user_dir", classmethod(lambda cls: user_dir))
    loaded = LODPresetManager.load_presets(force_reload=True)
    assert loaded["standard_4tier"]["_is_builtin"] is True
    assert "user_standard_4tier" in loaded and loaded["user_standard_4tier"]["_is_builtin"] is False
    if has_symlink:
        assert "ext_link" not in loaded
        assert "intra_link" not in loaded
        assert LODPresetManager.delete_custom_preset("intra_link") is False
        assert real_custom.exists()
        with pytest.raises(OmniMeshError, match="escapes"):
            LODPresetManager.save_custom_preset(
                {
                    "name": "OverwriteLink",
                    "tiers": [{"name": "LOD0", "screen_size_pct": 100.0, "target_tris_pct": 100.0}],
                },
                custom_id="ext_link",
            )
