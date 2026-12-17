"""
Edge-case, schema security, path confinement, and concurrency tests for core/pbr_presets.py.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from core.exceptions import OmniMeshError
from core.pbr_presets import PBRImportPresetManager, format_texture_name


def test_format_texture_name_sanitizes_traversal_and_backrefs() -> None:
    """Verify format_texture_name blocks ../ traversal, regex backreferences, and dot-dot fallback."""
    assert format_texture_name(pattern="../../etc/{material}", material="Wood") == "etc_Wood"
    assert format_texture_name(material="..", suffix="/../../pwn") == "pwn"
    assert format_texture_name(material="..") == "Material"
    assert format_texture_name(material="Hull\\1", suffix="\\_BC\\g<0>") == "Hull_1_BC_g_0"


def test_validate_preset_schema_rejects_malformed_and_strips_transients() -> None:
    """Verify None/bool/NaN values never leak or crash schema validation and transients are stripped."""
    assert PBRImportPresetManager.validate_preset_schema({"name": None, "maps": []}) is None
    malformed_map = {
        "name": "Custom",
        "version": "not_an_int",
        "_is_builtin": True,
        "_filepath": "/secret/path.json",
        "maps": [
            {"id": None, "channels": {"r": {"target": "Roughness"}}},
            {"id": "ok_bad_sfx", "suffixes": [None, 123, "  "], "channels": {"r": {"target": "Roughness"}}},
            {
                "id": "valid",
                "suffixes": ["_R", None, "  "],
                "channels": {
                    "r": {"target": "Roughness", "default": float("nan")},
                    "g": {"target": "Metallic", "default": True},
                    "b": {"target": None},
                },
            },
        ],
    }
    validated = PBRImportPresetManager.validate_preset_schema(malformed_map)
    assert validated is not None
    assert validated["version"] == 2
    assert "_is_builtin" not in validated
    assert "_filepath" not in validated
    assert len(validated["maps"]) == 1
    assert validated["maps"][0]["suffixes"] == ["_R"]
    assert validated["maps"][0]["channels"]["r"]["default"] == 0.0
    assert validated["maps"][0]["channels"]["g"]["default"] == 0.0
    assert "b" not in validated["maps"][0]["channels"]


def test_get_pipeline_state_handles_non_dict_json(tmp_path: Path) -> None:
    """Valid non-dict JSON in user_state.json returns {} so set_pipeline_setting does not crash."""
    state_file = tmp_path / "user_state.json"
    with patch.object(PBRImportPresetManager, "get_state_file", return_value=state_file):
        for payload in ("[]", '"hello"', "null"):
            state_file.write_text(payload, encoding="utf-8")
            assert PBRImportPresetManager.get_pipeline_state() == {}
        PBRImportPresetManager.set_pipeline_setting("last_importer_preset", "unreal_engine_5")
        assert PBRImportPresetManager.get_pipeline_state()["last_importer_preset"] == "unreal_engine_5"


def test_user_override_lifecycle_and_duplicate_hygiene(tmp_path: Path) -> None:
    """Verify user overrides, reset_builtin_preset, colliding JSON resilience, and duplicate disk cleanliness."""
    valid_override = {
        "name": "UE5 User Override",
        "maps": [
            {
                "id": "base_color",
                "suffixes": ["_BC"],
                "channels": {"rgb": {"target": "Base Color", "invert": False}},
            }
        ],
    }
    with patch.object(PBRImportPresetManager, "get_user_dir", return_value=tmp_path):
        with pytest.raises(ValueError, match="not a built-in"):
            PBRImportPresetManager.save_user_override(valid_override, "non_builtin_id")

        pid = PBRImportPresetManager.save_user_override(valid_override, "unreal_engine_5")
        assert pid == "unreal_engine_5"
        assert PBRImportPresetManager.has_user_override("unreal_engine_5") is True
        assert PBRImportPresetManager.is_builtin("unreal_engine_5") is True

        # Non-override user file colliding with built-in gets namespaced under user_*; corrupt file skipped
        (tmp_path / "standard_pbr_split.json").write_text("{corrupt", encoding="utf-8")
        PBRImportPresetManager.load_presets(force_reload=True)

        assert PBRImportPresetManager.reset_builtin_preset("unreal_engine_5") is True
        assert PBRImportPresetManager.has_user_override("unreal_engine_5") is False

        dup_id = PBRImportPresetManager.duplicate_preset("unreal_engine_5", "Clean Duplicate")
        saved = json.loads((tmp_path / f"{dup_id}.json").read_text(encoding="utf-8"))
        assert "_is_builtin" not in saved
        assert "_filepath" not in saved


def test_preset_path_confinement_and_thread_safety(tmp_path: Path) -> None:
    """Verify delete/rename reject out-of-bounds paths and concurrent preset access stays consistent."""
    outside = tmp_path / "outside.json"
    outside.write_text('{"name": "Outside", "maps": []}', encoding="utf-8")
    user_dir = tmp_path / "user"
    user_dir.mkdir()

    assert PBRImportPresetManager._remove_preset_file_with_retry(outside, user_dir) is False
    assert outside.exists()
    with pytest.raises(OmniMeshError, match="escapes directory"):
        PBRImportPresetManager._ensure_confined_path(outside, user_dir)

    with patch.object(PBRImportPresetManager, "get_user_dir", return_value=user_dir):
        pid = PBRImportPresetManager.create_new_preset("Concurrent Base")

        def _worker(idx: int) -> str:
            presets = PBRImportPresetManager.load_presets()
            assert pid in presets
            return PBRImportPresetManager.sanitize_id(f"preset_{idx}")

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(_worker, range(8)))
        assert len(results) == 8
