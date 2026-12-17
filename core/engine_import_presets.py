"""
OmniMesh Engine Import Presets Subsystem.
Manages decoupled JSON-based templates for importing full game/simulation engine projects
(MSFS 2024/2020, glTF LOD hierarchies, spatial markers, lighting, and cameras).
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

if TYPE_CHECKING:
    import bpy
else:
    try:
        import bpy
    except ImportError:
        bpy = None

from .io_utils import resolve_user_presets_dir
from .pbr_presets import BasePresetManager

DEFAULT_ENGINE_IMPORT_PRESET_ID = "msfs_2024_aircraft"


class EngineImportPresetManager(BasePresetManager):
    """Manages Engine / Project Importer presets (MSFS 2024, MSFS 2020, etc.)."""

    CATEGORY: ClassVar[str] = "engine_import"
    SCHEMA_TYPE: ClassVar[str] = "omnimesh_engine_import_preset"
    DEFAULT_PRESET_ID: ClassVar[str] = DEFAULT_ENGINE_IMPORT_PRESET_ID

    @classmethod
    def get_builtin_dir(cls) -> Path:
        """Returns path to shipped factory presets for engine project imports."""
        return Path(__file__).resolve().parent.parent / "presets" / "engine_import"

    @classmethod
    def get_user_dir(cls) -> Path:
        """Returns path to user custom presets directory for engine imports."""
        return resolve_user_presets_dir("engine_import", bpy_mod=bpy)

    @classmethod
    def validate_preset_schema(cls, data: object) -> dict[str, Any] | None:
        """Validates engine import preset dictionary structure against schema rules."""
        if not isinstance(data, dict):
            return None

        name = cls._coerce_strict_str(data.get("name"))
        if not name:
            return None

        engine = (cls._coerce_strict_str(data.get("engine")) or "MSFS_2024").upper()
        if engine not in {"MSFS_2024", "GENERIC"}:
            return None

        model_target = (cls._coerce_strict_str(data.get("model_target")) or "EXTERIOR_ONLY").upper()
        if model_target not in {"EXTERIOR_ONLY", "INTERIOR_ONLY", "BOTH_SEPARATE"}:
            model_target = "EXTERIOR_ONLY"

        return {
            "$schema": cls.SCHEMA_TYPE,
            "name": name,
            "engine": engine,
            "import_geometry": cls._coerce_strict_bool(data.get("import_geometry"), True),
            "import_spatial": cls._coerce_strict_bool(data.get("import_spatial"), True),
            "import_lights": cls._coerce_strict_bool(data.get("import_lights"), True),
            "import_cameras": cls._coerce_strict_bool(data.get("import_cameras"), True),
            "model_target": model_target,
            "use_lod0_suffix": cls._coerce_strict_bool(data.get("use_lod0_suffix"), True),
            "auto_assign_screen_pct": cls._coerce_strict_bool(data.get("auto_assign_screen_pct"), True),
            "deduplicate_materials": cls._coerce_strict_bool(data.get("deduplicate_materials"), True),
            "reuse_master_rig": cls._coerce_strict_bool(data.get("reuse_master_rig"), True),
        }

    @classmethod
    def _get_minimal_starter(cls, clean_name: str) -> dict[str, Any]:
        """Returns a schema-valid starter engine import preset dictionary."""
        return {
            "$schema": cls.SCHEMA_TYPE,
            "name": clean_name,
            "engine": "MSFS_2024",
            "import_geometry": True,
            "import_spatial": False,
            "import_lights": False,
            "import_cameras": False,
            "model_target": "EXTERIOR_ONLY",
            "use_lod0_suffix": True,
            "auto_assign_screen_pct": True,
            "deduplicate_materials": True,
            "reuse_master_rig": True,
        }

    @classmethod
    def get_preset(cls, preset_id: str) -> dict[str, Any]:
        """Retrieves preset defensive copy by ID with safe fallback and preset_id injected."""
        presets = cls.load_presets()
        target_id = preset_id
        if target_id not in presets:
            target_id = cls.DEFAULT_PRESET_ID
        if target_id not in presets and presets:
            target_id = next(iter(presets.keys()))
        base = presets.get(target_id)
        data = copy.deepcopy(base) if base is not None else cls._get_minimal_starter("Fallback Preset")
        data["preset_id"] = target_id
        return data


def get_engine_import_preset(preset_id: str) -> dict[str, Any]:
    """Retrieves an engine import preset by ID with fallback to factory default."""
    return EngineImportPresetManager.get_preset(preset_id)


def save_engine_import_preset(preset_data: dict[str, Any], custom_id: str | None = None) -> str:
    """Saves custom engine import preset to user presets directory."""
    return EngineImportPresetManager.save_custom_preset(preset_data, custom_id=custom_id)


def duplicate_engine_import_preset(source_id: str, new_name: str | None = None) -> str:
    """Duplicates an engine import preset into a user custom preset."""
    return EngineImportPresetManager.duplicate_preset(source_id, new_name=new_name or "")


def delete_engine_import_preset(preset_id: str) -> bool:
    """Deletes a custom engine import preset."""
    return EngineImportPresetManager.delete_custom_preset(preset_id)


def list_engine_import_presets() -> list[dict[str, Any]]:
    """Lists all available (built-in and custom) engine import presets."""
    presets = EngineImportPresetManager.load_presets(force_reload=True)
    items: list[dict[str, Any]] = []
    for pid, pdata in presets.items():
        entry = copy.deepcopy(pdata)
        entry["preset_id"] = pid
        items.append(entry)
    return items
