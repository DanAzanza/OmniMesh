"""
OmniMesh Config Presets Subsystem.
Manages JSON templates for generating MSFS configuration objects
(spatial markers, lights, cameras, exits, engines) from scratch for active assets.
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

DEFAULT_CONFIG_PRESET_ID = "plane_general_aviation"
_LIST_SECTIONS: tuple[str, ...] = (
    "spatial",
    "lights",
    "cameras",
    "exits",
    "engines",
    "station_loads",
    "interactions",
)


def _validate_dict_list_section(raw: object) -> list[dict[str, Any]] | None:
    """Validates a config preset section is a list of dictionaries."""
    if not isinstance(raw, list):
        return None
    if not all(isinstance(entry, dict) for entry in raw):
        return None
    return [dict(entry) for entry in raw]


class ConfigPresetManager(BasePresetManager):
    """Manages Config Presets (GA Plane, Airliner, Taildragger, Airport, etc.)."""

    CATEGORY: ClassVar[str] = "config"
    SCHEMA_TYPE: ClassVar[str] = "omnimesh_config_preset"
    DEFAULT_PRESET_ID: ClassVar[str] = DEFAULT_CONFIG_PRESET_ID

    @classmethod
    def get_builtin_dir(cls) -> Path:
        """Returns path to shipped factory presets for config objects."""
        return Path(__file__).resolve().parent.parent / "presets" / "config"

    @classmethod
    def get_user_dir(cls) -> Path:
        """Returns path to user custom presets directory for config objects."""
        return resolve_user_presets_dir("config", bpy_mod=bpy)

    @classmethod
    def validate_preset_schema(cls, data: object) -> dict[str, Any] | None:
        """Validates config preset dictionary structure against schema rules."""
        if not isinstance(data, dict):
            return None

        name = cls._coerce_strict_str(data.get("name"))
        if not name:
            return None

        archetype = cls._coerce_strict_str(data.get("archetype")).lower() or "general_aviation"
        validated: dict[str, Any] = {
            "$schema": cls.SCHEMA_TYPE,
            "name": name,
            "archetype": archetype,
            "is_scenery": cls._coerce_strict_bool(data.get("is_scenery"), False),
            "include_spatial": cls._coerce_strict_bool(data.get("include_spatial"), True),
            "include_lights": cls._coerce_strict_bool(data.get("include_lights"), True),
            "include_cameras": cls._coerce_strict_bool(data.get("include_cameras"), True),
            "include_exits": cls._coerce_strict_bool(data.get("include_exits"), True),
            "include_engines": cls._coerce_strict_bool(data.get("include_engines"), True),
            "include_interactions": cls._coerce_strict_bool(data.get("include_interactions"), True),
        }
        for section in _LIST_SECTIONS:
            raw_section = data.get(section, [])
            parsed = _validate_dict_list_section(raw_section)
            if parsed is None:
                return None
            validated[section] = parsed
        return validated

    @classmethod
    def _get_minimal_starter(cls, clean_name: str) -> dict[str, Any]:
        """Returns a schema-valid starter config preset dictionary."""
        return {
            "$schema": cls.SCHEMA_TYPE,
            "name": clean_name,
            "archetype": "general_aviation",
            "is_scenery": False,
            "include_spatial": True,
            "include_lights": True,
            "include_cameras": True,
            "include_exits": True,
            "include_engines": True,
            "include_interactions": True,
            "spatial": [],
            "lights": [],
            "cameras": [],
            "exits": [],
            "engines": [],
            "station_loads": [],
            "interactions": [],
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
        preset = copy.deepcopy(base) if base is not None else cls._get_minimal_starter("Fallback Preset")
        preset["preset_id"] = target_id
        return preset

    @classmethod
    def delete_preset(cls, preset_id: str) -> bool:
        """Alias to delete_custom_preset for uniform preset manager semantics."""
        return cls.delete_custom_preset(preset_id)


def get_config_preset(preset_id: str) -> dict[str, Any]:
    """Retrieves a configuration preset by ID with fallback to factory default."""
    return ConfigPresetManager.get_preset(preset_id)


def save_config_preset(preset_data: dict[str, Any], custom_id: str | None = None) -> str:
    """Saves custom configuration preset to user presets directory."""
    return ConfigPresetManager.save_custom_preset(preset_data, custom_id=custom_id)


def duplicate_config_preset(source_id: str, new_name: str | None = None) -> str:
    """Duplicates a configuration preset into a user custom preset."""
    return ConfigPresetManager.duplicate_preset(source_id, new_name=new_name or "")


def delete_config_preset(preset_id: str) -> bool:
    """Deletes a custom configuration preset."""
    return ConfigPresetManager.delete_custom_preset(preset_id)


def list_config_presets() -> list[dict[str, Any]]:
    """Lists all available (built-in and custom) configuration presets."""
    presets = ConfigPresetManager.load_presets(force_reload=True)
    items: list[dict[str, Any]] = []
    for pid, pdata in presets.items():
        entry = copy.deepcopy(pdata)
        entry["preset_id"] = pid
        items.append(entry)
    return items
