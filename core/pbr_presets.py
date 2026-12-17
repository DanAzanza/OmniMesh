"""
OmniMesh PBR Presets Subsystem.
Manages decoupled JSON-based templates for Import and Export, schema validation,
atomic disk I/O, and cross-session pipeline state persistence.
"""

from __future__ import annotations

import copy
import json
import logging
import math
import os
from pathlib import Path
import re
import threading
import time
from typing import TYPE_CHECKING, Any, ClassVar

from .exceptions import OmniMeshError
from .io_utils import atomic_write_text, resolve_user_presets_dir

if TYPE_CHECKING:
    import bpy
else:
    try:
        import bpy
    except ImportError:
        bpy = None

logger = logging.getLogger(__name__)

DEFAULT_PRESET_ID = "unreal_engine_5"
DEFAULT_NAMING_PATTERN = "{asset}_{material}{suffix}{udim}"


def format_texture_name(
    pattern: str = DEFAULT_NAMING_PATTERN,
    asset: str = "",
    material: str = "",
    suffix: str = "",
    udim: str = "",
) -> str:
    """Formats a texture file name from a naming pattern string with fallback safety.

    Supported placeholders (case-insensitive):
      - {asset}, {asset_name}, {assetname}: Asset identifier
      - {material}, {material_name}, {materialname}: Material identifier
      - {suffix}, {type}, {texturart}, {texture_type}: Texture map role/suffix
      - {udim}: Optional UDIM tile index (e.g. '1001' or '_1001')
    """
    clean_mat = re.sub(r"[^\w\-]", "_", material or "Material")
    clean_asset = re.sub(r"[^\w\-]", "_", asset or "")

    raw_suffix = re.sub(r"[^\w\-]", "_", suffix.strip()).lstrip("_")
    clean_suffix = f"_{raw_suffix}" if raw_suffix else ""
    pure_type = raw_suffix

    clean_udim = ""
    if udim:
        u_str = re.sub(r"[^\w\-]", "_", str(udim).strip()).lstrip("_")
        if u_str:
            clean_udim = f"_{u_str}"

    effective_pattern = pattern or DEFAULT_NAMING_PATTERN

    replacements: dict[str, str] = {
        "{asset}": clean_asset, "{asset_name}": clean_asset, "{assetname}": clean_asset,
        "{material}": clean_mat, "{material_name}": clean_mat, "{materialname}": clean_mat,
        "{suffix}": clean_suffix, "{type}": pure_type, "{texturart}": pure_type,
        "{texture_type}": pure_type, "{udim}": clean_udim,
    }

    result = effective_pattern
    for ph, val in replacements.items():
        result = re.sub(re.escape(ph), lambda _match, rep=val: rep, result, flags=re.IGNORECASE)

    # Strip any unrecognized {placeholder} tokens, sanitize separators, and trim boundary chars
    result = re.sub(r"\{[a-zA-Z0-9_]+\}", "", result)
    result = re.sub(r"[^\w\-]", "_", result)
    result = re.sub(r"_+", "_", result).strip("_-")
    fallback_mat = re.sub(r"_+", "_", clean_mat).strip("_-") or "Material"
    return result or fallback_mat


def get_state_file() -> Path:
    """Returns path to the user state JSON file tracking cross-session preferences."""
    return BasePresetManager.get_state_file()


def get_pipeline_state() -> dict[str, Any]:
    """Retrieves entire persistent pipeline state dictionary."""
    return BasePresetManager.get_pipeline_state()


def set_pipeline_setting(key: str, value: object) -> None:
    """Persists a single pipeline setting to user_state.json with atomic replacement."""
    BasePresetManager.set_pipeline_setting(key, value)


_PRESET_CACHE: dict[str, dict[str, Any]] = {}
_INITIALIZED_CATEGORIES: set[str] = set()
_PRESET_LOCK = threading.RLock()
_TRANSIENT_PRESET_KEYS: tuple[str, ...] = (
    "description", "_is_builtin", "_is_builtin_override", "_has_user_override", "_filepath",
)


def _parse_finite_float(raw: object, fallback: float) -> float:
    """Parses a finite numeric float, rejecting bool/None/NaN/Inf."""
    if isinstance(raw, bool) or raw is None or not isinstance(raw, (int, float, str)):
        return fallback
    try:
        val = float(raw)
    except ValueError:
        return fallback
    return val if math.isfinite(val) else fallback


def _parse_int_version(raw: object, fallback: int = 2) -> int:
    """Parses a finite integer preset schema version, rejecting bool/None/NaN/Inf."""
    if isinstance(raw, bool) or raw is None:
        return fallback
    if isinstance(raw, (int, float)):
        return int(raw) if math.isfinite(float(raw)) else fallback
    if isinstance(raw, str) and raw.strip().lstrip("+-").isdigit():
        return int(raw.strip())
    return fallback


class BasePresetManager:
    """Abstract base class for thread-safe JSON preset management."""

    CATEGORY: ClassVar[str] = "importer"
    SCHEMA_TYPE: ClassVar[str] = "omnimesh_pbr_import"
    DEFAULT_PRESET_ID: ClassVar[str] = "unreal_engine_5"

    DOS_DEVICE_NAMES: ClassVar[set[str]] = {
        "CON", "PRN", "AUX", "NUL",
        "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
        "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
    }

    @classmethod
    def _get_category_cache(cls) -> dict[str, dict[str, Any]]:
        return _PRESET_CACHE.setdefault(cls.CATEGORY, {})

    @classmethod
    def _get_category_lock(cls) -> threading.RLock:
        return _PRESET_LOCK

    @classmethod
    def _is_category_initialized(cls) -> bool:
        return cls.CATEGORY in _INITIALIZED_CATEGORIES

    @classmethod
    def _mark_category_initialized(cls) -> None:
        _INITIALIZED_CATEGORIES.add(cls.CATEGORY)

    @classmethod
    def get_state_file(cls) -> Path:
        """Returns path to the user state JSON file tracking cross-session preferences."""
        custom_root = os.environ.get("OMNIMESH_PRESETS_DIR")
        if custom_root:
            return Path(custom_root) / "user_state.json"
        if bpy:
            try:
                scripts_root = bpy.utils.user_resource("SCRIPTS")
                if scripts_root:
                    return Path(scripts_root) / "omnimesh_presets" / "user_state.json"
            except (RuntimeError, ValueError, AttributeError, TypeError) as exc:
                logger.debug("Using fallback presets directory after user_resource lookup failed: %s", exc)
                return Path.home() / ".omnimesh" / "presets" / "user_state.json"
        return Path.home() / ".omnimesh" / "presets" / "user_state.json"

    @classmethod
    def get_pipeline_state(cls) -> dict[str, Any]:
        """Retrieves entire persistent pipeline state dictionary."""
        sf = cls.get_state_file()
        if sf.is_file():
            try:
                with open(sf, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
            except (json.JSONDecodeError, OSError, UnicodeDecodeError) as exc:
                logger.warning("Failed reading pipeline state from '%s': %s", sf, exc)
                return {}
            if isinstance(loaded, dict):
                return loaded
            logger.warning("Ignoring non-dictionary pipeline state in '%s'", sf)
        return {}

    @classmethod
    def set_pipeline_setting(cls, key: str, value: object) -> None:
        """Persists a single pipeline setting to user_state.json with atomic replacement."""
        with cls._get_category_lock():
            sf = cls.get_state_file()
            data = cls.get_pipeline_state()
            if data.get(key) == value:
                return

            data[key] = value
            try:
                atomic_write_text(
                    sf, json.dumps(data, indent=2), prefix="om_state_", create_parents=True
                )
            except (OSError, TypeError, ValueError) as exc:
                raise OmniMeshError(f"Failed saving pipeline setting '{key}' to '{sf}': {exc}") from exc

    @classmethod
    def get_builtin_dir(cls) -> Path:
        """Returns path to shipped factory presets for this category."""
        sub = f"pbr_{cls.CATEGORY}"
        return Path(__file__).resolve().parent.parent / "presets" / sub

    @classmethod
    def get_user_dir(cls) -> Path:
        """Returns path to user custom presets directory for this category."""
        return resolve_user_presets_dir(cls.CATEGORY, bpy_mod=bpy)

    @classmethod
    def sanitize_id(cls, name: str) -> str:
        """Sanitizes user input into a filesystem-safe identifier with DOS device name protection."""
        clean = re.sub(r"[^a-z0-9\-]", "_", name.strip().lower())
        clean = re.sub(r"_+", "_", clean).strip("_-") or "custom_preset"
        if clean.upper() in cls.DOS_DEVICE_NAMES:
            clean = f"{clean}_preset"
        return clean

    @classmethod
    def _validate_preset_map(cls, raw_map: object) -> dict[str, Any] | None:
        """Validates a single PBR map definition block inside a preset."""
        if not isinstance(raw_map, dict):
            return None
        raw_id = raw_map.get("id")
        map_id = raw_id.strip() if isinstance(raw_id, str) else ""
        channels = raw_map.get("channels", {})
        if not map_id or not isinstance(channels, dict) or not channels:
            return None

        clean_suffixes: list[str] | None = None
        if "suffixes" in raw_map:
            suffixes = raw_map.get("suffixes")
            if not isinstance(suffixes, list):
                return None
            clean_suffixes = [s.strip() for s in suffixes if isinstance(s, str) and s.strip()]
            if not clean_suffixes:
                return None

        valid_channels: dict[str, Any] = {}
        for ch_key, ch_def in channels.items():
            if not isinstance(ch_def, dict):
                continue
            raw_target = ch_def.get("target")
            target = raw_target.strip() if isinstance(raw_target, str) else ""
            if not target:
                continue
            default_fb = 1.0 if "occlusion" in target.lower() else 0.0
            valid_channels[str(ch_key).lower()] = {
                "target": target,
                "invert": bool(ch_def.get("invert", False)),
                "default": _parse_finite_float(ch_def.get("default"), default_fb),
            }

        if not valid_channels:
            return None

        clean_map = dict(raw_map)
        clean_map["id"] = map_id
        clean_map["channels"] = valid_channels
        if clean_suffixes is not None:
            clean_map["suffixes"] = clean_suffixes
        if "export" in raw_map:
            clean_map["export"] = bool(raw_map.get("export", True))
        if "export_suffix" in raw_map:
            raw_exp = raw_map.get("export_suffix")
            clean_map["export_suffix"] = raw_exp if isinstance(raw_exp, str) and raw_exp else f"_{map_id}"
        return clean_map

    @classmethod
    def validate_preset_schema(cls, data: object) -> dict[str, Any] | None:
        """Validates preset dictionary structure against schema rules."""
        if not isinstance(data, dict):
            return None

        raw_name = data.get("name")
        name = raw_name.strip() if isinstance(raw_name, str) else ""
        if not name:
            return None

        raw_maps = data.get("maps", [])
        if not isinstance(raw_maps, list) or len(raw_maps) == 0:
            return None

        valid_maps = [m for raw_m in raw_maps if (m := cls._validate_preset_map(raw_m)) is not None]
        if not valid_maps:
            return None

        validated = {k: v for k, v in data.items() if k not in _TRANSIENT_PRESET_KEYS}
        validated["name"] = name
        validated["maps"] = valid_maps
        validated["version"] = _parse_int_version(data.get("version", 2))
        if "strategy" in data and isinstance(data["strategy"], str):
            validated["strategy"] = data["strategy"]
        return validated

    @classmethod
    def _ensure_confined_path(cls, filepath: Path, allowed_dir: Path) -> Path:
        """Ensures target preset path stays strictly inside its intended directory."""
        resolved_dir = allowed_dir.resolve()
        resolved_target = filepath.resolve()
        if filepath.is_symlink() or not resolved_target.is_relative_to(resolved_dir):
            raise OmniMeshError(f"Preset path '{filepath}' escapes directory '{allowed_dir}'.")
        return resolved_target

    @classmethod
    def _remove_preset_file_with_retry(cls, filepath: Path, allowed_dir: Path) -> bool:
        """Safely deletes a preset JSON file inside allowed_dir with Windows retry resilience."""
        resolved_dir = allowed_dir.resolve()
        resolved_target: Path | None = None
        try:
            resolved_target = filepath.resolve()
        except OSError as exc:
            logger.warning("Could not resolve %s preset path '%s': %s", cls.CATEGORY, filepath, exc)
            resolved_target = None
        if resolved_target is None or filepath.is_symlink() or not resolved_target.is_relative_to(resolved_dir):
            logger.warning("Refusing to delete out-of-bounds %s preset '%s'", cls.CATEGORY, filepath)
            return False
        if not filepath.exists():
            return False

        last_err: OSError | None = None
        for attempt in range(3):
            try:
                os.remove(filepath)
                return True
            except OSError as exc:
                last_err = exc
                if attempt < 2:
                    time.sleep(0.05)
        logger.error("Failed deleting %s preset '%s': %s", cls.CATEGORY, filepath, last_err)
        return False

    @classmethod
    def _load_preset_entry(cls, filepath: Path, *, is_builtin: bool) -> dict[str, Any] | None:
        """Reads and validates a single JSON preset file, logging and returning None on failure."""
        validated: dict[str, Any] | None = None
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                raw = json.load(f)
            validated = cls.validate_preset_schema(raw)
        except (json.JSONDecodeError, OSError, UnicodeDecodeError, ValueError, TypeError) as exc:
            kind = "built-in" if is_builtin else "user"
            logger.warning("Failed loading %s %s preset '%s': %s", kind, cls.CATEGORY, filepath, exc)
            validated = None
        if validated is not None:
            validated["_is_builtin"] = is_builtin
            validated["_filepath"] = str(filepath)
        return validated

    @classmethod
    def _load_builtin_presets(cls) -> tuple[dict[str, dict[str, Any]], set[str]]:
        """Loads and validates shipped factory presets from disk."""
        loaded: dict[str, dict[str, Any]] = {}
        builtin_ids: set[str] = set()
        b_dir = cls.get_builtin_dir()
        if not b_dir.is_dir():
            return loaded, builtin_ids
        for p in sorted(b_dir.glob("*.json")):
            if p.is_symlink():
                continue
            val = cls._load_preset_entry(p, is_builtin=True)
            if val is None:
                continue
            pid = p.stem.lower()
            builtin_ids.add(pid)
            loaded[pid] = val
        return loaded, builtin_ids

    @classmethod
    def _load_user_entry(
        cls, filepath: Path, builtin_ids: set[str], allowed_dir: Path
    ) -> tuple[str, dict[str, Any]] | None:
        """Single-pass read and confinement check for a user preset or built-in override JSON."""
        if filepath.is_symlink() or not filepath.resolve().is_relative_to(allowed_dir.resolve()):
            logger.warning("Skipping symlink or escaped %s preset '%s'", cls.CATEGORY, filepath)
            return None
        raw_data: object = None
        try:
            with open(filepath, "r", encoding="utf-8") as fh:
                raw_data = json.load(fh)
        except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            logger.warning("Failed loading user %s preset '%s': %s", cls.CATEGORY, filepath, exc)
            raw_data = None
        if not isinstance(raw_data, dict):
            return None

        pid = filepath.stem.lower()
        is_override = False
        if pid in builtin_ids:
            is_override = bool(raw_data.get("_is_builtin_override"))
            if not is_override:
                pid = f"user_{pid}"

        validated = cls.validate_preset_schema(raw_data)
        if validated is None:
            return None
        validated["_is_builtin"] = is_override
        validated["_filepath"] = str(filepath)
        if is_override:
            validated["_has_user_override"] = True
        return pid, validated

    @classmethod
    def load_presets(cls, force_reload: bool = False) -> dict[str, dict[str, Any]]:
        """Loads built-in and user presets with thread-safe caching."""
        with cls._get_category_lock():
            cache = cls._get_category_cache()
            if cache and cls._is_category_initialized() and not force_reload:
                return cache

            loaded, builtin_ids = cls._load_builtin_presets()
            u_dir = cls.get_user_dir()
            user_files = sorted(u_dir.glob("*.json")) if u_dir.is_dir() else ()
            for p in user_files:
                entry = cls._load_user_entry(p, builtin_ids, u_dir)
                if entry is not None:
                    loaded[entry[0]] = entry[1]

            cache.clear()
            cache.update(loaded)
            cls._mark_category_initialized()
            return cache

    @classmethod
    def get_preset(cls, preset_id: str) -> dict[str, Any]:
        """Retrieves preset by ID with safe fallback to DEFAULT_PRESET_ID."""
        presets = cls.load_presets()
        if preset_id in presets:
            return presets[preset_id]
        if cls.DEFAULT_PRESET_ID in presets:
            return presets[cls.DEFAULT_PRESET_ID]
        if presets:
            return next(iter(presets.values()))
        return {"name": "Fallback Preset", "maps": []}

    @classmethod
    def is_builtin(cls, preset_id: str) -> bool:
        """Returns True if preset_id is a built-in factory preset, False otherwise."""
        if not preset_id:
            preset_id = cls.DEFAULT_PRESET_ID
        presets = cls.load_presets()
        preset = presets.get(preset_id)
        if preset is None:
            preset = presets.get(cls.DEFAULT_PRESET_ID, {})
        return bool(preset.get("_is_builtin", False))

    @classmethod
    def get_builtin_preset_ids(cls) -> set[str]:
        """Returns identifiers of shipped factory presets."""
        presets = cls.load_presets()
        return {pid for pid, data in presets.items() if data.get("_is_builtin", False)}

    @classmethod
    def get_enum_items(cls) -> list[tuple[str, str, str]]:
        """Returns items for Blender EnumProperty: [(id, name, description), ...] with clean names."""
        presets = cls.load_presets()
        items: list[tuple[str, str, str]] = []
        for pid, pdata in presets.items():
            name = str(pdata.get("name", pid))
            desc = str(pdata.get("description", "")).strip() or name
            items.append((pid, name, desc))
        return items or [(cls.DEFAULT_PRESET_ID, "Default Profile", "Default template")]

    @classmethod
    def get_last_active_preset(cls, preset_type: str = "") -> str:
        """Retrieves last selected preset ID from persistent state."""
        state = cls.get_pipeline_state()
        category = preset_type.strip().lower() if preset_type else cls.CATEGORY
        if category in {"export", "exporter"}:
            cat_key = "exporter"
            presets = PBRExportPresetManager.load_presets()
        elif category in {"import", "importer"}:
            cat_key = "importer"
            presets = PBRImportPresetManager.load_presets()
        else:
            cat_key = cls.CATEGORY
            presets = cls.load_presets()
        key = f"last_{cat_key}_preset"
        saved = str(state.get(key, "")).strip()
        if saved and saved in presets:
            return saved
        return cls.DEFAULT_PRESET_ID

    @classmethod
    def set_last_active_preset(cls, target_or_id: str, preset_id: str | None = None) -> None:
        """Persists active preset selection across sessions."""
        if preset_id is not None:
            category = target_or_id.strip().lower()
            pid = preset_id.strip()
        else:
            category = cls.CATEGORY
            pid = target_or_id.strip()
        if not pid:
            return
        if category in {"export", "exporter"}:
            cat_key = "exporter"
        elif category in {"import", "importer"}:
            cat_key = "importer"
        else:
            cat_key = cls.CATEGORY
        cls.set_pipeline_setting(f"last_{cat_key}_preset", pid)

    @classmethod
    def save_custom_preset(cls, preset_data: dict[str, Any], custom_id: str | None = None) -> str:
        """Atomically saves a custom preset to disk with Windows retry loop."""
        validated = cls.validate_preset_schema(preset_data)
        if not validated:
            raise ValueError("Invalid preset schema. Ensure non-empty name, maps, and channels.")

        validated.pop("description", None)

        pid = cls.sanitize_id(custom_id or validated["name"])
        builtin_ids = cls.get_builtin_preset_ids()
        if pid in builtin_ids:
            raise PermissionError(f"Cannot overwrite built-in factory preset '{pid}'. Duplicate it instead.")

        target_dir = cls.get_user_dir()
        target_path = cls._ensure_confined_path(target_dir / f"{pid}.json", target_dir)
        atomic_write_text(target_path, json.dumps(validated, indent=2), prefix="om_pre_")
        cls.load_presets(force_reload=True)
        return pid

    @classmethod
    def has_user_override(cls, preset_id: str) -> bool:
        """Returns True if a built-in factory preset currently has a saved user override."""
        if not preset_id:
            return False
        preset = cls.load_presets().get(preset_id)
        return bool(preset and preset.get("_has_user_override", False))

    @classmethod
    def save_user_override(cls, preset_data: dict[str, Any], preset_id: str) -> str:
        """Atomically saves a user override for a built-in preset without modifying factory files."""
        validated = cls.validate_preset_schema(preset_data)
        if not validated:
            raise ValueError("Invalid preset schema. Ensure valid preset fields before saving.")
        for transient_key in _TRANSIENT_PRESET_KEYS:
            validated.pop(transient_key, None)

        raw_pid = preset_id.strip() if isinstance(preset_id, str) else ""
        if not raw_pid:
            raise ValueError("Preset ID cannot be empty.")
        pid = cls.sanitize_id(raw_pid)
        if pid not in cls.get_builtin_preset_ids():
            raise ValueError(f"Preset '{preset_id}' is not a built-in factory preset.")

        validated["_is_builtin_override"] = True
        target_dir = cls.get_user_dir()
        target_path = cls._ensure_confined_path(target_dir / f"{pid}.json", target_dir)
        atomic_write_text(target_path, json.dumps(validated, indent=2), prefix="om_pre_")
        cls.load_presets(force_reload=True)
        return pid

    @classmethod
    def reset_builtin_preset(cls, preset_id: str) -> bool:
        """Removes any user override for a built-in preset and restores factory defaults."""
        raw_pid = preset_id.strip() if isinstance(preset_id, str) else ""
        if not raw_pid:
            return False
        pid = cls.sanitize_id(raw_pid)
        if pid not in cls.get_builtin_preset_ids():
            return False
        user_dir = cls.get_user_dir()
        override_path = user_dir / f"{pid}.json"
        if not override_path.is_file():
            return False
        if not cls._remove_preset_file_with_retry(override_path, user_dir):
            raise OmniMeshError(f"Failed resetting built-in override '{override_path}'.")
        cls.load_presets(force_reload=True)
        return True

    @classmethod
    def is_user_preset(cls, preset_id: str) -> bool:
        """Returns True if preset_id is an editable custom user preset on disk."""
        if not preset_id:
            return False
        presets = cls.load_presets()
        preset = presets.get(preset_id)
        return bool(preset and not preset.get("_is_builtin", False))

    @classmethod
    def _get_minimal_starter(cls, clean_name: str) -> dict[str, Any]:
        """Returns a schema-valid minimal starter preset dictionary for this category."""
        return {
            "name": clean_name,
            "version": 2,
            "maps": [{
                "id": "base_color", "name": "Base Color", "priority": 10,
                "suffixes": ["_BaseColor", "_BC", "_Albedo", "_Diff", "_Color"],
                "export_suffix": "_BaseColor", "export": True, "color_space": "sRGB",
                "channels": {"rgb": {"target": "Base Color", "invert": False}, "a": {"target": "Alpha", "invert": False}},
            }],
        }

    @classmethod
    def _make_unique_preset_id(cls, base_name: str) -> tuple[str, dict[str, dict[str, Any]]]:
        """Generates a unique sanitized preset ID avoiding existing and built-in collisions."""
        base_id = cls.sanitize_id(base_name)
        existing = cls.load_presets()
        builtin_ids = cls.get_builtin_preset_ids()
        candidate_id = base_id
        counter = 2
        while candidate_id in existing or candidate_id in builtin_ids:
            candidate_id = f"{base_id}_{counter}"
            counter += 1
        return candidate_id, existing

    @classmethod
    def create_new_preset(
        cls, name: str, description: str = "", template_id: str | None = None
    ) -> str:
        """Creates a new unique custom preset from a template or minimal starter definition."""
        del description  # Ignored by schema; retained for UI caller signature compatibility
        clean_name = name.strip() if name else ""
        if not clean_name:
            raise ValueError("Preset name cannot be empty.")
        candidate_id, existing = cls._make_unique_preset_id(clean_name)

        effective_tpl = template_id
        if not effective_tpl and cls.DEFAULT_PRESET_ID in existing and cls.CATEGORY not in {"importer", "exporter"}:
            effective_tpl = cls.DEFAULT_PRESET_ID

        if effective_tpl and effective_tpl in existing:
            source = copy.deepcopy(existing[effective_tpl])
            source["name"] = clean_name
            for transient_key in _TRANSIENT_PRESET_KEYS:
                source.pop(transient_key, None)
            return cls.save_custom_preset(source, custom_id=candidate_id)

        return cls.save_custom_preset(cls._get_minimal_starter(clean_name), custom_id=candidate_id)

    @classmethod
    def rename_custom_preset(cls, old_id: str, new_name: str) -> str:
        """Renames an existing user custom preset, updating its JSON file and metadata."""
        clean_name = new_name.strip()
        if not clean_name:
            raise ValueError("Preset name cannot be empty.")

        presets = cls.load_presets()
        if old_id not in presets:
            raise FileNotFoundError(f"Preset '{old_id}' does not exist.")

        preset = presets[old_id]
        if preset.get("_is_builtin", False):
            raise PermissionError(f"Cannot rename built-in factory preset '{old_id}'. Duplicate it instead.")

        old_filepath = preset.get("_filepath")
        if not old_filepath or not os.path.exists(old_filepath):
            raise FileNotFoundError(f"Preset file for '{old_id}' not found on disk.")

        new_id = cls.sanitize_id(clean_name)
        builtin_ids = cls.get_builtin_preset_ids()
        if new_id in builtin_ids:
            raise PermissionError(f"Cannot rename to built-in factory preset ID '{new_id}'.")

        if new_id != old_id and new_id in presets:
            raise FileExistsError(f"A preset with ID '{new_id}' already exists.")

        preset_data = copy.deepcopy(preset)
        preset_data["name"] = clean_name
        for transient_key in _TRANSIENT_PRESET_KEYS:
            preset_data.pop(transient_key, None)

        saved_id = cls.save_custom_preset(preset_data, custom_id=new_id)

        if new_id != old_id:
            user_dir = cls.get_user_dir()
            old_path = cls._ensure_confined_path(Path(old_filepath), user_dir)
            try:
                if old_path.exists():
                    os.remove(old_path)
            except OSError as exc:
                raise OmniMeshError(f"Could not remove old preset file '{old_filepath}' after rename: {exc}") from exc
            cls.load_presets(force_reload=True)

        return saved_id

    @classmethod
    def duplicate_preset(cls, source_id: str, new_name: str = "", overrides: dict[str, Any] | None = None) -> str:
        """Clones an existing preset into a new unique custom preset, applying optional overrides."""
        source = cls.get_preset(source_id)
        clone = copy.deepcopy(source)
        for transient_key in _TRANSIENT_PRESET_KEYS:
            clone.pop(transient_key, None)

        base_name = new_name.strip() if new_name and new_name.strip() else f"{source.get('name', source_id)} (Copy)"
        clone["name"] = base_name
        if overrides:
            clone.update(overrides)

        candidate_id, _ = cls._make_unique_preset_id(base_name)
        return cls.save_custom_preset(clone, custom_id=candidate_id)

    @classmethod
    def delete_custom_preset(cls, preset_id: str) -> bool:
        """Deletes a custom user preset from disk with retry loop. Refuses to delete built-ins."""
        presets = cls.load_presets()
        if preset_id not in presets:
            return False

        preset = presets[preset_id]
        if preset.get("_is_builtin", False):
            logger.warning("Cannot delete built-in %s preset '%s'", cls.CATEGORY, preset_id)
            return False

        filepath = preset.get("_filepath")
        if not filepath:
            return False
        if cls._remove_preset_file_with_retry(Path(filepath), cls.get_user_dir()):
            cls.load_presets(force_reload=True)
            return True
        return False


class PBRImportPresetManager(BasePresetManager):
    """Manages PBR texture importer presets (source channel definitions, suffixes, color spaces)."""

    CATEGORY = "importer"
    SCHEMA_TYPE = "omnimesh_pbr_import"
    DEFAULT_PRESET_ID = "unreal_engine_5"


class PBRExportPresetManager(BasePresetManager):
    """Manages unified engine export presets (target engine, packaging strategy, bit depth, naming)."""

    CATEGORY = "exporter"
    SCHEMA_TYPE = "omnimesh_pbr_export"
    DEFAULT_PRESET_ID = "unreal_engine_5"
