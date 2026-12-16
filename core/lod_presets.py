"""
OmniMesh LOD Presets Subsystem.
Manages decoupled JSON-based LOD tier configuration templates, schema validation,
atomic disk I/O, and cross-session pipeline state persistence.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

if TYPE_CHECKING:
    import bpy
else:
    try:
        import bpy
    except ImportError:
        bpy = None

from .exceptions import OmniMeshError
from .io_utils import atomic_write_text, resolve_user_presets_dir
from .pbr_presets import BasePresetManager

logger = logging.getLogger(__name__)

DEFAULT_LOD_PRESET_ID = "standard_4tier"

_TRANSIENT_SCHEMA_KEYS: tuple[str, ...] = (
    "description",
    "target_engine",
    "consolidate_hierarchy",
    "hierarchy_mode",
    "merge_start_tier",
    "_is_builtin",
    "_is_builtin_override",
    "_has_user_override",
    "_filepath",
)


def _coerce_clamped_float(
    raw: object,
    default: float,
    low: float,
    high: float,
    *,
    decimals: int | None = None,
) -> float:
    """Parses a finite numeric float, rejecting bool/None/NaN/Inf, and clamps to [low, high]."""
    if isinstance(raw, bool) or raw is None or not isinstance(raw, (int, float, str)):
        return default
    try:
        val = float(raw)
    except ValueError:
        return default
    if not math.isfinite(val):
        return default
    clamped = max(low, min(high, val))
    return round(clamped, decimals) if decimals is not None else clamped


def _coerce_clamped_int(raw: object, default: int, low: int, high: int) -> int:
    """Parses a finite integer, rejecting bool/None/NaN/Inf, and clamps to [low, high]."""
    if isinstance(raw, bool) or raw is None or not isinstance(raw, (int, float, str)):
        return default
    try:
        val = float(raw.strip()) if isinstance(raw, str) else float(raw)
    except ValueError:
        return default
    if not math.isfinite(val):
        return default
    return max(low, min(high, int(val)))


def _parse_required_clamped_float(raw: object, low: float, high: float, decimals: int) -> float | None:
    """Parses a required finite numeric float without default fallback, returning None if malformed."""
    if isinstance(raw, bool) or raw is None or not isinstance(raw, (int, float, str)):
        return None
    try:
        val = float(raw)
    except ValueError:
        return None
    if not math.isfinite(val):
        return None
    return round(max(low, min(high, val)), decimals)


def _parse_positive_tris(raw: object) -> int | None:
    """Parses a positive integer triangle budget, returning None when invalid."""
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, (int, float)):
        return max(1, int(raw)) if math.isfinite(float(raw)) else None
    if isinstance(raw, str):
        stripped = raw.strip()
        if stripped.lstrip("+-").isdigit():
            return max(1, int(stripped))
    return None


def _validate_tier_entry(raw_tier: object, idx: int, budget_mode: str) -> dict[str, Any] | None:
    """Validates and normalizes a single LOD tier dictionary entry."""
    if not isinstance(raw_tier, dict):
        return None
    tier_name = str(raw_tier.get("name", f"LOD{idx}")).strip() or f"LOD{idx}"
    default_pct = 100.0 if idx == 0 else 50.0
    raw_screen = raw_tier["screen_size_pct"] if "screen_size_pct" in raw_tier else default_pct
    raw_tris_pct = raw_tier["target_tris_pct"] if "target_tris_pct" in raw_tier else default_pct
    screen_pct = _parse_required_clamped_float(raw_screen, 0.01, 100.0, 2)
    tris_pct = _parse_required_clamped_float(raw_tris_pct, 0.001, 100.0, 4)
    if screen_pct is None or tris_pct is None:
        return None

    tier_dict: dict[str, Any] = {
        "name": tier_name,
        "screen_size_pct": screen_pct,
        "target_tris_pct": tris_pct,
    }
    if "target_tris" in raw_tier or budget_mode == "ABSOLUTE":
        parsed_tris = _parse_positive_tris(raw_tier.get("target_tris"))
        if parsed_tris is not None:
            tier_dict["target_tris"] = parsed_tris
        else:
            raw_tris = raw_tier.get("target_tris")
            logger.warning("Ignoring invalid target_tris=%r on tier '%s'", raw_tris, tier_name)
            if budget_mode == "ABSOLUTE":
                tier_dict["target_tris"] = 1000
    return tier_dict


def _validate_chunking_block(raw_chunk: object) -> dict[str, Any]:
    """Validates optional spatial chunking configuration block."""
    cfg = raw_chunk if isinstance(raw_chunk, dict) else {}
    part_mode = cfg.get("partitioning_mode", "UNIFORM_GRID")
    valid_part = part_mode if part_mode in {"UNIFORM_GRID", "ADAPTIVE_CLUSTERING"} else "UNIFORM_GRID"
    return {
        "enabled": bool(cfg.get("enabled", False)),
        "cell_size": _coerce_clamped_float(cfg.get("cell_size"), 32.0, 1.0, 100000.0),
        "split_z": bool(cfg.get("split_z", False)),
        "cell_size_z": _coerce_clamped_float(cfg.get("cell_size_z"), 32.0, 1.0, 100000.0),
        "partitioning_mode": valid_part,
        "adaptive_target_polys": _coerce_clamped_int(cfg.get("adaptive_target_polys"), 50000, 1000, 50000000),
        "enable_hlod": bool(cfg.get("enable_hlod", True)),
        "hlod_start_tier": _coerce_clamped_int(cfg.get("hlod_start_tier"), 2, 1, 6),
    }


def _validate_impostor_block(raw_imp: object) -> dict[str, Any]:
    """Validates optional billboard/octahedral impostor configuration block."""
    cfg = raw_imp if isinstance(raw_imp, dict) else {}
    raw_mode = str(cfg.get("mode", "ORTHO_3_AXES"))
    valid_mode = raw_mode if raw_mode in {"ORTHO_3_AXES", "OCTAHEDRAL_HEMI", "OCTAHEDRAL_SPHERE"} else "ORTHO_3_AXES"
    raw_under = cfg.get("render_underside")
    render_underside = bool(raw_under) if raw_under is not None else (valid_mode == "OCTAHEDRAL_SPHERE")
    raw_res = str(cfg.get("resolution", "2048"))
    return {
        "enabled": bool(cfg.get("enabled", False)),
        "mode": valid_mode,
        "render_underside": render_underside,
        "grid_size": _coerce_clamped_int(cfg.get("grid_size"), 8, 4, 32),
        "resolution": raw_res if raw_res in {"512", "1024", "2048", "4096"} else "2048",
        "replace_last_lod": bool(cfg.get("replace_last_lod", True)),
        "screen_size_pct": _coerce_clamped_float(cfg.get("screen_size_pct"), 1.5, 0.01, 50.0),
    }


def _validate_culling_block(raw_cull: object) -> dict[str, Any]:
    """Validates optional interior occlusion and slender feature culling settings."""
    cfg = raw_cull if isinstance(raw_cull, dict) else {}
    return {
        "occlusion_enabled": bool(cfg.get("occlusion_enabled", True)),
        "occlusion_lod_start": _coerce_clamped_int(cfg.get("occlusion_lod_start"), 1, 1, 6),
        "occlusion_ray_density": _coerce_clamped_int(cfg.get("occlusion_ray_density"), 16, 4, 64),
        "occlusion_evaluate_alpha": bool(cfg.get("occlusion_evaluate_alpha", True)),
        "slender_enabled": bool(cfg.get("slender_enabled", True)),
    }


def _validate_pinning_block(raw_pin: object) -> dict[str, Any]:
    """Validates UV seam and material border pinning options."""
    cfg = raw_pin if isinstance(raw_pin, dict) else {}
    return {
        "pin_uv_seams": bool(cfg.get("pin_uv_seams", True)),
        "pin_material_borders": bool(cfg.get("pin_material_borders", True)),
    }


def _validate_rigging_block(raw_rig: object) -> dict[str, Any]:
    """Validates bone influence clamping, pruning, and shape-key purge settings."""
    cfg = raw_rig if isinstance(raw_rig, dict) else {}
    raw_max_bones = str(cfg.get("max_bone_influences", "4")).strip()
    return {
        "max_bone_influences": raw_max_bones if raw_max_bones in {"4", "8"} else "4",
        "enable_bone_pruning": bool(cfg.get("enable_bone_pruning", True)),
        "purge_shape_keys": bool(cfg.get("purge_shape_keys", True)),
    }


class LODPresetManager(BasePresetManager):
    """Manages LOD tier configuration presets (screen coverage %, target tri budgets, engine conventions)."""

    CATEGORY: ClassVar[str] = "lods"
    SCHEMA_TYPE: ClassVar[str] = "omnimesh_lod_preset"
    DEFAULT_PRESET_ID: ClassVar[str] = DEFAULT_LOD_PRESET_ID

    @classmethod
    def get_builtin_dir(cls) -> Path:
        """Returns path to shipped factory presets for LOD tier configurations."""
        return Path(__file__).resolve().parent.parent / "presets" / "lod_presets"

    @classmethod
    def get_user_dir(cls) -> Path:
        """Returns path to user custom presets directory for LOD tier configurations."""
        return resolve_user_presets_dir("lod_presets", bpy_mod=bpy)

    @classmethod
    def validate_preset_schema(cls, data: object) -> dict[str, Any] | None:
        """Validates LOD preset dictionary structure against schema rules."""
        if not isinstance(data, dict):
            return None

        name = str(data.get("name", "")).strip()
        raw_tiers = data.get("tiers", [])
        if not name or not isinstance(raw_tiers, list) or len(raw_tiers) == 0:
            return None

        raw_mode = str(data.get("budget_mode", "PERCENTAGE")).strip().upper()
        budget_mode = raw_mode if raw_mode in {"PERCENTAGE", "ABSOLUTE"} else "PERCENTAGE"

        valid_tiers = [
            entry
            for idx, raw_tier in enumerate(raw_tiers)
            if (entry := _validate_tier_entry(raw_tier, idx, budget_mode)) is not None
        ]
        if not valid_tiers:
            return None
        valid_tiers.sort(key=lambda item: float(item["screen_size_pct"]), reverse=True)

        raw_ui_mode = str(data.get("ui_mode", "SIMPLE")).strip().upper()
        tau_raw = data["tau_sse_pct"] if "tau_sse_pct" in data else data.get("tau_sse")
        validated_tau = _coerce_clamped_float(tau_raw, 0.08, 0.01, 5.0)

        validated = dict(data)
        for key in _TRANSIENT_SCHEMA_KEYS:
            validated.pop(key, None)

        validated["schema_type"] = cls.SCHEMA_TYPE
        validated["name"] = name
        validated["version"] = max(3, _coerce_clamped_int(data.get("version"), 2, 1, 999))
        validated["budget_mode"] = budget_mode
        validated["tiers"] = valid_tiers
        validated["chunking"] = _validate_chunking_block(data.get("chunking"))
        validated["impostor"] = _validate_impostor_block(data.get("impostor"))
        validated["culling"] = _validate_culling_block(data.get("culling"))
        validated["pinning"] = _validate_pinning_block(data.get("pinning"))
        validated["rigging"] = _validate_rigging_block(data.get("rigging"))
        validated["tau_sse"] = validated_tau
        validated["tau_sse_pct"] = validated_tau
        validated["cull_screen_size_pct"] = _coerce_clamped_float(data.get("cull_screen_size_pct"), 0.5, 0.01, 10.0)
        validated["preserve_slot_indexing"] = bool(data.get("preserve_slot_indexing", True))
        validated["ui_mode"] = raw_ui_mode if raw_ui_mode in {"SIMPLE", "ADVANCED"} else "SIMPLE"
        validated["simple_tris_ratio"] = _coerce_clamped_float(
            data.get("simple_tris_ratio"), 0.50, 0.10, 0.95, decimals=4
        )
        validated["simple_screen_ratio"] = _coerce_clamped_float(
            data.get("simple_screen_ratio"), 0.50, 0.10, 0.95, decimals=4
        )
        return validated

    @classmethod
    def _get_minimal_starter(cls, clean_name: str) -> dict[str, Any]:
        """Returns a schema-valid starter LOD preset dictionary."""
        return {
            "schema_type": cls.SCHEMA_TYPE,
            "name": clean_name,
            "version": 3,
            "budget_mode": "PERCENTAGE",
            "tiers": [
                {"name": "LOD0", "screen_size_pct": 100.0, "target_tris_pct": 100.0},
            ],
        }

    @classmethod
    def _load_user_preset_entry(
        cls,
        filepath: Path,
        builtin_ids: set[str],
    ) -> tuple[str, dict[str, Any]] | None:
        """Loads and validates a single user JSON preset file, verifying override ownership."""
        try:
            with open(filepath, encoding="utf-8") as fh:
                raw_data = json.load(fh)
        except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            logger.warning("Skipping corrupt LOD preset '%s': %s", filepath.name, exc)
            return None
        if not isinstance(raw_data, dict):
            return None

        pid = filepath.stem.lower()
        is_override = bool(raw_data.get("_is_builtin_override")) and pid in builtin_ids
        validated = cls.validate_preset_schema(raw_data)
        if validated is None:
            logger.warning("Skipping invalid LOD preset schema in '%s'", filepath.name)
            return None

        validated["_is_builtin"] = is_override
        validated["_filepath"] = str(filepath)
        if is_override:
            validated["_has_user_override"] = True
        return pid, validated

    @classmethod
    def _load_builtin_presets(cls) -> tuple[dict[str, dict[str, Any]], set[str]]:
        """Loads and validates shipped factory LOD presets from disk."""
        loaded: dict[str, dict[str, Any]] = {}
        builtin_ids: set[str] = set()
        b_dir = cls.get_builtin_dir()
        if not b_dir.is_dir():
            return loaded, builtin_ids
        for p in sorted(b_dir.glob("*.json")):
            val = cls._load_preset_entry(p, is_builtin=True)
            if val is None:
                continue
            pid = p.stem.lower()
            builtin_ids.add(pid)
            loaded[pid] = val
        return loaded, builtin_ids

    @classmethod
    def load_presets(cls, force_reload: bool = False) -> dict[str, dict[str, Any]]:
        """Loads presets allowing user presets to override or extend shipped factory presets."""
        with cls._get_category_lock():
            cache = cls._get_category_cache()
            if cls._is_category_initialized() and not force_reload:
                return cache

            loaded, builtin_ids = cls._load_builtin_presets()
            u_dir = cls.get_user_dir()
            user_files = sorted(u_dir.glob("*.json")) if u_dir.is_dir() else ()
            for p in user_files:
                entry = cls._load_user_preset_entry(p, builtin_ids)
                if entry is not None:
                    loaded[entry[0]] = entry[1]

            cache.clear()
            cache.update(loaded)
            cls._mark_category_initialized()
            return cache

    @classmethod
    def save_custom_preset(cls, preset_data: dict[str, Any], custom_id: str | None = None) -> str:
        """Atomically saves a preset to user directory, stamping override metadata for built-in IDs."""
        validated = cls.validate_preset_schema(preset_data)
        if not validated:
            raise ValueError("Invalid preset schema.")

        pid = cls.sanitize_id(custom_id or validated["name"])
        if pid in cls.get_builtin_preset_ids():
            validated["_is_builtin_override"] = True

        target_dir = cls.get_user_dir().resolve()
        target_path = (target_dir / f"{pid}.json").resolve()
        if target_path.parent != target_dir:
            raise ValueError(f"Unsafe LOD preset ID '{pid}' escapes user directory.")

        atomic_write_text(
            target_path,
            json.dumps(validated, indent=2),
            prefix="om_lod_",
            retry_delays=(0.05, 0.1, 0.2, 0.4, 0.8),
        )

        cls.load_presets(force_reload=True)
        return pid

    @classmethod
    def delete_custom_preset(cls, preset_id: str) -> bool:
        """Deletes a custom user preset or resets an overridden built-in preset to factory default."""
        raw_id = preset_id.strip() if preset_id else ""
        if not raw_id:
            return False
        pid = cls.sanitize_id(raw_id)
        if pid != raw_id.lower():
            logger.warning("Rejected unsafe or non-canonical LOD preset ID for deletion: %r", preset_id)
            return False

        user_dir = cls.get_user_dir().resolve()
        target_path = (user_dir / f"{pid}.json").resolve()
        if target_path.parent != user_dir or not target_path.is_file():
            return False
        try:
            target_path.unlink()
            cls.load_presets(force_reload=True)
            return True
        except OSError as exc:
            raise OmniMeshError(
                f"Failed deleting LOD preset '{target_path}': {exc}. "
                "Verify file permissions and close any external tool holding the JSON file open."
            ) from exc

    @classmethod
    def get_last_active_preset(cls, preset_type: str = "") -> str:
        """Retrieves last selected LOD preset ID from persistent state."""
        state = cls.get_pipeline_state()
        presets = cls.load_presets()
        saved = str(state.get("last_lod_preset", "")).strip()
        if saved and saved in presets:
            return saved
        return cls.DEFAULT_PRESET_ID

    @classmethod
    def set_last_active_preset(cls, target_or_id: str, preset_id: str | None = None) -> None:
        """Persists active LOD preset selection across sessions."""
        raw_pid = preset_id if preset_id is not None else target_or_id
        pid = raw_pid.strip() if raw_pid else ""
        if not pid:
            return
        cls.set_pipeline_setting("last_lod_preset", pid)
