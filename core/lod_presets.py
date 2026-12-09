"""
OmniMesh LOD Presets Subsystem.
Manages decoupled JSON-based LOD tier configuration templates, schema validation,
atomic disk I/O, and cross-session pipeline state persistence.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Optional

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
    def validate_preset_schema(cls, data: object) -> Optional[dict[str, Any]]:
        """Validates LOD preset dictionary structure against schema rules."""
        if not isinstance(data, dict):
            return None

        name = str(data.get("name", "")).strip()
        if not name:
            return None

        raw_tiers = data.get("tiers", [])
        if not isinstance(raw_tiers, list) or len(raw_tiers) == 0:
            return None

        budget_mode = str(data.get("budget_mode", "PERCENTAGE")).strip().upper()
        if budget_mode not in {"PERCENTAGE", "ABSOLUTE"}:
            budget_mode = "PERCENTAGE"

        valid_tiers: list[dict[str, Any]] = []
        for idx, t in enumerate(raw_tiers):
            if not isinstance(t, dict):
                continue
            tier_name = str(t.get("name", f"LOD{idx}")).strip() or f"LOD{idx}"
            try:
                screen_pct = float(t.get("screen_size_pct", 100.0 if idx == 0 else 50.0))
                tris_pct = float(t.get("target_tris_pct", 100.0 if idx == 0 else 50.0))
            except (ValueError, TypeError):
                continue

            screen_pct = max(0.01, min(100.0, screen_pct))
            tris_pct = max(0.001, min(100.0, tris_pct))

            tier_dict: dict[str, Any] = {
                "name": tier_name,
                "screen_size_pct": round(screen_pct, 2),
                "target_tris_pct": round(tris_pct, 4),
            }

            if "target_tris" in t or budget_mode == "ABSOLUTE":
                raw_tris = t.get("target_tris", 1000)
                if isinstance(raw_tris, (int, float)) and not isinstance(raw_tris, bool):
                    tier_dict["target_tris"] = max(1, int(raw_tris))
                elif isinstance(raw_tris, str):
                    stripped_tris = raw_tris.strip()
                    if stripped_tris.lstrip("+-").isdigit():
                        tier_dict["target_tris"] = max(1, int(stripped_tris))
                    else:
                        logger.warning("Ignoring invalid target_tris=%r on tier '%s'", raw_tris, tier_name)

            valid_tiers.append(tier_dict)

        if not valid_tiers:
            return None

        # Sort tiers descending by screen_size_pct to ensure strictly monotonic curve
        valid_tiers.sort(key=lambda item: float(item["screen_size_pct"]), reverse=True)

        # Validate optional chunking dictionary
        raw_chunk = data.get("chunking")
        chunk_dict = raw_chunk if isinstance(raw_chunk, dict) else {}
        validated_chunk = {
            "enabled": bool(chunk_dict.get("enabled", False)),
            "cell_size": max(1.0, float(chunk_dict.get("cell_size", 32.0))),
            "split_z": bool(chunk_dict.get("split_z", False)),
            "cell_size_z": max(1.0, float(chunk_dict.get("cell_size_z", 32.0))),
            "partitioning_mode": (
                chunk_dict.get("partitioning_mode", "UNIFORM_GRID")
                if chunk_dict.get("partitioning_mode") in {"UNIFORM_GRID", "ADAPTIVE_CLUSTERING"}
                else "UNIFORM_GRID"
            ),
            "adaptive_target_polys": max(1000, int(chunk_dict.get("adaptive_target_polys", 50000))),
            "enable_hlod": bool(chunk_dict.get("enable_hlod", True)),
            "hlod_start_tier": max(1, min(6, int(chunk_dict.get("hlod_start_tier", 2)))),
        }

        # Validate optional impostor block
        raw_imp = data.get("impostor")
        imp_dict = raw_imp if isinstance(raw_imp, dict) else {}
        raw_mode = str(imp_dict.get("mode", "ORTHO_3_AXES"))
        valid_mode = (
            raw_mode if raw_mode in {"ORTHO_3_AXES", "OCTAHEDRAL_HEMI", "OCTAHEDRAL_SPHERE"} else "ORTHO_3_AXES"
        )
        raw_underside = imp_dict.get("render_underside")
        render_underside = bool(raw_underside) if raw_underside is not None else (valid_mode == "OCTAHEDRAL_SPHERE")
        raw_grid = imp_dict.get("grid_size", 8)
        if isinstance(raw_grid, bool):
            grid_size = 8
        else:
            try:
                grid_size = max(4, min(32, int(raw_grid)))
            except (TypeError, ValueError):
                grid_size = 8
        validated_imp = {
            "enabled": bool(imp_dict.get("enabled", False)),
            "mode": valid_mode,
            "render_underside": render_underside,
            "grid_size": grid_size,
            "resolution": str(imp_dict.get("resolution", "2048"))
            if str(imp_dict.get("resolution")) in {"512", "1024", "2048", "4096"}
            else "2048",
            "replace_last_lod": bool(imp_dict.get("replace_last_lod", True)),
            "screen_size_pct": max(0.01, min(50.0, float(imp_dict.get("screen_size_pct", 1.5)))),
        }

        # Validate optional culling block
        raw_cull = data.get("culling")
        cull_dict = raw_cull if isinstance(raw_cull, dict) else {}
        validated_cull = {
            "occlusion_enabled": bool(cull_dict.get("occlusion_enabled", True)),
            "occlusion_lod_start": max(1, min(6, int(cull_dict.get("occlusion_lod_start", 1)))),
            "occlusion_ray_density": max(4, min(64, int(cull_dict.get("occlusion_ray_density", 16)))),
            "occlusion_evaluate_alpha": bool(cull_dict.get("occlusion_evaluate_alpha", True)),
            "slender_enabled": bool(cull_dict.get("slender_enabled", True)),
        }

        # Validate optional seam pinning block
        raw_pin = data.get("pinning")
        pin_dict = raw_pin if isinstance(raw_pin, dict) else {}
        validated_pin = {
            "pin_uv_seams": bool(pin_dict.get("pin_uv_seams", True)),
            "pin_material_borders": bool(pin_dict.get("pin_material_borders", True)),
        }

        # Validate cull_screen_size_pct
        cull_pct = float(data.get("cull_screen_size_pct", 0.5))
        validated_cull_screen = max(0.01, min(10.0, cull_pct))

        # Validate hierarchy consolidation & draw-call options
        consolidate_hier = bool(
            data.get("consolidate_hierarchy", data.get("hierarchy_mode") in {"MERGE_ALL", "MERGE_AT_TIER"})
        )
        raw_hmode = str(data.get("hierarchy_mode", "MERGE_AT_TIER" if consolidate_hier else "PRESERVE")).strip().upper()
        hierarchy_mode = "MERGE_AT_TIER" if raw_hmode in {"MERGE_AT_TIER", "MERGE_ALL"} else "PRESERVE"
        try:
            merge_start_tier = max(1, min(6, int(data.get("merge_start_tier", 3))))
        except (TypeError, ValueError):
            merge_start_tier = 3
        preserve_slot_indexing = bool(data.get("preserve_slot_indexing", True))

        # Validate Simple/Advanced UI mode & geometric step ratios
        raw_ui_mode = str(data.get("ui_mode", "SIMPLE")).strip().upper()
        ui_mode = raw_ui_mode if raw_ui_mode in {"SIMPLE", "ADVANCED"} else "SIMPLE"
        try:
            simple_tris_ratio = max(0.10, min(0.95, round(float(data.get("simple_tris_ratio", 0.50)), 4)))
        except (TypeError, ValueError):
            simple_tris_ratio = 0.50
        try:
            simple_screen_ratio = max(0.10, min(0.95, round(float(data.get("simple_screen_ratio", 0.50)), 4)))
        except (TypeError, ValueError):
            simple_screen_ratio = 0.50

        # Validate rigging options
        raw_rig = data.get("rigging")
        rig_dict = raw_rig if isinstance(raw_rig, dict) else {}
        raw_max_bones = str(rig_dict.get("max_bone_influences", "4")).strip()
        max_bone_influences = raw_max_bones if raw_max_bones in {"4", "8"} else "4"
        validated_rig = {
            "max_bone_influences": max_bone_influences,
            "enable_bone_pruning": bool(rig_dict.get("enable_bone_pruning", True)),
            "purge_shape_keys": bool(rig_dict.get("purge_shape_keys", True)),
        }

        # Validate tau_sse / tau_sse_pct (screen-height percentage)
        if "tau_sse_pct" in data:
            tau_val = float(data["tau_sse_pct"])
        elif "tau_sse" in data:
            tau_val = float(data["tau_sse"])
        else:
            tau_val = 0.08

        validated_tau = max(0.01, min(5.0, tau_val))

        validated = dict(data)
        validated.pop("description", None)
        validated.pop("target_engine", None)
        validated["name"] = name
        validated["budget_mode"] = budget_mode
        validated["tiers"] = valid_tiers
        validated["chunking"] = validated_chunk
        validated["impostor"] = validated_imp
        validated["culling"] = validated_cull
        validated["pinning"] = validated_pin
        validated["rigging"] = validated_rig
        validated["schema_type"] = cls.SCHEMA_TYPE
        validated["version"] = max(3, int(data.get("version", 2)))
        validated["tau_sse"] = validated_tau
        validated["tau_sse_pct"] = validated_tau
        validated["cull_screen_size_pct"] = validated_cull_screen
        validated["consolidate_hierarchy"] = consolidate_hier
        validated["hierarchy_mode"] = hierarchy_mode
        validated["merge_start_tier"] = merge_start_tier
        validated["preserve_slot_indexing"] = preserve_slot_indexing
        validated["ui_mode"] = ui_mode
        validated["simple_tris_ratio"] = simple_tris_ratio
        validated["simple_screen_ratio"] = simple_screen_ratio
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
    def load_presets(cls, force_reload: bool = False) -> dict[str, dict[str, Any]]:
        """Loads presets allowing user presets to override or extend shipped factory presets."""
        with cls._get_category_lock():
            cache = cls._get_category_cache()
            if cls._is_category_initialized() and not force_reload:
                return cache

            loaded: dict[str, dict[str, Any]] = {}

            # 1. Shipped factory presets
            b_dir = cls.get_builtin_dir()
            if b_dir.is_dir():
                for p in sorted(b_dir.glob("*.json")):
                    val = cls._load_preset_entry(p, is_builtin=True)
                    if val:
                        loaded[p.stem.lower()] = val

            # 2. User custom presets (can override built-in defaults or declare new templates)
            u_dir = cls.get_user_dir()
            if u_dir.is_dir():
                for p in sorted(u_dir.glob("*.json")):
                    raw_is_override = False
                    try:
                        with open(p, "r", encoding="utf-8") as fh:
                            raw_data = json.load(fh)
                        raw_is_override = isinstance(raw_data, dict) and bool(raw_data.get("_is_builtin_override"))
                    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
                        raw_is_override = False
                    val = cls._load_preset_entry(p, is_builtin=raw_is_override)
                    if val:
                        if raw_is_override:
                            val["_has_user_override"] = True
                        loaded[p.stem.lower()] = val

            cache.clear()
            cache.update(loaded)
            cls._mark_category_initialized()
            return cache

    @classmethod
    def save_custom_preset(cls, preset_data: dict[str, Any], custom_id: Optional[str] = None) -> str:
        """Atomically saves a preset to user directory without factory write protection."""
        validated = cls.validate_preset_schema(preset_data)
        if not validated:
            raise ValueError("Invalid preset schema.")

        pid = cls.sanitize_id(custom_id or validated["name"])
        target_dir = cls.get_user_dir()
        target_path = target_dir / f"{pid}.json"

        atomic_write_text(
            target_path,
            json.dumps(validated, indent=2),
            prefix="om_lod_",
            retry_delays=(0.05, 0.1, 0.2, 0.4, 0.8),
        )

        cls.load_presets(force_reload=True)
        return pid

    @classmethod
    def is_user_preset(cls, preset_id: str) -> bool:
        """Returns True if a preset file exists in the user directory (custom or user override)."""
        target_path = cls.get_user_dir() / f"{preset_id}.json"
        return target_path.is_file()

    @classmethod
    def delete_custom_preset(cls, preset_id: str) -> bool:
        """Deletes a custom user preset or resets an overridden built-in preset to factory default."""
        target_path = cls.get_user_dir() / f"{preset_id}.json"
        if not target_path.is_file():
            return False
        try:
            target_path.unlink()
            cls.load_presets(force_reload=True)
            return True
        except OSError as exc:
            raise OmniMeshError(f"Failed deleting LOD preset '{target_path}': {exc}") from exc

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
    def set_last_active_preset(cls, target_or_id: str, preset_id: Optional[str] = None) -> None:
        """Persists active LOD preset selection across sessions."""
        pid = preset_id if preset_id is not None else target_or_id
        if not pid:
            return
        cls.set_pipeline_setting("last_lod_preset", pid)
