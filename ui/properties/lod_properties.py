# pyright: reportInvalidTypeForm=none
"""
OmniMesh LOD Tier and Preset RNA Data Models.
Maintains data structures for LOD level items and template preset tier definitions.
"""

import copy
import logging
import time
from typing import TYPE_CHECKING, Any

from .guards import PresetSyncGuard, StateRestorationGuard

try:
    from ...core.impostor_math import normalize_impostor_grid_size, resolve_effective_impostor_mode
    from ...core.lod_presets import (
        DEFAULT_LOD_PRESET_ID,
        LODPresetManager,
    )
except (ImportError, ValueError):
    from core.impostor_math import normalize_impostor_grid_size, resolve_effective_impostor_mode
    from core.lod_presets import (
        DEFAULT_LOD_PRESET_ID,
        LODPresetManager,
    )

if TYPE_CHECKING:
    import bpy
    from bpy.props import (
        BoolProperty,
        EnumProperty,
        FloatProperty,
        IntProperty,
        PointerProperty,
        StringProperty,
    )
    from bpy.types import PropertyGroup
else:
    try:
        import bpy
        from bpy.props import (
            BoolProperty,
            EnumProperty,
            FloatProperty,
            IntProperty,
            PointerProperty,
            StringProperty,
        )
        from bpy.types import PropertyGroup
    except ImportError:
        bpy = None
        PropertyGroup = object

        def BoolProperty(**kwargs: Any) -> Any:
            return None

        def EnumProperty(**kwargs: Any) -> Any:
            return None

        def FloatProperty(**kwargs: Any) -> Any:
            return None

        def IntProperty(**kwargs: Any) -> Any:
            return None

        def PointerProperty(**kwargs: Any) -> Any:
            return None

        def StringProperty(**kwargs: Any) -> Any:
            return None


logger = logging.getLogger(__name__)

_AUTO_REGEN_DELAY_S = 0.4
_auto_regen_deadline: float = 0.0


def _auto_regen_timer_callback() -> float | None:
    """Debounced timer callback that regenerates out-of-sync LOD tiers."""
    remaining = _auto_regen_deadline - time.monotonic()
    if remaining > 0.01:
        return remaining
    if not bpy or PresetSyncGuard.is_locked() or StateRestorationGuard.is_locked():
        return None
    om_ops = getattr(getattr(bpy, "ops", None), "omnimesh", None)
    if om_ops and hasattr(om_ops, "generate_all"):
        try:
            if om_ops.generate_all.poll():
                om_ops.generate_all("EXEC_DEFAULT", only_out_of_sync=True)
        except (RuntimeError, AttributeError) as exc:
            logger.debug("Debounced auto-regeneration skipped: %s", exc)
    return None


def _schedule_auto_regen_out_of_sync(delay: float = _AUTO_REGEN_DELAY_S) -> None:
    """Schedule or reset the debounce timer for out-of-sync LOD regeneration."""
    global _auto_regen_deadline
    _auto_regen_deadline = time.monotonic() + delay
    timers = getattr(getattr(bpy, "app", None), "timers", None) if bpy else None
    if timers and not timers.is_registered(_auto_regen_timer_callback):
        timers.register(_auto_regen_timer_callback, first_interval=delay)


def _maybe_schedule_tier_auto_regen(tier: Any) -> None:
    """Trigger debounced auto-regeneration when a previously baked tier goes out of sync."""
    if PresetSyncGuard.is_locked() or StateRestorationGuard.is_locked():
        return
    last_target = getattr(tier, "last_baked_target_pct", -1.0)
    cur_target = getattr(tier, "target_tris_pct", -1.0)
    if (
        isinstance(last_target, (int, float))
        and isinstance(cur_target, (int, float))
        and last_target > 0.0
        and abs(cur_target - last_target) > 0.01
    ):
        _schedule_auto_regen_out_of_sync()


def on_tier_target_pct_updated(self: Any, context: Any) -> None:
    """Synchronizes target_tris when target_tris_pct is modified."""
    if not context or not hasattr(context, "scene"):
        return
    props = getattr(context.scene, "lod_tool", None)
    if props and props.base_triangles > 0:
        val = max(12, int(props.base_triangles * (self.target_tris_pct / 100.0)))
        if self.target_tris != val:
            self["target_tris"] = val
            self["triangle_target"] = val
    _maybe_schedule_tier_auto_regen(self)


def on_tier_target_tris_updated(self: Any, context: Any) -> None:
    """Synchronizes target_tris_pct when target_tris is modified."""
    if not context or not hasattr(context, "scene"):
        return
    props = getattr(context.scene, "lod_tool", None)
    if props and props.base_triangles > 0:
        pct = round((self.target_tris / props.base_triangles) * 100.0, 1)
        clamped = max(0.01, min(100.0, pct))
        if abs(self.target_tris_pct - clamped) > 0.05:
            self["target_tris_pct"] = clamped
    _maybe_schedule_tier_auto_regen(self)


class LODLevelItem(PropertyGroup):
    """Data model representing a single generated or configured LOD tier."""

    name: StringProperty(name="Tier Name", default="LOD0")
    level_index: IntProperty(name="Level Index", default=0, min=0, max=7)
    lod_index: IntProperty(name="LOD Index", default=0, min=0, max=7)
    screen_size_pct: FloatProperty(
        name="Screen Size %",
        default=100.0,
        min=0.01,
        max=100.0,
        subtype="PERCENTAGE",
        precision=1,
        description="On-screen coverage percentage before transitioning to the next tier",
    )
    distance_m: FloatProperty(
        name="Switch Distance (m)",
        default=0.0,
        min=0.0,
        precision=2,
        description="Calculated camera distance for this tier transition",
    )
    triangle_target: IntProperty(name="Target Tris", default=0, min=0)
    target_tris: IntProperty(name="Target Tris", default=0, min=0, update=on_tier_target_tris_updated)
    actual_triangles: IntProperty(name="Actual Tris", default=0, min=0)
    actual_tris: IntProperty(name="Actual Tris", default=0, min=0)
    reduction_pct: FloatProperty(name="Reduction %", default=0.0, precision=1)
    mat_slots_count: IntProperty(name="Material Slots", default=0, min=0)
    target_tris_pct: FloatProperty(
        name="Target Tris %",
        default=100.0,
        min=0.001,
        max=100.0,
        subtype="PERCENTAGE",
        precision=1,
        description="Target triangle budget percentage relative to LOD0",
        update=on_tier_target_pct_updated,
    )
    is_soloed: BoolProperty(
        name="Solo Viewport",
        default=False,
        description="Whether this tier is currently isolated in the 3D Viewport",
    )
    is_impostor: BoolProperty(
        name="Is Impostor",
        default=False,
        description="Whether this tier is an impostor billboard representation",
    )
    show_details: BoolProperty(
        name="Show Details",
        default=False,
        description="Show or hide tuning sliders for this LOD tier",
    )
    state: EnumProperty(
        name="State",
        items=[
            ("SOURCE", "Source", "Original base mesh source geometry"),
            ("BAKED", "Baked", "Existing in scene and synchronized with configured parameters"),
            ("PLANNED", "Planned", "Projected tier not yet generated in the scene"),
            ("OUT_OF_SYNC", "Out of Sync", "Existing tier modified since last bake"),
        ],
        default="PLANNED",
    )
    last_baked_target_pct: FloatProperty(
        name="Last Baked Target %",
        default=-1.0,
        precision=2,
    )
    last_baked_screen_pct: FloatProperty(
        name="Last Baked Screen %",
        default=-1.0,
        precision=2,
    )
    generated_obj: PointerProperty(name="Mesh Object", type=bpy.types.Object if bpy else None)


def _auto_save_custom_lod_preset(props: Any) -> None:
    """Persists LOD preset properties and tiers (custom file or built-in user override)."""
    preset_id = getattr(props, "lod_preset", "") or DEFAULT_LOD_PRESET_ID
    try:
        sync_preset_tiers_to_preset(props, preset_id=preset_id)
    except Exception as exc:
        logger.debug("Auto-save LOD preset skipped: %s", exc)


def on_preset_tier_item_updated(self: Any, context: Any) -> None:
    """Flags active preset as modified and auto-saves when a tier setting is changed on a custom preset."""
    if not context or not hasattr(context, "scene"):
        return
    if PresetSyncGuard.is_locked() or StateRestorationGuard.is_active():
        return
    props = getattr(context.scene, "lod_tool", None)
    if props:
        props.lod_preset_is_dirty = True
        _auto_save_custom_lod_preset(props)


def on_lod_preset_property_modified(self: Any, context: Any) -> None:
    """Flags active LOD preset as modified and auto-saves when any preset-backed setting changes."""
    if not context or not hasattr(context, "scene"):
        return
    if PresetSyncGuard.is_locked() or StateRestorationGuard.is_active():
        return
    props = getattr(context.scene, "lod_tool", None)
    if props:
        props.lod_preset_is_dirty = True
        _auto_save_custom_lod_preset(props)


class LODPresetTierItem(PropertyGroup):
    """Data model representing a template tier within a configurable LOD preset."""

    name: StringProperty(
        name="Tier Name",
        default="LOD0",
        description="Display label for this LOD preset tier (e.g. LOD0, LOD1)",
        update=on_preset_tier_item_updated,
    )
    screen_size_pct: FloatProperty(
        name="Screen Size %",
        default=100.0,
        min=0.01,
        max=100.0,
        subtype="PERCENTAGE",
        precision=1,
        description="Minimum screen-height coverage percentage at which this LOD tier remains active",
        update=on_preset_tier_item_updated,
    )
    target_tris_pct: FloatProperty(
        name="Target Tris %",
        default=100.0,
        min=0.001,
        max=100.0,
        subtype="PERCENTAGE",
        precision=2,
        description="Target triangle count as a percentage of LOD0 when Budget Mode is set to Percentage",
        update=on_preset_tier_item_updated,
    )
    target_tris: IntProperty(
        name="Target Tris",
        default=100000,
        min=1,
        description="Explicit maximum triangle count for this tier when Budget Mode is set to Absolute",
        update=on_preset_tier_item_updated,
    )


def _set_if_present(target: Any, attr: str, value: Any) -> None:
    """Assign ``attr`` on ``target`` only when the RNA or mock attribute exists."""
    if hasattr(target, attr):
        setattr(target, attr, value)


def _apply_cfg_table(
    target: Any,
    cfg: Any,
    specs: tuple[tuple[str, str, Any, Any], ...],
) -> None:
    """Hydrate ``target`` properties from a dict ``cfg`` using ``(attr, key, default, caster)`` tuples."""
    if not isinstance(cfg, dict):
        return
    for attr, key, default, caster in specs:
        _set_if_present(target, attr, caster(cfg.get(key, default)))


_CHUNKING_HYDRATE_SPECS: tuple[tuple[str, str, Any, Any], ...] = (
    ("enable_spatial_chunking", "enabled", False, bool),
    ("chunk_cell_size", "cell_size", 32.0, float),
    ("chunk_split_z", "split_z", False, bool),
    ("chunk_cell_size_z", "cell_size_z", 32.0, float),
    ("chunk_partitioning_mode", "partitioning_mode", "UNIFORM_GRID", str),
    ("adaptive_cluster_target_polys", "adaptive_target_polys", 50000, int),
    ("enable_hlod", "enable_hlod", True, bool),
    ("hlod_start_tier", "hlod_start_tier", 2, int),
)

_CULLING_HYDRATE_SPECS: tuple[tuple[str, str, Any, Any], ...] = (
    ("enable_occlusion_culling", "occlusion_enabled", True, bool),
    ("occlusion_lod_start", "occlusion_lod_start", 1, int),
    ("occlusion_ray_density", "occlusion_ray_density", 16, int),
    ("occlusion_evaluate_alpha", "occlusion_evaluate_alpha", True, bool),
    ("enable_slender_culling", "slender_enabled", True, bool),
)

_PINNING_HYDRATE_SPECS: tuple[tuple[str, str, Any, Any], ...] = (
    ("pin_uv_seams", "pin_uv_seams", True, bool),
    ("pin_material_borders", "pin_material_borders", True, bool),
)


def sync_preset_tiers_from_preset(props: Any, preset: dict[str, Any]) -> None:
    """Populates ephemeral LOD preset tiers, chunking, impostor, culling, and pinning from preset under sync guard."""
    if not hasattr(props, "lod_preset_active_tiers"):
        return
    preset_id = preset.get("id", "") or preset.get("_id", "") or getattr(props, "lod_preset", "")
    with PresetSyncGuard():
        props.lod_preset_active_tiers.clear()
        props.lod_preset_active_id = str(preset_id)
        props.lod_preset_budget_mode = str(preset.get("budget_mode", "PERCENTAGE"))

        for t in preset.get("tiers", []):
            item = props.lod_preset_active_tiers.add()
            item.name = str(t.get("name", "LOD"))
            item.screen_size_pct = float(t.get("screen_size_pct", 100.0))
            item.target_tris_pct = float(t.get("target_tris_pct", 100.0))
            if "target_tris" in t:
                item.target_tris = int(t.get("target_tris", 1000))
            else:
                base = getattr(props, "base_triangles", 0) or 100000
                item.target_tris = max(1, int(base * (item.target_tris_pct / 100.0)))
        props.lod_preset_active_tier_index = 0

        # Hydrate chunking settings
        _apply_cfg_table(props, preset.get("chunking", {}), _CHUNKING_HYDRATE_SPECS)

        # Hydrate impostor settings
        imp_cfg = preset.get("impostor", {})
        if isinstance(imp_cfg, dict):
            mode_val = str(imp_cfg.get("mode", "ORTHO_3_AXES"))
            _set_if_present(props, "enable_impostor_lod", bool(imp_cfg.get("enabled", False)))
            _set_if_present(props, "impostor_mode", "OCTAHEDRAL_HEMI" if "OCTA" in mode_val else "ORTHO_3_AXES")
            raw_under = imp_cfg.get("render_underside")
            _set_if_present(
                props,
                "impostor_render_underside",
                bool(raw_under) if raw_under is not None else (mode_val == "OCTAHEDRAL_SPHERE"),
            )
            raw_grid = imp_cfg.get("grid_size", 8)
            try:
                parsed_grid = 8 if isinstance(raw_grid, bool) else int(raw_grid)
            except (TypeError, ValueError):
                parsed_grid = 8
            _set_if_present(props, "impostor_grid_size", max(4, min(32, parsed_grid)))
            _set_if_present(props, "impostor_resolution", str(imp_cfg.get("resolution", "2048")))
            _set_if_present(props, "impostor_replace_last_lod", bool(imp_cfg.get("replace_last_lod", True)))

        # Hydrate culling & seam pinning settings
        _apply_cfg_table(props, preset.get("culling", {}), _CULLING_HYDRATE_SPECS)
        _apply_cfg_table(props, preset.get("pinning", {}), _PINNING_HYDRATE_SPECS)

        # Hydrate tau_sse, cull_screen_size_pct, UI mode, ratios, hierarchy, and rigging settings
        _set_if_present(props, "tau_sse", float(preset.get("tau_sse_pct", preset.get("tau_sse", 0.08))))
        if "cull_screen_size_pct" in preset:
            _set_if_present(props, "cull_screen_size_pct", float(preset["cull_screen_size_pct"]))
        _set_if_present(props, "consolidate_hierarchy", bool(preset.get("consolidate_hierarchy", False)))
        default_hmode = "MERGE_AT_TIER" if preset.get("consolidate_hierarchy", False) else "PRESERVE"
        _set_if_present(props, "hierarchy_mode", str(preset.get("hierarchy_mode", default_hmode)))
        _set_if_present(props, "merge_start_tier", int(preset.get("merge_start_tier", 3)))
        _set_if_present(props, "preserve_slot_indexing", bool(preset.get("preserve_slot_indexing", True)))
        _set_if_present(props, "lod_ui_mode", str(preset.get("ui_mode", "SIMPLE")))
        _set_if_present(props, "lod_simple_tris_ratio", float(preset.get("simple_tris_ratio", 0.50)))
        _set_if_present(props, "lod_simple_screen_ratio", float(preset.get("simple_screen_ratio", 0.50)))
        rig_cfg = preset.get("rigging", {})
        if isinstance(rig_cfg, dict):
            _set_if_present(props, "max_bone_influences", str(rig_cfg.get("max_bone_influences", "4")))
            _set_if_present(props, "enable_bone_pruning", bool(rig_cfg.get("enable_bone_pruning", True)))
            _set_if_present(props, "purge_shape_keys", bool(rig_cfg.get("purge_shape_keys", True)))

        # Guarantee pristine dirty state at end of hydration
        props.lod_preset_is_dirty = False


_PRESET_TOPLEVEL_SERIALIZE_SPECS: tuple[tuple[str, str, Any], ...] = (
    ("consolidate_hierarchy", "consolidate_hierarchy", bool),
    ("hierarchy_mode", "hierarchy_mode", str),
    ("merge_start_tier", "merge_start_tier", int),
    ("preserve_slot_indexing", "preserve_slot_indexing", bool),
    ("lod_ui_mode", "ui_mode", str),
    ("lod_simple_tris_ratio", "simple_tris_ratio", lambda v: round(float(v), 4)),
    ("lod_simple_screen_ratio", "simple_screen_ratio", lambda v: round(float(v), 4)),
)


def _serialize_opt_attrs(props: Any, target: dict[str, Any], specs: tuple[tuple[str, str, Any], ...]) -> None:
    """Copies present settings from props into target dict using (prop_attr, json_key, caster)."""
    for attr, key, caster in specs:
        val = getattr(props, attr, None)
        if val is not None:
            target[key] = caster(val)


def sync_preset_tiers_to_preset(props: Any, preset_id: str | None = None) -> str:
    """Serializes active LOD preset tiers, chunking, impostor, culling, and pinning to JSON on disk."""
    target_id: str = str(preset_id or props.lod_preset or DEFAULT_LOD_PRESET_ID)

    preset_data = copy.deepcopy(LODPresetManager.get_preset(target_id))
    preset_data["budget_mode"] = props.lod_preset_budget_mode
    preset_data["version"] = 3
    try:
        preset_data["tau_sse"] = round(float(props.tau_sse), 3)
        preset_data["tau_sse_pct"] = round(float(props.tau_sse), 3)
    except AttributeError:
        pass
    try:
        preset_data["cull_screen_size_pct"] = round(float(props.cull_screen_size_pct), 2)
    except AttributeError:
        pass
    _serialize_opt_attrs(props, preset_data, _PRESET_TOPLEVEL_SERIALIZE_SPECS)
    try:
        preset_data["rigging"] = {
            "max_bone_influences": str(props.max_bone_influences),
            "enable_bone_pruning": bool(props.enable_bone_pruning),
            "purge_shape_keys": bool(props.purge_shape_keys),
        }
    except AttributeError:
        pass

    new_tiers: list[dict[str, Any]] = []
    budget_mode = getattr(props, "lod_preset_budget_mode", "PERCENTAGE")
    for item in props.lod_preset_active_tiers:
        tier_dict: dict[str, Any] = {
            "name": item.name,
            "screen_size_pct": round(item.screen_size_pct, 2),
            "target_tris_pct": round(item.target_tris_pct, 2),
            "is_pinned": bool(getattr(item, "is_pinned", False)),
            "is_impostor": bool(getattr(item, "is_impostor", False)),
        }
        if budget_mode == "ABSOLUTE" or hasattr(item, "target_tris"):
            tier_dict["target_tris"] = max(1, int(getattr(item, "target_tris", 1000)))
        new_tiers.append(tier_dict)
    preset_data["tiers"] = new_tiers

    # Serialize chunking block matching LODPresetManager.validate_preset_schema
    preset_data["chunking"] = {
        "enabled": bool(getattr(props, "enable_spatial_chunking", False)),
        "cell_size": float(getattr(props, "chunk_cell_size", 32.0)),
        "split_z": bool(getattr(props, "chunk_split_z", False)),
        "cell_size_z": float(getattr(props, "chunk_cell_size_z", 32.0)),
        "partitioning_mode": str(getattr(props, "chunk_partitioning_mode", "UNIFORM_GRID")),
        "adaptive_target_polys": int(getattr(props, "adaptive_cluster_target_polys", 50000)),
        "enable_hlod": bool(getattr(props, "enable_hlod", True)),
        "hlod_start_tier": int(getattr(props, "hlod_start_tier", 2)),
    }

    # Serialize impostor block matching LODPresetManager.validate_preset_schema
    raw_mode = str(getattr(props, "impostor_mode", "ORTHO_3_AXES"))
    render_underside = bool(getattr(props, "impostor_render_underside", False))
    raw_grid = getattr(props, "impostor_grid_size", 8)
    grid_size = (
        normalize_impostor_grid_size(raw_grid) if isinstance(raw_grid, int) and not isinstance(raw_grid, bool) else 8
    )
    preset_data["impostor"] = {
        "enabled": bool(getattr(props, "enable_impostor_lod", False)),
        "mode": resolve_effective_impostor_mode(raw_mode, render_underside),
        "render_underside": render_underside,
        "grid_size": max(4, min(32, grid_size)),
        "resolution": str(getattr(props, "impostor_resolution", "2048")),
        "replace_last_lod": bool(getattr(props, "impostor_replace_last_lod", True)),
    }

    # Serialize culling block matching LODPresetManager.validate_preset_schema
    preset_data["culling"] = {
        "occlusion_enabled": bool(getattr(props, "enable_occlusion_culling", True)),
        "occlusion_lod_start": int(getattr(props, "occlusion_lod_start", 1)),
        "occlusion_ray_density": int(getattr(props, "occlusion_ray_density", 16)),
        "occlusion_evaluate_alpha": bool(getattr(props, "occlusion_evaluate_alpha", True)),
        "slender_enabled": bool(getattr(props, "enable_slender_culling", True)),
    }

    # Serialize seam pinning block
    preset_data["pinning"] = {
        "pin_uv_seams": bool(getattr(props, "pin_uv_seams", True)),
        "pin_material_borders": bool(getattr(props, "pin_material_borders", True)),
    }

    # Save to user override for built-in factory presets, or standard custom preset file
    if target_id in LODPresetManager.get_builtin_preset_ids():
        LODPresetManager.save_user_override(preset_data, target_id)
    else:
        LODPresetManager.save_custom_preset(preset_data, custom_id=target_id)
    props.lod_preset_active_id = target_id
    props.lod_preset_is_dirty = False
    return target_id


LODTierItem = LODLevelItem

__all__ = [
    "LODLevelItem",
    "LODTierItem",
    "LODPresetTierItem",
    "on_tier_target_pct_updated",
    "on_tier_target_tris_updated",
    "on_preset_tier_item_updated",
    "on_lod_preset_property_modified",
    "sync_preset_tiers_from_preset",
    "sync_preset_tiers_to_preset",
]
