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
    """Persists LOD preset properties and tiers to disk when active preset is a custom user preset."""
    preset_id = getattr(props, "lod_preset", "") or DEFAULT_LOD_PRESET_ID
    if not LODPresetManager.is_builtin(preset_id):
        try:
            sync_preset_tiers_to_preset(props, preset_id=preset_id)
        except Exception as exc:
            logger.debug("Auto-save custom LOD preset skipped: %s", exc)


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
        chunk_cfg = preset.get("chunking", {})
        if isinstance(chunk_cfg, dict):
            if hasattr(props, "enable_spatial_chunking"):
                props.enable_spatial_chunking = bool(chunk_cfg.get("enabled", False))
            if hasattr(props, "chunk_cell_size"):
                props.chunk_cell_size = float(chunk_cfg.get("cell_size", 32.0))
            if hasattr(props, "chunk_split_z"):
                props.chunk_split_z = bool(chunk_cfg.get("split_z", False))
            if hasattr(props, "chunk_cell_size_z"):
                props.chunk_cell_size_z = float(chunk_cfg.get("cell_size_z", 32.0))
            if hasattr(props, "chunk_partitioning_mode"):
                props.chunk_partitioning_mode = str(chunk_cfg.get("partitioning_mode", "UNIFORM_GRID"))
            if hasattr(props, "adaptive_cluster_target_polys"):
                props.adaptive_cluster_target_polys = int(chunk_cfg.get("adaptive_target_polys", 50000))
            if hasattr(props, "enable_hlod"):
                props.enable_hlod = bool(chunk_cfg.get("enable_hlod", True))
            if hasattr(props, "hlod_start_tier"):
                props.hlod_start_tier = int(chunk_cfg.get("hlod_start_tier", 2))

        # Hydrate impostor settings
        imp_cfg = preset.get("impostor", {})
        if isinstance(imp_cfg, dict):
            mode_val = str(imp_cfg.get("mode", "ORTHO_3_AXES"))
            if hasattr(props, "enable_impostor_lod"):
                props.enable_impostor_lod = bool(imp_cfg.get("enabled", False))
            if hasattr(props, "impostor_mode"):
                props.impostor_mode = "OCTAHEDRAL_HEMI" if "OCTA" in mode_val else "ORTHO_3_AXES"
            if hasattr(props, "impostor_render_underside"):
                raw_under = imp_cfg.get("render_underside")
                props.impostor_render_underside = (
                    bool(raw_under) if raw_under is not None else (mode_val == "OCTAHEDRAL_SPHERE")
                )
            if hasattr(props, "impostor_grid_size"):
                raw_grid = imp_cfg.get("grid_size", 8)
                try:
                    parsed_grid = 8 if isinstance(raw_grid, bool) else int(raw_grid)
                except (TypeError, ValueError):
                    parsed_grid = 8
                props.impostor_grid_size = max(4, min(32, parsed_grid))
            if hasattr(props, "impostor_resolution"):
                props.impostor_resolution = str(imp_cfg.get("resolution", "2048"))
            if hasattr(props, "impostor_replace_last_lod"):
                props.impostor_replace_last_lod = bool(imp_cfg.get("replace_last_lod", True))

        # Hydrate culling settings
        cull_cfg = preset.get("culling", {})
        if isinstance(cull_cfg, dict):
            if hasattr(props, "enable_occlusion_culling"):
                props.enable_occlusion_culling = bool(cull_cfg.get("occlusion_enabled", True))
            if hasattr(props, "occlusion_lod_start"):
                props.occlusion_lod_start = int(cull_cfg.get("occlusion_lod_start", 1))
            if hasattr(props, "occlusion_ray_density"):
                props.occlusion_ray_density = int(cull_cfg.get("occlusion_ray_density", 16))
            if hasattr(props, "occlusion_evaluate_alpha"):
                props.occlusion_evaluate_alpha = bool(cull_cfg.get("occlusion_evaluate_alpha", True))
            if hasattr(props, "enable_slender_culling"):
                props.enable_slender_culling = bool(cull_cfg.get("slender_enabled", True))

        # Hydrate seam pinning settings
        pin_cfg = preset.get("pinning", {})
        if isinstance(pin_cfg, dict):
            if hasattr(props, "pin_uv_seams"):
                props.pin_uv_seams = bool(pin_cfg.get("pin_uv_seams", True))
            if hasattr(props, "pin_material_borders"):
                props.pin_material_borders = bool(pin_cfg.get("pin_material_borders", True))

        # Hydrate tau_sse
        if hasattr(props, "tau_sse"):
            raw_tau = preset.get("tau_sse_pct", preset.get("tau_sse", 0.08))
            props.tau_sse = float(raw_tau)

        # Hydrate cull_screen_size_pct
        if "cull_screen_size_pct" in preset and hasattr(props, "cull_screen_size_pct"):
            props.cull_screen_size_pct = float(preset["cull_screen_size_pct"])

        # Hydrate consolidate_hierarchy
        if hasattr(props, "consolidate_hierarchy"):
            props.consolidate_hierarchy = bool(preset.get("consolidate_hierarchy", False))

        # Guarantee pristine dirty state at end of hydration
        props.lod_preset_is_dirty = False


def sync_preset_tiers_to_preset(props: Any, preset_id: str | None = None) -> str:
    """Serializes active LOD preset tiers, chunking, impostor, culling, and pinning to JSON on disk."""
    target_id: str = str(preset_id or getattr(props, "lod_preset", "") or DEFAULT_LOD_PRESET_ID)

    preset_data = copy.deepcopy(LODPresetManager.get_preset(target_id))
    preset_data["budget_mode"] = getattr(props, "lod_preset_budget_mode", "PERCENTAGE")
    preset_data["version"] = 3
    if hasattr(props, "tau_sse"):
        preset_data["tau_sse"] = round(float(props.tau_sse), 3)
        preset_data["tau_sse_pct"] = round(float(props.tau_sse), 3)
    if hasattr(props, "cull_screen_size_pct"):
        preset_data["cull_screen_size_pct"] = round(float(props.cull_screen_size_pct), 2)
    if hasattr(props, "consolidate_hierarchy"):
        preset_data["consolidate_hierarchy"] = bool(props.consolidate_hierarchy)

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

    # Direct unrestricted save to preset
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
