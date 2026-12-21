"""OmniMesh Property Callback and Synchronization Handlers.

Contains reactive update callbacks, preset hydrators, and persistent state restorers.
"""

from __future__ import annotations

import copy
import logging
from typing import TYPE_CHECKING, Any

from ..rna_helpers import assign_enum_property
from .guards import MapSyncGuard, PresetSyncGuard, StateRestorationGuard
from .lod_properties import _set_if_present, on_lod_preset_property_modified, sync_preset_tiers_from_preset
from .pbr_properties import sync_export_maps_from_preset, sync_maps_from_preset

try:
    from ...core.compat import count_mesh_triangles
    from ...core.engine_import_presets import DEFAULT_ENGINE_IMPORT_PRESET_ID, EngineImportPresetManager
    from ...core.lod_presets import DEFAULT_LOD_PRESET_ID, LODPresetManager
    from ...core.metrics import (
        compute_bounding_sphere,
        compute_distance_from_screen_size,
        compute_recommended_lod_tiers,
        compute_vertical_fov,
    )
    from ...core.pbr_presets import (
        PBRExportPresetManager,
        PBRImportPresetManager,
        get_pipeline_state,
        set_pipeline_setting,
    )
    from ...core.units import bu_to_meters, get_scene_unit_scale
    from ..utils import (
        get_asset_base_meshes,
        get_asset_existing_lods,
        resolve_blend_data,
        resolve_effective_asset_name,
        tag_view3d_redraw,
    )
except (ImportError, ValueError):
    from core.compat import count_mesh_triangles
    from core.engine_import_presets import DEFAULT_ENGINE_IMPORT_PRESET_ID, EngineImportPresetManager
    from core.lod_presets import DEFAULT_LOD_PRESET_ID, LODPresetManager
    from core.metrics import (
        compute_bounding_sphere,
        compute_distance_from_screen_size,
        compute_recommended_lod_tiers,
        compute_vertical_fov,
    )
    from core.pbr_presets import (
        PBRExportPresetManager,
        PBRImportPresetManager,
        get_pipeline_state,
        set_pipeline_setting,
    )
    from core.units import bu_to_meters, get_scene_unit_scale
    from ui.utils import (
        get_asset_base_meshes,
        get_asset_existing_lods,
        resolve_blend_data,
        resolve_effective_asset_name,
        tag_view3d_redraw,
    )

if TYPE_CHECKING:
    import bpy
else:
    try:
        import bpy
    except ImportError:
        bpy = None

logger = logging.getLogger(__name__)

ENGINE_TO_FACTORY_PRESET: dict[str, str] = {
    "UE5": "unreal_engine_5",
    "UNITY_6": "unity_urp_metallic",
    "MSFS_2024": "msfs_2024_comp",
}

_PERSISTENT_PIPELINE_KEYS: tuple[str, ...] = (
    "pbr_import_directory",
    "pbr_import_path_mode",
    "pbr_import_preserve_existing",
    "engine_import_directory",
    "export_directory",
    "pbr_import_ao_mode",
)

_ENGINE_IMPORT_SPECS: tuple[tuple[str, str, Any, Any], ...] = (
    ("engine_import_geometry", "import_geometry", True, bool),
    ("engine_import_spatial", "import_spatial", True, bool),
    ("engine_import_lights", "import_lights", True, bool),
    ("engine_import_cameras", "import_cameras", True, bool),
    ("engine_import_model_target", "model_target", "EXTERIOR_ONLY", str),
    ("engine_import_use_lod0_suffix", "use_lod0_suffix", True, bool),
    ("engine_import_auto_assign_screen_pct", "auto_assign_screen_pct", True, bool),
    ("engine_import_deduplicate_materials", "deduplicate_materials", True, bool),
    ("engine_import_reuse_master_rig", "reuse_master_rig", True, bool),
)

_SERIALIZED_TIER_DEFAULTS: tuple[tuple[str, Any], ...] = (
    ("name", "LOD"),
    ("lod_index", 0),
    ("level_index", 0),
    ("screen_size_pct", 50.0),
    ("target_tris_pct", 50.0),
    ("target_tris", 1000),
    ("triangle_target", 1000),
    ("is_impostor", False),
    ("state", "PLANNED"),
)

_ASSET_LOD_STATE_CACHE: dict[str, list[dict[str, Any]]] = {}
_LAST_ACTIVE_ASSET_NAME: str = ""


def _persist_pipeline_prop(self: Any, prop_name: str, default: Any) -> None:
    if StateRestorationGuard.is_active():
        return
    try:
        set_pipeline_setting(prop_name, getattr(self, prop_name, default))
    except Exception as exc:
        logger.debug("Persist %s: %s", prop_name, exc)


def _hydrate_export_preset_fields(props: Any, preset: dict[str, Any]) -> None:
    target_eng = preset.get("target_engine")
    if target_eng:
        _set_if_present(props, "target_engine", target_eng)
    _set_if_present(props, "pbr_export_texture_strategy", preset.get("strategy", "SMART_AUTO"))
    _set_if_present(props, "pbr_export_bit_depth", str(preset.get("bit_depth", 8)))
    _set_if_present(
        props, "pbr_export_naming_pattern", preset.get("naming_pattern", "{asset}_{material}{suffix}{udim}")
    )


def on_target_engine_updated(self: Any, context: Any) -> None:
    """Synchronizes target engine selection with export preset without mutating factory presets."""
    _ = context
    if StateRestorationGuard.is_active() or PresetSyncGuard.is_locked():
        return
    with PresetSyncGuard():
        engine = self.target_engine or "MSFS_2024"
        export_preset_id = self.pbr_export_preset or ""
        current_preset = PBRExportPresetManager.get_preset(export_preset_id) if export_preset_id else {}
        if current_preset.get("target_engine") == engine:
            return
        if export_preset_id and not PBRExportPresetManager.is_builtin(export_preset_id):
            try:
                pdata = copy.deepcopy(current_preset)
                pdata["target_engine"] = engine
                PBRExportPresetManager.save_custom_preset(pdata, custom_id=export_preset_id)
            except Exception as exc:
                logger.debug("Failed updating custom preset target_engine '%s': %s", export_preset_id, exc)
            return

        factory_id = ENGINE_TO_FACTORY_PRESET.get(engine, "unreal_engine_5")
        _set_if_present(self, "pbr_export_preset", factory_id)
        new_preset = PBRExportPresetManager.get_preset(factory_id)
        _hydrate_export_preset_fields(self, new_preset)
        sync_export_maps_from_preset(self, new_preset)


def on_export_preset_updated(self: Any, context: Any) -> None:
    """Synchronizes active export preset with engine container and texture packing parameters."""
    _ = context
    if StateRestorationGuard.is_active():
        return
    export_preset_id = self.pbr_export_preset or ""
    if not export_preset_id:
        return
    PBRExportPresetManager.set_last_active_preset(export_preset_id)
    if PresetSyncGuard.is_locked():
        return
    with PresetSyncGuard():
        preset = PBRExportPresetManager.get_preset(export_preset_id)
        _hydrate_export_preset_fields(self, preset)
        sync_export_maps_from_preset(self, preset)


def on_import_preset_updated(self: Any, _context: Any) -> None:
    """Persists active import preset selection across Blender restarts and synchronizes map editor."""
    if StateRestorationGuard.is_active() or PresetSyncGuard.is_locked() or MapSyncGuard.is_active():
        return
    import_preset_id = self.pbr_import_preset or ""
    if not import_preset_id:
        return
    PBRImportPresetManager.set_last_active_preset(import_preset_id)
    sync_maps_from_preset(self, PBRImportPresetManager.get_preset(import_preset_id))


def _handle_cow_export_setting(self: Any, context: Any, override_key: str, new_value: Any) -> None:
    if StateRestorationGuard.is_active() or PresetSyncGuard.is_locked():
        return
    if not context or not getattr(context, "window_manager", None):
        return
    preset_id = self.pbr_export_preset or ""
    if not preset_id:
        return
    if PBRExportPresetManager.is_builtin(preset_id):
        new_id = PBRExportPresetManager.duplicate_preset(preset_id, overrides={override_key: new_value})
        with PresetSyncGuard():
            assign_enum_property(bpy, self, "pbr_export_preset", new_id, logger_inst=logger)
        PBRExportPresetManager.set_last_active_preset(new_id)
        return
    try:
        pdata = copy.deepcopy(PBRExportPresetManager.get_preset(preset_id))
        pdata[override_key] = new_value
        PBRExportPresetManager.save_custom_preset(pdata, custom_id=preset_id)
    except Exception as exc:
        logger.debug("Failed auto-saving custom preset '%s': %s", preset_id, exc)


def on_export_strategy_updated(self: Any, context: Any) -> None:
    _handle_cow_export_setting(self, context, "strategy", self.pbr_export_texture_strategy or "CONVERT_PNG")


def on_export_bit_depth_updated(self: Any, context: Any) -> None:
    _handle_cow_export_setting(self, context, "bit_depth", int(self.pbr_export_bit_depth or "8"))


def on_export_naming_updated(self: Any, context: Any) -> None:
    _handle_cow_export_setting(
        self, context, "naming_pattern", self.pbr_export_naming_pattern or "{asset}_{material}{suffix}{udim}"
    )


def on_import_directory_updated(self: Any, _context: Any) -> None:
    _persist_pipeline_prop(self, "pbr_import_directory", "")


def on_import_path_mode_updated(self: Any, _context: Any) -> None:
    _persist_pipeline_prop(self, "pbr_import_path_mode", "RELATIVE")


def on_export_directory_updated(self: Any, _context: Any) -> None:
    _persist_pipeline_prop(self, "export_directory", "")


def on_import_ao_mode_updated(self: Any, _context: Any) -> None:
    _persist_pipeline_prop(self, "pbr_import_ao_mode", "MULTIPLY")


def on_import_preserve_updated(self: Any, _context: Any) -> None:
    _persist_pipeline_prop(self, "pbr_import_preserve_existing", False)


def _assign_preset_with_fallback(props: Any, attr: str, preferred_id: str, fallback_id: str) -> str:
    if not hasattr(props, attr):
        return fallback_id
    try:
        setattr(props, attr, preferred_id)
        return preferred_id
    except (TypeError, ValueError) as exc:
        logger.debug("Preset '%s' unavailable for %s, falling back to '%s': %s", preferred_id, attr, fallback_id, exc)
        try:
            setattr(props, attr, fallback_id)
        except (TypeError, ValueError):
            return preferred_id
        return fallback_id


def _restore_scene_props(props: Any, state: dict[str, Any], exp_id: str, imp_id: str, lod_id: str) -> None:
    eff_exp = _assign_preset_with_fallback(props, "pbr_export_preset", exp_id, "unreal_engine_5")
    exp_preset = PBRExportPresetManager.get_preset(eff_exp)
    _hydrate_export_preset_fields(props, exp_preset)
    sync_export_maps_from_preset(props, exp_preset)

    eff_imp = _assign_preset_with_fallback(props, "pbr_import_preset", imp_id, "unreal_engine_5")
    sync_maps_from_preset(props, PBRImportPresetManager.get_preset(eff_imp))

    eff_lod = _assign_preset_with_fallback(props, "lod_preset", lod_id, DEFAULT_LOD_PRESET_ID)
    sync_preset_tiers_from_preset(props, LODPresetManager.get_preset(eff_lod))

    for key in _PERSISTENT_PIPELINE_KEYS:
        if key in state:
            _set_if_present(props, key, state[key])
    props.is_state_restored = True


def restore_preset_state_on_load(dummy: Any = None) -> None:
    """Restores last used preset selections and pipeline settings upon startup or file load."""
    global _LAST_ACTIVE_ASSET_NAME
    if not bpy or not getattr(bpy, "data", None):
        return
    if dummy is not None:
        _ASSET_LOD_STATE_CACHE.clear()
        _LAST_ACTIVE_ASSET_NAME = ""

    state = get_pipeline_state()
    exp_id = PBRExportPresetManager.get_last_active_preset() or "unreal_engine_5"
    imp_id = PBRImportPresetManager.get_last_active_preset() or "unreal_engine_5"
    lod_id = LODPresetManager.get_last_active_preset() or DEFAULT_LOD_PRESET_ID

    with StateRestorationGuard(), PresetSyncGuard():
        for scene in getattr(bpy.data, "scenes", ()):
            props = getattr(scene, "lod_tool", None)
            if props is None:
                continue
            maps_empty = len(props.pbr_active_maps) == 0 or len(props.pbr_export_active_maps) == 0
            if props.is_state_restored and not maps_empty:
                continue
            _restore_scene_props(props, state, exp_id, imp_id, lod_id)


if bpy and getattr(bpy, "app", None) is not None and getattr(bpy.app, "handlers", None) is not None:
    restore_preset_state_on_load = bpy.app.handlers.persistent(restore_preset_state_on_load)


def get_lod_preset_items(self: Any, context: Any) -> list[tuple[str, str, str]]:
    """Dynamic enum items for LOD Tier Configuration Presets."""
    _ = (self, context)
    try:
        return LODPresetManager.get_enum_items()
    except Exception:
        return [(DEFAULT_LOD_PRESET_ID, "Standard 4-Tier", "Default template")]


def serialize_asset_lod_state(props: Any, asset_name: str) -> None:
    """Caches customized LOD tier properties for the given asset before switching away."""
    if not props or not hasattr(props, "lods") or not asset_name or asset_name in ("AUTO", "NONE"):
        return
    _ASSET_LOD_STATE_CACHE[asset_name] = [
        {key: getattr(tier, key, default) for key, default in _SERIALIZED_TIER_DEFAULTS} for tier in props.lods
    ]


def on_active_asset_updated(props: Any, context: Any) -> None:
    """Callback when user switches the active asset dropdown."""
    global _LAST_ACTIVE_ASSET_NAME
    if StateRestorationGuard.is_active() or PresetSyncGuard.is_locked():
        return
    curr = props.export_base_name or _LAST_ACTIVE_ASSET_NAME
    if curr and curr not in ("AUTO", "NONE"):
        serialize_asset_lod_state(props, curr)
    new_asset = props.active_asset or ""
    _LAST_ACTIVE_ASSET_NAME = new_asset
    project_preset_tiers(props, context, asset_name=new_asset)


def _obj_world_coords(obj: Any) -> list[Any]:
    m_w = getattr(obj, "matrix_world", None)
    if m_w is None:
        return []
    bbox = getattr(obj, "bound_box", None)
    if bbox:
        try:
            from mathutils import Vector

            return [m_w @ Vector(b) for b in bbox]
        except Exception:
            logger.debug("Falling back to vertex coordinates for bounding sphere.")
    data = getattr(obj, "data", None)
    verts = getattr(data, "vertices", ()) if data is not None else ()
    return [m_w @ v.co for v in verts]


def _measure_base_meshes(base_meshes: list[Any], ctx: Any) -> tuple[int, int, tuple[float, float, float], float]:
    all_coords: list[Any] = []
    base_tris = 0
    total_mat_slots = 0
    for obj in base_meshes:
        data = getattr(obj, "data", None)
        if data is not None:
            loops = getattr(data, "loops", None)
            if loops is not None and len(loops) > 0:
                base_tris += count_mesh_triangles(data)
            else:
                polys = getattr(data, "polygons", ())
                base_tris += sum(max(1, len(p.vertices) - 2) for p in polys if hasattr(p, "vertices"))
        total_mat_slots += len(getattr(obj, "material_slots", ()))
        all_coords.extend(_obj_world_coords(obj))

    if not all_coords:
        return base_tris, total_mat_slots, (0.0, 0.0, 0.0), 1.0
    center, radius = compute_bounding_sphere(all_coords)
    unit_scale = get_scene_unit_scale(ctx.scene if ctx else None)
    center_tuple = (float(center[0]), float(center[1]), float(center[2]))
    return base_tris, total_mat_slots, center_tuple, bu_to_meters(radius, unit_scale)


def _resolve_scene_vertical_fov(ctx: Any) -> float:
    cam_angle = 1.0471975511965976
    sensor_fit = "AUTO"
    res_x, res_y = 1920, 1080
    scene = getattr(ctx, "scene", None) if ctx else None
    if scene is not None:
        cam = getattr(scene, "camera", None)
        if cam is not None and getattr(cam, "type", "") == "CAMERA" and cam.data is not None:
            cam_angle = getattr(cam.data, "angle", cam_angle)
            sensor_fit = getattr(cam.data, "sensor_fit", sensor_fit)
        render = getattr(scene, "render", None)
        if render is not None:
            res_x = max(1, render.resolution_x)
            res_y = max(1, render.resolution_y)
    return compute_vertical_fov(cam_angle, res_x / float(res_y), sensor_fit)


def _populate_projected_tiers(
    props: Any,
    preset_tiers: list[dict[str, Any]],
    base_meshes: list[Any],
    existing_lods: dict[int, dict[str, Any]],
    base_tris: int,
    total_mat_slots: int,
    radius: float,
    fov_v: float,
) -> None:
    props.lods.clear()
    for i, t_def in enumerate(preset_tiers):
        item = props.lods.add()
        item.name = str(t_def.get("name", f"LOD{i}"))
        item.lod_index = i
        item.level_index = i
        s_pct = float(t_def.get("screen_size_pct", 100.0 if i == 0 else 50.0))
        t_pct = float(t_def.get("target_tris_pct", 100.0 if i == 0 else 50.0))
        item.screen_size_pct = s_pct
        item.target_tris_pct = t_pct
        item.target_tris = (
            max(6, int(base_tris * (t_pct / 100.0))) if base_tris > 0 else int(t_def.get("target_tris", 10000))
        )
        item.triangle_target = item.target_tris
        item.is_soloed = False
        item.is_impostor = bool(t_def.get("is_impostor", False))
        item.distance_m = compute_distance_from_screen_size(radius, s_pct / 100.0, fov_v)
        item.mat_slots_count = total_mat_slots if i < 2 else max(1, total_mat_slots - (i - 1))

        if i == 0:
            item.state = "SOURCE"
            item.actual_tris = item.actual_triangles = base_tris
            if base_meshes:
                item.generated_obj = base_meshes[0]
            continue
        exist_info = existing_lods.get(i)
        if exist_info and exist_info.get("meshes"):
            item.actual_tris = item.actual_triangles = exist_info.get("actual_tris", 0)
            item.state = "BAKED"
            item.generated_obj = exist_info["meshes"][0]
        else:
            item.state = "PLANNED"
            item.actual_tris = item.actual_triangles = 0
    props.active_lod_index = 0


def project_preset_tiers(props: Any, context: Any = None, asset_name: str = "", ignore_cache: bool = False) -> None:
    """Projects preset LOD tiers onto props.lods based on the resolved asset and preset definition."""
    if not props:
        return
    ctx = context or getattr(bpy, "context", None)
    if (not asset_name or asset_name in ("AUTO", "NONE")) and ctx:
        asset_name = resolve_effective_asset_name(ctx, props)

    base_meshes = get_asset_base_meshes(ctx, asset_name) if (ctx and asset_name) else []
    existing_lods = get_asset_existing_lods(ctx, asset_name) if (ctx and asset_name) else {}
    base_tris, total_mat_slots, center, radius = _measure_base_meshes(base_meshes, ctx)
    fov_v = _resolve_scene_vertical_fov(ctx)

    props.bounding_radius = radius
    props.bounding_center = center
    props.base_triangles = base_tris
    props.screen_coverage_lod0 = 100.0
    props.is_configured = True
    if asset_name and asset_name not in ("AUTO", "NONE", "Asset"):
        props.export_base_name = asset_name

    preset_id = props.lod_preset or DEFAULT_LOD_PRESET_ID
    preset_data = LODPresetManager.get_preset(preset_id)
    if ignore_cache and asset_name:
        _ASSET_LOD_STATE_CACHE.pop(asset_name, None)
    cached_tiers = None if ignore_cache else _ASSET_LOD_STATE_CACHE.get(asset_name)
    preset_tiers = cached_tiers if cached_tiers else preset_data.get("tiers", [])
    if (
        not cached_tiers
        and props.auto_lod_tier_count is True
        and preset_data.get("budget_mode", "PERCENTAGE") != "ABSOLUTE"
        and not preset_id.startswith("msfs_")
        and base_tris > 0
    ):
        raw_cull = props.cull_screen_size_pct
        cull_pct = float(raw_cull) if isinstance(raw_cull, (int, float)) and not isinstance(raw_cull, bool) else 0.5
        preset_tiers = compute_recommended_lod_tiers(base_tris, cull_screen_size_pct=cull_pct)

    with PresetSyncGuard():
        _populate_projected_tiers(
            props, preset_tiers, base_meshes, existing_lods, base_tris, total_mat_slots, radius, fov_v
        )


def apply_simple_ratios_to_tiers(lods: Any, tris_ratio: float, screen_ratio: float, *, base_tris: int = 0) -> None:
    """Applies independent geometric step ratios to LOD1..N non-impostor tiers."""
    if not lods:
        return
    r_tris = max(0.10, min(0.95, float(tris_ratio)))
    r_screen = max(0.10, min(0.95, float(screen_ratio)))
    for i, tier in enumerate(lods):
        try:
            is_imp = bool(tier.is_impostor)
        except AttributeError:
            is_imp = False
        if i == 0 or is_imp:
            continue
        t_pct = round(max(0.01, min(100.0, 100.0 * (r_tris**i))), 2)
        s_pct = round(max(0.01, min(100.0, 100.0 * (r_screen**i))), 2)
        tier.target_tris_pct = t_pct
        tier.screen_size_pct = s_pct
        if base_tris > 0:
            try:
                tier.target_tris = max(12, int(base_tris * (t_pct / 100.0)))
            except AttributeError:
                continue


def on_lod_simple_ratios_updated(self: Any, context: Any) -> None:
    """Recomputes tier budgets, screen percentages, and switch distances when Simple mode ratios change."""
    if StateRestorationGuard.is_active() or PresetSyncGuard.is_locked():
        return
    with PresetSyncGuard():
        if self.lod_ui_mode == "SIMPLE":
            base_tris = int(self.base_triangles or 0)
            r_tris = float(self.lod_simple_tris_ratio)
            r_screen = float(self.lod_simple_screen_ratio)
            apply_simple_ratios_to_tiers(self.lods, r_tris, r_screen, base_tris=base_tris)
            if len(self.lod_preset_active_tiers) > 0:
                apply_simple_ratios_to_tiers(self.lod_preset_active_tiers, r_tris, r_screen, base_tris=base_tris)
            radius = float(self.bounding_radius or 1.0)
            fov_v = _resolve_scene_vertical_fov(context)
            for tier in self.lods:
                tier.distance_m = compute_distance_from_screen_size(radius, tier.screen_size_pct / 100.0, fov_v)
    on_lod_preset_property_modified(self, context)


def on_lod_preset_updated(self: Any, context: Any) -> None:
    """Synchronizes active LOD preset choice and projects tiers onto current asset."""
    if StateRestorationGuard.is_active() or PresetSyncGuard.is_locked():
        return
    preset_id = self.lod_preset or ""
    if not preset_id:
        return
    LODPresetManager.set_last_active_preset(preset_id)
    sync_preset_tiers_from_preset(self, LODPresetManager.get_preset(preset_id))
    try:
        project_preset_tiers(self, context, ignore_cache=True)
    except Exception as exc:
        logger.debug("Automatic tier projection skipped: %s", exc)


def on_auto_lod_tier_count_updated(self: Any, context: Any) -> None:
    """Re-projects LOD tiers when auto_lod_tier_count is toggled."""
    if StateRestorationGuard.is_active() or PresetSyncGuard.is_locked():
        return
    try:
        project_preset_tiers(self, context, ignore_cache=True)
    except Exception as exc:
        logger.debug("Auto tier count re-projection skipped: %s", exc)


def on_lod_budget_mode_updated(self: Any, context: Any) -> None:
    """Updates active preset dirty state when budget mode is modified."""
    _ = context
    if StateRestorationGuard.is_active() or PresetSyncGuard.is_locked():
        return
    self.lod_preset_is_dirty = True


def get_pbr_import_preset_items(self: Any, context: Any) -> list[tuple[str, str, str]]:
    _ = (self, context)
    try:
        return PBRImportPresetManager.get_enum_items()
    except Exception:
        return [("unreal_engine_5", "Unreal Engine 5 (Packed ORM)", "Default template")]


def get_pbr_export_preset_items(self: Any, context: Any) -> list[tuple[str, str, str]]:
    _ = (self, context)
    try:
        return PBRExportPresetManager.get_enum_items()
    except Exception:
        return [("unreal_engine_5", "Unreal Engine 5", "Default template")]


def get_engine_import_preset_items(self: Any, context: Any) -> list[tuple[str, str, str]]:
    _ = (self, context)
    try:
        return EngineImportPresetManager.get_enum_items()
    except Exception:
        return [(DEFAULT_ENGINE_IMPORT_PRESET_ID, "MSFS 2024 Aircraft", "MSFS 2024 Aircraft Project Importer")]


def on_engine_import_preset_updated(self: Any, context: Any) -> None:
    _ = context
    if StateRestorationGuard.is_active() or PresetSyncGuard.is_locked():
        return
    preset_id = self.engine_import_preset or ""
    if not preset_id:
        return
    preset = EngineImportPresetManager.get_preset(preset_id)
    with PresetSyncGuard():
        for attr, key, default, caster in _ENGINE_IMPORT_SPECS:
            _set_if_present(self, attr, caster(preset.get(key, default)))


def on_engine_import_setting_updated(self: Any, _context: Any) -> None:
    if StateRestorationGuard.is_active() or PresetSyncGuard.is_locked():
        return
    preset_id = self.engine_import_preset or DEFAULT_ENGINE_IMPORT_PRESET_ID
    if EngineImportPresetManager.is_builtin(preset_id):
        return
    try:
        pdata = copy.deepcopy(EngineImportPresetManager.get_preset(preset_id))
        for attr, key, default, caster in _ENGINE_IMPORT_SPECS:
            pdata[key] = caster(getattr(self, attr, default))
        EngineImportPresetManager.save_custom_preset(pdata, custom_id=preset_id)
    except Exception as exc:
        logger.debug("Auto-save custom engine import preset skipped: %s", exc)


def on_engine_import_directory_updated(self: Any, _context: Any) -> None:
    _persist_pipeline_prop(self, "engine_import_directory", "")


def on_active_lod_index_updated(self: Any, context: Any) -> None:
    if StateRestorationGuard.is_active():
        return
    try:
        tag_view3d_redraw(context)
    except Exception as exc:
        logger.debug("Active LOD index redraw update exception: %s", exc)


def on_virtual_distance_updated(self: Any, context: Any) -> None:
    """Dispatches non-modal distance scrubber updates to LODSimulatorEngine."""
    if not context or StateRestorationGuard.is_active():
        return
    scene = getattr(context, "scene", None)
    props = getattr(scene, "lod_tool", None) if scene is not None else None
    if props is None or props.is_simulator_running:
        return
    try:
        from ...core.simulator import LODSimulatorEngine
    except (ImportError, ValueError):
        from core.simulator import LODSimulatorEngine

    bdata = resolve_blend_data(context)
    if bdata is None:
        return
    dist = float(self.virtual_distance_override)
    summary = LODSimulatorEngine.evaluate_distance_scrub(context, dist, blend_data=bdata)
    props.last_scrub_status = (
        f"Active: {summary['root_name']} (LOD{summary['current_tier']}, "
        f"{summary['active_tris']:,} tris, {summary['distance_m']:.1f}m)"
        if summary
        else ""
    )
    tag_view3d_redraw(context)


__all__ = [
    "ENGINE_TO_FACTORY_PRESET",
    "on_target_engine_updated",
    "on_export_preset_updated",
    "on_import_preset_updated",
    "on_export_strategy_updated",
    "on_export_bit_depth_updated",
    "on_export_naming_updated",
    "on_import_directory_updated",
    "on_import_path_mode_updated",
    "on_export_directory_updated",
    "on_import_ao_mode_updated",
    "on_import_preserve_updated",
    "restore_preset_state_on_load",
    "get_lod_preset_items",
    "project_preset_tiers",
    "apply_simple_ratios_to_tiers",
    "on_lod_simple_ratios_updated",
    "on_lod_preset_updated",
    "on_lod_budget_mode_updated",
    "get_pbr_import_preset_items",
    "get_pbr_export_preset_items",
    "get_engine_import_preset_items",
    "on_engine_import_preset_updated",
    "on_engine_import_setting_updated",
    "on_engine_import_directory_updated",
    "on_active_lod_index_updated",
    "on_virtual_distance_updated",
]
