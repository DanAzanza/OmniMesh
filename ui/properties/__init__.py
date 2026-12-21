"""OmniMesh Properties Package.

Maintains data models for LOD tiers, screen metrics, collision hulls, rigging, PBR textures,
engine presets, mesh cleanup, material cleanup, impostors, PBR importer, and live simulation.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import bpy
    from bpy.props import PointerProperty
else:
    try:
        import bpy
        from bpy.props import PointerProperty
    except ImportError:
        bpy = None
        PointerProperty = None

logger = logging.getLogger(__name__)

from .animation_properties import OMNIMESH_AnimationSettings
from .callbacks import (
    ENGINE_TO_FACTORY_PRESET,
    get_lod_preset_items,
    get_pbr_export_preset_items,
    get_pbr_import_preset_items,
    on_active_lod_index_updated,
    on_export_bit_depth_updated,
    on_export_directory_updated,
    on_export_naming_updated,
    on_export_preset_updated,
    on_export_strategy_updated,
    on_import_ao_mode_updated,
    on_import_directory_updated,
    on_import_path_mode_updated,
    on_import_preserve_updated,
    on_import_preset_updated,
    on_lod_budget_mode_updated,
    on_lod_preset_updated,
    on_target_engine_updated,
    project_preset_tiers,
    restore_preset_state_on_load,
)
from .config_properties import OMNIMESH_ConfigPresetSettings
from .guards import (
    ExportMapSyncGuard,
    MapSyncGuard,
    PresetSyncGuard,
    StateRestorationGuard,
)
from .interaction_properties import OMNIMESH_InteractionSettings
from .lod_properties import (
    LODLevelItem,
    LODPresetTierItem,
    LODTierItem,
    on_lod_preset_property_modified,
    on_preset_tier_item_updated,
    on_tier_target_pct_updated,
    on_tier_target_tris_updated,
    sync_preset_tiers_from_preset,
    sync_preset_tiers_to_preset,
)
from .material_properties import OMNIMESH_MaterialPresetSettings
from .msfs_cfg_properties import OMNIMESH_MSFSConfigSettings
from .pbr_properties import (
    PRINCIPLED_TARGET_ITEMS,
    PBRExportMapItem,
    PBRMapItem,
    on_export_map_item_updated,
    on_map_item_updated,
    sync_export_maps_from_preset,
    sync_export_maps_to_preset,
    sync_maps_from_preset,
    sync_maps_to_preset,
)
from .settings import LODToolSettings

CLASSES = (
    OMNIMESH_ConfigPresetSettings,
    OMNIMESH_MaterialPresetSettings,
    OMNIMESH_InteractionSettings,
    OMNIMESH_AnimationSettings,
    OMNIMESH_MSFSConfigSettings,
    LODLevelItem,
    LODPresetTierItem,
    PBRMapItem,
    PBRExportMapItem,
    LODToolSettings,
)


def _get_load_post_handlers() -> list[Any] | None:
    if not bpy:
        return None
    try:
        handlers: Any = bpy.app.handlers.load_post
        return handlers if handlers is not None else None
    except AttributeError:
        return None


def _ensure_startup_maps() -> None:
    try:
        restore_preset_state_on_load(None)
    except Exception as exc:
        logger.debug("Startup timer map restore: %s", exc)


def _register_startup_restore() -> None:
    load_post = _get_load_post_handlers()
    if load_post is None:
        return
    if restore_preset_state_on_load not in load_post:
        load_post.append(restore_preset_state_on_load)
    try:
        restore_preset_state_on_load(None)
    except Exception as exc:
        logger.debug("Immediate preset restore exception: %s", exc)
    try:
        bpy.app.timers.register(_ensure_startup_maps, first_interval=0.05)
    except (AttributeError, RuntimeError, TypeError) as exc:
        logger.debug("Startup timer register skipped: %s", exc)


def register_properties() -> None:
    """Registers all OmniMesh PropertyGroups, Scene/Object pointers, and startup restore hooks."""
    if not bpy:
        return
    from ..rna_helpers import register_classes

    register_classes(bpy, CLASSES, logger_inst=logger)
    try:
        if PointerProperty:
            setattr(bpy.types.Scene, "lod_tool", PointerProperty(type=LODToolSettings))  # noqa: B010
            setattr(bpy.types.Object, "lod_tool", PointerProperty(type=LODToolSettings))  # noqa: B010
    except Exception as exc:
        logger.debug("PointerProperty assignment exception: %s", exc)
    _register_startup_restore()


def unregister_properties() -> None:
    """Unregisters OmniMesh startup handlers, Scene/Object pointers, and PropertyGroups."""
    if not bpy:
        return
    from ..rna_helpers import unregister_classes

    load_post = _get_load_post_handlers()
    if load_post is not None and restore_preset_state_on_load in load_post:
        try:
            load_post.remove(restore_preset_state_on_load)
        except (ValueError, KeyError, AttributeError) as exc:
            logger.debug("Handler removal skipped: %s", exc)

    for owner in (bpy.types.Scene, bpy.types.Object):
        try:
            delattr(owner, "lod_tool")
        except AttributeError:
            continue
    unregister_classes(bpy, CLASSES, logger_inst=logger)


__all__ = [
    "CLASSES",
    "register_properties",
    "unregister_properties",
    "PresetSyncGuard",
    "StateRestorationGuard",
    "MapSyncGuard",
    "ExportMapSyncGuard",
    "LODLevelItem",
    "LODTierItem",
    "LODPresetTierItem",
    "PBRMapItem",
    "PBRExportMapItem",
    "LODToolSettings",
    "PRINCIPLED_TARGET_ITEMS",
    "ENGINE_TO_FACTORY_PRESET",
    "on_tier_target_pct_updated",
    "on_tier_target_tris_updated",
    "on_preset_tier_item_updated",
    "on_lod_preset_property_modified",
    "sync_preset_tiers_from_preset",
    "sync_preset_tiers_to_preset",
    "on_map_item_updated",
    "sync_maps_from_preset",
    "sync_maps_to_preset",
    "on_export_map_item_updated",
    "sync_export_maps_from_preset",
    "sync_export_maps_to_preset",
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
    "on_lod_preset_updated",
    "on_lod_budget_mode_updated",
    "get_pbr_import_preset_items",
    "get_pbr_export_preset_items",
    "on_active_lod_index_updated",
]
