# pyright: reportInvalidTypeForm=none
"""
OmniMesh Config Preset Spawning Operators.
Instantiates MSFS spatial markers, lights, cameras, exits, and engines from preset definitions
into the active asset collection hierarchy ({AssetName}_Config -> _Spatial, _Lights, _Cameras).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

logger = logging.getLogger(__name__)

try:
    from ..core.config_presets import DEFAULT_CONFIG_PRESET_ID, ConfigPresetManager
    from ..core.exceptions import OmniMeshError
    from ..core.preset_spawner import ConfigPresetSpawner
    from .properties import PresetSyncGuard
    from .rna_helpers import assign_enum_property, mock_prop, register_classes, unregister_classes
    from .utils import (
        get_asset_base_meshes,
        get_or_create_engine_import_collection,
        resolve_blend_data,
        resolve_effective_asset_name,
        safe_report,
    )
except (ImportError, ValueError):
    from core.config_presets import DEFAULT_CONFIG_PRESET_ID, ConfigPresetManager
    from core.exceptions import OmniMeshError
    from core.preset_spawner import ConfigPresetSpawner
    from ui.properties import PresetSyncGuard
    from ui.rna_helpers import assign_enum_property, mock_prop, register_classes, unregister_classes
    from ui.utils import (
        get_asset_base_meshes,
        get_or_create_engine_import_collection,
        resolve_blend_data,
        resolve_effective_asset_name,
        safe_report,
    )

if TYPE_CHECKING:
    import bpy
    from bpy.props import EnumProperty, StringProperty
    from bpy.types import Operator
else:
    try:
        import bpy
        from bpy.props import EnumProperty, StringProperty
        from bpy.types import Operator
    except ImportError:
        bpy = None
        Operator = object
        EnumProperty = mock_prop
        StringProperty = mock_prop


def _resolve_cfg_props(context: Any) -> tuple[Any | None, Any | None]:
    scene = getattr(context, "scene", None) if context else None
    props = getattr(scene, "lod_tool", None) if scene is not None else None
    cfg_props = getattr(props, "config_presets", None) if props is not None else None
    return props, cfg_props


def _assign_config_preset(cfg_props: Any, preset_id: str) -> None:
    if cfg_props is None or not hasattr(cfg_props, "config_preset"):
        return
    with PresetSyncGuard():
        assign_enum_property(bpy, cfg_props, "config_preset", preset_id, first_interval=0.005, logger_inst=logger)


class OMNIMESH_OT_add_config_preset(Operator):
    """Adds missing configuration objects (spatial, lights, cameras, exits, engines, interactions) from preset."""

    bl_idname = "omnimesh.add_config_preset"
    bl_label = "Add Config Objects"
    bl_description = (
        "Spawn missing configuration objects (Spatial, Lights, Cameras, Exits, Engines, Interactions) "
        "from the active preset without overwriting existing objects"
    )
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: Any) -> bool:
        return bool(bpy and context and getattr(context, "scene", None) is not None)

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        props, cfg_props = _resolve_cfg_props(context)
        asset_name = resolve_effective_asset_name(context, props)
        if not asset_name or asset_name in ("AUTO", "NONE"):
            asset_name = "Asset"

        preset_id = (cfg_props.config_preset if cfg_props is not None else "") or DEFAULT_CONFIG_PRESET_ID
        preset_data = ConfigPresetManager.get_preset(preset_id)
        if not preset_data:
            safe_report(self, {"ERROR"}, f"Could not load config preset '{preset_id}'.")
            return {"CANCELLED"}

        bdata = resolve_blend_data(context)
        if bdata is None:
            safe_report(self, {"ERROR"}, "BlendData is not available for config preset spawning.")
            return {"CANCELLED"}

        try:
            added_count = ConfigPresetSpawner.spawn_preset_objects(
                context=context,
                asset_name=asset_name,
                preset_data=preset_data,
                cfg_props=cfg_props,
                blend_data=bdata,
                bpy_module=bpy,
                get_base_meshes_fn=get_asset_base_meshes,
                get_import_collection_fn=get_or_create_engine_import_collection,
            )
        except OmniMeshError as exc:
            logger.error("Failed spawning config preset '%s': %s", preset_id, exc)
            safe_report(self, {"ERROR"}, f"Spawn failed: {exc}")
            return {"CANCELLED"}

        msg = f"Added {added_count} missing config object(s) from preset '{preset_data.get('name', preset_id)}'."
        if cfg_props is not None:
            cfg_props.last_spawn_summary = msg
        safe_report(self, {"INFO"}, msg)
        return {"FINISHED"}


class OMNIMESH_OT_create_config_preset(Operator):
    """Create a new custom configuration preset from a starter template."""

    bl_idname = "omnimesh.create_config_preset"
    bl_label = "New Config Preset"
    bl_description = "Creates a new custom configuration preset profile from a starter template"
    bl_options = {"REGISTER", "UNDO"}

    preset_name: StringProperty(
        name="Preset Name",
        description="Display name for the new custom config preset",
        default="Custom Aircraft",
    )

    template_type: EnumProperty(
        name="Starter Template",
        items=[
            ("plane_general_aviation", "General Aviation (Single/Twin)", "Cessna 172 / DA40 style GA aircraft"),
            ("plane_commercial_airliner", "Commercial Airliner (Twin-Jet)", "A320 / B737 style twin-jet airliner"),
            ("plane_taildragger", "Taildragger (Tailwheel GA)", "Cub / bush-plane tailwheel configuration"),
            ("helicopter_standard", "Helicopter (Single Main Rotor)", "Single main rotor + tail rotor helicopter"),
            ("glider_sailplane", "Glider / Sailplane", "Unpowered glider configuration"),
            ("car_playermodel", "Car - Playermodel", "4-wheel ground vehicle configuration"),
            ("minimal", "Minimal (Empty Markers)", "Blank config preset template"),
        ],
        default="plane_general_aviation",
    )

    def invoke(self, context: Any, event: Any) -> set[Any]:
        wm = getattr(context, "window_manager", None)
        if wm and hasattr(wm, "invoke_props_dialog"):
            return wm.invoke_props_dialog(self, width=320)
        return self.execute(context)

    def draw(self, context: Any) -> None:
        if bpy and self.layout:
            col = self.layout.column(align=True)
            col.prop(self, "preset_name", text="Name")
            col.separator()
            col.prop(self, "template_type", text="Template")

    def execute(self, context: Any) -> set[Any]:
        _, cfg_props = _resolve_cfg_props(context)
        try:
            new_id = ConfigPresetManager.create_new_preset(name=self.preset_name, template_id=self.template_type)
            _assign_config_preset(cfg_props, new_id)
        except (OmniMeshError, OSError, ValueError) as exc:
            logger.error("Failed creating config preset: %s", exc, exc_info=True)
            safe_report(self, {"ERROR"}, f"Could not create preset: {exc}")
            return {"CANCELLED"}
        safe_report(self, {"INFO"}, f"Created config preset '{self.preset_name}'.")
        return {"FINISHED"}


class OMNIMESH_OT_rename_config_preset(Operator):
    """Rename the active custom MSFS configuration preset."""

    bl_idname = "omnimesh.rename_config_preset"
    bl_label = "Rename Config Preset"
    bl_description = "Renames the active custom configuration preset"
    bl_options = {"REGISTER", "UNDO"}

    new_name: StringProperty(
        name="New Name",
        description="New display name for the custom config preset",
        default="",
    )

    def invoke(self, context: Any, event: Any) -> set[Any]:
        _, cfg_props = _resolve_cfg_props(context)
        curr_id = (cfg_props.config_preset if cfg_props is not None else "") or DEFAULT_CONFIG_PRESET_ID
        if ConfigPresetManager.is_builtin(curr_id):
            safe_report(self, {"ERROR"}, "Built-in factory presets cannot be renamed. Duplicate it first.")
            return {"CANCELLED"}
        preset = ConfigPresetManager.get_preset(curr_id)
        self.new_name = preset.get("name", curr_id)
        wm = getattr(context, "window_manager", None)
        if wm and hasattr(wm, "invoke_props_dialog"):
            return wm.invoke_props_dialog(self, width=300)
        return self.execute(context)

    def draw(self, context: Any) -> None:
        if bpy and self.layout:
            self.layout.prop(self, "new_name", text="Name")

    def execute(self, context: Any) -> set[Any]:
        _, cfg_props = _resolve_cfg_props(context)
        old_id = (cfg_props.config_preset if cfg_props is not None else "") or DEFAULT_CONFIG_PRESET_ID
        if ConfigPresetManager.is_builtin(old_id):
            safe_report(self, {"ERROR"}, "Cannot rename built-in factory presets.")
            return {"CANCELLED"}
        clean_name = self.new_name.strip()
        if not clean_name:
            safe_report(self, {"ERROR"}, "Preset name cannot be empty.")
            return {"CANCELLED"}
        try:
            new_id = ConfigPresetManager.rename_custom_preset(old_id, clean_name)
            _assign_config_preset(cfg_props, new_id)
        except (OmniMeshError, OSError, ValueError) as exc:
            logger.error("Failed renaming config preset '%s': %s", old_id, exc, exc_info=True)
            safe_report(self, {"ERROR"}, f"Rename failed: {exc}")
            return {"CANCELLED"}
        safe_report(self, {"INFO"}, f"Renamed config preset to '{clean_name}'.")
        return {"FINISHED"}


class OMNIMESH_OT_duplicate_config_preset(Operator):
    """Duplicates active configuration preset as a custom editable preset."""

    bl_idname = "omnimesh.duplicate_config_preset"
    bl_label = "Duplicate Config Preset"
    bl_description = "Duplicate the active configuration preset into an editable user copy"
    bl_options = {"REGISTER", "UNDO"}

    new_name: StringProperty(
        name="Preset Name",
        description="Name for the duplicated config preset",
        default="Custom Aircraft",
    )

    def execute(self, context: Any) -> set[Any]:
        _, cfg_props = _resolve_cfg_props(context)
        curr_id = (cfg_props.config_preset if cfg_props is not None else "") or DEFAULT_CONFIG_PRESET_ID
        try:
            new_id = ConfigPresetManager.duplicate_preset(curr_id, self.new_name)
        except (OmniMeshError, OSError, ValueError) as exc:
            logger.error("Failed duplicating config preset '%s': %s", curr_id, exc, exc_info=True)
            safe_report(self, {"ERROR"}, f"Duplicate failed: {exc}")
            return {"CANCELLED"}
        if new_id and cfg_props is not None:
            _assign_config_preset(cfg_props, new_id)
            safe_report(self, {"INFO"}, f"Created custom preset '{new_id}'.")
            return {"FINISHED"}
        safe_report(self, {"WARNING"}, "Failed duplicating config preset.")
        return {"CANCELLED"}

    def invoke(self, context: Any, event: Any) -> set[Any]:
        _, cfg_props = _resolve_cfg_props(context)
        curr_id = (cfg_props.config_preset if cfg_props is not None else "") or DEFAULT_CONFIG_PRESET_ID
        preset = ConfigPresetManager.get_preset(curr_id)
        self.new_name = f"{preset.get('name', curr_id)} (Copy)"
        wm = getattr(context, "window_manager", None)
        if wm and hasattr(wm, "invoke_props_dialog"):
            return wm.invoke_props_dialog(self, width=300)
        return self.execute(context)

    def draw(self, context: Any) -> None:
        if bpy and self.layout:
            self.layout.prop(self, "new_name", text="Name")


class OMNIMESH_OT_delete_config_preset(Operator):
    """Deletes custom configuration preset from user storage."""

    bl_idname = "omnimesh.delete_config_preset"
    bl_label = "Delete Config Preset"
    bl_description = "Delete the active custom configuration preset from user storage"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: Any) -> bool:
        _, cfg_props = _resolve_cfg_props(context)
        curr_id = cfg_props.config_preset if cfg_props is not None else ""
        return bool(curr_id and not ConfigPresetManager.is_builtin(curr_id))

    def invoke(self, context: Any, event: Any) -> set[Any]:
        wm = getattr(context, "window_manager", None)
        if wm and hasattr(wm, "invoke_confirm"):
            return wm.invoke_confirm(self, event)
        return self.execute(context)

    def execute(self, context: Any) -> set[Any]:
        _, cfg_props = _resolve_cfg_props(context)
        curr_id = cfg_props.config_preset if cfg_props is not None else ""
        if not curr_id or ConfigPresetManager.is_builtin(curr_id):
            safe_report(self, {"ERROR"}, "Cannot delete built-in factory presets.")
            return {"CANCELLED"}

        if cfg_props is not None:
            _assign_config_preset(cfg_props, DEFAULT_CONFIG_PRESET_ID)
        try:
            ok = ConfigPresetManager.delete_preset(curr_id)
        except (OmniMeshError, OSError, ValueError) as exc:
            if cfg_props is not None:
                _assign_config_preset(cfg_props, curr_id)
            safe_report(self, {"ERROR"}, f"Delete failed: {exc}")
            return {"CANCELLED"}
        if ok:
            safe_report(self, {"INFO"}, f"Deleted preset '{curr_id}'.")
            return {"FINISHED"}
        if cfg_props is not None:
            _assign_config_preset(cfg_props, curr_id)
        safe_report(self, {"WARNING"}, f"Could not delete preset '{curr_id}'.")
        return {"CANCELLED"}


CONFIG_PRESET_OPERATOR_CLASSES = (
    OMNIMESH_OT_add_config_preset,
    OMNIMESH_OT_create_config_preset,
    OMNIMESH_OT_rename_config_preset,
    OMNIMESH_OT_duplicate_config_preset,
    OMNIMESH_OT_delete_config_preset,
)


def register() -> None:
    register_classes(bpy, CONFIG_PRESET_OPERATOR_CLASSES, logger_inst=logger)


def unregister() -> None:
    unregister_classes(bpy, CONFIG_PRESET_OPERATOR_CLASSES, logger_inst=logger)
