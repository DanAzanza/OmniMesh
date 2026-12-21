# pyright: reportInvalidTypeForm=none
"""CRUD Operators for Engine Import Presets (MSFS 2024 / Generic)."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

logger = logging.getLogger(__name__)

try:
    from ..core.engine_import_presets import (
        DEFAULT_ENGINE_IMPORT_PRESET_ID,
        EngineImportPresetManager,
        delete_engine_import_preset,
        duplicate_engine_import_preset,
        get_engine_import_preset,
    )
    from ..core.exceptions import OmniMeshError
    from .properties import PresetSyncGuard
    from .rna_helpers import assign_enum_property, mock_prop
    from .utils import safe_report
except (ImportError, ValueError):
    from core.engine_import_presets import (
        DEFAULT_ENGINE_IMPORT_PRESET_ID,
        EngineImportPresetManager,
        delete_engine_import_preset,
        duplicate_engine_import_preset,
        get_engine_import_preset,
    )
    from core.exceptions import OmniMeshError
    from ui.properties import PresetSyncGuard
    from ui.rna_helpers import assign_enum_property, mock_prop
    from ui.utils import safe_report

if TYPE_CHECKING:
    import bpy
    from bpy.props import StringProperty
    from bpy.types import Operator
else:
    try:
        import bpy
        from bpy.props import StringProperty
        from bpy.types import Operator
    except ImportError:
        bpy = None
        Operator = object
        StringProperty = mock_prop


def _scene_props(context: Any) -> Any | None:
    scene = getattr(context, "scene", None) if context else None
    return getattr(scene, "lod_tool", None) if scene is not None else None


def _assign_engine_import_preset(props: Any, preset_id: str) -> None:
    if props is None or not hasattr(props, "engine_import_preset"):
        return
    with PresetSyncGuard():
        assign_enum_property(bpy, props, "engine_import_preset", preset_id, first_interval=0.005, logger_inst=logger)


class OMNIMESH_OT_create_engine_import_preset(Operator):
    """Creates a new custom engine import preset."""

    bl_idname = "omnimesh.create_engine_import_preset"
    bl_label = "New Engine Import Preset"
    bl_description = "Creates a new custom engine import preset"
    bl_options = {"REGISTER", "UNDO"}

    preset_name: StringProperty(
        name="Preset Name",
        description="Display name for the new custom engine import preset",
        default="Custom Engine Import",
    )

    def invoke(self, context: Any, event: Any) -> set[Any]:
        wm = getattr(context, "window_manager", None) if context else None
        if not bpy or wm is None:
            return {"CANCELLED"}
        return wm.invoke_props_dialog(self, width=300)

    def draw(self, context: Any) -> None:
        if bpy and self.layout:
            self.layout.prop(self, "preset_name", text="Name")

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        props = _scene_props(context)
        try:
            new_id = EngineImportPresetManager.create_new_preset(
                name=self.preset_name, template_id=DEFAULT_ENGINE_IMPORT_PRESET_ID
            )
            _assign_engine_import_preset(props, new_id)
            EngineImportPresetManager.set_last_active_preset(new_id)
        except (OmniMeshError, OSError, ValueError) as exc:
            safe_report(self, {"ERROR"}, f"Failed creating preset: {exc}")
            return {"CANCELLED"}
        safe_report(self, {"INFO"}, f"Created engine import preset '{self.preset_name}'")
        return {"FINISHED"}


class OMNIMESH_OT_rename_engine_import_preset(Operator):
    """Renames the active custom engine import preset."""

    bl_idname = "omnimesh.rename_engine_import_preset"
    bl_label = "Rename Engine Import Preset"
    bl_description = "Renames the active custom engine import preset"
    bl_options = {"REGISTER", "UNDO"}

    new_name: StringProperty(
        name="New Name",
        description="New name for the custom engine import preset",
        default="",
    )

    def invoke(self, context: Any, event: Any) -> set[Any]:
        wm = getattr(context, "window_manager", None) if context else None
        if not bpy or wm is None:
            return {"CANCELLED"}
        props = _scene_props(context)
        active_id = (props.engine_import_preset if props is not None else "") or DEFAULT_ENGINE_IMPORT_PRESET_ID
        if EngineImportPresetManager.is_builtin(active_id):
            safe_report(self, {"ERROR"}, "Built-in factory presets cannot be renamed. Duplicate it first.")
            return {"CANCELLED"}
        self.new_name = str(get_engine_import_preset(active_id).get("name", active_id))
        return wm.invoke_props_dialog(self, width=300)

    def draw(self, context: Any) -> None:
        if bpy and self.layout:
            self.layout.prop(self, "new_name", text="Name")

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        props = _scene_props(context)
        old_id = (props.engine_import_preset if props is not None else "") or DEFAULT_ENGINE_IMPORT_PRESET_ID
        if EngineImportPresetManager.is_builtin(old_id):
            safe_report(self, {"ERROR"}, "Cannot rename built-in factory presets.")
            return {"CANCELLED"}
        clean_name = self.new_name.strip()
        if not clean_name:
            safe_report(self, {"ERROR"}, "Preset name cannot be empty.")
            return {"CANCELLED"}
        try:
            new_id = EngineImportPresetManager.rename_custom_preset(old_id, clean_name)
            _assign_engine_import_preset(props, new_id)
            EngineImportPresetManager.set_last_active_preset(new_id)
        except (OmniMeshError, OSError, ValueError) as exc:
            safe_report(self, {"ERROR"}, f"Rename failed: {exc}")
            return {"CANCELLED"}
        safe_report(self, {"INFO"}, f"Renamed preset to '{clean_name}'")
        return {"FINISHED"}


class OMNIMESH_OT_duplicate_engine_import_preset(Operator):
    """Duplicates the currently active engine import preset into a custom user preset."""

    bl_idname = "omnimesh.duplicate_engine_import_preset"
    bl_label = "Duplicate Preset"
    bl_description = "Duplicate active engine import preset into a user-customizable copy"
    bl_options = {"REGISTER", "UNDO"}

    new_name: StringProperty(
        name="Preset Name",
        description="Name for the duplicated preset",
        default="",
    )

    def invoke(self, context: Any, event: Any) -> set[Any]:
        wm = getattr(context, "window_manager", None) if context else None
        if not bpy or wm is None:
            return {"CANCELLED"}
        props = _scene_props(context)
        active_id = (props.engine_import_preset if props is not None else "") or DEFAULT_ENGINE_IMPORT_PRESET_ID
        preset = get_engine_import_preset(active_id)
        self.new_name = f"{preset.get('name', active_id)} (Copy)"
        return wm.invoke_props_dialog(self, width=300)

    def draw(self, context: Any) -> None:
        if bpy and self.layout:
            self.layout.prop(self, "new_name", text="Name")

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        props = _scene_props(context)
        active_id = (props.engine_import_preset if props is not None else "") or DEFAULT_ENGINE_IMPORT_PRESET_ID
        try:
            new_id = duplicate_engine_import_preset(active_id, new_name=self.new_name)
            _assign_engine_import_preset(props, new_id)
            EngineImportPresetManager.set_last_active_preset(new_id)
        except (OmniMeshError, OSError, ValueError) as exc:
            safe_report(self, {"ERROR"}, f"Failed duplicating preset: {exc}")
            return {"CANCELLED"}
        safe_report(self, {"INFO"}, f"Created custom preset '{self.new_name}'")
        return {"FINISHED"}


class OMNIMESH_OT_delete_engine_import_preset(Operator):
    """Deletes the selected custom engine import preset."""

    bl_idname = "omnimesh.delete_engine_import_preset"
    bl_label = "Delete Custom Preset"
    bl_description = "Permanently deletes the selected user engine import preset"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: Any) -> bool:
        if not bpy or not context:
            return False
        props = _scene_props(context)
        active_id = props.engine_import_preset if props is not None else ""
        return bool(active_id and not EngineImportPresetManager.is_builtin(active_id))

    def invoke(self, context: Any, event: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        wm = getattr(context, "window_manager", None)
        if wm and hasattr(wm, "invoke_confirm"):
            return wm.invoke_confirm(self, event)
        return self.execute(context)

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        props = _scene_props(context)
        active_id = props.engine_import_preset if props is not None else ""
        if not active_id or EngineImportPresetManager.is_builtin(active_id):
            safe_report(self, {"WARNING"}, "Cannot delete built-in factory preset.")
            return {"CANCELLED"}

        _assign_engine_import_preset(props, DEFAULT_ENGINE_IMPORT_PRESET_ID)
        try:
            deleted = delete_engine_import_preset(active_id)
        except (OmniMeshError, OSError, ValueError) as exc:
            _assign_engine_import_preset(props, active_id)
            safe_report(self, {"ERROR"}, f"Failed deleting preset '{active_id}': {exc}")
            return {"CANCELLED"}
        if deleted:
            safe_report(self, {"INFO"}, f"Deleted preset '{active_id}'")
            return {"FINISHED"}
        _assign_engine_import_preset(props, active_id)
        safe_report(self, {"ERROR"}, f"Failed deleting preset '{active_id}'")
        return {"CANCELLED"}


ENGINE_IMPORT_PRESET_CLASSES = (
    OMNIMESH_OT_create_engine_import_preset,
    OMNIMESH_OT_rename_engine_import_preset,
    OMNIMESH_OT_duplicate_engine_import_preset,
    OMNIMESH_OT_delete_engine_import_preset,
)

__all__ = [
    "ENGINE_IMPORT_PRESET_CLASSES",
    "OMNIMESH_OT_create_engine_import_preset",
    "OMNIMESH_OT_rename_engine_import_preset",
    "OMNIMESH_OT_duplicate_engine_import_preset",
    "OMNIMESH_OT_delete_engine_import_preset",
]
