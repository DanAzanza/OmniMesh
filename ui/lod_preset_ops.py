# pyright: reportInvalidTypeForm=none
"""
OmniMesh LOD Tier Preset CRUD & Management Operators.
Handles adding, removing, saving, applying, capturing, and deleting
LOD tier templates and custom presets.
"""

import logging
from typing import TYPE_CHECKING, Any, cast

try:
    from ..core.exceptions import OmniMeshError
    from ..core.lod_presets import DEFAULT_LOD_PRESET_ID, LODPresetManager
    from .properties import (
        PresetSyncGuard,
        sync_preset_tiers_from_preset,
        sync_preset_tiers_to_preset,
    )
    from .rna_helpers import assign_enum_property, mock_prop
    from .utils import resolve_lod_context, safe_report
except (ImportError, ValueError):
    from core.exceptions import OmniMeshError
    from core.lod_presets import DEFAULT_LOD_PRESET_ID, LODPresetManager
    from ui.properties import (
        PresetSyncGuard,
        sync_preset_tiers_from_preset,
        sync_preset_tiers_to_preset,
    )
    from ui.rna_helpers import assign_enum_property, mock_prop
    from ui.utils import resolve_lod_context, safe_report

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

logger = logging.getLogger(__name__)


def _resolve_props(context: Any) -> Any | None:
    props, _, _ = resolve_lod_context(context)
    if props is not None:
        return props
    scene = getattr(context, "scene", None)
    return getattr(scene, "lod_tool", None) if scene is not None else None


def _assign_lod_preset_guarded(props: Any, preset_id: str) -> None:
    if props is None or not hasattr(props, "lod_preset"):
        return
    with PresetSyncGuard():
        assign_enum_property(bpy, props, "lod_preset", preset_id, first_interval=0.01, logger_inst=logger)


class LOD_OT_create_lod_preset(Operator):
    """Create a new custom LOD tier preset from a starter template."""

    bl_idname = "omnimesh.create_lod_preset"
    bl_label = "New LOD Preset"
    bl_description = "Creates a new custom LOD tier preset profile"
    bl_options = {"REGISTER", "UNDO"}

    preset_name: StringProperty(
        name="Preset Name",
        description="Display name for the new custom LOD preset",
        default="Custom LOD Preset",
    )

    template_type: EnumProperty(
        name="Starter Template",
        items=[
            ("standard_4tier", "Standard (4-Tier Balanced)", "Balanced 4-tier screen size curve (100/50/25/12%)"),
            ("hero_character", "Hero Character / Skeletal", "Conservative 4-tier curve for hero characters"),
            ("scene_prop", "Scene Prop / Environment", "3-tier curve for environment props"),
            ("mobile_vr", "Mobile / VR (Aggressive)", "Aggressive triangle reduction for mobile & XR"),
            ("msfs_2024", "MSFS 2024", "Microsoft Flight Simulator 2024 strict LOD curve"),
            ("minimal", "Minimal (Single Tier)", "Single LOD0 starter tier"),
        ],
        default="standard_4tier",
    )

    def invoke(self, context: Any, event: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        wm = getattr(context, "window_manager", None)
        if wm is None:
            return {"CANCELLED"}
        return wm.invoke_props_dialog(self, width=320)

    def draw(self, context: Any) -> None:
        if not bpy or not self.layout:
            return
        col = self.layout.column(align=True)
        col.prop(self, "preset_name", text="Name")
        col.separator()
        col.prop(self, "template_type", text="Template")

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        props = _resolve_props(context)
        try:
            new_id = LODPresetManager.create_new_preset(name=self.preset_name, template_id=self.template_type)
            if props is not None:
                _assign_lod_preset_guarded(props, new_id)
                sync_preset_tiers_from_preset(props, LODPresetManager.get_preset(new_id))
            LODPresetManager.set_last_active_preset(new_id)
        except (OmniMeshError, OSError, ValueError) as exc:
            logger.error("Failed creating LOD preset: %s", exc, exc_info=True)
            safe_report(self, {"ERROR"}, f"Could not create preset: {exc}")
            return {"CANCELLED"}
        safe_report(self, {"INFO"}, f"Created LOD preset '{self.preset_name}'.")
        return {"FINISHED"}


class LOD_OT_rename_lod_preset(Operator):
    """Rename the active custom LOD tier preset."""

    bl_idname = "omnimesh.rename_lod_preset"
    bl_label = "Rename LOD Preset"
    bl_description = "Renames the active custom LOD tier preset"
    bl_options = {"REGISTER", "UNDO"}

    new_name: StringProperty(
        name="New Name",
        description="New display name for the custom LOD preset",
        default="",
    )

    def invoke(self, context: Any, event: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        wm = getattr(context, "window_manager", None)
        if wm is None:
            return {"CANCELLED"}
        props = _resolve_props(context)
        preset_id = (props.lod_preset if props is not None else "") or DEFAULT_LOD_PRESET_ID
        if LODPresetManager.is_builtin(preset_id):
            safe_report(self, {"ERROR"}, "Built-in factory presets cannot be renamed. Duplicate it first.")
            return {"CANCELLED"}
        preset = LODPresetManager.get_preset(preset_id)
        self.new_name = preset.get("name", preset_id)
        return wm.invoke_props_dialog(self, width=300)

    def draw(self, context: Any) -> None:
        if not bpy or not self.layout:
            return
        self.layout.prop(self, "new_name", text="Name")

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        props = _resolve_props(context)
        old_id = (props.lod_preset if props is not None else "") or DEFAULT_LOD_PRESET_ID
        if LODPresetManager.is_builtin(old_id):
            safe_report(self, {"ERROR"}, "Cannot rename built-in factory presets.")
            return {"CANCELLED"}
        clean_name = self.new_name.strip()
        if not clean_name:
            safe_report(self, {"ERROR"}, "Preset name cannot be empty.")
            return {"CANCELLED"}
        try:
            new_id = LODPresetManager.rename_custom_preset(old_id, clean_name)
            _assign_lod_preset_guarded(props, new_id)
            LODPresetManager.set_last_active_preset(new_id)
        except (OmniMeshError, OSError, ValueError) as exc:
            logger.error("Failed renaming LOD preset '%s': %s", old_id, exc, exc_info=True)
            safe_report(self, {"ERROR"}, f"Rename failed: {exc}")
            return {"CANCELLED"}
        safe_report(self, {"INFO"}, f"Renamed LOD preset to '{clean_name}'.")
        return {"FINISHED"}


class LOD_OT_delete_lod_preset(Operator):
    """Permanently delete active custom LOD preset and cleanly reset to factory default."""

    bl_idname = "omnimesh.delete_lod_preset"
    bl_label = "Delete Custom Preset"
    bl_description = "Deletes the active custom LOD preset file and resets to factory default"
    bl_options = {"REGISTER", "UNDO"}

    @staticmethod
    def _collect_targets(context: Any) -> list[Any]:
        targets: list[Any] = []
        scene = getattr(context, "scene", None)
        scene_props = getattr(scene, "lod_tool", None) if scene is not None else None
        if scene_props is not None:
            targets.append(scene_props)
        obj_props, _, _ = resolve_lod_context(context)
        if obj_props is not None and obj_props not in targets:
            targets.append(obj_props)
        return targets

    def invoke(self, context: Any, event: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        wm = getattr(context, "window_manager", None)
        if wm is None:
            return {"CANCELLED"}
        targets = self._collect_targets(context)
        props = targets[0] if targets else None
        preset_id = (props.lod_preset if props is not None else "") or DEFAULT_LOD_PRESET_ID
        if not LODPresetManager.is_user_preset(preset_id):
            safe_report(self, {"ERROR"}, "Cannot delete unmodified factory presets.")
            return {"CANCELLED"}
        return wm.invoke_confirm(self, event)

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        targets = self._collect_targets(context)
        props = targets[0] if targets else None
        preset_id = (props.lod_preset if props is not None else "") or DEFAULT_LOD_PRESET_ID
        if not LODPresetManager.is_user_preset(preset_id):
            safe_report(self, {"ERROR"}, "Cannot delete unmodified factory presets.")
            return {"CANCELLED"}

        try:
            is_shipped_template = (LODPresetManager.get_builtin_dir() / f"{preset_id}.json").is_file()
            fallback_id = preset_id if is_shipped_template else LODPresetManager.DEFAULT_PRESET_ID
            switched = [p for p in targets if hasattr(p, "lod_preset") and p.lod_preset == preset_id]
            for p in switched:
                _assign_lod_preset_guarded(p, fallback_id)

            success = LODPresetManager.delete_custom_preset(preset_id)
            if not success:
                for p in switched:
                    _assign_lod_preset_guarded(p, preset_id)
                safe_report(self, {"WARNING"}, f"Could not find or delete LOD preset '{preset_id}'.")
                return {"CANCELLED"}

            with PresetSyncGuard():
                for p in targets:
                    active_pid = getattr(p, "lod_preset", fallback_id)
                    sync_preset_tiers_from_preset(p, LODPresetManager.get_preset(active_pid))
        except (OmniMeshError, OSError, ValueError) as exc:
            logger.error("Failed to delete custom LOD preset '%s': %s", preset_id, exc, exc_info=True)
            safe_report(self, {"ERROR"}, f"Delete failed: {exc}")
            return {"CANCELLED"}

        msg = (
            f"Reset LOD preset '{preset_id}' to factory defaults."
            if is_shipped_template
            else f"Deleted custom LOD preset '{preset_id}'."
        )
        safe_report(self, {"INFO"}, msg)
        return {"FINISHED"}


class LOD_OT_add_preset_tier(Operator):
    """Append a new tier template to the active LOD preset."""

    bl_idname = "omnimesh.add_preset_tier"
    bl_label = "Add Preset Tier"
    bl_description = "Appends a new tier template to the current preset"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        props = _resolve_props(context)
        if props is None:
            return {"CANCELLED"}
        if len(props.lod_preset_active_tiers) >= 8:
            safe_report(self, {"WARNING"}, "Maximum 8 LOD tiers supported in a preset.")
            return {"CANCELLED"}

        count = len(props.lod_preset_active_tiers)
        prev = props.lod_preset_active_tiers[count - 1] if count > 0 else None
        item = props.lod_preset_active_tiers.add()
        item.name = f"LOD{count}"
        item.screen_size_pct = max(0.1, round(prev.screen_size_pct * 0.5, 1)) if prev else 100.0
        item.target_tris_pct = max(0.01, round(prev.target_tris_pct * 0.5, 2)) if prev else 100.0
        item.target_tris = max(6, int(prev.target_tris * 0.5)) if prev else 100000

        props.lod_preset_active_tier_index = count
        props.lod_preset_is_dirty = True
        try:
            sync_preset_tiers_to_preset(props)
        except (OmniMeshError, OSError, ValueError) as exc:
            safe_report(self, {"ERROR"}, f"Could not save updated preset tiers: {exc}")
            return {"CANCELLED"}
        safe_report(self, {"INFO"}, f"Added preset tier {item.name}.")
        return {"FINISHED"}


class LOD_OT_remove_preset_tier(Operator):
    """Remove the selected tier template from the active LOD preset."""

    bl_idname = "omnimesh.remove_preset_tier"
    bl_label = "Remove Preset Tier"
    bl_description = "Removes the selected tier template from the current preset"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        props = _resolve_props(context)
        if props is None:
            return {"CANCELLED"}
        count = len(props.lod_preset_active_tiers)
        if count <= 1:
            safe_report(self, {"WARNING"}, "A preset must contain at least one LOD tier.")
            return {"CANCELLED"}

        idx = props.lod_preset_active_tier_index
        if idx < 0 or idx >= count:
            idx = count - 1
        if idx == 0:
            safe_report(self, {"WARNING"}, "Cannot remove base tier (LOD0) from a preset.")
            return {"CANCELLED"}

        deleted_name = props.lod_preset_active_tiers[idx].name
        props.lod_preset_active_tiers.remove(idx)
        props.lod_preset_active_tier_index = max(0, min(idx, len(props.lod_preset_active_tiers) - 1))
        props.lod_preset_is_dirty = True
        try:
            sync_preset_tiers_to_preset(props)
        except (OmniMeshError, OSError, ValueError) as exc:
            safe_report(self, {"ERROR"}, f"Could not save updated preset tiers: {exc}")
            return {"CANCELLED"}
        safe_report(self, {"INFO"}, f"Removed preset tier {deleted_name}.")
        return {"FINISHED"}


class LOD_OT_save_preset_tiers(Operator):
    """Save modified tier configuration into the custom LOD preset on disk."""

    bl_idname = "omnimesh.save_preset_tiers"
    bl_label = "Save Preset Tiers"
    bl_description = "Saves tier screensizes and budgets to the custom preset JSON file"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        props = _resolve_props(context)
        if props is None:
            return {"CANCELLED"}
        try:
            saved_id = sync_preset_tiers_to_preset(props)
        except (OmniMeshError, OSError, ValueError) as exc:
            logger.error("Failed saving preset tiers: %s", exc, exc_info=True)
            safe_report(self, {"ERROR"}, f"Save failed: {exc}")
            return {"CANCELLED"}
        safe_report(self, {"INFO"}, f"Saved tiers to preset '{saved_id}'.")
        return {"FINISHED"}


class LOD_OT_apply_preset_tiers(Operator):
    """Apply preset tier definitions to the scene and recalculate transition distances."""

    bl_idname = "omnimesh.apply_preset_tiers"
    bl_label = "Apply to Scene"
    bl_description = "Applies preset tier definitions to the scene and updates switch distances"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        op_fn = cast(Any, bpy.ops).omnimesh.analyze_and_configure
        if hasattr(op_fn, "poll") and callable(op_fn.poll) and not op_fn.poll():
            safe_report(self, {"WARNING"}, "No mesh objects found to apply preset tiers.")
            return {"CANCELLED"}
        try:
            return op_fn()
        except RuntimeError as exc:
            safe_report(self, {"ERROR"}, f"Could not apply preset tiers: {exc}")
            return {"CANCELLED"}


class LOD_OT_capture_scene_tiers(Operator):
    """Capture current active scene LOD tiers into the preset tier template."""

    bl_idname = "omnimesh.capture_scene_tiers"
    bl_label = "Capture Scene Tiers"
    bl_description = "Captures the active scene LOD tiers into the preset template"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        props = _resolve_props(context)
        if props is None:
            return {"CANCELLED"}
        if not props.lods:
            safe_report(self, {"WARNING"}, "No active scene LOD tiers to capture.")
            return {"CANCELLED"}

        with PresetSyncGuard():
            props.lod_preset_active_tiers.clear()
            for tier in props.lods:
                item = props.lod_preset_active_tiers.add()
                item.name = tier.name
                item.screen_size_pct = tier.screen_size_pct
                item.target_tris_pct = tier.target_tris_pct
                item.target_tris = tier.target_tris
        props.lod_preset_is_dirty = True
        try:
            sync_preset_tiers_to_preset(props)
        except (OmniMeshError, OSError, ValueError) as exc:
            safe_report(self, {"ERROR"}, f"Could not save captured preset tiers: {exc}")
            return {"CANCELLED"}
        safe_report(self, {"INFO"}, f"Captured {len(props.lods)} tiers from scene.")
        return {"FINISHED"}


class LOD_OT_reset_lod_preset(Operator):
    """Reset a modified built-in LOD preset back to its shipped factory defaults."""

    bl_idname = "omnimesh.reset_lod_preset"
    bl_label = "Reset Preset to Default"
    bl_description = "Discards local overrides on the active built-in LOD preset and restores factory defaults"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        props = _resolve_props(context)
        if props is None:
            return {"CANCELLED"}
        preset_id = props.lod_preset or DEFAULT_LOD_PRESET_ID
        try:
            removed = LODPresetManager.reset_builtin_preset(preset_id)
            restored = LODPresetManager.get_preset(preset_id)
            with PresetSyncGuard():
                sync_preset_tiers_from_preset(props, restored)
        except (OmniMeshError, OSError, ValueError) as exc:
            safe_report(self, {"ERROR"}, f"Could not reset preset '{preset_id}': {exc}")
            return {"CANCELLED"}
        msg = (
            f"Reset LOD preset '{preset_id}' to factory defaults."
            if removed
            else f"LOD preset '{preset_id}' is already at factory defaults."
        )
        safe_report(self, {"INFO"}, msg)
        return {"FINISHED"}


LOD_PRESET_OPERATOR_CLASSES = (
    LOD_OT_create_lod_preset,
    LOD_OT_rename_lod_preset,
    LOD_OT_delete_lod_preset,
    LOD_OT_reset_lod_preset,
    LOD_OT_add_preset_tier,
    LOD_OT_remove_preset_tier,
    LOD_OT_save_preset_tiers,
    LOD_OT_apply_preset_tiers,
    LOD_OT_capture_scene_tiers,
)

__all__ = [
    "LOD_PRESET_OPERATOR_CLASSES",
    "LOD_OT_create_lod_preset",
    "LOD_OT_rename_lod_preset",
    "LOD_OT_delete_lod_preset",
    "LOD_OT_reset_lod_preset",
    "LOD_OT_add_preset_tier",
    "LOD_OT_remove_preset_tier",
    "LOD_OT_save_preset_tiers",
    "LOD_OT_apply_preset_tiers",
    "LOD_OT_capture_scene_tiers",
]
