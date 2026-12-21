# pyright: reportInvalidTypeForm=none
"""
OmniMesh PBR Preset CRUD & Management Operators.
Handles creation, duplication, renaming, persistence, deletion, and directory access
for PBR import presets and unified engine export presets.
"""

import copy
import logging
import os
import subprocess
import sys
from typing import TYPE_CHECKING, Any

try:
    from ..core.exceptions import OmniMeshError
    from ..core.lod_presets import DEFAULT_LOD_PRESET_ID, LODPresetManager
    from ..core.pbr_presets import DEFAULT_PRESET_ID, PBRExportPresetManager, PBRImportPresetManager
    from .pbr_map_ops import (
        LOD_OT_add_export_map_template,
        LOD_OT_add_export_preset_map,
        LOD_OT_add_map_template,
        LOD_OT_add_preset_map,
        LOD_OT_delete_export_preset_map,
        LOD_OT_delete_preset_map,
        LOD_OT_init_preset_maps,
        LOD_OT_move_export_preset_map,
        LOD_OT_move_preset_map,
        PBR_MAP_OPERATOR_CLASSES,
    )
    from .properties import (
        ENGINE_TO_FACTORY_PRESET,
        ExportMapSyncGuard,
        MapSyncGuard,
        PresetSyncGuard,
        sync_export_maps_from_preset,
        sync_maps_from_preset,
        sync_maps_to_preset,
        sync_preset_tiers_from_preset,
    )
    from .rna_helpers import assign_enum_property, assign_or_defer_enum, mock_prop
    from .utils import resolve_lod_context, safe_report
except (ImportError, ValueError):
    from core.exceptions import OmniMeshError
    from core.lod_presets import DEFAULT_LOD_PRESET_ID, LODPresetManager
    from core.pbr_presets import DEFAULT_PRESET_ID, PBRExportPresetManager, PBRImportPresetManager
    from ui.pbr_map_ops import (
        LOD_OT_add_export_map_template,
        LOD_OT_add_export_preset_map,
        LOD_OT_add_map_template,
        LOD_OT_add_preset_map,
        LOD_OT_delete_export_preset_map,
        LOD_OT_delete_preset_map,
        LOD_OT_init_preset_maps,
        LOD_OT_move_export_preset_map,
        LOD_OT_move_preset_map,
        PBR_MAP_OPERATOR_CLASSES,
    )
    from ui.properties import (
        ENGINE_TO_FACTORY_PRESET,
        ExportMapSyncGuard,
        MapSyncGuard,
        PresetSyncGuard,
        sync_export_maps_from_preset,
        sync_maps_from_preset,
        sync_maps_to_preset,
        sync_preset_tiers_from_preset,
    )
    from ui.rna_helpers import assign_enum_property, assign_or_defer_enum, mock_prop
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


def _resolve_pbr_props(context: Any) -> Any | None:
    if not context:
        return None
    props, _, _ = resolve_lod_context(context)
    if props is not None:
        return props
    scene = getattr(context, "scene", None)
    return getattr(scene, "lod_tool", None) if scene is not None else None


def _collect_target_props(context: Any) -> list[Any]:
    targets: list[Any] = []
    if not context:
        return targets
    scene = getattr(context, "scene", None)
    scene_props = getattr(scene, "lod_tool", None) if scene is not None else None
    if scene_props is not None:
        targets.append(scene_props)
    obj_props, _, _ = resolve_lod_context(context)
    if obj_props is not None and obj_props not in targets:
        targets.append(obj_props)
    return targets


def _assign_preset_field_guarded(props: Any, attr: str, preset_id: str) -> None:
    if props is None or not hasattr(props, attr):
        return
    with PresetSyncGuard():
        assign_enum_property(bpy, props, attr, preset_id, first_interval=0.005, logger_inst=logger)


def _apply_preset_and_sync(target_prop: Any, preset_type: str, target_id: str, preset_data: dict[str, Any]) -> None:
    if preset_type == "IMPORT":
        with PresetSyncGuard(), MapSyncGuard():
            if hasattr(target_prop, "pbr_import_preset"):
                target_prop.pbr_import_preset = target_id
            sync_maps_from_preset(target_prop, preset_data)
        return
    if preset_type == "LOD":
        with PresetSyncGuard():
            if hasattr(target_prop, "lod_preset"):
                target_prop.lod_preset = target_id
            sync_preset_tiers_from_preset(target_prop, preset_data)
        return
    with PresetSyncGuard(), ExportMapSyncGuard():
        if hasattr(target_prop, "pbr_export_preset"):
            target_prop.pbr_export_preset = target_id
        sync_export_maps_from_preset(target_prop, preset_data)


def _resolve_preset_manager_and_id(props: Any, preset_type: str) -> tuple[Any, str]:
    if preset_type == "IMPORT":
        return PBRImportPresetManager, (props.pbr_import_preset if props else "") or DEFAULT_PRESET_ID
    if preset_type == "LOD":
        return LODPresetManager, (props.lod_preset if props else "") or DEFAULT_LOD_PRESET_ID
    return PBRExportPresetManager, (props.pbr_export_preset if props else "") or DEFAULT_PRESET_ID


def _delete_custom_pbr_preset(
    op: Any,
    context: Any,
    *,
    attr: str,
    manager: Any,
    fallback_id: str,
    sync_fn: Any,
    map_guard_cls: Any,
) -> set[Any]:
    if not bpy or not context:
        return {"CANCELLED"}
    targets = _collect_target_props(context)
    props = targets[0] if targets else None
    preset_id = (getattr(props, attr, "") if props is not None else "") or DEFAULT_PRESET_ID
    if manager.is_builtin(preset_id):
        safe_report(op, {"ERROR"}, "Cannot delete factory presets.")
        return {"CANCELLED"}
    try:
        switched = [p for p in targets if hasattr(p, attr) and getattr(p, attr) == preset_id]
        for p in switched:
            _assign_preset_field_guarded(p, attr, fallback_id)
        if not manager.delete_custom_preset(preset_id):
            for p in switched:
                _assign_preset_field_guarded(p, attr, preset_id)
            safe_report(op, {"WARNING"}, f"Could not find or delete preset '{preset_id}'.")
            return {"CANCELLED"}
        fallback_data = manager.get_preset(fallback_id)
        for p in switched:
            with PresetSyncGuard(), map_guard_cls():
                sync_fn(p, fallback_data)
    except (OmniMeshError, OSError, ValueError) as exc:
        logger.error("Failed to delete custom preset '%s': %s", preset_id, exc, exc_info=True)
        safe_report(op, {"ERROR"}, f"Delete failed: {exc}")
        return {"CANCELLED"}
    safe_report(op, {"INFO"}, f"Deleted custom preset '{preset_id}'.")
    return {"FINISHED"}


class LOD_OT_reload_pbr_presets(Operator):
    """Reload all PBR texture set presets from disk."""

    bl_idname = "omnimesh.reload_pbr_presets"
    bl_label = "Reload Presets"
    bl_description = "Refreshes the PBR importer and exporter presets from built-in and user folders"
    bl_options = {"REGISTER"}

    def execute(self, context: Any) -> set[Any]:
        try:
            loaded_imp = PBRImportPresetManager.load_presets(force_reload=True)
            loaded_exp = PBRExportPresetManager.load_presets(force_reload=True)
        except (OmniMeshError, OSError, ValueError) as exc:
            safe_report(self, {"ERROR"}, f"Failed reloading presets: {exc}")
            return {"CANCELLED"}
        safe_report(self, {"INFO"}, f"Loaded {len(loaded_imp)} import preset(s), {len(loaded_exp)} export preset(s).")
        return {"FINISHED"}


class LOD_OT_reset_pbr_preset(Operator):
    """Revert current custom preset override to factory default."""

    bl_idname = "omnimesh.reset_pbr_preset"
    bl_label = "Reset to Built-in Default"
    bl_description = "Deletes user custom overrides for this preset and restores factory defaults"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: Any) -> set[Any]:
        props = _resolve_pbr_props(context)
        preset_id = (props.pbr_import_preset if props is not None else "") or DEFAULT_PRESET_ID
        try:
            deleted = PBRImportPresetManager.reset_builtin_preset(preset_id)
            if props is not None:
                with PresetSyncGuard(), MapSyncGuard():
                    sync_maps_from_preset(props, PBRImportPresetManager.get_preset(preset_id))
        except (OmniMeshError, OSError, ValueError) as exc:
            safe_report(self, {"ERROR"}, f"Failed resetting preset '{preset_id}': {exc}")
            return {"CANCELLED"}
        msg = (
            f"Reset preset '{preset_id}' to built-in default."
            if deleted
            else f"Preset '{preset_id}' is already a built-in default."
        )
        safe_report(self, {"INFO"}, msg)
        return {"FINISHED"}


class LOD_OT_create_import_preset(Operator):
    """Create a new custom PBR import preset from scratch or starter template."""

    bl_idname = "omnimesh.create_import_preset"
    bl_label = "New Import Preset"
    bl_description = "Creates a new custom PBR import preset profile with name and starter template"
    bl_options = {"REGISTER", "UNDO"}

    preset_name: StringProperty(name="Preset Name", default="Custom Import Preset")
    template_type: EnumProperty(
        name="Starter Template",
        items=[
            ("standard_pbr_split", "Standard PBR (Split Maps)", "Discrete texture files for each channel"),
            ("unreal_engine_5", "Unreal Engine 5 (Packed ORM)", "Base Color, Packed ORM, and Normal"),
            ("msfs_2024_comp", "MSFS 2024 (Packed COMP)", "Base Color, Packed COMP, and Normal"),
            ("unity_urp_metallic", "Unity URP (Metallic Standard)", "Base Color, Metallic+Smoothness, AO, and Normal"),
            ("unity_hdrp_maskmap", "Unity MaskMap (HDRP / Custom URP)", "Base Color, Packed MaskMap, and Normal"),
            ("minimal", "Minimal (Base Color Only)", "Minimal single-texture starter rule"),
        ],
        default="standard_pbr_split",
    )

    def invoke(self, context: Any, event: Any) -> set[Any]:
        wm = getattr(context, "window_manager", None) if context else None
        if not bpy or wm is None:
            return {"CANCELLED"}
        return wm.invoke_props_dialog(self, width=340)

    def draw(self, context: Any) -> None:
        if bpy and self.layout:
            col = self.layout.column(align=True)
            col.prop(self, "preset_name", text="Name")
            col.separator()
            col.prop(self, "template_type", text="Template")

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        props = _resolve_pbr_props(context)
        try:
            new_id = PBRImportPresetManager.create_new_preset(name=self.preset_name, template_id=self.template_type)
            if props is not None and hasattr(props, "pbr_import_preset"):
                preset_data = PBRImportPresetManager.get_preset(new_id)
                assign_or_defer_enum(
                    bpy,
                    lambda p_obj=props, nid=new_id, pdata=preset_data: _apply_preset_and_sync(
                        p_obj, "IMPORT", nid, pdata
                    ),
                    first_interval=0.005,
                    label="pbr_import_preset assignment",
                    logger_inst=logger,
                )
            PBRImportPresetManager.set_last_active_preset(new_id)
        except (OmniMeshError, OSError, ValueError) as exc:
            logger.error("Failed creating import preset: %s", exc, exc_info=True)
            safe_report(self, {"ERROR"}, f"Could not create preset: {exc}")
            return {"CANCELLED"}
        safe_report(self, {"INFO"}, f"Created import preset '{self.preset_name}'.")
        return {"FINISHED"}


class LOD_OT_rename_import_preset(Operator):
    """Rename the active custom PBR import preset."""

    bl_idname = "omnimesh.rename_import_preset"
    bl_label = "Rename Import Preset"
    bl_description = "Renames the active custom import preset file and display metadata"
    bl_options = {"REGISTER", "UNDO"}

    new_name: StringProperty(name="New Name", description="New name for the custom preset", default="")

    def invoke(self, context: Any, event: Any) -> set[Any]:
        wm = getattr(context, "window_manager", None) if context else None
        if not bpy or wm is None:
            return {"CANCELLED"}
        props = _resolve_pbr_props(context)
        preset_id = (props.pbr_import_preset if props is not None else "") or DEFAULT_PRESET_ID
        if PBRImportPresetManager.is_builtin(preset_id):
            safe_report(self, {"ERROR"}, "Built-in factory presets cannot be renamed. Duplicate it first.")
            return {"CANCELLED"}
        self.new_name = PBRImportPresetManager.get_preset(preset_id).get("name", preset_id)
        return wm.invoke_props_dialog(self, width=300)

    def draw(self, context: Any) -> None:
        if bpy and self.layout:
            self.layout.prop(self, "new_name", text="Name")

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        props = _resolve_pbr_props(context)
        old_id = (props.pbr_import_preset if props is not None else "") or DEFAULT_PRESET_ID
        if PBRImportPresetManager.is_builtin(old_id):
            safe_report(self, {"ERROR"}, "Cannot rename built-in factory presets.")
            return {"CANCELLED"}
        clean_name = self.new_name.strip()
        if not clean_name:
            safe_report(self, {"ERROR"}, "Preset name cannot be empty.")
            return {"CANCELLED"}
        try:
            new_id = PBRImportPresetManager.rename_custom_preset(old_id, clean_name)
            _assign_preset_field_guarded(props, "pbr_import_preset", new_id)
            PBRImportPresetManager.set_last_active_preset(new_id)
        except (OmniMeshError, OSError, ValueError) as exc:
            logger.error("Failed renaming preset '%s': %s", old_id, exc, exc_info=True)
            safe_report(self, {"ERROR"}, f"Rename failed: {exc}")
            return {"CANCELLED"}
        safe_report(self, {"INFO"}, f"Renamed preset to '{clean_name}'.")
        return {"FINISHED"}


class LOD_OT_create_export_preset(Operator):
    """Create a new custom PBR export preset from a starter template."""

    bl_idname = "omnimesh.create_export_preset"
    bl_label = "New Export Preset"
    bl_description = "Creates a new custom PBR export preset profile"
    bl_options = {"REGISTER", "UNDO"}

    preset_name: StringProperty(name="Preset Name", default="Custom Export Preset")
    template_type: EnumProperty(
        name="Starter Template",
        items=[
            ("unreal_engine_5", "Unreal Engine 5 (Packed ORM)", "UE5 Base Color, Packed ORM, and DirectX Normal"),
            (
                "unity_urp_metallic",
                "Unity URP (Metallic Standard)",
                "Unity URP Base Color, Metallic+Smoothness, AO, and OpenGL Normal",
            ),
            (
                "unity_hdrp_maskmap",
                "Unity MaskMap (HDRP / Custom URP)",
                "Unity MaskMap Base Color, MaskMap, and OpenGL Normal",
            ),
            ("msfs_2024_comp", "MSFS 2024 (Packed COMP)", "MSFS 2024 Base Color, COMP, and DirectX Normal"),
            ("standard_pbr_split", "Standard PBR (Split Maps)", "Discrete sRGB/Non-Color export maps"),
            ("minimal", "Minimal (Base Color Only)", "Minimal single-texture export preset"),
        ],
        default="unreal_engine_5",
    )

    def invoke(self, context: Any, event: Any) -> set[Any]:
        wm = getattr(context, "window_manager", None) if context else None
        if not bpy or wm is None:
            return {"CANCELLED"}
        return wm.invoke_props_dialog(self, width=340)

    def draw(self, context: Any) -> None:
        if bpy and self.layout:
            col = self.layout.column(align=True)
            col.prop(self, "preset_name", text="Name")
            col.separator()
            col.prop(self, "template_type", text="Template")

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        props = _resolve_pbr_props(context)
        try:
            new_id = PBRExportPresetManager.create_new_preset(name=self.preset_name, template_id=self.template_type)
            if props is not None:
                preset_data = PBRExportPresetManager.get_preset(new_id)
                assign_or_defer_enum(
                    bpy,
                    lambda p_obj=props, nid=new_id, pdata=preset_data: _apply_preset_and_sync(
                        p_obj, "EXPORT", nid, pdata
                    ),
                    first_interval=0.005,
                    label="pbr_export_preset assignment",
                    logger_inst=logger,
                )
            PBRExportPresetManager.set_last_active_preset(new_id)
        except (OmniMeshError, OSError, ValueError) as exc:
            logger.error("Failed creating export preset: %s", exc, exc_info=True)
            safe_report(self, {"ERROR"}, f"Could not create preset: {exc}")
            return {"CANCELLED"}
        safe_report(self, {"INFO"}, f"Created export preset '{self.preset_name}'.")
        return {"FINISHED"}


class LOD_OT_rename_export_preset(Operator):
    """Rename the active custom PBR export preset."""

    bl_idname = "omnimesh.rename_export_preset"
    bl_label = "Rename Export Preset"
    bl_description = "Renames the active custom export preset file and display metadata"
    bl_options = {"REGISTER", "UNDO"}

    new_name: StringProperty(name="New Name", description="New name for the custom export preset", default="")

    def invoke(self, context: Any, event: Any) -> set[Any]:
        wm = getattr(context, "window_manager", None) if context else None
        if not bpy or wm is None:
            return {"CANCELLED"}
        props = _resolve_pbr_props(context)
        preset_id = (props.pbr_export_preset if props is not None else "") or DEFAULT_PRESET_ID
        if PBRExportPresetManager.is_builtin(preset_id):
            safe_report(self, {"ERROR"}, "Built-in factory presets cannot be renamed. Duplicate it first.")
            return {"CANCELLED"}
        self.new_name = PBRExportPresetManager.get_preset(preset_id).get("name", preset_id)
        return wm.invoke_props_dialog(self, width=300)

    def draw(self, context: Any) -> None:
        if bpy and self.layout:
            self.layout.prop(self, "new_name", text="Name")

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        props = _resolve_pbr_props(context)
        old_id = (props.pbr_export_preset if props is not None else "") or DEFAULT_PRESET_ID
        if PBRExportPresetManager.is_builtin(old_id):
            safe_report(self, {"ERROR"}, "Cannot rename built-in factory presets.")
            return {"CANCELLED"}
        clean_name = self.new_name.strip()
        if not clean_name:
            safe_report(self, {"ERROR"}, "Preset name cannot be empty.")
            return {"CANCELLED"}
        try:
            new_id = PBRExportPresetManager.rename_custom_preset(old_id, clean_name)
            _assign_preset_field_guarded(props, "pbr_export_preset", new_id)
            PBRExportPresetManager.set_last_active_preset(new_id)
        except (OmniMeshError, OSError, ValueError) as exc:
            logger.error("Failed renaming export preset '%s': %s", old_id, exc, exc_info=True)
            safe_report(self, {"ERROR"}, f"Rename failed: {exc}")
            return {"CANCELLED"}
        safe_report(self, {"INFO"}, f"Renamed export preset to '{clean_name}'.")
        return {"FINISHED"}


class LOD_OT_duplicate_preset(Operator):
    """Create an editable custom copy of the active preset."""

    bl_idname = "omnimesh.duplicate_preset"
    bl_label = "Duplicate Preset"
    bl_description = "Clones the active preset into a new editable custom user preset"
    bl_options = {"REGISTER", "UNDO"}

    preset_type: EnumProperty(
        name="Preset Type",
        items=[
            ("EXPORT", "Export Preset", "Duplicate active export preset"),
            ("IMPORT", "Import Preset", "Duplicate active import preset"),
            ("LOD", "LOD Preset", "Duplicate active LOD preset"),
        ],
        default="EXPORT",
    )
    new_name: StringProperty(name="Preset Name", description="Name for the duplicated preset", default="")

    def invoke(self, context: Any, event: Any) -> set[Any]:
        wm = getattr(context, "window_manager", None) if context else None
        if not bpy or wm is None:
            return {"CANCELLED"}
        props = _resolve_pbr_props(context)
        mgr, source_id = _resolve_preset_manager_and_id(props, self.preset_type)
        preset = mgr.get_preset(source_id)
        self.new_name = f"{preset.get('name', source_id)} (Copy)"
        return wm.invoke_props_dialog(self, width=300)

    def draw(self, context: Any) -> None:
        if bpy and self.layout:
            self.layout.prop(self, "new_name", text="Name")

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        targets = _collect_target_props(context)
        props = targets[0] if targets else None
        mgr, source_id = _resolve_preset_manager_and_id(props, self.preset_type)
        try:
            new_id = mgr.duplicate_preset(source_id, self.new_name)
            preset_data = mgr.get_preset(new_id)
            for p in targets:
                assign_or_defer_enum(
                    bpy,
                    lambda p_obj=p, ptype=self.preset_type, nid=new_id, pdata=preset_data: _apply_preset_and_sync(
                        p_obj, ptype, nid, pdata
                    ),
                    first_interval=0.005,
                    label="duplicate preset assignment",
                    logger_inst=logger,
                )
            mgr.set_last_active_preset(new_id)
        except (OmniMeshError, OSError, ValueError) as exc:
            logger.error("Failed to duplicate preset '%s': %s", source_id, exc, exc_info=True)
            safe_report(self, {"ERROR"}, f"Duplicate failed: {exc}")
            return {"CANCELLED"}
        safe_report(self, {"INFO"}, f"Created custom preset '{self.new_name}'.")
        return {"FINISHED"}


class LOD_OT_save_import_preset(Operator):
    """Save active import configuration into the custom preset on disk."""

    bl_idname = "omnimesh.save_import_preset"
    bl_label = "Save Import Preset"
    bl_description = "Persists modified texture map rules and options to the active custom preset file"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: Any) -> set[Any]:
        props = _resolve_pbr_props(context)
        preset_id = (props.pbr_import_preset if props is not None else "") or DEFAULT_PRESET_ID
        if PBRImportPresetManager.is_builtin(preset_id):
            safe_report(self, {"ERROR"}, "Cannot overwrite built-in factory preset. Click 'Duplicate' first.")
            return {"CANCELLED"}
        try:
            sync_maps_to_preset(props)
            preset = PBRImportPresetManager.get_preset(preset_id)
        except (OmniMeshError, OSError, ValueError) as exc:
            logger.error("Failed to save custom import preset '%s': %s", preset_id, exc, exc_info=True)
            safe_report(self, {"ERROR"}, f"Save failed: {exc}")
            return {"CANCELLED"}
        safe_report(self, {"INFO"}, f"Saved import preset '{preset.get('name', preset_id)}'.")
        return {"FINISHED"}


class LOD_OT_save_export_preset(Operator):
    """Save modified export configuration into the active custom preset."""

    bl_idname = "omnimesh.save_export_preset"
    bl_label = "Save Export Preset"
    bl_description = "Saves target engine, channel strategy, and naming settings to the active custom preset"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: Any) -> set[Any]:
        props = _resolve_pbr_props(context)
        if props is None:
            return {"CANCELLED"}
        preset_id = props.pbr_export_preset or DEFAULT_PRESET_ID
        if PBRExportPresetManager.is_builtin(preset_id):
            safe_report(self, {"ERROR"}, "Cannot overwrite built-in factory preset. Click 'Duplicate' first.")
            return {"CANCELLED"}
        try:
            pdata = copy.deepcopy(PBRExportPresetManager.get_preset(preset_id))
            pdata["target_engine"] = props.target_engine
            pdata["strategy"] = props.pbr_export_texture_strategy
            pdata["bit_depth"] = int(props.pbr_export_bit_depth)
            pdata["naming_pattern"] = props.pbr_export_naming_pattern
            PBRExportPresetManager.save_custom_preset(pdata, custom_id=preset_id)
        except (OmniMeshError, OSError, ValueError) as exc:
            logger.error("Failed to save custom preset '%s': %s", preset_id, exc, exc_info=True)
            safe_report(self, {"ERROR"}, f"Save failed: {exc}")
            return {"CANCELLED"}
        safe_report(self, {"INFO"}, f"Saved settings to custom preset '{pdata.get('name', preset_id)}'.")
        return {"FINISHED"}


class LOD_OT_open_presets_directory(Operator):
    """Open the user presets directory in the operating system file manager."""

    bl_idname = "omnimesh.open_presets_directory"
    bl_label = "Open Presets Folder"
    bl_description = "Opens the custom preset folder in the operating system file manager"
    bl_options = {"REGISTER"}

    category: EnumProperty(
        name="Category",
        items=[
            ("IMPORTER", "Importer", "Open importer presets folder"),
            ("EXPORTER", "Exporter", "Open exporter presets folder"),
        ],
        default="IMPORTER",
    )

    def execute(self, context: Any) -> set[Any]:
        target_dir = str(
            PBRImportPresetManager.get_user_dir()
            if self.category == "IMPORTER"
            else PBRExportPresetManager.get_user_dir()
        )
        try:
            os.makedirs(target_dir, exist_ok=True)
            if sys.platform == "win32":
                os.startfile(target_dir)  # noqa: S606
            elif sys.platform == "darwin":
                subprocess.Popen(["open", target_dir], start_new_session=True)  # noqa: S603, S607
            else:
                subprocess.Popen(["xdg-open", target_dir], start_new_session=True)  # noqa: S603, S607
        except OSError as exc:
            logger.error("Failed to open presets directory: %s", exc)
            safe_report(self, {"ERROR"}, f"Could not open directory: {exc}")
            return {"CANCELLED"}
        safe_report(self, {"INFO"}, f"Opened presets folder: {target_dir}")
        return {"FINISHED"}


class LOD_OT_delete_import_preset(Operator):
    """Permanently delete active custom import preset with confirmation."""

    bl_idname = "omnimesh.delete_import_preset"
    bl_label = "Delete Custom Preset"
    bl_description = "Deletes the active custom import preset file and resets to factory default"
    bl_options = {"REGISTER", "UNDO"}

    def invoke(self, context: Any, event: Any) -> set[Any]:
        wm = getattr(context, "window_manager", None) if context else None
        if not bpy or wm is None:
            return {"CANCELLED"}
        props = _resolve_pbr_props(context)
        preset_id = (props.pbr_import_preset if props is not None else "") or DEFAULT_PRESET_ID
        if PBRImportPresetManager.is_builtin(preset_id):
            safe_report(self, {"ERROR"}, "Cannot delete built-in factory presets.")
            return {"CANCELLED"}
        return wm.invoke_confirm(self, event)

    def execute(self, context: Any) -> set[Any]:
        return _delete_custom_pbr_preset(
            self,
            context,
            attr="pbr_import_preset",
            manager=PBRImportPresetManager,
            fallback_id=PBRImportPresetManager.DEFAULT_PRESET_ID,
            sync_fn=sync_maps_from_preset,
            map_guard_cls=MapSyncGuard,
        )


class LOD_OT_delete_export_preset(Operator):
    """Permanently delete active custom export preset and cleanly sanitize scene properties."""

    bl_idname = "omnimesh.delete_export_preset"
    bl_label = "Delete Custom Preset"
    bl_description = "Deletes the active custom export preset file and resets to factory default"
    bl_options = {"REGISTER", "UNDO"}

    def invoke(self, context: Any, event: Any) -> set[Any]:
        wm = getattr(context, "window_manager", None) if context else None
        if not bpy or wm is None:
            return {"CANCELLED"}
        props = _resolve_pbr_props(context)
        preset_id = (props.pbr_export_preset if props is not None else "") or DEFAULT_PRESET_ID
        if PBRExportPresetManager.is_builtin(preset_id):
            safe_report(self, {"ERROR"}, "Cannot delete built-in factory presets.")
            return {"CANCELLED"}
        return wm.invoke_confirm(self, event)

    def execute(self, context: Any) -> set[Any]:
        props = _resolve_pbr_props(context)
        engine = props.target_engine if props is not None else "UE5"
        fallback_id = ENGINE_TO_FACTORY_PRESET.get(engine, DEFAULT_PRESET_ID)
        return _delete_custom_pbr_preset(
            self,
            context,
            attr="pbr_export_preset",
            manager=PBRExportPresetManager,
            fallback_id=fallback_id,
            sync_fn=sync_export_maps_from_preset,
            map_guard_cls=ExportMapSyncGuard,
        )


PBR_PRESET_OPERATOR_CLASSES = (
    *PBR_MAP_OPERATOR_CLASSES,
    LOD_OT_reload_pbr_presets,
    LOD_OT_reset_pbr_preset,
    LOD_OT_create_import_preset,
    LOD_OT_rename_import_preset,
    LOD_OT_create_export_preset,
    LOD_OT_rename_export_preset,
    LOD_OT_duplicate_preset,
    LOD_OT_save_import_preset,
    LOD_OT_save_export_preset,
    LOD_OT_delete_import_preset,
    LOD_OT_delete_export_preset,
    LOD_OT_open_presets_directory,
)

__all__ = [
    "PBR_PRESET_OPERATOR_CLASSES",
    "LOD_OT_reload_pbr_presets",
    "LOD_OT_reset_pbr_preset",
    "LOD_OT_create_import_preset",
    "LOD_OT_rename_import_preset",
    "LOD_OT_create_export_preset",
    "LOD_OT_rename_export_preset",
    "LOD_OT_duplicate_preset",
    "LOD_OT_save_import_preset",
    "LOD_OT_save_export_preset",
    "LOD_OT_delete_import_preset",
    "LOD_OT_delete_export_preset",
    "LOD_OT_open_presets_directory",
    "LOD_OT_init_preset_maps",
    "LOD_OT_add_preset_map",
    "LOD_OT_add_map_template",
    "LOD_OT_delete_preset_map",
    "LOD_OT_move_preset_map",
    "LOD_OT_add_export_preset_map",
    "LOD_OT_add_export_map_template",
    "LOD_OT_delete_export_preset_map",
    "LOD_OT_move_export_preset_map",
]
