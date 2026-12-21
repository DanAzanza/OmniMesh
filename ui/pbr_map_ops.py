# pyright: reportInvalidTypeForm=none
"""
OmniMesh PBR Map Rules & Channel Routing Interactive Operators.
Handles adding, templating, removing, and reordering texture map rules in active presets.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Callable

try:
    from ..core.exceptions import OmniMeshError
    from ..core.pbr_map_templates import MAP_TEMPLATE_DEFINITIONS, TEMPLATE_ITEMS
    from ..core.pbr_presets import (
        DEFAULT_PRESET_ID,
        PBRExportPresetManager,
        PBRImportPresetManager,
    )
    from .properties import (
        ExportMapSyncGuard,
        MapSyncGuard,
        sync_export_maps_from_preset,
        sync_export_maps_to_preset,
        sync_maps_from_preset,
        sync_maps_to_preset,
    )
    from .rna_helpers import mock_prop
    from .utils import resolve_lod_context, safe_report
except (ImportError, ValueError):
    from core.exceptions import OmniMeshError
    from core.pbr_map_templates import MAP_TEMPLATE_DEFINITIONS, TEMPLATE_ITEMS
    from core.pbr_presets import (
        DEFAULT_PRESET_ID,
        PBRExportPresetManager,
        PBRImportPresetManager,
    )
    from ui.properties import (
        ExportMapSyncGuard,
        MapSyncGuard,
        sync_export_maps_from_preset,
        sync_export_maps_to_preset,
        sync_maps_from_preset,
        sync_maps_to_preset,
    )
    from ui.rna_helpers import mock_prop
    from ui.utils import resolve_lod_context, safe_report

if TYPE_CHECKING:
    import bpy
    from bpy.props import EnumProperty
    from bpy.types import Operator
else:
    try:
        import bpy
        from bpy.props import EnumProperty
        from bpy.types import Operator
    except ImportError:
        bpy = None
        Operator = object
        EnumProperty = mock_prop

logger = logging.getLogger(__name__)


def _resolve_map_props(context: Any) -> Any | None:
    if not context:
        return None
    scene = getattr(context, "scene", None)
    props = getattr(scene, "lod_tool", None) if scene is not None else None
    if props is not None:
        return props
    props, _, _ = resolve_lod_context(context)
    return props


def _generate_unique_map_id(maps: Any, base_id: str) -> str:
    """Returns base_id or base_id_N so map rules never collide on duplicate additions."""
    existing = {str(getattr(m, "map_id", "")) for m in maps}
    if base_id not in existing:
        return base_id
    idx = 2
    while f"{base_id}_{idx}" in existing:
        idx += 1
    return f"{base_id}_{idx}"


def _populate_template_item(item: Any, maps: Any, t_data: dict[str, Any], *, is_export: bool) -> None:
    """Copies template fields onto an import or export map rule item."""
    item.map_id = _generate_unique_map_id(maps, str(t_data["map_id"]))
    item.name = t_data["name"]
    if is_export:
        item.export = True
        item.export_suffix = t_data["suffixes"].split(",")[0].strip()
    else:
        item.suffixes_str = t_data["suffixes"]
    item.color_space = t_data["color_space"]
    item.is_normal_map = t_data["is_normal_map"]
    item.normal_format = t_data["normal_format"]
    item.is_packed = t_data["is_packed"]
    if not item.is_packed:
        item.target_rgb = t_data.get("target_rgb", "Base Color")
        item.invert_rgb = t_data.get("invert_rgb", False)
        item.target_a = t_data.get("target_a", "NONE")
        item.invert_a = t_data.get("invert_a", False)
        return
    for ch in ("r", "g", "b", "a"):
        setattr(item, f"target_{ch}", t_data.get(f"target_{ch}", "NONE"))
        setattr(item, f"invert_{ch}", t_data.get(f"invert_{ch}", False))


def _reindex_priorities(maps: Any) -> None:
    for i, m in enumerate(maps):
        m.priority = (i + 1) * 10


def _sync_maps_safe(op: Any, props: Any, sync_fn: Callable[[Any], Any]) -> bool:
    """Persists updated map rules to disk, reporting actionable errors on failure."""
    try:
        sync_fn(props)
        return True
    except (OmniMeshError, OSError, ValueError) as exc:
        logger.error("Failed persisting PBR map rules: %s", exc)
        safe_report(op, {"ERROR"}, f"Could not save map rule changes: {exc}")
        return False


def _ensure_custom_preset(op: Any, preset_id: str, manager: Any) -> bool:
    if manager.is_builtin(preset_id):
        safe_report(op, {"WARNING"}, "Built-in presets are read-only. Duplicate to edit.")
        return False
    return True


def _invoke_template_dialog(op: Any, context: Any, *, preset_attr: str, manager: Any) -> set[Any]:
    if not bpy or not context:
        return {"CANCELLED"}
    wm = getattr(context, "window_manager", None)
    if wm is None:
        return {"CANCELLED"}
    props = _resolve_map_props(context)
    if props is None:
        return {"CANCELLED"}
    preset_id = getattr(props, preset_attr, "") or DEFAULT_PRESET_ID
    if not _ensure_custom_preset(op, preset_id, manager):
        return {"CANCELLED"}
    return wm.invoke_props_dialog(op, width=320)


class LOD_OT_init_preset_maps(Operator):
    """Initializes active PBR preset maps from built-in or custom definition."""

    bl_idname = "omnimesh.init_preset_maps"
    bl_label = "Initialize Preset Maps"
    bl_description = "Synchronizes active preset maps for texture import and export"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: Any) -> set[Any]:
        props = _resolve_map_props(context)
        if props is None:
            return {"CANCELLED"}
        imp_id = props.pbr_import_preset or DEFAULT_PRESET_ID
        exp_id = props.pbr_export_preset or DEFAULT_PRESET_ID
        try:
            sync_maps_from_preset(props, PBRImportPresetManager.get_preset(imp_id))
            sync_export_maps_from_preset(props, PBRExportPresetManager.get_preset(exp_id))
        except (OmniMeshError, OSError, ValueError) as exc:
            safe_report(self, {"ERROR"}, f"Could not initialize preset maps: {exc}")
            return {"CANCELLED"}
        safe_report(self, {"INFO"}, "Initialized active preset maps.")
        return {"FINISHED"}


class LOD_OT_add_preset_map(Operator):
    """Add a new custom texture map rule to the active import preset."""

    bl_idname = "omnimesh.add_preset_map"
    bl_label = "Add Custom Map"
    bl_description = "Adds a new texture map rule to the active preset"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: Any) -> set[Any]:
        props = _resolve_map_props(context)
        if props is None or getattr(props, "pbr_active_maps", None) is None:
            return {"CANCELLED"}
        preset_id = props.pbr_import_preset or DEFAULT_PRESET_ID
        if not _ensure_custom_preset(self, preset_id, PBRImportPresetManager):
            return {"CANCELLED"}

        maps = props.pbr_active_maps
        idx = len(maps) + 1
        with MapSyncGuard():
            item = maps.add()
            item.map_id = _generate_unique_map_id(maps, f"custom_map_{idx}")
            item.name = f"Custom Map {idx}"
            item.suffixes_str = f"_Map{idx}"
            item.color_space = "Non-Color"
            item.is_normal_map = False
            item.is_packed = False
            item.target_rgb = "Base Color"
            item.invert_rgb = False
            props.pbr_active_map_index = len(maps) - 1
            _reindex_priorities(maps)

        if not _sync_maps_safe(self, props, sync_maps_to_preset):
            return {"CANCELLED"}
        safe_report(self, {"INFO"}, f"Added map '{item.name}'.")
        return {"FINISHED"}


class LOD_OT_add_map_template(Operator):
    """Add a standard PBR texture map rule preconfigured with industry-standard suffixes and channels."""

    bl_idname = "omnimesh.add_map_template"
    bl_label = "Add Standard PBR Map"
    bl_description = "Adds a standard PBR texture map with preconfigured suffixes, color space, and socket routing"
    bl_options = {"REGISTER", "UNDO"}

    template_type: EnumProperty(name="Texture Type", items=TEMPLATE_ITEMS, default="BASE_COLOR")

    def invoke(self, context: Any, event: Any) -> set[Any]:
        return _invoke_template_dialog(self, context, preset_attr="pbr_import_preset", manager=PBRImportPresetManager)

    def draw(self, context: Any) -> None:
        if bpy and self.layout:
            self.layout.prop(self, "template_type", text="Map Type")

    def execute(self, context: Any) -> set[Any]:
        props = _resolve_map_props(context)
        if props is None or getattr(props, "pbr_active_maps", None) is None:
            return {"CANCELLED"}
        preset_id = props.pbr_import_preset or DEFAULT_PRESET_ID
        if not _ensure_custom_preset(self, preset_id, PBRImportPresetManager):
            return {"CANCELLED"}
        t_data = MAP_TEMPLATE_DEFINITIONS.get(self.template_type)
        if t_data is None:
            return {"CANCELLED"}

        maps = props.pbr_active_maps
        with MapSyncGuard():
            item = maps.add()
            _populate_template_item(item, maps, t_data, is_export=False)
            props.pbr_active_map_index = len(maps) - 1
            _reindex_priorities(maps)

        if not _sync_maps_safe(self, props, sync_maps_to_preset):
            return {"CANCELLED"}
        safe_report(self, {"INFO"}, f"Added PBR map rule '{item.name}'.")
        return {"FINISHED"}


class LOD_OT_delete_preset_map(Operator):
    """Delete the selected texture map rule from the active import preset."""

    bl_idname = "omnimesh.delete_preset_map"
    bl_label = "Delete Map Definition"
    bl_description = "Removes the selected texture map rule from the active preset"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: Any) -> set[Any]:
        props = _resolve_map_props(context)
        if props is None or getattr(props, "pbr_active_maps", None) is None:
            return {"CANCELLED"}
        preset_id = props.pbr_import_preset or DEFAULT_PRESET_ID
        if not _ensure_custom_preset(self, preset_id, PBRImportPresetManager):
            return {"CANCELLED"}

        maps = props.pbr_active_maps
        count = len(maps)
        if count <= 1:
            safe_report(self, {"WARNING"}, "A preset must contain at least one texture map.")
            return {"CANCELLED"}
        idx = props.pbr_active_map_index
        if idx < 0 or idx >= count:
            return {"CANCELLED"}

        deleted_name = maps[idx].name
        with MapSyncGuard():
            maps.remove(idx)
            props.pbr_active_map_index = max(0, min(idx, len(maps) - 1))
            _reindex_priorities(maps)

        if not _sync_maps_safe(self, props, sync_maps_to_preset):
            return {"CANCELLED"}
        safe_report(self, {"INFO"}, f"Deleted map '{deleted_name}'.")
        return {"FINISHED"}


class LOD_OT_move_preset_map(Operator):
    """Move texture map rule up or down in the evaluation sequence."""

    bl_idname = "omnimesh.move_preset_map"
    bl_label = "Move Map Rule"
    bl_description = "Moves selected map rule up or down, automatically synchronizing classifier priority"
    bl_options = {"REGISTER", "UNDO"}

    direction: EnumProperty(
        name="Direction",
        items=[("UP", "Up", "Move rule earlier in priority"), ("DOWN", "Down", "Move rule later in priority")],
        default="UP",
    )

    def execute(self, context: Any) -> set[Any]:
        props = _resolve_map_props(context)
        if props is None or getattr(props, "pbr_active_maps", None) is None:
            return {"CANCELLED"}
        preset_id = props.pbr_import_preset or DEFAULT_PRESET_ID
        if not _ensure_custom_preset(self, preset_id, PBRImportPresetManager):
            return {"CANCELLED"}

        maps = props.pbr_active_maps
        count = len(maps)
        idx = props.pbr_active_map_index
        if idx < 0 or idx >= count:
            return {"CANCELLED"}
        target_idx = idx - 1 if self.direction == "UP" else idx + 1
        if not (0 <= target_idx < count):
            return {"CANCELLED"}

        with MapSyncGuard():
            maps.move(idx, target_idx)
            props.pbr_active_map_index = target_idx
            _reindex_priorities(maps)

        if not _sync_maps_safe(self, props, sync_maps_to_preset):
            return {"CANCELLED"}
        return {"FINISHED"}


class LOD_OT_add_export_preset_map(Operator):
    """Add a new texture map rule to the active export preset."""

    bl_idname = "omnimesh.add_export_preset_map"
    bl_label = "Add Export Map Definition"
    bl_description = "Adds a new texture map rule to the active export preset"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: Any) -> set[Any]:
        props = _resolve_map_props(context)
        if props is None or getattr(props, "pbr_export_active_maps", None) is None:
            return {"CANCELLED"}
        preset_id = props.pbr_export_preset or DEFAULT_PRESET_ID
        if not _ensure_custom_preset(self, preset_id, PBRExportPresetManager):
            return {"CANCELLED"}

        maps = props.pbr_export_active_maps
        idx = len(maps) + 1
        with ExportMapSyncGuard():
            item = maps.add()
            item.map_id = _generate_unique_map_id(maps, f"custom_map_{idx}")
            item.name = f"Custom Map {idx}"
            item.export = True
            item.export_suffix = f"_Map{idx}"
            item.color_space = "Non-Color"
            item.is_normal_map = False
            item.is_packed = False
            item.target_rgb = "Base Color"
            item.invert_rgb = False
            props.pbr_export_active_map_index = len(maps) - 1

        if not _sync_maps_safe(self, props, sync_export_maps_to_preset):
            return {"CANCELLED"}
        safe_report(self, {"INFO"}, f"Added export map '{item.name}'.")
        return {"FINISHED"}


class LOD_OT_add_export_map_template(Operator):
    """Add a standard PBR export texture map rule preconfigured with suffixes and channels."""

    bl_idname = "omnimesh.add_export_map_template"
    bl_label = "Add Standard Export Map"
    bl_description = "Adds a standard PBR export map with preconfigured suffix, color space, and socket routing"
    bl_options = {"REGISTER", "UNDO"}

    template_type: EnumProperty(name="Texture Type", items=TEMPLATE_ITEMS, default="BASE_COLOR")

    def invoke(self, context: Any, event: Any) -> set[Any]:
        return _invoke_template_dialog(self, context, preset_attr="pbr_export_preset", manager=PBRExportPresetManager)

    def draw(self, context: Any) -> None:
        if bpy and self.layout:
            self.layout.prop(self, "template_type", text="Map Type")

    def execute(self, context: Any) -> set[Any]:
        props = _resolve_map_props(context)
        if props is None or getattr(props, "pbr_export_active_maps", None) is None:
            return {"CANCELLED"}
        preset_id = props.pbr_export_preset or DEFAULT_PRESET_ID
        if not _ensure_custom_preset(self, preset_id, PBRExportPresetManager):
            return {"CANCELLED"}
        t_data = MAP_TEMPLATE_DEFINITIONS.get(self.template_type)
        if t_data is None:
            return {"CANCELLED"}

        maps = props.pbr_export_active_maps
        with ExportMapSyncGuard():
            item = maps.add()
            _populate_template_item(item, maps, t_data, is_export=True)
            props.pbr_export_active_map_index = len(maps) - 1

        if not _sync_maps_safe(self, props, sync_export_maps_to_preset):
            return {"CANCELLED"}
        safe_report(self, {"INFO"}, f"Added export map rule '{item.name}'.")
        return {"FINISHED"}


class LOD_OT_delete_export_preset_map(Operator):
    """Delete the selected texture map rule from the active export preset."""

    bl_idname = "omnimesh.delete_export_preset_map"
    bl_label = "Delete Export Map Definition"
    bl_description = "Removes the selected texture map rule from the active export preset"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: Any) -> set[Any]:
        props = _resolve_map_props(context)
        if props is None or getattr(props, "pbr_export_active_maps", None) is None:
            return {"CANCELLED"}
        preset_id = props.pbr_export_preset or DEFAULT_PRESET_ID
        if not _ensure_custom_preset(self, preset_id, PBRExportPresetManager):
            return {"CANCELLED"}

        maps = props.pbr_export_active_maps
        count = len(maps)
        if count <= 1:
            safe_report(self, {"WARNING"}, "An export preset must contain at least one texture map.")
            return {"CANCELLED"}
        idx = props.pbr_export_active_map_index
        if idx < 0 or idx >= count:
            return {"CANCELLED"}

        deleted_name = maps[idx].name
        with ExportMapSyncGuard():
            maps.remove(idx)
            props.pbr_export_active_map_index = max(0, min(idx, len(maps) - 1))

        if not _sync_maps_safe(self, props, sync_export_maps_to_preset):
            return {"CANCELLED"}
        safe_report(self, {"INFO"}, f"Deleted export map '{deleted_name}'.")
        return {"FINISHED"}


class LOD_OT_move_export_preset_map(Operator):
    """Move export texture map rule up or down in the export list."""

    bl_idname = "omnimesh.move_export_preset_map"
    bl_label = "Move Export Map Rule"
    bl_description = "Moves selected export map rule up or down"
    bl_options = {"REGISTER", "UNDO"}

    direction: EnumProperty(
        name="Direction",
        items=[("UP", "Up", "Move rule earlier"), ("DOWN", "Down", "Move rule later")],
        default="UP",
    )

    def execute(self, context: Any) -> set[Any]:
        props = _resolve_map_props(context)
        if props is None or getattr(props, "pbr_export_active_maps", None) is None:
            return {"CANCELLED"}
        preset_id = props.pbr_export_preset or DEFAULT_PRESET_ID
        if not _ensure_custom_preset(self, preset_id, PBRExportPresetManager):
            return {"CANCELLED"}

        maps = props.pbr_export_active_maps
        count = len(maps)
        idx = props.pbr_export_active_map_index
        if idx < 0 or idx >= count:
            return {"CANCELLED"}
        target_idx = idx - 1 if self.direction == "UP" else idx + 1
        if not (0 <= target_idx < count):
            return {"CANCELLED"}

        with ExportMapSyncGuard():
            maps.move(idx, target_idx)
            props.pbr_export_active_map_index = target_idx

        if not _sync_maps_safe(self, props, sync_export_maps_to_preset):
            return {"CANCELLED"}
        return {"FINISHED"}


PBR_MAP_OPERATOR_CLASSES = (
    LOD_OT_init_preset_maps,
    LOD_OT_add_preset_map,
    LOD_OT_add_map_template,
    LOD_OT_delete_preset_map,
    LOD_OT_move_preset_map,
    LOD_OT_add_export_preset_map,
    LOD_OT_add_export_map_template,
    LOD_OT_delete_export_preset_map,
    LOD_OT_move_export_preset_map,
)

__all__ = [
    "PBR_MAP_OPERATOR_CLASSES",
    "LOD_OT_init_preset_maps",
    "LOD_OT_add_preset_map",
    "LOD_OT_add_map_template",
    "LOD_OT_delete_preset_map",
    "LOD_OT_move_preset_map",
    "LOD_OT_add_export_preset_map",
    "LOD_OT_add_export_map_template",
    "LOD_OT_delete_export_preset_map",
    "LOD_OT_move_export_preset_map",
    "MAP_TEMPLATE_DEFINITIONS",
    "TEMPLATE_ITEMS",
]
