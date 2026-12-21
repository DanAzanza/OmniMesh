"""UIList components for OmniMesh LOD tiers with responsive column layout."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import bpy
    from bpy.types import UIList
else:
    try:
        import bpy
        from bpy.types import UIList
    except ImportError:
        bpy = None
        UIList = object

try:
    from .rna_helpers import register_classes, unregister_classes
except (ImportError, ValueError):
    from ui.rna_helpers import register_classes, unregister_classes


def _resolve_map_icon(item: Any) -> str:
    if item.is_normal_map:
        return "SNAP_NORMAL"
    if item.is_packed:
        return "IMAGE_RGB_ALPHA"
    if item.color_space == "sRGB":
        return "COLOR"
    return "IMAGE_DATA"


def _format_suffixes_badge(suffixes_str: str) -> str:
    s_list = [s.strip() for s in suffixes_str.split(",") if s.strip()]
    if not s_list:
        return ""
    if len(s_list) <= 2:
        return f"({', '.join(s_list)})"
    return f"({s_list[0]}, {s_list[1]} (+{len(s_list) - 2}))"


class OMNIMESH_UL_preset_maps(UIList):
    """Interactive list displaying PBR map definitions in the active preset."""

    def draw_item(
        self,
        context: Any,
        layout: Any,
        data: Any,
        item: Any,
        icon: Any,
        active_data: Any,
        active_property: Any,
        index: Any = 0,
        flt_flag: Any = 0,
    ) -> None:
        _ = (context, data, icon, active_data, active_property, index, flt_flag)
        if not item or self.layout_type not in {"DEFAULT", "COMPACT"}:
            return
        row = layout.row(align=True)
        split = row.split(factor=0.55, align=True)
        split.label(text=item.name or "Map", icon=_resolve_map_icon(item))
        split.label(text=_format_suffixes_badge(item.suffixes_str.strip()))


class OMNIMESH_UL_export_preset_maps(UIList):
    """Interactive list displaying PBR map rules in the active export preset."""

    def draw_item(
        self,
        context: Any,
        layout: Any,
        data: Any,
        item: Any,
        icon: Any,
        active_data: Any,
        active_property: Any,
        index: Any = 0,
        flt_flag: Any = 0,
    ) -> None:
        _ = (context, data, icon, active_data, active_property, index, flt_flag)
        if not item or self.layout_type not in {"DEFAULT", "COMPACT"}:
            return
        row = layout.row(align=True)
        split_toggle = row.split(factor=0.12, align=True)
        split_toggle.prop(item, "export", text="")
        split_name = split_toggle.split(factor=0.65, align=True)
        split_name.label(text=item.name or "Map", icon=_resolve_map_icon(item))
        suffix = item.export_suffix.strip()
        split_name.label(text=f"({suffix})" if suffix else "")


class OMNIMESH_UL_preset_tiers(UIList):
    """Interactive list displaying LOD tier curve templates in the active preset."""

    def draw_item(
        self,
        context: Any,
        layout: Any,
        data: Any,
        item: Any,
        icon: Any,
        active_data: Any,
        active_property: Any,
        index: Any = 0,
        flt_flag: Any = 0,
    ) -> None:
        _ = (context, data, icon, active_data, active_property, flt_flag)
        if not item or self.layout_type not in {"DEFAULT", "COMPACT"}:
            return
        row = layout.row(align=True)
        split_name = row.split(factor=0.28, align=True)
        split_name.label(text=item.name or f"LOD{index}", icon="MESH_DATA")
        split_screen = split_name.split(factor=0.50, align=True)
        split_screen.prop(item, "screen_size_pct", text="", slider=True)
        split_screen.prop(item, "target_tris_pct", text="", slider=True)


classes = (
    OMNIMESH_UL_preset_maps,
    OMNIMESH_UL_export_preset_maps,
    OMNIMESH_UL_preset_tiers,
)


def register_lists() -> None:
    register_classes(bpy, classes, logger_inst=logger)


def unregister_lists() -> None:
    unregister_classes(bpy, classes, logger_inst=logger)
