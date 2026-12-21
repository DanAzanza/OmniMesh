# pyright: reportInvalidTypeForm=none
"""
OmniMesh Interaction Volume Operators.
Exposes operators to spawn non-blocking clickspots and interaction triggers in Blender.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import bpy
    from bpy.types import Operator
else:
    try:
        import bpy
        from bpy.types import Operator
    except ImportError:
        bpy = None
        Operator = object

try:
    from ..core.exceptions import OmniMeshError
    from ..core.interaction_volumes import create_interaction_volume
    from .rna_helpers import register_classes, unregister_classes
    from .utils import resolve_asset_base_name, resolve_blend_data, resolve_effective_asset_name, safe_report
except (ImportError, ValueError):
    from core.exceptions import OmniMeshError
    from core.interaction_volumes import create_interaction_volume
    from ui.rna_helpers import register_classes, unregister_classes
    from ui.utils import resolve_asset_base_name, resolve_blend_data, resolve_effective_asset_name, safe_report


class OMNIMESH_OT_add_interaction_volume(Operator):
    """Spawns a non-blocking interaction trigger volume / clickspot into {AssetName}_Interactions."""

    bl_idname = "omnimesh.add_interaction_volume"
    bl_label = "Add Clickspot / Trigger"
    bl_description = (
        "Creates a non-blocking interaction volume (Box, Sphere, Cylinder) in {AssetName}_Interactions "
        "configured for MSFS MouseRects, UE5 Overlap, and Unity Triggers"
    )
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: Any) -> bool:
        return bool(bpy and context and getattr(context, "scene", None) is not None)

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}

        scene = getattr(context, "scene", None)
        props = getattr(scene, "lod_tool", None) if scene is not None else None
        interact_props = getattr(props, "interaction", None) if props is not None else None
        active_obj = getattr(context, "active_object", None)
        active_is_mesh = active_obj is not None and active_obj.type == "MESH"

        asset_name = resolve_effective_asset_name(context, props)
        if not asset_name or asset_name in ("AUTO", "NONE"):
            asset_name = resolve_asset_base_name(context, [active_obj]) if active_is_mesh else "Asset"

        if interact_props is not None:
            shape = interact_props.shape
            role = interact_props.role
            name = interact_props.volume_name
            size = (interact_props.size_x, interact_props.size_y, interact_props.size_z)
            parent_to_active = bool(interact_props.parent_to_active)
        else:
            shape = "BOX"
            role = "BUTTON"
            name = "Clickspot"
            size = (0.08, 0.08, 0.08)
            parent_to_active = True

        parent_obj = active_obj if (parent_to_active and active_is_mesh) else None
        bdata = resolve_blend_data(context)
        if bdata is None:
            safe_report(self, {"ERROR"}, "BlendData is not available for creating interaction volume.")
            return {"CANCELLED"}

        try:
            vol = create_interaction_volume(
                context=context,
                asset_name=asset_name,
                name=name,
                shape=shape,
                role=role,
                size=size,
                parent_obj=parent_obj,
                blend_data=bdata,
            )
        except (OmniMeshError, ValueError, RuntimeError) as exc:
            safe_report(self, {"ERROR"}, f"Failed creating interaction volume: {exc}")
            return {"CANCELLED"}

        if not vol:
            safe_report(self, {"ERROR"}, "Failed creating interaction volume.")
            return {"CANCELLED"}

        suffix = f" parented to '{parent_obj.name}'." if parent_obj is not None else "."
        safe_report(self, {"INFO"}, f"Created interaction volume '{vol.name}' ({role}, {shape}){suffix}")
        return {"FINISHED"}


INTERACTION_OPERATOR_CLASSES = (OMNIMESH_OT_add_interaction_volume,)


def register() -> None:
    register_classes(bpy, INTERACTION_OPERATOR_CLASSES, logger_inst=logger)


def unregister() -> None:
    unregister_classes(bpy, INTERACTION_OPERATOR_CLASSES, logger_inst=logger)
