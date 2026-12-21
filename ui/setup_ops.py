# pyright: reportInvalidTypeForm=none
"""
OmniMesh Scene Setup & Asset Initialization Operators.
Architected for Blender 5.0+ & Blender 5.2 LTS.
Features:
- OMNIMESH_OT_initialize_asset: 1-Click interactive setup creating standard collections and routing meshes/armatures.
- Resilient C-RNA enum cache handling and headless CI compatibility.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

try:
    from ..core.exceptions import OmniMeshError
    from ..core.scene_setup import (
        AssetCollectionOptions,
        assign_objects_to_asset_hierarchy,
        configure_game_scene_settings,
        sanitize_asset_name,
        setup_asset_collections,
    )
    from .properties import project_preset_tiers
    from .rna_helpers import assign_enum_property, mock_prop, register_classes, unregister_classes
    from .utils import invalidate_asset_cache, resolve_blend_data, safe_report
except (ImportError, ValueError):
    from core.exceptions import OmniMeshError
    from core.scene_setup import (
        AssetCollectionOptions,
        assign_objects_to_asset_hierarchy,
        configure_game_scene_settings,
        sanitize_asset_name,
        setup_asset_collections,
    )
    from ui.rna_helpers import assign_enum_property, mock_prop, register_classes, unregister_classes
    from ui.utils import invalidate_asset_cache, resolve_blend_data, safe_report

    try:
        from ui.properties import project_preset_tiers
    except (ImportError, ValueError):
        project_preset_tiers = None

if TYPE_CHECKING:
    import bpy
    from bpy.props import BoolProperty, StringProperty
    from bpy.types import Operator
else:
    try:
        import bpy
        from bpy.props import BoolProperty, StringProperty
        from bpy.types import Operator
    except ImportError:
        bpy = None
        Operator = object
        StringProperty = mock_prop
        BoolProperty = mock_prop

logger = logging.getLogger(__name__)


def _find_layer_collection(layer_col: Any, target: Any) -> Any | None:
    """Recursively locates the LayerCollection wrapping target."""
    if layer_col.collection == target:
        return layer_col
    for child in layer_col.children:
        found = _find_layer_collection(child, target)
        if found is not None:
            return found
    return None


def _focus_lod0_layer_collection(context: Any, lod0_col: Any) -> None:
    """Sets active_layer_collection to the newly created LOD0 collection when present."""
    vl = getattr(context, "view_layer", None)
    if vl is None or lod0_col is None or not hasattr(vl, "layer_collection"):
        return
    active_lc = _find_layer_collection(vl.layer_collection, lod0_col)
    if active_lc is None:
        return
    try:
        vl.active_layer_collection = active_lc
    except (AttributeError, RuntimeError, TypeError) as exc:
        logger.debug("Could not set active_layer_collection: %s", exc)


def _sync_initialized_asset_state(context: Any, clean_name: str) -> None:
    """Invalidates cached asset enum items, updates active asset, and projects preset tiers."""
    invalidate_asset_cache()
    scene = getattr(context, "scene", None)
    props = getattr(scene, "lod_tool", None) if scene is not None else None
    if props is None:
        return
    try:
        props.export_base_name = clean_name
    except (AttributeError, TypeError) as exc:
        logger.debug("Could not set export_base_name: %s", exc)

    assign_enum_property(
        bpy,
        props,
        "active_asset",
        clean_name,
        first_interval=0.01,
        logger_inst=logger,
    )

    if project_preset_tiers is not None:
        try:
            project_preset_tiers(props, context, asset_name=clean_name)
        except Exception as exc:
            logger.debug("Could not project preset tiers: %s", exc)


class OMNIMESH_OT_initialize_asset(Operator):
    """Initializes a game-ready asset hierarchy from selected objects and configures scene settings."""

    bl_idname = "omnimesh.initialize_asset"
    bl_label = "Initialize Asset from Selection"
    bl_description = (
        "Creates a standardized OmniMesh collection hierarchy ({AssetName} -> _LOD0, _Colliders, _Helpers), "
        "routes selected meshes to LOD0, and configures game engine scene units and viewport settings"
    )
    bl_options = {"REGISTER", "UNDO"}

    asset_name: StringProperty(
        name="Asset Name",
        description="Canonical name of the root asset collection",
        default="",
    )

    configure_scene: BoolProperty(
        name="Configure Game Scene Settings",
        description="Apply Metric 1.0, 60 FPS, optimized clipping (0.05m - 1000m), stats, and cavity shading",
        default=True,
    )

    apply_color_tags: BoolProperty(
        name="Apply Outliner Color Tags",
        description="Assign Blender 5.x native Outliner color tags to collections (LOD0: Green, Colliders: Orange, Helpers: Yellow)",
        default=True,
    )

    move_selected: BoolProperty(
        name="Move Selected Objects",
        description="Route selected meshes to _LOD0, armatures to root, and empties to helpers",
        default=True,
    )

    create_colliders: BoolProperty(
        name="Create Colliders Collection",
        description="Include {AssetName}_Colliders sub-collection",
        default=True,
    )

    create_helpers: BoolProperty(
        name="Create Helpers Collection",
        description="Include {AssetName}_Helpers sub-collection for pivots and empties",
        default=True,
    )

    create_config: BoolProperty(
        name="Create Config Collection",
        description="Include {AssetName}_Config sub-collection for engine markers, cameras, and lights",
        default=False,
    )

    @classmethod
    def poll(cls, context: Any) -> bool:
        return bool(bpy and context and getattr(context, "scene", None) is not None)

    def invoke(self, context: Any, event: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        wm = getattr(context, "window_manager", None)
        if wm is None:
            return {"CANCELLED"}

        default_name = ""
        active_obj = getattr(context, "active_object", None)
        if active_obj is not None and active_obj.name:
            default_name = sanitize_asset_name(active_obj.name)

        if not default_name or default_name == "Asset":
            sel_objs = getattr(context, "selected_objects", None) or []
            mesh_objs = [o for o in sel_objs if o.type == "MESH"]
            if mesh_objs:
                default_name = sanitize_asset_name(mesh_objs[0].name)

        self.asset_name = default_name or "NewAsset"
        return wm.invoke_props_dialog(self, width=380)

    def draw(self, context: Any) -> None:
        if not bpy or not context or not self.layout:
            return
        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False
        layout.prop(self, "asset_name", text="Asset Name")

        clean_name = sanitize_asset_name(self.asset_name)
        bdata = resolve_blend_data(context)
        existing_col = (
            bdata.collections.get(clean_name) if (bdata is not None and bdata.collections is not None) else None
        )
        if existing_col is not None:
            box_warn = layout.box()
            box_warn.use_property_split = False
            row_w = box_warn.row(align=True)
            row_w.label(text=f"'{clean_name}' exists: selection will be merged into LOD0", icon="INFO")

        layout.separator()
        box_opts = layout.box()
        box_opts.label(text="Initialization Options", icon="PREFERENCES")
        box_opts.prop(self, "configure_scene", text="Game Scene Settings")
        box_opts.prop(self, "move_selected", text="Move Selected Objects")
        box_opts.prop(self, "apply_color_tags", text="Outliner Color Tags")

        layout.separator()
        box_colls = layout.box()
        box_colls.label(text="Sub-Collections", icon="OUTLINER_COLLECTION")
        box_colls.prop(self, "create_colliders", text="Colliders (_Colliders)")
        box_colls.prop(self, "create_helpers", text="Helpers (_Helpers)")
        box_colls.prop(self, "create_config", text="Engine Config (_Config)")

    def _route_selected_objects(self, context: Any, colls: dict[str, Any], scene: Any) -> int:
        if not self.move_selected:
            return 0
        selected_objs = list(getattr(context, "selected_objects", None) or [])
        summary = assign_objects_to_asset_hierarchy(selected_objs, colls, scene=scene)
        if summary.get("skipped_library"):
            safe_report(
                self,
                {"WARNING"},
                f"Skipped {len(summary['skipped_library'])} library-linked datablocks.",
            )
        return len(summary.get("moved_to_lod0", []))

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}

        raw_name = (self.asset_name or "").strip()
        if not raw_name:
            safe_report(self, {"ERROR"}, "Asset name cannot be empty.")
            return {"CANCELLED"}
        clean_name = sanitize_asset_name(raw_name)
        if not clean_name:
            safe_report(self, {"ERROR"}, "Asset name cannot be empty or invalid.")
            return {"CANCELLED"}

        bdata = resolve_blend_data(context)
        if bdata is None:
            safe_report(self, {"ERROR"}, "BlendData is not available for asset initialization.")
            return {"CANCELLED"}

        scene = getattr(context, "scene", None)
        if self.configure_scene and scene is not None:
            configure_game_scene_settings(scene, context=context)

        try:
            colls = setup_asset_collections(
                context,
                clean_name,
                options=AssetCollectionOptions(
                    create_lod0=True,
                    create_colliders=self.create_colliders,
                    create_helpers=self.create_helpers,
                    create_config=self.create_config,
                    apply_color_tags=self.apply_color_tags,
                ),
                blend_data=bdata,
            )
            if not colls or "root" not in colls:
                safe_report(self, {"ERROR"}, f"Could not create collection hierarchy for '{clean_name}'.")
                return {"CANCELLED"}
            mesh_count = self._route_selected_objects(context, colls, scene)
        except OmniMeshError as exc:
            safe_report(self, {"ERROR"}, f"Asset initialization failed: {exc}")
            return {"CANCELLED"}

        _focus_lod0_layer_collection(context, colls.get("lod0"))
        _sync_initialized_asset_state(context, clean_name)

        vl = getattr(context, "view_layer", None)
        if vl is not None and hasattr(vl, "update"):
            try:
                vl.update()
            except (AttributeError, RuntimeError) as exc:
                logger.debug("Could not update view layer: %s", exc)

        safe_report(self, {"INFO"}, f"Asset '{clean_name}' initialized ({mesh_count} meshes in LOD0).")
        return {"FINISHED"}


OPERATOR_CLASSES = (OMNIMESH_OT_initialize_asset,)


def register() -> None:
    register_classes(bpy, OPERATOR_CLASSES, logger_inst=logger)


def unregister() -> None:
    unregister_classes(bpy, OPERATOR_CLASSES, logger_inst=logger)
