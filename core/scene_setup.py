"""
OmniMesh Scene Setup & Asset Hierarchy Module.
Architected for Blender 5.0+ & Blender 5.2 LTS.
Features:
- Game engine standard scene settings (Metric 1.0, 60 FPS, optimized clipping, stats, cavity shading).
- Standardized nested collection hierarchies ({AssetName} -> _LOD0, _Colliders, _Helpers, _Config).
- Blender 5.x native Outliner collection color tags.
- Safe object routing: MESH to LOD0, ARMATURE to Root (SharedRigAnchor), Empties to Helpers/LOD0.
- Defensive linking hygiene and headless CI execution safety.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
import re
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast

from .compat import set_length_unit
from .exceptions import CollectionHierarchyError, DependencyInjectionError

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import bpy
    from bpy.types import BlendData
else:
    try:
        import bpy
        from bpy.types import BlendData
    except ImportError:
        bpy = None
        BlendData = object

CollectionColorTag = Literal[
    "NONE",
    "COLOR_01",
    "COLOR_02",
    "COLOR_03",
    "COLOR_04",
    "COLOR_05",
    "COLOR_06",
    "COLOR_07",
    "COLOR_08",
]

# Native Outliner Collection Color Tags (Blender 4.0+)
# COLOR_01: Red, COLOR_02: Orange, COLOR_03: Yellow, COLOR_04: Green,
# COLOR_05: Blue, COLOR_06: Violet/Purple, COLOR_07: Pink, COLOR_08: Brown/Neutral
COLLECTION_COLOR_TAGS: dict[str, CollectionColorTag] = {
    "ROOT": "COLOR_08",
    "LOD0": "COLOR_04",
    "LOD": "COLOR_05",
    "COLLIDERS": "COLOR_02",
    "HELPERS": "COLOR_03",
    "CONFIG": "COLOR_06",
}

_DUP_SUFFIX_RE = re.compile(r"\.\d{3,}$")
_LOD_SUFFIX_RE = re.compile(r"_LOD\d+$")
_TECH_SUFFIXES: tuple[str, ...] = (
    "_Submodel_Previews",
    "_Interactions",
    "_Attachments",
    "_Colliders",
    "_Collider",
    "_Triggers",
    "_Helpers",
    "_Helper",
    "_Impostor",
    "_Cameras",
    "_Spatial",
    "_Config",
    "_Lights",
    "_Chunks",
    "_HLOD",
    "_Mesh",
)


class _ColorTagProto(Protocol):
    color_tag: CollectionColorTag


def sanitize_asset_name(raw_name: str) -> str:
    """Cleanses an object or collection name into a canonical OmniMesh asset identifier."""
    if not raw_name or not str(raw_name).strip():
        return "Asset"

    name = str(raw_name).strip()
    while True:
        prev = name
        name = _DUP_SUFFIX_RE.sub("", name)
        name = _LOD_SUFFIX_RE.sub("", name)
        for sfx in _TECH_SUFFIXES:
            if name.endswith(sfx):
                name = name[: -len(sfx)]
                break
        if name == prev:
            break

    cleaned = re.sub(r"[^\w\-]", "_", name)
    cleaned = re.sub(r"_+", "_", cleaned).strip("_-")
    return cleaned or "Asset"


@dataclass(slots=True)
class SceneStandardOptions:
    """Standard scene & viewport configuration settings."""

    unit_scale: float = 1.0
    length_unit: str = "METERS"
    fps: int = 60
    clip_start: float = 0.05
    clip_end: float = 1000.0
    enable_stats: bool = True
    enable_cavity: bool = True
    enable_backface_culling: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.unit_scale, bool) or not math.isfinite(self.unit_scale) or self.unit_scale <= 0.0:
            raise ValueError(f"unit_scale must be finite and > 0, got {self.unit_scale!r}")
        if isinstance(self.fps, bool) or int(self.fps) < 1:
            raise ValueError(f"fps must be >= 1, got {self.fps!r}")
        if isinstance(self.clip_start, bool) or not math.isfinite(self.clip_start) or self.clip_start <= 0.0:
            raise ValueError(f"clip_start must be finite and > 0, got {self.clip_start!r}")
        if isinstance(self.clip_end, bool) or not math.isfinite(self.clip_end) or self.clip_end <= self.clip_start:
            raise ValueError(f"clip_end must be finite and > clip_start ({self.clip_start}), got {self.clip_end!r}")


@dataclass(slots=True)
class AssetCollectionOptions:
    """Options for standardized OmniMesh asset collection hierarchies."""

    create_lod0: bool = True
    create_colliders: bool = True
    create_helpers: bool = True
    create_config: bool = False
    apply_color_tags: bool = True


def _apply_viewport_space_settings(space_in: bpy.types.SpaceView3D | object, opts: SceneStandardOptions) -> None:
    """Applies clipping and overlay/shading options to a single SpaceView3D instance."""
    space = cast("bpy.types.SpaceView3D", space_in)
    space.clip_start = float(opts.clip_start)
    space.clip_end = float(opts.clip_end)

    overlay = space.overlay
    if overlay is not None:
        overlay.show_stats = bool(opts.enable_stats)

    shading = space.shading
    if shading is not None:
        shading.show_cavity = bool(opts.enable_cavity)
        if opts.enable_cavity:
            shading.cavity_type = "BOTH"
        shading.show_backface_culling = bool(opts.enable_backface_culling)


def _configure_window_viewports(wm: bpy.types.WindowManager | None, opts: SceneStandardOptions) -> int:
    """Applies game viewport settings to every open VIEW_3D space across windows."""
    if not wm or not wm.windows:
        return 0
    viewports_count = 0
    for window in wm.windows:
        screen = window.screen
        if not screen or not screen.areas:
            continue
        spaces_3d = (
            space for area in screen.areas if area.type == "VIEW_3D" for space in area.spaces if space.type == "VIEW_3D"
        )
        for space in spaces_3d:
            _apply_viewport_space_settings(space, opts)
            viewports_count += 1
    return viewports_count


def configure_game_scene_settings(
    scene: bpy.types.Scene | None,
    options: SceneStandardOptions | None = None,
    *,
    context: bpy.types.Context | None = None,
) -> dict[str, Any]:
    """Configures Blender scene and viewport parameters to game engine development standards."""
    result: dict[str, Any] = {"scene_configured": False, "viewports_updated": 0}
    if not scene:
        return result

    opts = options or SceneStandardOptions()
    try:
        unit_settings = scene.unit_settings
        if unit_settings is not None:
            unit_settings.system = "METRIC"
            unit_settings.scale_length = float(opts.unit_scale)
            set_length_unit(unit_settings, opts.length_unit)
    except (AttributeError, TypeError, ValueError) as exc:
        result["unit_settings_warning"] = str(exc)
        logger.debug("Could not set unit_settings: %s", exc)

    try:
        if scene.render is not None:
            scene.render.fps = int(opts.fps)
            scene.render.fps_base = 1.0
    except (AttributeError, TypeError, ValueError) as exc:
        result["fps_warning"] = str(exc)
        logger.debug("Could not set render.fps: %s", exc)

    result["scene_configured"] = True
    wm = context.window_manager if context else None
    try:
        result["viewports_updated"] = _configure_window_viewports(wm, opts)
    except (AttributeError, ReferenceError, RuntimeError, TypeError) as exc:
        result["viewport_traversal_warning"] = str(exc)
        logger.debug("Viewport space traversal skipped or partially failed: %s", exc)
    return result


def _ensure_root_asset_collection(
    bdata_cols: bpy.types.BlendDataCollections,
    scene_collection: bpy.types.Collection,
    clean_asset: str,
    apply_color_tags: bool,
) -> bpy.types.Collection:
    """Finds or creates {AssetName} under scene_collection and tags it."""
    root_col = bdata_cols.get(clean_asset)
    if root_col is None:
        root_col = bdata_cols.new(clean_asset)
        scene_collection.children.link(root_col)
    elif root_col.name not in scene_collection.children:
        try:
            scene_collection.children.link(root_col)
        except RuntimeError as exc:
            logger.error("Root collection '%s' link to scene failed: %s", clean_asset, exc)
            raise CollectionHierarchyError(f"Root collection '{clean_asset}' link to scene failed: {exc}") from exc

    root_col["_omnimesh_role"] = "MODEL_ROOT"
    if apply_color_tags:
        cast(_ColorTagProto, root_col).color_tag = COLLECTION_COLOR_TAGS.get("ROOT", "COLOR_08")
    return root_col


def _ensure_sub_collection(
    bdata_cols: bpy.types.BlendDataCollections,
    root_col: bpy.types.Collection,
    scene_collection: bpy.types.Collection,
    role_key: str,
    sub_name: str,
    apply_color_tags: bool,
) -> bpy.types.Collection:
    """Finds or creates a role subcollection nested cleanly under root_col."""
    sub_col = bdata_cols.get(sub_name)
    if sub_col is None:
        sub_col = bdata_cols.new(sub_name)
        root_col.children.link(sub_col)
    else:
        if sub_col.name not in root_col.children:
            try:
                root_col.children.link(sub_col)
            except RuntimeError as exc:
                logger.error("Subcollection '%s' link under '%s' failed: %s", sub_name, root_col.name, exc)
                raise CollectionHierarchyError(
                    f"Subcollection '{sub_name}' link under '{root_col.name}' failed: {exc}"
                ) from exc
        if scene_collection.children is not None and sub_col.name in scene_collection.children:
            try:
                scene_collection.children.unlink(sub_col)
            except RuntimeError as exc:
                logger.error("Subcollection '%s' unlink from scene failed: %s", sub_name, exc)
                raise CollectionHierarchyError(f"Subcollection '{sub_name}' unlink from scene failed: {exc}") from exc

    sub_col["_omnimesh_role"] = role_key
    if apply_color_tags:
        cast(_ColorTagProto, sub_col).color_tag = COLLECTION_COLOR_TAGS.get(role_key, "NONE")
    return sub_col


def setup_asset_collections(
    context: bpy.types.Context | None,
    asset_name: str,
    options: AssetCollectionOptions | None = None,
    *,
    bpy_module: object = None,
    blend_data: BlendData,
) -> dict[str, bpy.types.Collection]:
    """Creates or retrieves the standardized OmniMesh asset collection hierarchy."""
    if blend_data is None:
        raise DependencyInjectionError("setup_asset_collections requires explicit blend_data injection.")
    _bpy = bpy_module if bpy_module is not None else bpy
    if not _bpy or not context:
        return {}

    bdata_cols = blend_data.collections
    if bdata_cols is None:
        return {}

    scene = context.scene
    if not scene or not scene.collection:
        return {}

    opts = options or AssetCollectionOptions()
    clean_asset = sanitize_asset_name(asset_name)
    root_col = _ensure_root_asset_collection(bdata_cols, scene.collection, clean_asset, opts.apply_color_tags)
    collections: dict[str, bpy.types.Collection] = {"root": root_col}

    sub_specs = (
        (opts.create_lod0, "lod0", "LOD0", f"{clean_asset}_LOD0"),
        (opts.create_colliders, "colliders", "COLLIDERS", f"{clean_asset}_Colliders"),
        (opts.create_helpers, "helpers", "HELPERS", f"{clean_asset}_Helpers"),
        (opts.create_config, "config", "CONFIG", f"{clean_asset}_Config"),
    )
    for enabled, dict_key, role_key, sub_name in sub_specs:
        if enabled:
            collections[dict_key] = _ensure_sub_collection(
                bdata_cols, root_col, scene.collection, role_key, sub_name, opts.apply_color_tags
            )

    return collections


def _resolve_object_target(
    obj: bpy.types.Object,
    raw_name: str,
    collections_map: dict[str, Any],
) -> tuple[bpy.types.Collection | None, str, str]:
    """Maps an object to (target_collection, summary_bucket, skip_bucket)."""
    root_col = collections_map.get("root")
    lod0_col = collections_map.get("lod0")
    helpers_col = collections_map.get("helpers")
    config_col = collections_map.get("config")

    obj_type = obj.type
    if obj_type == "MESH":
        return (lod0_col, "moved_to_lod0", "") if lod0_col else (root_col, "moved_to_root", "")
    if obj_type == "ARMATURE":
        return root_col, "moved_to_root", ""
    if obj_type in ("LIGHT", "CAMERA"):
        return (config_col, "moved_to_config", "") if config_col else (None, "", "skipped_unsupported")
    if obj_type == "EMPTY":
        if raw_name.startswith(("SOCKET_", "ATTACH_POINT_")) and lod0_col:
            return lod0_col, "moved_to_lod0", ""
        if helpers_col:
            return helpers_col, "moved_to_helpers", ""
        return root_col, "moved_to_root", ""
    return None, "", "skipped_unsupported"


def _unlink_from_other_collections(
    obj: bpy.types.Object,
    raw_name: str,
    display_name: str,
    target_col: bpy.types.Collection,
    scene: bpy.types.Scene | None,
    summary: dict[str, Any],
) -> None:
    """Unlinks an object from previous collections and scene root after linking to target_col."""
    for col in list(obj.users_collection or []):
        if col != target_col and col.objects is not None and raw_name in col.objects:
            try:
                col.objects.unlink(obj)
            except (RuntimeError, ReferenceError) as exc:
                summary.setdefault("unlink_warnings", []).append(f"{display_name}: {exc}")
                logger.debug("Object unlink from collection skipped: %s", exc)

    if scene and scene.collection and scene.collection != target_col:
        if scene.collection.objects is not None and raw_name in scene.collection.objects:
            try:
                scene.collection.objects.unlink(obj)
            except (RuntimeError, ReferenceError) as exc:
                summary.setdefault("unlink_warnings", []).append(f"{display_name} scene: {exc}")
                logger.debug("Object unlink from scene collection skipped: %s", exc)


def assign_objects_to_asset_hierarchy(
    objects: list[bpy.types.Object],
    collections_map: dict[str, Any],
    scene: bpy.types.Scene | None = None,
    *,
    unlink_from_others: bool = True,
) -> dict[str, Any]:
    """Routes scene objects by type into standardized hierarchy collections using link-first hygiene."""
    summary: dict[str, Any] = {
        "moved_to_lod0": [],
        "moved_to_root": [],
        "moved_to_helpers": [],
        "moved_to_config": [],
        "skipped_library": [],
        "skipped_unsupported": [],
    }
    if not objects or not collections_map:
        return summary

    for obj in objects:
        if not obj:
            continue
        raw_name = obj.name
        display_name = raw_name or "Unnamed"
        if obj.library is not None:
            summary["skipped_library"].append(display_name)
            continue

        target_col, target_category, skip_bucket = _resolve_object_target(obj, raw_name, collections_map)
        if skip_bucket:
            summary[skip_bucket].append(display_name)
            continue
        if not target_col:
            continue

        if target_col.objects is not None and raw_name not in target_col.objects:
            try:
                target_col.objects.link(obj)
            except RuntimeError as exc:
                summary.setdefault("link_warnings", []).append(f"{display_name} -> {target_col.name}: {exc}")
                logger.warning("Could not link %s to %s: %s", display_name, target_col.name, exc)
                continue

        if unlink_from_others:
            _unlink_from_other_collections(obj, raw_name, display_name, target_col, scene, summary)

        if target_category:
            summary[target_category].append(display_name)

    return summary
