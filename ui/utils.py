"""Shared UI utilities and context resolvers for OmniMesh operators and panels."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import bpy
else:
    try:
        import bpy
    except ImportError:
        bpy = None

try:
    from ..core.compat import count_mesh_triangles
    from ..core.io_utils import resolve_blender_path
except (ImportError, ValueError):
    from core.compat import count_mesh_triangles
    from core.io_utils import resolve_blender_path

_EXCLUDED_COLLECTION_SUFFIXES: tuple[str, ...] = (
    "_Config",
    "_Helpers",
    "_Spatial",
    "_Lights",
    "_Cameras",
    "_Colliders",
    "_Impostor",
    "_Interaction",
    "_Attachments",
    "_Submodel_Previews",
)
_ALL_STRIP_SUFFIXES: tuple[str, ...] = _EXCLUDED_COLLECTION_SUFFIXES + ("_Chunks", "_HLOD")
_EXCLUDED_COLLECTION_ROLES: frozenset[str] = frozenset(
    {"CONFIG", "HELPERS", "SPATIAL", "LIGHTS", "CAMERAS", "INTERACTION", "ATTACHMENTS"}
)
_LOD_DERIVATIVE_MARKERS: tuple[str, ...] = tuple(f"_LOD{n}" for n in range(1, 11))
_CACHED_ASSET_ITEMS: list[tuple[str, str, str]] = []


def is_object_valid(obj: Any) -> bool:
    """Safely check if a Blender object exists and is not freed/invalidated."""
    if obj is None:
        return False
    try:
        _ = obj.name
        return True
    except (ReferenceError, AttributeError):
        return False


def resolve_blend_data(context: Any) -> Any | None:
    """Resolves explicit context.blend_data with fallback to bpy.data."""
    bdata = getattr(context, "blend_data", None) if context is not None else None
    if bdata is not None:
        return bdata
    return bpy.data if bpy is not None else None


def resolve_ui_path(
    raw_path: str,
    context: Any = None,
    *,
    fallback_raw_on_unsaved: bool = False,
) -> str:
    """Resolves a Blender relative (``//``) or absolute UI path without Windows UNC stalls."""
    if not raw_path:
        return ""
    bdata = resolve_blend_data(context)
    blend_fp = getattr(bdata, "filepath", None) if bdata is not None else None
    blend_filepath = blend_fp if isinstance(blend_fp, str) and blend_fp else None
    bpy_path = getattr(bpy, "path", None) if bpy is not None else None
    abspath_fn = bpy_path.abspath if (bpy_path is not None and callable(getattr(bpy_path, "abspath", None))) else None
    return resolve_blender_path(
        raw_path,
        blend_filepath,
        abspath_fn=abspath_fn,
        fallback_raw_on_unsaved=fallback_raw_on_unsaved,
    )


def invalidate_asset_cache() -> None:
    """Clears the cached dynamic asset enum item list."""
    global _CACHED_ASSET_ITEMS
    _CACHED_ASSET_ITEMS = []


def _scene_props(context: Any) -> Any | None:
    scene = getattr(context, "scene", None) if context is not None else None
    return getattr(scene, "lod_tool", None) if scene is not None else None


def _get_idprop(obj: Any, key: str, default: Any = None) -> Any:
    try:
        return obj.get(key, default)
    except AttributeError:
        return default


def _has_idprop_flag(obj: Any, key: str) -> bool:
    return _get_idprop(obj, key, False) is True


def _strip_asset_stem(name: str) -> str:
    return name.split("_LOD")[0].split("_Collider")[0].split("_Impostor")[0]


def _has_derivative_lod_suffix(name: str) -> bool:
    return any(marker in name for marker in _LOD_DERIVATIVE_MARKERS)


def _is_collider_or_impostor(obj: Any, *, check_name: bool = True) -> bool:
    if _has_idprop_flag(obj, "_is_collider") or _has_idprop_flag(obj, "_is_impostor"):
        return True
    if not check_name:
        return False
    name = str(obj.name)
    return name.startswith("UCX_") or "_Collider_" in name


def _is_base_render_mesh(obj: Any, *, check_name: bool = True, exclude_lod_suffix: bool = True) -> bool:
    if not is_object_valid(obj) or getattr(obj, "type", "") != "MESH":
        return False
    if _is_collider_or_impostor(obj, check_name=check_name):
        return False
    return not (exclude_lod_suffix and _has_derivative_lod_suffix(str(obj.name)))


def _get_blend_collections() -> Any | None:
    return bpy.data.collections if (bpy is not None and getattr(bpy, "data", None) is not None) else None


def _get_blend_objects() -> Any | None:
    return bpy.data.objects if (bpy is not None and getattr(bpy, "data", None) is not None) else None


def _mesh_triangle_count(mesh_data: Any) -> int:
    if mesh_data is None:
        return 0
    loops = getattr(mesh_data, "loops", None)
    if loops is not None and len(loops) > 0:
        return count_mesh_triangles(mesh_data)
    polygons = getattr(mesh_data, "polygons", ())
    return sum((len(p.vertices) - 2) if hasattr(p, "vertices") else 1 for p in polygons)


def get_selected_mesh_objects(context: Any) -> list[Any]:
    """Retrieve all valid, non-collider, non-impostor, non-helper/config MESH objects from selection or active."""
    if not context:
        return []
    objs = getattr(context, "selected_objects", None) or []
    active = getattr(context, "active_object", None)
    if not objs and active is not None:
        objs = [active]

    raw_meshes: list[Any] = []
    for obj in objs:
        if not _is_base_render_mesh(obj, check_name=True, exclude_lod_suffix=False):
            continue
        in_excluded = any(str(uc.name).endswith(_EXCLUDED_COLLECTION_SUFFIXES) for uc in obj.users_collection)
        if not in_excluded:
            raw_meshes.append(obj)

    base_meshes = [obj for obj in raw_meshes if not _has_derivative_lod_suffix(str(obj.name))]
    return base_meshes if base_meshes else raw_meshes


def _resolve_candidate_asset_collection(
    scene: Any,
    scene_coll: Any,
    bdata_colls: Any | None,
    active_obj: Any,
    base_name: str,
) -> Any | None:
    if bdata_colls is not None and base_name:
        for c_name in (f"{base_name}_LOD0", base_name):
            col = bdata_colls.get(c_name)
            if col is not None and (scene is None or col != scene_coll):
                return col

    if active_obj is None:
        return None
    for col in getattr(active_obj, "users_collection", ()):
        if scene is not None and col == scene_coll:
            continue
        c_name = str(col.name)
        if c_name.endswith(_EXCLUDED_COLLECTION_SUFFIXES):
            continue
        root_c_name = _strip_collection_suffixes(c_name)
        root_c = (bdata_colls.get(root_c_name) or bdata_colls.get(f"{root_c_name}_LOD0")) if bdata_colls else None
        if root_c is not None:
            return root_c
        if not _has_derivative_lod_suffix(c_name):
            return col
    return None


def _resolve_selected_to_lod0(selected_meshes: list[Any], bdata_objs: Any | None) -> list[Any]:
    if bdata_objs is None:
        return selected_meshes
    resolved: list[Any] = []
    seen_ids: set[int] = set()
    for obj in selected_meshes:
        name = str(obj.name)
        target = obj
        if _has_derivative_lod_suffix(name):
            stem = name.split("_LOD")[0]
            lod0_obj = bdata_objs.get(f"{stem}_LOD0") or bdata_objs.get(stem)
            if lod0_obj is not None and is_object_valid(lod0_obj) and getattr(lod0_obj, "type", "") == "MESH":
                target = lod0_obj
        obj_key = id(target)
        if obj_key not in seen_ids:
            seen_ids.add(obj_key)
            resolved.append(target)
    return resolved


def get_lod0_mesh_objects(context: Any, base_name: str = "") -> list[Any]:
    """Retrieve all deduplicated LOD0 source MESH objects for the active asset or selection."""
    if not context:
        return []
    active_obj = getattr(context, "active_object", None)
    selected_objs = getattr(context, "selected_objects", None) or ([active_obj] if active_obj else [])
    props = _scene_props(context)

    if not base_name and props is not None and getattr(props, "active_asset", "") == "ALL":
        all_meshes = get_asset_base_meshes(context, "ALL")
        if all_meshes:
            return all_meshes

    if not base_name:
        try:
            base_name = resolve_effective_asset_name(context, props)
        except Exception as exc:
            logger.debug("Failed resolving effective asset name in get_lod0_mesh_objects: %s", exc)
    if not base_name and active_obj is not None:
        base_name = _strip_asset_stem(str(active_obj.name))
    if not base_name and selected_objs:
        base_name = _strip_asset_stem(str(selected_objs[0].name))

    scene = getattr(context, "scene", None)
    scene_coll = getattr(scene, "collection", None) if scene is not None else None
    bdata_colls = _get_blend_collections()
    bdata_objs = _get_blend_objects()

    candidate_coll = _resolve_candidate_asset_collection(scene, scene_coll, bdata_colls, active_obj, base_name)
    if candidate_coll is not None:
        coll_meshes = [obj for obj in candidate_coll.objects if _is_base_render_mesh(obj)]
        if coll_meshes:
            return coll_meshes

    if bdata_objs is not None and base_name:
        for o_name in (f"{base_name}_LOD0", base_name):
            obj = bdata_objs.get(o_name)
            if _is_base_render_mesh(obj, check_name=False, exclude_lod_suffix=False):
                return [obj]

    selected_meshes = get_selected_mesh_objects(context)
    return _resolve_selected_to_lod0(selected_meshes, bdata_objs) if selected_meshes else []


def resolve_asset_base_name(context: Any, mesh_objs: list[Any] | None = None) -> str:
    """Resolve asset root name from override, collection hierarchy, or active object name."""
    if not context:
        return "Asset"
    props = _scene_props(context)
    base_override = str(getattr(props, "export_base_name", "") or "") if props is not None else ""
    if base_override:
        return _strip_asset_stem(base_override)

    scene = getattr(context, "scene", None)
    scene_coll = getattr(scene, "collection", None) if scene is not None else None
    active_obj = getattr(context, "active_object", None) or (mesh_objs[0] if mesh_objs else None)
    if active_obj is not None:
        for col in getattr(active_obj, "users_collection", ()):
            if scene is not None and col == scene_coll:
                continue
            c_name = str(col.name)
            if "_Colliders" in c_name or "_Impostor" in c_name:
                continue
            stem = _strip_collection_suffixes(c_name)
            if stem:
                return stem
        return _strip_asset_stem(str(active_obj.name))
    return "Asset"


def get_associated_armature(mesh_objs: list[Any]) -> Any:
    """Find armature parent or modifier attached to any of the provided mesh objects."""
    for obj in mesh_objs:
        if not is_object_valid(obj):
            continue
        parent = getattr(obj, "parent", None)
        if parent is not None and is_object_valid(parent) and getattr(parent, "type", "") == "ARMATURE":
            return parent
        for mod in getattr(obj, "modifiers", ()):
            mod_obj = getattr(mod, "object", None)
            if getattr(mod, "type", "") == "ARMATURE" and is_object_valid(mod_obj):
                return mod_obj
    return None


def resolve_lod_context(context: Any) -> tuple[Any, Any | None, bool]:
    """Context Resolver: returns (active_settings, master_object_or_coll, is_derivative_lod)."""
    if not context:
        return None, None, False
    scene_props = _scene_props(context)
    active_obj = getattr(context, "active_object", None)
    if not is_object_valid(active_obj) or getattr(active_obj, "type", "") != "MESH":
        return scene_props, None, False

    obj_props = getattr(active_obj, "lod_tool", None)
    if obj_props is None:
        return scene_props, active_obj, False

    if getattr(obj_props, "is_generated_lod", False) is True:
        master_val = getattr(obj_props, "lod_root_object", None)
        bdata_objs = _get_blend_objects()
        if is_object_valid(master_val):
            master_obj = master_val
        elif isinstance(master_val, str) and master_val and bdata_objs is not None:
            master_obj = bdata_objs.get(master_val)
        else:
            master_obj = None

        m_props = getattr(master_obj, "lod_tool", None) if is_object_valid(master_obj) else None
        if m_props is not None:
            use_scene = len(m_props.lods) == 0 and scene_props is not None and len(scene_props.lods) > 0
            return (scene_props if use_scene else m_props), master_obj, True
        use_scene = len(obj_props.lods) == 0 and scene_props is not None and len(scene_props.lods) > 0
        return (scene_props if use_scene else obj_props), active_obj, True

    if getattr(obj_props, "is_configured", False) is True and len(obj_props.lods) > 0:
        return obj_props, active_obj, False
    return scene_props, active_obj, False


def _get_popover_props(context: Any) -> Any | None:
    """Resolves active OmniMesh settings property group for popover panels."""
    if not context:
        return None
    props, _, _ = resolve_lod_context(context)
    return props if props is not None else _scene_props(context)


get_popover_props = _get_popover_props


def safe_report(operator: Any, msg_type: set[str], msg: str) -> None:
    """Safely report status message from an operator with headless fallback."""
    report_fn = getattr(operator, "report", None)
    if not callable(report_fn):
        logger.debug("[%s] %s", msg_type, msg)
        return
    try:
        report_fn(msg_type, msg)
    except Exception:
        logger.debug("[%s] %s", msg_type, msg)


def _collect_scene_collections(scene_coll: Any, bdata_colls: Any) -> list[Any]:
    scene_colls: list[Any] = []
    if scene_coll is not None and getattr(scene_coll, "children", None):
        stack = [scene_coll]
        while stack:
            curr = stack.pop()
            for child in curr.children:
                scene_colls.append(child)
                stack.append(child)
    return scene_colls if scene_colls else list(bdata_colls)


def _is_candidate_asset_collection(coll: Any, scene: Any, scene_coll: Any) -> bool:
    c_name = str(coll.name)
    if _has_derivative_lod_suffix(c_name) or c_name == "Scene Collection":
        return False
    if scene is not None and coll == scene_coll:
        return False
    if c_name.endswith(_ALL_STRIP_SUFFIXES):
        return False
    return _get_idprop(coll, "_omnimesh_role", "") not in _EXCLUDED_COLLECTION_ROLES


def get_available_asset_names(context: Any) -> list[str]:
    """Scans the scene collection hierarchy to discover candidate root asset collections."""
    bdata_colls = _get_blend_collections()
    if bdata_colls is None:
        return []
    scene = getattr(context, "scene", None)
    scene_coll = getattr(scene, "collection", None) if scene is not None else None
    scene_colls = _collect_scene_collections(scene_coll, bdata_colls)

    asset_names: set[str] = set()
    for coll in scene_colls:
        if not _is_candidate_asset_collection(coll, scene, scene_coll):
            continue
        objects = getattr(coll, "all_objects", coll.objects)
        if not any(_is_base_render_mesh(obj, check_name=False, exclude_lod_suffix=False) for obj in objects):
            continue
        c_name = str(coll.name)
        base_name = c_name[:-5] if c_name.endswith("_LOD0") else c_name
        if base_name and base_name != "Collection":
            asset_names.add(base_name)

    if not asset_names:
        default_c = next((c for c in scene_colls if c.name == "Collection"), None)
        if default_c is not None:
            meshes = [o for o in default_c.objects if is_object_valid(o) and getattr(o, "type", "") == "MESH"]
            if meshes:
                asset_names.add(str(meshes[0].name).split("_LOD")[0])
    return sorted(asset_names)


def _strip_collection_suffixes(name: str) -> str:
    """Safely strips known OmniMesh technical and LOD suffixes from a collection or object stem."""
    stem = name
    for n in range(11):
        suffix = f"_LOD{n}"
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    for sfx in _ALL_STRIP_SUFFIXES:
        if stem.endswith(sfx):
            stem = stem[: -len(sfx)]
            break
    return stem


def _stem_from_active_collection(context: Any, scene_coll: Any) -> str:
    vl = getattr(context, "view_layer", None)
    alc = getattr(vl, "active_layer_collection", None)
    col = getattr(alc, "collection", None) if alc is not None else None
    if col is None or col == scene_coll or col.name == "Scene Collection":
        return ""
    return _strip_collection_suffixes(str(col.name))


def _stem_from_active_object(active_obj: Any, scene_coll: Any) -> str:
    if not is_object_valid(active_obj):
        return ""
    for uc in getattr(active_obj, "users_collection", ()):
        if scene_coll is not None and uc == scene_coll:
            continue
        u_stem = _strip_collection_suffixes(str(uc.name))
        if u_stem:
            return u_stem
    return _strip_collection_suffixes(str(active_obj.name))


def resolve_effective_asset_name(context: Any, props: Any = None) -> str:
    """Resolves the active asset name deterministically from scope, outliner, object, or scene scan."""
    if not context:
        return "Asset"
    eff_props = props if props is not None else _scene_props(context)
    if eff_props is not None:
        active_asset = getattr(eff_props, "active_asset", "")
        if isinstance(active_asset, str) and active_asset and active_asset not in {"AUTO", "NONE", "ALL"}:
            return active_asset
        export_base_name = getattr(eff_props, "export_base_name", "")
        if isinstance(export_base_name, str) and export_base_name and export_base_name not in {"AUTO", "NONE"}:
            return export_base_name

    available = get_available_asset_names(context)
    scene = getattr(context, "scene", None)
    scene_coll = getattr(scene, "collection", None) if scene is not None else None

    stem = _stem_from_active_collection(context, scene_coll)
    if stem:
        return stem
    stem = _stem_from_active_object(getattr(context, "active_object", None), scene_coll)
    if stem:
        return stem
    return available[0] if available else resolve_asset_base_name(context)


def get_asset_collection(context: Any, asset_name: str) -> Any | None:
    """Returns the root LOD0 collection for the given asset name."""
    _ = context
    bdata_colls = _get_blend_collections()
    if bdata_colls is None or not asset_name:
        return None
    return bdata_colls.get(f"{asset_name}_LOD0") or bdata_colls.get(asset_name)


def _collect_all_asset_base_meshes(context: Any) -> list[Any]:
    all_meshes: list[Any] = []
    seen: set[int] = set()
    for a_name in get_available_asset_names(context):
        coll_sub = get_asset_collection(context, a_name)
        if coll_sub is None:
            continue
        for obj in coll_sub.objects:
            if _is_base_render_mesh(obj) and id(obj) not in seen:
                seen.add(id(obj))
                all_meshes.append(obj)
    return all_meshes


def get_asset_base_meshes(context: Any, asset_name: str) -> list[Any]:
    """Retrieves all non-collider, non-impostor mesh objects belonging to the asset's LOD0."""
    if asset_name == "ALL":
        return _collect_all_asset_base_meshes(context)

    coll = get_asset_collection(context, asset_name)
    if coll is not None:
        meshes = [obj for obj in coll.objects if _is_base_render_mesh(obj)]
        if meshes:
            return meshes
    return get_lod0_mesh_objects(context, base_name=asset_name)


def _build_tier_info(col: Any, *, include_impostor: bool, impostor_only: bool = False) -> dict[str, Any]:
    meshes: list[Any] = []
    for obj in col.objects:
        if impostor_only:
            if is_object_valid(obj) and _has_idprop_flag(obj, "_is_impostor"):
                meshes.append(obj)
        elif _is_base_render_mesh(obj, check_name=False, exclude_lod_suffix=False):
            meshes.append(obj)
        elif include_impostor and is_object_valid(obj) and obj.type == "MESH" and _has_idprop_flag(obj, "_is_impostor"):
            meshes.append(obj)
    tri_count = sum(_mesh_triangle_count(getattr(m, "data", None)) for m in meshes)
    is_imp = impostor_only or (
        include_impostor and bool(meshes) and all(_has_idprop_flag(m, "_is_impostor") for m in meshes)
    )
    return {
        "collection_name": col.name,
        "meshes": meshes,
        "actual_tris": tri_count,
        "is_impostor": is_imp,
    }


def get_asset_existing_lods(context: Any, asset_name: str) -> dict[int, dict[str, Any]]:
    """Scans scene collections for existing LODs and triangle counts for asset_name."""
    _ = context
    bdata_colls = _get_blend_collections()
    if bdata_colls is None or not asset_name:
        return {}

    existing: dict[int, dict[str, Any]] = {}
    lod0_col = bdata_colls.get(f"{asset_name}_LOD0") or bdata_colls.get(asset_name)
    if lod0_col is not None:
        existing[0] = _build_tier_info(lod0_col, include_impostor=False)

    for n in range(1, 11):
        tier_col = bdata_colls.get(f"{asset_name}_LOD{n}")
        if tier_col is not None:
            existing[n] = _build_tier_info(tier_col, include_impostor=True)

    if not any(info.get("is_impostor") for info in existing.values()):
        imp_col = bdata_colls.get(f"{asset_name}_LOD_Impostor")
        if imp_col is not None:
            next_idx = max(existing.keys(), default=0) + 1
            existing[next_idx] = _build_tier_info(imp_col, include_impostor=True, impostor_only=True)
    return existing


def _format_asset_enum_entry(name: str, names: list[str], sorted_base_names: list[str]) -> tuple[str, str, str]:
    if name.endswith("_Interior"):
        parent_base = name[:-9]
        return (name, f"{name} [Cockpit / Interior]", f"Cockpit / flight deck model for '{parent_base}'")
    matching_base = next((b for b in sorted_base_names if name != b and name.startswith(f"{b}_")), None)
    if matching_base:
        variant_name = name[len(matching_base) + 1 :]
        return (name, f"{name} [Variant: {variant_name}]", f"Geometry variant '{variant_name}' for '{matching_base}'")
    if any(other != name and other.startswith(f"{name}_") for other in names):
        return (name, f"{name} [Base / Exterior]", f"Main exterior airframe model for '{name}'")
    return (name, name, f"Asset model collection: {name}")


def get_asset_enum_items(self: Any, context: Any) -> list[tuple[str, str, str]]:
    """Dynamic EnumProperty callback listing available scene asset collections."""
    _ = self
    global _CACHED_ASSET_ITEMS
    names = get_available_asset_names(context)
    items: list[tuple[str, str, str]] = [
        ("ALL", "ALL (All Scene Assets)", "Target all detected asset collections in the active scene"),
        ("AUTO", "AUTO (Follow Outliner)", "Dynamically follows active collection in the Outliner"),
    ]
    sorted_base_names = sorted([n for n in names if not n.endswith("_Interior")], key=lambda x: (-len(x), x))
    for name in names:
        items.append(_format_asset_enum_entry(name, names, sorted_base_names))
    if not names:
        items.append(("NONE", "No Assets Found", "Create a root collection with meshes"))
    _CACHED_ASSET_ITEMS = items
    return _CACHED_ASSET_ITEMS


def get_or_create_engine_import_collection(
    context: Any,
    asset_name: str,
    role: str,
    use_lod0_suffix: bool = True,
) -> Any | None:
    """Delegates to core.hierarchy.get_or_create_engine_import_collection with active bpy."""
    try:
        from ..core.hierarchy import get_or_create_engine_import_collection as _impl
    except ImportError:
        from core.hierarchy import get_or_create_engine_import_collection as _impl

    bdata = resolve_blend_data(context)
    if bdata is None:
        return None
    return _impl(context, asset_name, role, use_lod0_suffix, blend_data=bdata)


def _tag_screen_view3d(screen: Any) -> None:
    if screen is None:
        return
    for area in getattr(screen, "areas", ()):
        if area.type == "VIEW_3D":
            area.tag_redraw()


def tag_view3d_redraw(context: Any) -> None:
    """Tag all 3D Viewport areas in the active screen or window manager for redraw."""
    if not context:
        return
    screen = getattr(context, "screen", None)
    if screen is not None:
        _tag_screen_view3d(screen)
        return
    wm = getattr(context, "window_manager", None)
    if wm is None:
        return
    for window in getattr(wm, "windows", ()):
        _tag_screen_view3d(getattr(window, "screen", None))


def resolve_active_pbr_preset(
    props: Any,
    target_engine: str,
    preset_manager: Any = None,
) -> tuple[str, dict[str, Any]]:
    """Resolves the active PBR export preset ID and dictionary from UI properties with UE5 fallback."""
    try:
        from ..core.impostor_repacker import resolve_factory_preset_id_for_engine
        from ..core.pbr_presets import PBRExportPresetManager
    except (ImportError, ValueError):
        from core.impostor_repacker import resolve_factory_preset_id_for_engine
        from core.pbr_presets import PBRExportPresetManager

    mgr = preset_manager or PBRExportPresetManager
    preset_id = getattr(props, "pbr_export_preset", "") or resolve_factory_preset_id_for_engine(target_engine)
    try:
        return preset_id, mgr.get_preset(preset_id)
    except Exception as exc:
        logger.warning("Could not load export preset '%s', falling back: %s", preset_id, exc)
        return "unreal_engine_5", mgr.get_preset("unreal_engine_5")


def parse_sphere_center(raw: Any) -> tuple[float, float, float]:
    """Parses a comma-separated 'x,y,z' bounding-sphere center string safely into a 3-tuple."""
    if isinstance(raw, (tuple, list)) and len(raw) == 3:
        try:
            return (float(raw[0]), float(raw[1]), float(raw[2]))
        except (TypeError, ValueError):
            return (0.0, 0.0, 0.0)
    if isinstance(raw, str):
        parts = [p.strip() for p in raw.split(",")]
        if len(parts) == 3:
            try:
                return (float(parts[0]), float(parts[1]), float(parts[2]))
            except ValueError:
                return (0.0, 0.0, 0.0)
    return (0.0, 0.0, 0.0)


__all__ = [
    "get_asset_base_meshes",
    "get_asset_collection",
    "get_asset_enum_items",
    "get_asset_existing_lods",
    "get_associated_armature",
    "get_available_asset_names",
    "get_lod0_mesh_objects",
    "get_or_create_engine_import_collection",
    "get_popover_props",
    "get_selected_mesh_objects",
    "invalidate_asset_cache",
    "is_object_valid",
    "parse_sphere_center",
    "resolve_active_pbr_preset",
    "resolve_asset_base_name",
    "resolve_blend_data",
    "resolve_effective_asset_name",
    "resolve_lod_context",
    "safe_report",
    "tag_view3d_redraw",
]
