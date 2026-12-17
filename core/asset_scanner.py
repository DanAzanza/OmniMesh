"""
Asset and scene collection scanner for OmniMesh.
Identifies root asset collections, inspects current scene state, and computes LOD sync states.
"""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING, Any, Protocol, cast

from .compat import count_mesh_triangles
from .exceptions import DependencyInjectionError

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import bpy
    from bpy.types import BlendData
else:
    try:
        import bpy
    except ImportError:
        bpy = None
    BlendData = object

_EXCLUDED_COLLECTION_SUFFIXES: tuple[str, ...] = (
    "_Colliders",
    "_Impostor",
    "_Chunks",
    "_HLOD",
    "_Spatial",
    "_Lights",
    "_Cameras",
    "_Config",
    "_Helpers",
    "_Interactions",
    "_Attachments",
    "_Submodel_Previews",
    "_Triggers",
)
_EXCLUDED_COLLECTION_ROLES: frozenset[str] = frozenset(
    {
        "CONFIG",
        "HELPERS",
        "COLLIDERS",
        "SPATIAL",
        "LIGHTS",
        "CAMERAS",
        "ATTACHMENTS",
        "INTERACTIONS",
        "TRIGGERS",
        "PREVIEW",
        "PREVIEWS",
    }
)
_HIGHER_LOD_SUFFIX_RE = re.compile(r"_LOD(?:[1-9]|10)(?:\.\d{3,})?$")
_ANY_LOD_SUFFIX_RE = re.compile(r"_LOD(?:[0-9]|10)$")


class AssetScannerPropsProtocol(Protocol):
    active_asset: str


def _strip_collection_suffixes(name: str) -> str:
    """Strips known OmniMesh technical and LOD suffixes from a collection or object stem."""
    if not isinstance(name, str) or not name:
        return ""
    stem = _ANY_LOD_SUFFIX_RE.sub("", name)
    for sfx in _EXCLUDED_COLLECTION_SUFFIXES:
        if stem.endswith(sfx):
            stem = stem[: -len(sfx)]
            break
    return stem


def _is_excluded_collection(coll: bpy.types.Collection) -> bool:
    """Returns True if a collection is an auxiliary/derivative bucket rather than a root asset."""
    name = coll.name
    try:
        role_val = coll.get("_omnimesh_role", "")
    except AttributeError:
        role_val = ""
    return bool(
        _HIGHER_LOD_SUFFIX_RE.search(name)
        or name.endswith(_EXCLUDED_COLLECTION_SUFFIXES)
        or role_val in _EXCLUDED_COLLECTION_ROLES
    )


def _collection_has_base_mesh(coll: bpy.types.Collection) -> bool:
    """Returns True if coll owns at least one MESH object eligible as a base asset mesh."""
    try:
        coll_objs = coll.all_objects
    except AttributeError:
        coll_objs = coll.objects
    return any(obj.type == "MESH" for obj in (coll_objs or ()))


def get_available_asset_names(
    context: bpy.types.Context | None,
    *,
    blend_data: BlendData,
) -> list[str]:
    """Discovers available asset base names by scanning BlendData collections."""
    if blend_data is None:
        raise DependencyInjectionError("get_available_asset_names requires explicit blend_data injection.")
    if not bpy or not context:
        return []

    scene = context.scene
    if not scene or not scene.collection:
        return []

    bdata_cols = blend_data.collections
    if bdata_cols is None:
        return []

    asset_names: list[str] = []
    for coll in bdata_cols:
        if coll == scene.collection or coll.name.startswith(".") or _is_excluded_collection(coll):
            continue
        if _collection_has_base_mesh(coll):
            base_name = coll.name[:-5] if coll.name.endswith("_LOD0") else coll.name
            if base_name not in asset_names:
                asset_names.append(base_name)
    return asset_names


def resolve_effective_asset_name(
    context: bpy.types.Context | None,
    props: AssetScannerPropsProtocol | None = None,
    *,
    blend_data: BlendData,
) -> str:
    """Resolves the active asset name from explicit props, active Outliner collection, object, or scene scan."""
    if blend_data is None:
        raise DependencyInjectionError("resolve_effective_asset_name requires explicit blend_data injection.")
    if props:
        selected_asset = props.active_asset
        if selected_asset and selected_asset not in ("AUTO", "NONE", "ALL"):
            return str(selected_asset)

    available = get_available_asset_names(context, blend_data=blend_data)
    active_stem = _stem_from_active_layer_collection(context, available)
    if active_stem:
        return active_stem

    obj_stem = _stem_from_active_object(context, available)
    if obj_stem:
        return obj_stem

    return available[0] if available else "Asset"


def _stem_from_active_layer_collection(context: bpy.types.Context | None, available: list[str]) -> str | None:
    """Resolves asset stem from Outliner active_layer_collection if valid."""
    if not context or not context.view_layer or not context.view_layer.active_layer_collection:
        return None
    active_lc = context.view_layer.active_layer_collection
    if not active_lc or not active_lc.collection:
        return None
    coll_name = active_lc.collection.name
    scene_coll = context.scene.collection if context.scene else None
    if not coll_name or (scene_coll is not None and coll_name == scene_coll.name):
        return None
    stem = _strip_collection_suffixes(coll_name)
    if stem and stem != "Collection" and (not available or stem in available):
        return stem
    return None


def _stem_from_active_object(context: bpy.types.Context | None, available: list[str]) -> str | None:
    """Resolves asset stem from active_object name or its user collections."""
    active_obj = context.active_object if context else None
    if not active_obj:
        return None
    stem = _strip_collection_suffixes(active_obj.name)
    if stem and (not available or stem in available):
        return stem
    for uc in active_obj.users_collection or ():
        u_stem = _strip_collection_suffixes(uc.name)
        if u_stem and (not available or u_stem in available):
            return u_stem
    return None


def get_asset_collection(
    context: bpy.types.Context | None,
    asset_name: str,
    *,
    blend_data: BlendData,
) -> bpy.types.Collection | None:
    """Finds the root collection for asset_name (either '{BaseName}' or '{BaseName}_LOD0')."""
    _ = context
    if blend_data is None:
        raise DependencyInjectionError("get_asset_collection requires explicit blend_data injection.")
    bdata_cols = blend_data.collections
    if bdata_cols is None or not asset_name:
        return None

    for candidate in (asset_name, f"{asset_name}_LOD0"):
        coll = bdata_cols.get(candidate)
        if coll is not None:
            return coll
    return None


def _is_base_asset_mesh(obj: bpy.types.Object) -> bool:
    """Returns True when obj is a primary renderable LOD0 mesh (not collider, impostor, trigger, or LOD1+)."""
    if obj.type != "MESH":
        return False
    try:
        is_col = bool(obj.get("_is_collider", False))
        is_imp = bool(obj.get("_is_impostor", False))
        is_trg = bool(obj.get("_is_trigger", False))
        role = obj.get("_omnimesh_role", "")
    except AttributeError:
        is_col = is_imp = is_trg = False
        role = ""
    if is_col or is_imp or is_trg or role == "INTERACTION_VOLUME":
        return False
    name = obj.name
    if name.startswith("UCX_") or "_Collider_" in name or _HIGHER_LOD_SUFFIX_RE.search(name):
        return False
    return True


def get_asset_base_meshes(
    context: bpy.types.Context | None,
    asset_name: str,
    *,
    blend_data: BlendData,
) -> list[bpy.types.Object]:
    """Retrieves all non-collider, non-impostor, non-trigger MESH objects from the root asset collection."""
    if blend_data is None:
        raise DependencyInjectionError("get_asset_base_meshes requires explicit blend_data injection.")
    coll = get_asset_collection(context, asset_name, blend_data=blend_data)
    if coll is None:
        selected = (context.selected_objects or []) if context else []
        meshes = [o for o in selected if o.type == "MESH"]
        act_obj = context.active_object if context else None
        if not meshes and act_obj and act_obj.type == "MESH":
            meshes = [act_obj]
        return meshes

    try:
        all_objs = coll.all_objects
    except AttributeError:
        all_objs = coll.objects
    return [obj for obj in (all_objs or ()) if _is_base_asset_mesh(obj)]


def _build_tier_entry(coll: bpy.types.Collection, name: str, *, force_impostor: bool = False) -> dict[str, Any]:
    """Builds a tier state summary entry for an existing LOD or Impostor collection."""
    meshes = [o for o in list(coll.objects) if o.type == "MESH"]
    t_count = sum(count_mesh_triangles(cast("bpy.types.Mesh | None", m.data)) for m in meshes)
    is_impostor = force_impostor or bool(meshes and all(bool(o.get("_is_impostor", False)) for o in meshes))
    return {
        "collection_name": name,
        "meshes": meshes,
        "actual_tris": t_count,
        "is_impostor": is_impostor,
    }


def scan_asset_state(
    context: bpy.types.Context | None,
    asset_name: str,
    *,
    blend_data: BlendData,
) -> dict[str, Any]:
    """Scans scene collections for existing LODs and geometry metrics for asset_name."""
    if blend_data is None:
        raise DependencyInjectionError("scan_asset_state requires explicit blend_data injection.")
    base_meshes = get_asset_base_meshes(context, asset_name, blend_data=blend_data)
    base_tris = sum(count_mesh_triangles(cast("bpy.types.Mesh | None", m.data)) for m in base_meshes)
    mat_slots = sum(len(m.material_slots) for m in base_meshes)

    existing_tiers: dict[int, dict[str, Any]] = {}
    l0_coll = get_asset_collection(context, asset_name, blend_data=blend_data)
    if l0_coll is not None:
        existing_tiers[0] = {
            "collection_name": l0_coll.name,
            "meshes": base_meshes,
            "actual_tris": base_tris,
            "is_impostor": False,
        }

    bdata_cols = blend_data.collections
    if bdata_cols is not None and asset_name:
        for i in range(1, 11):
            c_name = f"{asset_name}_LOD{i}"
            c = bdata_cols.get(c_name)
            if c is not None:
                existing_tiers[i] = _build_tier_entry(c, c_name)

        if not any(bool(info.get("is_impostor", False)) for info in existing_tiers.values()):
            imp_name = f"{asset_name}_LOD_Impostor"
            c_imp = bdata_cols.get(imp_name)
            if c_imp is not None:
                existing_tiers[-1] = _build_tier_entry(c_imp, imp_name, force_impostor=True)

    return {
        "base_meshes": base_meshes,
        "base_tris": base_tris,
        "material_slots_count": mat_slots,
        "existing_tiers": existing_tiers,
    }
