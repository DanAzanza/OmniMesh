"""
Hierarchy & Multi-Mesh Join Engine for OmniMesh.
Architected for Blender 5.0+ & Blender 5.2 LTS.
Features:
- LayerCollectionGuard: RAII context manager for safe View Layer traversal & depsgraph protection.
- LocalPivotSpaceMerge: Vertex and normal transformation into pivot relative space.
- CollectionCloneDAG: Strict sibling collection hierarchies (Model_LOD1..k) and sub-collection mirroring.
- SharedRigAnchor: Master Armature preservation across all LOD tiers.
"""

from __future__ import annotations

from collections.abc import Callable
import logging
import math
from typing import TYPE_CHECKING, Any, Protocol, cast

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import bpy
    from bpy.types import BlendData
    from mathutils import Matrix, Vector
else:
    try:
        import bpy
        from bpy.types import BlendData
        from mathutils import Matrix, Vector
    except ImportError:
        bpy = None
        BlendData = object
        Matrix = None
        Vector = None

from .compat import invert_matrix_or_none
from .exceptions import CollectionHierarchyError, DependencyInjectionError
from .mesh_merge import MeshMergeEngine, get_rest_world_matrix_for_static
from .pivot import PivotPreservationEngine

__all__ = [
    "LayerCollectionGuard",
    "CollectionCloneDAG",
    "get_or_create_engine_import_collection",
    "safe_remove_collection_objects",
    "MeshMergeEngine",
    "get_rest_world_matrix_for_static",
]

_ROLE_SUFFIXES: dict[str, str] = {
    "CONFIG": "_Config",
    "HELPERS": "_Helpers",
    "COLLIDERS": "_Colliders",
    "SPATIAL": "_Spatial",
    "LIGHTS": "_Lights",
    "CAMERAS": "_Cameras",
    "ATTACHMENTS": "_Attachments",
    "INTERACTIONS": "_Interactions",
    "TRIGGERS": "_Interactions",
    "PREVIEW": "_Submodel_Previews",
    "PREVIEWS": "_Submodel_Previews",
}
_CONFIG_CHILD_ROLES: frozenset[str] = frozenset(
    {"SPATIAL", "LIGHTS", "CAMERAS", "ATTACHMENTS", "INTERACTIONS", "TRIGGERS"}
)


class LayerCollectionGuard:
    """Deterministic ViewLayer scoper that temporarily un-excludes and un-hides target branches."""

    def __init__(self, view_layer: bpy.types.ViewLayer | None, target_collections: list[bpy.types.Collection]):
        self.vl = view_layer
        self.targets = {c.name for c in target_collections if c and c.name}
        self.saved_states: dict[tuple[str, ...], tuple[bool, bool]] = {}

    def _traverse(self, layer_coll: bpy.types.LayerCollection | None, path: tuple[str, ...] = ()) -> bool:
        if not layer_coll or not layer_coll.collection:
            return False
        node_path = path + (layer_coll.collection.name,)
        is_target = layer_coll.collection.name in self.targets

        has_target_child = False
        for child in layer_coll.children or ():
            if self._traverse(child, node_path):
                has_target_child = True

        if is_target or has_target_child:
            if node_path not in self.saved_states:
                self.saved_states[node_path] = (bool(layer_coll.exclude), bool(layer_coll.hide_viewport))
            layer_coll.exclude = False
            layer_coll.hide_viewport = False
            return True

        return False

    def _restore(self, layer_coll: bpy.types.LayerCollection | None, path: tuple[str, ...] = ()) -> None:
        if not layer_coll:
            return
        try:
            coll = layer_coll.collection
            if coll is None:
                return
            node_path = path + (coll.name,)
            saved = self.saved_states.get(node_path)
            if saved is not None:
                layer_coll.exclude, layer_coll.hide_viewport = saved
            children = list(layer_coll.children or ())
        except (ReferenceError, AttributeError):
            return
        for child in children:
            self._restore(child, node_path)

    def __enter__(self) -> LayerCollectionGuard:
        if self.vl and self.vl.layer_collection:
            self._traverse(self.vl.layer_collection)
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        if self.vl and self.vl.layer_collection:
            self._restore(self.vl.layer_collection)


def _compute_objects_bottom_center(objects: list[bpy.types.Object]) -> tuple[float, float, float]:
    """Computes world-space AABB XY midpoint and minimum Z across MESH objects."""
    min_x = min_y = min_z = math.inf
    max_x = max_y = -math.inf
    vert_count = 0

    for obj in objects:
        if obj.type != "MESH" or obj.data is None:
            continue
        obj_mesh = cast("bpy.types.Mesh", obj.data)
        mat = obj.matrix_world
        for v in obj_mesh.vertices:
            wco = mat @ v.co
            wx, wy, wz = float(wco[0]), float(wco[1]), float(wco[2])
            if not (math.isfinite(wx) and math.isfinite(wy) and math.isfinite(wz)):
                continue
            min_x = min(min_x, wx)
            max_x = max(max_x, wx)
            min_y = min(min_y, wy)
            max_y = max(max_y, wy)
            min_z = min(min_z, wz)
            vert_count += 1

    if vert_count == 0:
        return (0.0, 0.0, 0.0)
    return ((min_x + max_x) * 0.5, (min_y + max_y) * 0.5, min_z)


def _resolve_active_view_layer(
    context: bpy.types.Context | None,
    sc: bpy.types.Scene | None,
) -> bpy.types.ViewLayer | None:
    """Resolves a ViewLayer from context or scene without raising on headless stubs."""
    vl = context.view_layer if context else None
    if not vl and sc and sc.view_layers and len(sc.view_layers) > 0:
        vl = sc.view_layers[0]
    return vl


class CollectionCloneDAG:
    """Manages sibling LOD collections (Model_LOD1..k) and pivot/socket preservation."""

    @classmethod
    def get_or_create_sibling_collection(
        cls,
        root_coll: bpy.types.Collection | None,
        tier_idx: int,
        base_name: str,
        scene: bpy.types.Scene | None = None,
        *,
        blend_data: BlendData,
    ) -> bpy.types.Collection | None:
        """Creates or retrieves a sibling collection for LOD tier i (e.g. Model_LOD1)."""
        if blend_data is None:
            raise DependencyInjectionError("get_or_create_sibling_collection requires explicit blend_data injection.")

        tier_name = f"{base_name}_LOD{tier_idx}" if tier_idx > 0 else base_name
        existing = blend_data.collections.get(tier_name)
        if existing is not None:
            return existing

        target_coll = blend_data.collections.new(tier_name)
        base_container = blend_data.collections.get(base_name)
        if base_container is not None and base_container != target_coll and tier_idx > 0:
            if target_coll.name not in base_container.children:
                base_container.children.link(target_coll)
            return target_coll

        if cls._link_under_parent_collection(root_coll, target_coll, blend_data):
            return target_coll

        sc = scene or (blend_data.scenes[0] if len(blend_data.scenes) > 0 else None)
        if sc and sc.collection and sc.collection.children is not None:
            sc.collection.children.link(target_coll)
        return target_coll

    @staticmethod
    def _link_under_parent_collection(
        root_coll: bpy.types.Collection | None,
        target_coll: bpy.types.Collection,
        blend_data: BlendData,
    ) -> bool:
        """Links target_coll alongside root_coll inside its parent collection if present."""
        if root_coll is None:
            return False
        for parent_c in blend_data.collections:
            if root_coll.name in parent_c.children:
                parent_c.children.link(target_coll)
                return True
        return False

    @classmethod
    def clone_collection_hierarchy(
        cls,
        root_coll: bpy.types.Collection | None,
        target_coll: bpy.types.Collection | None,
        tier_idx: int,
        base_name: str,
        armature_obj: bpy.types.Object | None = None,
        pivot_obj: bpy.types.Object | None = None,
        context: bpy.types.Context | None = None,
        *,
        blend_data: BlendData,
    ) -> dict[str, Any]:
        """Clones Pivot Empty and Sockets from root_coll into target_coll for a given LOD tier."""
        _ = armature_obj
        if blend_data is None:
            raise DependencyInjectionError("clone_collection_hierarchy requires explicit blend_data injection.")
        if not bpy or not root_coll or not target_coll:
            return {"source_meshes": [], "pivot": None, "sockets": [], "target_collection": target_coll}

        pivot_src, sockets_src, meshes_src, _ = PivotPreservationEngine.identify_pivots_and_sockets(root_coll)
        active_pivot = pivot_src or pivot_obj

        tier_pivot = None
        if active_pivot:
            tier_pivot = PivotPreservationEngine.clone_pivot_empty(
                active_pivot, target_coll, tier_idx, base_name, blend_data=blend_data
            )

        tier_sockets = []
        if sockets_src and tier_pivot:
            tier_sockets = PivotPreservationEngine.reparent_sockets_to_pivot(
                sockets_src, tier_pivot, target_coll, context=context
            )

        return {
            "source_meshes": meshes_src,
            "pivot": tier_pivot,
            "sockets": tier_sockets,
            "target_collection": target_coll,
        }

    @classmethod
    def wrap_loose_objects_into_root_collection(
        cls,
        objects: list[bpy.types.Object],
        base_name: str,
        scene: bpy.types.Scene | None = None,
        context: bpy.types.Context | None = None,
        *,
        blend_data: BlendData,
    ) -> tuple[bpy.types.Collection | None, bpy.types.Object | None]:
        """Auto-wraps loose objects into {base_name} and instantiates an AABB bottom-center Pivot Empty."""
        if blend_data is None:
            raise DependencyInjectionError(
                "wrap_loose_objects_into_root_collection requires explicit blend_data injection."
            )
        if not objects:
            return None, None

        sc = scene or (blend_data.scenes[0] if len(blend_data.scenes) > 0 else None)
        coll = cls._ensure_wrapped_root_collection(objects, base_name, sc, blend_data)

        pivot_src, _, _, _ = PivotPreservationEngine.identify_pivots_and_sockets(coll)
        if pivot_src:
            return coll, pivot_src

        pivot_coords = _compute_objects_bottom_center(objects)
        pivot_obj = cls._spawn_bottom_pivot(base_name, pivot_coords, coll, blend_data)
        vl = _resolve_active_view_layer(context, sc)
        if vl:
            try:
                vl.update()
            except (RuntimeError, AttributeError) as exc:
                logger.error("View layer update failed: %s", exc)
                raise CollectionHierarchyError(f"View layer update failed: {exc}") from exc

        cls._parent_loose_objects_to_pivot(objects, pivot_obj, pivot_coords, has_view_layer=vl is not None)
        return coll, pivot_obj

    @staticmethod
    def _ensure_wrapped_root_collection(
        objects: list[bpy.types.Object],
        base_name: str,
        sc: bpy.types.Scene | None,
        blend_data: BlendData,
    ) -> bpy.types.Collection:
        """Links loose objects exclusively into the root asset collection."""
        coll = blend_data.collections.get(base_name)
        if coll is None:
            coll = blend_data.collections.new(base_name)
            if sc and sc.collection and sc.collection.children is not None:
                sc.collection.children.link(coll)

        coll["_is_lod_root"] = True
        for obj in objects:
            if obj.name not in coll.objects:
                coll.objects.link(obj)
            for c in list(obj.users_collection or []):
                if c != coll:
                    c.objects.unlink(obj)
            if sc and sc.collection and obj.name in sc.collection.objects:
                sc.collection.objects.unlink(obj)
        return coll

    @staticmethod
    def _spawn_bottom_pivot(
        base_name: str,
        pivot_coords: tuple[float, float, float],
        coll: bpy.types.Collection,
        blend_data: BlendData,
    ) -> bpy.types.Object:
        """Creates and links the root Pivot Empty at pivot_coords."""
        pivot_loc = Vector(pivot_coords) if Vector is not None else pivot_coords
        pivot_obj = blend_data.objects.new(f"{base_name}_Pivot", None)
        pivot_obj.empty_display_type = "ARROWS"
        pivot_obj.empty_display_size = 0.5
        pivot_obj.location = pivot_loc
        pivot_obj["is_pivot"] = True
        pivot_obj["_is_pivot"] = True
        coll.objects.link(pivot_obj)
        return pivot_obj

    @staticmethod
    def _parent_loose_objects_to_pivot(
        objects: list[bpy.types.Object],
        pivot_obj: bpy.types.Object,
        pivot_coords: tuple[float, float, float],
        *,
        has_view_layer: bool,
    ) -> None:
        """Parents top-level objects cleanly under pivot_obj preserving world transforms."""
        parent_inv: object = None
        if has_view_layer:
            parent_inv = invert_matrix_or_none(pivot_obj.matrix_world)
        elif Matrix is not None:
            parent_inv = invert_matrix_or_none(Matrix.Translation(pivot_coords))

        for obj in objects:
            if not obj.parent and obj != pivot_obj:
                obj.parent = pivot_obj
                if parent_inv is not None:
                    obj.matrix_parent_inverse = parent_inv


def _tag_root_collection_role(
    root_col: bpy.types.Collection,
    clean_asset: str,
    role_upper: str,
    scene_children: bpy.types.bpy_prop_collection[bpy.types.Collection],
) -> None:
    """Tags a root collection as MODEL_ROOT, INTERIOR, or VARIANT using longest-prefix parent match."""
    if clean_asset.endswith("_Interior"):
        root_col["_omnimesh_role"] = "INTERIOR"
        root_col["_omnimesh_parent"] = clean_asset[:-9]
        return

    is_explicit_variant = role_upper == "VARIANT"
    candidates = [c.name for c in scene_children if c.name != clean_asset and clean_asset.startswith(f"{c.name}_")]
    is_lod_suffix = any(clean_asset.endswith(f"_LOD{n}") for n in range(11))
    if is_explicit_variant or ("_" in clean_asset and not is_lod_suffix and bool(candidates)):
        root_col["_omnimesh_role"] = "VARIANT"
        if candidates:
            matching_parent = max(candidates, key=len)
            root_col["_omnimesh_parent"] = matching_parent
            root_col["_omnimesh_variant_id"] = clean_asset[len(matching_parent) + 1 :]
        return

    root_col["_omnimesh_role"] = "MODEL_ROOT"


def _ensure_child_collection(
    parent_col: bpy.types.Collection,
    name: str,
    blend_data: BlendData,
    label: str,
    *,
    unlink_from: bpy.types.Collection | None = None,
) -> bpy.types.Collection:
    """Retrieves or creates collection `name`, ensures linkage under `parent_col`, and prunes stray link."""
    col = blend_data.collections.get(name)
    if col is None:
        col = blend_data.collections.new(name)
        parent_col.children.link(col)
        return col

    if col.name not in parent_col.children:
        try:
            parent_col.children.link(col)
        except RuntimeError as exc:
            logger.error("%s collection link failed for '%s': %s", label, name, exc)
            raise CollectionHierarchyError(f"{label} collection link failed for '{name}': {exc}") from exc

    if unlink_from is not None and unlink_from != parent_col and col.name in unlink_from.children:
        try:
            unlink_from.children.unlink(col)
        except RuntimeError as exc:
            logger.error("%s collection unlink from root failed for '%s': %s", label, name, exc)
            raise CollectionHierarchyError(f"{label} collection unlink from root failed for '{name}': {exc}") from exc

    return col


def _resolve_role_subcollection_name(clean_asset: str, role: str, use_lod0_suffix: bool) -> str:
    """Computes the canonical OmniMesh subcollection name for a hierarchy role."""
    role_upper = role.upper()
    if role_upper == "LOD0":
        return f"{clean_asset}_LOD0" if use_lod0_suffix else f"{clean_asset}_Mesh"
    if role_upper.startswith("LOD"):
        return f"{clean_asset}_{role_upper}"
    if role_upper in _ROLE_SUFFIXES:
        return f"{clean_asset}{_ROLE_SUFFIXES[role_upper]}"
    return f"{clean_asset}_{role}"


def get_or_create_engine_import_collection(
    context_or_scene: bpy.types.Context | bpy.types.Scene | None,
    asset_name: str,
    role: str,
    use_lod0_suffix: bool = True,
    bpy_module: object = None,
    *,
    blend_data: BlendData,
) -> bpy.types.Collection | None:
    """Finds or creates a collection adhering to OmniMesh's neutral engine package hierarchy."""
    _ = bpy_module
    if blend_data is None:
        raise DependencyInjectionError("get_or_create_engine_import_collection requires explicit blend_data injection.")
    if not context_or_scene:
        return None

    try:
        scene = cast("bpy.types.Context", context_or_scene).scene
    except AttributeError:
        scene = cast("bpy.types.Scene", context_or_scene)
    if scene is None or scene.collection is None:
        return None

    clean_asset = asset_name.strip() or "Asset"
    role_upper = role.upper()
    root_col = _ensure_child_collection(scene.collection, clean_asset, blend_data, "Root")
    _tag_root_collection_role(root_col, clean_asset, role_upper, scene.collection.children)

    if role_upper in ("ROOT", "PACKAGE_ROOT", "MODEL_ROOT"):
        return root_col

    sub_name = _resolve_role_subcollection_name(clean_asset, role, use_lod0_suffix)
    parent_col = root_col
    if role_upper in _CONFIG_CHILD_ROLES:
        config_col = _ensure_child_collection(root_col, f"{clean_asset}_Config", blend_data, "Config")
        config_col["_omnimesh_role"] = "CONFIG"
        parent_col = config_col

    sub_col = _ensure_child_collection(parent_col, sub_name, blend_data, "Subcollection", unlink_from=root_col)
    sub_col["_omnimesh_role"] = role_upper
    return sub_col


class _DatablockContainerProto(Protocol):
    def get(self, key: str, default: object = None) -> object | None: ...
    def remove(self, item: object) -> None: ...
    def __contains__(self, item: object) -> bool: ...


def _get_datablock_container(blend_data: BlendData, obj_type: str) -> _DatablockContainerProto | None:
    """Maps an object type to its BlendData datablock collection in O(1)."""
    container: object | None = None
    try:
        if obj_type == "MESH":
            container = blend_data.meshes
        elif obj_type == "LIGHT":
            container = blend_data.lights
        elif obj_type == "CAMERA":
            container = blend_data.cameras
        elif obj_type == "ARMATURE":
            container = blend_data.armatures
        elif obj_type in ("CURVE", "FONT", "SURFACE"):
            container = blend_data.curves
        elif obj_type == "LATTICE":
            container = blend_data.lattices
        elif obj_type == "META":
            container = blend_data.metaballs
    except AttributeError:
        return None
    return cast(_DatablockContainerProto, container) if container is not None else None


def _remove_single_collection_object(obj: bpy.types.Object, blend_data: BlendData) -> None:
    """Unparents, removes an object, and releases its single-user datablock in O(1)."""
    for child in list(obj.children or []):
        if child:
            child.parent = None
    if obj.parent:
        obj.parent = None

    data_to_remove: bpy.types.ID | None = None
    data_name = ""
    data = obj.data
    if data is not None:
        users = data.users
        if isinstance(users, (int, float)) and users <= 1:
            data_to_remove = data
            data_name = data.name

    obj_type = obj.type if data_to_remove is not None else ""
    blend_data.objects.remove(obj, do_unlink=True)
    if data_to_remove is None:
        return

    container = _get_datablock_container(blend_data, obj_type)
    if container is None:
        return
    try:
        if container.get(data_name) is data_to_remove or data_to_remove in container:
            container.remove(data_to_remove)
    except (RuntimeError, ReferenceError, AttributeError) as exc:
        logger.error("Failed removing orphaned datablock %s: %s", data_to_remove, exc)
        raise CollectionHierarchyError(f"Failed removing orphaned datablock: {exc}") from exc


def safe_remove_collection_objects(
    col: bpy.types.Collection | None,
    bpy_module: object = None,
    predicate: Callable[[bpy.types.Object], bool] | None = None,
    *,
    blend_data: BlendData,
) -> int:
    """Safely removes collection objects matching predicate along with single-user datablocks."""
    _ = bpy_module
    if blend_data is None:
        raise DependencyInjectionError("safe_remove_collection_objects requires explicit blend_data injection.")
    if col is None:
        return 0

    removed = 0
    deselect_failed_count = 0
    last_deselect_err: str | None = None
    objs_to_remove = [o for o in list(col.objects) if o is not None and (predicate is None or predicate(o))]

    for obj in objs_to_remove:
        obj_name = "<unnamed>"
        try:
            obj_name = obj.name
            try:
                obj.select_set(False)
            except (RuntimeError, ReferenceError) as deselect_err:
                deselect_failed_count += 1
                last_deselect_err = f"{obj_name}: {deselect_err}"
            _remove_single_collection_object(obj, blend_data)
            removed += 1
        except CollectionHierarchyError:
            raise
        except (ReferenceError, AttributeError, RuntimeError) as exc:
            logger.error("Safe object removal exception: %s", exc)
            raise CollectionHierarchyError(f"Safe object removal failed for '{obj_name}': {exc}") from exc

    if deselect_failed_count > 0:
        logger.warning(
            "safe_remove_collection_objects completed with %d deselection warning(s); last: %s",
            deselect_failed_count,
            last_deselect_err,
        )
    return removed
