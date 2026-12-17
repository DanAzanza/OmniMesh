"""
OmniMesh glTF Ingestion & Assembly Engine.
Provides isolated multi-LOD glTF importation, collection redirection,
material deduplication, master armature retargeting, and OmniMesh LOD tier binding.
"""

from __future__ import annotations

import logging
from pathlib import Path
import re
from typing import TYPE_CHECKING, Protocol, cast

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

from .compat import (
    count_mesh_triangles as _compat_count_mesh_triangles,
    ensure_unique_mesh_data,
    get_lod_tool,
    remove_datablock_safe,
    run_cleanup_step,
)
from .exceptions import DependencyInjectionError, ImportPipelineError
from .hierarchy import get_or_create_engine_import_collection
from .msfs.project_scanner import MSFSProjectManifest

_CLICKSPOT_PATTERN = re.compile(
    r"^(collision_(button|knob|switch|lever|pedal|handle|door|hatch|cover|dial)|.*_clickspot|.*_trigger)",
    re.IGNORECASE,
)
_DEDUP_MAT_RE = re.compile(r"^(.*?)\.\d{3,}$")


class GLTFLODItemProtocol(Protocol):
    name: str
    lod_index: int
    level_index: int
    screen_size_pct: float
    generated_obj: bpy.types.Object | None
    actual_tris: int
    actual_triangles: int
    state: str


class GLTFLODCollectionProtocol(Protocol):
    def clear(self) -> None: ...
    def add(self) -> GLTFLODItemProtocol: ...


class GLTFSettingsProtocol(Protocol):
    export_base_name: str
    is_configured: bool
    lods: GLTFLODCollectionProtocol
    base_triangles: int
    cull_screen_size_pct: float
    active_lod_index: int


class _HasConstraintTarget(Protocol):
    target: bpy.types.Object | None


class _HasActiveLayerCollection(Protocol):
    active_layer_collection: bpy.types.LayerCollection | None


def find_layer_collection(
    layer_coll: bpy.types.LayerCollection | None,
    target_coll: bpy.types.Collection | None,
) -> bpy.types.LayerCollection | None:
    """Recursively traverses the LayerCollection hierarchy to find the one matching target_coll."""
    if not layer_coll or not target_coll:
        return None
    if layer_coll.collection == target_coll:
        return layer_coll
    for child in layer_coll.children:
        found = find_layer_collection(child, target_coll)
        if found:
            return found
    return None


def classify_imported_mesh_node(obj: bpy.types.Object | None, is_interior: bool = False) -> str:
    """Classifies an imported mesh node into RENDER_MESH, PHYSICS_COLLIDER, or INTERACTION_VOLUME."""
    if not obj or obj.type != "MESH":
        return "RENDER_MESH"
    if obj.get("_is_trigger") or obj.get("_omnimesh_role") == "INTERACTION_VOLUME":
        return "INTERACTION_VOLUME"
    if obj.get("_is_collider") or obj.get("_omnimesh_role") == "COLLIDER":
        return "PHYSICS_COLLIDER"

    name_lower = obj.name.lower()
    if (
        name_lower.startswith("interact_")
        or name_lower.endswith("-areacol")
        or "_clickspot" in name_lower
        or "_trigger" in name_lower
    ):
        return "INTERACTION_VOLUME"
    if name_lower.startswith(("ucx_", "ubx_", "usp_")) or name_lower.endswith("-colonly"):
        return "PHYSICS_COLLIDER"

    is_collision_named = name_lower.startswith("collision_")
    is_invisible_mat = _has_only_invisible_materials(cast("bpy.types.Mesh | None", obj.data))
    if not is_collision_named and not is_invisible_mat:
        return "RENDER_MESH"
    if _CLICKSPOT_PATTERN.search(obj.name):
        return "INTERACTION_VOLUME"

    dim = obj.dimensions
    diag = (dim.x**2 + dim.y**2 + dim.z**2) ** 0.5 if dim is not None else 1.0
    if is_interior and diag <= 0.45:
        return "INTERACTION_VOLUME"
    return "PHYSICS_COLLIDER"


def _has_only_invisible_materials(mesh_data: bpy.types.Mesh | None) -> bool:
    """Returns True if mesh_data has materials and every assigned material is marked invisible/MSFS=12."""
    if mesh_data is None or not mesh_data.materials:
        return False
    mats = [m for m in mesh_data.materials if m]
    return bool(mats and all(m.get("_omnimesh_invisible") or m.get("msfs_material_type") == 12 for m in mats))


def _link_if_missing(col: bpy.types.Collection | None, obj: bpy.types.Object) -> None:
    """Links obj into col only when not already linked."""
    if col is not None and col.objects is not None and obj.name not in col.objects:
        col.objects.link(obj)


def _route_imported_object(
    context: bpy.types.Context,
    obj: bpy.types.Object,
    target_collection: bpy.types.Collection | None,
    effective_asset: str,
    is_interior: bool,
    blend_data: BlendData,
    cleanup_warnings: list[str],
) -> None:
    """Routes a newly imported object to INTERACTIONS, COLLIDERS, or target_collection and unlinks extras."""
    mesh_role = classify_imported_mesh_node(obj, is_interior=is_interior)
    keep_col: bpy.types.Collection | None = target_collection

    if mesh_role == "INTERACTION_VOLUME":
        ensure_unique_mesh_data(obj)
        keep_col = get_or_create_engine_import_collection(
            context, effective_asset, "INTERACTIONS", blend_data=blend_data
        )
        _link_if_missing(keep_col, obj)
        obj.display_type = "WIRE"
        obj.show_wire = True
        obj["_omnimesh_role"] = "INTERACTION_VOLUME"
        obj["_is_trigger"] = True
    elif mesh_role == "PHYSICS_COLLIDER":
        ensure_unique_mesh_data(obj)
        keep_col = get_or_create_engine_import_collection(context, effective_asset, "COLLIDERS", blend_data=blend_data)
        _link_if_missing(keep_col, obj)
        obj.display_type = "WIRE"
        obj.show_wire = True
        obj["_omnimesh_role"] = "COLLIDER"
        obj["_is_collider"] = True
    else:
        _link_if_missing(target_collection, obj)

    for coll in list(obj.users_collection):
        if coll != keep_col:
            run_cleanup_step(
                cleanup_warnings,
                f"unlink:{obj.name}",
                lambda o=obj, c=coll: c.objects.unlink(o),
            )


def _cleanup_empty_import_collections(
    bdata_cols: bpy.types.BlendDataCollections | None,
    existing_collections: set[bpy.types.Collection],
    target_collection: bpy.types.Collection | None,
    cleanup_warnings: list[str],
) -> None:
    """Removes temporary empty collections spawned by Blender's glTF importer."""
    if bdata_cols is None:
        return
    new_collections = [c for c in bdata_cols if c not in existing_collections]
    for coll in new_collections:
        if coll != target_collection and len(coll.objects) == 0 and len(coll.children) == 0:
            run_cleanup_step(
                cleanup_warnings,
                f"remove_collection:{coll.name}",
                lambda cols_col=bdata_cols, c=coll: cols_col.remove(c),
            )


def _rollback_failed_gltf_import(
    blend_data: BlendData,
    existing_objects: set[bpy.types.Object],
    existing_collections: set[bpy.types.Collection],
) -> None:
    """Removes partially created objects and empty collections if glTF import raises midway."""
    bdata_objs = blend_data.objects
    if bdata_objs is not None:
        for obj in [o for o in list(bdata_objs) if o not in existing_objects]:
            remove_datablock_safe(bdata_objs, obj, do_unlink=True, label=f"rollback glTF object {obj.name}")
    _cleanup_empty_import_collections(blend_data.collections, existing_collections, None, [])


def _collect_object_redundant_armatures(
    obj: bpy.types.Object,
    master_armature: bpy.types.Object,
    redundant: set[bpy.types.Object],
) -> None:
    """Collects non-master Armatures referenced on a single object, its modifiers, or its constraints."""
    if obj.type == "ARMATURE" and obj != master_armature:
        redundant.add(obj)
    for mod in obj.modifiers or ():
        if mod.type != "ARMATURE":
            continue
        arm_mod = cast("bpy.types.ArmatureModifier", mod)
        if arm_mod.object is not None and arm_mod.object != master_armature:
            redundant.add(arm_mod.object)
    try:
        constraints = obj.constraints
    except AttributeError:
        return
    for con in constraints or ():
        try:
            con_target = cast(_HasConstraintTarget, con).target
        except AttributeError:
            continue
        if con_target is not None and con_target != master_armature and con_target.type == "ARMATURE":
            redundant.add(con_target)


def _collect_redundant_armatures(
    master_armature: bpy.types.Object,
    lod_objects: list[bpy.types.Object],
) -> set[bpy.types.Object]:
    """Collects non-master Armature objects referenced directly, via modifiers, or via constraints."""
    redundant: set[bpy.types.Object] = set()
    for obj in lod_objects:
        _collect_object_redundant_armatures(obj, master_armature, redundant)
    return redundant


def _reparent_preserving_bone_transform(obj: bpy.types.Object, master_armature: bpy.types.Object) -> None:
    """Reassigns obj.parent to master_armature while preserving parent_type, parent_bone, and inverse matrix."""
    try:
        orig_parent_type = obj.parent_type
        orig_parent_bone = obj.parent_bone
    except AttributeError:
        orig_parent_type = ""
        orig_parent_bone = ""
    try:
        orig_mpi = obj.matrix_parent_inverse.copy() if obj.matrix_parent_inverse is not None else None
    except AttributeError:
        orig_mpi = None

    obj.parent = master_armature
    if orig_parent_type:
        obj.parent_type = orig_parent_type
    if orig_parent_type == "BONE" and orig_parent_bone:
        obj.parent_bone = orig_parent_bone
    if orig_mpi is not None:
        obj.matrix_parent_inverse = orig_mpi


def _retarget_object_to_master(
    obj: bpy.types.Object,
    master_armature: bpy.types.Object,
    redundant_armatures: set[bpy.types.Object],
) -> int:
    """Retargets parent links, ARMATURE modifiers, and constraints on obj to master_armature."""
    if obj.parent is not None and obj.parent in redundant_armatures:
        _reparent_preserving_bone_transform(obj, master_armature)

    retargeted = 0
    for mod in obj.modifiers or ():
        if mod.type != "ARMATURE":
            continue
        arm_mod = cast("bpy.types.ArmatureModifier", mod)
        if arm_mod.object is not None and arm_mod.object != master_armature:
            arm_mod.object = master_armature
            retargeted += 1

    try:
        constraints = obj.constraints
    except AttributeError:
        constraints = ()
    for con in constraints or ():
        try:
            con_proto = cast(_HasConstraintTarget, con)
            if con_proto.target is not None and con_proto.target in redundant_armatures:
                con_proto.target = master_armature
        except AttributeError:
            continue
    return retargeted


class GLTFAssemblyEngine:
    """Handles isolated importation of glTF LODs and post-import pipeline optimizations."""

    @classmethod
    def import_gltf_into_collection(
        cls,
        context: bpy.types.Context | None,
        gltf_path: Path | str,
        target_collection: bpy.types.Collection | None,
        asset_name: str = "",
        is_interior: bool = False,
        *,
        blend_data: BlendData,
    ) -> list[bpy.types.Object]:
        """Imports a glTF file into target_collection while isolating created objects and triggers."""
        if blend_data is None:
            raise DependencyInjectionError("import_gltf_into_collection requires explicit blend_data injection.")
        if "\x00" in str(gltf_path):
            raise ImportPipelineError("Invalid glTF path containing null byte.")
        if not bpy or not context:
            return []

        path = Path(gltf_path).resolve()
        if not path.is_file():
            logger.warning("glTF file not found: %s", path)
            return []

        vl = context.view_layer
        target_lc = find_layer_collection(vl.layer_collection, target_collection)
        prev_active_lc = vl.active_layer_collection
        if target_lc is not None:
            vl.active_layer_collection = target_lc

        existing_objects = set(blend_data.objects) if blend_data.objects is not None else set()
        existing_collections = set(blend_data.collections) if blend_data.collections is not None else set()
        cleanup_warnings: list[str] = []

        try:
            bpy.ops.import_scene.gltf(filepath=str(path))
        except (RuntimeError, ValueError, AttributeError) as exc:
            _rollback_failed_gltf_import(blend_data, existing_objects, existing_collections)
            raise ImportPipelineError(f"Failed importing glTF '{path}': {exc}") from exc
        finally:
            if prev_active_lc is not None:
                vl_proto = cast(_HasActiveLayerCollection, vl)
                run_cleanup_step(
                    cleanup_warnings,
                    "restore_active_layer_collection",
                    lambda: setattr(vl_proto, "active_layer_collection", prev_active_lc),
                )

        new_objects = (
            [o for o in blend_data.objects if o not in existing_objects] if blend_data.objects is not None else []
        )
        effective_asset = asset_name or (target_collection.name if target_collection else "Asset").split("_")[0]
        for obj in new_objects:
            _route_imported_object(
                context, obj, target_collection, effective_asset, is_interior, blend_data, cleanup_warnings
            )

        _cleanup_empty_import_collections(
            blend_data.collections, existing_collections, target_collection, cleanup_warnings
        )
        if cleanup_warnings:
            logger.debug("glTF assembly cleanup notices: %s", "; ".join(cleanup_warnings))
        return new_objects

    @classmethod
    def deduplicate_materials(
        cls,
        objects: list[bpy.types.Object],
        *,
        blend_data: BlendData,
    ) -> int:
        """Remaps duplicate material datablocks (e.g. Mat.001) to canonical bases and purges orphans."""
        if blend_data is None:
            raise DependencyInjectionError("deduplicate_materials requires explicit blend_data injection.")
        bdata_mats = blend_data.materials
        if bdata_mats is None:
            return 0

        remapped_count = 0
        materials_to_check: set[bpy.types.Material] = set()
        for slot in (s for obj in objects for s in (obj.material_slots or ())):
            mat = slot.material
            if not mat:
                continue
            match = _DEDUP_MAT_RE.search(mat.name)
            if match and match.group(1) in bdata_mats:
                canonical_mat = bdata_mats[match.group(1)]
                if canonical_mat != mat:
                    slot.material = canonical_mat
                    materials_to_check.add(mat)
                    remapped_count += 1

        purge_warnings: list[str] = []
        for dup_mat in materials_to_check:
            if dup_mat.users == 0:
                run_cleanup_step(
                    purge_warnings,
                    f"purge_mat:{dup_mat.name}",
                    lambda mats=bdata_mats, m=dup_mat: mats.remove(m, do_unlink=True),
                )
        if purge_warnings:
            logger.debug("Duplicate material purge notices: %s", "; ".join(purge_warnings))
        return remapped_count

    @classmethod
    def retarget_armatures_to_master(
        cls,
        master_armature: bpy.types.Object | None,
        lod_objects: list[bpy.types.Object],
        *,
        blend_data: BlendData,
    ) -> int:
        """Retargets ARMATURE modifiers/parents/constraints to master_armature and removes duplicate rigs."""
        if blend_data is None:
            raise DependencyInjectionError("retarget_armatures_to_master requires explicit blend_data injection.")
        if not master_armature:
            return 0

        redundant_armatures = _collect_redundant_armatures(master_armature, lod_objects)
        retargeted_count = sum(
            _retarget_object_to_master(obj, master_armature, redundant_armatures) for obj in lod_objects
        )

        bdata_objs = blend_data.objects
        bdata_armatures = blend_data.armatures
        for arm_obj in redundant_armatures:
            if arm_obj == master_armature or bdata_objs is None:
                continue
            try:
                arm_name = arm_obj.name
                arm_data = cast("bpy.types.Armature | None", arm_obj.data)
            except (RuntimeError, ReferenceError, AttributeError):
                continue
            if remove_datablock_safe(bdata_objs, arm_obj, do_unlink=True, label=f"redundant armature {arm_name}"):
                if arm_data is not None and bdata_armatures is not None:
                    remove_datablock_safe(
                        bdata_armatures, arm_data, only_if_unused=True, label=f"armature data {arm_name}"
                    )
        return retargeted_count


def count_mesh_triangles(mesh_obj: bpy.types.Object | None) -> int:
    """Calculates total triangle count for a mesh object."""
    if not mesh_obj or mesh_obj.type != "MESH" or mesh_obj.data is None:
        return 0
    mesh = cast("bpy.types.Mesh | None", mesh_obj.data)
    if mesh is None:
        return 0
    tris = _compat_count_mesh_triangles(mesh)
    if tris > 0:
        return tris
    try:
        return len(mesh.polygons)
    except (AttributeError, RuntimeError, ReferenceError, TypeError):
        return 0


def bind_manifest_to_omnimesh(
    context: bpy.types.Context | None,
    manifest: MSFSProjectManifest,
    lod_mesh_map: dict[int, list[bpy.types.Object]],
) -> None:
    """Binds imported LOD meshes and screen sizes to OmniMesh's scene LOD properties."""
    if not bpy or not context or not context.scene:
        return
    props: GLTFSettingsProtocol | None = cast("GLTFSettingsProtocol | None", get_lod_tool(context.scene))
    if not props:
        return

    props.export_base_name = manifest.asset_name
    props.is_configured = True
    model_info = manifest.exterior_model or next(iter(manifest.models.values()), None)
    lod_infos = sorted(model_info.lods, key=lambda info: info.min_size, reverse=True) if model_info else []

    props.lods.clear()
    max_tier_key = (max(lod_mesh_map.keys()) + 1) if lod_mesh_map else 0
    total_tiers = max(len(lod_infos), max_tier_key)

    base_meshes = lod_mesh_map.get(0, [])
    props.base_triangles = sum(count_mesh_triangles(m) for m in base_meshes if m.type == "MESH")

    for i in range(total_tiers):
        item = props.lods.add()
        item.name = f"LOD{i}"
        item.lod_index = i
        item.level_index = i
        if i == 0:
            item.screen_size_pct = 100.0
        elif i - 1 < len(lod_infos):
            item.screen_size_pct = max(0.01, min(100.0, lod_infos[i - 1].min_size))
        else:
            item.screen_size_pct = 50.0 / (2 ** (i - 1))

        tier_meshes = lod_mesh_map.get(i, [])
        primary_mesh = next((m for m in tier_meshes if m.type == "MESH"), None)
        if primary_mesh is not None:
            item.generated_obj = primary_mesh
            tier_tris = sum(count_mesh_triangles(m) for m in tier_meshes if m.type == "MESH")
            item.actual_tris = tier_tris
            item.actual_triangles = tier_tris
            item.state = "SOURCE" if i == 0 else "BAKED"
        else:
            item.state = "PLANNED"

    if lod_infos:
        props.cull_screen_size_pct = max(0.0, min(10.0, lod_infos[-1].min_size))
    props.active_lod_index = 0
