"""Setup, camera/bounds, metadata, and object-cloning helpers for OmniMesh LOD generation."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
import logging
import math
from typing import TYPE_CHECKING, cast

from .compat import Vector, get_lod_tool, invert_matrix_or_none
from .exceptions import CollectionHierarchyError, DependencyInjectionError
from .hierarchy import CollectionCloneDAG, safe_remove_collection_objects
from .lod_protocols import LODSettingsProtocol, LODTierProtocol
from .metrics import compute_bounding_sphere, compute_vertical_fov
from .pivot import PivotPreservationEngine
from .units import bu_to_meters, get_scene_unit_scale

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


def _find_existing_source_collection(
    context: bpy.types.Context,
    mesh_objs: list[bpy.types.Object],
    base_name: str,
) -> bpy.types.Collection | None:
    """Finds an existing asset LOD0/root collection from context or source object membership."""
    valid_names = {base_name, f"{base_name}_LOD0"}
    scene_coll = context.scene.collection if context.scene is not None else None
    if context.collection is not None and context.collection != scene_coll and context.collection.name in valid_names:
        return context.collection
    if not mesh_objs or not mesh_objs[0].users_collection:
        return None
    for col in mesh_objs[0].users_collection:
        if col.name in valid_names and col != scene_coll:
            return col
    return None


def resolve_source_collection_and_pivot(
    context: bpy.types.Context,
    mesh_objs: list[bpy.types.Object],
    armature_obj: bpy.types.Object | None,
    base_name: str,
    *,
    blend_data: BlendData,
) -> tuple[bpy.types.Collection, bpy.types.Object | None]:
    """Resolves the asset's LOD0 source collection and pivot empty, auto-wrapping loose meshes."""
    if blend_data is None:
        raise DependencyInjectionError(
            "blend_data must be provided explicitly to resolve_source_collection_and_pivot. "
            "Pass context.blend_data or an explicit BlendData instance."
        )
    src_coll = _find_existing_source_collection(context, mesh_objs, base_name)
    if src_coll is None:
        wrap_objs = list(mesh_objs)
        if armature_obj is not None and armature_obj not in wrap_objs:
            wrap_objs.append(armature_obj)
        wrapped_coll, wrapped_pivot = CollectionCloneDAG.wrap_loose_objects_into_root_collection(
            wrap_objs, base_name, scene=context.scene, context=context, blend_data=blend_data
        )
        if wrapped_coll is None:
            raise CollectionHierarchyError(
                f"Failed to wrap loose objects into '{base_name}' source collection. "
                "Ensure at least one valid mesh object and active scene are present."
            )
        return wrapped_coll, wrapped_pivot

    root_pivot, _, _, _ = PivotPreservationEngine.identify_pivots_and_sockets(src_coll)
    return src_coll, root_pivot


def compute_scene_camera_fov_and_bounds(
    scene: bpy.types.Scene,
    mesh_objs: list[bpy.types.Object],
) -> tuple[float, float]:
    """Computes the composite bounding sphere radius (m) and camera vertical FOV (radians)."""
    all_coords = []
    for obj in mesh_objs:
        if obj.matrix_world is None:
            continue
        obj_data = cast("bpy.types.Mesh | None", obj.data)
        if obj.bound_box and Vector is not None:
            all_coords.extend([obj.matrix_world @ Vector(b) for b in obj.bound_box])
        elif obj_data is not None and obj_data.vertices:
            all_coords.extend([obj.matrix_world @ v.co for v in obj_data.vertices])
    _, radius_bu = compute_bounding_sphere(all_coords)
    radius = bu_to_meters(radius_bu, get_scene_unit_scale(scene))

    render = scene.render
    cam = scene.camera
    cam_data = cast("bpy.types.Camera", cam.data) if cam and cam.type == "CAMERA" and cam.data else None
    cam_angle = cam_data.angle if cam_data is not None else math.radians(60.0)
    sensor_fit = cam_data.sensor_fit if cam_data is not None else "AUTO"
    aspect_ratio = render.resolution_x / max(1, render.resolution_y)
    fov_v = compute_vertical_fov(cam_angle, aspect_ratio, sensor_fit)
    return radius, fov_v


def _find_stale_lod_collections(
    bdata_colls: Iterable[bpy.types.Collection],
    base_name: str,
    keep_tier_count: int,
    skip_tier_idx: int | None,
) -> list[bpy.types.Collection]:
    """Collects {base_name}_LOD{k} collections whose tier index meets or exceeds keep_tier_count."""
    prefix = f"{base_name}_LOD"
    stale_targets: list[bpy.types.Collection] = []
    for coll in list(bdata_colls):
        coll_name = str(coll.name)
        if not coll_name.startswith(prefix):
            continue
        suffix = coll_name[len(prefix) :]
        if not suffix.isascii() or not suffix.isdigit():
            continue
        tier_idx = int(suffix)
        if tier_idx >= keep_tier_count and tier_idx != skip_tier_idx:
            stale_targets.append(coll)
    return stale_targets


def _collect_parent_collections(
    blend_data: BlendData,
    excluded: set[bpy.types.Collection],
) -> list[bpy.types.Collection]:
    """Collects all non-excluded collections and scene master collections that may hold child links."""
    bdata_colls = list(blend_data.collections) if blend_data.collections is not None else []
    parent_colls = [c for c in bdata_colls if c not in excluded]
    bdata_scenes = list(blend_data.scenes) if blend_data.scenes is not None else []
    for scene in bdata_scenes:
        if scene.collection is not None:
            parent_colls.append(scene.collection)
    return parent_colls


def cleanup_stale_lod_collections(
    base_name: str,
    keep_tier_count: int,
    *,
    skip_tier_idx: int | None = None,
    blend_data: BlendData,
) -> int:
    """Removes obsolete {base_name}_LOD{k} collections where k >= keep_tier_count (e.g. after reducing tier count)."""
    if blend_data is None:
        raise DependencyInjectionError(
            "blend_data must be provided explicitly to cleanup_stale_lod_collections. "
            "Pass context.blend_data or an explicit BlendData instance."
        )
    bdata_colls = blend_data.collections
    if not base_name or keep_tier_count < 1 or bdata_colls is None:
        return 0

    stale_targets = _find_stale_lod_collections(bdata_colls, base_name, keep_tier_count, skip_tier_idx)
    if not stale_targets:
        return 0

    parent_colls = _collect_parent_collections(blend_data, set(stale_targets))
    removed_count = 0
    for stale_coll in stale_targets:
        safe_remove_collection_objects(stale_coll, blend_data=blend_data)
        for parent_coll in parent_colls:
            if parent_coll.children is not None and stale_coll.name in parent_coll.children:
                parent_coll.children.unlink(stale_coll)
        bdata_colls.remove(stale_coll)
        removed_count += 1

    return removed_count


def resolve_impostor_slot_index(lods: Sequence[LODTierProtocol], *, replace_last_lod: bool) -> int:
    """Returns the sequential LODn tier index reserved for the asset's impostor."""
    geom_count = sum(1 for tier in lods if not bool(tier.is_impostor))
    if geom_count == len(lods) and replace_last_lod and len(lods) > 1:
        geom_count -= 1
    return max(1, geom_count)


def update_lod_summary_metrics(
    props: LODSettingsProtocol | None,
    lods_list: Sequence[LODTierProtocol],
) -> None:
    """Populates summary base/final triangle counts and reduction percentage on scene settings."""
    if not lods_list or props is None:
        return
    base_tris_val = max(1, int(lods_list[0].actual_tris or lods_list[0].target_tris or 1))
    last_tier = lods_list[-1]
    raw_final = int(last_tier.actual_tris or last_tier.target_tris or 0)
    final_tris_val = max(0, raw_final)
    reduction_pct = max(0.0, min(100.0, (1.0 - final_tris_val / float(base_tris_val)) * 100.0))

    props.last_generated_base_tris = base_tris_val
    props.last_generated_final_tris = final_tris_val
    props.last_generated_reduction_pct = reduction_pct
    props.last_generated_tier_count = len(lods_list)


def mark_lod_metadata(obj: bpy.types.Object, root_obj: bpy.types.Object | None, tier_idx: int) -> None:
    """Populates OmniMesh LOD object metadata when the PropertyGroup extension is registered."""
    lod_tool_meta = get_lod_tool(obj)
    if lod_tool_meta is not None:
        lod_tool_meta.lod_root_object = root_obj
        lod_tool_meta.is_generated_lod = True
        lod_tool_meta.lod_index = tier_idx


def remove_existing_tier_object(
    obj_name: str,
    protected_objs: tuple[bpy.types.Object, ...],
    *,
    blend_data: BlendData,
) -> None:
    """Removes a pre-existing object with the target tier name and frees orphaned mesh data."""
    if blend_data is None:
        raise DependencyInjectionError(
            "blend_data must be provided explicitly to remove_existing_tier_object. "
            "Pass context.blend_data or an explicit BlendData instance."
        )
    bdata_objs = blend_data.objects
    existing = bdata_objs.get(obj_name) if bdata_objs is not None else None
    if existing is None or existing in protected_objs or bdata_objs is None:
        return
    is_mesh = existing.type == "MESH"
    old_mesh = cast("bpy.types.Mesh | None", existing.data) if is_mesh else None
    old_mesh_name = str(old_mesh.name) if old_mesh is not None else obj_name
    try:
        bdata_objs.remove(existing, do_unlink=True)
        bdata_meshes = blend_data.meshes
        if is_mesh and old_mesh is not None and old_mesh.users == 0 and bdata_meshes is not None:
            bdata_meshes.remove(old_mesh)
    except (RuntimeError, ReferenceError, AttributeError) as exc:
        raise CollectionHierarchyError(
            f"Failed removing stale tier object/mesh '{old_mesh_name}': {exc}. "
            "Verify the datablock is not protected by an external driver or linked library."
        ) from exc


def _assign_tier_pivot_parent(
    lod_obj: bpy.types.Object,
    source_obj: bpy.types.Object,
    tier_pivot: bpy.types.Object,
    prev_pivots: tuple[bpy.types.Object | None, ...],
) -> None:
    """Parents cloned mesh to tier_pivot while preserving exact world-space transform."""
    lod_parent = lod_obj.parent
    inv_pivot = invert_matrix_or_none(tier_pivot.matrix_world)
    if inv_pivot is None:
        logger.warning(
            "Singular pivot transform on '%s'; cannot preserve exact pivot offset for '%s'.",
            tier_pivot.name,
            lod_obj.name,
        )
    if lod_parent is None:
        if inv_pivot is not None:
            lod_obj.parent = tier_pivot
            lod_obj.matrix_parent_inverse = inv_pivot
        return

    pivot_names = {p.name for p in prev_pivots if p is not None}
    if lod_parent not in prev_pivots and lod_parent.name not in pivot_names:
        return

    lod_obj.parent = tier_pivot
    src_inv = source_obj.matrix_parent_inverse
    if src_inv is None:
        return
    if inv_pivot is None or lod_parent.matrix_world is None:
        lod_obj.matrix_parent_inverse = src_inv.copy()
        return

    try:
        lod_obj.matrix_parent_inverse = inv_pivot @ lod_parent.matrix_world @ src_inv
    except (TypeError, AttributeError):
        lod_obj.matrix_parent_inverse = src_inv.copy()


def clone_mesh_object(
    source_obj: bpy.types.Object,
    new_name: str,
    tier_coll: bpy.types.Collection | None,
    tier_pivot: bpy.types.Object | None,
    prev_pivots: tuple[bpy.types.Object | None, ...],
    context: bpy.types.Context | None,
) -> bpy.types.Object | None:
    """Clones a source mesh object and its mesh datablock into tier_coll with pivot parenting."""
    src_data = cast("bpy.types.Mesh | None", source_obj.data)
    if src_data is None:
        logger.warning("Skipping LOD clone for '%s': source object has no mesh data.", source_obj.name)
        return None
    lod_mesh = src_data.copy()
    if lod_mesh is None:
        logger.warning("Skipping LOD clone for '%s': mesh data.copy() returned None.", source_obj.name)
        return None
    lod_obj = source_obj.copy()
    if lod_obj is None:
        return None
    lod_obj.data = lod_mesh
    lod_obj.name = new_name
    lod_mesh.name = f"{new_name}_Mesh"
    if tier_coll is not None:
        tier_coll.objects.link(lod_obj)

    if tier_pivot is not None:
        if context is not None and context.view_layer is not None:
            context.view_layer.update()
        _assign_tier_pivot_parent(lod_obj, source_obj, tier_pivot, prev_pivots)

    if context is not None and context.view_layer is not None:
        context.view_layer.update()
    return lod_obj
