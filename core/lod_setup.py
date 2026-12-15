"""Setup, camera/bounds, metadata, and object-cloning helpers for OmniMesh LOD generation."""

from __future__ import annotations

from collections.abc import Sequence
import logging
import math
from typing import TYPE_CHECKING, cast

from .compat import get_lod_tool, invert_matrix_or_none
from .exceptions import OmniMeshError
from .hierarchy import CollectionCloneDAG, safe_remove_collection_objects
from .lod_protocols import LODSettingsProtocol, LODTierProtocol
from .metrics import compute_bounding_sphere, compute_vertical_fov
from .pivot import PivotPreservationEngine
from .units import bu_to_meters, get_scene_unit_scale

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import bpy
    from bpy.types import BlendData
    from mathutils import Vector
else:
    try:
        import bpy
        from mathutils import Vector
    except ImportError:
        bpy = None
        Vector = None
    BlendData = object


def resolve_source_collection_and_pivot(
    context: bpy.types.Context,
    mesh_objs: list[bpy.types.Object],
    armature_obj: bpy.types.Object | None,
    base_name: str,
    *,
    blend_data: BlendData,
) -> tuple[bpy.types.Collection, bpy.types.Object | None]:
    """Resolves the asset's LOD0 source collection and pivot empty, auto-wrapping loose meshes."""
    src_coll = None
    if context.collection and context.collection != context.scene.collection and context.collection.name == base_name:
        src_coll = context.collection
    elif mesh_objs and mesh_objs[0].users_collection:
        for col in mesh_objs[0].users_collection:
            if col.name in (base_name, f"{base_name}_LOD0") and col != context.scene.collection:
                src_coll = col
                break

    if not src_coll or src_coll.name not in (base_name, f"{base_name}_LOD0"):
        wrap_objs = list(mesh_objs)
        if armature_obj and armature_obj not in wrap_objs:
            wrap_objs.append(armature_obj)
        wrapped_coll, wrapped_pivot = CollectionCloneDAG.wrap_loose_objects_into_root_collection(
            wrap_objs, base_name, scene=context.scene, context=context, blend_data=blend_data
        )
        if wrapped_coll is None:
            raise RuntimeError(f"Failed to wrap loose objects into '{base_name}' source collection.")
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
        obj_data = cast("bpy.types.Mesh | None", obj.data)
        if obj.bound_box and Vector is not None:
            all_coords.extend([obj.matrix_world @ Vector(b) for b in obj.bound_box])
        elif obj_data and obj_data.vertices:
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


def cleanup_stale_lod_collections(
    base_name: str,
    keep_tier_count: int,
    *,
    skip_tier_idx: int | None = None,
    blend_data: BlendData,
) -> int:
    """Removes obsolete {base_name}_LOD{k} collections where k >= keep_tier_count (e.g. after reducing tier count)."""
    bdata_colls = blend_data.collections if blend_data else None
    if not base_name or keep_tier_count < 1 or bdata_colls is None:
        return 0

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

    if not stale_targets:
        return 0

    parent_colls = [c for c in list(bdata_colls) if c not in stale_targets]
    bdata_scenes = list(blend_data.scenes) if blend_data.scenes is not None else []
    for scene in bdata_scenes:
        if scene.collection is not None:
            parent_colls.append(scene.collection)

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
    lods_list: list[LODTierProtocol],
) -> None:
    """Populates summary base/final triangle counts and reduction percentage on scene settings."""
    if not lods_list or props is None:
        return
    base_tris_val = lods_list[0].actual_tris or lods_list[0].target_tris or 1
    final_tris_val = lods_list[-1].actual_tris or lods_list[-1].target_tris or 1
    reduction_pct = max(0.0, (1.0 - final_tris_val / float(base_tris_val)) * 100.0)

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
    bdata_objs = blend_data.objects if blend_data else None
    existing = bdata_objs.get(obj_name) if bdata_objs else None
    if not existing or existing in protected_objs or not bdata_objs:
        return
    old_mesh = cast("bpy.types.Mesh | None", existing.data)
    bdata_objs.remove(existing, do_unlink=True)
    bdata_meshes = blend_data.meshes if blend_data else None
    if old_mesh and old_mesh.users == 0 and bdata_meshes:
        try:
            bdata_meshes.remove(old_mesh)
        except (RuntimeError, ReferenceError, AttributeError) as exc:
            logger.error("Failed deallocating orphan mesh %s: %s", old_mesh.name, exc)
            raise OmniMeshError(f"Failed removing old mesh '{old_mesh.name}': {exc}") from exc


def _assign_tier_pivot_parent(
    lod_obj: bpy.types.Object,
    source_obj: bpy.types.Object,
    tier_pivot: bpy.types.Object,
    prev_pivots: tuple[bpy.types.Object | None, ...],
) -> None:
    """Parents cloned mesh to tier_pivot while preserving exact world-space transform."""
    lod_parent = lod_obj.parent
    inv_pivot = invert_matrix_or_none(tier_pivot.matrix_world)
    if lod_parent is None:
        if inv_pivot is not None:
            lod_obj.parent = tier_pivot
            lod_obj.matrix_parent_inverse = inv_pivot
        return

    pivot_names = {p.name for p in prev_pivots if p is not None}
    is_parent_pivot = lod_parent in prev_pivots or lod_parent.name in pivot_names or "pivot" in lod_parent.name.lower()
    if not is_parent_pivot:
        return

    lod_obj.parent = tier_pivot
    if inv_pivot is None or lod_parent.matrix_world is None:
        lod_obj.matrix_parent_inverse = source_obj.matrix_parent_inverse.copy()
        return

    try:
        lod_obj.matrix_parent_inverse = inv_pivot @ lod_parent.matrix_world @ source_obj.matrix_parent_inverse
    except (TypeError, AttributeError):
        lod_obj.matrix_parent_inverse = source_obj.matrix_parent_inverse.copy()


def clone_mesh_object(
    source_obj: bpy.types.Object,
    new_name: str,
    tier_coll: bpy.types.Collection | None,
    tier_pivot: bpy.types.Object | None,
    prev_pivots: tuple[bpy.types.Object | None, ...],
    context: bpy.types.Context | None,
) -> bpy.types.Object | None:
    """Clones a source mesh object and its mesh datablock into tier_coll with pivot parenting."""
    lod_obj = source_obj.copy()
    if lod_obj is None:
        return None
    src_data = cast("bpy.types.Mesh | None", source_obj.data)
    lod_mesh = cast("bpy.types.Mesh", src_data.copy() if src_data else src_data)
    lod_obj.data = lod_mesh
    lod_obj.name = new_name
    if lod_obj.data:
        lod_obj.data.name = f"{new_name}_Mesh"
    if tier_coll:
        tier_coll.objects.link(lod_obj)

    if tier_pivot:
        if context and context.view_layer is not None:
            context.view_layer.update()
        _assign_tier_pivot_parent(lod_obj, source_obj, tier_pivot, prev_pivots)

    if context and context.view_layer is not None:
        context.view_layer.update()
    return lod_obj
