"""Setup, camera/bounds, sync-check, and cleanup helpers for OmniMesh LOD generation."""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, cast

from .hierarchy import CollectionCloneDAG
from .lod_protocols import LODSettingsProtocol, LODTierProtocol
from .metrics import compute_bounding_sphere, compute_vertical_fov
from .pivot import PivotPreservationEngine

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
    _, radius = compute_bounding_sphere(all_coords)

    render = scene.render
    cam = scene.camera
    cam_data = cast("bpy.types.Camera", cam.data) if cam and cam.type == "CAMERA" and cam.data else None
    cam_angle = cam_data.angle if cam_data is not None else math.radians(60.0)
    sensor_fit = cam_data.sensor_fit if cam_data is not None else "AUTO"
    aspect_ratio = render.resolution_x / max(1, render.resolution_y)
    fov_v = compute_vertical_fov(cam_angle, aspect_ratio, sensor_fit)
    return radius, fov_v


def is_tier_in_sync(tier: LODTierProtocol, tier_coll: bpy.types.Collection | None) -> bool:
    """Returns True if an existing baked LOD tier collection still matches target_tris_pct."""
    last_target = float(tier.last_baked_target_pct)
    has_mesh_in_scene = bool(tier_coll and tier_coll.objects)
    return has_mesh_in_scene and last_target > 0.0 and abs(tier.target_tris_pct - last_target) <= 0.01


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


def cleanup_shared_reference_mesh(
    shared_ref_merged_obj: bpy.types.Object | None,
    *,
    blend_data: BlendData,
) -> str | None:
    """Removes the temporary merged LOD0 reference object/mesh, returning any error string."""
    bdata_objs = blend_data.objects if blend_data else None
    if not shared_ref_merged_obj or not bdata_objs:
        return None
    ref_mesh = cast("bpy.types.Mesh | None", shared_ref_merged_obj.data)
    try:
        bdata_objs.remove(shared_ref_merged_obj, do_unlink=True)
        bdata_meshes = blend_data.meshes if blend_data else None
        if ref_mesh and ref_mesh.users == 0 and bdata_meshes:
            bdata_meshes.remove(ref_mesh)
        return None
    except (RuntimeError, ReferenceError, AttributeError) as exc:
        logger.error("Cleanup shared_ref_merged_obj exception: %s", exc)
        return f"{shared_ref_merged_obj.name}: {exc}"
