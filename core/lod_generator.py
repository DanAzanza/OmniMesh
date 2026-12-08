"""
OmniMesh Core LOD Generation Engine.
Implements the cascading multi-stage geometry decimation, collection cloning,
modifier evaluation, topological repair, and bone pruning pipeline.
"""

from __future__ import annotations

from collections.abc import Callable
import logging
from typing import TYPE_CHECKING, cast

from .decimator import DecimateDelimit, MeshDecimator
from .exceptions import DecimationError, OmniMeshError
from .hierarchy import CollectionCloneDAG, LayerCollectionGuard, MeshMergeEngine, safe_remove_collection_objects
from .lod_protocols import LODSettingsProtocol, LODTierProtocol
from .lod_setup import (
    cleanup_shared_reference_mesh,
    clone_mesh_object,
    compute_scene_camera_fov_and_bounds,
    is_tier_in_sync,
    mark_lod_metadata,
    remove_existing_tier_object,
    resolve_source_collection_and_pivot,
    update_lod_summary_metrics,
)
from .lod_stats import _compute_lod0_stats, _count_triangles
from .material_analyzer import MSFSMaterialAnalyzer, MSFSMaterialKind
from .materials import MaterialOptimizer
from .metrics import CoupledTolerances, compute_coupled_tolerances, compute_distance_from_screen_size
from .modifiers import ModifierManager
from .normals import NormalManager
from .occlusion import HardenedOcclusionCuller
from .pivot import PivotPreservationEngine
from .rigging import KinematicBonePruner, WeightSanitizer
from .sanitizer import MeshSanitizer, SanitizeOptions
from .slender import SlenderFeatureCuller

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import bmesh
    import bpy
    from bpy.types import BlendData
else:
    try:
        import bmesh
        import bpy
        from bpy.types import BlendData
    except ImportError:
        bpy = None
        bmesh = None
        BlendData = object


def _compute_local_merge_dist(obj: bpy.types.Object, world_dist: float) -> float:
    """Converts a world-space merge threshold into object-local space using mean world scale."""
    if world_dist <= 1e-8:
        return 0.0
    if obj.matrix_world is None:
        return world_dist
    try:
        scale = obj.matrix_world.to_scale()
        avg_scale = (abs(float(scale[0])) + abs(float(scale[1])) + abs(float(scale[2]))) / 3.0
    except (AttributeError, TypeError, ValueError, IndexError):
        return world_dist
    return world_dist / avg_scale if avg_scale > 1e-6 else world_dist


def _sanitize_and_decimate_tier_mesh(
    target_obj: bpy.types.Object,
    target_mesh: bpy.types.Mesh,
    tier: LODTierProtocol,
    tier_idx: int,
    desired_lod0_ratio: float,
    lod0_source_tris: int,
    tolerances: CoupledTolerances,
    props: LODSettingsProtocol,
    render: bpy.types.RenderSettings,
    radius: float,
    fov_v: float,
    armature_obj: bpy.types.Object | None,
    context: bpy.types.Context | None,
    *,
    is_from_lod0: bool = True,
) -> int:
    """Runs one-time sanitize & occlusion, world-space slender culling, SSE vertex welding, pruning, and Collapse QEM."""
    bm = bmesh.new()
    culled_slender_count = 0
    try:
        bm.from_mesh(target_mesh)
        if is_from_lod0:
            MeshSanitizer.sanitize_mesh_full(bm, options=SanitizeOptions())

        if bool(props.enable_occlusion_culling) and tier_idx == int(props.occlusion_lod_start):
            HardenedOcclusionCuller.cull_interior_faces(
                target_obj,
                bm,
                ray_density=int(props.occlusion_ray_density),
                evaluate_alpha=bool(props.occlusion_evaluate_alpha),
                delta_world=tolerances.delta_world,
            )

        if bool(props.enable_slender_culling):
            res_slender = SlenderFeatureCuller.cull_slender_features(
                bm,
                screen_size_pct=float(tier.screen_size_pct),
                resolution_y=render.resolution_y,
                root_radius_m=radius,
                tau_sse=float(props.tau_sse),
                protect_silhouettes=bool(props.preserve_silhouette),
                world_matrix=target_obj.matrix_world,
            )
            culled_slender_count += res_slender.get("culled_islands", 0)

        local_merge_dist = _compute_local_merge_dist(target_obj, tolerances.epsilon_merge)
        if local_merge_dist > 1e-8:
            merged_verts = MeshSanitizer.merge_doubles_boundary_safe(bm, dist=local_merge_dist)
            if merged_verts > 0:
                MeshSanitizer.clean_loose_and_degenerates(bm)

        bm.to_mesh(target_mesh)
    finally:
        bm.free()
    target_mesh.update()

    # Consolidate micro-materials and prune sub-pixel distal bones BEFORE QEM decimation
    MaterialOptimizer.consolidate_micro_materials(
        target_obj,
        area_crit=tolerances.area_crit,
        preserve_slot_indexing=bool(props.preserve_slot_indexing),
    )

    if armature_obj and len(target_obj.vertex_groups) > 0 and bool(props.enable_bone_pruning):
        screen_dist_m = (
            float(tier.distance_m)
            if float(tier.distance_m) > 0.0
            else compute_distance_from_screen_size(radius, float(tier.screen_size_pct) / 100.0, fov_v)
        )
        KinematicBonePruner.prune_kinematic_subtrees(
            target_obj,
            armature_obj,
            screen_distance_m=screen_dist_m,
            fov_v_rad=fov_v,
            resolution_y=render.resolution_y,
            pixel_threshold=1.5,
        )

    # Conditional polygon reduction relative to LOD0 budget (only reduce if needed)
    target_tris = max(1, int(round(lod0_source_tris * desired_lod0_ratio))) if lod0_source_tris > 0 else 0
    current_tris = _count_triangles(target_mesh)
    needs_reduction = desired_lod0_ratio < 0.999 and (target_tris == 0 or current_tris > target_tris)

    if needs_reduction:
        effective_qem_ratio = (
            target_tris / float(current_tris) if (target_tris > 0 and current_tris > 0) else desired_lod0_ratio
        )
        effective_qem_ratio = max(0.001, min(1.0, effective_qem_ratio))

        delimit: set[DecimateDelimit] = set()
        if bool(props.pin_uv_seams):
            delimit.add("UV")
        if bool(props.pin_material_borders):
            delimit.add("MATERIAL")

        MeshDecimator.execute_decimate_qem(
            target_obj,
            effective_qem_ratio,
            use_curvature_weight=False,
            delimit=delimit,
            context=context,
        )

    return culled_slender_count


def _finalize_tier_armature_and_metrics(
    target_obj: bpy.types.Object,
    target_mesh: bpy.types.Mesh,
    source_ref_obj: bpy.types.Object | None,
    armature_obj: bpy.types.Object | None,
    tier_idx: int,
    max_influences: int,
) -> tuple[int, int]:
    """Clamps skin weights after QEM, updates mesh, and stamps LOD metadata."""
    if armature_obj and len(target_obj.vertex_groups) > 0:
        WeightSanitizer.normalize_and_clamp_weights(target_obj, max_influences=max_influences)

    target_mesh.update()
    mark_lod_metadata(target_obj, source_ref_obj, tier_idx)
    return _count_triangles(target_mesh), len(target_obj.material_slots)


def _resolve_desired_ratio(
    tier: LODTierProtocol,
    tier_idx: int,
    tolerances: CoupledTolerances,
    props: LODSettingsProtocol,
    is_decal: bool = False,
) -> float:
    """Computes desired LOD0-relative triangle ratio, respecting decal preservation floors."""
    target_tris_pct = float(tier.target_tris_pct)
    desired_ratio = target_tris_pct / 100.0 if target_tris_pct > 0.0 else tolerances.qem_ratio
    if is_decal and bool(props.msfs_preserve_decals):
        desired_ratio = max(desired_ratio, 0.75 if tier_idx <= 2 else 0.5)
    return desired_ratio


def _process_merged_tier(
    tier_coll: bpy.types.Collection | None,
    tier_in: LODTierProtocol,
    tier_idx: int,
    base_name: str,
    cascade_source_objs: list[bpy.types.Object],
    lod0_mesh_objs: list[bpy.types.Object],
    total_lod0_tris: int,
    armature_obj: bpy.types.Object | None,
    tier_pivot: bpy.types.Object | None,
    prev_pivots: tuple[bpy.types.Object | None, ...],
    tolerances: CoupledTolerances,
    props_in: LODSettingsProtocol,
    render_in: bpy.types.RenderSettings | object,
    radius: float,
    fov_v: float,
    max_influences: int,
    ref_merged_obj: bpy.types.Object | None = None,
    context: bpy.types.Context | None = None,
    *,
    blend_data: BlendData,
) -> tuple[int, int, int, list[bpy.types.Object]]:
    """Processes a merged LOD tier, cascading from previous tier while reprojecting normals from LOD0."""
    tier = tier_in
    props = props_in
    render = cast("bpy.types.RenderSettings", render_in)
    bdata = blend_data
    merged_name = f"{base_name}_LOD{tier_idx}"
    protected = tuple(lod0_mesh_objs) + tuple(cascade_source_objs)
    remove_existing_tier_object(merged_name, protected, blend_data=bdata)

    if len(cascade_source_objs) == 1 and tier_idx >= 2:
        tier_obj = clone_mesh_object(cascade_source_objs[0], merged_name, tier_coll, tier_pivot, prev_pivots, context)
    else:
        tier_obj = MeshMergeEngine.consolidate_and_merge_meshes(
            cascade_source_objs,
            merged_name,
            armature_obj=armature_obj,
            pivot_obj=tier_pivot,
            context=context,
            blend_data=bdata,
        )
        if tier_obj and tier_coll:
            tier_coll.objects.link(tier_obj)

    if not tier_obj:
        return 0, 0, 0, []

    tier_mesh = cast("bpy.types.Mesh", tier_obj.data)
    all_decals = bool(lod0_mesh_objs) and all(MSFSMaterialAnalyzer.is_decal_mesh(o) for o in lod0_mesh_objs)
    desired_ratio = _resolve_desired_ratio(tier, tier_idx, tolerances, props, is_decal=all_decals)

    is_from_lod0 = tier_idx == 1 or cascade_source_objs == lod0_mesh_objs
    culled_slender_count = _sanitize_and_decimate_tier_mesh(
        tier_obj,
        tier_mesh,
        tier,
        tier_idx,
        desired_ratio,
        total_lod0_tris,
        tolerances,
        props,
        render,
        radius,
        fov_v,
        armature_obj,
        context,
        is_from_lod0=is_from_lod0,
    )

    owned_ref = False
    target_ref = ref_merged_obj
    ref_cleanup_exc: Exception | None = None
    try:
        if not target_ref:
            ref_merged_name = f"__OM_Ref_Merged_LOD0_{tier_idx}__"
            target_ref = MeshMergeEngine.consolidate_and_merge_meshes(
                lod0_mesh_objs,
                ref_merged_name,
                armature_obj=armature_obj,
                pivot_obj=tier_pivot,
                context=context,
                blend_data=bdata,
            )
            owned_ref = True
        NormalManager.reproject_custom_split_normals(tier_obj, target_ref, tolerances.delta_world, context=context)
    except (RuntimeError, ValueError, AttributeError) as exc:
        logger.warning(
            "Merged custom split normal reprojection failed for '%s' (LOD%d): %s; attempting single-mesh fallback",
            tier_obj.name,
            tier_idx,
            exc,
        )
        if lod0_mesh_objs:
            try:
                NormalManager.reproject_custom_split_normals(
                    tier_obj, lod0_mesh_objs[0], tolerances.delta_world, context=context
                )
            except (RuntimeError, ValueError, AttributeError) as fb_exc:
                logger.error(
                    "Fallback single-mesh normal reprojection also failed for '%s': %s",
                    tier_obj.name,
                    fb_exc,
                )
                raise OmniMeshError(
                    f"Custom split normal reprojection failed for '{tier_obj.name}': {fb_exc}"
                ) from fb_exc
    finally:
        bdata_objs = bdata.objects if bdata else None
        if owned_ref and target_ref and bdata_objs:
            ref_mesh = cast("bpy.types.Mesh | None", target_ref.data)
            try:
                bdata_objs.remove(target_ref, do_unlink=True)
                bdata_meshes = bdata.meshes if bdata else None
                if ref_mesh and ref_mesh.users == 0 and bdata_meshes:
                    bdata_meshes.remove(ref_mesh)
            except (RuntimeError, ReferenceError, AttributeError) as exc:
                logger.error("Cleanup ref_merged_obj exception: %s", exc)
                ref_cleanup_exc = exc

    if ref_cleanup_exc is not None:
        raise OmniMeshError(f"Failed removing temporary reference mesh: {ref_cleanup_exc}") from ref_cleanup_exc

    actual_tris, actual_mats = _finalize_tier_armature_and_metrics(
        tier_obj,
        tier_mesh,
        lod0_mesh_objs[0] if lod0_mesh_objs else None,
        armature_obj,
        tier_idx,
        max_influences,
    )

    return actual_tris, actual_mats, culled_slender_count, [tier_obj]


def _process_unmerged_tier(
    tier_coll: bpy.types.Collection | None,
    tier_in: LODTierProtocol,
    tier_idx: int,
    base_name: str,
    cascade_source_objs: list[bpy.types.Object],
    lod0_mesh_objs: list[bpy.types.Object],
    lod0_tris_per_obj: list[int],
    armature_obj: bpy.types.Object | None,
    tier_pivot: bpy.types.Object | None,
    prev_pivots: tuple[bpy.types.Object | None, ...],
    tolerances: CoupledTolerances,
    props_in: LODSettingsProtocol,
    render_in: bpy.types.RenderSettings | object,
    radius: float,
    fov_v: float,
    max_influences: int,
    context: bpy.types.Context | None = None,
    *,
    blend_data: BlendData,
) -> tuple[int, int, int, list[bpy.types.Object]]:
    """Processes an unmerged multi-mesh LOD tier, cascading geometry from previous tier and normals from LOD0."""
    tier = tier_in
    props = props_in
    render = cast("bpy.types.RenderSettings", render_in)
    tier_tris = 0
    tier_mats = 0
    culled_slender_count = 0
    generated_objs: list[bpy.types.Object] = []

    use_cascade = len(cascade_source_objs) == len(lod0_mesh_objs)
    protected = tuple(lod0_mesh_objs) + tuple(cascade_source_objs)

    for obj_idx, lod0_obj in enumerate(lod0_mesh_objs):
        source_obj = cascade_source_objs[obj_idx] if use_cascade else lod0_obj
        is_from_lod0 = source_obj == lod0_obj
        sub_name = f"{lod0_obj.name}_LOD{tier_idx}" if len(lod0_mesh_objs) > 1 else f"{base_name}_LOD{tier_idx}"
        remove_existing_tier_object(sub_name, protected, blend_data=blend_data)

        lod_obj = clone_mesh_object(source_obj, sub_name, tier_coll, tier_pivot, prev_pivots, context)
        if lod_obj is None:
            continue
        lod_mesh = cast("bpy.types.Mesh", lod_obj.data)

        if bool(props.purge_shape_keys) and is_from_lod0:
            MeshDecimator.purge_all_shape_keys(lod_obj, context=context)

        if is_from_lod0 or ModifierManager.has_unapplied_modifiers(lod_obj):
            ModifierManager.apply_all_modifiers_in_place(lod_obj, preserve_armature=True, context=context)

        is_decal = MSFSMaterialAnalyzer.is_decal_mesh(lod0_obj) if MSFSMaterialAnalyzer else False
        desired_ratio = _resolve_desired_ratio(tier, tier_idx, tolerances, props, is_decal=is_decal)
        obj_lod0_tris = lod0_tris_per_obj[obj_idx] if obj_idx < len(lod0_tris_per_obj) else 0

        culled_slender_count += _sanitize_and_decimate_tier_mesh(
            lod_obj,
            lod_mesh,
            tier,
            tier_idx,
            desired_ratio,
            obj_lod0_tris,
            tolerances,
            props,
            render,
            radius,
            fov_v,
            armature_obj,
            context,
            is_from_lod0=is_from_lod0,
        )

        # Always reproject normals from LOD0 to prevent generational shading drift
        NormalManager.reproject_custom_split_normals(lod_obj, lod0_obj, tolerances.delta_world, context=context)

        obj_tris, obj_mats = _finalize_tier_armature_and_metrics(
            lod_obj,
            lod_mesh,
            lod0_obj,
            armature_obj,
            tier_idx,
            max_influences,
        )
        tier_tris += obj_tris
        tier_mats += obj_mats
        generated_objs.append(lod_obj)

    return tier_tris, tier_mats, culled_slender_count, generated_objs


def _create_shared_ref_merged(
    mesh_objs: list[bpy.types.Object],
    armature_obj: bpy.types.Object | None,
    root_pivot: bpy.types.Object | None,
    context: bpy.types.Context | None = None,
    *,
    blend_data: BlendData,
) -> bpy.types.Object | None:
    """Builds a temporary merged LOD0 reference object for normal reprojection across merged tiers."""
    try:
        return MeshMergeEngine.consolidate_and_merge_meshes(
            mesh_objs,
            "__OM_Ref_Merged_LOD0_Shared__",
            armature_obj=armature_obj,
            pivot_obj=root_pivot,
            context=context,
            blend_data=blend_data,
        )
    except (RuntimeError, ValueError, AttributeError) as exc:
        raise DecimationError(f"Failed creating shared reference merged mesh: {exc}") from exc


def _dispatch_cloned_tier(
    tier_coll: bpy.types.Collection | None,
    tier_pivot: bpy.types.Object | None,
    tier: LODTierProtocol,
    tier_idx: int,
    base_name: str,
    cascade_source_objs: list[bpy.types.Object],
    lod0_mesh_objs: list[bpy.types.Object],
    lod0_tris_per_obj: list[int],
    total_lod0_tris: int,
    armature_obj: bpy.types.Object | None,
    prev_pivots: tuple[bpy.types.Object | None, ...],
    props: LODSettingsProtocol,
    render: bpy.types.RenderSettings,
    radius: float,
    fov_v: float,
    max_influences: int,
    shared_ref_merged_obj: bpy.types.Object | None,
    context: bpy.types.Context,
    *,
    blend_data: BlendData,
) -> tuple[bpy.types.Object | None, list[bpy.types.Object]]:
    """Selects merged vs. unmerged cascading decimation for a cloned tier and updates tier metrics."""
    s_frac = tier.screen_size_pct / 100.0
    tolerances = compute_coupled_tolerances(radius, s_frac, float(props.tau_sse))
    hierarchy_mode = str(props.hierarchy_mode)
    should_merge = tier_idx >= 1 and (
        bool(props.consolidate_hierarchy)
        or hierarchy_mode == "MERGE_ALL"
        or (hierarchy_mode == "MERGE_AT_TIER" and tier_idx >= int(props.merge_start_tier))
    )

    if should_merge and len(lod0_mesh_objs) > 1:
        if shared_ref_merged_obj is None:
            root_pivot = prev_pivots[-1] if prev_pivots else None
            shared_ref_merged_obj = _create_shared_ref_merged(
                lod0_mesh_objs, armature_obj, root_pivot, context=context, blend_data=blend_data
            )
        tris, mats, slender_cull, gen_objs = _process_merged_tier(
            tier_coll=tier_coll,
            tier_in=tier,
            tier_idx=tier_idx,
            base_name=base_name,
            cascade_source_objs=cascade_source_objs,
            lod0_mesh_objs=lod0_mesh_objs,
            total_lod0_tris=total_lod0_tris,
            armature_obj=armature_obj,
            tier_pivot=tier_pivot,
            prev_pivots=prev_pivots,
            tolerances=tolerances,
            props_in=props,
            render_in=render,
            radius=radius,
            fov_v=fov_v,
            max_influences=max_influences,
            ref_merged_obj=shared_ref_merged_obj,
            context=context,
            blend_data=blend_data,
        )
    else:
        tris, mats, slender_cull, gen_objs = _process_unmerged_tier(
            tier_coll=tier_coll,
            tier_in=tier,
            tier_idx=tier_idx,
            base_name=base_name,
            cascade_source_objs=cascade_source_objs,
            lod0_mesh_objs=lod0_mesh_objs,
            lod0_tris_per_obj=lod0_tris_per_obj,
            armature_obj=armature_obj,
            tier_pivot=tier_pivot,
            prev_pivots=prev_pivots,
            tolerances=tolerances,
            props_in=props,
            render_in=render,
            radius=radius,
            fov_v=fov_v,
            max_influences=max_influences,
            context=context,
            blend_data=blend_data,
        )

    props.last_culled_slender_count = int(props.last_culled_slender_count) + slender_cull
    tier.actual_tris = tris
    tier.actual_triangles = tris
    tier.mat_slots_count = mats
    tier.generated_obj = gen_objs[0] if gen_objs else None
    tier.last_baked_target_pct = tier.target_tris_pct
    tier.last_baked_screen_pct = tier.screen_size_pct
    tier.state = "BAKED"
    return shared_ref_merged_obj, gen_objs


def generate_all_lods(
    context: bpy.types.Context | None,
    props: LODSettingsProtocol | None,
    mesh_objs: list[bpy.types.Object],
    armature_obj: bpy.types.Object | None = None,
    base_name: str = "",
    only_out_of_sync: bool = False,
    *,
    blend_data: BlendData,
    impostor_callback: Callable[[bpy.types.Context], object] | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> tuple[bool, str]:
    """Execute the cascading multi-tier LOD generation pipeline across selected meshes."""
    if not bpy or not context:
        return True, "Blender context not available."
    if not mesh_objs:
        return False, f"No mesh objects found for asset '{base_name}'."
    if not props:
        return False, "LOD tool settings not provided."

    if not only_out_of_sync:
        props.last_culled_slender_count = 0

    orig_pose_pos = None
    arm_data = cast("bpy.types.Armature | None", armature_obj.data if armature_obj else None)
    if arm_data:
        orig_pose_pos = arm_data.pose_position
        arm_data.pose_position = "REST"

    shared_ref_merged_obj: bpy.types.Object | None = None
    shared_ref_cleanup_err: str | None = None
    try:
        base_name = base_name.split("_LOD")[0]
        src_coll, root_pivot = resolve_source_collection_and_pivot(
            context, mesh_objs, armature_obj, base_name, blend_data=blend_data
        )
        radius, fov_v = compute_scene_camera_fov_and_bounds(context.scene, mesh_objs)
        render = context.scene.render
        lods_list = list(props.lods)
        max_influences = int(props.max_bone_influences)

        lod0_tris_per_obj = [_compute_lod0_stats([obj], context=context)[0] for obj in mesh_objs]
        total_lod0_tris = sum(lod0_tris_per_obj)

        all_tier_collections: list[bpy.types.Collection | None] = [src_coll]
        for i in range(1, len(lods_list)):
            all_tier_collections.append(
                CollectionCloneDAG.get_or_create_sibling_collection(
                    src_coll, i, base_name, scene=context.scene, blend_data=blend_data
                )
            )

        updated_tier_count = 0
        total_steps = max(1, len(lods_list))
        prev_tier_meshes: list[bpy.types.Object] = list(mesh_objs)
        prev_tier_pivot: bpy.types.Object | None = root_pivot
        valid_tier_collections = [c for c in all_tier_collections if c is not None]

        with LayerCollectionGuard(context.view_layer, valid_tier_collections):
            for i, tier in enumerate(lods_list):
                if progress_callback is not None:
                    progress_callback(i, total_steps)
                if i == 0:
                    tier_mats = sum(len(obj.material_slots) for obj in mesh_objs)
                    tier.actual_tris = total_lod0_tris
                    tier.actual_triangles = total_lod0_tris
                    tier.mat_slots_count = tier_mats
                    tier.generated_obj = mesh_objs[0] if mesh_objs else None
                    tier.state = "SOURCE"
                    continue

                tier_coll = all_tier_collections[i]
                if only_out_of_sync and is_tier_in_sync(tier, tier_coll):
                    if tier_coll is not None and tier_coll.objects is not None:
                        existing_meshes = [o for o in tier_coll.objects if o.type == "MESH"]
                        if existing_meshes:
                            prev_tier_meshes = existing_meshes
                            skipped_pivot, _, _, _ = PivotPreservationEngine.identify_pivots_and_sockets(tier_coll)
                            prev_tier_pivot = skipped_pivot or root_pivot
                    continue

                updated_tier_count += 1
                if tier_coll is not None and tier_coll != src_coll:
                    protected_objs = tuple(
                        o for o in (*mesh_objs, *prev_tier_meshes, armature_obj, root_pivot) if o is not None
                    )
                    safe_remove_collection_objects(
                        tier_coll,
                        predicate=lambda o, _keep=protected_objs: o not in _keep,
                        blend_data=blend_data,
                    )

                dag_info = CollectionCloneDAG.clone_collection_hierarchy(
                    src_coll,
                    tier_coll,
                    i,
                    base_name,
                    armature_obj=armature_obj,
                    pivot_obj=root_pivot,
                    context=context,
                    blend_data=blend_data,
                )
                tier_pivot = dag_info.get("pivot")
                shared_ref_merged_obj, gen_objs = _dispatch_cloned_tier(
                    tier_coll,
                    tier_pivot,
                    tier,
                    i,
                    base_name,
                    prev_tier_meshes,
                    mesh_objs,
                    lod0_tris_per_obj,
                    total_lod0_tris,
                    armature_obj,
                    (prev_tier_pivot, root_pivot),
                    props,
                    render,
                    radius,
                    fov_v,
                    max_influences,
                    shared_ref_merged_obj,
                    context,
                    blend_data=blend_data,
                )
                if gen_objs:
                    prev_tier_meshes = gen_objs
                    prev_tier_pivot = tier_pivot or root_pivot

        if progress_callback is not None:
            progress_callback(total_steps, total_steps)

        update_lod_summary_metrics(props, lods_list)
        msg = (
            f"Successfully updated {updated_tier_count} out-of-sync LOD tier(s) for '{base_name}'"
            if only_out_of_sync
            else f"Successfully generated {len(lods_list)} Sibling LOD Collections for '{base_name}'"
        )

        if bool(props.enable_impostor_lod) and impostor_callback is not None:
            try:
                res = impostor_callback(context)
                if res != {"FINISHED"}:
                    logger.warning("Automatic impostor generation returned: %s", res)
            except (RuntimeError, AttributeError, TypeError) as exc:
                logger.warning("Automatic impostor generation failed: %s", exc)
                msg += f" (Note: Impostor generation skipped: {exc})"

        return True, msg

    except (
        OmniMeshError,
        RuntimeError,
        ValueError,
        TypeError,
        AttributeError,
        LookupError,
        OSError,
        ReferenceError,
        ZeroDivisionError,
    ) as exc:
        logger.error("LOD generation failed: %s", exc, exc_info=True)
        return False, f"LOD generation failed: {exc}"

    finally:
        shared_ref_cleanup_err = cleanup_shared_reference_mesh(shared_ref_merged_obj, blend_data=blend_data)
        if arm_data and orig_pose_pos:
            cast("bpy.types.Armature", arm_data).pose_position = orig_pose_pos
        if shared_ref_cleanup_err:
            logger.warning(
                "generate_all_lods completed with shared reference cleanup warning: %s",
                shared_ref_cleanup_err,
            )


__all__ = [
    "generate_all_lods",
    "LODTierProtocol",
    "LODSettingsProtocol",
    "_count_triangles",
    "_compute_lod0_stats",
    "_process_merged_tier",
    "_process_unmerged_tier",
    "MeshDecimator",
    "MeshSanitizer",
    "SlenderFeatureCuller",
    "HardenedOcclusionCuller",
    "MaterialOptimizer",
    "NormalManager",
    "KinematicBonePruner",
    "WeightSanitizer",
    "CollectionCloneDAG",
    "LayerCollectionGuard",
    "MeshMergeEngine",
    "PivotPreservationEngine",
    "ModifierManager",
    "MSFSMaterialAnalyzer",
    "MSFSMaterialKind",
]
