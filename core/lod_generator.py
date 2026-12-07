"""
OmniMesh Core LOD Generation Engine.
Implements the multi-stage geometry decimation, collection cloning,
modifier evaluation, topological repair, and bone pruning pipeline.
"""

from __future__ import annotations

from collections.abc import Callable
import logging
import math
from typing import TYPE_CHECKING, cast

from .compat import get_lod_tool
from .decimator import MeshDecimator
from .exceptions import DecimationError, OmniMeshError
from .hierarchy import CollectionCloneDAG, LayerCollectionGuard, MeshMergeEngine, safe_remove_collection_objects
from .lod_protocols import LODSettingsProtocol, LODTierProtocol
from .lod_stats import _compute_lod0_stats, _count_triangles
from .lod_setup import (
    cleanup_shared_reference_mesh,
    compute_scene_camera_fov_and_bounds,
    is_tier_in_sync,
    resolve_source_collection_and_pivot,
    update_lod_summary_metrics,
)
from .material_analyzer import MSFSMaterialAnalyzer, MSFSMaterialKind
from .materials import MaterialOptimizer
from .metrics import CoupledTolerances, compute_coupled_tolerances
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


def _mark_lod_metadata(obj: bpy.types.Object, root_obj: bpy.types.Object | None, tier_idx: int) -> None:
    """Populates OmniMesh LOD object metadata when the PropertyGroup extension is registered."""
    lod_tool_meta = get_lod_tool(obj)
    if lod_tool_meta is not None:
        lod_tool_meta.lod_root_object = root_obj
        lod_tool_meta.is_generated_lod = True
        lod_tool_meta.lod_index = tier_idx


def _sanitize_and_decimate_tier_mesh(
    target_obj: bpy.types.Object,
    target_mesh: bpy.types.Mesh,
    tier: LODTierProtocol,
    tier_idx: int,
    qem_ratio: float,
    tolerances: CoupledTolerances,
    props: LODSettingsProtocol,
    render: bpy.types.RenderSettings,
    radius: float,
    context: bpy.types.Context | None,
) -> int:
    """Runs BMesh sanitization, slender/occlusion culling, QEM decimation, and material consolidation."""
    bm = bmesh.new()
    culled_slender_count = 0
    try:
        bm.from_mesh(target_mesh)
        MeshSanitizer.sanitize_mesh_full(
            bm,
            options=SanitizeOptions(
                epsilon_merge=tolerances.epsilon_merge,
                w_crit=tolerances.w_crit,
            ),
        )

        if bool(props.enable_slender_culling):
            res_slender = SlenderFeatureCuller.cull_slender_features(
                bm,
                screen_size_pct=float(tier.screen_size_pct),
                resolution_y=render.resolution_y,
                root_radius_m=radius,
                tau_sse=float(props.tau_sse),
            )
            culled_slender_count += res_slender.get("culled_islands", 0)

        if bool(props.enable_occlusion_culling) and tier_idx >= int(props.occlusion_lod_start):
            HardenedOcclusionCuller.cull_interior_faces(
                target_obj,
                bm,
                ray_density=int(props.occlusion_ray_density),
                evaluate_alpha=bool(props.occlusion_evaluate_alpha),
                delta_world=tolerances.delta_world,
            )

        MeshDecimator.apply_planar_limited_dissolve(bm, math.radians(tolerances.planar_angle_deg))
        pinned_verts = MeshDecimator.tag_boundaries_and_uv_seams(
            bm,
            pin_uv_seams=bool(props.pin_uv_seams),
            pin_material_borders=bool(props.pin_material_borders),
        )
        MeshDecimator.inject_curvature_weights(target_obj, bm, pinned_verts)
        bm.to_mesh(target_mesh)
    finally:
        bm.free()
    target_mesh.update()

    MeshDecimator.execute_decimate_qem(
        target_obj, min(1.0, max(0.001, qem_ratio)), use_curvature_weight=True, context=context
    )
    MaterialOptimizer.consolidate_micro_materials(
        target_obj,
        area_crit=tolerances.area_crit,
        preserve_slot_indexing=bool(props.preserve_slot_indexing),
    )
    return culled_slender_count


def _finalize_tier_armature_and_metrics(
    target_obj: bpy.types.Object,
    target_mesh: bpy.types.Mesh,
    source_ref_obj: bpy.types.Object | None,
    armature_obj: bpy.types.Object | None,
    tier: LODTierProtocol,
    tier_idx: int,
    props: LODSettingsProtocol,
    render: bpy.types.RenderSettings,
    fov_v: float,
    max_influences: int,
) -> tuple[int, int]:
    """Prunes distal kinematic bones, clamps skin weights, updates mesh, and stamps LOD metadata."""
    if armature_obj and len(target_obj.vertex_groups) > 0:
        if bool(props.enable_bone_pruning) and tier_idx >= 2:
            KinematicBonePruner.prune_kinematic_subtrees(
                target_obj,
                armature_obj,
                screen_distance_m=float(tier.distance_m),
                fov_v_rad=fov_v,
                resolution_y=render.resolution_y,
                pixel_threshold=1.5,
            )
        WeightSanitizer.normalize_and_clamp_weights(target_obj, max_influences=max_influences)

    target_mesh.update()
    _mark_lod_metadata(target_obj, source_ref_obj, tier_idx)
    return _count_triangles(target_mesh), len(target_obj.material_slots)


def _process_merged_tier(
    tier_coll: bpy.types.Collection | None,
    tier_in: LODTierProtocol,
    tier_idx: int,
    base_name: str,
    mesh_objs: list[bpy.types.Object],
    armature_obj: bpy.types.Object | None,
    tier_pivot: bpy.types.Object | None,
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
) -> tuple[int, int, int, bpy.types.Object | None]:
    """Processes a merged LOD tier, combining meshes and applying decimation pipeline."""
    tier = tier_in
    props = props_in
    render = cast("bpy.types.RenderSettings", render_in)
    bdata = blend_data
    bdata_objs = bdata.objects if bdata else None
    merged_name = f"{base_name}_LOD{tier_idx}"
    existing = bdata_objs.get(merged_name) if bdata_objs else None
    if existing and existing not in mesh_objs and bdata_objs:
        old_mesh = cast("bpy.types.Mesh | None", existing.data)
        bdata_objs.remove(existing, do_unlink=True)
        bdata_meshes = bdata.meshes if bdata else None
        if old_mesh and old_mesh.users == 0 and bdata_meshes:
            try:
                bdata_meshes.remove(old_mesh)
            except (RuntimeError, ReferenceError, AttributeError) as exc:
                logger.error("Failed deallocating orphan mesh %s: %s", old_mesh.name, exc)
                raise OmniMeshError(f"Failed removing old mesh '{old_mesh.name}': {exc}") from exc
    tier_obj = MeshMergeEngine.consolidate_and_merge_meshes(
        mesh_objs, merged_name, armature_obj=armature_obj, pivot_obj=tier_pivot, blend_data=bdata
    )
    if not tier_obj:
        return 0, 0, 0, None
    if tier_coll:
        tier_coll.objects.link(tier_obj)

    tier_mesh = cast("bpy.types.Mesh", tier_obj.data)
    target_tris_pct = float(tier.target_tris_pct)
    qem_ratio = target_tris_pct / 100.0 if target_tris_pct > 0.0 else tolerances.qem_ratio
    culled_slender_count = _sanitize_and_decimate_tier_mesh(
        tier_obj,
        tier_mesh,
        tier,
        tier_idx,
        qem_ratio,
        tolerances,
        props,
        render,
        radius,
        context,
    )

    owned_ref = False
    target_ref = ref_merged_obj
    ref_cleanup_exc: Exception | None = None
    try:
        if not target_ref:
            ref_merged_name = f"__OM_Ref_Merged_LOD0_{tier_idx}__"
            target_ref = MeshMergeEngine.consolidate_and_merge_meshes(
                mesh_objs, ref_merged_name, armature_obj=armature_obj, pivot_obj=tier_pivot, blend_data=bdata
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
        if mesh_objs:
            try:
                NormalManager.reproject_custom_split_normals(
                    tier_obj, mesh_objs[0], tolerances.delta_world, context=context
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
        mesh_objs[0] if mesh_objs else None,
        armature_obj,
        tier,
        tier_idx,
        props,
        render,
        fov_v,
        max_influences,
    )

    return actual_tris, actual_mats, culled_slender_count, tier_obj


def _process_unmerged_tier(
    tier_coll: bpy.types.Collection | None,
    tier_in: LODTierProtocol,
    tier_idx: int,
    base_name: str,
    mesh_objs: list[bpy.types.Object],
    armature_obj: bpy.types.Object | None,
    tier_pivot: bpy.types.Object | None,
    root_pivot: bpy.types.Object | None,
    tolerances: CoupledTolerances,
    props_in: LODSettingsProtocol,
    render_in: bpy.types.RenderSettings | object,
    radius: float,
    fov_v: float,
    max_influences: int,
    context: bpy.types.Context | None = None,
    *,
    blend_data: BlendData,
) -> tuple[int, int, int, bpy.types.Object | None]:
    """Processes an unmerged multi-mesh LOD tier, decimating each object individually."""
    tier = tier_in
    props = props_in
    render = cast("bpy.types.RenderSettings", render_in)
    tier_tris = 0
    tier_mats = 0
    culled_slender_count = 0
    first_generated_obj = None

    bdata = blend_data
    bdata_objs = bdata.objects if bdata else None
    bdata_meshes = bdata.meshes if bdata else None

    for obj_idx, source_obj in enumerate(mesh_objs):
        sub_name = f"{source_obj.name}_LOD{tier_idx}" if len(mesh_objs) > 1 else f"{base_name}_LOD{tier_idx}"
        existing = bdata_objs.get(sub_name) if bdata_objs else None
        if existing and existing not in mesh_objs and existing != source_obj and bdata_objs:
            old_mesh = cast("bpy.types.Mesh | None", existing.data)
            bdata_objs.remove(existing, do_unlink=True)
            if old_mesh and old_mesh.users == 0 and bdata_meshes:
                try:
                    bdata_meshes.remove(old_mesh)
                except (RuntimeError, ReferenceError, AttributeError) as exc:
                    logger.error("Failed deallocating orphan mesh %s: %s", old_mesh.name, exc)
                    raise OmniMeshError(f"Failed removing old mesh '{old_mesh.name}': {exc}") from exc

        lod_obj = source_obj.copy()
        if lod_obj is None:
            continue
        src_data = cast("bpy.types.Mesh | None", source_obj.data)
        lod_mesh = cast("bpy.types.Mesh", src_data.copy() if src_data else src_data)
        lod_obj.data = lod_mesh
        lod_obj.name = sub_name
        if lod_obj.data:
            lod_obj.data.name = f"{sub_name}_Mesh"
        if tier_coll:
            tier_coll.objects.link(lod_obj)

        if bool(props.purge_shape_keys) and tier_idx >= 1:
            MeshDecimator.purge_all_shape_keys(lod_obj, context=context)

        ModifierManager.apply_all_modifiers_in_place(lod_obj, preserve_armature=True)

        if tier_pivot:
            lod_parent = lod_obj.parent
            is_parent_pivot = (
                lod_parent is None
                or (root_pivot is not None and lod_parent == root_pivot)
                or (root_pivot is not None and lod_parent is not None and lod_parent.name == root_pivot.name)
                or (lod_parent is not None and "pivot" in lod_parent.name.lower())
            )
            if is_parent_pivot:
                lod_obj.parent = tier_pivot
                lod_obj.matrix_parent_inverse = source_obj.matrix_parent_inverse.copy()

        is_decal = False
        if MSFSMaterialAnalyzer:
            is_decal = MSFSMaterialAnalyzer.is_decal_mesh(source_obj)

        target_tris_pct = float(tier.target_tris_pct)
        qem_ratio = target_tris_pct / 100.0 if target_tris_pct > 0.0 else tolerances.qem_ratio
        if is_decal and bool(props.msfs_preserve_decals):
            qem_ratio = max(qem_ratio, 0.75 if tier_idx <= 2 else 0.5)

        culled_slender_count += _sanitize_and_decimate_tier_mesh(
            lod_obj,
            lod_mesh,
            tier,
            tier_idx,
            qem_ratio,
            tolerances,
            props,
            render,
            radius,
            context,
        )

        NormalManager.reproject_custom_split_normals(lod_obj, source_obj, tolerances.delta_world, context=context)

        obj_tris, obj_mats = _finalize_tier_armature_and_metrics(
            lod_obj,
            lod_mesh,
            source_obj,
            armature_obj,
            tier,
            tier_idx,
            props,
            render,
            fov_v,
            max_influences,
        )
        tier_tris += obj_tris
        tier_mats += obj_mats
        if obj_idx == 0:
            first_generated_obj = lod_obj

    return tier_tris, tier_mats, culled_slender_count, first_generated_obj


def _create_shared_ref_merged(
    mesh_objs: list[bpy.types.Object],
    armature_obj: bpy.types.Object | None,
    root_pivot: bpy.types.Object | None,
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
    mesh_objs: list[bpy.types.Object],
    armature_obj: bpy.types.Object | None,
    root_pivot: bpy.types.Object | None,
    props: LODSettingsProtocol,
    render: bpy.types.RenderSettings,
    radius: float,
    fov_v: float,
    max_influences: int,
    shared_ref_merged_obj: bpy.types.Object | None,
    context: bpy.types.Context,
    *,
    blend_data: BlendData,
) -> bpy.types.Object | None:
    """Selects merged vs. unmerged decimation for a cloned tier and updates tier metrics."""
    s_frac = tier.screen_size_pct / 100.0
    tolerances = compute_coupled_tolerances(radius, s_frac, float(props.tau_sse))
    hierarchy_mode = str(props.hierarchy_mode)
    should_merge = tier_idx >= 1 and (
        bool(props.consolidate_hierarchy)
        or hierarchy_mode == "MERGE_ALL"
        or (hierarchy_mode == "MERGE_AT_TIER" and tier_idx >= int(props.merge_start_tier))
    )

    if should_merge and len(mesh_objs) > 1:
        if shared_ref_merged_obj is None:
            shared_ref_merged_obj = _create_shared_ref_merged(
                mesh_objs, armature_obj, root_pivot, blend_data=blend_data
            )
        tris, mats, slender_cull, gen_obj = _process_merged_tier(
            tier_coll=tier_coll,
            tier_in=tier,
            tier_idx=tier_idx,
            base_name=base_name,
            mesh_objs=mesh_objs,
            armature_obj=armature_obj,
            tier_pivot=tier_pivot,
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
        tris, mats, slender_cull, gen_obj = _process_unmerged_tier(
            tier_coll=tier_coll,
            tier_in=tier,
            tier_idx=tier_idx,
            base_name=base_name,
            mesh_objs=mesh_objs,
            armature_obj=armature_obj,
            tier_pivot=tier_pivot,
            root_pivot=root_pivot,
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
    tier.generated_obj = gen_obj
    tier.last_baked_target_pct = tier.target_tris_pct
    tier.last_baked_screen_pct = tier.screen_size_pct
    tier.state = "BAKED"
    return shared_ref_merged_obj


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
    """Execute the full multi-tier LOD generation pipeline across selected meshes."""
    if not bpy or not context:
        return True, "Blender context not available."
    if not mesh_objs:
        return False, f"No mesh objects found for asset '{base_name}'."
    if not props:
        return False, "LOD tool settings not provided."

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

        all_tier_collections: list[bpy.types.Collection | None] = [src_coll]
        for i in range(1, len(lods_list)):
            all_tier_collections.append(
                CollectionCloneDAG.get_or_create_sibling_collection(
                    src_coll, i, base_name, scene=context.scene, blend_data=blend_data
                )
            )

        updated_tier_count = 0
        total_steps = max(1, len(lods_list))
        valid_tier_collections = [c for c in all_tier_collections if c is not None]
        with LayerCollectionGuard(context.view_layer, valid_tier_collections):
            for i, tier in enumerate(lods_list):
                if progress_callback is not None:
                    progress_callback(i, total_steps)
                if i == 0:
                    tier_tris, tier_mats = _compute_lod0_stats(mesh_objs)
                    tier.actual_tris = tier_tris
                    tier.actual_triangles = tier_tris
                    tier.mat_slots_count = tier_mats
                    tier.generated_obj = mesh_objs[0] if mesh_objs else None
                    tier.state = "SOURCE"
                    continue

                tier_coll = all_tier_collections[i]
                if only_out_of_sync and is_tier_in_sync(tier, tier_coll):
                    continue
                updated_tier_count += 1

                if tier_coll is not None and tier_coll != src_coll:
                    protected_objs = tuple(o for o in (*mesh_objs, armature_obj, root_pivot) if o is not None)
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
                shared_ref_merged_obj = _dispatch_cloned_tier(
                    tier_coll,
                    dag_info.get("pivot"),
                    tier,
                    i,
                    base_name,
                    mesh_objs,
                    armature_obj,
                    root_pivot,
                    props,
                    render,
                    radius,
                    fov_v,
                    max_influences,
                    shared_ref_merged_obj,
                    context,
                    blend_data=blend_data,
                )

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
