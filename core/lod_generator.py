"""
OmniMesh Core LOD Generation Engine.
Implements the cascading multi-stage geometry decimation, collection cloning,
modifier evaluation, topological repair, and bone pruning pipeline.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import logging
from typing import TYPE_CHECKING, cast

from .decimator import DecimateDelimit, MeshDecimator
from .exceptions import OmniMeshError
from .hierarchy import CollectionCloneDAG, LayerCollectionGuard, safe_remove_collection_objects
from .lod_protocols import LODSettingsProtocol, LODTierProtocol
from .lod_setup import (
    cleanup_stale_lod_collections,
    clone_mesh_object,
    compute_scene_camera_fov_and_bounds,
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
from .rigging import KinematicBonePruner, WeightSanitizer
from .sanitizer import MeshSanitizer, SanitizeOptions
from .slender import SlenderFeatureCuller
from .units import get_scene_unit_scale, meters_to_bu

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


@dataclass(frozen=True)
class _LODRunContext:
    """Immutable per-run parameters shared across all cascading LOD tiers."""

    base_name: str
    lod0_mesh_objs: list[bpy.types.Object]
    lod0_tris_per_obj: list[int]
    armature_obj: bpy.types.Object | None
    props: LODSettingsProtocol
    render: bpy.types.RenderSettings
    radius: float
    fov_v: float
    max_influences: int
    context: bpy.types.Context
    blend_data: BlendData
    unit_scale: float = 1.0
    total_lod0_tris: int = 0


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
    run_ctx: _LODRunContext,
    *,
    is_from_lod0: bool = True,
) -> int:
    """Runs one-time sanitize & occlusion, world-space slender culling, SSE vertex welding, pruning, and Collapse QEM."""
    props = run_ctx.props
    bm = bmesh.new()
    culled_slender_count = 0
    try:
        bm.from_mesh(target_mesh)
        if is_from_lod0:
            MeshSanitizer.sanitize_mesh_full(bm, options=SanitizeOptions())

        if bool(props.enable_occlusion_culling) and tier_idx == int(props.occlusion_lod_start):
            delta_world_bu = meters_to_bu(tolerances.delta_world, run_ctx.unit_scale)
            HardenedOcclusionCuller.cull_interior_faces(
                target_obj,
                bm,
                ray_density=int(props.occlusion_ray_density),
                evaluate_alpha=bool(props.occlusion_evaluate_alpha),
                delta_world=delta_world_bu,
            )

        if bool(props.enable_slender_culling):
            root_radius_bu = meters_to_bu(run_ctx.radius, run_ctx.unit_scale)
            res_slender = SlenderFeatureCuller.cull_slender_features(
                bm,
                screen_size_pct=float(tier.screen_size_pct),
                resolution_y=run_ctx.render.resolution_y,
                root_radius_m=root_radius_bu,
                tau_sse=float(props.tau_sse),
                protect_silhouettes=bool(props.preserve_silhouette),
                world_matrix=target_obj.matrix_world,
            )
            culled_slender_count += res_slender.get("culled_islands", 0)

        epsilon_merge_bu = meters_to_bu(tolerances.epsilon_merge, run_ctx.unit_scale)
        local_merge_dist = _compute_local_merge_dist(target_obj, epsilon_merge_bu)
        if local_merge_dist > 1e-8:
            merged_verts = MeshSanitizer.merge_doubles_boundary_safe(bm, dist=local_merge_dist)
            if merged_verts > 0:
                MeshSanitizer.clean_loose_and_degenerates(bm)

        bm.to_mesh(target_mesh)
    finally:
        bm.free()
    target_mesh.update()

    # Consolidate micro-materials and prune sub-pixel distal bones BEFORE QEM decimation
    area_crit_bu2 = tolerances.area_crit / (run_ctx.unit_scale * run_ctx.unit_scale)
    MaterialOptimizer.consolidate_micro_materials(
        target_obj,
        area_crit=area_crit_bu2,
        preserve_slot_indexing=bool(props.preserve_slot_indexing),
    )

    if run_ctx.armature_obj and len(target_obj.vertex_groups) > 0 and bool(props.enable_bone_pruning):
        screen_dist_m = (
            float(tier.distance_m)
            if float(tier.distance_m) > 0.0
            else compute_distance_from_screen_size(run_ctx.radius, float(tier.screen_size_pct) / 100.0, run_ctx.fov_v)
        )
        screen_dist_bu = meters_to_bu(screen_dist_m, run_ctx.unit_scale)
        KinematicBonePruner.prune_kinematic_subtrees(
            target_obj,
            run_ctx.armature_obj,
            screen_distance_m=screen_dist_bu,
            fov_v_rad=run_ctx.fov_v,
            resolution_y=run_ctx.render.resolution_y,
            pixel_threshold=1.5,
        )

    # Conditional polygon reduction relative to exact ABSOLUTE tris or LOD0 percentage ratio
    use_absolute = str(props.lod_preset_budget_mode) == "ABSOLUTE" and int(tier.target_tris) > 0
    if use_absolute:
        total_tris = run_ctx.total_lod0_tris
        share = lod0_source_tris / float(total_tris) if (total_tris > 0 and lod0_source_tris > 0) else 1.0
        target_tris = max(1, int(round(int(tier.target_tris) * share)))
    else:
        target_tris = max(1, int(round(lod0_source_tris * desired_lod0_ratio))) if lod0_source_tris > 0 else 0
    current_tris = _count_triangles(target_mesh)
    needs_reduction = (use_absolute or desired_lod0_ratio < 0.999) and (target_tris == 0 or current_tris > target_tris)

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
            context=run_ctx.context,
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


def _process_tier(
    tier_coll: bpy.types.Collection | None,
    tier_pivot: bpy.types.Object | None,
    tier: LODTierProtocol,
    tier_idx: int,
    cascade_source_objs: list[bpy.types.Object],
    prev_pivots: tuple[bpy.types.Object | None, ...],
    run_ctx: _LODRunContext,
) -> list[bpy.types.Object]:
    """Generates a single cascading LOD tier from previous tier geometry and LOD0 normals."""
    props = run_ctx.props
    tolerances = compute_coupled_tolerances(run_ctx.radius, tier.screen_size_pct / 100.0, float(props.tau_sse))
    lod0_objs = run_ctx.lod0_mesh_objs
    use_cascade = len(cascade_source_objs) == len(lod0_objs)
    protected = tuple(lod0_objs) + tuple(cascade_source_objs)

    tier_tris = 0
    tier_mats = 0
    culled_slender_count = 0
    generated_objs: list[bpy.types.Object] = []

    for obj_idx, lod0_obj in enumerate(lod0_objs):
        source_obj = cascade_source_objs[obj_idx] if use_cascade else lod0_obj
        is_from_lod0 = source_obj == lod0_obj
        sub_name = f"{lod0_obj.name}_LOD{tier_idx}" if len(lod0_objs) > 1 else f"{run_ctx.base_name}_LOD{tier_idx}"
        remove_existing_tier_object(sub_name, protected, blend_data=run_ctx.blend_data)

        lod_obj = clone_mesh_object(source_obj, sub_name, tier_coll, tier_pivot, prev_pivots, run_ctx.context)
        if lod_obj is None:
            continue
        lod_mesh = cast("bpy.types.Mesh", lod_obj.data)

        if bool(props.purge_shape_keys) and is_from_lod0:
            MeshDecimator.purge_all_shape_keys(lod_obj, context=run_ctx.context)

        if is_from_lod0 or ModifierManager.has_unapplied_modifiers(lod_obj):
            ModifierManager.apply_all_modifiers_in_place(lod_obj, preserve_armature=True, context=run_ctx.context)

        is_decal = MSFSMaterialAnalyzer.is_decal_mesh(lod0_obj) if MSFSMaterialAnalyzer else False
        desired_ratio = _resolve_desired_ratio(tier, tier_idx, tolerances, props, is_decal=is_decal)
        obj_lod0_tris = run_ctx.lod0_tris_per_obj[obj_idx] if obj_idx < len(run_ctx.lod0_tris_per_obj) else 0

        culled_slender_count += _sanitize_and_decimate_tier_mesh(
            lod_obj,
            lod_mesh,
            tier,
            tier_idx,
            desired_ratio,
            obj_lod0_tris,
            tolerances,
            run_ctx,
            is_from_lod0=is_from_lod0,
        )

        # Always reproject normals from LOD0 to prevent generational shading drift
        delta_world_bu = meters_to_bu(tolerances.delta_world, run_ctx.unit_scale)
        NormalManager.reproject_custom_split_normals(lod_obj, lod0_obj, delta_world_bu, context=run_ctx.context)

        obj_tris, obj_mats = _finalize_tier_armature_and_metrics(
            lod_obj,
            lod_mesh,
            lod0_obj,
            run_ctx.armature_obj,
            tier_idx,
            run_ctx.max_influences,
        )
        tier_tris += obj_tris
        tier_mats += obj_mats
        generated_objs.append(lod_obj)

    props.last_culled_slender_count = int(props.last_culled_slender_count) + culled_slender_count
    tier.actual_tris = tier_tris
    tier.actual_triangles = tier_tris
    tier.mat_slots_count = tier_mats
    tier.generated_obj = generated_objs[0] if generated_objs else None
    tier.state = "BAKED"
    return generated_objs


def generate_all_lods(
    context: bpy.types.Context | None,
    props: LODSettingsProtocol | None,
    mesh_objs: list[bpy.types.Object],
    armature_obj: bpy.types.Object | None = None,
    base_name: str = "",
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

    props.last_culled_slender_count = 0

    orig_pose_pos = None
    arm_data = cast("bpy.types.Armature | None", armature_obj.data if armature_obj else None)
    if arm_data:
        orig_pose_pos = arm_data.pose_position
        arm_data.pose_position = "REST"

    try:
        base_name = base_name.split("_LOD")[0]
        src_coll, root_pivot = resolve_source_collection_and_pivot(
            context, mesh_objs, armature_obj, base_name, blend_data=blend_data
        )
        radius, fov_v = compute_scene_camera_fov_and_bounds(context.scene, mesh_objs)
        unit_scale = get_scene_unit_scale(context.scene)
        lods_list = list(props.lods)
        lod0_tris_per_obj = [_compute_lod0_stats([obj], context=context)[0] for obj in mesh_objs]
        total_lod0_tris = sum(lod0_tris_per_obj)
        run_ctx = _LODRunContext(
            base_name=base_name,
            lod0_mesh_objs=mesh_objs,
            lod0_tris_per_obj=lod0_tris_per_obj,
            armature_obj=armature_obj,
            props=props,
            render=context.scene.render,
            radius=radius,
            fov_v=fov_v,
            max_influences=int(props.max_bone_influences),
            context=context,
            blend_data=blend_data,
            unit_scale=unit_scale,
            total_lod0_tris=total_lod0_tris,
        )

        def _is_impostor_tier(idx: int, tier_item: LODTierProtocol) -> bool:
            if bool(tier_item.is_impostor):
                return True
            return (
                idx == len(lods_list) - 1 and bool(props.enable_impostor_lod) and bool(props.impostor_replace_last_lod)
            )

        all_tier_collections: list[bpy.types.Collection | None] = [src_coll]
        for i in range(1, len(lods_list)):
            if _is_impostor_tier(i, lods_list[i]):
                all_tier_collections.append(None)
                continue
            all_tier_collections.append(
                CollectionCloneDAG.get_or_create_sibling_collection(
                    src_coll, i, base_name, scene=context.scene, blend_data=blend_data
                )
            )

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

                if _is_impostor_tier(i, tier):
                    continue

                tier_coll = all_tier_collections[i]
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
                gen_objs = _process_tier(
                    tier_coll,
                    tier_pivot,
                    tier,
                    i,
                    prev_tier_meshes,
                    (prev_tier_pivot, root_pivot),
                    run_ctx,
                )
                if gen_objs:
                    prev_tier_meshes = gen_objs
                    prev_tier_pivot = tier_pivot or root_pivot

        if progress_callback is not None:
            progress_callback(total_steps, total_steps)

        msg = f"Successfully generated {len(lods_list)} Sibling LOD Collections for '{base_name}'"

        if bool(props.enable_impostor_lod) and impostor_callback is not None:
            try:
                res = impostor_callback(context)
                if res != {"FINISHED"}:
                    logger.warning("Automatic impostor generation returned: %s", res)
            except (RuntimeError, AttributeError, TypeError) as exc:
                logger.warning("Automatic impostor generation failed: %s", exc)
                msg += f" (Note: Impostor generation skipped: {exc})"

        impostor_skip_idx: int | None = None
        if bool(props.enable_impostor_lod):
            geom_count = sum(1 for t in lods_list if not bool(t.is_impostor))
            if geom_count == len(lods_list) and bool(props.impostor_replace_last_lod) and len(lods_list) > 1:
                geom_count -= 1
            impostor_skip_idx = max(1, geom_count)
        cleanup_stale_lod_collections(
            base_name,
            len(lods_list),
            skip_tier_idx=impostor_skip_idx,
            blend_data=blend_data,
        )
        update_lod_summary_metrics(props, lods_list)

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
        if arm_data and orig_pose_pos:
            cast("bpy.types.Armature", arm_data).pose_position = orig_pose_pos


__all__ = [
    "generate_all_lods",
    "LODTierProtocol",
    "LODSettingsProtocol",
    "_count_triangles",
    "_compute_lod0_stats",
    "_process_tier",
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
    "ModifierManager",
    "MSFSMaterialAnalyzer",
    "MSFSMaterialKind",
]
