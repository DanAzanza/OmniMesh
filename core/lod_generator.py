"""
OmniMesh Core LOD Generation Engine.
Implements the cascading multi-stage geometry decimation, collection cloning,
modifier evaluation, topological repair, and bone pruning pipeline.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import logging
import math
from typing import TYPE_CHECKING, cast

from .decimator import DecimateDelimit, MeshDecimator
from .exceptions import OmniMeshError
from .gpu_occlusion import GPUOcclusionRenderer
from .hierarchy import CollectionCloneDAG, LayerCollectionGuard, safe_remove_collection_objects
from .lod_protocols import LODSettingsProtocol, LODTierProtocol
from .lod_setup import (
    cleanup_stale_lod_collections,
    clone_mesh_object,
    compute_scene_camera_fov_and_bounds,
    mark_lod_metadata,
    remove_existing_tier_object,
    resolve_impostor_slot_index,
    resolve_source_collection_and_pivot,
    update_lod_summary_metrics,
)
from .lod_stats import _compute_lod0_stats, _compute_lod0_tris_per_object, _count_triangles
from .material_analyzer import MSFSMaterialAnalyzer
from .materials import MaterialOptimizer
from .metrics import CoupledTolerances, compute_coupled_tolerances, compute_distance_from_screen_size
from .modifiers import ModifierManager
from .normals import NormalManager
from .occlusion import HardenedOcclusionCuller
from .rigging import KinematicBonePruner, WeightSanitizer, armature_rest_pose_context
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


def _compute_tier_target_tris(
    props: LODSettingsProtocol,
    tier: LODTierProtocol,
    lod0_source_tris: int,
    total_lod0_tris: int,
    desired_lod0_ratio: float,
) -> tuple[bool, int]:
    """Computes (use_absolute, target_tris) while preventing tiny sub-meshes from collapsing below 4 tris."""
    min_obj_tris = min(4, lod0_source_tris) if lod0_source_tris > 0 else 0
    use_absolute = str(props.lod_preset_budget_mode) == "ABSOLUTE" and int(tier.target_tris) > 0
    if use_absolute:
        abs_budget = int(tier.target_tris)
        share = (lod0_source_tris / float(total_lod0_tris)) if total_lod0_tris > 0 else 1.0
        floor_tris = min(min_obj_tris, abs_budget) if min_obj_tris > 0 else 1
        return True, max(floor_tris, int(round(abs_budget * share)))
    if lod0_source_tris <= 0:
        return False, 0
    return False, max(min_obj_tris, int(round(lod0_source_tris * desired_lod0_ratio)))


def _will_run_qem(use_absolute: bool, desired_lod0_ratio: float, current_tris: int, target_tris: int) -> bool:
    """Returns True iff execute_decimate_qem will invoke COLLAPSE/triangulate (effective ratio < 0.999)."""
    if not (use_absolute or desired_lod0_ratio < 0.999):
        return False
    if target_tris > 0:
        if current_tris <= target_tris:
            return False
        return (target_tris / float(current_tris)) < 0.999
    return current_tris > 0 and desired_lod0_ratio < 0.999


def _run_tier_bmesh_stage(
    target_obj: bpy.types.Object,
    target_mesh: bpy.types.Mesh,
    tier: LODTierProtocol,
    tier_idx: int,
    desired_lod0_ratio: float,
    use_absolute: bool,
    target_tris: int,
    tolerances: CoupledTolerances,
    run_ctx: _LODRunContext,
    *,
    is_from_lod0: bool,
    pin_uv: bool,
) -> tuple[int, bool, bool]:
    """Runs active BMesh cleanup/culling/planar passes and avoids no-op bm.to_mesh() overwrites."""
    props = run_ctx.props
    screen_pct = float(tier.screen_size_pct)
    initial_tris = _count_triangles(target_mesh)
    run_sanitize = is_from_lod0
    gpu_visibility_available = GPUOcclusionRenderer.is_available()
    occlusion_start = int(props.occlusion_lod_start)
    use_unified_gpu = gpu_visibility_available and bool(props.enable_slender_culling)
    run_occlusion = bool(props.enable_occlusion_culling) and (
        tier_idx >= occlusion_start if use_unified_gpu else tier_idx == occlusion_start
    )
    run_slender = bool(props.enable_slender_culling)
    run_planar = (
        screen_pct < 15.0
        and (use_absolute or desired_lod0_ratio < 0.999)
        and (target_tris == 0 or initial_tris > target_tris)
    )
    if not any((run_sanitize, run_occlusion, run_slender, run_planar)):
        return 0, False, False

    bm = bmesh.new()
    culled_slender_count = 0
    planar_applied = False
    bm_dirty = False
    gpu_subpixel_handled = False
    try:
        bm.from_mesh(target_mesh)
        if run_sanitize:
            san_stats = MeshSanitizer.sanitize_mesh_full(bm, options=SanitizeOptions())
            if isinstance(san_stats, dict) and any(
                (v is True or (isinstance(v, int) and not isinstance(v, bool) and v > 0)) for v in san_stats.values()
            ):
                bm_dirty = True

        if run_occlusion:
            root_radius_bu = meters_to_bu(run_ctx.radius, run_ctx.unit_scale)
            delta_world_bu = meters_to_bu(tolerances.delta_world, run_ctx.unit_scale)
            max_cull_delta = max(1e-4, root_radius_bu * SlenderFeatureCuller.MAX_RELATIVE_CULL_FRACTION)
            occ_delta_bu = min(delta_world_bu, max_cull_delta) if use_unified_gpu else None
            occ_res = HardenedOcclusionCuller.cull_interior_faces(
                target_obj,
                bm,
                ray_density=int(props.occlusion_ray_density),
                evaluate_alpha=bool(props.occlusion_evaluate_alpha),
                delta_world=occ_delta_bu,
            )
            gpu_subpixel_handled = isinstance(occ_res, dict) and occ_res.get("used_gpu_subpixel") == 1
            if (
                isinstance(occ_res, dict)
                and isinstance(occ_res.get("culled_faces"), int)
                and occ_res["culled_faces"] > 0
            ):
                bm_dirty = True

        if run_slender and not gpu_subpixel_handled:
            root_radius_bu = meters_to_bu(run_ctx.radius, run_ctx.unit_scale)
            res_slender = SlenderFeatureCuller.cull_slender_features(
                bm,
                screen_size_pct=screen_pct,
                resolution_y=run_ctx.render.resolution_y,
                root_radius_m=root_radius_bu,
                tau_sse=float(props.tau_sse),
                world_matrix=target_obj.matrix_world,
            )
            culled_slender_count += res_slender.get("culled_islands", 0)
            if (
                isinstance(res_slender, dict)
                and isinstance(res_slender.get("culled_faces"), int)
                and res_slender["culled_faces"] > 0
            ):
                bm_dirty = True

        bm_tris = _count_triangles(bm) if (bm_dirty and len(bm.faces) > 0) else initial_tris
        if run_planar and (target_tris == 0 or bm_tris > target_tris):
            planar_deg = min(5.0, max(1.0, tolerances.planar_angle_deg * 0.25))
            planar_delimit: set[DecimateDelimit] = {"SEAM", "SHARP", "MATERIAL"}
            if pin_uv:
                planar_delimit.add("UV")
            faces_before = len(bm.faces)
            MeshDecimator.apply_planar_limited_dissolve(bm, math.radians(planar_deg), delimit=planar_delimit)
            if len(bm.faces) != faces_before:
                planar_applied = True
                bm_dirty = True

        post_planar_tris = _count_triangles(bm) if len(bm.faces) > 0 else initial_tris
        will_run_qem = _will_run_qem(use_absolute, desired_lod0_ratio, post_planar_tris, target_tris)
        if planar_applied and not will_run_qem and bmesh is not None:
            ngons = [f for f in bm.faces if len(f.verts) > 4]
            if ngons:
                bmesh.ops.triangulate(bm, faces=ngons)

        if bm_dirty:
            bm.to_mesh(target_mesh)
            target_mesh.update()
    finally:
        bm.free()
    return culled_slender_count, planar_applied, bm_dirty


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
) -> tuple[int, bool]:
    """Runs sanitize, occlusion, slender culling, planar pre-dissolve, pruning, and QEM Collapse."""
    props = run_ctx.props
    screen_pct = float(tier.screen_size_pct)
    pin_uv = bool(props.pin_uv_seams) and screen_pct >= 10.0
    had_custom_normals = target_mesh.has_custom_normals is True
    use_absolute, target_tris = _compute_tier_target_tris(
        props, tier, lod0_source_tris, run_ctx.total_lod0_tris, desired_lod0_ratio
    )

    culled_slender_count, planar_applied, bm_dirty = _run_tier_bmesh_stage(
        target_obj,
        target_mesh,
        tier,
        tier_idx,
        desired_lod0_ratio,
        use_absolute,
        target_tris,
        tolerances,
        run_ctx,
        is_from_lod0=is_from_lod0,
        pin_uv=pin_uv,
    )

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

    current_tris = _count_triangles(target_mesh)
    needs_reduction = _will_run_qem(use_absolute, desired_lod0_ratio, current_tris, target_tris)

    if needs_reduction:
        effective_qem_ratio = (
            target_tris / float(current_tris) if (target_tris > 0 and current_tris > 0) else desired_lod0_ratio
        )
        effective_qem_ratio = max(0.001, min(1.0, effective_qem_ratio))

        delimit: set[DecimateDelimit] = set()
        if pin_uv:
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

    return culled_slender_count, bool(needs_reduction or planar_applied or (bm_dirty and had_custom_normals))


def _finalize_tier_metrics(
    target_obj: bpy.types.Object,
    target_mesh: bpy.types.Mesh,
    source_ref_obj: bpy.types.Object | None,
    tier_idx: int,
) -> tuple[int, int]:
    """Updates mesh, stamps LOD metadata, and returns final triangle and material counts."""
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
        had_custom_normals = lod_mesh.has_custom_normals is True

        if bool(props.purge_shape_keys) and is_from_lod0:
            MeshDecimator.purge_all_shape_keys(lod_obj, context=run_ctx.context)

        if ModifierManager.has_unapplied_modifiers(lod_obj):
            ModifierManager.apply_all_modifiers_in_place(lod_obj, preserve_armature=True, context=run_ctx.context)

        is_decal = MSFSMaterialAnalyzer.is_decal_mesh(lod0_obj) if MSFSMaterialAnalyzer else False
        desired_ratio = _resolve_desired_ratio(tier, tier_idx, tolerances, props, is_decal=is_decal)
        obj_lod0_tris = run_ctx.lod0_tris_per_obj[obj_idx] if obj_idx < len(run_ctx.lod0_tris_per_obj) else 0

        culled_count, needs_normal_reprojection = _sanitize_and_decimate_tier_mesh(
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
        culled_slender_count += culled_count

        # Clamp skin weights BEFORE reprojecting split normals so bm.to_mesh() does not wipe custom normals
        if run_ctx.armature_obj and len(lod_obj.vertex_groups) > 0:
            WeightSanitizer.normalize_and_clamp_weights(lod_obj, max_influences=run_ctx.max_influences)
            if had_custom_normals:
                needs_normal_reprojection = True

        if needs_normal_reprojection:
            delta_world_bu = meters_to_bu(tolerances.delta_world, run_ctx.unit_scale)
            NormalManager.reproject_custom_split_normals(lod_obj, lod0_obj, delta_world_bu, context=run_ctx.context)

        obj_tris, obj_mats = _finalize_tier_metrics(lod_obj, lod_mesh, lod0_obj, tier_idx)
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


def _is_impostor_tier(idx: int, tier_item: LODTierProtocol, lod_count: int, props: LODSettingsProtocol) -> bool:
    """Returns True when tier_item is reserved for an impostor slot."""
    if bool(tier_item.is_impostor):
        return True
    return idx == lod_count - 1 and bool(props.enable_impostor_lod) and bool(props.impostor_replace_last_lod)


def _process_lod_tiers(
    src_coll: bpy.types.Collection,
    root_pivot: bpy.types.Object | None,
    lods_list: list[LODTierProtocol],
    all_tier_collections: list[bpy.types.Collection | None],
    run_ctx: _LODRunContext,
    progress_callback: Callable[[int, int], None] | None,
) -> None:
    """Iterates LOD0..N sequentially, baking cascading geometry and tier metadata."""
    total_steps = max(1, len(lods_list))
    prev_tier_meshes: list[bpy.types.Object] = list(run_ctx.lod0_mesh_objs)
    prev_tier_pivot: bpy.types.Object | None = root_pivot

    for i, tier in enumerate(lods_list):
        if progress_callback is not None:
            progress_callback(i, total_steps)
        if i == 0:
            tier.actual_tris = run_ctx.total_lod0_tris
            tier.actual_triangles = run_ctx.total_lod0_tris
            tier.mat_slots_count = sum(len(obj.material_slots) for obj in run_ctx.lod0_mesh_objs)
            tier.generated_obj = run_ctx.lod0_mesh_objs[0] if run_ctx.lod0_mesh_objs else None
            tier.state = "SOURCE"
            continue
        if _is_impostor_tier(i, tier, len(lods_list), run_ctx.props):
            continue

        tier_coll = all_tier_collections[i]
        if tier_coll is not None and tier_coll != src_coll:
            protected_objs = tuple(
                o
                for o in (*run_ctx.lod0_mesh_objs, *prev_tier_meshes, run_ctx.armature_obj, root_pivot)
                if o is not None
            )
            safe_remove_collection_objects(
                tier_coll,
                predicate=lambda o, _keep=protected_objs: o not in _keep,
                blend_data=run_ctx.blend_data,
            )

        dag_info = CollectionCloneDAG.clone_collection_hierarchy(
            src_coll,
            tier_coll,
            i,
            run_ctx.base_name,
            armature_obj=run_ctx.armature_obj,
            pivot_obj=root_pivot,
            context=run_ctx.context,
            blend_data=run_ctx.blend_data,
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


def _execute_lod_pipeline(
    context: bpy.types.Context,
    props: LODSettingsProtocol,
    mesh_objs: list[bpy.types.Object],
    armature_obj: bpy.types.Object | None,
    base_name: str,
    blend_data: BlendData,
    impostor_callback: Callable[[bpy.types.Context], object] | None,
    progress_callback: Callable[[int, int], None] | None,
) -> tuple[bool, str]:
    """Coordinates bounds computation, tier collection setup, cascading generation, and cleanup."""
    clean_base = base_name.split("_LOD")[0]
    src_coll, root_pivot = resolve_source_collection_and_pivot(
        context, mesh_objs, armature_obj, clean_base, blend_data=blend_data
    )
    radius, fov_v = compute_scene_camera_fov_and_bounds(context.scene, mesh_objs)
    unit_scale = get_scene_unit_scale(context.scene)
    lods_list = list(props.lods)
    lod0_tris_per_obj = _compute_lod0_tris_per_object(mesh_objs, context=context)
    run_ctx = _LODRunContext(
        base_name=clean_base,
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
        total_lod0_tris=sum(lod0_tris_per_obj),
    )

    all_tier_collections: list[bpy.types.Collection | None] = [src_coll]
    for i in range(1, len(lods_list)):
        if _is_impostor_tier(i, lods_list[i], len(lods_list), props):
            all_tier_collections.append(None)
            continue
        all_tier_collections.append(
            CollectionCloneDAG.get_or_create_sibling_collection(
                src_coll, i, clean_base, scene=context.scene, blend_data=blend_data
            )
        )

    valid_tier_collections = [c for c in all_tier_collections if c is not None]
    with LayerCollectionGuard(context.view_layer, valid_tier_collections):
        _process_lod_tiers(src_coll, root_pivot, lods_list, all_tier_collections, run_ctx, progress_callback)

    msg = f"Successfully generated {len(lods_list)} Sibling LOD Collections for '{clean_base}'"
    if bool(props.enable_impostor_lod) and impostor_callback is not None:
        try:
            res = impostor_callback(context)
            if res != {"FINISHED"}:
                logger.warning("Automatic impostor generation returned: %s", res)
        except (RuntimeError, AttributeError, TypeError) as exc:
            logger.warning("Automatic impostor generation failed: %s", exc)
            msg += f" (Note: Impostor generation skipped: {exc})"

    impostor_skip_idx = (
        resolve_impostor_slot_index(lods_list, replace_last_lod=bool(props.impostor_replace_last_lod))
        if bool(props.enable_impostor_lod)
        else None
    )
    cleanup_stale_lod_collections(clean_base, len(lods_list), skip_tier_idx=impostor_skip_idx, blend_data=blend_data)
    update_lod_summary_metrics(props, lods_list)
    return True, msg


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

    try:
        with armature_rest_pose_context(armature_obj, context=context):
            return _execute_lod_pipeline(
                context, props, mesh_objs, armature_obj, base_name, blend_data, impostor_callback, progress_callback
            )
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
]
