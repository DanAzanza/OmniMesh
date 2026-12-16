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

from .compat import safe_free_bmesh
from .decimator import DecimateDelimit, MeshDecimator
from .exceptions import CollectionHierarchyError, DependencyInjectionError, OmniMeshError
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
from .lod_stats import (
    _TierTriangleBudget,
    _compute_lod0_tris_per_object,
    _compute_tier_target_tris,
    _count_triangles,
    _will_run_qem,
)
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


@dataclass(frozen=True, slots=True)
class _LODRunContext:
    """Immutable per-run parameters shared across all cascading LOD tiers."""

    base_name: str
    lod0_mesh_objs: list[bpy.types.Object]
    lod0_tris_per_obj: list[int]
    armature_obj: bpy.types.Object | None
    props: LODSettingsProtocol
    render: bpy.types.RenderSettings
    radius: float
    radius_bu: float
    fov_v: float
    max_influences: int
    context: bpy.types.Context
    blend_data: BlendData
    unit_scale: float = 1.0
    total_lod0_tris: int = 0


def _run_bmesh_sanitize_pass(bm: bmesh.types.BMesh) -> bool:
    """Runs full LOD0 mesh sanitization and returns True if geometry was altered."""
    san_stats = MeshSanitizer.sanitize_mesh_full(bm, options=SanitizeOptions())
    return any((v is True or (isinstance(v, int) and not isinstance(v, bool) and v > 0)) for v in san_stats.values())


def _run_bmesh_visibility_cull_pass(
    target_obj: bpy.types.Object,
    bm: bmesh.types.BMesh,
    screen_pct: float,
    tolerances: CoupledTolerances,
    run_ctx: _LODRunContext,
    *,
    run_occlusion: bool,
    run_slender: bool,
    use_unified_gpu: bool,
) -> tuple[int, bool]:
    """Runs occlusion and slender feature culling passes, returning (culled_slender_islands, bm_dirty)."""
    props = run_ctx.props
    culled_slender_count = 0
    bm_dirty = False
    gpu_subpixel_handled = False

    if run_occlusion:
        delta_world_bu = meters_to_bu(tolerances.delta_world, run_ctx.unit_scale)
        max_cull_delta = max(1e-4, run_ctx.radius_bu * SlenderFeatureCuller.MAX_RELATIVE_CULL_FRACTION)
        occ_delta_bu = min(delta_world_bu, max_cull_delta) if use_unified_gpu else None
        occ_res = HardenedOcclusionCuller.cull_interior_faces(
            target_obj,
            bm,
            ray_density=int(props.occlusion_ray_density),
            evaluate_alpha=bool(props.occlusion_evaluate_alpha),
            delta_world=occ_delta_bu,
        )
        gpu_subpixel_handled = occ_res.get("used_gpu_subpixel", 0) == 1
        if gpu_subpixel_handled:
            culled_slender_count += int(occ_res.get("culled_islands", 0))
        if int(occ_res.get("culled_faces", 0)) > 0:
            bm_dirty = True

    if run_slender and not gpu_subpixel_handled:
        res_slender = SlenderFeatureCuller.cull_slender_features(
            bm,
            screen_size_pct=screen_pct,
            root_radius_m=run_ctx.radius_bu,
            tau_sse=float(props.tau_sse),
            world_matrix=target_obj.matrix_world,
        )
        culled_slender_count += int(res_slender.get("culled_islands", 0))
        if int(res_slender.get("culled_faces", 0)) > 0:
            bm_dirty = True

    return culled_slender_count, bm_dirty


def _run_bmesh_planar_pass(
    bm: bmesh.types.BMesh,
    budget: _TierTriangleBudget,
    tolerances: CoupledTolerances,
    *,
    initial_tris: int,
    run_planar: bool,
    bm_dirty: bool,
    pin_uv: bool,
) -> tuple[bool, bool]:
    """Applies limited planar dissolve on distant tiers and triangulates leftover N-gons if QEM skips."""
    bm_tris = _count_triangles(bm) if bm_dirty else initial_tris
    planar_applied = False
    if run_planar and (budget.target_tris == 0 or bm_tris > budget.target_tris):
        planar_deg = min(5.0, max(1.0, tolerances.planar_angle_deg * 0.25))
        planar_delimit: set[DecimateDelimit] = {"SEAM", "SHARP", "MATERIAL"}
        if pin_uv:
            planar_delimit.add("UV")
        faces_before = len(bm.faces)
        MeshDecimator.apply_planar_limited_dissolve(bm, math.radians(planar_deg), delimit=planar_delimit)
        if len(bm.faces) != faces_before:
            planar_applied = True
            bm_dirty = True

    post_planar_tris = _count_triangles(bm) if (bm_dirty or planar_applied) else initial_tris
    will_run_qem = _will_run_qem(
        post_planar_tris, budget.target_tris, budget.desired_ratio, use_absolute=budget.use_absolute
    )
    if planar_applied and not will_run_qem and bmesh is not None:
        ngons = [f for f in bm.faces if len(f.verts) > 4]
        if ngons:
            bmesh.ops.triangulate(bm, faces=ngons)
    return planar_applied, bm_dirty


def _run_tier_bmesh_stage(
    target_obj: bpy.types.Object,
    target_mesh: bpy.types.Mesh,
    tier: LODTierProtocol,
    tier_idx: int,
    budget: _TierTriangleBudget,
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
        and (budget.use_absolute or budget.desired_ratio < 0.999)
        and (budget.target_tris == 0 or initial_tris > budget.target_tris)
    )
    if not any((run_sanitize, run_occlusion, run_slender, run_planar)) or bmesh is None:
        return 0, False, False

    bm = bmesh.new()
    try:
        bm.from_mesh(target_mesh)
        bm_dirty = _run_bmesh_sanitize_pass(bm) if run_sanitize else False
        culled_slender_count, cull_dirty = _run_bmesh_visibility_cull_pass(
            target_obj,
            bm,
            screen_pct,
            tolerances,
            run_ctx,
            run_occlusion=run_occlusion,
            run_slender=run_slender,
            use_unified_gpu=use_unified_gpu,
        )
        planar_applied, bm_dirty = _run_bmesh_planar_pass(
            bm,
            budget,
            tolerances,
            initial_tris=initial_tris,
            run_planar=run_planar,
            bm_dirty=bm_dirty or cull_dirty,
            pin_uv=pin_uv,
        )
        if bm_dirty:
            bm.to_mesh(target_mesh)
            target_mesh.update()
    finally:
        safe_free_bmesh(bm)
    return culled_slender_count, planar_applied, bm_dirty


def _prune_subpixel_bones_for_tier(
    target_obj: bpy.types.Object,
    tier: LODTierProtocol,
    run_ctx: _LODRunContext,
) -> None:
    """Prunes distal bones whose geometry projects below the sub-pixel threshold for this tier."""
    if not (run_ctx.armature_obj and len(target_obj.vertex_groups) > 0 and bool(run_ctx.props.enable_bone_pruning)):
        return
    screen_dist_m = (
        float(tier.distance_m)
        if float(tier.distance_m) > 0.0
        else compute_distance_from_screen_size(run_ctx.radius, float(tier.screen_size_pct) / 100.0, run_ctx.fov_v)
    )
    KinematicBonePruner.prune_kinematic_subtrees(
        target_obj,
        run_ctx.armature_obj,
        screen_distance_m=meters_to_bu(screen_dist_m, run_ctx.unit_scale),
        fov_v_rad=run_ctx.fov_v,
        resolution_y=run_ctx.render.resolution_y,
        pixel_threshold=1.5,
    )


def _apply_tier_qem(
    target_obj: bpy.types.Object,
    target_mesh: bpy.types.Mesh,
    budget: _TierTriangleBudget,
    run_ctx: _LODRunContext,
    *,
    pin_uv: bool,
) -> bool:
    """Applies QEM decimation if triangle counts still exceed the tier budget, returning True if run."""
    current_tris = _count_triangles(target_mesh)
    if not _will_run_qem(current_tris, budget.target_tris, budget.desired_ratio, use_absolute=budget.use_absolute):
        return False
    effective_qem_ratio = (
        budget.target_tris / float(current_tris)
        if (budget.target_tris > 0 and current_tris > 0)
        else budget.desired_ratio
    )
    effective_qem_ratio = max(0.001, min(1.0, effective_qem_ratio))

    delimit: set[DecimateDelimit] = set()
    if pin_uv:
        delimit.add("UV")
    if bool(run_ctx.props.pin_material_borders):
        delimit.add("MATERIAL")

    MeshDecimator.execute_decimate_qem(
        target_obj,
        effective_qem_ratio,
        use_curvature_weight=False,
        delimit=delimit,
        context=run_ctx.context,
    )
    return True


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
    budget = _compute_tier_target_tris(props, tier, lod0_source_tris, run_ctx.total_lod0_tris, desired_lod0_ratio)

    culled_slender_count, planar_applied, bm_dirty = _run_tier_bmesh_stage(
        target_obj,
        target_mesh,
        tier,
        tier_idx,
        budget,
        tolerances,
        run_ctx,
        is_from_lod0=is_from_lod0,
        pin_uv=pin_uv,
    )

    area_crit_bu2 = tolerances.area_crit / (run_ctx.unit_scale * run_ctx.unit_scale)
    MaterialOptimizer.consolidate_micro_materials(
        target_obj,
        area_crit=area_crit_bu2,
        preserve_slot_indexing=bool(props.preserve_slot_indexing),
    )
    _prune_subpixel_bones_for_tier(target_obj, tier, run_ctx)

    refreshed_mesh = cast("bpy.types.Mesh | None", target_obj.data)
    if refreshed_mesh is None:
        return culled_slender_count, False
    ran_qem = _apply_tier_qem(target_obj, refreshed_mesh, budget, run_ctx, pin_uv=pin_uv)
    return culled_slender_count, bool(ran_qem or planar_applied or (bm_dirty and had_custom_normals))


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
    *,
    is_decal: bool = False,
) -> float:
    """Computes desired LOD0-relative triangle ratio, respecting decal preservation floors."""
    target_tris_pct = float(tier.target_tris_pct)
    desired_ratio = target_tris_pct / 100.0 if target_tris_pct > 0.0 else tolerances.qem_ratio
    if is_decal and bool(props.msfs_preserve_decals):
        desired_ratio = max(desired_ratio, 0.75 if tier_idx <= 2 else 0.5)
    return max(0.0, min(1.0, desired_ratio))


def _process_tier_object(
    lod0_obj: bpy.types.Object,
    obj_idx: int,
    tier_coll: bpy.types.Collection | None,
    tier_pivot: bpy.types.Object | None,
    tier: LODTierProtocol,
    tier_idx: int,
    source_obj: bpy.types.Object,
    tolerances: CoupledTolerances,
    prev_pivots: tuple[bpy.types.Object | None, ...],
    protected: tuple[bpy.types.Object, ...],
    run_ctx: _LODRunContext,
) -> tuple[bpy.types.Object | None, int]:
    """Clones, sanitizes, decimates, re-weights, and reprojects split normals for a single object tier."""
    props = run_ctx.props
    lod0_count = len(run_ctx.lod0_mesh_objs)
    is_from_lod0 = source_obj == lod0_obj
    sub_name = f"{lod0_obj.name}_LOD{tier_idx}" if lod0_count > 1 else f"{run_ctx.base_name}_LOD{tier_idx}"
    remove_existing_tier_object(sub_name, protected, blend_data=run_ctx.blend_data)

    lod_obj = clone_mesh_object(source_obj, sub_name, tier_coll, tier_pivot, prev_pivots, run_ctx.context)
    if lod_obj is None or lod_obj.data is None:
        return None, 0
    lod_mesh = cast("bpy.types.Mesh", lod_obj.data)
    had_custom_normals = lod_mesh.has_custom_normals is True

    if is_from_lod0:
        if bool(props.purge_shape_keys):
            MeshDecimator.purge_all_shape_keys(lod_obj, context=run_ctx.context)
        else:
            MeshDecimator.reset_shape_keys_to_basis(lod_obj)

    if ModifierManager.has_unapplied_modifiers(lod_obj):
        ModifierManager.apply_all_modifiers_in_place(lod_obj, preserve_armature=True, context=run_ctx.context)

    lod_mesh = cast("bpy.types.Mesh", lod_obj.data)
    is_decal = MSFSMaterialAnalyzer.is_decal_mesh(lod0_obj)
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

    if run_ctx.armature_obj and len(lod_obj.vertex_groups) > 0:
        WeightSanitizer.normalize_and_clamp_weights(lod_obj, max_influences=run_ctx.max_influences)
        if had_custom_normals:
            needs_normal_reprojection = True

    if needs_normal_reprojection:
        delta_world_bu = meters_to_bu(tolerances.delta_world, run_ctx.unit_scale)
        NormalManager.reproject_custom_split_normals(lod_obj, lod0_obj, delta_world_bu, context=run_ctx.context)

    return lod_obj, culled_count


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
        lod_obj, obj_culled = _process_tier_object(
            lod0_obj,
            obj_idx,
            tier_coll,
            tier_pivot,
            tier,
            tier_idx,
            source_obj,
            tolerances,
            prev_pivots,
            protected,
            run_ctx,
        )
        culled_slender_count += obj_culled
        if lod_obj is None or lod_obj.data is None:
            continue
        obj_tris, obj_mats = _finalize_tier_metrics(lod_obj, cast("bpy.types.Mesh", lod_obj.data), lod0_obj, tier_idx)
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


def _clear_stale_tier_objects(
    src_coll: bpy.types.Collection,
    tier_coll: bpy.types.Collection,
    prev_tier_meshes: list[bpy.types.Object],
    run_ctx: _LODRunContext,
    root_pivot: bpy.types.Object | None,
) -> None:
    """Removes unprotected objects from a target tier collection before hierarchy cloning."""
    if tier_coll == src_coll:
        return
    protected_objs = tuple(
        o for o in (*run_ctx.lod0_mesh_objs, *prev_tier_meshes, run_ctx.armature_obj, root_pivot) if o is not None
    )
    safe_remove_collection_objects(
        tier_coll,
        predicate=lambda o, _keep=protected_objs: o not in _keep,
        blend_data=run_ctx.blend_data,
    )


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
        if tier_coll is None:
            raise CollectionHierarchyError(
                f"Missing destination collection for LOD{i} of '{run_ctx.base_name}'. "
                "Verify scene collection links are not read-only or uninitialized."
            )
        _clear_stale_tier_objects(src_coll, tier_coll, prev_tier_meshes, run_ctx, root_pivot)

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


def _create_tier_collections(
    src_coll: bpy.types.Collection,
    clean_base: str,
    lods_list: list[LODTierProtocol],
    props: LODSettingsProtocol,
    context: bpy.types.Context,
    blend_data: BlendData,
) -> list[bpy.types.Collection | None]:
    """Resolves or creates sibling LOD1..N collections, leaving impostor slots as None."""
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
    return all_tier_collections


def _run_impostor_callback(
    context: bpy.types.Context,
    props: LODSettingsProtocol,
    impostor_callback: Callable[[bpy.types.Context], object] | None,
) -> str:
    """Invokes optional impostor baking callback and returns any warning suffix for status reporting."""
    if not bool(props.enable_impostor_lod) or impostor_callback is None:
        return ""
    try:
        res = impostor_callback(context)
        if res != {"FINISHED"}:
            logger.warning("Automatic impostor generation returned: %s", res)
        return ""
    except (OmniMeshError, RuntimeError, AttributeError, TypeError) as exc:
        logger.warning("Automatic impostor generation failed: %s", exc)
        return f" (Note: Impostor generation skipped: {exc})"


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
    raw_prefix = base_name.split("_LOD")[0].strip() if base_name else ""
    clean_base = raw_prefix or mesh_objs[0].name.split("_LOD")[0].strip() or "Asset"
    src_coll, root_pivot = resolve_source_collection_and_pivot(
        context, mesh_objs, armature_obj, clean_base, blend_data=blend_data
    )
    if context.view_layer is not None:
        context.view_layer.update()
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
        radius_bu=meters_to_bu(radius, unit_scale),
        fov_v=fov_v,
        max_influences=int(props.max_bone_influences),
        context=context,
        blend_data=blend_data,
        unit_scale=unit_scale,
        total_lod0_tris=sum(lod0_tris_per_obj),
    )

    all_tier_collections = _create_tier_collections(src_coll, clean_base, lods_list, props, context, blend_data)
    valid_tier_collections = [c for c in all_tier_collections if c is not None]
    with LayerCollectionGuard(context.view_layer, valid_tier_collections):
        _process_lod_tiers(src_coll, root_pivot, lods_list, all_tier_collections, run_ctx, progress_callback)

    msg = f"Successfully generated {len(lods_list)} Sibling LOD Collections for '{clean_base}'"
    msg += _run_impostor_callback(context, props, impostor_callback)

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
    if blend_data is None:
        raise DependencyInjectionError(
            "blend_data must be provided explicitly to generate_all_lods. "
            "Pass context.blend_data or an explicit BlendData instance."
        )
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
