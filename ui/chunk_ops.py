# pyright: reportInvalidTypeForm=none
"""
OmniMesh Spatial Chunking & HLOD Generation Operators.
Architected for Blender 5.0+ & Blender 5.2 LTS.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, cast

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import bpy
    from bpy.types import Operator
else:
    try:
        import bpy
        from bpy.types import Operator
    except ImportError:
        bpy = None
        Operator = object

try:
    from ..core.chunk_merger import HLODClusterMerger
    from ..core.chunking import MeshChunkSlicer, SpatialGridSpec
    from ..core.decimator import MeshDecimator
    from ..core.exceptions import OmniMeshError
    from ..core.hierarchy import LayerCollectionGuard
    from ..core.materials import MaterialOptimizer
    from ..core.recursive_hlod import RecursiveHLODManager
    from .rna_helpers import register_classes, unregister_classes
    from .utils import (
        get_lod0_mesh_objects,
        get_selected_mesh_objects,
        resolve_asset_base_name,
        resolve_blend_data,
        resolve_effective_asset_name,
        resolve_lod_context,
        safe_report,
    )
except (ImportError, ValueError):
    from core.chunk_merger import HLODClusterMerger
    from core.chunking import MeshChunkSlicer, SpatialGridSpec
    from core.decimator import MeshDecimator
    from core.exceptions import OmniMeshError
    from core.hierarchy import LayerCollectionGuard
    from core.materials import MaterialOptimizer
    from core.recursive_hlod import RecursiveHLODManager
    from ui.rna_helpers import register_classes, unregister_classes
    from ui.utils import (
        get_lod0_mesh_objects,
        get_selected_mesh_objects,
        resolve_asset_base_name,
        resolve_blend_data,
        resolve_effective_asset_name,
        resolve_lod_context,
        safe_report,
    )


def _resolve_chunk_props(context: Any) -> Any | None:
    props, _, _ = resolve_lod_context(context)
    if props is not None:
        return props
    scene = getattr(context, "scene", None)
    return getattr(scene, "lod_tool", None) if scene is not None else None


def _get_or_create_collection(bdata: Any, scene: Any, name: str) -> Any:
    coll = bdata.collections.get(name)
    if coll is None:
        coll = bdata.collections.new(name=name)
        scene.collection.children.link(coll)
    return coll


def _voxel_remesh_object(context: Any, obj: Any, voxel_size: float) -> bool:
    """Applies voxel remesh on one mesh with CoW isolation and active-object restoration."""
    mesh_data = obj.data
    if mesh_data is None or not hasattr(mesh_data, "remesh_voxel_size"):
        return False
    shape_keys = mesh_data.shape_keys
    if shape_keys is not None and getattr(shape_keys, "key_blocks", None):
        logger.warning("Skipping voxel remesh on %s: mesh has shape keys", obj.name)
        return False
    users = mesh_data.users
    if isinstance(users, int) and users > 1 and hasattr(mesh_data, "copy"):
        mesh_data = mesh_data.copy()
        obj.data = mesh_data
    mesh_data.remesh_voxel_size = voxel_size
    mesh_data.remesh_mode = "VOXEL"

    vl = getattr(context, "view_layer", None)
    vl_objs = getattr(vl, "objects", None) if vl is not None else None
    prev_active = vl_objs.active if vl_objs is not None else None
    try:
        if hasattr(context, "temp_override"):
            with cast(Any, context).temp_override(active_object=obj, object=obj, selected_objects=[obj]):
                bpy.ops.object.voxel_remesh()
            return True
        if vl_objs is not None:
            vl_objs.active = obj
            bpy.ops.object.voxel_remesh()
            return True
        return False
    finally:
        if vl_objs is not None and vl_objs.active != prev_active:
            try:
                vl_objs.active = prev_active
            except (ReferenceError, AttributeError, RuntimeError) as exc:
                logger.debug("Could not restore active object after voxel remesh: %s", exc)


class LOD_OT_spatial_chunk_and_generate(Operator):
    """Spatially partitions massive assets into AABB grid chunks with seam-locked LODs and HLOD merging."""

    bl_idname = "omnimesh.spatial_chunk_and_generate"
    bl_label = "Partition & Generate Chunked LODs"
    bl_description = "Split large assets into spatial grid chunks and generate seam-locked LODs and HLOD clusters"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: Any) -> bool:
        return bool(context and (get_lod0_mesh_objects(context) or get_selected_mesh_objects(context)))

    @staticmethod
    def _resolve_decimation_ratios(props: Any) -> tuple[float, float]:
        tiers = props.lods if len(props.lods) >= 2 else props.lod_preset_active_tiers
        if len(tiers) < 2:
            return 0.5, 0.15
        lod1_ratio = max(0.01, min(0.99, tiers[1].target_tris_pct / 100.0))
        hlod_idx = min(len(tiers) - 1, max(2, int(props.hlod_start_tier)))
        hlod_ratio = max(0.005, min(0.5, tiers[hlod_idx].target_tris_pct / 100.0))
        return lod1_ratio, hlod_ratio

    @staticmethod
    def _resolve_base_name(context: Any, props: Any, mesh_objs: list[Any], source_obj: Any) -> str:
        eff_asset = resolve_effective_asset_name(context, props)
        fallback_asset = (
            eff_asset
            if eff_asset and eff_asset not in {"AUTO", "NONE"}
            else resolve_asset_base_name(context, mesh_objs)
        )
        raw_name = props.export_base_name or fallback_asset or source_obj.name or "Asset"
        return raw_name.split("_LOD")[0].split("_Chunk")[0]

    def _compute_grid_spec(
        self, mesh_objs: list[Any], source_obj: Any, props: Any
    ) -> tuple[SpatialGridSpec, int] | None:
        cell_size = float(props.chunk_cell_size)
        split_z = bool(props.chunk_split_z)
        z_cell_size = float(props.chunk_cell_size_z)
        try:
            grid_spec = (
                SpatialGridSpec.from_objects(
                    mesh_objs, cell_size_meters=cell_size, split_z=split_z, z_cell_size=z_cell_size
                )
                if len(mesh_objs) > 1
                else SpatialGridSpec.from_object(
                    source_obj, cell_size_meters=cell_size, split_z=split_z, z_cell_size=z_cell_size
                )
            )
        except (OmniMeshError, ValueError, RuntimeError) as exc:
            safe_report(self, {"ERROR"}, f"Spatial grid computation failed: {exc}")
            return None
        total_cells = grid_spec.num_cells_x * grid_spec.num_cells_y * (grid_spec.num_cells_z if split_z else 1)
        if grid_spec.num_cells_x == 1 and grid_spec.num_cells_y == 1 and (not split_z or grid_spec.num_cells_z == 1):
            safe_report(
                self,
                {"WARNING"},
                f"Asset bounds are smaller than cell size ({cell_size:.1f}m). Use standard 'Generate LODs'.",
            )
            return None
        return grid_spec, total_cells

    def _slice_lod0_chunks(
        self,
        context: Any,
        bdata: Any,
        mesh_objs: list[Any],
        grid_spec: SpatialGridSpec,
        base_name: str,
        props: Any,
    ) -> tuple[Any, list[Any]] | None:
        lod0_coll = _get_or_create_collection(bdata, context.scene, f"{base_name}_Chunks_LOD0")
        part_mode = props.chunk_partitioning_mode
        target_polys = int(props.adaptive_cluster_target_polys)
        chunk_objs_lod0: list[Any] = []
        multi_mesh = len(mesh_objs) > 1
        try:
            for source_obj in mesh_objs:
                obj_base = (
                    source_obj.name.split("_LOD")[0].split("_Chunk")[0] if multi_mesh and source_obj.name else base_name
                )
                objs = MeshChunkSlicer.slice_and_partition(
                    source_obj=source_obj,
                    grid_spec=grid_spec,
                    base_name=obj_base,
                    target_collection=lod0_coll,
                    partitioning_mode=part_mode,
                    target_cluster_polys=target_polys,
                    context=context,
                    blend_data=bdata,
                )
                chunk_objs_lod0.extend(objs)
        except (OmniMeshError, ValueError, RuntimeError) as exc:
            logger.error("Spatial slicing failed: %s", exc, exc_info=True)
            safe_report(self, {"ERROR"}, f"Spatial slicing failed: {exc}")
            return None
        if not chunk_objs_lod0:
            safe_report(self, {"ERROR"}, "No chunks generated from mesh.")
            return None
        return lod0_coll, chunk_objs_lod0

    @staticmethod
    def _generate_lod1_chunks(
        context: Any,
        bdata: Any,
        chunk_objs_lod0: list[Any],
        lod0_coll: Any,
        base_name: str,
        lod1_ratio: float,
    ) -> tuple[Any, list[Any]]:
        lod1_coll = _get_or_create_collection(bdata, context.scene, f"{base_name}_Chunks_LOD1")
        chunk_objs_lod1: list[Any] = []
        with LayerCollectionGuard(getattr(context, "view_layer", None), [lod0_coll, lod1_coll]):
            for chunk_lod0 in chunk_objs_lod0:
                c_data = chunk_lod0.data.copy()
                c_data.name = f"{chunk_lod0.name}_LOD1_Mesh"
                c_obj = bdata.objects.new(name=f"{chunk_lod0.name}_LOD1", object_data=c_data)
                c_obj.matrix_world = chunk_lod0.matrix_world.copy()
                lod1_coll.objects.link(c_obj)
                try:
                    MaterialOptimizer.consolidate_micro_materials(c_obj, area_threshold_pct=0.5)
                except OmniMeshError as exc:
                    logger.debug("Material consolidation skipped for chunk %s: %s", c_obj.name, exc)
                MeshDecimator.execute_decimate_qem(
                    obj=c_obj,
                    target_ratio=lod1_ratio,
                    use_curvature_weight=True,
                    group_name="OMNIMESH_SEAM_LOCKED",
                    vertex_group_factor=1.0,
                    cleanup_group=False,
                    context=context,
                )
                chunk_objs_lod1.append(c_obj)
        return lod1_coll, chunk_objs_lod1

    def _build_single_hlod_tier(
        self,
        context: Any,
        bdata: Any,
        current_input_chunks: list[Any],
        base_name: str,
        tier_idx: int,
        tier_ratio: float,
        grid_spec: SpatialGridSpec,
        *,
        is_terminal: bool,
        use_voxel_shell: bool,
        voxel_size: float,
    ) -> list[Any]:
        hlod_coll = _get_or_create_collection(bdata, context.scene, f"{base_name}_HLOD_LOD{tier_idx}")
        clusters = RecursiveHLODManager.group_chunks_quadtree(
            chunk_objs=current_input_chunks, grid_spec=grid_spec, stride=2
        )
        with LayerCollectionGuard(getattr(context, "view_layer", None), [hlod_coll]):
            tier_hlod_objs = RecursiveHLODManager.build_hierarchical_tier(
                parent_clusters=clusters,
                base_name=base_name,
                tier_index=tier_idx,
                target_collection=hlod_coll,
                target_ratio=tier_ratio,
                weld_dist=0.002,
                is_terminal_tier=is_terminal,
                use_voxel_shell=(is_terminal and use_voxel_shell),
                voxel_size=voxel_size,
                context=context,
                blend_data=bdata,
            )
        logger.info(
            "Generated Hierarchical HLOD LOD%d: %d clusters (ratio %.3f)",
            tier_idx,
            len(tier_hlod_objs),
            tier_ratio,
        )
        return tier_hlod_objs

    def _generate_hierarchical_hlod(
        self,
        context: Any,
        bdata: Any,
        chunk_objs_lod1: list[Any],
        base_name: str,
        props: Any,
        grid_spec: SpatialGridSpec,
        use_voxel_shell: bool,
        voxel_size: float,
    ) -> None:
        current_input_chunks = chunk_objs_lod1
        start_tier = max(2, int(props.hlod_start_tier))
        max_tier = len(props.lods) - 1
        for tier_idx in range(start_tier, max_tier + 1):
            tier_ratio = max(0.005, min(0.5, props.lods[tier_idx].target_tris_pct / 100.0))
            try:
                tier_hlod_objs = self._build_single_hlod_tier(
                    context,
                    bdata,
                    current_input_chunks,
                    base_name,
                    tier_idx,
                    tier_ratio,
                    grid_spec,
                    is_terminal=(tier_idx == max_tier),
                    use_voxel_shell=use_voxel_shell,
                    voxel_size=voxel_size,
                )
            except (OmniMeshError, ValueError, RuntimeError) as exc:
                logger.error("Hierarchical HLOD tier LOD%d failed: %s", tier_idx, exc, exc_info=True)
                safe_report(self, {"WARNING"}, f"HLOD tier {tier_idx} failed: {exc}")
                continue
            if tier_hlod_objs:
                current_input_chunks = tier_hlod_objs

    def _generate_flat_hlod(
        self,
        context: Any,
        bdata: Any,
        chunk_objs_lod1: list[Any],
        base_name: str,
        hlod_ratio: float,
    ) -> None:
        hlod_coll = _get_or_create_collection(bdata, context.scene, f"{base_name}_HLOD_LOD2")
        with LayerCollectionGuard(getattr(context, "view_layer", None), [hlod_coll]):
            try:
                hlod_obj = HLODClusterMerger.merge_chunks_for_hlod(
                    chunk_objs=chunk_objs_lod1,
                    hlod_name=f"{base_name}_HLOD_LOD2",
                    target_collection=hlod_coll,
                    weld_dist=0.002,
                    blend_data=bdata,
                )
                if hlod_obj:
                    MeshDecimator.execute_decimate_qem(
                        obj=hlod_obj,
                        target_ratio=hlod_ratio,
                        use_curvature_weight=False,
                        cleanup_group=True,
                        context=context,
                    )
                    logger.info("Generated flat HLOD mesh: %s (ratio %.3f)", hlod_obj.name, hlod_ratio)
            except (OmniMeshError, ValueError, RuntimeError) as exc:
                logger.error("HLOD cluster merging failed: %s", exc, exc_info=True)
                safe_report(self, {"WARNING"}, f"HLOD merging failed: {exc}")

    def _generate_hlod_tiers(
        self,
        context: Any,
        bdata: Any,
        chunk_objs_lod1: list[Any],
        base_name: str,
        props: Any,
        grid_spec: SpatialGridSpec,
        hlod_ratio: float,
    ) -> None:
        if not (props.enable_hlod and props.hlod_start_tier <= 2):
            return
        if bool(props.enable_hierarchical_hlod) and len(props.lods) >= 3:
            self._generate_hierarchical_hlod(
                context=context,
                bdata=bdata,
                chunk_objs_lod1=chunk_objs_lod1,
                base_name=base_name,
                props=props,
                grid_spec=grid_spec,
                use_voxel_shell=bool(props.hlod_proxy_remesh),
                voxel_size=float(props.hlod_proxy_voxel_size),
            )
            return
        self._generate_flat_hlod(
            context=context,
            bdata=bdata,
            chunk_objs_lod1=chunk_objs_lod1,
            base_name=base_name,
            hlod_ratio=hlod_ratio,
        )

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        props = _resolve_chunk_props(context)
        if props is None:
            return {"CANCELLED"}
        bdata = resolve_blend_data(context)
        if bdata is None:
            safe_report(self, {"ERROR"}, "BlendData is not available for spatial chunking.")
            return {"CANCELLED"}

        mesh_objs = get_lod0_mesh_objects(context) or get_selected_mesh_objects(context)
        if not mesh_objs:
            safe_report(self, {"WARNING"}, "No valid LOD0 mesh objects found for spatial partitioning.")
            return {"CANCELLED"}

        active_obj = getattr(context, "active_object", None)
        source_obj = active_obj if active_obj in mesh_objs else mesh_objs[0]
        base_name = self._resolve_base_name(context, props, mesh_objs, source_obj)
        grid_result = self._compute_grid_spec(mesh_objs, source_obj, props)
        if grid_result is None:
            return {"CANCELLED"}
        grid_spec, total_cells = grid_result
        logger.info(
            "Spatial Grid initialized: %dx%d (%d cells total, %.1fm x %.1fm)",
            grid_spec.num_cells_x,
            grid_spec.num_cells_y,
            total_cells,
            grid_spec.cell_size_x,
            grid_spec.cell_size_y,
        )

        lod0_result = self._slice_lod0_chunks(context, bdata, mesh_objs, grid_spec, base_name, props)
        if lod0_result is None:
            return {"CANCELLED"}
        lod0_coll, chunk_objs_lod0 = lod0_result
        lod1_ratio, hlod_ratio = self._resolve_decimation_ratios(props)
        try:
            _, chunk_objs_lod1 = self._generate_lod1_chunks(
                context, bdata, chunk_objs_lod0, lod0_coll, base_name, lod1_ratio
            )
        except OmniMeshError as exc:
            safe_report(self, {"ERROR"}, f"LOD1 chunk generation failed: {exc}")
            return {"CANCELLED"}

        self._generate_hlod_tiers(context, bdata, chunk_objs_lod1, base_name, props, grid_spec, hlod_ratio)
        safe_report(
            self, {"INFO"}, f"Successfully generated {len(chunk_objs_lod0)} chunks with seam protection and HLOD."
        )
        return {"FINISHED"}


class LOD_OT_voxel_scan_cleanup(Operator):
    """Opt-in Pre-Processing: Remeshes raw, non-manifold photogrammetry scans into a clean watertight shell across LOD0 meshes."""

    bl_idname = "omnimesh.voxel_scan_cleanup"
    bl_label = "Voxel Reconstruct Scan"
    bl_description = "Voxel-remesh non-manifold photogrammetry scans into a watertight shell across LOD0 meshes"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: Any) -> bool:
        if not context:
            return False
        if get_lod0_mesh_objects(context) or get_selected_mesh_objects(context):
            return True
        active = getattr(context, "active_object", None)
        return bool(active and active.type == "MESH")

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        props = _resolve_chunk_props(context)
        if props is None:
            return {"CANCELLED"}
        mesh_objs = get_lod0_mesh_objects(context) or get_selected_mesh_objects(context)
        if not mesh_objs:
            active = getattr(context, "active_object", None)
            if active is not None and active.type == "MESH":
                mesh_objs = [active]
        if not mesh_objs:
            safe_report(self, {"WARNING"}, "No valid LOD0 mesh objects found for voxel reconstruction.")
            return {"CANCELLED"}

        voxel_size = max(0.005, min(1.0, float(props.scan_remesh_voxel_size)))
        target_cols = [c for obj in mesh_objs for c in (obj.users_collection or ())]
        try:
            with LayerCollectionGuard(getattr(context, "view_layer", None), target_cols):
                remeshed_count = sum(1 for obj in mesh_objs if _voxel_remesh_object(context, obj, voxel_size))
        except (OmniMeshError, RuntimeError, ValueError) as exc:
            logger.error("Voxel scan cleanup failed: %s", exc, exc_info=True)
            safe_report(self, {"ERROR"}, f"Voxel reconstruction failed: {exc}")
            return {"CANCELLED"}

        if remeshed_count == 0:
            safe_report(self, {"WARNING"}, "Voxel remeshing is not supported on this Blender version.")
            return {"CANCELLED"}
        safe_report(
            self,
            {"INFO"},
            f"Voxel surface reconstruction applied to {remeshed_count} LOD0 mesh(es) (voxel={voxel_size:.3f}m).",
        )
        return {"FINISHED"}


CLASSES = (
    LOD_OT_spatial_chunk_and_generate,
    LOD_OT_voxel_scan_cleanup,
)


def register_chunk_operators() -> None:
    register_classes(bpy, CLASSES, logger_inst=logger)


def unregister_chunk_operators() -> None:
    unregister_classes(bpy, CLASSES, logger_inst=logger)
