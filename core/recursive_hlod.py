"""
Recursive Quadtree/Octree HLOD Manager for OmniMesh.
Spatially clusters adjacent chunk meshes into hierarchical LOD tiers (2x2 / 2x2x2)
with seam welding, stationary pivot recentering, and optional terminal voxel proxy shell.
"""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING, cast

from .chunk_merger import HLODClusterMerger
from .chunking import SEAM_GROUP_NAME, SpatialGridSpec
from .compat import Vector, remove_datablock_safe, run_cleanup_step
from .decimator import MeshDecimator
from .exceptions import DependencyInjectionError, TopologyError
from .units import get_scene_unit_scale, meters_to_bu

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

logger = logging.getLogger(__name__)

_CLUSTER_COORD_RE = re.compile(r"Cluster_X(\d+)-(\d+)_Y(\d+)-(\d+)(?:_Z(\d+))?")
_CHUNK_COORD_RE = re.compile(r"X(\d+)[-_]Y(\d+)(?:[-_]Z(\d+))?")


def _is_finite_numeric(val: object) -> bool:
    """Returns True for int/float excluding booleans."""
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _copy_object_vertex_groups(src_obj: bpy.types.Object, dst_obj: bpy.types.Object) -> None:
    """Copies vertex group names and per-vertex weights from a single chunk onto its HLOD clone."""
    src_mesh = cast("bpy.types.Mesh | None", src_obj.data)
    if src_mesh is None or src_obj.vertex_groups is None or dst_obj.vertex_groups is None:
        return
    src_groups = list(src_obj.vertex_groups)
    if not src_groups:
        return

    weights_by_vg: dict[int, list[tuple[int, float]]] = {vg.index: [] for vg in src_groups}
    for v in src_mesh.vertices or ():
        for g in v.groups or ():
            bucket = weights_by_vg.get(g.group)
            if bucket is not None:
                bucket.append((v.index, float(g.weight)))

    for vg in src_groups:
        new_vg = dst_obj.vertex_groups.new(name=vg.name)
        for vert_idx, weight in weights_by_vg.get(vg.index, ()):
            new_vg.add([vert_idx], weight, "REPLACE")


def _compute_clamped_voxel_size(
    mesh: bpy.types.Mesh,
    obj: bpy.types.Object,
    voxel_size_m: float,
    scene: bpy.types.Scene | None,
) -> float:
    """Computes scene/world-scaled voxel size clamped so the remesh grid never exceeds 512 cells."""
    verts = mesh.vertices
    min_co = [min(v.co[i] for v in verts) for i in range(3)]
    max_co = [max(v.co[i] for v in verts) for i in range(3)]
    max_local_dim = max(max_co[i] - min_co[i] for i in range(3))

    scale_vec = obj.scale if obj.scale is not None else (1.0, 1.0, 1.0)
    max_scale = max(1e-4, max(abs(float(scale_vec[0])), abs(float(scale_vec[1])), abs(float(scale_vec[2]))))
    unit_scale = get_scene_unit_scale(scene)
    voxel_bu = meters_to_bu(max(1e-4, float(voxel_size_m)), unit_scale) / max_scale
    safe_min_voxel = max(0.01, max_local_dim / 512.0)
    return max(safe_min_voxel, voxel_bu)


class RecursiveHLODManager:
    """Orchestrates recursive pairwise / quadtree HLOD generation across distance tiers."""

    @staticmethod
    def extract_cell_coordinates(
        obj: bpy.types.Object | None,
        grid_spec: SpatialGridSpec | None = None,
    ) -> tuple[int, int, int]:
        """Extracts discrete (ix, iy, iz) coordinates from RNA properties, object name, or AABB center."""
        if not obj:
            return (0, 0, 0)

        c_ix = obj.get("_chunk_ix")
        c_iy = obj.get("_chunk_iy")
        if _is_finite_numeric(c_ix) and _is_finite_numeric(c_iy):
            c_iz = obj.get("_chunk_iz", 0)
            iz_val = int(c_iz) if _is_finite_numeric(c_iz) else 0
            return (int(c_ix), int(c_iy), iz_val)

        name = obj.name
        m_clust = list(_CLUSTER_COORD_RE.finditer(name))
        if m_clust:
            last = m_clust[-1]
            return (int(last.group(1)), int(last.group(3)), int(last.group(5)) if last.group(5) else 0)

        m_chunk = list(_CHUNK_COORD_RE.finditer(name))
        if m_chunk:
            last = m_chunk[-1]
            return (int(last.group(1)), int(last.group(2)), int(last.group(3)) if last.group(3) else 0)

        if grid_spec is not None and obj.matrix_world is not None and obj.bound_box:
            mat = obj.matrix_world
            corners = [mat @ Vector(b) for b in obj.bound_box]
            n = float(len(corners))
            return grid_spec.get_cell_index(
                (
                    sum(c[0] for c in corners) / n,
                    sum(c[1] for c in corners) / n,
                    sum(c[2] for c in corners) / n,
                )
            )

        return (0, 0, 0)

    @classmethod
    def group_chunks_quadtree(
        cls,
        chunk_objs: list[bpy.types.Object],
        grid_spec: SpatialGridSpec | None = None,
        stride: int = 2,
    ) -> dict[tuple[int, int, int], list[bpy.types.Object]]:
        """Groups chunk meshes into parent clusters using stride downsampling."""
        st = max(1, int(stride))
        clusters: dict[tuple[int, int, int], list[bpy.types.Object]] = {}
        for obj in chunk_objs:
            if not obj or obj.type != "MESH":
                continue
            ix, iy, iz = cls.extract_cell_coordinates(obj, grid_spec)
            if grid_spec is not None:
                parent_coords = grid_spec.get_parent_cluster_index(ix, iy, iz, stride=st)
            else:
                parent_coords = (ix // st, iy // st, iz // st)
            clusters.setdefault(parent_coords, []).append(obj)

        return clusters

    @classmethod
    def _clone_single_chunk_for_hlod(
        cls,
        source_chunk: bpy.types.Object,
        hlod_name: str,
        target_collection: bpy.types.Collection | None,
        blend_data: BlendData,
    ) -> bpy.types.Object | None:
        """Creates a pass-through HLOD clone preserving vertex groups and collection membership."""
        bdata_objs = blend_data.objects
        bdata_meshes = blend_data.meshes
        bdata_scenes = blend_data.scenes
        if source_chunk.data is None or bdata_objs is None:
            return None
        hlod_mesh = source_chunk.data.copy()
        if hlod_mesh is None:
            return None
        hlod_mesh.name = f"{hlod_name}_Mesh"
        hlod_obj = bdata_objs.new(name=hlod_name, object_data=hlod_mesh)
        if hlod_obj is None:
            remove_datablock_safe(bdata_meshes, hlod_mesh, label="orphaned hlod mesh", only_if_unused=True)
            return None

        hlod_obj.matrix_world = source_chunk.matrix_world.copy()
        _copy_object_vertex_groups(source_chunk, hlod_obj)
        dest_coll = (
            target_collection
            if (target_collection is not None and target_collection.objects is not None)
            else (bdata_scenes[0].collection if bdata_scenes else None)
        )
        if dest_coll is not None and dest_coll.objects is not None:
            dest_coll.objects.link(hlod_obj)
        return hlod_obj

    @classmethod
    def _create_cluster_hlod_object(
        cls,
        cluster_members: list[bpy.types.Object],
        cluster_coords: tuple[int, int, int],
        hlod_name: str,
        target_collection: bpy.types.Collection | None,
        *,
        target_ratio: float,
        weld_dist: float,
        is_terminal_tier: bool,
        use_voxel_shell: bool,
        voxel_size: float,
        context: bpy.types.Context | None,
        blend_data: BlendData,
    ) -> bpy.types.Object | None:
        """Builds a single or merged cluster HLOD object and applies optional voxel shell + QEM."""
        if len(cluster_members) == 1:
            hlod_obj = cls._clone_single_chunk_for_hlod(cluster_members[0], hlod_name, target_collection, blend_data)
        else:
            hlod_obj = HLODClusterMerger.merge_chunks_for_hlod(
                chunk_objs=cluster_members,
                hlod_name=hlod_name,
                target_collection=target_collection,
                weld_dist=weld_dist,
                blend_data=blend_data,
            )
        if hlod_obj is None:
            return None

        hlod_obj["_chunk_ix"] = cluster_coords[0]
        hlod_obj["_chunk_iy"] = cluster_coords[1]
        hlod_obj["_chunk_iz"] = cluster_coords[2]

        if is_terminal_tier and use_voxel_shell:
            cls.apply_voxel_proxy_shell(hlod_obj, voxel_size_m=voxel_size, context=context, blend_data=blend_data)

        MeshDecimator.execute_decimate_qem(
            hlod_obj,
            target_ratio,
            use_curvature_weight=(not is_terminal_tier),
            group_name=SEAM_GROUP_NAME,
            vertex_group_factor=1.0,
            cleanup_group=is_terminal_tier,
            context=context,
        )
        return hlod_obj

    @classmethod
    def build_hierarchical_tier(
        cls,
        parent_clusters: dict[tuple[int, int, int], list[bpy.types.Object]],
        base_name: str,
        tier_index: int,
        target_collection: bpy.types.Collection | None,
        target_ratio: float = 0.15,
        weld_dist: float = 0.002,
        *,
        is_terminal_tier: bool = False,
        use_voxel_shell: bool = False,
        voxel_size: float = 0.5,
        context: bpy.types.Context | None = None,
        blend_data: BlendData,
    ) -> list[bpy.types.Object]:
        """Merges chunk clusters for a specific HLOD tier, recenters pivots, decimates, and seals terminal tiers."""
        if blend_data is None:
            raise DependencyInjectionError(
                "blend_data must be provided explicitly to RecursiveHLODManager.build_hierarchical_tier."
            )
        generated_hlod_objs: list[bpy.types.Object] = []
        for (cx, cy, cz), cluster_members in parent_clusters.items():
            if not cluster_members:
                continue
            cluster_suffix = f"X{cx}_Y{cy}_Z{cz}" if cz > 0 else f"X{cx}_Y{cy}"
            hlod_obj = cls._create_cluster_hlod_object(
                cluster_members,
                (cx, cy, cz),
                f"{base_name}_HLOD_LOD{tier_index}_{cluster_suffix}",
                target_collection,
                target_ratio=target_ratio,
                weld_dist=weld_dist,
                is_terminal_tier=is_terminal_tier,
                use_voxel_shell=use_voxel_shell,
                voxel_size=voxel_size,
                context=context,
                blend_data=blend_data,
            )
            if hlod_obj is not None:
                generated_hlod_objs.append(hlod_obj)
        return generated_hlod_objs

    @classmethod
    def apply_voxel_proxy_shell(
        cls,
        obj: bpy.types.Object | None,
        voxel_size_m: float = 0.5,
        context: bpy.types.Context | None = None,
        *,
        blend_data: BlendData,
    ) -> bool:
        """Evaluates a watertight voxel remesh modifier via depsgraph with OOM-safe clamped resolution."""
        if blend_data is None:
            raise DependencyInjectionError(
                "blend_data must be provided explicitly to RecursiveHLODManager.apply_voxel_proxy_shell."
            )
        if not bpy or not obj or obj.type != "MESH" or obj.data is None:
            return False

        mesh = cast("bpy.types.Mesh", obj.data)
        if not mesh.vertices or len(mesh.vertices) == 0:
            return False

        bdata_meshes = blend_data.meshes
        if bdata_meshes is None:
            return False

        scene = context.scene if context is not None else None
        clamped_voxel_size = _compute_clamped_voxel_size(mesh, obj, voxel_size_m, scene)
        mod = cast("bpy.types.RemeshModifier", obj.modifiers.new(name="OMNIMESH_HLOD_REMESH", type="REMESH"))
        mod.mode = "VOXEL"
        mod.voxel_size = clamped_voxel_size
        mod.adaptivity = 0.0

        try:
            if context is not None and context.view_layer is not None:
                context.view_layer.update()
            eval_depsgraph = context.evaluated_depsgraph_get() if context is not None else None
            if eval_depsgraph is None:
                return False

            eval_obj = obj.evaluated_get(eval_depsgraph)
            new_mesh = bdata_meshes.new_from_object(eval_obj, preserve_all_data_layers=True, depsgraph=eval_depsgraph)
            if new_mesh is None or len(new_mesh.vertices) == 0:
                remove_datablock_safe(bdata_meshes, new_mesh, label="empty voxel proxy mesh", only_if_unused=True)
                return False

            old_mesh = cast("bpy.types.Mesh", obj.data)
            obj.data = new_mesh
            remove_datablock_safe(bdata_meshes, old_mesh, label="old mesh", only_if_unused=True)
            return True
        except (RuntimeError, AttributeError, ValueError) as exc:
            raise TopologyError(
                f"Voxel proxy remesh evaluation failed on '{obj.name}': {exc}. "
                "Verify the mesh object is valid and has non-degenerate bounds."
            ) from exc
        finally:
            if mod.name in obj.modifiers:
                cleanup_warnings: list[str] = []
                run_cleanup_step(cleanup_warnings, "remove_voxel_mod", lambda: obj.modifiers.remove(mod))
                if cleanup_warnings:
                    logger.debug("Voxel modifier cleanup warnings: %s", "; ".join(cleanup_warnings))
