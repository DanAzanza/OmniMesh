"""
OmniMesh Spatial Chunking & Partitioning Engine.
Architected for Blender 5.0+ & Blender 5.2 LTS.
Features:
- SpatialGridSpec: 2.5D AABB bounding envelope computation and cell indexing.
- AdaptiveCellClusterer: Sparse cell quad grouping under polygon budgets.
- MeshChunkSlicer: In-place BMesh planar bisecting, 4-way intersection cleaning,
  vectorized face binning, seam pinning, and chunk extraction with stationary pivots.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import itertools
import logging
import math
from typing import TYPE_CHECKING, cast

from .compat import Vector, recenter_pivot_stationary, safe_free_bmesh
from .exceptions import DependencyInjectionError, TopologyError
from .modifiers import ModifierManager
from .normals import NormalManager
from .units import meters_to_bu

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import bmesh
    import bpy
    from bpy.types import BlendData
    from mathutils import Matrix
else:
    try:
        import bmesh
        import bpy
        from bpy.types import BlendData
    except ImportError:
        bpy = None
        bmesh = None
        BlendData = object

SEAM_GROUP_NAME = "OMNIMESH_SEAM_LOCKED"


def _validate_positive_finite(value: float, label: str) -> float:
    """Validates a strictly positive, finite numeric cell/scale parameter."""
    if isinstance(value, bool) or not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{label} must be a positive finite number, got {value!r}.")
    return float(value)


def _collect_world_bbox_corners(objs: Sequence[bpy.types.Object | None]) -> list[Sequence[float] | Vector]:
    """Collects world-space bounding box corners for all valid MESH objects."""
    all_corners: list[Sequence[float] | Vector] = []
    for obj in objs:
        if obj is None or obj.type != "MESH" or not obj.bound_box:
            continue
        mat = obj.matrix_world
        if mat is None:
            all_corners.extend(Vector(b) for b in obj.bound_box)
        else:
            all_corners.extend(mat @ Vector(b) for b in obj.bound_box)
    return all_corners


def _partition_axis(span: float, cell_size: float) -> tuple[int, float]:
    """Computes ceil grid subdivision count (resilient to float epsilon drift) and step width."""
    count = max(1, math.ceil((span / cell_size) - 1e-6))
    return count, span / count


def _axis_cell_index(coord: float, origin: float, step: float, cell_count: int) -> int:
    """Maps a world coordinate along one axis to a clamped discrete cell index."""
    if isinstance(coord, bool) or not math.isfinite(coord):
        raise ValueError(f"Coordinate must be finite, got {coord!r}.")
    raw_idx = math.floor((coord - origin) / step) if step > 1e-5 else 0
    return max(0, min(cell_count - 1, raw_idx))


def _format_chunk_suffix(prefix: str, coords_body: str, iz: int, *, split_z: bool) -> str:
    """Formats a uniform Chunk_ or grouped Cluster_ spatial suffix with optional Z index."""
    suffix = f"{prefix}_{coords_body}"
    return f"{suffix}_Z{iz}" if split_z else suffix


def _emit_quad_block(
    quad_cells: list[tuple[int, int, int]],
    buckets: dict[tuple[int, int, int], list[int]],
    clustered: dict[str, list[int]],
    visited: set[tuple[int, int, int]],
    grid_spec: SpatialGridSpec,
    target_polys_per_cluster: int,
    iz: int,
) -> None:
    """Clusters multiple occupied quad cells under polygon budget, or emits each cell individually."""
    nx, ny = grid_spec.num_cells_x, grid_spec.num_cells_y
    valid_quad = [c for c in quad_cells if c[0] < nx and c[1] < ny and c not in visited]
    if not valid_quad:
        return
    occupied = [c for c in valid_quad if buckets.get(c)]
    visited.update(valid_quad)
    if not occupied:
        return

    block_faces = [f_idx for c in occupied for f_idx in buckets[c]]
    if len(occupied) > 1 and len(block_faces) <= target_polys_per_cluster:
        min_x = min(c[0] for c in occupied)
        max_x = max(c[0] for c in occupied)
        min_y = min(c[1] for c in occupied)
        max_y = max(c[1] for c in occupied)
        name = _format_chunk_suffix("Cluster", f"X{min_x}-{max_x}_Y{min_y}-{max_y}", iz, split_z=grid_spec.split_z)
        clustered[name] = block_faces
        return

    for c in occupied:
        name = _format_chunk_suffix("Chunk", f"X{c[0]}_Y{c[1]}", c[2], split_z=grid_spec.split_z)
        clustered[name] = list(buckets[c])


def _invert_world_transform(source_obj: bpy.types.Object) -> tuple[Matrix, Matrix]:
    """Computes inverted world matrix and inverse-transpose 3x3 normal matrix for bisection."""
    mat_world = source_obj.matrix_world
    try:
        return mat_world.inverted(), mat_world.to_3x3().transposed()
    except (ValueError, TypeError, AttributeError) as exc:
        raise TopologyError(f"Singular world matrix on '{source_obj.name}' prevents spatial slicing: {exc}.") from exc


def _bisect_bmesh_by_grid(
    bm: bmesh.types.BMesh,
    grid_spec: SpatialGridSpec,
    mat_inv: Matrix,
    mat_world_trans_3x3: Matrix,
    weld_dist: float,
) -> None:
    """Executes sequential planar bisects across X/Y/Z grid planes and welds 4-way vertices."""
    if bmesh is None:
        return
    axis_planes: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = [
        *(((x_w, 0.0, 0.0), (1.0, 0.0, 0.0)) for x_w in grid_spec.x_cut_planes),
        *(((0.0, y_w, 0.0), (0.0, 1.0, 0.0)) for y_w in grid_spec.y_cut_planes),
    ]
    if grid_spec.split_z:
        axis_planes.extend(((0.0, 0.0, z_w), (0.0, 0.0, 1.0)) for z_w in grid_spec.z_cut_planes)

    try:
        for p_coords, n_coords in axis_planes:
            p_local = mat_inv @ Vector(p_coords)
            n_local_raw = mat_world_trans_3x3 @ Vector(n_coords)
            if n_local_raw.length < 1e-8:
                raise TopologyError("Singular object transform produced a zero-length bisect plane normal.")
            n_local = n_local_raw.normalized()
            geom = bm.faces[:] + bm.edges[:] + bm.verts[:]
            bmesh.ops.bisect_plane(
                bm,
                geom=geom,
                plane_co=(p_local.x, p_local.y, p_local.z),
                plane_no=(n_local.x, n_local.y, n_local.z),
                dist=1e-5,
                clear_inner=False,
                clear_outer=False,
            )

        bm.verts.ensure_lookup_table()
        bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=max(1e-6, weld_dist))
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        bm.faces.index_update()
    except TopologyError:
        raise
    except (RuntimeError, ValueError, TypeError, AttributeError) as exc:
        raise TopologyError(
            f"Spatial planar bisection failed: {exc}. Verify mesh transform is invertible and faces are valid."
        ) from exc


def _bin_faces_to_chunk_groups(
    bm: bmesh.types.BMesh,
    mat_world: Matrix,
    grid_spec: SpatialGridSpec,
    partitioning_mode: str,
    target_cluster_polys: int,
) -> tuple[dict[str, list[int]], dict[str, tuple[int, int, int]]]:
    """Bins BMesh faces by world centroid into uniform grid cells or adaptive clusters."""
    buckets: dict[tuple[int, int, int], list[int]] = {}
    for face in bm.faces:
        center_world = mat_world @ face.calc_center_median()
        cell_key = grid_spec.get_cell_index(center_world)
        buckets.setdefault(cell_key, []).append(face.index)

    if partitioning_mode == "ADAPTIVE_CLUSTERING":
        groups = AdaptiveCellClusterer.cluster_cells(
            buckets=buckets,
            grid_spec=grid_spec,
            target_polys_per_cluster=target_cluster_polys,
        )
        coord_map: dict[str, tuple[int, int, int]] = {}
        return groups, coord_map

    groups = {}
    coord_map = {}
    for (ix, iy, iz), face_indices in sorted(buckets.items()):
        if not face_indices:
            continue
        suffix = _format_chunk_suffix("Chunk", f"X{ix}_Y{iy}", iz, split_z=grid_spec.split_z)
        groups[suffix] = face_indices
        coord_map[suffix] = (ix, iy, iz)
    return groups, coord_map


def _copy_edge_flags(
    target_faces: list[bmesh.types.BMFace],
    chunk_bm: bmesh.types.BMesh,
    vert_map: dict[bmesh.types.BMVert, bmesh.types.BMVert],
) -> None:
    """Propagates smooth and UV seam edge flags from source faces onto isolated chunk edges."""
    chunk_edge_map: dict[frozenset[bmesh.types.BMVert], tuple[bool, bool]] = {}
    for f in target_faces:
        for e in f.edges:
            v0, v1 = vert_map[e.verts[0]], vert_map[e.verts[1]]
            chunk_edge_map[frozenset((v0, v1))] = (e.smooth, e.seam)
    chunk_bm.edges.ensure_lookup_table()
    for ce in chunk_bm.edges:
        flags = chunk_edge_map.get(frozenset((ce.verts[0], ce.verts[1])))
        if flags is not None:
            ce.smooth, ce.seam = flags


def _copy_face_uvs(
    src_face: bmesh.types.BMFace,
    dst_face: bmesh.types.BMFace,
    uv_pairs: list[tuple[bmesh.types.BMLayerItem[bmesh.types.BMLoopUV], bmesh.types.BMLayerItem[bmesh.types.BMLoopUV]]],
) -> None:
    """Copies loop UV coordinates across all UV layers from src_face to dst_face."""
    for src_uv, chunk_uv in uv_pairs:
        for lp, new_lp in zip(src_face.loops, dst_face.loops, strict=False):
            new_lp[chunk_uv].uv = lp[src_uv].uv


def _populate_chunk_faces(
    target_faces: list[bmesh.types.BMFace],
    src_uv_layers: list[bmesh.types.BMLayerItem[bmesh.types.BMLoopUV]],
    chunk_bm: bmesh.types.BMesh,
    vert_map: dict[bmesh.types.BMVert, bmesh.types.BMVert],
    chunk_name: str,
) -> None:
    """Copies faces, material slots, smooth flags, and UV coordinates into chunk_bm."""
    uv_pairs = [(su, chunk_bm.loops.layers.uv.new(su.name)) for su in src_uv_layers]
    skipped = 0
    for f in target_faces:
        try:
            new_f = chunk_bm.faces.new([vert_map[v] for v in f.verts])
        except (ValueError, IndexError):
            skipped += 1
            continue
        new_f.material_index = f.material_index
        new_f.smooth = f.smooth
        _copy_face_uvs(f, new_f, uv_pairs)

    if skipped > 0:
        logger.debug("Skipped %d duplicate/degenerate face(s) building chunk '%s'", skipped, chunk_name)


def _build_chunk_bmesh(
    bm_sliced: bmesh.types.BMesh,
    face_indices: list[int],
    chunk_name: str,
) -> bmesh.types.BMesh | None:
    """Constructs an isolated BMesh containing the specified faces, UVs, smoothing, and seam flags."""
    if bmesh is None:
        return None
    n_faces = len(bm_sliced.faces)
    target_faces = [bm_sliced.faces[idx] for idx in face_indices if 0 <= idx < n_faces]
    if not target_faces:
        return None

    chunk_bm = bmesh.new()
    succeeded = False
    try:
        unique_src_verts = dict.fromkeys(v for f in target_faces for v in f.verts)
        vert_map = {v: chunk_bm.verts.new(v.co) for v in unique_src_verts}
        chunk_bm.verts.ensure_lookup_table()
        src_uv_layers = (
            list(bm_sliced.loops.layers.uv.values())
            if bm_sliced.loops is not None
            and bm_sliced.loops.layers is not None
            and bm_sliced.loops.layers.uv is not None
            else []
        )
        _populate_chunk_faces(target_faces, src_uv_layers, chunk_bm, vert_map, chunk_name)
        chunk_bm.verts.ensure_lookup_table()
        chunk_bm.verts.index_update()
        _copy_edge_flags(target_faces, chunk_bm, vert_map)
        chunk_bm.edges.index_update()
        chunk_bm.faces.ensure_lookup_table()
        chunk_bm.faces.index_update()
        succeeded = True
        return chunk_bm
    finally:
        if not succeeded:
            safe_free_bmesh(chunk_bm)


def _collect_cut_seam_vert_indices(
    chunk_bm: bmesh.types.BMesh,
    source_obj: bpy.types.Object | None,
    grid_spec: SpatialGridSpec,
) -> set[int]:
    """Identifies boundary vertex indices lying on grid cut planes; empty when no cuts were applied."""
    has_cuts = bool(grid_spec.x_cut_planes or grid_spec.y_cut_planes or (grid_spec.split_z and grid_spec.z_cut_planes))
    if not has_cuts:
        return set()

    seam_vert_indices: set[int] = set()
    world_mat = source_obj.matrix_world if source_obj is not None else None
    cut_tol = 1e-3
    for edge in chunk_bm.edges:
        if not edge.is_boundary:
            continue
        for v in edge.verts:
            wco = world_mat @ v.co if world_mat is not None else v.co
            is_on_cut = (
                any(abs(wco.x - xp) < cut_tol for xp in grid_spec.x_cut_planes)
                or any(abs(wco.y - yp) < cut_tol for yp in grid_spec.y_cut_planes)
                or (grid_spec.split_z and any(abs(wco.z - zp) < cut_tol for zp in grid_spec.z_cut_planes))
            )
            if is_on_cut:
                seam_vert_indices.add(v.index)
    return seam_vert_indices


def _create_chunk_object(
    chunk_bm: bmesh.types.BMesh,
    source_obj: bpy.types.Object,
    chunk_name: str,
    target_collection: bpy.types.Collection | None,
    seam_vert_indices: set[int],
    cell_coords: tuple[int, int, int] | None,
    blend_data: BlendData,
) -> bpy.types.Object | None:
    """Materializes a chunk Mesh and Object into blend_data, stamps metadata, and reciente pivots."""
    bdata_meshes = blend_data.meshes
    bdata_objs = blend_data.objects
    bdata_scenes = blend_data.scenes
    if bdata_meshes is None or bdata_objs is None:
        return None

    chunk_mesh = bdata_meshes.new(name=f"{chunk_name}_Mesh")
    chunk_bm.to_mesh(chunk_mesh)
    chunk_mesh.update()

    chunk_obj = bdata_objs.new(name=chunk_name, object_data=chunk_mesh)
    if chunk_obj is None:
        return None
    chunk_obj.matrix_world = source_obj.matrix_world.copy()

    src_data = cast("bpy.types.Mesh | None", source_obj.data)
    for mat in src_data.materials if (src_data is not None and src_data.materials is not None) else ():
        chunk_mesh.materials.append(mat)

    dest_coll = (
        target_collection
        if (target_collection is not None and target_collection.objects is not None)
        else (bdata_scenes[0].collection if bdata_scenes else None)
    )
    if dest_coll is not None and dest_coll.objects is not None:
        dest_coll.objects.link(chunk_obj)

    if cell_coords is not None:
        chunk_obj["_chunk_ix"] = cell_coords[0]
        chunk_obj["_chunk_iy"] = cell_coords[1]
        chunk_obj["_chunk_iz"] = cell_coords[2]

    recenter_pivot_stationary(chunk_obj)
    mesh_data = cast("bpy.types.Mesh | None", chunk_obj.data)
    NormalManager.ensure_sharp_edge_attribute(mesh_data)
    if mesh_data is not None:
        mesh_data.update()

    if seam_vert_indices and chunk_obj.vertex_groups is not None:
        vg = chunk_obj.vertex_groups.new(name=SEAM_GROUP_NAME)
        vg.add(sorted(seam_vert_indices), 1.0, "REPLACE")

    return chunk_obj


@dataclass
class SpatialGridSpec:
    """Defines 2.5D AABB spatial partitioning bounds and slicing planes."""

    min_corner: tuple[float, float, float] = (0.0, 0.0, 0.0)
    max_corner: tuple[float, float, float] = (0.0, 0.0, 0.0)
    cell_size_x: float = 32.0
    cell_size_y: float = 32.0
    cell_size_z: float = 32.0
    split_z: bool = False
    num_cells_x: int = 1
    num_cells_y: int = 1
    num_cells_z: int = 1
    x_cut_planes: list[float] = field(default_factory=list)
    y_cut_planes: list[float] = field(default_factory=list)
    z_cut_planes: list[float] = field(default_factory=list)

    @classmethod
    def from_object(
        cls,
        obj: bpy.types.Object | None,
        cell_size_meters: float = 32.0,
        *,
        split_z: bool = False,
        z_cell_size: float = 32.0,
        unit_scale: float = 1.0,
    ) -> SpatialGridSpec:
        """Computes world-space AABB and cutting planes for a Blender mesh object."""
        if not obj or obj.type != "MESH" or not obj.bound_box:
            return cls()
        return cls.from_objects(
            [obj],
            cell_size_meters=cell_size_meters,
            split_z=split_z,
            z_cell_size=z_cell_size,
            unit_scale=unit_scale,
        )

    @classmethod
    def from_objects(
        cls,
        objs: Sequence[bpy.types.Object | None],
        cell_size_meters: float = 32.0,
        *,
        split_z: bool = False,
        z_cell_size: float = 32.0,
        unit_scale: float = 1.0,
    ) -> SpatialGridSpec:
        """Computes combined world-space AABB and cutting planes across multiple mesh objects."""
        valid_cell = _validate_positive_finite(cell_size_meters, "cell_size_meters")
        valid_scale = _validate_positive_finite(unit_scale, "unit_scale")
        valid_z = _validate_positive_finite(z_cell_size, "z_cell_size") if split_z else max(1e-3, float(z_cell_size))

        all_corners = _collect_world_bbox_corners(objs)
        if not all_corners:
            return cls()

        min_x = min(c[0] for c in all_corners)
        max_x = max(c[0] for c in all_corners)
        min_y = min(c[1] for c in all_corners)
        max_y = max(c[1] for c in all_corners)
        min_z = min(c[2] for c in all_corners)
        max_z = max(c[2] for c in all_corners)

        dx = max(1e-4, max_x - min_x)
        dy = max(1e-4, max_y - min_y)
        dz = max(1e-4, max_z - min_z)

        cs_xy = meters_to_bu(max(1e-3, valid_cell), valid_scale)
        cs_z = meters_to_bu(max(1e-3, valid_z), valid_scale)

        nx, step_x = _partition_axis(dx, cs_xy)
        ny, step_y = _partition_axis(dy, cs_xy)
        nz, step_z = _partition_axis(dz, cs_z) if split_z else (1, dz)

        return cls(
            min_corner=(min_x, min_y, min_z),
            max_corner=(max_x, max_y, max_z),
            cell_size_x=step_x,
            cell_size_y=step_y,
            cell_size_z=step_z,
            split_z=split_z,
            num_cells_x=nx,
            num_cells_y=ny,
            num_cells_z=nz,
            x_cut_planes=[min_x + k * step_x for k in range(1, nx)],
            y_cut_planes=[min_y + k * step_y for k in range(1, ny)],
            z_cut_planes=[min_z + k * step_z for k in range(1, nz)] if split_z else [],
        )

    def get_cell_index(self, world_co: Sequence[float] | Vector) -> tuple[int, int, int]:
        """Calculates discrete integer cell bucket coordinates (ix, iy, iz) for a world point."""
        min_x, min_y, min_z = self.min_corner
        ix = _axis_cell_index(float(world_co[0]), min_x, self.cell_size_x, self.num_cells_x)
        iy = _axis_cell_index(float(world_co[1]), min_y, self.cell_size_y, self.num_cells_y)
        _ = _axis_cell_index(float(world_co[2]), min_z, self.cell_size_z, self.num_cells_z)
        iz = _axis_cell_index(float(world_co[2]), min_z, self.cell_size_z, self.num_cells_z) if self.split_z else 0
        return ix, iy, iz

    def get_parent_cluster_index(self, ix: int, iy: int, iz: int = 0, stride: int = 2) -> tuple[int, int, int]:
        """Calculates downsampled parent cluster coordinates for quadtree/octree HLOD grouping."""
        st = max(1, int(stride))
        return (ix // st, iy // st, (iz // st) if self.split_z else 0)


class AdaptiveCellClusterer:
    """Hierarchically clusters adjacent sparse grid cells to balance polycounts with zero T-junctions."""

    @staticmethod
    def cluster_cells(
        buckets: dict[tuple[int, int, int], list[int]],
        grid_spec: SpatialGridSpec,
        target_polys_per_cluster: int = 50000,
    ) -> dict[str, list[int]]:
        """Groups adjacent occupied cell buckets under budget; returns suffix -> face indices."""
        if not buckets:
            return {}

        clustered: dict[str, list[int]] = {}
        visited: set[tuple[int, int, int]] = set()
        nx, ny = grid_spec.num_cells_x, grid_spec.num_cells_y
        nz = grid_spec.num_cells_z if grid_spec.split_z else 1

        for iz, ix, iy in itertools.product(range(nz), range(0, nx, 2), range(0, ny, 2)):
            quad_cells = [(ix, iy, iz), (ix + 1, iy, iz), (ix, iy + 1, iz), (ix + 1, iy + 1, iz)]
            _emit_quad_block(quad_cells, buckets, clustered, visited, grid_spec, target_polys_per_cluster, iz)

        for cell, faces in buckets.items():
            if cell not in visited and faces:
                name = _format_chunk_suffix("Chunk", f"X{cell[0]}_Y{cell[1]}", cell[2], split_z=grid_spec.split_z)
                clustered[name] = list(faces)
                visited.add(cell)

        return clustered


class MeshChunkSlicer:
    """Executes deterministic planar slicing and extracts isolated chunk objects."""

    @staticmethod
    def _build_chunks_from_groups(
        source_obj: bpy.types.Object,
        bm: bmesh.types.BMesh,
        chunk_groups: dict[str, list[int]],
        coord_map: dict[str, tuple[int, int, int]],
        base_name: str,
        target_collection: bpy.types.Collection | None,
        grid_spec: SpatialGridSpec,
        blend_data: BlendData,
    ) -> list[bpy.types.Object]:
        """Extracts individual chunk objects for each non-empty binned cell/cluster group."""
        created_chunk_objs: list[bpy.types.Object] = []
        for chunk_suffix, face_indices in sorted(chunk_groups.items()):
            if not face_indices:
                continue
            chunk_obj = MeshChunkSlicer._extract_single_chunk(
                source_obj=source_obj,
                bm_sliced=bm,
                face_indices=face_indices,
                chunk_name=f"{base_name}_{chunk_suffix}",
                target_collection=target_collection,
                grid_spec=grid_spec,
                cell_coords=coord_map.get(chunk_suffix),
                blend_data=blend_data,
            )
            if chunk_obj is not None:
                created_chunk_objs.append(chunk_obj)
        return created_chunk_objs

    @staticmethod
    def slice_and_partition(
        source_obj: bpy.types.Object | None,
        grid_spec: SpatialGridSpec,
        base_name: str,
        target_collection: bpy.types.Collection | None,
        weld_dist: float = 1e-5,
        partitioning_mode: str = "UNIFORM_GRID",
        target_cluster_polys: int = 50000,
        context: bpy.types.Context | None = None,
        *,
        blend_data: BlendData,
    ) -> list[bpy.types.Object]:
        """Slices source mesh along grid planes using BMesh and extracts non-empty cell chunks."""
        if blend_data is None:
            raise DependencyInjectionError(
                "blend_data must be provided explicitly to MeshChunkSlicer.slice_and_partition."
            )
        if partitioning_mode not in {"UNIFORM_GRID", "ADAPTIVE_CLUSTERING"}:
            raise ValueError(
                f"Unsupported partitioning_mode {partitioning_mode!r}. Use 'UNIFORM_GRID' or 'ADAPTIVE_CLUSTERING'."
            )

        bdata_meshes = blend_data.meshes
        bdata_objs = blend_data.objects
        if (
            not bpy
            or not bmesh
            or not source_obj
            or source_obj.type != "MESH"
            or bdata_meshes is None
            or bdata_objs is None
        ):
            return []

        bm: bmesh.types.BMesh | None = None
        eval_obj: bpy.types.Object | None = None
        try:
            eval_mesh, eval_obj = ModifierManager.get_evaluated_mesh(
                source_obj, preserve_armature=True, context=context
            )
            eval_mesh_data = cast("bpy.types.Mesh | None", eval_mesh)
            if eval_mesh_data is None or len(eval_mesh_data.polygons) == 0:
                return []

            mat_inv, mat_world_trans_3x3 = _invert_world_transform(source_obj)
            bm = bmesh.new()
            bm.from_mesh(eval_mesh_data)
            bm.verts.ensure_lookup_table()
            bm.edges.ensure_lookup_table()
            bm.faces.ensure_lookup_table()

            _bisect_bmesh_by_grid(bm, grid_spec, mat_inv, mat_world_trans_3x3, weld_dist)
            chunk_groups, coord_map = _bin_faces_to_chunk_groups(
                bm, source_obj.matrix_world, grid_spec, partitioning_mode, target_cluster_polys
            )
            return MeshChunkSlicer._build_chunks_from_groups(
                source_obj, bm, chunk_groups, coord_map, base_name, target_collection, grid_spec, blend_data
            )
        finally:
            safe_free_bmesh(bm)
            if eval_obj is not None:
                eval_obj.to_mesh_clear()

    @staticmethod
    def _extract_single_chunk(
        source_obj: bpy.types.Object,
        bm_sliced: bmesh.types.BMesh,
        face_indices: list[int],
        chunk_name: str,
        target_collection: bpy.types.Collection | None,
        grid_spec: SpatialGridSpec,
        cell_coords: tuple[int, int, int] | None = None,
        *,
        blend_data: BlendData,
    ) -> bpy.types.Object | None:
        """Extracts specified face indices from sliced BMesh into an independent mesh object."""
        if not bpy or not bmesh:
            return None
        chunk_bm = _build_chunk_bmesh(bm_sliced, face_indices, chunk_name)
        if chunk_bm is None:
            return None
        try:
            seam_verts = _collect_cut_seam_vert_indices(chunk_bm, source_obj, grid_spec)
            return _create_chunk_object(
                chunk_bm, source_obj, chunk_name, target_collection, seam_verts, cell_coords, blend_data
            )
        finally:
            safe_free_bmesh(chunk_bm)


__all__ = [
    "AdaptiveCellClusterer",
    "SpatialGridSpec",
    "MeshChunkSlicer",
    "SEAM_GROUP_NAME",
]
