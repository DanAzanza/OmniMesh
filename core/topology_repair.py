"""
OmniMesh Advanced Topological Mesh Repair Engine.
Handles non-manifold bowtie vertex splitting, non-manifold edge splitting,
boundary hole sealing with beauty triangulation, and subpixel island culling.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
import logging
import math
from typing import TYPE_CHECKING

from .exceptions import TopologyError

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import bmesh
    from mathutils import Matrix
else:
    try:
        import bmesh
    except ImportError:
        bmesh = None
    Matrix = None

BMESH_INSPECTION_ERRORS = (AttributeError, KeyError, IndexError, ValueError, TypeError, ReferenceError)
BMESH_OP_ERRORS = (RuntimeError, ValueError, IndexError, ReferenceError)


@dataclass(slots=True)
class TopologyRepairOptions:
    """Configuration options for Tier 1 topological mesh repair."""

    enable_weld: bool = False
    weld_dist: float = 0.0005
    enable_split_non_manifold: bool = True
    enable_fill_holes: bool = False
    hole_max_edges: int = 4
    enable_triangulate_ngons: bool = False
    enable_cull_micro_islands: bool = False
    island_size_threshold: float = 0.005
    world_matrix: Matrix | None = None


def _refresh_bmesh_tables(bm: bmesh.types.BMesh, op_label: str) -> None:
    """Refreshes BMesh lookup tables and element index tables after topology mutation."""
    try:
        if bm.verts is not None:
            bm.verts.ensure_lookup_table()
            bm.verts.index_update()
        if bm.edges is not None:
            bm.edges.ensure_lookup_table()
            bm.edges.index_update()
        if bm.faces is not None:
            bm.faces.ensure_lookup_table()
            bm.faces.index_update()
    except BMESH_OP_ERRORS as exc:
        raise TopologyError(
            f"Failed refreshing BMesh lookup/index tables after {op_label}: {exc}. "
            "Verify mesh datablock integrity before continuing."
        ) from exc


def _get_bmesh_layers(
    bm: bmesh.types.BMesh,
) -> tuple[bmesh.types.BMLayerItem | None, list[bmesh.types.BMLayerItem]]:
    """Returns the active deform vertex layer and all loop UV layers on a BMesh."""
    try:
        dvert_lay = bm.verts.layers.deform.active
    except (AttributeError, ReferenceError):
        dvert_lay = None
    loops = bm.loops
    if loops is None or loops.layers is None or loops.layers.uv is None:
        return dvert_lay, []
    return dvert_lay, list(loops.layers.uv.values())


def _read_deform_weights(
    vert: bmesh.types.BMVert,
    dvert_lay: bmesh.types.BMLayerItem | None,
    op_label: str,
) -> dict[int, float]:
    """Reads deform weights from ``vert`` into a plain dict, failing fast on corruption."""
    if dvert_lay is None:
        return {}
    try:
        raw_dvert = vert[dvert_lay]
        return dict(raw_dvert) if raw_dvert else {}
    except BMESH_INSPECTION_ERRORS as exc:
        raise TopologyError(
            f"Failed reading deform weights in {op_label}: {exc}. Verify vertex group layer integrity."
        ) from exc


def _write_deform_weights(
    dst_vert: bmesh.types.BMVert,
    dvert_lay: bmesh.types.BMLayerItem | None,
    weights: dict[int, float],
    op_label: str,
) -> None:
    """Assigns copied deform weights onto ``dst_vert``, failing fast on corruption."""
    if dvert_lay is None or not weights:
        return
    try:
        dvert = dst_vert[dvert_lay]
        for g_idx, w in weights.items():
            dvert[g_idx] = w
    except BMESH_INSPECTION_ERRORS as exc:
        raise TopologyError(
            f"Failed assigning deform weights in {op_label}: {exc}. Verify vertex group layer integrity."
        ) from exc


def _enqueue_island_neighbors(
    face: bmesh.types.BMFace,
    visited: set[bmesh.types.BMFace],
    island: list[bmesh.types.BMFace],
    queue: deque[bmesh.types.BMFace],
) -> None:
    """Pushes unvisited valid edge-adjacent faces of ``face`` onto the BFS queue."""
    for edge in face.edges:
        for nbr in edge.link_faces:
            if nbr.is_valid and nbr not in visited:
                visited.add(nbr)
                island.append(nbr)
                queue.append(nbr)


def _collect_face_island(
    start_face: bmesh.types.BMFace,
    visited: set[bmesh.types.BMFace],
) -> list[bmesh.types.BMFace]:
    """Collects a single edge-connected face island starting at ``start_face``."""
    visited.add(start_face)
    island = [start_face]
    queue = deque([start_face])
    while queue:
        curr = queue.popleft()
        _enqueue_island_neighbors(curr, visited, island, queue)
    return island


def find_connected_face_islands(bm: bmesh.types.BMesh | None) -> list[list[bmesh.types.BMFace]]:
    """Partitions valid faces of a BMesh into edge-connected topological islands."""
    if bm is None or bm.faces is None:
        return []
    visited: set[bmesh.types.BMFace] = set()
    islands: list[list[bmesh.types.BMFace]] = []
    for face in bm.faces:
        if not face.is_valid or face in visited:
            continue
        islands.append(_collect_face_island(face, visited))
    return islands


def merge_doubles_bmesh(
    bm: bmesh.types.BMesh | None,
    dist: float = 1e-5,
    *,
    ops_remove_doubles: Callable[..., object] | None = None,
) -> int:
    """Merges coincident vertices within finite weld distance >= 1e-8 and returns merged count."""
    remove_doubles = (
        ops_remove_doubles if ops_remove_doubles is not None else (bmesh.ops.remove_doubles if bmesh else None)
    )
    if remove_doubles is None or bm is None or bm.verts is None or not math.isfinite(dist) or dist < 1e-8:
        return 0
    try:
        bm.verts.ensure_lookup_table()
        initial_verts = len(bm.verts)
        if initial_verts <= 1:
            return 0
        remove_doubles(bm, verts=bm.verts[:], dist=dist)
        _refresh_bmesh_tables(bm, "merge_doubles_bmesh")
        return max(0, initial_verts - len(bm.verts))
    except BMESH_OP_ERRORS as exc:
        raise TopologyError(
            f"Merge doubles failed (dist={dist}): {exc}. Verify mesh topology and weld distance."
        ) from exc


def _enqueue_fan_neighbors(
    vert: bmesh.types.BMVert,
    face: bmesh.types.BMFace,
    valid_set: set[bmesh.types.BMFace],
    visited: set[bmesh.types.BMFace],
    fan: list[bmesh.types.BMFace],
    queue: deque[bmesh.types.BMFace],
) -> None:
    """Enqueues adjacent faces sharing an edge incident to ``vert``."""
    for edge in face.edges:
        if vert not in edge.verts:
            continue
        for nbr_face in edge.link_faces:
            if nbr_face in valid_set and nbr_face not in visited:
                visited.add(nbr_face)
                fan.append(nbr_face)
                queue.append(nbr_face)


def _expand_face_fan(
    vert: bmesh.types.BMVert,
    start_face: bmesh.types.BMFace,
    valid_set: set[bmesh.types.BMFace],
    visited: set[bmesh.types.BMFace],
) -> list[bmesh.types.BMFace]:
    """Expands a connected manifold face fan around ``vert`` starting at ``start_face``."""
    visited.add(start_face)
    fan = [start_face]
    queue = deque([start_face])
    while queue:
        curr_face = queue.popleft()
        _enqueue_fan_neighbors(vert, curr_face, valid_set, visited, fan, queue)
    return fan


def _find_connected_face_fans(vert: bmesh.types.BMVert) -> list[list[bmesh.types.BMFace]]:
    """Deterministically partitions valid link_faces of a vertex into connected manifold face fans."""
    valid_faces = [f for f in vert.link_faces if f.is_valid]
    if not valid_faces:
        return []
    valid_set = set(valid_faces)
    visited: set[bmesh.types.BMFace] = set()
    fans: list[list[bmesh.types.BMFace]] = []
    for start_face in valid_faces:
        if start_face in visited:
            continue
        fans.append(_expand_face_fan(vert, start_face, valid_set, visited))
    return fans


def _capture_face_uvs(
    face: bmesh.types.BMFace,
    uv_layers: list[bmesh.types.BMLayerItem],
    op_label: str,
) -> dict[tuple[bmesh.types.BMLayerItem, int], object]:
    """Captures per-loop UV coordinates from ``face`` across all UV layers."""
    saved_uvs: dict[tuple[bmesh.types.BMLayerItem, int], object] = {}
    if not uv_layers:
        return saved_uvs
    for lp_i, lp in enumerate(face.loops):
        for uv_lay in uv_layers:
            try:
                saved_uvs[(uv_lay, lp_i)] = lp[uv_lay].uv.copy()
            except BMESH_INSPECTION_ERRORS as exc:
                raise TopologyError(
                    f"Loop UV copy failed in {op_label}: {exc}. Verify mesh UV layers are valid."
                ) from exc
    return saved_uvs


def _restore_face_uvs(
    face: bmesh.types.BMFace,
    saved_uvs: dict[tuple[bmesh.types.BMLayerItem, int], object],
    op_label: str,
) -> None:
    """Restores captured per-loop UV coordinates onto ``face``."""
    if not saved_uvs:
        return
    loops = list(face.loops)
    for (uv_lay, lp_i), uv_val in saved_uvs.items():
        if lp_i >= len(loops):
            continue
        try:
            loops[lp_i][uv_lay].uv = uv_val
        except BMESH_INSPECTION_ERRORS as exc:
            raise TopologyError(
                f"Failed restoring loop UV in {op_label}: {exc}. Verify mesh UV layers are valid."
            ) from exc


def _remove_orphan_verts(
    bm: bmesh.types.BMesh,
    orphan_verts: tuple[bmesh.types.BMVert, ...],
    op_label: str,
) -> None:
    """Removes newly allocated vertices left with zero linked faces after rollback/remapping."""
    for ov in orphan_verts:
        if not ov.is_valid or len(ov.link_faces) > 0:
            continue
        try:
            bm.verts.remove(ov)
        except BMESH_OP_ERRORS as rm_exc:
            raise TopologyError(
                f"Failed removing orphan vertex during {op_label}: {rm_exc}. Verify BMesh vertex tables."
            ) from rm_exc


def _replace_face_preserving_uvs(
    bm: bmesh.types.BMesh,
    face: bmesh.types.BMFace,
    face_verts: list[bmesh.types.BMVert],
    uv_layers: list[bmesh.types.BMLayerItem],
    orphan_verts: tuple[bmesh.types.BMVert, ...],
    op_label: str,
) -> bool:
    """Rebuilds ``face`` using ``face_verts``, preserving UVs/materials with full UV rollback."""
    mat_idx = face.material_index
    smooth = face.smooth
    saved_uvs = _capture_face_uvs(face, uv_layers, op_label)
    orig_face_verts = list(face.verts)

    bm.faces.remove(face)
    try:
        new_face = bm.faces.new(face_verts)
        new_face.material_index = mat_idx
        new_face.smooth = smooth
        _restore_face_uvs(new_face, saved_uvs, op_label)
        return True
    except (ValueError, RuntimeError) as exc:
        logger.warning("%s face creation failed (%s), attempting rollback", op_label, exc)
        try:
            restored_f = bm.faces.new(orig_face_verts)
            restored_f.material_index = mat_idx
            restored_f.smooth = smooth
            _restore_face_uvs(restored_f, saved_uvs, op_label)
        except (ValueError, RuntimeError, TopologyError) as rb_exc:
            raise TopologyError(
                f"Catastrophic topology corruption in {bm}: face deletion occurred during {op_label}, "
                f"and rollback restoration of original face failed: {rb_exc}. Undo or re-import source mesh."
            ) from rb_exc
        _remove_orphan_verts(bm, orphan_verts, op_label)
        return False


def _remap_fan_to_new_vertex(
    bm: bmesh.types.BMesh,
    fan: list[bmesh.types.BMFace],
    vert: bmesh.types.BMVert,
    new_vert: bmesh.types.BMVert,
    uv_layers: list[bmesh.types.BMLayerItem],
) -> int:
    """Remaps a single face fan from ``vert`` to ``new_vert``, preserving UVs and materials."""
    split_count = 0
    for face in fan:
        if not face.is_valid:
            continue
        face_verts = list(face.verts)
        if vert not in face_verts:
            continue
        idx = face_verts.index(vert)
        face_verts[idx] = new_vert
        # Defer orphan vertex removal until all faces in the fan have been attempted
        if _replace_face_preserving_uvs(bm, face, face_verts, uv_layers, (), "fan remapping"):
            split_count += 1
    _remove_orphan_verts(bm, (new_vert,), "fan remapping")
    return split_count


def _split_excess_edge_face(
    bm: bmesh.types.BMesh,
    edge: bmesh.types.BMEdge,
    face: bmesh.types.BMFace,
    dvert_lay: bmesh.types.BMLayerItem | None,
    uv_layers: list[bmesh.types.BMLayerItem],
) -> bool:
    """Detaches one excess face from a non-manifold edge by duplicating its shared edge endpoints."""
    if not edge.is_valid or not face.is_valid:
        return False
    v1, v2 = edge.verts
    nv1 = bm.verts.new(v1.co)
    nv2 = bm.verts.new(v2.co)
    _write_deform_weights(
        nv1, dvert_lay, _read_deform_weights(v1, dvert_lay, "split_non_manifold_edges"), "split_non_manifold_edges"
    )
    _write_deform_weights(
        nv2, dvert_lay, _read_deform_weights(v2, dvert_lay, "split_non_manifold_edges"), "split_non_manifold_edges"
    )

    face_verts = [nv1 if v == v1 else (nv2 if v == v2 else v) for v in face.verts]
    return _replace_face_preserving_uvs(bm, face, face_verts, uv_layers, (nv1, nv2), "split_non_manifold_edges")


def _compute_island_diagonal(
    island: list[bmesh.types.BMFace],
    world_matrix: Matrix | None,
) -> float:
    """Computes the world-space axis-aligned bounding diagonal of a BMesh face island."""
    unique_verts = {v for f in island if f.is_valid for v in f.verts if v.is_valid}
    if not unique_verts:
        return 0.0
    try:
        coords = (
            [world_matrix @ v.co for v in unique_verts] if world_matrix is not None else [v.co for v in unique_verts]
        )
        min_x = min(float(c[0]) for c in coords)
        min_y = min(float(c[1]) for c in coords)
        min_z = min(float(c[2]) for c in coords)
        max_x = max(float(c[0]) for c in coords)
        max_y = max(float(c[1]) for c in coords)
        max_z = max(float(c[2]) for c in coords)
        return math.sqrt((max_x - min_x) ** 2 + (max_y - min_y) ** 2 + (max_z - min_z) ** 2)
    except BMESH_INSPECTION_ERRORS as exc:
        raise TopologyError(
            f"Island bounding box calculation failed: {exc}. Verify mesh vertex coordinates and world matrix."
        ) from exc


class TopologyRepairEngine:
    """Advanced topological manifold repair, bowtie splitting, and hole sealing."""

    @staticmethod
    def split_bowtie_vertices(bm: bmesh.types.BMesh | None) -> int:
        """
        Splits non-manifold bowtie vertices (pinch points sharing multiple disconnected face fans)
        into independent vertices, preserving UV layers, deform weights (vertex groups),
        face attributes, and smoothing.
        """
        if not bm or bm.verts is None:
            return 0
        try:
            bm.verts.ensure_lookup_table()
        except BMESH_OP_ERRORS as exc:
            raise TopologyError(
                f"Failed initializing vertex lookup table in split_bowtie_vertices: {exc}. Verify BMesh integrity."
            ) from exc

        split_count = 0
        dvert_lay, uv_layers = _get_bmesh_layers(bm)

        for vert in list(bm.verts):
            if not vert.is_valid or len(vert.link_faces) <= 1:
                continue
            fans = _find_connected_face_fans(vert)
            if len(fans) <= 1:
                continue

            orig_weights = _read_deform_weights(vert, dvert_lay, "split_bowtie_vertices")
            for extra_fan in fans[1:]:
                new_vert = bm.verts.new((float(vert.co[0]), float(vert.co[1]), float(vert.co[2])))
                _write_deform_weights(new_vert, dvert_lay, orig_weights, "split_bowtie_vertices")
                split_count += _remap_fan_to_new_vertex(bm, extra_fan, vert, new_vert, uv_layers)

        if split_count > 0:
            _refresh_bmesh_tables(bm, "split_bowtie_vertices")
        return split_count

    @staticmethod
    def split_non_manifold_edges(bm: bmesh.types.BMesh | None) -> int:
        """
        Detects and splits non-manifold edges connected to > 2 faces into separate manifold edges,
        preserving UV layers, deform weights (vertex groups), face attributes, and smoothing.
        """
        if not bm or bm.edges is None:
            return 0
        try:
            bm.edges.ensure_lookup_table()
        except BMESH_OP_ERRORS as exc:
            raise TopologyError(
                f"Failed initializing edge lookup table in split_non_manifold_edges: {exc}. Verify BMesh integrity."
            ) from exc

        non_manifold_edges = [e for e in bm.edges if e.is_valid and len(e.link_faces) > 2]
        if not non_manifold_edges:
            return 0

        split_count = 0
        dvert_lay, uv_layers = _get_bmesh_layers(bm)

        for edge in non_manifold_edges:
            if not edge.is_valid or len(edge.link_faces) <= 2:
                continue
            for face in list(edge.link_faces)[2:]:
                if _split_excess_edge_face(bm, edge, face, dvert_lay, uv_layers):
                    split_count += 1

        if split_count > 0:
            _refresh_bmesh_tables(bm, "split_non_manifold_edges")
        return split_count

    @classmethod
    def fill_small_boundary_holes(cls, bm: bmesh.types.BMesh | None, max_edges: int = 4) -> int:
        """
        Detects open boundary loops with <= max_edges, seals them, and executes
        immediate local beauty triangulation to prevent non-planar N-gons.
        """
        if not bmesh or not bm or bm.edges is None or max_edges < 3:
            return 0
        try:
            bm.edges.ensure_lookup_table()
        except BMESH_OP_ERRORS as exc:
            raise TopologyError(
                f"Failed initializing edge lookup table in fill_small_boundary_holes: {exc}. Verify BMesh integrity."
            ) from exc

        boundary_edges = [e for e in bm.edges if e.is_valid and e.is_boundary]
        if not boundary_edges:
            return 0

        try:
            res = bmesh.ops.holes_fill(bm, edges=boundary_edges, sides=max_edges)
            new_faces = [f for f in res.get("faces", []) if f.is_valid]
            if not new_faces:
                return 0
            bmesh.ops.triangulate(bm, faces=new_faces, quad_method="BEAUTY", ngon_method="BEAUTY")
            _refresh_bmesh_tables(bm, "fill_small_boundary_holes")
            return len(new_faces)
        except BMESH_OP_ERRORS as exc:
            raise TopologyError(
                f"Failed filling small boundary holes (max_edges={max_edges}): {exc}. Verify boundary loops are clean."
            ) from exc

    @classmethod
    def cull_subpixel_islands(
        cls, bm: bmesh.types.BMesh | None, w_crit: float, world_matrix: Matrix | None = None
    ) -> int:
        """
        Removes disconnected mesh islands whose bounding diagonal in world space is < w_crit.
        Protects against deleting the entire mesh if all components are smaller than w_crit.
        """
        if not bmesh or not bm or bm.faces is None or not math.isfinite(w_crit) or w_crit <= 1e-6:
            return 0
        try:
            bm.faces.ensure_lookup_table()
        except BMESH_OP_ERRORS as exc:
            raise TopologyError(
                f"Failed initializing face lookup table in cull_subpixel_islands: {exc}. Verify BMesh integrity."
            ) from exc

        islands = find_connected_face_islands(bm)
        if not islands:
            return 0

        culled_faces: list[bmesh.types.BMVert | bmesh.types.BMEdge | bmesh.types.BMFace] = []
        total_valid_faces = 0
        for island in islands:
            total_valid_faces += len(island)
            diag = _compute_island_diagonal(island, world_matrix)
            if diag < w_crit:
                culled_faces.extend(island)

        if not culled_faces or len(culled_faces) >= total_valid_faces:
            return 0

        culled_count = len(culled_faces)
        try:
            bmesh.ops.delete(bm, geom=culled_faces, context="FACES")
            _refresh_bmesh_tables(bm, "cull_subpixel_islands")
            return culled_count
        except BMESH_OP_ERRORS as exc:
            raise TopologyError(
                f"Failed deleting culled island faces: {exc}. Verify mesh face geometry is valid."
            ) from exc

    @classmethod
    def triangulate_ngons(cls, bm: bmesh.types.BMesh | None) -> int:
        """Triangulates all valid faces with > 4 vertices using beauty triangulation."""
        if not bmesh or not bm or bm.faces is None:
            return 0
        try:
            bm.faces.ensure_lookup_table()
            ngons = [f for f in bm.faces if f.is_valid and len(f.verts) > 4]
            if not ngons:
                return 0
            bmesh.ops.triangulate(bm, faces=ngons, quad_method="BEAUTY", ngon_method="BEAUTY")
            _refresh_bmesh_tables(bm, "triangulate_ngons")
            return len(ngons)
        except BMESH_OP_ERRORS as exc:
            raise TopologyError(f"Failed triangulating N-gons: {exc}. Verify face loop topology is valid.") from exc

    @classmethod
    def execute_tier1_topological_repair(
        cls,
        bm: bmesh.types.BMesh | None,
        options: TopologyRepairOptions | None = None,
    ) -> dict[str, int]:
        """
        Tier 1: Topological Repair (Opt-in with explicit user toggles).
        Ordering: Weld -> Split Bowties & Non-Manifold -> Fill Holes (+Triangulate) -> N-Gon Triangulate -> Cull Islands.
        """
        empty_stats = {
            "welded_verts": 0,
            "split_bowties": 0,
            "split_non_manifold_edges": 0,
            "filled_holes": 0,
            "triangulated_ngons": 0,
            "culled_islands": 0,
        }
        if not bmesh or not bm:
            return empty_stats

        opts = options or TopologyRepairOptions()
        stats = dict(empty_stats)

        if opts.enable_weld and math.isfinite(opts.weld_dist) and opts.weld_dist > 1e-6:
            stats["welded_verts"] = merge_doubles_bmesh(bm, dist=opts.weld_dist)

        if opts.enable_split_non_manifold:
            stats["split_bowties"] = cls.split_bowtie_vertices(bm)
            stats["split_non_manifold_edges"] = cls.split_non_manifold_edges(bm)

        if opts.enable_fill_holes:
            stats["filled_holes"] = cls.fill_small_boundary_holes(bm, max_edges=opts.hole_max_edges)

        if opts.enable_triangulate_ngons:
            stats["triangulated_ngons"] = cls.triangulate_ngons(bm)

        if (
            opts.enable_cull_micro_islands
            and math.isfinite(opts.island_size_threshold)
            and opts.island_size_threshold > 1e-6
        ):
            stats["culled_islands"] = cls.cull_subpixel_islands(
                bm, w_crit=opts.island_size_threshold, world_matrix=opts.world_matrix
            )

        return stats
