"""
OmniMesh LOD Polygon & Metric Statistics.
Provides O(1) triangle counting and baseline LOD0 statistics.
"""

from __future__ import annotations

from collections.abc import Iterable, Sized
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    import bmesh
    import bpy
else:
    try:
        import bmesh
        import bpy
    except ImportError:
        bmesh = None
        bpy = None

from .compat import count_mesh_triangles
from .lod_protocols import LODSettingsProtocol, LODTierProtocol
from .modifiers import ModifierManager


@runtime_checkable
class _PolyWithVertices(Protocol):
    vertices: Sized


@runtime_checkable
class _FaceWithVerts(Protocol):
    verts: Sized


@runtime_checkable
class _MeshWithPolygons(Protocol):
    polygons: object


@runtime_checkable
class _MeshWithLoops(Protocol):
    loops: object


@runtime_checkable
class _BMeshWithFaces(Protocol):
    faces: object


def _count_mesh_like_triangles(mesh_data: _MeshWithPolygons) -> int:
    """Counts triangles from a structural mesh-like object using loop-poly math or polygons."""
    polys = mesh_data.polygons
    loops = mesh_data.loops if isinstance(mesh_data, _MeshWithLoops) else None
    if isinstance(loops, Sized) and isinstance(polys, Sized):
        n_polys = len(polys)
        if n_polys == 0:
            return 0
        n_loops = len(loops)
        if n_loops > 0:
            return max(0, n_loops - 2 * n_polys)
    if isinstance(polys, Iterable):
        return sum(max(0, len(p.vertices) - 2) for p in polys if isinstance(p, _PolyWithVertices))
    return 0


def _count_bmesh_like_triangles(mesh_data: _BMeshWithFaces) -> int:
    """Counts triangles from a structural BMesh-like object via its face vertices."""
    faces = mesh_data.faces
    if not isinstance(faces, Iterable):
        return 0
    return sum(max(0, len(f.verts) - 2) for f in faces if isinstance(f, _FaceWithVerts))


def _count_triangles(mesh_data: object) -> int:
    """Computes true triangle count in O(1) via loop-poly invariant with safe fallback."""
    if mesh_data is None:
        return 0
    if bpy is not None and isinstance(mesh_data, bpy.types.Mesh):
        return count_mesh_triangles(mesh_data)
    if bmesh is not None and isinstance(mesh_data, bmesh.types.BMesh):
        return sum(max(0, len(f.verts) - 2) for f in mesh_data.faces)
    if isinstance(mesh_data, _MeshWithPolygons):
        return _count_mesh_like_triangles(mesh_data)
    if isinstance(mesh_data, _BMeshWithFaces):
        return _count_bmesh_like_triangles(mesh_data)
    return 0


def _evaluate_object_triangles(
    obj: bpy.types.Object,
    depsgraph: bpy.types.Depsgraph | None,
    context: bpy.types.Context | None,
) -> int:
    """Counts triangles for a single object using precomputed depsgraph when modifiers exist."""
    if not ModifierManager.has_unapplied_modifiers(obj):
        return _count_triangles(obj.data)
    has_active_armature = any(m.type == "ARMATURE" and m.show_viewport for m in (obj.modifiers or ()))
    eff_depsgraph = None if has_active_armature else depsgraph
    eval_obj: bpy.types.Object | None = None
    try:
        eval_mesh, eval_obj = ModifierManager.get_evaluated_mesh(
            obj, depsgraph=eff_depsgraph, preserve_armature=True, context=context
        )
        return _count_triangles(eval_mesh if eval_mesh is not None else obj.data)
    finally:
        if eval_obj is not None:
            eval_obj.to_mesh_clear()


def _compute_lod0_tris_per_object(
    mesh_objs: list[bpy.types.Object],
    context: bpy.types.Context | None = None,
) -> list[int]:
    """Returns evaluated triangle counts per LOD0 mesh object, sharing one depsgraph lookup."""
    depsgraph = None
    if context is not None and any(ModifierManager.has_unapplied_modifiers(obj) for obj in mesh_objs):
        if context.view_layer is not None:
            context.view_layer.update()
        depsgraph = context.evaluated_depsgraph_get()
    return [_evaluate_object_triangles(obj, depsgraph, context) for obj in mesh_objs]


@dataclass(frozen=True, slots=True)
class _TierTriangleBudget:
    """Resolved per-object triangle budget and reduction mode for a tier pass."""

    use_absolute: bool
    target_tris: int
    desired_ratio: float


def _compute_tier_target_tris(
    props: LODSettingsProtocol,
    tier: LODTierProtocol,
    lod0_source_tris: int,
    total_lod0_tris: int,
    desired_lod0_ratio: float,
) -> _TierTriangleBudget:
    """Computes tier triangle budget while preventing tiny sub-meshes from collapsing below 4 tris."""
    min_obj_tris = min(4, lod0_source_tris) if lod0_source_tris > 0 else 0
    use_absolute = str(props.lod_preset_budget_mode) == "ABSOLUTE" and int(tier.target_tris) > 0
    if lod0_source_tris <= 0:
        return _TierTriangleBudget(use_absolute=use_absolute, target_tris=0, desired_ratio=desired_lod0_ratio)
    if use_absolute:
        abs_budget = int(tier.target_tris)
        share = (lod0_source_tris / float(total_lod0_tris)) if total_lod0_tris > 0 else 1.0
        floor_tris = min(min_obj_tris, abs_budget) if min_obj_tris > 0 else 1
        return _TierTriangleBudget(
            use_absolute=True,
            target_tris=max(floor_tris, int(round(abs_budget * share))),
            desired_ratio=desired_lod0_ratio,
        )
    return _TierTriangleBudget(
        use_absolute=False,
        target_tris=max(min_obj_tris, int(round(lod0_source_tris * desired_lod0_ratio))),
        desired_ratio=desired_lod0_ratio,
    )


def _will_run_qem(
    current_tris: int,
    target_tris: int,
    desired_lod0_ratio: float,
    *,
    use_absolute: bool,
) -> bool:
    """Returns True iff execute_decimate_qem will invoke COLLAPSE/triangulate (effective ratio < 0.999)."""
    if not (use_absolute or desired_lod0_ratio < 0.999):
        return False
    if target_tris > 0:
        if current_tris <= target_tris:
            return False
        return (target_tris / float(current_tris)) < 0.999
    return current_tris > 0 and desired_lod0_ratio < 0.999


__all__ = [
    "_TierTriangleBudget",
    "_compute_lod0_tris_per_object",
    "_compute_tier_target_tris",
    "_count_triangles",
    "_will_run_qem",
]
