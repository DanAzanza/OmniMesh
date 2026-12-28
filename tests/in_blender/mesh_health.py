"""Shared native Blender mesh-health and LOD0 immutability checks for QA and tests."""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    import unittest

    import bpy
else:
    try:
        import bpy
    except ImportError:
        bpy = None

_LEFTOVER_MODIFIER_TYPES: frozenset[str] = frozenset({"DECIMATE", "DATA_TRANSFER", "REMESH"})
_MIN_TOTAL_AREA = 1e-8
_DERIVATIVE_LOD_RE = re.compile(r"_LOD[1-9]\d*$", re.IGNORECASE)


def iter_collection_meshes(coll: bpy.types.Collection) -> list[bpy.types.Object]:
    """Return sorted, unique MESH objects under coll, skipping descendant *_LOD1+ collections."""
    by_name: dict[str, bpy.types.Object] = {}
    visited_colls: set[str] = set()
    stack: list[bpy.types.Collection] = [coll]
    while stack:
        curr = stack.pop()
        if curr.name in visited_colls:
            continue
        visited_colls.add(curr.name)
        for obj in curr.objects:
            if obj.type == "MESH":
                by_name.setdefault(obj.name, obj)
        for child in curr.children:
            if not _DERIVATIVE_LOD_RE.search(child.name):
                stack.append(child)
    return [by_name[name] for name in sorted(by_name)]


def snapshot_lod0_state(
    coll: bpy.types.Collection,
) -> dict[str, tuple[int, int, int, tuple[float, ...]]]:
    """Record per-mesh counts and world transform so LOD0 immutability can be asserted."""
    if bpy is None:
        raise RuntimeError("snapshot_lod0_state requires Blender runtime (bpy).")
    snapshot: dict[str, tuple[int, int, int, tuple[float, ...]]] = {}
    for obj in iter_collection_meshes(coll):
        mesh_data = obj.data
        if not isinstance(mesh_data, bpy.types.Mesh):
            continue
        flat_matrix = tuple(float(val) for row in obj.matrix_world for val in row)
        snapshot[obj.name] = (
            len(mesh_data.vertices),
            len(mesh_data.polygons),
            len(obj.material_slots),
            flat_matrix,
        )
    return snapshot


def _check_mesh_validate(obj_name: str, mesh: bpy.types.Mesh) -> str | None:
    """Run non-mutating mesh.validate() on a temporary copy and always remove the copy."""
    if bpy is None:
        return None
    temp_mesh = mesh.copy()
    if temp_mesh is None:
        return f"{obj_name}: failed to copy mesh for validation"
    try:
        has_corruption = bool(temp_mesh.validate(verbose=False))
    finally:
        bpy.data.meshes.remove(temp_mesh, do_unlink=True)
    if has_corruption:
        return f"{obj_name}: mesh.validate() reported invalid geometry"
    return None


def _all_coords_finite(coords: Any) -> bool:
    return all(math.isfinite(float(c)) for c in coords)


def _check_finite_geometry(obj_name: str, mesh: bpy.types.Mesh) -> list[str]:
    """Verify finite vertex positions/normals and non-degenerate total polygon area."""
    issues: list[str] = []
    for vert in mesh.vertices:
        if not _all_coords_finite(vert.co):
            issues.append(f"{obj_name}: non-finite vertex coordinate at index {vert.index}")
            break
    for vert in mesh.vertices:
        if not _all_coords_finite(vert.normal):
            issues.append(f"{obj_name}: non-finite vertex normal at index {vert.index}")
            break
    poly_count = len(mesh.polygons)
    if poly_count > 0:
        total_area = sum(float(poly.area) for poly in mesh.polygons)
        if not math.isfinite(total_area) or total_area <= _MIN_TOTAL_AREA:
            issues.append(f"{obj_name}: degenerate total polygon area ({total_area!r})")
    return issues


def _has_non_finite_uv(uv_layer: bpy.types.MeshUVLoopLayer) -> bool:
    for loop_uv in uv_layer.data:
        uv = loop_uv.uv
        if not (math.isfinite(float(uv[0])) and math.isfinite(float(uv[1]))):
            return True
    return False


def _check_uv_integrity(obj_name: str, mesh: bpy.types.Mesh) -> list[str]:
    """Verify at least one UV layer exists and every loop UV coordinate is finite."""
    if len(mesh.uv_layers) < 1:
        return [f"{obj_name}: missing UV layers (expected >= 1)"]
    issues: list[str] = []
    for uv_layer in mesh.uv_layers:
        if _has_non_finite_uv(uv_layer):
            issues.append(f"{obj_name}: non-finite UV coordinates in layer '{uv_layer.name}'")
    return issues


def _check_material_indices(obj_name: str, mesh: bpy.types.Mesh) -> str | None:
    """Verify every polygon's material_index is within mesh.materials bounds."""
    mat_count = len(mesh.materials)
    if mat_count <= 0:
        return None
    for poly in mesh.polygons:
        mat_idx = int(poly.material_index)
        if mat_idx < 0 or mat_idx >= mat_count:
            return f"{obj_name}: out-of-bounds material_index {mat_idx} (materials={mat_count})"
    return None


def _check_leftover_modifiers(obj: bpy.types.Object) -> list[str]:
    """Flag unapplied generation modifiers left on generated LOD meshes."""
    issues: list[str] = []
    for mod in obj.modifiers:
        if mod.type in _LEFTOVER_MODIFIER_TYPES or mod.name.startswith("_OM_"):
            issues.append(f"{obj.name}: leftover modifier '{mod.name}' (type={mod.type})")
    return issues


def inspect_collection_mesh_health(
    coll: bpy.types.Collection,
    *,
    expect_uvs: bool = False,
    check_leftover_modifiers: bool = True,
) -> dict[str, object]:
    """Inspect all mesh objects in a collection using native Blender data invariants."""
    if bpy is None:
        raise RuntimeError("inspect_collection_mesh_health requires Blender runtime (bpy).")
    issues: list[str] = []
    checked_meshes: list[str] = []
    total_verts = 0
    total_polys = 0

    for obj in iter_collection_meshes(coll):
        mesh_data = obj.data
        if not isinstance(mesh_data, bpy.types.Mesh):
            continue
        checked_meshes.append(obj.name)
        total_verts += len(mesh_data.vertices)
        total_polys += len(mesh_data.polygons)

        validate_issue = _check_mesh_validate(obj.name, mesh_data)
        if validate_issue is not None:
            issues.append(validate_issue)
        issues.extend(_check_finite_geometry(obj.name, mesh_data))
        if expect_uvs:
            issues.extend(_check_uv_integrity(obj.name, mesh_data))
        mat_issue = _check_material_indices(obj.name, mesh_data)
        if mat_issue is not None:
            issues.append(mat_issue)
        if check_leftover_modifiers:
            issues.extend(_check_leftover_modifiers(obj))

    return {
        "collection": coll.name,
        "mesh_count": len(checked_meshes),
        "checked_meshes": checked_meshes,
        "total_verts": total_verts,
        "total_polys": total_polys,
        "issue_count": len(issues),
        "issues": issues,
    }


def assert_collection_mesh_health(
    tc: unittest.TestCase,
    coll: bpy.types.Collection,
    *,
    expect_uvs: bool = False,
    check_leftover_modifiers: bool = True,
) -> dict[str, object]:
    """Assert that every mesh in coll passes native Blender health checks."""
    report = inspect_collection_mesh_health(
        coll,
        expect_uvs=expect_uvs,
        check_leftover_modifiers=check_leftover_modifiers,
    )
    issues = cast("list[str]", report["issues"])
    tc.assertEqual(
        issues,
        [],
        f"Mesh health failures in collection '{coll.name}':\n  - " + "\n  - ".join(issues),
    )
    return report
