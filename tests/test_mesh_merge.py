"""Unit and boundary tests for core/mesh_merge.py."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from core import mesh_merge as mm_mod
from core.compat import Matrix
from core.mesh_merge import (
    MeshMergeEngine,
    get_rest_world_matrix_for_static,
    is_merge_excluded_mesh,
    merge_static_lod0_meshes,
)
from tests.conftest import MockBlendData, MockCollection, MockMeshObject


def test_get_rest_world_matrix_parbone_tail_offset() -> None:
    """Verify non-relative bone parenting applies Y-axis bone length offset to bone rest matrix."""
    if Matrix is None:
        pytest.skip("mathutils.Matrix required")

    bone = SimpleNamespace(
        name="Arm_Upper",
        matrix_local=Matrix.Translation((0.0, 0.0, 1.0)),
        use_relative_parent=False,
        length=2.5,
    )
    arm_data = SimpleNamespace(bones={"Arm_Upper": bone})
    arm_obj = SimpleNamespace(type="ARMATURE", data=arm_data, matrix_world=Matrix.Identity(4))

    static_obj = SimpleNamespace(
        matrix_world=Matrix.Identity(4),
        matrix_parent_inverse=Matrix.Identity(4),
        matrix_basis=Matrix.Identity(4),
    )

    res_tail = get_rest_world_matrix_for_static(static_obj, arm_obj, "Arm_Upper")  # type: ignore[arg-type]
    assert res_tail is not None
    assert res_tail.to_translation().y == pytest.approx(2.5)
    assert res_tail.to_translation().z == pytest.approx(1.0)

    # With use_relative_parent=True, no bone.length tail offset is added
    bone.use_relative_parent = True
    res_rel = get_rest_world_matrix_for_static(static_obj, arm_obj, "Arm_Upper")  # type: ignore[arg-type]
    assert res_rel is not None
    assert res_rel.to_translation().y == pytest.approx(0.0)
    assert res_rel.to_translation().z == pytest.approx(1.0)


def _make_mesh(name: str, *, poly_count: int = 4) -> MockMeshObject:
    obj: Any = MockMeshObject(name=name, poly_count=poly_count)
    obj.find_armature = MagicMock(return_value=None)
    obj.data.shape_keys = None
    return obj


def test_is_merge_excluded_mesh_filters_and_ancestor_cycle_guard() -> None:
    """Verify colliders, impostors, NLA tracks, drivers, and cyclic ancestors are handled safely."""
    collider = _make_mesh("UCX_Box_01")
    collider["_is_collider"] = True
    assert is_merge_excluded_mesh(collider) is True  # type: ignore[arg-type]

    impostor = _make_mesh("Prop_Impostor")
    impostor["_is_impostor"] = True
    assert is_merge_excluded_mesh(impostor) is True  # type: ignore[arg-type]

    nla_mesh = _make_mesh("AnimatedDoor")
    nla_mesh.animation_data = SimpleNamespace(action=None, nla_tracks=[MagicMock()], drivers=[])  # type: ignore[assignment]
    assert is_merge_excluded_mesh(nla_mesh) is True  # type: ignore[arg-type]

    driver_mesh = _make_mesh("DrivenGauge")
    driver_mesh.animation_data = SimpleNamespace(action=None, nla_tracks=[], drivers=[MagicMock()])  # type: ignore[assignment]
    assert is_merge_excluded_mesh(driver_mesh) is True  # type: ignore[arg-type]

    # Cycle in ancestor parenting must terminate cleanly without InfiniteLoop
    anc_a: Any = SimpleNamespace(
        type="EMPTY", parent_type="OBJECT", parent=None, animation_data=None, modifiers=[], constraints=[]
    )
    anc_a.find_armature = lambda: None
    anc_b: Any = SimpleNamespace(
        type="EMPTY", parent_type="OBJECT", parent=anc_a, animation_data=None, modifiers=[], constraints=[]
    )
    anc_b.find_armature = lambda: None
    anc_a.parent = anc_b
    child = _make_mesh("CyclicChild")
    child.parent = anc_a  # type: ignore[assignment]
    assert is_merge_excluded_mesh(child) is False  # type: ignore[arg-type]


def test_merge_static_lod0_meshes_preserves_non_mesh_objects(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify merge_static_lod0_meshes filters to valid MESH objects and never deletes cameras/empties."""
    bdata = MockBlendData()
    col = MockCollection("Asset_LOD0")
    cam = SimpleNamespace(
        name="CamHelper", type="CAMERA", data=MagicMock(), parent=None, children=[], animation_data=None
    )
    m1 = _make_mesh("Body_Part1", poly_count=4)
    m2 = _make_mesh("Body_Part2", poly_count=4)
    bdata.objects[cam.name] = cam  # type: ignore[assignment]
    bdata.objects[m1.name] = m1  # type: ignore[assignment]
    bdata.objects[m2.name] = m2  # type: ignore[assignment]
    col.objects.extend([cam, m1, m2])  # type: ignore[arg-type]

    merged_out = _make_mesh("Asset_LOD0", poly_count=8)

    def _fake_consolidate(valid_objs, out_name, **kwargs):
        assert [o.name for o in valid_objs] == ["Body_Part1", "Body_Part2"]
        bdata.objects[out_name] = merged_out  # type: ignore[assignment]
        return merged_out

    monkeypatch.setattr(mm_mod, "bpy", MagicMock())
    monkeypatch.setattr(mm_mod.MeshMergeEngine, "consolidate_and_merge_meshes", _fake_consolidate)

    survivors, before_cnt, after_cnt = merge_static_lod0_meshes(
        [cam, m1, m2],  # type: ignore[list-item]
        "Asset_LOD0",
        target_collection=col,  # type: ignore[arg-type]
        blend_data=bdata,  # type: ignore[arg-type]
    )
    assert before_cnt == 2
    assert after_cnt == 1
    assert [o.name for o in survivors] == ["Asset_LOD0", "CamHelper"]
    assert cam.name in bdata.objects
    assert m1.name not in bdata.objects
    assert m2.name not in bdata.objects


def test_attach_merged_object_transform_resets_parent_inverse_and_reverses_mirrored_faces() -> None:
    """Verify armature/pivot parenting resets matrix_basis/parent_inverse and negative det reverses faces."""
    merged = MagicMock()
    armature = MagicMock()
    armature.matrix_world.inverted.return_value = MagicMock()
    pivot = MagicMock()
    pivot.matrix_world.copy.return_value = MagicMock()

    with patch.object(mm_mod, "Matrix", MagicMock()):
        MeshMergeEngine._attach_merged_object_transform(merged, armature, pivot)
        assert merged.parent is armature
        merged.modifiers.new.assert_called_once_with(name="Armature", type="ARMATURE")

        merged2 = MagicMock()
        MeshMergeEngine._attach_merged_object_transform(merged2, None, pivot)
        assert merged2.parent is pivot
        mm_mod.Matrix.Identity.assert_called_with(4)  # type: ignore[union-attr]

    # Negative-determinant transform invokes bmesh.ops.reverse_faces + normal_update
    temp_bm = MagicMock()
    temp_bm.faces = [MagicMock()]
    neg_mat = MagicMock()
    neg_mat.determinant.return_value = -1.0
    neg_mat.to_3x3.return_value.inverted.return_value.transposed.return_value = MagicMock()
    fake_bmesh = MagicMock()
    with patch.object(mm_mod, "bmesh", fake_bmesh):
        mm_mod._transform_bmesh_and_normals(temp_bm, neg_mat, "MirroredPart")
        fake_bmesh.ops.reverse_faces.assert_called_once()
        temp_bm.normal_update.assert_called_once()
