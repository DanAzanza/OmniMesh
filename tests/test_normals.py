from __future__ import annotations

from typing import Any, cast
from unittest.mock import MagicMock

import numpy as np
import pytest

from core.compat import Vector
from core.exceptions import TopologyError
from core.normals import NormalManager


class _FakeSeq:
    """Minimal array-backed Mesh sequence supporting len() and foreach_get()."""

    def __init__(self, cols: dict[str, np.ndarray], length: int) -> None:
        self._cols = cols
        self._len = length

    def __len__(self) -> int:
        return self._len

    def foreach_get(self, attr: str, dest: np.ndarray) -> None:
        dest[...] = self._cols[attr].reshape(-1)


def _make_mesh_obj(
    name: str,
    *,
    has_custom_normals: bool = True,
    smooth: bool = True,
    n_polys: int = 1,
    n_loops: int = 0,
    users: int = 1,
) -> MagicMock:
    obj = MagicMock(type="MESH")
    obj.name = name
    obj.matrix_world = None
    obj.find_armature.return_value = None
    obj.data.users = users
    obj.data.has_custom_normals = has_custom_normals
    obj.data.vertices = [MagicMock(co=Vector((0.0, 0.0, 0.0)), normal=Vector((0.0, 0.0, 1.0)))]
    obj.data.polygons = _FakeSeq(
        {
            "normal": np.tile([0.0, 0.0, 1.0], (n_polys, 1)).astype(np.float32),
            "use_smooth": np.full(n_polys, smooth, dtype=bool),
            "loop_total": np.ones(n_polys, dtype=np.int32),
        },
        length=n_polys,
    )
    obj.data.loops = [MagicMock(vertex_index=0) for _ in range(n_loops)]
    obj.data.corner_normals = _FakeSeq({}, length=0)
    return obj


def test_ensure_sharp_edge_attribute(monkeypatch):
    assert NormalManager.ensure_sharp_edge_attribute(None) is None

    mock_mesh = MagicMock()
    mock_mesh.name = "Cube"
    mock_mesh.attributes.get.return_value = None
    mock_attr = MagicMock()
    mock_mesh.attributes.new.return_value = mock_attr

    # Standalone without bpy returns None safely
    assert NormalManager.ensure_sharp_edge_attribute(mock_mesh) is None

    # With mocked bpy, creates BOOLEAN EDGE attribute when missing
    monkeypatch.setattr("core.normals.bpy", MagicMock())
    created = NormalManager.ensure_sharp_edge_attribute(mock_mesh)
    assert created == mock_attr
    mock_mesh.attributes.new.assert_called_once_with(name="sharp_edge", type="BOOLEAN", domain="EDGE")

    # Pre-existing attribute must be returned directly without calling new()
    mock_mesh.attributes.new.reset_mock()
    mock_mesh.attributes.get.return_value = mock_attr
    assert NormalManager.ensure_sharp_edge_attribute(mock_mesh) is mock_attr
    mock_mesh.attributes.new.assert_not_called()

    # attributes is None -> returns None cleanly
    mock_mesh.attributes = None
    assert NormalManager.ensure_sharp_edge_attribute(mock_mesh) is None


def test_reproject_custom_split_normals_null_or_identical(monkeypatch):
    assert NormalManager.reproject_custom_split_normals(None, None) is False

    dummy_obj: Any = object()
    assert NormalManager.reproject_custom_split_normals(dummy_obj, dummy_obj) is False

    monkeypatch.setattr("core.normals.bpy", MagicMock())
    empty_obj = MagicMock(type="EMPTY")
    mesh_obj = _make_mesh_obj("Mesh")
    assert NormalManager.reproject_custom_split_normals(empty_obj, mesh_obj) is False
    assert NormalManager.reproject_custom_split_normals(mesh_obj, empty_obj) is False


def test_reproject_custom_split_normals_armature_pose_lock(monkeypatch):
    mock_bpy = MagicMock()
    mock_bpy.ops.object.modifier_apply.side_effect = RuntimeError("Modifier apply failed in test")
    monkeypatch.setattr("core.normals.bpy", mock_bpy)

    mock_src = _make_mesh_obj("Src", n_loops=1)
    mock_tgt = _make_mesh_obj("Tgt", n_loops=1)

    mock_arm = MagicMock(type="ARMATURE")
    mock_arm.data.pose_position = "POSE"
    ctx = MagicMock()

    # Verify pose_position is locked to REST (updating view layer) and restored to POSE in finally even on exception
    NormalManager.reproject_custom_split_normals(mock_tgt, mock_src, armature_obj=mock_arm, context=ctx)
    assert mock_arm.data.pose_position == "POSE"
    ctx.view_layer.update.assert_called_once()

    # Non-ARMATURE armature_obj must be safely ignored without mutating pose_position
    non_arm = MagicMock(type="EMPTY")
    non_arm.data = None
    NormalManager.reproject_custom_split_normals(mock_tgt, mock_src, armature_obj=non_arm)


def test_reproject_custom_split_normals_configures_zero_ray_radius(monkeypatch):
    """Verify DATA_TRANSFER modifier sets POLYINTERP_LNORPROJ and ray_radius = 0.0 to avoid BVH overlap bottleneck."""
    mock_bpy = MagicMock()
    monkeypatch.setattr("core.normals.bpy", mock_bpy)

    mock_src = _make_mesh_obj("Src")
    mock_tgt = _make_mesh_obj("Tgt")

    dt_mod = MagicMock()
    dt_mod.name = "__LOD_NORMAL_TRANSFER__"
    mock_tgt.modifiers.get.return_value = None
    mock_tgt.modifiers.new.return_value = dt_mod

    ctx = MagicMock()
    ok = NormalManager.reproject_custom_split_normals(mock_tgt, mock_src, delta_world=0.25, context=ctx)
    assert ok is True
    assert dt_mod.loop_mapping == "POLYINTERP_LNORPROJ"
    assert dt_mod.use_max_distance is True
    assert dt_mod.ray_radius == 0.0
    assert dt_mod.max_distance >= 0.5
    mock_bpy.ops.object.modifier_apply.assert_called_once_with(modifier="__LOD_NORMAL_TRANSFER__")

    # High-poly source switches to fast POLYINTERP_NEAREST while keeping use_max_distance=True
    monkeypatch.setattr(NormalManager, "_HIGH_POLY_NORMAL_THRESHOLD", 2)
    mock_src = _make_mesh_obj("SrcHigh", n_polys=3)
    assert NormalManager.reproject_custom_split_normals(mock_tgt, mock_src, delta_world=0.25, context=ctx) is True
    assert dt_mod.loop_mapping == "POLYINTERP_NEAREST"
    assert dt_mod.use_max_distance is True


def test_apply_normal_transfer_modifier_setup_error_cleans_up_modifier(monkeypatch):
    """Verify mid-setup failure after modifiers.new() removes the partially created modifier."""
    mock_bpy = MagicMock()
    monkeypatch.setattr("core.normals.bpy", mock_bpy)
    monkeypatch.setattr("core.normals.KDTree", None)

    mock_src = _make_mesh_obj("Src")
    mock_tgt = _make_mesh_obj("Tgt")

    class FailingMod:
        name = "__LOD_NORMAL_TRANSFER__"
        object: Any = None
        use_loop_data = False
        data_types_loops: Any = None

        @property
        def loop_mapping(self) -> str:
            return ""

        @loop_mapping.setter
        def loop_mapping(self, _v: str) -> None:
            raise RuntimeError("Invalid loop_mapping")

    created_mod = FailingMod()
    mock_tgt.modifiers.new.return_value = created_mod
    mock_tgt.modifiers.get.side_effect = [None, created_mod]

    ok = NormalManager.reproject_custom_split_normals(mock_tgt, mock_src, context=MagicMock())
    assert ok is False
    mock_tgt.modifiers.remove.assert_called_once_with(created_mod)


def test_kdtree_normal_transfer_fallback_guards_and_singular_matrix(monkeypatch):
    assert NormalManager._kdtree_normal_transfer_fallback(None, None) is False

    class FakeKDTree:
        def __init__(self, size: int):
            self.points: list[tuple[Any, int]] = []

        def insert(self, co: Any, idx: int) -> None:
            self.points.append((co, idx))

        def balance(self) -> None:
            pass

        def find(self, co: Any) -> tuple[Any, int | None, float]:
            return (co, 0, 0.0)

    monkeypatch.setattr("core.normals.KDTree", FakeKDTree)

    mock_src = _make_mesh_obj("Src")
    mock_tgt = _make_mesh_obj("Tgt")

    # Boundary 1: Empty vertices or loops returns False safely
    mock_src.data.vertices = []
    mock_tgt.data.loops = []
    assert NormalManager._kdtree_normal_transfer_fallback(mock_tgt, mock_src) is False

    # Boundary 2: Singular 3x3 rotation matrix (determinant == 0.0) attached to matrix_world skips inversion cleanly
    mock_src.data.vertices = [MagicMock(co=Vector((0.0, 0.0, 0.0)), normal=Vector((0.0, 0.0, 1.0)))]
    mock_tgt.data.vertices = [MagicMock(co=Vector((0.0, 0.0, 0.0)), normal=Vector((0.0, 0.0, 1.0)))]
    mock_tgt.data.loops = [MagicMock(vertex_index=0)]

    singular_3x3 = MagicMock()
    singular_3x3.determinant.return_value = 0.0
    mock_src_mat = MagicMock()
    mock_src_mat.__matmul__.side_effect = lambda v: v
    mock_src_mat.to_3x3.return_value = singular_3x3
    mock_src.matrix_world = mock_src_mat
    mock_tgt.matrix_world = None

    ok = NormalManager.transfer_boundary_loop_normals_kdtree(mock_tgt, mock_src)
    assert ok is True
    mock_tgt.data.normals_split_custom_set.assert_called_once_with([(0.0, 0.0, 1.0)])

    # Boundary 3: Zero source normal falls back to (0, 0, 1); src_idx=None falls back to (0, 0, 1)
    mock_src.data.vertices = [MagicMock(co=Vector((0.0, 0.0, 0.0)), normal=Vector((0.0, 0.0, 0.0)))]
    mock_tgt.data.normals_split_custom_set.reset_mock()
    assert NormalManager.transfer_boundary_loop_normals_kdtree(mock_tgt, mock_src) is True
    mock_tgt.data.normals_split_custom_set.assert_called_with([(0.0, 0.0, 1.0)])


def test_reproject_custom_split_normals_context_decoupled(monkeypatch):
    mock_bpy = MagicMock()
    monkeypatch.setattr("core.normals.bpy", mock_bpy)

    mock_src = _make_mesh_obj("Src")
    mock_tgt = _make_mesh_obj("Tgt")
    mock_tgt.modifiers.get.return_value = None

    mock_context = MagicMock()
    assert NormalManager.reproject_custom_split_normals(mock_tgt, mock_src, context=mock_context) is True
    mock_context.temp_override.assert_called_once_with(
        active_object=mock_tgt, object=mock_tgt, selected_objects=[mock_tgt]
    )

    assert NormalManager.reproject_custom_split_normals(mock_tgt, mock_src, context=None) is True
    assert NormalManager._kdtree_normal_transfer_fallback(cast(Any, object()), None) is False
    assert NormalManager._kdtree_normal_transfer_fallback(None, cast(Any, object())) is False


def test_normal_manager_raises_topology_error_on_failures(monkeypatch):
    bad_mesh = MagicMock()
    bad_mesh.name = "BrokenMesh"
    bad_mesh.attributes.get.return_value = None
    bad_mesh.attributes.new.side_effect = RuntimeError("attr error")
    monkeypatch.setattr("core.normals.bpy", MagicMock())
    with pytest.raises(TopologyError, match="BrokenMesh"):
        NormalManager.ensure_sharp_edge_attribute(bad_mesh)

    mock_src = _make_mesh_obj("Src", n_loops=1)
    mock_tgt = _make_mesh_obj("Tgt", n_loops=1)
    mock_tgt.data.normals_split_custom_set.side_effect = RuntimeError("custom normal failed")
    mock_kd = MagicMock()
    mock_kd.find.return_value = ((0.0, 0.0, 0.0), 0, 0.0)
    monkeypatch.setattr("core.normals.KDTree", lambda _n: mock_kd)
    with pytest.raises(TopologyError):
        NormalManager._kdtree_normal_transfer_fallback(mock_tgt, mock_src)


def test_pure_flat_source_skips_transfer_and_sanitizer_fixes_flat_nan_and_inverted(monkeypatch):
    """Verify pure flat sources skip DATA_TRANSFER and sanitizer fixes flat/inverted/NaN transferred loops."""
    monkeypatch.setattr("core.normals.bpy", MagicMock())
    mock_src = _make_mesh_obj("SrcFlat", has_custom_normals=False, smooth=False)
    mock_tgt = _make_mesh_obj("TgtFlat", has_custom_normals=False, smooth=False)

    ok_flat = NormalManager.reproject_custom_split_normals(mock_tgt, mock_src, context=MagicMock())
    assert ok_flat is False
    mock_tgt.modifiers.new.assert_not_called()

    NormalManager._sanitize_transferred_normals(None)

    poly_normals = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    loop_normals = np.array(
        [
            [0.7, 0.0, 0.7],  # poly 0 (flat -> must reset to [0, 0, 1])
            [0.0, -1.0, 0.0],  # poly 1 (smooth, inverted dot=-1 -> must reset to [0, 1, 0])
            [float("nan"), 0.9, 0.0],  # poly 1 (NaN -> must reset to [0, 1, 0])
            [0.1, 0.99, 0.0],  # poly 1 (smooth, valid dot=0.99 -> must keep [0.1, 0.99, 0])
        ],
        dtype=np.float32,
    )
    fake_mesh = MagicMock()
    fake_mesh.polygons = _FakeSeq(
        {
            "normal": poly_normals,
            "use_smooth": np.array([False, True], dtype=bool),
            "loop_total": np.array([1, 3], dtype=np.int32),
        },
        length=2,
    )
    fake_mesh.loops = _FakeSeq({}, length=4)
    fake_mesh.corner_normals = _FakeSeq({"vector": loop_normals}, length=4)

    NormalManager._sanitize_transferred_normals(fake_mesh)
    fake_mesh.normals_split_custom_set.assert_called_once()
    fixed = fake_mesh.normals_split_custom_set.call_args.args[0]
    assert np.allclose(fixed[0], [0.0, 0.0, 1.0], atol=1e-5)
    assert np.allclose(fixed[1], [0.0, 1.0, 0.0], atol=1e-5)
    assert np.allclose(fixed[2], [0.0, 1.0, 0.0], atol=1e-5)
    assert np.allclose(fixed[3], [0.1, 0.99, 0.0], atol=1e-5)

    # All-valid smooth mesh must NOT re-write custom split normals
    valid_mesh = MagicMock()
    valid_mesh.polygons = _FakeSeq(
        {
            "normal": np.array([[0.0, 0.0, 1.0]], dtype=np.float32),
            "use_smooth": np.array([True], dtype=bool),
            "loop_total": np.array([1], dtype=np.int32),
        },
        length=1,
    )
    valid_mesh.loops = _FakeSeq({}, length=1)
    valid_mesh.corner_normals = _FakeSeq({"vector": np.array([[0.0, 0.0, 1.0]], dtype=np.float32)}, length=1)
    NormalManager._sanitize_transferred_normals(valid_mesh)
    valid_mesh.normals_split_custom_set.assert_not_called()


def test_reproject_normals_restores_pose_on_modifier_none_and_new_error(monkeypatch):
    """Verify arm.data.pose_position is restored even when DATA_TRANSFER setup fails or modifiers is None."""
    monkeypatch.setattr("core.normals.bpy", MagicMock())

    for bad_modifiers in (
        None,
        MagicMock(get=MagicMock(return_value=None), new=MagicMock(side_effect=RuntimeError("boom"))),
    ):
        mock_src = _make_mesh_obj("Src")
        mock_tgt = _make_mesh_obj("Tgt")
        mock_tgt.modifiers = bad_modifiers

        mock_arm = MagicMock(type="ARMATURE")
        mock_arm.data.pose_position = "POSE"
        NormalManager.reproject_custom_split_normals(mock_tgt, mock_src, armature_obj=mock_arm)
        assert mock_arm.data.pose_position == "POSE"
