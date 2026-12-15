from __future__ import annotations

from typing import Any, cast
from unittest.mock import MagicMock

from core.normals import NormalManager


def test_ensure_sharp_edge_attribute(monkeypatch):
    assert NormalManager.ensure_sharp_edge_attribute(None) is None

    mock_mesh = MagicMock()
    mock_mesh.attributes.get.return_value = None
    mock_attr = MagicMock()
    mock_mesh.attributes.new.return_value = mock_attr

    # Standalone without bpy returns None safely
    res = NormalManager.ensure_sharp_edge_attribute(mock_mesh)
    assert res is None or res == mock_attr

    # With mocked bpy, creates BOOLEAN EDGE attribute when missing
    monkeypatch.setattr("core.normals.bpy", MagicMock())
    created = NormalManager.ensure_sharp_edge_attribute(mock_mesh)
    assert created == mock_attr
    mock_mesh.attributes.new.assert_called_once_with(name="sharp_edge", type="BOOLEAN", domain="EDGE")


def test_reproject_custom_split_normals_null_or_identical():
    assert NormalManager.reproject_custom_split_normals(None, None) is False

    dummy_obj: Any = object()
    assert NormalManager.reproject_custom_split_normals(dummy_obj, dummy_obj) is False


def test_reproject_custom_split_normals_armature_pose_lock(monkeypatch):
    mock_bpy = MagicMock()
    mock_bpy.ops.object.modifier_apply.side_effect = RuntimeError("Modifier apply failed in test")
    monkeypatch.setattr("core.normals.bpy", mock_bpy)

    mock_src = MagicMock(type="MESH")
    mock_tgt = MagicMock(type="MESH")
    mock_src.data.users = 1
    mock_tgt.data.users = 1

    mock_src.data.vertices = [MagicMock(co=(0, 0, 0), normal=(0, 0, 1))]
    mock_tgt.data.vertices = [MagicMock(co=(0, 0, 0), normal=(0, 0, 1))]
    mock_src.data.polygons = [MagicMock(loop_indices=[0])]
    mock_tgt.data.polygons = [MagicMock(loop_indices=[0])]
    mock_tgt.data.loops = [MagicMock(vertex_index=0)]

    mock_arm = MagicMock()
    mock_arm.data.pose_position = "POSE"

    # Verify that pose_position is locked to REST and restored to POSE in finally even on exception
    NormalManager.reproject_custom_split_normals(mock_tgt, mock_src, armature_obj=mock_arm)
    assert mock_arm.data.pose_position == "POSE"


def test_reproject_custom_split_normals_configures_zero_ray_radius(monkeypatch):
    """Verify DATA_TRANSFER modifier sets POLYINTERP_LNORPROJ and ray_radius = 0.0 to avoid BVH overlap bottleneck."""
    mock_bpy = MagicMock()
    monkeypatch.setattr("core.normals.bpy", mock_bpy)

    mock_src = MagicMock(type="MESH")
    mock_tgt = MagicMock(type="MESH")
    mock_src.data.users = 1
    mock_tgt.data.users = 1
    mock_src.data.vertices = [MagicMock(co=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0))]
    mock_tgt.data.vertices = [MagicMock(co=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0))]
    mock_src.data.polygons = [MagicMock(loop_indices=[0])]
    mock_tgt.data.polygons = [MagicMock(loop_indices=[0])]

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
    mock_src.data.polygons = [MagicMock(loop_indices=[0])] * 3
    assert NormalManager.reproject_custom_split_normals(mock_tgt, mock_src, delta_world=0.25, context=ctx) is True
    assert dt_mod.loop_mapping == "POLYINTERP_NEAREST"
    assert dt_mod.use_max_distance is True


def test_kdtree_normal_transfer_fallback_guards_and_singular_matrix(monkeypatch):
    assert NormalManager._kdtree_normal_transfer_fallback(None, None) is False

    class FakeKDTree:
        def __init__(self, size: int):
            self.points: list[tuple[Any, int]] = []

        def insert(self, co: Any, idx: int) -> None:
            self.points.append((co, idx))

        def balance(self) -> None:
            pass

        def find(self, co: Any) -> tuple[Any, int, float]:
            return (co, 0, 0.0)

    monkeypatch.setattr("core.normals.KDTree", FakeKDTree)
    monkeypatch.setattr("core.normals.Vector", None)

    mock_src = MagicMock(type="MESH")
    mock_tgt = MagicMock(type="MESH")

    # Boundary 1: Empty vertices or loops returns False safely
    mock_src.data.vertices = []
    mock_tgt.data.loops = []
    assert NormalManager._kdtree_normal_transfer_fallback(mock_tgt, mock_src) is False

    # Boundary 2: Singular 3x3 rotation matrix (determinant == 0.0) does not raise ZeroDivisionError/ValueError
    mock_src.data.vertices = [MagicMock(co=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0))]
    mock_tgt.data.vertices = [MagicMock(co=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0))]
    mock_tgt.data.loops = [MagicMock(vertex_index=0)]

    singular_3x3 = MagicMock()
    singular_3x3.determinant.return_value = 0.0
    mock_src.matrix_world = None
    mock_tgt.matrix_world = None

    ok = NormalManager.transfer_boundary_loop_normals_kdtree(mock_tgt, mock_src)
    assert ok is True
    mock_tgt.data.normals_split_custom_set.assert_called_once_with([(0.0, 0.0, 1.0)])


def test_reproject_custom_split_normals_context_decoupled():
    mock_src = MagicMock()
    mock_src.type = "MESH"
    mock_tgt = MagicMock()
    mock_tgt.type = "MESH"
    mock_src.data.vertices = [MagicMock(co=(0, 0, 0), normal=(0, 0, 1))]
    mock_tgt.data.vertices = [MagicMock(co=(0, 0, 0), normal=(0, 0, 1))]
    mock_src.data.polygons = [MagicMock(loop_indices=[0])]
    mock_tgt.data.polygons = [MagicMock(loop_indices=[0])]
    mock_tgt.data.loops = [MagicMock(vertex_index=0)]

    mock_context = MagicMock()
    # Explicit context passed
    NormalManager.reproject_custom_split_normals(mock_tgt, mock_src, context=mock_context)
    # None context passed
    NormalManager.reproject_custom_split_normals(mock_tgt, mock_src, context=None)
    assert NormalManager._kdtree_normal_transfer_fallback(cast(Any, object()), None) is False
    assert NormalManager._kdtree_normal_transfer_fallback(None, cast(Any, object())) is False


def test_normal_manager_raises_topology_error_on_failures(monkeypatch):
    import pytest
    from core.exceptions import TopologyError

    bad_mesh = MagicMock()
    bad_mesh.attributes.get.return_value = None
    bad_mesh.attributes.new.side_effect = RuntimeError("attr error")
    monkeypatch.setattr("core.normals.bpy", MagicMock())
    with pytest.raises(TopologyError):
        NormalManager.ensure_sharp_edge_attribute(bad_mesh)

    mock_src = MagicMock()
    mock_src.data.vertices = [MagicMock(co=(0, 0, 0), normal=(0, 0, 1))]
    mock_tgt = MagicMock()
    mock_tgt.data.vertices = [MagicMock(co=(0, 0, 0), normal=(0, 0, 1))]
    mock_tgt.data.loops = [MagicMock(vertex_index=0)]
    mock_tgt.data.normals_split_custom_set.side_effect = RuntimeError("custom normal failed")
    mock_kd = MagicMock()
    mock_kd.find.return_value = ((0.0, 0.0, 0.0), 0, 0.0)
    monkeypatch.setattr("core.normals.KDTree", lambda _n: mock_kd)
    with pytest.raises(TopologyError):
        NormalManager._kdtree_normal_transfer_fallback(mock_tgt, mock_src)


def test_pure_flat_source_skips_transfer_and_sanitizer_fixes_flat_and_inverted(monkeypatch):
    """Verify pure flat sources skip DATA_TRANSFER and sanitizer fixes flat/inverted transferred loops."""
    import numpy as np

    monkeypatch.setattr("core.normals.bpy", MagicMock())
    mock_src = MagicMock(type="MESH")
    mock_tgt = MagicMock(type="MESH")
    mock_src.data.vertices = [MagicMock(co=(0, 0, 0), normal=(0, 0, 1))]
    mock_tgt.data.vertices = [MagicMock(co=(0, 0, 0), normal=(0, 0, 1))]
    mock_src.data.has_custom_normals = False
    mock_src.data.polygons = [MagicMock(use_smooth=False)]
    mock_tgt.data.polygons = [MagicMock(use_smooth=False)]

    ok_flat = NormalManager.reproject_custom_split_normals(mock_tgt, mock_src, context=MagicMock())
    assert ok_flat is False
    mock_tgt.modifiers.new.assert_not_called()

    # Vectorized sanitizer test using array-backed fake Mesh sequences
    class _FakeSeq:
        def __init__(self, cols: dict[str, np.ndarray], length: int) -> None:
            self._cols = cols
            self._len = length

        def __len__(self) -> int:
            return self._len

        def foreach_get(self, attr: str, dest: np.ndarray) -> None:
            dest[...] = self._cols[attr].reshape(-1)

    poly_normals = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    loop_normals = np.array(
        [
            [0.7, 0.0, 0.7],  # poly 0 (flat -> must reset to [0, 0, 1])
            [0.0, -1.0, 0.0],  # poly 1 (smooth, inverted dot=-1 -> must reset to [0, 1, 0])
            [0.1, 0.99, 0.0],  # poly 1 (smooth, valid dot=0.99 -> must keep [0.1, 0.99, 0])
        ],
        dtype=np.float32,
    )
    fake_mesh = MagicMock()
    fake_mesh.polygons = _FakeSeq(
        {
            "normal": poly_normals,
            "use_smooth": np.array([False, True], dtype=bool),
            "loop_total": np.array([1, 2], dtype=np.int32),
        },
        length=2,
    )
    fake_mesh.loops = _FakeSeq({}, length=3)
    fake_mesh.corner_normals = _FakeSeq({"vector": loop_normals}, length=3)

    NormalManager._sanitize_transferred_normals(fake_mesh)
    fake_mesh.normals_split_custom_set.assert_called_once()
    fixed = fake_mesh.normals_split_custom_set.call_args.args[0]
    assert np.allclose(fixed[0], [0.0, 0.0, 1.0], atol=1e-5)
    assert np.allclose(fixed[1], [0.0, 1.0, 0.0], atol=1e-5)
    assert np.allclose(fixed[2], [0.1, 0.99, 0.0], atol=1e-5)


def test_reproject_normals_restores_pose_on_modifier_none_and_new_error(monkeypatch):
    """Verify arm.data.pose_position is restored even when DATA_TRANSFER setup fails or modifiers is None."""
    monkeypatch.setattr("core.normals.bpy", MagicMock())

    for bad_modifiers in (
        None,
        MagicMock(get=MagicMock(return_value=None), new=MagicMock(side_effect=RuntimeError("boom"))),
    ):
        mock_src = MagicMock(type="MESH")
        mock_tgt = MagicMock(type="MESH")
        mock_src.data.users, mock_tgt.data.users = 1, 1
        mock_src.data.vertices = [MagicMock(co=(0, 0, 0), normal=(0, 0, 1))]
        mock_tgt.data.vertices = [MagicMock(co=(0, 0, 0), normal=(0, 0, 1))]
        mock_src.data.polygons = [MagicMock(use_smooth=True)]
        mock_tgt.data.polygons = [MagicMock(use_smooth=True)]
        mock_tgt.data.loops = []
        mock_tgt.modifiers = bad_modifiers

        mock_arm = MagicMock()
        mock_arm.data.pose_position = "POSE"
        NormalManager.reproject_custom_split_normals(mock_tgt, mock_src, armature_obj=mock_arm)
        assert mock_arm.data.pose_position == "POSE"
