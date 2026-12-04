"""
Comprehensive Unit Tests for OmniMesh Compat Layer & Invariant Helpers.
Verifies count_mesh_triangles topological loop-poly invariant, safe matrix inversion,
socket property setters/getters, and MockQuaternion primitives.
"""

from __future__ import annotations

import math
from unittest.mock import MagicMock
import pytest

from core.compat import (
    count_mesh_triangles,
    ensure_action_fcurve,
    extract_action_fcurves,
    get_socket_default_value,
    set_node_prop,
    set_socket_default_value,
)
from core.exceptions import AnimationError, ImportPipelineError, MaterialError, OmniMeshError, TopologyError
from tests.conftest import MockQuaternion


def test_count_mesh_triangles_null_and_empty():
    assert count_mesh_triangles(None) == 0

    empty_mesh = MagicMock()
    empty_mesh.loops = []
    empty_mesh.polygons = []
    assert count_mesh_triangles(empty_mesh) == 0


def test_count_mesh_triangles_quads_and_tris():
    # 2 triangles: 6 loops, 2 polygons -> 6 - 2*2 = 2 triangles
    tri_mesh = MagicMock()
    tri_mesh.loops = [MagicMock() for _ in range(6)]
    tri_mesh.polygons = [MagicMock(), MagicMock()]
    assert count_mesh_triangles(tri_mesh) == 2

    # 1 quad (cube face): 4 loops, 1 polygon -> 4 - 2*1 = 2 triangles
    quad_mesh = MagicMock()
    quad_mesh.loops = [MagicMock() for _ in range(4)]
    quad_mesh.polygons = [MagicMock()]
    assert count_mesh_triangles(quad_mesh) == 2

    # Degenerate or malformed mock
    bad_mesh = object()
    assert count_mesh_triangles(bad_mesh) == 0  # type: ignore[arg-type]


def test_mock_quaternion_invariants():
    q = MockQuaternion(1.0, 0.0, 0.0, 0.0)
    assert q.w == 1.0
    assert q.x == 0.0
    assert q[0] == 1.0
    assert q[1] == 0.0
    assert q.magnitude == 1.0

    # Normalization
    q_unnormalized = MockQuaternion(2.0, 0.0, 0.0, 0.0)
    q_norm = q_unnormalized.normalized()
    assert math.isclose(q_norm.w, 1.0)
    assert math.isclose(q_norm.magnitude, 1.0)

    # In-place normalize
    q_unnormalized.normalize()
    assert math.isclose(q_unnormalized.w, 1.0)

    # Dot product
    q2 = MockQuaternion(1.0, 0.0, 0.0, 0.0)
    assert math.isclose(q.dot(q2), 1.0)

    # Out of range index
    with pytest.raises(IndexError):
        _ = q[4]


def test_socket_and_node_compat_helpers():
    # Node property setter
    node = MagicMock()
    set_node_prop(node, "operation", "SUBTRACT")
    assert node.operation == "SUBTRACT"
    # Null node safe
    set_node_prop(None, "operation", "SUBTRACT")

    # Socket default value
    sock = MagicMock()
    sock.default_value = 0.5
    assert get_socket_default_value(sock, fallback=0.0) == 0.5
    set_socket_default_value(sock, 1.0)
    assert sock.default_value == 1.0

    # Null socket safe
    assert get_socket_default_value(None, fallback=42.0) == 42.0
    set_socket_default_value(None, 1.0)


def test_ensure_unique_mesh_data_isolates_shared_mesh():
    from types import SimpleNamespace
    from core.compat import ensure_unique_mesh_data

    assert ensure_unique_mesh_data(None) is False
    assert ensure_unique_mesh_data(SimpleNamespace(data=None)) is False  # type: ignore[arg-type]

    single_mesh = SimpleNamespace(users=1, copy=lambda: SimpleNamespace(users=1))
    obj_single = SimpleNamespace(data=single_mesh)
    assert ensure_unique_mesh_data(obj_single) is True  # type: ignore[arg-type]
    assert obj_single.data is single_mesh

    copied_mesh = SimpleNamespace(users=1)
    shared_mesh = SimpleNamespace(users=2, copy=lambda: copied_mesh)
    obj_shared = SimpleNamespace(data=shared_mesh, name="SharedObj")
    assert ensure_unique_mesh_data(obj_shared) is True  # type: ignore[arg-type]
    assert obj_shared.data is copied_mesh


def test_invert_matrix_or_none_success_and_failure_boundaries() -> None:
    import numpy as np
    from core.compat import invert_matrix_or_none

    class _Mat:
        def __init__(self, arr: np.ndarray, *, raise_on_invert: bool = False):
            self.arr = arr
            self._raise = raise_on_invert

        def determinant(self) -> float:
            return float(np.linalg.det(self.arr))

        def inverted(self) -> _Mat:
            if self._raise:
                raise ValueError("singular")
            return _Mat(np.linalg.inv(self.arr))

        def copy(self) -> _Mat:
            return _Mat(self.arr.copy())

    assert invert_matrix_or_none(None) is None
    assert invert_matrix_or_none(object()) is None  # type: ignore[arg-type]
    assert invert_matrix_or_none(_Mat(np.zeros((4, 4)))) is None
    with pytest.raises(OmniMeshError):
        invert_matrix_or_none(_Mat(np.eye(4), raise_on_invert=True))

    inv = invert_matrix_or_none(_Mat(np.diag([2.0, 2.0, 2.0, 1.0])))
    assert inv is not None
    assert inv.arr[0, 0] == 0.5


def test_protocol_setter_helpers_and_null_guards() -> None:
    from types import SimpleNamespace
    from typing import Any, cast
    from core.compat import (
        set_armature_pose_position,
        set_colorspace_name,
        set_euler_rotation,
        set_image_generated_color,
        set_length_unit,
        set_pose_bone_rotation_mode,
        set_render_engine,
        set_socket_default_value,
    )

    # Null guards
    set_colorspace_name(None, "Non-Color")
    set_image_generated_color(None, (0.0, 0.0, 0.0, 1.0))
    set_render_engine(None, "CYCLES")
    set_euler_rotation(None, (0.0, 0.0, 0.0))
    set_pose_bone_rotation_mode(None, "QUATERNION")
    set_armature_pose_position(None, "REST")
    set_length_unit(None, "METERS")
    assert set_socket_default_value(None, 1.0) is False

    target = SimpleNamespace()
    set_colorspace_name(target, "Non-Color")
    set_image_generated_color(target, (0.5, 0.5, 1.0, 0.0))
    set_render_engine(target, "CYCLES")
    set_euler_rotation(target, (1.0, 2.0, 3.0))
    set_pose_bone_rotation_mode(target, "QUATERNION")
    set_armature_pose_position(target, "REST")
    set_length_unit(target, "METERS")
    assert set_socket_default_value(cast("Any", target), 0.75) is True

    assert target.name == "Non-Color"
    assert target.generated_color == (0.5, 0.5, 1.0, 0.0)
    assert target.engine == "CYCLES"
    assert target.rotation_euler == (1.0, 2.0, 3.0)
    assert target.rotation_mode == "QUATERNION"
    assert target.pose_position == "REST"
    assert target.length_unit == "METERS"
    assert target.default_value == 0.75

    class _ReadOnlySocket:
        @property
        def default_value(self) -> float:
            return 0.0

    with pytest.raises(MaterialError):
        set_socket_default_value(_ReadOnlySocket(), 1.0)  # type: ignore[arg-type]

    with pytest.raises(MaterialError):
        set_node_prop(_ReadOnlySocket(), "default_value", 1.0)  # type: ignore[arg-type]


def test_resource_cleanup_helpers_handle_none_success_and_errors() -> None:
    from types import SimpleNamespace
    from core.compat import (
        free_image_buffers,
        reload_image_buffer,
        remove_datablock_safe,
        safe_free_bmesh,
    )

    assert reload_image_buffer(None) is False
    assert free_image_buffers(None) is False
    assert safe_free_bmesh(None) is False
    assert remove_datablock_safe(None, object()) is False
    assert remove_datablock_safe(object(), None) is False

    img_ok = SimpleNamespace(name="Tex", reload=lambda: None, buffers_free=lambda: None)
    assert reload_image_buffer(img_ok) is True
    assert free_image_buffers(img_ok) is True

    class _RemovedImg:
        @property
        def name(self) -> str:
            raise ReferenceError("Image removed")

        def reload(self) -> None:
            raise ReferenceError("Image removed")

        def buffers_free(self) -> None:
            raise ReferenceError("Image removed")

    with pytest.raises(ImportPipelineError):
        reload_image_buffer(_RemovedImg())
    assert free_image_buffers(_RemovedImg()) is False

    bm_ok = SimpleNamespace(free=lambda: None)
    assert safe_free_bmesh(bm_ok) is True
    bm_bad = SimpleNamespace(free=lambda: (_ for _ in ()).throw(ReferenceError("freed")))
    assert safe_free_bmesh(bm_bad) is False

    removed_calls: list[tuple[object, bool]] = []

    class _Col:
        def remove(self, db: object, do_unlink: bool = False) -> None:
            removed_calls.append((db, do_unlink))

    class _ErrCol:
        def remove(self, db: object, do_unlink: bool = False) -> None:
            raise ReferenceError("already removed")

    used_db = SimpleNamespace(users=1)
    unused_db = SimpleNamespace(users=0)
    assert remove_datablock_safe(_Col(), used_db, only_if_unused=True) is False
    assert remove_datablock_safe(_Col(), unused_db, do_unlink=True, only_if_unused=True) is True
    assert removed_calls == [(unused_db, True)]
    assert remove_datablock_safe(_ErrCol(), unused_db) is False


def test_compat_fail_fast_negative_boundaries() -> None:
    from types import SimpleNamespace
    from core.compat import ensure_unique_mesh_data

    def _bad_copy() -> object:
        raise RuntimeError("cannot copy")

    bad_obj = SimpleNamespace(name="BadObj", data=SimpleNamespace(users=2, copy=_bad_copy))
    with pytest.raises(TopologyError):
        ensure_unique_mesh_data(bad_obj)  # type: ignore[arg-type]

    class _CorruptLayers:
        def __iter__(self) -> object:
            raise RuntimeError("corrupt layers")

    class _BadAction:
        layers = _CorruptLayers()

    with pytest.raises(AnimationError):
        extract_action_fcurves(_BadAction())

    class _BrokenSlottedAction:
        fcurves = None
        slots = SimpleNamespace(new=lambda **_kw: (_ for _ in ()).throw(RuntimeError("slot error")))
        layers = []

    with pytest.raises(AnimationError):
        ensure_action_fcurve(_BrokenSlottedAction(), "location", 0)
