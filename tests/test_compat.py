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


def test_vector_fallback_matrix_invert_and_scene_accessor_boundaries() -> None:
    from typing import Any, cast
    import numpy as np
    from core import compat
    from core.compat import (
        get_lod_tool,
        get_scene_cycles,
        get_scene_eevee,
        invert_matrix_or_none,
        run_cleanup_step,
        safe_invert_matrix,
    )

    vec_cls = compat.Vector
    v = vec_cls((3.0, 0.0, 4.0))
    assert math.isclose(v.length, 5.0)
    assert math.isclose(v.normalized().x, 0.6)
    v_zero = vec_cls((0.0, 0.0, 0.0)).normalized()
    assert (v_zero.x, v_zero.y, v_zero.z) == (0.0, 0.0, 0.0)
    v_sum = v + vec_cls((1.0, 2.0, -1.0))
    assert (v_sum.x, v_sum.y, v_sum.z) == (4.0, 2.0, 3.0)
    v_cross = cast(Any, v.cross(vec_cls((0.0, 1.0, 0.0))))
    assert (v_cross.x, v_cross.y, v_cross.z) == (-4.0, 0.0, 3.0)
    assert math.isclose(v.dot(vec_cls((1.0, 2.0, 2.0))), 11.0)
    if vec_cls.__name__ == "_VectorFallback":
        uv = vec_cls((0.25, 0.75))
        assert (uv.x, uv.y, uv.z) == (0.25, 0.75, 0.0)
        assert math.isclose(uv.length, math.hypot(0.25, 0.75))
        assert (uv + vec_cls((0.75, 0.25))).length > 1.0
        assert math.isclose(uv.dot(vec_cls((4.0, 0.0))), 1.0)
        with pytest.raises(ValueError, match="2 to 4 components"):
            vec_cls((1.0,))
        with pytest.raises(ValueError, match="2 to 4 components"):
            vec_cls((1.0, 2.0, 3.0, 4.0, 5.0))
        with pytest.raises(ValueError, match="finite"):
            vec_cls((1.0, float("nan"), 0.0))

    class _Mat3:
        def __init__(self, arr: np.ndarray, *, boom: bool = False):
            self.arr = arr
            self._boom = boom

        def determinant(self) -> float:
            if self._boom:
                raise ValueError("non-square")
            if bool(np.isnan(self.arr).any()):
                return float("nan")
            return float(np.linalg.det(self.arr))

        def inverted(self) -> _Mat3:
            return _Mat3(np.linalg.inv(self.arr))

        def copy(self) -> _Mat3:
            return _Mat3(self.arr.copy())

    sing3 = _Mat3(np.zeros((3, 3)))
    fb3 = safe_invert_matrix(sing3, identity_fallback=True)
    assert fb3 is not None and fb3.arr.shape == (3, 3) and np.allclose(fb3.arr, np.eye(3))
    no_fb = safe_invert_matrix(sing3, identity_fallback=False)
    assert no_fb is not sing3 and np.allclose(no_fb.arr, np.zeros((3, 3)))  # type: ignore[union-attr]
    assert np.allclose(safe_invert_matrix(_Mat3(np.diag([float("nan"), 1.0, 1.0]))).arr, np.eye(3))  # type: ignore[union-attr]
    with pytest.raises(OmniMeshError, match="Matrix inversion failed"):
        invert_matrix_or_none(_Mat3(np.zeros((2, 3)), boom=True))

    class _RemovedOwner:
        @property
        def lod_tool(self):
            raise ReferenceError("removed")

        @property
        def cycles(self):
            raise ReferenceError("removed")

        @property
        def eevee(self):
            raise ReferenceError("removed")

    removed = _RemovedOwner()
    assert get_lod_tool(removed) is None
    assert get_scene_cycles(removed) is None
    assert get_scene_eevee(removed) is None

    warnings: list[str] = []
    run_cleanup_step(warnings, "step_a", lambda: (_ for _ in ()).throw(ReferenceError("gone")))
    assert len(warnings) == 1 and "step_a" in warnings[0]


def test_action_compat_multislot_and_channelbag_none_fallback() -> None:
    from types import SimpleNamespace
    from core.action_compat import ensure_action_fcurve, extract_action_fcurves

    assert extract_action_fcurves(None) == []
    assert ensure_action_fcurve(None, "location", 0) is None

    # Distinct FCurves across two slots with identical (data_path, array_index) must NOT be dropped
    fc_a = SimpleNamespace(data_path="location", array_index=0)
    fc_b = SimpleNamespace(data_path="location", array_index=0)
    slot_a = SimpleNamespace(name="SlotA")
    slot_b = SimpleNamespace(name="SlotB")

    class _FallbackStrip:
        def __init__(self) -> None:
            self.bag_b = SimpleNamespace(slot=slot_b, fcurves=_FCBag())
            self.channelbags = [self.bag_b]

        def channelbag(self, _slot: object, ensure: bool = False) -> object:
            _ = ensure
            return None

    class _FCBag(list):
        def new(self, data_path: str, index: int = 0) -> SimpleNamespace:
            fc = SimpleNamespace(data_path=data_path, array_index=index)
            self.append(fc)
            return fc

    strip = _FallbackStrip()
    action = SimpleNamespace(
        slots=[slot_b],
        layers=[SimpleNamespace(strips=[strip])],
    )
    created_fc = ensure_action_fcurve(action, "location", 0)
    assert created_fc is not None and created_fc in strip.bag_b.fcurves

    # Add second channelbag using same data_path + shared reference dup
    bag_a = SimpleNamespace(slot=slot_a, fcurves=[fc_a])
    bag_b2 = SimpleNamespace(slot=slot_b, fcurves=[fc_b, fc_a])
    multi_action = SimpleNamespace(layers=[SimpleNamespace(strips=[SimpleNamespace(channelbags=[bag_a, bag_b2])])])
    extracted = extract_action_fcurves(multi_action)
    assert extracted == [fc_a, fc_b]


def test_recenter_pivot_stationary_cow_headless_and_nan(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace
    from core import compat

    # Live Blender (bpy is not None, Matrix is None / matrix_world is None) leaves mesh untouched
    verts = [SimpleNamespace(co=[1.0, 1.0, 1.0]), SimpleNamespace(co=[3.0, 3.0, 3.0])]
    shared_mesh = SimpleNamespace(vertices=verts, users=2, copy=MagicMock())
    obj = SimpleNamespace(type="MESH", data=shared_mesh, matrix_world=None, name="Cube")
    monkeypatch.setattr(compat, "bpy", MagicMock())
    compat.recenter_pivot_stationary(obj)  # type: ignore[arg-type]
    assert verts[0].co == [1.0, 1.0, 1.0]
    shared_mesh.copy.assert_not_called()

    # With mock Matrix present: unlinks multi-user mesh (CoW) and shifts verts + matrix_world; NaN vertex aborts safely
    class _FakeMat:
        def __init__(self, t: tuple[float, float, float]) -> None:
            self.t = t

        @classmethod
        def Translation(cls, coords: tuple[float, float, float]) -> _FakeMat:
            return cls(tuple(float(c) for c in coords))  # type: ignore[arg-type]

        def __matmul__(self, other: _FakeMat) -> _FakeMat:
            return _FakeMat((self.t[0] + other.t[0], self.t[1] + other.t[1], self.t[2] + other.t[2]))

    copied_verts = [
        SimpleNamespace(co=compat.Vector((1.0, 1.0, 1.0))),
        SimpleNamespace(co=compat.Vector((3.0, 3.0, 3.0))),
    ]
    copied_mesh = SimpleNamespace(vertices=copied_verts, users=1, update=MagicMock())
    shared_mesh2 = SimpleNamespace(
        vertices=[SimpleNamespace(co=(1.0, 1.0, 1.0)), SimpleNamespace(co=(3.0, 3.0, 3.0))],
        users=2,
        copy=MagicMock(return_value=copied_mesh),
    )
    obj2 = SimpleNamespace(type="MESH", data=shared_mesh2, matrix_world=_FakeMat((0.0, 0.0, 0.0)), name="Shared")
    monkeypatch.setattr(compat, "Matrix", _FakeMat)
    compat.recenter_pivot_stationary(obj2)  # type: ignore[arg-type]
    assert obj2.data is copied_mesh
    assert tuple(copied_verts[0].co) == (-1.0, -1.0, -1.0)
    assert obj2.matrix_world.t == (2.0, 2.0, 2.0)

    nan_mesh = SimpleNamespace(vertices=[SimpleNamespace(co=(0.0, float("nan"), 0.0))], users=1, update=MagicMock())
    nan_obj = SimpleNamespace(type="MESH", data=nan_mesh, matrix_world=_FakeMat((0.0, 0.0, 0.0)), name="NaN")
    compat.recenter_pivot_stationary(nan_obj)  # type: ignore[arg-type]
    nan_mesh.update.assert_not_called()
