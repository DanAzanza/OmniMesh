"""Unit tests for central scene unit conversion and glTF scale normalization."""

from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from core.msfs.transforms import FEET_TO_METERS, blender_to_msfs, msfs_to_blender
from core.units import (
    bu_to_meters,
    get_parent_world_scale,
    get_scene_unit_scale,
    is_non_meter_scene,
    meters_to_bu,
    vec_bu_to_meters,
    vec_meters_to_bu,
)
from exporters.msfs_export import MSFSExporter


@pytest.mark.parametrize(
    ("scale_val", "expected"),
    [
        (1.0, 1.0),
        (0.001, 0.001),
        (0.01, 0.01),
        (0.0254, 0.0254),
        (2, 2.0),
    ],
)
def test_get_scene_unit_scale_valid(scale_val: float, expected: float) -> None:
    scene = SimpleNamespace(unit_settings=SimpleNamespace(scale_length=scale_val))
    assert get_scene_unit_scale(scene) == pytest.approx(expected)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "scene",
    [
        None,
        SimpleNamespace(),
        SimpleNamespace(unit_settings=None),
        SimpleNamespace(unit_settings=SimpleNamespace(scale_length=0.0)),
        SimpleNamespace(unit_settings=SimpleNamespace(scale_length=-1.0)),
        SimpleNamespace(unit_settings=SimpleNamespace(scale_length=float("nan"))),
        SimpleNamespace(unit_settings=SimpleNamespace(scale_length=float("inf"))),
        SimpleNamespace(unit_settings=SimpleNamespace(scale_length=True)),
        SimpleNamespace(unit_settings=SimpleNamespace(scale_length="0.01")),
        MagicMock(),
    ],
)
def test_get_scene_unit_scale_fallbacks(scene: object) -> None:
    assert get_scene_unit_scale(scene) == 1.0  # type: ignore[arg-type]


def test_is_non_meter_scene() -> None:
    assert is_non_meter_scene(1.0) is False
    assert is_non_meter_scene(1.0 + 1e-8) is False
    assert is_non_meter_scene(0.001) is True
    assert is_non_meter_scene(0.01) is True
    assert is_non_meter_scene(0.0254) is True


@pytest.mark.parametrize("unit_scale", [0.001, 0.01, 0.0254, 1.0])
def test_scalar_and_vector_unit_roundtrips(unit_scale: float) -> None:
    meters = 12.345
    bu = meters_to_bu(meters, unit_scale)
    assert bu == pytest.approx(meters / unit_scale)
    assert bu_to_meters(bu, unit_scale) == pytest.approx(meters)

    vec_m = (1.5, -2.25, 0.75)
    vec_bu = vec_meters_to_bu(vec_m, unit_scale)
    assert vec_bu == pytest.approx((1.5 / unit_scale, -2.25 / unit_scale, 0.75 / unit_scale))
    assert vec_bu_to_meters(vec_bu, unit_scale) == pytest.approx(vec_m)


@pytest.mark.parametrize("bad_scale", [0.0, -0.01, float("nan"), float("inf"), True])
def test_unit_helpers_reject_invalid_scale(bad_scale: float) -> None:
    with pytest.raises(ValueError):
        bu_to_meters(1.0, bad_scale)
    with pytest.raises(ValueError):
        meters_to_bu(1.0, bad_scale)
    with pytest.raises(ValueError):
        vec_bu_to_meters((1.0, 2.0, 3.0), bad_scale)
    with pytest.raises(ValueError):
        vec_meters_to_bu((1.0, 2.0, 3.0), bad_scale)


def test_vector_unit_helpers_reject_short_sequences() -> None:
    with pytest.raises(ValueError):
        vec_bu_to_meters((1.0, 2.0), 0.01)
    with pytest.raises(ValueError):
        vec_meters_to_bu((1.0,), 0.01)


@pytest.mark.parametrize("unit_scale", [0.001, 0.01, 0.0254, 1.0])
def test_msfs_transforms_roundtrip_across_scene_units(unit_scale: float) -> None:
    datum_ft = (5.0, -1.5, 2.0)
    rel_msfs_ft = (10.0, -4.0, 3.5)

    bx, by, bz = msfs_to_blender(
        rel_msfs_ft[0],
        rel_msfs_ft[1],
        rel_msfs_ft[2],
        datum_ft=datum_ft,
        unit_scale=unit_scale,
    )

    expected_x_bu = ((rel_msfs_ft[1] + datum_ft[1]) * FEET_TO_METERS) / unit_scale
    expected_y_bu = ((rel_msfs_ft[0] + datum_ft[0]) * FEET_TO_METERS) / unit_scale
    expected_z_bu = ((rel_msfs_ft[2] + datum_ft[2]) * FEET_TO_METERS) / unit_scale
    assert (bx, by, bz) == pytest.approx((expected_x_bu, expected_y_bu, expected_z_bu))

    rt_long, rt_lat, rt_vert = blender_to_msfs(bx, by, bz, datum_ft=datum_ft, unit_scale=unit_scale)
    assert math.isclose(rt_long, rel_msfs_ft[0], rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(rt_lat, rel_msfs_ft[1], rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(rt_vert, rel_msfs_ft[2], rel_tol=1e-9, abs_tol=1e-9)


def test_gltf_export_normalizes_and_restores_non_meter_scene(tmp_path) -> None:
    root_obj = MagicMock()
    root_obj.parent = None
    root_obj.location = (100.0, 200.0, 50.0)
    root_obj.scale = (1.0, 1.0, 1.0)

    child_obj = MagicMock()
    child_obj.parent = root_obj
    child_obj.location = (10.0, 0.0, 0.0)
    child_obj.scale = (1.0, 1.0, 1.0)

    att_node = MagicMock()
    att_node.parent = None
    att_node.location = (0.0, 50.0, 0.0)
    att_node.scale = (1.0, 1.0, 1.0)

    observed_during_export: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {}

    def fake_gltf_export(**kwargs):
        observed_during_export["root"] = (tuple(root_obj.location), tuple(root_obj.scale))
        observed_during_export["child"] = (tuple(child_obj.location), tuple(child_obj.scale))
        observed_during_export["att"] = (tuple(att_node.location), tuple(att_node.scale))

    mock_bpy = MagicMock()
    mock_bpy.ops.export_scene.gltf.side_effect = fake_gltf_export

    mock_vl = MagicMock()
    mock_context = SimpleNamespace(
        scene=SimpleNamespace(unit_settings=SimpleNamespace(scale_length=0.01)),
        view_layer=mock_vl,
    )

    with patch("exporters.msfs_export.bpy", mock_bpy):
        err = MSFSExporter._export_single_lod_tier_gltf(
            context=mock_context,  # type: ignore[arg-type]
            tier_idx=0,
            tier_objs=[root_obj, child_obj],
            attachment_nodes=[att_node],
            export_dir=str(tmp_path),
            clean_name="TestAsset",
            is_skeletal=False,
        )

    assert err is None
    assert observed_during_export["root"][0] == pytest.approx((1.0, 2.0, 0.5))
    assert observed_during_export["root"][1] == pytest.approx((0.01, 0.01, 0.01))
    assert observed_during_export["child"][0] == pytest.approx((10.0, 0.0, 0.0))
    assert observed_during_export["child"][1] == pytest.approx((1.0, 1.0, 1.0))
    assert observed_during_export["att"][0] == pytest.approx((0.0, 0.5, 0.0))
    assert observed_during_export["att"][1] == pytest.approx((0.01, 0.01, 0.01))

    # Original transforms must be restored in finally
    assert tuple(root_obj.location) == pytest.approx((100.0, 200.0, 50.0))
    assert tuple(root_obj.scale) == pytest.approx((1.0, 1.0, 1.0))
    assert tuple(att_node.location) == pytest.approx((0.0, 50.0, 0.0))
    assert tuple(att_node.scale) == pytest.approx((1.0, 1.0, 1.0))
    assert mock_vl.update.call_count == 2


def test_gltf_export_restores_transforms_on_failure(tmp_path) -> None:
    root_obj = MagicMock()
    root_obj.parent = None
    root_obj.location = (1000.0, 0.0, 0.0)
    root_obj.scale = (2.0, 2.0, 2.0)

    mock_bpy = MagicMock()
    mock_bpy.ops.export_scene.gltf.side_effect = RuntimeError("glTF export crashed")
    mock_vl = MagicMock()
    mock_context = SimpleNamespace(
        scene=SimpleNamespace(unit_settings=SimpleNamespace(scale_length=0.001)),
        view_layer=mock_vl,
    )

    with patch("exporters.msfs_export.bpy", mock_bpy):
        err = MSFSExporter._export_single_lod_tier_gltf(
            context=mock_context,  # type: ignore[arg-type]
            tier_idx=0,
            tier_objs=[root_obj],
            attachment_nodes=[],
            export_dir=str(tmp_path),
            clean_name="TestAsset",
            is_skeletal=False,
        )

    assert err is not None
    assert "glTF export crashed" in err
    assert tuple(root_obj.location) == pytest.approx((1000.0, 0.0, 0.0))
    assert tuple(root_obj.scale) == pytest.approx((2.0, 2.0, 2.0))
    assert mock_vl.update.call_count == 2


def test_get_parent_world_scale() -> None:
    assert get_parent_world_scale(None) == (1.0, 1.0, 1.0)
    assert get_parent_world_scale(MagicMock()) == (1.0, 1.0, 1.0)  # type: ignore[arg-type]

    scaled_parent = SimpleNamespace(matrix_world=SimpleNamespace(to_scale=lambda: (100.0, 100.0, 100.0)))
    assert get_parent_world_scale(scaled_parent) == (100.0, 100.0, 100.0)  # type: ignore[arg-type]

    fallback_scale_parent = SimpleNamespace(matrix_world=None, scale=(10.0, -20.0, 0.0))
    assert get_parent_world_scale(fallback_scale_parent) == (10.0, 20.0, 1.0)  # type: ignore[arg-type]


def test_gltf_export_normalizes_external_armature_parent_root(tmp_path) -> None:
    armature_obj = SimpleNamespace(parent=None, location=(500.0, 0.0, 0.0), scale=(1.0, 1.0, 1.0))
    mesh_obj = MagicMock()
    mesh_obj.parent = armature_obj
    mesh_obj.location = (0.0, 10.0, 0.0)
    mesh_obj.scale = (1.0, 1.0, 1.0)

    observed_armature: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
    observed_mesh: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []

    def fake_gltf_export(**kwargs):
        observed_armature.append((tuple(armature_obj.location), tuple(armature_obj.scale)))
        observed_mesh.append((tuple(mesh_obj.location), tuple(mesh_obj.scale)))

    mock_bpy = MagicMock()
    mock_bpy.ops.export_scene.gltf.side_effect = fake_gltf_export
    mock_vl = MagicMock()
    mock_context = SimpleNamespace(
        scene=SimpleNamespace(unit_settings=SimpleNamespace(scale_length=0.01)),
        view_layer=mock_vl,
    )

    with patch("exporters.msfs_export.bpy", mock_bpy):
        err = MSFSExporter._export_single_lod_tier_gltf(
            context=mock_context,  # type: ignore[arg-type]
            tier_idx=0,
            tier_objs=[mesh_obj],
            attachment_nodes=[],
            export_dir=str(tmp_path),
            clean_name="SkelAsset",
            is_skeletal=True,
            armature_obj=armature_obj,  # type: ignore[arg-type]
        )

    assert err is None
    assert observed_armature == [((5.0, 0.0, 0.0), (0.01, 0.01, 0.01))]
    assert observed_mesh == [((0.0, 10.0, 0.0), (1.0, 1.0, 1.0))]
    assert armature_obj.location == pytest.approx((500.0, 0.0, 0.0))
    assert armature_obj.scale == pytest.approx((1.0, 1.0, 1.0))


def test_gltf_export_per_object_rollback_resilience(tmp_path) -> None:
    class _BrokenOnRestoreObj:
        def __init__(self) -> None:
            self.parent = None
            self.scale = (1.0, 1.0, 1.0)
            self._loc = (100.0, 0.0, 0.0)
            self._writes = 0

        def select_set(self, state: bool) -> None:
            _ = state

        @property
        def location(self):
            return self._loc

        @location.setter
        def location(self, val):
            self._writes += 1
            if self._writes >= 2:
                raise ReferenceError("StructRNA removed")
            self._loc = val

    broken_obj = _BrokenOnRestoreObj()
    healthy_obj = SimpleNamespace(
        parent=None, location=(200.0, 0.0, 0.0), scale=(1.0, 1.0, 1.0), select_set=lambda _s: None
    )

    mock_bpy = MagicMock()
    mock_vl = MagicMock()
    mock_context = SimpleNamespace(
        scene=SimpleNamespace(unit_settings=SimpleNamespace(scale_length=0.01)),
        view_layer=mock_vl,
    )
    warnings: list[str] = []

    with patch("exporters.msfs_export.bpy", mock_bpy):
        err = MSFSExporter._export_single_lod_tier_gltf(
            context=mock_context,  # type: ignore[arg-type]
            tier_idx=0,
            tier_objs=[broken_obj, healthy_obj],  # type: ignore[list-item]
            attachment_nodes=[],
            export_dir=str(tmp_path),
            clean_name="RollbackResilience",
            is_skeletal=False,
            warnings=warnings,
        )

    assert err is None
    assert len(warnings) == 1
    assert "StructRNA removed" in warnings[0]
    assert healthy_obj.location == pytest.approx((200.0, 0.0, 0.0))
    assert healthy_obj.scale == pytest.approx((1.0, 1.0, 1.0))


def test_core_exports_and_exception_hierarchy() -> None:
    import core
    import core.exceptions as exc_mod

    assert set(core.__all__) == set(exc_mod.__all__)
    for sym in exc_mod.__all__:
        cls = getattr(exc_mod, sym)
        assert getattr(core, sym) is cls
        assert issubclass(cls, exc_mod.OmniMeshError)
    assert issubclass(exc_mod.DependencyInjectionError, ValueError)


@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), -float("inf"), True, False, "1.0"])
def test_units_strict_finite_and_sequence_validation(bad_val: object) -> None:
    with pytest.raises(ValueError):
        is_non_meter_scene(bad_val)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        bu_to_meters(bad_val, 1.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        meters_to_bu(bad_val, 1.0)  # type: ignore[arg-type]

    for bad_scale in (0.0, -0.5, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            is_non_meter_scene(bad_scale)

    for bad_seq in ("123", b"123", (1.0, 2.0, 3.0, 4.0), (1.0, float("nan"), 0.0), (True, 1.0, 1.0)):
        with pytest.raises(ValueError):
            vec_bu_to_meters(bad_seq, 0.01)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            vec_meters_to_bu(bad_seq, 0.01)  # type: ignore[arg-type]

    class _RemovedScene:
        @property
        def unit_settings(self):
            raise ReferenceError("Scene removed")

    assert get_scene_unit_scale(_RemovedScene()) == 1.0  # type: ignore[arg-type]

    class _RemovedParent:
        @property
        def matrix_world(self):
            raise ReferenceError("Object removed")

        @property
        def scale(self):
            raise ReferenceError("Object removed")

    assert get_parent_world_scale(_RemovedParent()) == (1.0, 1.0, 1.0)  # type: ignore[arg-type]
    nan_parent = SimpleNamespace(matrix_world=None, scale=(float("nan"), True, 2.0))
    assert get_parent_world_scale(nan_parent) == (1.0, 1.0, 1.0)  # type: ignore[arg-type]
    short_parent = SimpleNamespace(matrix_world=None, scale=(2.0, 3.0))
    assert get_parent_world_scale(short_parent) == (1.0, 1.0, 1.0)  # type: ignore[arg-type]
