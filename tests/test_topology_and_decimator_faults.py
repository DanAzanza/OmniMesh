"""Deterministic fault-injection tests for TopologyRepairEngine, MeshDecimator & LOD rollback."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from core.decimator import MeshDecimator
from core.exceptions import DecimationError, TopologyError
from core.lod_generator import generate_all_lods
from core.topology_repair import (
    TopologyRepairEngine,
    TopologyRepairOptions,
    _remap_fan_to_new_vertex,
)
from tests.conftest import MockBlendData


class _MockSeq(list[Any]):
    def ensure_lookup_table(self) -> None:
        pass

    def index_update(self) -> None:
        pass

    def remove(self, item: Any) -> None:
        if item in self:
            super().remove(item)


class _MockLoop:
    def __init__(self, vert: Any) -> None:
        self.vert = vert
        self._layers: dict[Any, Any] = {}

    def __getitem__(self, lay: Any) -> Any:
        return self._layers[lay]


class _MockVert:
    def __init__(self, co: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> None:
        self.co = co
        self.is_valid = True
        self.link_faces: list[Any] = []
        self.link_edges: list[Any] = []
        self._layers: dict[Any, Any] = {}

    def __getitem__(self, lay: Any) -> Any:
        return self._layers[lay]


class _MockEdge:
    def __init__(self, v1: _MockVert, v2: _MockVert, *, is_boundary: bool = False) -> None:
        self.verts = (v1, v2)
        self.is_valid = True
        self.is_boundary = is_boundary
        self.link_faces: list[Any] = []


class _MockFace:
    def __init__(self, verts: list[_MockVert], edges: list[_MockEdge] | None = None) -> None:
        self.verts = verts
        self.edges = list(edges or [])
        self.loops = [_MockLoop(v) for v in verts]
        self.is_valid = True
        self.material_index = 0
        self.smooth = True
        for v in verts:
            v.link_faces.append(self)
        for e in self.edges:
            e.link_faces.append(self)


class _MockBMesh:
    def __init__(self) -> None:
        self.verts = _MockSeq()
        self.edges = _MockSeq()
        self.faces = _MockSeq()
        self.verts.layers = MagicMock()  # type: ignore[attr-defined]
        self.verts.layers.deform.active = None  # type: ignore[attr-defined]
        self.loops = MagicMock()
        self.loops.layers.uv.values.return_value = []


def test_topology_lookup_table_init_failures_raise() -> None:
    for attr_name, fn, expected_match in (
        ("edges", TopologyRepairEngine.split_non_manifold_edges, "split_non_manifold_edges"),
        ("edges", TopologyRepairEngine.fill_small_boundary_holes, "fill_small_boundary_holes"),
        ("faces", lambda bm: TopologyRepairEngine.cull_subpixel_islands(bm, w_crit=0.05), "cull_subpixel_islands"),
    ):
        bm = _MockBMesh()
        seq = getattr(bm, attr_name)
        seq.ensure_lookup_table = MagicMock(side_effect=RuntimeError("Corrupt table"))
        with patch("core.topology_repair.bmesh", MagicMock()):
            with pytest.raises(TopologyError, match=expected_match):
                fn(bm)  # type: ignore[arg-type]


def test_topology_operation_failures_raise() -> None:
    # holes_fill failure
    bm_h = _MockBMesh()
    bm_h.edges.append(_MockEdge(_MockVert(), _MockVert(), is_boundary=True))
    m_bm = MagicMock()
    m_bm.ops.holes_fill.side_effect = RuntimeError("holes_fill internal error")
    with patch("core.topology_repair.bmesh", m_bm):
        with pytest.raises(TopologyError, match="Failed filling small boundary holes"):
            TopologyRepairEngine.fill_small_boundary_holes(bm_h, max_edges=4)  # type: ignore[arg-type]

    # cull delete failure
    bm_c = _MockBMesh()
    f_tiny = _MockFace([_MockVert((0.0, 0.0, 0.0)), _MockVert((0.001, 0.0, 0.0)), _MockVert((0.0, 0.001, 0.0))])
    f_big = _MockFace([_MockVert((10.0, 0.0, 0.0)), _MockVert((20.0, 0.0, 0.0)), _MockVert((10.0, 20.0, 0.0))])
    bm_c.faces.extend([f_tiny, f_big])
    m_del = MagicMock()
    m_del.ops.delete.side_effect = RuntimeError("Delete failed")
    with patch("core.topology_repair.bmesh", m_del):
        with pytest.raises(TopologyError, match="Failed deleting culled island faces"):
            TopologyRepairEngine.cull_subpixel_islands(bm_c, w_crit=0.05)  # type: ignore[arg-type]

    # triangulate failure
    bm_t = _MockBMesh()
    bm_t.faces.append(_MockFace([_MockVert() for _ in range(5)]))
    m_tri = MagicMock()
    m_tri.ops.triangulate.side_effect = RuntimeError("Triangulation error")
    with patch("core.topology_repair.bmesh", m_tri):
        with pytest.raises(TopologyError, match="Failed triangulating N-gons"):
            TopologyRepairEngine.execute_tier1_topological_repair(
                bm_t,  # type: ignore[arg-type]
                options=TopologyRepairOptions(enable_triangulate_ngons=True),
            )


def test_remap_fan_rollback_and_catastrophic_error_and_corrupt_deform() -> None:
    bm = _MockBMesh()
    v_old, v1, v2, v_new = _MockVert(), _MockVert((1.0, 0.0, 0.0)), _MockVert((0.0, 1.0, 0.0)), _MockVert()
    face = _MockFace([v_old, v1, v2])
    bm.faces.append(face)

    # First call fails, rollback succeeds
    bm.faces.new = MagicMock(side_effect=[ValueError("Invalid face"), _MockFace([v_old, v1, v2])])  # type: ignore[attr-defined]
    assert _remap_fan_to_new_vertex(bm, [face], v_old, v_new, []) == 0  # type: ignore[arg-type]

    # Both fail -> catastrophic TopologyError
    bm.faces.new = MagicMock(side_effect=[ValueError("Fail 1"), ValueError("Fail 2")])  # type: ignore[attr-defined]
    with pytest.raises(TopologyError, match="Catastrophic topology corruption"):
        _remap_fan_to_new_vertex(bm, [face], v_old, v_new, [])  # type: ignore[arg-type]

    # Corrupt deform layer KeyError during bowtie split
    class _BrokenVert(_MockVert):
        def __getitem__(self, lay: Any) -> Any:
            raise KeyError("corrupt deform layer")

    bm_err = _MockBMesh()
    bm_err.verts.layers.deform.active = "deform"  # type: ignore[attr-defined]
    v_bad = _BrokenVert()
    bm_err.verts.append(v_bad)
    _MockFace([v_bad, _MockVert(), _MockVert()], [_MockEdge(v_bad, _MockVert()), _MockEdge(v_bad, _MockVert())])
    _MockFace([v_bad, _MockVert(), _MockVert()], [_MockEdge(v_bad, _MockVert()), _MockEdge(v_bad, _MockVert())])
    with pytest.raises(TopologyError, match="Failed reading deform weights"):
        TopologyRepairEngine.split_bowtie_vertices(bm_err)  # type: ignore[arg-type]


def test_decimator_and_lod_generator_fault_injection(monkeypatch: pytest.MonkeyPatch) -> None:
    # Corrupted BMesh raises DecimationError
    bm_bad = MagicMock()
    bm_bad.verts.ensure_lookup_table.side_effect = RuntimeError("Corrupted BMesh state")
    with pytest.raises(DecimationError, match="Corrupted BMesh state"):
        MeshDecimator.tag_boundaries_and_uv_seams(bm_bad)

    # dissolve_limit failure raises DecimationError
    mock_bmesh = MagicMock()
    mock_bmesh.ops.dissolve_limit.side_effect = RuntimeError("BMesh internal dissolve fault")
    monkeypatch.setattr("core.decimator.bmesh", mock_bmesh)
    bm_dis = MagicMock()
    bm_dis.faces.__len__.return_value = 4
    bm_dis.edges.__len__.return_value = 6
    with pytest.raises(DecimationError, match="BMesh internal dissolve fault"):
        MeshDecimator.apply_planar_limited_dissolve(bm_dis, 0.5)

    # modifier_apply failure raises DecimationError and removes broken modifier
    mock_bpy = MagicMock()
    mock_bpy.ops.object.modifier_apply.side_effect = RuntimeError("Context incorrect for modifier apply")
    monkeypatch.setattr("core.decimator.bpy", mock_bpy)
    mock_obj = MagicMock(name="SM_Hero", type="MESH")
    mock_obj.name = "SM_Hero"
    mock_obj.data.users = 1
    mock_mod = MagicMock()
    mock_obj.modifiers.new.return_value = mock_mod
    mock_obj.modifiers.__contains__.return_value = True
    with pytest.raises(DecimationError, match="SM_Hero"):
        MeshDecimator.execute_decimate_qem(mock_obj, 0.5)
    mock_obj.modifiers.remove.assert_called_with(mock_mod)

    # generate_all_lods exception rollback restores armature pose_position
    monkeypatch.setattr("core.lod_generator.bpy", MagicMock())
    monkeypatch.setattr(
        "core.lod_generator.CollectionCloneDAG.wrap_loose_objects_into_root_collection",
        MagicMock(side_effect=RuntimeError("Simulated DAG failure")),
    )
    arm = MagicMock(type="ARMATURE")
    arm.data.pose_position = "POSE"
    broken_obj = MagicMock(type="MESH", data=None, users_collection=[])
    broken_obj.name = "SM_Broken"
    ok, msg = generate_all_lods(
        context=MagicMock(collection=None),
        props=MagicMock(lods=[MagicMock(screen_size_pct=50.0)]),
        mesh_objs=[broken_obj],
        armature_obj=arm,
        blend_data=MockBlendData(),
    )
    assert ok is False and "simulated dag failure" in msg.lower()
    assert arm.data.pose_position == "POSE"
