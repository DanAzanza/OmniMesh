"""
Unit tests for OmniMesh Mesh Sanitizer & 3-Tier Topology Repair Engine.
"""

from __future__ import annotations
from typing import TYPE_CHECKING as _TC, Any as _Any

if _TC:
    _MockBase: type[_Any] = object
else:
    _MockBase = object

from unittest.mock import MagicMock
import pytest

from core.compat import Vector
from core.exceptions import TopologyError
from core.sanitizer import MeshSanitizer, SanitizeOptions
from core.topology_repair import TopologyRepairEngine, TopologyRepairOptions


from tests.conftest import MockEdge, MockFace, MockUVLoop, MockVert

MockSanitizerVert = MockVert
MockSanitizerEdge = MockEdge
MockSanitizerUVLoop = MockUVLoop
MockSanitizerFace = MockFace


def test_tier0_pure_hygiene_null():
    stats = MeshSanitizer.execute_tier0_pure_hygiene(None)
    assert stats == {
        "zero_faces": 0,
        "zero_edges": 0,
        "wire_edges": 0,
        "loose_verts": 0,
        "duplicate_faces": 0,
    }


def test_merge_doubles_boundary_safe_null():
    assert MeshSanitizer.merge_doubles_boundary_safe(None) == 0
    assert MeshSanitizer.merge_doubles_boundary_safe(None, dist=0.0) == 0


def test_split_bowtie_vertices_null():
    assert TopologyRepairEngine.split_bowtie_vertices(None) == 0


def test_split_non_manifold_edges_null():
    assert TopologyRepairEngine.split_non_manifold_edges(None) == 0


def test_fill_small_boundary_holes_null():
    assert TopologyRepairEngine.fill_small_boundary_holes(None, max_edges=4) == 0
    assert TopologyRepairEngine.fill_small_boundary_holes(None, max_edges=2) == 0


def test_cull_subpixel_islands_null():
    assert TopologyRepairEngine.cull_subpixel_islands(None, 0.1) == 0
    assert TopologyRepairEngine.cull_subpixel_islands(None, 0.0) == 0


def test_tier1_topological_repair_null():
    stats = TopologyRepairEngine.execute_tier1_topological_repair(
        None,
        options=TopologyRepairOptions(
            enable_weld=True,
            enable_split_non_manifold=True,
            enable_fill_holes=True,
            enable_triangulate_ngons=True,
            enable_cull_micro_islands=True,
        ),
    )
    assert stats == {
        "welded_verts": 0,
        "split_bowties": 0,
        "split_non_manifold_edges": 0,
        "filled_holes": 0,
        "triangulated_ngons": 0,
        "culled_islands": 0,
    }


def test_tier2_pipeline_guards_null():
    stats_manifold = MeshSanitizer.execute_tier2_pipeline_guards(None, normal_recalc_policy="MANIFOLD_ONLY")
    assert stats_manifold == {"recalculated_normals": False}

    stats_force = MeshSanitizer.execute_tier2_pipeline_guards(None, normal_recalc_policy="FORCE_ALL")
    assert stats_force == {"recalculated_normals": False}

    stats_off = MeshSanitizer.execute_tier2_pipeline_guards(None, normal_recalc_policy="OFF")
    assert stats_off == {"recalculated_normals": False}


def test_sanitize_mesh_full_null():
    assert MeshSanitizer.sanitize_mesh_full(None, options=SanitizeOptions(epsilon_merge=1e-5, w_crit=0.01)) == {}


def test_fallback_vector_operations():
    v1 = Vector((1.0, 2.0, 3.0))
    v2 = Vector((4.0, 5.0, 6.0))
    assert v1.x == 1.0
    assert v1.y == 2.0
    assert v1.z == 3.0
    assert v1.dot(v2) == 1.0 * 4.0 + 2.0 * 5.0 + 3.0 * 6.0
    diff = v2 - v1
    assert diff.x == 3.0
    assert diff.y == 3.0
    assert diff.z == 3.0
    assert pytest.approx(diff.length) == (3.0**2 + 3.0**2 + 3.0**2) ** 0.5


def test_purge_duplicate_faces_empty_and_null():
    assert MeshSanitizer._purge_duplicate_faces(None) == 0
    mock_bm = MagicMock()
    mock_bm.faces = []
    assert MeshSanitizer._purge_duplicate_faces(mock_bm) == 0


def test_split_non_manifold_edges_raises_topology_error_on_corrupted_rollback():
    from core.exceptions import TopologyError
    from core.topology_repair import TopologyRepairEngine

    mock_bm = MagicMock()
    mock_edge = MagicMock()
    mock_edge.is_valid = True
    v1, v2 = MagicMock(), MagicMock()
    v1.co = Vector((0, 0, 0))
    v2.co = Vector((1, 0, 0))
    mock_edge.verts = (v1, v2)

    face1, face2, face3 = MagicMock(), MagicMock(), MagicMock()
    for f in (face1, face2, face3):
        f.is_valid = True
        f.verts = [v1, v2, MagicMock()]
        f.loops = []
        f.material_index = 0
        f.smooth = True

    mock_edge.link_faces = [face1, face2, face3]
    mock_edges = MagicMock()
    mock_edges.__iter__.return_value = [mock_edge]
    mock_bm.edges = mock_edges

    mock_bm.faces.new.side_effect = RuntimeError("BMesh internal failure")

    with pytest.raises(TopologyError, match="Catastrophic topology corruption"):
        TopologyRepairEngine.split_non_manifold_edges(mock_bm)


def test_split_non_manifold_edges_rollback_recovery_succeeds():
    from core.topology_repair import TopologyRepairEngine

    mock_bm = MagicMock()
    mock_edge = MagicMock()
    mock_edge.is_valid = True
    v1, v2 = MagicMock(), MagicMock()
    v1.co = Vector((0, 0, 0))
    v2.co = Vector((1, 0, 0))
    mock_edge.verts = (v1, v2)

    face1, face2, face3 = MagicMock(), MagicMock(), MagicMock()
    for f in (face1, face2, face3):
        f.is_valid = True
        f.verts = [v1, v2, MagicMock()]
        f.loops = []
        f.material_index = 0
        f.smooth = True

    mock_edge.link_faces = [face1, face2, face3]
    mock_edges = MagicMock()
    mock_edges.__iter__.return_value = [mock_edge]
    mock_bm.edges = mock_edges

    restored_face = MagicMock()
    mock_bm.faces.new.side_effect = [RuntimeError("New face failed"), restored_face]

    splits = TopologyRepairEngine.split_non_manifold_edges(mock_bm)
    assert splits == 0
    assert mock_bm.faces.new.call_count == 2


def test_remap_fan_raises_topology_error_on_corrupted_rollback():
    from core.exceptions import TopologyError
    from core.topology_repair import _remap_fan_to_new_vertex

    mock_bm = MagicMock()
    mock_face = MagicMock()
    mock_face.is_valid = True
    v_orig = MagicMock()
    mock_face.verts = [v_orig, MagicMock(), MagicMock()]
    mock_face.loops = []

    v_new = MagicMock()
    mock_bm.faces.new.side_effect = RuntimeError("BMesh geometry creation error")

    with pytest.raises(TopologyError, match="Catastrophic topology corruption"):
        _remap_fan_to_new_vertex(mock_bm, [mock_face], v_orig, v_new, [])


def test_sanitizer_fail_fast_raises_topology_error_on_bmesh_failures():
    from unittest.mock import patch
    from core.exceptions import TopologyError

    mock_bm = MagicMock()
    mock_bm.faces = MagicMock()
    mock_bm.faces.__len__.return_value = 1
    mock_bm.faces.ensure_lookup_table.side_effect = RuntimeError("corrupt bmesh")

    mock_bmesh = MagicMock()
    with patch("core.sanitizer.bmesh", mock_bmesh):
        with pytest.raises(TopologyError):
            MeshSanitizer._purge_duplicate_faces(mock_bm)
        with pytest.raises(TopologyError):
            MeshSanitizer.execute_tier0_pure_hygiene(mock_bm)
        with pytest.raises(TopologyError):
            MeshSanitizer.execute_tier2_pipeline_guards(mock_bm)

        mock_bm_weld = MagicMock()
        mock_bm_weld.verts = [MagicMock(), MagicMock()]
        mock_bm_weld.verts = MagicMock()
        mock_bm_weld.verts.__len__.return_value = 2
        mock_bmesh.ops.remove_doubles.side_effect = RuntimeError("remove_doubles failed")
        with pytest.raises(TopologyError):
            MeshSanitizer.merge_doubles_boundary_safe(mock_bm_weld, dist=0.01)

        mock_bm_t2 = MagicMock()
        mock_bm_t2.faces = [MagicMock()]
        mock_bm_t2.faces = MagicMock()
        mock_bm_t2.faces.__len__.return_value = 1
        mock_bm_t2.faces.__iter__.return_value = []
        mock_bmesh.ops.recalc_face_normals.side_effect = RuntimeError("recalc failed")
        with pytest.raises(TopologyError):
            MeshSanitizer.execute_tier2_pipeline_guards(mock_bm_t2, normal_recalc_policy="FORCE_ALL")


def test_tier2_invalid_policy_raises_value_error():
    with pytest.raises(ValueError, match="Invalid normal_recalc_policy"):
        MeshSanitizer.execute_tier2_pipeline_guards(None, normal_recalc_policy="INVALID_POLICY")


def test_tier0_rejects_non_finite_or_negative_thresholds():
    from unittest.mock import patch

    mock_bm = MagicMock()
    with patch("core.sanitizer.bmesh", MagicMock()):
        for bad in (float("nan"), float("inf"), -1e-4):
            with pytest.raises(TopologyError, match="Invalid min_edge_length"):
                MeshSanitizer.execute_tier0_pure_hygiene(mock_bm, min_edge_length=bad)
            with pytest.raises(TopologyError, match="Invalid min_face_area"):
                MeshSanitizer.execute_tier0_pure_hygiene(mock_bm, min_face_area=bad)


def test_merge_doubles_boundary_safe_boundaries():
    from unittest.mock import patch

    mock_bm = MagicMock()
    mock_bm.verts = MagicMock()
    mock_bm.verts.__len__.return_value = 2
    with patch("core.sanitizer.bmesh", MagicMock()) as mock_bmesh:
        assert MeshSanitizer.merge_doubles_boundary_safe(mock_bm, dist=float("nan")) == 0
        assert MeshSanitizer.merge_doubles_boundary_safe(mock_bm, dist=float("inf")) == 0
        assert MeshSanitizer.merge_doubles_boundary_safe(mock_bm, dist=-0.01) == 0
        assert MeshSanitizer.merge_doubles_boundary_safe(mock_bm, dist=5e-9) == 0
        mock_bmesh.ops.remove_doubles.assert_not_called()

        mock_bm_single = MagicMock()
        mock_bm_single.verts = MagicMock()
        mock_bm_single.verts.__len__.return_value = 1
        assert MeshSanitizer.merge_doubles_boundary_safe(mock_bm_single, dist=0.01) == 0
        mock_bmesh.ops.remove_doubles.assert_not_called()
