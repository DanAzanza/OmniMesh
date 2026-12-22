"""Pure-Python geometry/collision math, null-safety guards, and headless UI draw tests.

Real Blender BMesh, modifier, LOD generation, and collision operator contracts
live in `tests/in_blender/test_*_contracts_pipeline.py`.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from core.collision import CollisionManager
from core.collision_decomposer import CollisionDecomposer
from core.decimator import MeshDecimator
from core.exceptions import DependencyInjectionError, TopologyError
from core.sanitizer import MeshSanitizer, _collect_duplicate_faces_in_group
from core.topology_repair import TopologyRepairEngine
import ui.panel as panel_mod
import ui.properties.callbacks as cb_mod


def test_pca_splitting_plane_basic_and_edge_cases() -> None:
    coords = np.array(
        [
            [-5.0, -1.0, -1.0],
            [5.0, -1.0, -1.0],
            [-5.0, 1.0, -1.0],
            [5.0, 1.0, -1.0],
            [-5.0, -1.0, 1.0],
            [5.0, -1.0, 1.0],
            [-5.0, 1.0, 1.0],
            [5.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    centroid, normal = CollisionDecomposer.compute_pca_splitting_plane(coords)
    assert math.isclose(centroid.x, 0.0, abs_tol=1e-3)
    assert math.isclose(centroid.y, 0.0, abs_tol=1e-3)
    assert math.isclose(centroid.z, 0.0, abs_tol=1e-3)
    assert math.isclose(normal.length, 1.0, rel_tol=1e-3)
    assert abs(normal.x) > 0.9

    c_empty, n_empty = CollisionDecomposer.compute_pca_splitting_plane(np.zeros((0, 3)))
    assert c_empty.length == 0.0
    assert math.isclose(n_empty.length, 1.0, rel_tol=1e-3)

    c_one, n_one = CollisionDecomposer.compute_pca_splitting_plane(np.array([[1.0, 2.0, 3.0]]))
    assert (c_one.x, c_one.y, c_one.z) == pytest.approx((1.0, 2.0, 3.0))
    assert math.isclose(n_one.length, 1.0, rel_tol=1e-3)


def test_collision_pure_helpers_and_null_guards() -> None:
    assert CollisionDecomposer.measure_hull_concavity(None, None) == 0.0
    assert CollisionDecomposer.harden_convex_hull(None, 32) is False
    assert CollisionDecomposer.decompose_mesh_to_hulls(None, 4) == []

    assert CollisionManager.map_collider_name_for_engine("FighterJet", 1, "UE5") == "UCX_FighterJet_01"
    assert CollisionManager.map_collider_name_for_engine("FighterJet", 12, "UE5") == "UCX_FighterJet_12"
    assert CollisionManager.map_collider_name_for_engine("FighterJet", 1, "UNITY_6") == "FighterJet_Collider_01"
    assert CollisionManager.map_collider_name_for_engine("FighterJet", 1, "MSFS_2024") == "FighterJet_Collider_01"

    assert CollisionManager._allocate_hull_budgets([10.0, 2.0, 1.0], hull_count=6) == [3, 2, 1]
    assert CollisionManager._allocate_hull_budgets([100.0, 1.0, 1.0], hull_count=6) == [4, 1, 1]
    even = CollisionManager._allocate_hull_budgets([0.0, 0.0, 0.0], hull_count=5)
    assert sum(even) == 5 and all(b >= 1 for b in even)
    assert CollisionManager._allocate_hull_budgets([10.0, 5.0, 1.0], hull_count=2) == [1, 1, 1]
    assert CollisionManager._allocate_hull_budgets([], hull_count=4) == []

    obj = MagicMock()
    obj.type = "MESH"
    obj.data.polygons = [MagicMock(area=2.0)]
    obj.matrix_world.to_scale.return_value = (2.0, 2.0, 2.0)
    assert math.isclose(CollisionManager._get_world_area(obj), 8.0, rel_tol=1e-6)

    obj_no_data = MagicMock()
    obj_no_data.type = "MESH"
    obj_no_data.data = None
    assert CollisionManager._get_world_area(obj_no_data) == 0.0

    with pytest.raises((DependencyInjectionError, ValueError)):
        CollisionManager.generate_colliders_for_objects([], "Test", blend_data=None)  # type: ignore[arg-type]

    mock_bdata = MagicMock()
    mock_bdata.collections.get.return_value = None
    mock_bdata.objects = []
    assert CollisionManager.generate_colliders_for_objects([], "Test", blend_data=mock_bdata) == []
    assert CollisionManager.remove_colliders_for_objects([], "Test", blend_data=mock_bdata) == 0


def test_geometry_null_and_empty_guards() -> None:
    assert MeshDecimator.tag_boundaries_and_uv_seams(None) == set()
    assert MeshDecimator.tag_boundaries_and_uv_seams(MagicMock(verts=None)) == set()
    assert MeshDecimator.apply_planar_limited_dissolve(None, 0.0) is None
    assert MeshDecimator.apply_planar_limited_dissolve(None, 0.5) is None
    MeshDecimator.inject_curvature_weights(None, None, set())
    MeshDecimator.execute_decimate_qem(None, 0.5)
    MeshDecimator.reset_shape_keys_to_basis(None)

    assert TopologyRepairEngine.split_bowtie_vertices(None) == 0
    assert TopologyRepairEngine.split_non_manifold_edges(None) == 0
    assert TopologyRepairEngine.fill_small_boundary_holes(None) == 0
    assert TopologyRepairEngine.cull_subpixel_islands(None, w_crit=0.05) == 0
    assert TopologyRepairEngine.execute_tier1_topological_repair(None) == {
        "welded_verts": 0,
        "split_bowties": 0,
        "split_non_manifold_edges": 0,
        "filled_holes": 0,
        "culled_islands": 0,
        "triangulated_ngons": 0,
    }

    assert MeshSanitizer._purge_duplicate_faces(None) == 0
    assert MeshSanitizer.sanitize_mesh_full(None) == {}


def test_sanitizer_duplicate_face_collinearity_logic() -> None:
    """Pure-Python check for collinear duplicate detection, flipped-card preservation, and malformed normals."""
    f_keep = SimpleNamespace(normal=(0.0, 0.0, 5.0))
    f_dup1 = SimpleNamespace(normal=(0.0, 0.0, 2.0))
    f_dup2 = SimpleNamespace(normal=(0.0, 0.0, 10.0))
    f_opp = SimpleNamespace(normal=(0.0, 0.0, -1.0))
    f_zero = SimpleNamespace(normal=(0.0, 0.0, 0.0))

    dups = _collect_duplicate_faces_in_group([f_keep, f_dup1, f_dup2, f_opp, f_zero])  # type: ignore[arg-type]
    assert dups == [f_dup1, f_dup2]

    f_bad = SimpleNamespace(normal=None)
    with pytest.raises(TopologyError, match="Duplicate face normal comparison failed"):
        _collect_duplicate_faces_in_group([f_keep, f_bad])  # type: ignore[arg-type]


def test_draw_lod_card_and_simple_ratios_ui_layout(monkeypatch: pytest.MonkeyPatch) -> None:
    """Headless UI draw() contract check (Tier-3 exception: GUI layout draw)."""
    tiers = [
        SimpleNamespace(target_tris_pct=100.0, screen_size_pct=100.0, target_tris=1000, is_impostor=False),
        SimpleNamespace(target_tris_pct=50.0, screen_size_pct=50.0, target_tris=500, is_impostor=False),
        SimpleNamespace(target_tris_pct=25.0, screen_size_pct=25.0, target_tris=250, is_impostor=False),
        SimpleNamespace(target_tris_pct=1.0, screen_size_pct=2.0, target_tris=10, is_impostor=True),
    ]
    cb_mod.apply_simple_ratios_to_tiers(tiers, 0.25, 0.50, base_tris=1000)
    assert (tiers[0].target_tris_pct, tiers[0].screen_size_pct) == (100.0, 100.0)
    assert (tiers[1].target_tris_pct, tiers[1].screen_size_pct) == (25.0, 50.0)
    assert (tiers[2].target_tris_pct, tiers[2].screen_size_pct) == (6.25, 25.0)
    assert (tiers[3].target_tris_pct, tiers[3].screen_size_pct) == (1.0, 2.0)

    cb_mod.apply_simple_ratios_to_tiers(tiers[:2], 0.01, 2.0, base_tris=1000)
    assert (tiers[1].target_tris_pct, tiers[1].screen_size_pct) == (10.0, 95.0)

    monkeypatch.setattr(panel_mod, "bpy", MagicMock())
    mock_box = MagicMock()
    mock_card = MagicMock()
    mock_row = MagicMock()
    mock_box.box.return_value = mock_card
    mock_card.row.return_value = mock_row
    mock_row.row.return_value = mock_row

    tier1 = MagicMock(
        actual_tris=420,
        mat_slots_count=2,
        is_impostor=False,
        is_soloed=False,
        target_tris_pct=50.0,
        screen_size_pct=40.0,
        distance_m=12.5,
    )
    tier1.name = "LOD1"
    panel_mod._draw_lod_card(mock_box, tier1, 1, 1000, 3, 2)
    labels = [c.kwargs.get("text", "") for c in mock_row.label.call_args_list]
    assert "LOD1" in labels and "Materials: 2" in labels
    prop_texts = [c.kwargs.get("text", "") for c in mock_row.prop.call_args_list]
    assert "Tris (420 / ~500)" in prop_texts and "Screen Size (12.5m)" in prop_texts
    assert not any("%" in t for t in prop_texts)

    mock_row.reset_mock()
    tier_new = MagicMock(
        actual_tris=0,
        mat_slots_count=0,
        is_impostor=False,
        is_soloed=False,
        target_tris_pct=25.0,
        screen_size_pct=50.0,
        distance_m=10.0,
    )
    tier_new.name = "LOD1"
    panel_mod._draw_lod_card(mock_box, tier_new, 1, 1000, 2, 2, simple_mode=True)
    new_labels = [c.kwargs.get("text", "") for c in mock_row.label.call_args_list]
    assert "New" in new_labels
    assert "Materials: TBD" in new_labels
    assert "Tris: ~250" in new_labels
    assert "Screen Size: 50% (10.0m)" in new_labels
    assert mock_row.prop.call_count == 0
