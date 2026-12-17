"""
Unit tests for OmniMesh Multi-Convex Collision Hull Generator & Physics Decomposition Engine.
"""

from __future__ import annotations

import math
from unittest.mock import MagicMock
import numpy as np

from core.collision import CollisionManager
from core.collision_decomposer import CollisionDecomposer


def test_pca_splitting_plane_basic():
    # Coords forming a symmetric 3D rectangular box elongated along X axis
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

    # Centroid should be exactly (0.0, 0.0, 0.0)
    assert math.isclose(centroid.x, 0.0, abs_tol=1e-3)
    assert math.isclose(centroid.y, 0.0, abs_tol=1e-3)
    assert math.isclose(centroid.z, 0.0, abs_tol=1e-3)

    # Normal should be unit length
    assert math.isclose(normal.length, 1.0, rel_tol=1e-3)
    # Principal axis of variance is X axis -> normal should be parallel to (1, 0, 0)
    assert abs(normal.x) > 0.9


def test_pca_splitting_plane_edge_cases():
    # Empty coords
    c_empty, n_empty = CollisionDecomposer.compute_pca_splitting_plane(np.zeros((0, 3)))
    assert c_empty.length == 0.0
    assert math.isclose(n_empty.length, 1.0, rel_tol=1e-3)

    # Single point
    coords_one = np.array([[1.0, 2.0, 3.0]])
    c_one, n_one = CollisionDecomposer.compute_pca_splitting_plane(coords_one)
    assert math.isclose(c_one.x, 1.0)
    assert math.isclose(c_one.y, 2.0)
    assert math.isclose(c_one.z, 3.0)
    assert math.isclose(n_one.length, 1.0, rel_tol=1e-3)


def test_measure_hull_concavity_null_safety():
    assert CollisionDecomposer.measure_hull_concavity(None, None) == 0.0


def test_harden_convex_hull_null_and_empty():
    assert CollisionDecomposer.harden_convex_hull(None, 32) is False


def test_decompose_mesh_null_safety():
    assert CollisionDecomposer.decompose_mesh_to_hulls(None, 4) == []


def test_map_collider_name_for_engine():
    base = "FighterJet"

    # UE5
    assert CollisionManager.map_collider_name_for_engine(base, 1, "UE5") == "UCX_FighterJet_01"
    assert CollisionManager.map_collider_name_for_engine(base, 12, "UE5") == "UCX_FighterJet_12"

    # Unity 6
    assert CollisionManager.map_collider_name_for_engine(base, 1, "UNITY_6") == "FighterJet_Collider_01"

    # MSFS 2024
    assert CollisionManager.map_collider_name_for_engine(base, 1, "MSFS_2024") == "FighterJet_Collider_01"


def test_collision_manager_null_mesh_objs():
    mock_bdata = MagicMock()
    mock_bdata.collections.get.return_value = None
    mock_bdata.objects = []
    assert CollisionManager.generate_colliders_for_objects([], "Test", blend_data=mock_bdata) == []
    assert CollisionManager.remove_colliders_for_objects([], "Test", blend_data=mock_bdata) == 0


def test_get_lod0_mesh_objects_multi_collection(monkeypatch):
    """Verify get_lod0_mesh_objects gathers all meshes in asset collection even when only one is selected."""
    from unittest.mock import MagicMock
    import ui.utils as ui_utils
    from ui.utils import get_lod0_mesh_objects

    mock_bpy = MagicMock()
    monkeypatch.setattr(ui_utils, "bpy", mock_bpy)

    # Setup collection "SM_Car" with 3 LOD0 parts and 1 collider
    chassis = MagicMock()
    chassis.name = "SM_Car_Chassis"
    chassis.type = "MESH"
    chassis.get.return_value = False

    wheel_fl = MagicMock()
    wheel_fl.name = "SM_Car_Wheel_FL"
    wheel_fl.type = "MESH"
    wheel_fl.get.return_value = False

    wheel_fr = MagicMock()
    wheel_fr.name = "SM_Car_Wheel_FR"
    wheel_fr.type = "MESH"
    wheel_fr.get.return_value = False

    collider = MagicMock()
    collider.name = "SM_Car_Collider_01"
    collider.type = "MESH"
    collider.get.return_value = True  # _is_collider = True

    mock_coll = MagicMock()
    mock_coll.name = "SM_Car"
    mock_coll.objects = [chassis, wheel_fl, wheel_fr, collider]

    mock_bpy.data.collections.get.side_effect = lambda name: mock_coll if name in {"SM_Car", "SM_Car_LOD0"} else None

    # Context has only chassis selected!
    mock_context = MagicMock()
    mock_context.scene.lod_tool.export_base_name = "SM_Car"
    mock_context.active_object = chassis
    mock_context.selected_objects = [chassis]

    results = get_lod0_mesh_objects(mock_context, "SM_Car")

    # All 3 mesh parts must be gathered, and the collider must be excluded!
    assert len(results) == 3
    assert chassis in results
    assert wheel_fl in results
    assert wheel_fr in results
    assert collider not in results


def test_get_lod0_mesh_objects_derivative_lod_resolution(monkeypatch):
    """Verify get_lod0_mesh_objects resolves back to LOD0 when user selects a derivative LOD tier."""
    from unittest.mock import MagicMock
    import ui.utils as ui_utils
    from ui.utils import get_lod0_mesh_objects

    mock_bpy = MagicMock()
    monkeypatch.setattr(ui_utils, "bpy", mock_bpy)

    mock_bpy.data.collections.get.return_value = None

    lod0_mesh = MagicMock()
    lod0_mesh.name = "SM_Prop_LOD0"
    lod0_mesh.type = "MESH"
    lod0_mesh.get.return_value = False

    lod2_mesh = MagicMock()
    lod2_mesh.name = "SM_Prop_LOD2"
    lod2_mesh.type = "MESH"
    lod2_mesh.get.return_value = False

    def mock_get_obj(name):
        if name in {"SM_Prop_LOD0", "SM_Prop"}:
            return lod0_mesh
        return None

    mock_bpy.data.objects.get.side_effect = mock_get_obj

    mock_context = MagicMock()
    mock_context.scene.lod_tool.export_base_name = ""
    mock_context.active_object = lod2_mesh
    mock_context.selected_objects = [lod2_mesh]

    results = get_lod0_mesh_objects(mock_context)
    assert len(results) == 1
    assert results[0] == lod0_mesh


def test_remove_colliders_scoped_safety(monkeypatch):
    """Ensure remove_colliders_for_objects purges ONLY target asset colliders and preserves others."""
    from unittest.mock import MagicMock
    import core.collision as col_mod
    from core.collision import CollisionManager

    mock_bpy = MagicMock()
    monkeypatch.setattr(col_mod, "bpy", mock_bpy)

    # Target asset: SM_Chair
    chair_col_1 = MagicMock()
    chair_col_1.name = "SM_Chair_Collider_01"
    chair_col_1.get.side_effect = lambda k, default=None: (
        True if k in {"_is_collider"} else "SM_Chair" if k == "_om_asset_base" else default
    )

    # Other asset: SM_Table
    table_col_1 = MagicMock()
    table_col_1.name = "SM_Table_Collider_01"
    table_col_1.get.side_effect = lambda k, default=None: (
        True if k in {"_is_collider"} else "SM_Table" if k == "_om_asset_base" else default
    )

    mock_blend_data = MagicMock()
    mock_objects_coll = MagicMock()
    mock_objects_coll.__iter__.return_value = [chair_col_1, table_col_1]
    mock_blend_data.objects = mock_objects_coll
    mock_blend_data.collections.get.return_value = None

    removed = CollisionManager.remove_colliders_for_objects([], "SM_Chair", blend_data=mock_blend_data)
    assert removed == 1
    mock_objects_coll.remove.assert_called_once_with(chair_col_1, do_unlink=True)


def test_get_lod0_mesh_objects_from_derivative_collection(monkeypatch):
    """Ensure selecting a derivative LOD part (e.g. SM_Chair_Seat_LOD1) resolves to all LOD0 parts in root collection."""
    from unittest.mock import MagicMock
    import ui.utils as ui_utils
    from ui.utils import get_lod0_mesh_objects, resolve_asset_base_name

    mock_bpy = MagicMock()
    monkeypatch.setattr(ui_utils, "bpy", mock_bpy)

    seat_lod0 = MagicMock()
    seat_lod0.name = "SM_Chair_Seat"
    seat_lod0.type = "MESH"
    seat_lod0.get.return_value = False

    back_lod0 = MagicMock()
    back_lod0.name = "SM_Chair_Back"
    back_lod0.type = "MESH"
    back_lod0.get.return_value = False

    root_coll = MagicMock()
    root_coll.name = "SM_Chair"
    root_coll.objects = [seat_lod0, back_lod0]

    deriv_coll = MagicMock()
    deriv_coll.name = "SM_Chair_LOD1"

    seat_lod1 = MagicMock()
    seat_lod1.name = "SM_Chair_Seat_LOD1"
    seat_lod1.type = "MESH"
    seat_lod1.users_collection = [deriv_coll]

    def mock_get_coll(name):
        if name == "SM_Chair":
            return root_coll
        return None

    mock_bpy.data.collections.get.side_effect = mock_get_coll

    mock_context = MagicMock()
    mock_context.scene.lod_tool.export_base_name = ""
    mock_context.scene.collection = MagicMock()
    mock_context.active_object = seat_lod1
    mock_context.selected_objects = [seat_lod1]

    # 1. Base name resolution from derivative collection
    base_name = resolve_asset_base_name(mock_context)
    assert base_name == "SM_Chair"

    # 2. LOD0 meshes gathered from root collection
    meshes = get_lod0_mesh_objects(mock_context)
    assert len(meshes) == 2
    assert seat_lod0 in meshes
    assert back_lod0 in meshes


def test_collision_collection_nested_under_root_asset(monkeypatch):
    """Ensure generated collision collection is nested under the root model collection if present."""
    from unittest.mock import MagicMock
    import core.collision as collision_mod
    from core.collision import CollisionManager

    mock_bpy = MagicMock()
    monkeypatch.setattr(collision_mod, "bpy", mock_bpy)

    root_coll = MagicMock()
    root_coll.name = "SM_Plane"
    root_coll.children = MagicMock()
    root_coll.children.__contains__.return_value = False

    target_coll = MagicMock()
    target_coll.name = "SM_Plane_Colliders"

    def mock_get(name):
        if name == "SM_Plane":
            return root_coll
        return None

    mock_blend_data = MagicMock()
    mock_blend_data.collections.get.side_effect = mock_get
    mock_blend_data.collections.new.return_value = target_coll

    mesh_obj = MagicMock()
    mesh_obj.name = "SM_Plane"
    mesh_obj.type = "MESH"
    mesh_obj.matrix_world = MagicMock()
    mesh_obj.data = MagicMock()

    CollisionManager.generate_colliders_for_objects(
        [mesh_obj],
        "SM_Plane",
        mode="PER_OBJECT",
        hull_count=1,
        blend_data=mock_blend_data,
    )

    root_coll.children.link.assert_called_once_with(target_coll)
    assert not mock_bpy.context.scene.collection.children.link.called


def test_collision_svd_relative_eccentricity():
    """Verify that SVD relative eccentricity is scale-invariant across millimeter and meter scale."""
    rng = np.random.default_rng(42)

    for scale in (0.001, 1.0, 100.0):
        xy = rng.uniform(-1.0, 1.0, size=(50, 2)) * scale
        z = rng.normal(0.0, 1e-7 * scale, size=(50, 1))  # Tiny out-of-plane perturbation
        pts = np.hstack([xy, z])

        centered = pts - np.mean(pts, axis=0)
        _, s, _ = np.linalg.svd(centered, full_matrices=False)

        # Scale-invariant check: s[2] / s[0] must be negligible regardless of scale factor
        rel_s2 = float(s[2]) / max(1e-12, float(s[0]))
        assert rel_s2 < 1e-3, f"Scale {scale} failed relative eccentricity check: rel_s2={rel_s2}"


def test_collision_area_none_data_safeguard(monkeypatch):
    """Verify CollisionManager.generate_colliders_for_objects safely handles objects with None data without crashing."""
    import core.collision as collision_mod

    mock_bpy = MagicMock()
    monkeypatch.setattr(collision_mod, "bpy", mock_bpy)

    obj_valid = MagicMock()
    obj_valid.name = "SM_Valid"
    obj_valid.type = "MESH"
    p1 = MagicMock()
    p1.area = 5.0
    obj_valid.data.polygons = [p1]

    obj_invalid = MagicMock()
    obj_invalid.name = "SM_Invalid"
    obj_invalid.type = "MESH"
    obj_invalid.data = None

    # Must safely calculate total area without raising AttributeError for obj_invalid.data
    mock_blend_data = MagicMock()
    mock_blend_data.collections.get.return_value = None
    mock_coll = MagicMock()
    mock_blend_data.collections.new.return_value = mock_coll
    res = CollisionManager.generate_colliders_for_objects(
        [obj_valid, obj_invalid], "SM_Test", mode="PER_OBJECT", hull_count=2, blend_data=mock_blend_data
    )
    assert isinstance(res, list)


def test_collision_manager_pure_di_missing_blend_data_fails_closed():
    """Verify generate_colliders and remove_colliders fail fast when blend_data is None."""
    from core.collision import CollisionManager
    from core.exceptions import DependencyInjectionError
    from unittest.mock import MagicMock
    import pytest

    dummy_obj = MagicMock()
    with pytest.raises(DependencyInjectionError, match="Explicit 'blend_data' dependency is required"):
        CollisionManager.generate_colliders_for_objects([dummy_obj], "SM_Asset", blend_data=None)  # type: ignore[arg-type]

    with pytest.raises(DependencyInjectionError, match="Explicit 'blend_data' dependency is required"):
        CollisionManager.remove_colliders_for_objects([dummy_obj], "SM_Asset", blend_data=None)  # type: ignore[arg-type]


def test_collision_manager_pure_di_lifecycle_with_mock_blend_data(monkeypatch):
    """Verify full lifecycle of collider creation and removal using MockBlendData."""
    import core.collision as col_mod
    from core.collision import CollisionManager
    from tests.conftest import MockBlendData, MockMeshObject
    from unittest.mock import MagicMock

    mock_bdata = MockBlendData()
    mock_bpy = MagicMock()
    monkeypatch.setattr(col_mod, "bpy", mock_bpy)

    # Provide a mesh object
    mesh_obj = MockMeshObject(name="SM_Hero_LOD0", poly_count=12)
    mesh_obj.matrix_world = MagicMock()

    # Mock decompose_mesh_to_hulls to return 2 dummy bmesh hulls
    hull1 = MagicMock()
    hull2 = MagicMock()
    monkeypatch.setattr(
        col_mod.CollisionDecomposer,
        "decompose_mesh_to_hulls",
        lambda *args, **kwargs: [hull1, hull2],
    )

    created = CollisionManager.generate_colliders_for_objects(
        [mesh_obj],
        "SM_Hero",
        hull_count=2,
        blend_data=mock_bdata,
    )
    assert len(created) == 2
    assert "SM_Hero_Colliders" in mock_bdata.collections
    assert "SM_Hero_Collider_01" in mock_bdata.objects
    assert "SM_Hero_Collider_02" in mock_bdata.objects

    # Now test removal via blend_data
    removed = CollisionManager.remove_colliders_for_objects(
        [mesh_obj],
        "SM_Hero",
        blend_data=mock_bdata,
    )
    assert removed == 2
    assert "SM_Hero_Collider_01" not in mock_bdata.objects
    assert "SM_Hero_Collider_02" not in mock_bdata.objects


def test_allocate_hull_budgets_and_world_area():
    """Verify largest-remainder budget allocation sums exactly to hull_count and scales by world area."""
    # Exact sum when hull_count >= len(areas)
    budgets = CollisionManager._allocate_hull_budgets([10.0, 2.0, 1.0], hull_count=6)
    assert budgets == [3, 2, 1]
    assert sum(budgets) == 6
    assert CollisionManager._allocate_hull_budgets([100.0, 1.0, 1.0], hull_count=6) == [4, 1, 1]

    # Equal zero areas distribute evenly
    even_budgets = CollisionManager._allocate_hull_budgets([0.0, 0.0, 0.0], hull_count=5)
    assert sum(even_budgets) == 5
    assert all(b >= 1 for b in even_budgets)

    # Fewer hulls than objects -> minimum 1 per object
    min_budgets = CollisionManager._allocate_hull_budgets([10.0, 5.0, 1.0], hull_count=2)
    assert min_budgets == [1, 1, 1]

    # Empty list
    assert CollisionManager._allocate_hull_budgets([], hull_count=4) == []

    # World-scale area multiplies local polygon area by (sx*sy*sz)^(2/3)
    obj = MagicMock()
    obj.type = "MESH"
    poly = MagicMock()
    poly.area = 2.0
    obj.data.polygons = [poly]
    obj.matrix_world.to_scale.return_value = (2.0, 2.0, 2.0)
    assert math.isclose(CollisionManager._get_world_area(obj), 8.0, rel_tol=1e-6)


def test_consolidated_mode_skips_none_data_and_evaluates_modifiers(monkeypatch):
    """Verify CONSOLIDATED mode skips obj.data is None and uses ModifierManager.get_evaluated_mesh."""
    import core.collision as col_mod
    import core.modifiers as mod_mod
    from tests.conftest import MockBlendData, MockMeshObject

    mock_bdata = MockBlendData()
    mock_bpy = MagicMock()
    monkeypatch.setattr(col_mod, "bpy", mock_bpy)
    monkeypatch.setattr(col_mod, "bmesh", MagicMock())

    obj1 = MockMeshObject(name="SM_PartA", poly_count=6)
    obj1.matrix_world = MagicMock()
    obj2 = MockMeshObject(name="SM_PartB", poly_count=6)
    obj2.matrix_world = MagicMock()
    obj_none = MagicMock()
    obj_none.name = "SM_Empty"
    obj_none.data = None

    eval_obj = MagicMock()
    eval_calls: list[str] = []

    def _fake_eval(obj, preserve_armature=True, context=None):
        eval_calls.append(obj.name)
        return obj.data, eval_obj

    monkeypatch.setattr(mod_mod.ModifierManager, "get_evaluated_mesh", _fake_eval)

    hull = MagicMock()
    monkeypatch.setattr(
        col_mod.CollisionDecomposer,
        "decompose_mesh_to_hulls",
        lambda *args, **kwargs: [hull],
    )

    created = CollisionManager.generate_colliders_for_objects(
        [obj1, obj_none, obj2],
        "SM_Assem",
        mode="CONSOLIDATED",
        hull_count=4,
        blend_data=mock_bdata,
    )
    assert len(created) == 1
    assert eval_calls == ["SM_PartA", "SM_PartB"]
    assert eval_obj.to_mesh_clear.call_count == 2


def test_per_object_tags_asset_base_and_removes_custom_collection(monkeypatch):
    """Verify PER_OBJECT tags _om_asset_base=base_name and remove_colliders respects target_collection_name."""
    import core.collision as col_mod
    from tests.conftest import MockBlendData, MockMeshObject

    mock_bdata = MockBlendData()
    monkeypatch.setattr(col_mod, "bpy", MagicMock())

    part = MockMeshObject(name="Wheel_FL_LOD0", poly_count=6)
    part.matrix_world = MagicMock()

    hull = MagicMock()
    monkeypatch.setattr(col_mod.CollisionDecomposer, "decompose_mesh_to_hulls", lambda *a, **kw: [hull])

    created = CollisionManager.generate_colliders_for_objects(
        [part],
        "SM_Car",
        mode="PER_OBJECT",
        hull_count=1,
        target_collection_name="Custom_Collision_Pool",
        blend_data=mock_bdata,
    )
    assert len(created) == 1
    assert created[0]["_om_asset_base"] == "SM_Car"
    assert "Custom_Collision_Pool" in mock_bdata.collections

    removed = CollisionManager.remove_colliders_for_objects(
        [part],
        "SM_Car",
        target_collection_name="Custom_Collision_Pool",
        blend_data=mock_bdata,
    )
    assert removed == 1
    assert created[0].name not in mock_bdata.objects


def test_operator_collection_first_and_target_scope(monkeypatch):
    """Verify LOD_OT_generate_collision_hulls works with no viewport selection and honors active_asset='ALL'."""
    from types import SimpleNamespace
    from unittest.mock import patch
    import ui.hull_impostor_ops as ops_mod

    props = SimpleNamespace(
        active_asset="ALL",
        export_base_name="",
        collision_decomposition_mode="PER_OBJECT",
        collision_hull_count=4,
        collision_max_verts_per_hull=32,
        collision_concavity_threshold=0.05,
        target_engine="GENERIC",
        last_generated_collider_count=0,
    )
    ctx = SimpleNamespace(
        scene=SimpleNamespace(lod_tool=props),
        blend_data=MagicMock(),
        selected_objects=[],
        active_object=None,
    )

    m_a = SimpleNamespace(name="AssetA_Body", type="MESH")
    m_b = SimpleNamespace(name="AssetB_Body", type="MESH")

    with (
        patch.object(ops_mod, "bpy", MagicMock()),
        patch.object(ops_mod, "resolve_lod_context", return_value=(props, None, False)),
        patch.object(ops_mod, "get_available_asset_names", return_value=["AssetA", "AssetB"]),
        patch.object(
            ops_mod,
            "get_asset_base_meshes",
            side_effect=lambda _c, name: [m_a] if name == "AssetA" else [m_b],
        ),
        patch.object(ops_mod, "get_lod0_mesh_objects", return_value=[]),
        patch.object(ops_mod, "get_selected_mesh_objects", return_value=[]),
        patch.object(
            ops_mod.CollisionManager,
            "generate_colliders_for_objects",
            side_effect=lambda objs, base, **_kw: [MagicMock(name=f"{base}_Col")],
        ) as gen_mock,
    ):
        assert ops_mod.LOD_OT_generate_collision_hulls.poll(ctx) is True
        op = ops_mod.LOD_OT_generate_collision_hulls()
        res = op.execute(ctx)
        assert res == {"FINISHED"}
        assert gen_mock.call_count == 2
        assert props.last_generated_collider_count == 2
        called_bases = [c.args[1] for c in gen_mock.call_args_list]
        assert called_bases == ["AssetA", "AssetB"]

        # Specific target asset ignores other collections
        props.active_asset = "AssetB"
        gen_mock.reset_mock()
        res_single = op.execute(ctx)
        assert res_single == {"FINISHED"}
        assert gen_mock.call_count == 1
        assert gen_mock.call_args.args[1] == "AssetB"
        assert props.last_generated_collider_count == 1


def test_collision_mode_validation_owner_guard_and_context_forwarding(monkeypatch):
    """Verify invalid mode raises ValueError, removal preserves sibling-owned colliders, and context forwards."""
    from typing import Any, cast

    import pytest
    import core.collision as col_mod
    import core.modifiers as mod_mod
    from tests.conftest import MockBlendData, MockMeshObject

    mock_bdata = MockBlendData()
    monkeypatch.setattr(col_mod, "bpy", MagicMock())
    monkeypatch.setattr(col_mod, "bmesh", MagicMock())

    obj1 = MockMeshObject(name="SM_Door_LOD0", poly_count=4)
    obj1.matrix_world = MagicMock()
    with pytest.raises(ValueError, match="Unsupported collision mode"):
        CollisionManager.generate_colliders_for_objects([obj1], "SM_Door", mode="VOXEL", blend_data=mock_bdata)

    # Cross-asset owner guard: UCX_SM_Door exists in same asset coll, but tagged _om_asset_base='OtherAsset'
    foreign_col = MagicMock()
    foreign_col.name = "UCX_SM_Door_01"
    foreign_col.get.side_effect = lambda k, default=None: (
        True if k == "_is_collider" else "OtherAsset" if k == "_om_asset_base" else default
    )
    mock_objects = MagicMock()
    mock_objects.__iter__.return_value = [foreign_col]
    fake_bdata = MagicMock()
    fake_bdata.objects = mock_objects
    fake_bdata.collections.get.return_value = None
    assert CollisionManager.remove_colliders_for_objects([obj1], "SM_Door", blend_data=fake_bdata) == 0
    mock_objects.remove.assert_not_called()

    # Context forwarding in CONSOLIDATED mode
    obj2 = MockMeshObject(name="SM_Frame_LOD0", poly_count=4)
    obj2.matrix_world = MagicMock()
    seen_contexts: list[object] = []
    sentinel_ctx = object()

    def _fake_eval(obj, preserve_armature=True, context=None):
        seen_contexts.append(context)
        return obj.data, MagicMock()

    monkeypatch.setattr(mod_mod.ModifierManager, "get_evaluated_mesh", _fake_eval)
    monkeypatch.setattr(col_mod.CollisionDecomposer, "decompose_mesh_to_hulls", lambda *a, **kw: [MagicMock()])
    CollisionManager.generate_colliders_for_objects(
        [obj1, obj2],
        "SM_Door",
        mode="CONSOLIDATED",
        hull_count=1,
        context=cast(Any, sentinel_ctx),
        blend_data=mock_bdata,  # type: ignore[arg-type]
    )
    assert seen_contexts == [sentinel_ctx, sentinel_ctx]
