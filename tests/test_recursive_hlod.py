"""
Unit tests for OmniMesh Recursive Quadtree/Octree HLOD Manager.
Tests spatial downsampling, coordinate extraction, non-power-of-two (odd) grid handling,
and stationary pivot recentering across hierarchical tiers.
"""

from __future__ import annotations

from unittest.mock import MagicMock

from core.chunking import SpatialGridSpec
from core.recursive_hlod import RecursiveHLODManager


def test_quadtree_spatial_coordinate_extraction():
    # 1. Custom property extraction
    mock_obj = MagicMock()
    mock_obj.name = "CustomChunk"
    mock_obj.get.side_effect = lambda k, d=None: 3 if k == "_chunk_ix" else (2 if k == "_chunk_iy" else d)
    mock_obj.__contains__ = lambda self, k: k in ("_chunk_ix", "_chunk_iy")

    coords = RecursiveHLODManager.extract_cell_coordinates(mock_obj)
    assert coords == (3, 2, 0)

    # 2. Regex extraction from standard name Chunk_X1_Y3
    mock_named = MagicMock()
    mock_named.name = "SM_Building_Chunk_X1_Y3"
    mock_named.get.side_effect = lambda k, d=None: d
    mock_named.__contains__ = lambda self, k: False
    coords2 = RecursiveHLODManager.extract_cell_coordinates(mock_named)
    assert coords2 == (1, 3, 0)

    # 3. Regex extraction with Z axis
    mock_z = MagicMock()
    mock_z.name = "SM_Building_Chunk_X2_Y0_Z4"
    mock_z.get.side_effect = lambda k, d=None: d
    mock_z.__contains__ = lambda self, k: False
    coords3 = RecursiveHLODManager.extract_cell_coordinates(mock_z)
    assert coords3 == (2, 0, 4)


def test_quadtree_parent_cluster_downsampling_math():
    grid = SpatialGridSpec(num_cells_x=8, num_cells_y=8, num_cells_z=1)

    # Level 1: Stride 2 (4x4 clusters)
    p0 = grid.get_parent_cluster_index(0, 0, stride=2)
    p1 = grid.get_parent_cluster_index(1, 1, stride=2)
    p2 = grid.get_parent_cluster_index(2, 3, stride=2)
    p3 = grid.get_parent_cluster_index(7, 7, stride=2)

    assert p0 == (0, 0, 0)
    assert p1 == (0, 0, 0)
    assert p2 == (1, 1, 0)
    assert p3 == (3, 3, 0)

    # Level 2: Stride 4 (2x2 clusters)
    assert grid.get_parent_cluster_index(0, 0, stride=4) == (0, 0, 0)
    assert grid.get_parent_cluster_index(3, 3, stride=4) == (0, 0, 0)
    assert grid.get_parent_cluster_index(4, 4, stride=4) == (1, 1, 0)
    assert grid.get_parent_cluster_index(7, 7, stride=4) == (1, 1, 0)


def test_group_chunks_quadtree_odd_3x3_grid():
    """
    Verifies that a 3x3 grid (9 chunks) groups cleanly into:
    (0,0): 4 chunks, (0,1): 2 chunks, (1,0): 2 chunks, (1,1): 1 chunk.
    Zero dropped chunks or out-of-bound errors.
    """
    grid = SpatialGridSpec(num_cells_x=3, num_cells_y=3, num_cells_z=1)

    chunks = []
    for ix in range(3):
        for iy in range(3):
            obj = MagicMock()
            obj.type = "MESH"
            obj.name = f"City_Chunk_X{ix}_Y{iy}"
            obj.get.side_effect = lambda k, d=None: d
            obj.__contains__ = lambda self, k: False
            chunks.append(obj)

    assert len(chunks) == 9

    clusters = RecursiveHLODManager.group_chunks_quadtree(chunks, grid_spec=grid, stride=2)

    assert (0, 0, 0) in clusters
    assert len(clusters[(0, 0, 0)]) == 4  # (0,0), (0,1), (1,0), (1,1)

    assert (0, 1, 0) in clusters
    assert len(clusters[(0, 1, 0)]) == 2  # (0,2), (1,2)

    assert (1, 0, 0) in clusters
    assert len(clusters[(1, 0, 0)]) == 2  # (2,0), (2,1)

    assert (1, 1, 0) in clusters
    assert len(clusters[(1, 1, 0)]) == 1  # (2,2) - corner single chunk

    # Total grouped objects must match input exactly
    total_assigned = sum(len(objs) for objs in clusters.values())
    assert total_assigned == 9


def test_build_hierarchical_tier_guards():
    from tests.conftest import MockBlendData

    bdata = MockBlendData()
    # Null or empty cluster dictionary returns empty list safely
    assert RecursiveHLODManager.build_hierarchical_tier({}, "SM_Test", 2, None, blend_data=bdata) == []
    assert RecursiveHLODManager.build_hierarchical_tier({(0, 0, 0): []}, "SM_Test", 2, None, blend_data=bdata) == []


def test_apply_voxel_proxy_shell_guards():
    from tests.conftest import MockBlendData

    bdata = MockBlendData()
    # Null or invalid object
    assert RecursiveHLODManager.apply_voxel_proxy_shell(None, blend_data=bdata) is False

    mock_empty = MagicMock()
    mock_empty.type = "EMPTY"
    assert RecursiveHLODManager.apply_voxel_proxy_shell(mock_empty, blend_data=bdata) is False


def test_multitier_recursive_quadtree_reduction():
    """
    Verifies that multi-tier recursive reduction downsamples cleanly:
    LOD1 (8x8 = 64 chunks) -> LOD2 (4x4 = 16 clusters) -> LOD3 (2x2 = 4 clusters) -> LOD4 (1x1 = 1 cluster)
    Ensures zero over-stride bug or premature collapse.
    """
    grid = SpatialGridSpec(num_cells_x=8, num_cells_y=8, num_cells_z=1)

    # Initial 8x8 = 64 chunks
    current_tier_objs = []
    for ix in range(8):
        for iy in range(8):
            obj = MagicMock()
            obj.type = "MESH"
            obj.name = f"City_Chunk_X{ix}_Y{iy}"
            obj.get.side_effect = lambda k, d=None, x=ix, y=iy: (
                x if k == "_chunk_ix" else (y if k == "_chunk_iy" else d)
            )
            obj.__contains__ = lambda self, k: k in ("_chunk_ix", "_chunk_iy")
            current_tier_objs.append(obj)

    assert len(current_tier_objs) == 64

    # Step 1: LOD1 (8x8) -> LOD2 (4x4 = 16 clusters) with normalized stride 2
    clusters_lod2 = RecursiveHLODManager.group_chunks_quadtree(current_tier_objs, grid_spec=grid, stride=2)
    assert len(clusters_lod2) == 16
    for (cx, cy, _), members in clusters_lod2.items():
        assert len(members) == 4
        assert 0 <= cx < 4
        assert 0 <= cy < 4

    # Simulate LOD2 objects stamped with downsampled coordinates
    lod2_objs = []
    for cx, cy, cz in clusters_lod2.keys():
        obj = MagicMock()
        obj.type = "MESH"
        obj.name = f"City_HLOD_LOD2_X{cx}_Y{cy}"
        obj.get.side_effect = lambda k, d=None, x=cx, y=cy, z=cz: (
            x if k == "_chunk_ix" else (y if k == "_chunk_iy" else (z if k == "_chunk_iz" else d))
        )
        obj.__contains__ = lambda self, k: k in ("_chunk_ix", "_chunk_iy", "_chunk_iz")
        lod2_objs.append(obj)

    assert len(lod2_objs) == 16

    # Step 2: LOD2 (4x4) -> LOD3 (2x2 = 4 clusters) with normalized stride 2
    clusters_lod3 = RecursiveHLODManager.group_chunks_quadtree(lod2_objs, grid_spec=grid, stride=2)
    assert len(clusters_lod3) == 4
    for (cx, cy, _), members in clusters_lod3.items():
        assert len(members) == 4
        assert 0 <= cx < 2
        assert 0 <= cy < 2

    # Simulate LOD3 objects
    lod3_objs = []
    for cx, cy, cz in clusters_lod3.keys():
        obj = MagicMock()
        obj.type = "MESH"
        obj.name = f"City_HLOD_LOD3_X{cx}_Y{cy}"
        obj.get.side_effect = lambda k, d=None, x=cx, y=cy, z=cz: (
            x if k == "_chunk_ix" else (y if k == "_chunk_iy" else (z if k == "_chunk_iz" else d))
        )
        obj.__contains__ = lambda self, k: k in ("_chunk_ix", "_chunk_iy", "_chunk_iz")
        lod3_objs.append(obj)

    assert len(lod3_objs) == 4

    # Step 3: LOD3 (2x2) -> LOD4 (1x1 = 1 cluster) with normalized stride 2
    clusters_lod4 = RecursiveHLODManager.group_chunks_quadtree(lod3_objs, grid_spec=grid, stride=2)
    assert len(clusters_lod4) == 1
    assert (0, 0, 0) in clusters_lod4
    assert len(clusters_lod4[(0, 0, 0)]) == 4


def test_extract_cell_coordinates_prefix_last_match_and_bool_guard():
    """Verify Cluster_ prefix precedence, last match on multiple X/Y tokens, and bool prop rejection."""
    # Bool custom property must be ignored (in Python bool subclasses int!)
    obj_bool = MagicMock()
    obj_bool.name = "Mesh_Chunk_X4_Y5_Z2"
    obj_bool.__contains__ = lambda self, k: k in ("_chunk_ix", "_chunk_iy", "_chunk_iz")
    obj_bool.get.side_effect = lambda k, d=None: True if k == "_chunk_ix" else d
    assert RecursiveHLODManager.extract_cell_coordinates(obj_bool) == (4, 5, 2)

    # Multiple X/Y tokens + Cluster_ range: last token wins when Cluster_ present or multiple coords exist
    obj_cluster = MagicMock()
    obj_cluster.name = "Asset_X9_Y9_Cluster_X2-3_Y4-5_Z1"
    obj_cluster.__contains__ = lambda self, k: False
    obj_cluster.get.side_effect = lambda k, d=None: d
    assert RecursiveHLODManager.extract_cell_coordinates(obj_cluster) == (2, 4, 1)

    # Multi-Chunk token without Cluster_: last X_Y token wins
    obj_multi = MagicMock()
    obj_multi.name = "Sector_X9_Y8_Chunk_X1_Y7_Z3"
    obj_multi.__contains__ = lambda self, k: False
    obj_multi.get.side_effect = lambda k, d=None: d
    assert RecursiveHLODManager.extract_cell_coordinates(obj_multi) == (1, 7, 3)

    # Fallback to grid_spec centroid when name has no X/Y token
    obj_bbox = MagicMock()
    obj_bbox.name = "UnnamedPart"
    obj_bbox.__contains__ = lambda self, k: False
    obj_bbox.get.side_effect = lambda k, d=None: d
    obj_bbox.bound_box = [(0.0, 0.0, 0.0), (2.0, 2.0, 2.0)]
    mat_id = MagicMock()
    mat_id.__matmul__.side_effect = lambda v: v
    obj_bbox.matrix_world = mat_id
    grid_fb = SpatialGridSpec(
        min_corner=(0.0, 0.0, 0.0),
        max_corner=(10.0, 10.0, 10.0),
        cell_size_x=5.0,
        cell_size_y=5.0,
        cell_size_z=5.0,
        num_cells_x=2,
        num_cells_y=2,
        num_cells_z=2,
        split_z=True,
    )
    assert RecursiveHLODManager.extract_cell_coordinates(obj_bbox, grid_spec=grid_fb) == (0, 0, 0)

    # None / unrecognized falls back to (0, 0, 0)
    assert RecursiveHLODManager.extract_cell_coordinates(None) == (0, 0, 0)


def test_group_chunks_quadtree_stride_clamp_and_z_preservation():
    """Verify stride <= 0 clamps cleanly and Z coordinate is preserved across clustering."""
    c_a = MagicMock()
    c_a.type = "MESH"
    c_a.name = "City_Chunk_X0_Y0_Z2"
    c_a.__contains__ = lambda self, k: False
    c_a.get.side_effect = lambda k, d=None: d

    c_b = MagicMock()
    c_b.type = "MESH"
    c_b.name = "City_Chunk_X0_Y0_Z5"
    c_b.__contains__ = lambda self, k: False
    c_b.get.side_effect = lambda k, d=None: d

    grouped = RecursiveHLODManager.group_chunks_quadtree([c_a, c_b], grid_spec=None, stride=0)
    assert (0, 0, 2) in grouped
    assert (0, 0, 5) in grouped
    assert len(grouped[(0, 0, 2)]) == 1
    assert len(grouped[(0, 0, 5)]) == 1


def test_build_hierarchical_tier_single_clone_multi_merge_and_di(monkeypatch):
    """Verify DependencyInjectionError, single-chunk cloning with VGs, and terminal/non-terminal merges."""
    import pytest
    import core.recursive_hlod as rh_mod
    from core.chunking import SEAM_GROUP_NAME
    from core.exceptions import DependencyInjectionError
    from tests.conftest import MockBlendData, MockCollection, MockMeshObject

    bdata = MockBlendData()
    with pytest.raises(DependencyInjectionError, match="blend_data"):
        RecursiveHLODManager.build_hierarchical_tier({(0, 0, 0): []}, "Asset", 2, None, blend_data=None)  # type: ignore[arg-type]

    monkeypatch.setattr(rh_mod, "bpy", MagicMock())

    # 1. Single-chunk passthrough preserves vertex groups & falls back to scene.collection when target_collection=None
    from types import SimpleNamespace

    solo = MockMeshObject(name="Asset_Chunk_X1_Y2", poly_count=10)
    src_vg = solo.vertex_groups.new("BoneA")
    solo.data.vertices = [
        SimpleNamespace(index=0, groups=[SimpleNamespace(group=src_vg.index, weight=0.75)]),
        SimpleNamespace(index=1, groups=[]),
    ]
    solo["custom_k"] = 7
    fake_scene = MagicMock()
    fake_scene.collection = MockCollection("SceneRoot")
    bdata.scenes["Scene"] = fake_scene  # type: ignore[index,assignment]

    single_res = RecursiveHLODManager.build_hierarchical_tier(
        {(1, 2, 0): [solo]},  # type: ignore[dict-item]
        "Asset",
        2,
        None,
        blend_data=bdata,  # type: ignore[arg-type]
    )
    assert len(single_res) == 1
    cloned = single_res[0]
    assert cloned["_chunk_ix"] == 1
    assert cloned["_chunk_iy"] == 2
    assert cloned in fake_scene.collection.objects
    assert len(cloned.vertex_groups) == 1
    # Verify non-MESH objects skipped cleanly by group_chunks_quadtree & missing chunk.data returns None on clone
    non_mesh = MagicMock(type="EMPTY")
    assert RecursiveHLODManager.group_chunks_quadtree([non_mesh], grid_spec=None, stride=2) == {}
    no_data_chunk = SimpleNamespace(data=None)
    assert (
        RecursiveHLODManager._clone_single_chunk_for_hlod(no_data_chunk, "H", None, bdata) is None  # type: ignore[arg-type]
    )

    # 2. Multi-chunk merge verifies non-terminal seam preservation vs terminal seam cleanup
    c1 = MockMeshObject(name="Asset_Chunk_X0_Y0", poly_count=20)
    c2 = MockMeshObject(name="Asset_Chunk_X1_Y0", poly_count=20)
    decim_calls: list[dict[str, object]] = []

    def _fake_merge(chunk_objs, hlod_name, target_collection, weld_dist=0.002, *, blend_data):
        m = MockMeshObject(name=hlod_name, poly_count=40)
        bdata.objects[hlod_name] = m  # type: ignore[assignment]
        return m

    def _fake_decimate(obj, target_ratio, **kwargs):
        decim_calls.append({"obj": obj, "target_ratio": target_ratio, **kwargs})
        return True

    monkeypatch.setattr(rh_mod.HLODClusterMerger, "merge_chunks_for_hlod", _fake_merge)
    monkeypatch.setattr(rh_mod.MeshDecimator, "execute_decimate_qem", _fake_decimate)

    target_col = MockCollection("HLOD_L2")
    non_term = RecursiveHLODManager.build_hierarchical_tier(
        {(0, 0, 0): [c1, c2]},  # type: ignore[dict-item]
        "Asset",
        2,
        target_col,  # type: ignore[arg-type]
        target_ratio=0.5,
        is_terminal_tier=False,
        blend_data=bdata,  # type: ignore[arg-type]
    )
    assert len(non_term) == 1
    assert decim_calls[-1]["use_curvature_weight"] is True
    assert decim_calls[-1]["group_name"] == SEAM_GROUP_NAME
    assert decim_calls[-1]["vertex_group_factor"] == pytest.approx(1.0)
    assert decim_calls[-1]["cleanup_group"] is False

    term = RecursiveHLODManager.build_hierarchical_tier(
        {(0, 0, 0): [c1, c2]},  # type: ignore[dict-item]
        "Asset",
        3,
        target_col,  # type: ignore[arg-type]
        target_ratio=0.25,
        is_terminal_tier=True,
        use_voxel_shell=True,
        voxel_size=0.4,
        blend_data=bdata,  # type: ignore[arg-type]
    )
    assert len(term) == 1
    assert decim_calls[-1]["use_curvature_weight"] is False
    assert decim_calls[-1]["cleanup_group"] is True

    # When HLOD merge returns None, cluster returns empty without failing
    monkeypatch.setattr(rh_mod.HLODClusterMerger, "merge_chunks_for_hlod", lambda *a, **k: None)
    assert (
        RecursiveHLODManager.build_hierarchical_tier(
            {(0, 0, 0): [c1, c2]},  # type: ignore[dict-item]
            "Asset",
            2,
            target_col,  # type: ignore[arg-type]
            blend_data=bdata,  # type: ignore[arg-type]
        )
        == []
    )


def test_apply_voxel_proxy_shell_contracts(monkeypatch):
    """Verify apply_voxel_proxy_shell DI check, eval error -> TopologyError, empty mesh guard, and success."""
    from types import SimpleNamespace
    import pytest
    import core.recursive_hlod as rh_mod
    from core.exceptions import DependencyInjectionError, TopologyError
    from tests.conftest import MockBlendData, MockMeshObject

    bdata = MockBlendData()
    obj = MockMeshObject(name="ProxyObj", poly_count=12)
    obj.data.vertices = [
        SimpleNamespace(co=(0.0, 0.0, 0.0)),
        SimpleNamespace(co=(100.0, 100.0, 10.0)),
    ]
    with pytest.raises(DependencyInjectionError, match="blend_data"):
        RecursiveHLODManager.apply_voxel_proxy_shell(obj, blend_data=None)  # type: ignore[arg-type]

    monkeypatch.setattr(rh_mod, "bpy", MagicMock())

    mod_store: dict[str, MagicMock] = {}

    class _ModColl:
        def new(self, name: str, type: str = "REMESH") -> MagicMock:
            m = MagicMock()
            m.name = name
            mod_store[name] = m
            return m

        def remove(self, m: MagicMock) -> None:
            mod_store.pop(m.name, None)

        def __contains__(self, name: object) -> bool:
            return name in mod_store

    obj.modifiers = _ModColl()  # type: ignore[assignment]
    mock_ctx = MagicMock()
    mock_ctx.scene = None
    bdata_meshes = MagicMock()
    bdata.meshes = bdata_meshes  # type: ignore[assignment]

    # 1. new_from_object error -> TopologyError and modifier is cleaned up
    bdata_meshes.new_from_object.side_effect = RuntimeError("remesh crash")
    with pytest.raises(TopologyError, match="Voxel proxy remesh evaluation failed"):
        RecursiveHLODManager.apply_voxel_proxy_shell(
            obj,
            voxel_size_m=0.5,
            context=mock_ctx,
            blend_data=bdata,  # type: ignore[arg-type]
        )
    assert "OMNIMESH_HLOD_REMESH" not in mod_store

    # 2. Empty evaluated mesh returns False without replacing obj.data and cleans up temporary empty mesh
    empty_mesh = MagicMock()
    empty_mesh.vertices = []
    bdata_meshes.new_from_object.side_effect = None
    bdata_meshes.new_from_object.return_value = empty_mesh
    rm_calls: list[tuple[object, bool]] = []
    monkeypatch.setattr(
        rh_mod,
        "remove_datablock_safe",
        lambda col, db, *, do_unlink=False, only_if_unused=False, label="": (
            rm_calls.append((db, only_if_unused)) or True
        ),
    )
    assert (
        RecursiveHLODManager.apply_voxel_proxy_shell(
            obj,
            voxel_size_m=0.5,
            context=mock_ctx,
            blend_data=bdata,  # type: ignore[arg-type]
        )
        is False
    )
    assert (empty_mesh, True) in rm_calls

    # 3. Valid remesh replaces obj.data and removes old mesh with only_if_unused=True
    good_mesh = MagicMock()
    good_mesh.vertices = [MagicMock(), MagicMock()]
    old_mesh = obj.data
    bdata_meshes.new_from_object.return_value = good_mesh
    assert (
        RecursiveHLODManager.apply_voxel_proxy_shell(
            obj,
            voxel_size_m=0.5,
            context=mock_ctx,
            blend_data=bdata,  # type: ignore[arg-type]
        )
        is True
    )
    assert obj.data is good_mesh
    assert (old_mesh, True) in rm_calls
    assert "OMNIMESH_HLOD_REMESH" not in mod_store
