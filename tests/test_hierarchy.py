"""
Unit tests for OmniMesh Hierarchy & Multi-Mesh Consolidation Module.
"""

from __future__ import annotations
from typing import TYPE_CHECKING as _TC, Any as _Any

if _TC:
    _MockBase: type[_Any] = object
else:
    _MockBase = object

from typing import Any, cast

from core.exceptions import CollectionHierarchyError, DependencyInjectionError
from core.hierarchy import (
    CollectionCloneDAG,
    MeshMergeEngine,
    get_or_create_engine_import_collection,
    get_rest_world_matrix_for_static,
    safe_remove_collection_objects,
)
from core.mesh_merge import is_merge_excluded_mesh, is_rigged_mesh, merge_static_lod0_meshes
from tests.conftest import MockBlendData, MockMeshObject


class DummyBone(_MockBase):
    def __init__(
        self,
        name: str,
        matrix_local: Any = None,
        use_relative_parent: bool = True,
        length: float = 0.0,
    ):
        self.name = name
        self.use_relative_parent = use_relative_parent
        self.length = length
        self.matrix_local = matrix_local or [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]


class DummyArmatureData(_MockBase):
    def __init__(self, bones: dict[str, DummyBone]):
        self.bones = bones


class DummyArmature(_MockBase):
    def __init__(self, bones: dict[str, DummyBone]):
        self.type = "ARMATURE"
        self.data = DummyArmatureData(bones)
        self.matrix_world = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]


class DummyObject(_MockBase):
    def __init__(self, matrix_world: Any):
        self.type = "MESH"
        self.matrix_world = matrix_world
        self.matrix_parent_inverse = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
        self.matrix_basis = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
        self.material_slots = []
        self.vertex_groups = []
        self.data: Any = None


def test_get_rest_world_matrix_for_static_null():
    assert get_rest_world_matrix_for_static(None, None, "root") is None


def test_get_rest_world_matrix_for_static_no_armature():
    m = [[1, 0, 0, 5], [0, 1, 0, 2], [0, 0, 1, 3], [0, 0, 0, 1]]
    obj = DummyObject(m)
    res = get_rest_world_matrix_for_static(obj, None, "bone")
    assert res == m


def test_get_rest_world_matrix_for_static_missing_bone():
    bones = {"Root": DummyBone("Root")}
    arm = DummyArmature(bones)
    m = [[1, 0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 1], [0, 0, 0, 1]]
    obj = DummyObject(m)
    # Target bone 'Hand' not in armature, fallback to static_obj.matrix_world
    res = get_rest_world_matrix_for_static(obj, arm, "Hand")
    assert res == m


def test_consolidate_and_merge_meshes_null_or_empty():
    bdata = MockBlendData()
    assert MeshMergeEngine.consolidate_and_merge_meshes([], "Merged", blend_data=cast(Any, bdata)) is None
    assert MeshMergeEngine.consolidate_and_merge_meshes(cast(Any, None), "Merged", blend_data=cast(Any, bdata)) is None
    assert (
        MeshMergeEngine.consolidate_and_merge_meshes(cast(Any, [None, object()]), "Merged", blend_data=cast(Any, bdata))
        is None
    )


def test_consolidate_and_merge_meshes_missing_blend_data_fails_closed():
    """Verify consolidate_and_merge_meshes raises DependencyInjectionError when blend_data is omitted."""
    import pytest

    dummy_mesh_obj = DummyObject([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    dummy_mesh_obj.data = object()
    with pytest.raises(DependencyInjectionError, match="blend_data"):
        MeshMergeEngine.consolidate_and_merge_meshes([cast(Any, dummy_mesh_obj)], "Merged", blend_data=cast(Any, None))


def test_collection_clone_dag_sibling_collection_lifecycle():
    """Verify CollectionCloneDAG creates, caches, and reparents sibling collections via MockBlendData."""
    bdata = MockBlendData()
    root_c = bdata.collections.new("Aircraft_LOD0")

    # 1. Tier 0 returns existing base
    c0 = CollectionCloneDAG.get_or_create_sibling_collection(root_c, 0, "Aircraft_LOD0", blend_data=cast(Any, bdata))
    assert c0 is root_c

    # 2. Tier 1 creates new sibling in bdata
    c1 = CollectionCloneDAG.get_or_create_sibling_collection(root_c, 1, "Aircraft", blend_data=cast(Any, bdata))
    assert c1 is not None
    assert c1.name == "Aircraft_LOD1"
    assert bdata.collections.get("Aircraft_LOD1") is c1

    # 3. Idempotent call returns cached instance
    c1_cached = CollectionCloneDAG.get_or_create_sibling_collection(root_c, 1, "Aircraft", blend_data=cast(Any, bdata))
    assert c1_cached is c1

    # 4. Missing blend_data fails closed with DependencyInjectionError
    import pytest

    with pytest.raises(DependencyInjectionError, match="blend_data"):
        CollectionCloneDAG.get_or_create_sibling_collection(root_c, 2, "Aircraft", blend_data=cast(Any, None))
    with pytest.raises(DependencyInjectionError, match="blend_data"):
        CollectionCloneDAG.clone_collection_hierarchy(root_c, root_c, 1, "Aircraft", blend_data=cast(Any, None))
    with pytest.raises(DependencyInjectionError, match="blend_data"):
        CollectionCloneDAG.wrap_loose_objects_into_root_collection([], "Asset", blend_data=cast(Any, None))
    with pytest.raises(DependencyInjectionError, match="blend_data"):
        get_or_create_engine_import_collection(bdata.scenes[0], "Asset", "ROOT", blend_data=cast(Any, None))
    with pytest.raises(DependencyInjectionError, match="blend_data"):
        safe_remove_collection_objects(root_c, blend_data=cast(Any, None))


def test_collection_clone_dag_wrap_loose_objects():
    """Verify wrap_loose_objects_into_root_collection groups objects and creates pivot with MockBlendData."""
    bdata = MockBlendData()
    obj1 = MockMeshObject("Prop1", poly_count=4)
    obj2 = MockMeshObject("Prop2", poly_count=4)

    coll, pivot = CollectionCloneDAG.wrap_loose_objects_into_root_collection(
        [cast(Any, obj1), cast(Any, obj2)],
        "PropAsset",
        blend_data=cast(Any, bdata),
    )
    assert coll is not None
    assert coll.name == "PropAsset"
    assert pivot is not None
    assert pivot.name == "PropAsset_Pivot"
    assert bdata.collections.get("PropAsset") is coll
    assert bdata.objects.get("PropAsset_Pivot") is pivot


def test_get_or_create_engine_import_collection_with_blend_data():
    """Verify engine import collections create root and nested subcollections via BlendData."""
    bdata = MockBlendData()
    scene = bdata.scenes[0]

    spatial_col = get_or_create_engine_import_collection(
        scene,
        "Vehicle",
        "SPATIAL",
        blend_data=cast(Any, bdata),
    )
    assert spatial_col is not None
    assert spatial_col.name == "Vehicle_Spatial"
    assert bdata.collections.get("Vehicle") is not None
    assert bdata.collections.get("Vehicle_Config") is not None
    assert bdata.collections.get("Vehicle_Spatial") is spatial_col


def test_safe_remove_collection_objects_with_blend_data():
    """Verify safe_remove_collection_objects cleans collection and deallocates datablocks via BlendData."""
    bdata = MockBlendData()
    col = bdata.collections.new("Temp_Col")
    obj = bdata.objects.new("Temp_Obj")
    col.objects.link(obj)

    removed = safe_remove_collection_objects(col, blend_data=cast(Any, bdata))
    assert removed == 1
    assert bdata.objects.get("Temp_Obj") is None


def test_pivot_preservation_di_without_bpy_data(monkeypatch):
    from unittest.mock import MagicMock
    import core.pivot as pivot_mod

    monkeypatch.setattr(pivot_mod, "bpy", MagicMock())
    """Verify clone_pivot_empty functions with explicit BlendData injection."""
    from core.pivot import PivotPreservationEngine
    from tests.conftest import MockBlendData

    bdata = MockBlendData()
    tgt_col = bdata.collections.new("Asset_LOD1")
    pivot = PivotPreservationEngine.clone_pivot_empty(None, tgt_col, 1, "Asset", blend_data=cast(Any, bdata))
    assert pivot is not None
    assert pivot.name == "Asset_LOD1_Pivot"
    assert bdata.objects.get("Asset_LOD1_Pivot") is pivot


# ==============================================================================
# Negative & Boundary Fail-Fast Tests
# ==============================================================================


def test_get_or_create_engine_import_collection_root_link_failure_raises(monkeypatch):
    import pytest
    from unittest.mock import MagicMock

    bdata = MockBlendData()
    scene = bdata.scenes[0]
    # Existing collection not in scene, link raises RuntimeError
    bdata.collections.new("BrokenAsset")
    scene.collection.children.link = MagicMock(side_effect=RuntimeError("Link failed"))  # type: ignore[assignment]

    with pytest.raises(CollectionHierarchyError, match="Root collection link failed"):
        get_or_create_engine_import_collection(scene, "BrokenAsset", "SPATIAL", blend_data=cast(Any, bdata))


def test_get_or_create_engine_import_collection_config_link_failure_raises(monkeypatch):
    import pytest
    from unittest.mock import MagicMock

    bdata = MockBlendData()
    scene = bdata.scenes[0]
    # Create root and config collections beforehand so config link fails
    root_col = bdata.collections.new("Vehicle")
    scene.collection.children.link(root_col)
    bdata.collections.new("Vehicle_Config")
    root_col.children.link = MagicMock(side_effect=RuntimeError("Config link failed"))  # type: ignore[assignment]

    with pytest.raises(CollectionHierarchyError, match="Config collection link failed"):
        get_or_create_engine_import_collection(scene, "Vehicle", "SPATIAL", blend_data=cast(Any, bdata))


def test_safe_remove_collection_objects_removal_failure_raises():
    import pytest
    from unittest.mock import MagicMock

    bdata = MockBlendData()
    col = bdata.collections.new("Temp_Col")
    obj = bdata.objects.new("Faulty_Obj")
    col.objects.link(obj)

    bdata.objects.remove = MagicMock(side_effect=RuntimeError("Object locked"))  # type: ignore[assignment]

    with pytest.raises(CollectionHierarchyError, match="Safe object removal failed"):
        safe_remove_collection_objects(col, blend_data=cast(Any, bdata))


def _make_rig_check_obj(
    name: str,
    *,
    obj_type: str = "MESH",
    parent_type: str = "OBJECT",
    parent: Any = None,
    modifiers: list[Any] | None = None,
    constraints: list[Any] | None = None,
    armature: Any = None,
    shape_keys: Any = None,
    action: Any = None,
    children: list[Any] | None = None,
) -> Any:
    from unittest.mock import MagicMock

    obj = MagicMock()
    obj.name = name
    obj.type = obj_type
    obj.parent_type = parent_type
    obj.parent = parent
    obj.modifiers = modifiers if modifiers is not None else []
    obj.constraints = constraints if constraints is not None else []
    obj.find_armature.return_value = armature
    obj.data = MagicMock(users=0, shape_keys=shape_keys)
    obj.animation_data = MagicMock(action=action) if action is not None else None
    obj.children = children if children is not None else []
    obj.matrix_world = MagicMock()
    obj.matrix_world.copy.return_value = obj.matrix_world
    obj.matrix_world.inverted.return_value = obj.matrix_world
    obj.get.side_effect = lambda _k, default=None: default
    return obj


def test_is_rigged_mesh_detection():
    """Verify is_rigged_mesh detects bone-parented, constraint-rigged, and ancestor-rigged meshes."""
    from types import SimpleNamespace

    static_obj = _make_rig_check_obj("StaticHull")
    assert is_rigged_mesh(static_obj) is False
    assert is_merge_excluded_mesh(static_obj) is False

    bone_parented = _make_rig_check_obj("PropBone", parent_type="BONE")
    assert is_rigged_mesh(bone_parented) is True

    arm_parented = _make_rig_check_obj(
        "PropArmParent",
        parent=SimpleNamespace(
            type="ARMATURE", parent=None, modifiers=[], constraints=[], parent_type="OBJECT", find_armature=lambda: None
        ),
    )
    assert is_rigged_mesh(arm_parented) is True

    mod_rigged = _make_rig_check_obj("SkinnedBody", modifiers=[SimpleNamespace(type="ARMATURE")])
    assert is_rigged_mesh(mod_rigged) is True

    found_arm = _make_rig_check_obj("ImplicitRig", armature=object())
    assert is_rigged_mesh(found_arm) is True

    con_arm = _make_rig_check_obj("ConstrainedArm", constraints=[SimpleNamespace(type="ARMATURE")])
    assert is_rigged_mesh(con_arm) is True

    con_child_of = _make_rig_check_obj(
        "ConstrainedChildOf",
        constraints=[SimpleNamespace(type="CHILD_OF", target=SimpleNamespace(type="ARMATURE"))],
    )
    assert is_rigged_mesh(con_child_of) is True

    rigged_ancestor = _make_rig_check_obj("BoneParentEmpty", obj_type="EMPTY", parent_type="BONE")
    child_under_bone = _make_rig_check_obj("HelmetUnderEmpty", parent=rigged_ancestor)
    assert is_rigged_mesh(child_under_bone) is True

    shape_keyed = _make_rig_check_obj("MorphMesh", shape_keys=object())
    assert is_rigged_mesh(shape_keyed) is False
    assert is_merge_excluded_mesh(shape_keyed) is True

    animated = _make_rig_check_obj("AnimatedMesh", action=object())
    assert is_rigged_mesh(animated) is False
    assert is_merge_excluded_mesh(animated) is True


def test_merge_static_lod0_meshes_merges_static_and_excludes_rigged(monkeypatch):
    """Verify merge_static_lod0_meshes merges unrigged parts, reparents children, and guards failures/exclusions."""
    from unittest.mock import MagicMock
    import core.mesh_merge as mesh_merge_mod

    monkeypatch.setattr(mesh_merge_mod, "bpy", MagicMock())

    bdata = MockBlendData()
    col = bdata.collections.new("Hangars_LOD0")
    child_socket = _make_rig_check_obj("Socket_NavLight", obj_type="EMPTY")
    pivot_child = _make_rig_check_obj("Pivot_Empty", obj_type="EMPTY")
    s1 = _make_rig_check_obj("Wall_A", children=[child_socket, pivot_child])
    s2 = _make_rig_check_obj("Wall_B")
    rigged = _make_rig_check_obj("Flag_Cloth", modifiers=[MagicMock(type="ARMATURE")])
    shape_keyed = _make_rig_check_obj("BlendFace", shape_keys=object())

    for obj in (s1, s2, rigged, shape_keyed):
        bdata.objects[obj.name] = obj
        bdata.meshes[f"{obj.name}_Mesh"] = obj.data

    merged_obj = _make_rig_check_obj("Hangars_LOD0", parent=pivot_child)
    pivot_child.parent = s1
    bdata.objects[merged_obj.name] = merged_obj

    # 1. Negative: only 1 static + rigged -> nothing merged
    res_objs, merged_cnt, excluded_cnt = merge_static_lod0_meshes(
        [s1, rigged],
        "Hangars_LOD0",
        target_collection=cast(Any, col),
        blend_data=cast(Any, bdata),
    )
    assert res_objs == [s1, rigged]
    assert merged_cnt == 0
    assert excluded_cnt == 1

    # 2. Negative: consolidate_and_merge_meshes returning None preserves all sources
    monkeypatch.setattr(MeshMergeEngine, "consolidate_and_merge_meshes", lambda *a, **kw: None)
    res_fail, merged_cnt, excluded_cnt = merge_static_lod0_meshes(
        [s1, s2, rigged],
        "Hangars_LOD0",
        target_collection=cast(Any, col),
        blend_data=cast(Any, bdata),
    )
    assert res_fail == [s1, s2, rigged]
    assert merged_cnt == 0
    assert excluded_cnt == 1
    assert bdata.objects.get("Wall_A") is s1

    # 3. Mixed: 2 static + rigged + shape-keyed -> static merged, child reparented, pivot ancestor detached (no loop)
    monkeypatch.setattr(MeshMergeEngine, "consolidate_and_merge_meshes", lambda *a, **kw: merged_obj)
    out_objs, merged_cnt, excluded_cnt = merge_static_lod0_meshes(
        [s1, s2, rigged, shape_keyed],
        "Hangars_LOD0",
        target_collection=cast(Any, col),
        pivot_obj=pivot_child,
        blend_data=cast(Any, bdata),
    )
    assert out_objs == [merged_obj, rigged, shape_keyed]
    assert merged_cnt == 2
    assert excluded_cnt == 2
    assert merged_obj in col.objects
    assert child_socket.parent is merged_obj
    assert pivot_child.parent is None
    assert bdata.objects.get("Wall_A") is None
    assert bdata.objects.get("Wall_B") is None
    assert bdata.objects.get("Flag_Cloth") is rigged
    assert bdata.objects.get("BlendFace") is shape_keyed


def test_hierarchy_guard_aabb_pivot_variant_and_datablock_cleanup() -> None:
    """Verify LayerCollectionGuard path-keying/restore, AABB midpoint pivot, longest variant, and orphan cleanup."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock
    from core.hierarchy import LayerCollectionGuard

    # 1. LayerCollectionGuard keys by path and unhides + restores ancestor & child even with ReferenceError child
    leaf_shared_a = SimpleNamespace(
        collection=SimpleNamespace(name="Shared"), exclude=True, hide_viewport=True, children=[]
    )
    leaf_shared_b = SimpleNamespace(
        collection=SimpleNamespace(name="Shared"), exclude=True, hide_viewport=True, children=[]
    )
    branch_a = SimpleNamespace(
        collection=SimpleNamespace(name="BranchA"), exclude=True, hide_viewport=True, children=[leaf_shared_a]
    )
    branch_b = SimpleNamespace(
        collection=SimpleNamespace(name="BranchB"), exclude=True, hide_viewport=True, children=[leaf_shared_b]
    )
    root_lc = SimpleNamespace(
        collection=SimpleNamespace(name="Scene Collection"),
        exclude=False,
        hide_viewport=False,
        children=[branch_a, branch_b],
    )
    vl = SimpleNamespace(layer_collection=root_lc)
    target_col = SimpleNamespace(name="Shared")

    class _StaleLayerNode:
        @property
        def collection(self) -> Any:
            raise ReferenceError("gone")

    with LayerCollectionGuard(vl, [target_col]):  # type: ignore[arg-type,list-item]
        assert branch_a.exclude is False and branch_a.hide_viewport is False
        assert leaf_shared_a.exclude is False and leaf_shared_a.hide_viewport is False
        assert leaf_shared_b.exclude is False and leaf_shared_b.hide_viewport is False
        # Inject stale child before __exit__
        branch_b.children.append(_StaleLayerNode())
    assert branch_a.exclude is True and branch_a.hide_viewport is True
    assert leaf_shared_a.exclude is True and leaf_shared_a.hide_viewport is True

    # 2. AABB midpoint pivot ignores dense vertex cluster skewing
    bdata = MockBlendData()
    dense_cluster = [(-10.0, 0.0, 2.0) for _ in range(100)] + [(10.0, 4.0, -1.0)]
    skew_obj = MockMeshObject("SkewMesh", poly_count=1)
    skew_obj.data.vertices = [SimpleNamespace(co=p) for p in dense_cluster]
    skew_obj.matrix_world = MagicMock()
    skew_obj.matrix_world.__matmul__.side_effect = lambda co: co
    _coll, pivot = CollectionCloneDAG.wrap_loose_objects_into_root_collection(
        [cast(Any, skew_obj)], "SkewAsset", blend_data=cast(Any, bdata)
    )
    assert pivot is not None
    assert (pivot.location[0], pivot.location[1], pivot.location[2]) == (0.0, 2.0, -1.0)

    # 3. Longest-prefix variant match picks "Car_Sport" over "Car"
    scene = bdata.scenes[0]
    scene.collection.children.link(bdata.collections.new("Car"))
    scene.collection.children.link(bdata.collections.new("Car_Sport"))
    variant_col = get_or_create_engine_import_collection(scene, "Car_Sport_GT", "ROOT", blend_data=cast(Any, bdata))
    assert variant_col is not None
    assert variant_col["_omnimesh_role"] == "VARIANT"
    assert variant_col["_omnimesh_parent"] == "Car_Sport"
    assert variant_col["_omnimesh_variant_id"] == "GT"

    # 4. safe_remove_collection_objects cleans up ARMATURE, LIGHT, CAMERA single-user datablocks
    cleanup_col = bdata.collections.new("Cleanup_Col")
    for otype, cont_attr, uname in (
        ("ARMATURE", "armatures", "ArmData"),
        ("LIGHT", "lights", "LightData"),
        ("CAMERA", "cameras", "CamData"),
    ):
        db = MagicMock(users=1)
        db.name = uname
        getattr(bdata, cont_attr)[uname] = db
        obj = bdata.objects.new(f"Obj_{otype}")
        obj.type = otype
        obj.data = db
        cleanup_col.objects.link(obj)
    assert safe_remove_collection_objects(cleanup_col, blend_data=cast(Any, bdata)) == 3
    assert bdata.armatures.get("ArmData") is None
    assert bdata.lights.get("LightData") is None
    assert bdata.cameras.get("CamData") is None
