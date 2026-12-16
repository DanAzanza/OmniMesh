"""
Unit tests for OmniMesh Decimation & Simplification Engine.
"""

from __future__ import annotations
from typing import TYPE_CHECKING as _TC, Any as _Any, cast

if _TC:
    _MockBase: type[_Any] = object
else:
    _MockBase = object

from unittest.mock import MagicMock, patch
import pytest

from core.decimator import MeshDecimator
from core.exceptions import DecimationError
from core.lod_generator import generate_all_lods


from tests.conftest import MockBMesh, MockEdge, MockFace, MockVert


def test_tag_boundaries_and_uv_seams_null():
    assert MeshDecimator.tag_boundaries_and_uv_seams(None) == set()
    assert MeshDecimator.tag_boundaries_and_uv_seams(MagicMock(verts=None)) == set()


def test_tag_boundaries_and_uv_seams_corrupted_bmesh_raises():
    """Verify corrupted BMesh tables fail fast with DecimationError instead of silent empty return."""
    bm = MagicMock()
    bm.verts = MagicMock()
    bm.edges = MagicMock()
    bm.faces = MagicMock()
    bm.verts.ensure_lookup_table.side_effect = RuntimeError("Corrupted BMesh state")

    with pytest.raises(DecimationError) as exc_info:
        MeshDecimator.tag_boundaries_and_uv_seams(bm)
    assert "Corrupted BMesh state" in str(exc_info.value)


def test_tag_boundaries_and_uv_seams_with_boundaries_and_materials():
    v0 = MockVert(0, (0, 0, 0))
    v1 = MockVert(1, (1, 0, 0))
    v2 = MockVert(2, (1, 1, 0))
    v3 = MockVert(3, (0, 1, 0))

    e01 = MockEdge((v0, v1), is_boundary=True)
    e12 = MockEdge((v1, v2), seam=True)
    e23 = MockEdge((v2, v3), smooth=False)
    e30 = MockEdge((v3, v0), is_boundary=False)

    f1 = MockFace([v0, v1, v2], material_index=0)
    f2 = MockFace([v0, v2, v3], material_index=1)
    e30.link_faces = [f1, f2]

    bm = MockBMesh([v0, v1, v2, v3], [e01, e12, e23, e30], [f1, f2])

    pinned = MeshDecimator.tag_boundaries_and_uv_seams(bm)
    # v0, v1 tagged by boundary e01
    assert 0 in pinned
    assert 1 in pinned
    # v1, v2 tagged by seam e12
    assert 2 in pinned
    # v2, v3 tagged by sharp e23
    assert 3 in pinned


def test_tag_boundaries_uv_discontinuity():
    v0 = MockVert(0)
    v1 = MockVert(1)
    e01 = MockEdge((v0, v1), is_boundary=False)

    f1 = MockFace([v0, v1], material_index=0)
    f2 = MockFace([v0, v1], material_index=0)
    e01.link_faces = [f1, f2]

    # UV discontinuity on v0
    f1.loops[0]._uv_data[0] = MagicMock(uv=(0.0, 0.0))
    f2.loops[0]._uv_data[0] = MagicMock(uv=(1.0, 1.0))
    f1.loops[1]._uv_data[0] = MagicMock(uv=(0.5, 0.5))
    f2.loops[1]._uv_data[0] = MagicMock(uv=(0.5, 0.5))

    bm = MockBMesh([v0, v1], [e01], [f1, f2])
    pinned = MeshDecimator.tag_boundaries_and_uv_seams(bm)
    assert 0 in pinned
    assert 1 in pinned


def test_apply_planar_limited_dissolve_null_or_zero(monkeypatch):
    mock_bmesh = MagicMock()
    monkeypatch.setattr("core.decimator.bmesh", mock_bmesh)
    assert MeshDecimator.apply_planar_limited_dissolve(None, 0.0) is None
    assert MeshDecimator.apply_planar_limited_dissolve(None, 0.5) is None
    mock_bm = MagicMock()
    mock_bm.faces = []
    assert MeshDecimator.apply_planar_limited_dissolve(mock_bm, 0.5) is None
    mock_bmesh.ops.dissolve_limit.assert_not_called()


def test_apply_planar_limited_dissolve_failure_raises(monkeypatch):
    """Verify planar limited dissolve failure raises typed DecimationError."""
    mock_bmesh = MagicMock()
    mock_bmesh.ops.dissolve_limit.side_effect = RuntimeError("BMesh internal dissolve fault")
    monkeypatch.setattr("core.decimator.bmesh", mock_bmesh)

    bm = MagicMock()
    bm.verts = MagicMock()
    bm.edges = MagicMock()
    bm.faces = MagicMock()
    bm.faces.__len__.return_value = 4
    bm.edges.__len__.return_value = 6
    bm.edges.__getitem__.return_value = []
    bm.verts.__getitem__.return_value = []

    with pytest.raises(DecimationError) as exc_info:
        MeshDecimator.apply_planar_limited_dissolve(bm, 0.5)
    assert "BMesh internal dissolve fault" in str(exc_info.value)


def test_inject_curvature_weights_null_and_mock():
    MeshDecimator.inject_curvature_weights(None, None, set())

    mock_obj = MagicMock()
    mock_obj.vertex_groups.get.return_value = None
    mock_vg = MagicMock()
    mock_vg.index = 0
    mock_obj.vertex_groups.new.return_value = mock_vg

    v0 = MockVert(0)
    v1 = MockVert(1)
    e01 = MockEdge((v0, v1))
    f1 = MockFace([v0, v1], normal=(0, 0, 1))
    f2 = MockFace([v0, v1], normal=(0, 1, 0))
    e01.link_faces = [f1, f2]

    bm = MockBMesh([v0, v1], [e01], [f1, f2])
    bm.verts.layers.deform.verify.return_value = 0

    MeshDecimator.inject_curvature_weights(mock_obj, bm, pinned_vert_indices={1})
    # Pinned vertex receives weight 1.0
    assert v1._deform_dict[0] == 1.0


def test_execute_decimate_qem_guards():
    # Null or non-mesh
    MeshDecimator.execute_decimate_qem(None, 0.5)
    mock_obj = MagicMock()
    mock_obj.type = "EMPTY"
    MeshDecimator.execute_decimate_qem(mock_obj, 0.5)

    # Ratio >= 0.999 (should clean vertex group and return)
    mock_mesh_obj = MagicMock()
    mock_mesh_obj.type = "MESH"
    mock_vg = MagicMock()
    mock_mesh_obj.vertex_groups.get.return_value = mock_vg
    MeshDecimator.execute_decimate_qem(mock_mesh_obj, 1.0)
    mock_mesh_obj.vertex_groups.remove.assert_called_with(mock_vg)

    MeshDecimator.reset_shape_keys_to_basis(None)
    MeshDecimator.purge_all_shape_keys(None)

    mock_obj = MagicMock()
    mock_kb1 = MagicMock(value=0.75)
    mock_kb2 = MagicMock(value=0.5)
    mock_obj.data.shape_keys.key_blocks = [mock_kb1, mock_kb2]

    MeshDecimator.reset_shape_keys_to_basis(mock_obj)
    assert mock_kb1.value == 0.0
    assert mock_kb2.value == 0.0


def test_purge_all_shape_keys_cow_isolation_and_error_handling(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify purge_all_shape_keys copies shared mesh data first, uses temp_override, and raises DecimationError."""
    mock_bpy = MagicMock()
    monkeypatch.setattr("core.decimator.bpy", mock_bpy)

    shared_mesh = MagicMock()
    shared_mesh.users = 2
    shared_kb = MagicMock(value=0.9)
    shared_mesh.shape_keys.key_blocks = [shared_kb]

    unique_mesh = MagicMock()
    unique_mesh.users = 1
    unique_kb = MagicMock(value=0.9)
    unique_mesh.shape_keys = MagicMock(key_blocks=[unique_kb])
    shared_mesh.copy.return_value = unique_mesh

    obj = MagicMock()
    obj.name = "HeroHead"
    obj.data = shared_mesh

    ctx = MagicMock()
    MeshDecimator.purge_all_shape_keys(obj, context=ctx)
    assert obj.data is unique_mesh
    assert unique_kb.value == 0.0
    assert shared_kb.value == 0.9
    ctx.temp_override.assert_called_once_with(active_object=obj, object=obj, selected_objects=[obj])
    obj.shape_key_clear.assert_called_once()
    mock_bpy.ops.object.shape_key_remove.assert_called_once_with(all=True)

    # Error propagation -> DecimationError
    obj_err = MagicMock()
    obj_err.name = "BrokenKeys"
    obj_err.data.users = 1
    obj_err.data.shape_keys = MagicMock(key_blocks=[])
    obj_err.shape_key_clear.side_effect = RuntimeError("locked datablock")
    with pytest.raises(DecimationError, match="BrokenKeys"):
        MeshDecimator.purge_all_shape_keys(obj_err)


def test_temporary_vertex_group_context_manager():
    from core.decimator import temporary_vertex_group

    mock_obj = MagicMock()
    mock_vg = MagicMock()
    mock_obj.vertex_groups.get.return_value = mock_vg

    with temporary_vertex_group(mock_obj, "TestGroup"):
        pass

    mock_obj.vertex_groups.remove.assert_called_once_with(mock_vg)

    # Test exception safety
    mock_obj.vertex_groups.reset_mock()
    try:
        with temporary_vertex_group(mock_obj, "TestGroup"):
            raise ValueError("Test error inside context")
    except ValueError:
        pass

    mock_obj.vertex_groups.remove.assert_called_once_with(mock_vg)


def test_lod_generator_graceful_handling(monkeypatch):
    """Verify generate_all_lods handles None/empty context and objects defensively."""
    from tests.conftest import MockBlendData

    bdata = MockBlendData()
    success, msg = generate_all_lods(context=None, props=None, mesh_objs=[], blend_data=bdata)
    assert success is True  # Blender context not available in headless test mock
    assert "not available" in msg.lower()

    # Verify handling with empty mesh list when bpy is present
    monkeypatch.setattr("core.lod_generator.bpy", MagicMock())
    mock_ctx = MagicMock()
    mock_props = MagicMock()
    mock_props.lods = []
    success, msg = generate_all_lods(context=mock_ctx, props=mock_props, mesh_objs=[], blend_data=bdata)
    assert success is False
    assert "no mesh objects" in msg.lower()


def test_lod_generator_exception_rollback_and_pose_restoration(monkeypatch):
    """Verify generate_all_lods restores armature pose_position and returns failure cleanly on error."""
    from tests.conftest import MockBlendData

    monkeypatch.setattr("core.lod_generator.bpy", MagicMock())
    monkeypatch.setattr(
        "core.lod_generator.CollectionCloneDAG.wrap_loose_objects_into_root_collection",
        MagicMock(side_effect=RuntimeError("Simulated DAG failure")),
    )

    mock_ctx = MagicMock()
    mock_ctx.collection = None
    mock_props = MagicMock()
    mock_tier = MagicMock()
    mock_tier.screen_size_pct = 50.0
    mock_props.lods = [mock_tier]

    mock_armature = MagicMock()
    mock_armature.type = "ARMATURE"
    mock_armature.data.pose_position = "POSE"

    broken_obj = MagicMock()
    broken_obj.name = "SM_Broken"
    broken_obj.type = "MESH"
    broken_obj.data = None
    broken_obj.users_collection = []

    success, msg = generate_all_lods(
        context=mock_ctx,
        props=mock_props,
        mesh_objs=[broken_obj],
        armature_obj=mock_armature,
        blend_data=MockBlendData(),
    )
    # Must fail safely without uncaught exception and restore pose_position
    assert success is False
    assert "simulated dag failure" in msg.lower()
    assert mock_armature.data.pose_position == "POSE"


def test_execute_decimate_qem_raises_decimation_error_on_apply_failure(monkeypatch):
    """Verify execute_decimate_qem fails fast and raises DecimationError when modifier apply fails."""
    import pytest
    from core.exceptions import DecimationError

    mock_bpy = MagicMock()
    monkeypatch.setattr("core.decimator.bpy", mock_bpy)

    mock_obj = MagicMock()
    mock_obj.name = "SM_Hero"
    mock_obj.type = "MESH"
    mock_obj.data.users = 1
    mock_mod = MagicMock()
    mock_mod.name = "OmniMesh_Decimate"
    mock_modifiers = MagicMock()
    mock_modifiers.new.return_value = mock_mod
    mock_modifiers.__contains__.return_value = True
    mock_obj.modifiers = mock_modifiers

    # Simulate Blender modifier apply raising RuntimeError
    mock_bpy.ops.object.modifier_apply.side_effect = RuntimeError("Context incorrect for modifier apply")

    with pytest.raises(DecimationError) as exc_info:
        MeshDecimator.execute_decimate_qem(mock_obj, 0.5)

    assert "Context incorrect for modifier apply" in str(exc_info.value)
    assert "SM_Hero" in str(exc_info.value)
    # Ensure broken modifier was removed
    mock_obj.modifiers.remove.assert_called_with(mock_mod)


def test_lod_generator_pure_di_with_mock_blend_data(monkeypatch):
    """Verify generate_all_lods accepts injected BlendData without global bpy.data."""
    from tests.conftest import MockBlendData

    monkeypatch.setattr("core.lod_generator.bpy", MagicMock())
    bdata = MockBlendData()
    mock_ctx = MagicMock()
    mock_ctx.blend_data = bdata

    # Empty meshes -> fails safely with expected error message
    success, msg = generate_all_lods(context=mock_ctx, props=None, mesh_objs=[], blend_data=bdata)
    assert success is False
    assert "no mesh objects" in msg.lower()


def test_apply_planar_limited_dissolve_forwards_custom_delimit(monkeypatch):
    """Verify apply_planar_limited_dissolve passes custom delimit sets cleanly to bmesh.ops.dissolve_limit."""
    import math

    class _BMSeq(list):
        def ensure_lookup_table(self) -> None:
            pass

        def index_update(self) -> None:
            pass

    mock_bmesh = MagicMock()
    monkeypatch.setattr("core.decimator.bmesh", mock_bmesh)
    bm = MagicMock()
    bm.verts = _BMSeq([MagicMock()])
    bm.faces = _BMSeq([MagicMock(), MagicMock()])
    bm.edges = _BMSeq([MagicMock()])

    MeshDecimator.apply_planar_limited_dissolve(bm, math.radians(3.0), delimit={"SEAM", "SHARP", "MATERIAL"})
    mock_bmesh.ops.dissolve_limit.assert_called_once()
    assert mock_bmesh.ops.dissolve_limit.call_args.kwargs["delimit"] == {"SEAM", "SHARP", "MATERIAL"}


def test_far_tier_applies_planar_dissolve_and_relaxes_uv_delimit(monkeypatch):
    """Verify tiers below 15% screen run gentle planar dissolve and drop UV delimit below 10%."""
    import math
    from types import SimpleNamespace
    from unittest.mock import patch

    import core.lod_generator as lg_mod
    import core.lod_setup as lod_setup_mod

    class _Vec3:
        def __init__(self, x: float, y: float, z: float) -> None:
            self.x, self.y, self.z = x, y, z

        def __getitem__(self, idx: int) -> float:
            return (self.x, self.y, self.z)[idx]

    def _mk_mesh(name: str, poly_count: int) -> MagicMock:
        p = MagicMock(vertices=(0, 1, 2))
        data = MagicMock(polygons=[p] * poly_count, vertices=[MagicMock(co=(0.0, 0.0, 0.0))], shape_keys=None)
        return MagicMock(
            name=name,
            type="MESH",
            data=data,
            users_collection=[],
            modifiers=[],
            material_slots=[],
            vertex_groups=[],
            bound_box=[(-1.0, -1.0, -1.0), (1.0, 1.0, 1.0)],
            lod_tool=MagicMock(),
            matrix_world=MagicMock(to_scale=MagicMock(return_value=(1.0, 1.0, 1.0))),
        )

    lod0_obj = _mk_mesh("Camaro", 1000)
    lod1_obj = _mk_mesh("Camaro_LOD1", 1000)
    lod2_obj = _mk_mesh("Camaro_LOD2", 1000)
    lod0_obj.copy.return_value, lod0_obj.data.copy.return_value = lod1_obj, lod1_obj.data
    lod1_obj.copy.return_value, lod1_obj.data.copy.return_value = lod2_obj, lod2_obj.data

    def _mk_tier(s: float, t: float) -> SimpleNamespace:
        return SimpleNamespace(
            screen_size_pct=s,
            target_tris_pct=t,
            distance_m=15.0,
            actual_tris=0,
            actual_triangles=0,
            mat_slots_count=0,
            generated_obj=None,
            state="PLANNED",
            target_tris=0,
            is_impostor=False,
        )

    props = SimpleNamespace(
        lods=[_mk_tier(100.0, 100.0), _mk_tier(50.0, 50.0), _mk_tier(6.25, 6.25)],
        tau_sse=0.08,
        enable_occlusion_culling=False,
        occlusion_lod_start=1,
        occlusion_ray_density=16,
        occlusion_evaluate_alpha=False,
        enable_slender_culling=True,
        preserve_silhouette=True,
        preserve_slot_indexing=True,
        enable_bone_pruning=False,
        max_bone_influences=4,
        purge_shape_keys=False,
        pin_uv_seams=True,
        pin_material_borders=True,
        msfs_preserve_decals=False,
        enable_impostor_lod=False,
        impostor_replace_last_lod=False,
        lod_preset_budget_mode="PERCENTAGE",
        last_culled_slender_count=0,
        last_generated_base_tris=0,
        last_generated_final_tris=0,
        last_generated_reduction_pct=0.0,
        last_generated_tier_count=0,
    )
    ctx = MagicMock()
    ctx.scene.camera = None
    ctx.scene.render.resolution_x = 1920
    ctx.scene.render.resolution_y = 1080
    ctx.scene.unit_settings.scale_length = 1.0
    fake_bm_inst = MagicMock()
    fake_bm_inst.faces = [MagicMock(verts=[0, 1, 2]) for _ in range(1000)]
    fake_bm = MagicMock()
    fake_bm.new.return_value = fake_bm_inst

    with (
        patch.object(lg_mod, "bpy", MagicMock()),
        patch.object(lg_mod, "bmesh", fake_bm),
        patch.object(lod_setup_mod, "Vector", lambda b: _Vec3(b[0], b[1], b[2])),
        patch.object(
            lg_mod.CollectionCloneDAG,
            "wrap_loose_objects_into_root_collection",
            return_value=(MagicMock(), MagicMock()),
        ),
        patch.object(lg_mod.CollectionCloneDAG, "get_or_create_sibling_collection", return_value=MagicMock()),
        patch.object(lg_mod.CollectionCloneDAG, "clone_collection_hierarchy", return_value={"pivot": MagicMock()}),
        patch.object(lg_mod.MeshSanitizer, "sanitize_mesh_full", return_value={}),
        patch.object(lg_mod.SlenderFeatureCuller, "cull_slender_features", return_value={"culled_islands": 0}),
        patch.object(lg_mod.MeshDecimator, "apply_planar_limited_dissolve") as m_planar,
        patch.object(lg_mod.MeshDecimator, "execute_decimate_qem") as m_qem,
        patch.object(lg_mod.MaterialOptimizer, "consolidate_micro_materials"),
        patch.object(lg_mod.NormalManager, "reproject_custom_split_normals"),
    ):
        ok, _ = generate_all_lods(ctx, cast(_Any, props), [lod0_obj], base_name="Camaro", blend_data=MagicMock())
        assert ok is True
        m_planar.assert_called_once()
        angle_rad = m_planar.call_args.args[1]
        assert math.radians(1.0) - 1e-5 <= angle_rad <= math.radians(5.0) + 1e-5
        assert m_planar.call_args.kwargs["delimit"] == {"SEAM", "SHARP", "MATERIAL"}
        assert m_qem.call_count == 2
        assert m_qem.call_args_list[0].kwargs["delimit"] == {"UV", "MATERIAL"}
        assert m_qem.call_args_list[1].kwargs["delimit"] == {"MATERIAL"}


def test_inject_curvature_weights_vectorized_parity_and_boundaries() -> None:
    """Verify vectorized (>2000 verts) curvature path matches scalar math, handles 0-face clouds and degenerate normals."""
    import math

    # 1. Dense cloud (>2000 verts) with 2 faces meeting at 90 deg + 1 zero-normal face + OOB pinned indices
    num_verts = 2005
    verts = [MockVert(i) for i in range(num_verts)]
    e_crease = MockEdge((verts[0], verts[1]))
    e_zero = MockEdge((verts[2], verts[3]))
    f_up = MockFace([verts[0], verts[1]], normal=(0.0, 0.0, 1.0))
    f_side = MockFace([verts[0], verts[1]], normal=(0.0, 1.0, 0.0))
    f_deg = MockFace([verts[2], verts[3]], normal=(0.0, 0.0, 0.0))
    f_up.index, f_side.index, f_deg.index = 0, 1, 2
    e_crease.link_faces = [f_up, f_side]
    e_zero.link_faces = [f_up, f_deg]

    bm_dense = MockBMesh(verts, [e_crease, e_zero], [f_up, f_side, f_deg])
    bm_dense.verts.layers.deform.verify.return_value = 0

    mock_obj = MagicMock()
    mock_obj.vertex_groups.get.return_value = None
    mock_obj.vertex_groups.new.return_value = MagicMock(index=0)

    # Pinned includes valid idx 10 plus negative/OOB indices which must be ignored safely
    MeshDecimator.inject_curvature_weights(mock_obj, bm_dense, pinned_vert_indices={-3, 10, 99999})
    expected_90_weight = math.acos(0.0) / math.pi  # 0.5
    assert math.isclose(verts[0]._deform_dict[0], expected_90_weight, rel_tol=1e-5)
    assert math.isclose(verts[1]._deform_dict[0], expected_90_weight, rel_tol=1e-5)
    assert verts[2]._deform_dict[0] == 0.0
    assert verts[10]._deform_dict[0] == 1.0

    # 2. Dense 0-face point cloud (>2000 verts, 0 faces) must not crash in np.linalg.norm
    cloud_verts = [MockVert(i) for i in range(2002)]
    bm_cloud = MockBMesh(cloud_verts, [], [])
    bm_cloud.verts.layers.deform.verify.return_value = 0
    MeshDecimator.inject_curvature_weights(mock_obj, bm_cloud, pinned_vert_indices={0})
    assert cloud_verts[0]._deform_dict[0] == 1.0
    assert cloud_verts[1]._deform_dict[0] == 0.0


class _VGDict(dict[str, _Any]):
    """Simple test vertex group dictionary supporting get/new/remove."""

    def __init__(self, initial: dict[str, _Any], fresh_factory: _Any) -> None:
        super().__init__(initial)
        self._fresh = fresh_factory

    def new(self, name: str) -> _Any:
        self[name] = self._fresh
        return self._fresh

    def remove(self, vg: _Any) -> None:
        for k, val in list(self.items()):
            if val is vg:
                del self[k]


def test_lock_chunk_boundaries_extracts_and_clears_stale_group(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify lock_chunk_boundaries tags sorted boundary indices, clears stale groups, and fails fast."""
    v0, v1, v2 = MockVert(0), MockVert(1), MockVert(2)
    e_bound = MockEdge((v0, v1), is_boundary=True)
    e_inner = MockEdge((v1, v2), is_boundary=False)
    bm_open = MockBMesh([v0, v1, v2], [e_bound, e_inner], [])
    bm_open.from_mesh = MagicMock()

    mock_bmesh_mod = MagicMock()
    mock_bmesh_mod.new.return_value = bm_open
    monkeypatch.setattr("core.decimator.bmesh", mock_bmesh_mod)

    stale_vg = MagicMock(name="stale")
    fresh_vg = MagicMock(name="fresh")

    vgs = _VGDict({"OMNIMESH_SEAM_LOCKED": stale_vg}, fresh_vg)
    obj = MagicMock()
    obj.name = "Chunk_0_0"
    obj.type = "MESH"
    obj.data = MagicMock(edges=[MagicMock()], vertices=[MagicMock()])
    obj.vertex_groups = vgs

    tagged = MeshDecimator.lock_chunk_boundaries(obj)
    assert tagged == {0, 1}
    fresh_vg.add.assert_called_once_with([0, 1], 1.0, "REPLACE")
    assert vgs["OMNIMESH_SEAM_LOCKED"] is fresh_vg

    # Closed mesh with 0 boundaries clears pre-existing group completely
    bm_closed = MockBMesh([v0, v1, v2], [e_inner], [])
    bm_closed.from_mesh = MagicMock()
    mock_bmesh_mod.new.return_value = bm_closed
    assert MeshDecimator.lock_chunk_boundaries(obj) == set()
    assert "OMNIMESH_SEAM_LOCKED" not in vgs

    # Error propagation -> DecimationError
    bm_err = MagicMock()
    bm_err.from_mesh.side_effect = RuntimeError("corrupt mesh")
    mock_bmesh_mod.new.return_value = bm_err
    with pytest.raises(DecimationError, match="Chunk_0_0"):
        MeshDecimator.lock_chunk_boundaries(obj)


def test_tag_boundaries_flags_nan_uv_nonmanifold_and_nan_qem(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify flag toggles, v1-only/NaN UV seams, non-manifold edges, and NaN dissolve/QEM guards."""
    v0, v1, v2 = MockVert(0), MockVert(1), MockVert(2)
    e_sharp = MockEdge((v0, v1), is_boundary=False, smooth=False)
    e_uv_v1 = MockEdge((v1, v2), is_boundary=False, smooth=True)
    f1 = MockFace([v0, v1, v2], material_index=0)
    f2 = MockFace([v0, v1, v2], material_index=1)
    e_sharp.link_faces = [f1, f2]
    e_uv_v1.link_faces = [f1, f2]

    # v1 identical on uv, v2 (v1 of e_uv_v1) has NaN UV -> triggers seam tag
    f1.loops[0]._uv_data[0] = MagicMock(uv=(0.0, 0.0))
    f2.loops[0]._uv_data[0] = MagicMock(uv=(0.0, 0.0))
    f1.loops[1]._uv_data[0] = MagicMock(uv=(0.2, 0.2))
    f2.loops[1]._uv_data[0] = MagicMock(uv=(0.2, 0.2))
    f1.loops[2]._uv_data[0] = MagicMock(uv=(float("nan"), 0.5))
    f2.loops[2]._uv_data[0] = MagicMock(uv=(0.5, 0.5))

    bm = MockBMesh([v0, v1, v2], [e_sharp, e_uv_v1], [f1, f2])
    # Disable sharp & material pins -> sharp edge stays unpinned until UV check catches e_uv_v1
    pinned = MeshDecimator.tag_boundaries_and_uv_seams(
        bm, pin_uv_seams=True, pin_material_borders=False, pin_sharp_edges=False
    )
    assert pinned == {1, 2}

    # NaN / Inf / bool angle guard in dissolve_limit
    mock_bmesh = MagicMock()
    monkeypatch.setattr("core.decimator.bmesh", mock_bmesh)
    MeshDecimator.apply_planar_limited_dissolve(bm, float("nan"))
    MeshDecimator.apply_planar_limited_dissolve(bm, float("inf"))
    mock_bmesh.ops.dissolve_limit.assert_not_called()

    # Non-finite target_ratio in execute_decimate_qem fails fast
    mesh_obj = MagicMock(type="MESH")
    mesh_obj.name = "BadRatio"
    with pytest.raises(DecimationError, match="non-finite target_ratio"):
        MeshDecimator.execute_decimate_qem(mesh_obj, float("nan"))


def test_execute_decimate_qem_stacked_armature_and_context_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify stacked Armature viewport save/restore and context.temp_override moving modifier to index 0."""
    mock_bpy = MagicMock()
    monkeypatch.setattr("core.decimator.bpy", mock_bpy)

    arm_mod = MagicMock(type="ARMATURE", show_viewport=True)
    dec_mod = MagicMock(name="OmniMesh_Decimate")
    dec_mod.name = "OmniMesh_Decimate"

    class _ModCollection(list[_Any]):
        def new(self, name: str, type: str) -> _Any:
            self.append(dec_mod)
            return dec_mod

        def remove(self, m: _Any) -> None:
            if m in self:
                super().remove(m)

    vg = MagicMock()
    obj = MagicMock()
    obj.name = "RiggedMesh"
    obj.type = "MESH"
    obj.data.users = 1
    obj.modifiers = _ModCollection([arm_mod])
    obj.vertex_groups.get.return_value = vg
    ctx = MagicMock()

    MeshDecimator.execute_decimate_qem(obj, 0.5, context=ctx, use_curvature_weight=True)
    mock_bpy.ops.object.modifier_move_to_index.assert_called_once_with(modifier="OmniMesh_Decimate", index=0)
    mock_bpy.ops.object.modifier_apply.assert_called_once_with(modifier="OmniMesh_Decimate")
    assert arm_mod.show_viewport is True
    obj.vertex_groups.remove.assert_called_once_with(vg)


def test_decimator_edge_error_and_fallback_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify invalid edges/UV errors, deform write errors, scalar curvature fallback, and VG teardown errors."""
    # 1. Invalid edge skipped, both-pinned edge skipped, UV lookup KeyError -> DecimationError
    v0, v1, v2 = MockVert(0), MockVert(1), MockVert(2)
    e_bad = MockEdge((v0, v1), is_boundary=True)
    e_bad.is_valid = False
    e_nm = MockEdge((v0, v1), is_boundary=False)
    f1 = MockFace([v0, v1, v2])
    f2 = MockFace([v0, v1, v2])
    e_nm.link_faces = [f1, f2, f1]  # non-manifold -> pins v0, v1
    e_both_pinned = MockEdge((v0, v1), is_boundary=False)
    e_both_pinned.link_faces = [f1, f2]
    bm_err_uv = MockBMesh([v0, v1, v2], [e_bad, e_nm, e_both_pinned], [f1, f2])
    pinned_nm = MeshDecimator.tag_boundaries_and_uv_seams(bm_err_uv)
    assert pinned_nm == {0, 1}

    # Missing loop vert skipped gracefully, while missing UV layer raises DecimationError
    e_nm.link_faces = [f1, f2]
    saved_f2_loops = list(f2.loops)
    f2.loops = []
    assert MeshDecimator.tag_boundaries_and_uv_seams(MockBMesh([v0, v1, v2], [e_nm], [f1, f2])) == set()

    f2.loops = saved_f2_loops
    lp_err = MagicMock()
    lp_err.vert = v0
    lp_err.__getitem__.side_effect = KeyError("uv layer missing")
    f1.loops[0] = lp_err
    with pytest.raises(DecimationError, match="UV seam check failed"):
        MeshDecimator.tag_boundaries_and_uv_seams(MockBMesh([v0, v1, v2], [e_nm], [f1, f2]))

    # 2. inject_curvature_weights invalid table -> DecimationError; deform write failure -> DecimationError
    bm_init_err = MagicMock()
    bm_init_err.verts = MagicMock()
    bm_init_err.verts.index_update.side_effect = RuntimeError("table lock")
    mock_obj = MagicMock()
    mock_obj.vertex_groups.get.return_value = MagicMock(index=0)
    with pytest.raises(DecimationError, match="Failed to initialize BMesh tables"):
        MeshDecimator.inject_curvature_weights(mock_obj, bm_init_err, set())

    v_err = MagicMock(index=0, link_edges=[])
    v_err.__getitem__.side_effect = KeyError("missing dvert")
    bm_write_err = MagicMock()
    bm_write_err.verts = MagicMock()
    bm_write_err.verts.__iter__.side_effect = lambda: iter([v_err])
    bm_write_err.verts.__len__.return_value = 1
    bm_write_err.verts.layers.deform.verify.return_value = 0
    with pytest.raises(DecimationError, match="Deform weight assignment failed for vertex 0"):
        MeshDecimator.inject_curvature_weights(mock_obj, bm_write_err, {0})

    # 3. reset_shape_keys_to_basis logs warning when kb.value fails
    bad_kb = MagicMock()
    type(bad_kb).value = property(lambda _s: 0.0, lambda _s, _v: (_ for _ in ()).throw(ValueError("read-only")))
    obj_kb = MagicMock()
    obj_kb.data.shape_keys.key_blocks = [bad_kb]
    MeshDecimator.reset_shape_keys_to_basis(obj_kb)

    # 4. _remove_vertex_group_safe handles empty name, missing vg, and teardown failure cleanly
    from core.decimator import _remove_vertex_group_safe

    _remove_vertex_group_safe(None, "TempGroup")
    obj_vg_err = MagicMock()
    obj_vg_err.vertex_groups.get.return_value = None
    _remove_vertex_group_safe(obj_vg_err, "Missing")
    obj_vg_err.vertex_groups.get.return_value = MagicMock()
    obj_vg_err.vertex_groups.remove.side_effect = RuntimeError("cannot remove")
    _remove_vertex_group_safe(obj_vg_err, "TempGroup")

    # 5. Scalar cosine fallback when n1.angle throws TypeError & 0-vert/empty/no-deform guards
    assert MeshDecimator.lock_chunk_boundaries(MagicMock(type="MESH", data=MagicMock(edges=[], vertices=[]))) == set()
    MeshDecimator.inject_curvature_weights(mock_obj, MockBMesh([], [], []), set())
    bm_no_def = MockBMesh([MockVert(0)], [], [])
    bm_no_def.verts.layers.deform = None
    MeshDecimator.inject_curvature_weights(mock_obj, bm_no_def, set())
    v_a, v_b = MockVert(0), MockVert(1)
    e_no_ang = MockEdge((v_a, v_b))
    f_x = MockFace([v_a, v_b], normal=(1.0, 0.0, 0.0))
    f_y = MockFace([v_a, v_b], normal=(0.0, 1.0, 0.0))
    f_x.normal = cast(_Any, (1.0, 0.0, 0.0))  # raw tuple lacks .angle -> triggers acos(dot) fallback
    f_y.normal = cast(_Any, (0.0, 1.0, 0.0))
    e_no_ang.link_faces = [f_x, f_y]
    bm_tuple_norm = MockBMesh([v_a, v_b], [e_no_ang], [f_x, f_y])
    bm_tuple_norm.verts.layers.deform.verify.return_value = 0
    MeshDecimator.inject_curvature_weights(mock_obj, bm_tuple_norm, set())
    assert abs(v_a._deform_dict[0] - 0.5) < 1e-5

    # 6. Vectorized exception falls back cleanly to scalar calculation
    with patch("core.decimator._compute_curvature_weights_vectorized", side_effect=ValueError("bad dtype")):
        num_v = 2005
        d_verts = [MockVert(i) for i in range(num_v)]
        bm_fb = MockBMesh(d_verts, [MockEdge((d_verts[0], d_verts[1]))], [])
        bm_fb.verts.layers.deform.verify.return_value = 0
        MeshDecimator.inject_curvature_weights(mock_obj, bm_fb, {0})
        assert d_verts[0]._deform_dict[0] == 1.0
