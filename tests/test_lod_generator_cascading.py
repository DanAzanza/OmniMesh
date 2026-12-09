"""Unit tests for the cascading LOD generator pipeline, conditional QEM, and selective sync."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import TYPE_CHECKING as _TC, Any, Any as _Any
from unittest.mock import MagicMock, patch

if _TC:
    _MockBase: type[_Any] = object
else:
    _MockBase = object

import core.lod_generator as lg_mod
import core.lod_setup as lod_setup_mod
from core.lod_generator import _compute_local_merge_dist, generate_all_lods


@dataclass
class _Vec3:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0

    def __getitem__(self, idx: int) -> float:
        return (self.x, self.y, self.z)[idx]


@dataclass
class _TierDouble:
    screen_size_pct: float = 50.0
    target_tris_pct: float = 50.0
    distance_m: float = 15.0
    last_baked_target_pct: float = 0.0
    last_baked_screen_pct: float = 0.0
    actual_tris: int = 0
    actual_triangles: int = 0
    mat_slots_count: int = 0
    generated_obj: Any = None
    state: str = "PENDING"
    target_tris: int = 100


@dataclass
class _LODPropsDouble(_MockBase):
    enable_slender_culling: bool = True
    tau_sse: float = 1.0
    enable_occlusion_culling: bool = True
    occlusion_lod_start: int = 1
    occlusion_ray_density: int = 8
    occlusion_evaluate_alpha: bool = True
    pin_uv_seams: bool = True
    pin_material_borders: bool = True
    preserve_silhouette: bool = True
    msfs_preserve_decals: bool = True
    purge_shape_keys: bool = True
    preserve_slot_indexing: bool = False
    enable_bone_pruning: bool = True
    max_bone_influences: int = 4
    hierarchy_mode: str = "PRESERVE"
    consolidate_hierarchy: bool = False
    merge_start_tier: int = 1
    enable_impostor_lod: bool = False
    lods: list[_TierDouble] = field(default_factory=lambda: [_TierDouble(100.0, 100.0), _TierDouble(50.0, 50.0)])
    last_culled_slender_count: int = 0
    last_generated_base_tris: int = 0
    last_generated_final_tris: int = 0
    last_generated_reduction_pct: float = 0.0
    last_generated_tier_count: int = 0


def _make_tri_mesh_mock(tri_count: int) -> MagicMock:
    mesh = MagicMock()
    mesh.loops = [0] * (tri_count * 3)
    mesh.polygons = [MagicMock(vertices=[0, 1, 2]) for _ in range(tri_count)]
    mesh.vertices = [MagicMock(co=_Vec3(0.0, 0.0, 0.0)), MagicMock(co=_Vec3(1.0, 1.0, 1.0))]
    mesh.shape_keys = None
    return mesh


def _make_mesh_obj_mock(name: str, tri_count: int) -> MagicMock:
    obj = MagicMock()
    obj.name = name
    obj.type = "MESH"
    obj.data = _make_tri_mesh_mock(tri_count)
    obj.bound_box = [(0.0, 0.0, 0.0), (1.0, 1.0, 1.0)]
    obj.matrix_world = MagicMock()
    obj.matrix_world.__matmul__.side_effect = lambda v: v
    obj.material_slots = [MagicMock()]
    obj.vertex_groups = []
    obj.modifiers = []
    obj.parent = None
    return obj


def _make_scene_ctx() -> MagicMock:
    ctx = MagicMock()
    ctx.scene.render.resolution_x = 1920
    ctx.scene.render.resolution_y = 1080
    ctx.scene.camera.type = "CAMERA"
    ctx.scene.camera.data.angle = 1.0
    ctx.scene.camera.data.sensor_fit = "AUTO"
    return ctx


def test_cascading_pipeline_occlusion_once_lod0_normals_and_count_reset() -> None:
    """Verify LOD2 cascades from LOD1, occlusion runs once, normals target LOD0, and slender count resets."""
    bdata = MagicMock()
    ctx = _make_scene_ctx()
    props = _LODPropsDouble(
        occlusion_lod_start=1,
        preserve_silhouette=True,
        last_culled_slender_count=99,
        lods=[_TierDouble(100.0, 100.0), _TierDouble(50.0, 50.0), _TierDouble(25.0, 25.0)],
    )

    lod0_obj = _make_mesh_obj_mock("Prop_Base", 100)
    lod1_obj = _make_mesh_obj_mock("Prop_Base_LOD1", 70)
    lod2_obj = _make_mesh_obj_mock("Prop_Base_LOD2", 40)

    lod0_obj.copy.return_value = lod1_obj
    lod0_obj.data.copy.return_value = lod1_obj.data
    lod1_obj.copy.return_value = lod2_obj
    lod1_obj.data.copy.return_value = lod2_obj.data

    fake_bmesh_mod = MagicMock()
    fake_bmesh_mod.new.return_value = MagicMock()

    with (
        patch.object(lg_mod, "bpy", MagicMock()),
        patch.object(lg_mod, "bmesh", fake_bmesh_mod),
        patch.object(lod_setup_mod, "Vector", lambda b: _Vec3(b[0], b[1], b[2])),
        patch.object(
            lg_mod.CollectionCloneDAG,
            "wrap_loose_objects_into_root_collection",
            return_value=(MagicMock(), MagicMock()),
        ),
        patch.object(lg_mod.CollectionCloneDAG, "get_or_create_sibling_collection", return_value=MagicMock()),
        patch.object(lg_mod.CollectionCloneDAG, "clone_collection_hierarchy", return_value={"pivot": MagicMock()}),
        patch.object(lg_mod.MeshSanitizer, "sanitize_mesh_full") as m_san,
        patch.object(lg_mod.MeshSanitizer, "merge_doubles_boundary_safe", return_value=3) as m_weld,
        patch.object(lg_mod.MeshSanitizer, "clean_loose_and_degenerates") as m_clean,
        patch.object(lg_mod.SlenderFeatureCuller, "cull_slender_features", return_value={"culled_islands": 2}) as m_sl,
        patch.object(lg_mod.HardenedOcclusionCuller, "cull_interior_faces") as m_occ,
        patch.object(lg_mod.MeshDecimator, "purge_all_shape_keys"),
        patch.object(lg_mod.MeshDecimator, "execute_decimate_qem"),
        patch.object(lg_mod.MaterialOptimizer, "consolidate_micro_materials"),
        patch.object(lg_mod.NormalManager, "reproject_custom_split_normals") as m_norm,
    ):
        ok, _ = generate_all_lods(ctx, props, [lod0_obj], base_name="Prop", blend_data=bdata)
        assert ok is True
        lod0_obj.copy.assert_called_once()
        lod1_obj.copy.assert_called_once()
        # Full sanitize runs ONLY once (LOD1 from LOD0), skipped on cascaded LOD2
        m_san.assert_called_once()
        # SSE merge-by-distance runs on both tiers with distance increasing at lower screen %
        assert m_weld.call_count == 2
        dist_lod1 = m_weld.call_args_list[0].kwargs["dist"]
        dist_lod2 = m_weld.call_args_list[1].kwargs["dist"]
        assert dist_lod2 > dist_lod1 > 0.0
        assert m_clean.call_count == 2
        m_occ.assert_called_once()
        assert m_occ.call_args.args[0] is lod1_obj
        assert m_norm.call_count == 2
        assert m_norm.call_args_list[0].args[:2] == (lod1_obj, lod0_obj)
        assert m_norm.call_args_list[1].args[:2] == (lod2_obj, lod0_obj)
        assert props.last_culled_slender_count == 4
        assert m_sl.call_args_list[0].kwargs["protect_silhouettes"] is True
        assert m_sl.call_args_list[0].kwargs["world_matrix"] is lod1_obj.matrix_world


def test_conditional_qem_skips_within_budget_and_adjusts_ratio() -> None:
    """Verify QEM is skipped when culling meets target_tris and uses adjusted ratio otherwise."""
    bdata = MagicMock()
    ctx = _make_scene_ctx()
    lod0_obj = _make_mesh_obj_mock("Chair", 100)

    fake_bmesh_mod = MagicMock()
    fake_bmesh_mod.new.return_value = MagicMock()

    # Case A: Culling brings mesh to 40 tris, below target of 50 tris (50%) -> QEM & dissolve skipped
    lod1_under = _make_mesh_obj_mock("Chair_LOD1", 40)
    lod0_obj.copy.return_value = lod1_under
    lod0_obj.data.copy.return_value = lod1_under.data

    props_a = _LODPropsDouble(lods=[_TierDouble(100.0, 100.0), _TierDouble(50.0, 50.0)])
    with (
        patch.object(lg_mod, "bpy", MagicMock()),
        patch.object(lg_mod, "bmesh", fake_bmesh_mod),
        patch.object(lod_setup_mod, "Vector", lambda b: _Vec3(b[0], b[1], b[2])),
        patch.object(
            lg_mod.CollectionCloneDAG,
            "wrap_loose_objects_into_root_collection",
            return_value=(MagicMock(), MagicMock()),
        ),
        patch.object(lg_mod.CollectionCloneDAG, "get_or_create_sibling_collection", return_value=MagicMock()),
        patch.object(lg_mod.CollectionCloneDAG, "clone_collection_hierarchy", return_value={"pivot": MagicMock()}),
        patch.object(lg_mod.MeshSanitizer, "sanitize_mesh_full"),
        patch.object(lg_mod.SlenderFeatureCuller, "cull_slender_features", return_value={"culled_islands": 1}),
        patch.object(lg_mod.HardenedOcclusionCuller, "cull_interior_faces"),
        patch.object(lg_mod.MeshDecimator, "execute_decimate_qem") as m_qem,
        patch.object(lg_mod.MaterialOptimizer, "consolidate_micro_materials"),
        patch.object(lg_mod.NormalManager, "reproject_custom_split_normals"),
    ):
        ok, _ = generate_all_lods(ctx, props_a, [lod0_obj], base_name="Chair", blend_data=bdata)
        assert ok is True
        m_qem.assert_not_called()

    # Case B: Mesh stays at 50 tris after culling, target is 25 tris (25%) -> QEM ratio = 25/50 = 0.5 with native delimit
    lod1_over = _make_mesh_obj_mock("Chair_LOD1", 50)
    lod0_obj.copy.return_value = lod1_over
    lod0_obj.data.copy.return_value = lod1_over.data

    props_b = _LODPropsDouble(lods=[_TierDouble(100.0, 100.0), _TierDouble(50.0, 25.0)])
    with (
        patch.object(lg_mod, "bpy", MagicMock()),
        patch.object(lg_mod, "bmesh", fake_bmesh_mod),
        patch.object(lod_setup_mod, "Vector", lambda b: _Vec3(b[0], b[1], b[2])),
        patch.object(
            lg_mod.CollectionCloneDAG,
            "wrap_loose_objects_into_root_collection",
            return_value=(MagicMock(), MagicMock()),
        ),
        patch.object(lg_mod.CollectionCloneDAG, "get_or_create_sibling_collection", return_value=MagicMock()),
        patch.object(lg_mod.CollectionCloneDAG, "clone_collection_hierarchy", return_value={"pivot": MagicMock()}),
        patch.object(lg_mod.MeshSanitizer, "sanitize_mesh_full"),
        patch.object(lg_mod.SlenderFeatureCuller, "cull_slender_features", return_value={"culled_islands": 0}),
        patch.object(lg_mod.HardenedOcclusionCuller, "cull_interior_faces"),
        patch.object(lg_mod.MeshDecimator, "execute_decimate_qem") as m_qem_b,
        patch.object(lg_mod.MaterialOptimizer, "consolidate_micro_materials"),
        patch.object(lg_mod.NormalManager, "reproject_custom_split_normals"),
    ):
        ok, _ = generate_all_lods(ctx, props_b, [lod0_obj], base_name="Chair", blend_data=bdata)
        assert ok is True
        m_qem_b.assert_called_once()
        assert math.isclose(m_qem_b.call_args.args[1], 0.5, rel_tol=1e-4)
        assert m_qem_b.call_args.kwargs["use_curvature_weight"] is False
        assert m_qem_b.call_args.kwargs["delimit"] == {"UV", "MATERIAL"}


def test_is_tier_in_sync_and_selective_out_of_sync_edit() -> None:
    """Verify screen_size_pct invalidates sync and editing LOD1 leaves in-sync LOD2 untouched."""
    tier_synced = _TierDouble(
        screen_size_pct=50.0,
        target_tris_pct=40.0,
        last_baked_target_pct=40.0,
        last_baked_screen_pct=50.0,
    )
    coll_nonempty = MagicMock()
    coll_nonempty.objects = [MagicMock(type="MESH")]
    assert lod_setup_mod.is_tier_in_sync(tier_synced, coll_nonempty) is True

    tier_synced.screen_size_pct = 35.0
    assert lod_setup_mod.is_tier_in_sync(tier_synced, coll_nonempty) is False

    bdata = MagicMock()
    ctx = _make_scene_ctx()
    lod0_obj = _make_mesh_obj_mock("Crate", 80)
    lod1_obj = _make_mesh_obj_mock("Crate_LOD1", 40)
    lod0_obj.copy.return_value = lod1_obj
    lod0_obj.data.copy.return_value = lod1_obj.data

    t1 = _TierDouble(50.0, 45.0, last_baked_target_pct=50.0, last_baked_screen_pct=50.0, state="BAKED")
    t2 = _TierDouble(25.0, 25.0, last_baked_target_pct=25.0, last_baked_screen_pct=25.0, state="BAKED")
    props = _LODPropsDouble(lods=[_TierDouble(100.0, 100.0), t1, t2])

    class _CollObjs(list[Any]):
        def link(self, obj: Any) -> None:
            self.append(obj)

    coll1 = MagicMock()
    coll1.objects = _CollObjs([lod1_obj])
    coll2 = MagicMock()
    coll2.objects = _CollObjs([MagicMock(type="MESH")])

    fake_bmesh_mod = MagicMock()
    fake_bmesh_mod.new.return_value = MagicMock()

    with (
        patch.object(lg_mod, "bpy", MagicMock()),
        patch.object(lg_mod, "bmesh", fake_bmesh_mod),
        patch.object(lod_setup_mod, "Vector", lambda b: _Vec3(b[0], b[1], b[2])),
        patch.object(
            lg_mod.CollectionCloneDAG,
            "wrap_loose_objects_into_root_collection",
            return_value=(MagicMock(), MagicMock()),
        ),
        patch.object(lg_mod.CollectionCloneDAG, "get_or_create_sibling_collection", side_effect=[coll1, coll2]),
        patch.object(lg_mod.CollectionCloneDAG, "clone_collection_hierarchy", return_value={"pivot": MagicMock()}),
        patch.object(lg_mod.MeshSanitizer, "sanitize_mesh_full"),
        patch.object(lg_mod.SlenderFeatureCuller, "cull_slender_features", return_value={"culled_islands": 0}),
        patch.object(lg_mod.HardenedOcclusionCuller, "cull_interior_faces"),
        patch.object(lg_mod.MeshDecimator, "execute_decimate_qem"),
        patch.object(lg_mod.MaterialOptimizer, "consolidate_micro_materials"),
        patch.object(lg_mod.NormalManager, "reproject_custom_split_normals"),
    ):
        ok, msg = generate_all_lods(ctx, props, [lod0_obj], base_name="Crate", only_out_of_sync=True, blend_data=bdata)
        assert ok is True
        assert "1 out-of-sync" in msg


def test_draw_lod_card_clean_header_and_no_duplicate_pct(monkeypatch: Any) -> None:
    """Verify LOD1+ card omits conflicting header tris and avoids duplicate % in Tris/Screen slider labels."""
    import ui.panel as panel_mod

    monkeypatch.setattr(panel_mod, "bpy", MagicMock())
    mock_box = MagicMock()
    mock_card = MagicMock()
    mock_row = MagicMock()
    mock_box.box.return_value = mock_card
    mock_card.row.return_value = mock_row

    tier1 = MagicMock(
        actual_tris=420,
        mat_slots_count=2,
        is_impostor=False,
        show_details=True,
        target_tris_pct=50.0,
        screen_size_pct=40.0,
        distance_m=12.5,
        last_baked_target_pct=50.0,
        last_baked_screen_pct=40.0,
    )
    tier1.name = "LOD1"
    panel_mod._draw_lod_card(mock_box, tier1, 1, 1000, 3, 2)
    assert any(c.kwargs.get("text", "") == "LOD1  •  2 mats" for c in mock_row.label.call_args_list)
    prop_texts = [c.kwargs.get("text", "") for c in mock_row.prop.call_args_list]
    assert "Tris (~500)" in prop_texts and "Screen  (12.5m)" in prop_texts
    assert not any("%" in t for t in prop_texts)


def test_compute_local_merge_dist_scales_with_object_matrix() -> None:
    """Verify world-space SSE merge distance normalizes by object scale into local space."""
    scaled_obj = MagicMock()
    scaled_obj.matrix_world.to_scale.return_value = (0.01, 0.01, 0.01)
    assert math.isclose(_compute_local_merge_dist(scaled_obj, 0.005), 0.5, rel_tol=1e-6)
    assert _compute_local_merge_dist(scaled_obj, 0.0) == 0.0


def test_project_preset_tiers_auto_tier_count_respects_msfs_presets(monkeypatch: Any) -> None:
    """Verify auto_lod_tier_count adapts generic percentage presets but preserves exact MSFS/ABSOLUTE tiers."""
    import ui.properties.callbacks as cb_mod

    class _TierColl(list[Any]):
        def add(self) -> MagicMock:
            t = MagicMock()
            self.append(t)
            return t

    mock_mesh_obj = MagicMock()
    mock_mesh_obj.data.polygons = [MagicMock(vertices=[0, 1, 2]) for _ in range(300)]
    mock_mesh_obj.data.vertices = []
    mock_mesh_obj.bound_box = None
    mock_mesh_obj.matrix_world = None
    mock_mesh_obj.material_slots = []

    monkeypatch.setattr(cb_mod, "resolve_effective_asset_name", lambda ctx, props: "SmallProp")
    monkeypatch.setattr(cb_mod, "get_asset_base_meshes", lambda ctx, name: [mock_mesh_obj])
    monkeypatch.setattr(cb_mod, "get_asset_existing_lods", lambda ctx, name: {})

    ctx = MagicMock()
    ctx.scene.camera = None
    ctx.scene.render.resolution_x = 1920
    ctx.scene.render.resolution_y = 1080

    props = MagicMock()
    props.lods = _TierColl()
    props.auto_lod_tier_count = True
    props.cull_screen_size_pct = 0.5

    # 1. Generic percentage preset ('standard_4tier') adapts down to 2 tiers for a 300-tri prop
    props.lod_preset = "standard_4tier"
    cb_mod.project_preset_tiers(props, ctx, asset_name="SmallProp", ignore_cache=True)
    assert len(props.lods) == 2

    # 2. MSFS preset ('msfs_2024') keeps its exact 5 SDK-aligned preset tiers even when auto_lod_tier_count=True
    props.lod_preset = "msfs_2024"
    cb_mod.project_preset_tiers(props, ctx, asset_name="SmallProp", ignore_cache=True)
    assert len(props.lods) == 5


def test_simple_ratios_and_clean_panel_ui_labels(monkeypatch: Any) -> None:
    """Verify dual Simple ratios, New/Existing card labels, numeric tau/cull, and spacing."""
    import ui.panel as panel_mod
    import ui.properties.callbacks as cb_mod
    from types import SimpleNamespace

    # 1. Dual independent ratios (Tris vs Screen) preserve LOD0 and impostors
    tiers = [
        SimpleNamespace(target_tris_pct=100.0, screen_size_pct=100.0, target_tris=1000, is_impostor=False),
        SimpleNamespace(target_tris_pct=50.0, screen_size_pct=50.0, target_tris=500, is_impostor=False),
        SimpleNamespace(target_tris_pct=25.0, screen_size_pct=25.0, target_tris=250, is_impostor=False),
        SimpleNamespace(target_tris_pct=1.0, screen_size_pct=2.0, target_tris=10, is_impostor=True),
    ]
    cb_mod.apply_simple_ratios_to_tiers(tiers, 0.25, 0.50, base_tris=1000)
    assert tiers[0].target_tris_pct == 100.0 and tiers[0].screen_size_pct == 100.0
    assert tiers[1].target_tris_pct == 25.0 and tiers[1].screen_size_pct == 50.0
    assert tiers[2].target_tris_pct == 6.25 and tiers[2].screen_size_pct == 25.0
    assert tiers[3].target_tris_pct == 1.0 and tiers[3].screen_size_pct == 2.0

    # 2. Boundary clamping on extreme ratios
    cb_mod.apply_simple_ratios_to_tiers(tiers[:2], 0.01, 2.0, base_tris=1000)
    assert tiers[1].target_tris_pct == 10.0 and tiers[1].screen_size_pct == 95.0

    # 3. _draw_lod_card uses Existing/New instead of Source/Baked/Planned and compact line in simple_mode
    monkeypatch.setattr(panel_mod, "bpy", MagicMock())
    mock_box = MagicMock()
    mock_card = MagicMock()
    mock_row = MagicMock()
    mock_box.box.return_value = mock_card
    mock_card.row.return_value = mock_row

    tier_new = MagicMock(
        actual_tris=0,
        mat_slots_count=2,
        is_impostor=False,
        target_tris_pct=25.0,
        screen_size_pct=50.0,
        distance_m=10.0,
        last_baked_target_pct=-1.0,
        last_baked_screen_pct=-1.0,
    )
    tier_new.name = "LOD1"
    panel_mod._draw_lod_card(mock_box, tier_new, 1, 1000, 2, 2, simple_mode=True)
    labels = [c.kwargs.get("text", "") for c in mock_row.label.call_args_list]
    assert "New" in labels
    assert not any(bad in labels for bad in ("Source", "Baked", "Planned"))
    assert any("~250 tris" in lbl and "50%" in lbl for lbl in labels)
    assert mock_row.prop.call_count == 0

    tier0 = MagicMock(actual_tris=1000, mat_slots_count=2, is_impostor=False)
    tier0.name = "LOD0"
    mock_row.reset_mock()
    panel_mod._draw_lod_card(mock_box, tier0, 0, 1000, 2, 2, simple_mode=True)
    labels0 = [c.kwargs.get("text", "") for c in mock_row.label.call_args_list]
    assert "Existing" in labels0

    # 4. _draw_tab_lods renders tau_sse and cull_screen_size_pct with slider=False + spacing + no generate popover
    mock_layout = MagicMock()
    mock_sub = MagicMock()
    mock_layout.box.return_value = mock_sub
    mock_sub.row.return_value = mock_sub
    mock_sub.box.return_value = mock_sub
    props = SimpleNamespace(
        lod_preset="standard_4tier",
        lod_ui_mode="SIMPLE",
        lod_simple_tris_ratio=0.5,
        lod_simple_screen_ratio=0.5,
        lods=[tier0, tier_new],
        cull_screen_size_pct=0.5,
        is_simulator_running=False,
        is_side_by_side_active=False,
    )
    ctx = SimpleNamespace(active_object=None, scene=SimpleNamespace(lod_tool=props))
    monkeypatch.setattr(panel_mod, "_draw_selection_banners", lambda *a: None)
    monkeypatch.setattr(panel_mod, "resolve_effective_asset_name", lambda *a: "Prop")
    monkeypatch.setattr(panel_mod, "get_asset_base_meshes", lambda *a: [])
    panel_mod._draw_tab_lods(mock_layout, ctx, props)

    prop_calls = {c.args[1]: c.kwargs for c in mock_sub.prop.call_args_list if len(c.args) >= 2}
    assert prop_calls["tau_sse"].get("slider") is False
    assert prop_calls["cull_screen_size_pct"].get("slider") is False
    assert mock_sub.separator.call_count >= 3
    assert not any(c.kwargs.get("panel") == "OMNIMESH_PT_popover_generate" for c in mock_sub.popover.call_args_list)
