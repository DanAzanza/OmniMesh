"""Pure-Python math and Tier-3 DI/fault/modal-loop tests for Wave 2 modules.

Real Blender material/shader-node, BMesh slender-culling, armature, simulator, and
Side-by-Side contracts live in `tests/in_blender/test_*_contracts_pipeline.py`.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch

import pytest

from core import rigging, simulator, slender
from core.compat import Vector
from core.exceptions import DependencyInjectionError, RiggingError, TopologyError
from core.materials import HeadlessSlotCompactor, MaterialOptimizer, SemanticTextureAuditor
from tests.conftest import MockBlendData
from ui import hull_impostor_ops, impostor_viewport_ops, side_by_side_ops, simulator_ops, utils as ui_utils


def test_slender_pure_math_and_nonfinite_guards() -> None:
    # Straight cylinder (r=5mm, L=2m) -> hydraulic diameter ~10mm
    vol = math.pi * (0.005**2) * 2.0
    area = 2.0 * math.pi * 0.005 * 2.0 + 2.0 * math.pi * (0.005**2)
    assert math.isclose(slender.SlenderFeatureCuller.compute_hydraulic_thickness(vol, area), 0.01, rel_tol=0.01)
    assert slender.SlenderFeatureCuller.compute_slenderness_aspect_ratio(area, vol) >= 150.0
    assert math.isclose(slender.SlenderFeatureCuller.compute_slenderness_aspect_ratio(20.0, 5.0, max_dim=4.0), 4.0)

    # Catenary cable & screen projection & world tolerance
    w_proj = slender.SlenderFeatureCuller.compute_screen_projected_thickness(0.010, 10.0, 1080, 5.0)
    assert math.isclose(w_proj, 0.108, rel_tol=1e-3)
    assert math.isclose(slender.SlenderFeatureCuller.compute_world_tolerance(0.1, 25.0, 2.0), 0.016, rel_tol=1e-3)

    # Non-finite & tiny-radius guards (tau_sse=0.0 clamps tau_frac to 0.0001)
    for bad in (float("nan"), float("inf")):
        assert slender.SlenderFeatureCuller.compute_world_tolerance(bad, 25.0, 2.0) == 0.0
    assert slender.SlenderFeatureCuller.compute_world_tolerance(0.1, 25.0, 1e-9) == 0.0
    assert math.isclose(slender.SlenderFeatureCuller.compute_world_tolerance(0.0, 25.0, 2.0), 0.0016, rel_tol=1e-6)
    assert slender.SlenderFeatureCuller.compute_hydraulic_thickness(0.0, 10.0) == 0.0
    assert slender.SlenderFeatureCuller.compute_hydraulic_thickness(float("nan"), 10.0) == 0.0
    assert slender.SlenderFeatureCuller.compute_slenderness_aspect_ratio(10.0, 0.0) == 0.0
    assert slender.SlenderFeatureCuller.compute_screen_projected_thickness(0.01, 10.0, 1080, 1e-9) == 999.0
    assert slender.SlenderFeatureCuller.analyze_island_geometry([])["thickness"] == 0.0
    assert slender.SlenderFeatureCuller.cull_slender_features(None, screen_size_pct=50.0) == {
        "culled_islands": 0,
        "culled_faces": 0,
    }


def test_rigging_pure_weights_and_matrix_fallbacks() -> None:
    assert rigging.normalize_weights_pure({}) == {0: 1.0}
    assert rigging.normalize_weights_pure({-1: -5.0, 2: float("nan")}, anchor_idx=3) == {3: 1.0}
    assert rigging.normalize_weights_pure({1: 0.002, 2: 0.004}, micro_epsilon=0.01) == {2: 1.0}
    res = rigging.normalize_weights_pure({0: 0.3, 1: 0.7}, max_influences=float("nan"), micro_epsilon="bad")  # type: ignore[arg-type]
    assert sum(res.values()) == pytest.approx(1.0)

    assert rigging.compute_rest_pose_inverted_matrix(None, None, None, None, "fallback") == "fallback"  # type: ignore[arg-type]
    bad_mat = MagicMock()
    bad_mat.__matmul__.side_effect = ValueError("shape mismatch")
    assert rigging.compute_rest_pose_inverted_matrix(bad_mat, bad_mat, bad_mat, bad_mat, cast(Any, "tgt")) == "tgt"


def test_simulator_pure_distance_camera_and_sparse_tiers() -> None:
    p_attr = SimpleNamespace(x=10.0, y=0.0, z=0.0)
    c_attr = SimpleNamespace(x=0.0, y=0.0, z=0.0)
    assert simulator.calculate_effective_distance_pure(p_attr, c_attr, float("nan")) == pytest.approx(10.0)
    assert simulator.calculate_effective_distance_pure((float("inf"), 0.0, 0.0), (0.0, 0.0, 0.0), 1.0) == pytest.approx(
        0.01
    )
    assert simulator.calculate_effective_distance_pure(object(), object(), "bad") == pytest.approx(0.01)  # type: ignore[arg-type]
    assert math.isfinite(simulator.compute_virtual_screen_override_pct(2.0, 10.0, math.pi, True))
    assert simulator.compute_virtual_screen_override_pct(2.0, 10.0, float("nan"), True) == pytest.approx(0.01)

    rec = simulator.LODAssetRecord("Hero_LOD0", "Hero")
    rec.tier_screen_pcts = [100.0, 50.0, 25.0]
    rec.tier_objects = {0: [MagicMock()], 2: [MagicMock()], 99: [MagicMock()]}
    assert simulator._evaluate_record_target_tier(rec, 0.2) == 99
    assert simulator._evaluate_record_target_tier(rec, 20.0) == 2
    assert simulator._evaluate_record_target_tier(rec, 80.0) == 0

    cam_scene_mat = MagicMock(translation=Vector((0.0, -10.0, 0.0)))
    cam_local_mat = MagicMock(translation=Vector((0.0, -50.0, 0.0)))
    scene_cam = SimpleNamespace(
        type="CAMERA",
        matrix_world=cam_scene_mat,
        data=SimpleNamespace(
            type="PERSP", sensor_fit="AUTO", angle=math.radians(60.0), angle_y=math.radians(40.0), ortho_scale=12.0
        ),
    )
    local_cam = SimpleNamespace(
        type="CAMERA",
        matrix_world=cam_local_mat,
        data=SimpleNamespace(
            type="PERSP", sensor_fit="AUTO", angle=math.radians(60.0), angle_y=math.radians(30.0), ortho_scale=12.0
        ),
    )
    scene_obj: Any = SimpleNamespace(
        camera=scene_cam,
        render=SimpleNamespace(resolution_x=800, resolution_y=1200, pixel_aspect_x=1.0, pixel_aspect_y=1.0),
    )
    reg3d_cam = SimpleNamespace(is_perspective=True, view_perspective="CAMERA")
    with patch("core.simulator_math.Vector", Vector), patch.object(simulator, "Vector", Vector):
        pos_s, fov_s, is_ps = simulator.extract_viewport_camera_params(
            SimpleNamespace(use_local_camera=False, camera=local_cam, lens=50.0), reg3d_cam, None, scene_obj
        )
        pos_l, _, _ = simulator.extract_viewport_camera_params(
            SimpleNamespace(use_local_camera=True, camera=local_cam, lens=50.0), reg3d_cam, None, scene_obj
        )
        assert is_ps is True and fov_s == pytest.approx(math.radians(40.0))
        assert pos_s[1] == pytest.approx(-10.0) and pos_l[1] == pytest.approx(-50.0)

        scene_cam.data.type = "ORTHO"
        _, ortho_scale, is_po = simulator.extract_viewport_camera_params(
            SimpleNamespace(use_local_camera=False, camera=None, lens=50.0), reg3d_cam, None, scene_obj
        )
        assert is_po is False and ortho_scale == pytest.approx(12.0)

        inv_m = MagicMock(translation=Vector((0.0, -5.0, 0.0)))
        reg3d_free = SimpleNamespace(
            is_perspective=True,
            view_perspective="PERSP",
            view_matrix=SimpleNamespace(inverted=lambda: inv_m),
            view_distance=5.0,
        )
        _, fov_extreme, _ = simulator.extract_viewport_camera_params(
            SimpleNamespace(use_local_camera=False, camera=None, lens=12.0),
            reg3d_free,
            SimpleNamespace(width=50, height=1000),
            scene_obj,
        )
        assert 0.0 < fov_extreme < math.pi


def test_materials_and_slender_fault_injection() -> None:
    # Material DI fail-fast guards & empty summary
    from core.material_hasher import DeepMaterialHasher

    h_w1 = DeepMaterialHasher.hash_material(SimpleNamespace(diffuse_color=(0.8, 0.8, 0.8, 1.0), node_tree=None))  # type: ignore[arg-type]
    h_w2 = DeepMaterialHasher.hash_material(SimpleNamespace(diffuse_color=(0.1, 0.2, 0.3, 1.0), node_tree=None))  # type: ignore[arg-type]
    assert h_w1 != h_w2
    bdata = MockBlendData()
    stats = MaterialOptimizer.clean_materials_full([], blend_data=bdata)
    assert stats["slots_removed"] == 0 and stats["purged_orphans"] == 0
    for fn in (
        lambda: MaterialOptimizer.merge_duplicate_materials_scene(blend_data=cast(Any, None)),
        lambda: MaterialOptimizer.purge_orphan_materials(blend_data=cast(Any, None)),
        lambda: MaterialOptimizer.clean_orphan_shader_nodes(blend_data=cast(Any, None)),
        lambda: MaterialOptimizer.clean_materials_full([], blend_data=cast(Any, None)),
    ):
        with pytest.raises(DependencyInjectionError):
            fn()

    # Packed-file image branch & Blender 5.3 phantom empty slot no-op
    assert SemanticTextureAuditor.is_image_valid(SimpleNamespace(packed_file=b"png")) is True  # type: ignore[arg-type]
    empty_mesh = SimpleNamespace(polygons=[SimpleNamespace(material_index=0, area=5.0)], materials=[], users=1)
    obj_empty = SimpleNamespace(
        type="MESH", data=empty_mesh, material_slots=[SimpleNamespace(material=None)], matrix_world=None
    )
    assert HeadlessSlotCompactor.compact_slots(obj_empty) == {"slots_removed": 0, "faces_remapped": 0}  # type: ignore[arg-type]

    # Slender bmesh=None, radius=0, and delete RuntimeError -> TopologyError
    v = [MagicMock(co=c) for c in ((0, 0, 0), (0.002, 0, 0), (0.002, 0.002, 0), (0, 0.002, 0))]
    f1 = MagicMock(verts=v, edges=[], calc_area=lambda: 4e-6)
    f2 = MagicMock(
        verts=[MagicMock(co=(1, 0, 0)), MagicMock(co=(2, 0, 0)), MagicMock(co=(2, 1, 0))],
        edges=[],
        calc_area=lambda: 0.5,
    )
    bm = MagicMock(
        faces=MagicMock(__iter__=lambda _s: iter([f1, f2]), __len__=lambda _s: 2, ensure_lookup_table=lambda: None)
    )
    with patch("core.slender.bmesh", None):
        assert slender.SlenderFeatureCuller.cull_slender_features(bm, screen_size_pct=1.0, root_radius_m=1.0) == {
            "culled_islands": 0,
            "culled_faces": 0,
        }
    with patch("core.slender.bmesh", MagicMock()):
        assert slender.SlenderFeatureCuller.cull_slender_features(bm, screen_size_pct=1.0, root_radius_m=0.0) == {
            "culled_islands": 0,
            "culled_faces": 0,
        }
    err_bm = MagicMock()
    err_bm.ops.delete.side_effect = RuntimeError("delete failed")
    with (
        patch("core.slender.bmesh", err_bm),
        pytest.raises(TopologyError, match="Failed deleting slender geometry islands"),
    ):
        slender.SlenderFeatureCuller.cull_slender_features(bm, screen_size_pct=1.0, root_radius_m=1.0)


def test_rigging_simulator_and_impostor_fault_and_modal_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    # Rigging readonly pose_position & failing vertex_groups.new -> RiggingError
    class _BrokenData:
        @property
        def pose_position(self) -> str:
            return "POSE"

        @pose_position.setter
        def pose_position(self, _val: str) -> None:
            raise RuntimeError("readonly")

    broken_arm = SimpleNamespace(name="BrokenArm", type="ARMATURE", data=_BrokenData())
    with pytest.raises(RiggingError):
        with rigging.armature_rest_pose_context(broken_arm, None):  # type: ignore[arg-type]
            pass
    with patch.object(rigging, "bpy", None):
        assert rigging.WeightSanitizer.normalize_and_clamp_weights(None) == {
            "normalized": 0,
            "singularities_fixed": 0,
            "purged_vgs": 0,
        }
    src_vg = SimpleNamespace(index=0, remove=MagicMock())
    mesh_obj = SimpleNamespace(
        data=SimpleNamespace(vertices=[]),
        vertex_groups=SimpleNamespace(
            get=lambda n: src_vg if n == "Bone_Tip" else None,
            new=MagicMock(side_effect=RuntimeError("no vgs")),
        ),
    )
    with patch.object(rigging, "bpy", MagicMock()), pytest.raises(RiggingError):
        rigging.KinematicBonePruner._transfer_weights(mesh_obj, "Bone_Tip", "Bone_Parent")  # type: ignore[arg-type]

    # Simulator DI guards & stale ReferenceError recovery
    rec_invalid = simulator.LODAssetRecord("Missing", "Hero")
    with pytest.raises(DependencyInjectionError, match="blend_data"):
        rec_invalid.update_bounds_and_tiers(blend_data=None)  # type: ignore[arg-type]
    with pytest.raises(DependencyInjectionError, match="blend_data"):
        simulator.LODSimulatorEngine.reset_distance_scrub(MagicMock(), blend_data=None)  # type: ignore[arg-type]

    class _StaleObj:
        @property
        def name(self) -> str:
            raise ReferenceError("StructRNA removed")

        @property
        def type(self) -> str:
            raise ReferenceError("StructRNA removed")

    stale_rec = simulator.LODAssetRecord("Stale_LOD0", "Stale")
    stale_rec.is_valid = True
    stale_rec.tier_objects = {0: [_StaleObj()]}  # type: ignore[dict-item]
    assert simulator._is_record_stale(stale_rec) is True
    simulator.LODSimulatorEngine._tracked_assets = {"Stale": stale_rec}
    simulator.LODSimulatorEngine._visibility_snapshot.clear()
    try:
        with (
            patch.object(simulator, "bpy", MagicMock()),
            patch.object(
                simulator.LODSimulatorEngine,
                "index_scene_assets",
                side_effect=lambda *_a, **_kw: simulator.LODSimulatorEngine._tracked_assets.clear() or 0,
            ) as m_reindex,
        ):
            assert simulator.LODSimulatorEngine.evaluate_distance_scrub(MagicMock(), 10.0, blend_data=MagicMock()) == {}
            m_reindex.assert_called_once()
    finally:
        simulator.LODSimulatorEngine._tracked_assets.clear()
        simulator.LODSimulatorEngine._visibility_snapshot.clear()

    # Modal startup rollback, cancel, unregister & mutual exclusion with Side-by-Side
    simulator_ops.LOD_OT_toggle_simulator._running = False
    simulator_ops.LOD_OT_toggle_simulator._active_timer = None
    simulator_ops.LOD_OT_toggle_simulator._last_cam_sig = None
    ctx = MagicMock()
    ctx.scene.lod_tool.is_simulator_active = False
    ctx.scene.lod_tool.is_simulator_running = False
    ctx.scene.lod_tool.is_side_by_side_active = True
    assert simulator_ops.LOD_OT_toggle_simulator.stop_if_running(ctx) is False

    mock_bpy = MagicMock()
    monkeypatch.setattr(simulator_ops, "bpy", mock_bpy)
    sim_op = simulator_ops.LOD_OT_toggle_simulator()
    with (
        patch.object(simulator_ops.LODSimulatorEngine, "index_scene_assets", return_value=1),
        patch.object(simulator_ops.LODSimulatorEngine, "restore_lod0_only_visibility") as m_restore,
        patch.object(sim_op, "tick_simulation", side_effect=RuntimeError("viewport gone")),
    ):
        assert sim_op.execute(ctx) == {"CANCELLED"}
        mock_bpy.ops.omnimesh.toggle_side_by_side.assert_called_once()
        ctx.window_manager.event_timer_remove.assert_called_once()
        assert simulator_ops.LOD_OT_toggle_simulator._running is False
        m_restore.assert_called()

    simulator_ops.LOD_OT_toggle_simulator._running = True
    simulator_ops.LOD_OT_toggle_simulator._active_timer = object()
    with patch.object(simulator_ops.LODSimulatorEngine, "restore_lod0_only_visibility"):
        sim_op.cancel(ctx)
    assert simulator_ops.LOD_OT_toggle_simulator._running is False

    simulator_ops.LOD_OT_toggle_simulator._running = True
    simulator_ops.LOD_OT_toggle_simulator._active_timer = object()
    with (
        patch.object(simulator_ops, "unregister_classes"),
        patch.object(simulator_ops.LODSimulatorEngine, "restore_lod0_only_visibility"),
    ):
        simulator_ops.unregister_simulator_ops()
    assert simulator_ops.LOD_OT_toggle_simulator._running is False

    monkeypatch.setattr(side_by_side_ops, "bpy", MagicMock())
    ctx.scene.lod_tool.is_side_by_side_active = False
    ctx.scene.lod_tool.active_asset = "Hero"
    monkeypatch.setattr(side_by_side_ops, "get_asset_existing_lods", lambda _c, _n: {})
    with patch.object(simulator_ops.LOD_OT_toggle_simulator, "stop_if_running", return_value=True) as m_stop:
        assert side_by_side_ops.LOD_OT_toggle_side_by_side().execute(ctx) == {"CANCELLED"}
        m_stop.assert_not_called()

    # Impostor LODn resolution, stale cleanup, discovery, and viewport rig lookup
    def _imp_obj(name: str, *, is_imp: bool) -> Any:
        return SimpleNamespace(
            name=name,
            type="MESH",
            data=SimpleNamespace(polygons=[1, 2], users=1),
            get=lambda k, d=None: is_imp if k == "_is_impostor" else (False if k == "_is_collider" else d),
        )

    col_lod1 = SimpleNamespace(name="Tree_LOD1", objects=[_imp_obj("Tree_LOD1", is_imp=False)])
    col_lod2 = SimpleNamespace(name="Tree_LOD2", objects=[_imp_obj("Tree_LOD2", is_imp=True)])
    col_legacy = SimpleNamespace(name="Tree_LOD_Impostor", objects=[_imp_obj("Tree_LOD_Impostor", is_imp=True)])

    class _ColDict(dict[str, Any]):
        def remove(self, c: Any) -> None:
            self.pop(c.name, None)

    class _ObjDict(dict[str, Any]):
        def remove(self, o: Any, do_unlink: bool = True) -> None:
            _ = do_unlink
            self.pop(o.name, None)

    bdata_cols = _ColDict({"Tree_LOD1": col_lod1, "Tree_LOD2": col_lod2, "Tree_LOD_Impostor": col_legacy})
    bdata_objs = _ObjDict({o.name: o for c in bdata_cols.values() for o in c.objects})
    bdata = SimpleNamespace(collections=bdata_cols, objects=bdata_objs, meshes=SimpleNamespace())
    props_cfg = SimpleNamespace(lods=[SimpleNamespace(is_impostor=False), SimpleNamespace(is_impostor=False)])
    assert hull_impostor_ops._resolve_impostor_tier_index("Tree", props_cfg, bdata, use_lod_settings=True) == 2
    with patch.object(hull_impostor_ops, "remove_datablock_safe"):
        hull_impostor_ops._cleanup_stale_impostor_collections("Tree", "Tree_LOD2", bdata)
    assert "Tree_LOD_Impostor" not in bdata_cols and "Tree_LOD1" in bdata_cols

    monkeypatch.setattr(ui_utils, "_get_blend_collections", lambda: bdata_cols)
    monkeypatch.setattr(ui_utils, "is_object_valid", lambda _o: True)
    existing = ui_utils.get_asset_existing_lods(MagicMock(), "Tree")
    assert existing[2]["is_impostor"] is True and 99 not in existing

    class _FakeObjs(list[Any]):
        def get(self, n: str, d: Any = None) -> Any:
            return MagicMock() if n == "Tree_Impostor_ViewTarget" else d

    imp_lod2 = SimpleNamespace(
        name="Tree_LOD2",
        get=lambda k, d=None: True if k == "_is_impostor" else ("Tree" if k == "_impostor_base_name" else d),
    )
    fake_bpy = SimpleNamespace(
        data=SimpleNamespace(collections=SimpleNamespace(get=lambda _n: None), objects=_FakeObjs([imp_lod2])),
        context=SimpleNamespace(window_manager=SimpleNamespace(windows=[])),
    )
    with patch.object(impostor_viewport_ops, "bpy", fake_bpy):
        assert impostor_viewport_ops.sync_rig_to_viewport("Tree") == pytest.approx(1.0 / 30.0)
