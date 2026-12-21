"""Deep unit and negative boundary tests for core.simulator and core.rigging."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch

import pytest

from core import rigging, simulator
from core.compat import Vector


def _make_obj(name: str, obj_type: str = "MESH", polygons: int = 10, hidden: bool = False) -> Any:
    verts = [
        SimpleNamespace(co=Vector((-1.0, -1.0, -1.0))),
        SimpleNamespace(co=Vector((1.0, 1.0, 1.0))),
    ]
    mat = MagicMock()
    mat.__matmul__.side_effect = lambda v: v
    state = {"hidden": hidden}

    def hide_get(view_layer: object = None) -> bool:
        return state["hidden"]

    def hide_set(val: bool, view_layer: object = None) -> None:
        state["hidden"] = val

    return SimpleNamespace(
        name=name,
        type=obj_type,
        matrix_world=mat,
        data=(
            SimpleNamespace(vertices=verts, polygons=[None] * polygons, loops=[None] * (3 * polygons))
            if obj_type == "MESH"
            else None
        ),
        hide_get=hide_get,
        hide_set=hide_set,
    )


def test_simulator_pure_distance_and_camera_params() -> None:
    """Verify calculate_effective_distance_pure edge cases and extract_viewport_camera_params modes."""
    # NaN / Inf radius and object attribute fallback (.x/.y/.z)
    p_attr = SimpleNamespace(x=10.0, y=0.0, z=0.0)
    c_attr = SimpleNamespace(x=0.0, y=0.0, z=0.0)
    assert simulator.calculate_effective_distance_pure(p_attr, c_attr, float("nan")) == pytest.approx(10.0)
    assert simulator.calculate_effective_distance_pure((float("inf"), 0.0, 0.0), (0.0, 0.0, 0.0), 1.0) == pytest.approx(
        0.01
    )
    assert simulator.calculate_effective_distance_pure(object(), object(), "bad") == pytest.approx(0.01)  # type: ignore[arg-type]

    # Scene CAMERA PERSP VERTICAL & HORIZONTAL
    cam_mat = MagicMock()
    cam_mat.translation = Vector((0.0, -20.0, 0.0))
    cam_data = SimpleNamespace(
        type="PERSP", sensor_fit="AUTO", angle=math.radians(60.0), angle_y=math.radians(40.0), ortho_scale=12.0
    )
    cam = SimpleNamespace(type="CAMERA", matrix_world=cam_mat, data=cam_data)
    render_wide = SimpleNamespace(resolution_x=1920, resolution_y=1080, pixel_aspect_x=1.0, pixel_aspect_y=1.0)
    render_tall = SimpleNamespace(resolution_x=800, resolution_y=1200, pixel_aspect_x=1.0, pixel_aspect_y=1.0)
    scene_wide: Any = SimpleNamespace(camera=cam, render=render_wide)
    scene_tall: Any = SimpleNamespace(camera=cam, render=render_tall)
    space_cam = SimpleNamespace(use_local_camera=False, camera=None, lens=50.0)
    reg3d_cam = SimpleNamespace(is_perspective=True, view_perspective="CAMERA")

    with patch.object(simulator, "Vector", Vector):
        pos, fov, is_p = simulator.extract_viewport_camera_params(space_cam, reg3d_cam, None, scene_wide)
        assert is_p is True and 0.1 < fov < 2.0 and [pos[0], pos[1], pos[2]] == pytest.approx([0.0, -20.0, 0.0])

        pos2, fov2, is_p2 = simulator.extract_viewport_camera_params(space_cam, reg3d_cam, None, scene_tall)
        assert is_p2 is True and fov2 == pytest.approx(math.radians(40.0))

        # Scene CAMERA ORTHO
        cam_data.type = "ORTHO"
        _, ortho_scale, is_po = simulator.extract_viewport_camera_params(space_cam, reg3d_cam, None, scene_wide)
        assert is_po is False and ortho_scale == pytest.approx(12.0)

        # Free viewport portrait PERSP & ORTHO
        inv_m = MagicMock()
        inv_m.translation = Vector((0.0, -5.0, 1.0))
        reg3d_free = SimpleNamespace(
            is_perspective=True,
            view_perspective="PERSP",
            view_matrix=SimpleNamespace(inverted=lambda: inv_m),
            view_distance=8.0,
        )
        region_tall = SimpleNamespace(width=500, height=1000)
        _, fov_free, is_pf = simulator.extract_viewport_camera_params(space_cam, reg3d_free, region_tall, scene_wide)
        assert is_pf is True and fov_free > 0.4

        reg3d_free.is_perspective = False
        _, ortho_ext, is_pfo = simulator.extract_viewport_camera_params(space_cam, reg3d_free, region_tall, scene_wide)
        assert is_pfo is False and ortho_ext == pytest.approx(16.0)


def test_simulator_record_evaluate_scrub_and_reset() -> None:
    """Verify LODAssetRecord invalid states, evaluate_all, evaluate_distance_scrub, and snapshot restore."""
    simulator.LODSimulatorEngine._tracked_assets.clear()
    simulator.LODSimulatorEngine._visibility_snapshot.clear()

    with patch.object(simulator, "bpy", MagicMock()), patch.object(simulator, "Vector", Vector):
        from core.exceptions import DependencyInjectionError

        rec_invalid = simulator.LODAssetRecord("Missing", "Hero")
        with pytest.raises(DependencyInjectionError, match="blend_data"):
            rec_invalid.update_bounds_and_tiers(blend_data=None)  # type: ignore[arg-type]
        assert rec_invalid.is_valid is False

        bdata_empty = SimpleNamespace(collections={"EmptyCol": SimpleNamespace(objects=[])})
        rec_empty = simulator.LODAssetRecord("EmptyCol", "Hero")
        rec_empty.update_bounds_and_tiers(blend_data=bdata_empty)  # type: ignore[arg-type]
        assert rec_empty.is_valid is False

        o_lod0 = _make_obj("Hero_LOD0", polygons=100)
        o_lod1 = _make_obj("Hero_LOD1", polygons=40)
        o_nonmesh = _make_obj("Hero_Empty", obj_type="EMPTY")

        rec = simulator.LODAssetRecord("Hero_LOD0", "Hero")
        rec.tier_objects = {0: [o_lod0], 1: [o_lod1, o_nonmesh]}
        rec.center = Vector((0.0, 0.0, 0.0))
        rec.radius = 2.0
        rec.tier_screen_pcts = [100.0, 30.0]
        rec.is_valid = True

        simulator.LODSimulatorEngine._tracked_assets["Hero"] = rec
        simulator.LODSimulatorEngine._tracked_assets["Invalid"] = rec_invalid

        ctx: Any = SimpleNamespace(
            view_layer=MagicMock(),
            scene=SimpleNamespace(camera=None),
            window_manager=SimpleNamespace(windows=[]),
            active_object=o_lod1,
        )

        # evaluate_all in virtual_override, perspective, and ortho modes
        ups_virt = simulator.LODSimulatorEngine.update_simulation_tick(
            ctx, Vector((0, -10, 0)), math.radians(60), True, virtual_override_pct=15.0
        )
        assert ups_virt[0]["current_tier"] == 1 and ups_virt[0]["active_tris"] == 40
        assert o_lod0.hide_get() is True and o_lod1.hide_get() is False

        ups_persp = simulator.LODSimulatorEngine.update_simulation_tick(ctx, Vector((0, -2, 0)), math.radians(60), True)
        assert ups_persp[0]["current_tier"] == 0

        ups_ortho = simulator.LODSimulatorEngine.update_simulation_tick(ctx, Vector((0, -50, 0)), 40.0, False)
        assert ups_ortho[0]["current_tier"] == 1

        # evaluate_distance_scrub focuses primary asset and snapshots visibility
        simulator.LODSimulatorEngine._visibility_snapshot = {"Hero_LOD0": False, "Hero_LOD1": True}
        scrub = simulator.LODSimulatorEngine.evaluate_distance_scrub(ctx, 20.0, blend_data=bdata_empty)  # type: ignore[arg-type]
        assert scrub["root_name"] == "Hero"

        # reset_distance_scrub with blend_data=None raises DependencyInjectionError; valid objects container restores snapshot
        with pytest.raises(DependencyInjectionError, match="blend_data"):
            simulator.LODSimulatorEngine.reset_distance_scrub(ctx, blend_data=None)  # type: ignore[arg-type]
        obj_map = SimpleNamespace(objects={"Hero_LOD0": o_lod0, "Hero_LOD1": o_lod1})
        simulator.LODSimulatorEngine.reset_distance_scrub(ctx, blend_data=obj_map)  # type: ignore[arg-type]
        assert o_lod0.hide_get() is False and o_lod1.hide_get() is True
        assert simulator.LODSimulatorEngine._visibility_snapshot == {}

        # Empty snapshot triggers restore_all_visibility -> unhides everything
        simulator.LODSimulatorEngine.reset_distance_scrub(ctx, blend_data=SimpleNamespace(objects={}))  # type: ignore[arg-type]
        assert o_lod0.hide_get() is False and o_lod1.hide_get() is False

        simulator.LODSimulatorEngine._tracked_assets.clear()


def test_rigging_weights_rest_pose_and_transfer_guards() -> None:
    """Verify normalize_weights_pure negative cases, armature_rest_pose_context, matrix helper, and _transfer_weights."""
    assert rigging.normalize_weights_pure({}) == {0: 1.0}
    assert rigging.normalize_weights_pure({-1: -5.0, 2: float("nan")}, anchor_idx=3) == {3: 1.0}
    # All below micro_epsilon -> highest weight promoted to 1.0
    assert rigging.normalize_weights_pure({1: 0.002, 2: 0.004}, micro_epsilon=0.01) == {2: 1.0}
    # Non-finite max_influences & micro_epsilon gracefully coerce to defaults
    res = rigging.normalize_weights_pure({0: 0.3, 1: 0.7}, max_influences=float("nan"), micro_epsilon="bad")  # type: ignore[arg-type]
    assert sum(res.values()) == pytest.approx(1.0)

    # armature_rest_pose_context restores POSE even on inner exception
    arm_data = SimpleNamespace(pose_position="POSE")
    arm_obj = SimpleNamespace(type="ARMATURE", data=arm_data)
    vl = MagicMock()
    ctx = SimpleNamespace(view_layer=vl)
    with pytest.raises(ValueError, match="boom"):
        with rigging.armature_rest_pose_context(arm_obj, ctx):  # type: ignore[arg-type]
            assert arm_data.pose_position == "REST"
            raise ValueError("boom")
    assert arm_data.pose_position == "POSE"

    # Error restoring pose_position caught gracefully
    class _BrokenData:
        @property
        def pose_position(self) -> str:
            return "POSE"

        @pose_position.setter
        def pose_position(self, val: str) -> None:
            raise RuntimeError("readonly")

    from core.exceptions import RiggingError

    broken_ctx_arm = SimpleNamespace(name="BrokenArm", type="ARMATURE", data=_BrokenData())
    with pytest.raises(RiggingError):
        with rigging.armature_rest_pose_context(broken_ctx_arm, None):  # type: ignore[arg-type]
            pass

    # compute_rest_pose_inverted_matrix fallbacks & matrix multiplication error
    assert rigging.compute_rest_pose_inverted_matrix(None, None, None, None, "fallback") == "fallback"  # type: ignore[arg-type]
    bad_mat = MagicMock()
    bad_mat.__matmul__.side_effect = ValueError("shape mismatch")
    assert rigging.compute_rest_pose_inverted_matrix(bad_mat, bad_mat, bad_mat, bad_mat, cast(Any, "tgt")) == "tgt"

    # WeightSanitizer guards
    with patch.object(rigging, "bpy", None):
        assert rigging.WeightSanitizer.normalize_and_clamp_weights(None) == {
            "normalized": 0,
            "singularities_fixed": 0,
            "purged_vgs": 0,
        }

    # KinematicBonePruner._transfer_weights merges weights and handles new VG failure
    src_vg = SimpleNamespace(index=0, remove=MagicMock())
    tgt_vg = SimpleNamespace(index=1, add=MagicMock())
    v0 = SimpleNamespace(index=0, groups=[SimpleNamespace(group=0, weight=0.4), SimpleNamespace(group=1, weight=0.5)])
    mesh_obj = SimpleNamespace(
        data=SimpleNamespace(vertices=[v0]),
        vertex_groups=SimpleNamespace(
            get=lambda n: src_vg if n == "Bone_Tip" else None,
            new=lambda name: tgt_vg,
        ),
    )
    with patch.object(rigging, "bpy", MagicMock()):
        rigging.KinematicBonePruner._transfer_weights(mesh_obj, "Bone_Tip", "Bone_Parent")  # type: ignore[arg-type]
        tgt_vg.add.assert_called_once_with([0], pytest.approx(0.9), "REPLACE")
        src_vg.remove.assert_called_once_with([0])

        # Failing vertex_groups.new raises RiggingError instead of dropping weights silently
        mesh_obj.vertex_groups = SimpleNamespace(
            get=lambda n: src_vg if n == "Bone_Tip" else None,
            new=MagicMock(side_effect=RuntimeError("no vgs")),
        )
        with pytest.raises(RiggingError):
            rigging.KinematicBonePruner._transfer_weights(mesh_obj, "Bone_Tip", "Bone_Parent")  # type: ignore[arg-type]


def test_simulator_engine_stale_recovery_and_sparse_tier_clamping():
    """Verify stale ReferenceError guards, scrub re-indexing, and sparse tier evaluation."""
    from core import simulator as sim_mod

    rec = sim_mod.LODAssetRecord("Hero_LOD0", "Hero")
    rec.tier_screen_pcts = [100.0, 50.0, 25.0]
    rec.tier_objects = {0: [MagicMock()], 2: [MagicMock()], 99: [MagicMock()]}

    # Sparse tier evaluation: very small screen% must map cleanly to existing key 99, never vanish
    assert sim_mod._evaluate_record_target_tier(rec, 0.2) == 99
    assert sim_mod._evaluate_record_target_tier(rec, 20.0) == 2
    assert sim_mod._evaluate_record_target_tier(rec, 80.0) == 0

    # Stale RNA object detection via ReferenceError
    class _StaleObj:
        @property
        def name(self):
            raise ReferenceError("StructRNA removed")

        @property
        def type(self):
            raise ReferenceError("StructRNA removed")

        def hide_get(self, **kwargs):
            raise ReferenceError("StructRNA removed")

        def hide_set(self, *args, **kwargs):
            raise ReferenceError("StructRNA removed")

    stale_rec = sim_mod.LODAssetRecord("Stale_LOD0", "Stale")
    stale_rec.is_valid = True
    stale_rec.tier_objects = {0: [_StaleObj()]}  # type: ignore[dict-item]
    assert sim_mod._is_record_stale(stale_rec) is True

    sim_mod.LODSimulatorEngine._tracked_assets = {"Stale": stale_rec}
    try:
        ctx = MagicMock()
        # Stale record skipped cleanly in update_simulation_tick & restore_lod0_only_visibility
        assert sim_mod.LODSimulatorEngine.update_simulation_tick(ctx, (0.0, -10.0, 0.0), 1.0, True) == []
        sim_mod.LODSimulatorEngine.restore_lod0_only_visibility(ctx)
        assert sim_mod._snapshot_tracked_visibility([stale_rec], ctx.view_layer) == {}

        # Scrub triggers re-indexing when tracked records are stale
        sim_mod.LODSimulatorEngine._visibility_snapshot.clear()
        with (
            patch.object(sim_mod, "bpy", MagicMock()),
            patch.object(
                sim_mod.LODSimulatorEngine,
                "index_scene_assets",
                side_effect=lambda *a, **kw: sim_mod.LODSimulatorEngine._tracked_assets.clear() or 0,
            ) as m_reindex,
        ):
            assert sim_mod.LODSimulatorEngine.evaluate_distance_scrub(ctx, 10.0, blend_data=MagicMock()) == {}
            m_reindex.assert_called_once()
    finally:
        sim_mod.LODSimulatorEngine._tracked_assets.clear()
        sim_mod.LODSimulatorEngine._visibility_snapshot.clear()


def test_simulator_and_side_by_side_mutual_exclusion_and_teardown(monkeypatch):
    """Verify external cancel/unregister cleanup, initial tick rollback, and mutual exclusion."""
    from ui import simulator_ops

    simulator_ops.LOD_OT_toggle_simulator._running = False
    simulator_ops.LOD_OT_toggle_simulator._active_timer = None
    simulator_ops.LOD_OT_toggle_simulator._last_cam_sig = None

    ctx = MagicMock()
    ctx.scene.lod_tool.is_simulator_active = False
    ctx.scene.lod_tool.is_simulator_running = False
    ctx.scene.lod_tool.is_side_by_side_active = True

    # Idle stop_if_running returns False safely
    assert simulator_ops.LOD_OT_toggle_simulator.stop_if_running(ctx) is False

    # Start simulator when side-by-side is active -> resets side-by-side; rollback on initial tick failure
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
        assert simulator_ops.LOD_OT_toggle_simulator._active_timer is None
        m_restore.assert_called()

    # cancel() and unregister_simulator_ops() tear down running state
    simulator_ops.LOD_OT_toggle_simulator._running = True
    simulator_ops.LOD_OT_toggle_simulator._active_timer = object()
    with patch.object(simulator_ops.LODSimulatorEngine, "restore_lod0_only_visibility"):
        sim_op.cancel(ctx)
    assert simulator_ops.LOD_OT_toggle_simulator._running is False
    assert simulator_ops.LOD_OT_toggle_simulator._active_timer is None

    simulator_ops.LOD_OT_toggle_simulator._running = True
    simulator_ops.LOD_OT_toggle_simulator._active_timer = object()
    with (
        patch.object(simulator_ops, "unregister_classes"),
        patch.object(simulator_ops.LODSimulatorEngine, "restore_lod0_only_visibility"),
    ):
        simulator_ops.unregister_simulator_ops()
    assert simulator_ops.LOD_OT_toggle_simulator._running is False
    assert simulator_ops.LOD_OT_toggle_simulator._active_timer is None

    # Side-by-Side activation validates tiers before calling stop_if_running(context) for mutual exclusion
    import ui.side_by_side_ops as sbs_mod

    sbs_bpy = MagicMock()
    monkeypatch.setattr(sbs_mod, "bpy", sbs_bpy)
    ctx.scene.lod_tool.is_side_by_side_active = False
    ctx.scene.lod_tool.active_asset = "Hero"
    monkeypatch.setattr(sbs_mod, "get_asset_existing_lods", lambda c, name: {})
    with patch.object(simulator_ops.LOD_OT_toggle_simulator, "stop_if_running", return_value=True) as m_stop:
        assert sbs_mod.LOD_OT_toggle_side_by_side().execute(ctx) == {"CANCELLED"}
        m_stop.assert_not_called()

    two_tiers = {
        0: {"collection_name": "Hero_LOD0", "meshes": []},
        1: {"collection_name": "Hero_LOD1", "meshes": []},
    }
    monkeypatch.setattr(sbs_mod, "get_asset_existing_lods", lambda c, name: two_tiers)
    with patch.object(simulator_ops.LOD_OT_toggle_simulator, "stop_if_running", return_value=True) as m_stop:
        assert sbs_mod.LOD_OT_toggle_side_by_side().execute(ctx) == {"FINISHED"}
        m_stop.assert_called_once_with(ctx)
    sbs_mod._ACTIVE_SBS_ASSETS.clear()


def test_side_by_side_pivot_empty_and_multimesh_dedup(monkeypatch):
    """Verify Pivot Empty transform target resolution, non-pivot fallback, and multi-mesh dedup."""
    import ui.lod_ops as lod_ops_mod
    import ui.side_by_side_ops as sbs_mod

    def _make_prop_mock(**kwargs):
        store = {}
        m = MagicMock(**kwargs)
        m.__contains__ = lambda self, k: k in store
        m.__getitem__ = lambda self, k: store[k]
        m.__setitem__ = lambda self, k, v: store.__setitem__(k, v)
        m.__delitem__ = lambda self, k: store.__delitem__(k)
        return m, store

    pivot_empty, pivot_store = _make_prop_mock(type="EMPTY", location=MagicMock(x=0.0, y=0.0))
    pivot_empty.name = "Hero_Pivot"
    non_pivot_empty = MagicMock(type="EMPTY")
    non_pivot_empty.name = "Hero_Group"

    mesh_a = MagicMock(dimensions=MagicMock(x=2.0, y=2.0))
    mesh_a.parent = pivot_empty
    mesh_b = MagicMock(dimensions=MagicMock(x=2.0, y=2.0))
    mesh_b.parent = pivot_empty
    mesh_c = MagicMock(dimensions=MagicMock(x=2.0, y=2.0))
    mesh_c.parent = non_pivot_empty
    lod0_mesh = MagicMock(dimensions=MagicMock(x=2.0, y=2.0))
    lod0_mesh.parent = None

    assert lod_ops_mod._resolve_sbs_transform_target(mesh_a) is pivot_empty
    assert lod_ops_mod._resolve_sbs_transform_target(mesh_c) is mesh_c
    # require_stored_orig=True skips parent if _om_sbs_orig_x is not stored on it
    assert lod_ops_mod._resolve_sbs_transform_target(mesh_a, require_stored_orig=True) is mesh_a

    mock_bpy = MagicMock()
    monkeypatch.setattr(sbs_mod, "bpy", mock_bpy)
    monkeypatch.setattr(sbs_mod, "is_object_valid", lambda o: True)
    ctx = MagicMock()
    ctx.scene.lod_tool.is_side_by_side_active = False
    ctx.scene.lod_tool.active_asset = "Hero"

    existing = {
        0: {"collection_name": "Hero_LOD0", "meshes": [lod0_mesh]},
        1: {"collection_name": "Hero_LOD1", "meshes": [mesh_a, mesh_b]},
    }
    monkeypatch.setattr(sbs_mod, "get_asset_existing_lods", lambda c, name: existing)

    op = lod_ops_mod.LOD_OT_toggle_side_by_side()
    assert op.execute(ctx) == {"FINISHED"}
    assert "_om_sbs_orig_x" in pivot_store
    first_x = pivot_empty.location.x
    assert first_x > 0.0
    # Restore cleans up pivot_empty exactly once
    assert op.execute(ctx) == {"FINISHED"}
    assert pivot_empty.location.x == 0.0
    assert "_om_sbs_orig_x" not in pivot_store


def test_impostor_lodn_creation_cleanup_and_discovery(monkeypatch):
    """Verify LODn tier resolution, stale impostor cleanup, UI discovery, and viewport rig lookup."""
    from ui import hull_impostor_ops, impostor_viewport_ops, utils as ui_utils

    def _mesh_obj(name: str, *, is_imp: bool = False) -> Any:
        m = SimpleNamespace(
            name=name,
            type="MESH",
            data=SimpleNamespace(polygons=[1, 2], users=1),
            get=lambda k, d=None: is_imp if k == "_is_impostor" else (False if k == "_is_collider" else d),
        )
        return m

    col_lod1 = SimpleNamespace(name="Tree_LOD1", objects=[_mesh_obj("Tree_LOD1", is_imp=False)])
    col_lod2_imp = SimpleNamespace(name="Tree_LOD2", objects=[_mesh_obj("Tree_LOD2", is_imp=True)])
    col_legacy = SimpleNamespace(name="Tree_LOD_Impostor", objects=[_mesh_obj("Tree_LOD_Impostor", is_imp=True)])
    col_map = {"Tree_LOD1": col_lod1, "Tree_LOD2": col_lod2_imp, "Tree_LOD_Impostor": col_legacy}

    class _ColDict(dict):
        def remove(self, c):
            self.pop(c.name, None)

    class _ObjDict(dict):
        def remove(self, o, do_unlink=True):
            self.pop(o.name, None)

    bdata_cols = _ColDict(col_map)
    bdata_objs = _ObjDict({o.name: o for c in col_map.values() for o in c.objects})
    bdata = SimpleNamespace(collections=bdata_cols, objects=bdata_objs, meshes=SimpleNamespace())

    props_cfg = SimpleNamespace(lods=[SimpleNamespace(is_impostor=False), SimpleNamespace(is_impostor=False)])
    assert hull_impostor_ops._resolve_impostor_tier_index("Tree", props_cfg, bdata, use_lod_settings=True) == 2
    assert hull_impostor_ops._resolve_impostor_tier_index("Tree", props_cfg, bdata, use_lod_settings=False) == 2

    # Cleanup removes legacy _LOD_Impostor when target is Tree_LOD2, preserving Tree_LOD1
    with patch.object(hull_impostor_ops, "remove_datablock_safe"):
        hull_impostor_ops._cleanup_stale_impostor_collections("Tree", "Tree_LOD2", bdata)
    assert "Tree_LOD_Impostor" not in bdata_cols
    assert "Tree_LOD1" in bdata_cols

    # get_asset_existing_lods returns Tree_LOD2 with is_impostor=True (no magic index 99)
    monkeypatch.setattr(ui_utils, "_get_blend_collections", lambda: bdata_cols)
    monkeypatch.setattr(ui_utils, "is_object_valid", lambda o: True)
    existing = ui_utils.get_asset_existing_lods(MagicMock(), "Tree")
    assert existing[1]["is_impostor"] is False
    assert existing[2]["is_impostor"] is True
    assert existing[2]["collection_name"] == "Tree_LOD2"
    assert 99 not in existing

    # sync_rig_to_viewport locates Tree_LOD2 via _is_impostor flag
    target_empty = MagicMock()
    imp_lod2 = SimpleNamespace(
        name="Tree_LOD2",
        get=lambda k, d=None: True if k == "_is_impostor" else ("Tree" if k == "_impostor_base_name" else d),
    )

    class _FakeObjs(list):
        def get(self, n: str, d: Any = None) -> Any:
            return target_empty if n == "Tree_Impostor_ViewTarget" else d

    fake_bpy = SimpleNamespace(
        data=SimpleNamespace(
            collections=SimpleNamespace(get=lambda n: None),
            objects=_FakeObjs([imp_lod2]),
        ),
        context=SimpleNamespace(window_manager=SimpleNamespace(windows=[])),
    )
    with patch.object(impostor_viewport_ops, "bpy", fake_bpy):
        assert impostor_viewport_ops.sync_rig_to_viewport("Tree") == pytest.approx(1.0 / 30.0)


def test_side_by_side_skips_nested_child_and_shared_parent(monkeypatch):
    """Verify nested mesh children are not double-translated and shared cross-tier parents are skipped."""
    import ui.lod_ops as lod_ops_mod

    shared_pivot = MagicMock(type="EMPTY")
    shared_pivot.name = "Shared_Pivot"

    lod0_parent = MagicMock(location=MagicMock(x=0.0, y=0.0, z=0.0), dimensions=MagicMock(x=2.0, y=2.0))
    lod0_parent.parent = None
    lod1_parent = MagicMock(location=MagicMock(x=0.0, y=0.0, z=0.0), dimensions=MagicMock(x=2.0, y=2.0))
    lod1_parent.parent = shared_pivot
    lod0_shared_child = MagicMock(location=MagicMock(x=0.0, y=0.0, z=0.0), dimensions=MagicMock(x=2.0, y=2.0))
    lod0_shared_child.parent = shared_pivot

    lod1_child = MagicMock(location=MagicMock(x=1.0, y=0.0, z=0.0), dimensions=MagicMock(x=1.0, y=1.0))
    lod1_child.parent = lod1_parent

    existing = {
        0: {"collection_name": "Plane_LOD0", "meshes": [lod0_parent, lod0_shared_child]},
        1: {"collection_name": "Plane_LOD1", "meshes": [lod1_parent, lod1_child]},
    }
    import ui.side_by_side_ops as sbs_mod

    shared_parents = sbs_mod._collect_shared_parents(existing)
    assert shared_pivot in shared_parents

    lod1_set = set(existing[1]["meshes"])
    # Nested child mesh is skipped (None) so parent translation is not doubled
    assert (
        lod_ops_mod._resolve_sbs_transform_target(lod1_child, shared_parents=shared_parents, tier_mesh_set=lod1_set)
        is None
    )
    # Mesh under shared cross-tier parent resolves to itself rather than moving the shared parent
    assert (
        lod_ops_mod._resolve_sbs_transform_target(lod1_parent, shared_parents=shared_parents, tier_mesh_set=lod1_set)
        is lod1_parent
    )


def test_simulator_camera_local_portrait_ortho_override_and_ancestor_unhide() -> None:
    """Verify local-camera selection, extreme portrait FOV clamping, ortho virtual override, and ancestor un-hide."""
    from core import simulator as sim_mod

    # 1. use_local_camera=True selects space_3d.camera; False selects scene.camera
    cam_scene_mat = MagicMock()
    cam_scene_mat.translation = Vector((0.0, -10.0, 0.0))
    cam_local_mat = MagicMock()
    cam_local_mat.translation = Vector((0.0, -50.0, 0.0))
    scene_cam = SimpleNamespace(
        type="CAMERA",
        matrix_world=cam_scene_mat,
        data=SimpleNamespace(
            type="PERSP", sensor_fit="AUTO", angle=math.radians(60), angle_y=math.radians(40), ortho_scale=10.0
        ),
    )
    local_cam = SimpleNamespace(
        type="CAMERA",
        matrix_world=cam_local_mat,
        data=SimpleNamespace(
            type="PERSP", sensor_fit="AUTO", angle=math.radians(60), angle_y=math.radians(30), ortho_scale=10.0
        ),
    )
    scene_obj: Any = SimpleNamespace(
        camera=scene_cam,
        render=SimpleNamespace(resolution_x=800, resolution_y=1200, pixel_aspect_x=1.0, pixel_aspect_y=1.0),
    )
    reg3d_cam = SimpleNamespace(is_perspective=True, view_perspective="CAMERA")
    with patch("core.simulator_math.Vector", Vector):
        pos_scene, _, _ = sim_mod.extract_viewport_camera_params(
            SimpleNamespace(use_local_camera=False, camera=local_cam, lens=50.0), reg3d_cam, None, scene_obj
        )
        pos_local, _, _ = sim_mod.extract_viewport_camera_params(
            SimpleNamespace(use_local_camera=True, camera=local_cam, lens=50.0), reg3d_cam, None, scene_obj
        )
        assert pos_scene[1] == pytest.approx(-10.0)
        assert pos_local[1] == pytest.approx(-50.0)

        # Extreme narrow portrait free viewport must clamp FOV cleanly below pi
        inv_m = MagicMock()
        inv_m.translation = Vector((0.0, -5.0, 0.0))
        reg3d_free = SimpleNamespace(
            is_perspective=True,
            view_perspective="PERSP",
            view_matrix=SimpleNamespace(inverted=lambda: inv_m),
            view_distance=5.0,
        )
        _, fov_extreme, _ = sim_mod.extract_viewport_camera_params(
            SimpleNamespace(use_local_camera=False, camera=None, lens=12.0),
            reg3d_free,
            SimpleNamespace(width=50, height=1000),
            scene_obj,
        )
        assert 0.0 < fov_extreme < math.pi

    # 2. Orthographic virtual_override_pct must not call tan(ortho_extent/2)
    assert math.isfinite(sim_mod.compute_virtual_screen_override_pct(2.0, 10.0, math.pi, True))
    assert sim_mod.compute_virtual_screen_override_pct(2.0, 10.0, float("nan"), True) == pytest.approx(0.01)

    rec = sim_mod.LODAssetRecord("Hero_LOD0", "Hero")
    rec.tier_objects = {0: [_make_obj("Hero_LOD0", polygons=20)], 1: [_make_obj("Hero_LOD1", polygons=10)]}
    rec.tier_screen_pcts = [100.0, 30.0]
    rec.radius = 2.0
    rec.is_valid = True
    sim_mod.LODSimulatorEngine._tracked_assets = {"Hero": rec}
    try:
        ctx: Any = SimpleNamespace(
            view_layer=MagicMock(layer_collection=None),
            scene=SimpleNamespace(camera=None),
            window_manager=SimpleNamespace(windows=[]),
            active_object=None,
        )
        with patch.object(sim_mod, "bpy", MagicMock()):
            ortho_ups = sim_mod.LODSimulatorEngine.update_simulation_tick(
                ctx, (0.0, -10.0, 0.0), 40.0, False, virtual_override_pct=15.0
            )
            assert ortho_ups[0]["current_tier"] == 1 and math.isfinite(ortho_ups[0]["distance_m"])
            assert sim_mod.LODSimulatorEngine.evaluate_distance_scrub(ctx, float("nan"), blend_data=MagicMock()) == {}
    finally:
        sim_mod.LODSimulatorEngine._tracked_assets.clear()

    # 3. _ensure_collection_visible un-hides ancestor LayerCollections
    target_coll = SimpleNamespace(name="Sub", hide_viewport=True)
    child_lc = SimpleNamespace(collection=target_coll, exclude=True, hide_viewport=True, children=[])
    parent_lc = SimpleNamespace(
        collection=SimpleNamespace(name="Parent"), exclude=True, hide_viewport=True, children=[child_lc]
    )
    root_lc = SimpleNamespace(
        collection=SimpleNamespace(name="Root"), exclude=False, hide_viewport=False, children=[parent_lc]
    )
    sim_mod._ensure_collection_visible(target_coll, SimpleNamespace(layer_collection=root_lc))  # type: ignore[arg-type]
    assert parent_lc.exclude is False and parent_lc.hide_viewport is False
    assert child_lc.exclude is False and child_lc.hide_viewport is False
