"""Unit and negative-boundary tests for Wave 6B hardened UI operator modules."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

from core.exceptions import OmniMeshError


def test_operators_hub_has_unique_idnames_and_stops_timers() -> None:
    """Verify ui/operators.py drops duplicate simulator ops and stops viewport timers on unregister."""
    from ui import operators

    idnames = [cls.bl_idname for cls in operators.OPERATOR_CLASSES]
    assert len(idnames) == len(set(idnames))
    assert "omnimesh.toggle_simulator" not in idnames
    assert "omnimesh.reset_virtual_distance" not in idnames
    assert "omnimesh.impostor_viewport_tracker" in idnames
    assert "omnimesh.reset_lod_preset" in idnames
    assert "omnimesh.toggle_side_by_side" in idnames

    with (
        patch.object(operators, "stop_all_impostor_viewport_timers") as m_stop,
        patch.object(operators, "unregister_classes") as m_unreg,
    ):
        operators.unregister_operators()
    m_stop.assert_called_once()
    m_unreg.assert_called_once()


def test_setup_ops_negative_boundaries() -> None:
    """Verify OMNIMESH_OT_initialize_asset rejects missing wm, blank name, missing bdata, and OmniMeshError."""
    from ui import setup_ops

    op: Any = setup_ops.OMNIMESH_OT_initialize_asset()
    op.asset_name = "   "
    op.configure_scene = True
    op.create_colliders = True
    op.create_helpers = True
    op.create_config = False
    op.apply_color_tags = True
    op.move_selected = True

    with patch.object(setup_ops, "bpy", MagicMock()):
        assert setup_ops.OMNIMESH_OT_initialize_asset.poll(None) is False
        assert setup_ops.OMNIMESH_OT_initialize_asset.poll(SimpleNamespace(scene=SimpleNamespace())) is True
        assert op.invoke(SimpleNamespace(window_manager=None), MagicMock()) == {"CANCELLED"}
        assert op.execute(SimpleNamespace(scene=SimpleNamespace(), blend_data=MagicMock())) == {"CANCELLED"}

        op.asset_name = "Hero"
        with (
            patch.object(setup_ops, "resolve_blend_data", return_value=None),
            patch.object(setup_ops, "configure_game_scene_settings") as m_cfg,
        ):
            assert op.execute(SimpleNamespace(scene=SimpleNamespace())) == {"CANCELLED"}
            m_cfg.assert_not_called()

        with (
            patch.object(setup_ops, "resolve_blend_data", return_value=MagicMock()),
            patch.object(setup_ops, "configure_game_scene_settings"),
            patch.object(setup_ops, "setup_asset_collections", side_effect=OmniMeshError("boom")),
        ):
            assert op.execute(SimpleNamespace(scene=SimpleNamespace())) == {"CANCELLED"}


def test_cleanup_ops_cow_isolation_and_error_handling() -> None:
    """Verify cleanup operators return CANCELLED on errors and isolate multi-user mesh datablocks."""
    from ui import cleanup_ops

    shared_data = MagicMock(users=2, shape_keys=None)
    copied_data = MagicMock(users=1)
    shared_data.copy.return_value = copied_data
    obj = SimpleNamespace(name="Part", data=shared_data, animation_data=None, users_collection=())

    assert cleanup_ops._transform_skip_reason(obj) == "multi-user"
    cleanup_ops._isolate_single_user_mesh(obj)
    assert obj.data is copied_data

    props = SimpleNamespace(
        mat_cleanup_purge_unused_slots=True,
        mat_cleanup_deduplicate_slots=True,
        mat_cleanup_merge_duplicate_datablocks=True,
        mat_cleanup_remove_orphan_nodes=True,
        mat_cleanup_enable_micro_consolidation=False,
        mat_cleanup_micro_area_pct=1.0,
        mat_cleanup_repair_missing_textures=False,
        mat_cleanup_purge_orphans_blendfile=False,
    )
    ctx = SimpleNamespace(scene=SimpleNamespace(lod_tool=props), blend_data=MagicMock())
    op_mat: Any = cleanup_ops.LOD_OT_clean_and_repair_materials()
    with (
        patch.object(cleanup_ops, "bpy", None),
    ):
        assert op_mat.execute(ctx) == {"CANCELLED"}
    with (
        patch.object(cleanup_ops, "bpy", MagicMock()),
        patch.object(cleanup_ops, "_resolve_cleanup_props", return_value=props),
        patch.object(cleanup_ops, "_resolve_target_meshes", return_value=[obj]),
        patch.object(cleanup_ops.MaterialOptimizer, "clean_materials_full", side_effect=OmniMeshError("mat err")),
    ):
        assert op_mat.execute(ctx) == {"CANCELLED"}

    op_cull: Any = cleanup_ops.LOD_OT_cull_interior_faces()
    cull_props = SimpleNamespace(occlusion_ray_density=8, occlusion_evaluate_alpha=True)
    with (
        patch.object(cleanup_ops, "bpy", MagicMock()),
        patch.object(cleanup_ops, "bmesh", MagicMock()),
        patch.object(cleanup_ops, "_resolve_cleanup_props", return_value=cull_props),
        patch.object(cleanup_ops, "_resolve_target_meshes", return_value=[obj]),
        patch.object(cleanup_ops.HardenedOcclusionCuller, "cull_interior_faces", side_effect=OmniMeshError("occ err")),
    ):
        assert op_cull.execute(SimpleNamespace(view_layer=None)) == {"CANCELLED"}


def test_lod_preset_ops_delete_rollback_and_block_lod0() -> None:
    """Verify delete restores preset ID on failure, remove_preset_tier blocks LOD0, and apply checks poll."""
    from ui import lod_preset_ops

    props = SimpleNamespace(
        lod_preset="custom_x",
        lod_preset_active_tiers=[SimpleNamespace(name="LOD0"), SimpleNamespace(name="LOD1")],
        lod_preset_active_tier_index=0,
        lod_preset_is_dirty=False,
    )
    ctx = SimpleNamespace(scene=SimpleNamespace(lod_tool=props), window_manager=MagicMock())

    with (
        patch.object(lod_preset_ops, "bpy", MagicMock()),
        patch.object(lod_preset_ops, "resolve_lod_context", return_value=(props, None, False)),
    ):
        op_rem: Any = lod_preset_ops.LOD_OT_remove_preset_tier()
        assert op_rem.execute(ctx) == {"CANCELLED"}

        op_del: Any = lod_preset_ops.LOD_OT_delete_lod_preset()
        with (
            patch.object(lod_preset_ops.LODPresetManager, "is_user_preset", return_value=True),
            patch.object(lod_preset_ops.LODPresetManager, "delete_custom_preset", return_value=False),
            patch.object(lod_preset_ops, "_assign_lod_preset_guarded") as m_assign,
        ):
            assert op_del.execute(ctx) == {"CANCELLED"}
            assert m_assign.call_args_list[-1].args == (props, "custom_x")

        fake_op = MagicMock()
        fake_op.poll.return_value = False
        mock_bpy = MagicMock()
        mock_bpy.ops.omnimesh.analyze_and_configure = fake_op
        with patch.object(lod_preset_ops, "bpy", mock_bpy):
            op_apply: Any = lod_preset_ops.LOD_OT_apply_preset_tiers()
            assert op_apply.execute(ctx) == {"CANCELLED"}
            fake_op.assert_not_called()


def test_chunk_ops_error_and_shape_key_guards() -> None:
    """Verify chunk_ops skips shape-keyed meshes on voxel remesh and catches SpatialGridSpec errors."""
    from ui import chunk_ops

    sk_mesh = SimpleNamespace(
        shape_keys=SimpleNamespace(key_blocks=[object()]),
        users=1,
        remesh_voxel_size=0.1,
        remesh_mode="VOXEL",
    )
    sk_obj = SimpleNamespace(name="Face", data=sk_mesh)
    assert chunk_ops._voxel_remesh_object(SimpleNamespace(view_layer=None), sk_obj, 0.05) is False

    props = SimpleNamespace(chunk_cell_size=10.0, chunk_split_z=False, chunk_cell_size_z=10.0)
    op: Any = chunk_ops.LOD_OT_spatial_chunk_and_generate()
    with patch.object(chunk_ops.SpatialGridSpec, "from_object", side_effect=OmniMeshError("bad bounds")):
        assert op._compute_grid_spec([sk_obj], sk_obj, props) is None


def test_hull_impostor_ops_restores_collection_visibility_on_error() -> None:
    """Verify generate_impostor restores target_coll.hide_viewport when baking raises OmniMeshError."""
    from ui import hull_impostor_ops

    target_coll = SimpleNamespace(hide_viewport=True)
    bdata = SimpleNamespace(
        collections=MagicMock(get=MagicMock(return_value=None)),
        objects=MagicMock(get=MagicMock(return_value=None)),
        meshes=MagicMock(),
    )
    props = SimpleNamespace(
        lods=[],
        export_directory="",
        last_impostor_status="",
        auto_impostor_resolution=False,
        standalone_impostor_resolution="1024",
        standalone_impostor_mode="ORTHO_3_AXES",
        standalone_impostor_render_underside=False,
        standalone_impostor_grid_size=8,
    )
    mesh_obj = SimpleNamespace(name="Prop_LOD0", type="MESH")
    ctx = SimpleNamespace(scene=SimpleNamespace(lod_tool=props), blend_data=bdata)
    op: Any = hull_impostor_ops.LOD_OT_generate_impostor()
    op.use_lod_settings = False
    with (
        patch.object(hull_impostor_ops, "bpy", MagicMock()),
        patch.object(hull_impostor_ops, "resolve_lod_context", return_value=(props, None, False)),
        patch.object(hull_impostor_ops, "get_lod0_mesh_objects", return_value=[mesh_obj]),
        patch.object(hull_impostor_ops, "resolve_effective_asset_name", return_value="Prop"),
        patch.object(
            hull_impostor_ops.CollectionCloneDAG, "get_or_create_sibling_collection", return_value=target_coll
        ),
        patch.object(hull_impostor_ops, "_generate_and_bake_impostor", side_effect=OmniMeshError("bake fail")),
    ):
        assert op.execute(ctx) == {"CANCELLED"}
    assert target_coll.hide_viewport is True


def test_impostor_viewport_ops_evicts_dead_timer_and_stops_all() -> None:
    """Verify dead timer entries are evicted on start and stop_all clears every tracked asset."""
    from ui import impostor_viewport_ops

    impostor_viewport_ops._ACTIVE_TIMERS.clear()
    dead_fn = MagicMock()
    impostor_viewport_ops._ACTIVE_TIMERS["Oak"] = dead_fn

    fake_bpy = MagicMock()
    fake_bpy.app.background = False
    fake_bpy.app.timers.is_registered.side_effect = lambda fn: fn is not dead_fn

    with patch.object(impostor_viewport_ops, "bpy", fake_bpy):
        assert impostor_viewport_ops.is_impostor_viewport_timer_running("Oak") is False
        assert "Oak" not in impostor_viewport_ops._ACTIVE_TIMERS
        assert impostor_viewport_ops.start_impostor_viewport_timer("Pine") is True
        assert "Pine" in impostor_viewport_ops._ACTIVE_TIMERS
        impostor_viewport_ops.stop_all_impostor_viewport_timers()
        assert impostor_viewport_ops._ACTIVE_TIMERS == {}


def test_simulator_ops_rollback_and_live_alias_removed() -> None:
    """Verify simulator_ops removes legacy alias and rolls back cleanly if modal registration fails."""
    from ui import simulator_ops

    assert not hasattr(simulator_ops, "LOD_OT_toggle_live_simulator")
    props = SimpleNamespace(
        is_simulator_active=False,
        is_simulator_running=False,
        is_side_by_side_active=False,
        last_scrub_status="",
        lods=[],
    )
    wm = MagicMock()
    wm.event_timer_add.side_effect = RuntimeError("no window")
    ctx = SimpleNamespace(
        scene=SimpleNamespace(lod_tool=props),
        window_manager=wm,
        window=None,
        blend_data=MagicMock(),
        screen=None,
    )
    op: Any = simulator_ops.LOD_OT_toggle_simulator()
    with (
        patch.object(simulator_ops, "bpy", MagicMock()),
        patch.object(simulator_ops.LODSimulatorEngine, "index_scene_assets", return_value=1),
        patch.object(simulator_ops.LODSimulatorEngine, "restore_lod0_only_visibility"),
    ):
        assert op.execute(ctx) == {"CANCELLED"}
    assert simulator_ops.LOD_OT_toggle_simulator._running is False
    assert simulator_ops.LOD_OT_toggle_simulator._active_wm is None
    assert props.is_simulator_active is False


def test_interaction_ops_negative_boundaries() -> None:
    """Verify OMNIMESH_OT_add_interaction_volume rejects missing bpy/scene/bdata and OmniMeshError."""
    from ui import interaction_ops

    op: Any = interaction_ops.OMNIMESH_OT_add_interaction_volume()
    with patch.object(interaction_ops, "bpy", None):
        assert (
            interaction_ops.OMNIMESH_OT_add_interaction_volume.poll(SimpleNamespace(scene=SimpleNamespace())) is False
        )
        assert op.execute(None) == {"CANCELLED"}

    with patch.object(interaction_ops, "bpy", MagicMock()):
        assert interaction_ops.OMNIMESH_OT_add_interaction_volume.poll(SimpleNamespace(scene=None)) is False
        ctx_no_bdata = SimpleNamespace(scene=SimpleNamespace(lod_tool=None), active_object=None, blend_data=None)
        with patch.object(interaction_ops, "resolve_blend_data", return_value=None):
            assert op.execute(ctx_no_bdata) == {"CANCELLED"}

        ctx_ok = SimpleNamespace(scene=SimpleNamespace(lod_tool=None), active_object=None, blend_data=MagicMock())
        with (
            patch.object(interaction_ops, "resolve_effective_asset_name", return_value="Door"),
            patch.object(interaction_ops, "create_interaction_volume", side_effect=OmniMeshError("bad size")),
        ):
            assert op.execute(ctx_ok) == {"CANCELLED"}
