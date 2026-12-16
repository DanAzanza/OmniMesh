"""Focused unit tests for core.lod_setup, LOD generator setup edges, and DI fail-fast guards."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch

import pytest

import core.lod_generator as lg_mod
import core.lod_setup as lod_setup_mod
from core.exceptions import CollectionHierarchyError, DependencyInjectionError, OmniMeshError
from core.lod_generator import generate_all_lods


def test_lod_setup_di_failures_pivot_and_summary_boundaries() -> None:
    """Verify DI guards, non-MESH cleanup, ReferenceError propagation, pivot parent preservation, and metrics."""
    with pytest.raises(DependencyInjectionError, match="blend_data must be provided"):
        generate_all_lods(None, None, [], blend_data=cast(Any, None))
    with pytest.raises(DependencyInjectionError, match="blend_data must be provided"):
        lod_setup_mod.resolve_source_collection_and_pivot(MagicMock(), [], None, "Prop", blend_data=cast(Any, None))
    with pytest.raises(DependencyInjectionError, match="blend_data must be provided"):
        lod_setup_mod.cleanup_stale_lod_collections("Prop", 2, blend_data=cast(Any, None))
    with pytest.raises(DependencyInjectionError, match="blend_data must be provided"):
        lod_setup_mod.remove_existing_tier_object("Prop_LOD1", (), blend_data=cast(Any, None))

    # remove_existing_tier_object: non-MESH does not touch bdata.meshes; shared mesh kept; ReferenceError -> CollectionHierarchyError
    bdata = MagicMock()
    empty_obj = MagicMock(type="EMPTY", data=None)
    bdata.objects.get.return_value = empty_obj
    lod_setup_mod.remove_existing_tier_object("Rig_LOD1", (), blend_data=bdata)
    bdata.objects.remove.assert_called_once_with(empty_obj, do_unlink=True)
    bdata.meshes.remove.assert_not_called()

    shared_mesh = MagicMock(users=1)
    shared_obj = MagicMock(type="MESH", data=shared_mesh)
    bdata.objects.get.return_value = shared_obj
    lod_setup_mod.remove_existing_tier_object("Shared_LOD1", (), blend_data=bdata)
    bdata.meshes.remove.assert_not_called()

    orphan_mesh = MagicMock(users=0)
    orphan_mesh.name = "OrphanMesh"
    orphan_obj = MagicMock(type="MESH", data=orphan_mesh)
    bdata.objects.get.return_value = orphan_obj
    bdata.meshes.remove.side_effect = ReferenceError("StructRNA of type Mesh has been removed")
    with pytest.raises(CollectionHierarchyError, match="OrphanMesh"):
        lod_setup_mod.remove_existing_tier_object("Orphan_LOD1", (), blend_data=bdata)

    # _assign_tier_pivot_parent rejects non-pivot parent whose name merely contains "pivot"
    bone_pivot = MagicMock()
    bone_pivot.name = "skel_Door_Pivot"
    lod_child = MagicMock()
    lod_child.parent = bone_pivot
    tier_pivot = MagicMock()
    tier_pivot.name = "Car_LOD1_Pivot"
    lod_setup_mod._assign_tier_pivot_parent(lod_child, MagicMock(), tier_pivot, (None,))
    assert lod_child.parent is bone_pivot

    # clone_mesh_object guards None data / None copy without allocating object copy
    src_no_data = MagicMock(data=None)
    src_no_data.name = "EmptyMesh"
    assert lod_setup_mod.clone_mesh_object(src_no_data, "E_LOD1", None, None, (), None) is None
    src_no_data.copy.assert_not_called()

    src_none_copy = MagicMock()
    src_none_copy.name = "FailedCopy"
    src_none_copy.data.copy.return_value = None
    assert lod_setup_mod.clone_mesh_object(src_none_copy, "F_LOD1", None, None, (), None) is None
    src_none_copy.copy.assert_not_called()

    # update_lod_summary_metrics does not fabricate final=1 for unbaked zero-tri tiers
    props_unbaked = SimpleNamespace(
        last_generated_base_tris=0,
        last_generated_final_tris=0,
        last_generated_reduction_pct=0.0,
        last_generated_tier_count=0,
    )
    lods_unbaked: Any = [
        SimpleNamespace(actual_tris=500, target_tris=500),
        SimpleNamespace(actual_tris=0, target_tris=0),
    ]
    lod_setup_mod.update_lod_summary_metrics(cast(Any, props_unbaked), lods_unbaked)
    assert props_unbaked.last_generated_base_tris == 500
    assert props_unbaked.last_generated_final_tris == 0


def test_lod_generator_decal_floors_shape_key_reset_and_impostor_error() -> None:
    """Verify decal ratio floors, reset_shape_keys_to_basis when purge=False, and impostor OmniMeshError handling."""
    tol = SimpleNamespace(qem_ratio=0.1)
    props_decal = SimpleNamespace(msfs_preserve_decals=True)
    assert (
        lg_mod._resolve_desired_ratio(
            cast(Any, SimpleNamespace(target_tris_pct=10.0)), 1, cast(Any, tol), cast(Any, props_decal), is_decal=True
        )
        == 0.75
    )
    assert (
        lg_mod._resolve_desired_ratio(
            cast(Any, SimpleNamespace(target_tris_pct=10.0)), 3, cast(Any, tol), cast(Any, props_decal), is_decal=True
        )
        == 0.5
    )

    mesh_data = MagicMock(
        loops=[0] * 300,
        polygons=[MagicMock(vertices=[0, 1, 2]) for _ in range(100)],
        vertices=[MagicMock(co=(0.0, 0.0, 0.0)), MagicMock(co=(1.0, 1.0, 1.0))],
        shape_keys=None,
    )
    lod0 = MagicMock(
        name="DecalAsset",
        type="MESH",
        data=mesh_data,
        bound_box=[(-1.0, -1.0, -1.0), (1.0, 1.0, 1.0)],
        material_slots=[MagicMock()],
        vertex_groups=[],
        modifiers=[],
        parent=None,
    )
    lod0.matrix_world.__matmul__.side_effect = lambda v: v
    lod1 = MagicMock(
        name="DecalAsset_LOD1",
        type="MESH",
        data=MagicMock(
            loops=[0] * 150,
            polygons=[MagicMock(vertices=[0, 1, 2]) for _ in range(50)],
            vertices=[MagicMock(co=(0.0, 0.0, 0.0)), MagicMock(co=(1.0, 1.0, 1.0))],
            shape_keys=None,
        ),
        bound_box=[(-1.0, -1.0, -1.0), (1.0, 1.0, 1.0)],
        material_slots=[MagicMock()],
        vertex_groups=[],
        modifiers=[],
        parent=None,
    )
    lod1.matrix_world.__matmul__.side_effect = lambda v: v
    lod0.copy.return_value = lod1
    lod0.data.copy.return_value = lod1.data

    ctx = MagicMock()
    ctx.scene.render.resolution_x = 1920
    ctx.scene.render.resolution_y = 1080
    ctx.scene.camera.type = "CAMERA"
    ctx.scene.camera.data.angle = 1.0
    ctx.scene.camera.data.sensor_fit = "AUTO"
    ctx.scene.unit_settings.scale_length = 1.0

    props_reset = SimpleNamespace(
        enable_slender_culling=False,
        tau_sse=1.0,
        enable_occlusion_culling=False,
        occlusion_lod_start=1,
        occlusion_ray_density=8,
        occlusion_evaluate_alpha=True,
        pin_uv_seams=True,
        pin_material_borders=True,
        msfs_preserve_decals=True,
        purge_shape_keys=False,
        preserve_slot_indexing=False,
        enable_bone_pruning=False,
        max_bone_influences=4,
        enable_impostor_lod=True,
        impostor_replace_last_lod=False,
        lod_preset_budget_mode="PERCENTAGE",
        lods=[
            SimpleNamespace(
                screen_size_pct=100.0,
                target_tris_pct=100.0,
                distance_m=15.0,
                actual_tris=0,
                actual_triangles=0,
                mat_slots_count=0,
                generated_obj=None,
                state="PENDING",
                target_tris=100,
                is_impostor=False,
            ),
            SimpleNamespace(
                screen_size_pct=50.0,
                target_tris_pct=50.0,
                distance_m=15.0,
                actual_tris=0,
                actual_triangles=0,
                mat_slots_count=0,
                generated_obj=None,
                state="PENDING",
                target_tris=50,
                is_impostor=False,
            ),
        ],
        last_culled_slender_count=0,
        last_generated_base_tris=0,
        last_generated_final_tris=0,
        last_generated_reduction_pct=0.0,
        last_generated_tier_count=0,
    )

    with (
        patch.object(lg_mod, "bpy", MagicMock()),
        patch.object(lg_mod, "bmesh", MagicMock()),
        patch.object(lod_setup_mod, "Vector", lambda b: (b[0], b[1], b[2])),
        patch.object(
            lg_mod.CollectionCloneDAG, "wrap_loose_objects_into_root_collection", return_value=(MagicMock(), None)
        ),
        patch.object(lg_mod.CollectionCloneDAG, "get_or_create_sibling_collection", return_value=MagicMock()),
        patch.object(lg_mod.CollectionCloneDAG, "clone_collection_hierarchy", return_value={"pivot": MagicMock()}),
        patch.object(lg_mod.MeshSanitizer, "sanitize_mesh_full", return_value={}),
        patch.object(lg_mod.MeshDecimator, "reset_shape_keys_to_basis") as m_reset_sk,
        patch.object(lg_mod.MeshDecimator, "execute_decimate_qem"),
        patch.object(lg_mod.MaterialOptimizer, "consolidate_micro_materials"),
        patch.object(lg_mod.NormalManager, "reproject_custom_split_normals"),
    ):
        ok, msg = generate_all_lods(
            ctx,
            cast(Any, props_reset),
            [lod0],
            base_name="DecalAsset",
            blend_data=MagicMock(),
            impostor_callback=MagicMock(side_effect=OmniMeshError("atlas boom")),
        )
        assert ok is True
        assert "Impostor generation skipped: atlas boom" in msg
        m_reset_sk.assert_called_once_with(lod1)
