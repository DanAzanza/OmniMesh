"""
In-Blender Integration Tests for Logarithmic Tier Generation, Sibling Collection DAGs, and Rigged Clamping.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import unittest

if TYPE_CHECKING:
    import bpy
    from tests.in_blender.fixtures import create_hierarchy_fixture, create_skinned_mesh, in_blender_sandbox
    from tests.in_blender.mesh_health import assert_collection_mesh_health, snapshot_lod0_state
else:
    try:
        import bpy
        from tests.in_blender.fixtures import create_hierarchy_fixture, create_skinned_mesh, in_blender_sandbox
        from tests.in_blender.mesh_health import assert_collection_mesh_health, snapshot_lod0_state
    except ImportError:
        bpy = None
        create_hierarchy_fixture = None  # type: ignore
        create_skinned_mesh = None  # type: ignore
        in_blender_sandbox = None  # type: ignore
        assert_collection_mesh_health = None  # type: ignore
        snapshot_lod0_state = None  # type: ignore


def _ensure_planar_uvs(mesh: bpy.types.Mesh) -> None:
    """Attach a deterministic finite UVMap derived from vertex positions."""
    uv_layer = mesh.uv_layers.get("UVMap") or mesh.uv_layers.new(name="UVMap")
    assert uv_layer is not None
    for poly in mesh.polygons:
        for loop_idx in poly.loop_indices:
            co = mesh.vertices[mesh.loops[loop_idx].vertex_index].co
            uv_layer.data[loop_idx].uv = (float(co.x), float(co.y))


class TestLODGenerationPipeline(unittest.TestCase):
    """Verify end-to-end LOD tier calculation, sibling collection generation, and hierarchy cloning."""

    def setUp(self) -> None:
        if not bpy:
            self.skipTest("Blender bpy runtime not available.")

    def test_analyze_and_configure_logarithmic_tiers(self) -> None:
        """Verify analyze_and_configure sets up logarithmic screen tiers and bounding radius."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None:
                return
            mesh_objs = create_hierarchy_fixture("SM_TestCompound")
            for obj in mesh_objs:
                obj.select_set(True)
            bpy.context.view_layer.objects.active = mesh_objs[0]

            ops: Any = cast(Any, bpy.ops).omnimesh
            res = ops.analyze_and_configure()
            self.assertEqual(res, {"FINISHED"})

            props: Any = getattr(scene, "lod_tool", None)
            if props is None:
                return
            self.assertTrue(props.is_configured)
            self.assertGreater(props.bounding_radius, 0.0)
            self.assertGreater(props.base_triangles, 0)
            self.assertEqual(len(props.lods), props.lod_count)
            self.assertEqual(props.lods[0].screen_size_pct, 100.0)
            self.assertLess(props.lods[-1].screen_size_pct, props.lods[0].screen_size_pct)

    def test_generate_all_sibling_collections_and_isolation(self) -> None:
        """Verify generate_all creates sibling collections, unlinks from master, and isolates tiers."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None:
                return
            mesh_objs = create_hierarchy_fixture("SM_DagAsset")
            for obj in mesh_objs:
                if isinstance(obj.data, bpy.types.Mesh):
                    _ensure_planar_uvs(obj.data)
                obj.select_set(True)
            bpy.context.view_layer.objects.active = mesh_objs[0]
            bpy.context.view_layer.update()

            lod0_before = snapshot_lod0_state(scene.collection)
            props: Any = getattr(scene, "lod_tool", None)
            if props is None:
                return
            props.export_base_name = "SM_DagAsset"

            ops: Any = cast(Any, bpy.ops).omnimesh
            ops.analyze_and_configure()
            res = ops.generate_all()
            self.assertEqual(res, {"FINISHED"})

            # 1. Verify Root Collection Exists and Sibling Collections Exist
            root_coll = bpy.data.collections.get("SM_DagAsset")
            self.assertIsNotNone(root_coll, "Root collection 'SM_DagAsset' must be created.")
            lod1_coll = bpy.data.collections.get("SM_DagAsset_LOD1")
            lod2_coll = bpy.data.collections.get("SM_DagAsset_LOD2")
            lod3_coll = bpy.data.collections.get("SM_DagAsset_LOD3")
            self.assertIsNotNone(lod1_coll)
            self.assertIsNotNone(lod2_coll)
            self.assertIsNotNone(lod3_coll)
            if root_coll is None or lod1_coll is None or lod2_coll is None or lod3_coll is None:
                return

            # 2. Verify objects were unlinked from scene master collection and LOD0 stayed immutable
            for obj in mesh_objs:
                self.assertNotIn(obj.name, scene.collection.objects)
                self.assertIn(obj.name, root_coll.objects)
            self.assertEqual(snapshot_lod0_state(root_coll), lod0_before)
            for tier_coll in (lod1_coll, lod2_coll, lod3_coll):
                assert_collection_mesh_health(self, tier_coll, expect_uvs=True, check_leftover_modifiers=True)

            # 3. Verify geometric reduction in sibling tiers
            lod0_tris = sum(len(cast(Any, o.data).polygons) for o in mesh_objs if o.type == "MESH")
            lod3_objs = list(cast(Any, lod3_coll.objects))
            lod3_tris = sum(len(cast(Any, o.data).polygons) for o in lod3_objs if o.type == "MESH")
            self.assertLess(lod3_tris, lod0_tris, "LOD3 triangle count must be significantly lower than LOD0.")

    def test_skinned_mesh_weight_clamping_and_shape_keys(self) -> None:
        """Verify rigged meshes have bone influences clamped to 4 and shape keys purged in distant tiers."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None:
                return
            mesh_obj, arm_obj = create_skinned_mesh("SM_SkinnedChar")
            bpy.context.view_layer.objects.active = mesh_obj
            mesh_obj.select_set(True)

            props: Any = getattr(scene, "lod_tool", None)
            if props is None:
                return
            props.export_base_name = "SM_SkinnedChar"
            props.max_bone_influences = "4"
            props.purge_shape_keys = True

            ops: Any = cast(Any, bpy.ops).omnimesh
            ops.analyze_and_configure()
            res = ops.generate_all()
            self.assertEqual(res, {"FINISHED"})

            lod2_coll = bpy.data.collections.get("SM_SkinnedChar_LOD2")
            self.assertIsNotNone(lod2_coll)
            if lod2_coll is None:
                return
            lod2_objs = list(cast(Any, lod2_coll.objects))
            lod2_obj = next((o for o in lod2_objs if o.type == "MESH"), None)
            self.assertIsNotNone(lod2_obj)
            if lod2_obj is None:
                return

            # Verify bone influences clamped
            lod2_data: Any = lod2_obj.data
            for v in lod2_data.vertices:
                influences = [g for g in v.groups if g.weight > 1e-4]
                self.assertLessEqual(len(influences), 4, "Vertex influence must not exceed max_influences (4).")

            # Verify shape keys preserved on LOD0 source asset
            mesh_data: Any = mesh_obj.data
            has_shape_keys_lod0 = bool(mesh_data.shape_keys and len(mesh_data.shape_keys.key_blocks) > 0)
            self.assertTrue(has_shape_keys_lod0, "LOD0 source mesh must preserve its shape keys.")

            # Verify shape keys purged on LOD1 and LOD2 derivative tiers
            lod1_coll = bpy.data.collections.get("SM_SkinnedChar_LOD1")
            self.assertIsNotNone(lod1_coll)
            if lod1_coll is None:
                return
            lod1_objs = list(cast(Any, lod1_coll.objects))
            lod1_obj = next((o for o in lod1_objs if o.type == "MESH"), None)
            self.assertIsNotNone(lod1_obj)
            if lod1_obj is None:
                return
            lod1_data: Any = lod1_obj.data
            has_shape_keys_lod1 = bool(lod1_data.shape_keys and len(lod1_data.shape_keys.key_blocks) > 0)
            self.assertFalse(has_shape_keys_lod1, "Shape keys must be purged at LOD1 when purge_shape_keys is True.")

            has_shape_keys = bool(lod2_data.shape_keys and len(lod2_data.shape_keys.key_blocks) > 0)
            self.assertFalse(has_shape_keys, "Shape keys must be purged at LOD2 when purge_shape_keys is True.")

    def test_lod_tier_monotonicity_and_pivot_parity(self) -> None:
        """Verify generated LOD tiers have monotonically non-increasing triangles and <=1e-4 pivot parity."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None:
                return
            import bmesh

            mesh = bpy.data.meshes.new("SM_MonoSphere_Mesh")
            bm = bmesh.new()
            bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=1.5)
            bm.to_mesh(mesh)
            bm.free()
            mesh.update()

            obj = bpy.data.objects.new("SM_MonoSphere", mesh)
            obj.location = (2.5, -1.5, 0.75)
            scene.collection.objects.link(obj)
            obj.select_set(True)
            bpy.context.view_layer.objects.active = obj

            props: Any = getattr(scene, "lod_tool", None)
            if props is None:
                return
            props.export_base_name = "SM_MonoSphere"

            ops: Any = cast(Any, bpy.ops).omnimesh
            self.assertEqual(ops.analyze_and_configure(), {"FINISHED"})
            self.assertEqual(ops.generate_all(), {"FINISHED"})

            lod0_tris = sum(max(0, len(p.vertices) - 2) for p in cast(Any, obj.data).polygons)
            lod0_pivot = obj.matrix_world.translation.copy()
            tier_tris = [lod0_tris]

            for tier_idx in range(1, int(props.lod_count)):
                coll = bpy.data.collections.get(f"SM_MonoSphere_LOD{tier_idx}")
                self.assertIsNotNone(coll, f"Expected SM_MonoSphere_LOD{tier_idx} collection")
                if coll is None:
                    return
                tier_meshes = [o for o in list(cast(Any, coll.objects)) if o.type == "MESH"]
                self.assertGreater(len(tier_meshes), 0, f"Expected mesh in LOD{tier_idx}")
                t_count = sum(sum(max(0, len(p.vertices) - 2) for p in cast(Any, o.data).polygons) for o in tier_meshes)
                tier_tris.append(t_count)
                for o in tier_meshes:
                    delta = (o.matrix_world.translation - lod0_pivot).length
                    self.assertLessEqual(delta, 1e-4, f"Pivot drift {delta} > 1e-4 on {o.name}")

            for i in range(len(tier_tris) - 1):
                self.assertGreaterEqual(
                    tier_tris[i],
                    tier_tris[i + 1],
                    f"Non-monotonic LOD triangle count: {tier_tris}",
                )
            self.assertLess(tier_tris[-1], tier_tris[0], f"Final LOD did not reduce triangles: {tier_tris}")

    def test_tau_sse_monotonicity_across_former_discontinuity(self) -> None:
        """Verify higher tau_sse across 0.08 -> 0.45 -> 1.20 yields monotonically decreasing SSE-driven LOD1 tris."""
        if not bpy:
            return
        from types import SimpleNamespace

        import bmesh
        from core.lod_generator import generate_all_lods

        lod1_tris_by_tau: list[int] = []
        for tau_val in (0.08, 0.45, 1.20):
            with in_blender_sandbox() as scene:
                if scene is None:
                    return
                mesh = bpy.data.meshes.new("SM_TauSphere_Mesh")
                bm = bmesh.new()
                bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=1.0)
                bm.to_mesh(mesh)
                bm.free()
                mesh.update()

                obj = bpy.data.objects.new("SM_TauSphere", mesh)
                scene.collection.objects.link(obj)
                obj.select_set(True)
                bpy.context.view_layer.objects.active = obj

                t0 = SimpleNamespace(
                    screen_size_pct=100.0,
                    target_tris_pct=100.0,
                    distance_m=1.0,
                    actual_tris=0,
                    actual_triangles=0,
                    mat_slots_count=0,
                    generated_obj=None,
                    state="SOURCE",
                    target_tris=0,
                    is_impostor=False,
                )
                t1 = SimpleNamespace(
                    screen_size_pct=65.0,
                    target_tris_pct=0.0,
                    distance_m=3.0,
                    actual_tris=0,
                    actual_triangles=0,
                    mat_slots_count=0,
                    generated_obj=None,
                    state="PLANNED",
                    target_tris=0,
                    is_impostor=False,
                )
                sse_props = SimpleNamespace(
                    enable_slender_culling=False,
                    tau_sse=tau_val,
                    enable_occlusion_culling=False,
                    occlusion_lod_start=2,
                    occlusion_ray_density=16,
                    occlusion_evaluate_alpha=False,
                    pin_uv_seams=True,
                    pin_material_borders=True,
                    preserve_silhouette=True,
                    msfs_preserve_decals=False,
                    purge_shape_keys=True,
                    preserve_slot_indexing=True,
                    enable_bone_pruning=False,
                    max_bone_influences=4,
                    enable_impostor_lod=False,
                    impostor_mode="8WAY",
                    impostor_render_underside=False,
                    impostor_grid_size=8,
                    impostor_replace_last_lod=False,
                    lod_preset_budget_mode="PERCENTAGE",
                    lods=[t0, t1],
                    last_culled_slender_count=0,
                    last_generated_base_tris=0,
                    last_generated_final_tris=0,
                    last_generated_reduction_pct=0.0,
                    last_generated_tier_count=0,
                )

                ok, msg = generate_all_lods(
                    bpy.context,
                    cast(Any, sse_props),
                    [obj],
                    base_name="SM_TauSphere",
                )
                self.assertTrue(ok, msg)

                lod1_coll = bpy.data.collections.get("SM_TauSphere_LOD1")
                self.assertIsNotNone(lod1_coll)
                if lod1_coll is None:
                    return
                lod1_tris = sum(
                    sum(max(0, len(p.vertices) - 2) for p in cast(Any, o.data).polygons)
                    for o in list(cast(Any, lod1_coll.objects))
                    if o.type == "MESH"
                )
                lod1_tris_by_tau.append(lod1_tris)

        self.assertGreater(lod1_tris_by_tau[0], lod1_tris_by_tau[1], f"tau 0.08 vs 0.45: {lod1_tris_by_tau}")
        self.assertGreater(lod1_tris_by_tau[1], lod1_tris_by_tau[2], f"tau 0.45 vs 1.20: {lod1_tris_by_tau}")

    def test_generate_all_purges_stale_preexisting_tier_objects(self) -> None:
        """Verify regenerating LODs clears stale foreign objects (e.g. x1_* from engine import) in _LOD1."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None:
                return
            import bmesh

            root_coll = bpy.data.collections.new("SM_StaleTier_LOD0")
            scene.collection.children.link(root_coll)
            lod0_mesh = bpy.data.meshes.new("SM_StaleTier_Base_Mesh")
            bm = bmesh.new()
            bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=8, radius=1.0)
            bm.to_mesh(lod0_mesh)
            bm.free()
            lod0_obj = bpy.data.objects.new("x0_Hull", lod0_mesh)
            root_coll.objects.link(lod0_obj)

            # Pre-populate _LOD1 with a stale imported mesh whose name differs from x0_Hull_LOD1
            lod1_coll = bpy.data.collections.new("SM_StaleTier_LOD1")
            scene.collection.children.link(lod1_coll)
            stale_mesh = bpy.data.meshes.new("x1_Stale_Mesh")
            bm_s = bmesh.new()
            bmesh.ops.create_cube(bm_s, size=2.0)
            bm_s.to_mesh(stale_mesh)
            bm_s.free()
            stale_obj = bpy.data.objects.new("x1_Hull", stale_mesh)
            lod1_coll.objects.link(stale_obj)

            lod0_obj.select_set(True)
            bpy.context.view_layer.objects.active = lod0_obj
            props: Any = getattr(scene, "lod_tool", None)
            if props is None:
                return
            props.export_base_name = "SM_StaleTier"
            props.active_asset = "SM_StaleTier"

            ops: Any = cast(Any, bpy.ops).omnimesh
            lod0_before = snapshot_lod0_state(root_coll)
            self.assertEqual(ops.analyze_and_configure(), {"FINISHED"})
            self.assertEqual(ops.generate_all(), {"FINISHED"})
            self.assertEqual(snapshot_lod0_state(root_coll), lod0_before)
            assert_collection_mesh_health(self, lod1_coll, check_leftover_modifiers=True)

            lod1_meshes = [o for o in list(cast(Any, lod1_coll.objects)) if o.type == "MESH"]
            self.assertEqual(len(lod1_meshes), 1, f"Expected stale x1_Hull purged, got {[o.name for o in lod1_meshes]}")
            self.assertIsNone(bpy.data.objects.get("x1_Hull"))

    def test_cascading_lods_with_unapplied_modifier_and_selective_sync(self) -> None:
        """Verify LOD0 unapplied modifiers evaluate accurately, LOD0 stays untouched, and selective sync works."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None:
                return
            import bmesh

            mesh = bpy.data.meshes.new("SM_SubsurfCube_Mesh")
            bm = bmesh.new()
            bmesh.ops.create_cube(bm, size=2.0)
            bm.to_mesh(mesh)
            bm.free()
            mesh.update()

            obj = bpy.data.objects.new("SM_SubsurfCube", mesh)
            sub_mod = cast(Any, obj.modifiers.new(name="Subsurf", type="SUBSURF"))
            sub_mod.levels = 2
            sub_mod.render_levels = 2
            scene.collection.objects.link(obj)
            obj.select_set(True)
            bpy.context.view_layer.objects.active = obj

            props: Any = getattr(scene, "lod_tool", None)
            if props is None:
                return
            props.export_base_name = "SM_SubsurfCube"
            props.lod_count = 3

            ops: Any = cast(Any, bpy.ops).omnimesh
            bpy.context.view_layer.update()
            lod0_before = snapshot_lod0_state(scene.collection)
            self.assertEqual(ops.analyze_and_configure(), {"FINISHED"})
            self.assertEqual(ops.generate_all(), {"FINISHED"})
            root_coll = bpy.data.collections.get("SM_SubsurfCube")
            self.assertIsNotNone(root_coll)
            if root_coll is not None:
                self.assertEqual(snapshot_lod0_state(root_coll), lod0_before)

            # Evaluated LOD0 subsurf level 2 cube = 96 quads = 192 triangles (raw mesh is only 12)
            self.assertGreater(props.lods[0].actual_tris, 100)
            self.assertGreater(props.last_generated_base_tris, 100)

            # LOD0 must remain untouched with its SUBSURF modifier intact
            self.assertEqual(len(obj.modifiers), 1)
            self.assertEqual(obj.modifiers[0].type, "SUBSURF")

            lod1_coll = bpy.data.collections.get("SM_SubsurfCube_LOD1")
            lod2_coll = bpy.data.collections.get("SM_SubsurfCube_LOD2")
            self.assertIsNotNone(lod1_coll)
            self.assertIsNotNone(lod2_coll)
            if lod1_coll is None or lod2_coll is None:
                return
            assert_collection_mesh_health(self, lod1_coll, check_leftover_modifiers=True)
            assert_collection_mesh_health(self, lod2_coll, check_leftover_modifiers=True)

            lod1_obj = next(o for o in list(cast(Any, lod1_coll.objects)) if o.type == "MESH")
            lod2_obj = next(o for o in list(cast(Any, lod2_coll.objects)) if o.type == "MESH")
            self.assertEqual(len(lod1_obj.modifiers), 0)
            lod1_tris = sum(max(0, len(p.vertices) - 2) for p in cast(Any, lod1_obj.data).polygons)
            lod2_tris = sum(max(0, len(p.vertices) - 2) for p in cast(Any, lod2_obj.data).polygons)
            self.assertLess(lod1_tris, props.lods[0].actual_tris)
            self.assertLessEqual(lod2_tris, lod1_tris)

            # Edit LOD1 and regenerate: all cascading tiers must rebuild deterministically with no inversion
            props.lods[1].target_tris_pct = max(5.0, float(props.lods[1].target_tris_pct) * 0.5)
            self.assertEqual(ops.generate_all(), {"FINISHED"})
            lod1_obj_after = next(o for o in list(cast(Any, lod1_coll.objects)) if o.type == "MESH")
            lod2_obj_after = next(o for o in list(cast(Any, lod2_coll.objects)) if o.type == "MESH")
            lod1_tris_after = sum(max(0, len(p.vertices) - 2) for p in cast(Any, lod1_obj_after.data).polygons)
            lod2_tris_after = sum(max(0, len(p.vertices) - 2) for p in cast(Any, lod2_obj_after.data).polygons)
            self.assertLess(lod1_tris_after, lod1_tris)
            self.assertLessEqual(lod2_tris_after, lod1_tris_after)

    def test_slender_culls_open_ended_cable_with_protect_silhouettes(self) -> None:
        """Verify SlenderFeatureCuller culls thin open-ended cables even when protect_silhouettes=True."""
        import bmesh
        from core.slender import cull_slender_features

        with in_blender_sandbox() as scene:
            if scene is None or bpy is None:
                return

            bpy.ops.mesh.primitive_cylinder_add(radius=0.005, depth=2.0, end_fill_type="NOTHING")
            cable = bpy.context.active_object
            assert cable is not None and cable.data is not None

            bm = bmesh.new()
            try:
                bm.from_mesh(cast(Any, cable.data))
                self.assertTrue(any(e.is_boundary for e in bm.edges))
                # Include a solid main hull island, a large 2m x 1m flat sheet, and a thin 2m x 0.01m ribbon
                bmesh.ops.create_cube(bm, size=4.0)
                flat_v = [
                    bm.verts.new((10.0, 0.0, 0.0)),
                    bm.verts.new((12.0, 0.0, 0.0)),
                    bm.verts.new((12.0, 1.0, 0.0)),
                    bm.verts.new((10.0, 1.0, 0.0)),
                ]
                flat_face = bm.faces.new(flat_v)
                rib_v = [
                    bm.verts.new((20.0, 0.0, 0.0)),
                    bm.verts.new((22.0, 0.0, 0.0)),
                    bm.verts.new((22.0, 0.01, 0.0)),
                    bm.verts.new((20.0, 0.01, 0.0)),
                ]
                rib_face = bm.faces.new(rib_v)
                # Also verify a watertight solidified glass sheet (1.5m x 0.8m x 0.004m) survives culling
                glass_ret = bmesh.ops.create_cube(bm, size=1.0)
                glass_verts = glass_ret["verts"]
                for gv in glass_verts:
                    gv.co.x = gv.co.x * 1.5 + 30.0
                    gv.co.y = gv.co.y * 0.8
                    gv.co.z = gv.co.z * 0.004
                glass_faces = [f for f in bm.faces if any(v in glass_verts for v in f.verts)]
                bm.faces.ensure_lookup_table()
                res = cull_slender_features(
                    bm,
                    screen_size_pct=10.0,
                    root_radius_m=5.0,
                    tau_sse=0.5,
                )
                self.assertEqual(res["culled_islands"], 2)
                self.assertGreater(res["culled_faces"], 1)
                self.assertTrue(flat_face.is_valid)
                self.assertFalse(rib_face.is_valid)
                self.assertTrue(all(gf.is_valid for gf in glass_faces))
            finally:
                bm.free()

            # Verify pure flat-shaded meshes keep crisp geometric normals (DATA_TRANSFER skipped cleanly)
            bpy.ops.mesh.primitive_cube_add(size=2.0)
            flat_cube = bpy.context.active_object
            assert flat_cube is not None and flat_cube.data is not None
            flat_copy = flat_cube.copy()
            assert flat_copy is not None
            flat_copy.data = cast(Any, flat_cube.data).copy()
            scene.collection.objects.link(flat_copy)
            from core.normals import reproject_custom_split_normals

            self.assertFalse(reproject_custom_split_normals(flat_copy, flat_cube, context=bpy.context))
            self.assertFalse(cast(Any, flat_copy.data).has_custom_normals)

    def test_occlusion_preserves_exterior_glass_and_culls_interior(self) -> None:
        """Verify HardenedOcclusionCuller keeps unblocked transparent exterior faces while culling interior shells."""
        import bmesh
        from core.occlusion import cull_interior_faces

        with in_blender_sandbox() as scene:
            if scene is None or bpy is None:
                return

            mat_opaque = bpy.data.materials.new("HullOpaque")
            mat_opaque.use_nodes = True
            mat_glass = bpy.data.materials.new("CockpitGlass")
            mat_glass.use_nodes = True
            if mat_glass.node_tree:
                bsdf = next((n for n in mat_glass.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
                if bsdf:
                    alpha_inp = bsdf.inputs.get("Alpha")
                    if alpha_inp is not None:
                        cast(Any, alpha_inp).default_value = 0.25

            mesh_data = bpy.data.meshes.new("OcclusionMixMesh")
            obj = bpy.data.objects.new("OcclusionMix", mesh_data)
            scene.collection.objects.link(obj)
            mesh_data.materials.append(mat_opaque)  # slot 0
            mesh_data.materials.append(mat_glass)  # slot 1

            bm = bmesh.new()
            try:
                # 1. Outer opaque enclosure (radius ~2.0, slot 0)
                bmesh.ops.create_cube(bm, size=4.0)
                for f in bm.faces:
                    f.material_index = 0
                outer_set = set(bm.faces)

                # 2. Occluded inner opaque box strictly inside outer enclosure (size 0.5, slot 0)
                res_inner = bmesh.ops.create_cube(bm, size=0.5)
                inner_verts = set(res_inner["verts"])
                for f in bm.faces:
                    if f not in outer_set and all(v in inner_verts for v in f.verts):
                        f.material_index = 0

                # 3. Exterior canopy glass quad floating cleanly outside (+Z = 3.0, slot 1)
                g_verts = [
                    bm.verts.new((-1.0, -1.0, 3.0)),
                    bm.verts.new((1.0, -1.0, 3.0)),
                    bm.verts.new((1.0, 1.0, 3.0)),
                    bm.verts.new((-1.0, 1.0, 3.0)),
                ]
                glass_face = bm.faces.new(g_verts)
                glass_face.material_index = 1

                res = cull_interior_faces(obj, bm, ray_density=16, evaluate_alpha=True)
                self.assertEqual(res["culled_islands"], 1)
                remaining_glass = [f for f in bm.faces if f.material_index == 1]
                self.assertEqual(len(remaining_glass), 1)
            finally:
                bm.free()

    def test_rigged_custom_normals_material_cap_and_planar_ngon_triangulation(self) -> None:
        """Verify rigged custom split normals survive LODs, >=25% materials stay, and planar skips leave no N-gons."""
        import bmesh
        from core.lod_generator import generate_all_lods
        from core.materials import consolidate_micro_materials

        with in_blender_sandbox() as scene:
            if scene is None or bpy is None:
                return

            # 1. Rigged smooth mesh with explicit custom split normals
            mesh_obj, arm_obj = create_skinned_mesh("SM_CustomNormSkinned")
            mesh_data = cast(Any, mesh_obj.data)
            for p in mesh_data.polygons:
                p.use_smooth = True
            loop_normals = [(0.0, 0.0, 1.0)] * len(mesh_data.loops)
            mesh_data.normals_split_custom_set(loop_normals)
            self.assertTrue(mesh_data.has_custom_normals)

            props: Any = getattr(scene, "lod_tool", None)
            self.assertIsNotNone(props)
            props.lods.clear()
            for idx, (s_pct, t_pct) in enumerate(((100.0, 100.0), (90.0, 100.0), (40.0, 50.0))):
                item = props.lods.add()
                item.lod_index = idx
                item.screen_size_pct = s_pct
                item.target_tris_pct = t_pct
            props.enable_occlusion_culling = False
            props.enable_slender_culling = False
            props.enable_impostor_lod = False

            ok_rig, msg_rig = generate_all_lods(
                bpy.context,
                props,
                [mesh_obj],
                armature_obj=arm_obj,
                base_name="SM_CustomNormSkinned",
            )
            self.assertTrue(ok_rig, msg_rig)
            for lod_name in ("SM_CustomNormSkinned_LOD1", "SM_CustomNormSkinned_LOD2"):
                lod_rig = bpy.data.objects.get(lod_name)
                self.assertIsNotNone(lod_rig, f"Missing {lod_name}")
                assert lod_rig is not None
                self.assertTrue(cast(Any, lod_rig.data).has_custom_normals, f"Lost custom normals on {lod_name}")

            # 2. Micro-material cap & normal preservation with active polygon reassignment
            cube_mesh = bpy.data.meshes.new("SM_TwoMatCube_Mesh")
            bm_c = bmesh.new()
            bmesh.ops.create_cube(bm_c, size=1.0)
            bm_c.to_mesh(cube_mesh)
            bm_c.free()
            cube_obj = bpy.data.objects.new("SM_TwoMatCube", cube_mesh)
            scene.collection.objects.link(cube_obj)
            m0 = bpy.data.materials.new("Hull_Primary")
            m1 = bpy.data.materials.new("Trim_Secondary")
            m2 = bpy.data.materials.new("Micro_Tertiary")
            cube_mesh.materials.append(m0)
            cube_mesh.materials.append(m1)
            cube_mesh.materials.append(m2)
            for idx, poly in enumerate(cube_mesh.polygons):
                poly.use_smooth = True
                if idx < 2:
                    poly.material_index = 1  # 2/6 = 33.3% -> survives 25% cap
                elif idx == 2:
                    poly.material_index = 2  # 1/6 = 16.7% -> consolidated into slot 0
                else:
                    poly.material_index = 0  # 3/6 = 50.0% dominant
            cube_mesh.normals_split_custom_set([(0.0, 0.0, 1.0)] * len(cube_mesh.loops))

            cons = consolidate_micro_materials(
                cube_obj, area_crit=10.0, protect_semantic_materials=False, preserve_slot_indexing=True
            )
            self.assertEqual(cons, {"consolidated_slots": 1, "faces_reassigned": 1})
            self.assertTrue(cast(Any, cube_obj.data).has_custom_normals)

            # 3. Planar limited dissolve at <15% screen size when QEM is skipped must not leave >4-vert N-gons
            grid_mesh = bpy.data.meshes.new("SM_FlatGrid_Mesh")
            bm_g = bmesh.new()
            bmesh.ops.create_grid(bm_g, x_segments=4, y_segments=4, size=2.0)
            bm_g.to_mesh(grid_mesh)
            bm_g.free()
            grid_obj = bpy.data.objects.new("SM_FlatGrid", grid_mesh)
            scene.collection.objects.link(grid_obj)

            props.lods.clear()
            for idx, (s_pct, t_pct) in enumerate(((100.0, 100.0), (5.0, 60.0))):
                item = props.lods.add()
                item.lod_index = idx
                item.screen_size_pct = s_pct
                item.target_tris_pct = t_pct
            ok_grid, msg_grid = generate_all_lods(
                bpy.context, props, [grid_obj], armature_obj=None, base_name="SM_FlatGrid"
            )
            self.assertTrue(ok_grid, msg_grid)
            lod1_grid = bpy.data.objects.get("SM_FlatGrid_LOD1")
            self.assertIsNotNone(lod1_grid)
            assert lod1_grid is not None
            max_poly_verts = max(len(p.vertices) for p in cast(Any, lod1_grid.data).polygons)
            self.assertLessEqual(max_poly_verts, 4, f"Planar dissolve left N-gon with {max_poly_verts} vertices.")


if __name__ == "__main__":
    unittest.main()
