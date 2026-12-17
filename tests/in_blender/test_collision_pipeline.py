"""
In-Blender Integration Tests for Convex Hull Collision Decomposition & Management.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import unittest

if TYPE_CHECKING:
    import bmesh
    import bpy
    from tests.in_blender.fixtures import create_hierarchy_fixture, in_blender_sandbox
else:
    try:
        import bmesh
        import bpy
        from tests.in_blender.fixtures import create_hierarchy_fixture, in_blender_sandbox
    except ImportError:
        bmesh = None
        bpy = None
        create_hierarchy_fixture = None  # type: ignore
        in_blender_sandbox = None  # type: ignore


class TestCollisionPipeline(unittest.TestCase):
    """Verify multi-convex collision hull generation, engine naming, and removal."""

    def setUp(self) -> None:
        if not bpy:
            self.skipTest("Blender bpy runtime not available.")

    def test_generate_collision_hulls_per_object(self) -> None:
        """Verify PER_OBJECT collision decomposition produces valid wireframe convex hulls."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None:
                return
            mesh_objs = create_hierarchy_fixture("SM_CollAsset")
            for obj in mesh_objs:
                obj.select_set(True)
            scene.view_layers[0].objects.active = mesh_objs[0]

            props: Any = getattr(scene, "lod_tool", None)
            if props is None:
                return
            props.export_base_name = "SM_CollAsset"
            props.target_engine = "UE5"
            props.collision_decomposition_mode = "PER_OBJECT"
            props.collision_hull_count = 2

            ops: Any = cast(Any, bpy.ops).omnimesh
            res = ops.generate_collision_hulls()
            self.assertEqual(res, {"FINISHED"})

            # Verify collision collection was created
            coll_name = "SM_CollAsset_Colliders"
            target_coll = bpy.data.collections.get(coll_name)
            self.assertIsNotNone(target_coll, f"Collection '{coll_name}' must exist.")
            if target_coll is None:
                return

            # Verify generated collider objects
            collider_objs = list(target_coll.objects)
            self.assertGreater(len(collider_objs), 0, "At least one collider must be generated.")

            for c_obj in collider_objs:
                self.assertTrue(
                    c_obj.name.startswith("UCX_"), f"UE5 collider name should start with UCX_: {c_obj.name}"
                )
                self.assertTrue(c_obj.get("_is_collider", False), "Collider must have _is_collider tag.")
                self.assertEqual(c_obj.display_type, "WIRE", "Collider display_type must be WIRE.")
                self.assertTrue(c_obj.show_wire, "Collider show_wire must be True.")
                self.assertTrue(c_obj.hide_render, "Collider hide_render must be True.")
                c_data: Any = c_obj.data
                self.assertGreater(len(c_data.vertices), 3, "Convex hull must have at least 4 vertices.")
                self.assertLessEqual(
                    len(c_data.vertices),
                    props.collision_max_verts_per_hull,
                    "Convex hull must obey max_verts_per_hull.",
                )
                self.assertGreater(len(c_data.polygons), 3, "Convex hull must have at least 4 faces.")
                # Verify closed manifold mesh with no leftover original interior faces
                if bmesh is not None:
                    bm_chk = bmesh.new()
                    try:
                        bm_chk.from_mesh(c_data)
                        non_manifold = sum(1 for e in bm_chk.edges if not e.is_manifold)
                        self.assertEqual(non_manifold, 0, f"Collider '{c_obj.name}' has non-manifold edges.")
                        self.assertTrue(
                            all(len(f.verts) == 3 for f in bm_chk.faces),
                            f"Collider '{c_obj.name}' must be cleanly triangulated.",
                        )
                    finally:
                        bm_chk.free()

    def test_generate_collision_hulls_consolidated(self) -> None:
        """Verify CONSOLIDATED collision decomposition creates unified assembly hulls."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None:
                return
            mesh_objs = create_hierarchy_fixture("SM_ConsolAsset")
            for obj in mesh_objs:
                obj.select_set(True)
            scene.view_layers[0].objects.active = mesh_objs[0]

            props: Any = getattr(scene, "lod_tool", None)
            if props is None:
                return
            props.export_base_name = "SM_ConsolAsset"
            props.collision_decomposition_mode = "CONSOLIDATED"
            props.collision_hull_count = 2

            ops: Any = cast(Any, bpy.ops).omnimesh
            res = ops.generate_collision_hulls()
            self.assertEqual(res, {"FINISHED"})

            coll_name = "SM_ConsolAsset_Colliders"
            target_coll = bpy.data.collections.get(coll_name)
            self.assertIsNotNone(target_coll, f"Collection '{coll_name}' must exist.")
            if target_coll is None:
                return

            collider_objs = list(target_coll.objects)
            self.assertGreater(len(collider_objs), 0, "Consolidated colliders must be generated.")
            for c_obj in collider_objs:
                self.assertTrue(c_obj.get("_is_collider", False))
                c_data: Any = c_obj.data
                self.assertGreater(len(c_data.vertices), 3)
                if bmesh is not None:
                    bm_chk = bmesh.new()
                    try:
                        bm_chk.from_mesh(c_data)
                        self.assertEqual(sum(1 for e in bm_chk.edges if not e.is_manifold), 0)
                    finally:
                        bm_chk.free()

    def test_per_object_vs_consolidated_and_collection_first_scope(self) -> None:
        """Verify PER_OBJECT vs CONSOLIDATED diverge on multi-part assets and ALL scope works unselected."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None or bmesh is None:
                return

            # Create two distinct asset collections: Table (5 parts) and Crate (1 cube)
            table_coll = bpy.data.collections.new("SM_Table")
            scene.collection.children.link(table_coll)
            for idx, (loc, scale) in enumerate(
                [
                    ((0.0, 0.0, 1.0), (2.0, 1.0, 0.1)),
                    ((-0.9, -0.4, 0.5), (0.1, 0.1, 1.0)),
                    ((0.9, -0.4, 0.5), (0.1, 0.1, 1.0)),
                    ((-0.9, 0.4, 0.5), (0.1, 0.1, 1.0)),
                    ((0.9, 0.4, 0.5), (0.1, 0.1, 1.0)),
                ]
            ):
                m = bpy.data.meshes.new(f"Table_Part_{idx}_Mesh")
                bm = bmesh.new()
                bmesh.ops.create_cube(bm, size=1.0)
                bm.to_mesh(m)
                bm.free()
                o = bpy.data.objects.new(f"Table_Part_{idx}", m)
                o.location = loc
                o.scale = scale
                table_coll.objects.link(o)

            crate_coll = bpy.data.collections.new("SM_Crate")
            scene.collection.children.link(crate_coll)
            cm = bpy.data.meshes.new("SM_Crate_Mesh")
            bm_c = bmesh.new()
            bmesh.ops.create_cube(bm_c, size=1.0)
            bm_c.to_mesh(cm)
            bm_c.free()
            crate_obj = bpy.data.objects.new("SM_Crate", cm)
            crate_obj.location = (5.0, 0.0, 0.5)
            crate_coll.objects.link(crate_obj)

            # Clear viewport selection completely to test Collection-First poll & execute!
            bpy.ops.object.select_all(action="DESELECT")
            scene.view_layers[0].objects.active = None
            scene.view_layers[0].update()

            props: Any = getattr(scene, "lod_tool", None)
            if props is None:
                return
            props.target_engine = "UNITY_6"
            props.collision_hull_count = 3

            ops: Any = cast(Any, bpy.ops).omnimesh
            self.assertTrue(ops.generate_collision_hulls.poll())

            # 1. Single target SM_Table in CONSOLIDATED (<= 3 hulls) vs PER_OBJECT (>= 5 hulls)
            props.active_asset = "SM_Table"
            props.collision_decomposition_mode = "CONSOLIDATED"
            self.assertEqual(ops.generate_collision_hulls(), {"FINISHED"})
            table_colls_con = list(bpy.data.collections["SM_Table_Colliders"].objects)
            self.assertLessEqual(len(table_colls_con), 3)

            props.collision_decomposition_mode = "PER_OBJECT"
            self.assertEqual(ops.generate_collision_hulls(), {"FINISHED"})
            table_colls_per = list(bpy.data.collections["SM_Table_Colliders"].objects)
            self.assertGreaterEqual(len(table_colls_per), 5)

            # 2. Target Scope = ALL generates colliders for both SM_Table and SM_Crate with nothing selected
            props.active_asset = "ALL"
            self.assertEqual(ops.generate_collision_hulls(), {"FINISHED"})
            self.assertIsNotNone(bpy.data.collections.get("SM_Table_Colliders"))
            crate_colliders = bpy.data.collections.get("SM_Crate_Colliders")
            self.assertIsNotNone(crate_colliders)
            if crate_colliders is not None:
                self.assertEqual(len(crate_colliders.objects), 1)
                c_crate: Any = crate_colliders.objects[0].data
                # A cube hull must have 8 verts and 12 triangles (not 18 polygons with leftover quads)
                self.assertEqual(len(c_crate.vertices), 8)
                self.assertEqual(len(c_crate.polygons), 12)

    def test_collider_removal_preserves_other_asset_colliders(self) -> None:
        """Verify removing colliders for one asset preserves sibling asset colliders in Blender."""
        from core.collision import CollisionManager

        with in_blender_sandbox() as scene:
            if scene is None or bpy is None:
                return
            objs_a = create_hierarchy_fixture("SM_KeepAsset")
            objs_b = create_hierarchy_fixture("SM_PurgeAsset")
            CollisionManager.generate_colliders_for_objects(
                objs_a, "SM_KeepAsset", hull_count=1, scene=scene, blend_data=bpy.data
            )
            CollisionManager.generate_colliders_for_objects(
                objs_b, "SM_PurgeAsset", hull_count=1, scene=scene, blend_data=bpy.data
            )
            keep_coll = bpy.data.collections.get("SM_KeepAsset_Colliders")
            purge_coll = bpy.data.collections.get("SM_PurgeAsset_Colliders")
            self.assertIsNotNone(keep_coll)
            self.assertIsNotNone(purge_coll)
            keep_count_before = len(list(keep_coll.objects)) if keep_coll else 0
            self.assertGreater(keep_count_before, 0)

            removed = CollisionManager.remove_colliders_for_objects(objs_b, "SM_PurgeAsset", blend_data=bpy.data)
            self.assertGreater(removed, 0)
            self.assertEqual(len(list(keep_coll.objects)) if keep_coll else 0, keep_count_before)
            self.assertEqual(len(list(purge_coll.objects)) if purge_coll else 0, 0)
