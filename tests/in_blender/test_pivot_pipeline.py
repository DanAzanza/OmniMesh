"""
In-Blender Integration Tests for Pivot Preservation & Socket Reparenting Engine.
Blender 4.2+ and 5.2 LTS Compatible.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import unittest

if TYPE_CHECKING:
    import bpy
    from core.pivot import (
        clone_pivot_empty,
        identify_pivots_and_sockets,
        reparent_sockets_to_pivot,
        transform_normal_to_pivot_space,
        transform_vertex_to_pivot_space,
    )
    from mathutils import Matrix, Vector
    from tests.in_blender.fixtures import in_blender_sandbox
else:
    try:
        import bpy
        from core.pivot import (
            clone_pivot_empty,
            identify_pivots_and_sockets,
            reparent_sockets_to_pivot,
            transform_normal_to_pivot_space,
            transform_vertex_to_pivot_space,
        )
        from mathutils import Matrix, Vector
        from tests.in_blender.fixtures import in_blender_sandbox
    except ImportError:
        bpy = None
        PivotPreservationEngine = None  # type: ignore
        Matrix = None  # type: ignore
        Vector = None  # type: ignore
        in_blender_sandbox = None  # type: ignore


class TestPivotPipeline(unittest.TestCase):
    """Verify identification, cloning, and transformation math for root pivots and engine sockets."""

    def setUp(self) -> None:
        if not bpy:
            self.skipTest("Blender bpy runtime not available.")

    def test_identify_pivots_and_sockets(self) -> None:
        """Verify identify_pivots_and_sockets accurately detects empties, meshes, and colliders."""
        with in_blender_sandbox():
            coll = bpy.data.collections.new("Test_Asset_Coll")
            bpy.context.scene.collection.children.link(coll)

            # 1. Pivot empty
            pivot = bpy.data.objects.new("ROOT_Pivot", None)
            coll.objects.link(pivot)

            # 2. Sockets
            sock1 = bpy.data.objects.new("SOCKET_Weapon", None)
            sock2 = bpy.data.objects.new("ATTACH_Muzzle", None)
            coll.objects.link(sock1)
            coll.objects.link(sock2)

            # 3. Visible Mesh
            mesh_data = bpy.data.meshes.new("Body_Mesh")
            mesh_obj = bpy.data.objects.new("SM_Body", mesh_data)
            coll.objects.link(mesh_obj)

            # 4. Collision Hull (should be ignored from meshes)
            coll_data = bpy.data.meshes.new("Collider_Mesh")
            coll_obj = bpy.data.objects.new("UCX_Body_01", coll_data)
            coll_obj["_is_collider"] = True
            coll.objects.link(coll_obj)

            p_obj, sockets, meshes, armatures = identify_pivots_and_sockets(coll)

            self.assertEqual(p_obj, pivot, "Root pivot empty must be detected.")
            self.assertEqual(len(sockets), 2, "Both socket empties must be identified.")
            self.assertIn(sock1, sockets)
            self.assertIn(sock2, sockets)
            self.assertEqual(len(meshes), 1, "Only non-collider mesh must be listed.")
            self.assertEqual(meshes[0], mesh_obj)

    def test_clone_pivot_and_reparent_sockets(self) -> None:
        """Verify sockets reparent to cloned pivot in target LOD collection while preserving world matrix."""
        with in_blender_sandbox():
            src_coll = bpy.data.collections.new("SM_Hero")
            tgt_coll = bpy.data.collections.new("SM_Hero_LOD1")
            bpy.context.scene.collection.children.link(src_coll)
            bpy.context.scene.collection.children.link(tgt_coll)

            # Pivot located at (0, 0, 1)
            pivot = bpy.data.objects.new("SM_Hero_Pivot", None)
            pivot.location = Vector((0.0, 0.0, 1.0))
            src_coll.objects.link(pivot)

            # Socket located at (0.5, 1.0, 2.5)
            socket = bpy.data.objects.new("SOCKET_Hand_R", None)
            socket.location = Vector((0.5, 1.0, 2.5))
            src_coll.objects.link(socket)
            bpy.context.view_layer.update()

            # Clone pivot for LOD1
            cloned_pivot = clone_pivot_empty(pivot, tgt_coll, tier_idx=1, base_name="SM_Hero")
            self.assertIsNotNone(cloned_pivot)
            assert cloned_pivot is not None
            self.assertIn(cloned_pivot.name, tgt_coll.objects)
            self.assertTrue(cloned_pivot.get("is_pivot", False))

            # Reparent socket into target collection
            cloned_sockets = reparent_sockets_to_pivot([socket], cloned_pivot, tgt_coll)
            self.assertEqual(len(cloned_sockets), 1)
            cs = cloned_sockets[0]

            self.assertIn(cs.name, tgt_coll.objects)
            self.assertEqual(cs.parent, cloned_pivot)

            # Evaluate depsgraph so parent-child hierarchy matrices are updated
            bpy.context.view_layer.update()

            # World location must be preserved identically
            orig_world = socket.matrix_world.translation
            cloned_world = cs.matrix_world.translation
            for i in range(3):
                self.assertAlmostEqual(
                    orig_world[i],
                    cloned_world[i],
                    places=4,
                    msg=f"Socket world translation axis {i} drifted after reparenting.",
                )

    def test_transform_vertex_and_normal_to_pivot_space(self) -> None:
        """Verify mathematical coordinate transformation from mesh local space to offset pivot space."""
        mesh_obj = bpy.data.objects.new("DummyMesh", None)
        mesh_obj.matrix_world = Matrix.Translation((2.0, 0.0, 0.0))

        pivot_obj = bpy.data.objects.new("DummyPivot", None)
        pivot_obj.matrix_world = Matrix.Translation((1.0, 0.0, 0.0))

        local_vert = Vector((0.0, 1.0, 0.0))
        # local_vert world pos = (2, 1, 0). Pivot world pos = (1, 0, 0).
        # In pivot space, pos should be (1, 1, 0).
        pivot_vert = transform_vertex_to_pivot_space(local_vert, mesh_obj, pivot_obj)
        self.assertAlmostEqual(pivot_vert.x, 1.0, places=4)
        self.assertAlmostEqual(pivot_vert.y, 1.0, places=4)
        self.assertAlmostEqual(pivot_vert.z, 0.0, places=4)

        # Normals are purely rotational and should remain unchanged under pure translation
        normal = Vector((0.0, 0.0, 1.0))
        pivot_norm = transform_normal_to_pivot_space(normal, mesh_obj, pivot_obj)
        self.assertAlmostEqual(pivot_norm.z, 1.0, places=4)

    def test_clone_mesh_object_preserves_world_transform_with_offset_scaled_pivot(self) -> None:
        """Verify clone_mesh_object preserves matrix_world for unparented and pivot-parented meshes."""
        import bmesh
        from core.lod_setup import clone_mesh_object

        with in_blender_sandbox() as scene:
            if scene is None:
                return
            src_coll = bpy.data.collections.new("SM_Piv_LOD0")
            tgt_coll = bpy.data.collections.new("SM_Piv_LOD1")
            scene.collection.children.link(src_coll)
            scene.collection.children.link(tgt_coll)

            tier_pivot = bpy.data.objects.new("SM_Piv_LOD1_Pivot", None)
            tier_pivot.location = Vector((-0.5, -1.7, -0.6))
            tier_pivot.scale = Vector((0.85, 0.85, 0.85))
            tgt_coll.objects.link(tier_pivot)

            src_pivot = bpy.data.objects.new("SM_Piv_Pivot", None)
            src_pivot.location = Vector((0.2, 0.4, 0.8))
            src_pivot.scale = Vector((1.2, 1.2, 1.2))
            src_coll.objects.link(src_pivot)

            def _make_cube(name: str, loc: tuple[float, float, float]) -> bpy.types.Object:
                m = bpy.data.meshes.new(f"{name}_Mesh")
                bm = bmesh.new()
                bmesh.ops.create_cube(bm, size=1.0)
                bm.to_mesh(m)
                bm.free()
                o = bpy.data.objects.new(name, m)
                o.location = Vector(loc)
                src_coll.objects.link(o)
                return o

            unparented = _make_cube("Body", (0.0, 1.7, 0.38))
            pivoted = _make_cube("Wing", (2.5, -0.3, 0.1))
            bpy.context.view_layer.update()
            pivoted.parent = src_pivot
            pivoted.matrix_parent_inverse = src_pivot.matrix_world.inverted()
            bpy.context.view_layer.update()

            unparented_mw = unparented.matrix_world.copy()
            pivoted_mw = pivoted.matrix_world.copy()

            c1 = clone_mesh_object(unparented, "Body_LOD1", tgt_coll, tier_pivot, (src_pivot,), bpy.context)
            c2 = clone_mesh_object(pivoted, "Wing_LOD1", tgt_coll, tier_pivot, (src_pivot,), bpy.context)
            self.assertIsNotNone(c1)
            self.assertIsNotNone(c2)
            assert c1 is not None and c2 is not None
            self.assertEqual(c1.parent, tier_pivot)
            self.assertEqual(c2.parent, tier_pivot)
            for row in range(4):
                for col in range(4):
                    self.assertAlmostEqual(c1.matrix_world[row][col], unparented_mw[row][col], places=4)
                    self.assertAlmostEqual(c2.matrix_world[row][col], pivoted_mw[row][col], places=4)

    def test_aircraft_hierarchy_lods_preserve_world_transforms(self) -> None:
        """Verify LOD generation does not misidentify skel_* parents as pivot and preserves world transforms."""
        import math
        import bmesh
        from mathutils import Quaternion
        from core.lod_generator import generate_all_lods

        with in_blender_sandbox() as scene:
            if scene is None:
                return
            lod0_coll = bpy.data.collections.new("SM_Plane_LOD0")
            scene.collection.children.link(lod0_coll)

            skel_gear = bpy.data.objects.new("skel_Gear_Front", None)
            skel_gear.location = Vector((0.0, -2.1, -0.48))
            skel_gear.scale = Vector((0.8517, 0.8517, 0.8517))
            skel_gear.rotation_mode = "QUATERNION"
            skel_gear.rotation_quaternion = Quaternion((1.0, 0.0, 0.0), math.radians(92.0))
            scene.collection.objects.link(skel_gear)

            skel_tire = bpy.data.objects.new("skel_Tire_Front", None)
            skel_tire.parent = skel_gear
            skel_tire.location = Vector((0.0, 0.0, -0.49))
            scene.collection.objects.link(skel_tire)

            skel_door = bpy.data.objects.new("skel_Door_Right", None)
            skel_door.location = Vector((-0.15, -1.7, -0.64))
            skel_door.scale = Vector((0.8517, 0.8517, 0.8517))
            scene.collection.objects.link(skel_door)

            def _make_sphere(
                name: str, loc: tuple[float, float, float], parent: bpy.types.Object | None
            ) -> bpy.types.Object:
                m = bpy.data.meshes.new(f"{name}_Mesh")
                bm = bmesh.new()
                bmesh.ops.create_uvsphere(bm, u_segments=12, v_segments=8, radius=0.5)
                bm.to_mesh(m)
                bm.free()
                o = bpy.data.objects.new(name, m)
                o.parent = parent
                o.location = Vector(loc)
                lod0_coll.objects.link(o)
                return o

            fuselage = _make_sphere("Fuselage", (0.0, 1.708, 0.383), None)
            wing_l = _make_sphere("Wing_Left", (2.921, -0.035, -0.242), None)
            door_r = _make_sphere("LandingDoor_Right", (0.093, -0.001, 0.024), skel_door)
            tire_f = _make_sphere("Tire_Front", (0.0, 0.0, 0.0), skel_tire)
            bpy.context.view_layer.update()

            src_meshes = [fuselage, wing_l, door_r, tire_f]
            expected_mw = {o.name: o.matrix_world.copy() for o in src_meshes}

            props: Any = getattr(scene, "lod_tool", None)
            self.assertIsNotNone(props)
            props.lods.clear()
            for idx, (s_pct, t_pct) in enumerate(((100.0, 100.0), (50.0, 60.0), (25.0, 35.0))):
                item = props.lods.add()
                item.lod_index = idx
                item.screen_size_pct = s_pct
                item.target_tris_pct = t_pct
            props.enable_impostor_lod = False
            props.enable_occlusion_culling = False
            props.enable_slender_culling = False

            ok, msg = generate_all_lods(
                context=bpy.context,
                props=props,
                mesh_objs=src_meshes,
                armature_obj=None,
                base_name="SM_Plane",
            )
            self.assertTrue(ok, msg)
            bpy.context.view_layer.update()

            for tier_idx in (1, 2):
                self.assertIsNone(bpy.data.objects.get(f"SM_Plane_LOD{tier_idx}_Pivot"))
                t_coll = bpy.data.collections.get(f"SM_Plane_LOD{tier_idx}")
                self.assertIsNotNone(t_coll)
                assert t_coll is not None
                for src in src_meshes:
                    lod_obj = bpy.data.objects.get(f"{src.name}_LOD{tier_idx}")
                    self.assertIsNotNone(lod_obj)
                    assert lod_obj is not None
                    self.assertEqual(lod_obj.parent, src.parent)
                    for row in range(4):
                        for col in range(4):
                            self.assertAlmostEqual(
                                lod_obj.matrix_world[row][col],
                                expected_mw[src.name][row][col],
                                places=4,
                                msg=f"Transform drifted for {lod_obj.name} [{row},{col}]",
                            )

    def test_reparent_mixed_bone_and_pivot_sockets(self) -> None:
        """Verify BONE-parented sockets stay bound to armature bone while stale OBJECT sockets reparent cleanly."""
        with in_blender_sandbox() as scene:
            if scene is None:
                return
            tgt_coll = bpy.data.collections.new("SM_Mix_LOD1")
            scene.collection.children.link(tgt_coll)

            arm_data = bpy.data.armatures.new("MixArmData")
            arm_obj = bpy.data.objects.new("MixArm", arm_data)
            scene.collection.objects.link(arm_obj)
            bpy.context.view_layer.objects.active = arm_obj
            bpy.ops.object.mode_set(mode="EDIT")
            bone = arm_data.edit_bones.new("HandBone")
            bone.head = (0.0, 0.0, 1.0)
            bone.tail = (0.0, 0.0, 2.0)
            bpy.ops.object.mode_set(mode="OBJECT")

            pivot = bpy.data.objects.new("SM_Mix_LOD1_Pivot", None)
            pivot.location = Vector((1.0, 0.0, 0.0))
            tgt_coll.objects.link(pivot)

            bone_sock = bpy.data.objects.new("SOCKET_BoneAttached", None)
            bone_sock.parent = arm_obj
            bone_sock.parent_type = "BONE"
            bone_sock.parent_bone = "HandBone"
            scene.collection.objects.link(bone_sock)

            piv_sock = bpy.data.objects.new("SOCKET_PivotAttached", None)
            piv_sock.parent = None
            piv_sock.parent_bone = "LeftoverBoneName"
            piv_sock.location = Vector((2.0, 3.0, 4.0))
            scene.collection.objects.link(piv_sock)
            bpy.context.view_layer.update()

            cloned = reparent_sockets_to_pivot([bone_sock, piv_sock], pivot, tgt_coll, context=bpy.context)
            self.assertEqual(len(cloned), 2)
            c_bone, c_piv = cloned
            self.assertEqual(c_bone.parent, arm_obj)
            self.assertEqual(c_bone.parent_type, "BONE")
            self.assertEqual(c_bone.parent_bone, "HandBone")

            self.assertEqual(c_piv.parent, pivot)
            self.assertEqual(c_piv.parent_type, "OBJECT")
            self.assertEqual(c_piv.parent_bone, "")
