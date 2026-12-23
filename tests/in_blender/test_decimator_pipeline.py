"""
In-Blender Integration Tests for Decimation, Boundary Tagging & Planar Dissolve.
Blender 4.2+ and 5.2 LTS Compatible.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import math
import unittest

if TYPE_CHECKING:
    import bmesh
    import bpy
    from core.decimator import (
        apply_planar_limited_dissolve,
        execute_decimate_qem,
        inject_curvature_weights,
        lock_chunk_boundaries,
        purge_all_shape_keys,
        tag_boundaries_and_uv_seams,
    )
    from tests.in_blender.fixtures import in_blender_sandbox
else:
    try:
        import bmesh
        import bpy
        from core.decimator import (
            apply_planar_limited_dissolve,
            execute_decimate_qem,
            inject_curvature_weights,
            lock_chunk_boundaries,
            purge_all_shape_keys,
            tag_boundaries_and_uv_seams,
        )
        from tests.in_blender.fixtures import in_blender_sandbox
    except ImportError:
        bmesh = None  # type: ignore
        bpy = None
        MeshDecimator = None  # type: ignore
        in_blender_sandbox = None  # type: ignore


class TestDecimatorPipeline(unittest.TestCase):
    """Verify topological boundary preservation, curvature weighting, and QEM edge collapse."""

    def setUp(self) -> None:
        if not bpy or not bmesh:
            self.skipTest("Blender bpy/bmesh runtime not available.")

    def test_tag_boundaries_and_uv_seams(self) -> None:
        """Verify open boundaries and marked sharp edges are strictly pinned by MeshDecimator."""
        bm = bmesh.new()
        # Create 3x3 grid plane (9 faces, 16 verts, open boundary edges)
        bmesh.ops.create_grid(bm, x_segments=3, y_segments=3, size=1.0)
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()

        # Mark an interior edge as sharp
        interior_edges = [e for e in bm.edges if len(e.link_faces) == 2]
        self.assertGreater(len(interior_edges), 0)
        interior_edge = interior_edges[0]
        interior_edge.smooth = False

        pinned = tag_boundaries_and_uv_seams(bm, pin_uv_seams=True, pin_material_borders=True, pin_sharp_edges=True)

        # Boundary vertices must be in pinned set
        boundary_verts = {v.index for v in bm.verts if v.is_boundary}
        self.assertTrue(boundary_verts.issubset(pinned), "All boundary vertices must be pinned.")

        # Marked interior edge vertices must also be pinned
        for v in interior_edge.verts:
            self.assertIn(v.index, pinned, "Sharp interior edge vertex must be pinned.")

        bm.free()

    def test_inject_curvature_weights_and_qem_decimate(self) -> None:
        """Verify curvature weight injection populates vertex group and guides QEM decimation."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None:
                return
            bm = bmesh.new()
            # Dense UV sphere (32 segments, 16 rings)
            bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=1.0)
            bmesh.ops.triangulate(bm, faces=bm.faces[:])
            mesh_data = bpy.data.meshes.new("DenseSphere_Mesh")
            bm.to_mesh(mesh_data)

            obj = bpy.data.objects.new("SM_DenseSphere", mesh_data)
            scene.collection.objects.link(obj)
            scene.view_layers[0].objects.active = obj
            obj.select_set(True)

            initial_poly_count = len(mesh_data.polygons)
            self.assertGreater(initial_poly_count, 100)

            pinned = {0, 1, 2, 3}  # Pin pole vertices
            inject_curvature_weights(obj, bm, pinned, group_name="OmniMesh_Protection")
            bm.to_mesh(mesh_data)
            mesh_data.update()
            bm.free()

            # Vertex group and non-empty vertex weights must exist on live mesh
            self.assertIn("OmniMesh_Protection", obj.vertex_groups)
            vg_idx = obj.vertex_groups["OmniMesh_Protection"].index
            self.assertGreater(len(mesh_data.vertices[0].groups), 0)
            self.assertTrue(any(g.group == vg_idx and g.weight > 0.99 for g in mesh_data.vertices[0].groups))

            # Decimate by 50%
            execute_decimate_qem(
                obj,
                target_ratio=0.5,
                use_curvature_weight=True,
                group_name="OmniMesh_Protection",
                cleanup_group=False,
            )

            mesh_obj_data: Any = obj.data
            final_poly_count = len(mesh_obj_data.polygons)
            self.assertLess(final_poly_count, initial_poly_count, "Polygon count must be reduced after decimation.")
            # Should be roughly half
            self.assertLessEqual(final_poly_count, int(initial_poly_count * 0.7))

    def test_apply_planar_limited_dissolve(self) -> None:
        """Verify coplanar faces collapse without collapsing sharp angle borders."""
        bm = bmesh.new()
        # Create subdivided 4x4 grid plane (16 coplanar faces)
        bmesh.ops.create_grid(bm, x_segments=4, y_segments=4, size=2.0)
        self.assertEqual(len(bm.faces), 16)

        apply_planar_limited_dissolve(bm, angle_limit_rad=math.radians(5.0))
        # Dissolve should collapse coplanar faces into a single face
        self.assertEqual(len(bm.faces), 1, "Coplanar flat grid should dissolve down to 1 face.")
        bm.free()

    def test_inject_curvature_weights_vectorized_dense_grid(self) -> None:
        """Verify NumPy vectorized curvature weighting on >2000 verts populates deform layer in Blender."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None:
                return
            bm = bmesh.new()
            bmesh.ops.create_grid(bm, x_segments=45, y_segments=45, size=2.0)
            bm.verts.ensure_lookup_table()
            self.assertGreater(len(bm.verts), 2000)

            # Create a 90-degree crease along x > 0
            for v in bm.verts:
                if v.co.x > 0.0:
                    v.co.z = v.co.x

            mesh_data = bpy.data.meshes.new("DenseGrid_Mesh")
            bm.to_mesh(mesh_data)
            obj = bpy.data.objects.new("SM_DenseGrid", mesh_data)
            scene.collection.objects.link(obj)

            pinned = tag_boundaries_and_uv_seams(bm)
            inject_curvature_weights(obj, bm, pinned, group_name="OmniMesh_Protection")
            bm.to_mesh(mesh_data)
            bm.free()

            vg_idx = obj.vertex_groups["OmniMesh_Protection"].index
            weights = [g.weight for v in mesh_data.vertices for g in v.groups if g.group == vg_idx]
            self.assertGreater(len(weights), 2000)
            self.assertTrue(
                any(0.1 < w < 0.9 for w in weights), "Curved crease vertices should get fractional weights."
            )
            self.assertTrue(any(w > 0.99 for w in weights), "Pinned boundary vertices should receive weight 1.0.")

    def test_lock_chunk_boundaries_and_purge_shape_keys_cow(self) -> None:
        """Verify boundary locking/clearing and CoW-safe shape key purging on shared mesh users."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None:
                return
            # Open grid -> boundary verts pinned; closed cube -> stale group cleared
            bm = bmesh.new()
            bmesh.ops.create_grid(bm, x_segments=2, y_segments=2, size=1.0)
            grid_mesh = bpy.data.meshes.new("OpenGrid_Mesh")
            bm.to_mesh(grid_mesh)
            bm.free()

            grid_obj = bpy.data.objects.new("Chunk_Open", grid_mesh)
            scene.collection.objects.link(grid_obj)
            pinned = lock_chunk_boundaries(grid_obj)
            self.assertEqual(len(pinned), 8)
            self.assertIn("OMNIMESH_SEAM_LOCKED", grid_obj.vertex_groups)

            bm_cube = bmesh.new()
            bmesh.ops.create_cube(bm_cube, size=1.0)
            bm_cube.to_mesh(grid_mesh)
            bm_cube.free()
            self.assertEqual(lock_chunk_boundaries(grid_obj), set())
            self.assertNotIn("OMNIMESH_SEAM_LOCKED", grid_obj.vertex_groups)

            # Two objects share one mesh with shape keys; purging one preserves the sibling's shape keys
            shared_bm = bmesh.new()
            bmesh.ops.create_cube(shared_bm, size=1.0)
            shared_mesh = bpy.data.meshes.new("SharedSK_Mesh")
            shared_bm.to_mesh(shared_mesh)
            shared_bm.free()

            obj_a = bpy.data.objects.new("SK_A", shared_mesh)
            obj_b = bpy.data.objects.new("SK_B", shared_mesh)
            scene.collection.objects.link(obj_a)
            scene.collection.objects.link(obj_b)
            obj_a.shape_key_add(name="Basis")
            sk_smile = obj_a.shape_key_add(name="Smile")
            sk_smile.value = 0.8

            purge_all_shape_keys(obj_a)
            mesh_a_data: Any = obj_a.data
            mesh_b_data: Any = obj_b.data
            self.assertIsNot(mesh_a_data, mesh_b_data)
            self.assertIsNone(mesh_a_data.shape_keys)
            self.assertIsNotNone(mesh_b_data.shape_keys)
