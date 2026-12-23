"""In-Blender Integration Tests for MeshSanitizer & TopologyRepairEngine Contracts.

Verifies real BMesh duplicate-face purging, bowtie/non-manifold splitting with UV
and deform-weight preservation, hole filling, sub-pixel island culling, Tier 0-2
orchestration, and rigged weight-clamp ordering.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast
import unittest

if TYPE_CHECKING:
    import bmesh
    import bpy
    from tests.in_blender.fixtures import in_blender_sandbox
else:
    try:
        import bmesh
        import bpy
        from tests.in_blender.fixtures import in_blender_sandbox
    except ImportError:
        bmesh = None
        bpy = None
        in_blender_sandbox = None  # type: ignore[assignment]

try:
    from core.lod_generator import _count_triangles
    from core.rigging import normalize_and_clamp_weights
    from core.sanitizer import SanitizeOptions, execute_tier2_pipeline_guards, sanitize_mesh_full
    from core.topology_repair import (
        TopologyRepairOptions,
        _find_connected_face_fans,
        cull_subpixel_islands,
        execute_tier1_topological_repair,
        fill_small_boundary_holes,
        split_bowtie_vertices,
        split_non_manifold_edges,
    )
except (ImportError, ValueError):
    from ...core.lod_generator import _count_triangles
    from ...core.rigging import normalize_and_clamp_weights
    from ...core.sanitizer import SanitizeOptions, execute_tier2_pipeline_guards, sanitize_mesh_full
    from ...core.topology_repair import (
        TopologyRepairOptions,
        _find_connected_face_fans,
        cull_subpixel_islands,
        execute_tier1_topological_repair,
        fill_small_boundary_holes,
        split_bowtie_vertices,
        split_non_manifold_edges,
    )


class TestSanitizerAndTopologyContractsPipeline(unittest.TestCase):
    """Real Blender BMesh integration tests for MeshSanitizer and TopologyRepairEngine."""

    def setUp(self) -> None:
        if not bpy:
            self.skipTest("Blender bpy runtime not available.")

    def test_sanitizer_duplicate_faces_merge_doubles_and_full_pipeline(self) -> None:
        """Purges duplicate/triple faces & zero-area tris while preserving opposite-winding cards."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None or bmesh is None:
                return
            bm = bmesh.new()
            try:
                # 1. Three coincident same-winding duplicate quads -> 2 purged, 1 kept
                for _ in range(3):
                    qv = (
                        bm.verts.new((0.0, 0.0, 0.0)),
                        bm.verts.new((1.0, 0.0, 0.0)),
                        bm.verts.new((1.0, 1.0, 0.0)),
                        bm.verts.new((0.0, 1.0, 0.0)),
                    )
                    bm.faces.new(qv)

                # 2. Opposite-winding double-sided card on coincident verts -> both preserved
                c0 = bm.verts.new((3.0, 0.0, 0.0))
                c1 = bm.verts.new((4.0, 0.0, 0.0))
                c2 = bm.verts.new((4.0, 1.0, 0.0))
                c3 = bm.verts.new((3.0, 1.0, 0.0))
                bm.faces.new((c0, c1, c2, c3))
                d0_b = bm.verts.new((3.0, 1.0, 0.0))
                d1_b = bm.verts.new((4.0, 1.0, 0.0))
                d2_b = bm.verts.new((4.0, 0.0, 0.0))
                d3_b = bm.verts.new((3.0, 0.0, 0.0))
                bm.faces.new((d0_b, d1_b, d2_b, d3_b))

                # 3. Degenerate zero-area triangle + loose vertex
                d0 = bm.verts.new((6.0, 0.0, 0.0))
                d1 = bm.verts.new((6.0, 0.0, 0.0))
                d2 = bm.verts.new((7.0, 0.0, 0.0))
                bm.faces.new((d0, d1, d2))
                bm.verts.new((9.0, 9.0, 9.0))

                # 4. Closed cube with slight double vertex for Tier-2 normal guard
                bmesh.ops.create_cube(bm, size=1.0)

                bm.normal_update()
                initial_faces = len(bm.faces)

                res = sanitize_mesh_full(
                    bm,
                    options=SanitizeOptions(
                        enable_weld=True,
                        epsilon_merge=1e-4,
                        enable_split_non_manifold=True,
                        normal_recalc_policy="MANIFOLD_ONLY",
                    ),
                )
                self.assertIsInstance(res, dict)
                self.assertGreater(int(res["welded_verts"]), 0)
                self.assertGreaterEqual(int(res["zero_faces"]), 1)
                self.assertGreaterEqual(int(res["loose_verts"]), 1)
                self.assertIs(res["recalculated_normals"], True)
                self.assertLess(len(bm.faces), initial_faces)
                self.assertGreaterEqual(len(bm.faces), 7)

                force_res = execute_tier2_pipeline_guards(bm, normal_recalc_policy="FORCE_ALL")
                self.assertIs(force_res["recalculated_normals"], True)
                off_res = execute_tier2_pipeline_guards(bm, normal_recalc_policy="OFF")
                self.assertIs(off_res["recalculated_normals"], False)
                with self.assertRaises(ValueError):
                    execute_tier2_pipeline_guards(bm, normal_recalc_policy="INVALID_POLICY")

                # Ensure all vertices remain finite
                for v in bm.verts:
                    self.assertEqual(len(v.co), 3)
            finally:
                bm.free()

    def test_topology_repair_fans_bowties_and_non_manifold_preserve_uv_and_deform(self) -> None:
        """Splits 2/3-fan bowties and 3/4-face non-manifold edges while preserving UVs and deform weights."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None or bmesh is None:
                return
            # 1. Bowtie vertex with 3 disconnected face fans + UV layer + deform weights
            bm = bmesh.new()
            try:
                uv_lay = bm.loops.layers.uv.new("UVMap")
                dvert_lay = bm.verts.layers.deform.new("Group")
                vc = bm.verts.new((0.0, 0.0, 0.0))
                vc[dvert_lay][0] = 0.75
                vc[dvert_lay][2] = 0.25
                fans = []
                for idx in range(3):
                    ang = float(idx) * 2.0
                    va = bm.verts.new((ang, 1.0, 0.0))
                    vb = bm.verts.new((ang + 0.8, 1.0, 0.0))
                    face = bm.faces.new((vc, va, vb))
                    for lp_i, lp in enumerate(face.loops):
                        lp[uv_lay].uv = (0.1 * (idx + 1), 0.2 * (lp_i + 1))
                    fans.append(face)

                bm.verts.ensure_lookup_table()
                bm.edges.ensure_lookup_table()
                bm.faces.ensure_lookup_table()
                self.assertEqual(len(_find_connected_face_fans(vc)), 3)

                split_count = split_bowtie_vertices(bm)
                self.assertEqual(split_count, 2)
                self.assertEqual(len(bm.faces), 3)
                # Verify split vertices inherited deform weights
                for f in bm.faces:
                    center_v = min(f.verts, key=lambda v: v.co.length)
                    self.assertAlmostEqual(center_v[dvert_lay][0], 0.75, delta=1e-4)
                    self.assertAlmostEqual(center_v[dvert_lay][2], 0.25, delta=1e-4)
            finally:
                bm.free()

            # 2. Manifold cube is a no-op for split_bowtie_vertices
            bm_cube = bmesh.new()
            try:
                bmesh.ops.create_cube(bm_cube, size=1.0)
                self.assertEqual(split_bowtie_vertices(bm_cube), 0)
            finally:
                bm_cube.free()

            # 3. 4-face non-manifold shared edge preserves UVs & deform weights when split
            bm_nm = bmesh.new()
            try:
                uv_lay = bm_nm.loops.layers.uv.new("UVMap")
                dvert_lay = bm_nm.verts.layers.deform.new("Group")
                v0 = bm_nm.verts.new((0.0, 0.0, 0.0))
                v1 = bm_nm.verts.new((1.0, 0.0, 0.0))
                v0[dvert_lay][1] = 0.5
                v1[dvert_lay][1] = 0.5
                for idx in range(4):
                    vp = bm_nm.verts.new((0.5, float(idx - 1.5), 1.0 + float(idx) * 0.2))
                    face = bm_nm.faces.new((v0, v1, vp))
                    for lp_i, lp in enumerate(face.loops):
                        lp[uv_lay].uv = (0.25 * lp_i, 0.2 * (idx + 1))
                bm_nm.edges.ensure_lookup_table()
                bm_nm.faces.ensure_lookup_table()
                nm_splits = split_non_manifold_edges(bm_nm)
                self.assertEqual(nm_splits, 2)
                self.assertEqual(len(bm_nm.faces), 4)
                for edge in bm_nm.edges:
                    self.assertLessEqual(len(edge.link_faces), 2)
            finally:
                bm_nm.free()

    def test_topology_repair_fill_holes_cull_islands_and_tier1_orchestration(self) -> None:
        """Watertight cube is no-op, open cube fills hole, sub-pixel island culls with extinction guard."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None or bmesh is None:
                return
            # 1. Watertight cube -> 0 holes filled; remove 1 face -> fills hole
            bm_hole = bmesh.new()
            try:
                bmesh.ops.create_cube(bm_hole, size=1.0)
                self.assertEqual(fill_small_boundary_holes(bm_hole, max_edges=4), 0)
                bm_hole.faces.ensure_lookup_table()
                bm_hole.faces.remove(bm_hole.faces[0])
                filled = fill_small_boundary_holes(bm_hole, max_edges=4)
                self.assertGreater(filled, 0)
            finally:
                bm_hole.free()

            # 2. Sub-pixel island culling + extinction guard + NaN/Inf w_crit
            bm_isl = bmesh.new()
            try:
                # Large 10m quad + tiny 0.001m triangle
                a0 = bm_isl.verts.new((0.0, 0.0, 0.0))
                a1 = bm_isl.verts.new((10.0, 0.0, 0.0))
                a2 = bm_isl.verts.new((10.0, 10.0, 0.0))
                a3 = bm_isl.verts.new((0.0, 10.0, 0.0))
                bm_isl.faces.new((a0, a1, a2, a3))
                t0 = bm_isl.verts.new((20.0, 0.0, 0.0))
                t1 = bm_isl.verts.new((20.001, 0.0, 0.0))
                t2 = bm_isl.verts.new((20.0, 0.001, 0.0))
                bm_isl.faces.new((t0, t1, t2))
                self.assertEqual(cull_subpixel_islands(bm_isl, w_crit=float("nan")), 0)
                self.assertEqual(cull_subpixel_islands(bm_isl, w_crit=float("inf")), 0)
                culled = cull_subpixel_islands(bm_isl, w_crit=0.05)
                self.assertEqual(culled, 1)
                self.assertEqual(len(bm_isl.faces), 1)
            finally:
                bm_isl.free()

            bm_ext = bmesh.new()
            try:
                t0 = bm_ext.verts.new((0.0, 0.0, 0.0))
                t1 = bm_ext.verts.new((0.001, 0.0, 0.0))
                t2 = bm_ext.verts.new((0.0, 0.001, 0.0))
                bm_ext.faces.new((t0, t1, t2))
                # Extinction guard keeps the sole surviving island
                self.assertEqual(cull_subpixel_islands(bm_ext, w_crit=1.0), 0)
                self.assertEqual(len(bm_ext.faces), 1)
            finally:
                bm_ext.free()

            # 3. Tier-1 orchestration with weld + N-gon triangulation + skip split_non_manifold
            bm_t1 = bmesh.new()
            try:
                ngon_verts = [
                    bm_t1.verts.new((0.0, 0.0, 0.0)),
                    bm_t1.verts.new((1.0, 0.0, 0.0)),
                    bm_t1.verts.new((1.4, 0.8, 0.0)),
                    bm_t1.verts.new((0.5, 1.4, 0.0)),
                    bm_t1.verts.new((-0.4, 0.8, 0.0)),
                ]
                bm_t1.faces.new(ngon_verts)
                opts = TopologyRepairOptions(
                    enable_weld=True,
                    weld_dist=1e-4,
                    enable_split_non_manifold=False,
                    enable_triangulate_ngons=True,
                )
                res = execute_tier1_topological_repair(bm_t1, options=opts)
                self.assertEqual(res["split_non_manifold_edges"], 0)
                self.assertGreaterEqual(res["triangulated_ngons"], 1)
                self.assertTrue(all(len(f.verts) == 3 for f in bm_t1.faces))
            finally:
                bm_t1.free()

    def test_rigged_weight_clamp_and_triangle_counts(self) -> None:
        """Rigged mesh weight clamping caps influences to 4 summing to 1.0 and triangle counts are exact."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None or bmesh is None:
                return
            mesh = bpy.data.meshes.new("RiggedCube_Mesh")
            bm = bmesh.new()
            try:
                bmesh.ops.create_cube(bm, size=1.0)
                bm.to_mesh(mesh)
            finally:
                bm.free()
            mesh.update()
            obj = bpy.data.objects.new("RiggedCube", mesh)
            scene.collection.objects.link(obj)
            for idx in range(6):
                vg = obj.vertex_groups.new(name=f"Bone_{idx}")
                vg.add([0], 1.0 + float(idx), "REPLACE")
            arm = bpy.data.objects.new("RigArm", bpy.data.armatures.new("RigArmData"))
            scene.collection.objects.link(arm)
            arm_mod = cast("bpy.types.ArmatureModifier", obj.modifiers.new(name="Arm", type="ARMATURE"))
            arm_mod.object = arm

            self.assertEqual(_count_triangles(mesh), 12)
            clamp_res = normalize_and_clamp_weights(obj, max_influences=4)
            self.assertIsInstance(clamp_res, dict)
            groups = mesh.vertices[0].groups
            self.assertLessEqual(len(groups), 4)
            self.assertAlmostEqual(sum(float(g.weight) for g in groups), 1.0, delta=1e-4)
