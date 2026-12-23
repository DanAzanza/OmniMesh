"""In-Blender Integration Tests for MeshDecimator & Cascading LOD Generator Contracts.

Exercises real Blender meshes, BMesh layers, UV seams, shape-key CoW isolation,
vertex groups, modifiers, non-meter scenes, and stale LOD collection cleanup.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, cast
import unittest

if TYPE_CHECKING:
    import bmesh
    import bpy
    import mathutils
    from tests.in_blender.fixtures import in_blender_sandbox
else:
    try:
        import bmesh
        import bpy
        import mathutils
        from tests.in_blender.fixtures import in_blender_sandbox
    except ImportError:
        bmesh = None
        bpy = None
        mathutils = None
        in_blender_sandbox = None  # type: ignore[assignment]

try:
    from core.decimator import (
        temporary_vertex_group,
        apply_planar_limited_dissolve,
        execute_decimate_qem,
        inject_curvature_weights,
        lock_chunk_boundaries,
        purge_all_shape_keys,
        tag_boundaries_and_uv_seams,
    )
    from core.lod_generator import _count_triangles, generate_all_lods
    from core.lod_setup import cleanup_stale_lod_collections
    from ui.properties import callbacks as cb_mod
except (ImportError, ValueError):
    from ...core.decimator import (
        temporary_vertex_group,
        apply_planar_limited_dissolve,
        execute_decimate_qem,
        inject_curvature_weights,
        lock_chunk_boundaries,
        purge_all_shape_keys,
        tag_boundaries_and_uv_seams,
    )
    from ...core.lod_generator import _count_triangles, generate_all_lods
    from ...core.lod_setup import cleanup_stale_lod_collections
    from ...ui.properties import callbacks as cb_mod


def _ensure_coll(
    scene: bpy.types.Scene, name: str, *, parent: bpy.types.Collection | None = None
) -> bpy.types.Collection:
    assert bpy is not None
    coll = cast("bpy.types.Collection | None", bpy.data.collections.get(name))
    if coll is None:
        coll = bpy.data.collections.new(name)
    target = parent if parent is not None else scene.collection
    if coll.name not in {c.name for c in target.children}:
        target.children.link(coll)
    return coll


def _create_grid_obj(
    name: str,
    coll: bpy.types.Collection,
    *,
    size: float = 2.0,
    x_segments: int = 8,
    y_segments: int = 8,
    bump_z: float = 0.0,
) -> bpy.types.Object:
    assert bpy is not None and bmesh is not None
    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    bm = bmesh.new()
    try:
        bmesh.ops.create_grid(bm, x_segments=x_segments, y_segments=y_segments, size=size * 0.5)
        if bump_z != 0.0:
            for v in bm.verts:
                v.co.z = math.sin(v.co.x * 1.7) * math.cos(v.co.y * 1.7) * bump_z
        bm.to_mesh(mesh)
    finally:
        bm.free()
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    coll.objects.link(obj)
    return obj


def _create_cube_obj(
    name: str,
    coll: bpy.types.Collection,
    *,
    size: float = 2.0,
    cuts: int = 2,
) -> bpy.types.Object:
    assert bpy is not None and bmesh is not None
    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    bm = bmesh.new()
    try:
        bmesh.ops.create_cube(bm, size=size)
        if cuts > 0:
            bmesh.ops.subdivide_edges(bm, edges=list(bm.edges), cuts=cuts, use_grid_fill=True)
        bm.to_mesh(mesh)
    finally:
        bm.free()
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    coll.objects.link(obj)
    return obj


class TestDecimatorAndLODContractsPipeline(unittest.TestCase):
    """Real Blender integration tests for MeshDecimator and cascading LOD generation."""

    def setUp(self) -> None:
        if not bpy:
            self.skipTest("Blender bpy runtime not available.")

    def test_decimator_boundary_uv_material_nonmanifold_and_nan_tagging(self) -> None:
        """Tagging marks boundary, material seam, UV discontinuity, non-manifold edges, and survives NaN UVs."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None or bmesh is None:
                return
            bm = bmesh.new()
            try:
                # Two adjacent quads sharing an edge + a 3rd fin face making that edge non-manifold
                v0 = bm.verts.new((0.0, 0.0, 0.0))
                v1 = bm.verts.new((1.0, 0.0, 0.0))
                v2 = bm.verts.new((1.0, 1.0, 0.0))
                v3 = bm.verts.new((0.0, 1.0, 0.0))
                v4 = bm.verts.new((2.0, 0.0, 0.0))
                v5 = bm.verts.new((2.0, 1.0, 0.0))
                v6 = bm.verts.new((1.0, 0.5, 1.0))

                f_left = bm.faces.new((v0, v1, v2, v3))
                f_right = bm.faces.new((v1, v4, v5, v2))
                f_fin = bm.faces.new((v1, v2, v6))
                f_left.material_index = 0
                f_right.material_index = 1
                f_fin.material_index = 0

                uv_layer = bm.loops.layers.uv.new("UVMap")
                for lp in f_left.loops:
                    lp[uv_layer].uv = (lp.vert.co.x * 0.25, lp.vert.co.y * 0.25)
                for lp in f_right.loops:
                    lp[uv_layer].uv = (lp.vert.co.x * 0.25 + 0.5, lp.vert.co.y * 0.25)
                for lp in f_fin.loops:
                    lp[uv_layer].uv = (float("nan"), 0.0)

                bm.edges.ensure_lookup_table()
                bm.faces.ensure_lookup_table()
                pinned = tag_boundaries_and_uv_seams(
                    bm,
                    pin_uv_seams=True,
                    pin_material_borders=True,
                    pin_sharp_edges=True,
                )
                self.assertGreater(len(pinned), 0)
                self.assertIn(v1.index, pinned)
                self.assertIn(v2.index, pinned)
                outer = next(e for e in bm.edges if {v0, v3}.issubset(set(e.verts)))
                self.assertTrue(outer.is_boundary)
            finally:
                bm.free()

    def test_decimator_planar_dissolve_custom_delimit_and_curvature_weights(self) -> None:
        """Planar dissolve respects zero-angle no-op and custom delimit; curvature weights handle flat and wavy grids."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None or bmesh is None:
                return
            # 1. Zero-angle dissolve is a no-op; positive angle dissolves flat grid; custom delimit works
            bm_flat = bmesh.new()
            try:
                bmesh.ops.create_grid(bm_flat, x_segments=4, y_segments=4, size=1.0)
                uv_lay = bm_flat.loops.layers.uv.new("UVMap")
                for f in bm_flat.faces:
                    for lp in f.loops:
                        lp[uv_lay].uv = (lp.vert.co.x, lp.vert.co.y)
                initial_faces = len(bm_flat.faces)
                apply_planar_limited_dissolve(bm_flat, 0.0)
                self.assertEqual(len(bm_flat.faces), initial_faces)
                apply_planar_limited_dissolve(
                    bm_flat,
                    math.radians(15.0),
                    delimit={"MATERIAL"},
                )
                self.assertLess(len(bm_flat.faces), initial_faces)
            finally:
                bm_flat.free()

            # 2. Curvature weights on flat plane (zero variance guard) and wavy surface (creates weights)
            flat_obj = _create_grid_obj("FlatGrid", scene.collection, x_segments=6, y_segments=6, bump_z=0.0)
            wavy_obj = _create_grid_obj("WavyGrid", scene.collection, x_segments=8, y_segments=8, bump_z=0.6)
            bm_f = bmesh.new()
            bm_w = bmesh.new()
            try:
                assert isinstance(flat_obj.data, bpy.types.Mesh) and isinstance(wavy_obj.data, bpy.types.Mesh)
                bm_f.from_mesh(flat_obj.data)
                bm_w.from_mesh(wavy_obj.data)
                inject_curvature_weights(flat_obj, bm_f, set(), group_name="OM_CURV_FLAT")
                inject_curvature_weights(wavy_obj, bm_w, set(), group_name="OM_CURV_WAVY")
                bm_f.to_mesh(flat_obj.data)
                bm_w.to_mesh(wavy_obj.data)
                self.assertIn("OM_CURV_WAVY", wavy_obj.vertex_groups)
                vg = wavy_obj.vertex_groups["OM_CURV_WAVY"]
                weights = []
                for v in wavy_obj.data.vertices:
                    try:
                        weights.append(vg.weight(v.index))
                    except RuntimeError:
                        continue
                self.assertTrue(len(weights) > 0)
                self.assertTrue(all(0.0 <= w <= 1.0 and math.isfinite(w) for w in weights))
            finally:
                bm_f.free()
                bm_w.free()

    def test_decimator_shape_keys_cow_temp_vgroup_and_chunk_boundary_lock(self) -> None:
        """Shape-key purge preserves shared datablock CoW isolation, temp vgroup cleans up, chunk boundary locks."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None:
                return
            orig_obj = _create_cube_obj("SharedOrig", scene.collection, cuts=1)
            orig_obj.shape_key_add(name="Basis")
            orig_obj.shape_key_add(name="Smile")
            # Create a second object sharing the exact same mesh datablock
            clone_obj = bpy.data.objects.new("SharedClone", orig_obj.data)
            scene.collection.objects.link(clone_obj)
            assert isinstance(orig_obj.data, bpy.types.Mesh) and isinstance(clone_obj.data, bpy.types.Mesh)
            self.assertIs(orig_obj.data, clone_obj.data)

            purge_all_shape_keys(clone_obj, bpy.context)
            self.assertIsNot(orig_obj.data, clone_obj.data)
            self.assertIsNotNone(orig_obj.data.shape_keys)
            self.assertIsNone(clone_obj.data.shape_keys)

            # temporary_vertex_group guarantees cleanup on normal exit and on exception
            with temporary_vertex_group(clone_obj, "OM_TEMP_OK"):
                clone_obj.vertex_groups.new(name="OM_TEMP_OK")
                self.assertIn("OM_TEMP_OK", clone_obj.vertex_groups)
            self.assertNotIn("OM_TEMP_OK", clone_obj.vertex_groups)

            with self.assertRaisesRegex(RuntimeError, "boom"):
                with temporary_vertex_group(clone_obj, "OM_TEMP_ERR"):
                    clone_obj.vertex_groups.new(name="OM_TEMP_ERR")
                    self.assertIn("OM_TEMP_ERR", clone_obj.vertex_groups)
                    raise RuntimeError("boom")
            self.assertNotIn("OM_TEMP_ERR", clone_obj.vertex_groups)

            # lock_chunk_boundaries extracts boundary vertices and clears stale group
            sheet = _create_grid_obj("ChunkSheet", scene.collection, x_segments=4, y_segments=4)
            stale_vg = sheet.vertex_groups.new(name="OMNI_CHUNK_LOCK")
            stale_vg.add([0], 1.0, "REPLACE")
            locked_verts = lock_chunk_boundaries(sheet, group_name="OMNI_CHUNK_LOCK")
            self.assertGreater(len(locked_verts), 0)
            self.assertIn("OMNI_CHUNK_LOCK", sheet.vertex_groups)
            # Closed cube clears stale lock group
            closed_cube = _create_cube_obj("ClosedCube", scene.collection, cuts=0)
            closed_cube.vertex_groups.new(name="OMNI_CHUNK_LOCK").add([0], 1.0, "REPLACE")
            self.assertEqual(lock_chunk_boundaries(closed_cube, group_name="OMNI_CHUNK_LOCK"), set())

    def test_decimator_qem_guards_and_stacked_armature(self) -> None:
        """QEM skips ratio=1.0/NaN safely and decimates skinned mesh while preserving ARMATURE modifier."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None:
                return
            mesh_obj = _create_cube_obj("SkinnedCube", scene.collection, cuts=3)
            assert isinstance(mesh_obj.data, bpy.types.Mesh)
            arm_obj = bpy.data.objects.new("SkinnedArm", bpy.data.armatures.new("SkinnedArmData"))
            scene.collection.objects.link(arm_obj)
            arm_mod = cast("bpy.types.ArmatureModifier", mesh_obj.modifiers.new(name="Arm", type="ARMATURE"))
            arm_mod.object = arm_obj
            start_tris = _count_triangles(mesh_obj.data)

            from core.exceptions import DecimationError

            # Guards: no-op for ratio=1.0; fail fast for non-finite NaN
            execute_decimate_qem(mesh_obj, 1.0, context=bpy.context)
            self.assertEqual(_count_triangles(mesh_obj.data), start_tris)
            with self.assertRaises(DecimationError):
                execute_decimate_qem(mesh_obj, float("nan"), context=bpy.context)

            # Real QEM reduction keeps ARMATURE modifier intact
            execute_decimate_qem(mesh_obj, 0.4, context=bpy.context)
            self.assertLess(_count_triangles(mesh_obj.data), start_tris)
            self.assertTrue(any(m.type == "ARMATURE" for m in mesh_obj.modifiers))

    def test_lod_generator_cascading_conditional_qem_unit_scale_and_cleanup(self) -> None:
        """Verify cm-scene cascading LOD generation, preset auto-tier count, and stale collection cleanup."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None:
                return
            props = getattr(scene, "lod_tool", None)
            self.assertIsNotNone(props)
            assert props is not None
            scene.unit_settings.system = "METRIC"
            scene.unit_settings.scale_length = 0.01

            asset = "CascadeUnit"
            lod0_coll = _ensure_coll(scene, f"{asset}_LOD0")
            body = _create_cube_obj(f"{asset}_Body", lod0_coll, size=200.0, cuts=3)
            assert isinstance(body.data, bpy.types.Mesh)
            lod0_tris_before = _count_triangles(body.data)

            # Preset tier count adapts generic preset on small props but keeps 5 tiers on msfs_2024
            props.auto_lod_tier_count = True
            props.cull_screen_size_pct = 0.5
            props.lod_preset = "standard_4tier"
            cb_mod.project_preset_tiers(props, bpy.context, asset_name=asset, ignore_cache=True)
            adapted_count = len(props.lods)
            self.assertLessEqual(adapted_count, 4)

            props.lod_preset = "msfs_2024"
            cb_mod.project_preset_tiers(props, bpy.context, asset_name=asset, ignore_cache=True)
            self.assertEqual(len(props.lods), 5)

            # Generate 3 cascading tiers in cm scene
            props.lods.clear()
            for idx, (tris_pct, scr_pct) in enumerate(((100.0, 100.0), (50.0, 50.0), (25.0, 25.0))):
                tier = props.lods.add()
                tier.name = f"LOD{idx}"
                tier.target_tris_pct = tris_pct
                tier.screen_size_pct = scr_pct
            props.export_base_name = asset
            ok, msg = generate_all_lods(bpy.context, props, [body], base_name=asset)
            self.assertTrue(ok, msg)
            self.assertEqual(_count_triangles(body.data), lod0_tris_before)
            self.assertGreater(props.lods[0].actual_triangles, props.lods[1].actual_triangles)
            self.assertGreater(props.lods[1].actual_triangles, props.lods[2].actual_triangles)

            # Stale collection cleanup removes excess LOD3 while preserving impostor and skip_tier_idx=4
            _ensure_coll(scene, f"{asset}_LOD3")
            imp_coll = _ensure_coll(scene, f"{asset}_LOD_Impostor")
            flagged_imp = _ensure_coll(scene, f"{asset}_LOD4")
            removed_cols = cleanup_stale_lod_collections(asset, keep_tier_count=3, skip_tier_idx=4)
            self.assertEqual(removed_cols, 1)
            self.assertIsNone(bpy.data.collections.get(f"{asset}_LOD3"))
            self.assertIsNotNone(bpy.data.collections.get(imp_coll.name))
            self.assertIsNotNone(bpy.data.collections.get(flagged_imp.name))
