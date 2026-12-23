"""In-Blender Integration Tests for MaterialOptimizer, material signatures & Shader Auditor.

Exercises real Blender materials, Principled BSDF shader node trees, polygon material
index compaction, shared Copy-on-Write mesh datablocks, micro-material consolidation,
semantic protection tags, and full cleanup orchestration.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast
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
    from core.material_hasher import _build_non_node_signature, build_material_signature
    from core.materials import (
        MaterialCleanOptions,
        compact_slots,
        calculate_material_areas,
        clean_materials_full,
        consolidate_micro_materials,
        get_dominant_material_index,
        is_material_protected,
        purge_orphan_materials,
        purge_unused_materials,
        is_image_valid,
        remove_orphan_texture_nodes,
        repair_missing_textures_in_material,
    )
except (ImportError, ValueError):
    from ...core.material_hasher import _build_non_node_signature, build_material_signature
    from ...core.materials import (
        MaterialCleanOptions,
        compact_slots,
        calculate_material_areas,
        clean_materials_full,
        consolidate_micro_materials,
        get_dominant_material_index,
        is_material_protected,
        purge_orphan_materials,
        purge_unused_materials,
        is_image_valid,
        remove_orphan_texture_nodes,
        repair_missing_textures_in_material,
    )


def _create_quad_mesh(
    name: str,
    scene: bpy.types.Scene,
    quads: list[tuple[tuple[float, float, float], tuple[float, float], int]],
    materials: list[bpy.types.Material | None],
) -> bpy.types.Object:
    """Builds a real Blender mesh from axis-aligned XY quads ``(origin_xy_z, size_xy, mat_idx)``."""
    assert bpy is not None and bmesh is not None
    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    bm = bmesh.new()
    try:
        for (x0, y0, z0), (sx, sy), mat_idx in quads:
            v0 = bm.verts.new((x0, y0, z0))
            v1 = bm.verts.new((x0 + sx, y0, z0))
            v2 = bm.verts.new((x0 + sx, y0 + sy, z0))
            v3 = bm.verts.new((x0, y0 + sy, z0))
            f = bm.faces.new((v0, v1, v2, v3))
            f.material_index = mat_idx
        bm.to_mesh(mesh)
    finally:
        bm.free()

    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    for mat in materials:
        mesh.materials.append(mat)
    mesh.update()
    return obj


class TestMaterialsContractsPipeline(unittest.TestCase):
    """Real Blender material, node-tree hashing, slot compaction, and auditor contracts."""

    def test_material_areas_dominant_and_deep_hasher_nodes(self) -> None:
        """Computes exact polygon material areas and hashes real non-node & Principled BSDF trees."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None:
                return

            mat_a = bpy.data.materials.new("QA_Wood")
            mat_a.use_nodes = False
            cast("Any", mat_a).diffuse_color = (0.8, 0.8, 0.8, 1.0)
            mat_a_dup = bpy.data.materials.new("QA_Wood.001")
            mat_a_dup.use_nodes = False
            cast("Any", mat_a_dup).diffuse_color = (0.8, 0.8, 0.8, 1.0)
            mat_b = bpy.data.materials.new("QA_Metal")
            mat_b.use_nodes = False
            cast("Any", mat_b).diffuse_color = (0.1, 0.2, 0.3, 1.0)

            obj = _create_quad_mesh(
                "QA_AreaObj",
                scene,
                quads=[
                    ((0.0, 0.0, 0.0), (5.0, 3.0), 0),  # 15 m^2
                    ((10.0, 0.0, 0.0), (2.0, 3.0), 1),  # 6 m^2
                ],
                materials=[mat_a, mat_b],
            )
            areas = calculate_material_areas(obj)
            self.assertAlmostEqual(areas[0], 15.0, places=4)
            self.assertAlmostEqual(areas[1], 6.0, places=4)
            self.assertEqual(get_dominant_material_index(areas), 0)
            self.assertEqual(get_dominant_material_index({}), 0)

            # Non-node / default Blender 5.x materials: identical graphs share signature; None returns stable tuple
            s_a = build_material_signature(mat_a)
            s_a_dup = build_material_signature(mat_a_dup)
            self.assertEqual(s_a, s_a_dup)
            self.assertIsNotNone(build_material_signature(None))
            self.assertNotEqual(
                _build_non_node_signature(mat_a),
                _build_non_node_signature(mat_b),
            )

            # Real Principled BSDF node-tree signature comparison
            mat_n1 = bpy.data.materials.new("QA_NodeA")
            mat_n1.use_nodes = True
            mat_n2 = bpy.data.materials.new("QA_NodeB")
            mat_n2.use_nodes = True
            assert mat_n1.node_tree is not None and mat_n2.node_tree is not None
            bsdf1 = next(n for n in mat_n1.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
            bsdf2 = next(n for n in mat_n2.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
            s_n1 = build_material_signature(mat_n1)
            s_n2 = build_material_signature(mat_n2)
            self.assertIsInstance(s_n1, tuple)
            self.assertEqual(hash(s_n1), hash(s_n2))
            self.assertEqual(s_n1, s_n2)

            cast("Any", bsdf2.inputs["Base Color"]).default_value = (0.1, 0.9, 0.2, 1.0)
            self.assertNotEqual(s_n1, build_material_signature(mat_n2))

            # Adding an upstream linked node also changes signature
            tex = mat_n1.node_tree.nodes.new("ShaderNodeTexNoise")
            mat_n1.node_tree.links.new(tex.outputs["Fac"], bsdf1.inputs["Roughness"])
            self.assertNotEqual(s_n1, build_material_signature(mat_n1))

    def test_slot_compaction_dedup_cow_and_orphans(self) -> None:
        """Compacts empty/duplicate slots, preserves shared CoW no-ops, and purges orphans."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None:
                return

            mat_gold = bpy.data.materials.new("QA_Gold")
            mat_chrome = bpy.data.materials.new("QA_Chrome")
            obj = _create_quad_mesh(
                "QA_CompactObj",
                scene,
                quads=[
                    ((0.0, 0.0, 0.0), (1.0, 1.0), 0),  # Gold
                    ((2.0, 0.0, 0.0), (1.0, 1.0), 2),  # Chrome
                    ((4.0, 0.0, 0.0), (1.0, 1.0), 3),  # Gold (dup slot)
                ],
                materials=[mat_gold, None, mat_chrome, mat_gold],
            )
            res = compact_slots(obj, purge_empty=True, deduplicate_identical=True)
            self.assertEqual(res["slots_removed"], 2)
            mesh = cast("bpy.types.Mesh", obj.data)
            self.assertEqual(len(mesh.materials), 2)
            self.assertEqual(mesh.materials[0], mat_gold)
            self.assertEqual(mesh.materials[1], mat_chrome)
            self.assertEqual([p.material_index for p in mesh.polygons], [0, 1, 0])

            # Shared CoW mesh with zero structural changes must NOT split/copy datablock
            obj_shared = bpy.data.objects.new("QA_CompactObj_Copy", mesh)
            scene.collection.objects.link(obj_shared)
            self.assertEqual(mesh.users, 2)
            noop_res = compact_slots(obj, purge_empty=True, deduplicate_identical=True)
            self.assertEqual(noop_res, {"slots_removed": 0, "faces_remapped": 0})
            self.assertIs(obj.data, obj_shared.data)

            # Purge unused empty slot
            obj_unused = _create_quad_mesh(
                "QA_UnusedSlot",
                scene,
                quads=[((0.0, 0.0, 0.0), (1.0, 1.0), 0)],
                materials=[mat_gold, None],
            )
            purge_res = purge_unused_materials(obj_unused)
            self.assertEqual(purge_res["slots_removed"], 1)
            self.assertEqual(len(cast("bpy.types.Mesh", obj_unused.data).materials), 1)

            # Purge orphan materials (0 users) while retaining active ones
            orphan = bpy.data.materials.new("QA_OrphanMat")
            orphan_name = orphan.name
            self.assertEqual(orphan.users, 0)
            purged = purge_orphan_materials()
            self.assertGreaterEqual(purged, 1)
            self.assertNotIn(orphan_name, bpy.data.materials)
            self.assertIn(mat_gold.name, bpy.data.materials)

    def test_semantic_texture_auditor_real_shader_nodes(self) -> None:
        """Repairs missing image nodes to safe defaults, deletes orphan TEX_IMAGE nodes, and checks image validity."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None:
                return

            mat = bpy.data.materials.new("QA_TexAudit")
            mat.use_nodes = True
            assert mat.node_tree is not None
            nodes = mat.node_tree.nodes
            links = mat.node_tree.links
            bsdf = next(n for n in nodes if n.type == "BSDF_PRINCIPLED")
            rough_sock = cast("bpy.types.NodeSocketFloat", bsdf.inputs["Roughness"])
            rough_sock.default_value = 0.9

            missing_tex = nodes.new("ShaderNodeTexImage")
            cast("bpy.types.ShaderNodeTexImage", missing_tex).image = None
            links.new(missing_tex.outputs["Color"], rough_sock)

            repaired = repair_missing_textures_in_material(mat)
            self.assertEqual(repaired, 1)
            self.assertAlmostEqual(rough_sock.default_value, 0.5, places=4)

            orphan_tex = nodes.new("ShaderNodeTexImage")
            orphan_name = orphan_tex.name
            self.assertIn(orphan_name, nodes)
            removed = remove_orphan_texture_nodes(mat)
            self.assertEqual(removed, 1)
            self.assertNotIn(orphan_name, nodes)

            self.assertFalse(is_image_valid(None))
            img = bpy.data.images.new("QA_GenImg", width=4, height=4)
            try:
                self.assertTrue(is_image_valid(img))
            finally:
                bpy.data.images.remove(img)

    def test_micro_material_consolidation_protection_and_clean_full(self) -> None:
        """Verifies protection rules, micro-material consolidation, 25% area cap, and clean_materials_full."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None:
                return

            mat_body = bpy.data.materials.new("Car_Body")
            mat_panel = bpy.data.materials.new("FlightDeck_Panel")
            mat_trim = bpy.data.materials.new("Trim_Highlight")
            mat_glass = bpy.data.materials.new("Windshield_Glass")
            mat_light = bpy.data.materials.new("Brake_Light_Emissive")
            mat_decal = bpy.data.materials.new("Logo_Decal")
            mat_tag = bpy.data.materials.new("PlainPanel")
            mat_tag["_omnimesh_decal"] = True
            mat_msfs = bpy.data.materials.new("CockpitMat")
            mat_msfs["msfs_material_type"] = 4

            for unprotected in (mat_body, mat_panel, mat_trim):
                self.assertFalse(is_material_protected(unprotected), unprotected.name)
            for protected in (mat_glass, mat_light, mat_decal, mat_tag, mat_msfs):
                self.assertTrue(is_material_protected(protected), protected.name)

            # Dominant + micro face with compaction enabled
            mat_bolt = bpy.data.materials.new("QA_Bolt")
            obj = _create_quad_mesh(
                "QA_MicroObj",
                scene,
                quads=[
                    ((0.0, 0.0, 0.0), (10.0, 10.0), 0),  # 100 m^2
                    ((20.0, 0.0, 0.0), (0.05, 0.02), 1),  # 0.001 m^2
                ],
                materials=[mat_body, mat_bolt],
            )
            cons_res = consolidate_micro_materials(
                obj,
                area_threshold_pct=1.0,
                area_crit=0.01,
                protect_semantic_materials=False,
                preserve_slot_indexing=False,
            )
            self.assertEqual(cons_res, {"consolidated_slots": 1, "faces_reassigned": 1})
            mesh = cast("bpy.types.Mesh", obj.data)
            self.assertEqual(len(mesh.materials), 1)
            self.assertEqual(mesh.polygons[1].material_index, 0)

            # 25% area cap protects secondary material covering 40% even with huge area_crit
            obj_cap = _create_quad_mesh(
                "QA_CapObj",
                scene,
                quads=[
                    ((0.0, 0.0, 0.0), (0.6, 1.0), 0),  # 0.6 m^2 (60%)
                    ((2.0, 0.0, 0.0), (0.4, 1.0), 1),  # 0.4 m^2 (40%)
                ],
                materials=[mat_body, mat_trim],
            )
            cap_res = consolidate_micro_materials(
                obj_cap, area_crit=2.0, protect_semantic_materials=False, preserve_slot_indexing=True
            )
            self.assertEqual(cap_res, {"consolidated_slots": 0, "faces_reassigned": 0})
            self.assertEqual(cast("bpy.types.Mesh", obj_cap.data).polygons[1].material_index, 1)

            # All-protected guard returns clean zero dict
            obj_prot = _create_quad_mesh(
                "QA_ProtObj",
                scene,
                quads=[
                    ((0.0, 0.0, 0.0), (5.0, 2.0), 0),
                    ((10.0, 0.0, 0.0), (0.1, 0.1), 1),
                ],
                materials=[mat_glass, mat_light],
            )
            prot_res = consolidate_micro_materials(obj_prot, area_threshold_pct=1.0, protect_semantic_materials=True)
            self.assertEqual(prot_res, {"consolidated_slots": 0, "faces_reassigned": 0})

            # Full pipeline orchestration
            opts = MaterialCleanOptions(
                purge_unused_slots=True,
                deduplicate_slots=True,
                merge_duplicate_datablocks=False,
                remove_orphan_nodes=True,
            )
            stats = clean_materials_full([obj, obj_cap, obj_prot], options=opts)
            for key in (
                "slots_removed",
                "faces_remapped",
                "consolidated_slots",
                "repaired_textures",
                "orphan_nodes_removed",
                "merged_datablocks",
                "purged_orphans",
            ):
                self.assertIn(key, stats)
