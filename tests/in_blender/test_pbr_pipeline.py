"""
In-Blender Integration Tests for PBR Importer & Shader Graph Construction.
Blender 4.2+ and 5.2 LTS Compatible.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import contextlib
import os
import tempfile
import unittest

import numpy as np

if TYPE_CHECKING:
    import bpy
    from core.pbr_importer import BatchMaterialSlotMatcher, ShaderGraphBuilder
    from core.pbr_presets import PBRImportPresetManager
    from tests.in_blender.fixtures import create_hierarchy_fixture, in_blender_sandbox
else:
    try:
        import bpy
        from core.pbr_importer import BatchMaterialSlotMatcher, ShaderGraphBuilder
        from core.pbr_presets import PBRImportPresetManager
        from tests.in_blender.fixtures import create_hierarchy_fixture, in_blender_sandbox
    except ImportError:
        bpy = None
        BatchMaterialSlotMatcher = None  # type: ignore
        ShaderGraphBuilder = None  # type: ignore
        PBRImportPresetManager = None  # type: ignore
        create_hierarchy_fixture = None  # type: ignore
        in_blender_sandbox = None  # type: ignore


class TestPBRPipeline(unittest.TestCase):
    """Verify live shader graph construction, socket routing, and material slot matching in Blender."""

    def setUp(self) -> None:
        if not bpy:
            self.skipTest("Blender bpy runtime not available.")
        self.temp_dir = tempfile.TemporaryDirectory()
        self.tmpdir = self.temp_dir.name
        self._generate_synthetic_pbr_textures()

    def tearDown(self) -> None:
        with contextlib.suppress(Exception):
            self.temp_dir.cleanup()

    def _generate_synthetic_pbr_textures(self) -> None:
        """Generate small 4x4 synthetic image files directly using Blender image datablocks."""
        textures = {
            "T_Asset_BaseColor.png": (0.8, 0.2, 0.2, 1.0),
            "T_Asset_Normal.png": (0.5, 0.5, 1.0, 1.0),
            "T_Asset_ORM.png": (1.0, 0.5, 0.0, 1.0),
        }
        for name, color in textures.items():
            path = os.path.join(self.tmpdir, name)
            img = bpy.data.images.new(name, width=4, height=4, alpha=True)
            try:
                # Fill pixel buffer (RGBA float)
                img_any: Any = img
                img_any.pixels = list(color) * (4 * 4)
                img.filepath_raw = path
                img.file_format = "PNG"
                img.save()
            finally:
                bpy.data.images.remove(img)

    def test_shader_graph_builder_real_nodes_ue5(self) -> None:
        """Verify ShaderGraphBuilder creates Principled BSDF, NormalMap, and SeparateColor nodes in Blender."""
        with in_blender_sandbox():
            mat = bpy.data.materials.new(name="M_LivePBR_UE5")
            texture_map = {
                "base_color": os.path.join(self.tmpdir, "T_Asset_BaseColor.png"),
                "normal": os.path.join(self.tmpdir, "T_Asset_Normal.png"),
                "orm": os.path.join(self.tmpdir, "T_Asset_ORM.png"),
            }

            preset = PBRImportPresetManager.get_preset("unreal_engine_5")
            self.assertIsNotNone(preset)

            success = ShaderGraphBuilder.build_pbr_graph(
                mat, texture_map, preset=preset, blend_data=bpy.context.blend_data
            )
            self.assertTrue(success, "ShaderGraphBuilder must report successful graph generation.")

            self.assertTrue(mat.use_nodes)
            if mat.node_tree is None:
                self.fail("Material node_tree must exist.")
            nodes = mat.node_tree.nodes

            # Output and Principled BSDF nodes
            output_node = next((n for n in nodes if n.type == "OUTPUT_MATERIAL"), None)
            bsdf_node = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
            self.assertIsNotNone(output_node)
            self.assertIsNotNone(bsdf_node)

            # Texture nodes
            tex_nodes = [n for n in nodes if n.type == "TEX_IMAGE"]
            self.assertGreaterEqual(len(tex_nodes), 3, "At least 3 texture nodes must be created (BC, Normal, ORM).")

            # Normal map node
            norm_node = next((n for n in nodes if n.type == "NORMAL_MAP"), None)
            self.assertIsNotNone(norm_node, "NormalMap node must be present in shader tree.")

            # Separate color node for ORM unpacking
            sep_node = next((n for n in nodes if n.type == "SEPARATE_COLOR"), None)
            self.assertIsNotNone(sep_node, "SeparateColor node must be present for ORM unpacking.")

    def test_shader_graph_builder_real_nodes_unity_maskmap(self) -> None:
        """Verify ShaderGraphBuilder creates Math SUBTRACT node for Unity MaskMap smoothness inversion."""
        with in_blender_sandbox():
            mat = bpy.data.materials.new(name="M_LivePBR_Unity")
            texture_map = {
                "base_map": os.path.join(self.tmpdir, "T_Asset_BaseColor.png"),
                "normal": os.path.join(self.tmpdir, "T_Asset_Normal.png"),
                "mask_map": os.path.join(self.tmpdir, "T_Asset_ORM.png"),
            }

            preset = PBRImportPresetManager.get_preset("unity_hdrp_maskmap")
            self.assertIsNotNone(preset)

            success = ShaderGraphBuilder.build_pbr_graph(
                mat, texture_map, preset=preset, blend_data=bpy.context.blend_data
            )
            self.assertTrue(success)

            if mat.node_tree is None:
                self.fail("Material node_tree must exist.")
            sub_math_nodes = [
                n for n in mat.node_tree.nodes if n.type == "MATH" and getattr(n, "operation", "") == "SUBTRACT"
            ]
            self.assertGreaterEqual(
                len(sub_math_nodes), 1, "Math SUBTRACT node must exist for Unity MaskMap smoothness inversion."
            )

    def test_batch_material_slot_matcher_live_mesh(self) -> None:
        """Verify BatchMaterialSlotMatcher pairs texture sets to live Blender mesh material slots."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None:
                return
            mesh_objs = create_hierarchy_fixture("SM_SlotTest")
            active_obj = mesh_objs[0]
            scene.view_layers[0].objects.active = active_obj

            # Create multiple material slots on object
            mat1 = bpy.data.materials.new(name="Asset_Body")
            mat2 = bpy.data.materials.new(name="Asset_Glass")
            mesh_data: Any = active_obj.data
            mesh_data.materials.append(mat1)
            mesh_data.materials.append(mat2)

            # Generate slot-specific textures in tempdir
            for prefix in ("Asset_Body", "Asset_Glass"):
                path = os.path.join(self.tmpdir, f"T_{prefix}_BaseColor.png")
                with open(path, "wb") as f:
                    f.write(b"\x89PNG\r\n\x1a\n")

            matches = BatchMaterialSlotMatcher.match_directory_to_slots(active_obj, self.tmpdir)
            self.assertIn("Asset_Body", matches)
            self.assertIn("Asset_Glass", matches)
            self.assertIn("base_color", matches["Asset_Body"])
            self.assertIn("base_color", matches["Asset_Glass"])

    def test_pbr_preset_operators_live_rna_properties(self) -> None:
        """Verify that PBR preset operators have valid registered RNA properties in Blender C-API."""
        with in_blender_sandbox() as scene:
            if bpy is None or scene is None:
                return

            lod_ops: Any = getattr(bpy.ops, "omnimesh", None)
            if lod_ops is None:
                self.fail("lod_tool operator category not registered in Blender bpy.ops")

            # Check move_preset_map has 'direction' RNA property
            rna_move = lod_ops.move_preset_map.get_rna_type()
            self.assertIn("direction", rna_move.properties.keys())

            # Check add_map_template has 'template_type' RNA property
            rna_tpl = lod_ops.add_map_template.get_rna_type()
            self.assertIn("template_type", rna_tpl.properties.keys())

            # Check create_import_preset has 'preset_name', 'template_type'
            rna_create = lod_ops.create_import_preset.get_rna_type()
            self.assertIn("preset_name", rna_create.properties.keys())
            self.assertIn("template_type", rna_create.properties.keys())

            # Check duplicate_preset has 'preset_type' and 'new_name'
            rna_dup = lod_ops.duplicate_preset.get_rna_type()
            self.assertIn("preset_type", rna_dup.properties.keys())
            self.assertIn("new_name", rna_dup.properties.keys())

            # Check rename_import_preset has 'new_name'
            rna_ren = lod_ops.rename_import_preset.get_rna_type()
            self.assertIn("new_name", rna_ren.properties.keys())

            # Check open_presets_directory has 'category'
            rna_open = lod_ops.open_presets_directory.get_rna_type()
            self.assertIn("category", rna_open.properties.keys())

    def test_import_pbr_set_populates_single_generic_material_slot(self) -> None:
        """Verify import_pbr_set populates an empty generic MatID_1 slot from a single PBR folder set."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None:
                return

            mesh_objs = create_hierarchy_fixture("SM_FabProp")
            obj = mesh_objs[0]
            scene.view_layers[0].objects.active = obj
            obj.select_set(True)

            mat = bpy.data.materials.new(name="MatID_1")
            mat.use_nodes = True
            if mat.node_tree is not None:
                for node in list(mat.node_tree.nodes):
                    if node.type == "TEX_IMAGE":
                        mat.node_tree.nodes.remove(node)
            obj_data: Any = obj.data
            obj_data.materials.clear()
            obj_data.materials.append(mat)

            for fname in (
                "prop_4K_Basecolor.jpg",
                "prop_4K_Normal.jpg",
                "prop_4K_Roughness.jpg",
                "prop_4K_AO.jpg",
            ):
                with open(os.path.join(self.tmpdir, fname), "wb") as f:
                    f.write(b"\xff\xd8\xff\xd9")

            props: Any = getattr(scene, "lod_tool", None)
            if props is None:
                return
            props.pbr_import_directory = self.tmpdir
            props.pbr_import_preset = "standard_pbr_split"

            lod_ops: Any = getattr(bpy.ops, "omnimesh", None)
            if lod_ops is None:
                self.fail("omnimesh operator category not registered")
            res = lod_ops.import_pbr_set("EXEC_DEFAULT")
            self.assertEqual(res, {"FINISHED"})

            tex_nodes = [n for n in mat.node_tree.nodes if n.type == "TEX_IMAGE"] if mat.node_tree else []
            self.assertGreaterEqual(len(tex_nodes), 3, "Expected Principled BSDF image nodes populated")

    def test_live_packer_orientation_resolver_and_relinker(self) -> None:
        """Verify packed PNG top-down orientation, live resolver colorspace, and relinker reload."""
        from core.png_writer import read_png_direct, write_png_direct
        from core.texture_pool import TexturePoolManager
        from core.texture_relinker import ProjectTextureRelinker
        from core.texture_resolver import PBRTextureResolver
        from core.textures import TextureChannelPacker

        with in_blender_sandbox():
            if bpy is None:
                return
            mat = bpy.data.materials.new(name="M_PackLiveOrient")
            mat.use_nodes = True
            assert mat.node_tree is not None
            bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
            tex_node: Any = mat.node_tree.nodes.new(type="ShaderNodeTexImage")

            # Create 2x2 image: bottom row (row 0) black, top row (row 1) white in Blender Image.pixels
            img = bpy.data.images.new("LiveGrad.png", width=2, height=2, alpha=True)
            px = [0.0, 0.0, 0.0, 1.0] * 2 + [1.0, 1.0, 1.0, 1.0] * 2
            img.pixels.foreach_set(px)  # type: ignore[arg-type]
            img.pack()
            tex_node.image = img
            mat.node_tree.links.new(tex_node.outputs["Color"], bsdf.inputs["Base Color"])

            preset = {"maps": [{"id": "albedo", "export_suffix": "_BC", "channels": {"rgb": {"target": "Base Color"}}}]}
            futs = TextureChannelPacker.pack_material_preset(
                mat, preset, self.tmpdir, asset_name="Live", target_size=(2, 2), blend_data=bpy.data
            )
            self.assertTrue(all(TexturePoolManager.wait_all(futs, timeout=10.0)))
            packed_arr = read_png_direct(os.path.join(self.tmpdir, "Live_M_PackLiveOrient_BC.png"))
            self.assertGreaterEqual(int(packed_arr[0, 0, 0]), 250)  # top PNG row must be white
            self.assertEqual(int(packed_arr[1, 0, 0]), 0)  # bottom PNG row must be black

            # Relinker + Resolver with broken filepath resolved from tmpdir
            broken_img = bpy.data.images.new("T_Asset_Normal.png", width=4, height=4)
            broken_img.source = "FILE"
            broken_img.filepath = "//missing/T_Asset_Normal.png"
            broken_img.buffers_free()
            rel_sum = ProjectTextureRelinker.relink_images(
                [broken_img],
                [self.tmpdir],
                blend_filepath=os.path.join(self.tmpdir, "scene.blend"),
                blend_data=bpy.data,
            )
            self.assertEqual(rel_sum.relinked, 1)

            norm_tex: Any = mat.node_tree.nodes.new(type="ShaderNodeTexImage")
            norm_tex.image = None
            norm_png = os.path.join(self.tmpdir, "Live_M_PackLiveOrient_Normal.png")
            write_png_direct(norm_png, np.full((2, 2, 3), (128, 128, 255), dtype=np.uint8), bit_depth=8)
            norm_node = mat.node_tree.nodes.new(type="ShaderNodeNormalMap")
            mat.node_tree.links.new(norm_tex.outputs["Color"], norm_node.inputs["Color"])
            mat.node_tree.links.new(norm_node.outputs["Normal"], bsdf.inputs["Normal"])

            res_sum = PBRTextureResolver.resolve_material_textures(
                [mat],
                [self.tmpdir],
                asset_name="Live",
                blend_filepath=os.path.join(self.tmpdir, "scene.blend"),
                blend_data=bpy.data,
            )
            self.assertEqual(res_sum.relinked, 1)
            norm_img = cast("bpy.types.Image | None", norm_tex.image)
            self.assertIsNotNone(norm_img)
            assert norm_img is not None
            norm_cs = norm_img.colorspace_settings
            assert norm_cs is not None
            self.assertEqual(norm_cs.name, "Non-Color")

    def test_live_pbr_graph_colorspace_normal_emission_alpha_and_scoped_purge(self) -> None:
        """Verify live ShaderGraphBuilder OCIO spaces, DirectX normal, Emission/Alpha, and scoped image purge."""
        from core.pbr_importer import ShaderGraphBuilder
        from core.png_writer import write_png_direct

        with in_blender_sandbox():
            if bpy is None:
                return

            rgb_png = os.path.join(self.tmpdir, "T_Live_BaseColor.png")
            norm_png = os.path.join(self.tmpdir, "T_Live_Normal_DX.png")
            emis_png = os.path.join(self.tmpdir, "T_Live_Emissive.png")
            write_png_direct(rgb_png, np.full((4, 4, 3), 200, dtype=np.uint8), bit_depth=8)
            write_png_direct(norm_png, np.full((4, 4, 3), (128, 128, 255), dtype=np.uint8), bit_depth=8)
            write_png_direct(emis_png, np.full((4, 4, 3), 255, dtype=np.uint8), bit_depth=8)

            unrelated_img = bpy.data.images.new("Unrelated_ZeroUser_KeepMe", width=2, height=2)
            self.assertEqual(unrelated_img.users, 0)

            mat = bpy.data.materials.new(name="M_LivePBRHardened")
            preset = {
                "name": "LiveTest",
                "maps": [
                    {
                        "id": "base_color",
                        "priority": 10,
                        "color_space": "sRGB",
                        "channels": {"rgb": {"target": "Base Color"}, "a": {"target": "Alpha"}},
                    },
                    {
                        "id": "normal",
                        "priority": 10,
                        "color_space": "Non-Color",
                        "normal_format": "DIRECTX",
                        "channels": {"rgb": {"target": "Normal"}},
                    },
                    {
                        "id": "emissive",
                        "priority": 10,
                        "color_space": "sRGB",
                        "channels": {"rgb": {"target": "Emission Color"}},
                    },
                ],
            }
            ok = ShaderGraphBuilder.build_pbr_graph(
                mat,
                {"base_color": rgb_png, "normal": norm_png, "emissive": emis_png},
                preset=preset,
                preserve_existing=False,
                blend_data=bpy.data,
            )
            self.assertTrue(ok)
            self.assertIn("Unrelated_ZeroUser_KeepMe", bpy.data.images)
            self.assertEqual(mat.surface_render_method, "DITHERED")
            nt = mat.node_tree
            assert nt is not None
            bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
            self.assertAlmostEqual(float(bsdf.inputs["Emission Strength"].default_value), 1.0, places=4)  # type: ignore[union-attr]
            # DirectX normal inserts SeparateColor -> SUBTRACT -> CombineColor -> NormalMap
            self.assertTrue(any(n.type == "COMBINE_COLOR" for n in nt.nodes))
            tex_spaces: dict[str, str] = {}
            for n in nt.nodes:
                if n.type == "TEX_IMAGE":
                    img_val = cast("bpy.types.ShaderNodeTexImage", n).image
                    if img_val is not None and img_val.colorspace_settings is not None:
                        tex_spaces[os.path.basename(img_val.filepath)] = img_val.colorspace_settings.name
            self.assertEqual(tex_spaces.get("T_Live_BaseColor.png"), "sRGB")
            self.assertEqual(tex_spaces.get("T_Live_Normal_DX.png"), "Non-Color")
