"""In-Blender Integration Tests for Deep Shader Node Graph Tracing, Baking, and Preset Maps."""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any, cast
import unittest

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import bpy
    from tests.in_blender.fixtures import in_blender_sandbox
else:
    try:
        import bpy
        from tests.in_blender.fixtures import in_blender_sandbox
    except ImportError:
        bpy = None
        in_blender_sandbox = None  # type: ignore

try:
    from core.pbr_presets import (
        PBRExportPresetManager,
        PBRImportPresetManager,
    )
    from core.shader_tracer import bake_material_socket, get_material_normal_image, trace_upstream_channel
except (ImportError, ValueError):
    from core.pbr_presets import (
        PBRExportPresetManager,
        PBRImportPresetManager,
    )
    from core.shader_tracer import bake_material_socket, get_material_normal_image, trace_upstream_channel


class TestShaderDeepBakingPipeline(unittest.TestCase):
    """Verify deep shader socket tracing, emission-based baking, and export preset CRUD."""

    def setUp(self) -> None:
        if not bpy:
            self.skipTest("Blender bpy runtime not available.")

    def test_shader_tracer_bake_socket_to_image_array(self) -> None:
        """Verify ShaderTracer.bake_socket_to_image_array processes linked node graph."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None:
                return

            # Create test mesh object with Principled BSDF material
            mesh = bpy.data.meshes.new("BakeTestMesh")
            obj = bpy.data.objects.new("BakeTestObj", mesh)
            scene.collection.objects.link(obj)

            import bmesh

            bm = bmesh.new()
            uv_layer = bm.loops.layers.uv.verify()
            bmesh.ops.create_cube(bm, size=1.0, calc_uvs=True)
            quad_uvs = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
            for face in bm.faces:
                for idx, loop in enumerate(face.loops):
                    loop[uv_layer].uv = quad_uvs[idx % 4]
            bm.to_mesh(mesh)
            bm.free()
            if mesh.uv_layers:
                mesh.uv_layers.active_index = 0

            mat = bpy.data.materials.new("M_BakeTarget")
            mat.use_nodes = True
            mesh.materials.append(mat)

            self.assertIsNotNone(mat.node_tree)
            if not mat.node_tree:
                return
            nodes: Any = mat.node_tree.nodes
            links: Any = mat.node_tree.links
            bsdf = next(n for n in nodes if n.type == "BSDF_PRINCIPLED")
            out_node = next(n for n in nodes if n.type == "OUTPUT_MATERIAL")
            orig_surf_from = out_node.inputs["Surface"].links[0].from_socket

            # Connect a constant RGB node to Roughness socket
            rgb_node: Any = nodes.new(type="ShaderNodeRGB")
            cast(Any, rgb_node.outputs["Color"]).default_value = (0.35, 0.35, 0.35, 1.0)
            rough_sock = bsdf.inputs.get("Roughness")
            self.assertIsNotNone(rough_sock)
            if rough_sock:
                links.new(rgb_node.outputs["Color"], rough_sock)

            old_engine = scene.render.engine
            images_before = {img.name for img in bpy.data.images}
            bpy.context.view_layer.objects.active = obj

            bake_arr = bake_material_socket(
                mat,
                socket_name="Roughness",
                target_size=(8, 8),
                context=bpy.context,
                active_obj=obj,
                scene=scene,
            )
            self.assertIsNotNone(bake_arr)
            assert bake_arr is not None
            self.assertEqual(bake_arr.shape, (8, 8, 3))
            mean_val = float(bake_arr.mean())
            self.assertTrue(80.0 <= mean_val <= 98.0, f"Expected baked 0.35*255~89, got {mean_val}")
            self.assertEqual(scene.render.engine, old_engine)
            self.assertEqual(out_node.inputs["Surface"].links[0].from_socket, orig_surf_from)
            self.assertNotIn("_OM_Bake_Temp", bpy.data.images)
            self.assertEqual({img.name for img in bpy.data.images}, images_before)

    def test_pbr_export_preset_crud_operators(self) -> None:
        """Verify creation, duplication, renaming, and map management for export presets."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None:
                return

            props = getattr(scene, "lod_tool", None)
            self.assertIsNotNone(props)
            if not props:
                return

            ts = int(time.time() * 1000)
            initial_name = f"ExportPre_{ts}"
            dup_name = f"ExportPreDup_{ts}"
            renamed_name = f"ExportPreRenamed_{ts}"

            ops_lod: Any = cast(Any, bpy.ops).omnimesh
            new_id = ""
            dup_id = ""
            renamed_id = ""
            try:
                # 1. Create Export Preset
                res = ops_lod.create_export_preset(
                    preset_name=initial_name,
                    template_type="standard_pbr_split",
                )
                self.assertEqual(res, {"FINISHED"})
                new_id = getattr(props, "pbr_export_preset", "")
                self.assertTrue(len(new_id) > 0)

                # 2. Add Export Map Template
                res_tmpl = ops_lod.add_export_map_template(
                    template_type="ORM",
                )
                self.assertIn(res_tmpl, ({"FINISHED"}, {"CANCELLED"}))

                # 3. Add Custom Export Preset Map
                res_add = ops_lod.add_export_preset_map()
                self.assertEqual(res_add, {"FINISHED"})

                # 4. Move Export Preset Map
                if len(props.pbr_export_active_maps) > 1:
                    props.pbr_export_active_map_index = 0
                    res_move = ops_lod.move_export_preset_map(direction="DOWN")
                    self.assertEqual(res_move, {"FINISHED"})

                # 5. Delete Export Preset Map
                if len(props.pbr_export_active_maps) > 0:
                    props.pbr_export_active_map_index = len(props.pbr_export_active_maps) - 1
                    res_del_map = ops_lod.delete_export_preset_map()
                    self.assertEqual(res_del_map, {"FINISHED"})

                # 6. Duplicate Export Preset
                res_dup = ops_lod.duplicate_preset(preset_type="EXPORT", new_name=dup_name)
                self.assertEqual(res_dup, {"FINISHED"})
                dup_id = getattr(props, "pbr_export_preset", "")
                self.assertNotEqual(new_id, dup_id)

                # 7. Rename Export Preset
                res_ren = ops_lod.rename_export_preset(new_name=renamed_name)
                self.assertEqual(res_ren, {"FINISHED"})
                renamed_id = getattr(props, "pbr_export_preset", "")

                # 8. Delete Export Preset
                res_del_pre = ops_lod.delete_export_preset()
                self.assertEqual(res_del_pre, {"FINISHED"})
            finally:
                # Cleanup all custom preset files created during test
                if renamed_id:
                    PBRExportPresetManager.delete_custom_preset(renamed_id)
                if dup_id and dup_id != renamed_id:
                    PBRExportPresetManager.delete_custom_preset(dup_id)
                if new_id and new_id not in (dup_id, renamed_id):
                    PBRExportPresetManager.delete_custom_preset(new_id)

    def test_pbr_import_preset_creation_and_renaming(self) -> None:
        """Verify creation and renaming operators for PBR import presets."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None:
                return

            props = getattr(scene, "lod_tool", None)
            self.assertIsNotNone(props)
            if not props:
                return

            ts = int(time.time() * 1000)
            initial_name = f"ImportPre_{ts}"
            renamed_name = f"ImportPreRenamed_{ts}"

            ops_lod: Any = cast(Any, bpy.ops).omnimesh
            new_id = ""
            renamed_id = ""
            try:
                # 1. Create Import Preset
                res = ops_lod.create_import_preset(
                    preset_name=initial_name,
                    template_type="unreal_engine_5",
                )
                self.assertEqual(res, {"FINISHED"})
                new_id = getattr(props, "pbr_import_preset", "")
                self.assertTrue(len(new_id) > 0)

                # 2. Rename Import Preset
                res_ren = ops_lod.rename_import_preset(new_name=renamed_name)
                self.assertEqual(res_ren, {"FINISHED"})
                renamed_id = getattr(props, "pbr_import_preset", "")
                self.assertEqual(renamed_id, f"importprerenamed_{ts}")
            finally:
                # 3. Clean up custom preset files
                if renamed_id:
                    PBRImportPresetManager.delete_custom_preset(renamed_id)
                if new_id and new_id != renamed_id:
                    PBRImportPresetManager.delete_custom_preset(new_id)

    def test_shader_tracer_negative_boundaries(self) -> None:
        """Verify ShaderTracer behaves gracefully with unlinked or missing material sockets."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None:
                return

            mat_empty = bpy.data.materials.new("M_Empty")
            mat_empty.use_nodes = False

            # Trace without nodes returns empty
            norm_img = get_material_normal_image(mat_empty)
            self.assertIsNone(norm_img)

            # Upstream channel on empty node returns None
            ups = trace_upstream_channel(mat_empty, "Base Color")
            self.assertIsNone(ups[0])
            self.assertIsNone(ups[3])
