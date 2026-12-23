"""
In-Blender Integration Tests for Custom Split Normal Management & Transfer.
Blender 4.2+ and 5.2 LTS Compatible.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
import unittest

if TYPE_CHECKING:
    import bmesh
    import bpy
    from core.normals import (
        _kdtree_normal_transfer_fallback,
        ensure_sharp_edge_attribute,
        reproject_custom_split_normals,
    )
    from tests.in_blender.fixtures import in_blender_sandbox
else:
    try:
        import bmesh
        import bpy
        from core.normals import (
            _kdtree_normal_transfer_fallback,
            ensure_sharp_edge_attribute,
            reproject_custom_split_normals,
        )
        from tests.in_blender.fixtures import in_blender_sandbox
    except ImportError:
        bmesh = None  # type: ignore
        bpy = None
        NormalManager = None  # type: ignore
        in_blender_sandbox = None  # type: ignore


def create_test_cylinder(name: str, radius: float = 1.0, depth: float = 2.0, segments: int = 16) -> Any:
    """Creates a procedural cylinder object in the active scene collection."""
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=segments,
        radius1=radius,
        radius2=radius,
        depth=depth,
    )
    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


class TestNormalsPipeline(unittest.TestCase):
    """Verify Blender 4.2+/5.2 edge attributes, custom normal transfer, and KDTree fallbacks."""

    def setUp(self) -> None:
        if not bpy:
            self.skipTest("Blender bpy runtime not available.")

    def test_ensure_sharp_edge_attribute(self) -> None:
        """Verify sharp_edge boolean edge attribute is created on mesh datablock."""
        with in_blender_sandbox():
            obj = create_test_cylinder("SM_NormalsAttrTest")
            mesh = obj.data

            # If attribute exists from default creation, remove it first to test recreation
            if "sharp_edge" in mesh.attributes:
                mesh.attributes.remove(mesh.attributes["sharp_edge"])

            attr = ensure_sharp_edge_attribute(mesh)
            self.assertIsNotNone(attr, "ensure_sharp_edge_attribute must return the attribute.")
            self.assertIn("sharp_edge", mesh.attributes)
            self.assertEqual(mesh.attributes["sharp_edge"].domain, "EDGE")
            self.assertEqual(mesh.attributes["sharp_edge"].data_type, "BOOLEAN")

    def test_reproject_custom_split_normals(self) -> None:
        """Verify reproject_custom_split_normals transfers split normals from LOD0 to LOD1."""
        with in_blender_sandbox() as scene:
            if scene is None:
                return
            lod0_obj = create_test_cylinder("SM_NormalsSource", segments=32)
            lod1_obj = create_test_cylinder("SM_NormalsTarget", segments=12)

            scene.view_layers[0].objects.active = lod1_obj
            lod1_obj.select_set(True)

            # Shade cylinder faces smooth and mark top/bottom cap edges sharp
            bm0 = bmesh.new()
            bm0.from_mesh(lod0_obj.data)
            for face in bm0.faces:
                face.smooth = True
            for edge in bm0.edges:
                if len(edge.link_faces) == 2:
                    dot = edge.link_faces[0].normal.dot(edge.link_faces[1].normal)
                    if abs(dot) < 0.1:  # ~90 degree junction
                        edge.smooth = False
            bm0.to_mesh(lod0_obj.data)
            bm0.free()
            lod1_obj.data.polygons.foreach_set("use_smooth", [True] * len(lod1_obj.data.polygons))

            # Execute normal transfer
            success = reproject_custom_split_normals(lod1_obj, lod0_obj, context=bpy.context)
            self.assertTrue(success, "Normal reprojection must report success.")

            # Target mesh must have sharp_edge attribute, custom normals, and aligned loop normals
            lod1_mesh = lod1_obj.data
            self.assertIn("sharp_edge", lod1_mesh.attributes)
            self.assertEqual(len(lod1_obj.modifiers), 0, "DATA_TRANSFER modifier must be applied and purged.")
            self.assertTrue(lod1_mesh.has_custom_normals)
            self.assertGreater(len(lod1_mesh.corner_normals), 0)
            for poly in lod1_mesh.polygons:
                for loop_idx in poly.loop_indices:
                    cn = lod1_mesh.corner_normals[loop_idx].vector
                    self.assertGreater(cn.length, 0.9)
                    if not poly.use_smooth:
                        self.assertGreater(cn.dot(poly.normal), 0.95)

    def test_kdtree_normal_transfer_fallback(self) -> None:
        """Verify spatial KDTree fallback transfers surface normals when modifiers are bypassed."""
        with in_blender_sandbox():
            lod0_obj = create_test_cylinder("SM_KDTreeSource", segments=24)
            lod1_obj = create_test_cylinder("SM_KDTreeTarget", segments=8)

            success = _kdtree_normal_transfer_fallback(lod1_obj, lod0_obj)
            self.assertTrue(success, "KDTree normal fallback must return True.")
            lod1_mesh = lod1_obj.data
            self.assertIn("sharp_edge", lod1_mesh.attributes)
            self.assertTrue(lod1_mesh.has_custom_normals)
            self.assertEqual(len(lod1_mesh.corner_normals), len(lod1_mesh.loops))
            for loop in lod1_mesh.corner_normals:
                self.assertGreater(loop.vector.length, 0.9)
