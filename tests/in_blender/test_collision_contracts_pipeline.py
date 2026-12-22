"""In-Blender Integration Tests for CollisionManager & Hull Operator Contracts.

Exercises real Blender collections, derivative LOD resolution, PER_OBJECT vs
CONSOLIDATED modifier evaluation, scoped cross-asset removal guards, and
collection-first operator execution without viewport selection.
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
    from core.collision import CollisionManager
    from ui.utils import get_lod0_mesh_objects, resolve_asset_base_name
except (ImportError, ValueError):
    from ...core.collision import CollisionManager
    from ...ui.utils import get_lod0_mesh_objects, resolve_asset_base_name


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


def _create_cube(
    name: str,
    coll: bpy.types.Collection,
    *,
    size: float = 1.0,
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> bpy.types.Object:
    assert bpy is not None and bmesh is not None
    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    bm = bmesh.new()
    try:
        bmesh.ops.create_cube(bm, size=size)
        bm.to_mesh(mesh)
    finally:
        bm.free()
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    coll.objects.link(obj)
    return obj


def _select_only(objs: list[bpy.types.Object], active: bpy.types.Object | None) -> None:
    assert bpy is not None
    vl = bpy.context.view_layer
    assert vl is not None
    for existing in bpy.data.objects:
        existing.select_set(False)
    for obj in objs:
        obj.select_set(True)
    vl.objects.active = active


class TestCollisionContractsPipeline(unittest.TestCase):
    """Real Blender integration tests for CollisionManager and LOD0 discovery rules."""

    def setUp(self) -> None:
        if not bpy:
            self.skipTest("Blender bpy runtime not available.")

    def test_get_lod0_mesh_objects_collection_and_derivative_resolution(self) -> None:
        """Resolves full LOD0 mesh sets from single selection, derivative object, or derivative collection."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None:
                return
            props = getattr(scene, "lod_tool", None)
            self.assertIsNotNone(props)
            assert props is not None

            # 1. Multi-part collection excludes _is_collider even when only one mesh is selected
            car_coll = _ensure_coll(scene, "SM_Car")
            chassis = _create_cube("SM_Car_Chassis", car_coll)
            wheel_fl = _create_cube("SM_Car_Wheel_FL", car_coll, location=(-1.0, 1.0, 0.0))
            wheel_fr = _create_cube("SM_Car_Wheel_FR", car_coll, location=(1.0, 1.0, 0.0))
            car_col = _create_cube("SM_Car_Collider_01", car_coll)
            car_col["_is_collider"] = True
            props.export_base_name = "SM_Car"
            _select_only([chassis], chassis)
            gathered = get_lod0_mesh_objects(bpy.context, "SM_Car")
            self.assertEqual({o.name for o in gathered}, {chassis.name, wheel_fl.name, wheel_fr.name})
            self.assertNotIn(car_col, gathered)

            # 2. Selecting derivative object SM_Prop_LOD2 resolves back to SM_Prop_LOD0
            prop_lod0 = _create_cube("SM_Prop_LOD0", scene.collection)
            prop_lod2 = _create_cube("SM_Prop_LOD2", scene.collection)
            props.export_base_name = ""
            _select_only([prop_lod2], prop_lod2)
            self.assertEqual(get_lod0_mesh_objects(bpy.context), [prop_lod0])

            # 3. Selecting part inside derivative collection resolves to all LOD0 parts in root collection
            chair_root = _ensure_coll(scene, "SM_Chair")
            seat0 = _create_cube("SM_Chair_Seat", chair_root)
            back0 = _create_cube("SM_Chair_Back", chair_root)
            chair_lod1 = _ensure_coll(scene, "SM_Chair_LOD1")
            seat1 = _create_cube("SM_Chair_Seat_LOD1", chair_lod1)
            _select_only([seat1], seat1)
            self.assertEqual(resolve_asset_base_name(bpy.context), "SM_Chair")
            self.assertEqual({o.name for o in get_lod0_mesh_objects(bpy.context)}, {seat0.name, back0.name})

    def test_collision_manager_per_object_consolidated_modifiers_and_scoped_removal(self) -> None:
        """Verifies PER_OBJECT tagging, CONSOLIDATED modifier evaluation, invalid mode, and cross-asset guard."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None:
                return
            part_a = _create_cube("SM_Assem_PartA", scene.collection, size=1.0)
            part_b = _create_cube("SM_Assem_PartB", scene.collection, size=1.0, location=(2.0, 0.0, 0.0))
            empty_obj = bpy.data.objects.new("SM_Assem_Empty", None)
            scene.collection.objects.link(empty_obj)
            sub = cast("bpy.types.SubsurfModifier", part_a.modifiers.new(name="Sub", type="SUBSURF"))
            sub.levels = 1

            # Invalid mode fails fast
            with self.assertRaisesRegex(ValueError, "Unsupported collision mode"):
                CollisionManager.generate_colliders_for_objects([part_a], "SM_Assem", mode="VOXEL", blend_data=bpy.data)

            # CONSOLIDATED evaluates modifiers and skips EMPTY/None-data objects
            cons = CollisionManager.generate_colliders_for_objects(
                [part_a, empty_obj, part_b],
                "SM_Assem",
                mode="CONSOLIDATED",
                hull_count=2,
                context=bpy.context,
                blend_data=bpy.data,
            )
            self.assertGreaterEqual(len(cons), 1)

            # PER_OBJECT tags _om_asset_base and supports custom target collection
            car_part = _create_cube("Wheel_FL_LOD0", scene.collection, size=0.8)
            custom_cols = CollisionManager.generate_colliders_for_objects(
                [car_part],
                "SM_Car",
                mode="PER_OBJECT",
                hull_count=1,
                target_collection_name="Custom_Collision_Pool",
                blend_data=bpy.data,
            )
            self.assertEqual(len(custom_cols), 1)
            self.assertEqual(custom_cols[0].get("_om_asset_base"), "SM_Car")
            self.assertIsNotNone(bpy.data.collections.get("Custom_Collision_Pool"))

            # Cross-asset owner guard: foreign collider with SM_Car name prefix must NOT be deleted
            foreign = _create_cube("UCX_SM_Car_99", scene.collection)
            foreign["_is_collider"] = True
            foreign["_om_asset_base"] = "OtherAsset"
            other_tbl = _create_cube("SM_Table_Collider_01", scene.collection)
            other_tbl["_is_collider"] = True
            other_tbl["_om_asset_base"] = "SM_Table"

            removed = CollisionManager.remove_colliders_for_objects(
                [car_part],
                "SM_Car",
                target_collection_name="Custom_Collision_Pool",
                blend_data=bpy.data,
            )
            self.assertEqual(removed, 1)
            self.assertIsNotNone(bpy.data.objects.get("UCX_SM_Car_99"))
            self.assertIsNotNone(bpy.data.objects.get("SM_Table_Collider_01"))

    def test_collision_operator_collection_first_and_target_scope(self) -> None:
        """generate_collision_hulls runs with empty selection and honors active_asset='ALL' vs specific asset."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None:
                return
            props = getattr(scene, "lod_tool", None)
            self.assertIsNotNone(props)
            assert props is not None

            _create_cube("AssetA_Body", _ensure_coll(scene, "AssetA_LOD0"))
            _create_cube("AssetB_Body", _ensure_coll(scene, "AssetB_LOD0"))
            _select_only([], None)
            props.export_base_name = ""
            props.collision_decomposition_mode = "PER_OBJECT"
            props.collision_hull_count = 1
            props.active_asset = "ALL"

            from typing import Any

            ops = cast("Any", bpy.ops).omnimesh
            self.assertEqual(ops.generate_collision_hulls(), {"FINISHED"})
            self.assertEqual(props.last_generated_collider_count, 2)

            props.active_asset = "AssetB"
            self.assertEqual(ops.generate_collision_hulls(), {"FINISHED"})
            self.assertEqual(props.last_generated_collider_count, 1)
