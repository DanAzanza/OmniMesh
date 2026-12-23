"""In-Blender Integration Tests for UE5, Unity, Resolver & Visibility Contracts.

Replaces heavy host mock harnesses from legacy exporter collection/engine tests
with real Blender collection hierarchies, FBX roundtrips, constraints, and
transactional rollback checks.
"""

from __future__ import annotations

import ast
from pathlib import Path
import tempfile
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
import unittest
from unittest.mock import patch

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
    from exporters import ue5_export
    from exporters.base import scoped_export_visibility
    from exporters.engine_export import AssetMeshResolver, PreFlightValidator
    from exporters.ue5_export import UE5Exporter
    from exporters.unity_export import UnityExporter
except (ImportError, ValueError):
    from ...exporters import ue5_export
    from ...exporters.base import scoped_export_visibility
    from ...exporters.engine_export import AssetMeshResolver, PreFlightValidator
    from ...exporters.ue5_export import UE5Exporter
    from ...exporters.unity_export import UnityExporter


def _ensure_coll(
    scene: bpy.types.Scene, name: str, *, parent: bpy.types.Collection | None = None
) -> bpy.types.Collection:
    assert bpy is not None
    coll = cast("bpy.types.Collection | None", bpy.data.collections.get(name))
    if coll is None:
        coll = bpy.data.collections.new(name)
    target_parent = parent if parent is not None else scene.collection
    if coll.name not in {c.name for c in target_parent.children}:
        target_parent.children.link(coll)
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


def _build_variante_a_hierarchy(scene: bpy.types.Scene) -> dict[str, bpy.types.Object]:
    assert bpy is not None
    root = _ensure_coll(scene, "Simple_Aircraft")
    config = _ensure_coll(scene, "Simple_Aircraft_Config", parent=root)
    lod0 = _ensure_coll(scene, "Simple_Aircraft_LOD0", parent=root)
    lod1 = _ensure_coll(scene, "Simple_Aircraft_LOD1", parent=root)
    spatial = _ensure_coll(scene, "Simple_Aircraft_Spatial", parent=config)
    lights = _ensure_coll(scene, "Simple_Aircraft_Lights", parent=config)
    cameras = _ensure_coll(scene, "Simple_Aircraft_Cameras", parent=config)
    colliders = _ensure_coll(scene, "Simple_Aircraft_Colliders", parent=root)
    impostors = _ensure_coll(scene, "Simple_Aircraft_LOD_Impostor", parent=root)
    helpers = _ensure_coll(scene, "Simple_Aircraft_Helpers", parent=root)

    f_lod0 = _create_cube("Fuselage_LOD0", lod0)
    w_lod0 = _create_cube("Wing_LOD0", lod0)
    f_lod1 = _create_cube("Fuselage_LOD1", lod1)
    coll_obj = _create_cube("Fuselage_Collider", colliders)
    coll_obj["_is_collider"] = True
    imp_obj = _create_cube("Fuselage_Impostor", impostors)
    imp_obj["_is_impostor"] = True
    ref_mesh = _create_cube("Reference_Blueprint_Cylinder", helpers)

    datum = bpy.data.objects.new("MSFS_Datum", None)
    spatial.objects.link(datum)
    nav_light = bpy.data.objects.new("Light_Nav_Left", bpy.data.lights.new("NavL", type="POINT"))
    lights.objects.link(nav_light)
    cam = bpy.data.objects.new("Eyepoint", bpy.data.cameras.new("EyeC"))
    cameras.objects.link(cam)

    int_root = _ensure_coll(scene, "Simple_Aircraft_Interior")
    int_lod0 = _ensure_coll(scene, "Simple_Aircraft_Interior_LOD0", parent=int_root)
    cockpit = _create_cube("Cockpit_LOD0", int_lod0)

    var_root = _ensure_coll(scene, "Simple_Aircraft_Floats")
    var_lod0 = _ensure_coll(scene, "Simple_Aircraft_Floats_LOD0", parent=var_root)
    pontoons = _create_cube("Pontoons_LOD0", var_lod0)

    vl = bpy.context.view_layer
    if vl is not None:
        vl.update()
    return {
        "f_lod0": f_lod0,
        "w_lod0": w_lod0,
        "f_lod1": f_lod1,
        "coll": coll_obj,
        "imp": imp_obj,
        "ref": ref_mesh,
        "cockpit": cockpit,
        "pontoons": pontoons,
    }


def _reimport_fbx_mesh_names(fbx_path: str) -> list[str]:
    assert bpy is not None
    win = getattr(bpy.context, "window", None)
    orig_scene = win.scene if win is not None else bpy.context.scene
    temp_scene = bpy.data.scenes.new("OM_Unity_FBX_Reimport")
    if win is not None:
        win.scene = temp_scene
    before = {o.name for o in bpy.data.objects}
    try:
        bpy.ops.import_scene.fbx(filepath=fbx_path)
        return sorted(o.name for o in temp_scene.objects if o.name not in before and o.type == "MESH")
    finally:
        for obj in list(temp_scene.objects):
            if obj.name not in before:
                bpy.data.objects.remove(obj, do_unlink=True)
        if win is not None and orig_scene is not None:
            win.scene = orig_scene
        bpy.data.scenes.remove(temp_scene, do_unlink=True)


def _find_layer_collection(layer_coll: bpy.types.LayerCollection, name: str) -> bpy.types.LayerCollection | None:
    if layer_coll.name == name:
        return layer_coll
    for child in layer_coll.children:
        found = _find_layer_collection(child, name)
        if found is not None:
            return found
    return None


class TestUE5UnityExportContractsPipeline(unittest.TestCase):
    """Real Blender integration tests for resolver rules, UE5/Unity FBX contracts, and visibility guards."""

    def setUp(self) -> None:
        if not bpy:
            self.skipTest("Blender bpy runtime not available.")

    def test_asset_mesh_resolver_filters_technical_collections_and_roles(self) -> None:
        """Verify technical/helper exclusion, Interior/Variant roles, and pure DI blend_data resolution."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None:
                return
            _build_variante_a_hierarchy(scene)

            payload = AssetMeshResolver.resolve_payload(bpy.context, "Simple_Aircraft")
            self.assertEqual(payload.asset_name, "Simple_Aircraft")
            self.assertEqual(payload.role, "MODEL_ROOT")
            self.assertIn(0, payload.lod_tiers)
            self.assertIn(1, payload.lod_tiers)

            lod0_names = {o.name for o in payload.lod_tiers[0]}
            self.assertEqual(lod0_names, {"Fuselage_LOD0", "Wing_LOD0"})
            all_tier_names = {o.name for objs in payload.lod_tiers.values() for o in objs}
            for forbidden in ("MSFS_Datum", "Light_Nav_Left", "Eyepoint", "Reference_Blueprint_Cylinder"):
                self.assertNotIn(forbidden, all_tier_names)

            self.assertEqual([c.name for c in payload.collider_objects], ["Fuselage_Collider"])
            assert payload.impostor_object is not None
            self.assertEqual(payload.impostor_object.name, "Fuselage_Impostor")

            # Interior & Variant role resolution
            int_payload = AssetMeshResolver.resolve_payload(bpy.context, "Simple_Aircraft_Interior")
            self.assertEqual(int_payload.role, "INTERIOR")
            self.assertEqual(int_payload.parent_asset_name, "Simple_Aircraft")
            self.assertEqual([o.name for o in int_payload.lod_tiers[0]], ["Cockpit_LOD0"])

            var_payload = AssetMeshResolver.resolve_payload(bpy.context, "Simple_Aircraft_Floats")
            self.assertEqual(var_payload.role, "VARIANT")
            self.assertEqual(var_payload.parent_asset_name, "Simple_Aircraft")
            self.assertEqual([o.name for o in var_payload.lod_tiers[0]], ["Pontoons_LOD0"])

            # Pure DI resolution with context=None
            di_payload = AssetMeshResolver.resolve_payload(None, "Simple_Aircraft")
            self.assertEqual({o.name for o in di_payload.lod_tiers[0]}, {"Fuselage_LOD0", "Wing_LOD0"})

    def test_preflight_validator_auto_asset_resolution(self) -> None:
        """PreFlightValidator resolves active_asset='AUTO' via active layer collection."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None:
                return
            _build_variante_a_hierarchy(scene)
            props = getattr(scene, "lod_tool", None)
            self.assertIsNotNone(props)
            assert props is not None
            props.export_base_name = ""
            props.active_asset = "AUTO"
            props.export_directory = tempfile.gettempdir()
            props.lods.clear()
            for idx, pct in enumerate((100.0, 50.0)):
                tier = props.lods.add()
                tier.name = f"LOD{idx}"
                tier.screen_size_pct = pct
                tier.state = "BAKED" if idx > 0 else "SOURCE"

            vl = bpy.context.view_layer
            assert vl is not None
            lc = _find_layer_collection(vl.layer_collection, "Simple_Aircraft")
            self.assertIsNotNone(lc)
            assert lc is not None
            vl.active_layer_collection = lc

            errors = PreFlightValidator.run_checks(bpy.context)
            self.assertEqual(errors, [], f"Expected 0 preflight errors, got: {errors}")

    def test_ue5_export_skeletal_script_rollback_and_reused_lodgroup_restore(self) -> None:
        """Verify skeletal UE5 script AST, parent/collider rollback, and reused LODGroup restore on FBX error."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None or mathutils is None:
                return

            # 1. Skeletal asset writes syntactically valid Python import script
            sk_coll = _ensure_coll(scene, "SM_Plane_LOD0")
            arm = bpy.data.objects.new("Plane_Rig", bpy.data.armatures.new("PlaneRigData"))
            sk_coll.objects.link(arm)
            sk_mesh = _create_cube("SM_Plane_LOD0", sk_coll)
            sk_mesh.parent = arm
            sk_mod = cast("bpy.types.ArmatureModifier", sk_mesh.modifiers.new(name="Arm", type="ARMATURE"))
            sk_mod.object = arm

            # 2. Static asset with pre-existing parent and collider rolls back cleanly
            objs = _build_variante_a_hierarchy(scene)
            orig_root = bpy.data.objects.new("OriginalRoot", None)
            scene.collection.objects.link(orig_root)
            objs["f_lod0"].parent = orig_root
            objs["f_lod1"].parent = orig_root
            objs["coll"].parent = orig_root
            vl = bpy.context.view_layer
            if vl is not None:
                vl.update()

            with tempfile.TemporaryDirectory(prefix="om_ue5_contracts_") as tmp_dir:
                sk_dir = Path(tmp_dir, "skeletal")
                ok_sk, msg_sk = UE5Exporter.export_asset(bpy.context, str(sk_dir), "SM_Plane")
                self.assertTrue(ok_sk, msg_sk)
                script_src = (sk_dir / "SM_Plane_ue5_import.py").read_text(encoding="utf-8")
                ast.parse(script_src)
                self.assertIn("IS_SKELETAL = True", script_src)
                self.assertIn("import_mesh_lods", script_src)
                self.assertNotIn("import_mesh_lo_ds", script_src)
                self.assertIn("TC_MASKS", script_src)

                st_dir = Path(tmp_dir, "static_rb")
                ok_st, msg_st = UE5Exporter.export_asset(bpy.context, str(st_dir), "Simple_Aircraft")
                self.assertTrue(ok_st, msg_st)
                self.assertEqual(objs["coll"].name, "Fuselage_Collider")
                self.assertEqual(objs["f_lod0"].parent, orig_root)
                self.assertEqual(objs["f_lod1"].parent, orig_root)
                self.assertEqual(objs["coll"].parent, orig_root)

                # 3. Pre-existing hidden LODGroup_Prop empty restored on FBX export failure
                prop_coll = _ensure_coll(scene, "Prop_LOD0")
                _create_cube("Prop_LOD0", prop_coll)
                existing_empty = bpy.data.objects.new("LODGroup_Prop", None)
                scene.collection.objects.link(existing_empty)
                existing_empty.hide_viewport = True
                existing_empty["fbx_type"] = "CustomEmpty"
                orig_mat = mathutils.Matrix.Translation((3.0, -2.0, 5.0))
                existing_empty.matrix_world = orig_mat.copy()
                if vl is not None:
                    vl.update()

                def _fail_fbx(**_kw: object) -> None:
                    raise RuntimeError("FBX crash")

                real_bpy = bpy
                failing_bpy = SimpleNamespace(
                    data=real_bpy.data,
                    ops=SimpleNamespace(
                        object=real_bpy.ops.object,
                        export_scene=SimpleNamespace(fbx=_fail_fbx),
                    ),
                )
                fail_dir = Path(tmp_dir, "fail_lodgroup")
                with patch.object(ue5_export, "bpy", failing_bpy):
                    ok_fail, msg_fail = UE5Exporter.export_asset(bpy.context, str(fail_dir), "Prop")
                self.assertFalse(ok_fail)
                self.assertIn("FBX crash", msg_fail)
                self.assertTrue(existing_empty.hide_viewport)
                self.assertEqual(existing_empty.get("fbx_type"), "CustomEmpty")
                self.assertAlmostEqual(float(existing_empty.matrix_world.translation.x), 3.0, delta=1e-4)
                self.assertAlmostEqual(float(existing_empty.matrix_world.translation.y), -2.0, delta=1e-4)
                self.assertAlmostEqual(float(existing_empty.matrix_world.translation.z), 5.0, delta=1e-4)
                self.assertFalse((fail_dir / "Prop_ue5_import.py").exists())

    def test_unity_export_normalizes_lod0_impostor_midstring_collider_and_writes_postprocessor(self) -> None:
        """Unity export renames _LOD0 and midstring collider for FBX, omits impostor, rolls back, and emits C#."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None:
                return
            lod0 = _ensure_coll(scene, "Hero_LOD0")
            lod1 = _ensure_coll(scene, "Hero_LOD1")
            imp_coll = _ensure_coll(scene, "Hero_LOD_Impostor")
            col_coll = _ensure_coll(scene, "Hero_Colliders")

            fuselage = _create_cube("Fuselage", lod0)
            fuselage_lod1 = _create_cube("Fuselage_LOD1", lod1)
            impostor = _create_cube("Hero_LOD2", imp_coll)
            impostor["_is_impostor"] = True
            collider = _create_cube("Hero_Collider_Part", col_coll)
            collider["_is_collider"] = True
            vl = bpy.context.view_layer
            if vl is not None:
                vl.update()

            with tempfile.TemporaryDirectory(prefix="om_unity_contracts_") as tmp_dir:
                ok, msg = UnityExporter.export_asset(bpy.context, tmp_dir, "Hero")
                self.assertTrue(ok, msg)

                fbx_path = Path(tmp_dir, "Hero.fbx")
                self.assertTrue(fbx_path.is_file())
                imported = _reimport_fbx_mesh_names(str(fbx_path))
                self.assertTrue(any(n.startswith("Fuselage_LOD0") for n in imported), imported)
                self.assertTrue(any(n.startswith("Fuselage_LOD1") for n in imported), imported)
                self.assertTrue(any(n.startswith("Hero_Collider_01") for n in imported), imported)
                self.assertFalse(any("Hero_LOD2" in n for n in imported), imported)

                # Original scene names restored after export
                self.assertEqual(fuselage.name, "Fuselage")
                self.assertEqual(fuselage_lod1.name, "Fuselage_LOD1")
                self.assertEqual(impostor.name, "Hero_LOD2")
                self.assertEqual(collider.name, "Hero_Collider_Part")

                cs_path = Path(tmp_dir, "Editor", "OmniMeshPostprocessor.cs")
                self.assertTrue(cs_path.is_file())
                cs_text = cs_path.read_text(encoding="utf-8")
                self.assertIn("class OmniMeshPostprocessor : AssetPostprocessor", cs_text)
                self.assertIn("AddComponent<MeshCollider>()", cs_text)
                for linear_suffix in ("_maskmap", "_metallic", "_ao", "_orm", "_comp"):
                    self.assertIn(f'lowerPath.Contains("{linear_suffix}")', cs_text)

    def test_scoped_export_visibility_mutes_billboard_constraint_and_restores_on_error(self) -> None:
        """Real TRACK_TO billboard constraint is muted and rotation zeroed during export, then restored on error."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None:
                return
            imp_obj = _create_cube("Plane_LOD_Impostor", scene.collection)
            imp_obj.rotation_euler = (0.4, -0.2, 1.1)
            bb_con = imp_obj.constraints.new(type="TRACK_TO")
            bb_con.name = "OmniMesh_Viewport_Billboard"
            keep_con = imp_obj.constraints.new(type="LIMIT_SCALE")
            keep_con.name = "KeepMe"

            with self.assertRaisesRegex(RuntimeError, "boom"):
                with scoped_export_visibility(bpy.context, [imp_obj]):
                    self.assertTrue(bb_con.mute)
                    self.assertFalse(keep_con.mute)
                    self.assertEqual(
                        (
                            round(float(imp_obj.rotation_euler.x), 4),
                            round(float(imp_obj.rotation_euler.y), 4),
                            round(float(imp_obj.rotation_euler.z), 4),
                        ),
                        (0.0, 0.0, 0.0),
                    )
                    raise RuntimeError("boom")

            self.assertFalse(bb_con.mute)
            self.assertFalse(keep_con.mute)
            self.assertAlmostEqual(float(imp_obj.rotation_euler.x), 0.4, delta=1e-4)
            self.assertAlmostEqual(float(imp_obj.rotation_euler.y), -0.2, delta=1e-4)
            self.assertAlmostEqual(float(imp_obj.rotation_euler.z), 1.1, delta=1e-4)
