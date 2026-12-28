"""End-to-End v1.0 Contract In-Blender Integration Tests for OmniMesh.

Validates real Blender C-runtime behavior across:
1. UE5 FBX roundtrip unit scaling (cm scene -> meter FBX) and Nanite vs Classic mode.
2. MSFS 2024 CFG numerical roundtrip with keep_transform parenting, constraints, and idempotency.
3. MSFS 2024 glTF material extension patching against Blender's real io_scene_gltf2 exporter.
4. Non-meter LOD cascade (LOD0-LOD3) with material slot reduction and finite normals.
5. Solo LOD tier lifecycle and manual helper visibility preservation across toggle, remove, and regenerate.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
from typing import TYPE_CHECKING, Any, cast
import unittest

if TYPE_CHECKING:
    import bmesh
    import bpy
    import mathutils
    from tests.in_blender.fixtures import in_blender_sandbox
    from tests.in_blender.mesh_health import assert_collection_mesh_health, snapshot_lod0_state
else:
    try:
        import bmesh
        import bpy
        import mathutils
        from tests.in_blender.fixtures import in_blender_sandbox
        from tests.in_blender.mesh_health import assert_collection_mesh_health, snapshot_lod0_state
    except ImportError:
        bmesh = None
        bpy = None
        mathutils = None
        in_blender_sandbox = None  # type: ignore[assignment]
        assert_collection_mesh_health = None  # type: ignore[assignment]
        snapshot_lod0_state = None  # type: ignore[assignment]

try:
    from core.material_presets import create_or_update_material_preset
    from core.msfs.attachments_cst import parse_attachments_file
    from core.msfs.camera_cst import parse_cameras_file
    from core.msfs.cst_parser import parse_file
    from core.msfs.transforms import blender_to_msfs
    from core.units import vec_bu_to_meters
    from exporters.msfs_export import MSFSExporter
    from exporters.ue5_export import UE5Exporter
except (ImportError, ValueError):
    from ...core.material_presets import create_or_update_material_preset
    from ...core.msfs.attachments_cst import parse_attachments_file
    from ...core.msfs.camera_cst import parse_cameras_file
    from ...core.msfs.cst_parser import parse_file
    from ...core.msfs.transforms import blender_to_msfs
    from ...core.units import vec_bu_to_meters
    from ...exporters.msfs_export import MSFSExporter
    from ...exporters.ue5_export import UE5Exporter


def _ensure_collection(scene: bpy.types.Scene, name: str) -> bpy.types.Collection:
    assert bpy is not None
    coll = bpy.data.collections.get(name) or bpy.data.collections.new(name)
    if coll.name not in {c.name for c in scene.collection.children}:
        scene.collection.children.link(coll)
    return coll


def _link_exclusively(obj: bpy.types.Object, coll: bpy.types.Collection) -> None:
    for existing in list(obj.users_collection):
        existing.objects.unlink(obj)
    coll.objects.link(obj)


def _create_box_mesh(
    name: str,
    coll: bpy.types.Collection,
    *,
    size: float = 2.0,
    subdivisions: int = 0,
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> bpy.types.Object:
    assert bpy is not None and bmesh is not None and mathutils is not None
    mesh_data = bpy.data.meshes.new(f"{name}_Mesh")
    bm = bmesh.new()
    try:
        bmesh.ops.create_cube(bm, size=size)
        if subdivisions > 0:
            bmesh.ops.subdivide_edges(bm, edges=list(bm.edges), cuts=subdivisions, use_grid_fill=True)
        bm.to_mesh(mesh_data)
    finally:
        bm.free()
    mesh_data.update()
    obj = bpy.data.objects.new(name, mesh_data)
    obj.location = location
    coll.objects.link(obj)
    return obj


def _create_empty(
    name: str,
    coll: bpy.types.Collection,
    *,
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> bpy.types.Object:
    assert bpy is not None
    obj = bpy.data.objects.new(name, None)
    obj.location = location
    coll.objects.link(obj)
    return obj


def _select_only(objects: list[bpy.types.Object], active: bpy.types.Object) -> None:
    assert bpy is not None
    view_layer = bpy.context.view_layer
    assert view_layer is not None
    for obj in bpy.data.objects:
        obj.select_set(False)
    for obj in objects:
        obj.select_set(True)
    view_layer.objects.active = active


def _parent_keep_transform(child: bpy.types.Object, parent: bpy.types.Object) -> None:
    assert bpy is not None
    _select_only([child, parent], parent)
    bpy.ops.object.parent_set(type="OBJECT", keep_transform=True)
    view_layer = bpy.context.view_layer
    if view_layer is not None:
        view_layer.update()


def _is_identity_matrix(mat: Any, tol: float = 1e-4) -> bool:
    for r in range(4):
        for c in range(4):
            expected = 1.0 if r == c else 0.0
            if abs(float(mat[r][c]) - expected) > tol:
                return False
    return True


def _measure_world_bbox_dims(obj: bpy.types.Object) -> tuple[float, float, float]:
    assert mathutils is not None
    corners = [obj.matrix_world @ mathutils.Vector(c) for c in obj.bound_box]
    xs = [float(p.x) for p in corners]
    ys = [float(p.y) for p in corners]
    zs = [float(p.z) for p in corners]
    return (max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs))


def _count_evaluated_tris(objs: list[bpy.types.Object]) -> int:
    total = 0
    for obj in objs:
        if obj.type != "MESH" or obj.data is None:
            continue
        mesh_data = obj.data
        assert bpy is not None
        if isinstance(mesh_data, bpy.types.Mesh):
            mesh_data.calc_loop_triangles()
            total += len(mesh_data.loop_triangles)
    return total


def _reimport_fbx_and_inspect(fbx_path: str) -> dict[str, Any]:
    """Import an FBX into a fresh meter-scale scene and snapshot object hierarchy & dimensions."""
    assert bpy is not None
    win = getattr(bpy.context, "window", None)
    orig_scene = win.scene if win is not None else bpy.context.scene
    temp_scene = bpy.data.scenes.new("OmniMesh_FBX_Reimport_Temp")
    temp_scene.unit_settings.system = "METRIC"
    temp_scene.unit_settings.scale_length = 1.0
    if win is not None:
        win.scene = temp_scene

    before_names = {o.name for o in bpy.data.objects}
    try:
        import_ops = cast("Any", bpy.ops).import_scene
        res = import_ops.fbx(filepath=fbx_path)
        assert res == {"FINISHED"}, f"FBX re-import failed: {res}"
        view_layer = bpy.context.view_layer
        if view_layer is not None:
            view_layer.update()

        imported_objs = [o for o in temp_scene.objects if o.name not in before_names]
        meshes: dict[str, tuple[float, float, float]] = {}
        empties: list[str] = []
        invalid_meshes: list[str] = []
        for obj in imported_objs:
            if obj.type == "MESH":
                meshes[obj.name] = _measure_world_bbox_dims(obj)
                if isinstance(obj.data, bpy.types.Mesh):
                    temp_m = obj.data.copy()
                    assert temp_m is not None
                    try:
                        if temp_m.validate(verbose=False):
                            invalid_meshes.append(obj.name)
                    finally:
                        bpy.data.meshes.remove(temp_m, do_unlink=True)
            elif obj.type == "EMPTY":
                empties.append(obj.name)
        return {"meshes": meshes, "empties": empties, "invalid_meshes": invalid_meshes}
    finally:
        for obj in list(temp_scene.objects):
            if obj.name not in before_names:
                bpy.data.objects.remove(obj, do_unlink=True)
        if win is not None and orig_scene is not None:
            win.scene = orig_scene
        bpy.data.scenes.remove(temp_scene, do_unlink=True)


def _assert_vec3_close(
    tc: unittest.TestCase,
    actual: tuple[float, float, float],
    expected: tuple[float, float, float],
    *,
    tol: float = 1e-3,
    label: str = "",
) -> None:
    for axis, a, e in zip(("x", "y", "z"), actual, expected, strict=True):
        tc.assertAlmostEqual(a, e, delta=tol, msg=f"{label} axis {axis}: actual={actual} expected={expected}")


def _set_active_asset_name(scene: bpy.types.Scene, asset_name: str) -> None:
    props = getattr(scene, "lod_tool", None)
    if props is None:
        return
    try:
        props.active_asset = asset_name
    except (TypeError, ValueError):
        pass
    props.export_base_name = asset_name


class TestV1E2EContractsPipeline(unittest.TestCase):
    """High-ROI end-to-end in-Blender integration tests for OmniMesh v1.0 contracts."""

    def setUp(self) -> None:
        if not bpy:
            self.skipTest("Blender bpy runtime not available.")

    def test_ue5_fbx_reimport_units_and_nanite_mode(self) -> None:
        """Verify cm->m FBX re-import scale accuracy and Classic vs Nanite export topology."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None:
                return

            asset_name = "E2E_UE5Box"
            scene.unit_settings.system = "METRIC"
            scene.unit_settings.scale_length = 0.01  # centimeters

            lod0_coll = _ensure_collection(scene, f"{asset_name}_LOD0")
            lod1_coll = _ensure_collection(scene, f"{asset_name}_LOD1")
            _create_box_mesh(f"{asset_name}_Body_LOD0", lod0_coll, size=200.0)
            _create_box_mesh(f"UCX_{asset_name}_00", lod0_coll, size=200.0)
            _create_box_mesh(f"{asset_name}_Body_LOD1", lod1_coll, size=200.0, subdivisions=0)

            view_layer = bpy.context.view_layer
            if view_layer is not None:
                view_layer.update()

            with (
                tempfile.TemporaryDirectory(prefix="omnimesh_ue5_classic_") as dir_classic,
                tempfile.TemporaryDirectory(prefix="omnimesh_ue5_nanite_") as dir_nanite,
            ):
                ok_c, msg_c = UE5Exporter.export_asset(bpy.context, dir_classic, asset_name, enable_nanite=False)
                self.assertTrue(ok_c, msg_c)
                ok_n, msg_n = UE5Exporter.export_asset(bpy.context, dir_nanite, asset_name, enable_nanite=True)
                self.assertTrue(ok_n, msg_n)

                classic_script = Path(dir_classic, f"{asset_name}_ue5_import.py").read_text(encoding="utf-8")
                nanite_script = Path(dir_nanite, f"{asset_name}_ue5_import.py").read_text(encoding="utf-8")
                self.assertIn("ENABLE_NANITE = False", classic_script)
                self.assertIn("ENABLE_NANITE = True", nanite_script)
                self.assertIn('set_editor_property("build_nanite", ENABLE_NANITE)', nanite_script)
                self.assertIn('set_editor_property("import_mesh_lods", not ENABLE_NANITE)', nanite_script)

                classic_snap = _reimport_fbx_and_inspect(os.path.join(dir_classic, f"{asset_name}.fbx"))
                nanite_snap = _reimport_fbx_and_inspect(os.path.join(dir_nanite, f"{asset_name}.fbx"))
                self.assertEqual(classic_snap["invalid_meshes"], [])
                self.assertEqual(nanite_snap["invalid_meshes"], [])

                # Classic assertions: LODGroup + LOD0 + LOD1 + UCX, physically ~2.0m
                self.assertTrue(
                    any(name.startswith("LODGroup_") for name in classic_snap["empties"]),
                    f"Classic FBX missing LODGroup empty: {classic_snap}",
                )
                c_lod0 = [n for n in classic_snap["meshes"] if "LOD0" in n and not n.startswith("UCX_")]
                c_lod1 = [n for n in classic_snap["meshes"] if "LOD1" in n]
                c_ucx = [n for n in classic_snap["meshes"] if n.startswith("UCX_")]
                self.assertEqual(len(c_lod0), 1, f"Expected 1 Classic LOD0 mesh: {classic_snap['meshes']}")
                self.assertEqual(len(c_lod1), 1, f"Expected 1 Classic LOD1 mesh: {classic_snap['meshes']}")
                self.assertEqual(len(c_ucx), 1, f"Expected 1 Classic UCX mesh: {classic_snap['meshes']}")
                _assert_vec3_close(
                    self, classic_snap["meshes"][c_lod0[0]], (2.0, 2.0, 2.0), tol=0.05, label="Classic LOD0 dims (m)"
                )

                # Nanite assertions: ONLY LOD0 + UCX, zero LOD1, zero LODGroup, physically ~2.0m
                self.assertFalse(
                    any(name.startswith("LODGroup_") for name in nanite_snap["empties"]),
                    f"Nanite FBX must not contain LODGroup empty: {nanite_snap}",
                )
                n_lod0 = [n for n in nanite_snap["meshes"] if not n.startswith("UCX_") and "LOD1" not in n]
                n_lod1 = [n for n in nanite_snap["meshes"] if "LOD1" in n]
                n_ucx = [n for n in nanite_snap["meshes"] if n.startswith("UCX_")]
                self.assertEqual(len(n_lod0), 1, f"Expected 1 Nanite LOD0 mesh: {nanite_snap['meshes']}")
                self.assertEqual(len(n_lod1), 0, f"Nanite FBX must exclude LOD1: {nanite_snap['meshes']}")
                self.assertEqual(len(n_ucx), 1, f"Expected 1 Nanite UCX mesh: {nanite_snap['meshes']}")
                _assert_vec3_close(
                    self, nanite_snap["meshes"][n_lod0[0]], (2.0, 2.0, 2.0), tol=0.05, label="Nanite LOD0 dims (m)"
                )

    def test_msfs_cfg_numerical_roundtrip_keep_transform_and_idempotency(self) -> None:
        """Verify cm scene CFG math uses evaluated matrix_world (keep_transform + constraint) and is idempotent."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None:
                return

            asset_name = "E2E_Aircraft"
            unit_scale = 0.01
            scene.unit_settings.system = "METRIC"
            scene.unit_settings.scale_length = unit_scale
            props = getattr(scene, "lod_tool", None)
            self.assertIsNotNone(props)
            assert props is not None
            props.asset_category = "HERO_CHARACTER"

            lod0_coll = _ensure_collection(scene, f"{asset_name}_LOD0")
            spatial_coll = _ensure_collection(scene, f"{asset_name}_Spatial")
            lights_coll = _ensure_collection(scene, f"{asset_name}_Lights")
            cams_coll = _ensure_collection(scene, f"{asset_name}_Cameras")
            atts_coll = _ensure_collection(scene, f"{asset_name}_Attachments")

            fuselage = _create_box_mesh("Fuselage", lod0_coll, size=100.0, location=(100.0, 200.0, 50.0))
            datum = _create_empty("Datum", spatial_coll, location=(10.0, 20.0, 30.0))
            datum["msfs_id"] = "WEIGHT_AND_BALANCE:reference_datum_position"
            datum["msfs_type"] = "DATUM"

            light_obj = _create_empty("Nav_Light", lights_coll, location=(150.0, 300.0, 120.0))
            light_obj["msfs_id"] = "LIGHTS:lightdef.0"
            light_obj["msfs_light_type"] = 3
            light_obj["msfs_light_index"] = 0
            _parent_keep_transform(light_obj, fuselage)
            self.assertFalse(_is_identity_matrix(light_obj.matrix_parent_inverse))

            cam_target = _create_empty("CamTarget", spatial_coll, location=(210.0, 420.0, 130.0))
            cam_data = bpy.data.cameras.new("PilotCamData")
            cam_obj = bpy.data.objects.new("PilotCam", cam_data)
            cam_obj.location = (50.0, 100.0, 80.0)
            cams_coll.objects.link(cam_obj)
            cam_obj["msfs_camera_title"] = "Pilot"
            cam_obj["msfs_camera_origin"] = "Center"
            _parent_keep_transform(cam_obj, fuselage)
            self.assertFalse(_is_identity_matrix(cam_obj.matrix_parent_inverse))
            copy_loc = cast("bpy.types.CopyLocationConstraint", cam_obj.constraints.new(type="COPY_LOCATION"))
            copy_loc.target = cam_target
            copy_loc.use_offset = False

            att_obj = _create_empty("PilotAttach", atts_coll, location=(160.0, 260.0, 90.0))
            att_obj["msfs_type"] = "ATTACHMENT"
            att_obj["msfs_section"] = ""
            att_obj["msfs_attachment_path"] = "SimObjects/Misc/Pilot"
            att_obj["msfs_attach_to_node"] = "Fuselage"
            att_obj["msfs_attach_to_model"] = "Exterior"
            _parent_keep_transform(att_obj, fuselage)
            self.assertFalse(_is_identity_matrix(att_obj.matrix_parent_inverse))

            view_layer = bpy.context.view_layer
            assert view_layer is not None
            view_layer.update()
            depsgraph = bpy.context.evaluated_depsgraph_get()

            datum_eval = datum.evaluated_get(depsgraph).matrix_world.translation
            fuselage_eval = fuselage.evaluated_get(depsgraph).matrix_world.translation
            light_eval = light_obj.evaluated_get(depsgraph).matrix_world.translation
            cam_eval = cam_obj.evaluated_get(depsgraph).matrix_world.translation
            att_eval = att_obj.evaluated_get(depsgraph).matrix_world.translation

            # Sanity: constraint truly moves evaluated cam away from raw local location
            self.assertLess((cam_eval - cam_target.matrix_world.translation).length, 1e-3)
            self.assertAlmostEqual(float(cam_eval.x), 210.0, places=3)
            self.assertGreater(abs(float(cam_eval.x - cam_obj.location.x)), 10.0)

            with tempfile.TemporaryDirectory(prefix="omnimesh_msfs_cfg_e2e_") as temp_pkg:
                ok1, msg1 = MSFSExporter.export_project_package(bpy.context, temp_pkg, asset_name)
                self.assertTrue(ok1, msg1)

                cfg_dir = Path(temp_pkg, "config")
                systems_path = cfg_dir / "systems.cfg"
                cameras_path = cfg_dir / "cameras.cfg"
                attachments_path = cfg_dir / "attached_objects.cfg"
                self.assertTrue(systems_path.is_file(), f"Missing {systems_path}")
                self.assertTrue(cameras_path.is_file(), f"Missing {cameras_path}")
                self.assertTrue(attachments_path.is_file(), f"Missing {attachments_path}")

                # 1. Verify systems.cfg light coordinates (feet relative to parent Fuselage via light_rel_pos_bu)
                sys_cfg = parse_file(str(systems_path))
                self.assertEqual(len(sys_cfg.lights), 1)
                expected_light_ft = blender_to_msfs(
                    float(light_eval.x - fuselage_eval.x),
                    float(light_eval.y - fuselage_eval.y),
                    float(light_eval.z - fuselage_eval.z),
                    unit_scale=unit_scale,
                )
                _assert_vec3_close(
                    self, sys_cfg.lights[0].coords_msfs_rel_ft, expected_light_ft, tol=1e-3, label="Light feet"
                )

                # 2. Verify cameras.cfg coordinates (meters, (x, z, y) axis swap, evaluated constraint pos)
                cam_cfg = parse_cameras_file(str(cameras_path))
                self.assertEqual(len(cam_cfg.cameras), 1)
                cam_rel_m = vec_bu_to_meters(
                    (
                        float(cam_eval.x - datum_eval.x),
                        float(cam_eval.y - datum_eval.y),
                        float(cam_eval.z - datum_eval.z),
                    ),
                    unit_scale,
                )
                expected_cam_xyz = (cam_rel_m[0], cam_rel_m[2], cam_rel_m[1])
                _assert_vec3_close(
                    self, cam_cfg.cameras[0].initial_xyz_m, expected_cam_xyz, tol=1e-3, label="Camera XYZ (m)"
                )

                # 3. Verify attached_objects.cfg initial coordinates (feet relative to parent Fuselage)
                att_cfg_1 = parse_attachments_file(str(attachments_path))
                self.assertEqual(len(att_cfg_1.attachments), 1)
                self.assertEqual(att_cfg_1.attachments[0].section.lower(), "sim_attachment.0")
                expected_att_ft_1 = blender_to_msfs(
                    float(att_eval.x - fuselage_eval.x),
                    float(att_eval.y - fuselage_eval.y),
                    float(att_eval.z - fuselage_eval.z),
                    unit_scale=unit_scale,
                )
                _assert_vec3_close(
                    self, att_cfg_1.attachments[0].attach_offset_ft, expected_att_ft_1, tol=1e-3, label="Attach1 ft"
                )

                # 4. Move attachment slightly and re-export into the same package directory -> idempotent in-place update
                att_obj.location.x += 30.0
                att_obj.location.z += 20.0
                view_layer.update()
                depsgraph2 = bpy.context.evaluated_depsgraph_get()
                att_eval_2 = att_obj.evaluated_get(depsgraph2).matrix_world.translation
                fuselage_eval_2 = fuselage.evaluated_get(depsgraph2).matrix_world.translation

                ok2, msg2 = MSFSExporter.export_project_package(bpy.context, temp_pkg, asset_name)
                self.assertTrue(ok2, msg2)

                raw_att_text = attachments_path.read_text(encoding="utf-8")
                self.assertNotIn("[sim_attachment.1]", raw_att_text.lower())
                att_cfg_2 = parse_attachments_file(str(attachments_path))
                self.assertEqual(len(att_cfg_2.attachments), 1)
                expected_att_ft_2 = blender_to_msfs(
                    float(att_eval_2.x - fuselage_eval_2.x),
                    float(att_eval_2.y - fuselage_eval_2.y),
                    float(att_eval_2.z - fuselage_eval_2.z),
                    unit_scale=unit_scale,
                )
                _assert_vec3_close(
                    self, att_cfg_2.attachments[0].attach_offset_ft, expected_att_ft_2, tol=1e-3, label="Attach2 ft"
                )

    def test_msfs_gltf_material_patcher_against_real_blender_exporter(self) -> None:
        """Verify real io_scene_gltf2 export + msfs_gltf_patcher preserves explicit STANDARD and injects ASOBO_*."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None or bmesh is None:
                return

            asset_name = "E2E_MatAsset"
            lod0_coll = _ensure_collection(scene, f"{asset_name}_LOD0")

            # Build a mesh with 5 distinct faces, one per material slot (glTF exports only used slots).
            mesh_data = bpy.data.meshes.new(f"{asset_name}_Mesh")
            bm = bmesh.new()
            try:
                for i in range(5):
                    x0 = float(i) * 2.0
                    v0 = bm.verts.new((x0, 0.0, 0.0))
                    v1 = bm.verts.new((x0 + 1.0, 0.0, 0.0))
                    v2 = bm.verts.new((x0 + 1.0, 1.0, 0.0))
                    v3 = bm.verts.new((x0, 1.0, 0.0))
                    face = bm.faces.new((v0, v1, v2, v3))
                    face.material_index = i
                bm.to_mesh(mesh_data)
            finally:
                bm.free()
            mesh_data.update()

            obj = bpy.data.objects.new(f"{asset_name}_Body", mesh_data)
            lod0_coll.objects.link(obj)

            mats = [
                create_or_update_material_preset("Canopy_Glass", "GLASS_TRANSPARENT"),
                create_or_update_material_preset("Warning_Decal", "FLOATING_DECAL", base_color=(0.9, 0.8, 0.1, 0.8)),
                create_or_update_material_preset("Click_Volume", "INVISIBLE_COLLIDER"),
                create_or_update_material_preset(
                    "Beacon_Glow",
                    "EMISSIVE_LIGHT",
                    base_color=(1.0, 0.2, 0.1, 1.0),
                    emission_strength=8.0,
                ),
                create_or_update_material_preset("Cockpit_Glass_Frame_Metal", "PBR_STANDARD"),
            ]
            for mat in mats:
                assert mat is not None
                mesh_data.materials.append(mat)

            with tempfile.TemporaryDirectory(prefix="omnimesh_msfs_gltf_e2e_") as temp_pkg:
                ok, msg = MSFSExporter.export_project_package(bpy.context, temp_pkg, asset_name)
                self.assertTrue(ok, msg)

                gltf_path = Path(temp_pkg, "model", f"{asset_name}_LOD0.gltf")
                self.assertTrue(gltf_path.is_file(), f"Missing exported glTF: {gltf_path}")
                gltf = json.loads(gltf_path.read_text(encoding="utf-8"))

                mats_by_name = {m["name"]: m for m in gltf.get("materials", [])}
                for expected_name in (
                    "Canopy_Glass",
                    "Warning_Decal",
                    "Click_Volume",
                    "Beacon_Glow",
                    "Cockpit_Glass_Frame_Metal",
                ):
                    self.assertIn(expected_name, mats_by_name, f"Missing material in glTF: {list(mats_by_name)}")

                glass = mats_by_name["Canopy_Glass"]
                self.assertEqual(glass.get("alphaMode"), "BLEND")
                self.assertIn("ASOBO_material_windshield", glass.get("extensions", {}))

                decal = mats_by_name["Warning_Decal"]
                self.assertEqual(decal.get("alphaMode"), "BLEND")
                self.assertIn("ASOBO_material_blend_gbuffer", decal.get("extensions", {}))
                self.assertIn("ASOBO_material_draw_order", decal.get("extensions", {}))

                invisible = mats_by_name["Click_Volume"]
                self.assertEqual(invisible.get("alphaMode"), "BLEND")
                self.assertIn("ASOBO_material_invisible", invisible.get("extensions", {}))

                emissive = mats_by_name["Beacon_Glow"]
                self.assertIn("ASOBO_material_day_night_switch", emissive.get("extensions", {}))

                std_mat = mats_by_name["Cockpit_Glass_Frame_Metal"]
                std_asobo = [k for k in std_mat.get("extensions", {}) if k.startswith("ASOBO_")]
                self.assertEqual(std_asobo, [], f"Explicit STANDARD material got ASOBO extensions: {std_asobo}")

                ext_used = gltf.get("extensionsUsed", [])
                self.assertEqual(len(ext_used), len(set(ext_used)), f"Duplicate extensionsUsed entries: {ext_used}")
                for required_ext in (
                    "ASOBO_material_windshield",
                    "ASOBO_material_blend_gbuffer",
                    "ASOBO_material_draw_order",
                    "ASOBO_material_invisible",
                    "ASOBO_material_day_night_switch",
                ):
                    self.assertIn(required_ext, ext_used)

    def test_non_meter_lod_cascade_with_material_reduction(self) -> None:
        """Verify cm scene LOD0-LOD3 cascade produces meter distances, reduced deep mat slots, and finite normals."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None or bmesh is None:
                return

            asset_name = "E2E_Cascade"
            scene.unit_settings.system = "METRIC"
            scene.unit_settings.scale_length = 0.01  # centimeters

            lod0_coll = _ensure_collection(scene, f"{asset_name}_LOD0")
            # Build a 400cm (4.0m) subdivided cube with 1 dominant material + 3 tiny 1cm x 1cm accent quads
            mesh_data = bpy.data.meshes.new(f"{asset_name}_Body_Mesh")
            bm = bmesh.new()
            try:
                bmesh.ops.create_cube(bm, size=400.0)
                bmesh.ops.subdivide_edges(bm, edges=list(bm.edges), cuts=4, use_grid_fill=True)
                for face in bm.faces:
                    face.material_index = 0
                for idx in range(3):
                    ox = -5.0 + float(idx) * 2.0
                    v0 = bm.verts.new((ox, 200.5, 0.0))
                    v1 = bm.verts.new((ox + 1.0, 200.5, 0.0))
                    v2 = bm.verts.new((ox + 1.0, 200.5, 1.0))
                    v3 = bm.verts.new((ox, 200.5, 1.0))
                    accent_face = bm.faces.new((v0, v1, v2, v3))
                    accent_face.material_index = idx + 1
                bm.to_mesh(mesh_data)
            finally:
                bm.free()
            mesh_data.update()

            dom_mat = create_or_update_material_preset("Mat_Dominant", "PBR_STANDARD")
            accent_mats = [create_or_update_material_preset(f"Mat_Accent_{i}", "PBR_STANDARD") for i in range(1, 4)]
            assert dom_mat is not None
            mesh_data.materials.append(dom_mat)
            for mat in accent_mats:
                assert mat is not None
                mesh_data.materials.append(mat)

            body = bpy.data.objects.new(f"{asset_name}_Body", mesh_data)
            lod0_coll.objects.link(body)

            child = _create_box_mesh(
                f"{asset_name}_Child", lod0_coll, size=50.0, subdivisions=1, location=(0.0, 0.0, 0.0)
            )
            assert child.data is not None and isinstance(child.data, bpy.types.Mesh)
            child.data.materials.append(dom_mat)
            for md in (mesh_data, child.data):
                uv_layer = md.uv_layers.new(name="UVMap")
                assert uv_layer is not None
                for poly in md.polygons:
                    for li in poly.loop_indices:
                        co = md.vertices[md.loops[li].vertex_index].co
                        uv_layer.data[li].uv = (float(co.x), float(co.y))
            _parent_keep_transform(child, body)

            props = getattr(scene, "lod_tool", None)
            self.assertIsNotNone(props)
            assert props is not None
            _set_active_asset_name(scene, asset_name)
            _select_only([body, child], body)

            ops = cast("Any", bpy.ops).omnimesh
            self.assertEqual(ops.analyze_and_configure(), {"FINISHED"})
            self.assertGreaterEqual(len(props.lods), 4, "Expected LOD0-LOD3 cascade")

            # Compact reassigned micro-material slots so mat_slots_count reflects reduction
            props.preserve_slot_indexing = False

            # Verify bounding_radius and transition distances are in real meters (not 100x cm)
            self.assertGreater(props.bounding_radius, 1.5)
            self.assertLess(props.bounding_radius, 6.0)
            distances = [float(t.distance_m) for t in props.lods]
            self.assertLess(max(distances), 5000.0, f"Distances look cm-scaled instead of meters: {distances}")
            for i in range(1, len(distances)):
                self.assertGreater(distances[i], distances[i - 1], f"Non-monotonic distances: {distances}")

            lod0_before = snapshot_lod0_state(lod0_coll)
            self.assertEqual(ops.generate_all(), {"FINISHED"})

            # LOD0 remains completely untouched (4 material slots on body + exact state snapshot)
            self.assertEqual(len(body.material_slots), 4)
            self.assertEqual(snapshot_lod0_state(lod0_coll), lod0_before)

            # Deep tiers consolidate material slots below LOD0 count
            deep_reduced = False
            for tier_idx in range(len(props.lods)):
                tier_coll = cast(
                    "bpy.types.Collection | None",
                    bpy.data.collections.get(f"{asset_name}_LOD{tier_idx}"),
                )
                self.assertIsNotNone(tier_coll, f"Missing collection {asset_name}_LOD{tier_idx}")
                if tier_coll is None:
                    continue
                tier_meshes = [o for o in tier_coll.objects if o.type == "MESH"]
                actual_tris = _count_evaluated_tris(tier_meshes)
                self.assertEqual(props.lods[tier_idx].actual_tris, actual_tris)
                assert_collection_mesh_health(self, tier_coll, expect_uvs=True, check_leftover_modifiers=(tier_idx > 0))
                if tier_idx >= 2:
                    body_like = [o for o in tier_meshes if "Body" in o.name]
                    if body_like and len(body_like[0].material_slots) < 4:
                        self.assertLess(props.lods[tier_idx].mat_slots_count, props.lods[0].mat_slots_count)
                        deep_reduced = True
            self.assertTrue(deep_reduced, "Expected LOD2/LOD3 to reduce material slots below LOD0 (4)")

    def test_solo_lod_tier_lifecycle_and_helper_visibility_in_blender(self) -> None:
        """Verify solo toggle, remove_lod_tier, and generate_all unhide LOD0 while preserving hidden helpers."""
        with in_blender_sandbox() as scene:
            if scene is None or bpy is None:
                return

            asset_name = "E2E_Solo"
            lod0_coll = _ensure_collection(scene, f"{asset_name}_LOD0")
            main_obj = _create_box_mesh(f"{asset_name}_Main", lod0_coll, size=2.0, subdivisions=2)
            helper_obj = _create_box_mesh(f"{asset_name}_Helper", lod0_coll, size=0.5)
            helper_obj.hide_viewport = True

            props = getattr(scene, "lod_tool", None)
            self.assertIsNotNone(props)
            assert props is not None
            _set_active_asset_name(scene, asset_name)
            _select_only([main_obj], main_obj)

            ops = cast("Any", bpy.ops).omnimesh
            self.assertEqual(ops.analyze_and_configure(), {"FINISHED"})
            while len(props.lods) > 3:
                props.lods.remove(len(props.lods) - 1)
            self.assertEqual(len(props.lods), 3)
            self.assertEqual(ops.generate_all(), {"FINISHED"})
            self.assertTrue(helper_obj.hide_viewport)

            coll0 = bpy.data.collections.get(f"{asset_name}_LOD0")
            coll1 = bpy.data.collections.get(f"{asset_name}_LOD1")
            coll2 = bpy.data.collections.get(f"{asset_name}_LOD2")
            assert coll0 is not None and coll1 is not None and coll2 is not None
            self.assertFalse(coll0.hide_viewport)
            self.assertTrue(coll1.hide_viewport)
            self.assertTrue(coll2.hide_viewport)
            self.assertTrue(props.lods[0].is_soloed)
            self.assertFalse(any(t.is_soloed for t in props.lods[1:]))

            # 1. Solo LOD1
            self.assertEqual(ops.solo_lod_tier(tier_index=1), {"FINISHED"})
            self.assertFalse(coll1.hide_viewport)
            self.assertTrue(coll0.hide_viewport)
            self.assertTrue(coll2.hide_viewport)
            self.assertTrue(props.lods[1].is_soloed)
            self.assertFalse(props.lods[0].is_soloed)
            self.assertFalse(props.lods[2].is_soloed)
            self.assertTrue(helper_obj.hide_viewport)

            # 2. Toggle solo off
            self.assertEqual(ops.solo_lod_tier(tier_index=1), {"FINISHED"})
            self.assertFalse(coll0.hide_viewport)
            self.assertFalse(coll1.hide_viewport)
            self.assertFalse(coll2.hide_viewport)
            self.assertFalse(any(t.is_soloed for t in props.lods))
            self.assertTrue(helper_obj.hide_viewport)

            # 3. Re-solo LOD1 and remove_lod_tier(tier_index=1)
            self.assertEqual(ops.solo_lod_tier(tier_index=1), {"FINISHED"})
            self.assertTrue(coll0.hide_viewport)
            self.assertEqual(ops.remove_lod_tier(tier_index=1), {"FINISHED"})
            self.assertFalse(coll0.hide_viewport)
            self.assertFalse(any(t.is_soloed for t in props.lods))
            self.assertTrue(helper_obj.hide_viewport)

            # 4. Re-solo remaining tier 1 and regenerate all
            self.assertEqual(ops.solo_lod_tier(tier_index=1), {"FINISHED"})
            self.assertTrue(coll0.hide_viewport)
            self.assertEqual(ops.generate_all(), {"FINISHED"})
            coll1_after = bpy.data.collections.get(f"{asset_name}_LOD1")
            assert coll1_after is not None
            self.assertFalse(coll0.hide_viewport)
            self.assertTrue(coll1_after.hide_viewport)
            self.assertTrue(props.lods[0].is_soloed)
            self.assertFalse(any(t.is_soloed for t in props.lods[1:]))
            self.assertTrue(helper_obj.hide_viewport)
