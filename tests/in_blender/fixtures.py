"""
Synthetic Mockup Mesh & Armature Fixtures and Scene Sandbox for In-Blender Testing.
"""

from __future__ import annotations

import contextlib
import logging
from typing import TYPE_CHECKING, Any, Generator, cast

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import bmesh
    import bpy
    import mathutils
else:
    try:
        import bmesh
        import bpy
        import mathutils
    except ImportError:
        bpy = None
        bmesh = None
        mathutils = None

try:
    from core.simulator import LODSimulatorEngine
except (ImportError, ValueError):
    from ...core.simulator import LODSimulatorEngine


def _collect_custom_preset_files() -> set[str]:
    """Find all custom JSON preset files across all categories."""
    found: set[str] = set()
    try:
        from core.config_presets import ConfigPresetManager
        from core.engine_import_presets import EngineImportPresetManager
        from core.lod_presets import LODPresetManager
        from core.pbr_presets import PBRExportPresetManager, PBRImportPresetManager
    except (ImportError, ValueError):
        from ...core.config_presets import ConfigPresetManager
        from ...core.engine_import_presets import EngineImportPresetManager
        from ...core.lod_presets import LODPresetManager
        from ...core.pbr_presets import PBRExportPresetManager, PBRImportPresetManager

    for mgr in (
        PBRImportPresetManager,
        PBRExportPresetManager,
        EngineImportPresetManager,
        ConfigPresetManager,
        LODPresetManager,
    ):
        with contextlib.suppress(Exception):
            user_dir = mgr.get_user_dir()
            if user_dir.is_dir():
                found.update(str(p.resolve()) for p in user_dir.glob("*.json") if p.is_file())
    return found


@contextlib.contextmanager
def in_blender_sandbox() -> Generator[bpy.types.Scene | None, None, None]:
    """Isolate in-blender test execution within a transient Blender scene.

    Protects developer workspace/artwork in live MCP sessions from deletion.
    """
    if not bpy:
        yield None
        return

    win = getattr(bpy.context, "window", None)
    orig_scene = win.scene if win is not None else bpy.context.scene
    test_scene = bpy.data.scenes.new("OmniMesh_Test_Sandbox")

    if win is not None:
        win.scene = test_scene
    elif orig_scene is not None:
        for default_name in ("Cube", "Camera", "Light"):
            default_obj = orig_scene.objects.get(default_name)
            if default_obj is not None:
                bpy.data.objects.remove(default_obj, do_unlink=True)

    # Reset add-on scene props
    scene_props = getattr(test_scene, "lod_tool", None)
    if scene_props:
        scene_props.lods.clear()
        scene_props.is_configured = False
        with contextlib.suppress(Exception):
            scene_props.active_asset = "AUTO"
            scene_props.export_base_name = ""
    if win is None and orig_scene is not None:
        orig_props = getattr(orig_scene, "lod_tool", None)
        if orig_props:
            orig_props.lods.clear()
            orig_props.is_configured = False
            with contextlib.suppress(Exception):
                orig_props.active_asset = "AUTO"
                orig_props.export_base_name = ""

    initial_preset_files = _collect_custom_preset_files()
    try:
        yield test_scene
    finally:
        # Purge any transient custom preset files generated during the test
        current_presets = _collect_custom_preset_files()
        for leaked_path_str in current_presets - initial_preset_files:
            try:
                import os

                if os.path.isfile(leaked_path_str):
                    os.remove(leaked_path_str)
            except Exception as exc:
                logger.debug("Failed removing leaked preset '%s': %s", leaked_path_str, exc)

        # Restore active workspace scene first
        if win is not None and orig_scene is not None:
            win.scene = orig_scene

        # Clear global simulator engine class state (prevent dead RNA Object pointers)
        try:
            LODSimulatorEngine._tracked_assets.clear()
        except Exception as exc:
            logger.debug("Failed clearing simulator state: %s", exc)

        # Purge test scene datablocks (and headless fallback scene objects)
        scenes_to_purge = [test_scene]
        if win is None and orig_scene is not None and orig_scene != test_scene:
            scenes_to_purge.append(orig_scene)

        for scn in scenes_to_purge:
            for obj in list(scn.objects):
                mesh_data = obj.data
                bpy.data.objects.remove(obj, do_unlink=True)
                if isinstance(mesh_data, bpy.types.Mesh) and getattr(mesh_data, "users", 0) == 0:
                    bpy.data.meshes.remove(mesh_data, do_unlink=True)

            for coll in list(scn.collection.children):
                for sub_obj in list(getattr(coll, "all_objects", coll.objects)):
                    with contextlib.suppress(Exception):
                        bpy.data.objects.remove(sub_obj, do_unlink=True)
                bpy.data.collections.remove(coll)

        for coll in list(bpy.data.collections):
            if getattr(coll, "name", "") not in {"Collection", "Scene Collection"}:
                for sub_obj in list(getattr(coll, "all_objects", coll.objects)):
                    with contextlib.suppress(Exception):
                        bpy.data.objects.remove(sub_obj, do_unlink=True)
                with contextlib.suppress(Exception):
                    bpy.data.collections.remove(coll)

        bpy.data.scenes.remove(test_scene, do_unlink=True)

        if hasattr(bpy.data, "orphans_purge"):
            try:
                bpy.data.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
            except Exception as exc:
                logger.debug("Orphans purge exception: %s", exc)


def create_dirty_mesh(name: str = "SM_DirtyMesh") -> bpy.types.Object:
    """Generate a synthetic test mesh with 4 specific defects:
    1. Unapplied scale (0.01, 0.01, 0.01)
    2. 2 loose vertices in space
    3. 1 degenerate zero-area triangle
    4. 1 non-manifold bowtie pinch point
    """
    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    bm = bmesh.new()

    # 1. Base Cube
    bmesh.ops.create_cube(bm, size=2.0)

    # 2. Loose Vertices (2 floating vertices)
    bm.verts.new((5.0, 5.0, 5.0))
    bm.verts.new((6.0, 6.0, 6.0))

    # 3. Degenerate Zero-Area Triangle (3 coincident vertices)
    v_deg1 = bm.verts.new((0.0, 0.0, 10.0))
    v_deg2 = bm.verts.new((0.0, 0.0, 10.0))
    v_deg3 = bm.verts.new((0.0, 0.0, 10.0))
    bm.faces.new((v_deg1, v_deg2, v_deg3))

    # 4. Bowtie Non-Manifold Pinch Point (2 triangles sharing only 1 vertex)
    v_center = bm.verts.new((10.0, 0.0, 0.0))
    v_l1 = bm.verts.new((9.0, 1.0, 0.0))
    v_l2 = bm.verts.new((9.0, -1.0, 0.0))
    v_r1 = bm.verts.new((11.0, 1.0, 0.0))
    v_r2 = bm.verts.new((11.0, -1.0, 0.0))
    bm.faces.new((v_center, v_l1, v_l2))
    bm.faces.new((v_center, v_r1, v_r2))

    bm.to_mesh(mesh)
    bm.free()
    mesh.update()

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)

    # Apply unapplied scale
    obj.scale = (0.01, 0.01, 0.01)

    # Assign a dummy material
    mat = bpy.data.materials.new(name=f"M_{name}")
    mesh.materials.append(mat)

    return obj


def create_skinned_mesh(name: str = "SM_SkinnedMesh") -> tuple[bpy.types.Object, bpy.types.Object]:
    """Generate a synthetic skinned cylinder rigged to a 6-bone Armature.
    Each vertex is assigned 6 bone weights to test max influence clamping and pruning.
    """
    # 1. Create Armature
    arm_data = bpy.data.armatures.new(f"{name}_Armature")
    arm_obj = bpy.data.objects.new(f"{name}_Rig", arm_data)
    bpy.context.scene.collection.objects.link(arm_obj)

    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    edit_bones = arm_data.edit_bones
    bone_names = []
    parent_bone = None

    for b_idx in range(6):
        b_name = f"Bone_{b_idx}"
        bone_names.append(b_name)
        b = edit_bones.new(b_name)
        b.head = (0.0, 0.0, b_idx * 0.5)
        b.tail = (0.0, 0.0, (b_idx + 1) * 0.5)
        if parent_bone:
            b.parent = parent_bone
        parent_bone = b

    bpy.ops.object.mode_set(mode="OBJECT")

    # 2. Create Cylinder Mesh
    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=8,
        radius1=0.5,
        radius2=0.5,
        depth=3.0,
    )
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()

    mesh_obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(mesh_obj)

    # 3. Add Armature Modifier and Parent
    mesh_obj.parent = arm_obj
    mod = mesh_obj.modifiers.new(name="Armature", type="ARMATURE")
    cast(Any, mod).object = arm_obj

    # 4. Assign 6 Bone Weights per Vertex
    for b_name in bone_names:
        vg = mesh_obj.vertex_groups.new(name=b_name)
        weight_val = 1.0 / 6.0
        vert_indices = list(range(len(mesh.vertices)))
        vg.add(vert_indices, weight_val, "REPLACE")

    # 5. Add Shape Keys (Basis + Smile)
    mesh_obj.shape_key_add(name="Basis", from_mix=False)
    sk = mesh_obj.shape_key_add(name="Key_Smile", from_mix=False)
    # Deform key vertex slightly
    sk_data: Any = getattr(sk, "data", [])
    if len(sk_data) > 0:
        sk_data[0].co.z += 0.2

    mat = bpy.data.materials.new(name=f"M_{name}")
    mesh.materials.append(mat)

    return mesh_obj, arm_obj


def create_hierarchy_fixture(base_name: str = "SM_CompoundProp") -> list[bpy.types.Object]:
    """Generate 2 submesh objects in the active scene collection to test multi-mesh LOD wrapping."""
    body_mesh = bpy.data.meshes.new(f"{base_name}_Body_Mesh")
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.5)
    bm.to_mesh(body_mesh)
    bm.free()
    body_obj = bpy.data.objects.new(f"{base_name}_Body", body_mesh)
    bpy.context.scene.collection.objects.link(body_obj)

    lid_mesh = bpy.data.meshes.new(f"{base_name}_Lid_Mesh")
    bm2 = bmesh.new()
    bmesh.ops.create_uvsphere(bm2, u_segments=12, v_segments=8, radius=0.8)
    bm2.to_mesh(lid_mesh)
    bm2.free()
    lid_obj = bpy.data.objects.new(f"{base_name}_Lid", lid_mesh)
    lid_obj.location = (0.0, 0.0, 1.2)
    bpy.context.scene.collection.objects.link(lid_obj)

    mat = bpy.data.materials.new(name=f"M_{base_name}")
    body_mesh.materials.append(mat)
    lid_mesh.materials.append(mat)

    return [body_obj, lid_obj]


def build_qa_hardsurface_fixture() -> tuple[str, list[bpy.types.Object], int]:
    """Build the deterministic hard-surface Visual QA fixture with occluded inner shell and thin antenna."""
    try:
        from core.material_presets import create_or_update_material_preset
    except (ImportError, ValueError):
        from ...core.material_presets import create_or_update_material_preset

    asset_name = "QA_HardSurface"
    scene = bpy.context.scene
    assert scene is not None
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    coll = bpy.data.collections.new(f"{asset_name}_LOD0")
    scene.collection.children.link(coll)
    dom_mat = create_or_update_material_preset("QA_Dominant_Hull", "PBR_STANDARD", base_color=(0.35, 0.42, 0.50, 1.0))
    accent_mats = [
        create_or_update_material_preset(f"QA_Accent_{i + 1}", "PBR_STANDARD", base_color=col)
        for i, col in enumerate(((0.90, 0.20, 0.15, 1.0), (0.95, 0.75, 0.10, 1.0), (0.15, 0.80, 0.35, 1.0)))
    ]
    mesh = bpy.data.meshes.new(f"{asset_name}_Mesh")
    bm = bmesh.new()
    try:
        bmesh.ops.create_cube(bm, size=2.0)
        bmesh.ops.subdivide_edges(bm, edges=list(bm.edges), cuts=4, use_grid_fill=True)
        for face in bm.faces:
            face.material_index = 0
        inner = bmesh.ops.create_cube(bm, size=0.6)
        for face in {f for v in inner["verts"] for f in v.link_faces}:
            face.material_index = 0
        ant = bmesh.ops.create_cone(
            bm,
            cap_ends=True,
            cap_tris=False,
            segments=8,
            radius1=0.04,
            radius2=0.025,
            depth=1.1,
            matrix=mathutils.Matrix.Translation((0.0, 0.0, 1.55)),
        )
        for face in {f for v in ant["verts"] for f in v.link_faces}:
            face.material_index = 0
        for idx in range(3):
            ox = -0.10 + float(idx) * 0.08
            verts = [
                bm.verts.new((ox, 1.005, 0.0)),
                bm.verts.new((ox + 0.02, 1.005, 0.0)),
                bm.verts.new((ox + 0.02, 1.005, 0.02)),
                bm.verts.new((ox, 1.005, 0.02)),
            ]
            bm.faces.new(verts).material_index = idx + 1
        bm.to_mesh(mesh)
    finally:
        bm.free()
    uv_layer = mesh.uv_layers.new(name="UVMap")
    assert uv_layer is not None
    for poly in mesh.polygons:
        for li in poly.loop_indices:
            co = mesh.vertices[mesh.loops[li].vertex_index].co
            uv_layer.data[li].uv = (float(co.x), float(co.y))
    mesh.update()
    assert dom_mat is not None
    mesh.materials.append(dom_mat)
    for mat in accent_mats:
        assert mat is not None
        mesh.materials.append(mat)
    obj = bpy.data.objects.new(f"{asset_name}_Body", mesh)
    coll.objects.link(obj)
    if bpy.context.view_layer is not None:
        for existing in bpy.data.objects:
            existing.select_set(False)
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        bpy.context.view_layer.update()
    return asset_name, [obj], 3
