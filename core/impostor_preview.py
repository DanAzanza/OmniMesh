"""
OmniMesh In-Blender Preview & Test Rig System for Octahedral Impostors.
Blender 5.0+ & 5.2 LTS Compatible.

Constructs native dynamic shader node networks for in-viewport octahedral tile decoding,
camera tracking constraints, and occlusion-free comparison turntables with zero production
transform pollution.
"""

from __future__ import annotations

import logging
import math
import os
from typing import TYPE_CHECKING, Sequence, cast

from .compat import extract_action_fcurves, remove_datablock_safe
from .exceptions import DependencyInjectionError
from .impostor_math import normalize_impostor_grid_size
from .impostor_preview_material import (
    create_octahedral_preview_material,
    safe_load_image,
)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import bpy
    from bpy.types import BlendData
    import mathutils
    from mathutils import Vector
else:
    try:
        import bpy
        import mathutils
        from mathutils import Vector
    except ImportError:
        bpy = None
        mathutils = None
        from .compat import Vector
    BlendData = object  # runtime fallback for type annotations


def _resolve_scene(context: bpy.types.Context | None, blend_data: BlendData) -> bpy.types.Scene | None:
    if context and context.scene:
        return context.scene
    if blend_data is not None and len(blend_data.scenes) > 0:
        return blend_data.scenes[0]
    return None


def _compute_preview_bounds(mesh_objs: Sequence[bpy.types.Object]) -> tuple[Vector, float]:
    """Computes world-space AABB center and bounding sphere radius for preview rig framing."""
    coords: list[Vector] = []
    for obj in mesh_objs:
        mat_w = obj.matrix_world
        try:
            bbox = obj.bound_box
        except AttributeError:
            bbox = ()
        for corner in bbox or ():
            vec = Vector(corner)
            if mat_w is None:
                coords.append(vec)
                continue
            try:
                world_vec = mat_w @ vec
                coords.append(world_vec if isinstance(world_vec.x, (int, float)) else vec)
            except (TypeError, ValueError, AttributeError, RuntimeError):
                coords.append(vec)
    if not coords:
        coords = [Vector((-1.0, -1.0, -1.0)), Vector((1.0, 1.0, 1.0))]

    min_b = Vector((min(c.x for c in coords), min(c.y for c in coords), min(c.z for c in coords)))
    max_b = Vector((max(c.x for c in coords), max(c.y for c in coords), max(c.z for c in coords)))
    center = (min_b + max_b) * 0.5
    radius = max((max_b - min_b).length * 0.5, 0.5)
    return center, radius


def _find_fallback_base_color_path(texture_dir: str, mesh_objs: Sequence[bpy.types.Object]) -> tuple[str, str] | None:
    """Searches object name stems for a matching baked Impostor_BaseColor PNG on disk."""
    for obj in mesh_objs:
        obj_name = obj.name or ""
        for candidate in (obj_name, obj_name.split("_")[0]):
            cand_clean = candidate.split("_LOD")[0].split("_Test")[0]
            alt_base = os.path.join(texture_dir, f"T_{cand_clean}_Impostor_BaseColor.png")
            if os.path.exists(alt_base):
                return cand_clean, alt_base
    return None


def _resolve_preview_texture_paths(
    texture_dir: str,
    base_name: str,
    mesh_objs: Sequence[bpy.types.Object],
) -> tuple[str, str, str, str] | None:
    """Resolves canonical preview atlas paths and matching rig base_name before scene mutation."""
    resolved_base = base_name
    base_color_file = os.path.join(texture_dir, f"T_{resolved_base}_Impostor_BaseColor.png")
    if not os.path.exists(base_color_file):
        fallback = _find_fallback_base_color_path(texture_dir, mesh_objs)
        if fallback is not None:
            resolved_base, base_color_file = fallback

    if not os.path.exists(base_color_file):
        logger.warning("Preview rig could not find BaseColor atlas: %s", base_color_file)
        return None

    normal_file = os.path.join(texture_dir, f"T_{resolved_base}_Impostor_Normal.png")
    orm_file = os.path.join(texture_dir, f"T_{resolved_base}_Impostor_ORM.png")
    return resolved_base, base_color_file, normal_file, orm_file


def _ensure_preview_collection(
    scene: bpy.types.Scene,
    blend_data: BlendData,
    rig_coll_name: str,
) -> bpy.types.Collection | None:
    """Gets or creates the isolated preview rig collection and ensures it is linked to scene."""
    rig_coll = blend_data.collections.get(rig_coll_name)
    if rig_coll is None:
        rig_coll = blend_data.collections.new(rig_coll_name)
    if rig_coll is None:
        return None
    if scene.collection and scene.collection.children is not None:
        existing_names = {c.name for c in scene.collection.children}
        if rig_coll.name not in existing_names:
            scene.collection.children.link(rig_coll)
    return rig_coll


def _ensure_preview_proxy_quad(
    blend_data: BlendData,
    rig_coll: bpy.types.Collection,
    proxy_name: str,
    center: Vector,
    radius: float,
    offset_x: float,
) -> bpy.types.Object | None:
    """Gets or constructs the preview billboard proxy quad with [0, 1]^2 UVs."""
    proxy_obj = blend_data.objects.get(proxy_name)
    if proxy_obj is None:
        mesh_data = blend_data.meshes.new(f"{proxy_name}_Mesh")
        half_size = radius * 1.04
        verts = [
            (-half_size, 0.0, -half_size),
            (half_size, 0.0, -half_size),
            (half_size, 0.0, half_size),
            (-half_size, 0.0, half_size),
        ]
        mesh_data.from_pydata(verts, [], [(0, 1, 2, 3)])
        mesh_data.update()

        uv_layer = mesh_data.uv_layers.new(name="UVMap")
        uv_coords = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
        if uv_layer is not None:
            for loop in mesh_data.loops:
                uv_layer.data[loop.index].uv = uv_coords[loop.vertex_index]

        proxy_obj = blend_data.objects.new(proxy_name, mesh_data)
        rig_coll.objects.link(proxy_obj)

    if proxy_obj is not None:
        proxy_obj.location = Vector((center.x + offset_x, center.y, center.z))
    return proxy_obj


def _ensure_preview_camera_and_tracker(
    blend_data: BlendData,
    rig_coll: bpy.types.Collection,
    base_name: str,
    center: Vector,
    radius: float,
    offset_x: float,
    mode: str,
) -> tuple[bpy.types.Object | None, bpy.types.Object | None, Vector, float]:
    """Gets or creates the preview camera and decoupled tracker empty target."""
    cam_name = f"{base_name}_Preview_Camera"
    cam_obj = blend_data.objects.get(cam_name)
    if cam_obj is None:
        cam_data = blend_data.cameras.new(f"{cam_name}_Data")
        cam_data.lens = 50
        cam_obj = blend_data.objects.new(cam_name, cam_data)
        rig_coll.objects.link(cam_obj)

    cam_dist = radius * 5.6
    cam_x = center.x + (offset_x * 0.5 if mode == "SIDE_BY_SIDE" else 0.0)
    aim_target = Vector((cam_x, center.y, center.z))
    if cam_obj is not None:
        cam_obj.location = Vector((cam_x, center.y - cam_dist, center.z + radius * 0.5))
        dir_cam = aim_target - cam_obj.location
        if mathutils is not None:
            cam_obj.rotation_euler = dir_cam.to_track_quat("-Z", "Y").to_euler()

    target_name = f"{base_name}_Preview_Tracker_Target"
    target_empty = blend_data.objects.get(target_name)
    if target_empty is None:
        target_empty = blend_data.objects.new(target_name, None)
        target_empty.empty_display_type = "PLAIN_AXES"
        target_empty.empty_display_size = 0.2
        rig_coll.objects.link(target_empty)
    if target_empty is not None and cam_obj is not None:
        target_empty.location = cam_obj.location.copy()

    return cam_obj, target_empty, aim_target, cam_dist


def _ensure_preview_sun(
    blend_data: BlendData,
    rig_coll: bpy.types.Collection,
    base_name: str,
    center: Vector,
) -> None:
    """Creates a directional sun light in the preview collection for normal validation."""
    sun_name = f"{base_name}_Preview_Sun"
    if blend_data.objects.get(sun_name) is not None:
        return
    sun_data = cast("bpy.types.SunLight", blend_data.lights.new(name=f"{sun_name}_Data", type="SUN"))
    sun_data.energy = 3.0
    sun_obj = blend_data.objects.new(sun_name, sun_data)
    rig_coll.objects.link(sun_obj)
    sun_obj.location = Vector((center.x + 5.0, center.y - 5.0, center.z + 10.0))
    sun_obj.rotation_euler = (0.7, 0.2, 0.5)


def _apply_turntable_keyframes(
    cam_obj: bpy.types.Object,
    center_vec: Sequence[float] | Vector,
    radius: float,
    height: float,
    num_frames: int,
) -> None:
    """Keyframes a smooth unwrapped Euler circular camera orbit without scene frame stepping."""
    prev_euler = None
    for frame in range(1, num_frames + 1):
        angle = (frame - 1) / float(num_frames) * 2.0 * math.pi
        cam_x = center_vec[0] + radius * math.sin(angle)
        cam_y = center_vec[1] - radius * math.cos(angle)
        cam_z = center_vec[2] + height

        cam_loc = Vector((cam_x, cam_y, cam_z)) if Vector else (cam_x, cam_y, cam_z)
        cam_obj.location = cam_loc

        dir_vec = cast("Vector", center_vec) - cast("Vector", cam_loc)
        if mathutils is not None:
            quat = dir_vec.to_track_quat("-Z", "Y")
            try:
                euler = quat.to_euler("XYZ", prev_euler) if prev_euler is not None else quat.to_euler("XYZ")
            except TypeError:
                euler = quat.to_euler()
            prev_euler = euler
            cam_obj.rotation_euler = euler

        cam_obj.keyframe_insert(data_path="location", frame=frame)
        cam_obj.keyframe_insert(data_path="rotation_euler", frame=frame)


def setup_impostor_tracking(
    proxy_obj: bpy.types.Object | None,
    camera_obj: bpy.types.Object | None = None,
    context: bpy.types.Context | None = None,
    *,
    blend_data: BlendData,
) -> bpy.types.TrackToConstraint | None:
    """
    Configures a TRACK_TO constraint on the proxy quad to orient continuously toward the camera.
    """
    if blend_data is None:
        raise DependencyInjectionError("setup_impostor_tracking requires an explicit blend_data instance.")
    if not bpy or not proxy_obj or proxy_obj.constraints is None:
        return None

    sc = _resolve_scene(context, blend_data)
    cam = camera_obj or (sc.camera if sc else None)
    if not cam:
        return None

    existing = next(
        (c for c in proxy_obj.constraints if c.name == "OmniMesh_Preview_Track"),
        None,
    ) or next((c for c in proxy_obj.constraints if c.type == "TRACK_TO"), None)
    track_c = cast(
        "bpy.types.TrackToConstraint",
        existing or proxy_obj.constraints.new(type="TRACK_TO"),
    )

    track_c.name = "OmniMesh_Preview_Track"
    track_c.target = cam
    track_c.track_axis = "TRACK_NEGATIVE_Y"
    track_c.up_axis = "UP_Z"
    return track_c


def _set_action_linear_interpolation(action: object) -> None:
    """Sets LINEAR keyframe interpolation across all F-Curves in an action (legacy or Blender 5.x slotted)."""
    for fcurve in extract_action_fcurves(action):
        for kp in fcurve.keyframe_points or ():
            kp.interpolation = "LINEAR"


def setup_preview_turntable(
    cam_obj: bpy.types.Object | None,
    target_center: Sequence[float] | Vector,
    radius: float,
    height: float,
    num_frames: int = 72,
    context: bpy.types.Context | None = None,
    *,
    blend_data: BlendData,
) -> bool:
    """
    Keyframes an elevated circular camera orbit around target_center over frames 1..num_frames.
    Dynamically updates the world-space view ray on every frame so the shader samples matching
    octahedral tiles while preventing lateral occlusion and preserving production transforms.
    """
    if blend_data is None:
        raise DependencyInjectionError("setup_preview_turntable requires an explicit blend_data instance.")
    if num_frames < 1:
        raise ValueError(f"num_frames must be >= 1, got {num_frames}.")
    if not bpy or not cam_obj:
        return False

    scene = _resolve_scene(context, blend_data)
    if not scene:
        return False

    orig_start, orig_end, orig_current = scene.frame_start, scene.frame_end, scene.frame_current
    completed = False
    try:
        scene.frame_start, scene.frame_end = 1, num_frames

        old_action = cam_obj.animation_data.action if cam_obj.animation_data else None
        if cam_obj.animation_data:
            cam_obj.animation_data_clear()
        if old_action is not None and isinstance(old_action.users, (int, float)) and old_action.users == 0:
            if blend_data.actions is not None:
                remove_datablock_safe(blend_data.actions, old_action, label="replaced preview turntable action")

        center_vec = Vector((target_center[0], target_center[1], target_center[2])) if Vector else target_center
        _apply_turntable_keyframes(cam_obj, center_vec, radius, height, num_frames)

        action = cam_obj.animation_data.action if cam_obj.animation_data else None
        if action is not None:
            _set_action_linear_interpolation(action)

        scene.frame_set(1)
        completed = True
    finally:
        if not completed:
            scene.frame_start, scene.frame_end = orig_start, orig_end
            scene.frame_set(orig_current)
    return True


def _assign_preview_material_to_proxy(
    proxy_obj: bpy.types.Object,
    rig_base_name: str,
    base_color_file: str,
    normal_file: str,
    orm_file: str,
    grid_size: int,
    target_engine: str,
    impostor_mode: str,
    blend_data: BlendData,
) -> str:
    """Creates and assigns the dynamic octahedral preview material to the proxy quad."""
    mat_name = f"M_{rig_base_name}_Octahedral_Preview"
    preview_mat = create_octahedral_preview_material(
        mat_name=mat_name,
        base_color_path=base_color_file,
        normal_path=normal_file if os.path.exists(normal_file) else None,
        orm_path=orm_file if os.path.exists(orm_file) else None,
        grid_size=normalize_impostor_grid_size(grid_size),
        target_engine=target_engine,
        mode=impostor_mode,
        blend_data=blend_data,
    )
    if preview_mat is not None:
        proxy_data = cast("bpy.types.Mesh", proxy_obj.data)
        proxy_data.materials.clear()
        proxy_data.materials.append(preview_mat)
    return mat_name


def _setup_preview_camera_and_lighting(
    context: bpy.types.Context | None,
    blend_data: BlendData,
    scene: bpy.types.Scene,
    rig_coll: bpy.types.Collection,
    proxy_obj: bpy.types.Object,
    rig_base_name: str,
    center: Vector,
    radius: float,
    offset_x: float,
    mode: str,
    create_turntable: bool,
    num_frames: int,
) -> bpy.types.Object | None:
    cam_obj, target_empty, aim_target, cam_dist = _ensure_preview_camera_and_tracker(
        blend_data, rig_coll, rig_base_name, center, radius, offset_x, mode
    )
    if cam_obj is None:
        return None
    setup_impostor_tracking(proxy_obj, target_empty, context=context, blend_data=blend_data)
    _ensure_preview_sun(blend_data, rig_coll, rig_base_name, center)
    if create_turntable:
        setup_preview_turntable(
            cam_obj=cam_obj,
            target_center=aim_target,
            radius=cam_dist,
            height=radius * 2.2,
            num_frames=num_frames,
            context=context,
            blend_data=blend_data,
        )
    scene.camera = cam_obj
    return cam_obj


def _setup_preview_rig_proxy(
    scene: bpy.types.Scene,
    blend_data: BlendData,
    mesh_objs: list[bpy.types.Object],
    rig_base_name: str,
    mode: str,
) -> tuple[bpy.types.Collection, str, bpy.types.Object, str, Vector, float, float] | None:
    rig_coll_name = f"{rig_base_name}_Preview_Rig"
    rig_coll = _ensure_preview_collection(scene, blend_data, rig_coll_name)
    if rig_coll is None:
        return None
    center, radius = _compute_preview_bounds(mesh_objs)
    offset_x = radius * 2.8 if mode == "SIDE_BY_SIDE" else 0.0
    proxy_name = f"{rig_base_name}_Preview_Impostor"
    proxy_obj = _ensure_preview_proxy_quad(blend_data, rig_coll, proxy_name, center, radius, offset_x)
    if proxy_obj is None:
        return None
    return rig_coll, rig_coll_name, proxy_obj, proxy_name, center, radius, offset_x


def setup_impostor_preview_rig(
    context: bpy.types.Context | None,
    mesh_objs: list[bpy.types.Object],
    base_name: str,
    texture_dir: str,
    mode: str = "SIDE_BY_SIDE",
    num_frames: int = 72,
    target_engine: str = "UE5",
    create_turntable: bool = False,
    grid_size: int = 8,
    impostor_mode: str = "OCTAHEDRAL_HEMI",
    *,
    blend_data: BlendData,
) -> dict[str, str]:
    """
    Constructs an isolated, complete In-Blender preview test rig for Octahedral Impostors.
    Places all temporary objects in a dedicated '{base_name}_Preview_Rig' collection.
    Never alters the production transforms of mesh_objs.
    """
    if blend_data is None:
        raise DependencyInjectionError("setup_impostor_preview_rig requires an explicit blend_data instance.")
    if not bpy:
        return {}
    scene = _resolve_scene(context, blend_data)
    resolved_textures = _resolve_preview_texture_paths(texture_dir, base_name, mesh_objs) if scene else None
    if not scene or resolved_textures is None:
        return {}
    rig_base_name, base_color_file, normal_file, orm_file = resolved_textures
    rig_setup = _setup_preview_rig_proxy(scene, blend_data, mesh_objs, rig_base_name, mode)
    if rig_setup is None:
        return {}
    rig_coll, rig_coll_name, proxy_obj, proxy_name, center, radius, offset_x = rig_setup
    mat_name = _assign_preview_material_to_proxy(
        proxy_obj,
        rig_base_name,
        base_color_file,
        normal_file,
        orm_file,
        grid_size,
        target_engine,
        impostor_mode,
        blend_data,
    )
    cam_obj = _setup_preview_camera_and_lighting(
        context,
        blend_data,
        scene,
        rig_coll,
        proxy_obj,
        rig_base_name,
        center,
        radius,
        offset_x,
        mode,
        create_turntable,
        num_frames,
    )
    if cam_obj is None:
        return {}
    return {
        "collection": rig_coll_name,
        "proxy_object": proxy_name,
        "camera_object": cam_obj.name,
        "material": mat_name,
    }


def _remove_orphan_datablock(effective_bdata: BlendData, obj_data: object) -> bool:
    """Removes an orphaned mesh, camera, or light datablock from ``effective_bdata``."""
    for collection, label in (
        (effective_bdata.meshes, "orphan preview mesh"),
        (effective_bdata.cameras, "orphan preview camera"),
        (effective_bdata.lights, "orphan preview light"),
    ):
        if collection is not None and obj_data in collection.values():
            return remove_datablock_safe(collection, obj_data, label=label)
    return False


def _remove_preview_object(blend_data: BlendData, obj: bpy.types.Object) -> None:
    """Unlinks and removes a single preview rig object and its orphaned action/datablock."""
    action = obj.animation_data.action if obj.animation_data else None
    if obj.animation_data:
        obj.animation_data_clear()
    if action is not None and isinstance(action.users, (int, float)) and action.users == 0:
        if blend_data.actions is not None:
            remove_datablock_safe(blend_data.actions, action, label="orphan preview action")

    obj_data = obj.data
    try:
        blend_data.objects.remove(obj, do_unlink=True)
    except (TypeError, RuntimeError):
        blend_data.objects.remove(obj)

    users = obj_data.users if obj_data else 1
    if obj_data is not None and isinstance(users, (int, float)) and users == 0:
        _remove_orphan_datablock(blend_data, obj_data)


def teardown_impostor_preview_rig(
    context: bpy.types.Context | None,
    base_name: str,
    *,
    blend_data: BlendData,
) -> bool:
    """
    Cleanly destroys all preview rig elements and removes the '{base_name}_Preview_Rig' collection.
    Restores active camera when it was the preview camera and removes orphaned datablocks/actions.
    """
    if blend_data is None:
        raise DependencyInjectionError("teardown_impostor_preview_rig requires an explicit blend_data instance.")
    if not bpy:
        return False

    rig_coll_name = f"{base_name}_Preview_Rig"
    rig_coll = blend_data.collections.get(rig_coll_name)
    if not rig_coll:
        return False

    scene = _resolve_scene(context, blend_data)
    was_preview_cam = bool(scene and scene.camera and scene.camera.name == f"{base_name}_Preview_Camera")

    for obj in list(rig_coll.objects):
        _remove_preview_object(blend_data, obj)

    blend_data.collections.remove(rig_coll)

    mats = blend_data.materials
    if mats:
        mat = mats.get(f"M_{base_name}_Octahedral_Preview")
        if mat:
            mats.remove(mat)

    if was_preview_cam and scene is not None:
        scene.camera = next((o for o in scene.objects if o.type == "CAMERA"), None)

    return True


__all__ = [
    "create_octahedral_preview_material",
    "safe_load_image",
    "setup_impostor_preview_rig",
    "setup_impostor_tracking",
    "setup_preview_turntable",
    "teardown_impostor_preview_rig",
]
