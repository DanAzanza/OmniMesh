"""
OmniMesh Multi-Engine Interaction Volumes & Clickspot Subsystem.
Spawns non-blocking trigger geometry (Box, Sphere, Cylinder) into isolated
collection {AssetName}_Interactions under {AssetName}_Config, with multi-engine
export tags for MSFS MouseRects, Unreal Engine Overlap Triggers, and Unity MeshTriggers.
"""

from __future__ import annotations

from collections.abc import Sequence
import logging
import math
import re
from typing import TYPE_CHECKING

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import bmesh
    import bpy
    from bpy.types import BlendData
    from mathutils import Matrix
else:
    try:
        import bmesh
        import bpy
        from bpy.types import BlendData
        from mathutils import Matrix
    except ImportError:
        bpy = None
        BlendData = object
        bmesh = None
        Matrix = None

from .compat import invert_matrix_or_none, run_cleanup_step
from .exceptions import DependencyInjectionError
from .hierarchy import get_or_create_engine_import_collection
from .material_presets import create_or_update_material_preset

_VALID_SHAPES: frozenset[str] = frozenset({"BOX", "SPHERE", "CYLINDER"})


def get_engine_interaction_name(asset_name: str, role: str, name: str, engine: str = "GENERIC") -> str:
    """Computes engine-specific object identifiers preserving non-blocking trigger semantics."""
    clean_role = str(role).strip().upper() or "TRIGGER"
    clean_name = str(name).strip() or "Clickspot"
    eng_upper = str(engine).strip().upper()

    if "MSFS" in eng_upper:
        return f"Collision_{clean_role}_{clean_name}"
    tokens = re.split(r"[^A-Z0-9]+", eng_upper)
    if "UNREAL" in eng_upper or any(tok == "UE" or (tok.startswith("UE") and tok[2:].isdigit()) for tok in tokens):
        return f"INTERACT_{clean_role}_{clean_name}"
    if "UNITY" in eng_upper:
        return f"TRIGGER_{clean_role}_{clean_name}"
    return f"{asset_name}_{clean_role}_{clean_name}"


def _validate_interaction_size(size: Sequence[float]) -> tuple[float, float, float]:
    """Validates a 3-axis positive finite size sequence for interaction volumes."""
    if isinstance(size, (str, bytes)) or len(size) != 3:
        raise ValueError(f"Interaction volume size must have 3 components (x, y, z), got {size!r}")
    dims: list[float] = []
    for axis in size:
        if isinstance(axis, bool):
            raise ValueError(f"Interaction volume size components must be numeric, got {axis!r}")
        val = float(axis)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"Interaction volume size components must be finite and > 0, got {size!r}")
        dims.append(val)
    return (dims[0], dims[1], dims[2])


def _build_interaction_bmesh(mesh_data: bpy.types.Mesh, shape_upper: str, sx: float, sy: float, sz: float) -> None:
    """Populates mesh_data with primitive wire geometry for BOX, SPHERE, or CYLINDER."""
    if not bmesh:
        return
    bm = bmesh.new()
    try:
        if shape_upper == "SPHERE":
            bmesh.ops.create_uvsphere(bm, u_segments=12, v_segments=8, radius=0.5 * max(sx, sy, sz))
        elif shape_upper == "CYLINDER":
            radius = 0.5 * max(sx, sy)
            bmesh.ops.create_cone(
                bm,
                cap_ends=True,
                cap_tris=False,
                segments=12,
                radius1=radius,
                radius2=radius,
                depth=sz,
            )
        else:
            bmesh.ops.create_cube(bm, size=1.0)
            bmesh.ops.scale(bm, vec=(sx, sy, sz), verts=list(bm.verts))
        bm.to_mesh(mesh_data)
    finally:
        bm.free()


def _parent_interaction_volume(obj: bpy.types.Object, parent_obj: bpy.types.Object) -> None:
    """Aligns obj to parent_obj's world transform and sets parent with inverse compensation."""
    if Matrix is not None and isinstance(parent_obj.matrix_world, Matrix):
        obj.location = parent_obj.matrix_world.translation.copy()
        obj.rotation_euler = parent_obj.matrix_world.to_euler()
    else:
        obj.location = parent_obj.location
        obj.rotation_euler = parent_obj.rotation_euler
    obj.parent = parent_obj
    if Matrix is not None:
        inv = invert_matrix_or_none(parent_obj.matrix_world)
        if inv is not None:
            obj.matrix_parent_inverse = inv


def _cleanup_failed_interaction(
    bdata_objs: bpy.types.BlendDataObjects,
    bdata_meshes: bpy.types.BlendDataMeshes,
    obj: bpy.types.Object | None,
    mesh_data: bpy.types.Mesh | None,
) -> None:
    """Rolls back partially created interaction object and mesh datablock on failure."""
    warnings: list[str] = []
    if obj is not None:
        run_cleanup_step(warnings, "remove_interaction_obj", lambda: bdata_objs.remove(obj, do_unlink=True))
    if mesh_data is not None:
        run_cleanup_step(warnings, "remove_interaction_mesh", lambda: bdata_meshes.remove(mesh_data))
    for warn in warnings:
        logger.warning("Interaction volume rollback warning: %s", warn)


def _tag_and_link_interaction_volume(
    context: bpy.types.Context | None,
    obj: bpy.types.Object,
    clean_asset: str,
    clean_name: str,
    role_upper: str,
    shape_upper: str,
    blend_data: BlendData,
) -> None:
    """Applies multi-engine metadata properties and links obj into {AssetName}_Interactions."""
    obj["_omnimesh_role"] = "INTERACTION_VOLUME"
    obj["_omnimesh_interaction_role"] = role_upper
    obj["_omnimesh_interaction_shape"] = shape_upper
    obj["_is_trigger"] = True
    obj["msfs_interaction_name"] = get_engine_interaction_name(clean_asset, role_upper, clean_name, "MSFS")
    obj["ue5_trigger_name"] = get_engine_interaction_name(clean_asset, role_upper, clean_name, "UNREAL")
    obj["unity_is_trigger"] = True

    interact_col = get_or_create_engine_import_collection(context, clean_asset, "INTERACTIONS", blend_data=blend_data)
    if interact_col:
        interact_col.objects.link(obj)
    elif context and context.scene and context.scene.collection:
        context.scene.collection.objects.link(obj)


def create_interaction_volume(
    context: bpy.types.Context | None,
    asset_name: str,
    name: str = "Clickspot",
    shape: str = "BOX",
    role: str = "BUTTON",
    size: Sequence[float] = (0.08, 0.08, 0.08),
    parent_obj: bpy.types.Object | None = None,
    *,
    blend_data: BlendData,
) -> bpy.types.Object | None:
    """Spawns a non-blocking interaction trigger volume (BOX, SPHERE, CYLINDER) into {AssetName}_Interactions."""
    if blend_data is None:
        raise DependencyInjectionError("create_interaction_volume requires explicit blend_data injection.")
    sx, sy, sz = _validate_interaction_size(size)
    if not bpy:
        return None

    bdata_meshes = blend_data.meshes
    bdata_objs = blend_data.objects
    if bdata_meshes is None or bdata_objs is None:
        return None

    clean_asset = str(asset_name).strip() or "Asset"
    clean_name = str(name).strip() or "Clickspot"
    raw_shape = str(shape).strip().upper()
    shape_upper = raw_shape if raw_shape in _VALID_SHAPES else "BOX"
    role_upper = str(role).strip().upper() or "BUTTON"
    obj_name = f"{clean_asset}_{role_upper}_{clean_name}"

    mesh_data: bpy.types.Mesh | None = bdata_meshes.new(name=f"{obj_name}_Mesh")
    obj: bpy.types.Object | None = None
    try:
        if mesh_data is None:
            raise RuntimeError(f"Failed allocating mesh datablock '{obj_name}_Mesh'.")
        _build_interaction_bmesh(mesh_data, shape_upper, sx, sy, sz)
        obj = bdata_objs.new(obj_name, mesh_data)
        obj.display_type = "WIRE"
        obj.show_wire = True

        invis_mat = create_or_update_material_preset(
            material_name="Mat_OmniMesh_Invisible_Trigger",
            preset_type="INVISIBLE_COLLIDER",
            blend_data=blend_data,
        )
        if invis_mat:
            mesh_data.materials.append(invis_mat)

        _tag_and_link_interaction_volume(context, obj, clean_asset, clean_name, role_upper, shape_upper, blend_data)
        if parent_obj is not None:
            _parent_interaction_volume(obj, parent_obj)
    except (RuntimeError, ValueError, TypeError, AttributeError, ReferenceError, OSError):
        _cleanup_failed_interaction(bdata_objs, bdata_meshes, obj, mesh_data)
        raise

    logger.info("Created interaction volume '%s' (Role: %s, Shape: %s)", obj.name, role_upper, shape_upper)
    return obj
