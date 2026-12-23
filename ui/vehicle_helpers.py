"""Shared helpers for MSFS vehicle config UI operators (paths, datum lookup, depsgraph, transforms)."""

from __future__ import annotations

from collections.abc import Iterator
import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import bpy
else:
    try:
        import bpy
    except ImportError:
        bpy = None

try:
    from ..exporters._msfs_cfg_helpers import read_obj_euler_xyz, relative_pos_bu
    from .utils import resolve_ui_path
except (ImportError, ValueError):
    from exporters._msfs_cfg_helpers import read_obj_euler_xyz, relative_pos_bu
    from ui.utils import resolve_ui_path

logger = logging.getLogger(__name__)

DATUM_POINT_ID = "WEIGHT_AND_BALANCE:reference_datum_position"


def get_lod_tool_props(context: Any) -> Any | None:
    """Returns context.scene.lod_tool when available, else None."""
    scene = getattr(context, "scene", None) if context is not None else None
    return getattr(scene, "lod_tool", None) if scene is not None else None


def resolve_cfg_filepath(raw_path: str, fallback_path: str, context: Any) -> str:
    """Resolves a relative (``//``) or absolute CFG path from raw_path or fallback_path."""
    candidate = (raw_path or "").strip() or (fallback_path or "").strip()
    if not candidate:
        return ""
    return resolve_ui_path(candidate, context)


def acquire_updated_depsgraph(context: Any) -> Any | None:
    """Updates view_layer safely when present and returns the evaluated depsgraph."""
    if context is None:
        return None
    vl = getattr(context, "view_layer", None)
    if vl is not None and hasattr(vl, "update"):
        try:
            vl.update()
        except (AttributeError, RuntimeError) as exc:
            logger.debug("View layer update skipped: %s", exc)
    getter = getattr(context, "evaluated_depsgraph_get", None)
    return getter() if callable(getter) else None


def _find_datum_in_objects(objects: Any) -> Any | None:
    for obj in objects or ():
        if obj.get("msfs_id") == DATUM_POINT_ID or obj.name in ("Datum", "MSFS_Datum"):
            return obj
    return None


def find_scene_datum(
    context: Any,
    *,
    preferred_col: Any = None,
    asset_name: str = "",
) -> Any | None:
    """Locates the active aircraft Datum Empty across collection, asset-scoped name, and scene."""
    if preferred_col is not None:
        found = _find_datum_in_objects(preferred_col.objects)
        if found is not None:
            return found
    bdata_objs = getattr(bpy.data, "objects", None) if bpy is not None else None
    if bdata_objs is not None:
        if asset_name and asset_name not in ("AUTO", "NONE"):
            scoped = bdata_objs.get(f"{asset_name}_Datum")
            if scoped is not None:
                return scoped
        named = bdata_objs.get("Datum") or bdata_objs.get("MSFS_Datum")
        if named is not None:
            return named
    scene = getattr(context, "scene", None) if context is not None else None
    return _find_datum_in_objects(getattr(scene, "objects", None)) if scene is not None else None


def apply_object_parent(obj: Any, parent_obj: Any, parent_bone: str | None = None) -> None:
    """Parents obj cleanly, setting BONE mode when parent_bone is provided or clearing stale bone fields."""
    if obj is None or parent_obj is None or obj == parent_obj:
        return
    obj.parent = parent_obj
    if parent_bone:
        obj.parent_type = "BONE"
        obj.parent_bone = parent_bone
        return
    if getattr(obj, "parent_type", "OBJECT") == "BONE":
        obj.parent_type = "OBJECT"
        obj.parent_bone = ""


def read_evaluated_euler_xyz(obj: Any, depsgraph: Any = None) -> tuple[float, float, float]:
    """Reads world/evaluated XYZ Euler rotation safely across Euler and Quaternion modes."""
    return read_obj_euler_xyz(obj, depsgraph)


def read_relative_pos_bu(obj: Any, ref_obj: Any, depsgraph: Any = None) -> tuple[float, float, float]:
    """Computes obj position relative to ref_obj in unscaled Blender scene units."""
    return relative_pos_bu(obj, ref_obj, depsgraph)


def read_attachment_local_matrix(obj: Any, depsgraph: Any) -> Any:
    """Returns evaluated matrix of obj relative to its parent object or pose bone."""
    eval_obj = obj.evaluated_get(depsgraph) if depsgraph is not None else obj
    parent = obj.parent
    if parent is None:
        return eval_obj.matrix_world
    eval_parent = parent.evaluated_get(depsgraph) if depsgraph is not None else parent
    parent_bone = getattr(obj, "parent_bone", "") if getattr(obj, "parent_type", "OBJECT") == "BONE" else ""
    if parent_bone and getattr(eval_parent, "type", "") == "ARMATURE":
        pose = getattr(eval_parent, "pose", None)
        pbone = pose.bones.get(parent_bone) if (pose is not None and getattr(pose, "bones", None) is not None) else None
        if pbone is not None:
            bone_world = eval_parent.matrix_world @ pbone.matrix
            return bone_world.inverted() @ eval_obj.matrix_world
    return eval_parent.matrix_world.inverted() @ eval_obj.matrix_world


def _iter_area_view3d_regions(area: Any) -> Iterator[Any]:
    if area.type != "VIEW_3D":
        return
    for space in area.spaces:
        if space.type == "VIEW_3D" and getattr(space, "region_3d", None) is not None:
            yield space.region_3d


def iter_view3d_regions(context: Any) -> Iterator[Any]:
    """Yields every non-None region_3d across VIEW_3D areas on the active screen."""
    screen = getattr(context, "screen", None) if context is not None else None
    if screen is None:
        return
    for area in getattr(screen, "areas", None) or ():
        yield from _iter_area_view3d_regions(area)


__all__ = [
    "DATUM_POINT_ID",
    "get_lod_tool_props",
    "resolve_cfg_filepath",
    "acquire_updated_depsgraph",
    "find_scene_datum",
    "apply_object_parent",
    "read_evaluated_euler_xyz",
    "read_relative_pos_bu",
    "read_attachment_local_matrix",
    "iter_view3d_regions",
]
