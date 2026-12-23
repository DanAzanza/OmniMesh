"""
OmniMesh Base Engine Exporter Interface and Shared Export Transaction Helpers.
"""

from __future__ import annotations

import abc
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
import logging
import os
from typing import TYPE_CHECKING
import uuid

if TYPE_CHECKING:
    import bpy
else:
    try:
        import bpy
    except ImportError:
        bpy = None

try:
    from ..core.compat import set_euler_rotation
    from ..core.exceptions import ExportPipelineError as ExportPipelineError
    from ..core.io_utils import resolve_blender_path
except (ImportError, ValueError):
    from core.compat import set_euler_rotation
    from core.exceptions import ExportPipelineError as ExportPipelineError
    from core.io_utils import resolve_blender_path

logger = logging.getLogger(__name__)

TECHNICAL_COLLECTION_SUFFIXES: tuple[str, ...] = (
    "_Spatial",
    "_Lights",
    "_Cameras",
    "_Colliders",
    "_Config",
    "_Helpers",
    "_Interactions",
    "_Attachments",
    "_Submodel_Previews",
    "_Triggers",
    "_Collision",
    "_Physics",
)

MSFS_VARIANT_EXCLUDE_SUFFIXES: tuple[str, ...] = (
    TECHNICAL_COLLECTION_SUFFIXES
    + tuple(f"_LOD{i}" for i in range(11))
    + (
        "_Impostor",
        "_Chunks",
        "_HLOD",
        "_Interior",
        "_Mesh",
        "_HighPoly",
        "_HP",
        "_LowPoly",
        "_LP",
        "_Bake",
        "_Rig",
        "_Armature",
    )
)


def _safe_view_layer_update(vl: bpy.types.ViewLayer | None, warnings: list[str], stage: str) -> None:
    if vl is None:
        return
    try:
        vl.update()
    except (RuntimeError, AttributeError, ReferenceError) as exc:
        warnings.append(f"{stage} view_layer.update: {exc}")


def _collect_target_layer_collections(
    layer_col: bpy.types.LayerCollection,
    target_cols: set[bpy.types.Collection],
    out_lcs: list[bpy.types.LayerCollection],
) -> bool:
    """Collects ancestor and matching LayerCollections containing any target Collection."""
    matched = layer_col.collection in target_cols
    for child in layer_col.children:
        if _collect_target_layer_collections(child, target_cols, out_lcs):
            matched = True
    if matched and layer_col not in out_lcs:
        out_lcs.append(layer_col)
    return matched


def _unhide_layer_collections(
    matched_lcs: Sequence[bpy.types.LayerCollection],
    warnings: list[str],
) -> dict[bpy.types.LayerCollection, tuple[bool, bool]]:
    orig_lcs: dict[bpy.types.LayerCollection, tuple[bool, bool]] = {}
    for lc in reversed(matched_lcs):
        orig_lcs[lc] = (lc.hide_viewport, lc.exclude)
        try:
            if lc.exclude:
                lc.exclude = False
            if lc.hide_viewport:
                lc.hide_viewport = False
        except (RuntimeError, AttributeError, ReferenceError) as exc:
            warnings.append(f"unhide layer_collection {lc.name}: {exc}")
    return orig_lcs


def _collect_ancestor_collections(
    vl: bpy.types.ViewLayer | None,
    target_cols: set[bpy.types.Collection],
    warnings: list[str],
) -> dict[bpy.types.LayerCollection, tuple[bool, bool]]:
    if not target_cols or vl is None or vl.layer_collection is None:
        return {}
    matched_lcs: list[bpy.types.LayerCollection] = []
    _collect_target_layer_collections(vl.layer_collection, target_cols, matched_lcs)
    for lc in matched_lcs:
        if lc.collection is not None:
            target_cols.add(lc.collection)
    return _unhide_layer_collections(matched_lcs, warnings)


def _unhide_collection(
    col: bpy.types.Collection, orig_cols: dict[bpy.types.Collection, bool], warnings: list[str]
) -> None:
    orig_cols[col] = col.hide_viewport
    if not col.hide_viewport:
        return
    try:
        col.hide_viewport = False
    except (RuntimeError, AttributeError, ReferenceError) as exc:
        warnings.append(f"unhide collection {col.name}: {exc}")


def _reveal_collection_hierarchy(
    vl: bpy.types.ViewLayer | None,
    objects: Sequence[bpy.types.Object],
    warnings: list[str],
) -> tuple[dict[bpy.types.Collection, bool], dict[bpy.types.LayerCollection, tuple[bool, bool]]]:
    """Unhides ancestor Collections and ViewLayer LayerCollections for exportable objects."""
    target_cols: set[bpy.types.Collection] = set()
    for obj in objects:
        target_cols.update(obj.users_collection)

    orig_lcs = _collect_ancestor_collections(vl, target_cols, warnings)
    orig_cols: dict[bpy.types.Collection, bool] = {}
    for col in target_cols:
        _unhide_collection(col, orig_cols, warnings)

    return orig_cols, orig_lcs


def _restore_export_visibility(
    vl: bpy.types.ViewLayer | None,
    orig_billboards: list[tuple[bpy.types.Object, bpy.types.Constraint, bool, tuple[float, float, float]]],
    orig_obj_states: dict[bpy.types.Object, tuple[bool, bool]],
    orig_lcs: dict[bpy.types.LayerCollection, tuple[bool, bool]],
    orig_cols: dict[bpy.types.Collection, bool],
    warnings: list[str],
) -> None:
    """Restores billboard constraints, object visibility, layer collections, and collections."""
    for obj, constraint, orig_mute, orig_rot in orig_billboards:
        try:
            constraint.mute = orig_mute
            set_euler_rotation(obj, orig_rot)
        except (RuntimeError, AttributeError, ReferenceError) as exc:
            warnings.append(f"restore billboard {obj.name}: {exc}")
    if orig_billboards:
        _safe_view_layer_update(vl, warnings, "restore billboard")

    for obj, (hv, hg) in orig_obj_states.items():
        try:
            if obj.hide_viewport != hv:
                obj.hide_viewport = hv
            if vl is not None and obj.hide_get(view_layer=vl) != hg:
                obj.hide_set(hg, view_layer=vl)
        except (RuntimeError, AttributeError, ReferenceError) as exc:
            warnings.append(f"restore object {obj.name}: {exc}")

    for lc, (lc_hv, lc_ex) in orig_lcs.items():
        try:
            lc.hide_viewport = lc_hv
            lc.exclude = lc_ex
        except (RuntimeError, AttributeError, ReferenceError) as exc:
            warnings.append(f"restore layer_collection: {exc}")

    for col, col_hv in orig_cols.items():
        try:
            col.hide_viewport = col_hv
        except (RuntimeError, AttributeError, ReferenceError) as exc:
            warnings.append(f"restore collection: {exc}")


def _capture_visibility_state(
    valid_objs: Sequence[bpy.types.Object],
    vl: bpy.types.ViewLayer | None,
) -> tuple[
    dict[bpy.types.Object, tuple[bool, bool]],
    list[tuple[bpy.types.Object, bpy.types.Constraint, bool, tuple[float, float, float]]],
]:
    orig_obj_states: dict[bpy.types.Object, tuple[bool, bool]] = {}
    orig_billboards: list[tuple[bpy.types.Object, bpy.types.Constraint, bool, tuple[float, float, float]]] = []
    for obj in valid_objs:
        hv = obj.hide_viewport
        hg = obj.hide_get(view_layer=vl) if vl is not None else hv
        orig_obj_states[obj] = (hv, hg)
        for constraint in obj.constraints:
            if constraint.name == "OmniMesh_Viewport_Billboard":
                rot = obj.rotation_euler
                orig_billboards.append((obj, constraint, bool(constraint.mute), (rot[0], rot[1], rot[2])))
    return orig_obj_states, orig_billboards


def _apply_export_visibility(
    vl: bpy.types.ViewLayer | None,
    valid_objs: Sequence[bpy.types.Object],
    orig_billboards: Sequence[tuple[bpy.types.Object, bpy.types.Constraint, bool, tuple[float, float, float]]],
    warnings: list[str],
) -> None:
    for obj, constraint, _mute, _rot in orig_billboards:
        try:
            constraint.mute = True
            set_euler_rotation(obj, (0.0, 0.0, 0.0))
        except (RuntimeError, AttributeError, ReferenceError) as exc:
            warnings.append(f"mute billboard {obj.name}: {exc}")
    if orig_billboards:
        _safe_view_layer_update(vl, warnings, "mute billboard")

    for obj in valid_objs:
        try:
            if vl is not None and obj.hide_get(view_layer=vl):
                obj.hide_set(False, view_layer=vl)
            if obj.hide_viewport:
                obj.hide_viewport = False
        except (RuntimeError, AttributeError, ReferenceError) as exc:
            warnings.append(f"unhide {obj.name}: {exc}")


@contextmanager
def scoped_export_visibility(
    context: bpy.types.Context,
    objects: Sequence[bpy.types.Object],
    warnings: list[str] | None = None,
) -> Iterator[None]:
    """Temporarily reveals objects and ancestor Collections/LayerCollections, restoring all on exit."""
    local_warnings = warnings if warnings is not None else []
    vl = context.view_layer
    valid_objs = [o for o in objects if o is not None]
    orig_obj_states, orig_billboards = _capture_visibility_state(valid_objs, vl)
    orig_cols, orig_lcs = _reveal_collection_hierarchy(vl, valid_objs, local_warnings)

    try:
        _apply_export_visibility(vl, valid_objs, orig_billboards, local_warnings)
        yield
    finally:
        _restore_export_visibility(vl, orig_billboards, orig_obj_states, orig_lcs, orig_cols, local_warnings)
        if warnings is None and local_warnings:
            logger.warning("Visibility restore warnings: %s", "; ".join(local_warnings))


def _reselect_single(obj: bpy.types.Object, warnings: list[str] | None) -> None:
    try:
        obj.select_set(True)
    except (RuntimeError, AttributeError, ReferenceError) as exc:
        if warnings is not None:
            warnings.append(f"selection restore: {exc}")
        logger.debug("Could not reselect object during restore: %s", exc)


def _restore_active_object(
    vl: bpy.types.ViewLayer | None,
    orig_active: bpy.types.Object | None,
    warnings: list[str] | None,
) -> None:
    if vl is None or vl.objects is None or orig_active is None:
        return
    try:
        vl.objects.active = orig_active
    except (RuntimeError, AttributeError, ReferenceError) as exc:
        if warnings is not None:
            warnings.append(f"active restore: {exc}")


def _restore_selection_and_active(
    vl: bpy.types.ViewLayer | None,
    orig_selected: Sequence[bpy.types.Object],
    orig_active: bpy.types.Object | None,
    select_all_fn: Callable[..., object] | None,
    warnings: list[str] | None,
) -> None:
    if select_all_fn is not None:
        _deselect_and_reselect(orig_selected, select_all_fn, warnings)
    _restore_active_object(vl, orig_active, warnings)


def _deselect_and_reselect(
    orig_selected: Sequence[bpy.types.Object],
    select_all_fn: Callable[..., object],
    warnings: list[str] | None,
) -> None:
    try:
        select_all_fn(action="DESELECT")
    except (RuntimeError, AttributeError, ReferenceError) as exc:
        if warnings is not None:
            warnings.append(f"selection restore: {exc}")
        return
    for obj in orig_selected:
        _reselect_single(obj, warnings)


def _enter_object_mode(
    context: bpy.types.Context,
    mode_set_fn: Callable[..., object] | None,
    warnings: list[str] | None,
) -> None:
    if mode_set_fn is None or context.mode == "OBJECT":
        return
    try:
        mode_set_fn(mode="OBJECT")
    except (RuntimeError, AttributeError, TypeError) as exc:
        if warnings is not None:
            warnings.append(f"mode_set: {exc}")
        logger.debug("Mode set to OBJECT skipped: %s", exc)


@contextmanager
def scoped_object_mode_and_selection(
    context: bpy.types.Context,
    warnings: list[str] | None = None,
    *,
    mode_set_fn: Callable[..., object] | None = None,
    select_all_fn: Callable[..., object] | None = None,
) -> Iterator[None]:
    """Switches to OBJECT mode if needed and restores selection and active object on exit."""
    _enter_object_mode(context, mode_set_fn, warnings)

    vl = context.view_layer
    orig_active = vl.objects.active if (vl is not None and vl.objects is not None) else None
    orig_selected = list(context.selected_objects or ())
    try:
        yield
    finally:
        _restore_selection_and_active(vl, orig_selected, orig_active, select_all_fn, warnings)


def resolve_export_directory(export_dir: str, context: bpy.types.Context | None = None) -> str:
    """Validates, resolves ``//`` paths, and ensures the target export directory exists."""
    if not isinstance(export_dir, str) or not export_dir.strip() or "\x00" in export_dir:
        raise ExportPipelineError("Export directory path is empty or contains invalid null bytes.")
    cleaned = export_dir.strip()

    if cleaned.startswith("//"):
        raw_fp = bpy.data.filepath if (bpy is not None and isinstance(bpy.data.filepath, str)) else ""
        resolved = resolve_blender_path(cleaned, blend_filepath=raw_fp, fallback_raw_on_unsaved=False)
        if not resolved:
            raise ExportPipelineError(f"Cannot resolve Blender-relative path '{cleaned}' on an unsaved .blend file.")
        cleaned = resolved

    if os.path.isfile(cleaned):
        raise ExportPipelineError(f"Failed creating export directory '{cleaned}': path is an existing file.")
    try:
        os.makedirs(cleaned, exist_ok=True)
    except OSError as exc:
        raise ExportPipelineError(f"Failed creating export directory '{cleaned}': {exc}") from exc
    return cleaned


def safe_rename_objects(
    rename_plan: Sequence[tuple[bpy.types.Object, str]],
    *,
    existing_names: set[str] | None = None,
) -> dict[bpy.types.Object, str]:
    """Renames objects with two-phase swap staging to avoid Blender `.001` collisions."""
    pending = [(obj, target) for obj, target in rename_plan if obj.name != target]
    if not pending:
        return {}

    orig_names = {obj: obj.name for obj, _target in pending}
    current_batch_names = set(orig_names.values())
    target_names = {target for _obj, target in pending}
    needs_staging = bool(current_batch_names & target_names) or bool(existing_names and (existing_names & target_names))

    if needs_staging:
        token = uuid.uuid4().hex[:6]
        for idx, (obj, _target) in enumerate(pending):
            obj.name = f"__om_swap_{token}_{idx}"

    for obj, target in pending:
        obj.name = target
    return orig_names


def _set_obj_name_safe(obj: bpy.types.Object, target_name: str, warnings: list[str], label: str) -> None:
    try:
        obj.name = target_name
    except (RuntimeError, AttributeError, ReferenceError, TypeError) as exc:
        warnings.append(f"{label} name {target_name}: {exc}")


def restore_object_names(
    orig_names: Mapping[bpy.types.Object, str],
    warnings: list[str],
    label: str,
) -> None:
    """Restores original object names cleanly using two-phase swap staging when needed."""
    pending: list[tuple[bpy.types.Object, str]] = []
    for obj, orig_name in orig_names.items():
        try:
            if obj.name != orig_name:
                pending.append((obj, orig_name))
        except (RuntimeError, AttributeError, ReferenceError, TypeError) as exc:
            warnings.append(f"{label} name {orig_name}: {exc}")

    if not pending:
        return

    current_names = {obj.name for obj, _ in pending}
    target_names = {orig for _, orig in pending}
    if current_names & target_names:
        token = uuid.uuid4().hex[:6]
        for idx, (obj, _orig_name) in enumerate(pending):
            _set_obj_name_safe(obj, f"__om_rest_{token}_{idx}", warnings, label)

    for obj, orig_name in pending:
        _set_obj_name_safe(obj, orig_name, warnings, label)


class EngineExporterBase(abc.ABC):
    """Abstract Base Class for all OmniMesh Multi-Engine Exporters."""

    @classmethod
    @abc.abstractmethod
    def export_asset(
        cls,
        context: bpy.types.Context | None,
        export_dir: str,
        asset_name: str,
        **kwargs: object,
    ) -> tuple[bool, str]:
        """Exports asset and associated LODs/colliders to target engine format."""
