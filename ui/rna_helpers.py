"""Shared Blender RNA lifecycle, deferred enum assignment, and config-collection helpers for UI modules."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import logging
from typing import Any

_logger = logging.getLogger(__name__)


def mock_prop(*_args: Any, **_kwargs: Any) -> Any:
    """Fallback bpy.props factory for headless imports; returns typing.Any for get_type_hints()."""
    return Any


def _resolve_rna_type_names(cls: Any) -> tuple[str, ...]:
    """Return candidate Blender RNA type names for a class (class name, panel or operator bl_idname form)."""
    names: list[str] = []
    cls_name = getattr(cls, "__name__", "")
    if cls_name:
        names.append(cls_name)
    bl_idname = getattr(cls, "bl_idname", "")
    if not isinstance(bl_idname, str) or not bl_idname:
        return tuple(names)
    if "." in bl_idname:
        prefix, suffix = bl_idname.split(".", 1)
        if prefix and suffix:
            op_rna_name = f"{prefix.upper()}_OT_{suffix}"
            if op_rna_name not in names:
                names.append(op_rna_name)
    elif bl_idname not in names and any(tok in bl_idname for tok in ("_PT_", "_UL_", "_MT_")):
        names.append(bl_idname)
    return tuple(names)


def _has_bpy_utils(bpy_mod: Any) -> bool:
    if not bpy_mod:
        return False
    try:
        return bpy_mod.utils is not None
    except AttributeError:
        return False


def _unregister_single_rna(bpy_mod: Any, candidate: Any, label: str, log: logging.Logger) -> bool:
    if candidate is None or not getattr(candidate, "is_registered", False):
        return False
    try:
        bpy_mod.utils.unregister_class(candidate)
        return True
    except (RuntimeError, ValueError, TypeError, AttributeError) as exc:
        log.debug("Safe unregister skipped %s: %s", label, exc)
        return False


def unregister_existing_class(
    bpy_mod: Any,
    cls: Any,
    *,
    logger_inst: logging.Logger | None = None,
) -> None:
    """Unregister any previously registered RNA class with the same name before reload/teardown."""
    if not _has_bpy_utils(bpy_mod):
        return
    log = logger_inst or _logger
    cls_name = getattr(cls, "__name__", "cls")
    bpy_types = getattr(bpy_mod, "types", None)
    candidates: list[Any] = []
    if bpy_types is not None:
        for rna_name in _resolve_rna_type_names(cls):
            existing = getattr(bpy_types, rna_name, None)
            if existing is not None and existing not in candidates:
                candidates.append(existing)
    if cls not in candidates:
        candidates.append(cls)
    for candidate in candidates:
        _unregister_single_rna(bpy_mod, candidate, cls_name, log)


def register_classes(
    bpy_mod: Any,
    classes: Sequence[Any],
    *,
    logger_inst: logging.Logger | None = None,
) -> None:
    """Safely (re)register Blender RNA classes in declaration order, clearing stale reload entries first."""
    if not _has_bpy_utils(bpy_mod):
        return
    log = logger_inst or _logger
    for cls in classes:
        unregister_existing_class(bpy_mod, cls, logger_inst=log)
        try:
            bpy_mod.utils.register_class(cls)
        except (RuntimeError, ValueError, TypeError, AttributeError) as exc:
            log.warning("Could not register %s: %s", getattr(cls, "__name__", "cls"), exc)


def _unregister_stale_rna_duplicates(
    bpy_mod: Any,
    bpy_types: Any,
    cls: Any,
    cls_name: str,
    log: logging.Logger,
) -> bool:
    if bpy_types is None:
        return False
    unregistered_any = False
    for rna_name in _resolve_rna_type_names(cls):
        existing = getattr(bpy_types, rna_name, None)
        if existing is not None and existing is not cls:
            unregistered_any = _unregister_single_rna(bpy_mod, existing, cls_name, log) or unregistered_any
    return unregistered_any


def unregister_classes(
    bpy_mod: Any,
    classes: Sequence[Any],
    *,
    logger_inst: logging.Logger | None = None,
) -> None:
    """Safely unregister Blender RNA classes in reverse registration order."""
    if not _has_bpy_utils(bpy_mod):
        return
    log = logger_inst or _logger
    bpy_types = getattr(bpy_mod, "types", None)
    for cls in reversed(classes):
        cls_name = getattr(cls, "__name__", "cls")
        unregistered_any = _unregister_stale_rna_duplicates(bpy_mod, bpy_types, cls, cls_name, log)
        if not unregistered_any or getattr(cls, "is_registered", False):
            try:
                bpy_mod.utils.unregister_class(cls)
            except (RuntimeError, ValueError, TypeError, AttributeError) as exc:
                log.debug("Safe unregister skipped %s: %s", cls_name, exc)


def assign_or_defer_enum(
    bpy_mod: Any,
    assign_fn: Callable[[], None],
    *,
    first_interval: float = 0.005,
    label: str = "enum assignment",
    logger_inst: logging.Logger | None = None,
) -> None:
    """Execute ``assign_fn`` immediately, deferring via ``bpy.app.timers`` if dynamic enum items are cached."""
    log = logger_inst or _logger
    try:
        assign_fn()
        return
    except (TypeError, ValueError, AttributeError, RuntimeError) as exc:
        log.debug("Immediate %s deferred: %s", label, exc)

    timers = getattr(getattr(bpy_mod, "app", None), "timers", None) if bpy_mod else None
    if timers is None or not callable(getattr(timers, "register", None)):
        return

    def _deferred() -> None:
        try:
            assign_fn()
        except Exception as defer_exc:  # noqa: BLE001 - timer callback runs outside operator boundary
            log.debug("Deferred %s skipped: %s", label, defer_exc)

    try:
        timers.register(_deferred, first_interval=first_interval)
    except Exception as timer_exc:  # noqa: BLE001 - headless/mock timer fallback
        log.debug("Could not register timer for %s: %s", label, timer_exc)


def assign_enum_property(
    bpy_mod: Any,
    target: Any,
    attr_name: str,
    value: Any,
    *,
    first_interval: float = 0.005,
    logger_inst: logging.Logger | None = None,
) -> None:
    """Assign a dynamic Blender EnumProperty immediately or via one-shot timer if items are stale."""
    assign_or_defer_enum(
        bpy_mod,
        lambda: setattr(target, attr_name, value),
        first_interval=first_interval,
        label=f"{attr_name} enum assignment",
        logger_inst=logger_inst,
    )


def resolve_config_target_asset(context: Any, asset_name: str = "") -> str:
    """Resolve the active asset name for config subcollections without mutating state."""
    props = getattr(getattr(context, "scene", None), "lod_tool", None)
    target_asset = asset_name or (getattr(props, "export_base_name", "") if props else "")
    if not target_asset and props:
        active = getattr(props, "active_asset", "")
        if active not in ("", "AUTO", "NONE"):
            target_asset = active
    return str(target_asset or "")


def _get_bpy_collections(bpy_mod: Any) -> Any | None:
    if not bpy_mod:
        return None
    try:
        return bpy_mod.data.collections
    except AttributeError:
        return None


def _safe_link_child(parent_col: Any, child_col: Any, label: str, log: logging.Logger) -> None:
    if child_col.name in parent_col.children:
        return
    try:
        parent_col.children.link(child_col)
    except RuntimeError as link_exc:
        log.debug("%s collection already linked: %s", label, link_exc)


def find_config_role_collection(
    bpy_mod: Any,
    context: Any,
    *,
    role: str,
    suffix: str,
    asset_name: str = "",
) -> Any | None:
    """Locate an existing ``{Asset}_Config/{Asset}_{Suffix}`` subcollection by role or name."""
    collections = _get_bpy_collections(bpy_mod)
    if collections is None:
        return None
    target_asset = resolve_config_target_asset(context, asset_name=asset_name)
    col_name = f"{target_asset}_{suffix}" if target_asset else ""

    if target_asset:
        cfg_col = collections.get(f"{target_asset}_Config")
        if cfg_col is not None:
            child = cfg_col.children.get(col_name)
            if child is not None:
                return child
        if col_name in collections:
            return collections[col_name]

    for col in collections:
        if col.get("_omnimesh_role") != role:
            continue
        if not target_asset or col.name == col_name or col.get("_omnimesh_parent") == target_asset:
            return col
    return None


def _fallback_create_role_collection(
    bpy_mod: Any,
    context: Any,
    *,
    target_asset: str,
    role: str,
    suffix: str,
    log: logging.Logger,
) -> Any | None:
    collections = _get_bpy_collections(bpy_mod)
    if collections is None:
        return None
    scene = getattr(context, "scene", None)
    root_col = collections.get(target_asset)
    if not root_col:
        root_col = collections.new(target_asset)
    if scene is not None and scene.collection is not None:
        _safe_link_child(scene.collection, root_col, target_asset, log)

    cfg_col = collections.get(f"{target_asset}_Config")
    if not cfg_col:
        cfg_col = collections.new(f"{target_asset}_Config")
        cfg_col["_omnimesh_role"] = "CONFIG"
    _safe_link_child(root_col, cfg_col, f"{target_asset}_Config", log)

    role_col_name = f"{target_asset}_{suffix}"
    role_col = collections.get(role_col_name) or collections.new(role_col_name)
    _safe_link_child(cfg_col, role_col, role, log)
    role_col["_omnimesh_role"] = role
    role_col["_omnimesh_parent"] = target_asset
    return role_col


def get_or_create_config_role_collection(
    bpy_mod: Any,
    context: Any,
    *,
    role: str,
    suffix: str,
    asset_name: str = "",
    logger_inst: logging.Logger | None = None,
) -> Any | None:
    """Find or create ``{Asset}_Config/{Asset}_{Suffix}`` via hierarchy engine with safe fallback."""
    if not bpy_mod or not context:
        return None
    log = logger_inst or _logger
    existing = find_config_role_collection(bpy_mod, context, role=role, suffix=suffix, asset_name=asset_name)
    if existing:
        return existing

    target_asset = resolve_config_target_asset(context, asset_name=asset_name) or "Asset"
    try:
        from .utils import get_or_create_engine_import_collection

        return get_or_create_engine_import_collection(context, target_asset, role)
    except Exception as exc:  # noqa: BLE001 - fallback ensures manual scene authoring still works
        log.error("Failed creating %s collection via hierarchy: %s", role.lower(), exc, exc_info=True)
        return _fallback_create_role_collection(
            bpy_mod, context, target_asset=target_asset, role=role, suffix=suffix, log=log
        )


__all__ = [
    "assign_enum_property",
    "assign_or_defer_enum",
    "find_config_role_collection",
    "get_or_create_config_role_collection",
    "mock_prop",
    "register_classes",
    "resolve_config_target_asset",
    "unregister_classes",
    "unregister_existing_class",
]
