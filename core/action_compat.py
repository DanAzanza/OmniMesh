"""Blender 5.0+ / 5.2 LTS Slotted & Layered Action Compatibility Helpers for OmniMesh."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import TYPE_CHECKING, Protocol, cast, runtime_checkable

from .exceptions import AnimationError

if TYPE_CHECKING:
    import bpy
else:
    try:
        import bpy
    except ImportError:
        bpy = None


class _FCurveCollectionProto(Protocol):
    def new(self, data_path: str = ..., index: int = ...) -> bpy.types.FCurve: ...
    def __iter__(self) -> Iterator[bpy.types.FCurve]: ...


class _SlotCollectionProto(Protocol):
    def new(self, *args: object, **kwargs: object) -> object: ...
    def __bool__(self) -> bool: ...
    def __getitem__(self, idx: int) -> object: ...


class _LayerCollectionProto(Protocol):
    def new(self, *, name: str = ...) -> object: ...
    def __bool__(self) -> bool: ...
    def __getitem__(self, idx: int) -> object: ...
    def __iter__(self) -> Iterator[object]: ...


class _StripCollectionProto(Protocol):
    def new(self, *, type: str = ...) -> object: ...
    def __bool__(self) -> bool: ...
    def __getitem__(self, idx: int) -> object: ...
    def __iter__(self) -> Iterator[object]: ...


class _ChannelbagCollectionProto(Protocol):
    def new(self, *args: object, **kwargs: object) -> object: ...
    def __iter__(self) -> Iterator[object]: ...


@runtime_checkable
class _HasLegacyFCurves(Protocol):
    fcurves: _FCurveCollectionProto


@runtime_checkable
class _HasActionLayers(Protocol):
    layers: _LayerCollectionProto


@runtime_checkable
class _HasActionSlots(Protocol):
    slots: _SlotCollectionProto


@runtime_checkable
class _HasActionLayerStrips(Protocol):
    strips: _StripCollectionProto


@runtime_checkable
class _HasStripChannelbags(Protocol):
    channelbags: _ChannelbagCollectionProto


class _HasChannelbagForSlot(Protocol):
    def channelbag_for_slot(self, slot: object) -> object: ...


class _HasChannelbagMethod(Protocol):
    def channelbag(self, slot: object, ensure: bool = False) -> object: ...


class _HasSlotProto(Protocol):
    slot: object


def _collect_strip_fcurves(strip: object) -> list[bpy.types.FCurve]:
    """Collects all F-Curves from a live strip's channelbags using Blender RNA attributes directly."""
    collected: list[bpy.types.FCurve] = []
    cbags = cast("_HasStripChannelbags", strip).channelbags
    for cb in cbags:
        fcs = cast("_HasLegacyFCurves", cb).fcurves
        collected.extend(fcs)
    return collected


def _collect_strip_mock_fcurves(strip: object) -> list[bpy.types.FCurve]:
    """Collects F-Curves from a single protocol-compatible headless strip double."""
    if not isinstance(strip, _HasStripChannelbags) or strip.channelbags is None:
        return []
    collected: list[bpy.types.FCurve] = []
    for cb in strip.channelbags:
        if isinstance(cb, _HasLegacyFCurves) and cb.fcurves is not None:
            collected.extend(cb.fcurves)
    return collected


def _collect_mock_layered_fcurves(layers: Iterable[object]) -> list[bpy.types.FCurve]:
    """Collects F-Curves from protocol-compatible headless mock action layers."""
    collected: list[bpy.types.FCurve] = []
    for layer in layers:
        if not isinstance(layer, _HasActionLayerStrips) or layer.strips is None:
            continue
        for strip in layer.strips:
            collected.extend(_collect_strip_mock_fcurves(strip))
    return collected


def _is_blender_action(obj: object) -> bool:
    """Returns True when running in Blender and ``obj`` is a live ``bpy.types.Action``."""
    return bpy is not None and isinstance(obj, bpy.types.Action)


def _collect_live_layered_fcurves(action: object) -> list[bpy.types.FCurve]:
    """Collects F-Curves from a live Blender 5.0+ Action across all layers and strips."""
    collected: list[bpy.types.FCurve] = []
    for layer in cast("_HasActionLayers", action).layers:
        for strip in cast("_HasActionLayerStrips", layer).strips:
            collected.extend(_collect_strip_fcurves(strip))
    return collected


def extract_action_fcurves(action: object) -> list[bpy.types.FCurve]:
    """Extracts all F-Curves from an Action, supporting legacy Actions and Blender 5.0+ Slotted/Layered Actions."""
    if action is None:
        return []

    raw_fcurves: list[bpy.types.FCurve] = []
    is_live = _is_blender_action(action)
    if not is_live and isinstance(action, _HasLegacyFCurves) and action.fcurves is not None:
        raw_fcurves.extend(action.fcurves)

    has_layers = is_live or (isinstance(action, _HasActionLayers) and action.layers is not None)
    if has_layers:
        try:
            layered = (
                _collect_live_layered_fcurves(action)
                if is_live
                else _collect_mock_layered_fcurves(cast("_HasActionLayers", action).layers)
            )
            raw_fcurves.extend(layered)
        except (AttributeError, RuntimeError, ReferenceError, TypeError) as exc:
            raise AnimationError(
                f"Failed extracting layered F-Curves from Action: {exc}. Verify Action datablock is valid."
            ) from exc

    seen_ids: set[int] = set()
    unique_fcurves: list[bpy.types.FCurve] = []
    for fc in raw_fcurves:
        fc_id = id(fc)
        if fc_id not in seen_ids:
            seen_ids.add(fc_id)
            unique_fcurves.append(fc)
    return unique_fcurves


def _ensure_action_slot_direct(slot_owner: _HasActionSlots, slot_name: str) -> object:
    """Retrieves or creates the primary ActionSlot on an object known to expose Action.slots."""
    slots = slot_owner.slots
    if slots:
        return slots[0]
    try:
        return slots.new(id_type="OBJECT", name=slot_name)
    except TypeError:
        try:
            return slots.new(name=slot_name)
        except TypeError:
            return slots.new(slot_name)


def _ensure_action_slot(action: object, slot_name: str) -> object:
    """Retrieves or creates the primary ActionSlot on a Blender 5.0+ Action."""
    if not isinstance(action, _HasActionSlots):
        return None
    return _ensure_action_slot_direct(action, slot_name)


def _lookup_strip_channelbag(strip: object, slot: object) -> object | None:
    """Attempts Blender 5.x strip.channelbag / strip.channelbag_for_slot lookup safely without @runtime_checkable."""
    if slot is None:
        return None
    try:
        return cast("_HasChannelbagMethod", strip).channelbag(slot, ensure=True)
    except AttributeError:
        try:
            return cast("_HasChannelbagForSlot", strip).channelbag_for_slot(slot)
        except AttributeError:
            return None


def _get_or_create_blender_channelbag(strip: object, slot: object) -> object:
    """Retrieves or creates a channelbag on a Blender 5.0+ ActionKeyframeStrip."""
    direct_cb = _lookup_strip_channelbag(strip, slot)
    if direct_cb is not None:
        return direct_cb

    cbags = cast("_HasStripChannelbags", strip).channelbags
    for existing in cbags:
        try:
            existing_slot = cast(_HasSlotProto, existing).slot
        except AttributeError:
            existing_slot = None
        if existing_slot == slot or slot is None:
            return existing

    if slot is None:
        return cbags.new()
    try:
        return cbags.new(slot)
    except TypeError:
        return cbags.new(slot=slot)


def _create_blender_layered_fcurve(
    action: bpy.types.Action,
    data_path: str,
    index: int,
    slot_name: str,
) -> bpy.types.FCurve | None:
    """Creates an FCurve on a live Blender 5.0+ Action via direct RNA attribute access."""
    slot = _ensure_action_slot_direct(cast("_HasActionSlots", action), slot_name)
    layers_col = cast("_HasActionLayers", action).layers
    layer = layers_col[0] if layers_col else layers_col.new(name="BaseLayer")
    strips_col = cast("_HasActionLayerStrips", layer).strips
    strip: object = strips_col[0] if strips_col else strips_col.new(type="KEYFRAME")
    cb = _get_or_create_blender_channelbag(strip, slot)
    fcs = cast("_HasLegacyFCurves", cb).fcurves
    return fcs.new(data_path=data_path, index=index)


def ensure_action_fcurve(
    action: object,
    data_path: str,
    index: int,
    slot_name: str = "ArmatureSlot",
) -> bpy.types.FCurve | None:
    """Creates an FCurve on an Action, supporting both legacy Actions and Blender 5.0+ Slotted/Layered Actions."""
    if action is None:
        return None

    is_live = _is_blender_action(action)
    if not is_live and isinstance(action, _HasLegacyFCurves) and action.fcurves is not None:
        return action.fcurves.new(data_path=data_path, index=index)

    if is_live or isinstance(action, (_HasActionLayers, _HasActionSlots)):
        try:
            if is_live:
                return _create_blender_layered_fcurve(cast("bpy.types.Action", action), data_path, index, slot_name)

            slot = _ensure_action_slot(action, slot_name)
            layers = cast("_HasActionLayers", action).layers
            layer = layers.new(name="BaseLayer") if not layers else layers[0]
            layer_strips = cast("_HasActionLayerStrips", layer).strips
            strip: object = layer_strips.new(type="KEYFRAME") if not layer_strips else layer_strips[0]

            cb = _get_or_create_blender_channelbag(strip, slot)
            if isinstance(cb, _HasLegacyFCurves) and cb.fcurves is not None:
                return cb.fcurves.new(data_path=data_path, index=index)
        except (RuntimeError, TypeError, AttributeError, ReferenceError) as exc:
            raise AnimationError(
                f"Failed to create slotted FCurve '{data_path}[{index}]': {exc}. Verify Action is writable."
            ) from exc

    return None


__all__ = [
    "ensure_action_fcurve",
    "extract_action_fcurves",
]
