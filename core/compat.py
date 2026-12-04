"""
Unified Headless Fallback & Blender 5.0+ / 5.2 LTS Compatibility Layer for OmniMesh.
Consolidates headless mathematical primitives (Vector, safe_invert_matrix),
Blender 5.2+ Slotted/Layered Action F-Curve access, and EEVEE Next material helpers.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence, Sized
import logging
import math
import os
from typing import TYPE_CHECKING, Protocol, TypeVar, cast, runtime_checkable

import numpy as np

from .exceptions import AnimationError, ImportPipelineError, MaterialError, OmniMeshError, TopologyError
from .lod_protocols import CyclesSettingsProtocol, EeveeSettingsProtocol, LODToolMetaProtocol

if TYPE_CHECKING:
    import bpy
    from mathutils import Matrix, Vector
else:
    try:
        import bpy
    except ImportError:
        bpy = None

    try:
        from mathutils import Matrix
    except ImportError:
        Matrix = None

    try:
        from mathutils import Vector
    except ImportError:

        class _VectorFallback(tuple):
            """Pure Python 3D vector fallback for standalone headless test environments."""

            def __new__(cls, coords: Iterable[float | int]) -> _VectorFallback:
                return super().__new__(cls, tuple(float(x) for x in coords))

            @property
            def x(self) -> float:
                return float(self[0])

            @property
            def y(self) -> float:
                return float(self[1])

            @property
            def z(self) -> float:
                return float(self[2])

            @property
            def length(self) -> float:
                return math.sqrt(self[0] * self[0] + self[1] * self[1] + self[2] * self[2])

            @property
            def length_squared(self) -> float:
                return float(self[0] * self[0] + self[1] * self[1] + self[2] * self[2])

            def copy(self) -> _VectorFallback:
                return _VectorFallback((self[0], self[1], self[2]))

            def normalized(self) -> _VectorFallback:
                l_val = self.length
                if l_val < 1e-9:
                    return _VectorFallback((0.0, 0.0, 0.0))
                return _VectorFallback((self[0] / l_val, self[1] / l_val, self[2] / l_val))

            def dot(self, other: Sequence[float]) -> float:
                return float(self[0] * other[0] + self[1] * other[1] + self[2] * other[2])

            def cross(self, other: Sequence[float]) -> _VectorFallback:
                return _VectorFallback(
                    (
                        self[1] * other[2] - self[2] * other[1],
                        self[2] * other[0] - self[0] * other[2],
                        self[0] * other[1] - self[1] * other[0],
                    )
                )

            def __neg__(self) -> _VectorFallback:
                return _VectorFallback((-self[0], -self[1], -self[2]))

            def __add__(self, other: Sequence[float]) -> _VectorFallback:
                return _VectorFallback((self[0] + other[0], self[1] + other[1], self[2] + other[2]))

            def __sub__(self, other: Sequence[float]) -> _VectorFallback:
                return _VectorFallback((self[0] - other[0], self[1] - other[1], self[2] - other[2]))

            def __mul__(self, scalar: float | int) -> _VectorFallback:
                s = float(scalar)
                return _VectorFallback((self[0] * s, self[1] * s, self[2] * s))

            def __rmul__(self, scalar: float | int) -> _VectorFallback:
                return self.__mul__(scalar)

            def __truediv__(self, scalar: float | int) -> _VectorFallback:
                s = float(scalar)
                return _VectorFallback((self[0] / s, self[1] / s, self[2] / s))

        Vector = _VectorFallback


logger = logging.getLogger(__name__)


class MatrixLike(Protocol):
    """Structural protocol for mathutils.Matrix and headless test matrix doubles."""

    def determinant(self) -> float: ...
    def inverted(self) -> MatrixLike: ...
    def copy(self) -> MatrixLike: ...


M = TypeVar("M", bound=MatrixLike)


@runtime_checkable
class _HasDeterminant(Protocol):
    def determinant(self) -> float: ...


@runtime_checkable
class _HasInverted(Protocol):
    def inverted(self) -> object: ...


@runtime_checkable
class _HasCopy(Protocol):
    def copy(self) -> object: ...


@runtime_checkable
class _HasArr(Protocol):
    arr: np.ndarray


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


@runtime_checkable
class _HasChannelbagForSlot(Protocol):
    def channelbag_for_slot(self, slot: object) -> object: ...


@runtime_checkable
class _HasChannelbagMethod(Protocol):
    def channelbag(self, slot: object, ensure: bool = False) -> object: ...


class _ColorspaceSettingsProto(Protocol):
    name: str


class _ImageGeneratedColorProto(Protocol):
    generated_color: tuple[float, float, float, float]


class _RenderEngineProto(Protocol):
    engine: str


class _EulerRotProto(Protocol):
    rotation_euler: object


class _PoseBoneRotModeProto(Protocol):
    rotation_mode: str


class _ArmaturePosePosProto(Protocol):
    pose_position: str


class _UnitLengthProto(Protocol):
    length_unit: str


class _ReloadableImageProto(Protocol):
    name: str

    def reload(self) -> None: ...


class _BuffersFreeableProto(Protocol):
    def buffers_free(self) -> None: ...


class MutableDeformVertProtocol(Protocol):
    """Typed structural protocol for Blender BMDeformVert item assignment."""

    def __setitem__(self, key: int, value: float) -> None: ...


class _FreeableBmeshProto(Protocol):
    def free(self) -> None: ...


class _RemovableDatablockCollectionProto(Protocol):
    def remove(self, datablock: object, **kwargs: object) -> None: ...


class _HasSlotProto(Protocol):
    slot: object


class _HasDefaultValueProto(Protocol):
    default_value: object


class _UsersProto(Protocol):
    users: int


@runtime_checkable
class _HasLoopsPolys(Protocol):
    @property
    def loops(self) -> object: ...

    @property
    def polygons(self) -> object: ...


def _matrix_fallback(mat: M, identity_fallback: bool) -> M:
    """Returns an identity matrix matching ``mat`` type or a safe copy on failure."""
    if identity_fallback:
        if Matrix is not None and isinstance(mat, Matrix):
            return cast(M, Matrix.Identity(4))
        if isinstance(mat, _HasArr) and isinstance(mat.arr, np.ndarray):
            ctor = cast("Callable[[np.ndarray], M]", type(mat))
            return ctor(np.eye(mat.arr.shape[0]))
    return cast(M, mat.copy() if isinstance(mat, _HasCopy) else mat)


def safe_invert_matrix(mat: M | None, identity_fallback: bool = True) -> M | None:
    """Safely inverts a transform matrix, guarding against singular or zero-determinant matrices."""
    if mat is None or not isinstance(mat, _HasInverted):
        return mat
    try:
        if isinstance(mat, _HasDeterminant):
            det = mat.determinant()
            if not math.isfinite(det) or abs(det) < 1e-8:
                logger.warning("Singular matrix detected in inversion (det=%s). Returning fallback.", det)
                return _matrix_fallback(mat, identity_fallback)
        return cast(M, mat.inverted())
    except (ValueError, AttributeError, RuntimeError) as exc:
        logger.warning("Matrix inversion failed (%s). Returning fallback.", exc)
        return _matrix_fallback(mat, identity_fallback)


def invert_matrix_or_none(mat: M | None) -> M | None:
    """Inverts ``mat`` or returns ``None`` if ``mat`` is missing or singular."""
    if mat is None or not isinstance(mat, _HasInverted):
        return None
    if isinstance(mat, _HasDeterminant):
        det = mat.determinant()
        if not math.isfinite(det) or abs(det) < 1e-8:
            logger.debug("Singular matrix detected in inversion (det=%s).", det)
            return None
    try:
        return cast(M, mat.inverted())
    except (ValueError, AttributeError, RuntimeError) as exc:
        raise OmniMeshError(f"Matrix inversion failed: {exc}. Ensure the transform matrix is valid.") from exc


def _collect_strip_fcurves(strip: object) -> list[bpy.types.FCurve]:
    """Collects all F-Curves from a strip's channelbags using Blender RNA attributes directly."""
    collected: list[bpy.types.FCurve] = []
    cbags = cast("_HasStripChannelbags", strip).channelbags
    for cb in cast("Iterable[object]", cbags):
        fcs = cast("_HasLegacyFCurves", cb).fcurves
        collected.extend(cast("Iterable[bpy.types.FCurve]", fcs))
    return collected


def _collect_mock_layered_fcurves(layers: Iterable[object]) -> list[bpy.types.FCurve]:
    """Collects F-Curves from protocol-compatible headless mock action layers."""
    collected: list[bpy.types.FCurve] = []
    for layer in layers:
        if not isinstance(layer, _HasActionLayerStrips) or not isinstance(layer.strips, Iterable):
            continue
        for strip in layer.strips:
            if not isinstance(strip, _HasStripChannelbags) or not isinstance(strip.channelbags, Iterable):
                continue
            for cb in strip.channelbags:
                if isinstance(cb, _HasLegacyFCurves) and isinstance(cb.fcurves, Iterable):
                    collected.extend(cast("Iterable[bpy.types.FCurve]", cb.fcurves))
    return collected


def _is_blender_action(obj: object) -> bool:
    """Returns True when running in Blender and ``obj`` is a live ``bpy.types.Action``."""
    return bpy is not None and isinstance(obj, bpy.types.Action)


def extract_action_fcurves(action: object) -> list[bpy.types.FCurve]:
    """Extracts all F-Curves from an Action, supporting legacy Actions and Blender 5.0+ Slotted/Layered Actions."""
    if not action:
        return []
    raw_fcurves: list[bpy.types.FCurve] = []
    if not _is_blender_action(action):
        if isinstance(action, _HasLegacyFCurves) and isinstance(action.fcurves, Iterable):
            raw_fcurves.extend(cast("Iterable[bpy.types.FCurve]", action.fcurves))

    if _is_blender_action(action) or (isinstance(action, _HasActionLayers) and isinstance(action.layers, Iterable)):
        # Blender bpy_struct RNA properties resolve dynamically and fail runtime_checkable attribute checks.
        try:
            if _is_blender_action(action):
                for layer in cast("_HasActionLayers", action).layers:
                    for strip in cast("Iterable[object]", cast("_HasActionLayerStrips", layer).strips):
                        raw_fcurves.extend(_collect_strip_fcurves(strip))
            else:
                raw_fcurves.extend(_collect_mock_layered_fcurves(cast("_HasActionLayers", action).layers))
        except (AttributeError, RuntimeError, ReferenceError, TypeError) as exc:
            raise AnimationError(
                f"Failed extracting layered F-Curves from Action: {exc}. Verify Action datablock is valid."
            ) from exc

    seen: set[tuple[str, int]] = set()
    unique_fcurves: list[bpy.types.FCurve] = []
    for fc in raw_fcurves:
        fc_key = (fc.data_path, fc.array_index)
        if fc_key not in seen:
            seen.add(fc_key)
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


def _get_or_create_blender_channelbag(strip: object, slot: object) -> object:
    """Retrieves or creates a channelbag on a Blender 5.0+ ActionKeyframeStrip."""
    if isinstance(strip, _HasChannelbagMethod) and slot is not None:
        return strip.channelbag(slot, ensure=True)
    if isinstance(strip, _HasChannelbagForSlot) and slot is not None:
        cb = strip.channelbag_for_slot(slot)
        if cb:
            return cb
    cbags = cast("_HasStripChannelbags", strip).channelbags
    for existing in cast("Iterable[object]", cbags):
        try:
            existing_slot = cast(_HasSlotProto, existing).slot
        except AttributeError:
            existing_slot = None
        if existing_slot == slot or slot is None:
            return existing
    return cbags.new(slot=slot) if slot else cbags.new()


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
    if not action:
        return None

    if not _is_blender_action(action) and isinstance(action, _HasLegacyFCurves) and action.fcurves is not None:
        return action.fcurves.new(data_path=data_path, index=index)

    if (bpy is not None and isinstance(action, bpy.types.Action)) or isinstance(
        action, (_HasActionLayers, _HasActionSlots)
    ):
        try:
            if bpy is not None and isinstance(action, bpy.types.Action):
                return _create_blender_layered_fcurve(action, data_path, index, slot_name)

            slot = _ensure_action_slot(action, slot_name)
            layers = cast("_HasActionLayers", action).layers
            layer = layers.new(name="BaseLayer") if not layers else layers[0]
            layer_strips = cast("_HasActionLayerStrips", layer).strips
            strip: object = layer_strips.new(type="KEYFRAME") if not layer_strips else layer_strips[0]

            cb: object = None
            if isinstance(strip, (_HasChannelbagMethod, _HasChannelbagForSlot, _HasStripChannelbags)):
                cb = _get_or_create_blender_channelbag(strip, slot)

            if isinstance(cb, _HasLegacyFCurves) and cb.fcurves is not None:
                return cb.fcurves.new(data_path=data_path, index=index)
        except (RuntimeError, TypeError, AttributeError) as exc:
            raise AnimationError(
                f"Failed to create slotted FCurve '{data_path}[{index}]': {exc}. Verify Action is writable."
            ) from exc

    return None


def set_node_prop(node: bpy.types.Node | None, prop_name: str, value: object) -> None:
    """Assigns a dynamic property to a Node across Blender versions and stub definitions."""
    if node is None:
        return
    try:
        setattr(node, prop_name, value)
    except (AttributeError, TypeError, ValueError) as exc:
        raise MaterialError(
            f"Failed setting '{prop_name}' on node {node}: {exc}. Verify node type and property name."
        ) from exc


def set_socket_default_value(socket: bpy.types.NodeSocket | None, value: object) -> bool:
    """Assigns default_value to a NodeSocket across Blender versions and stub types."""
    if socket is None:
        return False
    try:
        setattr(socket, "default_value", value)  # noqa: B010
        return True
    except (AttributeError, TypeError, ValueError) as exc:
        raise MaterialError(
            f"Failed setting default_value on socket {socket}: {exc}. Verify socket compatibility."
        ) from exc


def get_socket_default_value(socket: bpy.types.NodeSocket | None, fallback: object = 0.0) -> object:
    """Safely retrieves default_value from a NodeSocket across Blender versions and stub types."""
    if socket is None:
        return fallback
    try:
        return cast(_HasDefaultValueProto, socket).default_value
    except AttributeError:
        return fallback


def get_lod_tool(owner: object | None) -> LODToolMetaProtocol | None:
    """Retrieves the registered OmniMesh ``lod_tool`` PropertyGroup from a Scene or Object."""
    return None if owner is None else cast("LODToolMetaProtocol | None", getattr(owner, "lod_tool", None))


def get_scene_cycles(scene: object | None) -> CyclesSettingsProtocol | None:
    """Retrieves optional Cycles render settings from a Blender Scene."""
    return None if scene is None else cast("CyclesSettingsProtocol | None", getattr(scene, "cycles", None))


def get_scene_eevee(scene: object | None) -> EeveeSettingsProtocol | None:
    """Retrieves optional EEVEE render settings from a Blender Scene."""
    return None if scene is None else cast("EeveeSettingsProtocol | None", getattr(scene, "eevee", None))


def count_mesh_triangles(mesh_data: bpy.types.Mesh | None) -> int:
    """Computes accurate triangle count in O(1) via loop-poly invariant (n_loops - 2 * n_polys)."""
    if not isinstance(mesh_data, _HasLoopsPolys):
        return 0
    loops: object = mesh_data.loops
    polys: object = mesh_data.polygons
    if not isinstance(loops, Sized) or not isinstance(polys, Sized):
        return 0
    n_loops = len(loops)
    n_polys = len(polys)
    if n_polys == 0:
        return 0
    return max(0, n_loops - 2 * n_polys)


def import_scene_asset(filepath: str) -> bool:
    """Dispatches to the appropriate Blender 5.0+ scene import operator by file extension."""
    if bpy is None:
        return False

    ext = os.path.splitext(filepath)[1].lower()
    if ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=filepath)
        return True
    if ext == ".obj":
        bpy.ops.wm.obj_import(filepath=filepath)
        return True
    if ext in (".gltf", ".glb"):
        bpy.ops.import_scene.gltf(filepath=filepath)
        return True
    return False


def ensure_unique_mesh_data(obj: bpy.types.Object | None) -> bool:
    """Isolates shared multi-user mesh data (Copy-on-Write) prior to in-place mutations."""
    if obj is None or obj.data is None:
        return False
    if obj.data.users <= 1:
        return True
    try:
        copied = obj.data.copy()
        if copied is None:
            raise TopologyError(f"Failed unlinking multi-user mesh for '{obj.name}': copy() returned None.")
        obj.data = copied
        logger.info("Unlinked multi-user mesh data for '%s' prior to in-place mutation", obj.name)
        return True
    except (RuntimeError, AttributeError) as exc:
        raise TopologyError(
            f"Failed unlinking multi-user mesh for '{obj.name}': {exc}. Verify mesh datablock is valid."
        ) from exc


def recenter_pivot_stationary(obj: bpy.types.Object | None) -> None:
    """Recenters an object's origin to its local AABB midpoint without moving world geometry."""
    if not obj or obj.type != "MESH" or obj.data is None:
        return
    mesh = cast("bpy.types.Mesh", obj.data)
    if not mesh.vertices or len(mesh.vertices) == 0:
        return

    verts = mesh.vertices
    min_co = [min(v.co[i] for v in verts) for i in range(3)]
    max_co = [max(v.co[i] for v in verts) for i in range(3)]
    center_coords = [(min_co[i] + max_co[i]) * 0.5 for i in range(3)]
    center_len = math.sqrt(sum(c * c for c in center_coords))
    if center_len < 1e-5:
        return

    center_offset = Vector(center_coords) if Vector is not None else center_coords
    for v in verts:
        try:
            v.co -= center_offset
        except (TypeError, AttributeError):
            v.co = type(v.co)([v.co[i] - center_coords[i] for i in range(3)])

    if obj.matrix_world is not None and Matrix is not None:
        trans_mat = Matrix.Translation((center_coords[0], center_coords[1], center_coords[2]))
        obj.matrix_world = obj.matrix_world @ trans_mat

    mesh.update()


def run_cleanup_step(warnings: list[str], label: str, fn: Callable[[], object]) -> None:
    """Runs an isolated cleanup step and captures non-fatal Blender/runtime rollback failures."""
    try:
        fn()
    except (RuntimeError, ReferenceError, AttributeError) as exc:
        warnings.append(f"{label}: {exc}")


def set_colorspace_name(cs_settings: object | None, name: str) -> None:
    """Assigns a colorspace name onto Blender ColorManagedInputColorspaceSettings without Any casts."""
    if cs_settings is not None:
        cast(_ColorspaceSettingsProto, cs_settings).name = name


def set_image_generated_color(img: object | None, rgba: tuple[float, float, float, float]) -> None:
    """Assigns Image.generated_color using a concrete protocol."""
    if img is not None:
        cast(_ImageGeneratedColorProto, img).generated_color = rgba


def set_render_engine(render: object | None, engine: str) -> None:
    """Assigns RenderSettings.engine using a concrete protocol to work around incomplete stub Literals."""
    if render is not None:
        cast(_RenderEngineProto, render).engine = engine


def set_euler_rotation(obj: object | None, rot: object) -> None:
    """Assigns Object.rotation_euler using a concrete protocol."""
    if obj is not None:
        cast(_EulerRotProto, obj).rotation_euler = rot


def set_pose_bone_rotation_mode(pb: object | None, mode: str) -> None:
    """Assigns PoseBone.rotation_mode using a concrete protocol."""
    if pb is not None:
        cast(_PoseBoneRotModeProto, pb).rotation_mode = mode


def set_armature_pose_position(arm_data: object | None, pose_pos: str) -> None:
    """Assigns Armature.pose_position using a concrete protocol."""
    if arm_data is not None:
        cast(_ArmaturePosePosProto, arm_data).pose_position = pose_pos


def set_length_unit(unit_settings: object | None, unit: str) -> None:
    """Assigns UnitSettings.length_unit using a concrete protocol."""
    if unit_settings is not None:
        cast(_UnitLengthProto, unit_settings).length_unit = unit


def reload_image_buffer(img: object | None) -> bool:
    """Reloads an image buffer from disk, returning False if reloading fails."""
    if img is None:
        return False
    img_proto = cast(_ReloadableImageProto, img)
    img_name = "<unknown>"
    try:
        img_name = img_proto.name
        img_proto.reload()
        return True
    except (RuntimeError, ReferenceError, AttributeError, ValueError) as exc:
        raise ImportPipelineError(
            f"Could not reload image buffer '{img_name}': {exc}. Verify image file path is accessible."
        ) from exc


def free_image_buffers(img: object | None) -> bool:
    """Frees cached C++ image float buffers safely, returning False on failure."""
    if img is None:
        return False
    try:
        cast(_BuffersFreeableProto, img).buffers_free()
        return True
    except (RuntimeError, ReferenceError, AttributeError) as exc:
        logger.debug("Failed freeing image buffers: %s", exc)
        return False


def safe_free_bmesh(bm: object | None) -> bool:
    """Safely frees a BMesh instance during cleanup, returning False if already freed or invalid."""
    if bm is None:
        return False
    try:
        cast(_FreeableBmeshProto, bm).free()
        return True
    except (RuntimeError, ReferenceError, AttributeError) as exc:
        logger.debug("bm.free() skipped: %s", exc)
        return False


def remove_datablock_safe(
    collection: object | None,
    datablock: object | None,
    *,
    do_unlink: bool = False,
    only_if_unused: bool = False,
    label: str = "datablock",
) -> bool:
    """Removes a datablock from a Blender BlendData collection safely, returning False on failure."""
    if collection is None or datablock is None:
        return False
    rem_col = cast(_RemovableDatablockCollectionProto, collection)
    try:
        if only_if_unused and cast(_UsersProto, datablock).users != 0:
            return False
        if do_unlink:
            rem_col.remove(datablock, do_unlink=True)
        else:
            rem_col.remove(datablock)
        return True
    except (RuntimeError, ReferenceError, AttributeError) as exc:
        logger.debug("Failed removing %s: %s", label, exc)
        return False


__all__ = [
    "MatrixLike",
    "Vector",
    "count_mesh_triangles",
    "ensure_action_fcurve",
    "ensure_unique_mesh_data",
    "extract_action_fcurves",
    "get_lod_tool",
    "get_scene_cycles",
    "get_scene_eevee",
    "get_socket_default_value",
    "import_scene_asset",
    "recenter_pivot_stationary",
    "run_cleanup_step",
    "safe_invert_matrix",
    "set_node_prop",
    "set_socket_default_value",
]
