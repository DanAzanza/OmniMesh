"""
Unified Headless Fallback & Blender 5.0+ / 5.2 LTS Compatibility Layer for OmniMesh.
Consolidates headless mathematical primitives (Vector, safe_invert_matrix),
Blender 5.2+ Slotted/Layered Action F-Curve re-exports, and RNA compatibility helpers.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence, Sized
import logging
import math
from typing import TYPE_CHECKING, Protocol, TypeVar, cast, runtime_checkable

import numpy as np

from .action_compat import ensure_action_fcurve, extract_action_fcurves
from .exceptions import ImportPipelineError, MaterialError, OmniMeshError, TopologyError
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
            """Pure Python 2D-4D vector fallback for standalone headless test environments."""

            def __new__(cls, coords: Iterable[float | int]) -> _VectorFallback:
                vals = tuple(float(x) for x in coords)
                if not 2 <= len(vals) <= 4:
                    raise ValueError(f"Vector expects 2 to 4 components, got {len(vals)}")
                if not all(math.isfinite(v) for v in vals):
                    raise ValueError(f"Vector components must be finite, got {vals!r}")
                return super().__new__(cls, vals)

            @property
            def x(self) -> float:
                return float(self[0])

            @property
            def y(self) -> float:
                return float(self[1])

            @property
            def z(self) -> float:
                return float(self[2]) if len(self) >= 3 else 0.0

            @property
            def length_squared(self) -> float:
                return float(sum(v * v for v in self))

            @property
            def length(self) -> float:
                return math.sqrt(self.length_squared)

            def copy(self) -> _VectorFallback:
                return _VectorFallback(self)

            def normalized(self) -> _VectorFallback:
                l_val = self.length
                if not math.isfinite(l_val) or l_val < 1e-9:
                    return _VectorFallback((0.0,) * len(self))
                return _VectorFallback(v / l_val for v in self)

            def dot(self, other: Sequence[float]) -> float:
                return float(sum(a * b for a, b in zip(self, other, strict=True)))

            def cross(self, other: Sequence[float]) -> _VectorFallback:
                if len(self) != 3 or len(other) != 3:
                    raise ValueError("cross() requires 3D vectors")
                return _VectorFallback(
                    (
                        self[1] * other[2] - self[2] * other[1],
                        self[2] * other[0] - self[0] * other[2],
                        self[0] * other[1] - self[1] * other[0],
                    )
                )

            def __neg__(self) -> _VectorFallback:
                return _VectorFallback(-v for v in self)

            def __add__(self, other: Sequence[float]) -> _VectorFallback:
                return _VectorFallback(a + b for a, b in zip(self, other, strict=True))

            def __sub__(self, other: Sequence[float]) -> _VectorFallback:
                return _VectorFallback(a - b for a, b in zip(self, other, strict=True))

            def __mul__(self, scalar: float | int) -> _VectorFallback:
                s = float(scalar)
                return _VectorFallback(v * s for v in self)

            def __rmul__(self, scalar: float | int) -> _VectorFallback:
                return self.__mul__(scalar)

            def __truediv__(self, scalar: float | int) -> _VectorFallback:
                s = float(scalar)
                return _VectorFallback(v / s for v in self)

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


class _HasDefaultValueProto(Protocol):
    default_value: object


class _UsersProto(Protocol):
    users: int


def _matrix_fallback(mat: M, identity_fallback: bool) -> M:
    """Returns an identity matrix matching ``mat`` dimensions/type or a safe copy on failure."""
    if identity_fallback:
        if Matrix is not None and isinstance(mat, Matrix):
            dim = len(mat) if isinstance(mat, Sized) else 4
            return cast(M, Matrix.Identity(dim))
        if isinstance(mat, _HasArr) and isinstance(mat.arr, np.ndarray):
            ctor = cast("Callable[[np.ndarray], M]", type(mat))
            return ctor(np.eye(mat.arr.shape[0]))
    return cast(M, mat.copy() if isinstance(mat, _HasCopy) else mat)


def safe_invert_matrix(mat: M | None, *, identity_fallback: bool = True) -> M | None:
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
    except (ValueError, TypeError, AttributeError, RuntimeError) as exc:
        logger.warning("Matrix inversion failed (%s). Returning fallback.", exc)
        return _matrix_fallback(mat, identity_fallback)


def invert_matrix_or_none(mat: M | None) -> M | None:
    """Inverts ``mat`` or returns ``None`` if ``mat`` is missing or singular."""
    if mat is None or not isinstance(mat, _HasInverted):
        return None
    try:
        if isinstance(mat, _HasDeterminant):
            det = mat.determinant()
            if not math.isfinite(det) or abs(det) < 1e-8:
                logger.debug("Singular matrix detected in inversion (det=%s).", det)
                return None
        return cast(M, mat.inverted())
    except (ValueError, TypeError, AttributeError, ZeroDivisionError, RuntimeError) as exc:
        raise OmniMeshError(f"Matrix inversion failed: {exc}. Ensure the transform matrix is valid.") from exc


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
        cast(_HasDefaultValueProto, socket).default_value = value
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
    if owner is None:
        return None
    try:
        return cast("LODToolMetaProtocol | None", getattr(owner, "lod_tool", None))
    except ReferenceError:
        return None


def get_scene_cycles(scene: object | None) -> CyclesSettingsProtocol | None:
    """Retrieves optional Cycles render settings from a Blender Scene."""
    if scene is None:
        return None
    try:
        return cast("CyclesSettingsProtocol | None", getattr(scene, "cycles", None))
    except ReferenceError:
        return None


def get_scene_eevee(scene: object | None) -> EeveeSettingsProtocol | None:
    """Retrieves optional EEVEE render settings from a Blender Scene."""
    if scene is None:
        return None
    try:
        return cast("EeveeSettingsProtocol | None", getattr(scene, "eevee", None))
    except ReferenceError:
        return None


def count_mesh_triangles(mesh_data: bpy.types.Mesh | None) -> int:
    """Computes accurate triangle count in O(1) via loop-poly invariant (n_loops - 2 * n_polys)."""
    if mesh_data is None:
        return 0
    try:
        loops: object = mesh_data.loops
        polys: object = mesh_data.polygons
    except (AttributeError, ReferenceError):
        return 0
    if not isinstance(loops, Sized) or not isinstance(polys, Sized):
        return 0
    n_loops = len(loops)
    n_polys = len(polys)
    if n_polys == 0:
        return 0
    return max(0, n_loops - 2 * n_polys)


def ensure_unique_mesh_data(obj: bpy.types.Object | None) -> bool:
    """Isolates shared multi-user mesh data (Copy-on-Write) prior to in-place mutations."""
    if obj is None:
        return False
    try:
        mesh_data = obj.data
        if mesh_data is None:
            return False
        if mesh_data.users <= 1:
            return True
        copied = mesh_data.copy()
        if copied is None:
            raise TopologyError(f"Failed unlinking multi-user mesh for '{obj.name}': copy() returned None.")
        obj.data = copied
        logger.info("Unlinked multi-user mesh data for '%s' prior to in-place mutation", obj.name)
        return True
    except (RuntimeError, AttributeError, ReferenceError) as exc:
        raise TopologyError(
            f"Failed unlinking multi-user mesh for '{obj}': {exc}. Verify mesh datablock is valid."
        ) from exc


def _compute_local_aabb_center(verts: Iterable[bpy.types.MeshVertex]) -> tuple[float, float, float] | None:
    """Computes local AABB midpoint in one pass, returning None on empty or non-finite vertices."""
    min_x = min_y = min_z = math.inf
    max_x = max_y = max_z = -math.inf
    count = 0
    for v in verts:
        co = v.co
        vx, vy, vz = float(co[0]), float(co[1]), float(co[2])
        if not (math.isfinite(vx) and math.isfinite(vy) and math.isfinite(vz)):
            return None
        if vx < min_x:
            min_x = vx
        if vx > max_x:
            max_x = vx
        if vy < min_y:
            min_y = vy
        if vy > max_y:
            max_y = vy
        if vz < min_z:
            min_z = vz
        if vz > max_z:
            max_z = vz
        count += 1
    if count == 0:
        return None
    return ((min_x + max_x) * 0.5, (min_y + max_y) * 0.5, (min_z + max_z) * 0.5)


def recenter_pivot_stationary(obj: bpy.types.Object | None) -> None:
    """Recenters an object's origin to its local AABB midpoint without moving world geometry."""
    if obj is None or obj.type != "MESH" or obj.data is None:
        return
    if bpy is not None and (Matrix is None or obj.matrix_world is None):
        return
    mesh = cast("bpy.types.Mesh", obj.data)
    if not mesh.vertices or len(mesh.vertices) == 0:
        return

    center_coords = _compute_local_aabb_center(mesh.vertices)
    if center_coords is None:
        return
    center_len = math.sqrt(sum(c * c for c in center_coords))
    if not math.isfinite(center_len) or center_len < 1e-5:
        return

    if not ensure_unique_mesh_data(obj):
        return
    mesh = cast("bpy.types.Mesh", obj.data)
    center_offset = Vector(center_coords) if Vector is not None else center_coords
    for v in mesh.vertices:
        try:
            v.co -= center_offset
        except (TypeError, AttributeError):
            v.co = type(v.co)([v.co[i] - center_coords[i] for i in range(3)])

    if Matrix is not None and obj.matrix_world is not None:
        trans_mat = Matrix.Translation(center_coords)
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
    """Reloads an image buffer from disk, returning False only if ``img`` is None; raises ImportPipelineError on failure."""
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
    "MutableDeformVertProtocol",
    "Vector",
    "count_mesh_triangles",
    "ensure_action_fcurve",
    "ensure_unique_mesh_data",
    "extract_action_fcurves",
    "free_image_buffers",
    "get_lod_tool",
    "get_scene_cycles",
    "get_scene_eevee",
    "get_socket_default_value",
    "invert_matrix_or_none",
    "recenter_pivot_stationary",
    "reload_image_buffer",
    "remove_datablock_safe",
    "run_cleanup_step",
    "safe_free_bmesh",
    "safe_invert_matrix",
    "set_armature_pose_position",
    "set_colorspace_name",
    "set_euler_rotation",
    "set_image_generated_color",
    "set_length_unit",
    "set_node_prop",
    "set_pose_bone_rotation_mode",
    "set_render_engine",
    "set_socket_default_value",
]
