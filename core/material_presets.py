"""
OmniMesh Multi-Engine Material Preset Generator.
Generates production-grade PBR, Glass, Decal, Invisible/Collision, and Emissive materials
using native Blender Principled BSDF node trees compatible with Blender 5.0+,
with engine-specific metadata tags for MSFS, Unreal Engine 5, and Unity 6.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Protocol, cast

from .compat import ensure_unique_mesh_data, set_socket_default_value
from .exceptions import DependencyInjectionError, MaterialError
from .material_hasher import find_active_output_node

if TYPE_CHECKING:
    import bpy
    from bpy.types import BlendData, Material, Node
else:
    try:
        import bpy
        from bpy.types import BlendData, Material, Node
    except ImportError:
        bpy = None
        BlendData = object
        Material = object
        Node = object


class _BlRnaCollectionProto(Protocol):
    def __contains__(self, key: object, /) -> bool: ...


class _HasBlRnaPropertiesProto(Protocol):
    @property
    def properties(self) -> _BlRnaCollectionProto: ...


class _HasBlRnaProto(Protocol):
    @property
    def bl_rna(self) -> _HasBlRnaPropertiesProto: ...


class _MsfsMaterialTypeProto(Protocol):
    msfs_material_type: int


_VALID_TRANSPARENCY_MODES = frozenset({"OPAQUE", "BLEND", "HASHED", "DITHERED", "BLENDED"})
_TRANSIENT_OMNIMESH_TAGS = (
    "_omnimesh_translucent",
    "_omnimesh_decal",
    "_omnimesh_invisible",
    "_omnimesh_emissive",
)


def set_principled_socket(
    node: Node | None,
    name_v1: str,
    name_v2: str,
    value: float | int | Sequence[float],
) -> bool:
    """Safely assigns a socket value on Principled BSDF matching v2 or v1 socket names."""
    if not node or node.inputs is None:
        return False

    socket = node.inputs.get(name_v2) or node.inputs.get(name_v1)
    if socket is not None:
        return set_socket_default_value(socket, value)
    return False


def configure_material_transparency(
    mat: Material | None,
    mode: str = "BLEND",
    shadow: str = "NONE",
) -> None:
    """Configures material transparency and shadow method using Blender 5.0+ surface render properties."""
    if not mat:
        return
    if mode not in _VALID_TRANSPARENCY_MODES:
        raise MaterialError(f"Unsupported transparency mode: {mode!r}")

    mat.surface_render_method = "BLENDED" if mode in ("BLEND", "HASHED", "BLENDED") else "DITHERED"
    mat.use_transparent_shadow = shadow != "NONE"


def get_or_create_principled_node(mat: Material | None) -> Node | None:
    """Retrieves or creates the primary Principled BSDF node in a material node tree."""
    if not mat or not mat.node_tree:
        return None

    tree = mat.node_tree
    for node in tree.nodes:
        if node.type == "BSDF_PRINCIPLED":
            return node

    try:
        bsdf = tree.nodes.new(type="ShaderNodeBsdfPrincipled")
        output = find_active_output_node(tree.nodes) or tree.nodes.new(type="ShaderNodeOutputMaterial")
        sock_bsdf = bsdf.outputs.get("BSDF")
        sock_surf = output.inputs.get("Surface")
        if sock_bsdf is not None and sock_surf is not None:
            tree.links.new(sock_bsdf, sock_surf)
        return bsdf
    except (RuntimeError, ValueError, AttributeError) as exc:
        raise MaterialError(f"Could not instantiate Principled BSDF: {exc}.") from exc


def _set_msfs_material_type(mat: Material, mat_type: int) -> None:
    """Assigns MSFS material type both as custom property and RNA property when available."""
    mat["msfs_material_type"] = mat_type
    try:
        props = cast(_HasBlRnaProto, mat).bl_rna.properties
        if "msfs_material_type" in props:
            cast(_MsfsMaterialTypeProto, mat).msfs_material_type = mat_type
    except (AttributeError, TypeError):
        return


def _clear_preset_state(mat: Material, bsdf: Node | None) -> None:
    """Clears prior OmniMesh semantic tags and resets emission/transmission defaults before applying a preset."""
    for tag in _TRANSIENT_OMNIMESH_TAGS:
        try:
            if tag in mat:
                del mat[tag]
        except (TypeError, KeyError, AttributeError):
            continue
    set_principled_socket(bsdf, "Emission Strength", "Emission Strength", 0.0)
    set_principled_socket(bsdf, "Transmission", "Transmission Weight", 0.0)


def _apply_pbr_standard(
    mat: Material, bsdf: Node | None, _col: tuple[float, float, float, float], _rough: float, _emit: float
) -> None:
    set_principled_socket(bsdf, "Alpha", "Alpha", 1.0)
    configure_material_transparency(mat, mode="OPAQUE", shadow="OPAQUE")
    _set_msfs_material_type(mat, 1)


def _apply_glass_transparent(
    mat: Material, bsdf: Node | None, _col: tuple[float, float, float, float], rough: float, _emit: float
) -> None:
    set_principled_socket(bsdf, "Alpha", "Alpha", 1.0)
    set_principled_socket(bsdf, "Transmission", "Transmission Weight", 1.0)
    set_principled_socket(bsdf, "Roughness", "Roughness", max(0.01, min(0.15, float(rough))))
    set_principled_socket(bsdf, "IOR", "IOR", 1.52)
    configure_material_transparency(mat, mode="BLEND", shadow="NONE")
    mat["_omnimesh_translucent"] = True
    _set_msfs_material_type(mat, 4)


def _apply_floating_decal(
    mat: Material, bsdf: Node | None, col: tuple[float, float, float, float], _rough: float, _emit: float
) -> None:
    set_principled_socket(bsdf, "Alpha", "Alpha", min(col[3], 0.99))
    configure_material_transparency(mat, mode="BLEND", shadow="NONE")
    mat["_omnimesh_decal"] = True
    _set_msfs_material_type(mat, 2)


def _apply_invisible_collider(
    mat: Material, bsdf: Node | None, _col: tuple[float, float, float, float], _rough: float, _emit: float
) -> None:
    set_principled_socket(bsdf, "Alpha", "Alpha", 0.0)
    configure_material_transparency(mat, mode="BLEND", shadow="NONE")
    mat["_omnimesh_invisible"] = True
    _set_msfs_material_type(mat, 12)


def _apply_emissive_light(
    mat: Material, bsdf: Node | None, col: tuple[float, float, float, float], _rough: float, emit: float
) -> None:
    set_principled_socket(bsdf, "Alpha", "Alpha", 1.0)
    set_principled_socket(bsdf, "Emission", "Emission Color", col)
    set_principled_socket(bsdf, "Emission Strength", "Emission Strength", float(emit))
    configure_material_transparency(mat, mode="OPAQUE", shadow="OPAQUE")
    mat["_omnimesh_emissive"] = True
    _set_msfs_material_type(mat, 1)


_PresetHandler = Callable[[Material, Node | None, tuple[float, float, float, float], float, float], None]
_PRESET_HANDLERS: dict[str, _PresetHandler] = {
    "PBR_STANDARD": _apply_pbr_standard,
    "GLASS_TRANSPARENT": _apply_glass_transparent,
    "FLOATING_DECAL": _apply_floating_decal,
    "INVISIBLE_COLLIDER": _apply_invisible_collider,
    "EMISSIVE_LIGHT": _apply_emissive_light,
}


def create_or_update_material_preset(
    material_name: str,
    preset_type: str,
    base_color: Sequence[float] = (0.8, 0.8, 0.8, 1.0),
    roughness: float = 0.4,
    metallic: float = 0.0,
    emission_strength: float = 5.0,
    *,
    blend_data: BlendData,
) -> Material | None:
    """
    Creates or updates a Blender Material datablock configured according to the selected preset.

    Supported Presets:
        - PBR_STANDARD: Standard opaque metallic-roughness PBR.
        - GLASS_TRANSPARENT: Physical refractive glass with zero shadows and high transmission.
        - FLOATING_DECAL: Decal shader with polygon offset and OmniMesh decimation protection.
        - INVISIBLE_COLLIDER: Zero-opacity trigger / mouse collision volume.
        - EMISSIVE_LIGHT: High-intensity emissive lamp material for instruments / bloom.
    """
    if blend_data is None:
        raise DependencyInjectionError("blend_data is required for create_or_update_material_preset.")
    if preset_type not in _PRESET_HANDLERS:
        raise MaterialError(f"Unsupported material preset type: {preset_type!r}")
    if len(base_color) < 3:
        raise MaterialError(f"base_color must contain at least 3 channels, got {len(base_color)}.")
    if not bpy or blend_data.materials is None:
        return None

    bdata_mats = blend_data.materials
    clean_name = str(material_name).strip() or f"Mat_{preset_type}"
    mat = bdata_mats.get(clean_name) or bdata_mats.new(name=clean_name)
    if not mat.use_nodes:
        mat.use_nodes = True

    bsdf = get_or_create_principled_node(mat)
    col_rgba = (
        float(base_color[0]),
        float(base_color[1]),
        float(base_color[2]),
        float(base_color[3]) if len(base_color) > 3 else 1.0,
    )

    _clear_preset_state(mat, bsdf)
    set_principled_socket(bsdf, "Base Color", "Base Color", col_rgba)
    set_principled_socket(bsdf, "Roughness", "Roughness", float(roughness))
    set_principled_socket(bsdf, "Metallic", "Metallic", float(metallic))
    mat["_omnimesh_shader_preset"] = preset_type

    _PRESET_HANDLERS[preset_type](mat, bsdf, col_rgba, roughness, emission_strength)
    return mat


def assign_material_to_objects(mat: Material | None, objects: Sequence[bpy.types.Object]) -> int:
    """Assigns the given material to the primary material slot of all valid mesh objects."""
    if not mat or not objects:
        return 0

    count = 0
    for obj in objects:
        if not obj or obj.type != "MESH" or obj.data is None:
            continue
        ensure_unique_mesh_data(obj)
        mesh = cast("bpy.types.Mesh", obj.data)
        if mesh.materials is None:
            continue

        if len(mesh.materials) == 0:
            mesh.materials.append(mat)
        else:
            mesh.materials[0] = mat
        count += 1
    return count
