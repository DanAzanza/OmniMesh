"""
OmniMesh Multi-Engine Material Preset Generator.
Generates production-grade PBR, Glass, Decal, Invisible/Collision, and Emissive materials
using native Blender Principled BSDF node trees compatible across Blender 3.6 - 5.2 LTS,
with engine-specific metadata tags for MSFS, Unreal Engine 5, and Unity 6.
"""

from __future__ import annotations

from collections.abc import Container
import logging
from typing import TYPE_CHECKING, Any, Optional, Protocol, Sequence, cast, runtime_checkable

from .compat import ensure_unique_mesh_data, set_socket_default_value
from .exceptions import MaterialError


@runtime_checkable
class _HasBlRnaPropertiesProto(Protocol):
    @property
    def properties(self) -> object: ...


@runtime_checkable
class _HasBlRnaProto(Protocol):
    @property
    def bl_rna(self) -> object: ...


logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import bpy
    from bpy.types import BlendData, Material, Node, Object, ShaderNodeBsdfPrincipled
else:
    try:
        import bpy
        from bpy.types import BlendData, Material, Node, Object, ShaderNodeBsdfPrincipled
    except ImportError:
        bpy = None
        BlendData = object
        Material = object
        Node = object
        Object = object
        ShaderNodeBsdfPrincipled = object


def set_principled_socket(
    node: Node | None,
    name_v1: str,
    name_v2: str,
    value: float | int | Sequence[float],
) -> bool:
    """
    Safely assigns a socket value on Principled BSDF supporting both v1 (Blender < 4.0)
    and v2 (Blender 4.0+) socket names.
    """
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
    """
    Configures material transparency and shadow method across render engines,
    using Blender 5.0+ EEVEE Next surface render properties.
    """
    if not mat:
        return

    # Blender 5.0+ EEVEE Next API
    mat.surface_render_method = "BLENDED" if mode in ("BLEND", "HASHED") else "DITHERED"
    mat.use_transparent_shadow = shadow != "NONE"


def get_or_create_principled_node(mat: Material | None) -> Optional[Node]:
    """Retrieves or creates the primary Principled BSDF node in a material node tree."""
    if not mat or not mat.node_tree:
        return None

    tree = mat.node_tree
    # Find existing Principled BSDF
    for node in tree.nodes:
        if node.type == "BSDF_PRINCIPLED":
            return node

    # Create new Principled BSDF if absent
    try:
        bsdf = tree.nodes.new(type="ShaderNodeBsdfPrincipled")
        output = tree.nodes.get("Material Output")
        if not output:
            output = tree.nodes.new(type="ShaderNodeOutputMaterial")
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
    if isinstance(mat, _HasBlRnaProto):
        bl_rna = mat.bl_rna
        if isinstance(bl_rna, _HasBlRnaPropertiesProto) and isinstance(bl_rna.properties, Container):
            if "msfs_material_type" in bl_rna.properties:
                cast("Any", mat).msfs_material_type = mat_type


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
    if not bpy or not blend_data or blend_data.materials is None:
        return None

    bdata_mats = blend_data.materials

    clean_name = str(material_name).strip() or f"Mat_{preset_type}"
    mat = bdata_mats.get(clean_name)
    if not mat:
        mat = bdata_mats.new(name=clean_name)

    mat.use_nodes = True
    bsdf = get_or_create_principled_node(mat)
    col_rgba = (
        float(base_color[0]),
        float(base_color[1]),
        float(base_color[2]),
        float(base_color[3]) if len(base_color) > 3 else 1.0,
    )

    # Base PBR properties
    set_principled_socket(bsdf, "Base Color", "Base Color", col_rgba)
    set_principled_socket(bsdf, "Roughness", "Roughness", float(roughness))
    set_principled_socket(bsdf, "Metallic", "Metallic", float(metallic))

    # Engine-agnostic tag
    mat["_omnimesh_shader_preset"] = preset_type

    if preset_type == "PBR_STANDARD":
        set_principled_socket(bsdf, "Alpha", "Alpha", 1.0)
        set_principled_socket(bsdf, "Transmission", "Transmission Weight", 0.0)
        configure_material_transparency(mat, mode="OPAQUE", shadow="OPAQUE")
        _set_msfs_material_type(mat, 1)

    elif preset_type == "GLASS_TRANSPARENT":
        set_principled_socket(bsdf, "Alpha", "Alpha", 1.0)
        set_principled_socket(bsdf, "Transmission", "Transmission Weight", 1.0)
        set_principled_socket(bsdf, "Roughness", "Roughness", max(0.01, min(0.15, float(roughness))))
        set_principled_socket(bsdf, "IOR", "IOR", 1.52)
        configure_material_transparency(mat, mode="BLEND", shadow="NONE")
        mat["_omnimesh_translucent"] = True
        _set_msfs_material_type(mat, 4)

    elif preset_type == "FLOATING_DECAL":
        alpha_val = min(col_rgba[3], 0.99)
        set_principled_socket(bsdf, "Alpha", "Alpha", alpha_val)
        set_principled_socket(bsdf, "Transmission", "Transmission Weight", 0.0)
        configure_material_transparency(mat, mode="BLEND", shadow="NONE")
        mat["_omnimesh_decal"] = True
        _set_msfs_material_type(mat, 2)

    elif preset_type == "INVISIBLE_COLLIDER":
        set_principled_socket(bsdf, "Alpha", "Alpha", 0.0)
        set_principled_socket(bsdf, "Transmission", "Transmission Weight", 0.0)
        configure_material_transparency(mat, mode="BLEND", shadow="NONE")
        mat["_omnimesh_invisible"] = True
        _set_msfs_material_type(mat, 12)

    elif preset_type == "EMISSIVE_LIGHT":
        set_principled_socket(bsdf, "Alpha", "Alpha", 1.0)
        set_principled_socket(bsdf, "Emission", "Emission Color", col_rgba)
        set_principled_socket(bsdf, "Emission Strength", "Emission Strength", float(emission_strength))
        configure_material_transparency(mat, mode="OPAQUE", shadow="OPAQUE")
        mat["_omnimesh_emissive"] = True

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
