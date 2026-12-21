"""
OmniMesh In-Blender Preview Material Construction for Octahedral Impostors.
Blender 5.0+ & 5.2 LTS Compatible.

Constructs native dynamic shader node networks for in-viewport octahedral tile decoding
and material assignment with zero production transform pollution.
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING

from .compat import (
    reload_image_buffer,
    set_colorspace_name,
    set_node_prop,
    set_socket_default_value,
)
from .exceptions import DependencyInjectionError, ImportPipelineError, ImpostorBakeError
from .impostor_math import normalize_impostor_grid_size
from .io_utils import resolve_blender_path

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import bpy
    from bpy.types import BlendData
else:
    try:
        import bpy
    except ImportError:
        bpy = None
    BlendData = object  # runtime fallback for type annotations


def safe_load_image(
    filepath: str,
    *,
    blend_data: BlendData,
) -> bpy.types.Image | None:
    """
    Loads an image from filepath while preventing duplicate datablocks in Blender.
    Re-uses existing image if already loaded with matching normalized absolute path.
    """
    if blend_data is None:
        raise DependencyInjectionError("safe_load_image requires an explicit blend_data instance.")
    if not bpy or not filepath or not os.path.exists(filepath):
        return None

    abs_target = os.path.normcase(os.path.abspath(filepath))
    blend_fp = blend_data.filepath or ""
    for img in blend_data.images:
        img_fp = img.filepath
        if not img_fp:
            continue
        resolved_fp = resolve_blender_path(
            img_fp,
            blend_fp,
            abspath_fn=bpy.path.abspath,
            fallback_raw_on_unsaved=False,
        )
        if not resolved_fp:
            continue
        if os.path.normcase(os.path.abspath(resolved_fp)) != abs_target:
            continue
        try:
            reload_image_buffer(img)
        except (ImportPipelineError, RuntimeError, ValueError, AttributeError, OSError) as exc:
            raise ImpostorBakeError(
                f"Failed reloading impostor image '{filepath}': {exc}. Verify image file is readable."
            ) from exc
        return img

    try:
        return blend_data.images.load(filepath)
    except (RuntimeError, ValueError, AttributeError, OSError) as exc:
        raise ImpostorBakeError(
            f"Failed loading impostor image '{filepath}': {exc}. Verify image file is readable."
        ) from exc


def _add_math_node(
    nodes: bpy.types.Nodes,
    links: bpy.types.NodeLinks,
    operation: str,
    location: tuple[float, float],
    inputs: tuple[bpy.types.NodeSocket | float | None, ...] = (),
) -> bpy.types.Node:
    """Creates a ShaderNodeMath with clean coordinates, links, and scalar defaults."""
    node = nodes.new(type="ShaderNodeMath")
    set_node_prop(node, "operation", operation)
    node.location = location
    for idx, src in enumerate(inputs):
        if src is None:
            continue
        if isinstance(src, (int, float)):
            set_socket_default_value(node.inputs[idx], float(src))
        else:
            links.new(src, node.inputs[idx])
    return node


def _add_octahedral_map_output(
    nodes: bpy.types.Nodes,
    links: bpy.types.NodeLinks,
    sock_x: bpy.types.NodeSocket,
    sock_y: bpy.types.NodeSocket,
    col_x: float,
) -> tuple[bpy.types.NodeSocket, bpy.types.NodeSocket]:
    """Maps normalized [-1, 1] octahedral coords to [0, 1] tile coordinates."""
    u_coord = _add_math_node(nodes, links, "MULTIPLY_ADD", (col_x, 400), (sock_x, 0.5, 0.5))
    v_coord = _add_math_node(nodes, links, "MULTIPLY_ADD", (col_x, 250), (sock_y, 0.5, 0.5))
    return u_coord.outputs["Value"], v_coord.outputs["Value"]


def _build_view_direction_outputs(
    nodes: bpy.types.Nodes,
    links: bpy.types.NodeLinks,
    view_dir_mode: str,
) -> bpy.types.Node:
    """Builds shader nodes yielding normalized world-space view vector X/Y/Z outputs (surface -> viewer)."""
    if view_dir_mode == "VIEWPORT_INCOMING":
        # Transforming local (0, -1, 0) billboard forward axis to WORLD gives uniform view direction.
        view_vec = nodes.new(type="ShaderNodeVectorTransform")
        view_vec.name = "BillboardWorldViewDir"
        set_node_prop(view_vec, "vector_type", "VECTOR")
        set_node_prop(view_vec, "convert_from", "OBJECT")
        set_node_prop(view_vec, "convert_to", "WORLD")
        set_socket_default_value(view_vec.inputs["Vector"], (0.0, -1.0, 0.0))
        view_vec.location = (-1000, 200)
        dir_src = view_vec.outputs["Vector"]
    else:
        cam_trans = nodes.new(type="ShaderNodeVectorTransform")
        cam_trans.name = "CamWorldPos"
        set_node_prop(cam_trans, "vector_type", "POINT")
        set_node_prop(cam_trans, "convert_from", "CAMERA")
        set_node_prop(cam_trans, "convert_to", "WORLD")
        set_socket_default_value(cam_trans.inputs["Vector"], (0.0, 0.0, 0.0))
        cam_trans.location = (-1200, 280)

        obj_trans = nodes.new(type="ShaderNodeVectorTransform")
        obj_trans.name = "ObjWorldPos"
        set_node_prop(obj_trans, "vector_type", "POINT")
        set_node_prop(obj_trans, "convert_from", "OBJECT")
        set_node_prop(obj_trans, "convert_to", "WORLD")
        set_socket_default_value(obj_trans.inputs["Vector"], (0.0, 0.0, 0.0))
        obj_trans.location = (-1200, 120)

        sub_vec = nodes.new(type="ShaderNodeVectorMath")
        set_node_prop(sub_vec, "operation", "SUBTRACT")
        sub_vec.location = (-1000, 200)
        links.new(cam_trans.outputs["Vector"], sub_vec.inputs[0])
        links.new(obj_trans.outputs["Vector"], sub_vec.inputs[1])
        dir_src = sub_vec.outputs["Vector"]

    v_norm = nodes.new(type="ShaderNodeVectorMath")
    set_node_prop(v_norm, "operation", "NORMALIZE")
    v_norm.location = (-820, 200)
    links.new(dir_src, v_norm.inputs[0])

    sep_v = nodes.new(type="ShaderNodeSeparateXYZ")
    sep_v.location = (-640, 200)
    links.new(v_norm.outputs["Vector"], sep_v.inputs["Vector"])
    return sep_v


def _build_hemi_octahedral_uv(
    nodes: bpy.types.Nodes,
    links: bpy.types.NodeLinks,
    sep_v: bpy.types.Node,
) -> tuple[bpy.types.NodeSocket, bpy.types.NodeSocket]:
    """Maps world-space view direction to upper-hemisphere octahedral (u, v) in [0, 1]^2."""
    abs_x = _add_math_node(nodes, links, "ABSOLUTE", (-600, 400), (sep_v.outputs["X"],))
    abs_y = _add_math_node(nodes, links, "ABSOLUTE", (-600, 250), (sep_v.outputs["Y"],))
    max_z = _add_math_node(nodes, links, "MAXIMUM", (-600, 100), (sep_v.outputs["Z"], 0.001))
    add_xy = _add_math_node(nodes, links, "ADD", (-400, 350), (abs_x.outputs["Value"], abs_y.outputs["Value"]))
    denom = _add_math_node(nodes, links, "ADD", (-220, 350), (add_xy.outputs["Value"], max_z.outputs["Value"]))

    nx = _add_math_node(nodes, links, "DIVIDE", (-40, 400), (sep_v.outputs["X"], denom.outputs["Value"]))
    ny = _add_math_node(nodes, links, "DIVIDE", (-40, 250), (sep_v.outputs["Y"], denom.outputs["Value"]))
    add_nx_ny = _add_math_node(nodes, links, "ADD", (140, 400), (nx.outputs["Value"], ny.outputs["Value"]))
    sub_nx_ny = _add_math_node(nodes, links, "SUBTRACT", (140, 250), (nx.outputs["Value"], ny.outputs["Value"]))
    return _add_octahedral_map_output(nodes, links, add_nx_ny.outputs["Value"], sub_nx_ny.outputs["Value"], 320)


def _build_octahedral_fold_coord(
    nodes: bpy.types.Nodes,
    links: bpy.types.NodeLinks,
    coord_socket: bpy.types.NodeSocket,
    mag_socket: bpy.types.NodeSocket,
    row_y: float,
) -> bpy.types.NodeSocket:
    """Computes folded lower-hemisphere component: (1 - |other|) * sign_ge0(coord)."""
    is_neg = _add_math_node(nodes, links, "LESS_THAN", (-40, row_y), (coord_socket, 0.0))
    sign_ge0 = _add_math_node(nodes, links, "MULTIPLY_ADD", (100, row_y), (is_neg.outputs["Value"], -2.0, 1.0))
    folded = _add_math_node(nodes, links, "MULTIPLY", (240, row_y), (mag_socket, sign_ge0.outputs["Value"]))
    return folded.outputs["Value"]


def _build_octahedral_hemi_select(
    nodes: bpy.types.Nodes,
    links: bpy.types.NodeLinks,
    z_neg_socket: bpy.types.NodeSocket,
    orig_socket: bpy.types.NodeSocket,
    fold_socket: bpy.types.NodeSocket,
    row_y: float,
) -> bpy.types.NodeSocket:
    """Selects folded lower-hemisphere coordinate when z < 0, otherwise upper coordinate."""
    diff = _add_math_node(nodes, links, "SUBTRACT", (380, row_y), (fold_socket, orig_socket))
    sel = _add_math_node(
        nodes,
        links,
        "MULTIPLY_ADD",
        (520, row_y),
        (z_neg_socket, diff.outputs["Value"], orig_socket),
    )
    return sel.outputs["Value"]


def _build_full_octahedral_uv(
    nodes: bpy.types.Nodes,
    links: bpy.types.NodeLinks,
    sep_v: bpy.types.Node,
) -> tuple[bpy.types.NodeSocket, bpy.types.NodeSocket]:
    """Maps world-space view direction to full-sphere octahedral (u, v) in [0, 1]^2."""
    abs_x = _add_math_node(nodes, links, "ABSOLUTE", (-600, 460), (sep_v.outputs["X"],))
    abs_y = _add_math_node(nodes, links, "ABSOLUTE", (-600, 320), (sep_v.outputs["Y"],))
    abs_z = _add_math_node(nodes, links, "ABSOLUTE", (-600, 180), (sep_v.outputs["Z"],))
    add_xy = _add_math_node(nodes, links, "ADD", (-440, 390), (abs_x.outputs["Value"], abs_y.outputs["Value"]))
    l1_raw = _add_math_node(nodes, links, "ADD", (-300, 320), (add_xy.outputs["Value"], abs_z.outputs["Value"]))
    l1_safe = _add_math_node(nodes, links, "MAXIMUM", (-300, 180), (l1_raw.outputs["Value"], 1e-5))

    nx = _add_math_node(nodes, links, "DIVIDE", (-180, 460), (sep_v.outputs["X"], l1_safe.outputs["Value"]))
    ny = _add_math_node(nodes, links, "DIVIDE", (-180, 320), (sep_v.outputs["Y"], l1_safe.outputs["Value"]))

    abs_nx = _add_math_node(nodes, links, "ABSOLUTE", (-180, 160), (nx.outputs["Value"],))
    abs_ny = _add_math_node(nodes, links, "ABSOLUTE", (-180, 20), (ny.outputs["Value"],))
    one_m_ny = _add_math_node(nodes, links, "SUBTRACT", (-180, 620), (1.0, abs_ny.outputs["Value"]))
    one_m_nx = _add_math_node(nodes, links, "SUBTRACT", (-180, -120), (1.0, abs_nx.outputs["Value"]))

    ox_sock = _build_octahedral_fold_coord(nodes, links, nx.outputs["Value"], one_m_ny.outputs["Value"], 520)
    oy_sock = _build_octahedral_fold_coord(nodes, links, ny.outputs["Value"], one_m_nx.outputs["Value"], 120)
    z_neg = _add_math_node(nodes, links, "LESS_THAN", (240, 300), (sep_v.outputs["Z"], 0.0))

    final_nx = _build_octahedral_hemi_select(nodes, links, z_neg.outputs["Value"], nx.outputs["Value"], ox_sock, 460)
    final_ny = _build_octahedral_hemi_select(nodes, links, z_neg.outputs["Value"], ny.outputs["Value"], oy_sock, 220)
    return _add_octahedral_map_output(nodes, links, final_nx, final_ny, 680)


def _create_atlas_tex_node(
    nodes: bpy.types.Nodes,
    links: bpy.types.NodeLinks,
    comb_uv: bpy.types.Node,
    *,
    name: str,
    label: str,
    image: bpy.types.Image | None,
    colorspace: str | None,
    location: tuple[float, float],
) -> bpy.types.Node:
    """Creates, configures, and UV-links a single clipped atlas Image Texture node."""
    if image is not None and colorspace is not None:
        set_colorspace_name(image.colorspace_settings, colorspace)
    tex_node = nodes.new(type="ShaderNodeTexImage")
    tex_node.name = name
    tex_node.label = label
    set_node_prop(tex_node, "extension", "CLIP")
    if image is not None:
        set_node_prop(tex_node, "image", image)
    tex_node.mute = image is None
    tex_node.location = location
    links.new(comb_uv.outputs["Vector"], tex_node.inputs["Vector"])
    return tex_node


def _wire_normal_map(
    nodes: bpy.types.Nodes,
    links: bpy.types.NodeLinks,
    tex_norm: bpy.types.Node,
    bsdf: bpy.types.Node,
    engine_key: str,
) -> None:
    """Wires Normal Map texture into Principled BSDF with DX/UE5 green-channel flip when required."""
    norm_map = nodes.new(type="ShaderNodeNormalMap")
    norm_map.location = (880, -150)

    if engine_key in {"UE5", "DIRECTX"}:
        sep_col = nodes.new(type="ShaderNodeSeparateColor")
        sep_col.location = (700, -150)
        inv_green = _add_math_node(nodes, links, "SUBTRACT", (700, -320), (1.0, sep_col.outputs["Green"]))
        comb_col = nodes.new(type="ShaderNodeCombineColor")
        comb_col.location = (700, 0)

        links.new(tex_norm.outputs["Color"], sep_col.inputs["Color"])
        links.new(sep_col.outputs["Red"], comb_col.inputs["Red"])
        links.new(inv_green.outputs["Value"], comb_col.inputs["Green"])
        links.new(sep_col.outputs["Blue"], comb_col.inputs["Blue"])
        links.new(comb_col.outputs["Color"], norm_map.inputs["Color"])
    else:
        links.new(tex_norm.outputs["Color"], norm_map.inputs["Color"])

    links.new(norm_map.outputs["Normal"], bsdf.inputs["Normal"])


def _wire_orm_map(
    nodes: bpy.types.Nodes,
    links: bpy.types.NodeLinks,
    tex_orm: bpy.types.Node,
    bsdf: bpy.types.Node,
    engine_key: str,
) -> None:
    """Wires ORM / MaskMap channels according to target engine packing convention."""
    sep_orm = nodes.new(type="ShaderNodeSeparateColor")
    sep_orm.location = (720, -450)
    links.new(tex_orm.outputs["Color"], sep_orm.inputs["Color"])

    if engine_key in {"UNITY_6", "UNITY"}:
        links.new(sep_orm.outputs["Red"], bsdf.inputs["Metallic"])
        inv_smooth = nodes.new(type="ShaderNodeInvert")
        inv_smooth.location = (900, -450)
        links.new(tex_orm.outputs["Alpha"], inv_smooth.inputs["Color"])
        links.new(inv_smooth.outputs["Color"], bsdf.inputs["Roughness"])
    else:
        links.new(sep_orm.outputs["Green"], bsdf.inputs["Roughness"])
        links.new(sep_orm.outputs["Blue"], bsdf.inputs["Metallic"])


def _wire_octahedral_textures(
    nodes: bpy.types.Nodes,
    links: bpy.types.NodeLinks,
    comb_uv: bpy.types.Node,
    bsdf: bpy.types.Node,
    base_color_path: str,
    normal_path: str | None,
    orm_path: str | None,
    target_engine: str,
    allow_unbound_tex_nodes: bool,
    blend_data: BlendData,
) -> None:
    """Creates and links Tex_BaseColor, Tex_Normal, and Tex_ORM for octahedral evaluation."""
    engine_key = (target_engine or "UE5").upper()

    base_img = safe_load_image(base_color_path, blend_data=blend_data) if base_color_path else None
    if base_img is not None or allow_unbound_tex_nodes:
        tex_base = _create_atlas_tex_node(
            nodes,
            links,
            comb_uv,
            name="Tex_BaseColor",
            label="Base Color & Alpha",
            image=base_img,
            colorspace="sRGB",
            location=(540, 200),
        )
        links.new(tex_base.outputs["Color"], bsdf.inputs["Base Color"])
        links.new(tex_base.outputs["Alpha"], bsdf.inputs["Alpha"])

    norm_img = safe_load_image(normal_path, blend_data=blend_data) if normal_path else None
    if norm_img is not None or allow_unbound_tex_nodes:
        tex_norm = _create_atlas_tex_node(
            nodes,
            links,
            comb_uv,
            name="Tex_Normal",
            label="Normal Map",
            image=norm_img,
            colorspace="Non-Color",
            location=(540, -150),
        )
        _wire_normal_map(nodes, links, tex_norm, bsdf, engine_key)

    orm_img = safe_load_image(orm_path, blend_data=blend_data) if orm_path else None
    if orm_img is not None or allow_unbound_tex_nodes:
        tex_orm = _create_atlas_tex_node(
            nodes,
            links,
            comb_uv,
            name="Tex_ORM",
            label="ORM / MaskMap",
            image=orm_img,
            colorspace="Non-Color",
            location=(540, -450),
        )
        _wire_orm_map(nodes, links, tex_orm, bsdf, engine_key)


def _build_atlas_tile_uv(
    nodes: bpy.types.Nodes,
    links: bpy.types.NodeLinks,
    u_socket: bpy.types.NodeSocket,
    v_socket: bpy.types.NodeSocket,
    grid_size: int,
) -> bpy.types.Node:
    """Computes final atlas tile UV coordinates with [0.004, 0.996] anti-bleed clamping."""
    mul_u = _add_math_node(nodes, links, "MULTIPLY", (-600, -100), (u_socket, float(grid_size)))
    floor_col = _add_math_node(nodes, links, "FLOOR", (-460, -100), (mul_u.outputs["Value"],))
    col = nodes.new(type="ShaderNodeClamp")
    set_socket_default_value(col.inputs["Min"], 0.0)
    set_socket_default_value(col.inputs["Max"], float(max(0, grid_size - 1)))
    col.location = (-320, -100)
    links.new(floor_col.outputs["Value"], col.inputs["Value"])

    mul_v = _add_math_node(nodes, links, "MULTIPLY", (-600, -250), (v_socket, float(grid_size)))
    floor_row = _add_math_node(nodes, links, "FLOOR", (-460, -250), (mul_v.outputs["Value"],))
    row = nodes.new(type="ShaderNodeClamp")
    set_socket_default_value(row.inputs["Min"], 0.0)
    set_socket_default_value(row.inputs["Max"], float(max(0, grid_size - 1)))
    row.location = (-320, -250)
    links.new(floor_row.outputs["Value"], row.inputs["Value"])

    row_blender = _add_math_node(nodes, links, "SUBTRACT", (-160, -250), (float(grid_size - 1), row.outputs["Result"]))

    tex_coord = nodes.new(type="ShaderNodeTexCoord")
    tex_coord.location = (-600, -400)
    sep_uv = nodes.new(type="ShaderNodeSeparateXYZ")
    sep_uv.location = (-400, -400)
    links.new(tex_coord.outputs["UV"], sep_uv.inputs["Vector"])

    clamp_u_sub = nodes.new(type="ShaderNodeClamp")
    set_socket_default_value(clamp_u_sub.inputs["Min"], 0.004)
    set_socket_default_value(clamp_u_sub.inputs["Max"], 0.996)
    clamp_u_sub.location = (-220, -400)
    links.new(sep_uv.outputs["X"], clamp_u_sub.inputs["Value"])

    clamp_v_sub = nodes.new(type="ShaderNodeClamp")
    set_socket_default_value(clamp_v_sub.inputs["Min"], 0.004)
    set_socket_default_value(clamp_v_sub.inputs["Max"], 0.996)
    clamp_v_sub.location = (-220, -550)
    links.new(sep_uv.outputs["Y"], clamp_v_sub.inputs["Value"])

    add_u = _add_math_node(nodes, links, "ADD", (-40, -100), (clamp_u_sub.outputs["Result"], col.outputs["Result"]))
    final_u = _add_math_node(nodes, links, "DIVIDE", (140, -100), (add_u.outputs["Value"], float(grid_size)))
    add_v = _add_math_node(
        nodes, links, "ADD", (-40, -250), (clamp_v_sub.outputs["Result"], row_blender.outputs["Value"])
    )
    final_v = _add_math_node(nodes, links, "DIVIDE", (140, -250), (add_v.outputs["Value"], float(grid_size)))

    comb_uv = nodes.new(type="ShaderNodeCombineXYZ")
    comb_uv.location = (320, -150)
    links.new(final_u.outputs["Value"], comb_uv.inputs["X"])
    links.new(final_v.outputs["Value"], comb_uv.inputs["Y"])
    return comb_uv


def _init_preview_material_surface(
    blend_data: BlendData,
    mat_name: str,
    view_dir_mode: str,
) -> bpy.types.Material:
    mat = blend_data.materials.get(mat_name) or blend_data.materials.new(mat_name)
    mat.use_nodes = True
    mat.surface_render_method = "BLENDED"
    mat.use_transparent_shadow = True
    mat.use_backface_culling = view_dir_mode != "VIEWPORT_INCOMING"
    if mat.node_tree:
        mat.node_tree.nodes.clear()
    return mat


def create_octahedral_preview_material(
    mat_name: str,
    base_color_path: str,
    normal_path: str | None = None,
    orm_path: str | None = None,
    grid_size: int = 8,
    target_engine: str = "UE5",
    mode: str = "OCTAHEDRAL_HEMI",
    view_dir_mode: str = "CAMERA_TRANSFORM",
    allow_unbound_tex_nodes: bool = False,
    *,
    blend_data: BlendData,
) -> bpy.types.Material | None:
    """
    Constructs a native Blender Shader Node material that evaluates the hemi or full-sphere
    octahedral projection dynamically on the GPU in real-time.
    """
    if blend_data is None:
        raise DependencyInjectionError("create_octahedral_preview_material requires an explicit blend_data instance.")
    grid_size = normalize_impostor_grid_size(grid_size)
    if not bpy:
        return None

    mat = _init_preview_material_surface(blend_data, mat_name, view_dir_mode)
    if not mat.node_tree:
        return mat
    nodes, links = mat.node_tree.nodes, mat.node_tree.links

    out_node = nodes.new(type="ShaderNodeOutputMaterial")
    out_node.location = (1400, 0)
    bsdf = nodes.new(type="ShaderNodeBsdfPrincipled")
    bsdf.location = (1100, 0)
    links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])

    sep_v = _build_view_direction_outputs(nodes, links, view_dir_mode)
    u_socket, v_socket = (
        _build_full_octahedral_uv(nodes, links, sep_v)
        if mode == "OCTAHEDRAL_SPHERE"
        else _build_hemi_octahedral_uv(nodes, links, sep_v)
    )
    comb_uv = _build_atlas_tile_uv(nodes, links, u_socket, v_socket, grid_size)
    _wire_octahedral_textures(
        nodes=nodes,
        links=links,
        comb_uv=comb_uv,
        bsdf=bsdf,
        base_color_path=base_color_path,
        normal_path=normal_path,
        orm_path=orm_path,
        target_engine=target_engine,
        allow_unbound_tex_nodes=allow_unbound_tex_nodes,
        blend_data=blend_data,
    )
    return mat


__all__ = [
    "safe_load_image",
    "create_octahedral_preview_material",
]
