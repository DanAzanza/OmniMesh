"""
Structural Material & Shader Node Graph Signature Builder for OmniMesh.
Computes deterministic, hashable nested-tuple signatures of material shader
pipelines while ignoring UI layout coordinates, node names, and window state,
and distinguishing swapped input branches.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, cast

from .compat import get_socket_default_value
from .io_utils import resolve_blender_path

if TYPE_CHECKING:
    import bpy
else:
    try:
        import bpy
    except ImportError:
        bpy = None


def find_active_output_node(nodes: Iterable[bpy.types.Node]) -> bpy.types.Node | None:
    """Finds the active OUTPUT_MATERIAL node in a shader tree, falling back to the first output."""
    fallback_out: bpy.types.Node | None = None
    for node in nodes:
        if node.type != "OUTPUT_MATERIAL":
            continue
        if fallback_out is None:
            fallback_out = node
        try:
            if cast("bpy.types.ShaderNodeOutputMaterial", node).is_active_output:
                return node
        except AttributeError:
            continue
    return fallback_out


def _build_non_node_signature(mat: bpy.types.Material | None) -> tuple[object, ...]:
    diffuse = (
        cast("Iterable[float]", mat.diffuse_color)
        if (mat is not None and mat.diffuse_color is not None)
        else (0.8, 0.8, 0.8, 1.0)
    )
    try:
        diff_tuple = tuple(round(float(c), 4) for c in list(diffuse)[:4])
    except (TypeError, IndexError, ValueError):
        diff_tuple = (0.8, 0.8, 0.8, 1.0)
    surface_method = ""
    backface = False
    if mat is not None:
        try:
            surf_val = mat.surface_render_method
            surface_method = str(surf_val) if surf_val is not None else ""
        except AttributeError:
            surface_method = ""
        try:
            backface = bool(mat.use_backface_culling)
        except AttributeError:
            backface = False
    return ("NON_NODE", diff_tuple, surface_method, backface)


def _extract_tex_image_props(node: bpy.types.Node, blend_filepath: str) -> tuple[tuple[str, object], ...]:
    props: dict[str, object] = {}
    tex_n = cast("bpy.types.ShaderNodeTexImage", node)
    try:
        if tex_n.interpolation is not None:
            props["interpolation"] = str(tex_n.interpolation)
        if tex_n.projection is not None:
            props["projection"] = str(tex_n.projection)
        if tex_n.extension is not None:
            props["extension"] = str(tex_n.extension)
    except AttributeError:
        props = {}

    img = tex_n.image
    if img is None:
        return tuple(sorted(props.items()))
    filepath = img.filepath or ""
    if filepath:
        resolved_fp = resolve_blender_path(
            filepath,
            blend_filepath=blend_filepath,
            abspath_fn=bpy.path.abspath if bpy else None,
            fallback_raw_on_unsaved=True,
        )
        if resolved_fp:
            filepath = resolved_fp
    props["image_filepath"] = filepath or img.name
    sz = list(cast("Iterable[int]", img.size)) if img.size is not None else []
    props["image_size"] = (int(sz[0]), int(sz[1])) if len(sz) >= 2 else (0, 0)
    if img.colorspace_settings:
        props["image_colorspace"] = img.colorspace_settings.name
    return tuple(sorted(props.items()))


def _extract_color_ramp_props(node: bpy.types.Node) -> tuple[tuple[str, object], ...]:
    try:
        ramp = cast("bpy.types.ShaderNodeValToRGB", node).color_ramp
        if ramp is None:
            return ()
        stops: list[tuple[float, tuple[float, ...]]] = []
        for el in ramp.elements:
            rgba = tuple(round(float(c), 5) for c in list(cast("Iterable[float]", el.color))[:4])
            stops.append((round(float(el.position), 5), rgba))
        return (("elements", tuple(stops)), ("interpolation", str(ramp.interpolation)))
    except (AttributeError, TypeError, ValueError):
        return ()


def _extract_node_properties(node: bpy.types.Node, blend_filepath: str) -> tuple[tuple[str, object], ...]:
    ntype = str(node.type)
    if ntype == "TEX_IMAGE":
        return _extract_tex_image_props(node, blend_filepath)
    if ntype == "VALTORGB":
        return _extract_color_ramp_props(node)
    try:
        if ntype in ("MATH", "VECT_MATH"):
            math_n = cast("bpy.types.ShaderNodeMath", node)
            return (("operation", str(math_n.operation)), ("use_clamp", bool(math_n.use_clamp)))
        if ntype == "MIX":
            mix_n = cast("bpy.types.ShaderNodeMix", node)
            return (
                ("blend_type", str(mix_n.blend_type)),
                ("clamp_factor", bool(mix_n.clamp_factor)),
                ("clamp_result", bool(mix_n.clamp_result)),
                ("data_type", str(mix_n.data_type)),
            )
        if ntype == "GROUP":
            tree = cast("bpy.types.ShaderNodeGroup", node).node_tree
            return (("group_tree", str(tree.name) if tree is not None else ""),)
        if ntype == "MAP_RANGE":
            mr_n = cast("bpy.types.ShaderNodeMapRange", node)
            return (
                ("clamp", bool(mr_n.clamp)),
                ("data_type", str(mr_n.data_type)),
                ("interpolation_type", str(mr_n.interpolation_type)),
            )
        if ntype == "NORMAL_MAP":
            nm_n = cast("bpy.types.ShaderNodeNormalMap", node)
            return (("space", str(nm_n.space)), ("uv_map", str(nm_n.uv_map)))
        if ntype in ("SEPARATE_COLOR", "COMBINE_COLOR"):
            col_n = cast("bpy.types.ShaderNodeSeparateColor", node)
            return (("mode", str(col_n.mode)),)
    except AttributeError:
        return ()
    return ()


def _extract_input_defaults(node: bpy.types.Node) -> tuple[tuple[str, object], ...]:
    input_defaults: dict[str, object] = {}
    for idx, sock in enumerate(node.inputs or ()):
        if sock.is_linked:
            continue
        val = get_socket_default_value(sock, None)
        if val is None:
            continue
        key = f"{idx}:{sock.name}"
        if isinstance(val, Iterable) and not isinstance(val, (str, bytes)):
            try:
                input_defaults[key] = tuple(round(float(v), 5) for v in val)
            except (ValueError, TypeError):
                input_defaults[key] = str(val)
        elif isinstance(val, (int, float)) and not isinstance(val, bool):
            input_defaults[key] = round(float(val), 5)
        elif isinstance(val, str):
            input_defaults[key] = val
    return tuple(sorted(input_defaults.items()))


def _build_node_signature(
    node: bpy.types.Node,
    blend_filepath: str,
    visiting: set[int],
    memo: dict[int, tuple[object, ...]],
) -> tuple[object, ...]:
    nid = id(node)
    if nid in memo:
        return memo[nid]
    if nid in visiting:
        return ("CYCLE",)
    visiting.add(nid)
    edges: list[tuple[int, str, str, tuple[object, ...]]] = []
    for idx, sock in enumerate(node.inputs or ()):
        for link in sock.links or ():
            from_node = link.from_node
            if from_node is None:
                continue
            child_sig = _build_node_signature(from_node, blend_filepath, visiting, memo)
            from_sock_name = str(link.from_socket.name if link.from_socket else "")
            edges.append((idx, str(sock.name), from_sock_name, child_sig))
    visiting.remove(nid)
    edges.sort(key=lambda e: (e[0], e[1], e[2], repr(e[3])))
    sig: tuple[object, ...] = (
        str(node.type),
        _extract_node_properties(node, blend_filepath),
        _extract_input_defaults(node),
        tuple(edges),
    )
    memo[nid] = sig
    return sig


def build_material_signature(mat: bpy.types.Material | None, *, blend_filepath: str = "") -> tuple[object, ...]:
    """Computes a deterministic, hashable structural signature of a material's shading graph."""
    if not mat or not mat.node_tree:
        return _build_non_node_signature(mat)
    output_node = find_active_output_node(mat.node_tree.nodes or ())
    if not output_node:
        return ("EMPTY_OR_INVALID_OUTPUT",)
    root_sig = _build_node_signature(output_node, blend_filepath, set(), {})
    return ("NODE_TREE", root_sig, str(mat.surface_render_method), bool(mat.use_backface_culling))
