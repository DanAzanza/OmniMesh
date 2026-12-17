"""
Cryptographic Merkle-DAG Material & Shader Node Graph Hasher for OmniMesh.
Computes deterministic SHA-256 digests of material shader pipelines while ignoring
UI layout coordinates, node names, and window state, and preventing isomorphic collisions.
"""

from __future__ import annotations

from collections.abc import Iterable
import hashlib
import json
from typing import TYPE_CHECKING, Protocol, cast

from .compat import get_socket_default_value
from .io_utils import resolve_blender_path

if TYPE_CHECKING:
    import bpy
else:
    try:
        import bpy
    except ImportError:
        bpy = None


class _ColorRampElementProto(Protocol):
    position: float
    color: Iterable[float]


class _NonNodeSurfaceProto(Protocol):
    surface_render_method: object
    use_backface_culling: object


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


class DeepMaterialHasher:
    """
    Cryptographic Merkle-DAG Shader Node Graph Hasher.
    Traverses recursively from active Material Output and hashes per-node subtrees
    to remain invariant to node names/positions while distinguishing swapped branches.
    """

    @staticmethod
    def _hash_non_node_material(mat: bpy.types.Material | None) -> str:
        diffuse = (
            cast("Iterable[float]", mat.diffuse_color)
            if (mat is not None and mat.diffuse_color is not None)
            else (0.8, 0.8, 0.8, 1.0)
        )
        try:
            diff_list = [round(float(c), 4) for c in list(diffuse)[:4]]
        except (TypeError, IndexError, ValueError):
            diff_list = [0.8, 0.8, 0.8, 1.0]
        surface_method = ""
        backface = False
        if mat is not None:
            try:
                surf_val = cast(_NonNodeSurfaceProto, mat).surface_render_method
                surface_method = str(surf_val) if surf_val is not None else ""
            except AttributeError:
                surface_method = ""
            try:
                backface = bool(cast(_NonNodeSurfaceProto, mat).use_backface_culling)
            except AttributeError:
                backface = False
        payload = {
            "non_nodes_diffuse": diff_list,
            "surface_render_method": surface_method,
            "use_backface_culling": backface,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    @staticmethod
    def _extract_tex_image_props(node: bpy.types.Node, blend_filepath: str) -> dict[str, object]:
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
            return props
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
        props["image_size"] = [int(sz[0]), int(sz[1])] if len(sz) >= 2 else [0, 0]
        if img.colorspace_settings:
            props["image_colorspace"] = img.colorspace_settings.name
        return props

    @staticmethod
    def _extract_color_ramp_props(node: bpy.types.Node) -> dict[str, object]:
        props: dict[str, object] = {}
        try:
            ramp = cast("bpy.types.ShaderNodeValToRGB", node).color_ramp
            if ramp is None:
                return props
            props["interpolation"] = str(ramp.interpolation)
            stops: list[tuple[float, list[float]]] = []
            for el in ramp.elements:
                typed_el = cast(_ColorRampElementProto, el)
                rgba = [round(float(c), 5) for c in list(typed_el.color)[:4]]
                stops.append((round(float(typed_el.position), 5), rgba))
            props["elements"] = stops
        except (AttributeError, TypeError, ValueError):
            return {}
        return props

    @classmethod
    def _extract_node_properties(cls, node: bpy.types.Node, blend_filepath: str) -> dict[str, object]:
        ntype = str(node.type)
        if ntype == "TEX_IMAGE":
            return cls._extract_tex_image_props(node, blend_filepath)
        if ntype == "VALTORGB":
            return cls._extract_color_ramp_props(node)
        try:
            if ntype in ("MATH", "VECT_MATH"):
                math_n = cast("bpy.types.ShaderNodeMath", node)
                return {"operation": str(math_n.operation), "use_clamp": bool(math_n.use_clamp)}
            if ntype == "MIX":
                mix_n = cast("bpy.types.ShaderNodeMix", node)
                return {
                    "data_type": str(mix_n.data_type),
                    "blend_type": str(mix_n.blend_type),
                    "clamp_factor": bool(mix_n.clamp_factor),
                    "clamp_result": bool(mix_n.clamp_result),
                }
            if ntype == "GROUP":
                tree = cast("bpy.types.ShaderNodeGroup", node).node_tree
                return {"group_tree": str(tree.name) if tree is not None else ""}
            if ntype == "MAP_RANGE":
                mr_n = cast("bpy.types.ShaderNodeMapRange", node)
                return {
                    "interpolation_type": str(mr_n.interpolation_type),
                    "clamp": bool(mr_n.clamp),
                    "data_type": str(mr_n.data_type),
                }
            if ntype == "NORMAL_MAP":
                nm_n = cast("bpy.types.ShaderNodeNormalMap", node)
                return {"space": str(nm_n.space), "uv_map": str(nm_n.uv_map)}
            if ntype in ("SEPARATE_COLOR", "COMBINE_COLOR"):
                col_n = cast("bpy.types.ShaderNodeSeparateColor", node)
                return {"mode": str(col_n.mode)}
        except AttributeError:
            return {}
        return {}

    @staticmethod
    def _extract_input_defaults(node: bpy.types.Node) -> dict[str, object]:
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
                    input_defaults[key] = [round(float(v), 5) for v in val]
                except (ValueError, TypeError):
                    input_defaults[key] = str(val)
            elif isinstance(val, (int, float)) and not isinstance(val, bool):
                input_defaults[key] = round(float(val), 5)
            elif isinstance(val, str):
                input_defaults[key] = val
        return input_defaults

    @classmethod
    def _hash_node_subtree(
        cls,
        node: bpy.types.Node,
        blend_filepath: str,
        visiting: set[int],
        memo: dict[int, str],
    ) -> str:
        nid = id(node)
        if nid in memo:
            return memo[nid]
        if nid in visiting:
            return "CYCLE"
        visiting.add(nid)
        edge_hashes: list[tuple[int, str, str, str]] = []
        for idx, sock in enumerate(node.inputs or ()):
            for link in sock.links or ():
                from_node = link.from_node
                if from_node is None:
                    continue
                child_hash = cls._hash_node_subtree(from_node, blend_filepath, visiting, memo)
                from_sock_name = str(link.from_socket.name if link.from_socket else "")
                edge_hashes.append((idx, str(sock.name), from_sock_name, child_hash))
        visiting.remove(nid)
        edge_hashes.sort()
        node_payload = {
            "type": str(node.type),
            "props": cls._extract_node_properties(node, blend_filepath),
            "defaults": cls._extract_input_defaults(node),
            "edges": edge_hashes,
        }
        digest = hashlib.sha256(json.dumps(node_payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()
        memo[nid] = digest
        return digest

    @classmethod
    def hash_material(cls, mat: bpy.types.Material | None, *, blend_filepath: str = "") -> str:
        """Computes a deterministic SHA-256 Merkle-DAG hash of a material's shading graph."""
        if not mat or not mat.node_tree:
            return cls._hash_non_node_material(mat)
        output_node = find_active_output_node(mat.node_tree.nodes or ())
        if not output_node:
            return hashlib.sha256(b"EMPTY_OR_INVALID_OUTPUT").hexdigest()
        root_hash = cls._hash_node_subtree(output_node, blend_filepath, set(), {})
        payload = {
            "root_hash": root_hash,
            "surface_render_method": str(mat.surface_render_method),
            "use_backface_culling": bool(mat.use_backface_culling),
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
