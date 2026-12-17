"""
OmniMesh Shader AST Tracer & Socket Evaluator.
Provides AST shader node graph traversal, socket tracing, procedural detection,
and Cycles Emission baking delegation for PBR texture pipelines.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import logging
import math
from typing import TYPE_CHECKING, Literal, cast

import numpy as np

from .compat import free_image_buffers, get_socket_default_value
from .exceptions import DependencyInjectionError
from .material_hasher import find_active_output_node
from .shader_baker import bake_material_socket as _bake_material_socket_impl
from .shader_baker import find_bsdf_socket, linear_to_srgb

if TYPE_CHECKING:
    import bpy
    from bpy.types import BlendData
else:
    try:
        import bpy
    except ImportError:
        bpy = None
    BlendData = object

logger = logging.getLogger(__name__)


def _unwrap_reroutes(
    node: bpy.types.Node | None,
    incoming_link: bpy.types.NodeLink | None = None,
) -> tuple[bpy.types.Node | None, bpy.types.NodeLink | None]:
    """Follows REROUTE nodes upstream, returning the first non-reroute node and its outgoing link."""
    if node is None:
        return None, incoming_link
    visited = {id(node)}
    curr: bpy.types.Node | None = node
    curr_link = incoming_link
    while curr and curr.type == "REROUTE" and curr.inputs and curr.inputs[0].is_linked and curr.inputs[0].links:
        next_link = curr.inputs[0].links[0]
        next_node = next_link.from_node
        if next_node is None or id(next_node) in visited:
            return None if next_node is not None else curr, next_link
        visited.add(id(next_node))
        curr = next_node
        curr_link = next_link
    return curr, curr_link


def _find_mix_input_socket(mix_node: bpy.types.Node, socket_name: Literal["A", "B"]) -> bpy.types.NodeSocket | None:
    """Finds linked 'A'/'B' socket on Blender 5.x ShaderNodeMix (prefers linked/RGBA over Float)."""
    raw_inputs = mix_node.inputs
    if not raw_inputs:
        return None
    if isinstance(raw_inputs, Mapping):
        return raw_inputs.get(socket_name)
    for sock in raw_inputs:
        if sock.name == socket_name and sock.is_linked:
            return sock
    rgba_idx = 6 if socket_name == "A" else 7
    if len(raw_inputs) > rgba_idx and raw_inputs[rgba_idx].name == socket_name:
        return raw_inputs[rgba_idx]
    return raw_inputs.get(socket_name)


def _channel_from_separate_link(link: bpy.types.NodeLink | None) -> int:
    out_name = link.from_socket.name if (link and link.from_socket) else ""
    if out_name == "Green":
        return 1
    if out_name == "Blue":
        return 2
    return 0


class ShaderTracer:
    """Extracts and traces Principled BSDF socket connections and upstream image datablocks."""

    @staticmethod
    def _step_from_input(node: bpy.types.Node, *socket_names: str) -> bpy.types.Node | None:
        sock = next((node.inputs.get(n) for n in socket_names if node.inputs.get(n) is not None), None)
        if not sock or not sock.is_linked or not sock.links:
            return None
        nxt, _ = _unwrap_reroutes(sock.links[0].from_node, sock.links[0])
        return nxt

    @classmethod
    def get_material_normal_image(cls, material: bpy.types.Material | None) -> bpy.types.Image | None:
        """Finds image datablock connected to Principled BSDF Normal socket."""
        if not material or not material.use_nodes or not material.node_tree:
            return None
        bsdf = next((n for n in material.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        from_node = cls._step_from_input(bsdf, "Normal") if bsdf else None
        if not from_node:
            return None
        if from_node.type in ("NORMAL_MAP", "BUMP"):
            from_node = cls._step_from_input(from_node, "Color", "Height")
        if from_node and from_node.type == "COMBINE_COLOR":
            from_node = cls._step_from_input(from_node, "Red")
        if from_node and from_node.type == "SEPARATE_COLOR":
            from_node = cls._step_from_input(from_node, "Color")
        if from_node and from_node.type == "TEX_IMAGE":
            return cast("bpy.types.ShaderNodeTexImage", from_node).image
        return None

    @staticmethod
    def _read_socket_scalar_default(socket: bpy.types.NodeSocket | None) -> float | None:
        if socket is None:
            return None
        dv = get_socket_default_value(socket, None)
        if isinstance(dv, (float, int)) and not isinstance(dv, bool) and math.isfinite(dv):
            return float(dv)
        if isinstance(dv, (list, tuple)) and len(dv) > 0:
            first_el = dv[0]
            if isinstance(first_el, (float, int)) and not isinstance(first_el, bool) and math.isfinite(first_el):
                return float(first_el)
        return None

    @staticmethod
    def _trace_displacement_channel(
        nodes: Iterable[bpy.types.Node],
    ) -> tuple[bpy.types.Image | None, int, bool, float | None]:
        out_node = find_active_output_node(nodes)
        disp_sock = out_node.inputs.get("Displacement") if out_node else None
        if not disp_sock or not disp_sock.is_linked or not disp_sock.links:
            return None, 0, False, 0.0
        d_curr, _ = _unwrap_reroutes(disp_sock.links[0].from_node, disp_sock.links[0])
        if d_curr and d_curr.type == "DISPLACEMENT":
            h_sock = d_curr.inputs.get("Height")
            d_curr = h_sock.links[0].from_node if (h_sock and h_sock.is_linked and h_sock.links) else None
            d_curr, _ = _unwrap_reroutes(d_curr)
        if d_curr and d_curr.type == "TEX_IMAGE":
            img = cast("bpy.types.ShaderNodeTexImage", d_curr).image
            if img is not None:
                return img, 0, False, 0.0
        return None, 0, False, 0.0

    @staticmethod
    def _trace_ao_from_base_mix(bsdf: bpy.types.Node) -> tuple[bpy.types.Image, int] | None:
        base_sock = bsdf.inputs.get("Base Color") or bsdf.inputs.get("BaseColor")
        if not base_sock or not base_sock.is_linked or not base_sock.links:
            return None
        mix_cand, _ = _unwrap_reroutes(base_sock.links[0].from_node, base_sock.links[0])
        if not mix_cand or mix_cand.type != "MIX" or cast("bpy.types.ShaderNodeMix", mix_cand).blend_type != "MULTIPLY":
            return None
        b_sock = _find_mix_input_socket(mix_cand, "B")
        if not b_sock or not b_sock.is_linked or not b_sock.links:
            return None
        ao_src, ao_link = _unwrap_reroutes(b_sock.links[0].from_node, b_sock.links[0])
        ch_idx = 0
        if ao_src and ao_src.type == "SEPARATE_COLOR":
            ch_idx = _channel_from_separate_link(ao_link)
            col_sock = ao_src.inputs.get("Color")
            ao_src = (
                _unwrap_reroutes(col_sock.links[0].from_node, col_sock.links[0])[0]
                if (col_sock and col_sock.is_linked and col_sock.links)
                else None
            )
        if ao_src and ao_src.type == "TEX_IMAGE":
            ao_img = cast("bpy.types.ShaderNodeTexImage", ao_src).image
            if ao_img is not None:
                return ao_img, ch_idx
        return None

    @classmethod
    def _trace_ao_channel(
        cls,
        nodes: Iterable[bpy.types.Node],
        bsdf: bpy.types.Node,
    ) -> tuple[bpy.types.Image | None, int, bool, float | None]:
        found = cls._trace_ao_from_base_mix(bsdf)
        if found is not None:
            return found[0], found[1], False, 1.0
        for node in nodes:
            if node.type != "TEX_IMAGE":
                continue
            node_img = cast("bpy.types.ShaderNodeTexImage", node).image
            if node_img and any(
                k in node_img.name.lower() for k in ("_ao", "ambient_occlusion", "occlusion", "_orm", "_comp")
            ):
                return node_img, 0, False, 1.0
        return None, 0, False, 1.0

    @staticmethod
    def _step_upstream_node(
        curr: bpy.types.Node,
        incoming_link: bpy.types.NodeLink,
        channel_index: int,
        is_inverted: bool,
    ) -> tuple[bpy.types.Node | None, bpy.types.NodeLink, int, bool, bool]:
        """Advances one semantic shader node upstream. Returns (next_node, next_link, ch_idx, inv, keep_going)."""
        ntype = curr.type
        next_sock: bpy.types.NodeSocket | None = None
        if ntype == "REROUTE" and curr.inputs:
            next_sock = curr.inputs[0]
        elif ntype in ("NORMAL_MAP", "BUMP"):
            next_sock = curr.inputs.get("Color") or curr.inputs.get("Height")
        elif ntype == "COMBINE_COLOR":
            next_sock = curr.inputs.get("Red")
        elif ntype == "SEPARATE_COLOR":
            channel_index = _channel_from_separate_link(incoming_link)
            next_sock = curr.inputs.get("Color")
        elif ntype == "MATH" and cast("bpy.types.ShaderNodeMath", curr).operation == "SUBTRACT":
            in0_dv = get_socket_default_value(curr.inputs[0], 0.0) if len(curr.inputs) > 1 else 0.0
            if len(curr.inputs) > 1 and isinstance(in0_dv, (int, float)) and abs(float(in0_dv) - 1.0) < 1e-4:
                is_inverted = not is_inverted
                next_sock = curr.inputs[1]
            else:
                return None, incoming_link, channel_index, is_inverted, False
        else:
            return None, incoming_link, channel_index, is_inverted, False

        if next_sock and next_sock.is_linked and next_sock.links:
            nxt_link = next_sock.links[0]
            return nxt_link.from_node, nxt_link, channel_index, is_inverted, True
        return None, incoming_link, channel_index, is_inverted, False

    @classmethod
    def trace_upstream_channel(
        cls, material: bpy.types.Material | None, socket_name: str
    ) -> tuple[bpy.types.Image | None, int, bool, float | None]:
        """Traces BSDF socket upstream to `(image_datablock, channel_idx, is_inverted, default_val)`."""
        if not material or not material.use_nodes or not material.node_tree:
            return None, 0, False, None
        nodes = material.node_tree.nodes
        bsdf = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
        if not bsdf:
            return None, 0, False, None

        if socket_name in ("Displacement", "Height"):
            return cls._trace_displacement_channel(nodes)
        if socket_name in ("Ambient Occlusion", "AO", "Occlusion"):
            return cls._trace_ao_channel(nodes, bsdf)

        socket = find_bsdf_socket(bsdf, socket_name)
        default_val = cls._read_socket_scalar_default(socket)
        if not socket or not socket.is_linked or not socket.links:
            return None, 0, False, default_val

        link = socket.links[0]
        curr, link = _unwrap_reroutes(link.from_node, link)
        channel_index = 0
        is_inverted = False

        if socket_name in ("Base Color", "BaseColor", "Albedo") and curr and curr.type == "MIX":
            if cast("bpy.types.ShaderNodeMix", curr).blend_type == "MULTIPLY":
                a_sock = _find_mix_input_socket(curr, "A")
                if a_sock and a_sock.is_linked and a_sock.links:
                    link = a_sock.links[0]
                    curr = link.from_node

        visited: set[int] = set()
        while curr and id(curr) not in visited and link is not None:
            visited.add(id(curr))
            if curr.type == "TEX_IMAGE":
                return cast("bpy.types.ShaderNodeTexImage", curr).image, channel_index, is_inverted, default_val
            curr, link, channel_index, is_inverted, keep_going = cls._step_upstream_node(
                curr, link, channel_index, is_inverted
            )
            if not keep_going:
                break

        return None, channel_index, is_inverted, default_val

    @classmethod
    def extract_socket_data(
        cls,
        material: bpy.types.Material | None,
        socket_name: str,
        target_size: tuple[int, int],
        default_val: float = 0.0,
        channel_index: int = 0,
        bit_depth: int = 8,
        *,
        apply_srgb_oetf: bool = False,
    ) -> np.ndarray:
        """Extracts single-channel data from a Principled BSDF socket into a 2D uint8 or uint16 numpy array."""
        target_w = max(1, int(target_size[0]))
        target_h = max(1, int(target_size[1]))
        max_val = 65535 if bit_depth == 16 else 255
        dtype = np.uint16 if bit_depth == 16 else np.uint8

        img, ch_idx, is_inv, fallback_val = cls.trace_upstream_channel(material, socket_name)
        effective_default = fallback_val if fallback_val is not None else default_val
        fill_val = int(np.clip(effective_default, 0.0, 1.0) * max_val + 0.5)
        fallback_arr = np.full((target_h, target_w), fill_val, dtype=dtype)

        sz = list(cast("Iterable[int]", img.size)) if (img is not None and img.size is not None) else []
        if not img or len(sz) < 2 or int(sz[0]) <= 0 or int(sz[1]) <= 0:
            return fallback_arr

        effective_ch = ch_idx if ch_idx != 0 else channel_index
        extracted = cls._extract_from_image(
            img,
            (target_w, target_h),
            effective_ch,
            fallback_arr,
            bit_depth=bit_depth,
            apply_srgb_oetf=apply_srgb_oetf,
        )
        if is_inv:
            inv_max = np.uint16(max_val) if bit_depth == 16 else np.uint8(max_val)
            extracted = (inv_max - extracted).astype(dtype)
        return extracted

    @classmethod
    def _extract_from_image(
        cls,
        img: bpy.types.Image | None,
        target_size: tuple[int, int],
        channel_index: int,
        fallback: np.ndarray,
        bit_depth: int = 8,
        default_nan: float = 0.0,
        apply_srgb_oetf: bool = False,
    ) -> np.ndarray:
        """Extracts a single channel from an image in Blender pixel row order with bilinear resampling."""
        target_w, target_h = max(1, int(target_size[0])), max(1, int(target_size[1]))
        if not img or not (0 <= channel_index < 4):
            return fallback
        sz = list(cast("Iterable[int]", img.size)) if img.size is not None else []
        if len(sz) < 2:
            return fallback
        src_w, src_h = int(sz[0]), int(sz[1])
        if src_w <= 0 or src_h <= 0:
            return fallback

        dtype = np.uint16 if bit_depth == 16 else np.uint8
        max_val = 65535.0 if bit_depth == 16 else 255.0

        raw_floats = np.empty(src_w * src_h * 4, dtype=np.float32)
        try:
            img.pixels.foreach_get(raw_floats)
        except (RuntimeError, ValueError, AttributeError) as exc:
            logger.warning("Failed reading pixels from '%s': %s", img.name, exc)
            return fallback
        finally:
            free_image_buffers(img)

        np.nan_to_num(raw_floats, copy=False, nan=default_nan, posinf=1.0, neginf=0.0)
        ch_data = raw_floats[channel_index::4]
        colorspace_name = (img.colorspace_settings.name if img.colorspace_settings else "").lower()

        if apply_srgb_oetf or colorspace_name in ("srgb", "srgb 2.2", "gamma2.2"):
            ch_data = linear_to_srgb(ch_data)

        extracted = (np.clip(ch_data, 0.0, 1.0) * max_val + 0.5).astype(dtype).reshape((src_h, src_w))
        del raw_floats

        if (src_w, src_h) != (target_w, target_h):
            extracted = cls.resample_channel_bilinear_numpy(extracted, target_w, target_h, bit_depth=bit_depth)
        return extracted

    @staticmethod
    def resample_channel_bilinear_numpy(
        arr: np.ndarray, target_w: int, target_h: int, bit_depth: int = 8
    ) -> np.ndarray:
        """Vectorized pure-NumPy box/bilinear resampler with pixel-center alignment."""
        if target_w <= 0 or target_h <= 0:
            raise ValueError(f"target dimensions must be positive, got ({target_w}, {target_h}).")
        if arr.ndim < 2 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
            raise ValueError(f"Input image array must be non-empty 2D, got shape {arr.shape}.")
        src_h, src_w = arr.shape[:2]
        if (src_w, src_h) == (target_w, target_h):
            return arr

        dtype = np.uint16 if bit_depth == 16 else np.uint8
        max_val = 65535.0 if bit_depth == 16 else 255.0

        if src_w % target_w == 0 and src_h % target_h == 0 and src_w >= target_w and src_h >= target_h:
            kx = src_w // target_w
            ky = src_h // target_h
            block_view = arr.reshape(target_h, ky, target_w, kx)
            avg = block_view.mean(axis=(1, 3), dtype=np.float32)
            return (np.clip(avg, 0.0, max_val) + 0.5).astype(dtype)

        x_dst = np.arange(target_w, dtype=np.float32)
        y_dst = np.arange(target_h, dtype=np.float32)
        x_src = np.clip((x_dst + 0.5) * (float(src_w) / float(target_w)) - 0.5, 0.0, float(src_w - 1))
        y_src = np.clip((y_dst + 0.5) * (float(src_h) / float(target_h)) - 0.5, 0.0, float(src_h - 1))

        x0 = np.floor(x_src).astype(np.int32)
        x1 = np.minimum(x0 + 1, src_w - 1)
        y0 = np.floor(y_src).astype(np.int32)
        y1 = np.minimum(y0 + 1, src_h - 1)

        dx = x_src - x0.astype(np.float32)
        dy = y_src - y0.astype(np.float32)
        f_arr = arr.astype(np.float32)

        interpolated = (
            (1.0 - dx[None, :]) * (1.0 - dy[:, None]) * f_arr[y0[:, None], x0[None, :]]
            + dx[None, :] * (1.0 - dy[:, None]) * f_arr[y0[:, None], x1[None, :]]
            + (1.0 - dx[None, :]) * dy[:, None] * f_arr[y1[:, None], x0[None, :]]
            + dx[None, :] * dy[:, None] * f_arr[y1[:, None], x1[None, :]]
        )
        return (np.clip(interpolated, 0.0, max_val) + 0.5).astype(dtype)

    @classmethod
    def is_procedural_socket(cls, material: bpy.types.Material | None, socket_name: str) -> bool:
        """Determines if a socket is linked to procedural / non-image shader nodes."""
        if not material or not material.use_nodes or not material.node_tree:
            return False
        nodes = material.node_tree.nodes
        if socket_name in ("Displacement", "Height"):
            out_node = find_active_output_node(nodes)
            disp_sock = out_node.inputs.get("Displacement") if out_node else None
            if not disp_sock or not disp_sock.is_linked:
                return False
            img, _, _, _ = cls.trace_upstream_channel(material, socket_name)
            return img is None

        bsdf = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
        if not bsdf:
            return False
        if socket_name in ("Ambient Occlusion", "AO", "Occlusion"):
            base_sock = find_bsdf_socket(bsdf, "Base Color")
            if not base_sock or not base_sock.is_linked or not base_sock.links:
                return False
            mix_cand, _ = _unwrap_reroutes(base_sock.links[0].from_node, base_sock.links[0])
            if not mix_cand or mix_cand.type != "MIX":
                return False
            b_sock = _find_mix_input_socket(mix_cand, "B")
            if not b_sock or not b_sock.is_linked:
                return False
            img, _, _, _ = cls.trace_upstream_channel(material, socket_name)
            return img is None

        sock = find_bsdf_socket(bsdf, socket_name)
        if not sock or not sock.is_linked:
            return False
        img, _, _, _ = cls.trace_upstream_channel(material, socket_name)
        return img is None

    @classmethod
    def bake_material_socket(
        cls,
        material: bpy.types.Material | None,
        socket_name: str,
        target_size: tuple[int, int],
        bit_depth: int = 8,
        context: bpy.types.Context | None = None,
        active_obj: bpy.types.Object | None = None,
        scene: bpy.types.Scene | None = None,
        *,
        blend_data: BlendData,
    ) -> np.ndarray | None:
        """Bakes an evaluated shader socket to a bottom-up RGB image array using Cycles Emission bake."""
        if blend_data is None:
            raise DependencyInjectionError("blend_data is required for bake_material_socket.")
        return _bake_material_socket_impl(
            material,
            socket_name,
            target_size,
            bit_depth=bit_depth,
            context=context,
            active_obj=active_obj,
            scene=scene,
            blend_data=blend_data,
            bpy_runtime=bpy,
        )
