"""
OmniMesh PBR Texture Extractor, Symmetrical Channel Packer & Zero-Copy Resampler.
Guarantees strict Color Space isolation, UDIM multi-tile support, SIMD uint8/uint16 streaming,
thread-safe pure-Python PNG encoding, and bidirectional DirectX/OpenGL normal conversion.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import concurrent.futures
import logging
import os
import re
import shutil
from typing import TYPE_CHECKING, Any, Optional, Tuple, cast

import numpy as np

from .exceptions import ExportPipelineError
from .io_utils import resolve_blender_path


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


from .pbr_presets import DEFAULT_NAMING_PATTERN, format_texture_name
from .png_writer import write_png_direct
from .shader_tracer import ShaderTracer
from .texture_pool import TexturePoolManager


class TextureChannelPacker:
    """High-performance PBR Channel Packer, Dynamic Preset Exporter and Resampler."""

    # Delegated shader node graph analysis and tracing
    get_material_normal_image = ShaderTracer.get_material_normal_image
    trace_upstream_channel = ShaderTracer.trace_upstream_channel
    extract_socket_data = ShaderTracer.extract_socket_data
    _extract_from_image = ShaderTracer._extract_from_image
    is_procedural_socket = ShaderTracer.is_procedural_socket
    bake_material_socket = ShaderTracer.bake_material_socket

    @staticmethod
    def compact_memory() -> None:
        """Force OS-level heap compaction to prevent memory fragmentation."""
        TexturePoolManager.compact_memory()

    @staticmethod
    def _get_image_dimensions(im: bpy.types.Image | None) -> tuple[int, int]:
        """Safely reads pixel width and height from a Blender Image datablock."""
        if not im:
            return (0, 0)
        try:
            sz = tuple(cast("Iterable[int]", im.size))
            return (int(sz[0]), int(sz[1]))
        except (AttributeError, IndexError, TypeError):
            return (0, 0)

    @classmethod
    def _resolve_map_dimensions(
        cls,
        material: bpy.types.Material,
        channels: Mapping[str, Mapping[str, object]],
        target_size: tuple[int, int],
        strategy: str,
    ) -> tuple[int, int]:
        """Computes dominant texture resolution across linked inputs unless strategy forces BAKE."""
        if strategy == "BAKE":
            return target_size

        found_sizes: list[tuple[int, int]] = []
        if "rgb" in channels:
            rgb_target = str(channels["rgb"].get("target", ""))
            rgb_img = (
                cls.get_material_normal_image(material)
                if rgb_target == "Normal"
                else cls.trace_upstream_channel(material, rgb_target)[0]
            )
            dim = cls._get_image_dimensions(rgb_img)
            if dim[0] > 0:
                found_sizes.append(dim)
            if "a" in channels:
                a_target = str(channels["a"].get("target", ""))
                a_img, _, _, _ = cls.trace_upstream_channel(material, a_target)
                dim = cls._get_image_dimensions(a_img)
                if dim[0] > 0:
                    found_sizes.append(dim)
        else:
            for ch_key in ("r", "g", "b", "a"):
                if ch_key not in channels:
                    continue
                ch_t = str(channels[ch_key].get("target", ""))
                ch_img, _, _, _ = cls.trace_upstream_channel(material, ch_t)
                dim = cls._get_image_dimensions(ch_img)
                if dim[0] > 0:
                    found_sizes.append(dim)

        if not found_sizes:
            return target_size
        return max(s[0] for s in found_sizes), max(s[1] for s in found_sizes)

    @classmethod
    def _try_passthrough_copy(
        cls,
        material: bpy.types.Material,
        channels: Mapping[str, Mapping[str, object]],
        map_size: tuple[int, int],
        bit_depth: int,
        out_filepath: str,
        *,
        blend_data: BlendData,
    ) -> concurrent.futures.Future[bool] | None:
        """Directly copies matching source PNG when strategy is PASSTHROUGH on single-RGB maps."""
        if not bpy or "rgb" not in channels or len(channels) != 1:
            return None

        target_sock_name = str(channels["rgb"].get("target", ""))
        img, _, _, _ = cls.trace_upstream_channel(material, target_sock_name)
        if not img or not img.filepath:
            return None

        blend_fp = blend_data.filepath or ""
        src_path = resolve_blender_path(
            img.filepath,
            blend_fp,
            abspath_fn=bpy.path.abspath,
            fallback_raw_on_unsaved=False,
        )
        if not src_path or not os.path.exists(src_path):
            return None

        src_sz = tuple(cast("Iterable[int]", img.size))
        if (src_sz[0], src_sz[1]) != map_size or not src_path.lower().endswith(".png") or bit_depth != 8:
            return None

        try:
            shutil.copy2(src_path, out_filepath)
            fut: concurrent.futures.Future[bool] = concurrent.futures.Future()
            fut.set_result(True)
            return fut
        except OSError as exc:
            raise ExportPipelineError(
                f"Direct texture passthrough copy failed for '{src_path}': {exc}. Verify disk space and permissions."
            ) from exc

    @classmethod
    def _assemble_normal_map(
        cls,
        material: bpy.types.Material,
        channels: Mapping[str, Mapping[str, object]],
        map_size: tuple[int, int],
        norm_fmt: str,
        bit_depth: int,
        max_val: int,
        dtype: type[np.uint8] | type[np.uint16],
    ) -> np.ndarray:
        """Assembles tangent-space Normal RGB (with optional DirectX green flip) and Alpha."""
        map_w, map_h = map_size
        norm_img = cls.get_material_normal_image(material)
        if norm_img:
            r = cls._extract_from_image(
                norm_img, map_size, 0, np.full((map_h, map_w), 128, dtype=dtype), bit_depth, default_nan=0.5
            )
            g = cls._extract_from_image(
                norm_img, map_size, 1, np.full((map_h, map_w), 128, dtype=dtype), bit_depth, default_nan=0.5
            )
            b = cls._extract_from_image(
                norm_img, map_size, 2, np.full((map_h, map_w), 255, dtype=dtype), bit_depth, default_nan=1.0
            )
        else:
            r = np.full((map_h, map_w), 128, dtype=dtype)
            g = np.full((map_h, map_w), 128, dtype=dtype)
            b = np.full((map_h, map_w), 255, dtype=dtype)

        if norm_fmt == "DIRECTX":
            g = (max_val - g).astype(dtype)

        if "a" in channels:
            a_target = str(channels["a"].get("target", ""))
            a = cls.extract_socket_data(material, a_target, map_size, default_val=1.0, bit_depth=bit_depth)
            return np.stack([r, g, b, a], axis=-1)
        return np.stack([r, g, b], axis=-1)

    @classmethod
    def _assemble_rgb_map(
        cls,
        material: bpy.types.Material,
        channels: Mapping[str, Mapping[str, object]],
        map_size: tuple[int, int],
        strategy: str,
        bit_depth: int,
        max_val: int,
        dtype: type[np.uint8] | type[np.uint16],
        context: bpy.types.Context | None,
        *,
        blend_data: BlendData,
    ) -> np.ndarray:
        """Extracts or bakes generic RGB channels plus optional Alpha channel."""
        map_w, map_h = map_size
        rgb_target = str(channels["rgb"].get("target", ""))
        should_bake_rgb = (strategy == "BAKE") or (
            strategy == "SMART_AUTO" and cls.is_procedural_socket(material, rgb_target)
        )
        baked_arr = (
            cls.bake_material_socket(
                material,
                rgb_target,
                map_size,
                bit_depth=bit_depth,
                context=context,
                blend_data=blend_data,
            )
            if should_bake_rgb
            else None
        )
        if baked_arr is not None:
            r, g, b = baked_arr[:, :, 0], baked_arr[:, :, 1], baked_arr[:, :, 2]
        else:
            img, _, _, def_val = cls.trace_upstream_channel(material, rgb_target)
            def_arr = np.full(
                (map_h, map_w),
                int(np.clip(def_val if def_val is not None else 0.0, 0.0, 1.0) * max_val),
                dtype=dtype,
            )
            if img:
                is_srgb = rgb_target.lower() in ("base color", "basecolor", "albedo", "emission")
                r = cls._extract_from_image(img, map_size, 0, def_arr, bit_depth, apply_srgb_oetf=is_srgb)
                g = cls._extract_from_image(img, map_size, 1, def_arr, bit_depth, apply_srgb_oetf=is_srgb)
                b = cls._extract_from_image(img, map_size, 2, def_arr, bit_depth, apply_srgb_oetf=is_srgb)
            else:
                r = g = b = def_arr

        if "a" in channels:
            a_target = str(channels["a"].get("target", ""))
            a = cls.extract_socket_data(material, a_target, map_size, default_val=1.0, bit_depth=bit_depth)
            return np.stack([r, g, b, a], axis=-1)
        return np.stack([r, g, b], axis=-1)

    @classmethod
    def _assemble_packed_channels(
        cls,
        material: bpy.types.Material,
        channels: Mapping[str, Mapping[str, object]],
        map_size: tuple[int, int],
        strategy: str,
        bit_depth: int,
        max_val: int,
        dtype: type[np.uint8] | type[np.uint16],
        context: bpy.types.Context | None,
        *,
        blend_data: BlendData,
    ) -> np.ndarray | None:
        """Demuxes and packs independent R/G/B/A scalar channels (e.g. ORM or MaskMap)."""
        map_w, map_h = map_size
        channel_arrays: list[np.ndarray] = []
        for ch_key in ("r", "g", "b", "a"):
            if ch_key not in channels:
                if ch_key == "a" and len(channel_arrays) == 3:
                    channel_arrays.append(np.full((map_h, map_w), max_val, dtype=dtype))
                continue

            ch_info = channels[ch_key]
            target_sock = str(ch_info.get("target", ""))
            inv = bool(ch_info.get("invert", False))
            raw_def = ch_info.get("default", 1.0 if ch_key in ("r", "a") else 0.0)
            def_v = float(raw_def) if isinstance(raw_def, (int, float, str)) else (1.0 if ch_key in ("r", "a") else 0.0)

            should_bake = (strategy == "BAKE") or (
                strategy == "SMART_AUTO" and cls.is_procedural_socket(material, target_sock)
            )
            baked_arr = (
                cls.bake_material_socket(
                    material,
                    target_sock,
                    map_size,
                    bit_depth=bit_depth,
                    context=context,
                    blend_data=blend_data,
                )
                if should_bake
                else None
            )
            ch_arr = (
                baked_arr[:, :, 0]
                if baked_arr is not None
                else cls.extract_socket_data(material, target_sock, map_size, default_val=def_v, bit_depth=bit_depth)
            )
            if inv:
                ch_arr = (max_val - ch_arr).astype(dtype)
            channel_arrays.append(ch_arr)

        if len(channel_arrays) == 1:
            return channel_arrays[0]
        if len(channel_arrays) in (3, 4):
            return np.stack(channel_arrays, axis=-1)
        return None

    @classmethod
    def pack_material_preset(
        cls,
        material: bpy.types.Material | None,
        preset: dict[str, Any],
        export_dir: str,
        asset_name: str = "",
        target_size: Tuple[int, int] = (2048, 2048),
        bit_depth: int = 8,
        strategy: str = "SMART_AUTO",
        naming_pattern: str = DEFAULT_NAMING_PATTERN,
        context: Optional[bpy.types.Context] = None,
        *,
        blend_data: BlendData,
    ) -> list[concurrent.futures.Future[bool]]:
        """
        Dynamically packs and exports all enabled PBR maps defined in the active preset.
        Returns a list of concurrent.futures.Future[bool] for thread pool synchronization.
        """
        if not material or not preset or not export_dir:
            return []

        os.makedirs(export_dir, exist_ok=True)
        futures: list[concurrent.futures.Future[bool]] = []

        mat_name = re.sub(r"[^\w\-_\.]", "_", material.name or "Material")
        clean_asset = re.sub(r"[^\w\-_\.]", "_", asset_name) if asset_name else mat_name
        max_val = 65535 if bit_depth == 16 else 255
        dtype = np.uint16 if bit_depth == 16 else np.uint8

        for map_def in preset.get("maps", []):
            if not map_def.get("export", True):
                continue

            export_suffix = map_def.get("export_suffix") or map_def.get("suffixes", [""])[0]
            channels = map_def.get("channels", {})
            if not channels:
                continue

            map_size = cls._resolve_map_dimensions(material, channels, target_size, strategy)
            clean_suffix = export_suffix if export_suffix.startswith("_") else f"_{export_suffix}"
            base_fname = format_texture_name(naming_pattern, asset=clean_asset, material=mat_name, suffix=clean_suffix)
            out_filepath = os.path.join(export_dir, f"{base_fname}.png")

            if strategy == "PASSTHROUGH":
                pass_fut = cls._try_passthrough_copy(
                    material, channels, map_size, bit_depth, out_filepath, blend_data=blend_data
                )
                if pass_fut is not None:
                    futures.append(pass_fut)
                    continue

            if "rgb" in channels:
                norm_fmt = str(map_def.get("normal_format", "NONE"))
                if str(channels["rgb"].get("target", "")) == "Normal":
                    packed = cls._assemble_normal_map(material, channels, map_size, norm_fmt, bit_depth, max_val, dtype)
                else:
                    packed = cls._assemble_rgb_map(
                        material,
                        channels,
                        map_size,
                        strategy,
                        bit_depth,
                        max_val,
                        dtype,
                        context,
                        blend_data=blend_data,
                    )
            else:
                packed_opt = cls._assemble_packed_channels(
                    material,
                    channels,
                    map_size,
                    strategy,
                    bit_depth,
                    max_val,
                    dtype,
                    context,
                    blend_data=blend_data,
                )
                if packed_opt is None:
                    continue
                packed = packed_opt

            futures.append(TexturePoolManager.submit_save(packed, out_filepath, bit_depth=bit_depth))

        return futures

    # =========================================================================
    # Legacy Compatibility Proxy Methods
    # =========================================================================

    @classmethod
    def _pack_legacy_orm(
        cls,
        material: bpy.types.Material | None,
        output_filepath: str,
        target_size: Tuple[int, int] = (2048, 2048),
    ) -> bool:
        """Shared R=AO, G=Roughness, B=Metallic, A=255 channel packer for UE5/MSFS."""
        w, h = target_size
        ao_u8 = cls.extract_socket_data(material, "Ambient Occlusion", target_size, default_val=1.0)
        rough_u8 = cls.extract_socket_data(material, "Roughness", target_size, default_val=0.5)
        metal_u8 = cls.extract_socket_data(material, "Metallic", target_size, default_val=0.0)
        alpha_u8 = np.full((h, w), 255, dtype=np.uint8)
        packed_rgba = np.stack([ao_u8, rough_u8, metal_u8, alpha_u8], axis=-1)
        success = write_png_direct(output_filepath, packed_rgba, bit_depth=8)
        cls.compact_memory()
        return success

    @classmethod
    def pack_orm_ue5(
        cls,
        material: bpy.types.Material | None,
        output_filepath: str,
        target_size: Tuple[int, int] = (2048, 2048),
    ) -> bool:
        """Legacy proxy for UE5 ORM packing."""
        return cls._pack_legacy_orm(material, output_filepath, target_size)

    @classmethod
    def pack_maskmap_unity(
        cls,
        material: bpy.types.Material | None,
        output_filepath: str,
        target_size: Tuple[int, int] = (2048, 2048),
    ) -> bool:
        """Legacy proxy for Unity MaskMap packing."""
        w, h = target_size
        metal_u8 = cls.extract_socket_data(material, "Metallic", target_size, default_val=0.0)
        ao_u8 = cls.extract_socket_data(material, "Ambient Occlusion", target_size, default_val=1.0)
        detail_u8 = np.full((h, w), 0, dtype=np.uint8)
        rough_u8 = cls.extract_socket_data(material, "Roughness", target_size, default_val=0.5)
        smoothness_u8 = 255 - rough_u8
        packed_rgba = np.stack([metal_u8, ao_u8, detail_u8, smoothness_u8], axis=-1)
        success = write_png_direct(output_filepath, packed_rgba, bit_depth=8)
        cls.compact_memory()
        return success

    @classmethod
    def pack_comp_msfs(
        cls,
        material: bpy.types.Material | None,
        output_filepath: str,
        target_size: Tuple[int, int] = (2048, 2048),
    ) -> bool:
        """Legacy proxy for MSFS COMP packing."""
        return cls._pack_legacy_orm(material, output_filepath, target_size)

    @classmethod
    def convert_normal_directx(
        cls,
        source_img: bpy.types.Image | None,
        output_filepath: str,
        target_size: Optional[Tuple[int, int]] = None,
    ) -> bool:
        """Converts OpenGL (+Y) Normal map to DirectX (-Y) Normal map."""
        if not source_img:
            return False
        sz = tuple(cast("Iterable[int]", source_img.size))
        if not sz or sz[0] == 0:
            return False
        src_w, src_h = int(sz[0]), int(sz[1])
        out_w, out_h = target_size if target_size else (src_w, src_h)

        r = cls._extract_from_image(
            source_img, (out_w, out_h), 0, np.full((out_h, out_w), 128, dtype=np.uint8), 8, default_nan=0.5
        )
        g = cls._extract_from_image(
            source_img, (out_w, out_h), 1, np.full((out_h, out_w), 128, dtype=np.uint8), 8, default_nan=0.5
        )
        b = cls._extract_from_image(
            source_img, (out_w, out_h), 2, np.full((out_h, out_w), 255, dtype=np.uint8), 8, default_nan=1.0
        )
        a = np.full((out_h, out_w), 255, dtype=np.uint8)
        g = 255 - g

        packed_normal = np.stack([r, g, b, a], axis=-1)
        success = write_png_direct(output_filepath, packed_normal, bit_depth=8)
        cls.compact_memory()
        return success

    @staticmethod
    def _save_array_to_disk(arr_u8: np.ndarray, filepath: str) -> bool:
        """Backward-compatible wrapper routing to write_png_direct."""
        return write_png_direct(filepath, arr_u8, bit_depth=8)


__all__ = [
    "TextureChannelPacker",
    "TexturePoolManager",
    "write_png_direct",
]
