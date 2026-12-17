"""
OmniMesh PBR Texture Extractor, Symmetrical Channel Packer & Zero-Copy Resampler.
Guarantees strict Color Space isolation, UDIM multi-tile support, SIMD uint8/uint16 streaming,
thread-safe atomic PNG encoding, and bidirectional DirectX/OpenGL normal conversion.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import concurrent.futures
import logging
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import TYPE_CHECKING, cast

import numpy as np

from .compat import free_image_buffers, get_socket_default_value
from .exceptions import DependencyInjectionError, ExportPipelineError
from .io_utils import DEFAULT_RETRY_DELAYS, _cleanup_temp_file, _replace_with_retry, resolve_blender_path
from .pbr_presets import DEFAULT_NAMING_PATTERN, format_texture_name
from .png_writer import write_png_direct
from .shader_baker import linear_to_srgb
from .shader_tracer import ShaderTracer
from .texture_pool import TexturePoolManager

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

_SRGB_TARGETS = frozenset({"base color", "basecolor", "albedo", "emission", "emission color", "emission_color"})


class TextureChannelPacker:
    """High-performance PBR Channel Packer, Dynamic Preset Exporter and Resampler."""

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
        """Safely reads valid positive pixel width and height from a Blender Image datablock."""
        if not im:
            return (0, 0)
        try:
            sz = tuple(cast("Iterable[int]", im.size))
            w, h = int(sz[0]), int(sz[1])
            return (w, h) if (w > 0 and h > 0) else (0, 0)
        except (AttributeError, IndexError, TypeError, ValueError):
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
        clamped = (max(1, int(target_size[0])), max(1, int(target_size[1])))
        if strategy == "BAKE":
            return clamped

        found_sizes: list[tuple[int, int]] = []
        channel_keys = ("rgb", "a") if "rgb" in channels else ("r", "g", "b", "a")
        for ch_key in channel_keys:
            if ch_key not in channels:
                continue
            ch_target = str(channels[ch_key].get("target", ""))
            ch_img = (
                cls.get_material_normal_image(material)
                if ch_key == "rgb" and ch_target == "Normal"
                else cls.trace_upstream_channel(material, ch_target)[0]
            )
            dim = cls._get_image_dimensions(ch_img)
            if dim[0] > 0 and dim[1] > 0:
                found_sizes.append(dim)

        if not found_sizes:
            return clamped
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
        norm_fmt: str = "NONE",
        blend_data: BlendData,
    ) -> concurrent.futures.Future[bool] | None:
        """Atomically copies matching source PNG when strategy is PASSTHROUGH on unmodified single-RGB maps."""
        if blend_data is None:
            raise DependencyInjectionError("blend_data is required for _try_passthrough_copy.")
        if not bpy or "rgb" not in channels or len(channels) != 1:
            return None
        if norm_fmt.upper() == "DIRECTX" or bool(channels["rgb"].get("invert", False)):
            return None

        target_sock_name = str(channels["rgb"].get("target", ""))
        img, _, _, _ = cls.trace_upstream_channel(material, target_sock_name)
        if not img or not img.filepath:
            return None

        src_path = resolve_blender_path(
            img.filepath,
            blend_data.filepath or "",
            abspath_fn=bpy.path.abspath,
            fallback_raw_on_unsaved=False,
        )
        if not src_path or not os.path.isfile(src_path):
            return None

        if cls._get_image_dimensions(img) != map_size or not src_path.lower().endswith(".png") or bit_depth != 8:
            return None
        if os.path.normcase(str(Path(src_path).resolve())) == os.path.normcase(str(Path(out_filepath).resolve())):
            fut: concurrent.futures.Future[bool] = concurrent.futures.Future()
            fut.set_result(True)
            return fut

        tmp_path: str | None = None
        try:
            dest = Path(out_filepath)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=str(dest.parent), prefix="om_pass_", suffix=".tmp", delete=False) as h:
                tmp_path = h.name
            shutil.copy2(src_path, tmp_path)
            _replace_with_retry(tmp_path, dest, DEFAULT_RETRY_DELAYS)
            fut = concurrent.futures.Future()
            fut.set_result(True)
            return fut
        except OSError as exc:
            raise ExportPipelineError(
                f"Direct texture passthrough copy failed for '{src_path}': {exc}. Verify disk space and permissions."
            ) from exc
        finally:
            if tmp_path is not None:
                _cleanup_temp_file(tmp_path)

    @classmethod
    def _extract_rgb_from_image(
        cls,
        img: bpy.types.Image | None,
        target_size: tuple[int, int],
        fallback_rgb: tuple[int, int, int],
        bit_depth: int = 8,
        *,
        default_nan: float = 0.0,
        apply_srgb_oetf: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Single-pass RGBA buffer fetch returning resampled `(r, g, b)` arrays in Blender pixel row order."""
        target_w, target_h = max(1, int(target_size[0])), max(1, int(target_size[1]))
        dtype = np.uint16 if bit_depth == 16 else np.uint8
        src_w, src_h = cls._get_image_dimensions(img)
        if not img or src_w <= 0 or src_h <= 0:
            return (
                np.full((target_h, target_w), fallback_rgb[0], dtype=dtype),
                np.full((target_h, target_w), fallback_rgb[1], dtype=dtype),
                np.full((target_h, target_w), fallback_rgb[2], dtype=dtype),
            )

        max_val = 65535.0 if bit_depth == 16 else 255.0
        raw_floats = np.empty(src_w * src_h * 4, dtype=np.float32)
        try:
            img.pixels.foreach_get(raw_floats)
        except (RuntimeError, ValueError, AttributeError) as exc:
            logger.warning("Failed reading RGB pixels from '%s': %s", img.name, exc)
            return (
                np.full((target_h, target_w), fallback_rgb[0], dtype=dtype),
                np.full((target_h, target_w), fallback_rgb[1], dtype=dtype),
                np.full((target_h, target_w), fallback_rgb[2], dtype=dtype),
            )
        finally:
            free_image_buffers(img)

        np.nan_to_num(raw_floats, copy=False, nan=default_nan, posinf=1.0, neginf=0.0)
        colorspace_name = (img.colorspace_settings.name if img.colorspace_settings else "").lower()
        encode_srgb = apply_srgb_oetf or colorspace_name in ("srgb", "srgb 2.2", "gamma2.2")

        channels: list[np.ndarray] = []
        for idx in range(3):
            ch_data = raw_floats[idx::4]
            if encode_srgb:
                ch_data = linear_to_srgb(ch_data)
            ch_arr = (np.clip(ch_data, 0.0, 1.0) * max_val + 0.5).astype(dtype).reshape((src_h, src_w))
            if (src_w, src_h) != (target_w, target_h):
                ch_arr = ShaderTracer.resample_channel_bilinear_numpy(ch_arr, target_w, target_h, bit_depth=bit_depth)
            channels.append(ch_arr)
        del raw_floats
        return channels[0], channels[1], channels[2]

    @staticmethod
    def _read_unlinked_rgba_tuple(
        material: bpy.types.Material,
        socket_name: str,
        *,
        apply_srgb_oetf: bool,
        max_val: int,
    ) -> tuple[int, int, int]:
        nodes = material.node_tree.nodes if (material.use_nodes and material.node_tree) else ()
        bsdf = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
        sock = None
        if bsdf:
            for alias in (socket_name, "Base Color", "BaseColor", "Emission Color", "Emission"):
                sock = bsdf.inputs.get(alias)
                if sock is not None and (alias.lower() == socket_name.lower() or socket_name.lower() in alias.lower()):
                    break
        raw_dv = get_socket_default_value(sock, None) if sock is not None else None
        if isinstance(raw_dv, Iterable) and not isinstance(raw_dv, (str, bytes)):
            vals = np.clip(np.array([float(v) for v in list(raw_dv)[:3]], dtype=np.float32), 0.0, 1.0)
            if len(vals) == 3:
                if apply_srgb_oetf:
                    vals = linear_to_srgb(vals)
                return (
                    int(vals[0] * max_val + 0.5),
                    int(vals[1] * max_val + 0.5),
                    int(vals[2] * max_val + 0.5),
                )
        return (max_val, max_val, max_val) if "base" in socket_name.lower() else (0, 0, 0)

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
        mid_val = (max_val + 1) // 2
        norm_img = cls.get_material_normal_image(material)
        r, g, b = cls._extract_rgb_from_image(
            norm_img, map_size, (mid_val, mid_val, max_val), bit_depth=bit_depth, default_nan=0.5
        )
        if norm_fmt.upper() == "DIRECTX":
            g = (max_val - g).astype(dtype)

        if "a" in channels:
            a_cfg = channels["a"]
            a_target = str(a_cfg.get("target", ""))
            raw_def = a_cfg.get("default", 1.0)
            def_v = float(raw_def) if isinstance(raw_def, (int, float)) and not isinstance(raw_def, bool) else 1.0
            a = cls.extract_socket_data(material, a_target, map_size, default_val=def_v, bit_depth=bit_depth)
            if bool(a_cfg.get("invert", False)):
                a = (max_val - a).astype(dtype)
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
        if blend_data is None:
            raise DependencyInjectionError("blend_data is required for _assemble_rgb_map.")
        map_w, map_h = map_size
        rgb_cfg = channels["rgb"]
        rgb_target = str(rgb_cfg.get("target", ""))
        is_srgb = rgb_target.lower() in _SRGB_TARGETS
        should_bake_rgb = (strategy == "BAKE") or (
            strategy == "SMART_AUTO" and cls.is_procedural_socket(material, rgb_target)
        )
        baked_arr = (
            cls.bake_material_socket(
                material, rgb_target, map_size, bit_depth=bit_depth, context=context, blend_data=blend_data
            )
            if should_bake_rgb
            else None
        )
        if baked_arr is not None:
            r, g, b = baked_arr[:, :, 0], baked_arr[:, :, 1], baked_arr[:, :, 2]
        else:
            img, _, _, _ = cls.trace_upstream_channel(material, rgb_target)
            def_rgb = cls._read_unlinked_rgba_tuple(material, rgb_target, apply_srgb_oetf=is_srgb, max_val=max_val)
            r, g, b = cls._extract_rgb_from_image(img, map_size, def_rgb, bit_depth=bit_depth, apply_srgb_oetf=is_srgb)

        if bool(rgb_cfg.get("invert", False)):
            r, g, b = (max_val - r).astype(dtype), (max_val - g).astype(dtype), (max_val - b).astype(dtype)

        if "a" in channels:
            a_cfg = channels["a"]
            a_target = str(a_cfg.get("target", ""))
            raw_def = a_cfg.get("default", 1.0)
            def_v = float(raw_def) if isinstance(raw_def, (int, float)) and not isinstance(raw_def, bool) else 1.0
            a = cls.extract_socket_data(material, a_target, map_size, default_val=def_v, bit_depth=bit_depth)
            if bool(a_cfg.get("invert", False)):
                a = (max_val - a).astype(dtype)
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
        if blend_data is None:
            raise DependencyInjectionError("blend_data is required for _assemble_packed_channels.")
        map_w, map_h = map_size
        channel_arrays: list[np.ndarray] = []
        for ch_key in ("r", "g", "b", "a"):
            if ch_key not in channels:
                if ch_key == "a" and len(channel_arrays) == 3:
                    channel_arrays.append(np.full((map_h, map_w), max_val, dtype=dtype))
                continue

            ch_info = channels[ch_key]
            target_sock = str(ch_info.get("target", ""))
            fallback_def = 1.0 if ch_key in ("r", "a") else 0.0
            raw_def = ch_info.get("default", fallback_def)
            if isinstance(raw_def, (int, float, str)) and not isinstance(raw_def, bool):
                try:
                    parsed_def = float(raw_def)
                    def_v = parsed_def if np.isfinite(parsed_def) else fallback_def
                except ValueError:
                    def_v = fallback_def
            else:
                def_v = fallback_def

            should_bake = (strategy == "BAKE") or (
                strategy == "SMART_AUTO" and cls.is_procedural_socket(material, target_sock)
            )
            baked_arr = (
                cls.bake_material_socket(
                    material, target_sock, map_size, bit_depth=bit_depth, context=context, blend_data=blend_data
                )
                if should_bake
                else None
            )
            ch_arr = (
                baked_arr[:, :, 0]
                if baked_arr is not None
                else cls.extract_socket_data(material, target_sock, map_size, default_val=def_v, bit_depth=bit_depth)
            )
            if bool(ch_info.get("invert", False)):
                ch_arr = (max_val - ch_arr).astype(dtype)
            channel_arrays.append(ch_arr)

        if len(channel_arrays) == 1:
            return channel_arrays[0]
        if len(channel_arrays) in (3, 4):
            return np.stack(channel_arrays, axis=-1)
        logger.warning("Unsupported packed channel count (%d) in material '%s'.", len(channel_arrays), material.name)
        return None

    @staticmethod
    def _resolve_safe_output_path(
        export_dir: str,
        naming_pattern: str,
        clean_asset: str,
        mat_name: str,
        map_def: Mapping[str, object],
    ) -> str:
        suffixes_raw = map_def.get("suffixes")
        first_suffix = str(suffixes_raw[0]) if isinstance(suffixes_raw, (list, tuple)) and suffixes_raw else ""
        export_suffix = str(map_def.get("export_suffix") or first_suffix or "")
        clean_suffix = export_suffix if export_suffix.startswith("_") else f"_{export_suffix}"
        base_fname = format_texture_name(naming_pattern, asset=clean_asset, material=mat_name, suffix=clean_suffix)
        root_resolved = Path(export_dir).resolve()
        candidate = (root_resolved / f"{base_fname}.png").resolve()
        if not candidate.is_relative_to(root_resolved):
            raise ExportPipelineError(f"Blocked texture output path outside export directory: '{candidate}'.")
        return str(candidate)

    @classmethod
    def _pack_single_map(
        cls,
        material: bpy.types.Material,
        map_def: Mapping[str, object],
        export_dir: str,
        clean_asset: str,
        mat_name: str,
        target_size: tuple[int, int],
        bit_depth: int,
        strategy: str,
        naming_pattern: str,
        context: bpy.types.Context | None,
        blend_data: BlendData,
    ) -> concurrent.futures.Future[bool] | None:
        channels = cast("Mapping[str, Mapping[str, object]]", map_def.get("channels", {}))
        if not isinstance(channels, Mapping) or not channels:
            return None

        map_size = cls._resolve_map_dimensions(material, channels, target_size, strategy)
        out_filepath = cls._resolve_safe_output_path(export_dir, naming_pattern, clean_asset, mat_name, map_def)
        norm_fmt = str(map_def.get("normal_format", "NONE"))

        if strategy == "PASSTHROUGH":
            pass_fut = cls._try_passthrough_copy(
                material, channels, map_size, bit_depth, out_filepath, norm_fmt=norm_fmt, blend_data=blend_data
            )
            if pass_fut is not None:
                return pass_fut

        max_val = 65535 if bit_depth == 16 else 255
        dtype = np.uint16 if bit_depth == 16 else np.uint8
        if "rgb" in channels:
            if str(channels["rgb"].get("target", "")) == "Normal":
                packed = cls._assemble_normal_map(material, channels, map_size, norm_fmt, bit_depth, max_val, dtype)
            else:
                packed = cls._assemble_rgb_map(
                    material, channels, map_size, strategy, bit_depth, max_val, dtype, context, blend_data=blend_data
                )
        else:
            packed_opt = cls._assemble_packed_channels(
                material, channels, map_size, strategy, bit_depth, max_val, dtype, context, blend_data=blend_data
            )
            if packed_opt is None:
                return None
            packed = packed_opt

        # Convert Blender bottom-up Image.pixels row order to canonical top-down PNG orientation
        top_down = np.ascontiguousarray(packed[::-1])
        return TexturePoolManager.submit_save(top_down, out_filepath, bit_depth=bit_depth)

    @classmethod
    def pack_material_preset(
        cls,
        material: bpy.types.Material | None,
        preset: Mapping[str, object],
        export_dir: str,
        asset_name: str = "",
        target_size: tuple[int, int] = (2048, 2048),
        bit_depth: int = 8,
        strategy: str = "SMART_AUTO",
        naming_pattern: str = DEFAULT_NAMING_PATTERN,
        context: bpy.types.Context | None = None,
        *,
        blend_data: BlendData,
    ) -> list[concurrent.futures.Future[bool]]:
        """Dynamically packs and exports all enabled PBR maps defined in the active preset."""
        if blend_data is None:
            raise DependencyInjectionError("blend_data is required for pack_material_preset.")
        if bit_depth not in (8, 16):
            raise ValueError(f"Unsupported PNG bit_depth={bit_depth}; expected 8 or 16.")
        if not material or not preset or not export_dir:
            return []

        os.makedirs(export_dir, exist_ok=True)
        mat_name = re.sub(r"[^\w\-_\.]", "_", material.name or "Material")
        clean_asset = re.sub(r"[^\w\-_\.]", "_", asset_name) if asset_name else mat_name
        maps_raw = preset.get("maps", [])
        if not isinstance(maps_raw, Iterable):
            return []

        futures: list[concurrent.futures.Future[bool]] = []
        for map_def in maps_raw:
            if not isinstance(map_def, Mapping) or not map_def.get("export", True):
                continue
            fut = cls._pack_single_map(
                material,
                map_def,
                export_dir,
                clean_asset,
                mat_name,
                target_size,
                bit_depth,
                strategy,
                naming_pattern,
                context,
                blend_data,
            )
            if fut is not None:
                futures.append(fut)
        return futures


__all__ = [
    "TextureChannelPacker",
    "TexturePoolManager",
    "write_png_direct",
]
