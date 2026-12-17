"""
Engine-Independent Canonical Impostor Texture Repacker & PBR Preset Adapter.
Converts a single baked canonical Metalness Impostor texture set (BaseColor, OpenGL Normal + Depth,
Metalness ORM) into target-engine or custom PBR preset formats losslessly in memory without re-baking.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import logging
import os
from pathlib import Path
import shutil
from typing import Any

import numpy as np

from .exceptions import ImpostorBakeError
from .io_utils import sanitize_filename
from .pbr_presets import PBRExportPresetManager
from .png_writer import read_png_direct, write_png_direct

logger = logging.getLogger(__name__)

_ENGINE_DEFAULT_PRESETS: dict[str, str] = {
    "UE5": "unreal_engine_5",
    "UNITY": "unity_urp_metallic",
    "UNITY_6": "unity_urp_metallic",
    "MSFS_2024": "msfs_2024_comp",
}

_SUPPORTED_CANONICAL_TARGETS: frozenset[str] = frozenset(
    {
        "Base Color",
        "Alpha",
        "Normal",
        "Ambient Occlusion",
        "Roughness",
        "Metallic",
        "Depth",
    }
)


@dataclass(frozen=True)
class CanonicalImpostorSources:
    """Resolved file paths and source channel convention for a baked Impostor master set."""

    base_name: str
    base_color_path: str
    normal_path: str
    orm_path: str
    source_convention: str = "CANONICAL"


def resolve_factory_preset_id_for_engine(target_engine: str) -> str:
    """Returns the default PBR export preset ID matching a game engine identifier."""
    return _ENGINE_DEFAULT_PRESETS.get(target_engine.upper(), "standard_pbr_split")


def resolve_preset_dict(preset: dict[str, Any] | None, target_engine: str) -> dict[str, Any]:
    """Resolves a PBR export preset dict or falls back to the engine's factory preset."""
    if preset and isinstance(preset, dict) and isinstance(preset.get("maps"), list):
        return preset
    preset_id = resolve_factory_preset_id_for_engine(target_engine)
    return PBRExportPresetManager.get_preset(preset_id)


def _to_rgba_u8(arr: np.ndarray, *, default_alpha: int = 255) -> np.ndarray:
    """Normalizes grayscale/RGB/RGBA 8-bit, 16-bit, or float PNG arrays to (H, W, 4) uint8."""
    if arr.ndim not in (2, 3) or arr.size == 0 or (arr.ndim == 3 and arr.shape[2] == 0):
        raise ValueError(f"Unsupported texture array shape: {arr.shape}")

    if arr.dtype == np.uint16:
        arr_u8 = np.rint(arr.astype(np.float32) * (255.0 / 65535.0)).clip(0, 255).astype(np.uint8)
    elif np.issubdtype(arr.dtype, np.floating):
        scaled = arr * 255.0 if float(np.nanmax(arr)) <= 1.0 and float(np.nanmin(arr)) >= 0.0 else arr
        arr_u8 = np.rint(np.nan_to_num(scaled, nan=0.0, posinf=255.0, neginf=0.0)).clip(0, 255).astype(np.uint8)
    elif arr.dtype != np.uint8:
        arr_u8 = np.clip(arr, 0, 255).astype(np.uint8)
    else:
        arr_u8 = arr

    if arr_u8.ndim == 2:
        h, w = arr_u8.shape
        out = np.empty((h, w, 4), dtype=np.uint8)
        out[:, :, :3] = arr_u8[:, :, None]
        out[:, :, 3] = default_alpha
        return out

    h, w, c = arr_u8.shape
    if c == 1:
        out = np.empty((h, w, 4), dtype=np.uint8)
        out[:, :, :3] = arr_u8
        out[:, :, 3] = default_alpha
        return out
    if c == 2:
        out = np.empty((h, w, 4), dtype=np.uint8)
        out[:, :, :3] = arr_u8[:, :, :1]
        out[:, :, 3] = arr_u8[:, :, 1]
        return out
    if c == 3:
        out = np.empty((h, w, 4), dtype=np.uint8)
        out[:, :, :3] = arr_u8
        out[:, :, 3] = default_alpha
        return out
    return np.ascontiguousarray(arr_u8[:, :, :4])


def _extract_canonical_channels(
    base_rgba: np.ndarray,
    norm_rgba: np.ndarray | None,
    orm_rgba: np.ndarray | None,
    source_convention: str,
) -> dict[str, np.ndarray]:
    """Normalizes baked Impostor arrays into engine-independent OpenGL + Metalness channels."""
    h, w = base_rgba.shape[:2]
    if norm_rgba is not None and norm_rgba.shape[:2] != (h, w):
        raise ValueError(
            f"Normal texture dimensions {norm_rgba.shape[1]}x{norm_rgba.shape[0]} do not match BaseColor {w}x{h}"
        )
    if orm_rgba is not None and orm_rgba.shape[:2] != (h, w):
        raise ValueError(
            f"ORM texture dimensions {orm_rgba.shape[1]}x{orm_rgba.shape[0]} do not match BaseColor {w}x{h}"
        )
    norm_conv = norm_rgba.copy() if norm_rgba is not None else np.zeros((h, w, 4), dtype=np.uint8)
    if norm_rgba is None:
        norm_conv[:, :, :4] = (128, 128, 255, 255)

    conv_upper = (source_convention or "CANONICAL").upper()
    if conv_upper in {"UE5", "DIRECTX", "MSFS_2024"}:
        # Unflip DirectX -Y green channel back to canonical OpenGL +Y
        norm_conv[:, :, 1] = (255 - norm_conv[:, :, 1]).astype(np.uint8)

    if orm_rgba is not None:
        if conv_upper in {"UNITY", "UNITY_6"}:
            ao = orm_rgba[:, :, 1]
            roughness = (255 - orm_rgba[:, :, 3]).astype(np.uint8)
            metallic = orm_rgba[:, :, 0]
        else:
            ao = orm_rgba[:, :, 0]
            roughness = orm_rgba[:, :, 1]
            metallic = orm_rgba[:, :, 2]
    else:
        ao = np.full((h, w), 255, dtype=np.uint8)
        roughness = np.full((h, w), 128, dtype=np.uint8)
        metallic = np.zeros((h, w), dtype=np.uint8)

    return {
        "base_rgb": base_rgba[:, :, :3],
        "alpha": base_rgba[:, :, 3],
        "normal_rgb": norm_conv[:, :, :3],
        "depth": norm_conv[:, :, 3],
        "ao": ao,
        "roughness": roughness,
        "metallic": metallic,
    }


def _map_has_canonical_source(channels_cfg: Mapping[str, Any]) -> bool:
    """Returns True when at least one channel in map definition references a baked canonical target."""
    for ch_spec in channels_cfg.values():
        if isinstance(ch_spec, dict) and ch_spec.get("target") in _SUPPORTED_CANONICAL_TARGETS:
            return True
    return False


def _resolve_scalar_channel(
    ch_spec: Mapping[str, Any],
    canonical: Mapping[str, np.ndarray],
    shape_hw: tuple[int, int],
) -> np.ndarray:
    """Resolves a single grayscale channel from canonical arrays or spec default, applying invert if configured."""
    target = str(ch_spec.get("target", ""))
    invert = bool(ch_spec.get("invert", False))
    raw_default = ch_spec.get("default", 0.0)
    default_val = 0.0 if raw_default is None else float(raw_default)

    target_key_map = {
        "Ambient Occlusion": "ao",
        "Roughness": "roughness",
        "Metallic": "metallic",
        "Alpha": "alpha",
        "Depth": "depth",
    }
    key = target_key_map.get(target)
    if key is not None:
        arr = canonical[key]
    elif target == "Base Color":
        rgb = canonical["base_rgb"].astype(np.float32)
        arr = (
            np.rint(0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]).clip(0, 255).astype(np.uint8)
        )
    else:
        fill = int(round(max(0.0, min(1.0, default_val)) * 255.0))
        arr = np.full(shape_hw, fill, dtype=np.uint8)

    return (255 - arr).astype(np.uint8) if invert else arr


def _build_rgb_map_array(
    map_def: Mapping[str, Any],
    channels_cfg: Mapping[str, Any],
    canonical: Mapping[str, np.ndarray],
    shape_hw: tuple[int, int],
) -> np.ndarray | None:
    """Packs an RGB or RGBA preset map when 'rgb' channel routing is specified."""
    rgb_spec = channels_cfg.get("rgb")
    if not isinstance(rgb_spec, dict):
        return None
    rgb_target = str(rgb_spec.get("target", ""))
    rgb_invert = bool(rgb_spec.get("invert", False))
    if rgb_target == "Normal":
        rgb = canonical["normal_rgb"].copy()
        if str(map_def.get("normal_format", "OPENGL")).upper() == "DIRECTX":
            rgb[:, :, 1] = (255 - rgb[:, :, 1]).astype(np.uint8)
    elif rgb_target == "Base Color":
        rgb = (255 - canonical["base_rgb"]).astype(np.uint8) if rgb_invert else canonical["base_rgb"]
    elif rgb_target in {"Ambient Occlusion", "Roughness", "Metallic", "Alpha", "Depth"}:
        scalar = _resolve_scalar_channel(rgb_spec, canonical, shape_hw)
        rgb = np.stack([scalar, scalar, scalar], axis=-1)
    else:
        raw_def = rgb_spec.get("default", 0.0)
        fill = int(round(max(0.0, min(1.0, 0.0 if raw_def is None else float(raw_def))) * 255.0))
        rgb = np.full((shape_hw[0], shape_hw[1], 3), fill, dtype=np.uint8)

    a_spec = channels_cfg.get("a")
    if isinstance(a_spec, dict):
        return np.dstack([rgb, _resolve_scalar_channel(a_spec, canonical, shape_hw)])
    if rgb_target == "Normal":
        # Preserve Planar Z-Depth in Normal.A so UE5 PDO & depth consumers keep precision
        return np.dstack([rgb, canonical["depth"]])
    return np.ascontiguousarray(rgb)


def _build_map_array(
    map_def: Mapping[str, Any],
    canonical: Mapping[str, np.ndarray],
) -> np.ndarray | None:
    """Packs one PBR Export Preset map array from canonical Metalness channels."""
    channels_cfg = map_def.get("channels")
    if not isinstance(channels_cfg, dict) or not _map_has_canonical_source(channels_cfg):
        return None

    h, w = canonical["alpha"].shape[:2]
    shape_hw = (h, w)

    if "rgb" in channels_cfg:
        return _build_rgb_map_array(map_def, channels_cfg, canonical, shape_hw)

    if len(channels_cfg) == 1 and "r" in channels_cfg and isinstance(channels_cfg["r"], dict):
        return np.ascontiguousarray(_resolve_scalar_channel(channels_cfg["r"], canonical, shape_hw))

    if "r" in channels_cfg and "a" in channels_cfg and "g" not in channels_cfg and "b" not in channels_cfg:
        if isinstance(channels_cfg["r"], dict) and isinstance(channels_cfg["a"], dict):
            r_arr = _resolve_scalar_channel(channels_cfg["r"], canonical, shape_hw)
            a_arr = _resolve_scalar_channel(channels_cfg["a"], canonical, shape_hw)
            return np.stack([r_arr, r_arr, r_arr, a_arr], axis=-1)

    has_alpha = isinstance(channels_cfg.get("a"), dict)
    ch_arrays: list[np.ndarray] = []
    for ch_key in ("r", "g", "b"):
        ch_spec = channels_cfg.get(ch_key)
        if isinstance(ch_spec, dict):
            ch_arrays.append(_resolve_scalar_channel(ch_spec, canonical, shape_hw))
        else:
            ch_arrays.append(np.zeros(shape_hw, dtype=np.uint8))

    if has_alpha:
        ch_arrays.append(_resolve_scalar_channel(channels_cfg["a"], canonical, shape_hw))
    else:
        ch_arrays.append(np.full(shape_hw, 255, dtype=np.uint8))

    return np.stack(ch_arrays, axis=-1)


def _resolve_map_suffix(map_def: Mapping[str, Any]) -> str:
    raw_suffix = str(map_def.get("export_suffix", "")).strip()
    clean_body = sanitize_filename(raw_suffix.lstrip("._-/\\"))
    if clean_body:
        return f"_{clean_body}"
    clean_id = sanitize_filename(str(map_def.get("id", "Map")).title())
    return f"_{clean_id or 'Map'}"


def _prefer_master_sibling(filepath: str, base_name: str, master_suffix: str) -> str:
    """Returns sibling *_Master.png backup path when present so in-place repacked files never mask masters."""
    if not filepath or not os.path.isfile(filepath):
        return ""
    if filepath.endswith("_Master.png"):
        return filepath
    sibling = os.path.join(os.path.dirname(filepath), f"T_{base_name}_Impostor{master_suffix}")
    return sibling if os.path.isfile(sibling) else filepath


def _find_slot_in_dir(directory: str, base_name: str, slot_suffix: str) -> str:
    """Finds *_Master.png first or regular PNG fallback for an impostor map slot in directory."""
    master = os.path.join(directory, f"T_{base_name}_Impostor{slot_suffix}_Master.png")
    if os.path.isfile(master):
        return master
    cand = os.path.join(directory, f"T_{base_name}_Impostor{slot_suffix}.png")
    return cand if os.path.isfile(cand) else ""


def find_canonical_impostor_sources(
    base_name: str,
    search_dirs: Sequence[str],
    material_paths: Mapping[str, str] | None = None,
    source_convention: str = "CANONICAL",
) -> CanonicalImpostorSources | None:
    """Locates baked Impostor BaseColor, Normal, and ORM textures from material links or search folders."""
    mat_map = dict(material_paths or {})
    base_p = _prefer_master_sibling(mat_map.get("BaseColor", ""), base_name, "_BaseColor_Master.png")
    norm_p = _prefer_master_sibling(mat_map.get("Normal", ""), base_name, "_Normal_Master.png")
    orm_p = _prefer_master_sibling(mat_map.get("ORM", ""), base_name, "_ORM_Master.png")

    for directory in search_dirs:
        if not directory:
            continue
        if not base_p:
            base_p = _find_slot_in_dir(directory, base_name, "_BaseColor")
        if not norm_p:
            norm_p = _find_slot_in_dir(directory, base_name, "_Normal")
        if not orm_p:
            orm_p = _find_slot_in_dir(directory, base_name, "_ORM")

    if not base_p or not os.path.isfile(base_p):
        return None

    used_master = any(p.endswith("_Master.png") for p in (base_p, norm_p, orm_p) if p)
    effective_conv = "CANONICAL" if used_master else source_convention
    return CanonicalImpostorSources(
        base_name=base_name,
        base_color_path=base_p,
        normal_path=norm_p if norm_p and os.path.isfile(norm_p) else "",
        orm_path=orm_p if orm_p and os.path.isfile(orm_p) else "",
        source_convention=effective_conv,
    )


def _backup_colliding_canonical_masters(
    sources: CanonicalImpostorSources,
    resolved_preset: Mapping[str, Any],
    output_dir: str,
    *,
    refresh_backups: bool = False,
) -> None:
    """Preserves pristine canonical master PNGs whenever an enabled preset map writes to the same path."""
    if sources.source_convention.upper() != "CANONICAL":
        return

    safe_base = sanitize_filename(sources.base_name) or "Asset"
    planned_outputs: set[str] = set()
    for map_def in resolved_preset.get("maps", []):
        if not isinstance(map_def, dict) or not map_def.get("export", True):
            continue
        channels_cfg = map_def.get("channels")
        if not isinstance(channels_cfg, dict) or not _map_has_canonical_source(channels_cfg):
            continue
        out_name = f"T_{safe_base}_Impostor{_resolve_map_suffix(map_def)}.png"
        planned_outputs.add(os.path.normcase(str((Path(output_dir) / out_name).resolve())))

    master_slots = (
        (sources.base_color_path, "_BaseColor_Master.png"),
        (sources.normal_path, "_Normal_Master.png"),
        (sources.orm_path, "_ORM_Master.png"),
    )
    for src_path, backup_suffix in master_slots:
        if not src_path or not os.path.isfile(src_path) or src_path.endswith("_Master.png"):
            continue
        if os.path.normcase(str(Path(src_path).resolve())) not in planned_outputs:
            continue
        backup_path = os.path.join(os.path.dirname(src_path), f"T_{safe_base}_Impostor{backup_suffix}")
        if refresh_backups or not os.path.isfile(backup_path):
            shutil.copy2(src_path, backup_path)


class ImpostorTextureRepacker:
    """Repacks engine-independent canonical Impostor textures into target PBR presets and companion shaders."""

    @classmethod
    def repack_impostor_textures(
        cls,
        sources: CanonicalImpostorSources,
        output_dir: str,
        target_engine: str = "UE5",
        preset: dict[str, Any] | None = None,
        refresh_master_backups: bool = False,
    ) -> dict[str, str]:
        """Repacks canonical Impostor master maps for the specified preset/engine without re-baking Cycles."""
        os.makedirs(output_dir, exist_ok=True)
        out_root = Path(output_dir).resolve()
        safe_base = sanitize_filename(sources.base_name) or "Asset"
        resolved_preset = resolve_preset_dict(preset, target_engine)
        raw_depth = resolved_preset.get("bit_depth", 8)
        bit_depth = 16 if isinstance(raw_depth, (int, float, str)) and int(raw_depth) == 16 else 8

        base_rgba = _to_rgba_u8(read_png_direct(sources.base_color_path), default_alpha=0)
        norm_rgba = (
            _to_rgba_u8(read_png_direct(sources.normal_path), default_alpha=255)
            if sources.normal_path and os.path.isfile(sources.normal_path)
            else None
        )
        orm_rgba = (
            _to_rgba_u8(read_png_direct(sources.orm_path), default_alpha=255)
            if sources.orm_path and os.path.isfile(sources.orm_path)
            else None
        )

        canonical = _extract_canonical_channels(base_rgba, norm_rgba, orm_rgba, sources.source_convention)
        _backup_colliding_canonical_masters(
            sources,
            resolved_preset,
            output_dir,
            refresh_backups=refresh_master_backups,
        )

        written: dict[str, str] = {}
        for map_def in resolved_preset.get("maps", []):
            if not isinstance(map_def, dict) or not map_def.get("export", True):
                continue
            packed = _build_map_array(map_def, canonical)
            if packed is None:
                continue

            clean_suffix = _resolve_map_suffix(map_def)
            out_path_obj = (out_root / f"T_{safe_base}_Impostor{clean_suffix}.png").resolve()
            if not out_path_obj.is_relative_to(out_root):
                raise ImpostorBakeError(f"Refusing to write repacked texture outside output_dir: {out_path_obj}")

            is_srgb = str(map_def.get("color_space", "Non-Color")).lower() == "srgb"
            map_depth = 8 if is_srgb else bit_depth
            if not write_png_direct(str(out_path_obj), packed, bit_depth=map_depth):
                raise ImpostorBakeError(f"Failed writing repacked texture '{out_path_obj}'.")

            map_key = str(map_def.get("id") or clean_suffix.lstrip("_"))
            written[map_key] = str(out_path_obj)

        return written


__all__ = [
    "CanonicalImpostorSources",
    "ImpostorTextureRepacker",
    "find_canonical_impostor_sources",
    "resolve_factory_preset_id_for_engine",
    "resolve_preset_dict",
]
