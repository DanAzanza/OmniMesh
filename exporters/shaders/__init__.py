"""
OmniMesh Companion Shader Generators.
Provides engine-specific shader generation for modern Octahedral Impostors.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import logging
import os

try:
    from ...core.exceptions import ExportPipelineError
    from ...core.io_utils import atomic_write_text, sanitize_filename
except (ImportError, ValueError):
    from core.exceptions import ExportPipelineError
    from core.io_utils import atomic_write_text, sanitize_filename

from ._common import confine_shader_path
from .unity_octahedral import generate_unity_octahedral_hlsl
from .unreal_octahedral import generate_ue5_setup_guide, generate_unreal_octahedral_hlsl

logger = logging.getLogger(__name__)


def _normalize_shader_engine(target_engine: str) -> str:
    eng_upper = str(target_engine or "ALL").strip().upper()
    if eng_upper in {"UNITY", "UNITY_6"}:
        return "UNITY"
    if eng_upper in {"UE5", "ALL", "MSFS_2024"}:
        return eng_upper
    raise ValueError(f"Unsupported companion shader target_engine '{target_engine}'.")


def _write_shader_artifact(base_dir: str, filename: str, content: str, prefix: str) -> str:
    """Confines and atomically writes a shader or guide artifact to disk."""
    dest_path = confine_shader_path(base_dir, filename)
    try:
        os.makedirs(base_dir, exist_ok=True)
        atomic_write_text(dest_path, content, encoding="utf-8", prefix=prefix, sync=True, create_parents=True)
    except OSError as exc:
        raise ExportPipelineError(f"Failed writing shader artifact '{dest_path}': {exc}") from exc
    return dest_path


def export_companion_shaders(
    base_name: str,
    output_dir: str,
    target_engine: str = "ALL",
    grid_size: int = 8,
    alpha_scissor: float = 0.5,
    custom_params: Mapping[str, object] | None = None,
    mode: str = "OCTAHEDRAL_HEMI",
) -> dict[str, str]:
    """Generates and saves companion shader files for 'UNITY'/'UNITY_6', 'UE5', or 'ALL'."""
    _ = alpha_scissor
    if not output_dir or "\x00" in output_dir:
        raise ExportPipelineError("Shader export output directory is empty or contains null bytes.")

    engine_norm = _normalize_shader_engine(target_engine)
    file_stem = sanitize_filename(base_name, fallback="Impostor")
    shader_dir = os.path.join(output_dir, "shaders")
    results: dict[str, str] = {}

    if engine_norm in {"UNITY", "ALL"}:
        unity_code = generate_unity_octahedral_hlsl(
            base_name=base_name,
            grid_size=grid_size,
            custom_params=custom_params,
            mode=mode,
        )
        unity_path = _write_shader_artifact(shader_dir, f"{file_stem}_Octahedral.hlsl", unity_code, "omnimesh_sh_")
        results["UNITY"] = unity_path
        logger.info("Exported Unity companion shader: %s", unity_path)

    if engine_norm in {"UE5", "ALL"}:
        unreal_code = generate_unreal_octahedral_hlsl(
            base_name=base_name,
            grid_size=grid_size,
            custom_params=custom_params,
            mode=mode,
        )
        unreal_path = _write_shader_artifact(
            shader_dir, f"{file_stem}_Octahedral_UE5.hlsl", unreal_code, "omnimesh_sh_"
        )
        results["UE5"] = unreal_path
        logger.info("Exported Unreal Engine companion shader: %s", unreal_path)

    return results


def resolve_shader_engine_for_preset(preset_id: str, target_engine: str) -> str:
    """Maps an active PBR preset identifier and target engine into a companion shader target."""
    pid_lower = (preset_id or "").lower()
    if "unity" in pid_lower:
        return "UNITY"
    if "unreal" in pid_lower or "ue5" in pid_lower:
        return "UE5"
    eng_upper = (target_engine or "UE5").strip().upper()
    if eng_upper in {"UNITY", "UNITY_6"}:
        return "UNITY"
    return eng_upper


def _pick_repacked_filename(packed_maps: Mapping[str, str] | None, candidate_keys: tuple[str, ...]) -> str:
    if not packed_maps:
        return ""
    for key in candidate_keys:
        val = packed_maps.get(key)
        if val:
            return os.path.basename(val)
    return ""


def export_octahedral_companion_bundle(
    base_name: str,
    output_dir: str,
    target_engine: str = "ALL",
    grid_size: int = 8,
    sphere_radius: float = 1.0,
    sphere_center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    mode: str = "OCTAHEDRAL_HEMI",
    packed_maps: Mapping[str, str] | None = None,
    alpha_scissor: float = 0.5,
    shader_exporter: Callable[..., dict[str, str]] | None = None,
    write_guide: bool = True,
) -> dict[str, str]:
    """Exports companion octahedral HLSL shaders and, for UE5 targets, a filename-accurate setup guide."""
    exporter_fn = shader_exporter or export_companion_shaders
    results: dict[str, str] = {}
    shader_res = exporter_fn(
        base_name=base_name,
        output_dir=output_dir,
        target_engine=target_engine,
        grid_size=grid_size,
        alpha_scissor=alpha_scissor,
        mode=mode,
    )
    if isinstance(shader_res, dict):
        results.update(shader_res)

    engine_norm = _normalize_shader_engine(target_engine)
    if write_guide and engine_norm in {"UE5", "ALL"} and mode in {"OCTAHEDRAL_HEMI", "OCTAHEDRAL_SPHERE"}:
        file_stem = sanitize_filename(base_name, fallback="Impostor")
        guide_text = generate_ue5_setup_guide(
            base_name=base_name,
            grid_size=grid_size,
            sphere_radius=float(sphere_radius),
            sphere_center=sphere_center,
            mode=mode,
            normal_filename=_pick_repacked_filename(packed_maps, ("normal", "norm", "Normal")),
            orm_filename=_pick_repacked_filename(packed_maps, ("orm", "ORM", "comp")),
            base_color_filename=_pick_repacked_filename(packed_maps, ("base_color", "albedo", "BaseColor")),
        )
        guide_path = _write_shader_artifact(output_dir, f"README_{file_stem}_UE5_SETUP.txt", guide_text, "omnimesh_gd_")
        results["UE5_Guide"] = guide_path
        logger.info("Exported UE5 octahedral setup guide: %s", guide_path)

    return results


__all__ = [
    "export_companion_shaders",
    "export_octahedral_companion_bundle",
    "generate_ue5_setup_guide",
    "generate_unity_octahedral_hlsl",
    "generate_unreal_octahedral_hlsl",
    "resolve_shader_engine_for_preset",
]
