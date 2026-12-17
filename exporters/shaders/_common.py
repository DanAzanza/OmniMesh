"""Shared constants, input validators, and HLSL building blocks for octahedral shaders."""

from __future__ import annotations

import math
import os
import re

try:
    from ...core.exceptions import ExportPipelineError
except (ImportError, ValueError):
    from core.exceptions import ExportPipelineError

_SAFE_SHADER_TEXT_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f\x7f\u2028\u2029\r\n]+')
_VALID_OCTAHEDRAL_MODES: frozenset[str] = frozenset({"OCTAHEDRAL_HEMI", "OCTAHEDRAL_SPHERE"})
_MAX_GRID_SIZE = 64

HLSL_BARYCENTRIC_SAMPLING_BODY = """    float2 gridPos = octaUV * GridSize - float2(0.5, 0.5);
    float2 cell = floor(gridPos);
    float2 f = frac(gridPos);

    float2 p0 = cell;
    float2 p1;
    float2 p2 = cell + float2(1.0, 1.0);
    float3 weights;

    if (f.x > f.y)
    {
        p1 = cell + float2(1.0, 0.0);
        weights = float3(1.0 - f.x, f.x - f.y, f.y);
    }
    else
    {
        p1 = cell + float2(0.0, 1.0);
        weights = float3(1.0 - f.y, f.y - f.x, f.x);
    }

    p0 = clamp(p0, float2(0.0, 0.0), GridSize - float2(1.0, 1.0));
    p1 = clamp(p1, float2(0.0, 0.0), GridSize - float2(1.0, 1.0));
    p2 = clamp(p2, float2(0.0, 0.0), GridSize - float2(1.0, 1.0));

    float2 uv0 = (p0 + saturate(CardUV)) / GridSize;
    float2 uv1 = (p1 + saturate(CardUV)) / GridSize;
    float2 uv2 = (p2 + saturate(CardUV)) / GridSize;"""


def sanitize_shader_label(value: str, fallback: str = "Asset") -> str:
    """Strips control characters, line separators, and filesystem-unsafe symbols for shader labels."""
    cleaned = _SAFE_SHADER_TEXT_RE.sub("_", str(value or "")).strip(" ._")
    return cleaned or fallback


def validate_grid_size(grid_size: int) -> int:
    """Validates and clamps octahedral grid resolution to [1, 64]."""
    if isinstance(grid_size, bool) or not isinstance(grid_size, (int, float)):
        raise ValueError(f"grid_size must be a numeric integer, got {grid_size!r}")
    if isinstance(grid_size, float) and not math.isfinite(grid_size):
        raise ValueError(f"grid_size must be finite, got {grid_size!r}")
    return max(1, min(_MAX_GRID_SIZE, int(grid_size)))


def validate_octahedral_mode(mode: str) -> str:
    """Validates octahedral projection mode identifier."""
    normalized = str(mode or "OCTAHEDRAL_HEMI").strip().upper()
    if normalized not in _VALID_OCTAHEDRAL_MODES:
        raise ValueError(f"Unsupported octahedral shader mode '{mode}'. Expected OCTAHEDRAL_HEMI or OCTAHEDRAL_SPHERE.")
    return normalized


def confine_shader_path(base_dir: str, filename: str) -> str:
    """Resolves ``filename`` strictly inside ``base_dir``, raising ExportPipelineError on traversal."""
    root_real = os.path.realpath(base_dir)
    target_real = os.path.realpath(os.path.join(root_real, filename))
    try:
        inside = os.path.commonpath([root_real, target_real]) == root_real
    except ValueError:
        inside = False
    if not inside:
        raise ExportPipelineError(f"Resolved shader output path '{target_real}' escapes '{root_real}'.")
    return target_real
