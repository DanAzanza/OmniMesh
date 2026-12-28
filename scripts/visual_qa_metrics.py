"""Pure-Python / NumPy metrics, contact sheet, baseline diff, and summary renderer for Visual QA.

All RGBA arrays use shape `(H, W, 4)` float32 in `[0.0, 1.0]` with Blender's native
bottom-left origin (`row 0` = bottom edge, matching `bpy.types.Image.pixels` and
`region.x, region.y`). No `bpy` dependency; safe to import and unit test on host Python.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import math
from pathlib import Path
import shutil

import numpy as np


def to_int(value: object, default: int = 0) -> int:
    """Safely convert an arbitrary JSON-like value to int."""
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return int(value)
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError:
            return default
    return default


def to_float(value: object, default: float = 0.0) -> float:
    """Safely convert an arbitrary JSON-like value to finite float."""
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        fval = float(value)
        return fval if math.isfinite(fval) else default
    if isinstance(value, str):
        try:
            fval = float(value.strip())
            return fval if math.isfinite(fval) else default
        except ValueError:
            return default
    return default


def _to_bbox_triple(value: object) -> tuple[float, float, float] | None:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or len(value) != 3:
        return None
    coords = (to_float(value[0], float("nan")), to_float(value[1], float("nan")), to_float(value[2], float("nan")))
    if not all(math.isfinite(c) for c in coords):
        return None
    return coords


def compute_bbox_drift_pct(
    base_dims: Sequence[float] | None,
    other_dims: Sequence[float] | None,
) -> float:
    """Compute maximum relative bounding-box extent drift (%) between two axis triples."""
    if base_dims is None or other_dims is None or len(base_dims) != 3 or len(other_dims) != 3:
        return 0.0
    max_drift = 0.0
    for base_val, other_val in zip(base_dims, other_dims, strict=True):
        denom = max(abs(float(base_val)), 1e-6)
        drift = abs(float(other_val) - float(base_val)) / denom * 100.0
        if drift > max_drift:
            max_drift = drift
    return round(max_drift, 3)


def extract_silhouette_mask(rgba: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Extract a boolean `(H, W)` foreground mask from a white-on-black RGBA array."""
    if rgba.ndim != 3 or rgba.shape[2] < 3:
        raise ValueError(f"Expected (H, W, C>=3) image array, got shape {rgba.shape}.")
    return np.asarray(np.max(rgba[..., :3], axis=-1) >= float(threshold), dtype=bool)


def compute_silhouette_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> tuple[float, float]:
    """Return `(iou, missing_area_pct)` comparing candidate `mask_b` against reference `mask_a`."""
    if mask_a.shape != mask_b.shape:
        raise ValueError(f"Silhouette mask shapes must match: {mask_a.shape} vs {mask_b.shape}.")
    bool_a = np.asarray(mask_a, dtype=bool)
    bool_b = np.asarray(mask_b, dtype=bool)
    inter = int(np.count_nonzero(bool_a & bool_b))
    union = int(np.count_nonzero(bool_a | bool_b))
    if union == 0:
        return 1.0, 0.0
    area_a = int(np.count_nonzero(bool_a))
    missing = int(np.count_nonzero(bool_a & ~bool_b))
    missing_pct = (missing / area_a * 100.0) if area_a > 0 else 0.0
    return round(inter / union, 6), round(missing_pct, 4)


def build_contact_sheet_rgba(rows: Sequence[Sequence[np.ndarray]], *, pad_px: int = 8) -> np.ndarray:
    """Stitch equal-sized bottom-left-origin RGBA tiles into one grid image.

    `rows[0]` is placed visually at the top of the canvas (high Y indices).
    """
    if not rows or any(len(row) == 0 for row in rows):
        raise ValueError("rows must be a non-empty sequence of non-empty tile sequences.")
    if pad_px < 0:
        raise ValueError(f"pad_px must be non-negative, got {pad_px}.")

    ref_shape = rows[0][0].shape
    if len(ref_shape) != 3 or ref_shape[2] != 4:
        raise ValueError(f"Expected (H, W, 4) RGBA tiles, got shape {ref_shape}.")
    tile_h, tile_w = int(ref_shape[0]), int(ref_shape[1])
    for row in rows:
        for tile in row:
            if tile.shape != ref_shape:
                raise ValueError(f"All contact-sheet tiles must match shape {ref_shape}, got {tile.shape}.")

    num_rows = len(rows)
    max_cols = max(len(row) for row in rows)
    total_h = num_rows * tile_h + (num_rows + 1) * pad_px
    total_w = max_cols * tile_w + (max_cols + 1) * pad_px

    canvas = np.empty((total_h, total_w, 4), dtype=np.float32)
    canvas[..., 0] = 0.08
    canvas[..., 1] = 0.08
    canvas[..., 2] = 0.09
    canvas[..., 3] = 1.0

    for r_idx, row in enumerate(rows):
        y_top = total_h - pad_px - r_idx * (tile_h + pad_px)
        y_bot = y_top - tile_h
        for c_idx, tile in enumerate(row):
            x_left = pad_px + c_idx * (tile_w + pad_px)
            canvas[y_bot:y_top, x_left : x_left + tile_w, :] = np.asarray(tile, dtype=np.float32)
    return canvas


def crop_rgba_region(rgba: np.ndarray, x: int, y: int, width: int, height: int) -> np.ndarray:
    """Crop a Blender bottom-left-origin `(x, y, width, height)` region with bounds clamping."""
    if rgba.ndim != 3 or rgba.shape[2] != 4:
        raise ValueError(f"Expected (H, W, 4) RGBA array, got shape {rgba.shape}.")
    img_h, img_w = int(rgba.shape[0]), int(rgba.shape[1])
    x0 = max(0, min(img_w, int(x)))
    y0 = max(0, min(img_h, int(y)))
    x1 = max(x0, min(img_w, int(x) + max(0, int(width))))
    y1 = max(y0, min(img_h, int(y) + max(0, int(height))))
    return np.ascontiguousarray(rgba[y0:y1, x0:x1, :], dtype=np.float32)


def compare_rgba_to_baseline(
    current: np.ndarray,
    baseline: np.ndarray,
    *,
    channel_tol: float = 0.03,
    max_diff_pct: float = 0.5,
) -> tuple[dict[str, object], np.ndarray | None]:
    """Compare current RGBA against golden baseline; emit magenta diff overlay only on failure."""
    if current.shape != baseline.shape or current.ndim != 3 or current.shape[2] != 4:
        return (
            {
                "passed": False,
                "diff_pixel_pct": 100.0,
                "max_channel_delta": 1.0,
                "shape_mismatch": True,
            },
            None,
        )

    curr_f = np.asarray(current, dtype=np.float32)
    base_f = np.asarray(baseline, dtype=np.float32)
    rgb_delta = np.max(np.abs(curr_f[..., :3] - base_f[..., :3]), axis=-1)
    total_px = int(rgb_delta.size)
    if total_px == 0:
        return (
            {
                "passed": True,
                "diff_pixel_pct": 0.0,
                "max_channel_delta": 0.0,
                "shape_mismatch": False,
            },
            None,
        )

    max_delta = float(np.max(rgb_delta))
    changed = rgb_delta > float(channel_tol)
    diff_pct = float(np.count_nonzero(changed)) / total_px * 100.0
    passed = diff_pct <= float(max_diff_pct)
    result: dict[str, object] = {
        "passed": passed,
        "diff_pixel_pct": round(diff_pct, 4),
        "max_channel_delta": round(max_delta, 4),
        "shape_mismatch": False,
    }
    if passed:
        return result, None

    diff_rgba = np.empty_like(curr_f, dtype=np.float32)
    diff_rgba[..., :3] = curr_f[..., :3] * 0.25
    diff_rgba[..., 3] = 1.0
    diff_rgba[changed, 0] = 1.0
    diff_rgba[changed, 1] = 0.08
    diff_rgba[changed, 2] = 0.55
    diff_rgba[changed, 3] = 1.0
    return result, diff_rgba


def run_baseline_step(
    *,
    output_dir: Path,
    baselines_dir: Path | None,
    baseline_files: Sequence[str],
    metrics: dict[str, object],
    update_baselines: bool,
    no_baseline_check: bool,
    load_rgba: Callable[[Path], np.ndarray],
    save_rgba: Callable[[Path, np.ndarray], None],
) -> dict[str, object]:
    """Compare captured PNGs against Golden Baselines or update them when hard alerts are empty."""
    if no_baseline_check or baselines_dir is None:
        return {"enabled": False, "mode": "disabled", "status": "DISABLED", "baselines_dir": "", "items": []}

    resolved_dir = baselines_dir.resolve()
    if update_baselines:
        prelim = dict(metrics)
        prelim["baseline_report"] = {"enabled": True, "mode": "update", "status": "PENDING", "items": []}
        if evaluate_deterministic_alerts(prelim):
            return {
                "enabled": True,
                "mode": "update",
                "status": "BLOCKED_BY_ALERTS",
                "baselines_dir": str(resolved_dir),
                "items": [],
            }
        resolved_dir.mkdir(parents=True, exist_ok=True)
        items: list[dict[str, object]] = []
        for fname in baseline_files:
            src = output_dir / fname
            if src.is_file():
                shutil.copy2(src, resolved_dir / fname)
                items.append({"file": fname, "status": "UPDATED", "diff_pixel_pct": 0.0, "max_channel_delta": 0.0})
        return {
            "enabled": True,
            "mode": "update",
            "status": "UPDATED",
            "baselines_dir": str(resolved_dir),
            "items": items,
        }

    items = []
    overall = "PASS"
    for fname in baseline_files:
        curr_path = output_dir / fname
        base_path = resolved_dir / fname
        if not base_path.is_file() or not curr_path.is_file():
            items.append({"file": fname, "status": "MISSING", "diff_pixel_pct": 100.0, "max_channel_delta": 0.0})
            overall = "MISSING" if overall == "PASS" else overall
            continue
        result, diff_rgba = compare_rgba_to_baseline(load_rgba(curr_path), load_rgba(base_path))
        passed = bool(result["passed"])
        if not passed:
            overall = "FAIL"
            if diff_rgba is not None:
                save_rgba(output_dir / f"diff_{fname}", diff_rgba)
        entry = dict(result)
        entry["file"] = fname
        entry["status"] = "PASS" if passed else "FAIL"
        items.append(entry)
    return {"enabled": True, "mode": "compare", "status": overall, "baselines_dir": str(resolved_dir), "items": items}


def _extract_tiers(metrics: dict[str, object]) -> list[dict[str, object]]:
    raw_tiers = metrics.get("tiers")
    if not isinstance(raw_tiers, list):
        return []
    return [entry for entry in raw_tiers if isinstance(entry, dict)]


def _iou_threshold_for_tier(tier_index: int) -> float:
    if tier_index == 1:
        return 0.90
    if tier_index == 2:
        return 0.80
    return 0.65


def _check_tier_alerts(tiers: list[dict[str, object]], lod0_after: int) -> list[str]:
    alerts: list[str] = []
    for tier in tiers:
        tier_idx = to_int(tier.get("tier_index"), 0)
        tier_name = str(tier.get("name") or f"LOD{tier_idx}")
        health_issues = tier.get("mesh_health_issues")
        if isinstance(health_issues, list) and health_issues:
            alerts.append(f"MESH_HEALTH {tier_name}: {len(health_issues)} issue(s) ({health_issues[0]}).")

        if tier_idx < 1:
            continue
        actual_tris = to_int(tier.get("actual_tris"), 0)
        is_impostor = bool(tier.get("is_impostor", False))
        if actual_tris <= 0:
            alerts.append(f"{tier_name} generated with non-positive triangle count ({actual_tris}).")
        elif not is_impostor and lod0_after > 0 and actual_tris >= lod0_after:
            alerts.append(f"{tier_name} failed to reduce triangles relative to LOD0 ({actual_tris} >= {lod0_after}).")

        if is_impostor:
            continue
        threshold = _iou_threshold_for_tier(tier_idx)
        for view_key, label in (("silhouette_iou_34", "3/4"), ("silhouette_iou_side", "side")):
            raw_iou = tier.get(view_key)
            if isinstance(raw_iou, (int, float)) and not isinstance(raw_iou, bool):
                iou_val = float(raw_iou)
                if math.isfinite(iou_val) and iou_val < threshold:
                    alerts.append(f"SILHOUETTE_IOU {tier_name} ({label}): {iou_val:.3f} < threshold {threshold:.2f}.")
    return alerts


def _check_baseline_alerts(metrics: dict[str, object]) -> list[str]:
    report = metrics.get("baseline_report")
    if not isinstance(report, dict):
        return []
    if not bool(report.get("enabled", False)):
        return []
    mode = str(report.get("mode", "compare"))
    if mode == "update":
        if str(report.get("status", "")) == "BLOCKED_BY_ALERTS":
            return ["BASELINE_UPDATE_BLOCKED: refused to overwrite golden baselines while hard alerts exist."]
        return []

    raw_items = report.get("items")
    if not isinstance(raw_items, list):
        return []
    alerts: list[str] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        fname = str(item.get("file", "unknown"))
        status = str(item.get("status", ""))
        if status == "MISSING":
            alerts.append(f"MISSING_BASELINE: {fname}")
        elif status == "FAIL":
            if bool(item.get("shape_mismatch", False)):
                alerts.append(f"BASELINE_DIFF: {fname} (shape mismatch)")
            else:
                pct = to_float(item.get("diff_pixel_pct"), 0.0)
                alerts.append(f"BASELINE_DIFF: {fname} ({pct:.2f}% pixels changed)")
    return alerts


def evaluate_deterministic_alerts(metrics: dict[str, object]) -> list[str]:
    """Evaluate hard Visual-QA invariants, silhouette IoU, mesh health, and baseline diffs."""
    alerts: list[str] = []

    lod0_before = to_int(metrics.get("lod0_tris_before"), 0)
    lod0_after = to_int(metrics.get("lod0_tris_after"), lod0_before)
    if lod0_after != lod0_before:
        alerts.append(f"LOD0 triangle count mutated during generation: before={lod0_before}, after={lod0_after}.")
    if metrics.get("lod0_immutability_ok") is False:
        alerts.append("LOD0_MUTATED: LOD0 snapshot changed during generation.")

    tiers = _extract_tiers(metrics)
    alerts.extend(_check_tier_alerts(tiers, lod0_after))

    micro_mat_count = to_int(metrics.get("input_micro_material_count"), 0)
    mat_reduction_enabled = bool(metrics.get("material_reduction_enabled", False))
    non_impostor_tiers = [t for t in tiers if not bool(t.get("is_impostor", False))]
    if micro_mat_count >= 3 and mat_reduction_enabled and len(non_impostor_tiers) >= 2:
        lod0_tier = next((t for t in non_impostor_tiers if to_int(t.get("tier_index"), 0) == 0), non_impostor_tiers[0])
        deepest_tier = max(non_impostor_tiers, key=lambda t: to_int(t.get("tier_index"), 0))
        lod0_mats = to_int(lod0_tier.get("mat_slots_count"), 0)
        deepest_mats = to_int(deepest_tier.get("mat_slots_count"), 0)
        if lod0_mats > 0 and deepest_mats >= lod0_mats:
            deepest_name = str(deepest_tier.get("name") or f"LOD{to_int(deepest_tier.get('tier_index'), 0)}")
            alerts.append(
                f"{deepest_name} failed to reduce material slots ({deepest_mats} >= LOD0 {lod0_mats}) "
                f"despite {micro_mat_count} micro-materials."
            )

    bbox_drift_pct = metrics.get("lod1_bbox_drift_pct")
    if bbox_drift_pct is not None:
        drift_val = to_float(bbox_drift_pct, 0.0)
    else:
        drift_val = compute_bbox_drift_pct(
            _to_bbox_triple(metrics.get("lod0_bbox_dims")),
            _to_bbox_triple(metrics.get("lod1_bbox_dims")),
        )
    if drift_val > 5.0:
        alerts.append(f"LOD1 bounding-box extent drift exceeds 5.0% threshold ({drift_val:.2f}%).")

    non_finite_count = to_int(metrics.get("non_finite_count"), 0)
    if non_finite_count > 0 or bool(metrics.get("has_non_finite_geometry", False)):
        alerts.append(f"Non-finite vertex or normal values detected (count={non_finite_count}).")

    if bool(metrics.get("use_occlusion_culling", False)):
        fell_back = bool(metrics.get("gpu_occlusion_fallback_to_cpu", False))
        gpu_succeeded = bool(metrics.get("gpu_occlusion_succeeded", False))
        if fell_back or not gpu_succeeded:
            alerts.append(
                "GPU occlusion culling was requested but fell back to CPU (or GPU rasterization did not execute)."
            )

    alerts.extend(_check_baseline_alerts(metrics))
    return alerts


def _format_iou(value: object) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value)):
        return f"{float(value):.3f}"
    return "n/a"


def render_qa_summary_md(metrics: dict[str, object], alerts: Sequence[str]) -> str:
    """Render a concise, human-readable Visual QA Markdown summary."""
    asset_name = str(metrics.get("asset_name", "Unknown"))
    preset = str(metrics.get("preset", "default"))
    status = "PASS" if not alerts else "FAIL"
    unit_scale = to_float(metrics.get("unit_scale"), 1.0)
    lod0_before = to_int(metrics.get("lod0_tris_before"), 0)
    lod0_after = to_int(metrics.get("lod0_tris_after"), 0)
    drift_pct = to_float(metrics.get("lod1_bbox_drift_pct"), 0.0)
    gpu_ok = bool(metrics.get("gpu_occlusion_succeeded", False))
    gpu_fb = bool(metrics.get("gpu_occlusion_fallback_to_cpu", False))

    lines: list[str] = [
        f"# OmniMesh Visual QA Summary — `{asset_name}` ({status})",
        "",
        f"- **Status**: **{status}**",
        f"- **Preset**: `{preset}` | **Unit Scale**: `{unit_scale}`",
        f"- **LOD0 Tris**: `{lod0_before}` -> `{lod0_after}` | **LOD1 BBox Drift**: `{drift_pct:.3f}%`",
        f"- **GPU Occlusion**: succeeded=`{gpu_ok}`, cpu_fallback=`{gpu_fb}`",
        "",
        "## LOD Tiers",
        "| Tier | Tris | Mats | Dist (m) | BBox (m) | IoU 3/4 | IoU Side | Mesh Health |",
        "| :--- | ---: | ---: | ---: | :--- | ---: | ---: | :--- |",
    ]

    tiers = _extract_tiers(metrics)
    if tiers:
        for tier in tiers:
            name = str(tier.get("name") or f"LOD{to_int(tier.get('tier_index'), 0)}")
            tris = to_int(tier.get("actual_tris"), 0)
            mats = to_int(tier.get("mat_slots_count"), 0)
            dist = to_float(tier.get("distance_m"), 0.0)
            bbox = _to_bbox_triple(tier.get("bbox_dims"))
            bbox_str = f"({bbox[0]:.3f}, {bbox[1]:.3f}, {bbox[2]:.3f})" if bbox is not None else "n/a"
            iou_34 = _format_iou(tier.get("silhouette_iou_34"))
            iou_side = _format_iou(tier.get("silhouette_iou_side"))
            raw_issues = tier.get("mesh_health_issues")
            issue_count = len(raw_issues) if isinstance(raw_issues, list) else 0
            health_str = "OK" if issue_count == 0 else f"FAIL ({issue_count})"
            lines.append(
                f"| `{name}` | {tris} | {mats} | {dist:.2f} | {bbox_str} | {iou_34} | {iou_side} | {health_str} |"
            )
    else:
        lines.append("| *(no tiers recorded)* | 0 | 0 | 0.00 | n/a | n/a | n/a | n/a |")

    report = metrics.get("baseline_report")
    if isinstance(report, dict):
        b_status = str(report.get("status", "UNKNOWN"))
        b_dir = str(report.get("baselines_dir", ""))
        lines.extend(["", f"## Golden Baselines ({b_status})", f"- **Directory**: `{b_dir}`"])
        raw_items = report.get("items")
        if isinstance(raw_items, list) and raw_items:
            lines.extend(["| File | Status | Diff % | Max Delta |", "| :--- | :--- | ---: | ---: |"])
            for item in raw_items:
                if not isinstance(item, dict):
                    continue
                fname = str(item.get("file", ""))
                istat = str(item.get("status", ""))
                diff_pct = to_float(item.get("diff_pixel_pct"), 0.0)
                max_d = to_float(item.get("max_channel_delta"), 0.0)
                lines.append(f"| `{fname}` | `{istat}` | {diff_pct:.3f}% | {max_d:.4f} |")

    lines.extend(["", "## Alerts"])
    if alerts:
        for alert in alerts:
            lines.append(f"- **ALERT**: {alert}")
    else:
        lines.append("- None")
    lines.append("")
    return "\n".join(lines)
