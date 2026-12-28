"""Opt-In Host CLI Runner for OmniMesh GUI-Blender Visual Regression QA.

Reuses Blender discovery and extension ZIP packaging from `scripts/run_blender_tests.py`.
Launches real GUI Blender (no `-b`) with a hard watchdog timeout, validates generated
artifacts (`lod_contact_sheet.png`, UI crops, `qa_metrics.json`, `qa_summary.md`, `state.blend`),
and maps results to deterministic exit codes:
  - 0: Clean pass (or clean baseline update)
  - 2: Completed with deterministic QA alerts or baseline mismatch/missing
  - 1: Crash, timeout, or missing/invalid artifacts
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

try:
    from scripts.run_blender_tests import ensure_extension_zip, find_blender_binary
except ImportError:
    from run_blender_tests import ensure_extension_zip, find_blender_binary

_REQUIRED_OUTPUTS: tuple[str, ...] = (
    "lod_contact_sheet.png",
    "qa_metrics.json",
    "qa_summary.md",
    "state.blend",
)
_REPO_ROOT = Path(__file__).resolve().parent.parent


def _sanitize_asset_key(stem: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", stem.strip()).strip("._-")
    return cleaned or "asset"


def resolve_baselines_dir(blend_file: Path | None, baselines_dir: Path | None) -> Path:
    """Resolve Golden-Reference baseline directory for the target asset."""
    if baselines_dir is not None:
        return baselines_dir.resolve()
    asset_key = "default_fixture" if blend_file is None else _sanitize_asset_key(blend_file.stem)
    return (_REPO_ROOT / "qa_baselines" / asset_key).resolve()


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run OmniMesh GUI-Blender Visual QA capture harness.")
    parser.add_argument(
        "--blend-file",
        type=Path,
        default=None,
        help="Optional user .blend asset path (omit to use built-in hard-surface fixture).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("qa_artifacts/latest"),
        help="Output directory for screenshots, qa_metrics.json, qa_summary.md, and state.blend.",
    )
    parser.add_argument(
        "--baselines-dir",
        type=Path,
        default=None,
        help="Golden-Reference baseline directory (default: qa_baselines/<asset_key>).",
    )
    parser.add_argument(
        "--update-baselines",
        action="store_true",
        help="Write newly captured reference PNGs into --baselines-dir when hard checks pass.",
    )
    parser.add_argument(
        "--no-baseline-check",
        action="store_true",
        help="Skip Golden-Reference baseline comparison (useful for ad-hoc unbaselined .blend files).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=120,
        help="Hard watchdog timeout in seconds for the GUI Blender subprocess (default: 120).",
    )
    parser.add_argument(
        "--preset",
        type=str,
        default="",
        help="Optional OmniMesh LOD preset name to apply before generation.",
    )
    return parser.parse_args(argv)


def _prepare_output_dir(output_dir: Path) -> None:
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)


def validate_qa_outputs(output_dir: Path) -> tuple[int, dict[str, object] | None, list[str]]:
    """Validate Visual QA output artifacts and return (exit_code, metrics, alerts_or_errors)."""
    error_file = output_dir / "qa_error.txt"
    if error_file.is_file():
        detail = error_file.read_text(encoding="utf-8", errors="replace").strip().splitlines()
        summary = detail[-1] if detail else "Unknown worker error"
        return 1, None, [f"Worker reported error in qa_error.txt: {summary}"]

    missing = [name for name in _REQUIRED_OUTPUTS if not (output_dir / name).is_file()]
    if missing:
        return 1, None, [f"Missing required QA artifact(s): {', '.join(missing)}"]

    try:
        raw_metrics = json.loads((output_dir / "qa_metrics.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return 1, None, [f"Failed parsing qa_metrics.json: {exc}"]

    if not isinstance(raw_metrics, dict):
        return 1, None, ["qa_metrics.json root payload must be a JSON object."]

    raw_shots = raw_metrics.get("screenshots")
    if not isinstance(raw_shots, list) or not raw_shots:
        return 1, raw_metrics, ["qa_metrics.json did not record any captured PNG screenshots."]

    missing_shots = [str(s) for s in raw_shots if not (output_dir / str(s)).is_file()]
    if missing_shots:
        return 1, raw_metrics, [f"Missing captured screenshot(s): {', '.join(missing_shots)}"]

    raw_alerts = raw_metrics.get("deterministic_alerts")
    alerts = [str(a) for a in raw_alerts] if isinstance(raw_alerts, list) else []
    if alerts:
        return 2, raw_metrics, alerts
    return 0, raw_metrics, []


def _format_summary_lines(metrics: dict[str, object]) -> list[str]:
    lines: list[str] = []
    raw_tiers = metrics.get("tiers")
    if isinstance(raw_tiers, list):
        for entry in raw_tiers:
            if not isinstance(entry, dict):
                continue
            name = str(entry.get("name") or f"LOD{entry.get('tier_index', 0)}")
            tris = entry.get("actual_tris", 0)
            mats = entry.get("mat_slots_count", 0)
            iou_34 = entry.get("silhouette_iou_34")
            iou_side = entry.get("silhouette_iou_side")
            iou_str = (
                f"{float(iou_34):.3f}/{float(iou_side):.3f}"
                if isinstance(iou_34, (int, float)) and isinstance(iou_side, (int, float))
                else "n/a"
            )
            issues = entry.get("mesh_health_issues")
            health = "OK" if not (isinstance(issues, list) and issues) else f"FAIL({len(issues)})"
            lines.append(f"  {name}: tris={tris}, mats={mats}, IoU(3/4,side)={iou_str}, health={health}")
    report = metrics.get("baseline_report")
    if isinstance(report, dict):
        lines.append(f"  Baselines: {report.get('status', 'UNKNOWN')} ({report.get('baselines_dir', '')})")
    return lines


def main(argv: list[str] | None = None) -> int:
    """Launch GUI Blender Visual QA worker and report PASS (0), ALERTS (2), or FAIL (1)."""
    args = _parse_args(argv)
    if args.blend_file is not None and not args.blend_file.is_file():
        print(f"[ERROR] Blend file not found: {args.blend_file}", file=sys.stderr)
        return 1

    blender_bin = find_blender_binary()
    if not blender_bin:
        print(
            "[ERROR] Could not locate Blender executable. Set BLENDER_PATH environment variable.",
            file=sys.stderr,
        )
        return 1

    worker_script = _REPO_ROOT / "scripts" / "visual_qa_worker.py"
    if not worker_script.is_file():
        print(f"[ERROR] Visual QA worker script not found: {worker_script}", file=sys.stderr)
        return 1

    output_dir = args.output_dir.resolve()
    baselines_dir = resolve_baselines_dir(args.blend_file, args.baselines_dir)
    _prepare_output_dir(output_dir)

    env = os.environ.copy()
    env["OMNIMESH_QA_REPO_ROOT"] = str(_REPO_ROOT)
    target_zip = ensure_extension_zip(str(_REPO_ROOT))
    if target_zip:
        env["OMNIMESH_QA_EXTENSION_ZIP"] = target_zip

    cmd: list[str] = [
        blender_bin,
        "--factory-startup",
        "--window-geometry",
        "0",
        "0",
        "1920",
        "1080",
        "--python-exit-code",
        "1",
        "--python",
        str(worker_script),
        "--",
        "--output-dir",
        str(output_dir),
        "--baselines-dir",
        str(baselines_dir),
    ]
    if args.blend_file is not None:
        cmd.extend(["--blend-file", str(args.blend_file.resolve())])
    if args.preset:
        cmd.extend(["--preset", args.preset])
    if args.update_baselines:
        cmd.append("--update-baselines")
    if args.no_baseline_check:
        cmd.append("--no-baseline-check")

    print(f"[INFO] Launching GUI Blender Visual QA (timeout={args.timeout}s)...")
    try:
        proc = subprocess.run(cmd, cwd=str(_REPO_ROOT), env=env, timeout=args.timeout, check=False)
    except subprocess.TimeoutExpired:
        print(f"[FAIL] Visual QA Blender process timed out after {args.timeout}s.", file=sys.stderr)
        return 1

    if proc.returncode != 0:
        print(f"[FAIL] Visual QA Blender process exited with code {proc.returncode}.", file=sys.stderr)
        return 1

    exit_code, metrics, messages = validate_qa_outputs(output_dir)
    if metrics is not None:
        for line in _format_summary_lines(metrics):
            print(line)
    if exit_code == 0:
        print(f"[PASS] Visual QA completed cleanly. Output: {output_dir}")
    elif exit_code == 2:
        print(f"[ALERTS] Visual QA completed with {len(messages)} alert(s). Output: {output_dir}")
        for msg in messages:
            print(f"  - {msg}")
    else:
        print(f"[FAIL] Visual QA artifact validation failed ({output_dir}):", file=sys.stderr)
        for msg in messages:
            print(f"  - {msg}", file=sys.stderr)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
