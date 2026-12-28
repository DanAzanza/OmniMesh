"""Opt-In Host CLI Runner for OmniMesh Phase B GUI-Blender Visual QA.

Reuses Blender discovery and extension ZIP packaging from `scripts/run_blender_tests.py`.
Launches real GUI Blender (no `-b`) with a hard watchdog timeout, validates generated
artifacts (`qa_metrics.json`, `state.blend`, `qa_review_brief.md`, PNG screenshots),
and maps results to deterministic exit codes:
  - 0: Clean pass (zero deterministic alerts)
  - 2: Completed with deterministic QA alerts
  - 1: Crash, timeout, or missing/invalid artifacts
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

try:
    from scripts.run_blender_tests import ensure_extension_zip, find_blender_binary
except ImportError:
    from run_blender_tests import ensure_extension_zip, find_blender_binary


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
        help="Output directory for screenshots, qa_metrics.json, state.blend, and qa_review_brief.md.",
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

    required = ("qa_metrics.json", "state.blend", "qa_review_brief.md")
    missing = [name for name in required if not (output_dir / name).is_file()]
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

    repo_root = Path(__file__).resolve().parent.parent
    worker_script = repo_root / "scripts" / "visual_qa_worker.py"
    if not worker_script.is_file():
        print(f"[ERROR] Visual QA worker script not found: {worker_script}", file=sys.stderr)
        return 1

    output_dir = args.output_dir.resolve()
    _prepare_output_dir(output_dir)

    env = os.environ.copy()
    env["OMNIMESH_QA_REPO_ROOT"] = str(repo_root)
    target_zip = ensure_extension_zip(str(repo_root))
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
    ]
    if args.blend_file is not None:
        cmd.extend(["--blend-file", str(args.blend_file.resolve())])
    if args.preset:
        cmd.extend(["--preset", args.preset])

    print(f"[INFO] Launching GUI Blender Visual QA (timeout={args.timeout}s)...")
    try:
        proc = subprocess.run(cmd, cwd=str(repo_root), env=env, timeout=args.timeout, check=False)
    except subprocess.TimeoutExpired:
        print(f"[FAIL] Visual QA Blender process timed out after {args.timeout}s.", file=sys.stderr)
        return 1

    if proc.returncode != 0:
        print(f"[FAIL] Visual QA Blender process exited with code {proc.returncode}.", file=sys.stderr)
        return 1

    exit_code, _metrics, messages = validate_qa_outputs(output_dir)
    if exit_code == 0:
        print(f"[PASS] Visual QA completed cleanly with zero deterministic alerts. Output: {output_dir}")
    elif exit_code == 2:
        print(f"[ALERTS] Visual QA completed with {len(messages)} deterministic alert(s). Output: {output_dir}")
        for msg in messages:
            print(f"  - {msg}")
    else:
        print(f"[FAIL] Visual QA artifact validation failed ({output_dir}):", file=sys.stderr)
        for msg in messages:
            print(f"  - {msg}", file=sys.stderr)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
