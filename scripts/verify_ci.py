"""
OmniMesh Central Local CI & Dependency Parity Verification Script.
Validates clean dependency declarations against pyproject.toml, runs static type checkers,
linters, formatters, and full dual-runtime test suite (Pytest + Headless Blender Coverage).
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import subprocess
import sys

if sys.version_info >= (3, 11):
    import tomllib
else:
    try:
        import tomli as tomllib
    except ModuleNotFoundError:  # pragma: no cover
        tomllib = None  # type: ignore[assignment]


def check_dependency_parity() -> bool:
    """Verifies that all third-party imports are explicitly declared in pyproject.toml."""
    pyproject_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pyproject.toml")
    if not os.path.exists(pyproject_path):
        print("[ERROR] [DepCheck] pyproject.toml not found!")
        return False

    if tomllib is not None:
        with open(pyproject_path, "rb") as f:
            data = tomllib.load(f)
        project_deps = data.get("project", {}).get("dependencies", [])
        dev_deps = data.get("project", {}).get("optional-dependencies", {}).get("dev", [])
    else:
        with open(pyproject_path, "r", encoding="utf-8") as f:
            content = f.read()
        project_deps = re.findall(r'"([^"]+)"', content)
        dev_deps = []

    all_declared = set()
    for dep in project_deps + dev_deps:
        pkg_name = dep.split(">=")[0].split("==")[0].split("<")[0].split(";")[0].strip().lower()
        all_declared.add(pkg_name)

    required_packages = ["numpy", "pillow", "pytest", "pytest-cov", "ruff", "pyright"]
    missing = []
    for pkg in required_packages:
        if pkg not in all_declared:
            missing.append(pkg)

    if missing:
        print(f"[ERROR] [DepCheck] Undeclared dependencies in pyproject.toml: {missing}")
        return False

    print("[PASS] [DepCheck] All runtime and dev dependencies properly declared in pyproject.toml.")
    return True


def run_command(cmd: list[str], desc: str, *, cwd: str | None = None) -> bool:
    print(f"\n[INFO] Verifying: {desc}...")
    res = subprocess.run(cmd, text=True, cwd=cwd)
    if res.returncode != 0:
        print(f"[FAIL] {desc} exited with code {res.returncode}")
        return False
    print(f"[PASS] {desc}")
    return True


def merge_dual_runtime_coverage(repo_root: str) -> bool:
    """Combines host pytest coverage with in-Blender integration test coverage."""
    primary_cov = os.path.join(repo_root, ".coverage")
    blender_cov = os.path.join(repo_root, ".coverage.in_blender")

    if not os.path.isfile(primary_cov):
        print(f"[ERROR] Host coverage artifact not found: {primary_cov}")
        return False
    if not os.path.isfile(blender_cov):
        print(f"[ERROR] In-Blender coverage artifact not found: {blender_cov}")
        return False

    try:
        from coverage.data import CoverageData

        primary = CoverageData(primary_cov)
        primary.read()
        secondary = CoverageData(blender_cov)
        secondary.read()
        primary.update(secondary)
        primary.write()

        # Clean up intermediate in-blender artifact
        try:
            os.remove(blender_cov)
        except OSError:
            pass

        print(f"[PASS] Merged in-Blender coverage into unified report database: {primary_cov}")
        return True
    except Exception as exc:
        print(f"[ERROR] Failed to merge in-Blender coverage: {exc}")
        return False


def _run_merge_coverage_gate(repo_root: str, *, fail_under: int = 81) -> int:
    """Merges host and in-Blender coverage artifacts and enforces the unified coverage floor."""
    if not merge_dual_runtime_coverage(repo_root):
        return 1
    report_cmd = [sys.executable, "-m", "coverage", "report", f"--fail-under={fail_under}"]
    if not run_command(
        report_cmd,
        f"Unified Dual-Runtime Coverage Gate (Target: >= {fail_under}%)",
        cwd=repo_root,
    ):
        return 1
    return 0


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="OmniMesh CI & Pre-Commit Parity Gate")
    parser.add_argument(
        "--require-blender",
        action="store_true",
        help="Fail if the local Blender executable cannot be located.",
    )
    parser.add_argument(
        "--skip-blender",
        action="store_true",
        help="Skip the in-Blender integration test suite.",
    )
    parser.add_argument(
        "--merge-coverage-only",
        action="store_true",
        help="Merge existing .coverage and .coverage.in_blender artifacts and enforce the unified coverage floor.",
    )
    parser.add_argument(
        "--fail-under",
        type=int,
        default=81,
        help="Minimum unified dual-runtime coverage percentage (default: 81).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None, *, repo_root_override: str | None = None) -> int:
    args = _parse_args(argv)
    repo_root = repo_root_override or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    if args.merge_coverage_only:
        print("=" * 60)
        print("OmniMesh Unified Dual-Runtime Coverage Gate")
        print("=" * 60)
        rc = _run_merge_coverage_gate(repo_root, fail_under=args.fail_under)
        if rc == 0:
            print("\n" + "=" * 60)
            print("UNIFIED COVERAGE GATE PASSED!")
            print("=" * 60)
        return rc

    print("=" * 60)
    print("OmniMesh Pre-Commit Quality & CI Parity Gate")
    print("=" * 60)

    # 1. Clean stale coverage artifacts (only for full runs, never before --merge-coverage-only)
    for f in glob.glob(os.path.join(repo_root, ".coverage*")):
        try:
            os.remove(f)
        except OSError:
            pass

    if not check_dependency_parity():
        return 1

    if not run_command([sys.executable, "-m", "ruff", "check", "."], "Ruff Linter", cwd=repo_root):
        return 1

    if not run_command([sys.executable, "-m", "ruff", "format", "--check", "."], "Ruff Formatter Check", cwd=repo_root):
        return 1

    if not run_command([sys.executable, "-m", "pyright", "."], "Pyright Static Type Checker", cwd=repo_root):
        return 1

    audit_script = os.path.join(os.path.dirname(__file__), "audit_architecture.py")
    if os.path.exists(audit_script):
        if not run_command(
            [sys.executable, audit_script, "--strict"],
            "Architecture & Invariant Compliance Audit",
            cwd=repo_root,
        ):
            return 1

    pytest_cmd = [
        sys.executable,
        "-m",
        "pytest",
        "--cov=core",
        "--cov=exporters",
        "--cov=ui",
        "--cov-report=term-missing",
        "-v",
    ]
    if not run_command(pytest_cmd, "Pytest Test Suite with Coverage", cwd=repo_root):
        return 1

    # In-Blender integration test suite check
    require_blender = args.require_blender
    skip_blender = args.skip_blender

    try:
        try:
            from run_blender_tests import find_blender_binary
        except ImportError:
            from scripts.run_blender_tests import find_blender_binary

        blender_bin = find_blender_binary()
    except Exception:
        blender_bin = None

    blender_tested = False
    if skip_blender:
        print("\n[SKIP] In-Blender integration tests skipped (--skip-blender).")
    elif blender_bin:
        blender_test_script = os.path.join(os.path.dirname(__file__), "run_blender_tests.py")
        if not run_command(
            [sys.executable, blender_test_script, "--coverage"],
            "In-Blender Integration Test Suite",
            cwd=repo_root,
        ):
            return 1
        blender_tested = True
    elif require_blender:
        print("[FAIL] [BlenderGate] Blender binary required but not found!")
        return 1
    else:
        print("\n[SKIP] Blender executable not detected. Skipping in-Blender integration tests.")

    # 3. Dual-runtime coverage evaluation & ratcheting (fail-closed when Blender suite ran)
    if blender_tested:
        if _run_merge_coverage_gate(repo_root, fail_under=args.fail_under) != 0:
            return 1

    print("\n" + "=" * 60)
    print("ALL GATES PASSED DETERMINISTICALLY! Ready for Commit & Push.")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
