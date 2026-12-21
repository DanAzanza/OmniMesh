"""OmniMesh Central Local CI & Dependency Parity Verification Script.

Validates clean dependency declarations against pyproject.toml, runs static type checkers,
linters, formatters, and full dual-runtime test suite (Pytest + Headless Blender Coverage).
"""

from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import tomllib

_PEP508_NAME_RE = re.compile(r"^\s*([A-Za-z0-9_.-]+)")
_REQUIRED_PACKAGES: tuple[str, ...] = ("numpy", "pillow", "pytest", "pytest-cov", "ruff", "pyright")


def _normalize_dep_name(dep: str) -> str | None:
    match = _PEP508_NAME_RE.match(dep)
    if not match:
        return None
    return match.group(1).lower().replace("_", "-")


def check_dependency_parity(repo_root: str | None = None) -> bool:
    """Verifies that all required runtime and dev packages are declared in pyproject.toml."""
    root = repo_root or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    pyproject_path = Path(root) / "pyproject.toml"
    if not pyproject_path.is_file():
        print("[ERROR] [DepCheck] pyproject.toml not found!")
        return False

    try:
        with pyproject_path.open("rb") as f:
            data = tomllib.load(f)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        print(f"[ERROR] [DepCheck] Failed reading pyproject.toml: {exc}")
        return False

    project_deps = data.get("project", {}).get("dependencies", [])
    dev_deps = data.get("project", {}).get("optional-dependencies", {}).get("dev", [])
    all_declared = {
        norm for dep in [*project_deps, *dev_deps] if isinstance(dep, str) and (norm := _normalize_dep_name(dep))
    }

    missing = [pkg for pkg in _REQUIRED_PACKAGES if pkg not in all_declared]
    if missing:
        print(f"[ERROR] [DepCheck] Undeclared dependencies in pyproject.toml: {missing}")
        return False

    print("[PASS] [DepCheck] All runtime and dev dependencies properly declared in pyproject.toml.")
    return True


_MAX_MANIFEST_TEXT_LEN = 64


def _load_toml(path: Path) -> dict[str, object] | None:
    if not path.is_file():
        print(f"[ERROR] [ManifestCheck] {path.name} not found!")
        return None
    try:
        with path.open("rb") as f:
            return tomllib.load(f)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        print(f"[ERROR] [ManifestCheck] Failed reading {path.name}: {exc}")
        return None


def _validate_manifest_fields(manifest: dict[str, object]) -> bool:
    tagline = manifest.get("tagline")
    if not isinstance(tagline, str) or not tagline.strip():
        print("[ERROR] [ManifestCheck] blender_manifest.toml missing valid 'tagline' string.")
        return False
    if len(tagline) > _MAX_MANIFEST_TEXT_LEN:
        print(f"[ERROR] [ManifestCheck] tagline exceeds {_MAX_MANIFEST_TEXT_LEN} characters ({len(tagline)}).")
        return False
    if tagline.endswith("."):
        print("[ERROR] [ManifestCheck] tagline must not end with a trailing period.")
        return False

    permissions = manifest.get("permissions")
    if permissions is None:
        return True
    if not isinstance(permissions, dict):
        print("[ERROR] [ManifestCheck] [permissions] must be a TOML table.")
        return False
    for key, val in permissions.items():
        if not isinstance(val, str) or not val.strip():
            print(f"[ERROR] [ManifestCheck] permissions.{key} must be a non-empty string.")
            return False
        if len(val) > _MAX_MANIFEST_TEXT_LEN:
            print(
                f"[ERROR] [ManifestCheck] permissions.{key} exceeds {_MAX_MANIFEST_TEXT_LEN} characters ({len(val)})."
            )
            return False
    return True


def check_extension_manifest(repo_root: str | None = None) -> bool:
    """Verifies Blender extension manifest limits and version parity with pyproject.toml."""
    root = Path(repo_root or os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    manifest = _load_toml(root / "blender_manifest.toml")
    if manifest is None or not _validate_manifest_fields(manifest):
        return False

    pyproject = _load_toml(root / "pyproject.toml")
    if pyproject is None:
        return False

    manifest_version = manifest.get("version")
    project_table = pyproject.get("project")
    pyproject_version = project_table.get("version") if isinstance(project_table, dict) else None
    if not isinstance(manifest_version, str) or not manifest_version.strip():
        print("[ERROR] [ManifestCheck] blender_manifest.toml missing valid 'version' string.")
        return False
    if not isinstance(pyproject_version, str) or not pyproject_version.strip():
        print("[ERROR] [ManifestCheck] pyproject.toml missing valid 'project.version' string.")
        return False
    if manifest_version.strip() != pyproject_version.strip():
        print(
            f"[ERROR] [ManifestCheck] Version mismatch: blender_manifest.toml={manifest_version!r} "
            f"!= pyproject.toml={pyproject_version!r}."
        )
        return False

    print(f"[PASS] [ManifestCheck] blender_manifest.toml valid and version-synced ({manifest_version.strip()}).")
    return True


def run_command(cmd: list[str], desc: str, *, cwd: str | None = None) -> bool:
    """Executes a subprocess check and reports deterministic pass/fail status."""
    print(f"\n[INFO] Verifying: {desc}...")
    res = subprocess.run(cmd, text=True, cwd=cwd, check=False)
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
        from coverage.exceptions import CoverageException
    except ImportError as exc:
        print(f"[ERROR] Failed to import coverage library: {exc}")
        return False

    try:
        primary = CoverageData(primary_cov)
        primary.read()
        secondary = CoverageData(blender_cov)
        secondary.read()
        primary.update(secondary)
        primary.write()
    except (CoverageException, OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
        print(f"[ERROR] Failed to merge in-Blender coverage: {exc}")
        return False

    try:
        Path(blender_cov).unlink(missing_ok=True)
    except OSError as exc:
        print(f"[WARN] Could not remove intermediate coverage artifact {blender_cov}: {exc}")

    print(f"[PASS] Merged in-Blender coverage into unified report database: {primary_cov}")
    return True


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


def _clean_coverage_artifacts(repo_root: str) -> None:
    for cov_file in glob.glob(os.path.join(repo_root, ".coverage*")):
        try:
            Path(cov_file).unlink(missing_ok=True)
        except OSError as exc:
            print(f"[WARN] Could not remove stale coverage artifact {cov_file}: {exc}")


def _run_static_and_host_gates(repo_root: str) -> bool:
    if not check_dependency_parity(repo_root):
        return False
    if not check_extension_manifest(repo_root):
        return False
    checks: list[tuple[list[str], str]] = [
        ([sys.executable, "-m", "ruff", "check", "."], "Ruff Linter"),
        ([sys.executable, "-m", "ruff", "format", "--check", "."], "Ruff Formatter Check"),
        ([sys.executable, "-m", "pyright", "."], "Pyright Static Type Checker"),
    ]
    audit_script = os.path.join(os.path.dirname(__file__), "audit_architecture.py")
    if os.path.exists(audit_script):
        checks.append(([sys.executable, audit_script, "--strict"], "Architecture & Invariant Compliance Audit"))
    checks.append(
        (
            [
                sys.executable,
                "-m",
                "pytest",
                "--cov=core",
                "--cov=exporters",
                "--cov=ui",
                "--cov-report=term-missing",
                "-v",
            ],
            "Pytest Test Suite with Coverage",
        )
    )
    return all(run_command(cmd, desc, cwd=repo_root) for cmd, desc in checks)


def _resolve_blender_binary() -> str | None:
    try:
        try:
            from run_blender_tests import find_blender_binary
        except ImportError:
            from scripts.run_blender_tests import find_blender_binary
        return find_blender_binary()
    except (ImportError, OSError) as exc:
        print(f"[WARN] Could not probe Blender binary: {exc}")
        return None


def _run_blender_gate(repo_root: str, *, require_blender: bool, skip_blender: bool) -> tuple[bool, bool]:
    """Returns (ok, blender_tested)."""
    if skip_blender:
        print("\n[SKIP] In-Blender integration tests skipped (--skip-blender).")
        return True, False

    blender_bin = _resolve_blender_binary()
    if blender_bin:
        manifest_ok = run_command(
            [blender_bin, "--command", "extension", "validate", "."],
            "Blender Extension Manifest Validation",
            cwd=repo_root,
        )
        if not manifest_ok:
            return False, False
        blender_test_script = os.path.join(os.path.dirname(__file__), "run_blender_tests.py")
        ok = run_command(
            [sys.executable, blender_test_script, "--coverage"],
            "In-Blender Integration Test Suite",
            cwd=repo_root,
        )
        return ok, ok

    if require_blender:
        print("[FAIL] [BlenderGate] Blender binary required but not found!")
        return False, False
    print("\n[SKIP] Blender executable not detected. Skipping in-Blender integration tests.")
    return True, False


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="OmniMesh CI & Pre-Commit Parity Gate")
    parser.add_argument("--require-blender", action="store_true", help="Fail if Blender cannot be located.")
    parser.add_argument("--skip-blender", action="store_true", help="Skip the in-Blender integration test suite.")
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
    """Runs local CI parity checks or dual-runtime coverage merge gate."""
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
    _clean_coverage_artifacts(repo_root)

    if not _run_static_and_host_gates(repo_root):
        return 1

    blender_ok, blender_tested = _run_blender_gate(
        repo_root, require_blender=args.require_blender, skip_blender=args.skip_blender
    )
    if not blender_ok:
        return 1

    if blender_tested and _run_merge_coverage_gate(repo_root, fail_under=args.fail_under) != 0:
        return 1

    print("\n" + "=" * 60)
    print("ALL GATES PASSED DETERMINISTICALLY! Ready for Commit & Push.")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
