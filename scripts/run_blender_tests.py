"""Cross-Platform CLI Runner for OmniMesh In-Blender Integration Tests.

Executes headless Blender with factory startup and streams results.
"""

from __future__ import annotations

import argparse
import glob
import logging
import os
from pathlib import Path
import shutil
import site
import subprocess
import sys

logger = logging.getLogger("om_test_runner")


def _probe_appx_location(base: str) -> str | None:
    for rel in (os.path.join("Blender", "blender.exe"), "blender.exe"):
        candidate = os.path.join(base, rel)
        if os.path.isfile(candidate):
            return candidate
    return None


def _find_blender_windows_appx() -> str | None:
    try:
        cmd = ["powershell", "-NoProfile", "-Command", "(Get-AppxPackage *BlenderFoundation*).InstallLocation"]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=False)
        if res.returncode != 0 or not res.stdout.strip():
            return None
        for loc in res.stdout.strip().splitlines():
            found = _probe_appx_location(loc.strip())
            if found:
                return found
    except (subprocess.SubprocessError, OSError) as exc:
        logger.debug("PowerShell AppX query skipped: %s", exc)
    return None


def _find_blender_windows() -> str | None:
    local_app_data = os.environ.get("LOCALAPPDATA", "")
    if local_app_data:
        for alias in ("blender.exe", "blender-launcher.exe"):
            windows_app_alias = os.path.join(local_app_data, "Microsoft", "WindowsApps", alias)
            if os.path.isfile(windows_app_alias):
                return windows_app_alias

    program_files = os.environ.get("ProgramFiles", r"C:\Program Files")
    candidates = sorted(
        glob.glob(os.path.join(program_files, "Blender Foundation", "Blender *", "blender.exe")),
        reverse=True,
    )
    if candidates:
        return candidates[0]

    return _find_blender_windows_appx()


def find_blender_binary() -> str | None:
    """Locate Blender executable across Windows, macOS, and Linux platforms."""
    custom_bin = os.environ.get("BLENDER_PATH") or os.environ.get("BLENDER_BIN")
    if custom_bin and os.path.isfile(custom_bin):
        return custom_bin

    path_bin = shutil.which("blender")
    if path_bin:
        return path_bin

    if sys.platform == "win32":
        return _find_blender_windows()
    if sys.platform == "darwin":
        mac_app = "/Applications/Blender.app/Contents/MacOS/Blender"
        return mac_app if os.path.isfile(mac_app) else None
    if sys.platform.startswith("linux"):
        for loc in ("/usr/bin/blender", "/usr/local/bin/blender", "/snap/bin/blender"):
            if os.path.isfile(loc):
                return loc
    return None


def _dir_has_newer_file(dpath: Path, zip_mtime: float, included_suffixes: tuple[str, ...]) -> bool:
    if not dpath.is_dir():
        return False
    for root, dirs, files in os.walk(dpath):
        dirs[:] = [d for d in dirs if not d.startswith(".") and d != "__pycache__"]
        for name in files:
            if name.startswith(".") or not name.endswith(included_suffixes):
                continue
            if (Path(root) / name).stat().st_mtime > zip_mtime:
                return True
    return False


def _is_zip_stale(
    repo_root: Path,
    zip_path: Path,
    include_dirs: tuple[str, ...],
    include_files: tuple[str, ...],
    included_suffixes: tuple[str, ...],
) -> bool:
    if not zip_path.is_file():
        return True
    zip_mtime = zip_path.stat().st_mtime
    for filename in include_files:
        fpath = repo_root / filename
        if fpath.is_file() and fpath.stat().st_mtime > zip_mtime:
            return True
    return any(_dir_has_newer_file(repo_root / d, zip_mtime, included_suffixes) for d in include_dirs)


def ensure_extension_zip(repo_root: str) -> str | None:
    """Ensure a fresh extension ZIP exists matching the current manifest version and source tree."""
    configured_zip = os.environ.get("OMNIMESH_EXTENSION_ZIP")
    if configured_zip and os.path.isfile(configured_zip):
        return configured_zip

    root_path = Path(repo_root)
    if not (root_path / "scripts" / "build_extension.py").is_file():
        return None

    try:
        try:
            from scripts.build_extension import (
                INCLUDE_DIRS,
                INCLUDE_FILES,
                INCLUDED_SUFFIXES,
                build_package,
                get_version,
            )
        except ImportError:
            if repo_root not in sys.path:
                sys.path.insert(0, repo_root)
            from scripts.build_extension import (
                INCLUDE_DIRS,
                INCLUDE_FILES,
                INCLUDED_SUFFIXES,
                build_package,
                get_version,
            )

        version = get_version(root_path)
        expected_zip = root_path / "dist" / f"omnimesh-v{version}.zip"
        if _is_zip_stale(root_path, expected_zip, INCLUDE_DIRS, INCLUDE_FILES, INCLUDED_SUFFIXES):
            print(f"Extension package missing or stale. Auto-building on host: {expected_zip.name}...")
            return str(build_package(root_path))
        return str(expected_zip)
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        logger.debug("Failed checking or building extension package: %s", exc)
        return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run OmniMesh in-Blender integration tests headlessly.")
    parser.add_argument(
        "--coverage",
        action="store_true",
        help="Enable in-Blender coverage tracing (.coverage.in_blender).",
    )
    parser.add_argument(
        "-k",
        "--filter",
        type=str,
        default="",
        help="Case-insensitive substring filter matching in-Blender test module, class, or method names.",
    )
    parser.add_argument(
        "--skip-smoke",
        action="store_true",
        help="Skip extension ZIP installation smoke test (enabled automatically when --filter is set without --coverage).",
    )
    args = parser.parse_args(argv)

    blender_bin = find_blender_binary()
    if not blender_bin:
        print(
            "ERROR: Could not locate Blender executable. Please set BLENDER_PATH environment variable.",
            file=sys.stderr,
        )
        return 1

    print(f"Using Blender Binary: {blender_bin}")
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    runner_script = os.path.join(repo_root, "tests", "in_blender", "runner.py")
    if not os.path.isfile(runner_script):
        print(f"ERROR: Runner script not found at {runner_script}", file=sys.stderr)
        return 1

    test_filter = args.filter.strip()
    skip_smoke = bool(args.skip_smoke or (bool(test_filter) and not args.coverage))

    env = os.environ.copy()
    if not skip_smoke:
        target_zip = ensure_extension_zip(repo_root)
        if target_zip:
            env["OMNIMESH_EXTENSION_ZIP"] = target_zip
            print(f"Using Extension ZIP: {target_zip}")

    if test_filter:
        env["OMNIMESH_BLENDER_TEST_FILTER"] = test_filter
    else:
        env.pop("OMNIMESH_BLENDER_TEST_FILTER", None)

    if skip_smoke:
        env["OMNIMESH_SKIP_EXTENSION_SMOKE"] = "1"
    else:
        env.pop("OMNIMESH_SKIP_EXTENSION_SMOKE", None)

    try:
        env["OMNIMESH_HOST_SITE_PACKAGES"] = os.pathsep.join(site.getsitepackages())
    except (AttributeError, OSError) as exc:
        logger.debug("Failed resolving host site-packages: %s", exc)

    if args.coverage or os.environ.get("OMNIMESH_COVERAGE") == "1":
        env["OMNIMESH_COVERAGE"] = "1"

    cmd = [blender_bin, "-b", "--factory-startup", "--python-exit-code", "1", "--python", runner_script]
    print(f"Executing: {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=repo_root, env=env, check=False)
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
