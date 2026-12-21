"""OmniMesh Packaging Script.

Builds the official Blender extension ZIP archive for Blender 5.2+ (5.2 LTS / 5.3).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
import tempfile
import tomllib
import zipfile

logger = logging.getLogger("om_build_extension")

INCLUDE_DIRS: tuple[str, ...] = ("core", "exporters", "presets", "ui")
INCLUDE_FILES: tuple[str, ...] = (
    "__init__.py",
    "blender_manifest.toml",
    "LICENSE",
    "README.md",
)
REQUIRED_FILES: frozenset[str] = frozenset({"__init__.py", "blender_manifest.toml"})
INCLUDED_SUFFIXES: tuple[str, ...] = (".py", ".json", ".txt", ".png", ".svg")


def get_version(repo_root: Path) -> str:
    """Reads and validates the version string from blender_manifest.toml."""
    manifest_path = repo_root / "blender_manifest.toml"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Blender manifest not found: {manifest_path}")

    with manifest_path.open("rb") as manifest_file:
        manifest = tomllib.load(manifest_file)
    manifest_version = manifest.get("version")

    if not isinstance(manifest_version, str) or not manifest_version.strip():
        raise FileNotFoundError(f"Blender manifest missing valid version string: {manifest_path}")

    return manifest_version.strip()


def _add_file_to_zip(zf: zipfile.ZipFile, file_path: Path, arc_name: str) -> None:
    """Writes a file into the zip archive with normalized POSIX permissions (0o644)."""
    data = file_path.read_bytes()
    zinfo = zipfile.ZipInfo(arc_name)
    zinfo.create_system = 3  # UNIX
    zinfo.external_attr = (0o644 | 0o100000) << 16
    zinfo.compress_type = zipfile.ZIP_DEFLATED
    zf.writestr(zinfo, data)


def _add_directory_to_zip(zf: zipfile.ZipFile, repo_root: Path, dir_name: str) -> None:
    """Recursively adds package files from dir_name, pruning hidden and cache directories."""
    dir_path = repo_root / dir_name
    if not dir_path.is_dir():
        return
    for root, dirs, files in os.walk(dir_path):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d != "__pycache__")
        for filename in sorted(files):
            if filename.startswith(".") or not filename.endswith(INCLUDED_SUFFIXES):
                continue
            full_path = Path(root) / filename
            arc_name = full_path.relative_to(repo_root).as_posix()
            _add_file_to_zip(zf, full_path, arc_name)
            print(f"  + Added: {arc_name}")


def _remove_stale_zips(dist_dir: Path, keep_path: Path) -> None:
    for old_zip in dist_dir.glob("omnimesh-v*.zip"):
        if old_zip == keep_path:
            continue
        try:
            old_zip.unlink(missing_ok=True)
        except OSError as exc:
            logger.debug("Could not remove stale zip %s: %s", old_zip, exc)


def _add_root_files(zf: zipfile.ZipFile, repo_root: Path) -> None:
    for filename in INCLUDE_FILES:
        file_path = repo_root / filename
        if not file_path.is_file():
            if filename in REQUIRED_FILES:
                raise FileNotFoundError(f"Required package file missing: {file_path}")
            continue
        _add_file_to_zip(zf, file_path, filename)
        print(f"  + Added file: {filename}")


def _write_archive_atomic(repo_root: Path, dist_dir: Path, zip_path: Path) -> None:
    fd, tmp_name = tempfile.mkstemp(prefix=".omnimesh_build_", suffix=".zip", dir=dist_dir)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with zipfile.ZipFile(tmp_path, "w", zipfile.ZIP_DEFLATED) as zf:
            _add_root_files(zf, repo_root)
            for dir_name in INCLUDE_DIRS:
                _add_directory_to_zip(zf, repo_root, dir_name)
        os.replace(tmp_path, zip_path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError as cleanup_exc:
            logger.warning("Failed to remove temp archive %s: %s", tmp_path, cleanup_exc)
        raise


def build_package(repo_root: Path | None = None, clean_dist: bool = True) -> Path:
    """Builds the OmniMesh Blender extension ZIP atomically under dist/."""
    root = repo_root if repo_root is not None else Path(__file__).resolve().parent.parent
    dist_dir = root / "dist"
    dist_dir.mkdir(parents=True, exist_ok=True)
    version = get_version(root)
    zip_path = dist_dir / f"omnimesh-v{version}.zip"

    print(f"Building OmniMesh release package v{version}: {zip_path}")
    _write_archive_atomic(root, dist_dir, zip_path)

    if clean_dist:
        _remove_stale_zips(dist_dir, zip_path)

    print(f"\nSuccessfully built {zip_path} ({zip_path.stat().st_size / 1024:.1f} KB)")
    return zip_path


if __name__ == "__main__":
    build_package()
