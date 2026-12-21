"""Unit and negative boundary tests for hardened scripts/ tooling (Wave 5)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import MagicMock, patch
import zipfile

import pytest

from scripts import build_extension, run_benchmarks, run_blender_tests, test_engine_exports, verify_ci


def _seed_minimal_extension_repo(root: Path, version: str = "1.2.3") -> None:
    (root / "__init__.py").write_text("# init\n", encoding="utf-8")
    (root / "blender_manifest.toml").write_text(f'version = "{version}"\n', encoding="utf-8")
    (root / "LICENSE").write_text("MIT\n", encoding="utf-8")
    core_dir = root / "core"
    cache_dir = core_dir / "__pycache__"
    hidden_dir = core_dir / ".hidden"
    cache_dir.mkdir(parents=True)
    hidden_dir.mkdir(parents=True)
    (core_dir / "mod.py").write_text("x = 1\n", encoding="utf-8")
    (core_dir / ".secret.py").write_text("s = 1\n", encoding="utf-8")
    (cache_dir / "mod.cpython-314.pyc").write_bytes(b"pyc")
    (hidden_dir / "skip.py").write_text("h = 1\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# scripts/build_extension.py
# ---------------------------------------------------------------------------


def test_build_extension_get_version_happy_and_negative(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        build_extension.get_version(tmp_path)

    (tmp_path / "blender_manifest.toml").write_text('name = "OmniMesh"\n', encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        build_extension.get_version(tmp_path)

    (tmp_path / "blender_manifest.toml").write_text('version = "  0.9.9  "\n', encoding="utf-8")
    assert build_extension.get_version(tmp_path) == "0.9.9"


def test_build_package_permissions_exclusions_atomic_and_missing_required(tmp_path: Path) -> None:
    _seed_minimal_extension_repo(tmp_path, version="2.0.0")
    dist_dir = tmp_path / "dist"
    dist_dir.mkdir()
    stale = dist_dir / "omnimesh-v1.0.0.zip"
    stale.write_bytes(b"old")

    zip_path = build_extension.build_package(tmp_path, clean_dist=True)
    assert zip_path.is_file()
    assert not stale.exists()
    assert not list(dist_dir.glob(".omnimesh_build_*.zip"))

    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())
        assert {"__init__.py", "blender_manifest.toml", "LICENSE", "core/mod.py"} <= names
        assert not any("__pycache__" in n or "/." in n or n.startswith(".") for n in names)
        info = zf.getinfo("core/mod.py")
        assert info.create_system == 3
        assert (info.external_attr >> 16) == (0o644 | 0o100000)

    # Missing required __init__.py must fail fast and leave no temp archive
    (tmp_path / "__init__.py").unlink()
    with pytest.raises(FileNotFoundError, match="__init__.py"):
        build_extension.build_package(tmp_path, clean_dist=False)
    assert not list(dist_dir.glob(".omnimesh_build_*.zip"))


# ---------------------------------------------------------------------------
# scripts/run_blender_tests.py
# ---------------------------------------------------------------------------


def test_find_blender_binary_env_precedence_and_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_blender = tmp_path / "blender_custom.exe"
    fake_blender.write_text("stub", encoding="utf-8")
    monkeypatch.setenv("BLENDER_PATH", str(fake_blender))
    assert run_blender_tests.find_blender_binary() == str(fake_blender)

    monkeypatch.delenv("BLENDER_PATH", raising=False)
    monkeypatch.delenv("BLENDER_BIN", raising=False)
    with (
        patch("scripts.run_blender_tests.shutil.which", return_value=None),
        patch("scripts.run_blender_tests._find_blender_windows", return_value=None),
        patch("scripts.run_blender_tests.sys.platform", "win32"),
    ):
        assert run_blender_tests.find_blender_binary() is None


def test_ensure_extension_zip_override_and_stale_rebuild(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    override_zip = tmp_path / "custom.zip"
    override_zip.write_bytes(b"zip")
    monkeypatch.setenv("OMNIMESH_EXTENSION_ZIP", str(override_zip))
    assert run_blender_tests.ensure_extension_zip(str(tmp_path)) == str(override_zip)

    monkeypatch.delenv("OMNIMESH_EXTENSION_ZIP", raising=False)
    _seed_minimal_extension_repo(tmp_path, version="0.1.0")
    scripts_dir = tmp_path / "scripts"
    scripts_dir.mkdir()
    (scripts_dir / "build_extension.py").write_text("# marker\n", encoding="utf-8")

    built = build_extension.build_package(tmp_path)
    old_time = built.stat().st_mtime - 60.0
    os.utime(built, (old_time, old_time))

    # Source file newer than zip triggers stale detection & rebuild
    mod_py = tmp_path / "core" / "mod.py"
    new_time = old_time + 120.0
    mod_py.write_text("x = 2\n", encoding="utf-8")
    os.utime(mod_py, (new_time, new_time))

    res = run_blender_tests.ensure_extension_zip(str(tmp_path))
    assert res == str(built)
    with zipfile.ZipFile(built) as zf:
        assert zf.read("core/mod.py").decode("utf-8").replace("\r\n", "\n") == "x = 2\n"


def test_run_blender_tests_main_returns_1_when_blender_missing() -> None:
    with patch("scripts.run_blender_tests.find_blender_binary", return_value=None):
        assert run_blender_tests.main([]) == 1


# ---------------------------------------------------------------------------
# scripts/verify_ci.py
# ---------------------------------------------------------------------------


def test_check_dependency_parity_pep508_and_failures(tmp_path: Path) -> None:
    assert verify_ci.check_dependency_parity(str(tmp_path)) is False

    (tmp_path / "pyproject.toml").write_text(
        "[project]\n"
        'dependencies = ["numpy~=2.0", "Pillow[webp]>=10.0"]\n'
        "[project.optional-dependencies]\n"
        'dev = ["pytest!=8.0", "pytest_cov>=5.0", "ruff>=0.8", "pyright>=1.1"]\n',
        encoding="utf-8",
    )
    assert verify_ci.check_dependency_parity(str(tmp_path)) is True

    (tmp_path / "pyproject.toml").write_text(
        '[project]\ndependencies = ["numpy>=2.0"]\n',
        encoding="utf-8",
    )
    assert verify_ci.check_dependency_parity(str(tmp_path)) is False


def test_verify_ci_main_skip_and_require_blender_gates(tmp_path: Path) -> None:
    with (
        patch("scripts.verify_ci._run_static_and_host_gates", return_value=True),
        patch("scripts.verify_ci._resolve_blender_binary", return_value=None),
    ):
        assert verify_ci.main(["--skip-blender"], repo_root_override=str(tmp_path)) == 0
        assert verify_ci.main(["--require-blender"], repo_root_override=str(tmp_path)) == 1


# ---------------------------------------------------------------------------
# scripts/test_engine_exports.py
# ---------------------------------------------------------------------------


def _write_valid_msfs_artifacts(export_dir: Path, asset: str = "Plane") -> None:
    xml = (
        '<?xml version="1.0" encoding="utf-8" ?>\n'
        '<ModelInfo version="1.1" guid="{12345678-1234-1234-1234-1234567890AB}">\n'
        "  <LODS>\n"
        f'    <LOD minSize="50" ModelFile="{asset}_LOD0.gltf"/>\n'
        f'    <LOD minSize="0" ModelFile="{asset}_LOD1.gltf"/>\n'
        "  </LODS>\n"
        "</ModelInfo>\n"
    )
    (export_dir / f"{asset}.xml").write_text(xml, encoding="utf-8")
    for idx in (0, 1):
        (export_dir / f"{asset}_LOD{idx}.gltf").write_text(json.dumps({"asset": {"version": "2.0"}}), encoding="utf-8")


def test_engine_export_validator_happy_and_negative(tmp_path: Path) -> None:
    _write_valid_msfs_artifacts(tmp_path)
    assert test_engine_exports.test_msfs_export(str(tmp_path), "Plane") is True

    # Non-descending minSize
    bad_order = tmp_path / "BadOrder.xml"
    bad_order.write_text(
        '<ModelInfo guid="{12345678-1234-1234-1234-1234567890AB}"><LODS>'
        '<LOD minSize="10" ModelFile="a.gltf"/><LOD minSize="20" ModelFile="b.gltf"/>'
        "</LODS></ModelInfo>",
        encoding="utf-8",
    )
    assert test_engine_exports.test_msfs_export(str(tmp_path), "BadOrder") is False

    # Invalid GUID
    bad_guid = tmp_path / "BadGuid.xml"
    bad_guid.write_text(
        '<ModelInfo guid="not-a-guid"><LODS><LOD minSize="0" ModelFile="a.gltf"/></LODS></ModelInfo>',
        encoding="utf-8",
    )
    assert test_engine_exports.test_msfs_export(str(tmp_path), "BadGuid") is False

    # DTD/ENTITY rejected fail-closed
    dtd_xml = tmp_path / "Evil.xml"
    dtd_xml.write_text(
        '<!DOCTYPE foo [<!ENTITY xxe "bad">]>'
        '<ModelInfo guid="{12345678-1234-1234-1234-1234567890AB}">'
        '<LODS><LOD minSize="0" ModelFile="a.gltf"/></LODS></ModelInfo>',
        encoding="utf-8",
    )
    assert test_engine_exports.test_msfs_export(str(tmp_path), "Evil") is False

    # Corrupt glTF missing "asset"
    (tmp_path / "Plane_LOD0.gltf").write_text('{"scenes": []}', encoding="utf-8")
    assert test_engine_exports.test_msfs_export(str(tmp_path), "Plane") is False

    assert test_engine_exports.main() == 0


# ---------------------------------------------------------------------------
# scripts/run_benchmarks.py
# ---------------------------------------------------------------------------


def test_run_benchmarks_validation_and_corrupt_json_handling(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bm_mock = MagicMock()
    with pytest.raises(ValueError, match="radial_segments"):
        run_benchmarks.generate_benchmark_cylinder_bmesh(bm_mock, radial_segments=2, height_cuts=1)
    with pytest.raises(ValueError, match="height_cuts"):
        run_benchmarks.generate_benchmark_cylinder_bmesh(bm_mock, radial_segments=8, height_cuts=0)

    run_benchmarks.print_markdown_summary(str(tmp_path / "missing.json"))
    bad_json = tmp_path / "corrupt.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    run_benchmarks.print_markdown_summary(str(bad_json))
    assert "Failed reading benchmark JSON" in capsys.readouterr().err
