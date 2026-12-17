"""Unit and negative boundary tests for core.io_utils atomic write helpers."""

from __future__ import annotations

import logging
from pathlib import Path
from unittest.mock import patch

import pytest

from core.exceptions import ExportPipelineError
from core.io_utils import atomic_write_bytes, atomic_write_text


def test_atomic_write_text_writes_string_and_creates_parents(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "config.json"
    atomic_write_text(target, '{"ok": true}', create_parents=True, sync=True)

    assert target.read_text(encoding="utf-8") == '{"ok": true}'
    assert [p.name for p in target.parent.iterdir()] == ["config.json"]


def test_atomic_write_text_preserves_lines_encoding_and_crlf(tmp_path: Path) -> None:
    target = tmp_path / "aircraft.cfg"
    lines = ["[WEIGHT_AND_BALANCE]\r\n", "station_load.0 = 170, 0, 0, 0 ; Pilot\r\n"]

    atomic_write_text(target, lines, encoding="utf-8-sig", newline="", sync=True)

    raw = target.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")
    assert b"\r\n" in raw
    assert raw.decode("utf-8-sig") == "".join(lines)


def test_atomic_write_bytes_writes_exact_payload(tmp_path: Path) -> None:
    target = tmp_path / "model.xml"
    payload = b"\xef\xbb\xbf<ModelInfo/>\n"

    atomic_write_bytes(target, payload, create_parents=True, sync=True)

    assert target.read_bytes() == payload
    assert [p.name for p in target.parent.iterdir()] == ["model.xml"]


def test_atomic_write_retries_transient_lock_and_succeeds(tmp_path: Path) -> None:
    target = tmp_path / "locked.txt"
    calls = {"count": 0}
    real_replace = __import__("os").replace

    def flaky_replace(src: str, dst: Path) -> None:
        calls["count"] += 1
        if calls["count"] < 3:
            raise PermissionError("Simulated transient AV lock")
        real_replace(src, dst)

    with (
        patch("core.io_utils.os.replace", side_effect=flaky_replace),
        patch("core.io_utils.time.sleep") as mock_sleep,
    ):
        atomic_write_text(target, "recovered", retry_delays=(0.01, 0.02, 0.04))

    assert calls["count"] == 3
    assert mock_sleep.call_count == 2
    assert target.read_text(encoding="utf-8") == "recovered"
    assert [p.name for p in tmp_path.iterdir()] == ["locked.txt"]


def test_atomic_write_cleans_up_temp_file_when_retries_exhausted(tmp_path: Path) -> None:
    target = tmp_path / "persistent_lock.txt"
    target.write_text("original", encoding="utf-8")

    with (
        patch("core.io_utils.os.replace", side_effect=PermissionError("Locked permanently")),
        patch("core.io_utils.time.sleep") as mock_sleep,
        pytest.raises(PermissionError, match="Locked permanently"),
    ):
        atomic_write_text(target, "replacement", retry_delays=(0.01, 0.02))

    assert mock_sleep.call_count == 2
    assert target.read_text(encoding="utf-8") == "original"
    assert [p.name for p in tmp_path.iterdir()] == ["persistent_lock.txt"]


def test_atomic_write_closes_fd_and_cleans_up_when_fdopen_fails(tmp_path: Path) -> None:
    target = tmp_path / "bad_encoding.txt"

    with pytest.raises(LookupError):
        atomic_write_text(target, "payload", encoding="nonexistent-encoding-xyz")

    assert not target.exists()
    assert list(tmp_path.iterdir()) == []


def test_atomic_write_logs_warning_if_temp_cleanup_fails(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    target = tmp_path / "cleanup_warn.txt"
    caplog.set_level(logging.WARNING)

    with (
        patch("core.io_utils.os.replace", side_effect=OSError("replace boom")),
        patch("core.io_utils.os.remove", side_effect=PermissionError("unlink locked")),
        pytest.raises(OSError, match="replace boom"),
    ):
        atomic_write_bytes(target, b"abc", retry_delays=())

    assert "Failed to remove temporary file" in caplog.text
    # Remove leaked test temp file cleanly
    for extra in tmp_path.iterdir():
        if extra != target:
            extra.unlink()


def test_filename_drive_path_and_backup_helpers(tmp_path: Path) -> None:
    from core.io_utils import (
        create_timestamped_backup,
        resolve_blender_path,
        sanitize_filename,
        split_drive_portable,
    )

    assert sanitize_filename('Bad<>:"/\\|?*Name.. ') == "Bad_________Name"
    assert sanitize_filename("...", fallback="DefaultAsset") == "DefaultAsset"

    assert split_drive_portable("C:/Art/tex.png") == ("C:", "/Art/tex.png")
    assert split_drive_portable("/unix/path") == ("", "/unix/path")

    called: list[str] = []

    def _boom_abspath(_raw: str) -> str:
        called.append(_raw)
        raise AssertionError("abspath_fn must not run for unsaved // paths")

    assert resolve_blender_path("//textures/a.png", None, abspath_fn=_boom_abspath) == ""
    assert resolve_blender_path(
        "//textures/a.png", "", abspath_fn=_boom_abspath, fallback_raw_on_unsaved=True
    ).endswith("a.png")
    assert called == []
    resolved_saved = resolve_blender_path("//textures/a.png", str(tmp_path / "scene.blend"), abspath_fn=_boom_abspath)
    assert resolved_saved.endswith("textures\\a.png") or resolved_saved.endswith("textures/a.png")

    missing = tmp_path / "missing.cfg"
    assert create_timestamped_backup(missing) is None
    existing = tmp_path / "flight.cfg"
    existing.write_text("[WEIGHT_AND_BALANCE]\n", encoding="utf-8")
    bak = create_timestamped_backup(existing)
    assert bak is not None and bak.exists()
    assert bak.read_text(encoding="utf-8") == "[WEIGHT_AND_BALANCE]\n"


def test_ensure_directory_and_resolve_user_presets_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace
    from core.io_utils import ensure_directory, resolve_blender_path, resolve_user_presets_dir

    created = tmp_path / "a" / "b"
    assert ensure_directory(created) is None
    assert created.is_dir()

    with (
        patch.object(Path, "mkdir", side_effect=OSError("disk full")),
        pytest.raises(ExportPipelineError, match="Could not create directory"),
    ):
        ensure_directory(tmp_path / "fail_dir")

    def _boom_abs(_raw: str) -> str:
        raise RuntimeError("abspath boom")

    with pytest.raises(RuntimeError, match="abspath boom"):
        resolve_blender_path("textures/a.png", abspath_fn=_boom_abs)

    # 1. Explicit OMNIMESH_PRESETS_DIR override
    monkeypatch.setenv("OMNIMESH_PRESETS_DIR", str(tmp_path / "env_presets"))
    res_env = resolve_user_presets_dir("config")
    assert res_env == tmp_path / "env_presets" / "config"
    assert res_env.is_dir()

    # 2. Blender user_resource("SCRIPTS") path
    monkeypatch.delenv("OMNIMESH_PRESETS_DIR", raising=False)
    bpy_ok = SimpleNamespace(utils=SimpleNamespace(user_resource=lambda _kind: str(tmp_path / "bl_scripts")))
    res_bl = resolve_user_presets_dir("lods", bpy_mod=bpy_ok)
    assert res_bl == tmp_path / "bl_scripts" / "omnimesh_presets" / "lods"
    assert res_bl.is_dir()

    # 3. Fallback when bpy.utils.user_resource raises RuntimeError
    def _boom_res(_kind: str) -> str:
        raise RuntimeError("no user scripts")

    bpy_err = SimpleNamespace(utils=SimpleNamespace(user_resource=_boom_res))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "fake_home"))
    res_fb = resolve_user_presets_dir("import", bpy_mod=bpy_err)
    assert res_fb == tmp_path / "fake_home" / ".omnimesh" / "presets" / "import"
    assert res_fb.is_dir()


def test_detect_text_file_format_encodings_and_boms(tmp_path: Path) -> None:
    from core.io_utils import detect_text_file_format

    cases = [
        ("u8_lf.cfg", b"a=1\nb=2\n", ("utf-8", False, "\n")),
        ("u8_bom_crlf.cfg", b"\xef\xbb\xbfa=1\r\nb=2\r\n", ("utf-8-sig", True, "\r\n")),
        ("u16le_crlf.cfg", b"\xff\xfe" + "[CAM]\r\na=1\r\n".encode("utf-16-le"), ("utf-16-le", True, "\r\n")),
        ("u16be_lf.cfg", b"\xfe\xff" + "[CAM]\na=1\n".encode("utf-16-be"), ("utf-16-be", True, "\n")),
        ("u32le_crlf.cfg", b"\xff\xfe\x00\x00" + "a\r\nb\r\n".encode("utf-32-le"), ("utf-32-le", True, "\r\n")),
        ("u32be_lf.cfg", b"\x00\x00\xfe\xff" + "a\nb\n".encode("utf-32-be"), ("utf-32-be", True, "\n")),
        ("cp1252.cfg", "Flugzeug\xe4\r\n".encode("cp1252"), ("cp1252", False, "\r\n")),
    ]
    for fname, payload, expected in cases:
        f = tmp_path / fname
        f.write_bytes(payload)
        assert detect_text_file_format(f) == expected


def test_io_security_dos_devices_no_unc_and_subdir_confinement(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import os
    from core.io_utils import (
        create_timestamped_backup,
        resolve_blender_path,
        resolve_user_presets_dir,
        sanitize_filename,
    )

    # DOS device names & max filename cap
    assert sanitize_filename("CON") == "CON_file"
    assert sanitize_filename("nul.png") == "nul.png_file"
    assert sanitize_filename("com1") == "com1_file"
    assert len(sanitize_filename("x" * 250)) == 200

    # Unsaved // never produces UNC \\path on Windows; cwd-relative scene.blend still resolves
    unsaved_rel = resolve_blender_path("//textures/a.png", "", fallback_raw_on_unsaved=True)
    assert not unsaved_rel.startswith("\\\\")
    assert not unsaved_rel.startswith("//")
    assert resolve_blender_path("//", None, fallback_raw_on_unsaved=True) == "."

    monkeypatch.chdir(tmp_path)
    cwd_resolved = resolve_blender_path("//textures/a.png", "scene.blend")
    assert Path(cwd_resolved) == tmp_path / "textures" / "a.png"

    # Non-transient error does not sleep/retry
    missing_parent = tmp_path / "no_dir" / "out.txt"
    with patch("core.io_utils.time.sleep") as mock_sleep, pytest.raises(FileNotFoundError):
        atomic_write_text(missing_parent, "hi", create_parents=False)
    mock_sleep.assert_not_called()

    # Sub-second collision counter on backup & symlink refusal
    orig = tmp_path / "flight.cfg"
    orig.write_text("v1", encoding="utf-8")
    bak1 = create_timestamped_backup(orig)
    bak2 = create_timestamped_backup(orig)
    assert bak1 is not None and bak2 is not None and bak1 != bak2

    link_path = tmp_path / "link.cfg"
    try:
        os.symlink(orig, link_path)
    except (OSError, NotImplementedError):
        pass
    else:
        with pytest.raises(ExportPipelineError, match="symlink"):
            create_timestamped_backup(link_path)

    # Whitespace OMNIMESH_PRESETS_DIR ignored & traversal subdirs rejected
    monkeypatch.setenv("OMNIMESH_PRESETS_DIR", "   ")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "h"))
    assert resolve_user_presets_dir("config") == tmp_path / "h" / ".omnimesh" / "presets" / "config"
    for bad_sub in ("", "   ", "..", "../escape", "a/b", "a\\b", "C:sub"):
        with pytest.raises(ValueError, match="Invalid presets subdirectory"):
            resolve_user_presets_dir(bad_sub)
