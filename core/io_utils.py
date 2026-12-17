"""Atomic file I/O helpers with Windows file-lock retry backoff and temp cleanup."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import datetime
import errno
import logging
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
from typing import Protocol, cast

from .exceptions import ExportPipelineError

logger = logging.getLogger(__name__)


class _BpyUtilsProto(Protocol):
    def user_resource(self, resource_type: str) -> str: ...


class _BpyWithUtilsProto(Protocol):
    utils: _BpyUtilsProto


DEFAULT_RETRY_DELAYS: tuple[float, ...] = (0.05, 0.1, 0.2, 0.4)
_INVALID_FILENAME_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_DOS_DEVICE_NAMES: frozenset[str] = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)
_MAX_FILENAME_LEN = 200
_TRANSIENT_ERRNOS: frozenset[int] = frozenset({errno.EACCES, errno.EPERM, errno.EBUSY, errno.EAGAIN})


def sanitize_filename(name: str, fallback: str = "Asset") -> str:
    """Replaces unsafe chars, caps length, and protects against Windows DOS device names."""
    cleaned = _INVALID_FILENAME_CHARS_RE.sub("_", str(name or "")).strip(" .")
    if not cleaned:
        return fallback
    stem = cleaned.split(".", 1)[0].upper()
    if stem in _DOS_DEVICE_NAMES:
        cleaned = f"{cleaned}_file"
    if len(cleaned) > _MAX_FILENAME_LEN:
        cleaned = cleaned[:_MAX_FILENAME_LEN].rstrip(" .") or fallback
    return cleaned


def split_drive_portable(path_str: str) -> tuple[str, str]:
    """Splits a Windows drive letter portably across Windows and POSIX platforms."""
    drive, rest = os.path.splitdrive(path_str)
    if drive:
        return drive, rest
    if len(path_str) >= 2 and path_str[1] == ":" and path_str[0].isalpha():
        return path_str[:2], path_str[2:]
    return "", path_str


def resolve_blender_path(
    raw_filepath: str,
    blend_filepath: str | None = None,
    *,
    abspath_fn: Callable[[str], str] | None = None,
    fallback_raw_on_unsaved: bool = False,
) -> str:
    """Resolves a Blender relative (``//``) or standard path without Windows UNC stalls on unsaved scenes."""
    if not raw_filepath:
        return ""

    if raw_filepath.startswith("//"):
        rel_part = raw_filepath[2:].lstrip("/\\")
        if blend_filepath:
            base_dir = os.path.dirname(os.path.abspath(blend_filepath))
            if base_dir:
                return os.path.normpath(os.path.join(base_dir, rel_part))
        if fallback_raw_on_unsaved:
            return os.path.normpath(rel_part) if rel_part else "."
        return ""

    if abspath_fn is not None:
        return os.path.normpath(abspath_fn(raw_filepath))

    return os.path.normpath(raw_filepath)


def create_timestamped_backup(file_path: Path | str) -> Path | None:
    """Creates a unique timestamped ``.bak_YYYYMMDD_HHMMSS`` sibling backup if ``file_path`` exists."""
    src = Path(file_path)
    if src.is_symlink():
        raise ExportPipelineError(f"Refusing to back up symlinked file '{src}'.")
    if not src.is_file():
        return None
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = src.with_name(f"{src.name}.bak_{stamp}")
    counter = 1
    while backup_path.exists():
        backup_path = src.with_name(f"{src.name}.bak_{stamp}_{counter}")
        counter += 1
    shutil.copy2(src, backup_path)
    return backup_path


def detect_text_file_format(file_path: Path | str) -> tuple[str, bool, str]:
    """Detects encoding (UTF-8/16/32 BOM or CP1252 fallback), BOM presence, and line ending."""
    raw = Path(file_path).read_bytes()

    if raw.startswith(b"\xef\xbb\xbf"):
        return "utf-8-sig", True, "\r\n" if b"\r\n" in raw else "\n"
    if raw.startswith(b"\xff\xfe\x00\x00"):
        return "utf-32-le", True, "\r\n" if b"\r\x00\x00\x00\n\x00\x00\x00" in raw else "\n"
    if raw.startswith(b"\x00\x00\xfe\xff"):
        return "utf-32-be", True, "\r\n" if b"\x00\x00\x00\r\x00\x00\x00\n" in raw else "\n"
    if raw.startswith(b"\xff\xfe"):
        return "utf-16-le", True, "\r\n" if b"\r\x00\n\x00" in raw else "\n"
    if raw.startswith(b"\xfe\xff"):
        return "utf-16-be", True, "\r\n" if b"\x00\r\x00\n" in raw else "\n"

    try:
        raw.decode("utf-8")
        encoding = "utf-8"
    except UnicodeDecodeError:
        encoding = "cp1252"

    return encoding, False, "\r\n" if b"\r\n" in raw else "\n"


def _cleanup_temp_file(tmp_path: str) -> None:
    """Removes a leftover temporary file, logging a warning if deletion fails."""
    try:
        os.remove(tmp_path)
    except FileNotFoundError:
        return
    except OSError as exc:
        logger.warning("Failed to remove temporary file '%s': %s", tmp_path, exc)


def _is_transient_lock_error(exc: OSError) -> bool:
    """Returns True for transient sharing/lock errors worth retrying on atomic replace."""
    if isinstance(exc, PermissionError):
        return True
    return exc.errno is not None and exc.errno in _TRANSIENT_ERRNOS


def _replace_with_retry(
    tmp_path: str,
    target_path: Path,
    retry_delays: tuple[float, ...],
) -> None:
    """Replaces ``target_path`` atomically, backing off across transient lock errors."""
    attempts = len(retry_delays) + 1
    for attempt in range(attempts):
        try:
            os.replace(tmp_path, target_path)
            return
        except OSError as exc:
            if not _is_transient_lock_error(exc) or attempt >= len(retry_delays):
                raise
            time.sleep(retry_delays[attempt])


def _write_temp_and_replace(
    target_path: Path | str,
    payload: str | Sequence[str] | bytes | bytearray,
    *,
    mode: str,
    encoding: str | None = None,
    newline: str | None = None,
    prefix: str = "omnimesh_",
    suffix: str = ".tmp",
    sync: bool = False,
    create_parents: bool = False,
    retry_delays: tuple[float, ...] = DEFAULT_RETRY_DELAYS,
) -> None:
    """Creates a sibling temp file, writes ``payload``, and atomically replaces target."""
    dest = Path(target_path)
    if create_parents:
        dest.parent.mkdir(parents=True, exist_ok=True)

    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode=mode,
            dir=str(dest.parent),
            prefix=prefix,
            suffix=suffix,
            encoding=encoding,
            newline=newline,
            delete=False,
        ) as handle:
            tmp_path = handle.name
            if isinstance(payload, (bytes, bytearray, str)):
                handle.write(payload)
            else:
                handle.writelines(payload)
            if sync:
                handle.flush()
                os.fsync(handle.fileno())
        _replace_with_retry(tmp_path, dest, retry_delays)
        tmp_path = None
    finally:
        if tmp_path is not None:
            _cleanup_temp_file(tmp_path)


def atomic_write_text(
    target_path: Path | str,
    content: str | Sequence[str],
    *,
    encoding: str = "utf-8",
    newline: str | None = None,
    prefix: str = "omnimesh_",
    suffix: str = ".tmp",
    sync: bool = False,
    create_parents: bool = False,
    retry_delays: tuple[float, ...] = DEFAULT_RETRY_DELAYS,
) -> None:
    """Atomically writes text or pre-formatted lines to ``target_path``."""
    _write_temp_and_replace(
        target_path,
        content,
        mode="w",
        encoding=encoding,
        newline=newline,
        prefix=prefix,
        suffix=suffix,
        sync=sync,
        create_parents=create_parents,
        retry_delays=retry_delays,
    )


def atomic_write_bytes(
    target_path: Path | str,
    data: bytes | bytearray,
    *,
    prefix: str = "omnimesh_",
    suffix: str = ".tmp",
    sync: bool = False,
    create_parents: bool = False,
    retry_delays: tuple[float, ...] = DEFAULT_RETRY_DELAYS,
) -> None:
    """Atomically writes raw bytes to ``target_path`` using sibling temp replacement."""
    _write_temp_and_replace(
        target_path,
        data,
        mode="wb",
        prefix=prefix,
        suffix=suffix,
        sync=sync,
        create_parents=create_parents,
        retry_delays=retry_delays,
    )


def ensure_directory(path: Path) -> None:
    """Creates ``path`` (and missing parents), raising ExportPipelineError on OSError."""
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ExportPipelineError(f"Could not create directory '{path}': {exc}") from exc


def resolve_user_presets_root(*, bpy_mod: object | None = None) -> Path:
    """Resolves the root directory for user presets across env override and Blender scripts dir."""
    custom_root = (os.environ.get("OMNIMESH_PRESETS_DIR") or "").strip()
    if custom_root:
        return Path(custom_root)

    fallback_root = Path.home() / ".omnimesh" / "presets"
    if bpy_mod is not None:
        resolved_root = fallback_root
        try:
            scripts_root = cast(_BpyWithUtilsProto, bpy_mod).utils.user_resource("SCRIPTS")
            if scripts_root:
                resolved_root = Path(scripts_root) / "omnimesh_presets"
        except (RuntimeError, ValueError, AttributeError, TypeError) as exc:
            logger.debug("Using home fallback presets directory after user_resource lookup failed: %s", exc)
            resolved_root = fallback_root
        return resolved_root

    return fallback_root


def resolve_user_presets_dir(subdir: str, *, bpy_mod: object | None = None) -> Path:
    """Resolves, validates confinement of, and ensures the user presets directory for ``subdir``."""
    clean_sub = (subdir or "").strip()
    if not clean_sub or clean_sub in {".", ".."} or "/" in clean_sub or "\\" in clean_sub or ":" in clean_sub:
        raise ValueError(f"Invalid presets subdirectory name: {subdir!r}")

    root = resolve_user_presets_root(bpy_mod=bpy_mod)
    base = root / clean_sub
    if not base.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Subdirectory {subdir!r} escapes presets root '{root}'.")
    ensure_directory(base)
    return base
