"""Shared Concrete Syntax Tree (CST) file I/O, tokenization, and formatting helpers for MSFS configs."""

from __future__ import annotations

from collections.abc import Sequence
import logging
import math
import os
from pathlib import Path

from ..io_utils import atomic_write_bytes, atomic_write_text, create_timestamped_backup, detect_text_file_format
from .transforms import format_coordinate_float

logger = logging.getLogger(__name__)

BOM_BYTES: dict[str, bytes] = {
    "utf-8-sig": b"\xef\xbb\xbf",
    "utf-16-le": b"\xff\xfe",
    "utf-16-be": b"\xfe\xff",
    "utf-32-le": b"\xff\xfe\x00\x00",
    "utf-32-be": b"\x00\x00\xfe\xff",
}


def read_cfg_file(file_path: str | Path) -> tuple[list[str], str, bool, str]:
    """Reads an MSFS config file while detecting encoding, BOM, and exact line endings."""
    encoding, has_bom, line_ending = detect_text_file_format(file_path)
    with open(file_path, encoding=encoding, newline="", errors="replace") as handle:
        lines = handle.readlines()
    if lines and lines[0].startswith("\ufeff"):
        lines[0] = lines[0][1:]
    return lines, encoding, has_bom, line_ending


def write_cfg_lines(
    dest_file: str,
    lines: Sequence[str],
    *,
    encoding: str,
    has_bom: bool,
    prefix: str,
) -> str:
    """Creates a timestamped backup and writes config lines atomically, preserving BOMs."""
    dest_dir = os.path.dirname(dest_file)
    if dest_dir:
        os.makedirs(dest_dir, exist_ok=True)
    backup_obj = create_timestamped_backup(dest_file)
    backup_path = str(backup_obj) if backup_obj is not None else ""
    if backup_path:
        logger.info("Created MSFS backup: %s", backup_path)

    if has_bom and encoding in BOM_BYTES and encoding != "utf-8-sig":
        payload = BOM_BYTES[encoding] + "".join(lines).encode(encoding)
        atomic_write_bytes(dest_file, payload, prefix=prefix, sync=True)
    else:
        atomic_write_text(dest_file, lines, encoding=encoding, newline="", prefix=prefix, sync=True)
    return backup_path


def split_cfg_inline_comment(text: str) -> tuple[str, str]:
    """Splits ``text`` at the first unquoted semicolon, returning (code_stripped, comment)."""
    in_quotes = False
    escaped = False
    for idx, ch in enumerate(text):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_quotes:
            escaped = True
            continue
        if ch == '"':
            in_quotes = not in_quotes
            continue
        if ch == ";" and not in_quotes:
            return text[:idx].strip(), text[idx:].rstrip("\r\n")
    return text.strip(), ""


def parse_section_header(line: str) -> str | None:
    """Extracts the section name from ``[SECTION] ; optional comment``, or None."""
    code, _comment = split_cfg_inline_comment(line)
    if code.startswith("[") and code.endswith("]") and "]" not in code[1:-1]:
        return code[1:-1].strip()
    return None


def format_coord_triple(
    coords: tuple[float, float, float],
    *,
    sep: str = ", ",
    precision: int = 4,
) -> str:
    """Formats a 3-float coordinate/rotation tuple without trailing zeroes."""
    return sep.join(format_coordinate_float(c, precision=precision) for c in coords)


def quote_ini_value(value: str) -> str:
    """Quotes an INI string safely, stripping newlines and neutralizing inner double quotes."""
    cleaned = value.replace("\r", "").replace("\n", "")
    if len(cleaned) >= 2 and cleaned.startswith('"') and cleaned.endswith('"'):
        cleaned = cleaned[1:-1]
    cleaned = cleaned.replace('"', "'")
    return f'"{cleaned}"'


def _coerce_int(text: str) -> int:
    """Converts an integer or finite float-integer string to int."""
    try:
        return int(text)
    except ValueError:
        fval = float(text)
        if not math.isfinite(fval):
            raise ValueError("non-finite integer value") from None
        return int(fval)


def parse_int_field(
    raw: str,
    context: str,
    default: int = 0,
    warnings: list[str] | None = None,
) -> int:
    """Parses an integer (or finite integer-convertible float) with warning capture."""
    try:
        return _coerce_int(raw.strip())
    except (ValueError, OverflowError) as exc:
        msg = f"Malformed integer for {context} ('{raw}'): {exc}"
        logger.warning(msg)
        if warnings is not None:
            warnings.append(msg)
        return default
