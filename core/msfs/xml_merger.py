"""
OmniMesh MSFS ModelInfo XML Surgical Merger.
Provides non-destructive, block-level XML merging for MSFS 2024 ModelInfo files.

Unlike DOM parsers (e.g. xml.etree.ElementTree) which discard XML comments, strip CDATA,
and alter RPN script logic (<Code>) inside <CompileBehaviors>, this merger performs
surgical slice replacements of the <LODS> section while preserving existing formatting,
line endings (CRLF vs LF), BOM/encoding, and existing behavior and animation code.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import logging
import math
from pathlib import Path
import re
from xml.sax.saxutils import escape as xml_escape

from ..exceptions import ExportPipelineError
from ..io_utils import atomic_write_bytes, create_timestamped_backup, detect_text_file_format
from ._cst_common import BOM_BYTES
from .transforms import format_coordinate_float

logger = logging.getLogger(__name__)

_COMMENT_OR_CDATA_RE = re.compile(r"<!--.*?-->|<!\[CDATA\[.*?\]\]>", re.DOTALL)
_LODS_REGEX = re.compile(r"([ \t]*)<LODS(?:\s+[^>]*)?(?:/>|>.*?</LODS>)", re.DOTALL | re.IGNORECASE)
_MODEL_INFO_OPEN_REGEX = re.compile(r"(<ModelInfo(?:\s+[^>]*)?>)", re.IGNORECASE)


def _mask_xml_comments_and_cdata(xml_content: str) -> str:
    """Replaces XML comments and CDATA spans with equal-length spaces for tag lookup."""
    return _COMMENT_OR_CDATA_RE.sub(lambda m: " " * len(m.group(0)), xml_content)


def _parse_tier_min_size(tier: Mapping[str, object]) -> float:
    """Extracts and validates a finite, non-negative ``minSize`` scalar for a LOD tier."""
    raw_size = tier.get("min_size", tier.get("screen_size_pct", 0.0))
    if isinstance(raw_size, bool) or not isinstance(raw_size, (int, float, str)):
        raise ValueError(f"Invalid LOD min_size value: {raw_size!r}")
    min_size = float(raw_size)
    if not math.isfinite(min_size) or min_size < 0.0:
        raise ValueError(f"LOD min_size must be finite and >= 0, got {raw_size!r}")
    return min_size


class ModelXMLMerger:
    """Surgically updates or injects <LODS> into existing MSFS ModelInfo XML documents."""

    @classmethod
    def format_lods_block(
        cls,
        tiers: Sequence[Mapping[str, object]],
        base_indent: str = "    ",
        line_ending: str = "\n",
    ) -> str:
        """Formats the <LODS> block cleanly with consistent indentation.

        Each tier requires 'min_size' (or 'screen_size_pct') and 'model_file' (or 'filename').
        """
        inner_indent = base_indent + "    "
        lines = [f"{base_indent}<LODS>"]

        for tier in tiers:
            min_size = _parse_tier_min_size(tier)
            size_str = format_coordinate_float(min_size, precision=4)
            raw_model = tier.get("model_file") or tier.get("filename") or ""
            model_name = str(raw_model).strip()
            if not model_name:
                raise ValueError("Each LOD tier must define a non-empty 'model_file' or 'filename'.")
            model_file = xml_escape(model_name, {'"': "&quot;"})
            lines.append(
                f'{inner_indent}<LOD minSize="{xml_escape(size_str, {'"': "&quot;"})}" ModelFile="{model_file}"/>'
            )

        lines.append(f"{base_indent}</LODS>")
        return line_ending.join(lines)

    @classmethod
    def merge_lods_into_xml_content(
        cls,
        xml_content: str,
        tiers: Sequence[Mapping[str, object]],
    ) -> str:
        """Replaces or injects the <LODS> section without altering comments, CDATA, or other tags."""
        line_ending = "\r\n" if "\r\n" in xml_content else "\n"
        masked = _mask_xml_comments_and_cdata(xml_content)

        match = _LODS_REGEX.search(masked)
        if match is not None:
            start, end = match.span()
            indent_len = len(match.group(1))
            raw_prefix = xml_content[start : start + indent_len]
            if indent_len > 0 and raw_prefix.strip(" \t"):
                start += indent_len
                base_indent = "    "
            else:
                base_indent = raw_prefix or "    "
            new_lods = cls.format_lods_block(tiers, base_indent=base_indent, line_ending=line_ending)
            return xml_content[:start] + new_lods + xml_content[end:]

        model_info_match = _MODEL_INFO_OPEN_REGEX.search(masked)
        if model_info_match is not None:
            insert_pos = model_info_match.end()
            new_lods = cls.format_lods_block(tiers, base_indent="    ", line_ending=line_ending)
            return xml_content[:insert_pos] + f"{line_ending}{new_lods}{line_ending}" + xml_content[insert_pos:]

        new_lods = cls.format_lods_block(tiers, base_indent="    ", line_ending=line_ending)
        return (
            f'<?xml version="1.0" encoding="utf-8"?>{line_ending}'
            f"<ModelInfo>{line_ending}"
            f"{new_lods}{line_ending}"
            f"</ModelInfo>{line_ending}"
        )

    @classmethod
    def merge_lods_file(
        cls,
        target_xml_path: Path | str,
        tiers: Sequence[Mapping[str, object]],
    ) -> bool:
        """Reads existing target_xml_path if present, merges the new LODS block, and writes atomically."""
        path = Path(target_xml_path).resolve()
        encoding = "utf-8"
        has_bom = False
        xml_str = ""

        if path.is_file():
            try:
                encoding, has_bom, _nl = detect_text_file_format(path)
                xml_str = path.read_text(encoding=encoding, errors="replace")
                if xml_str.startswith("\ufeff"):
                    xml_str = xml_str[1:]
            except OSError as exc:
                raise ExportPipelineError(
                    f"Failed reading existing ModelInfo XML '{path}': {exc}. Verify file permissions."
                ) from exc

        merged = cls.merge_lods_into_xml_content(xml_str, tiers)

        try:
            create_timestamped_backup(path)
            encoded = merged.encode(encoding)
            if has_bom and encoding in BOM_BYTES and encoding != "utf-8-sig":
                encoded = BOM_BYTES[encoding] + encoded
            atomic_write_bytes(
                path,
                encoded,
                prefix="omnimesh_xml_",
                suffix=".tmp_xml",
                sync=True,
                create_parents=True,
            )
            return True
        except OSError as exc:
            raise ExportPipelineError(
                f"Failed atomically writing merged XML '{path}': {exc}. Verify write permissions."
            ) from exc
