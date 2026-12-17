"""
MSFS Camera Configuration Concrete Syntax Tree (CST) Parser and Serializer.
Handles parsing and gapless re-indexing of [CAMERADEFINITION.N] and [VIEWS]
in cameras.cfg with comment, GUID, and attribute preservation.
"""

from __future__ import annotations

import logging
import os
import re

from ..io_utils import detect_text_file_format
from ._cst_common import (
    format_coord_triple,
    parse_section_header,
    quote_ini_value,
    read_cfg_file,
    split_cfg_inline_comment,
    write_cfg_lines,
)
from .models import CameraConfigFile, CameraDefinition
from .transforms import (
    format_coordinate_float,
    parse_float_triple,
    parse_float_value,
)

logger = logging.getLogger(__name__)


def detect_file_format(file_path: str) -> tuple[str, bool, str]:
    """Detects encoding, BOM presence, and line ending style (\\r\\n vs \\n)."""
    return detect_text_file_format(file_path)


def _norm_camera_key(key: str) -> str:
    return re.sub(r"[\s_]+", "", key.lower())


def _parse_camera_property(
    current_cam: CameraDefinition,
    key: str,
    val: str,
    comment_text: str,
    warnings: list[str] | None = None,
) -> None:
    """Parses individual key-value properties for a CameraDefinition."""
    current_cam.properties[key] = val
    if key not in current_cam.property_order:
        current_cam.property_order.append(key)
    if comment_text:
        current_cam.property_comments[key] = comment_text

    k_norm = _norm_camera_key(key)
    string_map = {
        "title": "title",
        "guid": "guid",
        "origin": "origin",
        "category": "category",
        "subcategory": "subcategory",
        "subcategorytitle": "subcategory",
        "subcategoryitem": "subcategory_item",
    }
    if k_norm in string_map:
        setattr(current_cam, string_map[k_norm], val.strip("\"'"))
        return
    if k_norm == "initialzoom":
        zoom = parse_float_value(val, f"camera {current_cam.index} initialzoom", warnings=warnings)
        if zoom is not None:
            current_cam.initial_zoom = zoom
        return

    tokens = [t.strip() for t in val.split(",")]
    if k_norm == "initialxyz":
        xyz = parse_float_triple(tokens, f"camera {current_cam.index} initialxyz", warnings=warnings)
        if xyz is not None:
            current_cam.initial_xyz_m = xyz
        elif len(tokens) < 3:
            logger.debug("initialxyz has fewer than 3 tokens: %s", val)
    elif k_norm == "initialpbh":
        pbh = parse_float_triple(tokens, f"camera {current_cam.index} initialpbh", warnings=warnings)
        if pbh is not None:
            current_cam.initial_pbh_deg = pbh
        elif len(tokens) < 3:
            logger.debug("initialpbh has fewer than 3 tokens: %s", val)


def _open_camera_definition(header_content: str, line_str: str, fallback_index: int) -> CameraDefinition:
    """Creates a new CameraDefinition from a `[CAMERADEFINITION.N]` header."""
    idx = fallback_index
    if "." in header_content:
        try:
            idx = int(header_content.split(".", 1)[1])
        except ValueError as exc:
            logger.debug("Non-integer camera header suffix '%s', using auto-index: %s", header_content, exc)
            idx = fallback_index
    return CameraDefinition(index=idx, header_raw=line_str)


def _parse_views_eyepoint(raw_line: str, config: CameraConfigFile) -> None:
    """Parses `[VIEWS] eyepoint = long, lat, vert ; optional comment` cleanly."""
    code, inline_comment = split_cfg_inline_comment(raw_line)
    if "=" not in code:
        return
    k, v_part = code.split("=", 1)
    if k.strip().lower() != "eyepoint":
        return

    tokens = [t.strip() for t in v_part.split(",")]
    if len(tokens) < 3:
        logger.debug("eyepoint has fewer than 3 tokens: %s", v_part)
        return
    coords = parse_float_triple(tokens, "VIEWS.eyepoint", warnings=config.parse_warnings)
    if coords is None:
        return
    config.eyepoint_ft = coords
    config.eyepoint_comment = inline_comment[1:].strip() if inline_comment.startswith(";") else inline_comment.strip()


def _insert_before_trailing_blanks(lines: list[str], new_line: str) -> None:
    """Inserts ``new_line`` immediately before any trailing blank lines."""
    idx = len(lines)
    while idx > 0 and not lines[idx - 1].strip():
        idx -= 1
    lines.insert(idx, new_line)


def _format_eyepoint_line(
    eyepoint_ft: tuple[float, float, float],
    comment: str,
    nl: str,
    indent: str = "",
) -> str:
    """Formats a ``[VIEWS] eyepoint`` line preserving optional comment and indentation."""
    cmt = f" ; {comment}" if comment else ""
    return f"{indent}eyepoint = {format_coord_triple(eyepoint_ft)}{cmt}{nl}"


def _serialize_preamble_lines(
    config: CameraConfigFile,
    updated_eyepoint_ft: tuple[float, float, float] | None,
) -> list[str]:
    """Reconstructs preamble lines, updating or inserting ``[VIEWS] eyepoint`` when provided."""
    if updated_eyepoint_ft is None:
        return list(config.preamble_lines)

    nl = config.line_ending
    eye_line = _format_eyepoint_line(updated_eyepoint_ft, config.eyepoint_comment, nl)
    serialized_lines: list[str] = []
    in_views = False
    eyepoint_written = False

    for raw_line in config.preamble_lines:
        sec_hdr = parse_section_header(raw_line)
        if sec_hdr is not None:
            if in_views and not eyepoint_written:
                _insert_before_trailing_blanks(serialized_lines, eye_line)
                eyepoint_written = True
            in_views = sec_hdr.upper() == "VIEWS"
            serialized_lines.append(raw_line)
            continue

        code, _ = split_cfg_inline_comment(raw_line)
        if in_views and "=" in code and not eyepoint_written and code.split("=", 1)[0].strip().lower() == "eyepoint":
            indent = raw_line[: len(raw_line) - len(raw_line.lstrip(" \t"))]
            serialized_lines.append(_format_eyepoint_line(updated_eyepoint_ft, config.eyepoint_comment, nl, indent))
            eyepoint_written = True
            continue

        serialized_lines.append(raw_line)

    if not eyepoint_written:
        if in_views:
            _insert_before_trailing_blanks(serialized_lines, eye_line)
        else:
            if serialized_lines and serialized_lines[-1].strip():
                serialized_lines.append(nl)
            serialized_lines.extend([f"[VIEWS]{nl}", eye_line, nl])

    return serialized_lines


def _apply_core_camera_properties(cam: CameraDefinition) -> dict[str, str]:
    """Applies typed CameraDefinition fields back onto existing normalized property keys."""
    props = dict(cam.properties)
    norm_to_existing = {_norm_camera_key(k): k for k in props}

    def _set_prop(norms: tuple[str, ...], canonical: str, formatted: str) -> None:
        for norm_name in norms:
            if norm_name in norm_to_existing:
                props[norm_to_existing[norm_name]] = formatted
                return
        props[canonical] = formatted

    if cam.title:
        _set_prop(("title",), "Title", quote_ini_value(cam.title))
    if cam.guid:
        _set_prop(("guid",), "Guid", quote_ini_value(cam.guid))
    if cam.origin:
        _set_prop(("origin",), "Origin", quote_ini_value(cam.origin))
    if cam.category:
        _set_prop(("category",), "Category", quote_ini_value(cam.category))
    if cam.subcategory:
        _set_prop(("subcategory", "subcategorytitle"), "SubCategory", quote_ini_value(cam.subcategory))
    if "subcategoryitem" in norm_to_existing or (cam.subcategory_item and cam.subcategory_item != "None"):
        _set_prop(("subcategoryitem",), "SubCategoryItem", quote_ini_value(cam.subcategory_item))

    _set_prop(("initialzoom",), "InitialZoom", format_coordinate_float(cam.initial_zoom, precision=4))
    _set_prop(("initialxyz",), "InitialXyz", format_coord_triple(cam.initial_xyz_m))
    _set_prop(("initialpbh",), "InitialPbh", format_coord_triple(cam.initial_pbh_deg))
    return props


def _serialize_single_camera(cam: CameraDefinition, seq_idx: int, nl: str) -> list[str]:
    """Serializes one `[CAMERADEFINITION.N]` block preserving key order and comments."""
    cam.index = seq_idx
    lines = [f"[CAMERADEFINITION.{seq_idx}]{nl}"]
    props = _apply_core_camera_properties(cam)

    standalone_by_anchor: dict[str | None, list[str]] = {}
    for anchor_key, raw_line in cam.standalone_lines:
        standalone_by_anchor.setdefault(anchor_key, []).append(raw_line)

    lines.extend(standalone_by_anchor.pop(None, ()))

    ordered_keys = [k for k in cam.property_order if k in props]
    for k in props:
        if k not in ordered_keys:
            ordered_keys.append(k)

    for k in ordered_keys:
        cmt = f" ; {cam.property_comments[k]}" if k in cam.property_comments else ""
        lines.append(f"{k} = {props[k]}{cmt}{nl}")
        lines.extend(standalone_by_anchor.pop(k, ()))

    for remaining_lines in standalone_by_anchor.values():
        lines.extend(remaining_lines)

    lines.append(nl)
    return lines


def _match_updated_camera(
    cam: CameraDefinition,
    updated_cameras: dict[str, CameraDefinition],
) -> CameraDefinition:
    """Matches an existing CameraDefinition against GUID, title, or fallback index key."""
    for candidate in (cam.guid, cam.title, f"Camera_{cam.index}"):
        if candidate and candidate in updated_cameras:
            return updated_cameras[candidate]
    return cam


class MSFSCameraCST:
    """Concrete Syntax Tree parser and serializer for MSFS cameras.cfg files."""

    @classmethod
    def parse_cameras_file(cls, file_path: str) -> CameraConfigFile:
        """Parses an MSFS cameras.cfg file into a CameraConfigFile instance."""
        if not os.path.isfile(file_path):
            raise FileNotFoundError(f"cameras.cfg file not found: {file_path}")

        lines, encoding, has_bom, newline_style = read_cfg_file(file_path)
        config = CameraConfigFile(
            source_file=os.path.abspath(file_path),
            encoding=encoding,
            has_bom=has_bom,
            line_ending=newline_style,
        )

        current_cam: CameraDefinition | None = None
        current_section = ""
        seen_camera = False

        for raw_line in lines:
            sec_header = parse_section_header(raw_line)
            if sec_header is not None:
                sec_upper = sec_header.upper()
                if current_cam is not None:
                    config.cameras.append(current_cam)
                    current_cam = None
                current_section = sec_upper
                if sec_upper.startswith("CAMERADEFINITION"):
                    seen_camera = True
                    current_cam = _open_camera_definition(sec_header, raw_line.strip(), len(config.cameras))
                    continue
                target_bucket = config.post_camera_lines if seen_camera else config.preamble_lines
                target_bucket.append(raw_line)
                continue

            if current_cam is not None:
                cls._parse_camera_body_line(raw_line, current_cam, config.parse_warnings)
                continue

            target_bucket = config.post_camera_lines if seen_camera else config.preamble_lines
            target_bucket.append(raw_line)
            if not seen_camera and current_section == "VIEWS":
                _parse_views_eyepoint(raw_line, config)

        if current_cam is not None:
            config.cameras.append(current_cam)
        return config

    @staticmethod
    def _parse_camera_body_line(raw_line: str, current_cam: CameraDefinition, warnings: list[str]) -> None:
        code, inline_comment = split_cfg_inline_comment(raw_line)
        if "=" in code:
            k_part, v_part = code.split("=", 1)
            comment_text = inline_comment[1:].strip() if inline_comment.startswith(";") else inline_comment.strip()
            _parse_camera_property(current_cam, k_part.strip(), v_part.strip(), comment_text, warnings=warnings)
            return

        if raw_line.strip():
            anchor = current_cam.property_order[-1] if current_cam.property_order else None
            current_cam.standalone_lines.append((anchor, raw_line))

    @classmethod
    def serialize_and_save_cameras(
        cls,
        config: CameraConfigFile,
        updated_cameras: dict[str, CameraDefinition] | None = None,
        updated_eyepoint_ft: tuple[float, float, float] | None = None,
        target_path: str | None = None,
    ) -> str:
        """Serializes cameras back to cameras.cfg with gapless contiguous indexing (0..N-1)."""
        dest_file = target_path or config.source_file
        if not dest_file:
            raise ValueError("Target file path must be specified.")
        dest_file = os.path.abspath(dest_file)

        if updated_eyepoint_ft is not None:
            config.eyepoint_ft = updated_eyepoint_ft
        serialized_lines = _serialize_preamble_lines(config, updated_eyepoint_ft)

        cams = (
            [_match_updated_camera(cam, updated_cameras) for cam in config.cameras]
            if updated_cameras
            else list(config.cameras)
        )
        nl = config.line_ending
        for seq_idx, cam in enumerate(cams):
            serialized_lines.extend(_serialize_single_camera(cam, seq_idx, nl))

        serialized_lines.extend(config.post_camera_lines)
        return write_cfg_lines(
            dest_file,
            serialized_lines,
            encoding=config.encoding,
            has_bom=config.has_bom,
            prefix="omnimesh_cam_",
        )
