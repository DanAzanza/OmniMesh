"""
MSFS Camera Configuration Concrete Syntax Tree (CST) Parser and Serializer.
Handles parsing and gapless re-indexing of [CAMERADEFINITION.N] and [VIEWS]
in cameras.cfg with comment, GUID, and attribute preservation.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Optional

from ..io_utils import atomic_write_text, create_timestamped_backup, detect_text_file_format

from .models import CameraConfigFile, CameraDefinition
from .transforms import (
    format_coordinate_float,
    parse_float_triple,
    parse_float_value,
)

logger = logging.getLogger(__name__)


def detect_file_format(file_path: str) -> tuple[str, bool, str]:
    """Detects encoding, BOM presence, and newline style (\\r\\n vs \\n).

    Detects UTF-16 LE/BE, UTF-8 BOM, standard UTF-8, and CP1252 fallback.
    Returns (encoding, has_bom, newline_style).
    """
    return detect_text_file_format(file_path)


def _parse_camera_property(
    current_cam: CameraDefinition,
    key: str,
    val: str,
    comment: str,
    warnings: list[str] | None = None,
) -> None:
    """Parses individual key-value properties for a CameraDefinition."""
    current_cam.properties[key] = val
    current_cam.property_order.append(key)
    if comment:
        current_cam.property_comments[key] = comment.strip()

    k_norm = re.sub(r"[\s_]+", "", key.lower())
    if k_norm == "title":
        current_cam.title = val.strip("\"'")
    elif k_norm == "guid":
        current_cam.guid = val.strip("\"'")
    elif k_norm == "origin":
        current_cam.origin = val.strip("\"'")
    elif k_norm == "category":
        current_cam.category = val.strip("\"'")
    elif k_norm in ("subcategory", "subcategorytitle"):
        current_cam.subcategory = val.strip("\"'")
    elif k_norm == "subcategoryitem":
        current_cam.subcategory_item = val.strip("\"'")
    elif k_norm == "initialzoom":
        zoom = parse_float_value(val, f"camera {current_cam.index} initialzoom", warnings=warnings)
        if zoom is not None:
            current_cam.initial_zoom = zoom
    elif k_norm == "initialxyz":
        tokens = [t.strip() for t in val.split(",") if t.strip()]
        xyz = parse_float_triple(tokens, f"camera {current_cam.index} initialxyz", warnings=warnings)
        if xyz is not None:
            current_cam.initial_xyz_m = xyz
        elif len(tokens) < 3:
            logger.debug("initialxyz has fewer than 3 tokens: %s", val)
    elif k_norm == "initialpbh":
        tokens = [t.strip() for t in val.split(",") if t.strip()]
        pbh = parse_float_triple(tokens, f"camera {current_cam.index} initialpbh", warnings=warnings)
        if pbh is not None:
            current_cam.initial_pbh_deg = pbh
        elif len(tokens) < 3:
            logger.debug("initialpbh has fewer than 3 tokens: %s", val)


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
    s_long = format_coordinate_float(eyepoint_ft[0])
    s_lat = format_coordinate_float(eyepoint_ft[1])
    s_vert = format_coordinate_float(eyepoint_ft[2])
    return f"{indent}eyepoint = {s_long}, {s_lat}, {s_vert}{cmt}{nl}"


def _serialize_preamble_lines(
    config: CameraConfigFile,
    updated_eyepoint_ft: Optional[tuple[float, float, float]],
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
        line_str = raw_line.strip()
        if line_str.startswith("[") and "]" in line_str:
            if in_views and not eyepoint_written:
                _insert_before_trailing_blanks(serialized_lines, eye_line)
                eyepoint_written = True
            sec = line_str[1 : line_str.index("]")].strip().upper()
            in_views = sec == "VIEWS"
            serialized_lines.append(raw_line)
            continue

        if in_views and "=" in line_str and not eyepoint_written:
            k, _ = line_str.split("=", 1)
            if k.strip().lower() == "eyepoint":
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


class MSFSCameraCST:
    """Concrete Syntax Tree parser and serializer for MSFS cameras.cfg files."""

    @classmethod
    def parse_cameras_file(cls, file_path: str) -> CameraConfigFile:
        """Parses an MSFS cameras.cfg file into a CameraConfigFile instance.

        Extracts [VIEWS] eyepoint and all [CAMERADEFINITION.N] sections with full
        property preservation (order, comments, and values).
        """
        if not os.path.isfile(file_path):
            raise FileNotFoundError(f"cameras.cfg file not found: {file_path}")

        encoding, has_bom, newline_style = detect_file_format(file_path)
        with open(file_path, "r", encoding=encoding, errors="replace") as f:
            lines = f.readlines()

        config = CameraConfigFile(
            source_file=file_path,
            encoding=encoding,
            has_bom=has_bom,
            line_ending=newline_style,
        )

        current_cam: Optional[CameraDefinition] = None
        current_section = ""
        in_cameras = False

        for raw_line in lines:
            line_str = raw_line.strip()

            # Section header
            if line_str.startswith("[") and "]" in line_str:
                header_content = line_str[1 : line_str.index("]")].strip()
                sec_upper = header_content.upper()

                if sec_upper.startswith("CAMERADEFINITION"):
                    in_cameras = True
                    # Finish previous camera if open
                    if current_cam is not None:
                        config.cameras.append(current_cam)

                    # Extract camera index
                    idx = 0
                    if "." in header_content:
                        try:
                            idx = int(header_content.split(".", 1)[1])
                        except ValueError as exc:
                            logger.debug(
                                "Non-integer camera header suffix '%s', using auto-index: %s", header_content, exc
                            )
                            idx = len(config.cameras)
                    else:
                        idx = len(config.cameras)

                    current_cam = CameraDefinition(
                        index=idx,
                        header_raw=line_str,
                    )
                    current_section = sec_upper
                    continue
                else:
                    current_section = sec_upper
                    if current_cam is not None:
                        config.cameras.append(current_cam)
                        current_cam = None

            if not in_cameras:
                config.preamble_lines.append(raw_line)
                # Parse [VIEWS] eyepoint if encountered
                if current_section == "VIEWS" and "=" in line_str:
                    k, v_part = line_str.split("=", 1)
                    if k.strip().lower() == "eyepoint":
                        comment = ""
                        if ";" in v_part:
                            v_part, comment = v_part.split(";", 1)
                        tokens = [t.strip() for t in v_part.split(",") if t.strip()]
                        if len(tokens) >= 3:
                            try:
                                config.eyepoint_ft = (
                                    float(tokens[0]),
                                    float(tokens[1]),
                                    float(tokens[2]),
                                )
                                config.eyepoint_comment = comment.strip()
                            except ValueError as exc:
                                msg = f"Malformed eyepoint coordinates '{v_part}': {exc}"
                                logger.warning(msg)
                                config.parse_warnings.append(msg)
                        else:
                            logger.debug("eyepoint has fewer than 3 tokens: %s", v_part)
                continue

            # Parsing properties inside a [CAMERADEFINITION.N] section
            if current_cam is not None and "=" in line_str:
                k_part, v_part = line_str.split("=", 1)
                key = k_part.strip()
                comment = ""
                if ";" in v_part:
                    v_part, comment = v_part.split(";", 1)
                val = v_part.strip()

                _parse_camera_property(current_cam, key, val, comment, warnings=config.parse_warnings)

        if current_cam is not None:
            config.cameras.append(current_cam)

        return config

    @classmethod
    def serialize_and_save_cameras(
        cls,
        config: CameraConfigFile,
        updated_cameras: Optional[dict[str, CameraDefinition]] = None,
        updated_eyepoint_ft: Optional[tuple[float, float, float]] = None,
        target_path: Optional[str] = None,
    ) -> str:
        """Serializes cameras back to cameras.cfg with gapless contiguous indexing (0..N-1).

        Preserves all existing comments, key ordering, and unknown attributes.
        Creates pre-flight timestamped backup and performs atomic replacement.
        """
        dest_file = target_path or config.source_file
        if not dest_file:
            raise ValueError("Target file path must be specified.")

        dest_file = os.path.abspath(dest_file)
        dest_dir = os.path.dirname(dest_file)
        os.makedirs(dest_dir, exist_ok=True)

        # 1. Pre-flight Backup
        backup_obj = create_timestamped_backup(dest_file)
        backup_path = str(backup_obj) if backup_obj is not None else ""
        if backup_path:
            logger.info("Created cameras backup: %s", backup_path)

        nl = config.line_ending

        # 2. Reconstruct Preamble (and update/insert [VIEWS] eyepoint if given)
        if updated_eyepoint_ft is not None:
            config.eyepoint_ft = updated_eyepoint_ft
        serialized_lines = _serialize_preamble_lines(config, updated_eyepoint_ft)

        # 3. Assemble camera list (ordered, contiguous 0..N-1)
        cams = list(config.cameras)
        if updated_cameras:
            # Map existing by title or guid
            for i, cam in enumerate(cams):
                ident = cam.guid or cam.title or f"Camera_{cam.index}"
                if ident in updated_cameras:
                    cams[i] = updated_cameras[ident]

        # 4. Serialize Cameras with contiguous gapless indices
        for seq_idx, cam in enumerate(cams):
            cam.index = seq_idx
            serialized_lines.append(f"[CAMERADEFINITION.{seq_idx}]{nl}")

            # Prepare properties
            props = dict(cam.properties)

            # Ensure core attributes are updated in props dictionary
            if cam.title:
                props["Title"] = f'"{cam.title}"' if not cam.title.startswith('"') else cam.title
            if cam.guid:
                props["Guid"] = f'"{cam.guid}"' if not cam.guid.startswith('"') else cam.guid
            if cam.origin:
                props["Origin"] = f'"{cam.origin}"' if not cam.origin.startswith('"') else cam.origin
            if cam.category:
                props["Category"] = f'"{cam.category}"' if not cam.category.startswith('"') else cam.category
            if cam.subcategory:
                props["SubCategory"] = (
                    f'"{cam.subcategory}"' if not cam.subcategory.startswith('"') else cam.subcategory
                )

            props["InitialZoom"] = f"{cam.initial_zoom:.2f}"
            props["InitialXyz"] = (
                f"{format_coordinate_float(cam.initial_xyz_m[0])}, "
                f"{format_coordinate_float(cam.initial_xyz_m[1])}, "
                f"{format_coordinate_float(cam.initial_xyz_m[2])}"
            )
            props["InitialPbh"] = (
                f"{format_coordinate_float(cam.initial_pbh_deg[0])}, "
                f"{format_coordinate_float(cam.initial_pbh_deg[1])}, "
                f"{format_coordinate_float(cam.initial_pbh_deg[2])}"
            )

            # Determine key ordering
            ordered_keys = [k for k in cam.property_order if k in props]
            for k in props:
                if k not in ordered_keys:
                    ordered_keys.append(k)

            for k in ordered_keys:
                val = props[k]
                cmt = f" ; {cam.property_comments[k]}" if k in cam.property_comments else ""
                serialized_lines.append(f"{k} = {val}{cmt}{nl}")

            serialized_lines.append(nl)

        # 5. Atomic Write via Temporary File with Windows retry
        atomic_write_text(
            dest_file,
            serialized_lines,
            encoding=config.encoding,
            newline="",
            prefix="omnimesh_cam_",
            sync=True,
        )

        return backup_path
