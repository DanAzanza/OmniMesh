"""
MSFS Concrete Syntax Tree (CST) Parser & Serializer.
Preserves line-for-line formatting, comments, encoding (BOM), and line endings
with atomic disk writes, section record insertion, and timestamped pre-flight backups.
"""

from __future__ import annotations

from collections.abc import Callable
from itertools import chain
import logging
import os
import re

from ..io_utils import detect_text_file_format
from ._cst_common import (
    format_coord_triple,
    parse_section_header,
    read_cfg_file,
    split_cfg_inline_comment,
    write_cfg_lines,
)
from .attachments_cst import MSFSAttachmentsCST
from .camera_cst import MSFSCameraCST
from .models import (
    AircraftSpatialConfig,
    AttachmentsConfigFile,
    CameraConfigFile,
    CameraDefinition,
    CFGLineRecord,
    SpatialPoint,
)
from .spatial_parsers import MSFSSpatialParsers
from .transforms import FEET_TO_METERS, msfs_to_blender

logger = logging.getLogger(__name__)

_KEY_VAL_PATTERN = re.compile(r"^(\s*)([^=;]+?)\s*=\s*(.*)$")
_ENGINE_SECTIONS = frozenset({"GENERALENGINEDATA", "TURBINE_ENGINE", "PISTON_ENGINE"})

type _SectionParserFn = Callable[[str, str, CFGLineRecord, AircraftSpatialConfig, int], None]

_SECTION_PARSERS: dict[str, _SectionParserFn] = {
    "WEIGHT_AND_BALANCE": MSFSSpatialParsers.parse_weight_and_balance_line,
    "CONTACT_POINTS": MSFSSpatialParsers.parse_contact_point_line,
    "FUEL": MSFSSpatialParsers.parse_fuel_line,
    "LIGHTS": MSFSSpatialParsers.parse_lights_line,
    "EXITS": MSFSSpatialParsers.parse_exits_line,
    "AERODYNAMICS": MSFSSpatialParsers.parse_aerodynamics_line,
}


def detect_file_format(file_path: str) -> tuple[str, bool, str]:
    """Detects encoding, BOM presence, and line ending style (\\r\\n vs \\n)."""
    return detect_text_file_format(file_path)


def _dispatch_section_parser(
    current_section: str,
    key: str,
    val_part: str,
    record: CFGLineRecord,
    config: AircraftSpatialConfig,
    line_idx: int,
) -> None:
    """Dispatches key/value line parsing to the matching section spatial parser."""
    parser = _SECTION_PARSERS.get(current_section)
    if parser is not None:
        parser(key, val_part, record, config, line_idx)
        return
    if current_section in _ENGINE_SECTIONS:
        MSFSSpatialParsers.parse_engine_line(key, val_part, record, config, line_idx, section=current_section)


def _update_tagged_light_tags(
    record: CFGLineRecord,
    new_coords: tuple[float, float, float] | None,
    new_rot: tuple[float, float, float] | None,
) -> str:
    """Updates tagged MSFS 2024 light properties while preserving tag casing and order."""
    tags = dict(record.raw_tags)
    lower_to_orig = {k.lower(): k for k in tags}

    if new_coords is not None:
        pos_key = lower_to_orig.get("localposition", "LocalPosition")
        tags[pos_key] = format_coord_triple(new_coords, sep=",")
        record.coordinates = new_coords

    if new_rot is not None:
        rot_key = lower_to_orig.get("localrotation", "LocalRotation")
        tags[rot_key] = format_coord_triple(new_rot, sep=",")
        record.rotation = new_rot

    record.raw_tags = tags
    return "#".join(f"{k}:{v}" for k, v in tags.items())


def _format_spatial_line_value(
    record: CFGLineRecord,
    new_coords: tuple[float, float, float] | None,
    new_rot: tuple[float, float, float] | None,
) -> str:
    """Serializes the RHS value of a modified spatial record in its section syntax."""
    if record.section == "LIGHTS" and record.raw_tags:
        return _update_tagged_light_tags(record, new_coords, new_rot)

    assert_coords = new_coords if new_coords is not None else record.coordinates
    if assert_coords is None:
        raise ValueError(f"Missing coordinate vector for spatial record '{record.section}:{record.key}'.")
    coord_str = format_coord_triple(assert_coords)
    record.coordinates = assert_coords

    if record.section == "CONTACT_POINTS":
        point_class = record.suffix_tokens[0] if record.suffix_tokens else "1"
        suffix = ", ".join(record.suffix_tokens[1:])
        segment = f"{point_class}, {coord_str}" + (f", {suffix}" if suffix else "")
        return f"{record.prefix_metadata}{segment}"

    if record.section == "LIGHTS":
        light_type = record.suffix_tokens[0] if record.suffix_tokens else "3"
        suffix = ", ".join(record.suffix_tokens[1:])
        return f"{light_type}, {coord_str}" + (f", {suffix}" if suffix else "")

    if record.section == "EXITS":
        open_rate = record.prefix_tokens[0] if record.prefix_tokens else "0.5"
        suffix = ", ".join(record.suffix_tokens)
        return f"{open_rate}, {coord_str}" + (f", {suffix}" if suffix else "")

    if record.section == "WEIGHT_AND_BALANCE" and record.key.lower().startswith("station_load."):
        weight = record.prefix_tokens[0] if record.prefix_tokens else "170"
        suffix = ", ".join(record.suffix_tokens)
        return f"{weight}, {coord_str}" + (f", {suffix}" if suffix else "")

    if record.section in ("FUEL", *_ENGINE_SECTIONS) and record.suffix_tokens:
        return f"{coord_str}, {', '.join(record.suffix_tokens)}"

    return coord_str


def _resolve_dest_file(target_path: str | None, source_file: str) -> str:
    """Validates and normalizes the destination config file path."""
    raw = target_path or source_file
    if not raw:
        raise ValueError("Destination file path must be specified.")
    return os.path.abspath(raw)


class MSFSCSTParser:
    """Lossless parser and serializer for MSFS aircraft configuration files."""

    detect_file_format = staticmethod(detect_file_format)
    _parse_weight_and_balance_line = staticmethod(MSFSSpatialParsers.parse_weight_and_balance_line)
    _parse_contact_point_line = staticmethod(MSFSSpatialParsers.parse_contact_point_line)
    _parse_fuel_line = staticmethod(MSFSSpatialParsers.parse_fuel_line)
    _parse_lights_line = staticmethod(MSFSSpatialParsers.parse_lights_line)
    _parse_exits_line = staticmethod(MSFSSpatialParsers.parse_exits_line)
    _parse_engine_line = staticmethod(MSFSSpatialParsers.parse_engine_line)
    _parse_aerodynamics_line = staticmethod(MSFSSpatialParsers.parse_aerodynamics_line)

    @classmethod
    def parse_file(cls, file_path: str) -> AircraftSpatialConfig:
        """Parses an MSFS aircraft configuration file into an AircraftSpatialConfig instance."""
        if not os.path.isfile(file_path):
            raise FileNotFoundError(f"Configuration file not found: {file_path}")

        lines, encoding, has_bom, newline_style = read_cfg_file(file_path)
        config = AircraftSpatialConfig(
            source_file=os.path.abspath(file_path),
            encoding=encoding,
            has_bom=has_bom,
            line_ending=newline_style,
        )

        current_section = ""
        for line_idx, line in enumerate(lines):
            sec_name = parse_section_header(line)
            if sec_name is not None:
                current_section = sec_name.upper()
                config.lines.append(CFGLineRecord(raw_line=line, section=current_section))
                continue

            kv_match = _KEY_VAL_PATTERN.match(line)
            if kv_match is None:
                config.lines.append(CFGLineRecord(raw_line=line, section=current_section))
                continue

            indentation, key_raw, rest = kv_match.group(1), kv_match.group(2).strip(), kv_match.group(3)
            val_part, inline_comment = split_cfg_inline_comment(rest)
            record = CFGLineRecord(
                raw_line=line,
                section=current_section,
                key=key_raw,
                indentation=indentation,
                inline_comment=inline_comment,
            )
            _dispatch_section_parser(current_section, key_raw, val_part, record, config, line_idx)
            config.lines.append(record)

        cls._resolve_spatial_points(config)
        return config

    @classmethod
    def _resolve_spatial_points(cls, config: AircraftSpatialConfig) -> None:
        """Resolves absolute and Blender coordinates for all points using reference datum."""
        datum = config.reference_datum_ft
        config.points = [p for p in config.points if p.point_type not in ("DATUM", "CG")]

        synth_points: list[SpatialPoint] = []
        if datum != (0.0, 0.0, 0.0) or any(p.section == "WEIGHT_AND_BALANCE" for p in config.points):
            synth_points.append(
                SpatialPoint(
                    point_id="WEIGHT_AND_BALANCE:reference_datum_position",
                    section="WEIGHT_AND_BALANCE",
                    key="reference_datum_position",
                    point_type="DATUM",
                    name_tag="Reference_Datum",
                    coords_msfs_rel_ft=(0.0, 0.0, 0.0),
                    coords_msfs_abs_ft=datum,
                    coords_blender_m=msfs_to_blender(0.0, 0.0, 0.0, datum),
                )
            )
        if config.empty_weight_cg_ft != (0.0, 0.0, 0.0):
            cg_rel = config.empty_weight_cg_ft
            synth_points.append(
                SpatialPoint(
                    point_id="WEIGHT_AND_BALANCE:empty_weight_CG_position",
                    section="WEIGHT_AND_BALANCE",
                    key="empty_weight_CG_position",
                    point_type="CG",
                    name_tag="Empty_Weight_CG",
                    coords_msfs_rel_ft=cg_rel,
                    coords_msfs_abs_ft=(cg_rel[0] + datum[0], cg_rel[1] + datum[1], cg_rel[2] + datum[2]),
                    coords_blender_m=msfs_to_blender(cg_rel[0], cg_rel[1], cg_rel[2], datum),
                )
            )
        config.points = synth_points + config.points

        for pt in chain(config.points, config.exits, config.engines, config.station_loads):
            if pt.point_type in ("DATUM", "CG"):
                continue
            rel = pt.coords_msfs_rel_ft
            pt.coords_msfs_abs_ft = (rel[0] + datum[0], rel[1] + datum[1], rel[2] + datum[2])
            pt.coords_blender_m = msfs_to_blender(rel[0], rel[1], rel[2], datum)

        for lt in config.lights:
            rel = lt.coords_msfs_rel_ft
            if lt.is_node_relative:
                lt.coords_msfs_abs_ft = rel
                lt.coords_blender_m = (rel[1] * FEET_TO_METERS, rel[0] * FEET_TO_METERS, rel[2] * FEET_TO_METERS)
            else:
                lt.coords_msfs_abs_ft = (rel[0] + datum[0], rel[1] + datum[1], rel[2] + datum[2])
                lt.coords_blender_m = msfs_to_blender(rel[0], rel[1], rel[2], datum)

    @classmethod
    def insert_record_into_section(
        cls,
        config: AircraftSpatialConfig,
        section: str,
        record: CFGLineRecord,
        after_key: str | None = None,
    ) -> int:
        """Inserts a CFGLineRecord into ``section`` (creating the section header if absent)."""
        target_sec = section.strip().upper()
        nl = config.line_ending or "\r\n"
        record.section = target_sec
        if record.raw_line and not record.raw_line.endswith(("\n", "\r")):
            record.raw_line += nl

        insert_idx = -1
        in_target = False
        found_section = False
        after_lower = after_key.lower() if after_key else ""

        for i, existing in enumerate(config.lines):
            if existing.section == target_sec:
                found_section = True
                in_target = True
                if after_lower and existing.key.lower() == after_lower:
                    insert_idx = i + 1
                    break
            elif in_target and existing.section != target_sec:
                insert_idx = i
                break

        if not found_section:
            if config.lines:
                if not config.lines[-1].raw_line.endswith(("\n", "\r")):
                    config.lines[-1].raw_line += nl
                if config.lines[-1].raw_line.strip():
                    config.lines.append(CFGLineRecord(raw_line=nl, section=""))
            config.lines.append(CFGLineRecord(raw_line=f"[{target_sec}]{nl}", section=target_sec))
            config.lines.append(record)
            return len(config.lines) - 1

        if insert_idx == -1:
            insert_idx = len(config.lines)
        if insert_idx > 0 and not config.lines[insert_idx - 1].raw_line.endswith(("\n", "\r")):
            config.lines[insert_idx - 1].raw_line += nl
        config.lines.insert(insert_idx, record)
        return insert_idx

    @classmethod
    def serialize_and_save(
        cls,
        config: AircraftSpatialConfig,
        updated_points: dict[str, tuple[float, float, float]],
        updated_rotations: dict[str, tuple[float, float, float]] | None = None,
        target_path: str | None = None,
    ) -> str:
        """Updates config file with modified coordinates and optional rotations atomically."""
        dest_file = _resolve_dest_file(target_path, config.source_file)
        pts_lower = {k.lower(): v for k, v in updated_points.items()}
        rots_lower = {k.lower(): v for k, v in (updated_rotations or {}).items()}
        nl = config.line_ending
        serialized_lines: list[str] = []

        for record in config.lines:
            point_id = f"{record.section}:{record.key}".lower() if record.section and record.key else ""
            has_pt = record.is_spatial and point_id in pts_lower
            has_tagged_rot = record.section == "LIGHTS" and bool(record.raw_tags) and point_id in rots_lower

            if not (has_pt or has_tagged_rot):
                serialized_lines.append(record.raw_line)
                continue

            line_val = _format_spatial_line_value(record, pts_lower.get(point_id), rots_lower.get(point_id))
            comment_str = f" {record.inline_comment}" if record.inline_comment else ""
            new_line = f"{record.indentation}{record.key} = {line_val}{comment_str}{nl}"
            record.raw_line = new_line
            serialized_lines.append(new_line)

        backup_path = write_cfg_lines(
            dest_file,
            serialized_lines,
            encoding=config.encoding,
            has_bom=config.has_bom,
            prefix="omnimesh_cfg_",
        )
        logger.info("Successfully synced spatial coordinates to %s", dest_file)
        return backup_path

    @classmethod
    def update_scalar_param(
        cls,
        config: AircraftSpatialConfig,
        section: str,
        key: str,
        value_str: str,
        output_path: str | None = None,
    ) -> str:
        """Updates or inserts a single scalar parameter in the configuration file losslessly."""
        if "\r" in value_str or "\n" in value_str:
            raise ValueError("Scalar value must not contain newline characters.")
        dest_file = _resolve_dest_file(output_path, config.source_file)
        nl = config.line_ending
        target_section = section.strip().upper()
        target_key = key.strip().lower()

        exists = any(
            rec.section.strip().upper() == target_section and rec.key.strip().lower() == target_key
            for rec in config.lines
        )
        if not exists:
            cls.insert_record_into_section(
                config,
                target_section,
                CFGLineRecord(raw_line=f"{key} = {value_str}{nl}", section=target_section, key=key),
            )

        serialized_lines: list[str] = []
        for record in config.lines:
            if record.section.strip().upper() == target_section and record.key.strip().lower() == target_key:
                comment_str = f" {record.inline_comment}" if record.inline_comment else ""
                new_line = f"{record.indentation}{record.key} = {value_str}{comment_str}{nl}"
                record.raw_line = new_line
                serialized_lines.append(new_line)
            else:
                serialized_lines.append(record.raw_line)

        backup_path = write_cfg_lines(
            dest_file,
            serialized_lines,
            encoding=config.encoding,
            has_bom=config.has_bom,
            prefix="omnimesh_scalar_",
        )
        logger.info("Successfully updated scalar param %s.%s = %s in %s", section, key, value_str, dest_file)
        return backup_path

    @classmethod
    def parse_cameras_file(cls, file_path: str) -> CameraConfigFile:
        """Parses an MSFS cameras.cfg file into a CameraConfigFile instance."""
        return MSFSCameraCST.parse_cameras_file(file_path)

    @classmethod
    def serialize_and_save_cameras(
        cls,
        config: CameraConfigFile,
        updated_cameras: dict[str, CameraDefinition] | None = None,
        updated_eyepoint_ft: tuple[float, float, float] | None = None,
        target_path: str | None = None,
    ) -> str:
        """Serializes cameras back to cameras.cfg with gapless contiguous indexing (0..N-1)."""
        return MSFSCameraCST.serialize_and_save_cameras(config, updated_cameras, updated_eyepoint_ft, target_path)

    @classmethod
    def parse_attachments_file(cls, file_path: str) -> AttachmentsConfigFile:
        """Parses an MSFS 2024 attached_objects.cfg file into an AttachmentsConfigFile instance."""
        return MSFSAttachmentsCST.parse_attachments_file(file_path)

    @classmethod
    def serialize_and_save_attachments(
        cls,
        config: AttachmentsConfigFile,
        updated_points: dict[str, tuple[float, float, float]] | None = None,
        updated_rotations: dict[str, tuple[float, float, float]] | None = None,
        target_path: str | None = None,
    ) -> str:
        """Serializes attachment offsets and rotations back to attached_objects.cfg."""
        return MSFSAttachmentsCST.serialize_and_save(config, updated_points, updated_rotations, target_path=target_path)
