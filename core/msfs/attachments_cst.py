"""
MSFS 2024 Modular Attachments & Submodels CST Subsystem.
Provides lossless parsing, Blender coordinate transformation, and serialization
for MSFS 2024 attached_objects.cfg files.
"""

from __future__ import annotations

from collections.abc import Sequence
import logging
import os

from ..io_utils import detect_text_file_format
from ._cst_common import (
    format_coord_triple,
    parse_int_field,
    parse_section_header,
    quote_ini_value,
    read_cfg_file,
    split_cfg_inline_comment,
    write_cfg_lines,
)
from .models import AttachmentsConfigFile, CFGLineRecord, SimAttachmentPoint
from .transforms import (
    format_coordinate_float,
    msfs_to_blender,
    parse_float_triple,
    parse_float_value,
)

logger = logging.getLogger(__name__)


def detect_file_format(file_path: str) -> tuple[str, bool, str]:
    """Detects encoding, BOM presence, and line ending style (\\r\\n vs \\n)."""
    return detect_text_file_format(file_path)


def _strip_ini_quotes(val: str) -> str:
    cleaned = val.strip()
    if len(cleaned) >= 2 and cleaned.startswith('"') and cleaned.endswith('"'):
        return cleaned[1:-1]
    return cleaned.strip('"')


def _parse_sim_attachment_key(
    key: str,
    val_clean: str,
    current_attachment: SimAttachmentPoint,
    record: CFGLineRecord,
    warnings: list[str] | None = None,
) -> None:
    """Parses individual key-value pairs for a sim_attachment section."""
    k_lower = key.lower()
    string_attrs = {
        "attachment": "attachment_path",
        "attachment_file": "attachment_path",
        "attachment_root": "attachment_root",
        "attach_to_model": "attach_to_model",
        "alias": "alias",
    }
    if k_lower in string_attrs:
        setattr(current_attachment, string_attrs[k_lower], val_clean)
        return
    if k_lower == "attach_to_node":
        current_attachment.attach_to_node = val_clean
        current_attachment.name_tag = val_clean
        return
    if k_lower == "attach_scale":
        scale = parse_float_value(val_clean, f"{current_attachment.section}.attach_scale", warnings=warnings)
        if scale is not None:
            current_attachment.attach_scale = scale
        return

    tokens = [t.strip() for t in val_clean.split(",")]
    if k_lower == "attach_offset":
        coords = parse_float_triple(tokens, f"{current_attachment.section}.attach_offset", warnings=warnings)
        if coords is not None:
            current_attachment.attach_offset_ft = coords
            current_attachment.coords_msfs_rel_ft = coords
            current_attachment.coords_blender_m = msfs_to_blender(*coords)
            record.coordinates = coords
            record.is_spatial = True
        elif len(tokens) < 3:
            logger.debug("attach_offset has fewer than 3 tokens: %s", val_clean)
    elif k_lower == "attach_pbh":
        rot = parse_float_triple(tokens, f"{current_attachment.section}.attach_pbh", warnings=warnings)
        if rot is not None:
            current_attachment.attach_pbh_deg = rot
            record.rotation = rot
        elif len(tokens) < 3:
            logger.debug("attach_pbh has fewer than 3 tokens: %s", val_clean)


def _extract_sim_attachment_index(section_name: str) -> int | None:
    """Returns integer N from ``sim_attachment.N`` (case-insensitive), or None."""
    sec_lower = section_name.strip().lower()
    if not sec_lower.startswith("sim_attachment."):
        return None
    try:
        return int(sec_lower.split(".", 1)[1])
    except ValueError:
        return None


def _build_attachment_records(
    sec: str,
    att: SimAttachmentPoint,
    nl: str,
    *,
    offset_override: tuple[float, float, float] | None = None,
    rot_override: tuple[float, float, float] | None = None,
) -> list[CFGLineRecord]:
    """Builds CST records for a ``[sim_attachment.N]`` section."""
    records: list[CFGLineRecord] = [CFGLineRecord(raw_line=f"[{sec}]{nl}", section=sec)]
    string_fields = (
        ("attachment_root", att.attachment_root),
        ("attachment", att.attachment_path),
        ("attach_to_model", att.attach_to_model),
        ("attach_to_node", att.attach_to_node),
        ("alias", att.alias),
    )
    for key, val in string_fields:
        if val:
            records.append(CFGLineRecord(raw_line=f"{key} = {quote_ini_value(val)}{nl}", section=sec, key=key))
    if abs(att.attach_scale - 1.0) > 1e-4:
        records.append(
            CFGLineRecord(
                raw_line=f"attach_scale = {format_coordinate_float(att.attach_scale)}{nl}",
                section=sec,
                key="attach_scale",
            )
        )

    offset = offset_override if offset_override is not None else att.attach_offset_ft
    rot = rot_override if rot_override is not None else att.attach_pbh_deg
    records.append(
        CFGLineRecord(
            raw_line=f"attach_offset = {format_coord_triple(offset)}{nl}",
            section=sec,
            key="attach_offset",
            coordinates=offset,
            is_spatial=True,
        )
    )
    records.append(
        CFGLineRecord(
            raw_line=f"attach_pbh = {format_coord_triple(rot)}{nl}",
            section=sec,
            key="attach_pbh",
            rotation=rot,
        )
    )
    records.append(CFGLineRecord(raw_line=nl, section=""))
    return records


def _flush_section_missing_keys(
    sec_name: str,
    pts_lower: dict[str, tuple[float, float, float]],
    rots_lower: dict[str, tuple[float, float, float]],
    written_offsets: set[str],
    written_rotations: set[str],
    serialized_lines: list[str],
    nl: str,
) -> None:
    """Injects ``attach_offset`` and/or non-zero ``attach_pbh`` if omitted in a section."""
    if not sec_name or not sec_name.lower().startswith("sim_attachment."):
        return
    sec_lower = sec_name.lower()
    point_id_lower = f"attachments:{sec_lower}"

    target_pt = pts_lower.get(point_id_lower) or pts_lower.get(sec_lower)
    target_r = rots_lower.get(point_id_lower) or rots_lower.get(sec_lower)

    if sec_lower not in written_offsets and target_pt is not None:
        serialized_lines.append(f"attach_offset = {format_coord_triple(target_pt)}{nl}")
        written_offsets.add(sec_lower)

    if sec_lower not in written_rotations and target_r is not None and any(abs(deg) > 1e-4 for deg in target_r):
        serialized_lines.append(f"attach_pbh = {format_coord_triple(target_r)}{nl}")
        written_rotations.add(sec_lower)


def attachment_identity_key(att: SimAttachmentPoint) -> tuple[str, str, str, str] | None:
    """Returns a normalized matching key for deduplicating untagged attachments, or ``None``."""
    node = att.attach_to_node.strip().lower()
    alias = att.alias.strip().lower()
    path = att.attachment_path.strip().lower()
    model = att.attach_to_model.strip().lower()
    if not (node or alias or path):
        return None
    return (node, alias, path, model)


def build_unclaimed_attachment_identities(
    existing_attachments: Sequence[SimAttachmentPoint],
    claimed_sections_lower: set[str],
) -> dict[tuple[str, str, str, str], list[str]]:
    """Groups unclaimed existing attachment section names by normalized identity key (FIFO)."""
    unclaimed: dict[tuple[str, str, str, str], list[str]] = {}
    for existing in existing_attachments:
        sec = (existing.section or "").strip()
        if not sec or sec.lower() in claimed_sections_lower:
            continue
        ident = attachment_identity_key(existing)
        if ident is None:
            continue
        unclaimed.setdefault(ident, []).append(sec)
    return unclaimed


def _lookup_attachment_override(
    mapping: dict[str, tuple[float, float, float]],
    orig_sec: str,
    assigned_sec: str,
) -> tuple[float, float, float] | None:
    """Resolves a coordinate or rotation override by original or reassigned section name."""
    for candidate in (orig_sec, assigned_sec):
        if not candidate:
            continue
        c_lower = candidate.lower()
        found = mapping.get(f"attachments:{c_lower}") or mapping.get(c_lower)
        if found is not None:
            return found
    return None


class MSFSAttachmentsCST:
    """Lossless CST Parser & Serializer for MSFS 2024 attached_objects.cfg."""

    detect_file_format = staticmethod(detect_file_format)

    @staticmethod
    def _open_section(
        sec_name: str,
        idx: int,
        config: AttachmentsConfigFile,
        current_attachment: SimAttachmentPoint | None,
        current_merge: dict[str, str] | None,
    ) -> tuple[SimAttachmentPoint | None, dict[str, str] | None]:
        """Flushes completed section accumulators and opens any new sim_attachment or merge_model section."""
        sec_lower = sec_name.lower()
        if sec_lower.startswith("sim_attachment."):
            if current_attachment is not None:
                config.attachments.append(current_attachment)
            new_att = SimAttachmentPoint(
                point_id=f"ATTACHMENTS:{sec_name}",
                section=sec_name,
                key=sec_name,
                point_type="ATTACHMENT",
                name_tag=sec_name,
                line_index=idx,
            )
            return new_att, current_merge
        if sec_lower.startswith("merge_model."):
            if current_merge is not None:
                config.merge_models.append(current_merge)
            return current_attachment, {}
        return current_attachment, current_merge

    @classmethod
    def parse_attachments_file(cls, file_path: str) -> AttachmentsConfigFile:
        """Parses an attached_objects.cfg file into an AttachmentsConfigFile instance."""
        if not os.path.isfile(file_path):
            raise FileNotFoundError(f"Attachments config file not found: {file_path}")

        lines, encoding, has_bom, newline_style = read_cfg_file(file_path)
        config = AttachmentsConfigFile(
            source_file=os.path.abspath(file_path),
            encoding=encoding,
            has_bom=has_bom,
            line_ending=newline_style,
        )

        current_section = ""
        current_attachment: SimAttachmentPoint | None = None
        current_merge: dict[str, str] | None = None

        for idx, raw_line in enumerate(lines):
            indentation = raw_line[: len(raw_line) - len(raw_line.lstrip())]
            line_code, inline_comment = split_cfg_inline_comment(raw_line.strip())
            record = CFGLineRecord(
                raw_line=raw_line,
                section=current_section,
                inline_comment=inline_comment,
                indentation=indentation,
            )

            sec_name = parse_section_header(raw_line)
            if sec_name is not None:
                current_section = sec_name
                record.section = sec_name
                current_attachment, current_merge = cls._open_section(
                    sec_name, idx, config, current_attachment, current_merge
                )
                config.lines.append(record)
                continue

            if "=" not in line_code:
                config.lines.append(record)
                continue

            key_raw, val_raw = line_code.split("=", 1)
            key = key_raw.strip()
            record.key = key
            cls._dispatch_kv(
                config, current_section, key, _strip_ini_quotes(val_raw), record, current_attachment, current_merge
            )
            config.lines.append(record)

        if current_attachment is not None:
            config.attachments.append(current_attachment)
        if current_merge is not None:
            config.merge_models.append(current_merge)
        return config

    @staticmethod
    def _dispatch_kv(
        config: AttachmentsConfigFile,
        current_section: str,
        key: str,
        val_clean: str,
        record: CFGLineRecord,
        current_attachment: SimAttachmentPoint | None,
        current_merge: dict[str, str] | None,
    ) -> None:
        sec_lower = current_section.lower()
        if sec_lower == "version":
            k_lower = key.lower()
            if k_lower == "major":
                config.version_major = parse_int_field(
                    val_clean, "VERSION.major", default=config.version_major, warnings=config.parse_warnings
                )
            elif k_lower == "minor":
                config.version_minor = parse_int_field(
                    val_clean, "VERSION.minor", default=config.version_minor, warnings=config.parse_warnings
                )
            return
        if sec_lower.startswith("merge_model.") and current_merge is not None:
            current_merge[key.lower()] = val_clean
            return
        if sec_lower.startswith("sim_attachment.") and current_attachment is not None:
            _parse_sim_attachment_key(key, val_clean, current_attachment, record, warnings=config.parse_warnings)

    @classmethod
    def build_new_config(
        cls,
        attachments: list[SimAttachmentPoint],
        merge_models: list[dict[str, str]] | None = None,
        version_major: int = 1,
        version_minor: int = 0,
        line_ending: str = "\r\n",
        encoding: str = "utf-8",
    ) -> AttachmentsConfigFile:
        """Synthesizes a fresh AttachmentsConfigFile instance and its CST lines from scratch."""
        config = AttachmentsConfigFile(
            encoding=encoding,
            line_ending=line_ending,
            version_major=version_major,
            version_minor=version_minor,
            merge_models=list(merge_models or []),
            attachments=list(attachments),
        )

        nl = line_ending
        lines: list[CFGLineRecord] = [
            CFGLineRecord(raw_line=f"[VERSION]{nl}", section="VERSION"),
            CFGLineRecord(raw_line=f"major = {version_major}{nl}", section="VERSION", key="major"),
            CFGLineRecord(raw_line=f"minor = {version_minor}{nl}", section="VERSION", key="minor"),
            CFGLineRecord(raw_line=nl, section=""),
        ]

        for idx, merge in enumerate(config.merge_models):
            sec = f"merge_model.{idx}"
            lines.append(CFGLineRecord(raw_line=f"[{sec}]{nl}", section=sec))
            for k, v in merge.items():
                lines.append(CFGLineRecord(raw_line=f"{k} = {quote_ini_value(v)}{nl}", section=sec, key=k))
            lines.append(CFGLineRecord(raw_line=nl, section=""))

        for idx, att in enumerate(config.attachments):
            lines.extend(_build_attachment_records(f"sim_attachment.{idx}", att, nl))

        config.lines = lines
        return config

    @staticmethod
    def _append_new_attachments(
        candidates: list[SimAttachmentPoint],
        seen_sections: set[str],
        max_sim_idx: int,
        pts_lower: dict[str, tuple[float, float, float]],
        rots_lower: dict[str, tuple[float, float, float]],
        nl: str,
        existing_attachments: Sequence[SimAttachmentPoint] = (),
    ) -> list[str]:
        """Appends unseen attachments using gapless monotonic `[sim_attachment.N]` headers."""
        explicit_secs = {att.section.strip().lower() for att in candidates if att.section and att.section.strip()}
        unclaimed_by_identity = build_unclaimed_attachment_identities(existing_attachments, explicit_secs)
        extra_lines: list[str] = []
        next_idx = max_sim_idx
        for att in candidates:
            orig_sec = att.section or ""
            if orig_sec and orig_sec.lower() in seen_sections:
                continue
            if not orig_sec.strip():
                ident = attachment_identity_key(att)
                bucket = unclaimed_by_identity.get(ident) if ident is not None else None
                if bucket:
                    bucket.pop(0)
                    continue
            next_idx += 1
            assigned_sec = f"sim_attachment.{next_idx}"
            seen_sections.add(assigned_sec.lower())
            if orig_sec:
                seen_sections.add(orig_sec.lower())
            offset_val = _lookup_attachment_override(pts_lower, orig_sec, assigned_sec)
            rot_val = _lookup_attachment_override(rots_lower, orig_sec, assigned_sec)
            for rec in _build_attachment_records(
                assigned_sec, att, nl, offset_override=offset_val, rot_override=rot_val
            ):
                extra_lines.append(rec.raw_line)
        return extra_lines

    @classmethod
    def _serialize_existing_lines(
        cls,
        lines: list[CFGLineRecord],
        pts_lower: dict[str, tuple[float, float, float]],
        rots_lower: dict[str, tuple[float, float, float]],
        nl: str,
    ) -> tuple[list[str], set[str], int]:
        """Serializes existing CST lines while injecting missing spatial keys per section."""
        serialized_lines: list[str] = []
        written_offsets: set[str] = set()
        written_rotations: set[str] = set()
        seen_sections: set[str] = set()
        max_sim_idx = -1
        current_sec = ""

        for record in lines:
            sec_hdr = parse_section_header(record.raw_line)
            if sec_hdr is not None:
                if current_sec:
                    _flush_section_missing_keys(
                        current_sec, pts_lower, rots_lower, written_offsets, written_rotations, serialized_lines, nl
                    )
                current_sec = record.section or sec_hdr
                seen_sections.add(current_sec.lower())
                sim_idx = _extract_sim_attachment_index(current_sec)
                if sim_idx is not None:
                    max_sim_idx = max(max_sim_idx, sim_idx)
                serialized_lines.append(record.raw_line)
                continue

            serialized_lines.append(
                cls._serialize_existing_record(record, pts_lower, rots_lower, written_offsets, written_rotations, nl)
            )

        if current_sec:
            _flush_section_missing_keys(
                current_sec, pts_lower, rots_lower, written_offsets, written_rotations, serialized_lines, nl
            )
        return serialized_lines, seen_sections, max_sim_idx

    @classmethod
    def serialize_and_save(
        cls,
        config: AttachmentsConfigFile,
        updated_points: dict[str, tuple[float, float, float]] | None = None,
        updated_rotations: dict[str, tuple[float, float, float]] | None = None,
        new_attachments: list[SimAttachmentPoint] | None = None,
        target_path: str | None = None,
    ) -> str:
        """Serializes updated attachment offsets back to attached_objects.cfg atomically."""
        dest_file = target_path or config.source_file
        if not dest_file:
            raise ValueError("Destination file path must be specified.")
        dest_file = os.path.abspath(dest_file)

        if not config.lines and config.attachments:
            config = cls.build_new_config(
                attachments=config.attachments,
                merge_models=config.merge_models,
                version_major=config.version_major,
                version_minor=config.version_minor,
                line_ending=config.line_ending,
                encoding=config.encoding,
            )

        pts_lower = {k.lower(): v for k, v in (updated_points or {}).items()}
        rots_lower = {k.lower(): v for k, v in (updated_rotations or {}).items()}
        nl = config.line_ending

        serialized_lines, seen_sections, max_sim_idx = cls._serialize_existing_lines(
            config.lines, pts_lower, rots_lower, nl
        )
        candidates = list(new_attachments if new_attachments is not None else config.attachments)
        serialized_lines.extend(
            cls._append_new_attachments(
                candidates,
                seen_sections,
                max_sim_idx,
                pts_lower,
                rots_lower,
                nl,
                existing_attachments=config.attachments,
            )
        )

        backup_path = write_cfg_lines(
            dest_file,
            serialized_lines,
            encoding=config.encoding,
            has_bom=config.has_bom,
            prefix="omnimesh_attach_",
        )
        logger.info("Successfully serialized attached_objects.cfg to %s", dest_file)
        return backup_path

    @staticmethod
    def _serialize_existing_record(
        record: CFGLineRecord,
        pts_lower: dict[str, tuple[float, float, float]],
        rots_lower: dict[str, tuple[float, float, float]],
        written_offsets: set[str],
        written_rotations: set[str],
        nl: str,
    ) -> str:
        k_lower = record.key.lower()
        sec_lower = record.section.lower()
        target_pt = pts_lower.get(f"attachments:{sec_lower}") or pts_lower.get(sec_lower)
        target_rot = rots_lower.get(f"attachments:{sec_lower}") or rots_lower.get(sec_lower)
        comment_str = f" {record.inline_comment}" if record.inline_comment else ""

        if k_lower == "attach_offset" and target_pt is not None:
            written_offsets.add(sec_lower)
            record.coordinates = target_pt
            new_line = f"{record.indentation}{record.key} = {format_coord_triple(target_pt)}{comment_str}{nl}"
            record.raw_line = new_line
            return new_line

        if k_lower == "attach_pbh" and target_rot is not None:
            written_rotations.add(sec_lower)
            record.rotation = target_rot
            new_line = f"{record.indentation}{record.key} = {format_coord_triple(target_rot)}{comment_str}{nl}"
            record.raw_line = new_line
            return new_line

        return record.raw_line
