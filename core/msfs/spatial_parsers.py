"""
MSFS Concrete Syntax Tree (CST) Spatial Line Parsers.
Contains section-specific line parsing routines for [WEIGHT_AND_BALANCE],
[CONTACT_POINTS], [FUEL], [LIGHTS], [EXITS], engine, and [AERODYNAMICS] blocks.
"""

from __future__ import annotations

from collections.abc import Sequence
import logging
import math
import re

from ._cst_common import parse_int_field
from .models import (
    AerodynamicPoint,
    AircraftSpatialConfig,
    CFGLineRecord,
    EnginePoint,
    ExitPoint,
    LightPoint,
    PayloadStationPoint,
    SpatialPoint,
)
from .transforms import parse_float_triple

logger = logging.getLogger(__name__)

_PROPERTIES_SPLIT_RE = re.compile(r"(#properties:)", re.IGNORECASE)
_STATION_CSV_SPLIT_RE = re.compile(r",\s*(?=(?:[^\"]*\"[^\"]*\")*[^\"]*$)")
_FUEL_SCALAR_KEYS = frozenset(
    {
        "fuel_type",
        "number_of_tank_selectors",
        "electric_pump",
        "engine_driven_pump",
        "manual_transfer_pump",
        "manual_pump",
        "anemometer_pump",
        "fuel_dump_rate",
        "default_fuel_tank_selector",
    }
)


def _parse_finite_floats(tokens: Sequence[str], count: int) -> list[float]:
    """Parses the first ``count`` tokens as finite floats, raising ValueError otherwise."""
    values: list[float] = []
    for tok in tokens[:count]:
        val = float(tok)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite numeric value: {tok!r}")
        values.append(val)
    return values


def _parse_legacy_light_fields(
    tokens: list[str],
    key: str,
    warnings: list[str] | None = None,
) -> tuple[int, tuple[float, float, float]] | None:
    """Parses type integer and XYZ coordinates for legacy [LIGHTS] entries."""
    if len(tokens) < 4:
        return None
    try:
        light_type_f, long_ft, lat_ft, vert_ft = _parse_finite_floats(tokens, 4)
        return int(light_type_f), (long_ft, lat_ft, vert_ft)
    except (ValueError, IndexError, OverflowError) as exc:
        msg = f"Skipping malformed legacy light entry '{key}' ({tokens[:4]!r}): {exc}"
        logger.warning(msg)
        if warnings is not None:
            warnings.append(msg)
        return None


def _parse_station_load(
    key: str,
    val_part: str,
    record: CFGLineRecord,
    config: AircraftSpatialConfig,
    line_idx: int,
) -> None:
    """Parses a single ``station_load.N`` payload line."""
    tokens = [t.strip() for t in _STATION_CSV_SPLIT_RE.split(val_part)]
    if len(tokens) < 4:
        return
    try:
        weight_lbs, long_ft, lat_ft, vert_ft = _parse_finite_floats(tokens, 4)
        raw_name = tokens[4] if len(tokens) >= 5 else f"Station_{key[13:]}"
        station_name = raw_name.strip('"').strip("'")
        station_type = (
            parse_int_field(tokens[5], f"WEIGHT_AND_BALANCE:{key}.type", warnings=config.parse_warnings)
            if len(tokens) >= 6 and tokens[5]
            else 0
        )
    except (ValueError, IndexError, OverflowError) as exc:
        msg = f"Failed parsing station_load {key}: {exc}"
        logger.warning(msg)
        config.parse_warnings.append(msg)
        return

    record.coordinates = (long_ft, lat_ft, vert_ft)
    record.prefix_tokens = [tokens[0]]
    record.suffix_tokens = tokens[4:]
    record.is_spatial = True
    config.station_loads.append(
        PayloadStationPoint(
            point_id=f"WEIGHT_AND_BALANCE:{key}",
            section="WEIGHT_AND_BALANCE",
            key=key,
            point_type="PAYLOAD_STATION",
            name_tag=station_name or key,
            coords_msfs_rel_ft=(long_ft, lat_ft, vert_ft),
            weight_lbs=weight_lbs,
            station_name=station_name,
            station_type=station_type,
            raw_properties=tokens[4:],
            line_index=line_idx,
        )
    )


def _parse_tagged_light_tags(val_part: str) -> dict[str, str]:
    """Splits MSFS 2024 `#`-delimited light tag pairs preserving key casing and order."""
    tags: dict[str, str] = {}
    for token in val_part.split("#"):
        cleaned = token.strip()
        if cleaned and ":" in cleaned:
            tag_name, tag_val = cleaned.split(":", 1)
            tags[tag_name.strip()] = tag_val.strip()
    return tags


def _parse_optional_tag_int(tags_lower: dict[str, str], tag_key: str, context: str, warnings: list[str]) -> int | None:
    if tag_key not in tags_lower:
        return None
    return parse_int_field(tags_lower[tag_key], context, warnings=warnings)


def _parse_tagged_light_line(
    key: str,
    val_part: str,
    record: CFGLineRecord,
    config: AircraftSpatialConfig,
    line_idx: int,
) -> None:
    """Parses an MSFS 2024 `#`-delimited light definition."""
    tags = _parse_tagged_light_tags(val_part)
    record.raw_tags = tags
    tags_lower = {k.lower(): v for k, v in tags.items()}
    pos_str = tags_lower.get("localposition", "")
    rot_str = tags_lower.get("localrotation", "")

    coords = (
        parse_float_triple(
            [t.strip() for t in pos_str.split(",")], f"LIGHTS:{key}.LocalPosition", warnings=config.parse_warnings
        )
        if pos_str
        else None
    )
    rotation = (
        parse_float_triple(
            [t.strip() for t in rot_str.split(",")], f"LIGHTS:{key}.LocalRotation", warnings=config.parse_warnings
        )
        if rot_str
        else None
    )
    if rotation is not None:
        record.rotation = rotation
    if coords is None:
        return

    record.coordinates = coords
    record.is_spatial = True
    light_type = parse_int_field(tags_lower.get("type", "0"), f"LIGHTS:{key}.Type", warnings=config.parse_warnings)
    light_idx = parse_int_field(tags_lower.get("index", "0"), f"LIGHTS:{key}.Index", warnings=config.parse_warnings)
    em_mesh = tags_lower.get("emmesh", "")
    config.lights.append(
        LightPoint(
            point_id=f"LIGHTS:{key}",
            section="LIGHTS",
            key=key,
            point_type="LIGHT",
            name_tag=em_mesh or f"Light_{light_type}_{light_idx}",
            light_type=light_type,
            light_index=light_idx,
            rotation_pbh_deg=rotation or (0.0, 0.0, 0.0),
            effect_file=tags_lower.get("effectfile", ""),
            em_mesh=em_mesh,
            is_node_relative=bool(em_mesh),
            circuit_index=_parse_optional_tag_int(
                tags_lower, "circuit", f"LIGHTS:{key}.Circuit", config.parse_warnings
            ),
            potentiometer_index=_parse_optional_tag_int(
                tags_lower, "potentiometerindex", f"LIGHTS:{key}.PotentiometerIndex", config.parse_warnings
            ),
            coords_msfs_rel_ft=coords,
            raw_tags=tags,
            line_index=line_idx,
        )
    )


def _parse_legacy_light_line(
    key: str,
    val_part: str,
    record: CFGLineRecord,
    config: AircraftSpatialConfig,
    line_idx: int,
) -> None:
    """Parses a classic MSFS comma-separated light definition."""
    tokens = [t.strip() for t in val_part.split(",")]
    parsed_legacy = _parse_legacy_light_fields(tokens, key, warnings=config.parse_warnings)
    if parsed_legacy is None:
        return
    light_type, coords = parsed_legacy
    suffix = tokens[4:]
    record.coordinates = coords
    record.suffix_tokens = [tokens[0], *suffix]
    record.is_spatial = True
    config.lights.append(
        LightPoint(
            point_id=f"LIGHTS:{key}",
            section="LIGHTS",
            key=key,
            point_type="LIGHT",
            name_tag=f"Light_{light_type}",
            light_type=light_type,
            coords_msfs_rel_ft=coords,
            raw_properties=suffix,
            line_index=line_idx,
        )
    )


class MSFSSpatialParsers:
    """Specialized parsers for spatial entries in MSFS aircraft config files."""

    @staticmethod
    def parse_weight_and_balance_line(
        key: str,
        val_part: str,
        record: CFGLineRecord,
        config: AircraftSpatialConfig,
        line_idx: int,
    ) -> None:
        """Parses Reference Datum, Empty Weight CG, and station_load.N entries."""
        key_upper = key.upper()
        if key_upper in ("REFERENCE_DATUM_POSITION", "EMPTY_WEIGHT_CG_POSITION"):
            tokens = [t.strip() for t in val_part.split(",")]
            coords = parse_float_triple(tokens, f"WEIGHT_AND_BALANCE:{key}", warnings=config.parse_warnings)
            if coords is None:
                return
            record.coordinates = coords
            record.is_spatial = True
            if key_upper == "REFERENCE_DATUM_POSITION":
                config.reference_datum_ft = coords
            else:
                config.empty_weight_cg_ft = coords
            return

        if key.lower().startswith("station_load."):
            _parse_station_load(key, val_part, record, config, line_idx)

    @staticmethod
    def parse_contact_point_line(
        key: str,
        val_part: str,
        record: CFGLineRecord,
        config: AircraftSpatialConfig,
        line_idx: int,
    ) -> None:
        """Parses contact points (point.N) supporting MSFS 2020 & 2024 #Properties format."""
        if not key.lower().startswith("point."):
            return

        prefix_metadata = ""
        prop_str = val_part
        parts = _PROPERTIES_SPLIT_RE.split(val_part, maxsplit=1)
        if len(parts) == 3:
            prefix_metadata = parts[0] + parts[1]
            prop_str = parts[2]

        tokens = [t.strip() for t in prop_str.split(",")]
        if len(tokens) < 4:
            return
        try:
            class_f, long_ft, lat_ft, vert_ft = _parse_finite_floats(tokens, 4)
            point_class = int(class_f)
        except (ValueError, IndexError, OverflowError) as exc:
            msg = f"Failed parsing contact point {key}: {exc}"
            logger.warning(msg)
            config.parse_warnings.append(msg)
            return

        suffix = tokens[4:]
        record.prefix_metadata = prefix_metadata
        record.coordinates = (long_ft, lat_ft, vert_ft)
        record.suffix_tokens = [tokens[0], *suffix]
        record.is_spatial = True

        name_match = re.search(r"Name:([^#;]+)", prefix_metadata, re.IGNORECASE)
        name_tag = name_match.group(1) if name_match else ""
        config.points.append(
            SpatialPoint(
                point_id=f"CONTACT_POINTS:{key}",
                section="CONTACT_POINTS",
                key=key,
                point_type="CONTACT_POINT",
                name_tag=name_tag or key,
                point_class=point_class,
                coords_msfs_rel_ft=(long_ft, lat_ft, vert_ft),
                raw_properties=suffix,
                line_index=line_idx,
            )
        )

    @staticmethod
    def parse_fuel_line(
        key: str,
        val_part: str,
        record: CFGLineRecord,
        config: AircraftSpatialConfig,
        line_idx: int,
    ) -> None:
        """Parses fuel tank locations."""
        if key.lower() in _FUEL_SCALAR_KEYS:
            return

        tokens = [t.strip() for t in val_part.split(",")]
        coords = parse_float_triple(tokens, f"FUEL:{key}", warnings=config.parse_warnings)
        if coords is None:
            return

        suffix = tokens[3:]
        record.coordinates = coords
        record.suffix_tokens = suffix
        record.is_spatial = True
        config.points.append(
            SpatialPoint(
                point_id=f"FUEL:{key}",
                section="FUEL",
                key=key,
                point_type="FUEL_TANK",
                name_tag=key,
                coords_msfs_rel_ft=coords,
                raw_properties=suffix,
                line_index=line_idx,
            )
        )

    @staticmethod
    def parse_lights_line(
        key: str,
        val_part: str,
        record: CFGLineRecord,
        config: AircraftSpatialConfig,
        line_idx: int,
    ) -> None:
        """Parses light definitions in both MSFS 2020 classic and MSFS 2024 tagged format."""
        if not key.lower().startswith(("lightdef.", "light.")):
            return
        if "#" in val_part:
            _parse_tagged_light_line(key, val_part, record, config, line_idx)
        else:
            _parse_legacy_light_line(key, val_part, record, config, line_idx)

    @staticmethod
    def parse_exits_line(
        key: str,
        val_part: str,
        record: CFGLineRecord,
        config: AircraftSpatialConfig,
        line_idx: int,
    ) -> None:
        """Parses exit definitions (exit.N = open_rate, long, lat, vert, type)."""
        if not key.lower().startswith("exit."):
            return

        tokens = [t.strip() for t in val_part.split(",")]
        if len(tokens) < 4:
            return
        try:
            open_rate, long_ft, lat_ft, vert_ft = _parse_finite_floats(tokens, 4)
            exit_type = (
                parse_int_field(tokens[4], f"EXITS:{key}.type", warnings=config.parse_warnings)
                if len(tokens) >= 5 and tokens[4]
                else 0
            )
        except (ValueError, IndexError, OverflowError) as exc:
            msg = f"Failed parsing exit {key}: {exc}"
            logger.warning(msg)
            config.parse_warnings.append(msg)
            return

        record.coordinates = (long_ft, lat_ft, vert_ft)
        record.prefix_tokens = [tokens[0]]
        record.suffix_tokens = tokens[4:]
        record.is_spatial = True
        config.exits.append(
            ExitPoint(
                point_id=f"EXITS:{key}",
                section="EXITS",
                key=key,
                point_type="EXIT",
                name_tag=f"Exit_{key[5:]}",
                coords_msfs_rel_ft=(long_ft, lat_ft, vert_ft),
                exit_type=exit_type,
                open_rate=open_rate,
                raw_properties=tokens[5:],
                line_index=line_idx,
            )
        )

    @staticmethod
    def parse_engine_line(
        key: str,
        val_part: str,
        record: CFGLineRecord,
        config: AircraftSpatialConfig,
        line_idx: int,
        section: str = "GENERALENGINEDATA",
    ) -> None:
        """Parses engine positions (Engine.N = long, lat, vert)."""
        key_lower = key.lower()
        if not key_lower.startswith("engine."):
            return

        tokens = [t.strip() for t in val_part.split(",")]
        if len(tokens) < 3:
            return
        try:
            long_ft, lat_ft, vert_ft = _parse_finite_floats(tokens, 3)
            eng_idx = int(float(key_lower[len("engine.") :]))
        except (ValueError, IndexError, OverflowError) as exc:
            msg = f"Failed parsing engine {key}: {exc}"
            logger.warning(msg)
            config.parse_warnings.append(msg)
            return

        suffix = tokens[3:]
        record.coordinates = (long_ft, lat_ft, vert_ft)
        record.suffix_tokens = suffix
        record.is_spatial = True
        config.engines.append(
            EnginePoint(
                point_id=f"{section}:{key}",
                section=section,
                key=key,
                point_type="ENGINE",
                name_tag=f"Engine_{eng_idx}",
                engine_index=eng_idx,
                coords_msfs_rel_ft=(long_ft, lat_ft, vert_ft),
                raw_properties=suffix,
                line_index=line_idx,
            )
        )

    @staticmethod
    def parse_aerodynamics_line(
        key: str,
        val_part: str,
        record: CFGLineRecord,
        config: AircraftSpatialConfig,
        line_idx: int,
    ) -> None:
        """Parses wing apex or aerodynamic center coordinates."""
        if key.upper() not in ("WING_APEX_POS", "AERO_CENTER_LIFT"):
            return
        tokens = [t.strip() for t in val_part.split(",")]
        coords = parse_float_triple(tokens, f"AERODYNAMICS:{key}", warnings=config.parse_warnings)
        if coords is None:
            return
        record.coordinates = coords
        record.is_spatial = True
        config.points.append(
            AerodynamicPoint(
                point_id=f"AERODYNAMICS:{key}",
                section="AERODYNAMICS",
                key=key,
                point_type="AERO",
                name_tag=key,
                coords_msfs_rel_ft=coords,
                line_index=line_idx,
            )
        )
