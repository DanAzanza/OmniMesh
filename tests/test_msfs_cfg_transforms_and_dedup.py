"""
Unit tests for MSFS CFG Keep Transform / matrix_world relative offsets
and idempotent deduplication of untagged sim_attachment.N exports.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from core.msfs.attachments_cst import parse_attachments_file, serialize_and_save_attachments
from core.msfs.camera_cst import parse_cameras_file
from core.msfs.cst_parser import parse_file
from core.msfs.models import SimAttachmentPoint
from core.msfs.transforms import FEET_TO_METERS
from exporters._msfs_cfg_helpers import light_rel_pos_bu, relative_pos_bu
from exporters.msfs_cfg_export import export_msfs_package_configs


class _TranslationMatrix:
    """Minimal translation-only 4x4 matrix supporting inverted() and @ composition."""

    def __init__(self, tx: float, ty: float, tz: float) -> None:
        self.translation = (float(tx), float(ty), float(tz))

    def inverted(self) -> _TranslationMatrix:
        tx, ty, tz = self.translation
        return _TranslationMatrix(-tx, -ty, -tz)

    def __matmul__(self, other: _TranslationMatrix) -> _TranslationMatrix:
        ax, ay, az = self.translation
        bx, by, bz = other.translation
        return _TranslationMatrix(ax + bx, ay + by, az + bz)

    def to_scale(self) -> tuple[float, float, float]:
        return (1.0, 1.0, 1.0)

    def to_euler(self, _order: str = "XYZ") -> tuple[float, float, float]:
        return (0.0, 0.0, 0.0)


class _FakeCollectionContainer:
    def __init__(self, cols: list[object]) -> None:
        self._by_name = {c.name: c for c in cols}  # pyright: ignore[reportAttributeAccessIssue]
        self._list = list(cols)

    def get(self, name: str, default: object = None) -> object:
        return self._by_name.get(name, default)

    def __iter__(self):
        return iter(self._list)


class _FakeCollection:
    def __init__(self, name: str, objects: list[object], role: str) -> None:
        self.name = name
        self.objects = list(objects)
        self.children = _FakeCollectionContainer([])
        self._props = {"_omnimesh_role": role}

    def get(self, key: str, default: object = None) -> object:
        return self._props.get(key, default)


class _FakeObj:
    def __init__(
        self,
        name: str,
        *,
        obj_type: str = "EMPTY",
        location: tuple[float, float, float] = (0.0, 0.0, 0.0),
        world_pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
        parent: object | None = None,
        parent_type: str = "OBJECT",
        data: object | None = None,
        props: dict[str, object] | None = None,
    ) -> None:
        self.name = name
        self.type = obj_type
        self.location = location
        self.rotation_euler = (0.0, 0.0, 0.0)
        self.parent = parent
        self.parent_type = parent_type
        self.data = data
        self.matrix_world = _TranslationMatrix(*world_pos)
        self._props: dict[str, object] = dict(props or {})

    def get(self, key: str, default: object = None) -> object:
        return self._props.get(key, default)


def test_keep_transform_uses_matrix_world_not_stale_location(tmp_path: Path) -> None:
    """Ctrl+P (Keep Transform) / constraint offsets read evaluated matrix_world over raw location."""
    datum = _FakeObj(
        "Airframe_Datum",
        location=(0.0, 0.0, 0.0),
        world_pos=(0.0, 2.0 * FEET_TO_METERS, 1.0 * FEET_TO_METERS),
        props={"msfs_id": "WEIGHT_AND_BALANCE:reference_datum_position", "msfs_type": "DATUM"},
    )
    # Stale local location (99, 99, 99) simulates non-identity matrix_parent_inverse or active constraint.
    light = _FakeObj(
        "Light_Nav",
        obj_type="LIGHT",
        location=(99.0, 99.0, 99.0),
        world_pos=(-1.0 * FEET_TO_METERS, 6.0 * FEET_TO_METERS, 1.5 * FEET_TO_METERS),
        parent=datum,
        data=SimpleNamespace(type="POINT"),
        props={"msfs_id": "LIGHTS:lightdef.0", "msfs_type": "LIGHT", "msfs_light_type": 3},
    )
    eyepoint = _FakeObj(
        "Airframe_Eyepoint",
        location=(0.0, 0.0, 0.0),
        world_pos=(0.0, 2.0 * FEET_TO_METERS, 3.0 * FEET_TO_METERS),
        parent=datum,
        props={"msfs_id": "VIEWS:eyepoint", "msfs_type": "EYEPOINT"},
    )
    camera = _FakeObj(
        "Pilot_Camera",
        obj_type="CAMERA",
        location=(88.0, 88.0, 88.0),
        world_pos=(0.5, 2.0 * FEET_TO_METERS + 0.3, 3.0 * FEET_TO_METERS + 0.2),
        parent=eyepoint,
        data=SimpleNamespace(lens=35.0),
        props={"msfs_camera_title": "Pilot"},
    )
    socket = _FakeObj(
        "ATTACH_POINT_Gauge",
        world_pos=(1.0 * FEET_TO_METERS, 5.0 * FEET_TO_METERS, 2.0 * FEET_TO_METERS),
    )
    attachment = _FakeObj(
        "ATT_Gauge",
        location=(77.0, 77.0, 77.0),
        world_pos=(2.0 * FEET_TO_METERS, 7.0 * FEET_TO_METERS, 2.5 * FEET_TO_METERS),
        parent=socket,
        props={
            "msfs_type": "ATTACHMENT",
            "msfs_attach_to_model": "Interior",
            "msfs_attach_to_node": "ATTACH_POINT_Gauge",
            "msfs_attachment_path": "SimAttachments/Gauge/model/Gauge.xml",
            "msfs_alias": "Gauge",
        },
    )

    assert light_rel_pos_bu(light, datum) == pytest.approx(  # pyright: ignore[reportArgumentType]
        (-1.0 * FEET_TO_METERS, 4.0 * FEET_TO_METERS, 0.5 * FEET_TO_METERS), abs=1e-5
    )
    assert relative_pos_bu(camera, eyepoint) == pytest.approx(  # pyright: ignore[reportArgumentType]
        (0.5, 0.3, 0.2), abs=1e-5
    )

    bdata = SimpleNamespace(
        collections=_FakeCollectionContainer(
            [
                _FakeCollection("Airframe_Spatial", [datum], role="SPATIAL"),
                _FakeCollection("Airframe_Lights", [light], role="LIGHTS"),
                _FakeCollection("Airframe_Cameras", [eyepoint, camera], role="CAMERAS"),
                _FakeCollection("Airframe_Attachments", [attachment], role="ATTACHMENTS"),
            ]
        )
    )
    ctx = SimpleNamespace(
        scene=SimpleNamespace(unit_settings=SimpleNamespace(scale_length=1.0)),
    )

    from unittest.mock import MagicMock, patch

    with (
        patch("exporters.msfs_cfg_export.bpy", MagicMock(data=bdata)),
        patch("exporters._msfs_cfg_helpers.bpy", MagicMock(data=bdata)),
    ):
        written, warnings = export_msfs_package_configs(
            ctx,  # pyright: ignore[reportArgumentType]
            str(tmp_path),
            "Airframe",
            # pyright: ignore[reportArgumentType]
        )
    assert warnings == []
    assert written == ["flight_model.cfg", "systems.cfg", "cameras.cfg", "attached_objects.cfg"]

    sys_parsed = parse_file(str(tmp_path / "config" / "systems.cfg"))
    assert sys_parsed.lights[0].coords_msfs_rel_ft == pytest.approx((4.0, -1.0, 0.5), abs=1e-3)

    cam_parsed = parse_cameras_file(str(tmp_path / "config" / "cameras.cfg"))
    assert cam_parsed.cameras[0].initial_xyz_m == pytest.approx((0.5, 0.2, 0.3), abs=1e-4)

    att_parsed = parse_attachments_file(str(tmp_path / "config" / "attached_objects.cfg"))
    assert att_parsed.attachments[0].attach_offset_ft == pytest.approx((2.0, 1.0, 0.5), abs=1e-3)


def test_repeated_greenfield_attachment_export_updates_in_place(tmp_path: Path) -> None:
    """Exporting an attachment empty without msfs_section twice updates sim_attachment.0 in-place."""
    socket = _FakeObj("ATTACH_POINT_Gauge", world_pos=(0.0, 0.0, 0.0))
    att_empty = _FakeObj(
        "ATT_Gauge",
        world_pos=(1.0 * FEET_TO_METERS, 2.0 * FEET_TO_METERS, 0.5 * FEET_TO_METERS),
        parent=socket,
        props={
            "msfs_type": "ATTACHMENT",
            "msfs_attach_to_model": "Interior",
            "msfs_attach_to_node": "ATTACH_POINT_Gauge",
            "msfs_attachment_path": "SimAttachments/Gauge/model/Gauge.xml",
            "msfs_alias": "Gauge",
        },
    )
    bdata = SimpleNamespace(
        collections=_FakeCollectionContainer([_FakeCollection("Airframe_Attachments", [att_empty], role="ATTACHMENTS")])
    )
    ctx = SimpleNamespace(
        scene=SimpleNamespace(unit_settings=SimpleNamespace(scale_length=1.0)),
    )

    from unittest.mock import MagicMock, patch

    with (
        patch("exporters.msfs_cfg_export.bpy", MagicMock(data=bdata)),
        patch("exporters._msfs_cfg_helpers.bpy", MagicMock(data=bdata)),
    ):
        # First export synthesizes [sim_attachment.0].
        written_1, warn_1 = export_msfs_package_configs(
            ctx,  # pyright: ignore[reportArgumentType]
            str(tmp_path),
            "Airframe",
            # pyright: ignore[reportArgumentType]
        )
        assert warn_1 == []
        assert written_1 == ["attached_objects.cfg"]

        # Move empty and export a second time into the same package directory.
        att_empty.matrix_world = _TranslationMatrix(3.0 * FEET_TO_METERS, 4.0 * FEET_TO_METERS, 1.5 * FEET_TO_METERS)
        written_2, warn_2 = export_msfs_package_configs(
            ctx,  # pyright: ignore[reportArgumentType]
            str(tmp_path),
            "Airframe",
            # pyright: ignore[reportArgumentType]
        )
    assert warn_2 == []
    assert written_2 == ["attached_objects.cfg"]

    cfg_path = tmp_path / "config" / "attached_objects.cfg"
    cfg_text = cfg_path.read_text(encoding="utf-8")
    assert "[sim_attachment.0]" in cfg_text
    assert "[sim_attachment.1]" not in cfg_text

    parsed = parse_attachments_file(str(cfg_path))
    assert len(parsed.attachments) == 1
    assert parsed.attachments[0].attach_offset_ft == pytest.approx((4.0, 3.0, 1.5), abs=1e-3)
    # Blender custom properties must not be mutated during export.
    assert att_empty.get("msfs_section") is None


def test_attachments_cst_defense_in_depth_deduplicates_empty_section(tmp_path: Path) -> None:
    """Direct serialize_and_save_attachments skips duplicate empty-section candidates."""
    cfg_path = tmp_path / "attached_objects.cfg"
    cfg_path.write_text(
        "[VERSION]\r\nmajor = 1\r\nminor = 0\r\n\r\n"
        "[sim_attachment.0]\r\n"
        'attachment = "SimAttachments/Seat/model/Seat.xml"\r\n'
        'attach_to_model = "Interior"\r\n'
        'attach_to_node = "ATTACH_POINT_Seat"\r\n'
        'alias = "PilotSeat"\r\n',
        encoding="utf-8",
    )
    cfg = parse_attachments_file(str(cfg_path))
    duplicate_candidate = SimAttachmentPoint(
        point_id="",
        section="",
        key="",
        point_type="ATTACHMENT",
        attachment_path="simattachments/seat/model/seat.xml",
        attach_to_model="interior",
        attach_to_node="attach_point_seat",
        alias="pilotseat",
    )
    serialize_and_save_attachments(
        config=cfg,
        new_attachments=[duplicate_candidate],
        target_path=str(cfg_path),
    )
    out_text = cfg_path.read_text(encoding="utf-8")
    assert "[sim_attachment.0]" in out_text
    assert "[sim_attachment.1]" not in out_text
