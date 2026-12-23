"""
Automated Pytest Suite for OmniMesh Multi-Engine Animation Manager.
Verifies Action and NLA track discovery, semantic category tagging,
deterministic GUID generation, and MSFS ModelInfo XML block synthesis.
"""

from __future__ import annotations
from typing import TYPE_CHECKING as _TC, Any as _Any

if _TC:
    _MockBase: type[_Any] = object
else:
    _MockBase = object

from typing import Any
from unittest.mock import MagicMock


from core import animation_manager as am_mod
from core.animation_manager import (
    build_msfs_animation_xml_block,
    scan_asset_animations,
    tag_action_category,
)
from tests.conftest import mock_bpy_data


# =============================================================================
# ACTION DISCOVERY & TAGGING TESTS
# =============================================================================


class MockAction(_MockBase):
    def __init__(self, name: str, frame_range: tuple[float, float] = (0.0, 120.0)):
        self.name = name
        self.frame_range = frame_range
        self.custom_props: dict[str, Any] = {}

    def __setitem__(self, key: str, value: Any):
        self.custom_props[key] = value

    def __getitem__(self, key: str):
        return self.custom_props[key]

    def __contains__(self, key: str) -> bool:
        return key in self.custom_props

    def get(self, key: str, default: Any = None):
        return self.custom_props.get(key, default)


def test_scan_asset_animations_active_action_and_nla():
    """Verify scanning captures both active actions and NLA track strips."""
    from core import animation_manager as am_mod
    from tests.conftest import mock_bpy_data

    gear_act = MockAction("Gear_Retract", (0.0, 200.0))
    rudder_act = MockAction("Rudder_Deflection", (0.0, 50.0))

    armature = MagicMock()
    armature.name = "Aircraft_Armature"
    armature.animation_data.action = gear_act

    strip = MagicMock()
    strip.action = rudder_act
    track = MagicMock()
    track.strips = [strip]
    armature.animation_data.nla_tracks = [track]

    root_coll = MagicMock()
    root_coll.all_objects = [armature]

    blend_data = MagicMock()
    blend_data.collections.get.return_value = root_coll

    with mock_bpy_data(blend_data, am_mod):
        actions = scan_asset_animations("Aircraft")

    assert len(actions) == 2
    act_names = [a["name"] for a in actions]
    assert "Gear_Retract" in act_names
    assert "Rudder_Deflection" in act_names

    gear_info = next(a for a in actions if a["name"] == "Gear_Retract")
    assert gear_info["start_frame"] == 0
    assert gear_info["end_frame"] == 200
    assert gear_info["length"] == 200
    assert len(gear_info["guid"]) > 0


def test_tag_action_category():
    """Verify tag_action_category updates semantic category and deterministic GUID."""
    from core import animation_manager as am_mod
    from tests.conftest import mock_bpy_data

    mock_act = MockAction("Elevator_Trim")
    blend_data = MagicMock()
    blend_data.actions.get.side_effect = lambda name: mock_act if name == "Elevator_Trim" else None

    with mock_bpy_data(blend_data, am_mod):
        success = tag_action_category("Elevator_Trim", "FLIGHT_CONTROL")
        assert success is True
        assert mock_act["_omnimesh_category"] == "FLIGHT_CONTROL"
        assert "_omnimesh_guid" in mock_act
        guid1 = mock_act["_omnimesh_guid"]

        # Assign custom GUID
        success_custom = tag_action_category(
            "Elevator_Trim",
            "FLIGHT_CONTROL",
            custom_guid="11111111-2222-3333-4444-555555555555",
        )
        assert success_custom is True
        assert mock_act["_omnimesh_guid"] == "11111111-2222-3333-4444-555555555555"
        assert mock_act["_omnimesh_guid"] != guid1


def test_scan_and_tag_with_patched_bpy_data():
    """Verify scan_asset_animations and tag_action_category read from patched bpy.data."""
    flap_act = MockAction("Flap_Deploy", (0.0, 90.0))
    armature = MagicMock()
    armature.name = "Wing_Armature"
    armature.animation_data.action = flap_act
    armature.animation_data.nla_tracks = []

    root_coll = MagicMock()
    root_coll.all_objects = [armature]

    injected_blend_data = MagicMock()
    injected_blend_data.collections.get.side_effect = lambda name: root_coll if name == "Aircraft" else None
    injected_blend_data.actions.get.side_effect = lambda name: flap_act if name == "Flap_Deploy" else None

    from unittest.mock import patch
    from core import animation_manager as am_mod

    with patch.object(am_mod, "bpy", MagicMock(data=injected_blend_data)):
        actions = scan_asset_animations("Aircraft")
        assert len(actions) == 1
        assert actions[0]["name"] == "Flap_Deploy"
        assert actions[0]["length"] == 90

        tagged = tag_action_category("Flap_Deploy", "FLIGHT_CONTROL")
        assert tagged is True
        assert flap_act["_omnimesh_category"] == "FLIGHT_CONTROL"
        assert tag_action_category("Missing_Action", "CUSTOM") is False


# =============================================================================
# MSFS MODELINFO XML GENERATION TESTS
# =============================================================================


def test_build_msfs_animation_xml_block():
    """Verify generation of compliant MSFS <Animation> and <PartInfo> XML structures."""
    actions = [
        {
            "name": "Landing_Gear_Deploy",
            "sanitized_name": "Landing_Gear_Deploy",
            "guid": "abcdef01-2345-6789-abcd-ef0123456789",
            "length": 150,
            "category": "LANDING_GEAR",
        },
        {
            "name": "Cockpit_Door_Open",
            "sanitized_name": "Cockpit_Door_Open",
            "guid": "12345678-abcd-ef01-2345-6789abcdef01",
            "length": 60,
            "category": "DOOR",
        },
    ]

    anim_xml, part_xml = build_msfs_animation_xml_block(actions)

    # <Animation> block validation
    assert "<Animation>" in anim_xml
    assert "</Animation>" in anim_xml
    assert 'name="Landing_Gear_Deploy"' in anim_xml
    assert 'guid="abcdef01-2345-6789-abcd-ef0123456789"' in anim_xml
    assert 'length="150"' in anim_xml
    assert 'type="Sim"' in anim_xml
    assert 'typeParam="AutoPlay"' in anim_xml

    # <PartInfo> block validation
    assert "<PartInfo>" in part_xml
    assert "<Name>Landing_Gear_Deploy</Name>" in part_xml
    assert "<AnimLength>150</AnimLength>" in part_xml
    assert "<Variable>GEAR TOTAL PCT EXTENDED</Variable>" in part_xml
    assert "<Name>Cockpit_Door_Open</Name>" in part_xml
    assert "<Variable>CANOPY OPEN</Variable>" in part_xml


def test_build_msfs_animation_xml_block_escapes_special_chars():
    """Verify XML attribute and element text escaping in generated MSFS ModelInfo XML."""
    actions = [
        {
            "name": 'Gear & <Door> "1"',
            "sanitized_name": 'Gear & <Door> "1"',
            "guid": "guid&'test'",
            "length": 42,
            "category": "DOOR",
        }
    ]
    anim_xml, part_xml = build_msfs_animation_xml_block(actions)
    assert 'name="Gear &amp; &lt;Door&gt; &quot;1&quot;"' in anim_xml
    assert 'guid="guid&amp;&apos;test&apos;"' in anim_xml
    assert '<Name>Gear &amp; &lt;Door&gt; "1"</Name>' in part_xml or "<Name>Gear &amp; &lt;Door&gt;" in part_xml


def test_animation_manager_nonfinite_range_and_deterministic_missing_guid():
    """Verify non-finite frame_range safely coerces length to 1 and missing guid is deterministic."""
    nan_act = MockAction("Weird_Action", (float("nan"), float("inf")))
    armature = MagicMock()
    armature.name = "Hero_Armature"
    armature.animation_data.action = nan_act
    armature.animation_data.nla_tracks = None

    root_coll = MagicMock()
    root_coll.all_objects = [armature]
    blend_data = MagicMock()
    blend_data.collections.get.return_value = root_coll

    with mock_bpy_data(blend_data, am_mod):
        scanned = scan_asset_animations("Hero")
    assert len(scanned) == 1
    assert scanned[0]["start_frame"] == 0
    assert scanned[0]["length"] == 1

    # Missing guid in XML synthesis produces identical output across repeated invocations
    xml_1, _ = build_msfs_animation_xml_block([{"name": "Flaps_Action", "length": 30}])
    xml_2, _ = build_msfs_animation_xml_block([{"name": "Flaps_Action", "length": 30}])
    assert xml_1 == xml_2
    assert 'guid="' in xml_1
