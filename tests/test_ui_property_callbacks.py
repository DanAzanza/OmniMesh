"""Host unit and boundary tests for UI property callbacks in config_properties and pbr_properties."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from core.config_presets import DEFAULT_CONFIG_PRESET_ID, ConfigPresetManager
from core.pbr_presets import PBRExportPresetManager, PBRImportPresetManager
import ui.properties.config_properties as cfg_props
from ui.properties.guards import ExportMapSyncGuard, MapSyncGuard, PresetSyncGuard, StateRestorationGuard
import ui.properties.pbr_properties as pbr_props


class _FakeCollection(list):
    """Minimal RNA CollectionProperty stand-in supporting add() and clear()."""

    def __init__(self, item_cls: type[object]) -> None:
        super().__init__()
        self._item_cls = item_cls

    def add(self) -> object:
        item = self._item_cls()
        self.append(item)
        return item


@dataclass
class _FakeImportItem:
    map_id: str = "custom_map"
    name: str = "New Map"
    priority: int = 10
    suffixes_str: str = "_Custom"
    color_space: str = "Non-Color"
    is_normal_map: bool = False
    normal_format: str = "OPENGL"
    is_packed: bool = False
    target_rgb: str = "Base Color"
    invert_rgb: bool = False
    target_a: str = "NONE"
    invert_a: bool = False
    target_r: str = "Ambient Occlusion"
    invert_r: bool = False
    target_g: str = "Roughness"
    invert_g: bool = False
    target_b: str = "Metallic"
    invert_b: bool = False


@dataclass
class _FakeExportItem:
    map_id: str = "custom_map"
    name: str = "New Map"
    export: bool = True
    export_suffix: str = "_Custom"
    color_space: str = "Non-Color"
    is_normal_map: bool = False
    normal_format: str = "OPENGL"
    is_packed: bool = False
    target_rgb: str = "Base Color"
    invert_rgb: bool = False
    target_a: str = "NONE"
    invert_a: bool = False
    target_r: str = "Ambient Occlusion"
    invert_r: bool = False
    target_g: str = "Roughness"
    invert_g: bool = False
    target_b: str = "Metallic"
    invert_b: bool = False


class _ValidatingExportItem(_FakeExportItem):
    """Raises ValueError on invalid Enum assignments to exercise property setter fallbacks."""

    def __setattr__(self, key: str, value: object) -> None:
        if key in {"target_a", "target_r", "target_g", "target_b"} and value == "INVALID_ENUM":
            raise ValueError("Invalid enum value")
        super().__setattr__(key, value)


@dataclass
class _FakeConfigSettings:
    config_preset: str = ""
    include_spatial: bool = True
    include_lights: bool = True
    include_cameras: bool = True
    include_exits: bool = True
    include_engines: bool = True
    include_interactions: bool = True


@dataclass
class _FakePBRProps:
    pbr_import_preset: str = "standard_pbr_split"
    pbr_export_preset: str = "unreal_engine_5"
    pbr_preset: str = "unreal_engine_5"
    pbr_active_maps: _FakeCollection = field(default_factory=lambda: _FakeCollection(_FakeImportItem))
    pbr_active_maps_preset_id: str = ""
    pbr_active_map_index: int = 0
    pbr_export_active_maps: _FakeCollection = field(default_factory=lambda: _FakeCollection(_FakeExportItem))
    pbr_export_active_maps_preset_id: str = ""
    pbr_export_active_map_index: int = 0


def test_config_preset_items_sorted_and_empty_fallback() -> None:
    """Verify get_config_preset_items returns sorted tuples and falls back cleanly on empty registry."""
    fake_presets = {
        "zeta": {"name": "Zeta Craft"},
        "alpha": {"name": "Alpha Craft"},
    }
    with patch.object(ConfigPresetManager, "load_presets", return_value=fake_presets):
        items = cfg_props.get_config_preset_items(None, None)
    assert items == [("alpha", "Alpha Craft", "Alpha Craft"), ("zeta", "Zeta Craft", "Zeta Craft")]

    with patch.object(ConfigPresetManager, "load_presets", return_value={}):
        fallback = cfg_props.get_config_preset_items(None, None)
    assert fallback == [(DEFAULT_CONFIG_PRESET_ID, "General Aviation", "General Aviation")]


def test_on_config_preset_updated_guards_and_hydration() -> None:
    """Verify guard early returns, default ID fallback, and boolean hydration in on_config_preset_updated."""
    settings = _FakeConfigSettings(config_preset="")
    preset_payload = {
        "include_spatial": False,
        "include_lights": True,
        "include_cameras": False,
        "include_exits": True,
        "include_engines": False,
        "include_interactions": False,
    }

    with (
        StateRestorationGuard(),
        patch.object(ConfigPresetManager, "get_preset") as mock_get,
    ):
        cfg_props.on_config_preset_updated(settings, None)
        mock_get.assert_not_called()

    with (
        PresetSyncGuard(),
        patch.object(ConfigPresetManager, "get_preset") as mock_get,
    ):
        cfg_props.on_config_preset_updated(settings, None)
        mock_get.assert_not_called()

    with patch.object(ConfigPresetManager, "get_preset", return_value=preset_payload) as mock_get:
        cfg_props.on_config_preset_updated(settings, None)

    mock_get.assert_called_once_with(DEFAULT_CONFIG_PRESET_ID)
    assert settings.include_spatial is False
    assert settings.include_lights is True
    assert settings.include_cameras is False
    assert settings.include_exits is True
    assert settings.include_engines is False
    assert settings.include_interactions is False


def test_on_config_category_updated_guards_builtin_custom_and_error_resilience() -> None:
    """Verify custom config auto-save skips guards/built-ins, writes custom changes, and swallows OSError."""
    settings = _FakeConfigSettings(config_preset="custom_jet", include_lights=False)

    with (
        StateRestorationGuard(),
        patch.object(ConfigPresetManager, "is_builtin") as mock_builtin,
    ):
        cfg_props.on_config_category_updated(settings, None)
        mock_builtin.assert_not_called()

    with (
        patch.object(ConfigPresetManager, "is_builtin", return_value=True),
        patch.object(ConfigPresetManager, "save_custom_preset") as mock_save,
    ):
        cfg_props.on_config_category_updated(settings, None)
        mock_save.assert_not_called()

    saved_calls: list[tuple[dict[str, object], str | None]] = []

    def _capture_save(pdata: dict[str, object], custom_id: str | None = None) -> str:
        saved_calls.append((pdata, custom_id))
        return custom_id or "custom_jet"

    with (
        patch.object(ConfigPresetManager, "is_builtin", return_value=False),
        patch.object(ConfigPresetManager, "get_preset", return_value={"name": "Custom Jet"}),
        patch.object(ConfigPresetManager, "save_custom_preset", side_effect=_capture_save),
    ):
        cfg_props.on_config_category_updated(settings, None)

    assert len(saved_calls) == 1
    assert saved_calls[0][1] == "custom_jet"
    assert saved_calls[0][0]["include_lights"] is False

    # OSError during auto-save must be logged safely without propagating
    with (
        patch.object(ConfigPresetManager, "is_builtin", return_value=False),
        patch.object(ConfigPresetManager, "get_preset", return_value={"name": "Custom Jet"}),
        patch.object(ConfigPresetManager, "save_custom_preset", side_effect=OSError("disk full")),
    ):
        cfg_props.on_config_category_updated(settings, None)

    cfg_props.register()
    cfg_props.unregister()


def test_map_update_callbacks_respect_guards_and_missing_context() -> None:
    """Verify import/export map update callbacks exit cleanly under guards or missing scene props."""
    with MapSyncGuard(), patch.object(pbr_props, "sync_maps_to_preset") as mock_sync:
        pbr_props.on_map_item_updated(None, SimpleNamespace(scene=SimpleNamespace(lod_tool=object())))
        mock_sync.assert_not_called()

    with ExportMapSyncGuard(), patch.object(pbr_props, "sync_export_maps_to_preset") as mock_exp_sync:
        pbr_props.on_export_map_item_updated(None, SimpleNamespace(scene=SimpleNamespace(lod_tool=object())))
        mock_exp_sync.assert_not_called()

    with StateRestorationGuard(), patch.object(pbr_props, "sync_maps_to_preset") as mock_sync:
        pbr_props.on_map_item_updated(None, SimpleNamespace(scene=SimpleNamespace(lod_tool=object())))
        mock_sync.assert_not_called()

    with patch.object(pbr_props, "sync_maps_to_preset") as mock_sync:
        pbr_props.on_map_item_updated(None, None)
        pbr_props.on_map_item_updated(None, SimpleNamespace(scene=SimpleNamespace(lod_tool=None)))
        mock_sync.assert_not_called()

        props = _FakePBRProps()
        pbr_props.on_map_item_updated(None, SimpleNamespace(scene=SimpleNamespace(lod_tool=props)))
        mock_sync.assert_called_once_with(props)

    with patch.object(pbr_props, "sync_export_maps_to_preset") as mock_exp_sync:
        pbr_props.on_export_map_item_updated(None, None)
        mock_exp_sync.assert_not_called()

        props = _FakePBRProps()
        pbr_props.on_export_map_item_updated(None, SimpleNamespace(scene=SimpleNamespace(lod_tool=props)))
        mock_exp_sync.assert_called_once_with(props)


def test_sync_maps_from_preset_populates_unpacked_packed_and_normal_variants() -> None:
    """Verify sync_maps_from_preset handles missing collection attr, RGB+A, packed, and index clamping."""
    pbr_props.sync_maps_from_preset(SimpleNamespace(), {"maps": []})

    props = _FakePBRProps(pbr_active_map_index=99)
    preset = {
        "id": "custom_import",
        "maps": [
            {
                "id": "albedo",
                "name": "Albedo",
                "priority": 100,
                "suffixes": ["_BC", "_Albedo"],
                "color_space": "sRGB",
                "channels": {
                    "rgb": {"target": "Base Color", "invert": False},
                    "a": {"target": "Alpha", "invert": True},
                },
            },
            {
                "id": "norm_map",
                "name": "Normal",
                "priority": 80,
                "suffixes": "_N",
                "normal_format": "BAD_FMT",
                "channels": {"rgb": {"target": "Normal", "invert": False}},
            },
            {
                "id": "orm",
                "name": "ORM",
                "priority": 50,
                "suffixes": ["_ORM"],
                "channels": {
                    "r": {"target": "Ambient Occlusion", "invert": False},
                    "g": {"target": "Roughness", "invert": True},
                    "b": "malformed_non_dict",
                },
            },
        ],
    }

    pbr_props.sync_maps_from_preset(props, preset)

    assert props.pbr_active_maps_preset_id == "custom_import"
    assert props.pbr_active_map_index == 0
    assert len(props.pbr_active_maps) == 3

    albedo, normal_item, orm = props.pbr_active_maps
    assert albedo.suffixes_str == "_BC, _Albedo"
    assert albedo.is_packed is False
    assert albedo.target_a == "Alpha"
    assert albedo.invert_a is True

    assert normal_item.is_normal_map is True
    assert normal_item.normal_format == "OPENGL"
    assert normal_item.target_a == "NONE"

    assert orm.is_packed is True
    assert orm.target_r == "Ambient Occlusion"
    assert orm.invert_g is True
    assert orm.target_b == "NONE"


def test_sync_maps_to_preset_cow_duplication_and_fallbacks() -> None:
    """Verify sync_maps_to_preset performs Copy-on-Write on built-ins and serializes empty fallbacks."""
    props = _FakePBRProps(pbr_import_preset="builtin_std")
    item_empty = _FakeImportItem(
        map_id="diff",
        suffixes_str=" , ",
        is_packed=False,
        target_rgb="NONE",
        target_a="Alpha",
        invert_a=True,
    )
    item_packed = _FakeImportItem(
        map_id="norm_packed",
        is_normal_map=True,
        normal_format="DIRECTX",
        is_packed=True,
        target_r="Ambient Occlusion",
        target_g="Roughness",
        target_b="NONE",
        target_a="NONE",
    )
    props.pbr_active_maps.extend([item_empty, item_packed])

    with MapSyncGuard(), patch.object(PBRImportPresetManager, "save_custom_preset") as mock_save:
        pbr_props.sync_maps_to_preset(props)
        mock_save.assert_not_called()

    saved: list[tuple[dict[str, Any], str | None]] = []
    with (
        patch.object(PBRImportPresetManager, "is_builtin", return_value=True),
        patch.object(PBRImportPresetManager, "duplicate_preset", return_value="builtin_std_custom") as mock_dup,
        patch.object(PBRImportPresetManager, "get_preset", return_value={"name": "Custom", "maps": []}),
        patch.object(
            PBRImportPresetManager,
            "save_custom_preset",
            side_effect=lambda data, custom_id=None: saved.append((data, custom_id)) or "builtin_std_custom",
        ),
    ):
        pbr_props.sync_maps_to_preset(props)

    mock_dup.assert_called_once_with("builtin_std")
    assert props.pbr_import_preset == "builtin_std_custom"
    assert saved[0][1] == "builtin_std_custom"
    maps_out = saved[0][0]["maps"]
    assert isinstance(maps_out, list) and len(maps_out) == 2
    assert maps_out[0]["suffixes"] == ["_diff"]
    # target_rgb == NONE and target_a == Alpha -> channels["a"] present, no synthetic Base Color
    assert maps_out[0]["channels"] == {"a": {"target": "Alpha", "invert": True}}
    assert maps_out[1]["normal_format"] == "DIRECTX"
    assert maps_out[1]["channels"]["r"]["default"] == 1.0
    assert maps_out[1]["channels"]["g"]["default"] == 0.0

    # When both RGB and Alpha are NONE, fallback creates Base Color channel
    props_fallback = _FakePBRProps(pbr_import_preset="custom_id")
    props_fallback.pbr_active_maps.append(_FakeImportItem(map_id="empty", is_packed=False, target_rgb="NONE"))
    saved_fallback: list[dict[str, Any]] = []
    with (
        patch.object(PBRImportPresetManager, "is_builtin", return_value=False),
        patch.object(PBRImportPresetManager, "get_preset", return_value={"name": "C", "maps": []}),
        patch.object(
            PBRImportPresetManager,
            "save_custom_preset",
            side_effect=lambda data, custom_id=None: saved_fallback.append(data) or "custom_id",
        ),
    ):
        pbr_props.sync_maps_to_preset(props_fallback)
    assert saved_fallback[0]["maps"][0]["channels"] == {"rgb": {"target": "Base Color", "invert": False}}


def test_sync_export_maps_from_and_to_preset_roundtrip_and_invalid_enum_fallback() -> None:
    """Verify export map sync handles invalid enum fallbacks, packed channels, and CoW duplication."""
    pbr_props.sync_export_maps_from_preset(SimpleNamespace(), {"maps": []})

    props = _FakePBRProps(
        pbr_export_preset="ue5_builtin",
        pbr_export_active_maps=_FakeCollection(_ValidatingExportItem),
        pbr_export_active_map_index=5,
    )
    export_preset = {
        "id": "ue5_builtin",
        "maps": [
            {
                "id": "base",
                "name": "Base Color",
                "export": True,
                "export_suffix": "_D",
                "color_space": "sRGB",
                "channels": {
                    "rgb": {"target": "Base Color", "invert": False},
                    "a": {"target": "INVALID_ENUM", "invert": False},
                },
            },
            {
                "id": "bump_normal",
                "name": "Normal",
                "normal_format": "DIRECTX",
                "channels": {"rgb": {"target": "Normal", "invert": False}},
            },
            {
                "id": "maskmap",
                "name": "Mask",
                "channels": {
                    "r": {"target": "INVALID_ENUM", "invert": False},
                    "g": "malformed",
                },
            },
        ],
    }

    pbr_props.sync_export_maps_from_preset(props, export_preset)

    assert props.pbr_export_active_maps_preset_id == "ue5_builtin"
    assert props.pbr_export_active_map_index == 0
    assert len(props.pbr_export_active_maps) == 3

    base_item, norm_item, mask_item = props.pbr_export_active_maps
    assert base_item.target_a == "NONE"
    assert norm_item.is_normal_map is True
    assert norm_item.normal_format == "DIRECTX"
    assert norm_item.target_a == "NONE"
    assert mask_item.is_packed is True
    assert mask_item.target_r == "NONE"
    assert mask_item.target_g == "NONE"

    with ExportMapSyncGuard(), patch.object(PBRExportPresetManager, "save_custom_preset") as mock_save:
        pbr_props.sync_export_maps_to_preset(props)
        mock_save.assert_not_called()

    # Replace first item with empty suffix & empty channels to test defaults on serialization
    props.pbr_export_active_maps.clear()
    props.pbr_export_active_maps.append(
        _FakeExportItem(map_id="albedo", export_suffix="  ", is_packed=False, target_rgb="NONE", target_a="NONE")
    )
    props.pbr_export_active_maps.append(
        _FakeExportItem(
            map_id="normal",
            export_suffix="_N",
            is_normal_map=True,
            normal_format="DIRECTX",
            is_packed=True,
            target_r="Ambient Occlusion",
            target_g="NONE",
            target_b="NONE",
        )
    )

    saved_exp: list[tuple[dict[str, Any], str | None]] = []
    with (
        patch.object(PBRExportPresetManager, "is_builtin", return_value=True),
        patch.object(PBRExportPresetManager, "duplicate_preset", return_value="ue5_custom"),
        patch.object(PBRExportPresetManager, "set_last_active_preset") as mock_last,
        patch.object(PBRExportPresetManager, "get_preset", return_value={"name": "UE5 Custom", "maps": []}),
        patch.object(
            PBRExportPresetManager,
            "save_custom_preset",
            side_effect=lambda data, custom_id=None: saved_exp.append((data, custom_id)) or "ue5_custom",
        ),
    ):
        pbr_props.sync_export_maps_to_preset(props)

    mock_last.assert_called_once_with("ue5_custom")
    assert props.pbr_export_preset == "ue5_custom"
    assert props.pbr_preset == "ue5_custom"
    out_maps = saved_exp[0][0]["maps"]
    assert out_maps[0]["export_suffix"] == "_albedo"
    assert out_maps[0]["channels"] == {"rgb": {"target": "Base Color", "invert": False}}
    assert out_maps[1]["normal_format"] == "DIRECTX"
    assert out_maps[1]["channels"]["r"]["default"] == 1.0
