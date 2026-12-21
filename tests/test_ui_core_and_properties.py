"""Wave 6A hardening tests for core UI helpers, lists, panels, callbacks, and property schemas."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, get_type_hints
from unittest.mock import MagicMock, patch

from core.lod_presets import DEFAULT_LOD_PRESET_ID
from ui import lists, panel_helpers, rna_helpers, utils
from ui.properties import (
    LODLevelItem,
    LODPresetTierItem,
    LODToolSettings,
    OMNIMESH_InteractionSettings,
    OMNIMESH_MSFSConfigSettings,
    OMNIMESH_MaterialPresetSettings,
    PBRExportMapItem,
    PBRMapItem,
    callbacks,
    guards,
)
from ui.properties.pbr_properties import sync_maps_from_preset


class _SplitRecorder:
    def __init__(self, kind: str = "root") -> None:
        self.kind = kind
        self.calls: list[tuple[str, tuple[object, ...]]] = []
        self.children: list[_SplitRecorder] = []

    def row(self, align: bool = False) -> _SplitRecorder:
        _ = align
        child = _SplitRecorder("row")
        self.children.append(child)
        return child

    def split(self, factor: float = 0.5, align: bool = False) -> _SplitRecorder:
        _ = (factor, align)
        child = _SplitRecorder("split")
        self.children.append(child)
        self.calls.append(("split", (factor,)))
        return child

    def label(self, text: str = "", icon: str = "") -> None:
        self.calls.append(("label", (text, icon)))

    def prop(self, owner: object, attr: str, **kwargs: object) -> None:
        _ = (owner, kwargs)
        self.calls.append(("prop", (attr,)))


@dataclass
class _FakeCol:
    name: str
    objects: list[Any] = field(default_factory=list)
    children: dict[str, Any] = field(default_factory=dict)
    props: dict[str, Any] = field(default_factory=dict)

    def get(self, key: str, default: Any = None) -> Any:
        return self.props.get(key, default)


@dataclass
class _FakeObj:
    name: str
    type: str = "MESH"
    data: Any = None
    users_collection: list[Any] = field(default_factory=list)
    props: dict[str, Any] = field(default_factory=dict)

    def get(self, key: str, default: Any = None) -> Any:
        return self.props.get(key, default)


# ---------------------------------------------------------------------------
# ui/rna_helpers.py
# ---------------------------------------------------------------------------


def test_rna_helpers_resolve_names_and_register_classes() -> None:
    class FakePanel:
        bl_idname = "OMNIMESH_PT_custom"

    class FakeOp:
        bl_idname = "omnimesh.my_op"

    assert rna_helpers._resolve_rna_type_names(FakePanel) == ("FakePanel", "OMNIMESH_PT_custom")
    assert rna_helpers._resolve_rna_type_names(FakeOp) == ("FakeOp", "OMNIMESH_OT_my_op")

    fake_bpy = MagicMock()
    stale_panel = MagicMock(is_registered=True)
    fake_bpy.types.OMNIMESH_PT_custom = stale_panel
    fake_bpy.types.FakePanel = None
    rna_helpers.register_classes(fake_bpy, (FakePanel,))
    fake_bpy.utils.unregister_class.assert_called_once_with(stale_panel)
    fake_bpy.utils.register_class.assert_called_once_with(FakePanel)


def test_rna_helpers_assign_or_defer_enum_and_role_collection_fallback() -> None:
    deferred: list[Any] = []
    fake_bpy = MagicMock()
    fake_bpy.app.timers.register.side_effect = lambda fn, first_interval=0.0: deferred.append(fn)

    attempts = 0

    def flaky_assign() -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise TypeError("stale enum")

    rna_helpers.assign_or_defer_enum(fake_bpy, flaky_assign, label="test_enum")
    assert len(deferred) == 1
    deferred[0]()
    assert attempts == 2

    # Fallback when scene is None must not crash; unlinked existing collections get linked
    existing_cfg = MagicMock()
    existing_cfg.name = "Hero_Config"
    existing_cfg.children = {}
    role_col = MagicMock()
    role_col.name = "Hero_Spatial"
    role_col.__setitem__ = MagicMock()
    root_col = MagicMock()
    root_col.name = "Hero"
    root_col.children = MagicMock()
    root_col.children.__contains__ = lambda self, k: False

    col_store: dict[str, Any] = {"Hero": root_col, "Hero_Config": existing_cfg, "Hero_Spatial": role_col}
    fake_bpy_col = MagicMock()
    fake_bpy_col.data.collections.get.side_effect = col_store.get
    fake_bpy_col.data.collections.__getitem__.side_effect = col_store.__getitem__
    fake_bpy_col.data.collections.__iter__.return_value = iter(())
    fake_bpy_col.data.collections.__contains__.side_effect = lambda k: k in col_store
    ctx = MagicMock()
    ctx.scene = None

    with patch("ui.utils.get_or_create_engine_import_collection", side_effect=RuntimeError("boom")):
        res = rna_helpers.get_or_create_config_role_collection(
            fake_bpy_col, ctx, role="SPATIAL", suffix="Spatial", asset_name="Hero"
        )
    assert res is role_col


# ---------------------------------------------------------------------------
# ui/utils.py
# ---------------------------------------------------------------------------


def test_utils_is_object_valid_and_quad_triangle_count_and_dedup() -> None:
    assert utils.is_object_valid(42) is False
    assert utils.is_object_valid(object()) is False
    assert utils.is_object_valid(None) is False
    assert utils.is_object_valid(_FakeObj("Hero")) is True

    # Quad mesh: 4 polygons, 16 loops -> 16 - 2*4 = 8 triangles (NOT 4!)
    quad_mesh = MagicMock()
    quad_mesh.loops = [0] * 16
    quad_mesh.polygons = [0] * 4
    hero_obj = _FakeObj("Hero_LOD0", data=quad_mesh)
    col = _FakeCol("Hero_LOD0", objects=[hero_obj])
    col_map = {"Hero_LOD0": col}
    obj_map = {"Hero_LOD0": hero_obj}

    fake_bpy = MagicMock()
    fake_bpy.data.collections.get.side_effect = col_map.get
    fake_bpy.data.objects.get.side_effect = obj_map.get
    ctx = MagicMock()
    ctx.scene.collection = _FakeCol("Scene")
    ctx.scene.lod_tool.active_asset = ""
    ctx.scene.lod_tool.export_base_name = ""
    ctx.active_object = _FakeObj("Hero_LOD1")
    ctx.selected_objects = [_FakeObj("Hero_LOD1"), _FakeObj("Hero_LOD2")]

    with patch("ui.utils.bpy", fake_bpy):
        lods = utils.get_asset_existing_lods(ctx, "Hero")
        assert lods[0]["actual_tris"] == 8

        # Dedup when Hero_LOD1 and Hero_LOD2 both resolve to Hero_LOD0
        col_map.clear()
        resolved = utils.get_lod0_mesh_objects(ctx, base_name="Hero")
        assert resolved == [hero_obj]

        # Empty scene appends NONE enum entry
        fake_bpy.data.collections.__iter__.return_value = iter(())
        ctx.scene.collection.children = {}
        items = utils.get_asset_enum_items(None, ctx)
        assert any(it[0] == "NONE" for it in items)

    # resolve_blend_data prefers context.blend_data
    ctx.blend_data = "explicit_bdata"
    assert utils.resolve_blend_data(ctx) == "explicit_bdata"
    utils.invalidate_asset_cache()
    assert utils._CACHED_ASSET_ITEMS == []


# ---------------------------------------------------------------------------
# ui/lists.py
# ---------------------------------------------------------------------------


def test_uilists_chain_splits_properly() -> None:
    exp_item = MagicMock(name="ORM", is_normal_map=False, is_packed=True, color_space="Non-Color", export_suffix="_ORM")
    exp_item.name = "ORM"
    root = _SplitRecorder()
    ul_exp = object.__new__(lists.OMNIMESH_UL_export_preset_maps)
    ul_exp.layout_type = "DEFAULT"
    ul_exp.draw_item(None, root, None, exp_item, 0, None, "")
    row = root.children[0]
    assert len(row.children) == 1  # single outer split on row, chained inside
    split1 = row.children[0]
    assert len(split1.children) == 1  # split2 chained off split1
    assert any(c[0] == "prop" and c[1][0] == "export" for c in split1.calls)

    tier_item = MagicMock(screen_size_pct=50.0, target_tris_pct=40.0)
    tier_item.name = "LOD1"
    root2 = _SplitRecorder()
    ul_tier = object.__new__(lists.OMNIMESH_UL_preset_tiers)
    ul_tier.layout_type = "DEFAULT"
    ul_tier.draw_item(None, root2, None, tier_item, 0, None, "", index=1)
    t_row = root2.children[0]
    assert len(t_row.children) == 1
    assert len(t_row.children[0].children) == 1


# ---------------------------------------------------------------------------
# ui/properties/* & callbacks.py & panel_helpers.py
# ---------------------------------------------------------------------------


def test_property_group_type_hints_and_last_pbr_import_summary() -> None:
    for cls in (
        LODLevelItem,
        LODPresetTierItem,
        PBRMapItem,
        PBRExportMapItem,
        OMNIMESH_MSFSConfigSettings,
        OMNIMESH_InteractionSettings,
        OMNIMESH_MaterialPresetSettings,
        LODToolSettings,
    ):
        hints = get_type_hints(cls)
        assert len(hints) > 0
    assert "last_pbr_import_summary" in get_type_hints(LODToolSettings)


def test_callbacks_fresh_install_default_lod_and_guards() -> None:
    class _FakeColl(list[Any]):
        def clear(self) -> None:
            super().clear()

        def add(self) -> MagicMock:
            it = MagicMock()
            self.append(it)
            return it

    props = MagicMock()
    props.is_state_restored = False
    props.pbr_active_maps = _FakeColl()
    props.pbr_active_map_index = 0
    props.pbr_export_active_maps = _FakeColl()
    props.pbr_export_active_map_index = 0
    props.pbr_export_preset = "unreal_engine_5"
    props.pbr_import_preset = "unreal_engine_5"
    props.lod_preset = DEFAULT_LOD_PRESET_ID
    scene = MagicMock()
    scene.lod_tool = props
    fake_bpy = MagicMock()
    fake_bpy.data.scenes = [scene]

    callbacks._ASSET_LOD_STATE_CACHE["OldAsset"] = [{"name": "LOD0"}]
    with (
        patch("ui.properties.callbacks.bpy", fake_bpy),
        patch("ui.properties.callbacks.LODPresetManager.get_last_active_preset", return_value=None),
        patch("ui.properties.callbacks.PBRImportPresetManager.get_last_active_preset", return_value=None),
        patch("ui.properties.callbacks.PBRExportPresetManager.get_last_active_preset", return_value=None),
        patch(
            "ui.properties.callbacks.get_pipeline_state",
            return_value={"pbr_import_path_mode": "ABSOLUTE", "pbr_import_preserve_existing": False},
        ),
    ):
        callbacks.restore_preset_state_on_load(dummy="blend_loaded")

    assert props.lod_preset == DEFAULT_LOD_PRESET_ID
    assert props.pbr_import_path_mode == "ABSOLUTE"
    assert props.pbr_import_preserve_existing is False
    assert props.is_state_restored is True
    assert callbacks._ASSET_LOD_STATE_CACHE == {}

    # Guarded on_active_asset_updated must be a no-op during StateRestorationGuard
    with guards.StateRestorationGuard(), patch("ui.properties.callbacks.project_preset_tiers") as mock_proj:
        callbacks.on_active_asset_updated(props, MagicMock())
        mock_proj.assert_not_called()


def test_sync_maps_from_preset_survives_invalid_enum_values() -> None:
    created: list[Any] = []

    class _StrictItem:
        def __init__(self) -> None:
            self.map_id = ""
            self.name = ""
            self.priority = 10
            self.suffixes_str = ""
            self._color_space = "Non-Color"
            self.is_normal_map = False
            self.normal_format = "OPENGL"
            self.is_packed = False
            self._target_rgb = "Base Color"
            self.invert_rgb = False
            self._target_a = "NONE"
            self.invert_a = False

        @property
        def color_space(self) -> str:
            return self._color_space

        @color_space.setter
        def color_space(self, val: str) -> None:
            if val not in ("sRGB", "Non-Color"):
                raise TypeError(f"invalid enum {val}")
            self._color_space = val

        @property
        def target_rgb(self) -> str:
            return self._target_rgb

        @target_rgb.setter
        def target_rgb(self, val: str) -> None:
            if val != "Base Color":
                raise TypeError(f"invalid enum {val}")
            self._target_rgb = val

        @property
        def target_a(self) -> str:
            return self._target_a

        @target_a.setter
        def target_a(self, val: str) -> None:
            if val != "NONE":
                raise TypeError(f"invalid enum {val}")
            self._target_a = val

    class _Coll(list[Any]):
        def clear(self) -> None:
            super().clear()

        def add(self) -> _StrictItem:
            it = _StrictItem()
            created.append(it)
            self.append(it)
            return it

    props = MagicMock()
    props.pbr_active_maps = _Coll()
    props.pbr_active_map_index = 0
    bad_preset = {
        "id": "broken",
        "maps": [
            {
                "id": "albedo",
                "color_space": "BAD_SPACE",
                "channels": {"rgb": {"target": "BOGUS"}, "a": {"target": "BOGUS_A"}},
            }
        ],
    }
    sync_maps_from_preset(props, bad_preset)
    assert created[0].color_space == "Non-Color"
    assert created[0].target_rgb == "Base Color"
    assert created[0].target_a == "NONE"


def test_panel_helpers_vehicle_operator_ids_are_well_formed() -> None:
    op_ids = [op[0] for _title, _icon, rows in panel_helpers._VEHICLE_HELPER_SECTIONS for pair in rows for op in pair]
    assert len(op_ids) == 16
    assert all(oid.startswith("omnimesh.") for oid in op_ids)
