"""Unit tests for the flat Target Scope header, 4-row LOD cards, LOD popover, UIList, and solo operator."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import ui.lists as lists_mod
import ui.lod_ops as lod_ops_mod
import ui.panel as panel_mod
import ui.popover_presets as popover_presets_mod
import ui.popovers as popovers_mod


class _LayoutNode:
    """Minimal recording layout stub that preserves nesting, enabled flags, labels, props, and operators."""

    def __init__(self, kind: str = "root") -> None:
        self.kind = kind
        self.enabled = True
        self.alignment = "EXPAND"
        self.use_property_split = False
        self.use_property_decorate = True
        self.scale_y = 1.0
        self.calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []
        self.children: list[_LayoutNode] = []

    def _spawn(self, kind: str) -> _LayoutNode:
        child = _LayoutNode(kind)
        self.children.append(child)
        return child

    def box(self) -> _LayoutNode:
        return self._spawn("box")

    def row(self, *args: Any, **kwargs: Any) -> _LayoutNode:
        _ = (args, kwargs)
        return self._spawn("row")

    def column(self, *args: Any, **kwargs: Any) -> _LayoutNode:
        _ = (args, kwargs)
        return self._spawn("column")

    def split(self, *args: Any, **kwargs: Any) -> _LayoutNode:
        self.calls.append(("split", args, kwargs))
        return self._spawn("split")

    def grid_flow(self, *args: Any, **kwargs: Any) -> _LayoutNode:
        _ = (args, kwargs)
        return self._spawn("grid_flow")

    def label(self, *args: Any, **kwargs: Any) -> None:
        self.calls.append(("label", args, kwargs))

    def prop(self, *args: Any, **kwargs: Any) -> None:
        self.calls.append(("prop", args, kwargs))

    def operator(self, *args: Any, **kwargs: Any) -> SimpleNamespace:
        op = SimpleNamespace(tier_index=None)
        self.calls.append(("operator", args, {**kwargs, "_op": op}))
        return op

    def popover(self, *args: Any, **kwargs: Any) -> None:
        self.calls.append(("popover", args, kwargs))

    def template_list(self, *args: Any, **kwargs: Any) -> None:
        self.calls.append(("template_list", args, kwargs))

    def separator(self, *args: Any, **kwargs: Any) -> None:
        self.calls.append(("separator", args, kwargs))

    def iter_all(self) -> list[_LayoutNode]:
        out: list[_LayoutNode] = [self]
        for child in self.children:
            out.extend(child.iter_all())
        return out

    def all_calls(self, call_kind: str) -> list[tuple[tuple[Any, ...], dict[str, Any]]]:
        return [(args, kw) for node in self.iter_all() for kind, args, kw in node.calls if kind == call_kind]


def _make_tier(**overrides: Any) -> SimpleNamespace:
    defaults: dict[str, Any] = {
        "name": "LOD0",
        "actual_tris": 0,
        "mat_slots_count": 0,
        "target_tris_pct": 50.0,
        "target_tris": 500,
        "screen_size_pct": 50.0,
        "distance_m": 12.0,
        "is_impostor": False,
        "is_soloed": False,
    }
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def test_flat_scope_header_and_auto_disabling_across_tabs(monkeypatch: Any) -> None:
    monkeypatch.setattr(panel_mod, "bpy", MagicMock())
    monkeypatch.setattr(panel_mod, "get_available_asset_names", lambda _ctx: [])
    monkeypatch.setattr(panel_mod, "get_asset_base_meshes", lambda _ctx, _name: [])
    monkeypatch.setattr(panel_mod, "resolve_effective_asset_name", lambda _ctx, _props: "RawCube")
    monkeypatch.setattr(panel_mod, "_draw_tab_modify", lambda *_a, **_kw: None)
    monkeypatch.setattr(panel_mod, "_draw_tab_lods", lambda *_a, **_kw: None)
    monkeypatch.setattr(panel_mod, "_draw_tab_export", lambda *_a, **_kw: None)
    monkeypatch.setattr(panel_mod, "_draw_tab_import", lambda *_a, **_kw: None)

    props = SimpleNamespace(active_asset="ALL", ui_active_tab="MODIFY")
    ctx = SimpleNamespace(active_object=None, selected_objects=[], scene=SimpleNamespace(lod_tool=props))
    monkeypatch.setattr(panel_mod, "resolve_lod_context", lambda _ctx: (props, None, False))

    panel = panel_mod.OMNIMESH_PT_main()

    # 1. ALL with no root assets: flat header (no box), hint shown, body column disabled, '+' still enabled
    for tab_id in ("MODIFY", "LODS", "EXPORT"):
        props.ui_active_tab = tab_id
        root = _LayoutNode()
        cast(Any, panel).layout = root
        panel.draw(ctx)
        assert not any(c.kind == "box" for c in root.children)
        body_cols = [c for c in root.children if c.kind == "column"]
        assert len(body_cols) == 1 and body_cols[0].enabled is False
        assert any(kw.get("text") == "Select or initialize a target asset above." for _, kw in root.all_calls("label"))
        init_ops = [args for args, _ in root.all_calls("operator") if args and args[0] == "omnimesh.initialize_asset"]
        assert len(init_ops) == 1

    # 2. AUTO with a selected raw mesh in viewport keeps lower body enabled and avoids '(0 Meshes)'
    raw_mesh = SimpleNamespace(name="RawCube", type="MESH")
    props.active_asset = "AUTO"
    props.ui_active_tab = "LODS"
    ctx_auto = SimpleNamespace(
        active_object=raw_mesh, selected_objects=[raw_mesh], scene=SimpleNamespace(lod_tool=props)
    )
    monkeypatch.setattr(panel_mod, "is_object_valid", lambda o: o is raw_mesh)
    root_auto = _LayoutNode()
    cast(Any, panel).layout = root_auto
    panel.draw(ctx_auto)
    body_cols_auto = [c for c in root_auto.children if c.kind == "column"]
    assert len(body_cols_auto) == 1 and body_cols_auto[0].enabled is True
    assert any(kw.get("text") == "↳ Raw: 'RawCube' (1 Mesh)" for _, kw in root_auto.all_calls("label"))
    assert not any("(0 Meshes)" in str(kw.get("text", "")) for _, kw in root_auto.all_calls("label"))

    # 3. Named asset with resolved base meshes enables body column and uses singular/plural helper
    props.active_asset = "Fuselage"
    monkeypatch.setattr(panel_mod, "get_asset_base_meshes", lambda _ctx, _name: [raw_mesh])
    root_named = _LayoutNode()
    cast(Any, panel).layout = root_named
    panel.draw(ctx_auto)
    body_cols_named = [c for c in root_named.children if c.kind == "column"]
    assert len(body_cols_named) == 1 and body_cols_named[0].enabled is True
    assert any(kw.get("text") == "↳ 'Fuselage' (1 LOD0 Mesh)" for _, kw in root_named.all_calls("label"))
    assert panel_mod._plural(0, "Asset", "Assets") == "0 Assets"
    assert panel_mod._plural(1, "Asset", "Assets") == "1 Asset"
    assert panel_mod._plural(2, "Asset", "Assets") == "2 Assets"

    # 4. IMPORT tab omits Target Scope header and never shows disabled hint
    props.ui_active_tab = "IMPORT"
    root_imp = _LayoutNode()
    cast(Any, panel).layout = root_imp
    panel.draw(ctx)
    assert not any(kw.get("text") == "Target Scope" for _, kw in root_imp.all_calls("label"))
    assert not any(c.kind == "column" for c in root_imp.children)


def test_simple_mode_ratio_column_uses_split_layout() -> None:
    raw_mesh = SimpleNamespace(name="RawCube", type="MESH", data=None, material_slots=[])
    props = SimpleNamespace(
        lods=[_make_tier(name="LOD0", actual_tris=100)],
        lod_preset="msfs_2024",
        lod_ui_mode="SIMPLE",
        tau_sse=1.0,
        cull_screen_size_pct=1.0,
        is_simulator_running=False,
        is_side_by_side_active=False,
    )
    ctx = SimpleNamespace(active_object=raw_mesh, selected_objects=[raw_mesh], scene=SimpleNamespace(lod_tool=props))
    root = _LayoutNode()
    panel_mod._draw_tab_lods(root, ctx, props, base_meshes=[raw_mesh])
    ratio_cols = [
        c
        for c in root.children[0].children
        if c.kind == "column" and any(args and args[1] == "lod_simple_tris_ratio" for args, _ in c.all_calls("prop"))
    ]
    assert len(ratio_cols) == 1
    assert ratio_cols[0].use_property_split is True
    assert ratio_cols[0].use_property_decorate is False


def test_draw_lod_card_four_rows_modes_impostor_and_solo_state(monkeypatch: Any) -> None:
    monkeypatch.setattr(panel_mod, "bpy", MagicMock())

    # 1. LOD0: 4 read-only rows, right-aligned controls, HIDE_OFF when nothing is soloed, no remove button
    box0 = _LayoutNode()
    t0 = _make_tier(name="LOD0", actual_tris=1200, mat_slots_count=3, is_soloed=False)
    panel_mod._draw_lod_card(box0, t0, 0, 1200, 3, 3, simple_mode=False, any_soloed=False)
    card0 = box0.children[0]
    assert len(card0.children) == 4
    labels0 = [kw.get("text") for _, kw in card0.all_calls("label")]
    assert labels0 == ["LOD0", "", "Materials: 3", "Tris: 1,200", "Screen Size: 100%"]
    right0 = card0.children[0].children[0]
    assert right0.alignment == "RIGHT"
    solo_row0 = right0.children[0]
    assert solo_row0.enabled is True
    solo_args0, solo_kw0 = solo_row0.calls[0][1], solo_row0.calls[0][2]
    assert solo_args0[0] == "omnimesh.solo_lod_tier"
    assert solo_kw0["icon"] == "HIDE_OFF" and solo_kw0["depress"] is False
    assert solo_kw0["_op"].tier_index == 0
    assert not any(args and args[0] == "omnimesh.remove_lod_tier" for args, _ in card0.all_calls("operator"))

    # 1b. Non-soloed LOD0 shows HIDE_ON when another tier IS soloed
    box0_other = _LayoutNode()
    panel_mod._draw_lod_card(box0_other, t0, 0, 1200, 3, 3, simple_mode=False, any_soloed=True)
    solo_kw0_other = box0_other.children[0].children[0].children[0].children[0].calls[0][2]
    assert solo_kw0_other["icon"] == "HIDE_ON" and solo_kw0_other["depress"] is False

    # 2. Ungenerated LOD1 in ADVANCED mode: Materials: TBD even with stale/projected mat_slots_count=3
    box1 = _LayoutNode()
    t1_new = _make_tier(name="LOD1", actual_tris=0, mat_slots_count=3, target_tris_pct=50.0, screen_size_pct=45.0)
    panel_mod._draw_lod_card(box1, t1_new, 1, 1200, 3, 3, simple_mode=False, any_soloed=False)
    card1 = box1.children[0]
    assert len(card1.children) == 4
    labels1 = [kw.get("text") for _, kw in card1.all_calls("label")]
    assert labels1 == ["LOD1", "New", "Materials: TBD"]
    assert card1.children[0].children[0].children[0].enabled is False
    props1 = [(args[1], kw.get("text")) for args, kw in card1.all_calls("prop")]
    assert props1 == [("target_tris_pct", "Tris (~600)"), ("screen_size_pct", "Screen Size (12.0m)")]

    # 3. Generated LOD1 in SIMPLE mode: actual / ~target, soloed HIDE_OFF + depressed, read-only rows
    box1_gen = _LayoutNode()
    t1_gen = _make_tier(
        name="LOD1", actual_tris=580, mat_slots_count=2, target_tris_pct=50.0, screen_size_pct=40.0, is_soloed=True
    )
    panel_mod._draw_lod_card(box1_gen, t1_gen, 1, 1200, 3, 3, simple_mode=True, any_soloed=True)
    card1_gen = box1_gen.children[0]
    labels1_gen = [kw.get("text") for _, kw in card1_gen.all_calls("label")]
    assert labels1_gen == ["LOD1", "", "Materials: 2", "Tris: 580 / ~600", "Screen Size: 40% (12.0m)"]
    solo_kw1 = card1_gen.children[0].children[0].children[0].calls[0][2]
    assert solo_kw1["icon"] == "HIDE_OFF" and solo_kw1["depress"] is True
    assert not card1_gen.all_calls("prop")

    # 4. Impostor tier (ungenerated & generated): always read-only tris row, never shows decimation slider
    box_imp_new = _LayoutNode()
    t_imp_new = _make_tier(name="LOD2", is_impostor=True, actual_tris=0, mat_slots_count=0, screen_size_pct=5.0)
    panel_mod._draw_lod_card(box_imp_new, t_imp_new, 2, 1200, 3, 3, simple_mode=False)
    card_imp_new = box_imp_new.children[0]
    assert [kw.get("text") for _, kw in card_imp_new.all_calls("label")] == [
        "LOD2 (Impostor)",
        "New",
        "Materials: TBD",
        "Tris: Impostor (Auto)",
    ]
    assert [args[1] for args, _ in card_imp_new.all_calls("prop")] == ["screen_size_pct"]

    box_imp_gen = _LayoutNode()
    t_imp_gen = _make_tier(name="LOD2", is_impostor=True, actual_tris=2, mat_slots_count=1, screen_size_pct=5.0)
    panel_mod._draw_lod_card(box_imp_gen, t_imp_gen, 2, 1200, 3, 3, simple_mode=False)
    card_imp_gen = box_imp_gen.children[0]
    assert [kw.get("text") for _, kw in card_imp_gen.all_calls("label")] == [
        "LOD2 (Impostor)",
        "",
        "Materials: 1",
        "Tris: 2 (Impostor)",
    ]


def test_lod_preset_popover_modes_column_alignment_and_generate_popover_removed(monkeypatch: Any) -> None:
    assert not hasattr(popovers_mod, "OMNIMESH_PT_popover_generate")
    assert "OMNIMESH_PT_popover_generate" not in popovers_mod.__all__

    monkeypatch.setattr(popover_presets_mod, "bpy", MagicMock())
    monkeypatch.setattr(popovers_mod, "bpy", MagicMock())
    monkeypatch.setattr(popover_presets_mod.LODPresetManager, "get_preset", lambda _pid: {"name": "Custom"})
    monkeypatch.setattr(popover_presets_mod.LODPresetManager, "has_user_override", lambda _pid: False)

    tier_item = _make_tier(name="LOD1", target_tris_pct=40.0, screen_size_pct=55.0)
    props = SimpleNamespace(
        lod_preset="standard_4tier",
        lod_ui_mode="SIMPLE",
        lod_simple_tris_ratio=0.5,
        lod_simple_screen_ratio=0.5,
        tau_sse=0.08,
        lod_preset_active_tiers=[tier_item],
        lod_preset_active_tier_index=0,
        cull_screen_size_pct=0.5,
        auto_lod_tier_count=True,
        preserve_slot_indexing=True,
        max_bone_influences=4,
        enable_bone_pruning=True,
        purge_shape_keys=True,
        enable_occlusion_culling=True,
        occlusion_lod_start=1,
        occlusion_ray_density=16,
        occlusion_evaluate_alpha=True,
        enable_slender_culling=True,
        enable_spatial_chunking=False,
        enable_impostor_lod=False,
    )
    monkeypatch.setattr(popover_presets_mod, "_get_popover_props", lambda _ctx: props)
    monkeypatch.setattr(popovers_mod, "_get_popover_props", lambda _ctx: props)

    pop = popover_presets_mod.OMNIMESH_PT_popover_lod_preset()

    # SIMPLE mode: omits OMNIMESH_UL_preset_tiers, shows ratios and unified labels
    root_simple = _LayoutNode()
    cast(Any, pop).layout = root_simple
    pop.draw(SimpleNamespace())
    assert not root_simple.all_calls("template_list")
    prop_map_s = {args[1]: kw for args, kw in root_simple.all_calls("prop") if len(args) >= 2}
    assert prop_map_s["lod_ui_mode"]["expand"] is True
    assert prop_map_s["tau_sse"]["text"] == "Visual Stability (τ_sse)"
    assert "lod_simple_tris_ratio" in prop_map_s and "lod_simple_screen_ratio" in prop_map_s
    assert prop_map_s["occlusion_ray_density"]["text"] == "CPU Fallback Rays"

    # ADVANCED mode: hides ratios, shows Tier | Tris % | Screen % header above template_list
    props.lod_ui_mode = "ADVANCED"
    root_adv = _LayoutNode()
    cast(Any, pop).layout = root_adv
    pop.draw(SimpleNamespace())
    tlists = root_adv.all_calls("template_list")
    assert len(tlists) == 1 and tlists[0][0][0] == "OMNIMESH_UL_preset_tiers"
    labels_adv = [kw.get("text") for _, kw in root_adv.all_calls("label")]
    t_idx = labels_adv.index("Tier")
    assert labels_adv[t_idx : t_idx + 3] == ["Tier", "Tris %", "Screen %"]
    prop_map_a = {args[1]: kw for args, kw in root_adv.all_calls("prop") if len(args) >= 2}
    assert "lod_simple_tris_ratio" not in prop_map_a

    # Sanitize popover also renames occlusion_ray_density label
    san_props = SimpleNamespace(
        cleanup_auto_apply_transforms=True,
        cleanup_apply_modifiers=True,
        cleanup_merge_lod0_meshes=False,
        cleanup_enable_split_non_manifold=True,
        cleanup_normal_policy="MANIFOLD_ONLY",
        cleanup_enable_weld=False,
        cleanup_weld_distance=0.001,
        cleanup_enable_fill_holes=False,
        cleanup_hole_max_edges=6,
        cleanup_enable_triangulate_ngons=False,
        cleanup_cull_interior_faces=False,
        occlusion_ray_density=16,
        occlusion_evaluate_alpha=True,
    )
    monkeypatch.setattr(popovers_mod, "_get_popover_props", lambda _ctx: san_props)
    pop_san = popovers_mod.OMNIMESH_PT_popover_sanitize()
    root_san = _LayoutNode()
    cast(Any, pop_san).layout = root_san
    pop_san.draw(SimpleNamespace())
    san_props_map = {args[1]: kw for args, kw in root_san.all_calls("prop") if len(args) >= 2}
    assert san_props_map["occlusion_ray_density"]["text"] == "CPU Fallback Rays"

    # UIList column order matches LOD cards: Tier | target_tris_pct | screen_size_pct
    root_ul = _LayoutNode()
    ul = object.__new__(lists_mod.OMNIMESH_UL_preset_tiers)
    ul.layout_type = "DEFAULT"
    ul.draw_item(None, root_ul, None, tier_item, 0, None, "", index=1)
    assert [args[1] for args, _ in root_ul.all_calls("prop")] == ["target_tris_pct", "screen_size_pct"]


def test_solo_lod_tier_toggles_collections_impostor_and_rejects_invalid(monkeypatch: Any) -> None:
    def _make_coll(name: str, *, extra_hidden_helper: bool = False) -> SimpleNamespace:
        obj = SimpleNamespace(name=f"{name}_Mesh", hide_viewport=False)
        objs = [obj]
        if extra_hidden_helper:
            objs.append(SimpleNamespace(name=f"{name}_HiddenHelper", hide_viewport=True))
        return SimpleNamespace(name=name, hide_viewport=False, objects=objs, all_objects=objs)

    c0 = _make_coll("Jet_LOD0", extra_hidden_helper=True)
    c1 = _make_coll("Jet_LOD1")
    c_imp = _make_coll("Jet_Impostor")
    lc0 = SimpleNamespace(collection=c0, children=[], exclude=True, hide_viewport=True)
    lc1 = SimpleNamespace(collection=c1, children=[], exclude=True, hide_viewport=True)
    lc_imp = SimpleNamespace(collection=c_imp, children=[], exclude=True, hide_viewport=True)
    root_lc = SimpleNamespace(
        collection=SimpleNamespace(name="Scene"), children=[lc0, lc1, lc_imp], exclude=False, hide_viewport=False
    )

    t0 = _make_tier(name="LOD0", is_soloed=False)
    t1 = _make_tier(name="LOD1", is_soloed=False)
    t2 = _make_tier(name="LOD2", is_impostor=True, is_soloed=False)
    props = SimpleNamespace(lods=[t0, t1, t2], export_base_name="Jet")
    bdata = SimpleNamespace(collections=[c0, c1, c_imp])
    ctx = SimpleNamespace(
        active_object=SimpleNamespace(name="Jet_LOD0"), view_layer=SimpleNamespace(layer_collection=root_lc)
    )

    mock_bpy = MagicMock(data=bdata)
    monkeypatch.setattr(lod_ops_mod, "bpy", mock_bpy)
    monkeypatch.setattr(lod_ops_mod, "_resolve_props", lambda _ctx: props)
    monkeypatch.setattr(lod_ops_mod, "resolve_effective_asset_name", lambda _ctx, _p: "Jet")
    monkeypatch.setattr(lod_ops_mod, "tag_view3d_redraw", MagicMock())
    monkeypatch.setattr(lod_ops_mod, "safe_report", MagicMock())

    op: Any = object.__new__(lod_ops_mod.LOD_OT_solo_lod_tier)

    # 1. Solo LOD1: hides LOD0 + Impostor, shows LOD1 + LayerCollection without mutating individual obj.hide_viewport
    op.tier_index = 1
    assert op.execute(ctx) == {"FINISHED"}
    assert c0.hide_viewport is True and c1.hide_viewport is False and c_imp.hide_viewport is True
    assert c0.objects[0].hide_viewport is False and c0.objects[1].hide_viewport is True
    assert lc1.exclude is False and lc1.hide_viewport is False
    assert [t.is_soloed for t in props.lods] == [False, True, False]

    # 2. Clicking LOD1 again un-solos collections while preserving user-hidden helper object state
    assert op.execute(ctx) == {"FINISHED"}
    assert all(not c.hide_viewport for c in (c0, c1, c_imp))
    assert c0.objects[0].hide_viewport is False and c0.objects[1].hide_viewport is True
    assert [t.is_soloed for t in props.lods] == [False, False, False]

    # 3. Solo impostor tier resolves {base_name}_Impostor cleanly
    op.tier_index = 2
    assert op.execute(ctx) == {"FINISHED"}
    assert c0.hide_viewport is True and c1.hide_viewport is True and c_imp.hide_viewport is False
    assert [t.is_soloed for t in props.lods] == [False, False, True]

    # 4. Out-of-range tier index, missing target tier (with existing sibling), and empty collections cancel cleanly
    op.tier_index = 9
    assert op.execute(ctx) == {"CANCELLED"}

    bdata_partial = SimpleNamespace(collections=[c0])
    mock_bpy.data = bdata_partial
    t1.is_soloed = False
    op.tier_index = 1
    assert op.execute(ctx) == {"CANCELLED"}

    bdata_empty = SimpleNamespace(collections=[])
    mock_bpy.data = bdata_empty
    op.tier_index = 0
    assert op.execute(ctx) == {"CANCELLED"}


def test_clear_lod_solo_state_on_generate_remove_and_reset(monkeypatch: Any) -> None:
    c0 = SimpleNamespace(name="Car_LOD0", hide_viewport=True)
    c1 = SimpleNamespace(name="Car_LOD1", hide_viewport=False)
    bdata = SimpleNamespace(collections=[c0, c1])

    class _TierList(list[Any]):
        def remove(self, idx: Any) -> None:
            del self[int(idx)]

    t0 = _make_tier(name="LOD0", is_soloed=False, lod_index=0, level_index=0)
    t1 = _make_tier(name="LOD1", is_soloed=True, lod_index=1, level_index=1)
    props = SimpleNamespace(
        lods=_TierList([t0, t1]),
        export_base_name="Car",
        active_lod_index=1,
        is_side_by_side_active=False,
        lod_preset_is_dirty=True,
    )
    ctx = SimpleNamespace(active_object=SimpleNamespace(name="Car_LOD0"), view_layer=None)

    monkeypatch.setattr(lod_ops_mod, "bpy", MagicMock(data=bdata))
    monkeypatch.setattr(lod_ops_mod, "_resolve_props", lambda _ctx: props)
    monkeypatch.setattr(lod_ops_mod, "resolve_effective_asset_name", lambda _ctx, _p: "Car")
    monkeypatch.setattr(lod_ops_mod, "tag_view3d_redraw", MagicMock())
    monkeypatch.setattr(lod_ops_mod, "safe_report", MagicMock())

    # 1. LOD_OT_remove_lod_tier un-solos LOD0 before removing soloed LOD1
    op_rm: Any = object.__new__(lod_ops_mod.LOD_OT_remove_lod_tier)
    op_rm.tier_index = 1
    assert op_rm.execute(ctx) == {"FINISHED"}
    assert c0.hide_viewport is False and t0.is_soloed is False

    # 2. LOD_OT_generate_all clears solo state before regenerating and isolates LOD0 on success
    c0.hide_viewport = True
    c1.hide_viewport = False
    t0.is_soloed = True
    t1 = _make_tier(name="LOD1", is_soloed=False, lod_index=1, level_index=1)
    props.lods.append(t1)
    monkeypatch.setattr(lod_ops_mod, "get_asset_base_meshes", lambda _ctx, _n: [SimpleNamespace(name="Car")])
    monkeypatch.setattr(lod_ops_mod, "get_associated_armature", lambda _m: None)
    monkeypatch.setattr(lod_ops_mod, "_run_generation_with_progress", lambda *_a, **_kw: (True, "OK"))
    op_gen: Any = object.__new__(lod_ops_mod.LOD_OT_generate_all)
    assert op_gen.execute(ctx) == {"FINISHED"}
    assert c0.hide_viewport is False and c1.hide_viewport is True
    assert t0.is_soloed is True and t1.is_soloed is False

    # Failure case leaves LOD0 visible and solo flags cleared
    c0.hide_viewport = True
    c1.hide_viewport = False
    t0.is_soloed = False
    t1.is_soloed = True
    monkeypatch.setattr(lod_ops_mod, "_run_generation_with_progress", lambda *_a, **_kw: (False, "boom"))
    assert op_gen.execute(ctx) == {"CANCELLED"}
    assert c0.hide_viewport is False and c1.hide_viewport is False
    assert t0.is_soloed is False and t1.is_soloed is False

    # 3. LOD_OT_reset_to_preset clears solo state before re-projecting tiers
    c0.hide_viewport = True
    t0.is_soloed = True
    monkeypatch.setattr(lod_ops_mod, "project_preset_tiers", lambda *_a, **_kw: None)
    op_rst: Any = object.__new__(lod_ops_mod.LOD_OT_reset_to_preset)
    assert op_rst.execute(ctx) == {"FINISHED"}
    assert c0.hide_viewport is False and t0.is_soloed is False
