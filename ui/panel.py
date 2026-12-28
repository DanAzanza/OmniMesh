"""OmniMesh Unified Single-Panel Architecture for Blender 5.0+ and 5.2 LTS.

Integrates all workflow stages into a single panel with a horizontal icon navigation bar:
- 1. Import (Engine Project & PBR Texture Set Importer)
- 2. Modify (Mesh/Material Cleanup, Impostors, Colliders, Vehicle/Asset Configurator & Spatial Chunking)
- 3. LODs (Tier Configuration, Compact Responsive Cards, Decimation & Testing)
- 4. Export (Multi-Engine Package Export)
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import bpy
    from bpy.types import Panel
else:
    try:
        import bpy
        from bpy.types import Panel
    except ImportError:
        bpy = None
        Panel = object

try:
    from ..core.compat import count_mesh_triangles
    from ..core.config_presets import DEFAULT_CONFIG_PRESET_ID, ConfigPresetManager
    from ..core.engine_import_presets import DEFAULT_ENGINE_IMPORT_PRESET_ID, EngineImportPresetManager
    from ..core.lod_presets import DEFAULT_LOD_PRESET_ID, LODPresetManager
    from ..core.pbr_presets import DEFAULT_PRESET_ID, PBRExportPresetManager, PBRImportPresetManager
    from .panel_helpers import draw_preset_selector_row, draw_vehicle_helpers
    from .popovers import POPOVER_CLASSES
    from .rna_helpers import register_classes, unregister_classes
    from .utils import (
        get_asset_base_meshes,
        get_available_asset_names,
        is_object_valid,
        resolve_effective_asset_name,
        resolve_lod_context,
    )
except (ImportError, ValueError):
    from core.compat import count_mesh_triangles
    from core.config_presets import DEFAULT_CONFIG_PRESET_ID, ConfigPresetManager
    from core.engine_import_presets import DEFAULT_ENGINE_IMPORT_PRESET_ID, EngineImportPresetManager
    from core.lod_presets import DEFAULT_LOD_PRESET_ID, LODPresetManager
    from core.pbr_presets import DEFAULT_PRESET_ID, PBRExportPresetManager, PBRImportPresetManager
    from ui.panel_helpers import draw_preset_selector_row, draw_vehicle_helpers
    from ui.popovers import POPOVER_CLASSES
    from ui.rna_helpers import register_classes, unregister_classes
    from ui.utils import (
        get_asset_base_meshes,
        get_available_asset_names,
        is_object_valid,
        resolve_effective_asset_name,
        resolve_lod_context,
    )


def _draw_tab_import(layout: Any, context: Any, props: Any) -> None:
    _ = context
    box_engine = layout.box()
    box_engine.label(text="Model Importer", icon="PACKAGE")
    eng_preset_id = props.engine_import_preset or DEFAULT_ENGINE_IMPORT_PRESET_ID
    draw_preset_selector_row(
        box_engine,
        props,
        "engine_import_preset",
        "OMNIMESH_PT_popover_engine_import_preset",
        "omnimesh.duplicate_engine_import_preset",
        "omnimesh.delete_engine_import_preset",
        is_builtin=EngineImportPresetManager.is_builtin(eng_preset_id),
    )
    row_eng_act = box_engine.row(align=True)
    row_eng_act.use_property_split = False
    row_eng_act.scale_y = 1.2
    row_eng_act.operator("omnimesh.import_engine_project", text="Import Model", icon="IMPORT")
    if props.last_engine_import_summary:
        box_engine.label(text=props.last_engine_import_summary, icon="CHECKMARK")

    box_pbr = layout.box()
    box_pbr.label(text="PBR Texture Set Importer", icon="IMAGE_DATA")
    pbr_preset_id = props.pbr_import_preset or DEFAULT_PRESET_ID
    draw_preset_selector_row(
        box_pbr,
        props,
        "pbr_import_preset",
        "OMNIMESH_PT_popover_import_preset",
        "omnimesh.duplicate_preset",
        "omnimesh.delete_import_preset",
        is_builtin=PBRImportPresetManager.is_builtin(pbr_preset_id),
        preset_type="IMPORT",
    )
    row_btn = box_pbr.row(align=True)
    row_btn.use_property_split = False
    row_btn.operator("omnimesh.import_pbr_set", text="Import PBR Textures", icon="IMPORT")
    if props.last_pbr_import_summary:
        box_pbr.label(text=props.last_pbr_import_summary, icon="CHECKMARK")


def _draw_tab_add(layout: Any, context: Any, props: Any) -> None:
    """Draw vehicle config, impostors, colliders, and interaction features."""
    _ = context
    box_gen = layout.box()
    box_gen.label(text="Generate", icon="MODIFIER")
    row_imp = box_gen.row(align=True)
    row_imp.use_property_split = False
    row_imp.operator("omnimesh.generate_impostor", text="Impostor", icon="IMAGE_PLANE")
    row_imp.popover(panel="OMNIMESH_PT_popover_impostor", icon="PREFERENCES", text="")
    row_col = box_gen.row(align=True)
    row_col.use_property_split = False
    row_col.operator("omnimesh.generate_collision_hulls", text="Colliders", icon="MOD_PHYSICS")
    row_col.popover(panel="OMNIMESH_PT_popover_collision", icon="PREFERENCES", text="")

    cfg_props = props.config_presets
    if cfg_props is not None:
        box_cfg = layout.box()
        box_cfg.label(text="Vehicle & Asset Configurator", icon="PRESET")
        cfg_id = cfg_props.config_preset or DEFAULT_CONFIG_PRESET_ID
        draw_preset_selector_row(
            box_cfg,
            cfg_props,
            "config_preset",
            "OMNIMESH_PT_popover_config_preset",
            "omnimesh.duplicate_config_preset",
            "omnimesh.delete_config_preset",
            is_builtin=ConfigPresetManager.is_builtin(cfg_id),
        )
        row_cfg_act = box_cfg.row(align=True)
        row_cfg_act.use_property_split = False
        row_cfg_act.scale_y = 1.2
        row_cfg_act.operator("omnimesh.add_config_preset", text="Add Features", icon="ADD")
        if cfg_props.last_spawn_summary:
            box_cfg.label(text=cfg_props.last_spawn_summary, icon="CHECKMARK")
        draw_vehicle_helpers(box_cfg, cfg_props)

    int_props = props.interaction
    if int_props is not None:
        box_int = layout.box()
        box_int.label(text="Interaction Trigger / Clickspots", icon="GIZMO")
        for attr, lbl in (("role", "Role"), ("shape", "Shape")):
            row_i = box_int.row(align=True)
            row_i.use_property_split = False
            row_i.prop(int_props, attr, text=lbl)
        row_int_act = box_int.row(align=True)
        row_int_act.use_property_split = False
        row_int_act.operator("omnimesh.add_interaction_volume", text="Add Clickspot / Trigger", icon="ADD")


def _draw_tab_modify(layout: Any, context: Any, props: Any) -> None:
    """Draw complete Modify & Preparation workflow tab."""
    box_clean = layout.box()
    box_clean.label(text="Mesh & Material Preparation", icon="BRUSH_DATA")
    row_san = box_clean.row(align=True)
    row_san.use_property_split = False
    row_san.operator("omnimesh.clean_and_repair_mesh", text="Prepare Mesh", icon="BRUSH_DATA")
    row_san.popover(panel="OMNIMESH_PT_popover_sanitize", icon="PREFERENCES", text="")
    row_mat = box_clean.row(align=True)
    row_mat.use_property_split = False
    row_mat.operator("omnimesh.clean_and_repair_materials", text="Clean Materials", icon="MATERIAL_DATA")
    row_mat.popover(panel="OMNIMESH_PT_popover_materials", icon="PREFERENCES", text="")

    _draw_tab_add(layout, context, props)

    box_chunk = layout.box()
    box_chunk.label(text="Spatial Chunking (Large Assets)", icon="MESH_GRID")
    for attr, lbl in (("chunk_cell_size", "Cell (m)"), ("chunk_partitioning_mode", "Mode")):
        row_chk = box_chunk.row(align=True)
        row_chk.use_property_split = False
        row_chk.prop(props, attr, text=lbl)
    row_chk_act = box_chunk.row(align=True)
    row_chk_act.use_property_split = False
    row_chk_act.operator("omnimesh.spatial_chunk_and_generate", text="Partition & Chunk LOD0", icon="MESH_GRID")


def _draw_selection_banners(layout: Any, context: Any) -> None:
    sel_objs = context.selected_objects or []
    sel_meshes = [o for o in sel_objs if is_object_valid(o) and o.type == "MESH"]
    if len(sel_meshes) > 1:
        row_sync = layout.row(align=True)
        row_sync.operator(
            "omnimesh.sync_selection_settings",
            text=f"Sync Settings to Selection ({len(sel_meshes)} meshes)",
            icon="COMMUNITY",
        )

    active_obj = context.active_object
    if active_obj is None or not is_object_valid(active_obj):
        return
    lod_tool = getattr(active_obj, "lod_tool", None)
    if lod_tool is None:
        return
    root_val = lod_tool.lod_root_object
    if root_val and (lod_tool.is_generated_lod or "_LOD" in active_obj.name):
        root_name = root_val.name if is_object_valid(root_val) else str(root_val)
        row_nav = layout.row(align=True)
        row_nav.label(text=f"Sub-LOD of '{root_name}'", icon="LINKED")
        row_nav.operator("omnimesh.select_master_asset", text="Select Master", icon="RESTRICT_SELECT_OFF")


def _resolve_mesh_list(context: Any, props: Any, active_obj: Any, base_meshes: list[Any] | None) -> list[Any]:
    if base_meshes is not None:
        return base_meshes
    effective_asset = resolve_effective_asset_name(context, props)
    meshes = get_asset_base_meshes(context, effective_asset) if effective_asset else []
    if not meshes and active_obj is not None and active_obj.type == "MESH":
        return [active_obj]
    return meshes


def _calculate_base_tris(props: Any, meshes: list[Any]) -> int:
    base_tris = getattr(props, "base_triangles", 0) or getattr(props, "last_generated_base_tris", 0)
    if isinstance(base_tris, (int, float)) and base_tris > 0:
        return int(base_tris)
    total_tris = 0
    for mesh_obj in meshes:
        mesh_data = mesh_obj.data
        if mesh_data is None:
            continue
        if hasattr(mesh_data, "loops"):
            total_tris += count_mesh_triangles(mesh_data)
        else:
            total_tris += sum(len(p.vertices) - 2 for p in mesh_data.polygons)
    return total_tris


def _calculate_base_materials(meshes: list[Any]) -> int:
    mats = {s.material for m in meshes for s in m.material_slots if s.material is not None}
    return len(mats)


def _draw_lod_card_header(
    card: Any,
    tier_name: str,
    idx: int,
    total_tiers: int,
    *,
    is_impostor: bool,
    is_generated: bool,
    is_soloed: bool,
    any_soloed: bool = False,
) -> None:
    row_hdr = card.row(align=True)
    header_text = f"{tier_name} (Impostor)" if is_impostor else tier_name
    header_icon = "IMAGE_DATA" if is_impostor else "MESH_DATA"
    row_hdr.label(text=header_text, icon=header_icon)

    right = row_hdr.row(align=True)
    right.alignment = "RIGHT"
    if is_generated:
        right.label(text="", icon="CHECKMARK")
    else:
        right.label(text="New")

    sub_solo = right.row(align=True)
    sub_solo.enabled = is_generated
    solo_icon = "HIDE_ON" if (any_soloed and not is_soloed) else "HIDE_OFF"
    op_solo = sub_solo.operator(
        "omnimesh.solo_lod_tier",
        text="",
        icon=solo_icon,
        depress=is_soloed,
    )
    if op_solo is not None:
        op_solo.tier_index = idx

    if idx > 0 and total_tiers > 1:
        op_del = right.operator("omnimesh.remove_lod_tier", text="", icon="X", emboss=False)
        if op_del is not None:
            op_del.tier_index = idx


def _draw_lod_card(
    box_lod: Any,
    tier: Any,
    idx: int,
    base_tris: int,
    base_mats: int,
    total_tiers: int,
    *,
    simple_mode: bool = False,
    any_soloed: bool = False,
) -> None:
    card = box_lod.box()
    card.use_property_split = False

    tier_name = tier.name or f"LOD{idx}"
    actual_t = (
        int(tier.actual_tris)
        if isinstance(tier.actual_tris, (int, float)) and not isinstance(tier.actual_tris, bool)
        else 0
    )
    mat_slots = (
        int(tier.mat_slots_count)
        if isinstance(tier.mat_slots_count, (int, float)) and not isinstance(tier.mat_slots_count, bool)
        else 0
    )
    is_impostor = bool(tier.is_impostor)
    is_generated = idx == 0 or actual_t > 0
    is_soloed = tier.is_soloed is True

    # Row 1: Header (name, status indicator, solo eye toggle, remove button)
    _draw_lod_card_header(
        card,
        tier_name,
        idx,
        total_tiers,
        is_impostor=is_impostor,
        is_generated=is_generated,
        is_soloed=is_soloed,
        any_soloed=any_soloed,
    )

    # Row 2: Materials (never display LOD0 or projected counts for ungenerated LOD1+)
    if idx == 0:
        mat_label = f"Materials: {mat_slots if mat_slots > 0 else base_mats}"
    elif is_generated:
        mat_label = f"Materials: {mat_slots}"
    else:
        mat_label = "Materials: TBD"
    card.row().label(text=mat_label)

    # Row 3: Tris (LOD0 and Impostor are always read-only)
    if idx == 0:
        card.row().label(text=f"Tris: {(actual_t if actual_t > 0 else base_tris):,}")
    elif is_impostor:
        imp_tris_text = f"Tris: {actual_t:,} (Impostor)" if actual_t > 0 else "Tris: Impostor (Auto)"
        card.row().label(text=imp_tris_text)
    else:
        target_calc = int(base_tris * (tier.target_tris_pct / 100.0)) if base_tris > 0 else int(tier.target_tris)
        if simple_mode:
            tris_text = f"Tris: {actual_t:,} / ~{target_calc:,}" if actual_t > 0 else f"Tris: ~{target_calc:,}"
            card.row().label(text=tris_text)
        else:
            tris_label = f"Tris ({actual_t:,} / ~{target_calc:,})" if actual_t > 0 else f"Tris (~{target_calc:,})"
            card.row().prop(tier, "target_tris_pct", text=tris_label, slider=True)

    # Row 4: Screen Size
    if idx == 0:
        card.row().label(text="Screen Size: 100%")
        return
    dist_text = f" ({tier.distance_m:.1f}m)" if tier.distance_m > 0 else ""
    if simple_mode:
        card.row().label(text=f"Screen Size: {tier.screen_size_pct:.0f}%{dist_text}")
        return
    card.row().prop(tier, "screen_size_pct", text=f"Screen Size{dist_text}", slider=True)


def _draw_lod_tiers_section(box_lod: Any, props: Any, base_tris: int, base_mats: int, *, simple_mode: bool) -> None:
    box_lod.separator(factor=0.6)
    if not props.lods:
        box_info = box_lod.box()
        box_info.label(text="No LOD tiers projected.", icon="INFO")
        box_info.operator("omnimesh.reset_to_preset", text="Project From Preset", icon="FILE_REFRESH")
        return
    lod0_actual = props.lods[0].actual_tris
    eff_tris = int(lod0_actual) if isinstance(lod0_actual, (int, float)) and lod0_actual > 0 else base_tris
    total_tiers = len(props.lods)
    any_soloed = any(t.is_soloed is True for t in props.lods)
    for idx, tier in enumerate(props.lods):
        _draw_lod_card(
            box_lod,
            tier,
            idx,
            eff_tris,
            base_mats,
            total_tiers,
            simple_mode=simple_mode,
            any_soloed=any_soloed,
        )
    box_lod.separator(factor=0.6)
    box_lod.row(align=True).operator("omnimesh.add_lod_tier", text="Add LOD Tier", icon="ADD")
    box_lod.row(align=True).prop(props, "cull_screen_size_pct", text="Cull at Screen Size", slider=False)


def _draw_tab_lods(layout: Any, context: Any, props: Any, *, base_meshes: list[Any] | None = None) -> None:
    if len(props.lods) == 0 and context.scene is not None:
        scene_props = getattr(context.scene, "lod_tool", None)
        if scene_props is not None and len(getattr(scene_props, "lods", ())) > 0:
            props = scene_props

    _draw_selection_banners(layout, context)
    box_lod = layout.box()
    box_lod.label(text="LOD Generation & Progression", icon="GEOMETRY_NODES")

    lod_preset_id = props.lod_preset or DEFAULT_LOD_PRESET_ID
    is_builtin_lod = not LODPresetManager.is_user_preset(lod_preset_id)
    draw_preset_selector_row(
        box_lod,
        props,
        "lod_preset",
        "OMNIMESH_PT_popover_lod_preset",
        "omnimesh.duplicate_preset",
        "omnimesh.delete_lod_preset",
        is_builtin=is_builtin_lod,
        preset_type="LOD",
        reset_op_id="omnimesh.reset_lod_preset",
        has_override=is_builtin_lod and LODPresetManager.has_user_override(lod_preset_id),
    )

    box_lod.row(align=True).prop(props, "lod_ui_mode", expand=True)
    box_lod.prop(props, "tau_sse", text="Visual Stability (τ_sse)", slider=False)
    is_simple_mode = props.lod_ui_mode == "SIMPLE"
    if is_simple_mode and props.lods:
        col_ratios = box_lod.column(align=True)
        col_ratios.use_property_split = True
        col_ratios.use_property_decorate = False
        col_ratios.prop(props, "lod_simple_tris_ratio", text="Tris Ratio", slider=False)
        col_ratios.prop(props, "lod_simple_screen_ratio", text="Screen Ratio", slider=False)

    meshes = _resolve_mesh_list(context, props, context.active_object, base_meshes)
    base_tris = _calculate_base_tris(props, meshes)
    need_mats = bool(props.lods) and not props.lods[0].mat_slots_count
    base_mats = _calculate_base_materials(meshes) if need_mats else 0
    _draw_lod_tiers_section(box_lod, props, base_tris, base_mats, simple_mode=is_simple_mode)

    box_lod.separator(factor=0.8)
    row_act = box_lod.row(align=True)
    row_act.use_property_split = False
    row_act.scale_y = 1.35
    row_act.operator("omnimesh.generate_all", text="Generate All LODs", icon="GEOMETRY_NODES")

    layout.separator(factor=0.6)
    _draw_lods_testing_content(layout, context, props)


def _draw_lods_testing_content(layout: Any, context: Any, props: Any) -> None:
    _ = context
    box_test = layout.box()
    box_test.label(text="Interactive Simulation & Testing", icon="VIEW_CAMERA")
    row_test = box_test.row(align=True)
    row_test.use_property_split = False
    row_test.scale_y = 1.15
    if props.is_simulator_running:
        row_test.operator("omnimesh.toggle_simulator", text="Stop Simulator", icon="CANCEL")
    else:
        row_test.operator("omnimesh.toggle_simulator", text="Live Simulator", icon="PLAY")
    if props.is_side_by_side_active:
        row_test.operator("omnimesh.toggle_side_by_side", text="Reset Alignment", icon="CANCEL")
    else:
        row_test.operator("omnimesh.toggle_side_by_side", text="Side-by-Side", icon="ALIGN_JUSTIFY")

    if getattr(props, "last_scrub_status", "") and props.is_simulator_running:
        box_status = box_test.box()
        box_status.scale_y = 0.85
        row_status = box_status.row(align=True)
        row_status.alignment = "CENTER"
        row_status.label(text=props.last_scrub_status, icon="VIEW_CAMERA")


def _draw_tab_export(layout: Any, context: Any, props: Any) -> None:
    _ = context
    box_exp = layout.box()
    box_exp.label(text="Package Export", icon="EXPORT")
    exp_preset_id = props.pbr_export_preset or DEFAULT_PRESET_ID
    draw_preset_selector_row(
        box_exp,
        props,
        "pbr_export_preset",
        "OMNIMESH_PT_popover_export_preset",
        "omnimesh.duplicate_preset",
        "omnimesh.delete_export_preset",
        is_builtin=PBRExportPresetManager.is_builtin(exp_preset_id),
        preset_type="EXPORT",
    )
    row_path_exp = box_exp.row(align=True)
    row_path_exp.use_property_split = False
    row_path_exp.prop(props, "export_directory", text="Path")
    if props.target_engine == "UE5":
        row_nanite = box_exp.row(align=True)
        row_nanite.use_property_split = False
        row_nanite.prop(props, "ue5_enable_nanite", text="Enable Nanite")
    row2_exp = box_exp.row(align=True)
    row2_exp.use_property_split = False
    row2_exp.scale_y = 1.2
    row2_exp.operator("omnimesh.export_engine_package", text="Export", icon="PACKAGE")


def _get_selected_raw_meshes(context: Any) -> list[Any]:
    selected: list[Any] = []
    seen: set[int] = set()
    for obj in [context.active_object, *(context.selected_objects or ())]:
        if obj is not None and id(obj) not in seen and is_object_valid(obj) and obj.type == "MESH":
            seen.add(id(obj))
            selected.append(obj)
    return selected


def _has_valid_target(context: Any, props: Any, base_meshes: list[Any]) -> bool:
    if base_meshes:
        return True
    if (props.active_asset or "ALL") != "AUTO":
        return False
    return bool(_get_selected_raw_meshes(context))


def _plural(count: int, singular: str, plural: str) -> str:
    return f"{count} {singular if count == 1 else plural}"


def _draw_scope_banner(layout: Any, context: Any, props: Any) -> list[Any]:
    layout.row(align=True).label(text="Target Scope", icon="FILTER")
    row_asset = layout.row(align=True)
    row_asset.use_property_split = False
    row_asset.scale_y = 1.15
    row_asset.prop(props, "active_asset", text="", icon="OUTLINER_COLLECTION")
    row_asset.operator("omnimesh.initialize_asset", text="", icon="ADD")

    active_val = props.active_asset or "ALL"
    if active_val == "ALL":
        avail = get_available_asset_names(context)
        if not avail:
            layout.label(text="↳ No Root Assets in Scene", icon="INFO")
            return []
        all_meshes = get_asset_base_meshes(context, "ALL")
        layout.label(
            text=f"↳ {_plural(len(avail), 'Asset', 'Assets')}, {_plural(len(all_meshes), 'LOD0 Mesh', 'LOD0 Meshes')}",
            icon="INFO",
        )
        return all_meshes
    if active_val == "AUTO":
        eff_name = resolve_effective_asset_name(context, props)
        base_meshes = get_asset_base_meshes(context, eff_name) if eff_name else []
        if base_meshes:
            layout.label(
                text=f"↳ '{eff_name}' ({_plural(len(base_meshes), 'Mesh', 'Meshes')})",
                icon="OUTLINER_COLLECTION",
            )
            return base_meshes
        raw_meshes = _get_selected_raw_meshes(context)
        if raw_meshes:
            layout.label(
                text=f"↳ Raw: '{eff_name}' ({_plural(len(raw_meshes), 'Mesh', 'Meshes')})",
                icon="MESH_DATA",
            )
        else:
            layout.label(text=f"↳ '{eff_name}' (0 Meshes)", icon="OUTLINER_COLLECTION")
        return base_meshes
    base_meshes = get_asset_base_meshes(context, active_val)
    layout.label(
        text=f"↳ '{active_val}' ({_plural(len(base_meshes), 'LOD0 Mesh', 'LOD0 Meshes')})",
        icon="CHECKMARK",
    )
    return base_meshes


class OMNIMESH_PT_main(Panel):
    """OmniMesh Central Single-Panel with horizontal icon tab navigation."""

    bl_label = "OmniMesh"
    bl_idname = "OMNIMESH_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "OmniMesh"
    bl_order = 0

    def draw(self, context: Any) -> None:
        if not bpy or not context or not self.layout:
            return
        layout = self.layout
        props, _, _ = resolve_lod_context(context)
        if props is None and context.scene is not None:
            props = getattr(context.scene, "lod_tool", None)
        if props is None:
            return

        grid = layout.grid_flow(row_major=True, columns=4, even_columns=True, even_rows=True, align=True)
        grid.scale_y = 1.3
        grid.prop(props, "ui_active_tab", expand=True, icon_only=True)
        layout.separator(factor=0.3)

        active_tab = props.ui_active_tab or "MODIFY"
        if active_tab == "IMPORT":
            _draw_tab_import(layout, context, props)
            return

        base_meshes = _draw_scope_banner(layout, context, props)
        has_valid_target = _has_valid_target(context, props, base_meshes)
        if not has_valid_target:
            layout.label(text="Select or initialize a target asset above.", icon="INFO")
        layout.separator()

        col_body = layout.column()
        col_body.enabled = has_valid_target
        if active_tab == "MODIFY":
            _draw_tab_modify(col_body, context, props)
        elif active_tab == "LODS":
            _draw_tab_lods(col_body, context, props, base_meshes=base_meshes)
        elif active_tab == "EXPORT":
            _draw_tab_export(col_body, context, props)


PRIMARY_PANELS = (OMNIMESH_PT_main,)
SUBPANEL_CLASSES: tuple[Any, ...] = ()
PANEL_CLASSES = PRIMARY_PANELS + POPOVER_CLASSES


def register_panel() -> None:
    register_classes(bpy, PANEL_CLASSES, logger_inst=logger)


def unregister_panel() -> None:
    unregister_classes(bpy, PANEL_CLASSES, logger_inst=logger)
