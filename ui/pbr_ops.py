# pyright: reportInvalidTypeForm=none
"""
PBR Texture Set Importer and Slot Auto-Matcher Operators.
Preset CRUD operations are modularized in ui.pbr_preset_ops and ui.preset_ops.
"""

import logging
import os
from typing import TYPE_CHECKING, Any

logger = logging.getLogger(__name__)

try:
    from ..core.exceptions import OmniMeshError
    from ..core.pbr_importer import BatchMaterialSlotMatcher, ShaderGraphBuilder
    from ..core.pbr_presets import DEFAULT_PRESET_ID, PBRImportPresetManager
    from ..core.texture_resolver import PBRTextureResolver
    from .lod_preset_ops import LOD_OT_delete_lod_preset  # noqa: F401
    from .pbr_preset_ops import (
        LOD_OT_add_export_preset_map,
        LOD_OT_add_preset_map,
        LOD_OT_delete_export_preset,
        LOD_OT_delete_export_preset_map,
        LOD_OT_delete_import_preset,
        LOD_OT_delete_preset_map,
        LOD_OT_duplicate_preset,
        LOD_OT_open_presets_directory,
        LOD_OT_reload_pbr_presets,
        LOD_OT_reset_pbr_preset,
        LOD_OT_save_export_preset,
    )
    from .rna_helpers import mock_prop
    from .utils import (
        get_lod0_mesh_objects,
        get_selected_mesh_objects,
        resolve_blend_data,
        resolve_lod_context,
        resolve_ui_path,
        safe_report,
    )
except (ImportError, ValueError):
    from core.exceptions import OmniMeshError
    from core.pbr_importer import BatchMaterialSlotMatcher, ShaderGraphBuilder
    from core.pbr_presets import DEFAULT_PRESET_ID, PBRImportPresetManager
    from core.texture_resolver import PBRTextureResolver
    from ui.lod_preset_ops import LOD_OT_delete_lod_preset  # noqa: F401
    from ui.pbr_preset_ops import (
        LOD_OT_add_export_preset_map,
        LOD_OT_add_preset_map,
        LOD_OT_delete_export_preset,
        LOD_OT_delete_export_preset_map,
        LOD_OT_delete_import_preset,
        LOD_OT_delete_preset_map,
        LOD_OT_duplicate_preset,
        LOD_OT_open_presets_directory,
        LOD_OT_reload_pbr_presets,
        LOD_OT_reset_pbr_preset,
        LOD_OT_save_export_preset,
    )
    from ui.rna_helpers import mock_prop
    from ui.utils import (
        get_lod0_mesh_objects,
        get_selected_mesh_objects,
        resolve_blend_data,
        resolve_lod_context,
        resolve_ui_path,
        safe_report,
    )

if TYPE_CHECKING:
    import bpy
    from bpy.props import BoolProperty, CollectionProperty, StringProperty
    from bpy.types import Operator, OperatorFileListElement
else:
    try:
        import bpy
        from bpy.props import BoolProperty, CollectionProperty, StringProperty
        from bpy.types import Operator, OperatorFileListElement
    except ImportError:
        bpy = None
        Operator = object
        OperatorFileListElement = object
        BoolProperty = mock_prop
        StringProperty = mock_prop
        CollectionProperty = mock_prop


def _resolve_pbr_op_props(context: Any) -> Any | None:
    props, _, _ = resolve_lod_context(context)
    if props is not None:
        return props
    scene = getattr(context, "scene", None)
    return getattr(scene, "lod_tool", None) if scene is not None else None


def _resolve_import_options(props: Any) -> tuple[str, bool, str]:
    """Reads AO blend mode, preserve_existing, and path_mode with safe defaults."""
    if props is None:
        return "MULTIPLY", True, "RELATIVE"
    ao_mode = str(getattr(props, "pbr_import_ao_mode", "MULTIPLY") or "MULTIPLY")
    preserve = bool(getattr(props, "pbr_import_preserve_existing", True))
    path_mode = str(getattr(props, "pbr_import_path_mode", "RELATIVE") or "RELATIVE")
    return ao_mode, preserve, path_mode


def _append_valid_dir(roots: list[str], candidate: str) -> None:
    if candidate and os.path.isdir(candidate) and candidate not in roots:
        roots.append(candidate)


def _collect_pbr_search_roots(context: Any, props: Any, directory: str, blend_filepath: str | None) -> list[str]:
    roots: list[str] = []
    if directory:
        _append_valid_dir(roots, resolve_ui_path(directory, context))
    if props is not None:
        for attr in ("pbr_import_directory", "engine_import_directory"):
            raw = getattr(props, attr, "")
            if raw:
                _append_valid_dir(roots, resolve_ui_path(raw, context))
    if blend_filepath:
        blend_dir = os.path.dirname(os.path.abspath(blend_filepath))
        _append_valid_dir(roots, blend_dir)
        _append_valid_dir(roots, os.path.dirname(blend_dir))
    return roots


def _resolve_target_lod0_meshes(context: Any) -> list[Any]:
    meshes = get_lod0_mesh_objects(context) or get_selected_mesh_objects(context)
    if meshes:
        return meshes
    scene = getattr(context, "scene", None)
    return [o for o in (getattr(scene, "objects", None) or ()) if o.type == "MESH"]


def _populate_empty_material_slots(
    lod0_meshes: list[Any],
    primary_dir: str,
    preset: dict[str, Any],
    props: Any,
    bdata: Any,
) -> int:
    """Wires PBR graphs for material slots lacking TEX_IMAGE nodes (caching dir scan per object)."""
    ao_mode, preserve, path_mode = _resolve_import_options(props)
    populated = 0
    for obj in lod0_meshes:
        empty_slots = []
        for slot in obj.material_slots or ():
            mat = slot.material
            if mat is None or not mat.use_nodes or mat.node_tree is None:
                continue
            if not any(n.type == "TEX_IMAGE" for n in mat.node_tree.nodes):
                empty_slots.append(slot)
        if not empty_slots:
            continue
        matched = BatchMaterialSlotMatcher.match_directory_to_slots(obj, primary_dir, preset=preset)
        if not matched:
            continue
        for slot in empty_slots:
            if slot.name not in matched:
                continue
            if ShaderGraphBuilder.build_pbr_graph(
                slot.material,
                matched[slot.name],
                preset=preset,
                preserve_existing=preserve,
                ao_blend_mode=ao_mode,
                path_mode=path_mode,
                blend_data=bdata,
            ):
                populated += 1
    return populated


def _format_unresolved_summary(summary: Any) -> str:
    unresolved_by_mat: dict[str, list[str]] = {}
    for unres in summary.unresolved:
        unresolved_by_mat.setdefault(unres.material_name, []).append(unres.expected_type)
        logger.warning(
            "Missing texture in material '%s' node '%s' (type: %s, original path: %s)",
            unres.material_name,
            unres.node_name,
            unres.expected_type,
            unres.original_filepath,
        )
    mat_details = ", ".join(f"'{m}' ({'/'.join(set(t))})" for m, t in list(unresolved_by_mat.items())[:3])
    if len(unresolved_by_mat) > 3:
        mat_details += f" +{len(unresolved_by_mat) - 3} more"
    return f"PBR Import: {len(summary.unresolved)} texture(s) missing in {mat_details}. Check console."


def _format_import_success(relinked: int, populated: int, mat_count: int, total_checked: int) -> str:
    if relinked > 0 and populated > 0:
        return (
            f"PBR Import: {relinked} texture(s) relinked and "
            f"{populated} material(s) populated across {mat_count} LOD0 material(s)."
        )
    if relinked > 0:
        return f"PBR Import: {relinked} texture(s) relinked across {mat_count} LOD0 material(s)."
    if populated > 0:
        return f"PBR Import: {populated} material(s) populated from folder across {mat_count} LOD0 material(s)."
    return f"PBR Import: All {total_checked} textures verified and valid."


def _resolve_or_create_slot_material(active_obj: Any, slot_name: str, bdata: Any) -> Any:
    target_slot = next((s for s in active_obj.material_slots if s.name == slot_name), None)
    if target_slot is not None and target_slot.material is not None:
        return target_slot.material
    slot_mat = bdata.materials.new(name=slot_name)
    slot_mat.use_nodes = True
    if target_slot is not None:
        target_slot.material = slot_mat
        return slot_mat
    empty_slot = next((s for s in active_obj.material_slots if s.material is None), None)
    if empty_slot is not None:
        empty_slot.material = slot_mat
    else:
        active_obj.data.materials.append(slot_mat)
    return slot_mat


class LOD_OT_import_pbr_set(Operator):
    """Inspect and resolve PBR textures across all LOD0 materials using the active preset."""

    bl_idname = "omnimesh.import_pbr_set"
    bl_label = "Import PBR Textures"
    bl_description = "Choose a texture folder and wire matching PBR maps into LOD0 materials using the active preset"
    bl_options = {"REGISTER", "UNDO"}

    directory: StringProperty(subtype="DIR_PATH", default="", options={"PATH_SUPPORTS_BLEND_RELATIVE"})
    filter_folder: BoolProperty(default=True, options={"HIDDEN"})
    files: CollectionProperty(type=OperatorFileListElement)

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        bdata = resolve_blend_data(context)
        if bdata is None:
            safe_report(self, {"ERROR"}, "BlendData is not available for PBR import.")
            return {"CANCELLED"}

        props = _resolve_pbr_op_props(context)
        blend_fp = getattr(bdata, "filepath", None)
        blend_file = blend_fp if isinstance(blend_fp, str) and blend_fp else None
        search_roots = _collect_pbr_search_roots(context, props, self.directory, blend_file)
        if not search_roots:
            safe_report(self, {"WARNING"}, "No texture or project directory found. Please specify a folder.")
            return {"CANCELLED"}
        if props is not None and hasattr(props, "pbr_import_directory"):
            props.pbr_import_directory = search_roots[0]

        lod0_meshes = _resolve_target_lod0_meshes(context)
        if not lod0_meshes:
            safe_report(self, {"WARNING"}, "No LOD0 or target mesh objects found in scene.")
            return {"CANCELLED"}

        unique_materials = PBRTextureResolver.extract_unique_materials_from_objects(lod0_meshes)
        asset_name = (props.export_base_name if props is not None else "") or lod0_meshes[0].name.split("_LOD")[
            0
        ].split("_Collider")[0]
        preset_id = (props.pbr_import_preset if props is not None else "") or DEFAULT_PRESET_ID
        preset = PBRImportPresetManager.get_preset(preset_id)

        try:
            summary = PBRTextureResolver.resolve_material_textures(
                materials=unique_materials,
                search_roots=search_roots,
                asset_name=asset_name,
                preset=preset,
                blend_filepath=blend_file,
                make_relative=True,
                blend_data=bdata,
            )
            populated_slots = _populate_empty_material_slots(lod0_meshes, search_roots[0], preset, props, bdata)
        except (OmniMeshError, OSError, ValueError) as exc:
            err_msg = f"PBR Import failed: {exc}"
            if props is not None and hasattr(props, "last_pbr_import_summary"):
                props.last_pbr_import_summary = err_msg
            safe_report(self, {"ERROR"}, err_msg)
            return {"CANCELLED"}

        if summary.has_errors:
            err_msg = _format_unresolved_summary(summary)
            if props is not None and hasattr(props, "last_pbr_import_summary"):
                props.last_pbr_import_summary = err_msg
            safe_report(self, {"ERROR"}, err_msg)
            return {"FINISHED"}

        msg = _format_import_success(
            summary.relinked, populated_slots, len(unique_materials), summary.total_nodes_checked
        )
        if props is not None and hasattr(props, "last_pbr_import_summary"):
            props.last_pbr_import_summary = msg
        safe_report(self, {"INFO"}, msg)
        return {"FINISHED"}

    def invoke(self, context: Any, event: Any) -> set[Any]:
        wm = getattr(context, "window_manager", None) if context else None
        if not bpy or wm is None:
            return {"CANCELLED"}
        props = _resolve_pbr_op_props(context)
        pbr_dir = props.pbr_import_directory if props is not None else ""
        if pbr_dir:
            abs_p = resolve_ui_path(pbr_dir, context)
            if abs_p and os.path.isdir(abs_p):
                self.directory = abs_p
        if not self.directory:
            bdata = resolve_blend_data(context)
            blend_fp = getattr(bdata, "filepath", None) if bdata is not None else None
            if isinstance(blend_fp, str) and blend_fp:
                blend_dir = os.path.dirname(os.path.abspath(blend_fp))
                if os.path.isdir(blend_dir):
                    self.directory = blend_dir
        wm.fileselect_add(self)
        return {"RUNNING_MODAL"}


class LOD_OT_auto_match_pbr_folder(Operator):
    """Scan directory and match texture sets to mesh material slots using active preset."""

    bl_idname = "omnimesh.auto_match_pbr_folder"
    bl_label = "Auto-Match PBR Folder"
    bl_description = "Scan a folder and automatically assign matching PBR texture sets to LOD0 materials"
    bl_options = {"REGISTER", "UNDO"}

    directory: StringProperty(subtype="DIR_PATH", default="", options={"PATH_SUPPORTS_BLEND_RELATIVE"})

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        props = _resolve_pbr_op_props(context)
        bdata = resolve_blend_data(context)
        if bdata is None:
            safe_report(self, {"ERROR"}, "BlendData is not available for PBR auto-match.")
            return {"CANCELLED"}

        active_obj = getattr(context, "active_object", None)
        if active_obj is None or active_obj.type != "MESH":
            safe_report(self, {"WARNING"}, "Please select a target mesh object.")
            return {"CANCELLED"}

        raw_folder = self.directory or (props.pbr_import_directory if props is not None else "")
        folder_to_scan = resolve_ui_path(raw_folder, context)
        if not folder_to_scan or not os.path.isdir(folder_to_scan):
            safe_report(self, {"WARNING"}, "Please choose a valid directory.")
            return {"CANCELLED"}
        if props is not None and hasattr(props, "pbr_import_directory"):
            props.pbr_import_directory = folder_to_scan

        preset_id = (props.pbr_import_preset if props is not None else "") or DEFAULT_PRESET_ID
        preset = PBRImportPresetManager.get_preset(preset_id)
        ao_mode, preserve, path_mode = _resolve_import_options(props)
        try:
            matched = BatchMaterialSlotMatcher.match_directory_to_slots(active_obj, folder_to_scan, preset=preset)
            if not matched:
                safe_report(self, {"WARNING"}, "No texture sets matched object material slots.")
                return {"CANCELLED"}
            count = 0
            for slot_name, tex_dict in matched.items():
                if not tex_dict:
                    continue
                slot_mat = _resolve_or_create_slot_material(active_obj, slot_name, bdata)
                if ShaderGraphBuilder.build_pbr_graph(
                    slot_mat,
                    tex_dict,
                    preset=preset,
                    preserve_existing=preserve,
                    ao_blend_mode=ao_mode,
                    path_mode=path_mode,
                    blend_data=bdata,
                ):
                    count += 1
        except (OmniMeshError, OSError, ValueError) as exc:
            safe_report(self, {"ERROR"}, f"PBR auto-match failed: {exc}")
            return {"CANCELLED"}

        safe_report(self, {"INFO"}, f"Matched {count} material slot(s) using '{preset.get('name', preset_id)}'.")
        return {"FINISHED"}

    def invoke(self, context: Any, event: Any) -> set[Any]:
        wm = getattr(context, "window_manager", None) if context else None
        if not bpy or wm is None:
            return {"CANCELLED"}
        props = _resolve_pbr_op_props(context)
        imp_dir = props.pbr_import_directory if props is not None else ""
        if imp_dir:
            abs_dir = resolve_ui_path(imp_dir, context)
            if abs_dir and os.path.isdir(abs_dir):
                self.directory = abs_dir
                return self.execute(context)
        wm.fileselect_add(self)
        return {"RUNNING_MODAL"}


PBR_OPERATOR_CLASSES = (
    LOD_OT_import_pbr_set,
    LOD_OT_auto_match_pbr_folder,
)

__all__ = [
    "PBR_OPERATOR_CLASSES",
    "LOD_OT_import_pbr_set",
    "LOD_OT_auto_match_pbr_folder",
    "LOD_OT_reload_pbr_presets",
    "LOD_OT_reset_pbr_preset",
    "LOD_OT_duplicate_preset",
    "LOD_OT_add_preset_map",
    "LOD_OT_delete_preset_map",
    "LOD_OT_add_export_preset_map",
    "LOD_OT_delete_export_preset_map",
    "LOD_OT_open_presets_directory",
    "LOD_OT_save_export_preset",
    "LOD_OT_delete_import_preset",
    "LOD_OT_delete_export_preset",
]
