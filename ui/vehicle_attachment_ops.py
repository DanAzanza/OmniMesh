# pyright: reportInvalidTypeForm=none
"""
MSFS 2024 Modular Attachments & Submodels Viewport Operators.
Provides operators for importing, representing, and synchronizing
MSFS 2024 attached_objects.cfg attachment hotspots and submodels.
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Any, Optional

try:
    from ..core.exceptions import OmniMeshError
    from ..core.msfs.attachments_cst import MSFSAttachmentsCST
    from ..core.msfs.models import SimAttachmentPoint
    from ..core.msfs.transforms import (
        blender_empty_rotation_to_msfs_pbh,
        blender_to_msfs,
        msfs_pbh_to_blender_empty_rotation,
        msfs_to_blender,
    )
    from ..core.units import get_parent_world_scale, get_scene_unit_scale
    from .rna_helpers import mock_prop, register_classes, unregister_classes
    from .utils import (
        get_or_create_engine_import_collection,
        resolve_blend_data,
        resolve_effective_asset_name,
        safe_report,
    )
    from .vehicle_helpers import (
        acquire_updated_depsgraph,
        apply_object_parent,
        get_lod_tool_props,
        read_attachment_local_matrix,
        resolve_cfg_filepath,
    )
except (ImportError, ValueError):
    from core.exceptions import OmniMeshError
    from core.msfs.attachments_cst import MSFSAttachmentsCST
    from core.msfs.models import SimAttachmentPoint
    from core.msfs.transforms import (
        blender_empty_rotation_to_msfs_pbh,
        blender_to_msfs,
        msfs_pbh_to_blender_empty_rotation,
        msfs_to_blender,
    )
    from core.units import get_parent_world_scale, get_scene_unit_scale
    from ui.rna_helpers import mock_prop, register_classes, unregister_classes
    from ui.utils import (
        get_or_create_engine_import_collection,
        resolve_blend_data,
        resolve_effective_asset_name,
        safe_report,
    )
    from ui.vehicle_helpers import (
        acquire_updated_depsgraph,
        apply_object_parent,
        get_lod_tool_props,
        read_attachment_local_matrix,
        resolve_cfg_filepath,
    )

if TYPE_CHECKING:
    import bpy
    from bpy.props import StringProperty
    from bpy.types import Collection, Object, Operator
else:
    try:
        import bpy
        from bpy.props import StringProperty
        from bpy.types import Collection, Object, Operator
    except ImportError:
        bpy = None
        Collection = object
        Object = object
        Operator = object
        StringProperty = mock_prop

logger = logging.getLogger(__name__)


def find_attachments_collection(context: Any, asset_name: str = "", is_interior: bool = False) -> Optional[Collection]:
    """Finds existing attachments collection scoped by asset name and role."""
    if not bpy:
        return None
    bdata = resolve_blend_data(context)
    if bdata is None:
        return None
    props = get_lod_tool_props(context)
    target_asset = asset_name or resolve_effective_asset_name(context, props)
    if is_interior and not target_asset.endswith("_Interior"):
        target_asset = f"{target_asset}_Interior"
    cfg_col = bdata.collections.get(f"{target_asset}_Config")
    if cfg_col is not None and hasattr(cfg_col, "children"):
        att = cfg_col.children.get(f"{target_asset}_Attachments")
        if att is not None:
            return att
    return bdata.collections.get(f"{target_asset}_Attachments")


def get_or_create_attachments_collection(
    context: Any, asset_name: str = "", is_interior: bool = False
) -> Optional[Collection]:
    """Ensures dedicated attachments collection exists under {AssetName}_Config."""
    if not bpy or not context:
        return None
    props = get_lod_tool_props(context)
    target_asset = asset_name or resolve_effective_asset_name(context, props)
    if is_interior and not target_asset.endswith("_Interior"):
        target_asset = f"{target_asset}_Interior"
    return get_or_create_engine_import_collection(context, target_asset, "ATTACHMENTS")


def _find_bone_ci(armature_data: Any, clean_socket: str) -> Optional[str]:
    bone = armature_data.bones.get(clean_socket)
    if bone is not None:
        return bone.name
    clean_lower = clean_socket.lower()
    for b in armature_data.bones:
        if b.name.lower() == clean_lower:
            return b.name
    return None


def find_mounting_socket_node(
    context: Any, socket_name: str, asset_name: str = ""
) -> tuple[Optional[Object], Optional[str]]:
    """Searches for an attachment socket node (Empty or Armature Bone) by name."""
    if not bpy or not socket_name:
        return None, None
    bdata = resolve_blend_data(context)
    if bdata is None:
        return None, None
    clean_socket = socket_name.strip()
    obj = bdata.objects.get(clean_socket)
    if obj is None:
        clean_lower = clean_socket.lower()
        obj = next((o for o in bdata.objects if o.name.lower() == clean_lower), None)
    if obj is not None:
        return obj, None
    for o in bdata.objects:
        if o.type == "ARMATURE" and isinstance(o.data, bpy.types.Armature):
            bone_name = _find_bone_ci(o.data, clean_socket)
            if bone_name is not None:
                return o, bone_name
    return None, None


def _upsert_attachment_empty(
    context: Any,
    bdata: Any,
    target_col: Any,
    att: Any,
    idx: int,
    asset_name: str,
    unit_scale: float,
    *,
    auto_parent: bool,
) -> None:
    node_name = att.attach_to_node or att.alias or f"Attachment_{idx}"
    empty_name = f"ATT_{node_name}"
    existing = next((o for o in target_col.objects if o.get("msfs_id") == att.point_id or o.name == empty_name), None)
    if existing is not None:
        empty = existing
        empty.name = empty_name
    else:
        empty = bdata.objects.new(empty_name, None)
        target_col.objects.link(empty)

    empty.empty_display_type = "ARROWS"
    empty.empty_display_size = 0.15 / (unit_scale if unit_scale > 0.0 else 1.0)
    local_pos_m = msfs_to_blender(*att.attach_offset_ft, unit_scale=unit_scale)
    local_rot_rad = msfs_pbh_to_blender_empty_rotation(*att.attach_pbh_deg)

    if auto_parent and att.attach_to_node:
        parent_obj, parent_bone = find_mounting_socket_node(context, att.attach_to_node, asset_name)
        if parent_obj is not None and empty != parent_obj:
            apply_object_parent(empty, parent_obj, parent_bone)
    psx, psy, psz = get_parent_world_scale(empty.parent)
    empty.location = (local_pos_m[0] / psx, local_pos_m[1] / psy, local_pos_m[2] / psz)
    empty.rotation_mode = "XYZ"
    empty.rotation_euler = local_rot_rad
    if abs(att.attach_scale - 1.0) > 1e-4:
        empty.scale = (att.attach_scale, att.attach_scale, att.attach_scale)

    empty["msfs_id"] = att.point_id
    empty["msfs_type"] = "ATTACHMENT"
    empty["msfs_section"] = att.section
    empty["msfs_attachment_root"] = att.attachment_root
    empty["msfs_attachment_path"] = att.attachment_path
    empty["msfs_attach_to_model"] = att.attach_to_model
    empty["msfs_attach_to_node"] = att.attach_to_node
    empty["msfs_alias"] = att.alias
    empty["msfs_attach_scale"] = att.attach_scale


def import_msfs_attachments_file(context: Any, cfg_path: str) -> int:
    """Parse ``attached_objects.cfg`` and create/update Blender attachment hotspot empties."""
    if not bpy or not context or not cfg_path or not os.path.isfile(cfg_path):
        return 0
    bdata = resolve_blend_data(context)
    if bdata is None:
        return 0
    props = get_lod_tool_props(context)
    msfs_cfg = getattr(props, "msfs_configs", None) if props is not None else None
    config = MSFSAttachmentsCST.parse_attachments_file(cfg_path)
    asset_name = resolve_effective_asset_name(context, props)
    ext_col = get_or_create_attachments_collection(context, asset_name, is_interior=False)
    inte_col = get_or_create_attachments_collection(context, asset_name, is_interior=True)
    unit_scale = get_scene_unit_scale(getattr(context, "scene", None))
    auto_parent = bool(getattr(msfs_cfg, "auto_parent_to_socket", True))

    imported_count = 0
    for att in config.attachments:
        is_interior = att.attach_to_model.lower() == "interior"
        target_col = inte_col if (is_interior and inte_col) else ext_col
        if target_col is None:
            continue
        _upsert_attachment_empty(
            context, bdata, target_col, att, imported_count, asset_name, unit_scale, auto_parent=auto_parent
        )
        imported_count += 1
    if msfs_cfg is not None:
        msfs_cfg.attached_objects_cfg_path = cfg_path
        msfs_cfg.attachment_status = f"Imported {imported_count} attachments"
    return imported_count


def _collect_attachment_export_data(
    candidate_objs: list[Any],
    depsgraph: Any,
    unit_scale: float,
) -> tuple[
    dict[str, tuple[float, float, float]],
    dict[str, tuple[float, float, float]],
    list[tuple[Any, SimAttachmentPoint]],
]:
    updated_points: dict[str, tuple[float, float, float]] = {}
    updated_rotations: dict[str, tuple[float, float, float]] = {}
    synthesized: list[tuple[Any, SimAttachmentPoint]] = []
    for obj in candidate_objs:
        idx = len(synthesized)
        point_id = obj.get("msfs_id") or f"ATTACHMENTS:[sim_attachment.{idx}]"
        section = obj.get("msfs_section") or f"sim_attachment.{idx}"
        m_local = read_attachment_local_matrix(obj, depsgraph)
        local_trans = m_local.to_translation()
        local_rot = m_local.to_euler("XYZ")
        psx, psy, psz = get_parent_world_scale(obj.parent)
        rel_ft = blender_to_msfs(local_trans.x * psx, local_trans.y * psy, local_trans.z * psz, unit_scale=unit_scale)
        pbh_deg = blender_empty_rotation_to_msfs_pbh(local_rot.x, local_rot.y, local_rot.z)
        updated_points[point_id] = rel_ft
        updated_points[section] = rel_ft
        updated_rotations[point_id] = pbh_deg
        updated_rotations[section] = pbh_deg

        raw_scale = obj.get("msfs_attach_scale")
        attach_scale = 1.0 if raw_scale is None else float(raw_scale)
        att_pt = SimAttachmentPoint(
            point_id=point_id,
            section=section,
            key=section,
            point_type="ATTACHMENT",
            name_tag=str(obj.get("msfs_attach_to_node") or obj.name),
            attachment_path=str(obj.get("msfs_attachment_path") or ""),
            attachment_root=str(obj.get("msfs_attachment_root") or ""),
            attach_to_model=str(obj.get("msfs_attach_to_model") or "Interior"),
            attach_to_node=str(obj.get("msfs_attach_to_node") or ""),
            alias=str(obj.get("msfs_alias") or ""),
            attach_scale=attach_scale,
            attach_offset_ft=rel_ft,
            attach_pbh_deg=pbh_deg,
        )
        synthesized.append((obj, att_pt))
    return updated_points, updated_rotations, synthesized


def _assign_sequential_attachment_indices(
    config: Any,
    synthesized_pairs: list[tuple[Any, SimAttachmentPoint]],
    updated_points: dict[str, tuple[float, float, float]],
    updated_rotations: dict[str, tuple[float, float, float]],
) -> None:
    existing_sections_lower = {(a.section or "").lower() for a in config.attachments}
    existing_indices = {
        int(sec.split(".", 1)[1])
        for sec in existing_sections_lower
        if sec.startswith("sim_attachment.") and sec.split(".", 1)[1].isdigit()
    }
    next_idx = max(existing_indices) + 1 if existing_indices else 0
    for obj, att in synthesized_pairs:
        sec_lower = (att.section or "").lower()
        if not sec_lower.startswith("sim_attachment."):
            continue
        suffix = sec_lower.split(".", 1)[1]
        if suffix.isdigit() or sec_lower in existing_sections_lower:
            continue
        new_sec = f"sim_attachment.{next_idx}"
        next_idx += 1
        old_id, old_sec = att.point_id, att.section
        att.section = new_sec
        att.key = new_sec
        att.point_id = f"ATTACHMENTS:{new_sec}"
        obj["msfs_id"] = att.point_id
        obj["msfs_section"] = new_sec
        if old_id in updated_points:
            updated_points[att.point_id] = updated_points.pop(old_id)
        if old_sec in updated_points:
            updated_points[new_sec] = updated_points.pop(old_sec)
        if old_id in updated_rotations:
            updated_rotations[att.point_id] = updated_rotations.pop(old_id)
        if old_sec in updated_rotations:
            updated_rotations[new_sec] = updated_rotations.pop(old_sec)


class OMNIMESH_OT_import_msfs_attachments(Operator):
    """Parses attached_objects.cfg and creates visual empties for MSFS modular attachment hotspots."""

    bl_idname = "omnimesh.import_msfs_attachments"
    bl_label = "Import Attachments"
    bl_description = "Parse attached_objects.cfg and spawn attachment hotspot empties parented to mounting sockets"
    bl_options = {"REGISTER", "UNDO"}

    filepath: StringProperty(
        name="attached_objects.cfg Path",
        subtype="FILE_PATH",
        default="",
        options={"PATH_SUPPORTS_BLEND_RELATIVE"},
    )

    @classmethod
    def poll(cls, context: Any) -> bool:
        if not bpy or not context:
            return False
        props = get_lod_tool_props(context)
        msfs_cfg = getattr(props, "msfs_configs", None) if props is not None else None
        p = resolve_cfg_filepath("", msfs_cfg.attached_objects_cfg_path if msfs_cfg else "", context)
        return bool(p and os.path.isfile(p))

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        props = get_lod_tool_props(context)
        msfs_cfg = getattr(props, "msfs_configs", None) if props is not None else None
        cfg_path = resolve_cfg_filepath(self.filepath, msfs_cfg.attached_objects_cfg_path if msfs_cfg else "", context)
        if not cfg_path or not os.path.isfile(cfg_path):
            safe_report(self, {"ERROR"}, "Valid attached_objects.cfg file not specified.")
            return {"CANCELLED"}
        try:
            imported_count = import_msfs_attachments_file(context, cfg_path)
        except (OmniMeshError, OSError, ValueError, RuntimeError) as exc:
            safe_report(self, {"ERROR"}, f"Failed to parse attached_objects.cfg: {exc}")
            return {"CANCELLED"}
        safe_report(
            self,
            {"INFO"},
            f"Successfully imported {imported_count} modular attachments from {os.path.basename(cfg_path)}",
        )
        return {"FINISHED"}


class OMNIMESH_OT_export_msfs_attachments(Operator):
    """Syncs modified Blender attachment hotspot transforms back to attached_objects.cfg."""

    bl_idname = "omnimesh.export_msfs_attachments"
    bl_label = "Sync Attachments to CFG"
    bl_description = "Sync modified Blender attachment transforms back into attached_objects.cfg with automatic backup"
    bl_options = {"REGISTER"}

    filepath: StringProperty(
        name="Destination CFG Path",
        subtype="FILE_PATH",
        default="",
        options={"PATH_SUPPORTS_BLEND_RELATIVE"},
    )

    @classmethod
    def poll(cls, context: Any) -> bool:
        if not bpy or not context:
            return False
        props = get_lod_tool_props(context)
        msfs_cfg = getattr(props, "msfs_configs", None) if props is not None else None
        p = resolve_cfg_filepath("", msfs_cfg.attached_objects_cfg_path if msfs_cfg else "", context)
        return bool(p and (os.path.isfile(p) or (p.endswith(".cfg") and os.path.isdir(os.path.dirname(p)))))

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        props = get_lod_tool_props(context)
        msfs_cfg = getattr(props, "msfs_configs", None) if props is not None else None
        cfg_path = resolve_cfg_filepath(self.filepath, msfs_cfg.attached_objects_cfg_path if msfs_cfg else "", context)
        if not cfg_path:
            safe_report(self, {"ERROR"}, "No target attached_objects.cfg path specified.")
            return {"CANCELLED"}
        bdata = resolve_blend_data(context)
        if bdata is None:
            safe_report(self, {"ERROR"}, "BlendData is not available for exporting attachments.")
            return {"CANCELLED"}

        asset_name = resolve_effective_asset_name(context, props)
        candidate_objs = [
            o
            for is_int in (False, True)
            if (col := find_attachments_collection(context, asset_name, is_interior=is_int)) is not None
            for o in col.objects
            if o.get("msfs_type") == "ATTACHMENT"
        ]
        if not candidate_objs:
            candidate_objs = [o for o in bdata.objects if o.get("msfs_type") == "ATTACHMENT"]
        if not candidate_objs:
            safe_report(self, {"WARNING"}, "No attachment hotspot empties found in scene to synchronize.")
            return {"CANCELLED"}

        depsgraph = acquire_updated_depsgraph(context)
        unit_scale = get_scene_unit_scale(getattr(context, "scene", None))
        updated_points, updated_rotations, synth_pairs = _collect_attachment_export_data(
            candidate_objs, depsgraph, unit_scale
        )
        synthesized_attachments = [att for _, att in synth_pairs]
        try:
            config = (
                MSFSAttachmentsCST.parse_attachments_file(cfg_path)
                if os.path.isfile(cfg_path)
                else MSFSAttachmentsCST.build_new_config(attachments=synthesized_attachments)
            )
            _assign_sequential_attachment_indices(config, synth_pairs, updated_points, updated_rotations)
            backup_file = MSFSAttachmentsCST.serialize_and_save(
                config=config,
                updated_points=updated_points,
                updated_rotations=updated_rotations,
                new_attachments=synthesized_attachments,
                target_path=cfg_path,
            )
        except (OmniMeshError, OSError, ValueError, RuntimeError) as exc:
            safe_report(self, {"ERROR"}, f"Failed writing attached_objects.cfg: {exc}")
            return {"CANCELLED"}

        msg = f"Synchronized {len(candidate_objs)} attachments to {os.path.basename(cfg_path)}"
        if backup_file:
            msg += f" (Backup: {os.path.basename(backup_file)})"
        if msfs_cfg is not None:
            msfs_cfg.attachment_status = msg
        safe_report(self, {"INFO"}, msg)
        return {"FINISHED"}


class OMNIMESH_OT_add_vehicle_attachment(Operator):
    """Spawns a new modular attachment hotspot Empty at 3D cursor or active socket node."""

    bl_idname = "omnimesh.add_vehicle_attachment"
    bl_label = "Add Attachment Hotspot"
    bl_description = "Spawn a new modular attachment Empty with socket and attach properties"
    bl_options = {"REGISTER", "UNDO"}

    alias: StringProperty(name="Alias", default="Instrument")
    attachment_path: StringProperty(name="Submodel XML", default="")
    attach_to_model: StringProperty(name="Target Model", default="Interior")

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        bdata = resolve_blend_data(context)
        if bdata is None:
            safe_report(self, {"ERROR"}, "BlendData is not available for creating attachment hotspot.")
            return {"CANCELLED"}
        props = get_lod_tool_props(context)
        asset_name = resolve_effective_asset_name(context, props)
        target_col = get_or_create_attachments_collection(
            context, asset_name, is_interior=(self.attach_to_model.lower() == "interior")
        )
        if target_col is None:
            safe_report(self, {"ERROR"}, "Could not resolve target attachments collection.")
            return {"CANCELLED"}

        active_obj = getattr(context, "active_object", None)
        socket_name = ""
        parent_bone = ""
        parent_obj = None
        if active_obj is not None:
            o_name_up = active_obj.name.upper()
            if o_name_up.startswith("ATTACH_") or "ATTACH_POINT" in o_name_up:
                socket_name, parent_obj = active_obj.name, active_obj
            elif active_obj.type == "ARMATURE" and getattr(context, "active_pose_bone", None) is not None:
                socket_name = context.active_pose_bone.name
                parent_bone = socket_name
                parent_obj = active_obj

        empty = bdata.objects.new(f"ATT_{self.alias}", None)
        target_col.objects.link(empty)
        empty.empty_display_type = "ARROWS"
        empty.empty_display_size = 0.15
        if parent_obj is not None:
            apply_object_parent(empty, parent_obj, parent_bone or None)
            empty.location = (0.0, 0.0, 0.0)
            empty.rotation_euler = (0.0, 0.0, 0.0)
        else:
            empty.location = context.scene.cursor.location

        empty["msfs_id"] = f"ATTACHMENTS:[sim_attachment.{self.alias}]"
        empty["msfs_type"] = "ATTACHMENT"
        empty["msfs_section"] = f"sim_attachment.{self.alias}"
        empty["msfs_attachment_root"] = ""
        empty["msfs_attachment_path"] = self.attachment_path
        empty["msfs_attach_to_model"] = self.attach_to_model
        empty["msfs_attach_to_node"] = socket_name
        empty["msfs_alias"] = self.alias
        empty["msfs_attach_scale"] = 1.0

        try:
            bpy.ops.object.select_all(action="DESELECT")
        except (RuntimeError, AttributeError) as exc:
            logger.debug("Skipped select_all(DESELECT) in non-Object mode: %s", exc)
        empty.select_set(True)
        vl = getattr(context, "view_layer", None)
        if vl is not None and getattr(vl, "objects", None) is not None:
            vl.objects.active = empty
        safe_report(self, {"INFO"}, f"Created attachment hotspot {empty.name}")
        return {"FINISHED"}


classes = (
    OMNIMESH_OT_import_msfs_attachments,
    OMNIMESH_OT_export_msfs_attachments,
    OMNIMESH_OT_add_vehicle_attachment,
)


def register() -> None:
    register_classes(bpy, classes, logger_inst=logger)


def unregister() -> None:
    unregister_classes(bpy, classes, logger_inst=logger)


__all__ = [
    "OMNIMESH_OT_import_msfs_attachments",
    "OMNIMESH_OT_export_msfs_attachments",
    "OMNIMESH_OT_add_vehicle_attachment",
    "find_attachments_collection",
    "get_or_create_attachments_collection",
    "find_mounting_socket_node",
    "import_msfs_attachments_file",
    "register",
    "unregister",
]
