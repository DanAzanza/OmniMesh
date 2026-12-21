# pyright: reportInvalidTypeForm=none
"""Topology Repair and Material Cleanup Operators."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import bmesh
    import bpy
    from bpy.types import Operator
else:
    try:
        import bmesh
        import bpy
        from bpy.types import Operator
    except ImportError:
        bpy = None
        bmesh = None
        Operator = object

try:
    from ..core.exceptions import OmniMeshError
    from ..core.hierarchy import LayerCollectionGuard
    from ..core.materials import MaterialCleanOptions, MaterialOptimizer
    from ..core.mesh_merge import merge_static_lod0_meshes
    from ..core.modifiers import ModifierManager
    from ..core.occlusion import HardenedOcclusionCuller
    from ..core.pivot import PivotPreservationEngine
    from ..core.sanitizer import MeshSanitizer, SanitizeOptions
    from .utils import (
        get_asset_base_meshes,
        get_available_asset_names,
        get_lod0_mesh_objects,
        get_selected_mesh_objects,
        resolve_blend_data,
        resolve_effective_asset_name,
        resolve_lod_context,
        safe_report,
    )
except (ImportError, ValueError):
    from core.exceptions import OmniMeshError
    from core.hierarchy import LayerCollectionGuard
    from core.materials import MaterialCleanOptions, MaterialOptimizer
    from core.mesh_merge import merge_static_lod0_meshes
    from core.modifiers import ModifierManager
    from core.occlusion import HardenedOcclusionCuller
    from core.pivot import PivotPreservationEngine
    from core.sanitizer import MeshSanitizer, SanitizeOptions
    from ui.utils import (
        get_asset_base_meshes,
        get_available_asset_names,
        get_lod0_mesh_objects,
        get_selected_mesh_objects,
        resolve_blend_data,
        resolve_effective_asset_name,
        resolve_lod_context,
        safe_report,
    )


def _resolve_cleanup_props(context: Any) -> Any | None:
    props, _, _ = resolve_lod_context(context)
    if props is not None:
        return props
    scene = getattr(context, "scene", None)
    return getattr(scene, "lod_tool", None) if scene is not None else None


def _resolve_target_meshes(context: Any) -> list[Any]:
    return get_lod0_mesh_objects(context) or get_selected_mesh_objects(context)


def _transform_skip_reason(obj: Any) -> str | None:
    """Returns a human-readable skip reason when transforms cannot be safely applied."""
    mesh_data = obj.data
    if mesh_data is None:
        return "no mesh data"
    users = mesh_data.users
    if isinstance(users, int) and users > 1:
        return "multi-user"
    if mesh_data.shape_keys:
        return "shape keys"
    anim_data = obj.animation_data
    if anim_data is not None and anim_data.action:
        return "animated"
    return None


def _object_needs_transform_apply(obj: Any) -> bool:
    reason = _transform_skip_reason(obj)
    if reason is not None:
        if reason != "no mesh data":
            logger.warning("Skipping transform apply on %s: %s", obj.name, reason)
        return False
    s = obj.scale
    r = obj.rotation_euler
    needs_scale = False
    if s is not None:
        try:
            needs_scale = abs(float(s.x) - 1.0) > 1e-4 or abs(float(s.y) - 1.0) > 1e-4 or abs(float(s.z) - 1.0) > 1e-4
        except (TypeError, ValueError, AttributeError) as exc:
            logger.debug("Failed checking scale threshold on %s: %s", obj.name, exc)
    needs_rot = False
    if r is not None:
        try:
            needs_rot = abs(float(r.x)) > 1e-4 or abs(float(r.y)) > 1e-4 or abs(float(r.z)) > 1e-4
        except (TypeError, ValueError, AttributeError) as exc:
            logger.debug("Failed checking rotation threshold on %s: %s", obj.name, exc)
    return needs_scale or needs_rot


def _apply_object_transform(context: Any, obj: Any) -> bool:
    """Applies rotation & scale on a single object, restoring previous active object."""
    vl = getattr(context, "view_layer", None)
    vl_objs = getattr(vl, "objects", None) if vl is not None else None
    prev_active = vl_objs.active if vl_objs is not None else None
    try:
        if hasattr(context, "temp_override"):
            with context.temp_override(active_object=obj, object=obj, selected_objects=[obj]):
                bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
            return True
        if vl_objs is not None:
            vl_objs.active = obj
        bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
        return True
    except (RuntimeError, TypeError, AttributeError) as exc:
        logger.warning("Could not apply transform on %s: %s", obj.name, exc)
        return False
    finally:
        if vl_objs is not None and vl_objs.active != prev_active:
            try:
                vl_objs.active = prev_active
            except (ReferenceError, AttributeError, RuntimeError) as exc:
                logger.debug("Could not restore active object: %s", exc)


def _isolate_single_user_mesh(obj: Any) -> None:
    """Duplicates shared mesh datablocks (CoW) before destructive topology mutation."""
    mesh_data = obj.data
    if mesh_data is None:
        return
    users = mesh_data.users
    if isinstance(users, int) and users > 1 and hasattr(mesh_data, "copy"):
        obj.data = mesh_data.copy()


def _sanitize_single_mesh(
    obj: Any,
    props: Any,
    weld_dist: float,
    *,
    cull_interior: bool,
    ray_density: int,
    eval_alpha: bool,
) -> dict[str, int]:
    """Runs topology sanitization and optional occlusion culling on one mesh object."""
    _isolate_single_user_mesh(obj)
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        res = MeshSanitizer.sanitize_mesh_full(
            bm,
            options=SanitizeOptions(
                epsilon_merge=weld_dist,
                w_crit=0.0,
                enable_weld=bool(props.cleanup_enable_weld),
                enable_split_non_manifold=bool(props.cleanup_enable_split_non_manifold),
                enable_fill_holes=bool(props.cleanup_enable_fill_holes),
                hole_max_edges=int(props.cleanup_hole_max_edges),
                enable_triangulate_ngons=bool(props.cleanup_enable_triangulate_ngons),
                enable_cull_micro_islands=False,
                normal_recalc_policy=props.cleanup_normal_policy,
            ),
        )
        occ_faces = 0
        if cull_interior:
            occ_res = HardenedOcclusionCuller.cull_interior_faces(
                obj, bm, ray_density=ray_density, evaluate_alpha=eval_alpha
            )
            occ_faces = occ_res.get("culled_faces", 0)
        bm.to_mesh(obj.data)
    finally:
        bm.free()
    if hasattr(obj.data, "update"):
        obj.data.update()
    return {
        "loose": res.get("loose_verts_deleted", res.get("loose_verts", 0)),
        "deg": res.get("degenerate_faces_deleted", res.get("zero_faces", 0)),
        "welded": res.get("welded_verts", 0),
        "bowties": res.get("split_bowties", 0),
        "split_nm": res.get("split_non_manifold_edges", 0),
        "holes": res.get("filled_holes", 0),
        "ngons": res.get("triangulated_ngons", 0),
        "interior_faces": occ_faces,
    }


def _collect_target_collections(mesh_objs: list[Any]) -> list[Any]:
    return [c for obj in mesh_objs for c in (obj.users_collection or ())]


class LOD_OT_clean_and_repair_mesh(Operator):
    """Execute transform baking, optional static LOD0 merge, topology repair, and occlusion culling."""

    bl_idname = "omnimesh.clean_and_repair_mesh"
    bl_label = "Prepare Mesh"
    bl_description = (
        "Prepare LOD0 meshes: apply transforms/modifiers, optionally merge static parts, and repair topology"
    )
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: Any) -> bool:
        return bool(context and _resolve_target_meshes(context))

    @classmethod
    def _apply_transforms_if_needed(cls, context: Any, props: Any, mesh_objs: list[Any]) -> int:
        if not bool(props.cleanup_auto_apply_transforms) or not bpy:
            return 0
        applied = 0
        for obj in mesh_objs:
            if _object_needs_transform_apply(obj) and _apply_object_transform(context, obj):
                applied += 1
        return applied

    @staticmethod
    def _bake_modifiers_if_requested(context: Any, props: Any, mesh_objs: list[Any]) -> int:
        scene_props = getattr(getattr(context, "scene", None), "lod_tool", None)
        prop_apply = bool(props.cleanup_apply_modifiers)
        apply_mods = prop_apply or (scene_props is not None and bool(scene_props.cleanup_apply_modifiers))
        if not apply_mods:
            return 0
        sync_vp = bool(
            scene_props.cleanup_sync_viewport_settings
            if (not prop_apply and scene_props is not None)
            else props.cleanup_sync_viewport_settings
        )
        baked_count = 0
        for obj in mesh_objs:
            if ModifierManager.has_unapplied_modifiers(obj) and ModifierManager.apply_all_modifiers_in_place(
                obj, preserve_armature=True, context=context, sync_viewport_settings=sync_vp
            ):
                baked_count += 1
        return baked_count

    @staticmethod
    def _resolve_asset_lod0_collection(asset_name: str, group_objs: list[Any], scene: Any, bdata: Any) -> Any:
        scene_coll = scene.collection if scene is not None else None
        bdata_colls = bdata.collections if bdata is not None else None
        if asset_name and bdata_colls is not None:
            for c_name in (f"{asset_name}_LOD0", asset_name):
                coll = bdata_colls.get(c_name)
                if coll is not None and coll != scene_coll:
                    return coll
        for obj in group_objs:
            for col in obj.users_collection or ():
                if col != scene_coll:
                    return col
        return scene_coll

    @classmethod
    def _merge_single_asset_group(
        cls,
        context: Any,
        asset_name: str,
        group_objs: list[Any],
        scene: Any,
        bdata: Any,
    ) -> tuple[list[Any], int, int]:
        if len(group_objs) < 2:
            return list(group_objs), 0, 0
        target_coll = cls._resolve_asset_lod0_collection(asset_name, group_objs, scene, bdata)
        pivot_obj = PivotPreservationEngine.identify_pivots_and_sockets(target_coll)[0] if target_coll else None
        out_name = f"{asset_name}_LOD0" if asset_name else f"{group_objs[0].name.split('_LOD')[0]}_LOD0"
        return merge_static_lod0_meshes(
            group_objs,
            out_name,
            target_collection=target_coll,
            pivot_obj=pivot_obj,
            context=context,
            blend_data=bdata,
        )

    @classmethod
    def _merge_static_lod0_if_requested(
        cls,
        context: Any,
        props: Any,
        mesh_objs: list[Any],
    ) -> tuple[list[Any], int, int]:
        if props.cleanup_merge_lod0_meshes is not True or len(mesh_objs) < 2 or not bpy:
            return mesh_objs, 0, 0
        bdata = resolve_blend_data(context)
        if bdata is None:
            return mesh_objs, 0, 0
        scene = context.scene

        if props.active_asset != "ALL":
            asset_name = resolve_effective_asset_name(context, props) or mesh_objs[0].name.split("_LOD")[0]
            return cls._merge_single_asset_group(context, asset_name, mesh_objs, scene, bdata)

        result_objs: list[Any] = []
        seen_ids: set[int] = set()
        total_merged = 0
        total_excluded = 0
        mesh_set = set(mesh_objs)
        for asset_name in get_available_asset_names(context):
            group_objs = [o for o in get_asset_base_meshes(context, asset_name) if o in mesh_set]
            if not group_objs:
                continue
            seen_ids.update(id(o) for o in group_objs)
            merged_group, m_cnt, ex_cnt = cls._merge_single_asset_group(context, asset_name, group_objs, scene, bdata)
            result_objs.extend(merged_group)
            total_merged += m_cnt
            total_excluded += ex_cnt
        result_objs.extend(obj for obj in mesh_objs if id(obj) not in seen_ids)
        return result_objs, total_merged, total_excluded

    def _sanitize_mesh_objects(self, mesh_objs: list[Any], props: Any, weld_dist: float) -> dict[str, int] | None:
        counts: dict[str, int] = dict.fromkeys(
            ("loose", "deg", "welded", "bowties", "split_nm", "holes", "ngons", "interior_faces"), 0
        )
        cull_interior = bool(props.cleanup_cull_interior_faces)
        ray_density = int(props.occlusion_ray_density)
        eval_alpha = bool(props.occlusion_evaluate_alpha)
        for obj in mesh_objs:
            if obj.data is None or bmesh is None:
                continue
            try:
                delta = _sanitize_single_mesh(
                    obj, props, weld_dist, cull_interior=cull_interior, ray_density=ray_density, eval_alpha=eval_alpha
                )
            except OmniMeshError as err:
                safe_report(self, {"ERROR"}, f"Topology repair failed on {obj.name}: {err}")
                return None
            for key, val in delta.items():
                counts[key] += val
        return counts

    @staticmethod
    def _build_cleanup_summary(counts: dict[str, int]) -> str:
        labels = (
            ("transforms_applied", "{n} transform(s) applied"),
            ("mods_baked", "{n} obj modifier(s) baked"),
            ("merged_meshes", "{n} static sub-meshes merged"),
            ("rigged_skipped_merge", "{n} rigged/animated mesh(es) kept separate"),
            ("loose", "{n} loose verts"),
            ("deg", "{n} degenerate faces"),
            ("welded", "{n} welded verts"),
            ("bowties", "{n} bowties split"),
            ("split_nm", "{n} non-manifold edges split"),
            ("holes", "{n} holes filled"),
            ("ngons", "{n} n-gons triangulated"),
            ("interior_faces", "{n} interior faces removed"),
        )
        parts = [tpl.format(n=counts.get(key, 0)) for key, tpl in labels if counts.get(key, 0) > 0]
        return f"Cleaned: {', '.join(parts)}." if parts else "Cleaned: 0 issues found (Mesh Already Clean)."

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        props = _resolve_cleanup_props(context)
        if props is None:
            safe_report(self, {"ERROR"}, "OmniMesh settings are unavailable on the active scene.")
            return {"CANCELLED"}

        mesh_objs = _resolve_target_meshes(context)
        if not mesh_objs:
            safe_report(self, {"WARNING"}, "No valid LOD0 mesh objects found to sanitize.")
            return {"CANCELLED"}

        weld_dist = float(props.cleanup_weld_distance) if bool(props.cleanup_enable_weld) else 0.0
        try:
            with LayerCollectionGuard(getattr(context, "view_layer", None), _collect_target_collections(mesh_objs)):
                total_transforms_applied = self._apply_transforms_if_needed(context, props, mesh_objs)
                total_mods_baked = self._bake_modifiers_if_requested(context, props, mesh_objs)
                mesh_objs, merged_count, rigged_skipped_count = self._merge_static_lod0_if_requested(
                    context, props, mesh_objs
                )
        except OmniMeshError as err:
            safe_report(self, {"ERROR"}, str(err))
            return {"CANCELLED"}

        counts = self._sanitize_mesh_objects(mesh_objs, props, weld_dist)
        if counts is None:
            return {"CANCELLED"}
        counts["transforms_applied"] = total_transforms_applied
        counts["mods_baked"] = total_mods_baked
        counts["merged_meshes"] = merged_count
        counts["rigged_skipped_merge"] = rigged_skipped_count
        safe_report(self, {"INFO"}, self._build_cleanup_summary(counts))
        return {"FINISHED"}


def _cull_single_mesh_interior(obj: Any, ray_density: int, eval_alpha: bool) -> tuple[int, int]:
    """Removes enclosed interior faces from one mesh object with CoW isolation."""
    if obj.data is None or bmesh is None:
        return 0, 0
    _isolate_single_user_mesh(obj)
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        occ_res = HardenedOcclusionCuller.cull_interior_faces(
            obj, bm, ray_density=ray_density, evaluate_alpha=eval_alpha
        )
        culled_f = int(occ_res.get("culled_faces", 0))
        culled_i = int(occ_res.get("culled_islands", 0))
        if culled_f > 0:
            bm.to_mesh(obj.data)
    finally:
        bm.free()
    if hasattr(obj.data, "update"):
        obj.data.update()
    return culled_f, culled_i


def _apply_transform_or_record_skip(context: Any, obj: Any, skipped_reasons: list[str]) -> bool:
    reason = _transform_skip_reason(obj)
    if reason is not None:
        if reason != "no mesh data":
            skipped_reasons.append(f"{obj.name} ({reason})")
        return False
    return _apply_object_transform(context, obj)


class LOD_OT_cull_interior_faces(Operator):
    """Detect and remove occluded interior polygons across all LOD0 meshes."""

    bl_idname = "omnimesh.cull_interior_faces"
    bl_label = "Remove Interior Polygons"
    bl_description = "Detect and remove enclosed interior polygons across all LOD0 meshes"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: Any) -> bool:
        return bool(context and _resolve_target_meshes(context))

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        props = _resolve_cleanup_props(context)
        if props is None:
            safe_report(self, {"ERROR"}, "OmniMesh settings are unavailable on the active scene.")
            return {"CANCELLED"}

        mesh_objs = _resolve_target_meshes(context)
        if not mesh_objs:
            safe_report(self, {"WARNING"}, "No valid LOD0 mesh objects found for interior polygon culling.")
            return {"CANCELLED"}

        ray_density = int(props.occlusion_ray_density)
        eval_alpha = bool(props.occlusion_evaluate_alpha)
        total_culled_faces = 0
        total_culled_islands = 0
        try:
            with LayerCollectionGuard(getattr(context, "view_layer", None), _collect_target_collections(mesh_objs)):
                for obj in mesh_objs:
                    cf, ci = _cull_single_mesh_interior(obj, ray_density, eval_alpha)
                    total_culled_faces += cf
                    total_culled_islands += ci
        except OmniMeshError as err:
            safe_report(self, {"ERROR"}, f"Interior polygon removal failed: {err}")
            return {"CANCELLED"}

        props.last_culled_faces_count = total_culled_faces
        props.last_culled_islands_count = total_culled_islands
        safe_report(
            self,
            {"INFO"},
            f"Removed {total_culled_faces} interior polygons ({total_culled_islands} islands) across {len(mesh_objs)} LOD0 mesh(es).",
        )
        return {"FINISHED"}


class LOD_OT_clean_and_repair_materials(Operator):
    """Execute unified material cleanup, slot compaction, AST deduplication, and repair on LOD0."""

    bl_idname = "omnimesh.clean_and_repair_materials"
    bl_label = "Clean Materials & Slots"
    bl_description = (
        "Purge unused or duplicate material slots, merge identical materials, clean dead nodes, "
        "optionally consolidate micro-materials, repair missing textures, and purge .blend orphans"
    )
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: Any) -> bool:
        return bool(context and _resolve_target_meshes(context))

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        props = _resolve_cleanup_props(context)
        if props is None:
            safe_report(self, {"ERROR"}, "OmniMesh settings are unavailable on the active scene.")
            return {"CANCELLED"}

        mesh_objs = _resolve_target_meshes(context)
        if not mesh_objs:
            safe_report(self, {"WARNING"}, "No valid LOD0 mesh objects found for material cleanup.")
            return {"CANCELLED"}

        bdata = resolve_blend_data(context)
        if bdata is None:
            safe_report(self, {"WARNING"}, "BlendData is not available for material cleanup.")
            return {"CANCELLED"}
        options = MaterialCleanOptions(
            purge_unused_slots=bool(props.mat_cleanup_purge_unused_slots),
            deduplicate_slots=bool(props.mat_cleanup_deduplicate_slots),
            merge_duplicate_datablocks=bool(props.mat_cleanup_merge_duplicate_datablocks),
            remove_orphan_nodes=bool(props.mat_cleanup_remove_orphan_nodes),
            enable_micro_consolidation=bool(props.mat_cleanup_enable_micro_consolidation),
            micro_area_pct=float(props.mat_cleanup_micro_area_pct),
            repair_missing_textures=bool(props.mat_cleanup_repair_missing_textures),
            purge_orphans_blendfile=bool(props.mat_cleanup_purge_orphans_blendfile),
        )
        try:
            res = MaterialOptimizer.clean_materials_full(mesh_objs, options=options, blend_data=bdata)
        except OmniMeshError as err:
            safe_report(self, {"ERROR"}, f"Material cleanup failed: {err}")
            return {"CANCELLED"}

        details = [
            f"Purged {res.get('slots_removed', 0)} slots",
            f"merged {res.get('merged_datablocks', 0)} materials",
        ]
        for key, label in (
            ("consolidated_slots", "consolidated {n} micro-slots"),
            ("repaired_textures", "repaired {n} missing textures"),
            ("orphan_nodes_removed", "removed {n} dead nodes"),
            ("purged_orphans", "purged {n} .blend orphans"),
        ):
            if res.get(key, 0):
                details.append(label.format(n=res[key]))
        safe_report(self, {"INFO"}, f"{details[0]}, {', '.join(details[1:])}.")
        return {"FINISHED"}


class LOD_OT_apply_all_modifiers(Operator):
    """Applies all non-armature modifiers in-place on LOD0 meshes."""

    bl_idname = "omnimesh.apply_all_modifiers"
    bl_label = "Apply All Modifiers"
    bl_description = "Bake and apply non-armature modifiers in-place on LOD0 meshes"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: Any) -> bool:
        return bool(context and _resolve_target_meshes(context))

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        mesh_objs = _resolve_target_meshes(context)
        if not mesh_objs:
            safe_report(self, {"WARNING"}, "No valid LOD0 mesh objects found.")
            return {"CANCELLED"}

        applied_count = 0
        try:
            with LayerCollectionGuard(getattr(context, "view_layer", None), _collect_target_collections(mesh_objs)):
                applied_count = sum(
                    1
                    for obj in mesh_objs
                    if ModifierManager.apply_all_modifiers_in_place(obj, preserve_armature=True, context=context)
                )
        except OmniMeshError as err:
            safe_report(self, {"ERROR"}, str(err))
            return {"CANCELLED"}

        safe_report(self, {"INFO"}, f"Applied modifiers on {applied_count} LOD0 object(s).")
        return {"FINISHED"}


class LOD_OT_apply_transforms(Operator):
    """Applies object rotation and scale transforms to normalize LOD0 mesh orientation."""

    bl_idname = "omnimesh.apply_transforms"
    bl_label = "Apply Scale & Rotation"
    bl_description = "Apply object rotation and scale transforms on LOD0 meshes"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: Any) -> bool:
        return bool(context and _resolve_target_meshes(context))

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        mesh_objs = _resolve_target_meshes(context)
        if not mesh_objs:
            safe_report(self, {"WARNING"}, "No valid LOD0 mesh objects found.")
            return {"CANCELLED"}

        applied_count = 0
        skipped_reasons: list[str] = []
        try:
            with LayerCollectionGuard(getattr(context, "view_layer", None), _collect_target_collections(mesh_objs)):
                applied_count = sum(
                    1 for obj in mesh_objs if _apply_transform_or_record_skip(context, obj, skipped_reasons)
                )
        except OmniMeshError as err:
            safe_report(self, {"ERROR"}, str(err))
            return {"CANCELLED"}

        msg = f"Applied rotation & scale on {applied_count} LOD0 object(s)."
        if skipped_reasons:
            msg += f" Skipped: {', '.join(skipped_reasons)}."
        safe_report(self, {"INFO"}, msg)
        return {"FINISHED"}


CLEANUP_OPERATOR_CLASSES = (
    LOD_OT_clean_and_repair_mesh,
    LOD_OT_cull_interior_faces,
    LOD_OT_clean_and_repair_materials,
    LOD_OT_apply_all_modifiers,
    LOD_OT_apply_transforms,
)
