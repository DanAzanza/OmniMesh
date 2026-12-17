# pyright: reportInvalidTypeForm=none
"""
Topology Repair and Material Cleanup Operators.
"""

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
        resolve_effective_asset_name,
        resolve_lod_context,
        safe_report,
    )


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
        return bool(context and (get_lod0_mesh_objects(context) or get_selected_mesh_objects(context)))

    @staticmethod
    def _object_needs_transform_apply(obj: Any) -> bool:
        mesh_data = getattr(obj, "data", None)
        if not mesh_data:
            return False
        users = getattr(mesh_data, "users", 1)
        if isinstance(users, int) and users > 1:
            logger.warning("Skipping transform apply on %s: multi-user mesh", getattr(obj, "name", ""))
            return False
        if getattr(mesh_data, "shape_keys", None):
            logger.warning("Skipping transform apply on %s: mesh has shape keys", getattr(obj, "name", ""))
            return False
        anim_data = getattr(obj, "animation_data", None)
        if anim_data and getattr(anim_data, "action", None):
            logger.warning("Skipping transform apply on %s: animated object", getattr(obj, "name", ""))
            return False

        s = getattr(obj, "scale", None)
        r = getattr(obj, "rotation_euler", None)
        needs_scale = False
        if s and hasattr(s, "x") and hasattr(s, "y") and hasattr(s, "z"):
            try:
                needs_scale = abs(s.x - 1.0) > 1e-4 or abs(s.y - 1.0) > 1e-4 or abs(s.z - 1.0) > 1e-4
            except (TypeError, ValueError) as e:
                logger.debug("Failed checking scale threshold on %s: %s", getattr(obj, "name", ""), e)
        needs_rot = False
        if r and hasattr(r, "x") and hasattr(r, "y") and hasattr(r, "z"):
            try:
                needs_rot = abs(r.x) > 1e-4 or abs(r.y) > 1e-4 or abs(r.z) > 1e-4
            except (TypeError, ValueError) as e:
                logger.debug("Failed checking rotation threshold on %s: %s", getattr(obj, "name", ""), e)

        return needs_scale or needs_rot

    @classmethod
    def _apply_transforms_if_needed(cls, context: Any, props: Any, mesh_objs: list[Any]) -> int:
        if not bool(getattr(props, "cleanup_auto_apply_transforms", False)) or not bpy:
            return 0
        applied_count = 0
        for obj in mesh_objs:
            if not cls._object_needs_transform_apply(obj):
                continue
            try:
                if hasattr(context, "temp_override"):
                    with context.temp_override(active_object=obj, object=obj, selected_objects=[obj]):
                        bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
                else:
                    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
                applied_count += 1
            except Exception as e:
                logger.warning("Could not apply transform on %s: %s", getattr(obj, "name", ""), e)
        return applied_count

    @staticmethod
    def _bake_modifiers_if_requested(context: Any, props: Any, mesh_objs: list[Any]) -> int:
        apply_mods = getattr(props, "cleanup_apply_modifiers", False) or (
            hasattr(context, "scene")
            and hasattr(context.scene, "lod_tool")
            and getattr(context.scene.lod_tool, "cleanup_apply_modifiers", False)
        )
        if not apply_mods:
            return 0

        sync_vp = getattr(props, "cleanup_sync_viewport_settings", True)
        if (
            hasattr(context, "scene")
            and hasattr(context.scene, "lod_tool")
            and not getattr(props, "cleanup_apply_modifiers", False)
        ):
            sync_vp = getattr(context.scene.lod_tool, "cleanup_sync_viewport_settings", sync_vp)

        baked_count = 0
        for obj in mesh_objs:
            if ModifierManager.has_unapplied_modifiers(obj):
                if ModifierManager.apply_all_modifiers_in_place(
                    obj, preserve_armature=True, context=context, sync_viewport_settings=sync_vp
                ):
                    baked_count += 1
        return baked_count

    @staticmethod
    def _resolve_asset_lod0_collection(
        asset_name: str,
        group_objs: list[Any],
        scene: Any,
        bdata: Any,
    ) -> Any:
        scene_coll = scene.collection if scene is not None else None
        bdata_colls = getattr(bdata, "collections", None)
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
        if getattr(props, "cleanup_merge_lod0_meshes", False) is not True or len(mesh_objs) < 2 or not bpy:
            return mesh_objs, 0, 0
        bdata = getattr(context, "blend_data", None) or bpy.data
        if not bdata:
            return mesh_objs, 0, 0
        scene = context.scene

        if getattr(props, "active_asset", "") == "ALL":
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
                merged_group, m_cnt, ex_cnt = cls._merge_single_asset_group(
                    context, asset_name, group_objs, scene, bdata
                )
                result_objs.extend(merged_group)
                total_merged += m_cnt
                total_excluded += ex_cnt
            for obj in mesh_objs:
                if id(obj) not in seen_ids:
                    result_objs.append(obj)
            return result_objs, total_merged, total_excluded

        asset_name = resolve_effective_asset_name(context, props) or mesh_objs[0].name.split("_LOD")[0]
        return cls._merge_single_asset_group(context, asset_name, mesh_objs, scene, bdata)

    def _sanitize_mesh_objects(
        self,
        mesh_objs: list[Any],
        props: Any,
        weld_dist: float,
    ) -> dict[str, int] | None:
        counts = {
            "loose": 0,
            "deg": 0,
            "welded": 0,
            "bowties": 0,
            "split_nm": 0,
            "holes": 0,
            "ngons": 0,
            "interior_faces": 0,
        }
        cull_interior = bool(getattr(props, "cleanup_cull_interior_faces", False))
        ray_density = int(getattr(props, "occlusion_ray_density", 16))
        eval_alpha = bool(getattr(props, "occlusion_evaluate_alpha", True))
        for obj in mesh_objs:
            if not getattr(obj, "data", None) or not bmesh:
                continue
            bm = bmesh.new()
            try:
                bm.from_mesh(obj.data)
                res = MeshSanitizer.sanitize_mesh_full(
                    bm,
                    options=SanitizeOptions(
                        epsilon_merge=weld_dist,
                        w_crit=0.0,
                        enable_weld=props.cleanup_enable_weld,
                        enable_split_non_manifold=props.cleanup_enable_split_non_manifold,
                        enable_fill_holes=props.cleanup_enable_fill_holes,
                        hole_max_edges=props.cleanup_hole_max_edges,
                        enable_triangulate_ngons=props.cleanup_enable_triangulate_ngons,
                        enable_cull_micro_islands=False,
                        normal_recalc_policy=props.cleanup_normal_policy,
                    ),
                )
                counts["loose"] += res.get("loose_verts_deleted", res.get("loose_verts", 0))
                counts["deg"] += res.get("degenerate_faces_deleted", res.get("zero_faces", 0))
                counts["welded"] += res.get("welded_verts", 0)
                counts["bowties"] += res.get("split_bowties", 0)
                counts["split_nm"] += res.get("split_non_manifold_edges", 0)
                counts["holes"] += res.get("filled_holes", 0)
                counts["ngons"] += res.get("triangulated_ngons", 0)
                if cull_interior:
                    occ_res = HardenedOcclusionCuller.cull_interior_faces(
                        obj,
                        bm,
                        ray_density=ray_density,
                        evaluate_alpha=eval_alpha,
                    )
                    counts["interior_faces"] += occ_res.get("culled_faces", 0)
                bm.to_mesh(obj.data)
            except OmniMeshError as err:
                safe_report(self, {"ERROR"}, f"Topology repair failed on {getattr(obj, 'name', 'mesh')}: {err}")
                return None
            finally:
                bm.free()
            obj.data.update()

        return counts

    @staticmethod
    def _build_cleanup_summary(counts: dict[str, int]) -> str:
        parts: list[str] = []
        labels = [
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
        ]
        for key, template in labels:
            n = counts.get(key, 0)
            if n > 0:
                parts.append(template.format(n=n))
        if parts:
            return f"Cleaned: {', '.join(parts)}."
        return "Cleaned: 0 issues found (Mesh Already Clean)."

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"FINISHED"}
        props, _, _ = resolve_lod_context(context)
        if not props:
            props = context.scene.lod_tool

        mesh_objs = get_lod0_mesh_objects(context)
        if not mesh_objs:
            mesh_objs = get_selected_mesh_objects(context)
        if not mesh_objs:
            safe_report(self, {"WARNING"}, "No valid LOD0 mesh objects found to sanitize.")
            return {"CANCELLED"}

        weld_dist = props.cleanup_weld_distance if getattr(props, "cleanup_enable_weld", False) else 0.0

        target_cols = [c for obj in mesh_objs for c in getattr(obj, "users_collection", [])]
        try:
            with LayerCollectionGuard(getattr(context, "view_layer", None), target_cols):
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

        summary = self._build_cleanup_summary(counts)
        safe_report(self, {"INFO"}, summary)
        return {"FINISHED"}


class LOD_OT_cull_interior_faces(Operator):
    """Detect and remove occluded interior polygons across all LOD0 meshes."""

    bl_idname = "omnimesh.cull_interior_faces"
    bl_label = "Remove Interior Polygons"
    bl_description = "Detect and remove enclosed interior polygons across all LOD0 meshes"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: Any) -> bool:
        return bool(context and (get_lod0_mesh_objects(context) or get_selected_mesh_objects(context)))

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"FINISHED"}
        props, _, _ = resolve_lod_context(context)
        if not props:
            props = context.scene.lod_tool

        mesh_objs = get_lod0_mesh_objects(context)
        if not mesh_objs:
            mesh_objs = get_selected_mesh_objects(context)
        if not mesh_objs:
            safe_report(self, {"WARNING"}, "No valid LOD0 mesh objects found for interior polygon culling.")
            return {"CANCELLED"}

        ray_density = int(getattr(props, "occlusion_ray_density", 16))
        eval_alpha = bool(getattr(props, "occlusion_evaluate_alpha", True))
        total_culled_faces = 0
        total_culled_islands = 0

        for obj in mesh_objs:
            if not getattr(obj, "data", None) or not bmesh:
                continue
            bm = bmesh.new()
            try:
                bm.from_mesh(obj.data)
                occ_res = HardenedOcclusionCuller.cull_interior_faces(
                    obj,
                    bm,
                    ray_density=ray_density,
                    evaluate_alpha=eval_alpha,
                )
                culled_f = occ_res.get("culled_faces", 0)
                culled_i = occ_res.get("culled_islands", 0)
                total_culled_faces += culled_f
                total_culled_islands += culled_i
                if culled_f > 0:
                    bm.to_mesh(obj.data)
            except Exception as err:
                logger.warning("Interior culling failed on %s: %s", getattr(obj, "name", "mesh"), err)
                safe_report(
                    self, {"ERROR"}, f"Interior polygon removal failed on {getattr(obj, 'name', 'mesh')}: {err}"
                )
                return {"CANCELLED"}
            finally:
                bm.free()
            if hasattr(obj.data, "update"):
                obj.data.update()

        props.last_culled_faces_count = total_culled_faces
        props.last_culled_islands_count = total_culled_islands
        summary = f"Removed {total_culled_faces} interior polygons ({total_culled_islands} islands) across {len(mesh_objs)} LOD0 mesh(es)."

        safe_report(self, {"INFO"}, summary)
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
        return bool(context and (get_lod0_mesh_objects(context) or get_selected_mesh_objects(context)))

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"FINISHED"}
        props, _, _ = resolve_lod_context(context)
        if not props:
            props = context.scene.lod_tool

        mesh_objs = get_lod0_mesh_objects(context)
        if not mesh_objs:
            mesh_objs = get_selected_mesh_objects(context)
        if not mesh_objs:
            safe_report(self, {"WARNING"}, "No valid LOD0 mesh objects found for material cleanup.")
            return {"CANCELLED"}

        bdata = getattr(context, "blend_data", None) or (bpy.data if bpy and hasattr(bpy, "data") else None)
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
        res = MaterialOptimizer.clean_materials_full(mesh_objs, options=options, blend_data=bdata)

        details = [
            f"Purged {res.get('slots_removed', 0)} slots",
            f"merged {res.get('merged_datablocks', 0)} materials",
        ]
        if res.get("consolidated_slots", 0):
            details.append(f"consolidated {res['consolidated_slots']} micro-slots")
        if res.get("repaired_textures", 0):
            details.append(f"repaired {res['repaired_textures']} missing textures")
        if res.get("orphan_nodes_removed", 0):
            details.append(f"removed {res['orphan_nodes_removed']} dead nodes")
        if res.get("purged_orphans", 0):
            details.append(f"purged {res['purged_orphans']} .blend orphans")

        summary = f"{details[0]}, {', '.join(details[1:])}."
        safe_report(self, {"INFO"}, summary)
        return {"FINISHED"}


class LOD_OT_apply_all_modifiers(Operator):
    """Applies all non-armature modifiers in-place on LOD0 meshes."""

    bl_idname = "omnimesh.apply_all_modifiers"
    bl_label = "Apply All Modifiers"
    bl_description = "Bake and apply non-armature modifiers in-place on LOD0 meshes"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: Any) -> bool:
        return bool(context and (get_lod0_mesh_objects(context) or get_selected_mesh_objects(context)))

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"FINISHED"}

        mesh_objs = get_lod0_mesh_objects(context)
        if not mesh_objs:
            mesh_objs = get_selected_mesh_objects(context)
        if not mesh_objs:
            safe_report(self, {"WARNING"}, "No valid LOD0 mesh objects found.")
            return {"CANCELLED"}

        applied_count = 0
        target_cols = [c for obj in mesh_objs for c in getattr(obj, "users_collection", [])]
        try:
            with LayerCollectionGuard(getattr(context, "view_layer", None), target_cols):
                for obj in mesh_objs:
                    if ModifierManager.apply_all_modifiers_in_place(obj, preserve_armature=True, context=context):
                        applied_count += 1
        except OmniMeshError as err:
            safe_report(self, {"ERROR"}, str(err))
            return {"CANCELLED"}

        msg = f"Applied modifiers on {applied_count} LOD0 object(s)."
        safe_report(self, {"INFO"}, msg)
        return {"FINISHED"}


class LOD_OT_apply_transforms(Operator):
    """Applies object rotation and scale transforms to normalize LOD0 mesh orientation."""

    bl_idname = "omnimesh.apply_transforms"
    bl_label = "Apply Scale & Rotation"
    bl_description = "Apply object rotation and scale transforms on LOD0 meshes"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: Any) -> bool:
        return bool(context and (get_lod0_mesh_objects(context) or get_selected_mesh_objects(context)))

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"FINISHED"}

        mesh_objs = get_lod0_mesh_objects(context)
        if not mesh_objs:
            mesh_objs = get_selected_mesh_objects(context)
        if not mesh_objs:
            safe_report(self, {"WARNING"}, "No valid LOD0 mesh objects found.")
            return {"CANCELLED"}

        applied_count = 0
        skipped_reasons: list[str] = []
        target_cols = [c for obj in mesh_objs for c in getattr(obj, "users_collection", [])]
        with LayerCollectionGuard(getattr(context, "view_layer", None), target_cols):
            for obj in mesh_objs:
                mesh_data = getattr(obj, "data", None)
                if not mesh_data:
                    continue
                users = getattr(mesh_data, "users", 1)
                if isinstance(users, int) and users > 1:
                    skipped_reasons.append(f"{getattr(obj, 'name', 'obj')} (multi-user)")
                    continue
                if getattr(mesh_data, "shape_keys", None):
                    skipped_reasons.append(f"{getattr(obj, 'name', 'obj')} (shape keys)")
                    continue
                anim_data = getattr(obj, "animation_data", None)
                if anim_data and getattr(anim_data, "action", None):
                    skipped_reasons.append(f"{getattr(obj, 'name', 'obj')} (animated)")
                    continue

                try:
                    if hasattr(context, "temp_override"):
                        with context.temp_override(active_object=obj, object=obj, selected_objects=[obj]):
                            bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
                    elif hasattr(context, "view_layer") and hasattr(context.view_layer, "objects"):
                        context.view_layer.objects.active = obj
                        bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
                    applied_count += 1
                except Exception as exc:
                    logger.warning("Failed applying transforms on %s: %s", getattr(obj, "name", "obj"), exc)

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
