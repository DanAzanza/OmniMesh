# pyright: reportInvalidTypeForm=none
"""Convex Collision Hull Decomposition and Billboard Impostor Operators."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

logger = logging.getLogger(__name__)

try:
    from ..core.collision import CollisionManager
    from ..core.exceptions import OmniMeshError
    from ..core.hierarchy import CollectionCloneDAG
    from ..core.impostor import (
        ImpostorManager,
        clear_stale_impostor_masters,
        remove_datablock_safe,
        resolve_impostor_export_dir,
    )
    from ..core.impostor_baker import ImpostorAtlasBaker
    from ..core.impostor_math import (
        compute_impostor_atlas_resolution,
        normalize_impostor_grid_size,
        resolve_effective_impostor_mode,
    )
    from ..core.lod_setup import resolve_impostor_slot_index
    from ..exporters.shaders import export_companion_shaders
    from .impostor_viewport_ops import start_impostor_viewport_timer
    from .rna_helpers import mock_prop
    from .utils import (
        get_asset_base_meshes,
        get_available_asset_names,
        get_lod0_mesh_objects,
        get_selected_mesh_objects,
        resolve_asset_base_name,
        resolve_blend_data,
        resolve_effective_asset_name,
        resolve_lod_context,
        safe_report,
    )
except (ImportError, ValueError):
    from core.collision import CollisionManager
    from core.exceptions import OmniMeshError
    from core.hierarchy import CollectionCloneDAG
    from core.impostor import (
        ImpostorManager,
        clear_stale_impostor_masters,
        remove_datablock_safe,
        resolve_impostor_export_dir,
    )
    from core.impostor_baker import ImpostorAtlasBaker
    from core.impostor_math import (
        compute_impostor_atlas_resolution,
        normalize_impostor_grid_size,
        resolve_effective_impostor_mode,
    )
    from core.lod_setup import resolve_impostor_slot_index
    from exporters.shaders import export_companion_shaders
    from ui.impostor_viewport_ops import start_impostor_viewport_timer
    from ui.rna_helpers import mock_prop
    from ui.utils import (
        get_asset_base_meshes,
        get_available_asset_names,
        get_lod0_mesh_objects,
        get_selected_mesh_objects,
        resolve_asset_base_name,
        resolve_blend_data,
        resolve_effective_asset_name,
        resolve_lod_context,
        safe_report,
    )

if TYPE_CHECKING:
    import bpy
    from bpy.props import BoolProperty
    from bpy.types import Operator
else:
    try:
        import bpy
        from bpy.props import BoolProperty
        from bpy.types import Operator
    except ImportError:
        bpy = None
        Operator = object
        BoolProperty = mock_prop


def _resolve_hull_props(context: Any) -> Any | None:
    props, _, _ = resolve_lod_context(context)
    if props is not None:
        return props
    scene = getattr(context, "scene", None)
    return getattr(scene, "lod_tool", None) if scene is not None else None


def _resolve_impostor_tier_index(
    base_name: str,
    props: Any,
    bdata: Any,
    *,
    use_lod_settings: bool = False,
) -> int:
    """Returns the sequential LODn tier index for the asset's impostor (right after geometry LODs)."""
    lods = props.lods if props is not None else None
    if use_lod_settings and props is not None and lods and len(lods) > 0:
        return resolve_impostor_slot_index(
            lods,
            replace_last_lod=bool(getattr(props, "impostor_replace_last_lod", False)),
        )

    max_mesh_tier = 0
    bdata_cols = bdata.collections if bdata is not None else None
    if bdata_cols is not None:
        for n in range(1, 11):
            coll = bdata_cols.get(f"{base_name}_LOD{n}")
            if not coll:
                continue
            has_regular_mesh = any(
                obj.type == "MESH"
                and not bool(obj.get("_is_impostor", False))
                and not bool(obj.get("_is_collider", False))
                for obj in coll.objects
            )
            if has_regular_mesh:
                max_mesh_tier = n
    return max_mesh_tier + 1


def _remove_impostor_object_safe(obj: Any, bdata_objs: Any, bdata_meshes: Any) -> None:
    """Removes an impostor object and cleans up its mesh datablock if orphaned."""
    old_mesh = obj.data
    bdata_objs.remove(obj, do_unlink=True)
    if old_mesh is not None and old_mesh.users == 0 and bdata_meshes is not None:
        remove_datablock_safe(bdata_meshes, old_mesh, label="stale impostor mesh")


def _cleanup_stale_impostor_collections(base_name: str, target_coll_name: str, bdata: Any) -> None:
    """Removes obsolete _LOD_Impostor or misplaced prior _LODk impostor collections for base_name."""
    if bdata is None:
        return
    bdata_cols = bdata.collections
    bdata_objs = bdata.objects
    bdata_meshes = bdata.meshes
    if bdata_cols is None or bdata_objs is None:
        return

    candidate_names = [f"{base_name}_LOD_Impostor"] + [
        f"{base_name}_LOD{n}" for n in range(1, 11) if f"{base_name}_LOD{n}" != target_coll_name
    ]
    for cname in candidate_names:
        coll = bdata_cols.get(cname)
        if not coll or cname == target_coll_name:
            continue
        coll_objs = list(coll.objects)
        mesh_objs = [o for o in coll_objs if o.type == "MESH"]
        is_legacy = cname == f"{base_name}_LOD_Impostor"
        only_impostors = bool(mesh_objs) and all(bool(o.get("_is_impostor", False)) for o in mesh_objs)
        if not (only_impostors or (is_legacy and not mesh_objs)):
            continue
        for obj in coll_objs:
            _remove_impostor_object_safe(obj, bdata_objs, bdata_meshes)
        bdata_cols.remove(coll)

    legacy_obj = bdata_objs.get(f"{base_name}_LOD_Impostor")
    if legacy_obj is not None and legacy_obj.name != target_coll_name:
        _remove_impostor_object_safe(legacy_obj, bdata_objs, bdata_meshes)


def _resolve_impostor_bake_settings(props: Any, *, use_lod: bool) -> tuple[int, str, str, int]:
    """Resolves (atlas_res, raw_mode, effective_mode, grid_size) for LOD or standalone mode."""
    prefix = "impostor" if use_lod else "standalone_impostor"
    s_pct = props.lods[-1].screen_size_pct if (use_lod and len(props.lods) > 0) else 5.0
    auto_res = bool(props.auto_impostor_resolution) if use_lod else False
    calc_res = compute_impostor_atlas_resolution(
        auto_resolution=auto_res,
        configured_resolution=getattr(props, f"{prefix}_resolution", "2048"),
        final_screen_size_pct=s_pct,
    )
    raw_mode = str(getattr(props, f"{prefix}_mode", "ORTHO_3_AXES"))
    render_underside = bool(getattr(props, f"{prefix}_render_underside", False))
    raw_grid = getattr(props, f"{prefix}_grid_size", 8)
    effective_mode = resolve_effective_impostor_mode(raw_mode, render_underside)
    grid_size = (
        normalize_impostor_grid_size(raw_grid) if isinstance(raw_grid, int) and not isinstance(raw_grid, bool) else 8
    )
    return calc_res, raw_mode, effective_mode, grid_size


def _export_companion_shaders_suffix(base_name: str, tex_dir: str, grid_size: int, effective_mode: str) -> str:
    if not export_companion_shaders:
        return ""
    try:
        shader_res = export_companion_shaders(
            base_name=base_name,
            output_dir=tex_dir,
            target_engine="ALL",
            grid_size=grid_size,
            alpha_scissor=0.5,
            mode=effective_mode,
        )
        return f" (+{len(shader_res)} Shaders)" if shader_res else ""
    except (OmniMeshError, OSError, ValueError) as sh_err:
        logger.debug("Failed exporting companion shaders: %s", sh_err)
        return ""


def _finalize_impostor_outputs(
    res: Any,
    base_name: str,
    target_coll_name: str,
    tex_dir: str,
    baked_maps: dict[str, str] | None,
    *,
    calc_res: int,
    raw_mode: str,
    effective_mode: str,
    grid_size: int,
    context: Any,
    bdata: Any,
) -> str:
    """Stores metadata, binds baked maps, attaches viewport tracking, and exports shaders."""
    _store_impostor_metadata(res, base_name, baked_maps)
    res_mesh: Any = getattr(res, "data", None)
    if baked_maps and res_mesh and res_mesh.materials:
        ImpostorManager.bind_baked_textures_to_material(
            res_mesh.materials[0],
            base_color_path=baked_maps.get("BaseColor", ""),
            normal_path=baked_maps.get("Normal", ""),
            orm_path=baked_maps.get("ORM", ""),
            blend_data=bdata,
        )
        status = f"Baked {calc_res}px Canonical Impostor ({len(baked_maps)} maps) in '{target_coll_name}'"
    else:
        status = f"Generated {raw_mode} in '{target_coll_name}'"

    if effective_mode in {"OCTAHEDRAL_HEMI", "OCTAHEDRAL_SPHERE"}:
        _attach_octahedral_viewport_billboard(res, base_name, context, bdata)
        status += _export_companion_shaders_suffix(base_name, tex_dir, grid_size, effective_mode)
    return status


def _generate_and_bake_impostor(
    context: Any,
    bdata: Any,
    props: Any,
    mesh_objs: list[Any],
    base_name: str,
    target_coll_name: str,
    *,
    use_lod: bool,
) -> str | None:
    """Generates impostor geometry, bakes atlas maps, and finalizes outputs."""
    calc_res, raw_mode, effective_mode, grid_size = _resolve_impostor_bake_settings(props, use_lod=use_lod)
    res = ImpostorManager.generate_impostor_for_objects(
        mesh_objs,
        base_name,
        mode=effective_mode,
        target_engine="CANONICAL",
        target_collection_name=target_coll_name,
        atlas_resolution=calc_res,
        scene=context.scene,
        context=context,
        grid_size=grid_size,
        blend_data=bdata,
    )
    if not res:
        return None
    tex_dir = resolve_impostor_export_dir(props.export_directory, blend_data=bdata)
    clear_stale_impostor_masters(tex_dir, base_name)
    baked_maps = ImpostorAtlasBaker.bake_impostor_textures(
        mesh_objs,
        base_name,
        output_dir=tex_dir,
        mode=effective_mode,
        atlas_resolution=calc_res,
        target_engine="CANONICAL",
        dilation_iterations=4,
        impostor_obj=res,
        context=context,
        grid_size=grid_size,
        blend_data=bdata,
    )
    return _finalize_impostor_outputs(
        res,
        base_name,
        target_coll_name,
        tex_dir,
        baked_maps,
        calc_res=calc_res,
        raw_mode=raw_mode,
        effective_mode=effective_mode,
        grid_size=grid_size,
        context=context,
        bdata=bdata,
    )


class LOD_OT_generate_impostor(Operator):
    """Generate camera-facing or octahedral billboard impostor representation for distant LOD."""

    bl_idname = "omnimesh.generate_impostor"
    bl_label = "Generate Impostor"
    bl_description = "Bake textures and generate an orthogonal or octahedral billboard impostor mesh"
    bl_options = {"REGISTER", "UNDO"}

    use_lod_settings: BoolProperty(
        name="Use LOD Settings",
        default=False,
        options={"HIDDEN", "SKIP_SAVE"},
    )

    @classmethod
    def poll(cls, context: Any) -> bool:
        return bool(context and (get_selected_mesh_objects(context) or get_lod0_mesh_objects(context)))

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        props = _resolve_hull_props(context)
        if props is None:
            return {"CANCELLED"}
        mesh_objs = get_lod0_mesh_objects(context) or get_selected_mesh_objects(context)
        if not mesh_objs:
            safe_report(self, {"WARNING"}, "No valid mesh objects found for impostor generation.")
            return {"CANCELLED"}

        base_name = resolve_effective_asset_name(context, props)
        if not base_name or base_name in {"AUTO", "NONE"}:
            base_name = resolve_asset_base_name(context, mesh_objs)
        bdata = resolve_blend_data(context)
        if bdata is None:
            safe_report(self, {"ERROR"}, "Missing BlendData context for impostor generation.")
            return {"CANCELLED"}

        use_lod = self.use_lod_settings is True
        tier_idx = _resolve_impostor_tier_index(base_name, props, bdata, use_lod_settings=use_lod)
        target_coll_name = f"{base_name}_LOD{tier_idx}"
        _cleanup_stale_impostor_collections(base_name, target_coll_name, bdata)
        src_coll = bdata.collections.get(f"{base_name}_LOD0") or bdata.collections.get(base_name)
        target_coll = None
        orig_hide_viewport: bool | None = None
        succeeded = False
        try:
            target_coll = CollectionCloneDAG.get_or_create_sibling_collection(
                src_coll, tier_idx, base_name, scene=context.scene, blend_data=bdata
            )
            if target_coll is not None:
                orig_hide_viewport = bool(target_coll.hide_viewport)
                if orig_hide_viewport:
                    target_coll.hide_viewport = False
            status = _generate_and_bake_impostor(
                context, bdata, props, mesh_objs, base_name, target_coll_name, use_lod=use_lod
            )
            if status is None:
                safe_report(self, {"ERROR"}, "Failed to generate impostor billboard.")
                return {"CANCELLED"}
            props.last_impostor_status = status
            succeeded = True
        except OmniMeshError as err:
            safe_report(self, {"ERROR"}, f"Impostor generation failed: {err}")
            return {"CANCELLED"}
        finally:
            if target_coll is not None:
                if succeeded and use_lod:
                    target_coll.hide_viewport = True
                elif not succeeded and orig_hide_viewport is not None:
                    target_coll.hide_viewport = orig_hide_viewport

        safe_report(self, {"INFO"}, props.last_impostor_status)
        return {"FINISHED"}


def _store_impostor_metadata(impostor_obj: Any, base_name: str, baked_maps: dict[str, str] | None) -> None:
    """Persists canonical base name and bounding sphere metadata onto the generated impostor object."""
    meta: dict[str, Any] = {"_impostor_base_name": base_name}
    if baked_maps:
        if "sphere_radius" in baked_maps:
            try:
                meta["_impostor_sphere_radius"] = float(baked_maps["sphere_radius"])
            except (TypeError, ValueError) as exc:
                logger.debug("Skipped non-numeric sphere_radius metadata: %s", exc)
        if "sphere_center" in baked_maps:
            meta["_impostor_sphere_center"] = str(baked_maps["sphere_center"])
    for key, val in meta.items():
        try:
            impostor_obj[key] = val
        except TypeError as exc:
            logger.debug("Could not assign impostor metadata '%s': %s", key, exc)


def _attach_octahedral_viewport_billboard(
    impostor_obj: Any,
    base_name: str,
    context: Any,
    bdata: Any,
) -> None:
    """Attaches a viewport-facing TRACK_TO helper for live Octahedral viewport preview (muted on export)."""
    if not bpy or getattr(bpy.app, "background", False) or not bdata or not impostor_obj:
        return

    helpers_name = f"{base_name}_Helpers"
    helpers_coll = bdata.collections.get(helpers_name)
    if not helpers_coll:
        helpers_coll = bdata.collections.new(helpers_name)
        sc = getattr(context, "scene", None)
        if sc and sc.collection and helpers_coll.name not in sc.collection.children:
            sc.collection.children.link(helpers_coll)

    target_name = f"{base_name}_Impostor_ViewTarget"
    target_empty = bdata.objects.get(target_name)
    if not target_empty:
        target_empty = bdata.objects.new(target_name, None)
        target_empty.empty_display_type = "PLAIN_AXES"
        target_empty.empty_display_size = 0.2
        if helpers_coll and target_empty.name not in helpers_coll.objects:
            helpers_coll.objects.link(target_empty)

    loc = impostor_obj.location
    target_empty.location = (float(loc[0]), float(loc[1]) - 10.0, float(loc[2]))
    target_empty.hide_render = True

    constraints = impostor_obj.constraints
    track_c = next((c for c in constraints if c.name == "OmniMesh_Viewport_Billboard"), None)
    if not track_c:
        track_c = constraints.new(type="TRACK_TO")
        track_c.name = "OmniMesh_Viewport_Billboard"
    track_c.target = target_empty
    track_c.track_axis = "TRACK_NEGATIVE_Y"
    track_c.up_axis = "UP_Z"
    start_impostor_viewport_timer(base_name)


def _resolve_collision_targets(context: Any, props: Any) -> list[tuple[str, list[Any]]]:
    """Resolves (asset_name, lod0_meshes) pairs strictly following Collection-First & Target Scope."""
    try:
        active_asset = str(props.active_asset or "")
    except AttributeError:
        active_asset = ""

    if active_asset == "ALL":
        targets = [
            (asset_name, meshes)
            for asset_name in get_available_asset_names(context)
            if (meshes := get_asset_base_meshes(context, asset_name))
        ]
        if targets:
            return targets
        fallback_meshes = get_lod0_mesh_objects(context) or get_selected_mesh_objects(context)
        if not fallback_meshes:
            return []
        base = resolve_effective_asset_name(context, props)
        if not base or base in {"AUTO", "NONE", "ALL"}:
            base = resolve_asset_base_name(context, fallback_meshes)
        return [(base, fallback_meshes)]

    if active_asset and active_asset not in {"AUTO", "NONE"}:
        meshes = get_asset_base_meshes(context, active_asset)
        return [(active_asset, meshes)] if meshes else []

    base_name = resolve_effective_asset_name(context, props)
    meshes = get_asset_base_meshes(context, base_name) if base_name and base_name not in {"AUTO", "NONE", "ALL"} else []
    if not meshes:
        meshes = get_lod0_mesh_objects(context) or get_selected_mesh_objects(context)
    if not meshes:
        return []
    if not base_name or base_name in {"AUTO", "NONE", "ALL"}:
        base_name = resolve_asset_base_name(context, meshes)
    return [(base_name, meshes)]


class LOD_OT_generate_collision_hulls(Operator):
    """Generate multi-convex collision decomposition hulls in sibling collection {BaseName}_Colliders."""

    bl_idname = "omnimesh.generate_collision_hulls"
    bl_label = "Generate Collision Hulls"
    bl_description = "Decompose target asset LOD0 meshes into convex collision hulls in {BaseName}_Colliders"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: Any) -> bool:
        return bool(
            context
            and (
                get_available_asset_names(context)
                or get_lod0_mesh_objects(context)
                or get_selected_mesh_objects(context)
            )
        )

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        props = _resolve_hull_props(context)
        if props is None:
            return {"CANCELLED"}

        targets = _resolve_collision_targets(context, props)
        if not targets:
            safe_report(self, {"WARNING"}, "No valid LOD0 mesh objects found for collision generation.")
            return {"CANCELLED"}

        bdata = resolve_blend_data(context)
        if bdata is None:
            safe_report(self, {"ERROR"}, "Missing BlendData context for collision generation.")
            return {"CANCELLED"}

        total_created = 0
        try:
            for asset_name, mesh_objs in targets:
                created_hulls = CollisionManager.generate_colliders_for_objects(
                    mesh_objs,
                    asset_name,
                    mode=props.collision_decomposition_mode,
                    hull_count=props.collision_hull_count,
                    max_verts_per_hull=props.collision_max_verts_per_hull,
                    concavity_threshold=props.collision_concavity_threshold,
                    target_collection_name=f"{asset_name}_Colliders",
                    target_engine=props.target_engine,
                    scene=context.scene,
                    context=context,
                    blend_data=bdata,
                )
                total_created += len(created_hulls)
        except OmniMeshError as exc:
            safe_report(self, {"ERROR"}, f"Collision hull generation failed: {exc}")
            return {"CANCELLED"}

        props.last_generated_collider_count = total_created
        msg = (
            f"Generated {total_created} collision hulls in '{targets[0][0]}_Colliders'"
            if len(targets) == 1
            else f"Generated {total_created} collision hulls across {len(targets)} assets"
        )
        safe_report(self, {"INFO"}, msg)
        return {"FINISHED"}


HULL_IMPOSTOR_OPERATOR_CLASSES = (
    LOD_OT_generate_impostor,
    LOD_OT_generate_collision_hulls,
)
