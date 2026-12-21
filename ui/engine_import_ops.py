# pyright: reportInvalidTypeForm=none
"""
OmniMesh Engine Project Importer Operators.
Provides directory-driven one-click ingestion of engine project packages (MSFS 2024),
including glTF LOD hierarchies, spatial markers, lighting, and cameras with neutral multi-engine naming.
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Any, Optional

try:
    from ..core.engine_import_presets import (
        DEFAULT_ENGINE_IMPORT_PRESET_ID,
        get_engine_import_preset,
    )
    from ..core.exceptions import OmniMeshError
    from ..core.gltf_assembly import (
        GLTFAssemblyEngine,
        bind_manifest_to_omnimesh,
        classify_imported_mesh_node,
    )
    from ..core.hierarchy import safe_remove_collection_objects
    from ..core.msfs.project_scanner import MSFSProjectScanner
    from ..core.texture_resolver import PBRTextureResolver
    from ..core.units import get_scene_unit_scale, is_non_meter_scene
    from .engine_import_helpers import (
        import_attachments,
        import_cameras,
        import_lighting_points,
        import_spatial_points,
    )
    from .engine_import_preset_ops import (
        ENGINE_IMPORT_PRESET_CLASSES,
        OMNIMESH_OT_create_engine_import_preset,
        OMNIMESH_OT_delete_engine_import_preset,
        OMNIMESH_OT_duplicate_engine_import_preset,
        OMNIMESH_OT_rename_engine_import_preset,
    )
    from .rna_helpers import mock_prop, register_classes, unregister_classes
    from .utils import (
        get_or_create_engine_import_collection,
        resolve_blend_data,
        resolve_ui_path,
        safe_report,
    )
except (ImportError, ValueError):
    from core.engine_import_presets import (
        DEFAULT_ENGINE_IMPORT_PRESET_ID,
        get_engine_import_preset,
    )
    from core.exceptions import OmniMeshError
    from core.gltf_assembly import (
        GLTFAssemblyEngine,
        bind_manifest_to_omnimesh,
        classify_imported_mesh_node,
    )
    from core.hierarchy import safe_remove_collection_objects
    from core.msfs.project_scanner import MSFSProjectScanner
    from core.texture_resolver import PBRTextureResolver
    from core.units import get_scene_unit_scale, is_non_meter_scene
    from ui.engine_import_helpers import (
        import_attachments,
        import_cameras,
        import_lighting_points,
        import_spatial_points,
    )
    from ui.engine_import_preset_ops import (
        ENGINE_IMPORT_PRESET_CLASSES,
        OMNIMESH_OT_create_engine_import_preset,
        OMNIMESH_OT_delete_engine_import_preset,
        OMNIMESH_OT_duplicate_engine_import_preset,
        OMNIMESH_OT_rename_engine_import_preset,
    )
    from ui.rna_helpers import mock_prop, register_classes, unregister_classes
    from ui.utils import (
        get_or_create_engine_import_collection,
        resolve_blend_data,
        resolve_ui_path,
        safe_report,
    )

if TYPE_CHECKING:
    import bpy
    from bpy.props import BoolProperty, StringProperty
    from bpy.types import Operator
else:
    try:
        import bpy
        from bpy.props import BoolProperty, StringProperty
        from bpy.types import Operator
    except ImportError:
        bpy = None
        Operator = object
        StringProperty = mock_prop
        BoolProperty = mock_prop

logger = logging.getLogger(__name__)


def _resolve_sub_asset_name(asset_name: str, model_name: str) -> tuple[str, bool]:
    """Resolves sub-asset collection stem and exterior flag for a manifest model entry."""
    tag_lower = model_name.lower()
    is_exterior = tag_lower in ("exterior", "normal", "base")
    if is_exterior:
        return asset_name, True
    if tag_lower in ("interior", "cockpit"):
        return f"{asset_name}_Interior", False
    return f"{asset_name}_{model_name.capitalize()}", False


def _scale_imported_roots(new_objs: list[Any], unit_scale: float, context: Any) -> None:
    """Scales imported glTF root objects to match non-meter Blender scene units."""
    if not (is_non_meter_scene(unit_scale) and new_objs):
        return
    inv_scale = 1.0 / unit_scale
    new_set = set(new_objs)
    for obj in new_objs:
        if obj.parent is None or obj.parent not in new_set:
            obj.location = (obj.location[0] * inv_scale, obj.location[1] * inv_scale, obj.location[2] * inv_scale)
            obj.scale = (obj.scale[0] * inv_scale, obj.scale[1] * inv_scale, obj.scale[2] * inv_scale)
    vl = getattr(context, "view_layer", None)
    if vl is not None and hasattr(vl, "update"):
        vl.update()
    logger.info("Scaled imported glTF roots by %.4f for scene unit_scale=%.6f", inv_scale, unit_scale)


def _collection_matches_sub_asset(c_name: str, sub_assets: set[str]) -> bool:
    for sub_asset in sub_assets:
        if c_name == f"{sub_asset}_Mesh":
            return True
        lod_prefix = f"{sub_asset}_LOD"
        if c_name.startswith(lod_prefix) and c_name[len(lod_prefix) :].isdigit():
            return True
    return False


def _clear_category_collections(
    context: Any,
    bdata: Any,
    asset_name: str,
    *,
    has_interior: bool,
    do_spatial: bool,
    do_lights: bool,
    do_cameras: bool,
) -> None:
    if do_spatial:
        for role in ("SPATIAL", "ATTACHMENTS"):
            safe_remove_collection_objects(
                get_or_create_engine_import_collection(context, asset_name, role), blend_data=bdata
            )
    if do_lights:
        safe_remove_collection_objects(
            get_or_create_engine_import_collection(context, asset_name, "LIGHTS"), blend_data=bdata
        )
        if has_interior:
            safe_remove_collection_objects(
                get_or_create_engine_import_collection(context, f"{asset_name}_Interior", "LIGHTS"), blend_data=bdata
            )
    if do_cameras:
        safe_remove_collection_objects(
            get_or_create_engine_import_collection(context, asset_name, "CAMERAS"), blend_data=bdata
        )
        if has_interior:
            safe_remove_collection_objects(
                get_or_create_engine_import_collection(context, f"{asset_name}_Interior", "CAMERAS"), blend_data=bdata
            )


def _find_lod0_meshes_in_collections(colls: Any, primary_sub_asset: str, asset_name: str) -> list[Any]:
    if colls is None:
        return []
    for cname in (f"{primary_sub_asset}_LOD0", primary_sub_asset, f"{asset_name}_LOD0", asset_name):
        lod0_c = colls.get(cname)
        if lod0_c is None:
            continue
        meshes = [o for o in lod0_c.objects if o.type == "MESH"]
        if meshes:
            return meshes
    return []


def _relink_imported_textures(
    folder: str,
    asset_name: str,
    primary_sub_asset: str,
    lod_mesh_map: dict[int, list[Any]],
    bdata: Any,
) -> int:
    lod0_objs = lod_mesh_map.get(0, []) or _find_lod0_meshes_in_collections(
        bdata.collections, primary_sub_asset, asset_name
    )
    mats = PBRTextureResolver.extract_unique_materials_from_objects(lod0_objs) if lod0_objs else []
    if not mats:
        return 0
    relink_roots: list[str] = [folder]
    blend_fp = getattr(bdata, "filepath", None)
    blend_file = blend_fp if isinstance(blend_fp, str) and blend_fp else None
    if blend_file:
        blend_dir = os.path.dirname(os.path.abspath(blend_file))
        if blend_dir and blend_dir not in relink_roots:
            relink_roots.append(blend_dir)
    try:
        summary = PBRTextureResolver.resolve_material_textures(
            materials=mats,
            search_roots=relink_roots,
            asset_name=asset_name,
            blend_filepath=blend_file,
            make_relative=True,
            blend_data=bdata,
        )
        if summary.has_errors:
            logger.warning("Engine import: %s texture(s) could not be resolved in package.", len(summary.unresolved))
        return int(summary.relinked)
    except (OmniMeshError, OSError, ValueError) as exc:
        logger.debug("Project texture verification/relink encountered non-fatal error: %s", exc)
        return 0


def _apply_import_metadata(props: Any, asset_name: str, preset_id: str) -> None:
    if props is None:
        return
    props.export_base_name = asset_name
    if hasattr(props, "target_engine"):
        try:
            props.target_engine = "MSFS_2024"
        except (AttributeError, TypeError, ValueError) as exc:
            logger.debug("Failed setting target_engine to MSFS_2024: %s", exc)
    if hasattr(props, "asset_category") and ("aircraft" in preset_id.lower() or "aircraft" in asset_name.lower()):
        try:
            props.asset_category = "HERO_CHARACTER"
        except (AttributeError, TypeError, ValueError) as exc:
            logger.debug("Failed setting asset_category to HERO_CHARACTER: %s", exc)


def _format_import_summary(
    asset_name: str,
    lod_count: int,
    relinked_count: int,
    spatial_count: int,
    lights_count: int,
    cameras_count: int,
    attachments_count: int,
) -> str:
    parts = [
        f"{count} {label}"
        for count, label in (
            (lod_count, "LODs"),
            (relinked_count, "textures relinked"),
            (spatial_count, "markers"),
            (lights_count, "lights"),
            (cameras_count, "cameras"),
            (attachments_count, "attachments"),
        )
        if count
    ]
    return f"Imported {asset_name} ({', '.join(parts) if parts else 'Complete'})"


class OMNIMESH_OT_import_engine_project(Operator):
    """Selects an engine/aircraft project folder to ingest LOD meshes, spatial markers, lighting, and cameras."""

    bl_idname = "omnimesh.import_engine_project"
    bl_label = "Import Engine Project"
    bl_description = (
        "Select an aircraft/engine project folder to ingest geometry LODs, spatial markers, lights, and cameras"
    )
    bl_options = {"REGISTER", "UNDO"}

    directory: StringProperty(
        name="Project Folder",
        description="Path to engine project package or aircraft root folder",
        subtype="DIR_PATH",
        default="",
        options={"PATH_SUPPORTS_BLEND_RELATIVE"},
    )
    filter_folder: BoolProperty(default=True, options={"HIDDEN"})

    def invoke(self, context: Any, event: Any) -> set[Any]:
        wm = getattr(context, "window_manager", None) if context else None
        if not bpy or wm is None:
            return {"CANCELLED"}
        scene = getattr(context, "scene", None)
        props = getattr(scene, "lod_tool", None) if scene is not None else None
        eng_dir = props.engine_import_directory if props is not None else ""
        if eng_dir:
            abs_dir = resolve_ui_path(eng_dir, context)
            if abs_dir and os.path.isdir(abs_dir):
                self.directory = abs_dir
        if not self.directory:
            bdata = resolve_blend_data(context)
            blend_fp = getattr(bdata, "filepath", None) if bdata is not None else None
            if isinstance(blend_fp, str) and blend_fp:
                blend_dir = os.path.dirname(os.path.abspath(blend_fp))
                if os.path.isdir(blend_dir):
                    self.directory = blend_dir
        wm.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def _resolve_target_models(self, manifest: Any, props: Any, preset: dict[str, Any]) -> list[tuple[str, Any]]:
        """Resolves manifest models targeted by the current engine import settings."""
        model_target = getattr(props, "engine_import_model_target", preset.get("model_target", "EXTERIOR_ONLY"))
        target_models: list[tuple[str, Any]] = []
        if (
            model_target in ("EXTERIOR_ONLY", "BOTH_SEPARATE")
            and manifest.exterior_model
            and manifest.exterior_model.lods
        ):
            target_models.append(("exterior", manifest.exterior_model))
        if (
            model_target in ("INTERIOR_ONLY", "BOTH_SEPARATE")
            and manifest.interior_model
            and manifest.interior_model.lods
        ):
            target_models.append(("interior", manifest.interior_model))
        if model_target in ("EXTERIOR_ONLY", "BOTH_SEPARATE") and manifest.variants:
            target_models.extend((name, info) for name, info in manifest.variants.items() if info.lods)
        if not target_models and manifest.models:
            target_models.append(("exterior", next(iter(manifest.models.values()))))
        return target_models

    def _clear_existing_geometry_collections(
        self,
        manifest: Any,
        asset_name: str,
        props: Any,
        preset: dict[str, Any],
        blend_data: Any,
    ) -> int:
        """Removes existing geometry/LOD objects for targeted sub-assets prior to re-import."""
        collections_container = getattr(blend_data, "collections", None)
        if collections_container is None:
            return 0
        target_models = self._resolve_target_models(manifest, props, preset)
        sub_assets = {_resolve_sub_asset_name(asset_name, name)[0] for name, _ in target_models} or {asset_name}
        all_collections = (
            list(collections_container.values())
            if isinstance(collections_container, dict)
            else list(collections_container)
        )
        return sum(
            safe_remove_collection_objects(col, blend_data=blend_data)
            for col in all_collections
            if col.name and _collection_matches_sub_asset(col.name, sub_assets)
        )

    def _import_single_model(
        self,
        context: Any,
        bdata: Any,
        asset_name: str,
        model_name: str,
        model_info: Any,
        *,
        is_primary: bool,
        use_lod0_suffix: bool,
        reuse_rig: bool,
        unit_scale: float,
        lod_mesh_map: dict[int, list[Any]],
    ) -> list[Any]:
        sub_asset, is_exterior = _resolve_sub_asset_name(asset_name, model_name)
        model_objs: list[Any] = []
        master_armature: Optional[Any] = None
        for lod_info in model_info.lods:
            if not lod_info.exists:
                logger.warning("LOD glTF does not exist: %s", lod_info.gltf_path)
                continue
            tier_col = get_or_create_engine_import_collection(
                context, sub_asset, f"LOD{lod_info.index}", use_lod0_suffix
            )
            if tier_col is None:
                continue
            new_objs = GLTFAssemblyEngine.import_gltf_into_collection(
                context,
                lod_info.gltf_path,
                tier_col,
                asset_name=sub_asset,
                is_interior=(not is_exterior),
                blend_data=bdata,
            )
            _scale_imported_roots(new_objs, unit_scale, context)
            model_objs.extend(new_objs)
            if is_exterior or is_primary:
                lod_mesh_map[lod_info.index] = [
                    o
                    for o in new_objs
                    if o.type == "MESH"
                    and classify_imported_mesh_node(o, is_interior=(not is_exterior)) == "RENDER_MESH"
                ]
            if lod_info.index == 0 and master_armature is None:
                master_armature = next((o for o in new_objs if o.type == "ARMATURE"), None)
        if reuse_rig and master_armature and model_objs:
            GLTFAssemblyEngine.retarget_armatures_to_master(master_armature, model_objs, blend_data=bdata)
        return model_objs

    def _import_geometry_models(
        self,
        context: Any,
        manifest: Any,
        asset_name: str,
        props: Any,
        preset: dict[str, Any],
    ) -> tuple[list[Any], dict[int, list[Any]]]:
        """Ingests exterior, interior, and variant glTF LODs and binds to scene tiers."""
        bdata = resolve_blend_data(context)
        if bdata is None:
            return [], {}
        use_lod0_suffix = getattr(props, "engine_import_use_lod0_suffix", preset.get("use_lod0_suffix", True))
        auto_assign = getattr(props, "engine_import_auto_assign_screen_pct", preset.get("auto_assign_screen_pct", True))
        dedup_mats = getattr(props, "engine_import_deduplicate_materials", preset.get("deduplicate_materials", True))
        reuse_rig = getattr(props, "engine_import_reuse_master_rig", preset.get("reuse_master_rig", True))
        target_models = self._resolve_target_models(manifest, props, preset)
        unit_scale = get_scene_unit_scale(getattr(context, "scene", None))
        primary_name = target_models[0][0] if target_models else "exterior"

        all_objs: list[Any] = []
        lod_mesh_map: dict[int, list[Any]] = {}
        for model_name, model_info in target_models:
            all_objs.extend(
                self._import_single_model(
                    context,
                    bdata,
                    asset_name,
                    model_name,
                    model_info,
                    is_primary=(model_name == primary_name),
                    use_lod0_suffix=use_lod0_suffix,
                    reuse_rig=reuse_rig,
                    unit_scale=unit_scale,
                    lod_mesh_map=lod_mesh_map,
                )
            )
        if dedup_mats and all_objs:
            GLTFAssemblyEngine.deduplicate_materials(all_objs, blend_data=bdata)
        if auto_assign:
            bind_manifest_to_omnimesh(context, manifest, lod_mesh_map)
        return all_objs, lod_mesh_map

    def _import_spatial_points(
        self, context: Any, manifest: Any, asset_name: str, props: Any
    ) -> tuple[int, Optional[Any]]:
        return import_spatial_points(context, manifest, asset_name, props)

    def _import_lighting_points(
        self, context: Any, manifest: Any, asset_name: str, datum_empty: Optional[Any], props: Any
    ) -> int:
        return import_lighting_points(context, manifest, asset_name, datum_empty, props)

    def _import_cameras(
        self, context: Any, manifest: Any, asset_name: str, datum_empty: Optional[Any], props: Any
    ) -> int:
        return import_cameras(context, manifest, asset_name, datum_empty, props)

    def _import_attachments(self, context: Any, manifest: Any) -> int:
        return import_attachments(context, manifest)

    def _ingest_manifest_sections(
        self,
        context: Any,
        bdata: Any,
        manifest: Any,
        folder: str,
        asset_name: str,
        props: Any,
        preset: dict[str, Any],
    ) -> str | None:
        do_geo = getattr(props, "engine_import_geometry", preset.get("import_geometry", True))
        do_spatial = getattr(props, "engine_import_spatial", preset.get("import_spatial", True))
        do_lights = getattr(props, "engine_import_lights", preset.get("import_lights", True))
        do_cameras = getattr(props, "engine_import_cameras", preset.get("import_cameras", True))
        use_lod0 = getattr(props, "engine_import_use_lod0_suffix", preset.get("use_lod0_suffix", True))

        get_or_create_engine_import_collection(context, asset_name, "ROOT", use_lod0)
        get_or_create_engine_import_collection(context, asset_name, "HELPERS")
        has_interior = manifest.interior_model is not None or f"{asset_name}_Interior" in bdata.collections
        _clear_category_collections(
            context,
            bdata,
            asset_name,
            has_interior=has_interior,
            do_spatial=do_spatial,
            do_lights=do_lights,
            do_cameras=do_cameras,
        )

        lod_mesh_map: dict[int, list[Any]] = {}
        relinked_count = 0
        if do_geo and manifest.has_geometry:
            self._clear_existing_geometry_collections(manifest, asset_name, props, preset, bdata)
            try:
                _, lod_mesh_map = self._import_geometry_models(context, manifest, asset_name, props, preset)
            except OmniMeshError as exc:
                logger.error("Engine import glTF ingestion failed: %s", exc)
                safe_report(self, {"ERROR"}, str(exc))
                return None
            target_models = self._resolve_target_models(manifest, props, preset)
            primary_sub = _resolve_sub_asset_name(asset_name, target_models[0][0])[0] if target_models else asset_name
            relinked_count = _relink_imported_textures(folder, asset_name, primary_sub, lod_mesh_map, bdata)

        spatial_count, datum_empty = (
            self._import_spatial_points(context, manifest, asset_name, props) if do_spatial else (0, None)
        )
        lights_count = (
            self._import_lighting_points(context, manifest, asset_name, datum_empty, props) if do_lights else 0
        )
        cameras_count = self._import_cameras(context, manifest, asset_name, datum_empty, props) if do_cameras else 0
        attachments_count = self._import_attachments(context, manifest) if do_spatial else 0
        return _format_import_summary(
            asset_name, len(lod_mesh_map), relinked_count, spatial_count, lights_count, cameras_count, attachments_count
        )

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        folder = resolve_ui_path(self.directory.strip(), context)
        if not folder or not os.path.isdir(folder):
            safe_report(self, {"ERROR"}, "Please select a valid directory.")
            return {"CANCELLED"}
        bdata = resolve_blend_data(context)
        if bdata is None:
            safe_report(self, {"ERROR"}, "BlendData is not available for engine import.")
            return {"CANCELLED"}

        scene = getattr(context, "scene", None)
        props = getattr(scene, "lod_tool", None) if scene is not None else None
        if props is not None:
            props.engine_import_directory = folder
        preset_id = (props.engine_import_preset if props is not None else "") or DEFAULT_ENGINE_IMPORT_PRESET_ID
        preset = get_engine_import_preset(preset_id)
        try:
            manifest = MSFSProjectScanner.scan(folder)
        except (OmniMeshError, OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
            logger.exception("Project scan failed: %s", exc)
            safe_report(self, {"ERROR"}, f"Failed scanning project directory: {exc}")
            return {"CANCELLED"}

        asset_name = manifest.asset_name or "Asset"
        _apply_import_metadata(props, asset_name, preset_id)
        summary_text = self._ingest_manifest_sections(context, bdata, manifest, folder, asset_name, props, preset)
        if summary_text is None:
            return {"CANCELLED"}
        if props is not None:
            props.last_engine_import_summary = summary_text
            props.msfs_spatial_status = summary_text
        safe_report(self, {"INFO"}, summary_text)
        return {"FINISHED"}


classes = (
    OMNIMESH_OT_import_engine_project,
    *ENGINE_IMPORT_PRESET_CLASSES,
)

__all__ = [
    "classes",
    "OMNIMESH_OT_import_engine_project",
    "OMNIMESH_OT_create_engine_import_preset",
    "OMNIMESH_OT_rename_engine_import_preset",
    "OMNIMESH_OT_duplicate_engine_import_preset",
    "OMNIMESH_OT_delete_engine_import_preset",
    "register",
    "unregister",
]


def register() -> None:
    register_classes(bpy, classes, logger_inst=logger)


def unregister() -> None:
    unregister_classes(bpy, classes, logger_inst=logger)
