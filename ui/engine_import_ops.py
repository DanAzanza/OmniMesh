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

        def StringProperty(**kwargs: Any) -> Any:
            return Any

        def BoolProperty(**kwargs: Any) -> Any:
            return Any


try:
    from ..core.engine_import_presets import (
        DEFAULT_ENGINE_IMPORT_PRESET_ID,
        EngineImportPresetManager,
        delete_engine_import_preset,
        duplicate_engine_import_preset,
        get_engine_import_preset,
    )
    from ..core.exceptions import OmniMeshError
    from ..core.gltf_assembly import (
        GLTFAssemblyEngine,
        bind_manifest_to_omnimesh,
        classify_imported_mesh_node,
    )
    from ..core.msfs.project_scanner import MSFSProjectScanner
    from .engine_import_helpers import (
        import_attachments,
        import_cameras,
        import_lighting_points,
        import_spatial_points,
    )
    from .utils import get_or_create_engine_import_collection
    from ..core.hierarchy import safe_remove_collection_objects
    from ..core.texture_resolver import PBRTextureResolver
    from ..core.units import get_scene_unit_scale, is_non_meter_scene
except (ImportError, ValueError):
    from core.engine_import_presets import (
        DEFAULT_ENGINE_IMPORT_PRESET_ID,
        EngineImportPresetManager,
        delete_engine_import_preset,
        duplicate_engine_import_preset,
        get_engine_import_preset,
    )
    from core.exceptions import OmniMeshError
    from core.gltf_assembly import (
        GLTFAssemblyEngine,
        bind_manifest_to_omnimesh,
        classify_imported_mesh_node,
    )
    from core.msfs.project_scanner import MSFSProjectScanner
    from ui.engine_import_helpers import (
        import_attachments,
        import_cameras,
        import_lighting_points,
        import_spatial_points,
    )
    from ui.utils import get_or_create_engine_import_collection
    from core.hierarchy import safe_remove_collection_objects
    from core.texture_resolver import PBRTextureResolver
    from core.units import get_scene_unit_scale, is_non_meter_scene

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

    filter_folder: BoolProperty(
        default=True,
        options={"HIDDEN"},
    )

    def invoke(self, context: Any, event: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        props = getattr(context.scene, "lod_tool", None)
        eng_dir = getattr(props, "engine_import_directory", "") if props else ""
        if eng_dir and hasattr(bpy, "path"):
            abs_dir = bpy.path.abspath(eng_dir)
            if os.path.isdir(abs_dir):
                self.directory = abs_dir
        if not self.directory:
            blend_file = getattr(getattr(bpy, "data", None), "filepath", None)
            if blend_file:
                blend_dir = os.path.dirname(os.path.abspath(blend_file))
                if os.path.isdir(blend_dir):
                    self.directory = blend_dir
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def _resolve_target_models(
        self,
        manifest: Any,
        props: Any,
        preset: dict[str, Any],
    ) -> list[tuple[str, Any]]:
        """Resolves manifest models targeted by the current engine import settings."""
        model_target = getattr(props, "engine_import_model_target", preset.get("model_target", "EXTERIOR_ONLY"))
        target_models: list[tuple[str, Any]] = []
        if model_target in ("EXTERIOR_ONLY", "BOTH_SEPARATE"):
            ext = manifest.exterior_model
            if ext and ext.lods:
                target_models.append(("exterior", ext))
        if model_target in ("INTERIOR_ONLY", "BOTH_SEPARATE"):
            inte = manifest.interior_model
            if inte and inte.lods:
                target_models.append(("interior", inte))
        # Include geometry variants (e.g. Floats, Skis, Cargo)
        if model_target in ("EXTERIOR_ONLY", "BOTH_SEPARATE") and manifest.variants:
            for var_name, var_info in manifest.variants.items():
                if var_info.lods:
                    target_models.append((var_name, var_info))

        # Fallback if no target matched but models exist
        if not target_models and manifest.models:
            first_model = next(iter(manifest.models.values()))
            target_models.append(("exterior", first_model))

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
        sub_assets = {_resolve_sub_asset_name(asset_name, model_name)[0] for model_name, _ in target_models}
        if not sub_assets:
            sub_assets = {asset_name}

        if isinstance(collections_container, dict):
            all_collections = list(collections_container.values())
        else:
            all_collections = list(collections_container)

        removed = 0
        for col in all_collections:
            c_name = getattr(col, "name", "")
            if not c_name:
                continue
            is_target_geo = False
            for sub_asset in sub_assets:
                if c_name == f"{sub_asset}_Mesh":
                    is_target_geo = True
                    break
                lod_prefix = f"{sub_asset}_LOD"
                if c_name.startswith(lod_prefix) and c_name[len(lod_prefix) :].isdigit():
                    is_target_geo = True
                    break
            if is_target_geo:
                removed += safe_remove_collection_objects(col, blend_data=blend_data)
        return removed

    def _import_geometry_models(
        self,
        context: Any,
        manifest: Any,
        asset_name: str,
        props: Any,
        preset: dict[str, Any],
    ) -> tuple[list[Any], dict[int, list[Any]]]:
        """Ingests exterior, interior, and variant glTF LODs and binds to scene tiers."""
        all_imported_objects: list[Any] = []
        lod_mesh_map: dict[int, list[Any]] = {}

        use_lod0_suffix = getattr(props, "engine_import_use_lod0_suffix", preset.get("use_lod0_suffix", True))
        auto_assign_screen = getattr(
            props, "engine_import_auto_assign_screen_pct", preset.get("auto_assign_screen_pct", True)
        )
        dedup_mats = getattr(props, "engine_import_deduplicate_materials", preset.get("deduplicate_materials", True))
        reuse_rig = getattr(props, "engine_import_reuse_master_rig", preset.get("reuse_master_rig", True))

        target_models = self._resolve_target_models(manifest, props, preset)
        unit_scale = get_scene_unit_scale(getattr(context, "scene", None))

        primary_model_name = target_models[0][0] if target_models else "exterior"
        bdata = getattr(context, "blend_data", None) or (getattr(bpy, "data", None) if bpy else None)
        if bdata is None:
            return [], {}
        for model_name, model_info in target_models:
            sub_asset, is_exterior = _resolve_sub_asset_name(asset_name, model_name)

            model_imported_objects: list[Any] = []
            model_master_armature: Optional[Any] = None

            for lod_info in model_info.lods:
                if not lod_info.exists:
                    logger.warning("LOD glTF does not exist: %s", lod_info.gltf_path)
                    continue

                lod_role = f"LOD{lod_info.index}"
                tier_col = get_or_create_engine_import_collection(context, sub_asset, lod_role, use_lod0_suffix)
                if not tier_col:
                    continue

                new_objs = GLTFAssemblyEngine.import_gltf_into_collection(
                    context,
                    lod_info.gltf_path,
                    tier_col,
                    asset_name=sub_asset,
                    is_interior=(not is_exterior),
                    blend_data=bdata,
                )
                if is_non_meter_scene(unit_scale) and new_objs:
                    inv_scale = 1.0 / unit_scale
                    new_set = set(new_objs)
                    for obj in new_objs:
                        if obj.parent is None or obj.parent not in new_set:
                            obj.location = (
                                obj.location[0] * inv_scale,
                                obj.location[1] * inv_scale,
                                obj.location[2] * inv_scale,
                            )
                            obj.scale = (obj.scale[0] * inv_scale, obj.scale[1] * inv_scale, obj.scale[2] * inv_scale)
                    logger.info("Scaled imported glTF roots by %.4f for scene unit_scale=%.6f", inv_scale, unit_scale)
                all_imported_objects.extend(new_objs)
                model_imported_objects.extend(new_objs)

                # Identify meshes (strictly exclude colliders and interaction clickspots from visual tiers)
                meshes = [
                    o
                    for o in new_objs
                    if o.type == "MESH"
                    and classify_imported_mesh_node(o, is_interior=(not is_exterior)) == "RENDER_MESH"
                ]
                if is_exterior or model_name == primary_model_name:
                    lod_mesh_map[lod_info.index] = meshes

                # Capture LOD0 Armature as Master Rig for this specific model
                if lod_info.index == 0 and not model_master_armature:
                    model_master_armature = next((o for o in new_objs if o.type == "ARMATURE"), None)

            # Master Rig Retargeting scoped strictly to this model's objects
            if reuse_rig and model_master_armature and model_imported_objects:
                mods_retargeted = GLTFAssemblyEngine.retarget_armatures_to_master(
                    model_master_armature,
                    model_imported_objects,
                    blend_data=bdata,
                )
                logger.info("Retargeted %d armature modifiers to master rig for '%s'", mods_retargeted, sub_asset)

        # Deduplicate materials across LODs
        if dedup_mats and all_imported_objects:
            mats_remapped = GLTFAssemblyEngine.deduplicate_materials(
                all_imported_objects,
                blend_data=bdata,
            )
            logger.info("Deduplicated %d material slots across LODs", mats_remapped)

        # Bind to OmniMesh Scene LOD Tiers
        if auto_assign_screen:
            bind_manifest_to_omnimesh(context, manifest, lod_mesh_map)

        return all_imported_objects, lod_mesh_map

    def _import_spatial_points(
        self,
        context: Any,
        manifest: Any,
        asset_name: str,
        props: Any,
    ) -> tuple[int, Optional[Any]]:
        return import_spatial_points(context, manifest, asset_name, props)

    def _import_lighting_points(
        self,
        context: Any,
        manifest: Any,
        asset_name: str,
        datum_empty: Optional[Any],
        props: Any,
    ) -> int:
        return import_lighting_points(context, manifest, asset_name, datum_empty, props)

    def _import_cameras(
        self,
        context: Any,
        manifest: Any,
        asset_name: str,
        datum_empty: Optional[Any],
        props: Any,
    ) -> int:
        return import_cameras(context, manifest, asset_name, datum_empty, props)

    def _import_attachments(self, context: Any, manifest: Any) -> int:
        return import_attachments(context, manifest)

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}

        folder = self.directory.strip()
        if not folder or not os.path.isdir(folder):
            self.report({"ERROR"}, "Please select a valid directory.")
            return {"CANCELLED"}

        props = getattr(context.scene, "lod_tool", None)
        if props:
            props.engine_import_directory = folder

        preset_id = getattr(props, "engine_import_preset", "") or DEFAULT_ENGINE_IMPORT_PRESET_ID
        preset = get_engine_import_preset(preset_id)

        # 1. Scan the project
        try:
            manifest = MSFSProjectScanner.scan(folder)
        except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError, Exception) as exc:
            logger.exception("Project scan failed: %s", exc)
            self.report({"ERROR"}, f"Failed scanning project directory: {exc}")
            return {"CANCELLED"}

        asset_name = manifest.asset_name or "Asset"
        if props:
            props.export_base_name = asset_name
            if hasattr(props, "target_engine"):
                try:
                    props.target_engine = "MSFS_2024"
                except (AttributeError, TypeError, ValueError) as exc:
                    logger.debug("Failed setting target_engine to MSFS_2024: %s", exc)
            if hasattr(props, "asset_category") and (
                "aircraft" in preset_id.lower() or "aircraft" in str(manifest.asset_name).lower()
            ):
                try:
                    props.asset_category = "HERO_CHARACTER"
                except (AttributeError, TypeError, ValueError) as exc:
                    logger.debug("Failed setting asset_category to HERO_CHARACTER: %s", exc)

        # Determine feature toggles (settings override preset)
        do_geo = getattr(props, "engine_import_geometry", preset.get("import_geometry", True))
        do_spatial = getattr(props, "engine_import_spatial", preset.get("import_spatial", True))
        do_lights = getattr(props, "engine_import_lights", preset.get("import_lights", True))
        do_cameras = getattr(props, "engine_import_cameras", preset.get("import_cameras", True))
        use_lod0_suffix = getattr(props, "engine_import_use_lod0_suffix", preset.get("use_lod0_suffix", True))

        # 2. Ensure Root Package and Helpers Collections
        get_or_create_engine_import_collection(context, asset_name, "ROOT", use_lod0_suffix)
        get_or_create_engine_import_collection(context, asset_name, "HELPERS")

        # Smart Replace: Remove existing objects in enabled categories before importing
        bdata = getattr(context, "blend_data", None) or (getattr(bpy, "data", None) if bpy else None)
        if bdata is None:
            return {"CANCELLED"}
        if do_spatial:
            spat_col = get_or_create_engine_import_collection(context, asset_name, "SPATIAL")
            safe_remove_collection_objects(spat_col, blend_data=bdata)
            att_col = get_or_create_engine_import_collection(context, asset_name, "ATTACHMENTS")
            safe_remove_collection_objects(att_col, blend_data=bdata)
        if do_lights:
            lit_col = get_or_create_engine_import_collection(context, asset_name, "LIGHTS")
            safe_remove_collection_objects(lit_col, blend_data=bdata)
        if do_cameras:
            cam_col = get_or_create_engine_import_collection(context, asset_name, "CAMERAS")
            safe_remove_collection_objects(cam_col, blend_data=bdata)

        # 3. Import Geometry / LODs
        lod_mesh_map: dict[int, list[Any]] = {}
        relinked_count = 0
        if do_geo and manifest.has_geometry:
            self._clear_existing_geometry_collections(manifest, asset_name, props, preset, bdata)
            try:
                _, lod_mesh_map = self._import_geometry_models(context, manifest, asset_name, props, preset)
            except OmniMeshError as exc:
                logger.error("Engine import glTF ingestion failed: %s", exc)
                self.report({"ERROR"}, str(exc))
                return {"CANCELLED"}

            # Automatic Texture Verification & Relinking across LOD0 materials
            lod0_objs = lod_mesh_map.get(0, [])
            if not lod0_objs and bpy:
                colls = getattr(getattr(bpy, "data", None), "collections", None)
                lod0_c = colls.get(f"{asset_name}_LOD0") or colls.get(asset_name) if colls else None
                if lod0_c:
                    c_objs = getattr(lod0_c, "objects", [])
                    lod0_objs = [o for o in c_objs if getattr(o, "type", "") == "MESH"]

            mats = PBRTextureResolver.extract_unique_materials_from_objects(lod0_objs) if lod0_objs else []

            if mats and bpy:
                relink_roots: list[str] = [folder]
                blend_file = getattr(bpy.data, "filepath", None)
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
                    relinked_count = summary.relinked
                    if summary.has_errors:
                        logger.warning(
                            "Engine import: %s texture(s) could not be resolved in package.", len(summary.unresolved)
                        )
                except Exception as exc:
                    logger.debug("Project texture verification/relink encountered non-fatal error: %s", exc)

        # 4. Ingest Spatial Markers (flight_model.cfg)
        spatial_count = 0
        datum_empty: Optional[Any] = None
        if do_spatial:
            spatial_count, datum_empty = self._import_spatial_points(context, manifest, asset_name, props)

        # 5. Ingest Lights (systems.cfg / light.cfg)
        lights_count = 0
        if do_lights:
            lights_count = self._import_lighting_points(context, manifest, asset_name, datum_empty, props)

        # 6. Ingest Cameras (cameras.cfg)
        cameras_count = 0
        if do_cameras:
            cameras_count = self._import_cameras(context, manifest, asset_name, datum_empty, props)

        # 7. Ingest Modular Attachments (attached_objects.cfg)
        attachments_count = 0
        if do_spatial:
            attachments_count = self._import_attachments(context, manifest)

        # Summary report
        summary_parts = []
        if lod_mesh_map:
            summary_parts.append(f"{len(lod_mesh_map)} LODs")
        if relinked_count:
            summary_parts.append(f"{relinked_count} textures relinked")
        if spatial_count:
            summary_parts.append(f"{spatial_count} markers")
        if lights_count:
            summary_parts.append(f"{lights_count} lights")
        if cameras_count:
            summary_parts.append(f"{cameras_count} cameras")
        if attachments_count:
            summary_parts.append(f"{attachments_count} attachments")

        summary_text = f"Imported {asset_name} ({', '.join(summary_parts) if summary_parts else 'Complete'})"
        if props:
            props.last_engine_import_summary = summary_text
            props.msfs_spatial_status = summary_text

        self.report({"INFO"}, summary_text)
        return {"FINISHED"}


class OMNIMESH_OT_create_engine_import_preset(Operator):
    """Creates a new custom engine import preset."""

    bl_idname = "omnimesh.create_engine_import_preset"
    bl_label = "New Engine Import Preset"
    bl_description = "Creates a new custom engine import preset"
    bl_options = {"REGISTER", "UNDO"}

    preset_name: StringProperty(
        name="Preset Name",
        description="Display name for the new custom engine import preset",
        default="Custom Engine Import",
    )

    def invoke(self, context: Any, event: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        return context.window_manager.invoke_props_dialog(self, width=300)

    def draw(self, context: Any) -> None:
        if not bpy or not self.layout:
            return
        self.layout.prop(self, "preset_name", text="Name")

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        props = getattr(context.scene, "lod_tool", None)
        try:
            new_id = EngineImportPresetManager.create_new_preset(
                name=self.preset_name,
                template_id=DEFAULT_ENGINE_IMPORT_PRESET_ID,
            )
            if props and hasattr(props, "engine_import_preset"):
                from .rna_helpers import assign_enum_property

                assign_enum_property(
                    bpy,
                    props,
                    "engine_import_preset",
                    new_id,
                    first_interval=0.005,
                    logger_inst=logger,
                )
            self.report({"INFO"}, f"Created engine import preset '{self.preset_name}'")
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, f"Failed creating preset: {exc}")
            return {"CANCELLED"}


class OMNIMESH_OT_rename_engine_import_preset(Operator):
    """Renames the active custom engine import preset."""

    bl_idname = "omnimesh.rename_engine_import_preset"
    bl_label = "Rename Engine Import Preset"
    bl_description = "Renames the active custom engine import preset"
    bl_options = {"REGISTER", "UNDO"}

    new_name: StringProperty(
        name="New Name",
        description="New name for the custom engine import preset",
        default="",
    )

    def invoke(self, context: Any, event: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        props = getattr(context.scene, "lod_tool", None)
        active_id = getattr(props, "engine_import_preset", "") or DEFAULT_ENGINE_IMPORT_PRESET_ID
        if EngineImportPresetManager.is_builtin(active_id):
            self.report({"ERROR"}, "Built-in factory presets cannot be renamed. Duplicate it first.")
            return {"CANCELLED"}
        preset = get_engine_import_preset(active_id)
        self.new_name = str(preset.get("name", active_id))
        return context.window_manager.invoke_props_dialog(self, width=300)

    def draw(self, context: Any) -> None:
        if not bpy or not self.layout:
            return
        self.layout.prop(self, "new_name", text="Name")

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        props = getattr(context.scene, "lod_tool", None)
        old_id = getattr(props, "engine_import_preset", "") or DEFAULT_ENGINE_IMPORT_PRESET_ID
        if EngineImportPresetManager.is_builtin(old_id):
            self.report({"ERROR"}, "Cannot rename built-in factory presets.")
            return {"CANCELLED"}
        clean_name = self.new_name.strip()
        if not clean_name:
            self.report({"ERROR"}, "Preset name cannot be empty.")
            return {"CANCELLED"}
        try:
            new_id = EngineImportPresetManager.rename_custom_preset(old_id, clean_name)
            if props and hasattr(props, "engine_import_preset"):
                from .rna_helpers import assign_enum_property

                assign_enum_property(
                    bpy,
                    props,
                    "engine_import_preset",
                    new_id,
                    first_interval=0.005,
                    logger_inst=logger,
                )
            self.report({"INFO"}, f"Renamed preset to '{clean_name}'")
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, f"Rename failed: {exc}")
            return {"CANCELLED"}


class OMNIMESH_OT_duplicate_engine_import_preset(Operator):
    """Duplicates the currently active engine import preset into a custom user preset."""

    bl_idname = "omnimesh.duplicate_engine_import_preset"
    bl_label = "Duplicate Preset"
    bl_description = "Duplicate active engine import preset into a user-customizable copy"
    bl_options = {"REGISTER", "UNDO"}

    new_name: StringProperty(
        name="Preset Name",
        description="Name for the duplicated preset",
        default="",
    )

    def invoke(self, context: Any, event: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        props = getattr(context.scene, "lod_tool", None)
        active_id = getattr(props, "engine_import_preset", "") or DEFAULT_ENGINE_IMPORT_PRESET_ID
        preset = get_engine_import_preset(active_id)
        self.new_name = f"{preset.get('name', active_id)} (Copy)"
        return context.window_manager.invoke_props_dialog(self, width=300)

    def draw(self, context: Any) -> None:
        if not bpy or not self.layout:
            return
        self.layout.prop(self, "new_name", text="Name")

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        props = getattr(context.scene, "lod_tool", None)
        active_id = getattr(props, "engine_import_preset", "") or DEFAULT_ENGINE_IMPORT_PRESET_ID
        try:
            new_id = duplicate_engine_import_preset(active_id, new_name=self.new_name)
            if props:
                from .rna_helpers import assign_enum_property

                assign_enum_property(
                    bpy,
                    props,
                    "engine_import_preset",
                    new_id,
                    first_interval=0.005,
                    logger_inst=logger,
                )
            self.report({"INFO"}, f"Created custom preset '{self.new_name}'")
            return {"FINISHED"}
        except Exception as exc:
            self.report({"ERROR"}, f"Failed duplicating preset: {exc}")
            return {"CANCELLED"}


class OMNIMESH_OT_delete_engine_import_preset(Operator):
    """Deletes the selected custom engine import preset."""

    bl_idname = "omnimesh.delete_engine_import_preset"
    bl_label = "Delete Custom Preset"
    bl_description = "Permanently deletes the selected user engine import preset"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: Any) -> bool:
        if not bpy or not context:
            return False
        props = getattr(context.scene, "lod_tool", None)
        active_id = getattr(props, "engine_import_preset", "")
        return not EngineImportPresetManager.is_builtin(active_id)

    def invoke(self, context: Any, event: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        wm = getattr(context, "window_manager", None)
        if wm and hasattr(wm, "invoke_confirm"):
            return wm.invoke_confirm(self, event)
        return self.execute(context)

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        props = getattr(context.scene, "lod_tool", None)
        active_id = getattr(props, "engine_import_preset", "")
        if EngineImportPresetManager.is_builtin(active_id):
            self.report({"WARNING"}, "Cannot delete built-in factory preset.")
            return {"CANCELLED"}

        if props and hasattr(props, "engine_import_preset"):
            props.engine_import_preset = DEFAULT_ENGINE_IMPORT_PRESET_ID

        deleted = delete_engine_import_preset(active_id)
        if deleted:
            self.report({"INFO"}, f"Deleted preset '{active_id}'")
            return {"FINISHED"}
        else:
            self.report({"ERROR"}, f"Failed deleting preset '{active_id}'")
            return {"CANCELLED"}


classes = (
    OMNIMESH_OT_import_engine_project,
    OMNIMESH_OT_create_engine_import_preset,
    OMNIMESH_OT_rename_engine_import_preset,
    OMNIMESH_OT_duplicate_engine_import_preset,
    OMNIMESH_OT_delete_engine_import_preset,
)


def register():
    from .rna_helpers import register_classes

    register_classes(bpy, classes, logger_inst=logger)


def unregister():
    from .rna_helpers import unregister_classes

    unregister_classes(bpy, classes, logger_inst=logger)
