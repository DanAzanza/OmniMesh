"""
Unity 6 Exporter for LOD Meshes and Collision Hulls.
"""

from __future__ import annotations

from collections.abc import Sequence
import logging
import os
import re
from typing import TYPE_CHECKING, cast

try:
    from ..core.exceptions import ExportPipelineError, OmniMeshError
    from ..core.io_utils import atomic_write_text, sanitize_filename
    from ..core.units import get_scene_unit_scale, is_non_meter_scene
except (ImportError, ValueError):
    from core.exceptions import ExportPipelineError, OmniMeshError
    from core.io_utils import atomic_write_text, sanitize_filename
    from core.units import get_scene_unit_scale, is_non_meter_scene

from .base import (
    EngineExporterBase,
    resolve_export_directory,
    restore_object_names,
    safe_rename_objects,
    scoped_export_visibility,
    scoped_object_mode_and_selection,
)
from .engine_export import AssetExportPayload, AssetMeshResolver, is_impostor_object

if TYPE_CHECKING:
    import bpy
    from bpy.types import BlendData
else:
    try:
        import bpy
    except ImportError:
        bpy = None
    BlendData = object

logger = logging.getLogger(__name__)

_COLLIDER_VALID_RE = re.compile(r"(_Collider(?:_?\d+)?$|^UCX_)")
_LOD_OR_DUPLICATE_SUFFIX_RE = re.compile(r"(?:_LOD\d+)?(?:\.\d+)?$", flags=re.IGNORECASE)

_UNITY_POSTPROCESSOR_CS_TEMPLATE = """// OmniMesh Generated Unity 6 AssetPostprocessor
// Place inside any Editor/ folder under Assets/ to automate Collider & Texture import setup.
#if UNITY_EDITOR
using System.Text.RegularExpressions;
using UnityEditor;
using UnityEngine;

public class OmniMeshPostprocessor : AssetPostprocessor
{
    private static readonly Regex ColliderPattern = new Regex(
        @"(_Collider(_?\\d+)?$|^UCX_)",
        RegexOptions.IgnoreCase | RegexOptions.Compiled
    );
    private static readonly Regex NormalTexPattern = new Regex(
        @"_(normal|norm)\\.(png|tga|jpg|jpeg|exr|tif|tiff)$",
        RegexOptions.IgnoreCase | RegexOptions.Compiled
    );

    private void OnPreprocessTexture()
    {
        var importer = assetImporter as TextureImporter;
        if (importer == null)
        {
            return;
        }

        string lowerPath = assetPath.ToLowerInvariant();
        if (NormalTexPattern.IsMatch(lowerPath) && !lowerPath.Contains("_impostor_normal"))
        {
            importer.textureType = TextureImporterType.NormalMap;
        }
        else if (
            lowerPath.Contains("_impostor_normal")
            || lowerPath.Contains("_maskmap")
            || lowerPath.Contains("_metallic")
            || lowerPath.Contains("_ao")
            || lowerPath.Contains("_orm")
            || lowerPath.Contains("_comp")
        )
        {
            importer.sRGBTexture = false;
        }
    }

    private void OnPostprocessModel(GameObject root)
    {
        if (root == null)
        {
            return;
        }

        foreach (Transform child in root.GetComponentsInChildren<Transform>(true))
        {
            if (!ColliderPattern.IsMatch(child.name))
            {
                continue;
            }

            var meshFilter = child.GetComponent<MeshFilter>();
            if (meshFilter != null && meshFilter.sharedMesh != null)
            {
                var collider = child.gameObject.GetComponent<MeshCollider>();
                if (collider == null)
                {
                    collider = child.gameObject.AddComponent<MeshCollider>();
                }
                collider.sharedMesh = meshFilter.sharedMesh;
                collider.convex = true;
            }

            var renderer = child.GetComponent<MeshRenderer>();
            if (renderer != null)
            {
                Object.DestroyImmediate(renderer);
            }
            if (meshFilter != null)
            {
                Object.DestroyImmediate(meshFilter);
            }
        }
    }
}
#endif
"""


def _safe_scene(context: bpy.types.Context) -> bpy.types.Scene | None:
    try:
        return context.scene
    except AttributeError:
        return None


def _collect_existing_names(bdata_objs: bpy.types.BlendDataObjects | None) -> set[str]:
    if bdata_objs is None:
        return set()
    names: set[str] = set()
    try:
        for item in bdata_objs:
            names.add(item if isinstance(item, str) else item.name)
    except (TypeError, AttributeError, ReferenceError):
        return set()
    return names


def _normalize_unity_lod_names(
    payload: AssetExportPayload,
    _clean_name: str = "",
    *,
    existing_names: set[str] | None = None,
) -> dict[bpy.types.Object, str]:
    """Applies Unity's ``_LOD0..N`` suffix convention transactionally across geometry LODs."""
    geom_tiers = {
        tier_idx: [obj for obj in tier_objs if not is_impostor_object(obj, payload)]
        for tier_idx, tier_objs in payload.lod_tiers.items()
    }
    non_empty_tiers = {k: v for k, v in geom_tiers.items() if v}
    if len(non_empty_tiers) <= 1:
        return {}

    rename_plan: list[tuple[bpy.types.Object, str]] = []
    for tier_idx, tier_objs in non_empty_tiers.items():
        expected_sfx = f"_LOD{tier_idx}"
        for obj in tier_objs:
            if obj.name.endswith(expected_sfx):
                continue
            stem = _LOD_OR_DUPLICATE_SUFFIX_RE.sub("", obj.name)
            rename_plan.append((obj, f"{stem}{expected_sfx}"))

    return safe_rename_objects(rename_plan, existing_names=existing_names)


def _gather_export_objects(payload: AssetExportPayload) -> list[bpy.types.Object]:
    export_objects: list[bpy.types.Object] = []
    for tier_idx in sorted(payload.lod_tiers.keys()):
        for obj in payload.lod_tiers[tier_idx]:
            if not is_impostor_object(obj, payload) and obj not in export_objects:
                export_objects.append(obj)
    return export_objects


class UnityExporter(EngineExporterBase):
    """Exports multi-tier meshes, colliders, and ``OmniMeshPostprocessor.cs`` for Unity 6."""

    @staticmethod
    def generate_postprocessor_cs() -> str:
        """Generates a self-contained Unity 6 Editor AssetPostprocessor for colliders and PBR textures."""
        return _UNITY_POSTPROCESSOR_CS_TEMPLATE

    @classmethod
    def _write_postprocessor_helper(cls, export_dir: str, warnings: list[str] | None = None) -> None:
        """Writes Editor/OmniMeshPostprocessor.cs alongside the exported FBX."""
        _ = warnings
        cs_path = os.path.join(export_dir, "Editor", "OmniMeshPostprocessor.cs")
        try:
            atomic_write_text(
                cs_path,
                cls.generate_postprocessor_cs(),
                encoding="utf-8",
                prefix="omnimesh_unity_",
                sync=True,
                create_parents=True,
            )
        except OSError as exc:
            raise ExportPipelineError(f"Failed writing Unity Editor helper '{cs_path}': {exc}") from exc

    @classmethod
    def _select_and_export_fbx(
        cls,
        context: bpy.types.Context,
        fbx_path: str,
        export_objects: Sequence[bpy.types.Object],
        collider_objects: Sequence[bpy.types.Object],
        armature_obj: bpy.types.Object | None,
    ) -> None:
        vl = context.view_layer
        bpy.ops.object.select_all(action="DESELECT")
        for obj in export_objects:
            obj.select_set(True)
        for c_obj in collider_objects:
            c_obj.select_set(True)
        if armature_obj is not None:
            armature_obj.select_set(True)

        if vl is not None and vl.objects is not None:
            vl.objects.active = (
                armature_obj if armature_obj is not None else (export_objects[0] if export_objects else None)
            )

        bpy.ops.export_scene.fbx(
            filepath=fbx_path,
            use_selection=True,
            apply_unit_scale=True,
            apply_scale_options="FBX_SCALE_ALL",
            bake_space_transform=armature_obj is None,
            add_leaf_bones=armature_obj is None,
            object_types={"MESH", "ARMATURE", "EMPTY"},
            mesh_smooth_type="FACE",
            primary_bone_axis="Y",
            secondary_bone_axis="X",
            armature_nodetype="NULL",
        )

    @classmethod
    def _execute_export_transaction(
        cls,
        context: bpy.types.Context,
        bdata: BlendData | None,
        clean_name: str,
        resolved_dir: str,
        payload: AssetExportPayload,
        export_objects: list[bpy.types.Object],
        visibility_warnings: list[str],
    ) -> str:
        collider_objects = list(payload.collider_objects)
        armature_obj = payload.armature_obj
        all_export_items = export_objects + collider_objects + ([armature_obj] if armature_obj is not None else [])
        fbx_path = os.path.join(resolved_dir, f"{clean_name}.fbx")
        bdata_objs = bdata.objects if bdata is not None else None
        existing_names = _collect_existing_names(bdata_objs)

        orig_collider_names: dict[bpy.types.Object, str] = {}
        orig_lod_names: dict[bpy.types.Object, str] = {}

        with scoped_object_mode_and_selection(
            context,
            visibility_warnings,
            mode_set_fn=bpy.ops.object.mode_set if context.mode != "OBJECT" else None,
            select_all_fn=bpy.ops.object.select_all,
        ):
            try:
                collider_plan = [
                    (c_obj, f"{clean_name}_Collider_{idx:02d}")
                    for idx, c_obj in enumerate(collider_objects, start=1)
                    if not _COLLIDER_VALID_RE.search(c_obj.name)
                ]
                orig_collider_names = safe_rename_objects(collider_plan, existing_names=existing_names)
                orig_lod_names = _normalize_unity_lod_names(payload, clean_name, existing_names=existing_names)

                with scoped_export_visibility(context, all_export_items, warnings=visibility_warnings):
                    cls._select_and_export_fbx(context, fbx_path, export_objects, collider_objects, armature_obj)
                    cls._write_postprocessor_helper(resolved_dir)
                return fbx_path
            finally:
                restore_object_names(orig_lod_names, visibility_warnings, "lod")
                restore_object_names(orig_collider_names, visibility_warnings, "collider")

    @classmethod
    def export_asset(
        cls,
        context: bpy.types.Context | None,
        export_dir: str,
        asset_name: str,
        **kwargs: object,
    ) -> tuple[bool, str]:
        if bpy is None or context is None:
            return False, "Blender bpy not available."
        clean_name = sanitize_filename(asset_name, fallback="SM_Asset")
        try:
            resolved_dir = resolve_export_directory(export_dir, context)
        except ExportPipelineError as exc:
            return False, str(exc)

        scene = _safe_scene(context)
        unit_scale = get_scene_unit_scale(scene)
        if is_non_meter_scene(unit_scale):
            logger.info("Unity export: unit_scale=%.6f; applying apply_unit_scale=True with FBX_SCALE_ALL.", unit_scale)

        bdata_in = kwargs.get("blend_data")
        bdata = cast("BlendData | None", bdata_in) if bdata_in is not None else context.blend_data
        payload = AssetMeshResolver.resolve_payload(context, clean_name, blend_data=bdata)
        export_objects = _gather_export_objects(payload) if payload.lod_tiers else []
        if not export_objects:
            return False, f"No generated LOD objects found for '{asset_name}'"

        visibility_warnings: list[str] = []
        try:
            fbx_path = cls._execute_export_transaction(
                context, bdata, clean_name, resolved_dir, payload, export_objects, visibility_warnings
            )
            return True, f"Unity FBX package exported to: {fbx_path}"
        except ExportPipelineError as exc:
            return False, str(exc)
        except (
            OmniMeshError,
            RuntimeError,
            ValueError,
            TypeError,
            AttributeError,
            LookupError,
            OSError,
            ReferenceError,
            ZeroDivisionError,
        ) as exc:
            return False, f"Failed to export Unity FBX: {exc}"
        finally:
            if visibility_warnings:
                logger.warning(
                    "Unity export visibility/cleanup warnings (%d): %s",
                    len(visibility_warnings),
                    "; ".join(visibility_warnings),
                )
