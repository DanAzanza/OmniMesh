"""
Microsoft Flight Simulator (MSFS 2024) Exporter.
Architected for Blender 5.0+ & Blender 5.2 LTS.
Features:
- Descending minSize ModelInfo.xml generation: minSize(LOD_i) = Screen_pct(LOD_{i+1}), last tier = 0.
- Collection-based and Object-based glTF export with scene unit scale normalization.
- Modular SimObject component structure and automatic config/*.cfg serialization.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import logging
import math
import os
import re
from typing import TYPE_CHECKING, Protocol, cast
import uuid
from xml.sax.saxutils import escape as xml_escape

try:
    from ..core.compat import get_lod_tool
    from ..core.exceptions import ExportPipelineError, OmniMeshError
    from ..core.io_utils import atomic_write_text, sanitize_filename
    from ..core.units import get_scene_unit_scale, is_non_meter_scene
except (ImportError, ValueError):
    from core.compat import get_lod_tool
    from core.exceptions import ExportPipelineError, OmniMeshError
    from core.io_utils import atomic_write_text, sanitize_filename
    from core.units import get_scene_unit_scale, is_non_meter_scene

from .base import (
    MSFS_VARIANT_EXCLUDE_SUFFIXES,
    EngineExporterBase,
    resolve_export_directory,
    scoped_export_visibility,
    scoped_object_mode_and_selection,
)
from .engine_export import AssetExportPayload, AssetMeshResolver
from .msfs_cfg_export import export_msfs_package_configs
from .msfs_gltf_patcher import collect_tier_materials, patch_msfs_gltf_materials

if TYPE_CHECKING:
    import bpy
    from bpy.types import BlendData
else:
    try:
        import bpy
    except ImportError:
        bpy = None
    BlendData = object

try:
    from ..core.msfs.xml_merger import ModelXMLMerger
except (ImportError, ValueError):
    try:
        from core.msfs.xml_merger import ModelXMLMerger
    except (ImportError, ValueError):
        ModelXMLMerger = None

logger = logging.getLogger(__name__)

_SCENERY_CATEGORIES: frozenset[str] = frozenset({"BUILDING", "PROP", "FOLIAGE", "MICRO_DEBRIS"})
_XML_ATTR_ENTITIES: dict[str, str] = {'"': "&quot;", "'": "&apos;"}


class MSFSExportTierProtocol(Protocol):
    """Structural protocol for an individual LOD tier during MSFS export."""

    screen_size_pct: float


class MSFSExportSettingsProtocol(Protocol):
    """Structural protocol for OmniMesh scene settings during MSFS export."""

    lods: Sequence[MSFSExportTierProtocol]
    cull_screen_size_pct: float
    asset_category: str
    msfs_with_exterior_show_interior: bool
    msfs_with_exterior_show_interior_hide_first_lod: bool
    msfs_with_interior_force_first_lod: bool
    msfs_with_interior_show_exterior: bool


def _get_msfs_props(scene: bpy.types.Scene | None) -> MSFSExportSettingsProtocol | None:
    """Extracts OmniMesh scene properties typed for MSFS export."""
    return cast("MSFSExportSettingsProtocol | None", get_lod_tool(scene))


def _finite_nonneg(raw: object, default: float = 0.0) -> float:
    """Coerces numeric tier values safely, rejecting bools, NaN/Inf, and negatives."""
    if isinstance(raw, bool):
        return default
    try:
        val = float(raw) if isinstance(raw, (int, float, str)) else float(str(raw))
    except (TypeError, ValueError):
        return default
    if not math.isfinite(val) or val < 0.0:
        return default
    return val


def _format_min_size_str(val: float) -> str:
    if abs(val) < 1e-6:
        return "0"
    formatted = f"{val:.4f}"
    if "." in formatted:
        formatted = formatted.rstrip("0").rstrip(".")
    return "0" if formatted == "-0" else formatted


def _safe_scene(context: bpy.types.Context) -> bpy.types.Scene | None:
    try:
        return context.scene
    except AttributeError:
        return None


def _safe_mode(context: bpy.types.Context) -> str:
    try:
        return str(context.mode)
    except AttributeError:
        return "OBJECT"


def _safe_armature(payload: AssetExportPayload) -> bpy.types.Object | None:
    try:
        return payload.armature_obj
    except AttributeError:
        return None


def _try_select_armature(armature_obj: bpy.types.Object, warnings: list[str]) -> None:
    try:
        armature_obj.select_set(True)
    except (AttributeError, RuntimeError, ReferenceError) as exc:
        warnings.append(f"Skipping armature select_set: {exc}")


def _is_scenery_asset(props: MSFSExportSettingsProtocol | None, clean_base: str) -> bool:
    if props is not None and props.asset_category in _SCENERY_CATEGORIES:
        return True
    low = clean_base.lower()
    return low.startswith("scenery_") or low.startswith("prop_")


def _has_interior_collection(bdata_cols: bpy.types.BlendDataCollections | None, interior_name: str) -> bool:
    if bdata_cols is None:
        return False
    try:
        return bdata_cols.get(interior_name) is not None or bdata_cols.get(f"{interior_name}_LOD0") is not None
    except AttributeError:
        return any(c.name in (interior_name, f"{interior_name}_LOD0") for c in bdata_cols)


def _resolve_package_model_dir(export_dir: str, context: bpy.types.Context) -> tuple[str, str]:
    resolved_dir = resolve_export_directory(export_dir, context)
    tail_lower = os.path.basename(os.path.normpath(resolved_dir)).lower()
    model_dir = (
        resolved_dir
        if (tail_lower == "model" or tail_lower.startswith("model."))
        else os.path.join(resolved_dir, "model")
    )
    os.makedirs(model_dir, exist_ok=True)
    return resolved_dir, model_dir


def _build_model_cfg_text(
    normal_xml: str,
    interior_xml: str | None,
    props: MSFSExportSettingsProtocol | None,
    is_scenery: bool,
) -> str:
    """Formats MSFS 2020/2024 ``model.cfg`` content for base or variant packages."""
    lines: list[str] = []
    if not is_scenery:
        ext_show_int = "true" if (props.msfs_with_exterior_show_interior if props else True) else "false"
        ext_hide_first = (
            "true" if (props.msfs_with_exterior_show_interior_hide_first_lod if props else False) else "false"
        )
        int_force_first = "true" if (props.msfs_with_interior_force_first_lod if props else False) else "false"
        int_show_ext = "true" if (props.msfs_with_interior_show_exterior if props else True) else "false"
        lines.extend(
            [
                "[model.options]",
                f"withExterior_showInterior={ext_show_int}",
                f"withExterior_showInterior_hideFirstLod={ext_hide_first}",
                f"withInterior_forceFirstLod={int_force_first}",
                f"withInterior_showExterior={int_show_ext}",
                "",
            ]
        )

    lines.extend(["[models]", f"normal={normal_xml}"])
    if interior_xml and not is_scenery:
        lines.append(f"interior={interior_xml}")
    lines.append("")
    return "\n".join(lines)


class MSFSExporter(EngineExporterBase):
    """Exports static and skeletal MSFS 2024 glTF tiers, ModelInfo XML, and SDK package configs."""

    @staticmethod
    def _compute_msfs_lod_entries(
        clean_name: str,
        tiers: Sequence[Mapping[str, object]],
        cull_screen_size_pct: float = 0.0,
    ) -> list[dict[str, object]]:
        """Computes strictly descending MSFS LOD entries with ModelInfo minSize lower-bound shift."""
        safe_cull = round(_finite_nonneg(cull_screen_size_pct, 0.0), 4)
        if not tiers:
            return [
                {
                    "min_size": safe_cull,
                    "min_size_str": _format_min_size_str(safe_cull),
                    "model_file": f"{clean_name}_LOD0.gltf",
                }
            ]

        sorted_tiers = sorted(tiers, key=lambda t: _finite_nonneg(t.get("screen_size_pct", 0.0)), reverse=True)
        num_tiers = len(sorted_tiers)
        if num_tiers == 1:
            tier_idx = int(_finite_nonneg(sorted_tiers[0].get("index", 0)))
            return [
                {
                    "min_size": safe_cull,
                    "min_size_str": _format_min_size_str(safe_cull),
                    "model_file": f"{clean_name}_LOD{tier_idx}.gltf",
                }
            ]

        entries: list[dict[str, object]] = []
        last_min_size = float("inf")
        for i, tier in enumerate(sorted_tiers):
            target = (
                round(_finite_nonneg(sorted_tiers[i + 1].get("screen_size_pct", 0.0)), 4)
                if i < num_tiers - 1
                else safe_cull
            )
            if target >= last_min_size:
                step = 0.1 if last_min_size > 0.1 else (0.01 if last_min_size > 0.01 else 0.001)
                target = max(0.0, round(last_min_size - step, 4))
            last_min_size = target
            tier_idx = int(_finite_nonneg(tier.get("index", i)))
            entries.append(
                {
                    "min_size": target,
                    "min_size_str": _format_min_size_str(target),
                    "model_file": f"{clean_name}_LOD{tier_idx}.gltf",
                }
            )
        return entries

    @staticmethod
    def generate_model_info_xml(
        asset_name: str,
        tiers: Sequence[Mapping[str, object]],
        guid_str: str = "",
        cull_screen_size_pct: float = 0.0,
    ) -> str:
        """Builds a complete ModelInfo XML document with escaped ModelFile attributes."""
        clean_name = sanitize_filename(asset_name, fallback="SM_Asset")
        clean_guid = (
            guid_str.strip().strip("{}").upper() if guid_str and guid_str.strip() else str(uuid.uuid4()).upper()
        )
        formatted_guid = xml_escape(f"{{{clean_guid}}}", _XML_ATTR_ENTITIES)

        lines = [
            '<?xml version="1.0" encoding="utf-8" ?>',
            f'<ModelInfo version="1.1" guid="{formatted_guid}">',
            "    <LODS>",
        ]
        for entry in MSFSExporter._compute_msfs_lod_entries(
            clean_name, tiers, cull_screen_size_pct=cull_screen_size_pct
        ):
            escaped_file = xml_escape(str(entry["model_file"]), _XML_ATTR_ENTITIES)
            lines.append(f'        <LOD minSize="{entry["min_size_str"]}" ModelFile="{escaped_file}"/>')
        lines.extend(["    </LODS>", "</ModelInfo>"])
        return "\n".join(lines)

    @classmethod
    def _write_or_merge_model_xml(
        cls,
        clean_name: str,
        resolved_dir: str,
        tier_data: Sequence[Mapping[str, object]],
        cull_pct: float,
    ) -> None:
        xml_path = os.path.join(resolved_dir, f"{clean_name}.xml")
        if ModelXMLMerger is not None and os.path.isfile(xml_path):
            merger_tiers = cls._compute_msfs_lod_entries(clean_name, tier_data, cull_screen_size_pct=cull_pct)
            if not ModelXMLMerger.merge_lods_file(xml_path, merger_tiers):
                raise ExportPipelineError(f"Failed to write/merge ModelInfo XML at '{xml_path}'")
            return

        xml_content = cls.generate_model_info_xml(clean_name, tier_data, cull_screen_size_pct=cull_pct)
        try:
            atomic_write_text(xml_path, xml_content, encoding="utf-8", prefix="omnimesh_msfs_xml_", sync=True)
        except OSError as exc:
            raise ExportPipelineError(f"Failed to write ModelInfo XML: {exc}") from exc

    @classmethod
    def _export_tiers(
        cls,
        context: bpy.types.Context,
        payload: AssetExportPayload,
        props: MSFSExportSettingsProtocol | None,
        resolved_dir: str,
        clean_name: str,
        cleanup_warnings: list[str],
    ) -> list[dict[str, object]]:
        payload_armature = _safe_armature(payload)
        tier_data: list[dict[str, object]] = []
        max_key = max(payload.lod_tiers.keys()) if payload.lod_tiers else 0
        for i, tier_objs in sorted(payload.lod_tiers.items()):
            if not tier_objs:
                continue
            if props is not None and i < len(props.lods):
                s_pct = float(props.lods[i].screen_size_pct)
            elif payload.has_impostor_tier and i == max_key:
                s_pct = float(props.cull_screen_size_pct) if props is not None else 0.5
            else:
                s_pct = max(1.0, round(50.0 / (2**i), 2))

            tier_data.append({"index": i, "screen_size_pct": s_pct})
            err = cls._export_single_lod_tier_gltf(
                context=context,
                tier_idx=i,
                tier_objs=tier_objs,
                attachment_nodes=payload.attachment_nodes if i == 0 else (),
                export_dir=resolved_dir,
                clean_name=clean_name,
                is_skeletal=payload.is_skeletal,
                armature_obj=payload_armature,
                warnings=cleanup_warnings,
            )
            if err:
                raise ExportPipelineError(err)
        return tier_data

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

        props = _get_msfs_props(_safe_scene(context))
        bdata_in = kwargs.get("blend_data")
        bdata = cast("BlendData | None", bdata_in) if bdata_in is not None else context.blend_data
        payload = AssetMeshResolver.resolve_payload(context, clean_name, blend_data=bdata)
        if not payload.lod_tiers:
            return False, f"No valid LOD objects found to export for '{clean_name}'."

        visibility_targets: list[bpy.types.Object] = [
            o for tier_objs in payload.lod_tiers.values() for o in tier_objs if o is not None
        ]
        visibility_targets.extend(n for n in payload.attachment_nodes if n is not None)
        armature_obj = _safe_armature(payload)
        if armature_obj is not None:
            visibility_targets.append(armature_obj)

        prep_warnings: list[str] = []
        cleanup_warnings: list[str] = []
        try:
            with scoped_object_mode_and_selection(
                context,
                cleanup_warnings,
                mode_set_fn=bpy.ops.object.mode_set if _safe_mode(context) != "OBJECT" else None,
                select_all_fn=bpy.ops.object.select_all,
            ):
                with scoped_export_visibility(context, visibility_targets, warnings=prep_warnings):
                    tier_data = cls._export_tiers(context, payload, props, resolved_dir, clean_name, cleanup_warnings)
                if not tier_data:
                    return False, "No valid LOD objects found to export."
                cull_pct = float(props.cull_screen_size_pct) if props is not None else 0.5
                cls._write_or_merge_model_xml(clean_name, resolved_dir, tier_data, cull_pct)
                return True, f"MSFS package ({len(tier_data)} LOD tiers) exported to: {resolved_dir}"
        except OmniMeshError as exc:
            return False, str(exc)
        finally:
            cleanup_warnings.extend(prep_warnings)
            if cleanup_warnings:
                logger.warning(
                    "MSFS export cleanup finished with %d warning(s): %s",
                    len(cleanup_warnings),
                    "; ".join(cleanup_warnings),
                )

    @staticmethod
    def _find_scene_root(obj: bpy.types.Object) -> bpy.types.Object:
        """Walks parent pointers (cycle-guarded) to find the top-level scene root object."""
        curr = obj
        visited: set[int] = {id(curr)}
        for _ in range(64):
            parent = curr.parent
            if parent is None or id(parent) in visited:
                break
            visited.add(id(parent))
            curr = parent
        return curr

    @classmethod
    def _apply_gltf_meter_scale(
        cls,
        export_objs: Sequence[bpy.types.Object],
        unit_scale: float,
        vl: bpy.types.ViewLayer | None,
    ) -> dict[int, tuple[bpy.types.Object, tuple[float, float, float], tuple[float, float, float]]]:
        orig_transforms: dict[int, tuple[bpy.types.Object, tuple[float, float, float], tuple[float, float, float]]] = {}
        scene_roots: list[bpy.types.Object] = []
        seen_ids: set[int] = set()
        for obj in export_objs:
            root_obj = cls._find_scene_root(obj)
            if id(root_obj) not in seen_ids:
                seen_ids.add(id(root_obj))
                scene_roots.append(root_obj)

        for root_obj in scene_roots:
            loc, scl = root_obj.location, root_obj.scale
            orig_transforms[id(root_obj)] = (
                root_obj,
                (float(loc[0]), float(loc[1]), float(loc[2])),
                (float(scl[0]), float(scl[1]), float(scl[2])),
            )
            root_obj.location = (loc[0] * unit_scale, loc[1] * unit_scale, loc[2] * unit_scale)
            root_obj.scale = (scl[0] * unit_scale, scl[1] * unit_scale, scl[2] * unit_scale)

        if orig_transforms and vl is not None:
            vl.update()
        if orig_transforms:
            logger.info(
                "Normalized %d glTF root object(s) by unit_scale=%.6f for meter-scale MSFS export",
                len(orig_transforms),
                unit_scale,
            )
        return orig_transforms

    @staticmethod
    def _restore_gltf_meter_scale(
        orig_transforms: dict[int, tuple[bpy.types.Object, tuple[float, float, float], tuple[float, float, float]]],
        vl: bpy.types.ViewLayer | None,
        warnings: list[str],
    ) -> None:
        if not orig_transforms:
            return
        for obj, orig_loc, orig_scale in orig_transforms.values():
            try:
                obj.location = orig_loc
                obj.scale = orig_scale
            except (RuntimeError, AttributeError, ReferenceError, TypeError) as exc:
                warnings.append(f"restore glTF transform {obj}: {exc}")
        if vl is not None:
            try:
                vl.update()
            except (RuntimeError, AttributeError, ReferenceError) as exc:
                warnings.append(f"restore glTF view_layer update: {exc}")

    @classmethod
    def _export_single_lod_tier_gltf(
        cls,
        *,
        context: bpy.types.Context,
        tier_idx: int,
        tier_objs: Sequence[bpy.types.Object],
        attachment_nodes: Sequence[bpy.types.Object],
        export_dir: str,
        clean_name: str,
        is_skeletal: bool,
        armature_obj: bpy.types.Object | None = None,
        warnings: list[str] | None = None,
    ) -> str | None:
        """Selects visible tier objects (plus LOD0 attachment nodes) and writes one glTF file."""
        if bpy is None:
            return "Blender bpy module not available."
        vl = context.view_layer
        gltf_path = os.path.join(export_dir, f"{clean_name}_LOD{tier_idx}.gltf")
        unit_scale = get_scene_unit_scale(_safe_scene(context))
        local_warnings = warnings if warnings is not None else []
        export_objs: list[bpy.types.Object] = [*tier_objs, *attachment_nodes]
        if armature_obj is not None:
            export_objs.append(armature_obj)
        orig_transforms: dict[int, tuple[bpy.types.Object, tuple[float, float, float], tuple[float, float, float]]] = {}

        try:
            bpy.ops.object.select_all(action="DESELECT")
            for obj in tier_objs:
                obj.select_set(True)
            for att_node in attachment_nodes:
                att_node.select_set(True)
            if is_skeletal and armature_obj is not None:
                _try_select_armature(armature_obj, local_warnings)
            if vl is not None and vl.objects is not None:
                vl.objects.active = tier_objs[0]

            if is_non_meter_scene(unit_scale):
                orig_transforms = cls._apply_gltf_meter_scale(export_objs, unit_scale, vl)

            bpy.ops.export_scene.gltf(
                filepath=gltf_path,
                use_selection=True,
                use_active_scene=True,
                export_format="GLTF_SEPARATE",
                export_apply=not is_skeletal,
                export_tangents=True,
                export_animations=True,
            )
            if os.path.isfile(gltf_path):
                tier_materials = collect_tier_materials(tier_objs)
                patch_summary = patch_msfs_gltf_materials(gltf_path, tier_materials)
                if patch_summary.patched_count > 0:
                    logger.info(
                        "Patched %d MSFS special material(s) in LOD%d glTF (%s)",
                        patch_summary.patched_count,
                        tier_idx,
                        ", ".join(patch_summary.extensions_used_added) or "extensions updated",
                    )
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
            return f"Failed to export glTF for LOD{tier_idx}: {exc}"
        finally:
            cls._restore_gltf_meter_scale(orig_transforms, vl, local_warnings)
        return None

    @classmethod
    def _export_variant_packages(
        cls,
        context: bpy.types.Context,
        bdata_cols: bpy.types.BlendDataCollections | None,
        pkg_root: str,
        clean_base: str,
        interior_name: str,
        has_interior: bool,
        props: MSFSExportSettingsProtocol | None,
        is_scenery: bool,
        kwargs: Mapping[str, object],
    ) -> int:
        if bdata_cols is None:
            return 0
        exported_variants = 0
        for coll in bdata_cols:
            c_name = coll.name
            if not c_name.startswith(f"{clean_base}_") or c_name.endswith(MSFS_VARIANT_EXCLUDE_SUFFIXES):
                continue
            raw_suffix = c_name[len(clean_base) + 1 :].strip()
            var_id = re.sub(r'[\s<>:"/\\|?*]+', "_", raw_suffix).lower().strip("_")
            if not var_id:
                continue

            variant_dir = os.path.join(pkg_root, f"model.{var_id}")
            try:
                os.makedirs(variant_dir, exist_ok=True)
            except OSError as exc:
                raise ExportPipelineError(f"Failed creating variant directory '{variant_dir}': {exc}") from exc

            ok_var, msg_var = cls.export_asset(context, variant_dir, c_name, **kwargs)
            if not ok_var:
                logger.warning("Variant export skipped for '%s': %s", c_name, msg_var)
                continue

            exported_variants += 1
            var_clean = sanitize_filename(c_name, fallback="SM_Variant")
            var_cfg = _build_model_cfg_text(
                f"{var_clean}.xml",
                f"../model/{interior_name}.xml" if has_interior else None,
                props,
                is_scenery,
            )
            var_cfg_path = os.path.join(variant_dir, "model.cfg")
            try:
                atomic_write_text(var_cfg_path, var_cfg, encoding="utf-8", prefix="omnimesh_varcfg_", sync=True)
            except OSError as exc:
                raise ExportPipelineError(f"Failed writing variant model.cfg for '{c_name}': {exc}") from exc
        return exported_variants

    @classmethod
    def _export_package_interior(
        cls,
        context: bpy.types.Context,
        model_dir: str,
        bdata_cols: bpy.types.BlendDataCollections | None,
        clean_base: str,
        kwargs: dict[str, object],
    ) -> tuple[bool, int]:
        interior_name = f"{clean_base}_Interior"
        if not _has_interior_collection(bdata_cols, interior_name):
            return False, 0
        ok_int, msg_int = cls.export_asset(context, model_dir, interior_name, **kwargs)
        if ok_int:
            return True, 1
        logger.warning("Interior export notice: %s", msg_int)
        return False, 0

    @classmethod
    def export_project_package(
        cls,
        context: bpy.types.Context | None,
        export_dir: str,
        base_asset_name: str,
        **kwargs: object,
    ) -> tuple[bool, str]:
        """Exports a complete multi-model aircraft package adhering to MSFS SDK layout."""
        if bpy is None or context is None:
            return False, "Blender bpy module not available."
        raw_clean = sanitize_filename(base_asset_name, fallback="SM_Asset")
        clean_base = (raw_clean[:-9] or "SM_Asset") if raw_clean.endswith("_Interior") else raw_clean

        try:
            resolved_dir, model_dir = _resolve_package_model_dir(export_dir, context)
        except (ExportPipelineError, OSError) as exc:
            return False, f"Failed creating MSFS model directory: {exc}"

        ok, msg = cls.export_asset(context, model_dir, clean_base, **kwargs)
        if not ok:
            return False, f"Exterior export failed: {msg}"

        raw_bd = kwargs.get("blend_data")
        bdata = cast("BlendData | None", raw_bd) if raw_bd is not None else context.blend_data
        bdata_cols = bdata.collections if bdata is not None else None
        interior_name = f"{clean_base}_Interior"
        has_interior, int_cnt = cls._export_package_interior(context, model_dir, bdata_cols, clean_base, kwargs)
        exported_count = 1 + int_cnt

        props = _get_msfs_props(_safe_scene(context))
        is_scenery = _is_scenery_asset(props, clean_base)
        base_cfg = _build_model_cfg_text(
            f"{clean_base}.xml", f"{interior_name}.xml" if has_interior else None, props, is_scenery
        )
        try:
            atomic_write_text(
                os.path.join(model_dir, "model.cfg"), base_cfg, encoding="utf-8", prefix="omnimesh_modelcfg_", sync=True
            )
            pkg_root = os.path.dirname(os.path.normpath(model_dir))
            exported_count += cls._export_variant_packages(
                context, bdata_cols, pkg_root, clean_base, interior_name, has_interior, props, is_scenery, kwargs
            )
        except (ExportPipelineError, OSError) as exc:
            if isinstance(exc, OSError):
                logger.warning("Could not write model.cfg: %s", exc)
                return False, f"Failed writing model.cfg for package '{clean_base}': {exc}"
            return False, str(exc)

        written_cfgs: list[str] = []
        if not is_scenery:
            written_cfgs, cfg_warnings = export_msfs_package_configs(
                context, pkg_root, clean_base, blend_data=bdata, props=props
            )
            if cfg_warnings:
                logger.warning("MSFS CFG export warnings: %s", "; ".join(cfg_warnings))

        if written_cfgs:
            return True, (
                f"MSFS package ({exported_count} model(s), {len(written_cfgs)} config(s): "
                f"{', '.join(written_cfgs)}) exported to: {resolved_dir}"
            )
        return True, f"MSFS package ({exported_count} model(s) & configs) exported to: {resolved_dir}"
