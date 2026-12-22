# pyright: reportInvalidTypeForm=none
"""
OmniMesh Export & Baking Operators.
Provides UI operators for 1-click multi-engine packaging, PBR texture packing,
and animation baking.
"""

from __future__ import annotations

import logging
import os
import re
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    import bpy
    from bpy.types import Operator
else:
    try:
        import bpy
        from bpy.types import Operator
    except ImportError:
        bpy = None
        Operator = object

try:
    from ..core.animations import AnimationRigSanitizer
    from ..core.exceptions import OmniMeshError
    from ..core.impostor import resolve_impostor_export_dir
    from ..core.impostor_math import normalize_impostor_grid_size, resolve_effective_impostor_mode
    from ..core.impostor_repacker import ImpostorTextureRepacker, find_canonical_impostor_sources
    from ..core.io_utils import sanitize_filename
    from ..core.pbr_presets import PBRExportPresetManager
    from ..core.textures import TextureChannelPacker, TexturePoolManager
    from ..exporters.engine_export import AssetMeshResolver, PreFlightValidator, resolve_export_asset_name
    from ..exporters.manager import ExporterManager
    from ..exporters.shaders import export_octahedral_companion_bundle, resolve_shader_engine_for_preset
    from .rna_helpers import register_classes, unregister_classes
    from .utils import (
        get_lod0_mesh_objects,
        parse_sphere_center,
        resolve_active_pbr_preset,
        resolve_blend_data,
        resolve_effective_asset_name,
        resolve_lod_context,
        resolve_ui_path,
        safe_report,
    )
except (ImportError, ValueError):
    from core.animations import AnimationRigSanitizer
    from core.exceptions import OmniMeshError
    from core.impostor import resolve_impostor_export_dir
    from core.impostor_math import normalize_impostor_grid_size, resolve_effective_impostor_mode
    from core.impostor_repacker import ImpostorTextureRepacker, find_canonical_impostor_sources
    from core.io_utils import sanitize_filename
    from core.pbr_presets import PBRExportPresetManager
    from core.textures import TextureChannelPacker, TexturePoolManager
    from exporters.engine_export import AssetMeshResolver, PreFlightValidator, resolve_export_asset_name
    from exporters.manager import ExporterManager
    from exporters.shaders import export_octahedral_companion_bundle, resolve_shader_engine_for_preset
    from ui.rna_helpers import register_classes, unregister_classes
    from ui.utils import (
        get_lod0_mesh_objects,
        parse_sphere_center,
        resolve_active_pbr_preset,
        resolve_blend_data,
        resolve_effective_asset_name,
        resolve_lod_context,
        resolve_ui_path,
        safe_report,
    )

logger = logging.getLogger(__name__)


def _collect_pack_targets(context: Any, props: Any) -> tuple[list[Any], set[Any]]:
    objs_to_check = get_lod0_mesh_objects(context) or list(getattr(context, "selected_objects", None) or ())
    active_obj = getattr(context, "active_object", None)
    if not objs_to_check and active_obj is not None:
        objs_to_check.append(active_obj)
    if not objs_to_check and len(props.lods) > 0:
        objs_to_check.extend(tier.generated_obj for tier in props.lods if tier.generated_obj)

    materials: set[Any] = set()
    for obj in objs_to_check:
        if _is_impostor_flagged(obj):
            continue
        for slot in getattr(obj, "material_slots", None) or ():
            mat = slot.material
            if mat is not None and mat.get("_is_impostor") not in (True, 1):
                materials.add(mat)
    return objs_to_check, materials


def _pack_materials_batch(
    materials: set[Any],
    *,
    preset: dict[str, Any],
    tex_dir: str,
    asset_name: str,
    target_size: tuple[int, int],
    props: Any,
    context: Any,
    bdata: Any,
) -> tuple[int, int, int]:
    """Submits material packing jobs and waits for disk compression barrier."""
    strategy = getattr(props, "pbr_export_texture_strategy", "CONVERT_PNG")
    bit_depth = int(getattr(props, "pbr_export_bit_depth", "8"))
    naming_pattern = (
        getattr(props, "pbr_export_naming_pattern", "{asset}_{material}{suffix}{udim}")
        or "{asset}_{material}{suffix}{udim}"
    )
    all_futures: list[Any] = []
    packed_count = 0
    error_count = 0
    for mat in materials:
        try:
            futs = TextureChannelPacker.pack_material_preset(
                material=mat,
                preset=preset,
                export_dir=tex_dir,
                asset_name=asset_name,
                target_size=target_size,
                bit_depth=bit_depth,
                strategy=strategy,
                naming_pattern=naming_pattern,
                context=context,
                blend_data=bdata,
            )
            if futs:
                all_futures.extend(futs)
                packed_count += 1
        except (OmniMeshError, OSError, ValueError, RuntimeError) as exc:
            error_count += 1
            logger.error("Failed packing texture set for material '%s': %s", mat.name, exc)

    failed_writes = 0
    if all_futures:
        write_results = TexturePoolManager.wait_all(all_futures, timeout=60.0)
        failed_writes = sum(1 for ok in write_results if not ok)
    return packed_count, error_count, failed_writes


def _resolve_target_export_dir(context: Any, props: Any) -> str:
    raw_dir = props.export_directory or "//Export/"
    return resolve_ui_path(raw_dir, context)


def _resolve_target_size(props: Any) -> tuple[int, int]:
    res_str = str(getattr(props, "texture_max_resolution", "2048"))
    if res_str.isdigit():
        res = int(res_str)
        return (res, res)
    return (2048, 2048)


def _run_repack_impostor_safe(
    props: Any,
    imp_obj: Any,
    candidate_names: list[str],
    tex_dir: str,
    preset_id: str,
    preset: dict[str, Any],
    bdata: Any,
    context: Any,
) -> tuple[int, int]:
    try:
        return (
            _repack_asset_impostor_if_present(
                props=props,
                imp_obj=imp_obj,
                candidate_names=candidate_names,
                tex_dir=tex_dir,
                preset_id=preset_id,
                preset=preset,
                bdata=bdata,
                context=context,
            ),
            0,
        )
    except (OmniMeshError, OSError, ValueError, RuntimeError) as exc:
        logger.error("Failed repacking impostor textures: %s", exc)
        return 0, 1


class LOD_OT_pack_pbr_textures(Operator):
    bl_idname = "omnimesh.pack_pbr_textures"
    bl_label = "Pack & Export Textures"
    bl_description = "Channel-pack PBR textures for the selected target game engine"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: Any) -> bool:
        if not bpy or not context:
            return False
        props, _, _ = resolve_lod_context(context)
        return bool(props)

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        props, _, _ = resolve_lod_context(context)
        if not props:
            safe_report(self, {"ERROR"}, "LOD tool properties not found.")
            return {"CANCELLED"}
        export_dir = _resolve_target_export_dir(context, props)
        if not export_dir:
            safe_report(self, {"ERROR"}, "Save the .blend file or set an explicit Export Directory first.")
            return {"CANCELLED"}
        tex_dir = os.path.join(export_dir, "Textures")
        try:
            os.makedirs(tex_dir, exist_ok=True)
        except OSError as exc:
            safe_report(self, {"ERROR"}, f"Could not create texture export directory '{tex_dir}': {exc}")
            return {"CANCELLED"}
        bdata = resolve_blend_data(context)
        if bdata is None:
            safe_report(self, {"ERROR"}, "BlendData is not available for texture packing.")
            return {"CANCELLED"}

        objs_to_check, materials = _collect_pack_targets(context, props)
        raw_eff = resolve_effective_asset_name(context, props) or ""
        asset_name = sanitize_filename((props.export_base_name or "").strip() or raw_eff, fallback="SM_Asset")
        eff_base = sanitize_filename(raw_eff, fallback=asset_name)
        imp_obj = _find_impostor_object(bdata, objs_to_check, [eff_base, asset_name])
        if not materials and imp_obj is None:
            safe_report(self, {"WARNING"}, "No materials found on selected or LOD objects.")
            return {"CANCELLED"}

        preset_id, preset = resolve_active_pbr_preset(props, props.target_engine, preset_manager=PBRExportPresetManager)
        packed, errors, failed_writes = _pack_materials_batch(
            materials,
            preset=preset,
            tex_dir=tex_dir,
            asset_name=asset_name,
            target_size=_resolve_target_size(props),
            props=props,
            context=context,
            bdata=bdata,
        )
        imp_packed, imp_err = _run_repack_impostor_safe(
            props, imp_obj, [eff_base, asset_name], tex_dir, preset_id, preset, bdata, context
        )
        packed += imp_packed
        errors += imp_err
        if failed_writes > 0:
            safe_report(
                self, {"WARNING"}, f"{failed_writes} texture write task(s) failed or timed out; see system console."
            )
        if packed == 0:
            msg = (
                f"Texture packing failed for {errors} material set(s); see system console."
                if errors > 0
                else "No materials or canonical impostor textures produced outputs."
            )
            safe_report(self, {"ERROR"} if errors > 0 else {"WARNING"}, msg)
            return {"CANCELLED"}
        safe_report(
            self,
            {"INFO"},
            f"Successfully packed {packed} PBR texture set(s) using '{preset.get('name', preset_id)}' into {tex_dir}",
        )
        return {"FINISHED"}


def _is_impostor_flagged(obj: Any) -> bool:
    getter = getattr(obj, "get", None)
    return bool(getter and getter("_is_impostor", False) in (True, 1))


def _find_impostor_object(bdata: Any, objs_to_check: list[Any], candidate_names: list[str]) -> Any:
    """Finds an associated Impostor object from active objects or BlendData."""
    for obj in objs_to_check:
        if _is_impostor_flagged(obj):
            return obj

    exact_names = {f"{name}_LOD_Impostor" for name in candidate_names if name}
    all_objs = list(getattr(bdata, "objects", None) or ())
    for obj in all_objs:
        if obj.name in exact_names:
            return obj
    for obj in all_objs:
        if _is_impostor_flagged(obj) and any(obj.name.startswith(name) for name in candidate_names if name):
            return obj
    return None


def _extract_impostor_material_paths(impostor_obj: Any, context: Any) -> dict[str, str]:
    """Reads linked BaseColor, Normal, and ORM image filepaths from an impostor material."""
    paths: dict[str, str] = {}
    if not impostor_obj:
        return paths
    data = impostor_obj.data
    key_map = {"Tex_BaseColor": "BaseColor", "Tex_Normal": "Normal", "Tex_ORM": "ORM"}
    for mat in (data.materials if data is not None else ()) or ():
        node_tree = mat.node_tree if mat is not None else None
        nodes = node_tree.nodes if node_tree is not None else None
        if nodes is None or not hasattr(nodes, "get"):
            continue
        for node_name, key in key_map.items():
            node = nodes.get(node_name)
            img = node.image if node is not None else None
            raw_fp = img.filepath if img is not None else ""
            if not raw_fp:
                continue
            resolved_fp = resolve_ui_path(raw_fp, context, fallback_raw_on_unsaved=True)
            if resolved_fp and os.path.isfile(resolved_fp):
                paths[key] = resolved_fp
    return paths


def _collect_impostor_candidate_names(imp_obj: Any, candidate_names: list[str]) -> list[str]:
    names = [n for n in candidate_names if n]
    raw_imp_base = imp_obj.get("_impostor_base_name", "") if imp_obj else ""
    if isinstance(raw_imp_base, str) and raw_imp_base:
        names.insert(0, raw_imp_base)
    elif imp_obj:
        imp_name = str(imp_obj.name or "")
        if imp_name.endswith("_LOD_Impostor"):
            names.insert(0, imp_name[: -len("_LOD_Impostor")])
        else:
            stripped = re.sub(r"_LOD\d+$", "", imp_name)
            if stripped and stripped != imp_name:
                names.insert(0, stripped)
    return list(dict.fromkeys(names))


def _export_octahedral_companions_if_needed(
    imp_obj: Any,
    props: Any,
    sources: Any,
    repacked: dict[str, Any],
    tex_dir: str,
    preset_id: str,
) -> None:
    mode_val = imp_obj.get("_impostor_mode") if imp_obj else None
    mode = (
        mode_val
        if isinstance(mode_val, str) and mode_val
        else resolve_effective_impostor_mode(
            str(getattr(props, "impostor_mode", "ORTHO_3_AXES")),
            bool(getattr(props, "impostor_render_underside", False)),
        )
    )
    if mode not in {"OCTAHEDRAL_HEMI", "OCTAHEDRAL_SPHERE"}:
        return
    raw_grid = imp_obj.get("_impostor_grid_size") if imp_obj else getattr(props, "impostor_grid_size", 8)
    grid_size = (
        normalize_impostor_grid_size(raw_grid) if isinstance(raw_grid, int) and not isinstance(raw_grid, bool) else 8
    )
    raw_radius = imp_obj.get("_impostor_sphere_radius", 1.0) if imp_obj else 1.0
    sphere_radius = float(raw_radius) if isinstance(raw_radius, (int, float)) else 1.0
    sphere_center = parse_sphere_center(imp_obj.get("_impostor_sphere_center") if imp_obj else "")
    shader_eng = resolve_shader_engine_for_preset(preset_id, getattr(props, "target_engine", "UE5"))
    try:
        export_octahedral_companion_bundle(
            base_name=sources.base_name,
            output_dir=tex_dir,
            target_engine=shader_eng,
            grid_size=grid_size,
            sphere_radius=sphere_radius,
            sphere_center=sphere_center,
            mode=mode,
            packed_maps=repacked,
            alpha_scissor=0.5,
        )
    except (OmniMeshError, OSError, ValueError) as exc:
        logger.debug("Skipped companion shader update during PBR repack: %s", exc)


def _repack_asset_impostor_if_present(
    props: Any,
    imp_obj: Any,
    candidate_names: list[str],
    tex_dir: str,
    preset_id: str,
    preset: dict[str, Any],
    bdata: Any,
    context: Any = None,
) -> int:
    """Repacks baked canonical Impostor textures and companion Octahedral files for the active preset."""
    dedup_names = _collect_impostor_candidate_names(imp_obj, candidate_names)
    if not dedup_names:
        return 0
    mat_paths = _extract_impostor_material_paths(imp_obj, context)
    default_imp_dir = (
        resolve_impostor_export_dir(props.export_directory, blend_data=bdata)
        if isinstance(getattr(bdata, "filepath", None), str)
        else tex_dir
    )
    search_dirs = list(dict.fromkeys(d for d in (tex_dir, default_imp_dir) if d))
    sources = None
    for base in dedup_names:
        sources = find_canonical_impostor_sources(
            base_name=base,
            search_dirs=search_dirs,
            material_paths=mat_paths,
            source_convention="CANONICAL",
        )
        if sources is not None:
            break
    if sources is None:
        return 0
    repacked = ImpostorTextureRepacker.repack_impostor_textures(
        sources=sources,
        output_dir=tex_dir,
        target_engine=props.target_engine,
        preset=preset,
    )
    if not repacked:
        return 0
    _export_octahedral_companions_if_needed(imp_obj, props, sources, repacked, tex_dir, preset_id)
    return 1


class LOD_OT_bake_rig_animation(Operator):
    bl_idname = "omnimesh.bake_rig_animation"
    bl_label = "Bake & Validate Animation"
    bl_description = "Bake evaluated depsgraph deform bone matrices (IK to FK) for clean engine export"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: Any) -> bool:
        if not bpy or not context:
            return False
        obj = getattr(context, "active_object", None)
        return bool(obj and (obj.type == "ARMATURE" or (obj.parent and obj.parent.type == "ARMATURE")))

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        obj = getattr(context, "active_object", None)
        if obj is None:
            safe_report(self, {"WARNING"}, "Select an Armature or rigged mesh before baking animation.")
            return {"CANCELLED"}
        armature = obj if obj.type == "ARMATURE" else obj.parent
        if not armature or not armature.animation_data or not armature.animation_data.action:
            safe_report(self, {"WARNING"}, "No active Action found on Armature.")
            return {"CANCELLED"}
        bdata = resolve_blend_data(context)
        if bdata is None:
            safe_report(self, {"ERROR"}, "BlendData is not available for animation baking.")
            return {"CANCELLED"}
        try:
            baked = AnimationRigSanitizer.bake_deform_animation(
                context, armature, armature.animation_data.action, blend_data=bdata
            )
            if baked:
                AnimationRigSanitizer.setup_clean_nla_export(armature, baked)
                safe_report(
                    self, {"INFO"}, f"Successfully baked deform Action '{baked.name}' and assigned to solo NLA track."
                )
                return {"FINISHED"}
        except OmniMeshError as exc:
            safe_report(self, {"ERROR"}, str(exc))
            return {"CANCELLED"}
        safe_report(self, {"ERROR"}, "Failed to bake deform animation.")
        return {"CANCELLED"}


def _run_optional_export_hooks(context: Any, props: Any) -> None:
    if props.export_packed_textures:
        try:
            cast(Any, bpy.ops).omnimesh.pack_pbr_textures()
        except (RuntimeError, AttributeError, OSError) as exc:
            logger.warning("Auto PBR texture packing failed during export: %s", exc)
    active_obj = getattr(context, "active_object", None)
    if not (props.bake_animations and active_obj is not None):
        return
    armature = (
        active_obj
        if active_obj.type == "ARMATURE"
        else (active_obj.parent if active_obj.parent and active_obj.parent.type == "ARMATURE" else None)
    )
    if armature and armature.animation_data and armature.animation_data.action:
        try:
            cast(Any, bpy.ops).omnimesh.bake_rig_animation()
        except (RuntimeError, AttributeError, ValueError) as exc:
            logger.warning("Auto animation baking failed during export: %s", exc)


def _is_ue5_nanite_enabled(props: Any) -> bool:
    try:
        raw_nanite = props.ue5_enable_nanite
        return isinstance(raw_nanite, (bool, int)) and bool(raw_nanite)
    except AttributeError:
        return False


def _is_ue5_target(props: Any) -> bool:
    try:
        return props.target_engine == "UE5"
    except AttributeError:
        return False


class LOD_OT_export_engine_package(Operator):
    bl_idname = "omnimesh.export_engine_package"
    bl_label = "1-Click Export Asset"
    bl_description = "Export complete LOD package with meshes, packed PBR textures, and baked animations"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: Any) -> bool:
        if not bpy or not context:
            return False
        props, _, _ = resolve_lod_context(context)
        if not props:
            return False
        return len(props.lods) > 0 or (_is_ue5_target(props) and _is_ue5_nanite_enabled(props))

    def execute(self, context: Any) -> set[Any]:
        if not bpy or not context:
            return {"CANCELLED"}
        props, _, _ = resolve_lod_context(context)
        if not props:
            safe_report(self, {"ERROR"}, "LOD configuration context could not be resolved.")
            return {"CANCELLED"}
        bdata = resolve_blend_data(context)
        if bdata is None:
            safe_report(self, {"ERROR"}, "BlendData is not available for export.")
            return {"CANCELLED"}
        export_dir = resolve_ui_path(props.export_directory, context)
        if not export_dir:
            safe_report(self, {"ERROR"}, "Save the .blend file or set an explicit Export Directory first.")
            return {"CANCELLED"}

        errors = PreFlightValidator.run_checks(context, blend_data=bdata)
        if errors:
            for err in errors:
                safe_report(self, {"ERROR"}, f"[Pre-Flight Gate] {err}")
            return {"CANCELLED"}

        asset_name = sanitize_filename(resolve_export_asset_name(context, props), fallback="SM_Asset")
        target = props.target_engine
        _run_optional_export_hooks(context, props)

        pkg_base = asset_name
        full_pkg = bool(getattr(props, "msfs_export_full_package", True))
        if target == "MSFS_2024" and full_pkg:
            payload = AssetMeshResolver.resolve_payload(context, asset_name, blend_data=bdata)
            pkg_base = (
                payload.parent_asset_name
                if (payload and payload.parent_asset_name)
                else asset_name.split("_Interior")[0]
            )

        success, message = ExporterManager.export_asset(
            context,
            target,
            export_dir,
            asset_name,
            blend_data=bdata,
            full_package=full_pkg,
            package_name=pkg_base,
            enable_nanite=_is_ue5_nanite_enabled(props),
        )
        if success:
            safe_report(self, {"INFO"}, f"[LOD Export] {message}")
            return {"FINISHED"}
        safe_report(self, {"ERROR"}, f"[LOD Export Failed] {message}")
        return {"CANCELLED"}


EXPORT_OPS_CLASSES = (
    LOD_OT_pack_pbr_textures,
    LOD_OT_bake_rig_animation,
    LOD_OT_export_engine_package,
)


def register_export_ops() -> None:
    register_classes(bpy, EXPORT_OPS_CLASSES, logger_inst=logger)


def unregister_export_ops() -> None:
    unregister_classes(bpy, EXPORT_OPS_CLASSES, logger_inst=logger)
