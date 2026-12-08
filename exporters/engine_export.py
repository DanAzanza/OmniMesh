"""
Master Engine Export Router & Pre-Flight Quality Gate with PBR Texture & Animation Integration.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional, Protocol, cast

try:
    from ..core.asset_scanner import resolve_effective_asset_name
    from ..core.compat import get_lod_tool
    from ..core.units import get_scene_unit_scale, is_non_meter_scene
except (ImportError, ValueError):
    from core.asset_scanner import resolve_effective_asset_name
    from core.compat import get_lod_tool
    from core.units import get_scene_unit_scale, is_non_meter_scene

from .base import TECHNICAL_COLLECTION_SUFFIXES

if TYPE_CHECKING:
    from collections.abc import Sequence
    import bpy
    from bpy.types import BlendData
else:
    try:
        import bpy
    except ImportError:
        bpy = None
    BlendData = object


logger = logging.getLogger(__name__)


class EngineExportTierProtocol(Protocol):
    generated_obj: bpy.types.Object | None


class EngineExportSettingsProtocol(Protocol):
    lods: Sequence[EngineExportTierProtocol]
    active_asset: str
    export_base_name: str
    export_directory: str


@dataclass(frozen=True)
class AssetExportPayload:
    """Strongly typed export payload for an asset adhering to Variante A Collection Rules."""

    asset_name: str
    lod_tiers: dict[int, list[bpy.types.Object]]  # 0 -> [LOD0 meshes], 1 -> [LOD1 meshes], ..., k -> [Impostor]
    collider_objects: list[bpy.types.Object] = field(default_factory=list)
    impostor_object: Optional[bpy.types.Object] = None
    armature_obj: Optional[bpy.types.Object] = None
    is_skeletal: bool = False
    has_impostor_tier: bool = False
    role: str = "MODEL_ROOT"  # "MODEL_ROOT", "INTERIOR", or "VARIANT"
    parent_asset_name: Optional[str] = None
    attachment_nodes: list[bpy.types.Object] = field(
        default_factory=list
    )  # ATTACH_POINT_, fx_, eye_ empties for LOD0 glTF export


def _get_lod_tool_props(scene: bpy.types.Scene | None) -> EngineExportSettingsProtocol | None:
    """Extracts the OmniMesh scene PropertyGroup safely across headless/registered contexts."""
    return cast("EngineExportSettingsProtocol | None", get_lod_tool(scene))


def is_impostor_object(
    obj: bpy.types.Object | None,
    payload: AssetExportPayload | None = None,
) -> bool:
    """Returns True when obj is flagged as _is_impostor or matches payload.impostor_object."""
    if obj is None:
        return False
    if obj.get("_is_impostor", False) in (True, 1):
        return True
    return bool(payload is not None and payload.impostor_object is not None and obj == payload.impostor_object)


class AssetMeshResolver:
    """Centralized resolver that extracts pure geometry LOD meshes from scene collections.

    Adheres strictly to Variante A:
    - Traverses root model collections and nested/sibling LOD collections.
    - Strictly excludes technical sub-collections (_Spatial, _Lights, _Cameras).
    - Routes colliders and impostors to dedicated payload fields.
    - Provides a headless fallback to tier.generated_obj for CLI/mock test environments.
    """

    @staticmethod
    def _is_in_active_scene(obj: bpy.types.Object | None, scene_objs: object | None) -> bool:
        if obj is None:
            return False
        if scene_objs is None:
            return True
        return obj.name in cast("bpy.types.SceneObjects", scene_objs)

    @classmethod
    def _is_valid_lod_mesh(cls, obj: bpy.types.Object | None, scene_objs: object | None) -> bool:
        if not obj or obj.type != "MESH" or not cls._is_in_active_scene(obj, scene_objs):
            return False
        name = obj.name
        if (
            obj.get("_is_collider", False)
            or obj.get("_is_impostor", False)
            or obj.get("_is_trigger", False)
            or obj.get("_omnimesh_role", "") == "INTERACTION_VOLUME"
            or name.startswith("UCX_")
            or "_Collider_" in name
        ):
            return False
        excluded_roles = {
            "SPATIAL",
            "LIGHTS",
            "CAMERAS",
            "CONFIG",
            "HELPERS",
            "INTERACTIONS",
            "ATTACHMENTS",
            "PREVIEW",
        }
        for col in obj.users_collection:
            if col.get("_omnimesh_role", "") in excluded_roles or col.name.endswith(TECHNICAL_COLLECTION_SUFFIXES):
                return False
        return True

    @staticmethod
    def _find_collection_by_aliases(
        root_col: bpy.types.Collection,
        effective_bdata: BlendData | None,
        aliases: tuple[str, ...],
    ) -> bpy.types.Collection | None:
        if root_col.children is not None:
            for alias in aliases:
                found = root_col.children.get(alias)
                if found:
                    return found
        if effective_bdata:
            for alias in aliases:
                found = effective_bdata.collections.get(alias)
                if found:
                    return found
        return None

    @classmethod
    def _collect_lod_tiers(
        cls,
        root_col: bpy.types.Collection,
        effective_bdata: BlendData | None,
        clean_name: str,
        max_tiers: int,
        scene_objs: object | None,
    ) -> dict[int, list[bpy.types.Object]]:
        lod_tiers: dict[int, list[bpy.types.Object]] = {}
        lod0_col = cls._find_collection_by_aliases(
            root_col,
            effective_bdata,
            (f"{clean_name}_LOD0", f"{clean_name}_Mesh", "x0", f"x0_{clean_name}"),
        )
        lod0_source = lod0_col.objects if lod0_col else (root_col.objects if root_col.name == clean_name else ())
        lod0_objs: list[bpy.types.Object] = []
        for obj in lod0_source:
            if cls._is_valid_lod_mesh(obj, scene_objs) and obj not in lod0_objs:
                lod0_objs.append(obj)
        if lod0_objs:
            lod_tiers[0] = lod0_objs

        for i in range(1, max_tiers + 1):
            aliases = (
                f"{clean_name}_LOD{i}",
                f"{clean_name}_HLOD_LOD{i}",
                f"{clean_name}_Chunks_LOD{i}",
                f"x{i}",
                f"x{i}_{clean_name}",
            )
            tier_col = cls._find_collection_by_aliases(root_col, effective_bdata, aliases)
            if not tier_col:
                continue
            tier_objs = [obj for obj in tier_col.objects if cls._is_valid_lod_mesh(obj, scene_objs)]
            # Deduplicate preserving order
            unique_tier_objs = list(dict.fromkeys(tier_objs))
            if unique_tier_objs:
                lod_tiers[i] = unique_tier_objs
        return lod_tiers

    @classmethod
    def _discover_impostor_object(
        cls,
        root_col: bpy.types.Collection,
        effective_bdata: BlendData | None,
        clean_name: str,
        scene_objs: object | None,
    ) -> bpy.types.Object | None:
        imp_col = cls._find_collection_by_aliases(root_col, effective_bdata, (f"{clean_name}_LOD_Impostor",))
        if imp_col:
            for obj in imp_col.objects:
                if obj.type == "MESH" and cls._is_in_active_scene(obj, scene_objs):
                    return obj
        if not effective_bdata:
            return None
        for obj in effective_bdata.objects:
            o_name = obj.name
            matches_asset = (
                o_name == clean_name or o_name.startswith(f"{clean_name}_") or obj.get("_omnimesh_parent") == clean_name
            )
            if obj.get("_is_impostor", False) and matches_asset and cls._is_in_active_scene(obj, scene_objs):
                return obj
        return None

    @classmethod
    def _discover_collider_objects(
        cls,
        root_col: bpy.types.Collection,
        effective_bdata: BlendData | None,
        clean_name: str,
        scene_objs: object | None,
    ) -> list[bpy.types.Object]:
        collider_objects: list[bpy.types.Object] = []
        coll_col = cls._find_collection_by_aliases(root_col, effective_bdata, (f"{clean_name}_Colliders",))
        if coll_col:
            for obj in coll_col.objects:
                if obj.type == "MESH" and cls._is_in_active_scene(obj, scene_objs) and obj not in collider_objects:
                    collider_objects.append(obj)
            return collider_objects
        if not effective_bdata:
            return collider_objects
        for obj in effective_bdata.objects:
            is_col = bool(obj.get("_is_collider", False))
            o_name = obj.name
            matches_asset = (
                o_name == clean_name
                or o_name.startswith((f"{clean_name}_", f"UCX_{clean_name}_"))
                or obj.get("_omnimesh_parent") == clean_name
            )
            if (is_col or o_name.startswith("UCX_")) and matches_asset and cls._is_in_active_scene(obj, scene_objs):
                if obj not in collider_objects:
                    collider_objects.append(obj)
        return collider_objects

    @staticmethod
    def _detect_armature(lod_tiers: dict[int, list[bpy.types.Object]]) -> bpy.types.Object | None:
        for objs in lod_tiers.values():
            for obj in objs:
                if obj.parent and obj.parent.type == "ARMATURE":
                    return obj.parent
                for mod in obj.modifiers:
                    if mod.type == "ARMATURE":
                        mod_obj = cast("bpy.types.ArmatureModifier", mod).object
                        if mod_obj:
                            return mod_obj
        return None

    @staticmethod
    def _resolve_asset_role_and_parent(
        root_col: bpy.types.Collection | None,
        effective_bdata: BlendData | None,
        clean_name: str,
    ) -> tuple[str, str | None]:
        role = str(root_col.get("_omnimesh_role", "") or "") if root_col else ""
        parent_asset = cast("str | None", root_col.get("_omnimesh_parent", None)) if root_col else None
        if role and role != "MODEL_ROOT":
            return role, parent_asset
        if clean_name.endswith("_Interior"):
            return "INTERIOR", clean_name[:-9]
        if "_" in clean_name and not any(clean_name.endswith(sfx) for sfx in ("_LOD0", "_Mesh")):
            cand_parent = clean_name.rsplit("_", 1)[0]
            if effective_bdata and (
                effective_bdata.collections.get(cand_parent) or effective_bdata.collections.get(f"{cand_parent}_LOD0")
            ):
                return "VARIANT", cand_parent
        return "MODEL_ROOT", parent_asset

    @classmethod
    def _discover_attachment_nodes(
        cls,
        root_col: bpy.types.Collection,
        effective_bdata: BlendData | None,
        clean_name: str,
        scene_objs: object | None,
    ) -> list[bpy.types.Object]:
        candidate_cols: list[bpy.types.Collection] = []
        for col_name in (f"{clean_name}_Helpers", f"{clean_name}_LOD0"):
            found = cls._find_collection_by_aliases(root_col, effective_bdata, (col_name,))
            if found:
                candidate_cols.append(found)
        candidate_cols.append(root_col)

        attachment_nodes: list[bpy.types.Object] = []
        for col in candidate_cols:
            for obj in col.objects:
                o_name = obj.name.upper()
                is_attach = o_name.startswith(("ATTACH_", "FX_", "SOCKET_", "EYE_")) or "ATTACH_POINT" in o_name
                if (
                    is_attach
                    and obj.type == "EMPTY"
                    and cls._is_in_active_scene(obj, scene_objs)
                    and obj not in attachment_nodes
                ):
                    attachment_nodes.append(obj)
        return attachment_nodes

    @classmethod
    def resolve_payload(
        cls,
        context: bpy.types.Context | None,
        asset_name: str,
        *,
        blend_data: BlendData | None = None,
    ) -> AssetExportPayload:
        clean_name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", str(asset_name)).strip() or "SM_Asset"
        props = _get_lod_tool_props(context.scene if context else None)
        effective_bdata = blend_data or (context.blend_data if context else None)
        root_col = (
            effective_bdata.collections.get(clean_name) or effective_bdata.collections.get(f"{clean_name}_LOD0")
            if effective_bdata
            else None
        )
        scene_objs = context.scene.objects if (context and context.scene) else None

        lod_tiers: dict[int, list[bpy.types.Object]] = {}
        collider_objects: list[bpy.types.Object] = []
        impostor_object: bpy.types.Object | None = None
        has_impostor_tier = False
        attachment_nodes: list[bpy.types.Object] = []

        if effective_bdata and root_col:
            max_tiers = len(props.lods) if (props and len(props.lods) > 0) else 10
            lod_tiers = cls._collect_lod_tiers(root_col, effective_bdata, clean_name, max_tiers, scene_objs)
            impostor_object = cls._discover_impostor_object(root_col, effective_bdata, clean_name, scene_objs)
            if impostor_object:
                has_impostor_tier = True
                next_tier_idx = max(lod_tiers.keys()) + 1 if lod_tiers else 1
                lod_tiers[next_tier_idx] = [impostor_object]
            collider_objects = cls._discover_collider_objects(root_col, effective_bdata, clean_name, scene_objs)
            attachment_nodes = cls._discover_attachment_nodes(root_col, effective_bdata, clean_name, scene_objs)

        if not lod_tiers and props and len(props.lods) > 0:
            bdata_objects = effective_bdata.objects if effective_bdata else None
            for i, tier in enumerate(props.lods):
                obj = tier.generated_obj
                if (
                    obj
                    and cls._is_in_active_scene(obj, scene_objs)
                    and (not bpy or bdata_objects is None or (isinstance(obj.name, str) and obj.name in bdata_objects))
                ):
                    lod_tiers[i] = [obj]

        armature_obj = cls._detect_armature(lod_tiers)
        role, parent_asset = cls._resolve_asset_role_and_parent(root_col, effective_bdata, clean_name)

        return AssetExportPayload(
            asset_name=clean_name,
            lod_tiers=lod_tiers,
            collider_objects=collider_objects,
            impostor_object=impostor_object,
            armature_obj=armature_obj,
            is_skeletal=bool(armature_obj is not None),
            has_impostor_tier=has_impostor_tier,
            role=role,
            parent_asset_name=parent_asset,
            attachment_nodes=attachment_nodes,
        )


def resolve_export_asset_name(context: bpy.types.Context | None, props: object = None) -> str:
    """Resolves the unified asset name for preflight validation and engine export."""
    props_obj: EngineExportSettingsProtocol | None = cast("EngineExportSettingsProtocol | None", props)
    if not props_obj and context:
        props_obj = _get_lod_tool_props(context.scene)
    active_asset = props_obj.active_asset if props_obj else None
    if active_asset and active_asset not in ("AUTO", "NONE", "ALL"):
        return str(active_asset)
    raw_name = ""
    bdata = context.blend_data if context else None
    if bdata is not None:
        raw_name = resolve_effective_asset_name(context, props_obj, blend_data=bdata)
    if not raw_name or raw_name in ("AUTO", "NONE", "ALL", "Asset"):
        raw_name = str(props_obj.export_base_name).strip() if props_obj else ""
    return raw_name or "SM_Asset"


class PreFlightValidator:
    @staticmethod
    def run_checks(
        context: bpy.types.Context | None,
        *,
        blend_data: BlendData | None = None,
    ) -> list[str]:
        if not context or not context.scene:
            return ["Blender context not available."]
        props = _get_lod_tool_props(context.scene)
        if not props:
            return ["LOD tool properties not initialized on scene."]
        errors: list[str] = []

        unit_scale = get_scene_unit_scale(context.scene)
        if is_non_meter_scene(unit_scale):
            logger.info(
                "PreFlightValidator: Non-meter scene unit scale detected (scale_length=%.6f). "
                "Exporters will normalize output to target engine units.",
                unit_scale,
            )

        if len(props.lods) == 0:
            errors.append("No LOD tiers configured.")
            return errors

        raw_name = resolve_export_asset_name(context, props)
        bdata = blend_data or context.blend_data
        payload = AssetMeshResolver.resolve_payload(context, raw_name, blend_data=bdata)

        # Verify all configured tiers are generated/present
        missing_tiers = False
        for i in range(len(props.lods)):
            tier_objs = payload.lod_tiers.get(i, [])
            if not tier_objs:
                missing_tiers = True
                break

        if missing_tiers:
            errors.append("Some configured LOD tiers have not been generated yet. Run 'Generate All LODs' first.")
            return errors

        # Empty geometry check
        for i in range(len(props.lods)):
            for obj in payload.lod_tiers.get(i, []):
                mesh_data = cast("bpy.types.Mesh | None", obj.data)
                polys = mesh_data.polygons if mesh_data else None
                if obj.type == "MESH" and polys is not None and len(polys) == 0:
                    errors.append(f"LOD{i} ('{obj.name}') has 0 polygons (empty geometry).")

        # Pivot / origin matching (single-object tiers)
        lod0_objs = payload.lod_tiers.get(0, [])
        if len(lod0_objs) == 1 and lod0_objs[0] is not None and lod0_objs[0].matrix_world is not None:
            lod0_pivot = lod0_objs[0].matrix_world.translation
            for i in range(len(props.lods)):
                tier_objs = payload.lod_tiers.get(i, [])
                if len(tier_objs) != 1:
                    continue
                obj = tier_objs[0]
                if obj is None or obj.matrix_world is None:
                    continue
                if (obj.matrix_world.translation - lod0_pivot).length > 1e-4:
                    errors.append(f"LOD{i} origin does not match LOD0 pivot.")

        # Scale application check
        for i in range(len(props.lods)):
            for obj in payload.lod_tiers.get(i, []):
                if obj is not None and obj.scale is not None:
                    try:
                        sx, sy, sz = float(obj.scale.x), float(obj.scale.y), float(obj.scale.z)
                    except AttributeError:
                        try:
                            sx, sy, sz = float(obj.scale[0]), float(obj.scale[1]), float(obj.scale[2])
                        except (IndexError, TypeError, ValueError):
                            continue
                    except (TypeError, ValueError):
                        continue
                    if abs(sx - 1.0) > 1e-4 or abs(sy - 1.0) > 1e-4 or abs(sz - 1.0) > 1e-4:
                        errors.append(
                            f"LOD{i} has unapplied scale ({round(sx, 2)}, {round(sy, 2)}, {round(sz, 2)}). Apply transforms."
                        )
                        break

        # Material checks
        if len(lod0_objs) == 1:
            lod0_slots = len(lod0_objs[0].material_slots)
            for i in range(len(props.lods)):
                tier_objs = payload.lod_tiers.get(i, [])
                if len(tier_objs) == 1 and lod0_slots > 0 and len(tier_objs[0].material_slots) == 0:
                    errors.append(f"LOD{i} is missing material slots.")

        for i in range(len(props.lods)):
            for obj in payload.lod_tiers.get(i, []):
                for slot_idx, slot in enumerate(obj.material_slots):
                    if slot.material is None:
                        errors.append(f"LOD{i} has unassigned material in slot {slot_idx}.")

        # Asset name validation
        if props.export_base_name:
            if re.search(r'[<>:"/\\|?*\x00-\x1f]', props.export_base_name):
                errors.append(f"Export asset name '{props.export_base_name}' contains invalid characters.")

        # Export directory validation
        export_dir_str = props.export_directory.strip() if props.export_directory else ""
        if not export_dir_str:
            errors.append("Export directory path is empty.")
        elif "\x00" in export_dir_str:
            errors.append("Export directory path contains invalid null bytes.")

        return errors


def register_exporters() -> None:
    """Delegates exporter registration (operators are centrally registered in ui.operators)."""


def unregister_exporters() -> None:
    """Delegates exporter unregistration (operators are centrally unregistered in ui.operators)."""
