"""
Master Engine Export Router & Pre-Flight Quality Gate with PBR Texture & Animation Integration.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import math
import os
import re
from typing import TYPE_CHECKING, Protocol, cast

try:
    from ..core.asset_scanner import resolve_effective_asset_name
    from ..core.compat import get_lod_tool
    from ..core.io_utils import sanitize_filename
    from ..core.units import get_scene_unit_scale, is_non_meter_scene
except (ImportError, ValueError):
    from core.asset_scanner import resolve_effective_asset_name
    from core.compat import get_lod_tool
    from core.io_utils import sanitize_filename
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

_EXCLUDED_ROLES: frozenset[str] = frozenset(
    {
        "SPATIAL",
        "LIGHTS",
        "CAMERAS",
        "CONFIG",
        "HELPERS",
        "INTERACTIONS",
        "ATTACHMENTS",
        "PREVIEW",
        "PREVIEWS",
        "COLLIDERS",
        "TRIGGERS",
    }
)
_COLLIDER_PREFIXES = ("UCX_", "UBX_", "USP_", "UCP_")
_INVALID_NAME_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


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
    lod_tiers: dict[int, list[bpy.types.Object]]
    collider_objects: list[bpy.types.Object] = field(default_factory=list)
    impostor_object: bpy.types.Object | None = None
    armature_obj: bpy.types.Object | None = None
    is_skeletal: bool = False
    has_impostor_tier: bool = False
    role: str = "MODEL_ROOT"
    parent_asset_name: str | None = None
    attachment_nodes: list[bpy.types.Object] = field(default_factory=list)


def _get_lod_tool_props(scene: bpy.types.Scene | None) -> EngineExportSettingsProtocol | None:
    """Extracts the OmniMesh scene PropertyGroup safely across headless/registered contexts."""
    return cast("EngineExportSettingsProtocol | None", get_lod_tool(scene))


def is_impostor_object(
    obj: bpy.types.Object | None,
    payload: AssetExportPayload | None = None,
) -> bool:
    """Returns True when ``obj`` is flagged as ``_is_impostor`` or matches ``payload.impostor_object``."""
    if obj is None:
        return False
    try:
        raw_flag = obj.get("_is_impostor", False)
        if isinstance(raw_flag, (bool, int)) and bool(raw_flag):
            return True
    except (AttributeError, ReferenceError):
        return False
    return bool(payload is not None and payload.impostor_object is not None and obj == payload.impostor_object)


def _coerce_seq_scale(scale: object) -> tuple[float, float, float] | None:
    try:
        seq = cast("Sequence[float]", scale)
        return (float(seq[0]), float(seq[1]), float(seq[2]))
    except (IndexError, TypeError, ValueError):
        return None


def _read_scale_xyz(obj: bpy.types.Object) -> tuple[float, float, float] | None:
    """Extracts numeric XYZ scale from a Blender or mock object, or None if unavailable."""
    scale = obj.scale
    if scale is None:
        return None
    try:
        return (float(scale.x), float(scale.y), float(scale.z))
    except AttributeError:
        return _coerce_seq_scale(scale)
    except (TypeError, ValueError):
        return None


def _is_lod_collection_name(col_name: str) -> bool:
    return bool(re.search(r"_LOD(?:\d+|_Impostor)$", col_name))


class AssetMeshResolver:
    """Centralized resolver extracting pure geometry LOD meshes from scene collections."""

    @staticmethod
    def _is_in_active_scene(obj: bpy.types.Object | None, scene_objs: object | None) -> bool:
        if obj is None:
            return False
        try:
            obj_name = obj.name
        except ReferenceError:
            return False
        if scene_objs is None:
            return True
        return obj_name in cast("bpy.types.SceneObjects", scene_objs)

    @classmethod
    def _is_valid_lod_mesh(cls, obj: bpy.types.Object | None, scene_objs: object | None) -> bool:
        if obj is None or not cls._is_in_active_scene(obj, scene_objs):
            return False
        try:
            if obj.type != "MESH":
                return False
            name = obj.name
            if (
                obj.get("_is_collider", False)
                or obj.get("_is_impostor", False)
                or obj.get("_is_trigger", False)
                or obj.get("_omnimesh_role", "") == "INTERACTION_VOLUME"
                or name.startswith(_COLLIDER_PREFIXES)
                or "_Collider" in name
            ):
                return False
            return not any(
                col.get("_omnimesh_role", "") in _EXCLUDED_ROLES or col.name.endswith(TECHNICAL_COLLECTION_SUFFIXES)
                for col in obj.users_collection
            )
        except ReferenceError:
            return False

    @staticmethod
    def _find_collection_by_aliases(
        root_col: bpy.types.Collection,
        effective_bdata: BlendData | None,
        aliases: tuple[str, ...],
    ) -> bpy.types.Collection | None:
        if root_col.children is not None:
            for alias in aliases:
                found = root_col.children.get(alias)
                if found is not None:
                    return found
        bdata_cols = effective_bdata.collections if effective_bdata is not None else None
        if bdata_cols is not None:
            for alias in aliases:
                found = bdata_cols.get(alias)
                if found is not None:
                    return found
        return None

    @staticmethod
    def _sibling_asset_stems(effective_bdata: BlendData | None, clean_name: str) -> set[str]:
        """Collects distinct sibling variant/interior asset stems sharing prefix ``clean_name_``."""
        bdata_cols = effective_bdata.collections if effective_bdata is not None else None
        if bdata_cols is None:
            return set()
        prefix = f"{clean_name}_"
        excluded_endings = TECHNICAL_COLLECTION_SUFFIXES + ("_Mesh", "_Chunks", "_HLOD")
        siblings: set[str] = set()
        for col in bdata_cols:
            c_name = col if isinstance(col, str) else col.name
            if not c_name.startswith(prefix):
                continue
            if c_name.endswith(excluded_endings) or _is_lod_collection_name(c_name):
                continue
            siblings.add(c_name)
        return siblings

    @staticmethod
    def _belongs_to_other_asset(
        obj: bpy.types.Object,
        clean_name: str,
        sibling_stems: set[str],
    ) -> bool:
        """Returns True when an object is owned by a different sibling stem such as ``*_Interior``."""
        parent_prop = obj.get("_omnimesh_parent")
        if isinstance(parent_prop, str) and parent_prop and parent_prop != clean_name:
            return True
        o_name = obj.name
        return any(o_name == sib or o_name.startswith((f"{sib}_", f"UCX_{sib}_")) for sib in sibling_stems)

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
        lod0_source = (
            lod0_col.objects if lod0_col is not None else (root_col.objects if root_col.name == clean_name else ())
        )
        lod0_objs = [obj for obj in lod0_source if cls._is_valid_lod_mesh(obj, scene_objs)]
        if lod0_objs:
            lod_tiers[0] = list(dict.fromkeys(lod0_objs))

        for i in range(1, max_tiers):
            aliases = (
                f"{clean_name}_LOD{i}",
                f"{clean_name}_HLOD_LOD{i}",
                f"{clean_name}_Chunks_LOD{i}",
                f"x{i}",
                f"x{i}_{clean_name}",
            )
            tier_col = cls._find_collection_by_aliases(root_col, effective_bdata, aliases)
            if tier_col is None:
                continue
            tier_objs = [obj for obj in tier_col.objects if cls._is_valid_lod_mesh(obj, scene_objs)]
            if tier_objs:
                lod_tiers[i] = list(dict.fromkeys(tier_objs))
        return lod_tiers

    @classmethod
    def _discover_impostor_object(
        cls,
        root_col: bpy.types.Collection,
        effective_bdata: BlendData | None,
        clean_name: str,
        scene_objs: object | None,
    ) -> tuple[bpy.types.Object | None, int | None]:
        """Discovers the impostor mesh and optional explicit LOD tier index."""
        imp_col = cls._find_collection_by_aliases(root_col, effective_bdata, (f"{clean_name}_LOD_Impostor",))
        if imp_col is not None:
            for obj in imp_col.objects:
                if obj.type == "MESH" and cls._is_in_active_scene(obj, scene_objs):
                    return obj, None

        for i in range(1, 11):
            lod_col = cls._find_collection_by_aliases(root_col, effective_bdata, (f"{clean_name}_LOD{i}",))
            if lod_col is None:
                continue
            for obj in lod_col.objects:
                if obj.type == "MESH" and is_impostor_object(obj) and cls._is_in_active_scene(obj, scene_objs):
                    return obj, i

        bdata_objs = effective_bdata.objects if effective_bdata is not None else None
        if bdata_objs is None:
            return None, None
        sibling_stems = cls._sibling_asset_stems(effective_bdata, clean_name)
        for obj in bdata_objs:
            if not is_impostor_object(obj) or not cls._is_in_active_scene(obj, scene_objs):
                continue
            if cls._belongs_to_other_asset(obj, clean_name, sibling_stems):
                continue
            if cls._matches_impostor_asset(obj, clean_name):
                return obj, None
        return None, None

    @staticmethod
    def _matches_impostor_asset(obj: bpy.types.Object, clean_name: str) -> bool:
        o_name = obj.name
        return bool(
            obj.get("_impostor_base_name") == clean_name
            or obj.get("_omnimesh_parent") == clean_name
            or o_name == clean_name
            or o_name.startswith(f"{clean_name}_")
        )

    @classmethod
    def _discover_collider_objects(
        cls,
        root_col: bpy.types.Collection,
        effective_bdata: BlendData | None,
        clean_name: str,
        scene_objs: object | None,
    ) -> list[bpy.types.Object]:
        coll_col = cls._find_collection_by_aliases(root_col, effective_bdata, (f"{clean_name}_Colliders",))
        if coll_col is not None:
            matched = [
                obj for obj in coll_col.objects if obj.type == "MESH" and cls._is_in_active_scene(obj, scene_objs)
            ]
            return list(dict.fromkeys(matched))

        bdata_objs = effective_bdata.objects if effective_bdata is not None else None
        if bdata_objs is None:
            return []
        sibling_stems = cls._sibling_asset_stems(effective_bdata, clean_name)
        collider_objects: list[bpy.types.Object] = []
        for obj in bdata_objs:
            if obj.type != "MESH" or not cls._is_in_active_scene(obj, scene_objs):
                continue
            if cls._belongs_to_other_asset(obj, clean_name, sibling_stems):
                continue
            if cls._is_matching_collider(obj, clean_name) and obj not in collider_objects:
                collider_objects.append(obj)
        return collider_objects

    @staticmethod
    def _is_matching_collider(obj: bpy.types.Object, clean_name: str) -> bool:
        o_name = obj.name
        is_col = bool(obj.get("_is_collider", False))
        if not (is_col or o_name.startswith(_COLLIDER_PREFIXES)):
            return False
        return bool(
            obj.get("_omnimesh_parent") == clean_name
            or o_name == clean_name
            or o_name.startswith((f"{clean_name}_", f"UCX_{clean_name}_"))
        )

    @classmethod
    def _object_armature(cls, obj: bpy.types.Object, scene_objs: object | None) -> bpy.types.Object | None:
        if obj.parent is not None and obj.parent.type == "ARMATURE":
            if cls._is_in_active_scene(obj.parent, scene_objs):
                return obj.parent
        for mod in obj.modifiers:
            if mod.type == "ARMATURE":
                mod_obj = cast("bpy.types.ArmatureModifier", mod).object
                if mod_obj is not None and cls._is_in_active_scene(mod_obj, scene_objs):
                    return mod_obj
        return None

    @classmethod
    def _detect_armature(
        cls,
        lod_tiers: dict[int, list[bpy.types.Object]],
        scene_objs: object | None = None,
    ) -> bpy.types.Object | None:
        for objs in lod_tiers.values():
            for obj in objs:
                arm = cls._object_armature(obj, scene_objs)
                if arm is not None:
                    return arm
        return None

    @staticmethod
    def _resolve_asset_role_and_parent(
        root_col: bpy.types.Collection | None,
        effective_bdata: BlendData | None,
        clean_name: str,
    ) -> tuple[str, str | None]:
        role = str(root_col.get("_omnimesh_role", "") or "") if root_col is not None else ""
        parent_asset = cast("str | None", root_col.get("_omnimesh_parent", None)) if root_col is not None else None
        if role and role != "MODEL_ROOT":
            if role == "INTERIOR" and parent_asset is None and clean_name.endswith("_Interior"):
                return role, clean_name[:-9]
            return role, parent_asset
        if clean_name.endswith("_Interior"):
            return "INTERIOR", clean_name[:-9]
        bdata_cols = effective_bdata.collections if effective_bdata is not None else None
        if "_" in clean_name and not clean_name.endswith(("_LOD0", "_Mesh")) and bdata_cols is not None:
            cand_parent = clean_name.rsplit("_", 1)[0]
            if bdata_cols.get(cand_parent) is not None or bdata_cols.get(f"{cand_parent}_LOD0") is not None:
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
        for col_name in (f"{clean_name}_Helpers", f"{clean_name}_Attachments", f"{clean_name}_LOD0"):
            found = cls._find_collection_by_aliases(root_col, effective_bdata, (col_name,))
            if found is not None:
                candidate_cols.append(found)
        candidate_cols.append(root_col)

        attachment_nodes: list[bpy.types.Object] = []
        for col in candidate_cols:
            for obj in col.objects:
                if cls._is_attachment_node(obj, scene_objs) and obj not in attachment_nodes:
                    attachment_nodes.append(obj)
        return attachment_nodes

    @classmethod
    def _is_attachment_node(cls, obj: bpy.types.Object, scene_objs: object | None) -> bool:
        if obj.type != "EMPTY" or not cls._is_in_active_scene(obj, scene_objs):
            return False
        o_name = obj.name.upper()
        return o_name.startswith(("ATTACH_", "FX_", "SOCKET_", "EYE_")) or "ATTACH_POINT" in o_name

    @classmethod
    def _collect_props_lods_fallback(
        cls,
        props: EngineExportSettingsProtocol,
        effective_bdata: BlendData | None,
        scene_objs: object | None,
    ) -> dict[int, list[bpy.types.Object]]:
        lod_tiers: dict[int, list[bpy.types.Object]] = {}
        bdata_objects = effective_bdata.objects if effective_bdata is not None else None
        for i, tier in enumerate(props.lods):
            obj = tier.generated_obj
            if obj is None or is_impostor_object(obj) or not cls._is_in_active_scene(obj, scene_objs):
                continue
            try:
                if bpy is not None and bdata_objects is not None and obj.name not in bdata_objects:
                    continue
            except ReferenceError:
                continue
            lod_tiers[i] = [obj]
        return lod_tiers

    @classmethod
    def resolve_payload(
        cls,
        context: bpy.types.Context | None,
        asset_name: str,
        *,
        blend_data: BlendData | None = None,
    ) -> AssetExportPayload:
        raw_name = asset_name.strip()
        clean_name = sanitize_filename(asset_name, fallback="SM_Asset")
        props = _get_lod_tool_props(context.scene if context is not None else None)
        effective_bdata = (
            blend_data if blend_data is not None else (context.blend_data if context is not None else None)
        )
        bdata_cols = effective_bdata.collections if effective_bdata is not None else None
        raw_root = (
            (bdata_cols.get(raw_name) or bdata_cols.get(f"{raw_name}_LOD0"))
            if (bdata_cols is not None and raw_name)
            else None
        )
        if raw_root is not None:
            root_col = raw_root
            lookup_name = raw_name
        else:
            root_col = (
                (bdata_cols.get(clean_name) or bdata_cols.get(f"{clean_name}_LOD0")) if bdata_cols is not None else None
            )
            lookup_name = clean_name
        scene_objs = context.scene.objects if (context is not None and context.scene is not None) else None

        lod_tiers: dict[int, list[bpy.types.Object]] = {}
        collider_objects: list[bpy.types.Object] = []
        impostor_object: bpy.types.Object | None = None
        has_impostor_tier = False
        attachment_nodes: list[bpy.types.Object] = []

        if effective_bdata is not None and root_col is not None:
            max_tiers = len(props.lods) if (props is not None and len(props.lods) > 0) else 11
            lod_tiers = cls._collect_lod_tiers(root_col, effective_bdata, lookup_name, max_tiers, scene_objs)
            impostor_object, imp_tier = cls._discover_impostor_object(
                root_col, effective_bdata, lookup_name, scene_objs
            )
            if impostor_object is not None:
                has_impostor_tier = True
                target_idx = imp_tier if imp_tier is not None else (max(lod_tiers.keys()) + 1 if lod_tiers else 1)
                lod_tiers[target_idx] = [impostor_object]
            collider_objects = cls._discover_collider_objects(root_col, effective_bdata, lookup_name, scene_objs)
            attachment_nodes = cls._discover_attachment_nodes(root_col, effective_bdata, lookup_name, scene_objs)

        if not lod_tiers and props is not None and len(props.lods) > 0:
            lod_tiers = cls._collect_props_lods_fallback(props, effective_bdata, scene_objs)

        armature_obj = cls._detect_armature(lod_tiers, scene_objs)
        role, parent_asset = cls._resolve_asset_role_and_parent(root_col, effective_bdata, lookup_name)

        return AssetExportPayload(
            asset_name=clean_name,
            lod_tiers=lod_tiers,
            collider_objects=collider_objects,
            impostor_object=impostor_object,
            armature_obj=armature_obj,
            is_skeletal=armature_obj is not None,
            has_impostor_tier=has_impostor_tier,
            role=role,
            parent_asset_name=parent_asset,
            attachment_nodes=attachment_nodes,
        )


def resolve_export_asset_name(context: bpy.types.Context | None, props: object = None) -> str:
    """Resolves the unified asset name for preflight validation and engine export."""
    props_obj: EngineExportSettingsProtocol | None = cast("EngineExportSettingsProtocol | None", props)
    if props_obj is None and context is not None:
        props_obj = _get_lod_tool_props(context.scene)
    active_raw = (
        props_obj.active_asset.strip() if (props_obj is not None and isinstance(props_obj.active_asset, str)) else ""
    )
    if active_raw and active_raw not in ("AUTO", "NONE", "ALL"):
        return active_raw

    raw_name = ""
    bdata = context.blend_data if context is not None else None
    if bdata is not None:
        raw_name = resolve_effective_asset_name(context, props_obj, blend_data=bdata)
    if not raw_name or raw_name in ("AUTO", "NONE", "ALL", "Asset"):
        raw_name = str(props_obj.export_base_name).strip() if props_obj is not None else ""
    return raw_name or "SM_Asset"


class PreFlightValidator:
    """Runs fast structural, transform, material, and path checks before engine export."""

    @staticmethod
    def _check_geometry(payload: AssetExportPayload, num_tiers: int, errors: list[str]) -> bool:
        for i in range(num_tiers):
            if not payload.lod_tiers.get(i):
                errors.append("Some configured LOD tiers have not been generated yet. Run 'Generate All LODs' first.")
                return False

        for i in range(num_tiers):
            for obj in payload.lod_tiers.get(i, ()):
                mesh_data = cast("bpy.types.Mesh | None", obj.data)
                if obj.type == "MESH" and (
                    mesh_data is None or (mesh_data.polygons is not None and len(mesh_data.polygons) == 0)
                ):
                    errors.append(f"LOD{i} ('{obj.name}') has 0 polygons (empty geometry).")
        return True

    @staticmethod
    def _check_pivots_and_scales(payload: AssetExportPayload, num_tiers: int, errors: list[str]) -> None:
        lod0_objs = payload.lod_tiers.get(0, [])
        if len(lod0_objs) == 1 and lod0_objs[0] is not None and lod0_objs[0].matrix_world is not None:
            lod0_pivot = lod0_objs[0].matrix_world.translation
            for i in range(num_tiers):
                tier_objs = payload.lod_tiers.get(i, [])
                if len(tier_objs) != 1 or tier_objs[0] is None or tier_objs[0].matrix_world is None:
                    continue
                delta_len = float((tier_objs[0].matrix_world.translation - lod0_pivot).length)
                if not math.isfinite(delta_len) or delta_len > 1e-4:
                    errors.append(f"LOD{i} origin does not match LOD0 pivot.")

        for i in range(num_tiers):
            for obj in payload.lod_tiers.get(i, ()):
                xyz = _read_scale_xyz(obj) if obj is not None else None
                if xyz is None:
                    continue
                if any(not math.isfinite(v) or abs(v - 1.0) > 1e-4 for v in xyz):
                    errors.append(
                        f"LOD{i} has unapplied scale ({round(xyz[0], 2)}, {round(xyz[1], 2)}, {round(xyz[2], 2)}). Apply transforms."
                    )
                    break

    @staticmethod
    def _check_tier_unassigned_materials(
        tier_idx: int, tier_objs: Sequence[bpy.types.Object], errors: list[str]
    ) -> None:
        for obj in tier_objs:
            for slot_idx, slot in enumerate(obj.material_slots):
                if slot.material is None:
                    errors.append(f"LOD{tier_idx} has unassigned material in slot {slot_idx}.")

    @classmethod
    def _check_materials(cls, payload: AssetExportPayload, num_tiers: int, errors: list[str]) -> None:
        lod0_objs = payload.lod_tiers.get(0, [])
        if len(lod0_objs) == 1 and lod0_objs[0] is not None and len(lod0_objs[0].material_slots) > 0:
            for i in range(num_tiers):
                tier_objs = payload.lod_tiers.get(i, [])
                if len(tier_objs) == 1 and len(tier_objs[0].material_slots) == 0:
                    errors.append(f"LOD{i} is missing material slots.")

        for i in range(num_tiers):
            cls._check_tier_unassigned_materials(i, payload.lod_tiers.get(i, ()), errors)

    @staticmethod
    def _check_name_and_dir(
        raw_name: str,
        props: EngineExportSettingsProtocol,
        bdata: BlendData | None,
        errors: list[str],
    ) -> None:
        for label, candidate in (("asset", raw_name), ("base", props.export_base_name)):
            if candidate and _INVALID_NAME_CHARS_RE.search(candidate):
                errors.append(f"Export {label} name '{candidate}' contains invalid characters.")

        export_dir_str = props.export_directory.strip() if props.export_directory else ""
        if not export_dir_str:
            errors.append("Export directory path is empty.")
            return
        if "\x00" in export_dir_str:
            errors.append("Export directory path contains invalid null bytes.")
            return
        if os.path.isfile(export_dir_str):
            errors.append(f"Export directory '{export_dir_str}' points to an existing file.")
        if export_dir_str.startswith("//") and bdata is not None:
            raw_fp = bdata.filepath
            if isinstance(raw_fp, str) and not raw_fp.strip():
                errors.append(f"Export directory '{export_dir_str}' requires saving the .blend file first.")

    @classmethod
    def run_checks(
        cls,
        context: bpy.types.Context | None,
        *,
        blend_data: BlendData | None = None,
    ) -> list[str]:
        if context is None or context.scene is None:
            return ["Blender context not available."]
        props = _get_lod_tool_props(context.scene)
        if props is None:
            return ["LOD tool properties not initialized on scene."]
        if len(props.lods) == 0:
            return ["No LOD tiers configured."]

        unit_scale = get_scene_unit_scale(context.scene)
        if is_non_meter_scene(unit_scale):
            logger.info(
                "PreFlightValidator: Non-meter scene (scale_length=%.6f); exporters will normalize.", unit_scale
            )

        raw_name = resolve_export_asset_name(context, props)
        bdata = blend_data if blend_data is not None else context.blend_data
        payload = AssetMeshResolver.resolve_payload(context, raw_name, blend_data=bdata)
        errors: list[str] = []
        num_tiers = len(props.lods)

        if cls._check_geometry(payload, num_tiers, errors):
            cls._check_pivots_and_scales(payload, num_tiers, errors)
            cls._check_materials(payload, num_tiers, errors)
        cls._check_name_and_dir(raw_name, props, bdata, errors)
        return errors


def register_exporters() -> None:
    """Delegates exporter registration (operators are centrally registered in ui.operators)."""


def unregister_exporters() -> None:
    """Delegates exporter unregistration (operators are centrally unregistered in ui.operators)."""
