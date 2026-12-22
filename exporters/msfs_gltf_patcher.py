"""
MSFS 2024 glTF Material Extension Post-Processor.
Injects core Asobo glTF 2.0 material extensions (Invisible, Decal, Windshield/Glass,
Day/Night Emissive) into Blender-exported ``.gltf`` files without altering standard
PBR materials.

Classification strictly prioritizes explicit metadata (``_omnimesh_*`` tags and
``msfs_material_type``) before falling back to name heuristics. Explicit
``STANDARD`` (``1`` / ``"msfs_standard"``) blocks name-heuristic overrides so
materials such as ``Cockpit_Glass_Frame_Metal`` stay standard PBR.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, cast

try:
    from ..core.exceptions import ExportPipelineError
    from ..core.io_utils import atomic_write_text
    from ..core.material_analyzer import MSFSMaterialAnalyzer, MSFSMaterialKind
except (ImportError, ValueError):
    from core.exceptions import ExportPipelineError
    from core.io_utils import atomic_write_text
    from core.material_analyzer import MSFSMaterialAnalyzer, MSFSMaterialKind

if TYPE_CHECKING:
    import bpy

logger = logging.getLogger(__name__)

ClassificationSource = Literal["explicit", "name_fallback"]

_EXT_INVISIBLE = "ASOBO_material_invisible"
_EXT_BLEND_GBUFFER = "ASOBO_material_blend_gbuffer"
_EXT_DRAW_ORDER = "ASOBO_material_draw_order"
_EXT_WINDSHIELD = "ASOBO_material_windshield"
_EXT_GLASS = "ASOBO_material_glass"
_EXT_DAY_NIGHT_SWITCH = "ASOBO_material_day_night_switch"
_EXT_KHR_EMISSIVE_STRENGTH = "KHR_materials_emissive_strength"

_DEFAULT_DECAL_DRAW_ORDER_OFFSET = 0

_WINDSHIELD_RAW_STRINGS: frozenset[str] = frozenset({"4", "msfs_windshield", "msfs_porthole"})

_EXPLICIT_INT_PATCH_KINDS: dict[int, str] = {
    1: "STANDARD",
    2: "DECAL",
    4: "WINDSHIELD",
    12: "INVISIBLE",
}

_EXPLICIT_STR_PATCH_KINDS: dict[str, str] = {
    "msfs_standard": "STANDARD",
    "msfs_decal": "DECAL",
    "msfs_geo_decal": "DECAL",
    "msfs_windshield": "WINDSHIELD",
    "msfs_porthole": "WINDSHIELD",
    "msfs_glass": "GLASS",
    "msfs_invisible": "INVISIBLE",
    "msfs_environment_occluder": "INVISIBLE",
}


class MSFSPatchKind(Enum):
    """Core MSFS 2024 material categories handled by the glTF post-processor."""

    STANDARD = "STANDARD"
    INVISIBLE = "INVISIBLE"
    DECAL = "DECAL"
    WINDSHIELD = "WINDSHIELD"
    GLASS = "GLASS"
    EMISSIVE = "EMISSIVE"


@dataclass(frozen=True, slots=True)
class PatchedMaterialRecord:
    """Audit record for a single glTF material processed by the patcher."""

    material_name: str
    kind: MSFSPatchKind
    source: ClassificationSource
    extensions_added: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class GltfPatchSummary:
    """Structured summary returned by ``patch_msfs_gltf_materials``."""

    gltf_path: str
    patched_count: int
    records: tuple[PatchedMaterialRecord, ...]
    extensions_used_added: tuple[str, ...]


class _MaterialLikeProto(Protocol):
    name: str

    def get(self, key: str, default: object = None, /) -> object: ...


class _MaterialWithRnaProto(Protocol):
    msfs_material_type: object


class _MaterialSlotProto(Protocol):
    material: object | None


class _MeshWithSlotsProto(Protocol):
    type: str
    material_slots: Sequence[_MaterialSlotProto] | None


def _is_enabled_flag(raw: object) -> bool:
    return isinstance(raw, (bool, int)) and bool(raw)


def _read_raw_msfs_material_type(mat: _MaterialLikeProto) -> object:
    """Reads ``msfs_material_type`` from custom properties or RNA attributes."""
    raw = mat.get("msfs_material_type")
    if raw is not None:
        return raw
    try:
        return cast("_MaterialWithRnaProto", mat).msfs_material_type
    except AttributeError:
        return None


def _is_windshield_type_hint(raw_type: object, name_lower: str) -> bool:
    if isinstance(raw_type, int) and not isinstance(raw_type, bool) and raw_type == 4:
        return True
    if isinstance(raw_type, str) and raw_type.strip().lower() in _WINDSHIELD_RAW_STRINGS:
        return True
    return "windshield" in name_lower or "windscreen" in name_lower


def _resolve_explicit_type_kind(raw_type: object) -> MSFSPatchKind | None:
    """Maps an explicit ``msfs_material_type`` value to a patch kind, or ``None`` if absent/unrecognized."""
    if raw_type is None or isinstance(raw_type, bool):
        return None

    if isinstance(raw_type, int):
        mapped = _EXPLICIT_INT_PATCH_KINDS.get(raw_type)
        if mapped is not None:
            return MSFSPatchKind(mapped)
        if raw_type in MSFSMaterialAnalyzer.TYPE_ID_MAP:
            return MSFSPatchKind.STANDARD
        return None

    if not isinstance(raw_type, str):
        return None

    norm = raw_type.strip().lower()
    if norm in _EXPLICIT_STR_PATCH_KINDS:
        return MSFSPatchKind(_EXPLICIT_STR_PATCH_KINDS[norm])
    if norm in MSFSMaterialAnalyzer.STRING_TYPE_MAP:
        return MSFSPatchKind.STANDARD

    try:
        parsed_id = int(norm)
    except ValueError:
        return None
    mapped_int = _EXPLICIT_INT_PATCH_KINDS.get(parsed_id)
    if mapped_int is not None:
        return MSFSPatchKind(mapped_int)
    if parsed_id in MSFSMaterialAnalyzer.TYPE_ID_MAP:
        return MSFSPatchKind.STANDARD
    return None


def _classify_by_name_fallback(name_lower: str) -> tuple[MSFSPatchKind, ClassificationSource]:
    """Fallback name heuristic invoked only when no explicit tag or MSFS type is present."""
    analyzer_kind, _ = MSFSMaterialAnalyzer._classify_by_name(name_lower)
    if analyzer_kind == MSFSMaterialKind.DECAL:
        return MSFSPatchKind.DECAL, "name_fallback"
    if analyzer_kind == MSFSMaterialKind.WINDSHIELD:
        return MSFSPatchKind.WINDSHIELD, "name_fallback"
    if analyzer_kind == MSFSMaterialKind.INVISIBLE:
        return MSFSPatchKind.INVISIBLE, "name_fallback"
    if "emissive" in name_lower:
        return MSFSPatchKind.EMISSIVE, "name_fallback"
    return MSFSPatchKind.STANDARD, "name_fallback"


def classify_material_for_gltf_patch(
    mat: bpy.types.Material | _MaterialLikeProto | None,
) -> tuple[MSFSPatchKind, ClassificationSource]:
    """Classifies a Blender material for MSFS 2024 glTF extension injection.

    Precedence:
    1. Explicit ``_omnimesh_*`` tags (``invisible``, ``decal``, ``translucent``, ``emissive``).
       ``_omnimesh_emissive`` is evaluated before the explicit ``STANDARD`` guard because
       ``create_or_update_material_preset`` tags emissive presets with ``msfs_material_type = 1``.
    2. Explicit ``msfs_material_type`` (int or string). ``1`` / ``"msfs_standard"`` stays
       strictly ``STANDARD`` and blocks name-heuristic overrides.
    3. Unambiguous name fallback via ``MSFSMaterialAnalyzer._classify_by_name``.
    """
    if mat is None:
        return MSFSPatchKind.STANDARD, "explicit"

    mat_like = cast("_MaterialLikeProto", mat)
    name_lower = (mat_like.name or "").lower()
    raw_type = _read_raw_msfs_material_type(mat_like)

    if _is_enabled_flag(mat_like.get("_omnimesh_invisible")):
        return MSFSPatchKind.INVISIBLE, "explicit"
    if _is_enabled_flag(mat_like.get("_omnimesh_decal")):
        return MSFSPatchKind.DECAL, "explicit"
    if _is_enabled_flag(mat_like.get("_omnimesh_translucent")):
        kind = MSFSPatchKind.WINDSHIELD if _is_windshield_type_hint(raw_type, name_lower) else MSFSPatchKind.GLASS
        return kind, "explicit"
    if _is_enabled_flag(mat_like.get("_omnimesh_emissive")):
        return MSFSPatchKind.EMISSIVE, "explicit"

    explicit_kind = _resolve_explicit_type_kind(raw_type)
    if explicit_kind is not None:
        return explicit_kind, "explicit"

    return _classify_by_name_fallback(name_lower)


def _clamp_unit_float(value: float) -> float:
    return round(max(0.0, min(1.0, value)), 4)


def _build_glass_payload(mat_dict: Mapping[str, object]) -> dict[str, object]:
    """Derives windshield/glass extension parameters cleanly from ``pbrMetallicRoughness``."""
    payload: dict[str, object] = {"enabled": True}
    pbr = mat_dict.get("pbrMetallicRoughness")
    if not isinstance(pbr, Mapping):
        return payload

    roughness = pbr.get("roughnessFactor")
    if isinstance(roughness, (int, float)) and not isinstance(roughness, bool):
        payload["glassReflectionMaskFactor"] = _clamp_unit_float(1.0 - float(roughness))

    base_color = pbr.get("baseColorFactor")
    if isinstance(base_color, list) and len(base_color) >= 4:
        alpha = base_color[3]
        if isinstance(alpha, (int, float)) and not isinstance(alpha, bool):
            payload["opacity"] = _clamp_unit_float(float(alpha))
    return payload


def _has_emissive_signal(mat_dict: Mapping[str, object]) -> bool:
    """Returns True when a glTF material carries an active emissive factor, texture, or strength."""
    if isinstance(mat_dict.get("emissiveTexture"), Mapping):
        return True

    factor = mat_dict.get("emissiveFactor")
    if isinstance(factor, list) and any(
        isinstance(ch, (int, float)) and not isinstance(ch, bool) and float(ch) > 0.0 for ch in factor
    ):
        return True

    exts = mat_dict.get("extensions")
    if not isinstance(exts, Mapping):
        return False
    emissive_ext = exts.get(_EXT_KHR_EMISSIVE_STRENGTH)
    if not isinstance(emissive_ext, Mapping):
        return False
    strength = emissive_ext.get("emissiveStrength")
    return isinstance(strength, (int, float)) and not isinstance(strength, bool) and float(strength) > 0.0


ExtensionSpec = tuple[dict[str, dict[str, object]], str | None]
_ExtensionBuilder = Callable[[Mapping[str, object]], ExtensionSpec]


def _build_invisible_spec(_mat_dict: Mapping[str, object]) -> ExtensionSpec:
    return ({_EXT_INVISIBLE: {"enabled": True}}, "BLEND")


def _build_decal_spec(_mat_dict: Mapping[str, object]) -> ExtensionSpec:
    return (
        {
            _EXT_BLEND_GBUFFER: {"enabled": True},
            _EXT_DRAW_ORDER: {"drawOrderOffset": _DEFAULT_DECAL_DRAW_ORDER_OFFSET},
        },
        "BLEND",
    )


def _build_windshield_spec(mat_dict: Mapping[str, object]) -> ExtensionSpec:
    return ({_EXT_WINDSHIELD: _build_glass_payload(mat_dict)}, "BLEND")


def _build_glass_spec(mat_dict: Mapping[str, object]) -> ExtensionSpec:
    return ({_EXT_GLASS: _build_glass_payload(mat_dict)}, "BLEND")


def _build_emissive_spec(mat_dict: Mapping[str, object]) -> ExtensionSpec:
    if not _has_emissive_signal(mat_dict):
        return ({}, None)
    return ({_EXT_DAY_NIGHT_SWITCH: {"enabled": True}}, None)


# Single-location registry for MSFS 2024 glTF material extension schemas.
_EXTENSION_BUILDERS: dict[MSFSPatchKind, _ExtensionBuilder] = {
    MSFSPatchKind.INVISIBLE: _build_invisible_spec,
    MSFSPatchKind.DECAL: _build_decal_spec,
    MSFSPatchKind.WINDSHIELD: _build_windshield_spec,
    MSFSPatchKind.GLASS: _build_glass_spec,
    MSFSPatchKind.EMISSIVE: _build_emissive_spec,
}


def _merge_material_extensions(
    mat_dict: dict[str, object],
    ext_specs: Mapping[str, Mapping[str, object]],
    alpha_mode: str | None,
) -> tuple[str, ...]:
    """Merges Asobo extensions non-destructively into a glTF material dictionary."""
    raw_exts = mat_dict.get("extensions")
    existing_exts: dict[str, object] = dict(raw_exts) if isinstance(raw_exts, Mapping) else {}
    added_names: list[str] = []

    for ext_name, ext_payload in ext_specs.items():
        current = existing_exts.get(ext_name)
        merged_payload = dict(ext_payload)
        if isinstance(current, Mapping):
            merged_payload.update(current)
        existing_exts[ext_name] = merged_payload
        added_names.append(ext_name)

    mat_dict["extensions"] = existing_exts
    if alpha_mode is not None:
        mat_dict["alphaMode"] = alpha_mode
    return tuple(added_names)


def _update_extensions_used(gltf_data: dict[str, object], injected_extensions: Sequence[str]) -> tuple[str, ...]:
    """Appends newly injected extensions to root ``extensionsUsed`` without duplicates."""
    raw_used = gltf_data.get("extensionsUsed")
    used_list: list[str] = [item for item in raw_used if isinstance(item, str)] if isinstance(raw_used, list) else []
    existing_set = set(used_list)
    added: list[str] = []

    for ext_name in injected_extensions:
        if ext_name in existing_set:
            continue
        used_list.append(ext_name)
        existing_set.add(ext_name)
        added.append(ext_name)

    if used_list:
        gltf_data["extensionsUsed"] = used_list
    return tuple(added)


def _load_gltf_json(path: Path) -> dict[str, object]:
    """Reads and validates a glTF JSON root dictionary from disk."""
    try:
        raw_text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ExportPipelineError(f"Failed to read glTF file '{path}' for MSFS material patching: {exc}") from exc

    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ExportPipelineError(f"Invalid glTF JSON in '{path}': {exc}") from exc

    if not isinstance(parsed, dict):
        raise ExportPipelineError(f"Expected top-level JSON object in glTF '{path}', got {type(parsed).__name__}.")
    return cast("dict[str, object]", parsed)


def _patch_single_material_entry(
    mat_entry: object,
    materials_by_name: Mapping[str, _MaterialLikeProto],
) -> PatchedMaterialRecord | None:
    if not isinstance(mat_entry, dict):
        return None
    mat_dict = cast("dict[str, object]", mat_entry)
    mat_name = mat_dict.get("name")
    if not isinstance(mat_name, str) or not mat_name:
        return None

    blender_mat = materials_by_name.get(mat_name)
    if blender_mat is None:
        return None

    kind, source = classify_material_for_gltf_patch(blender_mat)
    builder = _EXTENSION_BUILDERS.get(kind)
    if builder is None:
        return None

    ext_specs, alpha_mode = builder(mat_dict)
    if not ext_specs:
        return None

    added = _merge_material_extensions(mat_dict, ext_specs, alpha_mode)
    logger.info(
        "MSFS glTF patched material '%s' -> %s (source=%s, extensions=%s)",
        mat_name,
        kind.value,
        source,
        ", ".join(added),
    )
    return PatchedMaterialRecord(
        material_name=mat_name,
        kind=kind,
        source=source,
        extensions_added=added,
    )


def collect_tier_materials(tier_objs: Sequence[bpy.types.Object]) -> list[bpy.types.Material]:
    """Collects unique non-None materials referenced by ``MESH`` objects in first-seen order."""
    collected: list[bpy.types.Material] = []
    seen_ids: set[int] = set()
    for obj in tier_objs:
        if obj is None:
            continue
        mesh_obj = cast("_MeshWithSlotsProto", obj)
        if mesh_obj.type != "MESH" or not mesh_obj.material_slots:
            continue
        for slot in mesh_obj.material_slots:
            mat = slot.material
            if mat is None or id(mat) in seen_ids:
                continue
            seen_ids.add(id(mat))
            collected.append(cast("bpy.types.Material", mat))
    return collected


def patch_msfs_gltf_materials(
    gltf_path: str | Path,
    materials: Sequence[bpy.types.Material | _MaterialLikeProto],
) -> GltfPatchSummary:
    """Post-processes a Blender-exported glTF file with core MSFS 2024 material extensions."""
    path = Path(gltf_path)
    gltf_data = _load_gltf_json(path)

    raw_materials = gltf_data.get("materials")
    if not isinstance(raw_materials, list) or not materials:
        return GltfPatchSummary(gltf_path=str(path), patched_count=0, records=(), extensions_used_added=())

    materials_by_name: dict[str, _MaterialLikeProto] = {}
    for mat in materials:
        mat_like = cast("_MaterialLikeProto", mat)
        if mat_like.name and mat_like.name not in materials_by_name:
            materials_by_name[mat_like.name] = mat_like

    records: list[PatchedMaterialRecord] = []
    injected_extensions: list[str] = []
    for entry in raw_materials:
        record = _patch_single_material_entry(entry, materials_by_name)
        if record is None:
            continue
        records.append(record)
        injected_extensions.extend(record.extensions_added)

    if not records:
        return GltfPatchSummary(gltf_path=str(path), patched_count=0, records=(), extensions_used_added=())

    ext_used_added = _update_extensions_used(gltf_data, injected_extensions)
    serialized = json.dumps(gltf_data, indent=2, ensure_ascii=False)
    try:
        atomic_write_text(path, serialized, encoding="utf-8", prefix="omnimesh_msfs_gltf_", sync=True)
    except OSError as exc:
        raise ExportPipelineError(f"Failed to write patched MSFS glTF '{path}': {exc}") from exc

    return GltfPatchSummary(
        gltf_path=str(path),
        patched_count=len(records),
        records=tuple(records),
        extensions_used_added=ext_used_added,
    )
