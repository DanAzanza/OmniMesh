"""
OmniMesh MSFS Material & Shader Analyzer.
Provides pure Python and Blender-aware classification of materials used in MSFS aircraft.
Identifies Asobo standard material types (Decal, Windshield, Invisible, Collision, Props)
to guide geometry decimation, prevent Z-fighting, and preserve interaction meshes.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import bpy


class MSFSMaterialKind(Enum):
    """Categorized functional role of an MSFS material."""

    STANDARD = "STANDARD"  # Type 1: Standard airframe/interior PBR
    DECAL = "DECAL"  # Type 2: Floating geometric decals (rivets, warnings, dirt)
    WEATHER = "WEATHER"  # Type 3, 17: Frost, Mud, Insects, Rain overlay
    WINDSHIELD = "WINDSHIELD"  # Type 4: Glass with wiper lines and raindrops
    LIVERY = "LIVERY"  # Type 7: Livery custom colorable layers
    ANISOTROPIC = "ANISOTROPIC"  # Type 9: Brushed metal, brakes, engine blades
    INVISIBLE = "INVISIBLE"  # Type 12: Clickspots, cockpit mouse interaction, collision
    PROPELLER = "PROPELLER"  # Type 19: Blurred propeller disc / rotor


@dataclass(frozen=True, slots=True)
class MaterialProfile:
    """Classified functional profile for a material slot."""

    material_name: str
    kind: MSFSMaterialKind
    msfs_type_id: int = 1
    requires_planar_protection: bool = False
    requires_boundary_protection: bool = False
    should_cull_distant_lods: bool = False


class MSFSMaterialAnalyzer:
    """Analyzes materials and meshes to determine appropriate LOD processing constraints."""

    # Official Asobo Blender Addon msfs_material_type integer mapping
    TYPE_ID_MAP: dict[int, MSFSMaterialKind] = {
        1: MSFSMaterialKind.STANDARD,
        2: MSFSMaterialKind.DECAL,
        3: MSFSMaterialKind.WEATHER,
        4: MSFSMaterialKind.WINDSHIELD,
        7: MSFSMaterialKind.LIVERY,
        9: MSFSMaterialKind.ANISOTROPIC,
        12: MSFSMaterialKind.INVISIBLE,
        17: MSFSMaterialKind.WEATHER,
        19: MSFSMaterialKind.PROPELLER,
    }

    # Official Asobo Blender 4.x / MSFS 2024 string enum IDs
    STRING_TYPE_MAP: dict[str, tuple[int, MSFSMaterialKind]] = {
        "msfs_standard": (1, MSFSMaterialKind.STANDARD),
        "msfs_decal": (2, MSFSMaterialKind.DECAL),
        "msfs_geo_decal": (2, MSFSMaterialKind.DECAL),
        "msfs_geo_decal_frosted": (3, MSFSMaterialKind.WEATHER),
        "msfs_windshield": (4, MSFSMaterialKind.WINDSHIELD),
        "msfs_porthole": (4, MSFSMaterialKind.WINDSHIELD),
        "msfs_anisotropic": (9, MSFSMaterialKind.ANISOTROPIC),
        "msfs_invisible": (12, MSFSMaterialKind.INVISIBLE),
        "msfs_parallax": (1, MSFSMaterialKind.STANDARD),
        "msfs_hair": (1, MSFSMaterialKind.STANDARD),
        "msfs_fake_terrain": (1, MSFSMaterialKind.STANDARD),
        "msfs_fresnel": (1, MSFSMaterialKind.STANDARD),
        "msfs_environment_occluder": (12, MSFSMaterialKind.INVISIBLE),
        "msfs_propeller": (19, MSFSMaterialKind.PROPELLER),
    }

    @staticmethod
    def _is_enabled_flag(raw: object) -> bool:
        return isinstance(raw, (bool, int)) and bool(raw)

    @classmethod
    def _resolve_msfs_type_id(cls, mat: bpy.types.Material | None) -> int:
        if mat is None:
            return 1
        raw_type = mat.get("msfs_material_type")
        if isinstance(raw_type, bool):
            return 1
        if isinstance(raw_type, int):
            return raw_type
        if isinstance(raw_type, str):
            norm = raw_type.strip().lower()
            if norm in cls.STRING_TYPE_MAP:
                return cls.STRING_TYPE_MAP[norm][0]
            try:
                return int(norm)
            except ValueError:
                return 1
        if cls._is_enabled_flag(mat.get("_omnimesh_decal")):
            return 2
        if cls._is_enabled_flag(mat.get("_omnimesh_translucent")):
            return 4
        if cls._is_enabled_flag(mat.get("_omnimesh_invisible")):
            return 12
        return 1

    @staticmethod
    def _classify_by_name(name_lower: str) -> tuple[MSFSMaterialKind, int]:
        if "decal" in name_lower or "rivet" in name_lower:
            return MSFSMaterialKind.DECAL, 2
        if "windshield" in name_lower or "windscreen" in name_lower or "cockpit_glass" in name_lower:
            return MSFSMaterialKind.WINDSHIELD, 4
        if "collision" in name_lower or "invisible" in name_lower or "clickspot" in name_lower:
            return MSFSMaterialKind.INVISIBLE, 12
        if "frost" in name_lower or "mud" in name_lower or "insects" in name_lower:
            return MSFSMaterialKind.WEATHER, 3
        if "prop" in name_lower and ("blur" in name_lower or "slow" in name_lower or "still" in name_lower):
            return MSFSMaterialKind.PROPELLER, 19
        return MSFSMaterialKind.STANDARD, 1

    @classmethod
    def classify_material(cls, mat: bpy.types.Material | None) -> MaterialProfile:
        """Classifies a Blender Material or mock object into a typed MaterialProfile."""
        mat_name = (mat.name if mat is not None else "") or "Material"
        name_lower = mat_name.lower()
        type_id = cls._resolve_msfs_type_id(mat)

        # Asobo initializes all materials to type 1 ("Standard"), so type 1 falls through
        # to name heuristics to catch untagged decal/windshield/clickspot materials.
        if type_id in cls.TYPE_ID_MAP and type_id != 1:
            kind = cls.TYPE_ID_MAP[type_id]
        else:
            kind, type_id = cls._classify_by_name(name_lower)

        requires_planar = kind == MSFSMaterialKind.DECAL
        requires_boundary = kind in (MSFSMaterialKind.WINDSHIELD, MSFSMaterialKind.DECAL)
        should_cull = kind == MSFSMaterialKind.INVISIBLE and ("click" in name_lower or "interact" in name_lower)

        return MaterialProfile(
            material_name=mat_name,
            kind=kind,
            msfs_type_id=type_id,
            requires_planar_protection=requires_planar,
            requires_boundary_protection=requires_boundary,
            should_cull_distant_lods=should_cull,
        )

    @classmethod
    def analyze_mesh_object(cls, obj: bpy.types.Object | None) -> list[MaterialProfile]:
        """Inspects all material slots on a mesh object and returns their profiles."""
        if not obj or obj.type != "MESH":
            return []

        slots = obj.material_slots or ()
        profiles: list[MaterialProfile] = []
        for slot in slots:
            mat = slot.material
            if mat:
                profiles.append(cls.classify_material(mat))

        if not profiles:
            profiles.append(MaterialProfile(material_name="Default", kind=MSFSMaterialKind.STANDARD))
        return profiles

    @classmethod
    def is_decal_mesh(cls, obj: bpy.types.Object | None) -> bool:
        """Returns True if any assigned material slot is classified as DECAL."""
        profiles = cls.analyze_mesh_object(obj)
        return any(p.kind == MSFSMaterialKind.DECAL for p in profiles)

    @classmethod
    def is_windshield_mesh(cls, obj: bpy.types.Object | None) -> bool:
        """Returns True if any assigned material slot is classified as WINDSHIELD."""
        profiles = cls.analyze_mesh_object(obj)
        return any(p.kind == MSFSMaterialKind.WINDSHIELD for p in profiles)
