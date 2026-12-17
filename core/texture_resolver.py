"""
OmniMesh PBR Texture Resolver & Material Inspection Engine.
Provides LOD0-scoped shader node tree traversal, semantic socket tracing,
preset-based pattern matching (AssetName_MaterialName_TextureType_UDIM),
and automatic relinking of broken or external texture paths.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import logging
import os
from pathlib import Path
import re
from typing import TYPE_CHECKING, cast

from .compat import reload_image_buffer, set_colorspace_name
from .exceptions import DependencyInjectionError, OmniMeshError
from .texture_relinker import ProjectTextureRelinker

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

SEMANTIC_MAP_TOKENS: dict[str, tuple[str, ...]] = {
    "NORMAL": ("norm", "normal", "nrm"),
    "ALBEDO": ("albd", "albedo", "basecolor", "base_color", "diffuse", "col", "color"),
    "COMP": ("comp", "orm", "arm", "occlusionroughnessmetallic", "mra", "packed"),
    "ROUGHNESS": ("rough", "roughness", "rgh"),
    "METALLIC": ("metal", "metallic", "met"),
    "OCCLUSION": ("ao", "ambientocclusion", "occ", "occlusion"),
    "EMISSIVE": ("emis", "emissive", "emission"),
    "HEIGHT": ("height", "disp", "displacement"),
    "ALPHA": ("alpha", "mask", "opacity"),
}

_MAP_ID_ALIASES: dict[str, tuple[str, ...]] = {
    "ALBEDO": ("ALBEDO", "BASE_COLOR", "BASE_MAP", "DIFFUSE", "COLOR"),
    "COMP": ("COMP", "ORM", "ARM", "MASKMAP"),
}

_MAP_ID_SUBSTRINGS: dict[str, tuple[str, ...]] = {
    "NORMAL": ("NORM", "BUMP"),
    "EMISSIVE": ("EMIS",),
    "OCCLUSION": ("AO", "OCCLUSION"),
    "ROUGHNESS": ("ROUGH",),
    "METALLIC": ("METAL",),
    "HEIGHT": ("HEIGHT", "DISP"),
    "ALPHA": ("ALPHA", "OPAC"),
}

_SRGB_SEMANTIC_TYPES = frozenset({"ALBEDO", "EMISSIVE"})


@dataclass(frozen=True)
class UnresolvedTexture:
    """Descriptor for a texture node that could not be resolved against project files."""

    material_name: str
    node_name: str
    expected_type: str
    original_filepath: str


@dataclass(frozen=True)
class TextureResolutionSummary:
    """Summary of PBR texture resolution and verification across materials."""

    total_nodes_checked: int = 0
    already_valid: int = 0
    relinked: int = 0
    unresolved: tuple[UnresolvedTexture, ...] = ()
    relinked_pairs: tuple[tuple[str, str], ...] = ()

    @property
    def has_errors(self) -> bool:
        return len(self.unresolved) > 0


class PBRTextureResolver:
    """Inspects material shader trees and resolves texture files matching preset naming conventions."""

    @staticmethod
    def sanitize_material_name(mat_name: str) -> str:
        """Strips common engine prefixes (M_, MAT_, MI_) and Blender duplicate suffixes (.001)."""
        clean = re.sub(r"\.\d{3,}$", "", mat_name.strip())
        for prefix in ("M_", "MAT_", "MI_", "m_", "mat_", "mi_"):
            if clean.startswith(prefix) and len(clean) > len(prefix):
                clean = clean[len(prefix) :]
                break
        return clean.strip("_")

    @staticmethod
    def deduce_texture_type_from_sockets(node: bpy.types.Node) -> str:
        """Traces downstream node sockets to infer the semantic texture map type."""
        for out_sock in node.outputs if node and node.outputs else ():
            for link in out_sock.links if out_sock and out_sock.links else ():
                to_sock = link.to_socket
                sock_name = to_sock.name.lower() if to_sock else ""
                node_type = link.to_node.type if link.to_node else ""

                if node_type == "NORMAL_MAP" or "normal" in sock_name:
                    return "NORMAL"
                if node_type == "SEPARATE_COLOR" or "roughness" in sock_name or "metallic" in sock_name:
                    return "COMP"
                if "emission" in sock_name or "emissive" in sock_name:
                    return "EMISSIVE"
                if "base color" in sock_name:
                    return "ALBEDO"
                if "occlusion" in sock_name or "ao" in sock_name:
                    return "OCCLUSION"
                if "alpha" in sock_name or "opacity" in sock_name:
                    return "ALPHA"
                if "height" in sock_name or "displacement" in sock_name:
                    return "HEIGHT"
                if "color" in sock_name:
                    return "ALBEDO"
        return "UNKNOWN"

    @classmethod
    def deduce_texture_type(cls, node: bpy.types.Node, original_filepath: str) -> str:
        """Determines semantic texture type from filename, node label/name, or socket links."""
        raw_base = (
            ProjectTextureRelinker._extract_filename(original_filepath) or node.label or node.name or ""
        ).lower()
        stem = os.path.splitext(raw_base)[0] if "." in raw_base else raw_base
        fname_tokens = [t for t in re.split(r"[\s_\-.]+", stem) if t]

        # Pass 1: exact token match across all semantic types before prefix/suffix fuzziness
        for sem_type, tokens in SEMANTIC_MAP_TOKENS.items():
            if any(tok in fname_tokens for tok in tokens):
                return sem_type

        # Pass 2: prefix/suffix fallback only for descriptive tokens (>= 4 chars)
        for sem_type, tokens in SEMANTIC_MAP_TOKENS.items():
            long_tokens = [tok for tok in tokens if len(tok) >= 4]
            if any(p.startswith(tok) or p.endswith(tok) for tok in long_tokens for p in fname_tokens):
                return sem_type

        return cls.deduce_texture_type_from_sockets(node)

    @staticmethod
    def extract_all_texture_nodes(
        node_tree: bpy.types.NodeTree | None,
        visited_trees: set[int] | None = None,
    ) -> list[bpy.types.ShaderNodeTexImage]:
        """Recursively traverses a node tree and any nested node groups to find all image nodes."""
        if not node_tree:
            return []
        if visited_trees is None:
            visited_trees = set()
        tree_id = id(node_tree)
        if tree_id in visited_trees:
            return []
        visited_trees.add(tree_id)

        results: list[bpy.types.ShaderNodeTexImage] = []
        for node in node_tree.nodes if node_tree.nodes else ():
            if node.type == "TEX_IMAGE":
                results.append(cast("bpy.types.ShaderNodeTexImage", node))
            elif node.type == "GROUP":
                nested_tree = cast("bpy.types.ShaderNodeGroup", node).node_tree
                if nested_tree:
                    results.extend(PBRTextureResolver.extract_all_texture_nodes(nested_tree, visited_trees))
        return results

    @staticmethod
    def _matches_semantic_map_id(texture_type: str, map_id: str) -> bool:
        """Checks if a preset map ID corresponds to a semantic texture type."""
        m_id = map_id.upper()
        if m_id == texture_type:
            return True
        if texture_type in _MAP_ID_ALIASES:
            return m_id in _MAP_ID_ALIASES[texture_type]
        return any(sub in m_id for sub in _MAP_ID_SUBSTRINGS.get(texture_type, ()))

    @classmethod
    def _collect_preset_tokens(cls, texture_type: str, preset: dict[str, object] | None) -> set[str]:
        tokens = set(SEMANTIC_MAP_TOKENS.get(texture_type, ()))
        maps_raw = preset.get("maps") if isinstance(preset, dict) else None
        if not isinstance(maps_raw, list):
            return tokens
        for m in maps_raw:
            if not isinstance(m, dict) or not cls._matches_semantic_map_id(texture_type, str(m.get("id", ""))):
                continue
            suffixes_raw = m.get("suffixes")
            if not isinstance(suffixes_raw, (list, tuple)):
                continue
            cleaned = (re.sub(r"^[._\-]+", "", s).lower() for s in suffixes_raw if isinstance(s, str))
            tokens.update(tok for tok in cleaned if tok)
        return tokens

    @classmethod
    def find_texture_by_preset_pattern(
        cls,
        asset_name: str,
        material_name: str,
        texture_type: str,
        texture_index: dict[str, list[Path]],
        preset: dict[str, object] | None = None,
    ) -> Path | None:
        """Finds candidate file matching AssetName_MaterialName_TextureType_UDIM pattern in the index."""
        clean_mat = cls.sanitize_material_name(material_name).lower()
        clean_asset = asset_name.strip().lower()
        tokens = cls._collect_preset_tokens(texture_type, preset)
        if not clean_mat or not tokens:
            return None

        fallback_match: Path | None = None
        for key, paths in texture_index.items():
            if not paths or clean_mat not in key:
                continue
            if not any(tok in key for tok in tokens):
                continue
            if clean_asset and clean_asset in key:
                return paths[0]
            if fallback_match is None:
                fallback_match = paths[0]
        return fallback_match

    @staticmethod
    def _deduplicate_materials(materials: Sequence[bpy.types.Material]) -> list[bpy.types.Material]:
        unique: list[bpy.types.Material] = []
        seen: set[str] = set()
        for mat in materials:
            if mat and mat.name not in seen:
                seen.add(mat.name)
                unique.append(mat)
        return unique

    @classmethod
    def _match_node_texture(
        cls,
        node: bpy.types.ShaderNodeTexImage,
        img: bpy.types.Image | None,
        mat_name: str,
        asset_name: str,
        preset: dict[str, object] | None,
        texture_index: dict[str, list[Path]],
    ) -> tuple[Path | None, str, str]:
        raw_path = img.filepath if img else ""
        fname = ProjectTextureRelinker._extract_filename(raw_path) if raw_path else (img.name if img else "")
        sem_type = cls.deduce_texture_type(node, raw_path)
        matched_path = ProjectTextureRelinker.find_matching_file(fname, raw_path, texture_index) if fname else None
        if matched_path is None:
            matched_path = cls.find_texture_by_preset_pattern(
                asset_name=asset_name,
                material_name=mat_name,
                texture_type=sem_type,
                texture_index=texture_index,
                preset=preset,
            )
        return matched_path, sem_type, raw_path

    @staticmethod
    def _apply_resolved_texture_node(
        node: bpy.types.ShaderNodeTexImage,
        img: bpy.types.Image | None,
        matched_path: Path,
        new_path_str: str,
        sem_type: str,
        blend_data: BlendData,
    ) -> bool:
        if img is None:
            bdata_imgs = cast("bpy.types.BlendData", blend_data).images
            if not bpy or bdata_imgs is None:
                return False
            loaded = bdata_imgs.load(str(matched_path), check_existing=True)
            if loaded is None:
                return False
            loaded.filepath = new_path_str
            if loaded.colorspace_settings is not None:
                set_colorspace_name(
                    loaded.colorspace_settings,
                    "sRGB" if sem_type in _SRGB_SEMANTIC_TYPES else "Non-Color",
                )
            node.image = loaded
            return True

        prev_path = img.filepath or ""
        try:
            img.filepath = new_path_str
            reload_image_buffer(img)
            return True
        except (OmniMeshError, RuntimeError, TypeError, ValueError, AttributeError, OSError):
            img.filepath = prev_path
            raise

    @classmethod
    def _resolve_material_node(
        cls,
        node: bpy.types.ShaderNodeTexImage,
        mat_name: str,
        asset_name: str,
        preset: dict[str, object] | None,
        texture_index: dict[str, list[Path]],
        effective_blend: str | None,
        make_relative: bool,
        blend_data: BlendData,
    ) -> tuple[bool, tuple[str, str] | None, UnresolvedTexture | None, bool]:
        """Resolves a single ShaderNodeTexImage. Returns (was_valid, relinked_pair, unresolved, counted)."""
        img = node.image
        if img is not None and ProjectTextureRelinker.is_image_valid(img, effective_blend, blend_data=blend_data):
            return True, None, None, True

        matched_path, sem_type, raw_path = cls._match_node_texture(
            node, img, mat_name, asset_name, preset, texture_index
        )
        node_name = node.name or "TexImage"
        if matched_path is None:
            if img is None:
                return False, None, None, False
            return False, None, UnresolvedTexture(mat_name, node_name, sem_type, raw_path), True

        new_path_str = (
            ProjectTextureRelinker.make_relative_path(matched_path, effective_blend)
            if make_relative
            else str(matched_path)
        )
        try:
            applied = cls._apply_resolved_texture_node(node, img, matched_path, new_path_str, sem_type, blend_data)
            if applied:
                return False, (f"{mat_name}::{node_name}", new_path_str), None, True
            return (
                False,
                None,
                (UnresolvedTexture(mat_name, node_name, sem_type, raw_path) if img else None),
                img is not None,
            )
        except (OmniMeshError, RuntimeError, TypeError, ValueError, AttributeError, OSError) as exc:
            logger.warning("Failed assigning image to material '%s' node: %s", mat_name, exc)
            return False, None, UnresolvedTexture(mat_name, node_name, sem_type, raw_path), True

    @classmethod
    def resolve_material_textures(
        cls,
        materials: Sequence[bpy.types.Material],
        search_roots: Sequence[Path | str],
        asset_name: str = "",
        preset: dict[str, object] | None = None,
        blend_filepath: str | None = None,
        make_relative: bool = True,
        max_depth: int = 5,
        *,
        blend_data: BlendData,
    ) -> TextureResolutionSummary:
        """Audits all ShaderNodeTexImage nodes in materials and resolves missing textures from search roots."""
        if blend_data is None:
            raise DependencyInjectionError("blend_data is required for resolve_material_textures.")
        if not materials or not search_roots:
            return TextureResolutionSummary()

        effective_blend = blend_filepath or blend_data.filepath or None
        texture_index = ProjectTextureRelinker.build_texture_index(search_roots, max_depth=max_depth)
        total_checked = already_valid = 0
        unresolved_list: list[UnresolvedTexture] = []
        relinked_pairs: list[tuple[str, str]] = []

        for mat in cls._deduplicate_materials(materials):
            if not mat.use_nodes or not mat.node_tree:
                continue
            mat_name = mat.name or "Unnamed_Material"
            for node in cls.extract_all_texture_nodes(mat.node_tree):
                was_valid, pair, unresolved, counted = cls._resolve_material_node(
                    node, mat_name, asset_name, preset, texture_index, effective_blend, make_relative, blend_data
                )
                if counted:
                    total_checked += 1
                if was_valid:
                    already_valid += 1
                elif pair is not None:
                    relinked_pairs.append(pair)
                elif unresolved is not None:
                    unresolved_list.append(unresolved)

        return TextureResolutionSummary(
            total_nodes_checked=total_checked,
            already_valid=already_valid,
            relinked=len(relinked_pairs),
            unresolved=tuple(unresolved_list),
            relinked_pairs=tuple(relinked_pairs),
        )

    @staticmethod
    def extract_unique_materials_from_objects(objects: Sequence[bpy.types.Object]) -> list[bpy.types.Material]:
        """Collects unique, valid materials assigned to material slots across objects."""
        mats: list[bpy.types.Material] = []
        seen: set[str] = set()
        for obj in objects:
            if not obj or obj.type != "MESH" or not obj.material_slots:
                continue
            for slot in obj.material_slots:
                mat = slot.material
                if mat is not None and mat.name and mat.name not in seen:
                    seen.add(mat.name)
                    mats.append(mat)
        return mats
