"""
Material Optimization, Cleanup & Slot Consolidation Subsystem for OmniMesh.
Features zero-bpy.ops headless slot compaction, semantic missing texture fallback
routing, duplicate datablock merging, and guarded micro-material consolidation.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import os
import re
from typing import TYPE_CHECKING, Protocol, cast

from .compat import (
    ensure_unique_mesh_data,
    get_socket_default_value,
    remove_datablock_safe,
    set_socket_default_value,
)
from .exceptions import DependencyInjectionError
from .io_utils import resolve_blender_path
from .material_hasher import DeepMaterialHasher

if TYPE_CHECKING:
    import bpy
    from bpy.types import BlendData
else:
    try:
        import bpy
    except ImportError:
        bpy = None
    BlendData = object


class _PositionalPopCollection(Protocol):
    def pop(self, index: int = ..., /) -> object: ...


class _UserRemappableMatProto(Protocol):
    def user_remap(self, new_id: object, /) -> None: ...


class _SocketTypeProto(Protocol):
    type: str


class _TiledImageProto(Protocol):
    tiles: Iterable[object]


class _TileNumberProto(Protocol):
    number: int


class _LibraryProto(Protocol):
    library: object | None


class _BlendDataWithFilepathProto(Protocol):
    filepath: str


def _is_library_linked(mat: object) -> bool:
    try:
        return cast(_LibraryProto, mat).library is not None
    except AttributeError:
        return False


def _remap_polygons_numpy(
    polys: bpy.types.MeshPolygons,
    poly_count: int,
    slot_remap: dict[int, int],
    default_unmapped: int | None,
) -> int:
    import numpy as np

    orig_indices = np.empty(poly_count, dtype=np.int32)
    polys.foreach_get("material_index", orig_indices)
    if default_unmapped is not None and slot_remap:
        max_idx = max(int(orig_indices.max()), max(slot_remap.keys()))
        lut = np.full(max_idx + 1, default_unmapped, dtype=np.int32)
        for old_idx, new_idx in slot_remap.items():
            if 0 <= old_idx <= max_idx:
                lut[old_idx] = new_idx
        clipped = np.where((orig_indices >= 0) & (orig_indices <= max_idx), orig_indices, max_idx)
        remapped = np.where(orig_indices < 0, default_unmapped, lut[clipped])
    else:
        remapped = orig_indices.copy()
        for old_idx, new_idx in slot_remap.items():
            if old_idx != new_idx:
                remapped[orig_indices == old_idx] = new_idx
    faces_remapped = int(np.count_nonzero(remapped != orig_indices))
    if faces_remapped > 0:
        polys.foreach_set("material_index", remapped)
    return faces_remapped


def _remap_mesh_polygon_materials(
    mesh_data: bpy.types.Mesh,
    slot_remap: dict[int, int],
    *,
    default_unmapped: int | None = None,
) -> int:
    """Remaps polygon material indices in-place using NumPy with pure-Python fallback."""
    polys = mesh_data.polygons
    poly_count = len(polys)
    if poly_count == 0:
        return 0
    try:
        return _remap_polygons_numpy(polys, poly_count, slot_remap, default_unmapped)
    except (AttributeError, ImportError, TypeError):
        faces_remapped = 0
        for poly in polys:
            old_i = poly.material_index
            fallback_i = default_unmapped if default_unmapped is not None else old_i
            new_i = slot_remap.get(old_i, fallback_i)
            if new_i != old_i:
                poly.material_index = new_i
                faces_remapped += 1
        return faces_remapped


class HeadlessSlotCompactor:
    """
    Pure Low-Level Python Data-API Material Slot Compactor & Deduplicator.
    Eliminates all bpy.ops calls to ensure 100% headless CI and background CLI safety.
    """

    @staticmethod
    def _build_slot_compaction_plan(
        obj: bpy.types.Object,
        mesh: bpy.types.Mesh,
        *,
        purge_empty: bool,
        deduplicate_identical: bool,
    ) -> tuple[list[bpy.types.Material | None], dict[int, int]]:
        num_slots = len(obj.material_slots)
        used_indices = {poly.material_index for poly in mesh.polygons if 0 <= poly.material_index < num_slots}
        new_materials: list[bpy.types.Material | None] = []
        mat_to_new_index: dict[bpy.types.Material, int] = {}
        slot_remap: dict[int, int] = {}

        for old_idx in range(num_slots):
            mat = obj.material_slots[old_idx].material
            if purge_empty and (mat is None or old_idx not in used_indices):
                continue
            if deduplicate_identical and mat in mat_to_new_index:
                slot_remap[old_idx] = mat_to_new_index[mat]
                continue
            new_idx = len(new_materials)
            new_materials.append(mat)
            if mat is not None:
                mat_to_new_index[mat] = new_idx
            slot_remap[old_idx] = new_idx
        return new_materials, slot_remap

    @staticmethod
    def _apply_compacted_material_slots(
        obj: bpy.types.Object,
        mesh: bpy.types.Mesh,
        new_materials: list[bpy.types.Material | None],
    ) -> None:
        if mesh.materials is None:
            return
        if obj.material_slots is not None:
            for i, mat in enumerate(new_materials):
                if i < len(obj.material_slots):
                    obj.material_slots[i].material = mat
                else:
                    mesh.materials.append(mat)
            while len(mesh.materials) > len(new_materials):
                idx_to_pop = len(mesh.materials) - 1
                try:
                    mesh.materials.pop(index=idx_to_pop)
                except TypeError:
                    cast(_PositionalPopCollection, mesh.materials).pop(idx_to_pop)
            return
        mesh.materials.clear()
        for mat in new_materials:
            mesh.materials.append(mat)

    @classmethod
    def compact_slots(
        cls,
        obj: bpy.types.Object | None,
        *,
        purge_empty: bool = True,
        deduplicate_identical: bool = True,
    ) -> dict[str, int]:
        """Compacts, deduplicates, and purges material slots in-place without bpy.ops."""
        if not obj or not obj.data:
            return {"slots_removed": 0, "faces_remapped": 0}
        mesh = cast("bpy.types.Mesh", obj.data)
        if mesh.polygons is None or obj.material_slots is None:
            return {"slots_removed": 0, "faces_remapped": 0}

        num_slots = len(obj.material_slots)
        if num_slots == 0:
            return {"slots_removed": 0, "faces_remapped": 0}

        new_materials, slot_remap = cls._build_slot_compaction_plan(
            obj, mesh, purge_empty=purge_empty, deduplicate_identical=deduplicate_identical
        )
        # In Blender 5.3 an object with 0 mesh.materials can still report 1 empty [None] material_slot
        if len(new_materials) == 0 and mesh.materials is not None and len(mesh.materials) == 0:
            return {"slots_removed": 0, "faces_remapped": 0}
        if len(new_materials) == num_slots and all(slot_remap.get(i, i) == i for i in range(num_slots)):
            return {"slots_removed": 0, "faces_remapped": 0}

        ensure_unique_mesh_data(obj)
        unique_mesh = cast("bpy.types.Mesh", obj.data)
        faces_remapped = _remap_mesh_polygon_materials(unique_mesh, slot_remap, default_unmapped=0)
        cls._apply_compacted_material_slots(obj, unique_mesh, new_materials)
        slots_removed = max(0, num_slots - len(new_materials))
        return {"slots_removed": slots_removed, "faces_remapped": faces_remapped}


class SemanticTextureAuditor:
    """
    Detects broken/missing image files while respecting packed textures, UDIMs, and generated images.
    Provides semantic socket tracing to inject safe PBR procedural fallbacks (e.g. flat tangent normal).
    """

    @staticmethod
    def _is_udim_valid(img: bpy.types.Image, abs_pattern: str) -> bool:
        tile_numbers: list[int] = []
        try:
            for tile in cast(_TiledImageProto, img).tiles:
                tile_numbers.append(int(cast(_TileNumberProto, tile).number))
        except (AttributeError, TypeError, ValueError):
            tile_numbers = []
        if "<UDIM>" in abs_pattern:
            candidates = tile_numbers or [1001]
            return any(os.path.isfile(abs_pattern.replace("<UDIM>", str(t))) for t in candidates)
        return os.path.isfile(abs_pattern)

    @classmethod
    def is_image_valid(cls, img: bpy.types.Image | None, *, blend_filepath: str = "") -> bool:
        """Returns True if an image has packed/resident data, is generated, or resolves to an existing file."""
        if not img:
            return False
        if img.packed_file is not None or img.has_data or img.source == "GENERATED":
            return True
        filepath = img.filepath
        if not filepath:
            return False
        abs_path = resolve_blender_path(
            filepath,
            blend_filepath=blend_filepath,
            abspath_fn=bpy.path.abspath if bpy else None,
            fallback_raw_on_unsaved=False,
        )
        if not abs_path:
            return False
        if img.source == "TILED":
            return cls._is_udim_valid(img, abs_path)
        return os.path.isfile(abs_path)

    @classmethod
    def _has_valid_upstream_tex(cls, node: bpy.types.Node, blend_filepath: str, visited: set[int]) -> bool:
        if id(node) in visited:
            return False
        visited.add(id(node))
        if node.type == "TEX_IMAGE":
            return cls.is_image_valid(cast("bpy.types.ShaderNodeTexImage", node).image, blend_filepath=blend_filepath)
        for sock in node.inputs or ():
            for lnk in sock.links or ():
                if lnk.from_node is not None and cls._has_valid_upstream_tex(lnk.from_node, blend_filepath, visited):
                    return True
        return False

    @classmethod
    def _mix_has_other_valid_branch(
        cls, mix_node: bpy.types.Node, broken_link: bpy.types.NodeLink, blend_filepath: str
    ) -> bool:
        for sock in mix_node.inputs or ():
            for lnk in sock.links or ():
                if lnk is broken_link or lnk == broken_link or lnk.from_node is None:
                    continue
                if cls._has_valid_upstream_tex(lnk.from_node, blend_filepath, set()):
                    return True
        return False

    @classmethod
    def _resolve_downstream_targets(
        cls,
        start_node: bpy.types.Node,
        *,
        blend_filepath: str,
        visited: set[int],
    ) -> list[tuple[bpy.types.NodeLink, bpy.types.NodeSocket | None, bpy.types.Node | None]]:
        resolved: list[tuple[bpy.types.NodeLink, bpy.types.NodeSocket | None, bpy.types.Node | None]] = []
        passthrough_types = {"SEPARATE_COLOR", "COMBINE_COLOR", "MIX", "MATH", "NORMAL_MAP"}
        for out_s in start_node.outputs:
            for lnk in list(out_s.links or ()):
                t_node = lnk.to_node
                t_sock = lnk.to_socket
                n_type = t_node.type if t_node else ""
                if (
                    t_node is not None
                    and n_type == "MIX"
                    and cls._mix_has_other_valid_branch(t_node, lnk, blend_filepath)
                ):
                    resolved.append((lnk, t_sock, t_node))
                    continue
                if t_node is not None and n_type in passthrough_types and id(t_node) not in visited:
                    visited.add(id(t_node))
                    resolved.extend(
                        cls._resolve_downstream_targets(t_node, blend_filepath=blend_filepath, visited=visited)
                    )
                resolved.append((lnk, t_sock, t_node))
        return resolved

    @staticmethod
    def _apply_safe_socket_default(
        target_sock: bpy.types.NodeSocket | None, target_node: bpy.types.Node | None
    ) -> None:
        if target_sock is None:
            return
        sock_name = str(target_sock.name).lower()
        node_type = target_node.type if target_node else ""
        if "normal" in sock_name or node_type == "NORMAL_MAP":
            return
        if "roughness" in sock_name:
            set_socket_default_value(target_sock, 0.5)
        elif "metallic" in sock_name:
            set_socket_default_value(target_sock, 0.0)
        elif "base color" in sock_name or "color" in sock_name:
            try:
                sock_type = cast(_SocketTypeProto, target_sock).type
            except AttributeError:
                sock_type = "RGBA"
            if sock_type == "RGBA" or "base color" in sock_name:
                set_socket_default_value(target_sock, (0.8, 0.8, 0.8, 1.0))

    @classmethod
    def repair_missing_textures_in_material(cls, mat: bpy.types.Material | None, *, blend_filepath: str = "") -> int:
        """Audits image texture nodes and replaces missing images with safe socket defaults."""
        if not mat or not mat.node_tree:
            return 0
        nodes = mat.node_tree.nodes
        links = mat.node_tree.links
        repaired_nodes = 0

        for node in list(nodes):
            if node.type != "TEX_IMAGE":
                continue
            img = cast("bpy.types.ShaderNodeTexImage", node).image
            if cls.is_image_valid(img, blend_filepath=blend_filepath):
                continue
            downstream = cls._resolve_downstream_targets(node, blend_filepath=blend_filepath, visited={id(node)})
            for link, target_sock, target_node in downstream:
                cls._apply_safe_socket_default(target_sock, target_node)
                if any(existing == link for existing in links):
                    links.remove(link)
            nodes.remove(node)
            repaired_nodes += 1
        return repaired_nodes

    @classmethod
    def remove_orphan_texture_nodes(cls, mat: bpy.types.Material | None) -> int:
        """Removes dead/disconnected texture image nodes (0 outputs connected)."""
        if not mat or not mat.node_tree:
            return 0
        nodes = mat.node_tree.nodes
        removed = 0
        for node in list(nodes):
            if node.type != "TEX_IMAGE":
                continue
            is_used = any(bool(out.links) if out.links is not None else bool(out.is_linked) for out in node.outputs)
            if not is_used:
                nodes.remove(node)
                removed += 1
        return removed


@dataclass(slots=True)
class MaterialCleanOptions:
    """Configuration options for the unified material optimization pipeline."""

    purge_unused_slots: bool = True
    deduplicate_slots: bool = True
    merge_duplicate_datablocks: bool = True
    remove_orphan_nodes: bool = True
    enable_micro_consolidation: bool = False
    micro_area_pct: float = 0.5
    repair_missing_textures: bool = False
    purge_orphans_blendfile: bool = False


class MaterialOptimizer:
    """Unified Material Optimization, Cleanup and Consolidation Engine."""

    PROTECTED_KEYWORDS = frozenset({"emissive", "emission", "glass", "decal", "light", "eye", "lamp"})
    _PROTECTED_NODE_TYPES = frozenset({"EMISSION", "BSDF_GLASS", "BSDF_TRANSPARENT", "BSDF_TRANSLUCENT"})
    _PROTECTED_OMNIMESH_TAGS = (
        "_omnimesh_translucent",
        "_omnimesh_decal",
        "_omnimesh_invisible",
        "_omnimesh_emissive",
    )

    @classmethod
    def calculate_material_areas(cls, obj: bpy.types.Object | None) -> dict[int, float]:
        """Calculates cumulative surface area per material slot index, scaled by matrix_world if available."""
        if not obj or not obj.data:
            return {}
        mesh = cast("bpy.types.Mesh", obj.data)
        if mesh.polygons is None or obj.material_slots is None:
            return {}

        num_slots = len(obj.material_slots)
        if num_slots == 0:
            return {}

        area_scale = 1.0
        if obj.matrix_world is not None:
            try:
                scale = obj.matrix_world.to_scale()
                area_scale = abs(float(scale.x) * float(scale.y) * float(scale.z)) ** (2.0 / 3.0)
            except (ValueError, AttributeError, TypeError):
                area_scale = 1.0

        areas: dict[int, float] = dict.fromkeys(range(num_slots), 0.0)
        for poly in mesh.polygons:
            idx = poly.material_index
            area = poly.area * area_scale
            if idx in areas:
                areas[idx] += area
            elif areas:
                areas[0] += area
        return areas

    @classmethod
    def get_dominant_material_index(cls, areas: dict[int, float]) -> int:
        if not areas:
            return 0
        return max(areas.items(), key=lambda item: item[1])[0]

    @classmethod
    def _is_shader_node_protected(cls, node: bpy.types.Node) -> bool:
        if node.type in cls._PROTECTED_NODE_TYPES:
            return True
        if node.type != "BSDF_PRINCIPLED":
            return False
        for sock in node.inputs or ():
            val = get_socket_default_value(sock, None)
            num = float(val) if isinstance(val, (int, float)) and not isinstance(val, bool) else None
            if sock.name == "Emission Strength" and (sock.is_linked or (num is not None and num > 0.001)):
                return True
            if sock.name == "Transmission Weight" and num is not None and num > 0.1:
                return True
            if sock.name == "Alpha" and num is not None and num < 0.99:
                return True
        return False

    @classmethod
    def is_material_protected(cls, mat: bpy.types.Material | None) -> bool:
        """Determines if a material is semantically protected (lights, decals, glass, transparent, emissive)."""
        if not mat:
            return False
        name = mat.name.lower() if mat.name else ""
        tokens = [t for t in re.split(r"[^a-z0-9]+", name) if t]
        if any(tok in cls.PROTECTED_KEYWORDS for tok in tokens):
            return True
        try:
            for tag in cls._PROTECTED_OMNIMESH_TAGS:
                if mat.get(tag):
                    return True
            msfs_type = mat.get("msfs_material_type")
            if isinstance(msfs_type, int) and not isinstance(msfs_type, bool) and msfs_type in (2, 4, 12):
                return True
        except (AttributeError, TypeError):
            if mat.node_tree:
                return any(cls._is_shader_node_protected(node) for node in (mat.node_tree.nodes or ()))
            return False
        if mat.node_tree:
            return any(cls._is_shader_node_protected(node) for node in (mat.node_tree.nodes or ()))
        return False

    @staticmethod
    def _reassign_polygon_materials(
        mesh_data: bpy.types.Mesh,
        reassigned_slots: set[int],
        dominant_idx: int,
    ) -> int:
        """Reassigns polygons belonging to micro-material slots to dominant_idx without rebuilding BMesh."""
        slot_remap = dict.fromkeys(reassigned_slots, dominant_idx)
        return _remap_mesh_polygon_materials(mesh_data, slot_remap)

    @classmethod
    def consolidate_micro_materials(
        cls,
        obj: bpy.types.Object | None,
        area_threshold_pct: float = 0.5,
        *,
        protect_semantic_materials: bool = True,
        area_crit: float = 0.0,
        preserve_slot_indexing: bool = True,
    ) -> dict[str, int]:
        """Reassigns micro-surface slots (< threshold of total mesh area in BU²) to dominant slot."""
        if not obj or not obj.data or not obj.material_slots or len(obj.material_slots) <= 1:
            return {"consolidated_slots": 0, "faces_reassigned": 0}

        areas = cls.calculate_material_areas(obj)
        total_area = sum(areas.values())
        if total_area < 1e-6:
            return {"consolidated_slots": 0, "faces_reassigned": 0}

        candidate_areas = {
            slot_idx: area
            for slot_idx, area in areas.items()
            if not (protect_semantic_materials and cls.is_material_protected(obj.material_slots[slot_idx].material))
        }
        if not candidate_areas:
            return {"consolidated_slots": 0, "faces_reassigned": 0}

        dominant_idx = max(candidate_areas.items(), key=lambda item: item[1])[0]
        if area_crit > 0.0:
            effective_threshold_frac = min(0.25, max(0.0001, area_crit / total_area))
        else:
            effective_threshold_frac = max(0.0001, area_threshold_pct / 100.0)

        reassigned_slots = {
            slot_idx
            for slot_idx, area in candidate_areas.items()
            if slot_idx != dominant_idx and (area / total_area) < effective_threshold_frac
        }
        if not reassigned_slots:
            return {"consolidated_slots": 0, "faces_reassigned": 0}

        ensure_unique_mesh_data(obj)
        mesh_data = cast("bpy.types.Mesh", obj.data)
        faces_reassigned = cls._reassign_polygon_materials(mesh_data, reassigned_slots, dominant_idx)
        mesh_data.update()
        if not preserve_slot_indexing:
            HeadlessSlotCompactor.compact_slots(obj, purge_empty=True, deduplicate_identical=False)
        return {"consolidated_slots": len(reassigned_slots), "faces_reassigned": faces_reassigned}

    @classmethod
    def purge_unused_materials(cls, obj: bpy.types.Object | None) -> dict[str, int]:
        """Compacts and removes unassigned/empty material slots from the target object."""
        return HeadlessSlotCompactor.compact_slots(obj, purge_empty=True, deduplicate_identical=False)

    @staticmethod
    def _remap_material_users(
        blend_data: BlendData,
        mat_remap: dict[bpy.types.Material, bpy.types.Material],
    ) -> None:
        unremapped: dict[bpy.types.Material, bpy.types.Material] = {}
        for dup_mat, master_mat in mat_remap.items():
            try:
                cast(_UserRemappableMatProto, dup_mat).user_remap(master_mat)
            except (AttributeError, RuntimeError):
                unremapped[dup_mat] = master_mat
        if not unremapped:
            return
        bdata_objs = cast("bpy.types.BlendData", blend_data).objects
        for obj in bdata_objs or ():
            if obj.material_slots is None:
                continue
            for slot in obj.material_slots:
                if slot.material in unremapped:
                    slot.material = unremapped[slot.material]

    @classmethod
    def merge_duplicate_materials_scene(cls, *, blend_data: BlendData) -> int:
        """Hashes local materials via DeepMaterialHasher and merges identical duplicates."""
        if blend_data is None:
            raise DependencyInjectionError("blend_data is required for merge_duplicate_materials_scene.")
        bdata = cast("bpy.types.BlendData", blend_data)
        bdata_mats = bdata.materials
        if not bdata_mats:
            return 0
        try:
            blend_fp = str(cast(_BlendDataWithFilepathProto, blend_data).filepath or "")
        except AttributeError:
            blend_fp = ""

        hash_to_materials: dict[str, list[bpy.types.Material]] = {}
        for mat in bdata_mats:
            if _is_library_linked(mat):
                continue
            h = DeepMaterialHasher.hash_material(mat, blend_filepath=blend_fp)
            hash_to_materials.setdefault(h, []).append(mat)

        mat_remap: dict[bpy.types.Material, bpy.types.Material] = {}
        for cluster in hash_to_materials.values():
            if len(cluster) <= 1:
                continue
            cluster.sort(key=lambda m: ("." in m.name, len(m.name), m.name))
            master_mat = cluster[0]
            for dup_mat in cluster[1:]:
                mat_remap[dup_mat] = master_mat

        if not mat_remap:
            return 0

        cls._remap_material_users(blend_data, mat_remap)
        merged_count = 0
        for dup_mat in mat_remap:
            if remove_datablock_safe(bdata_mats, dup_mat, do_unlink=True, label="duplicate material"):
                merged_count += 1
        return merged_count

    @classmethod
    def purge_orphan_materials(cls, *, blend_data: BlendData) -> int:
        """Purges zero-user material datablocks from .blend file."""
        if blend_data is None:
            raise DependencyInjectionError("blend_data is required for purge_orphan_materials.")
        bdata_mats = cast("bpy.types.BlendData", blend_data).materials
        if not bdata_mats:
            return 0
        orphans = [m for m in bdata_mats if m.users == 0 and not _is_library_linked(m)]
        purged = 0
        for m in orphans:
            if remove_datablock_safe(bdata_mats, m, do_unlink=True, label="orphan material"):
                purged += 1
        return purged

    @classmethod
    def clean_orphan_shader_nodes(
        cls,
        mat: bpy.types.Material | None = None,
        *,
        blend_data: BlendData,
    ) -> int:
        """Removes disconnected or orphan texture nodes from target material or all scene materials."""
        if blend_data is None:
            raise DependencyInjectionError("blend_data is required for clean_orphan_shader_nodes.")
        if mat is not None:
            return SemanticTextureAuditor.remove_orphan_texture_nodes(mat)
        bdata_mats = cast("bpy.types.BlendData", blend_data).materials
        if not bdata_mats:
            return 0
        return sum(SemanticTextureAuditor.remove_orphan_texture_nodes(m) for m in bdata_mats)

    @staticmethod
    def _clean_unique_material_nodes(
        mesh_objs: list[bpy.types.Object],
        opts: MaterialCleanOptions,
        *,
        blend_filepath: str,
    ) -> tuple[int, int]:
        repaired_textures = 0
        orphan_nodes = 0
        seen_materials: set[bpy.types.Material] = set()
        for obj in mesh_objs:
            if not obj or obj.material_slots is None:
                continue
            for slot in obj.material_slots:
                mat = slot.material
                if not mat or mat in seen_materials:
                    continue
                seen_materials.add(mat)
                if opts.repair_missing_textures:
                    repaired_textures += SemanticTextureAuditor.repair_missing_textures_in_material(
                        mat, blend_filepath=blend_filepath
                    )
                if opts.remove_orphan_nodes:
                    orphan_nodes += SemanticTextureAuditor.remove_orphan_texture_nodes(mat)
        return repaired_textures, orphan_nodes

    @classmethod
    def clean_materials_full(
        cls,
        mesh_objs: list[bpy.types.Object],
        options: MaterialCleanOptions | None = None,
        *,
        blend_data: BlendData,
    ) -> dict[str, int]:
        """Executes unified material cleanup pipeline across selected mesh objects."""
        if blend_data is None:
            raise DependencyInjectionError("blend_data is required for clean_materials_full.")
        opts = options or MaterialCleanOptions()
        try:
            blend_fp = str(cast(_BlendDataWithFilepathProto, blend_data).filepath or "")
        except AttributeError:
            blend_fp = ""

        repaired_textures, orphan_nodes = cls._clean_unique_material_nodes(mesh_objs, opts, blend_filepath=blend_fp)

        merged_datablocks = (
            cls.merge_duplicate_materials_scene(blend_data=blend_data) if opts.merge_duplicate_datablocks else 0
        )

        consolidated_slots = 0
        if opts.enable_micro_consolidation:
            for obj in mesh_objs:
                res = cls.consolidate_micro_materials(obj, area_threshold_pct=opts.micro_area_pct)
                consolidated_slots += res.get("consolidated_slots", 0)

        slots_removed = 0
        faces_remapped = 0
        for obj in mesh_objs:
            res = HeadlessSlotCompactor.compact_slots(
                obj, purge_empty=opts.purge_unused_slots, deduplicate_identical=opts.deduplicate_slots
            )
            slots_removed += res.get("slots_removed", 0)
            faces_remapped += res.get("faces_remapped", 0)

        purged_orphans = cls.purge_orphan_materials(blend_data=blend_data) if opts.purge_orphans_blendfile else 0
        return {
            "slots_removed": slots_removed,
            "faces_remapped": faces_remapped,
            "consolidated_slots": consolidated_slots,
            "repaired_textures": repaired_textures,
            "orphan_nodes_removed": orphan_nodes,
            "merged_datablocks": merged_datablocks,
            "purged_orphans": purged_orphans,
        }
