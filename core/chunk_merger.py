"""
HLOD Cluster Merger for OmniMesh.

Merges chunk meshes into unified HLOD parent meshes with seam welding,
material slot unification, and bone-mapped skeletal vertex weight consolidation.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, cast

from .chunking import SEAM_GROUP_NAME
from .compat import (
    Matrix,
    MutableDeformVertProtocol,
    invert_matrix_or_none,
    recenter_pivot_stationary,
    safe_free_bmesh,
)
from .exceptions import DependencyInjectionError, TopologyError
from .normals import NormalManager

if TYPE_CHECKING:
    import bmesh
    import bpy
    from bpy.types import BlendData
else:
    try:
        import bmesh
        import bpy
        from bpy.types import BlendData
    except ImportError:
        bpy = None
        bmesh = None
    BlendData = object

logger = logging.getLogger(__name__)


def _prune_interior_seam_weights(
    merged_bm: bmesh.types.BMesh,
    merged_dvert: bmesh.types.BMLayerItem[bmesh.types.BMDeformVert] | None,
    master_vg_names: list[str],
) -> None:
    """Clears SEAM_LOCKED deform weights from vertices whose surrounding edges are no longer boundaries."""
    if merged_dvert is None or SEAM_GROUP_NAME not in master_vg_names:
        return
    seam_idx = master_vg_names.index(SEAM_GROUP_NAME)
    for v in merged_bm.verts:
        if not v.is_valid:
            continue
        if any(e.is_boundary for e in v.link_edges):
            continue
        dvert = cast(MutableDeformVertProtocol, v[merged_dvert])
        if seam_idx in cast(dict[int, float], dvert):
            del cast(dict[int, float], dvert)[seam_idx]


class HLODClusterMerger:
    """Merges chunk meshes into unified HLOD parent meshes with seam welding."""

    @staticmethod
    def _build_chunk_palettes(
        valid_chunks: list[bpy.types.Object],
    ) -> tuple[list[bpy.types.Material], dict[bpy.types.Material, int], list[str]]:
        """Builds consolidated material and vertex group palettes across chunk meshes."""
        master_materials: list[bpy.types.Material] = []
        mat_to_idx: dict[bpy.types.Material, int] = {}
        master_vg_names: list[str] = []
        vg_seen: set[str] = set()
        for chunk in valid_chunks:
            chunk_mesh = cast("bpy.types.Mesh", chunk.data)
            for mat in chunk_mesh.materials or ():
                if mat and mat not in mat_to_idx:
                    mat_to_idx[mat] = len(master_materials)
                    master_materials.append(mat)
            for vg in chunk.vertex_groups or ():
                if vg.name not in vg_seen:
                    vg_seen.add(vg.name)
                    master_vg_names.append(vg.name)
        return master_materials, mat_to_idx, master_vg_names

    @staticmethod
    def _copy_chunk_deform_weights(
        vert_map: dict[bmesh.types.BMVert, bmesh.types.BMVert],
        chunk_vg_names: list[str],
        temp_dvert: bmesh.types.BMLayerItem[bmesh.types.BMDeformVert] | None,
        merged_dvert: bmesh.types.BMLayerItem[bmesh.types.BMDeformVert] | None,
        vg_lookup: dict[str, int],
    ) -> None:
        """Transfers and remaps skeletal vertex weights by bone name into merged_bm."""
        if temp_dvert is None or merged_dvert is None or not chunk_vg_names:
            return
        for v, new_v in vert_map.items():
            w_dict = v[temp_dvert]
            target_dvert = cast(MutableDeformVertProtocol, new_v[merged_dvert])
            for local_vg_idx, weight in w_dict.items():
                if not (0 <= local_vg_idx < len(chunk_vg_names)):
                    continue
                target_vg_idx = vg_lookup.get(chunk_vg_names[local_vg_idx])
                if target_vg_idx is not None:
                    target_dvert[target_vg_idx] = weight

    @staticmethod
    def _copy_chunk_faces_with_uvs(
        merged_bm: bmesh.types.BMesh,
        temp_bm: bmesh.types.BMesh,
        vert_map: dict[bmesh.types.BMVert, bmesh.types.BMVert],
        chunk_name: str,
    ) -> None:
        """Copies faces, material indices, smoothing, and UV coordinates into merged_bm."""
        temp_uv_layers = (
            list(temp_bm.loops.layers.uv.values())
            if temp_bm.loops is not None and temp_bm.loops.layers is not None and temp_bm.loops.layers.uv is not None
            else []
        )
        uv_pairs = [
            (temp_uv, merged_bm.loops.layers.uv.get(temp_uv.name) or merged_bm.loops.layers.uv.new(temp_uv.name))
            for temp_uv in temp_uv_layers
        ]
        skipped = 0
        for f in temp_bm.faces:
            try:
                new_f = merged_bm.faces.new([vert_map[v] for v in f.verts])
            except (ValueError, IndexError):
                skipped += 1
                continue
            new_f.material_index = f.material_index
            new_f.smooth = f.smooth
            for temp_uv, merged_uv in uv_pairs:
                for lp, new_lp in zip(f.loops, new_f.loops, strict=False):
                    new_lp[merged_uv].uv = lp[temp_uv].uv
        if skipped > 0:
            logger.debug("Skipped %d duplicate/degenerate face(s) while merging chunk '%s'", skipped, chunk_name)

    @classmethod
    def _append_chunk_into_bmesh(
        cls,
        merged_bm: bmesh.types.BMesh,
        chunk_obj: bpy.types.Object,
        ref_mat_inv: Matrix,
        mat_to_idx: dict[bpy.types.Material, int],
        vg_lookup: dict[str, int],
        merged_dvert: bmesh.types.BMLayerItem[bmesh.types.BMDeformVert] | None,
    ) -> None:
        """Transforms one chunk mesh into reference local space and appends it to merged_bm."""
        chunk_mesh = cast("bpy.types.Mesh", chunk_obj.data)
        temp_bm = bmesh.new()
        try:
            temp_bm.from_mesh(chunk_mesh)
            m_rel = ref_mat_inv @ chunk_obj.matrix_world
            temp_bm.transform(m_rel)
            if m_rel.determinant() < 0 and temp_bm.faces:
                bmesh.ops.reverse_faces(temp_bm, faces=temp_bm.faces[:])
                temp_bm.normal_update()

            slot_map = {
                old_idx: mat_to_idx.get(mat, 0) if mat is not None else 0
                for old_idx, mat in enumerate(list(chunk_mesh.materials or ()))
            }
            for f in temp_bm.faces:
                f.material_index = slot_map.get(f.material_index, 0)

            vert_map = {v: merged_bm.verts.new((v.co.x, v.co.y, v.co.z)) for v in temp_bm.verts}
            merged_bm.verts.ensure_lookup_table()

            chunk_vg_names = [vg.name for vg in chunk_obj.vertex_groups or ()]
            deform_layers = temp_bm.verts.layers.deform if temp_bm.verts.layers is not None else None
            temp_dvert = None
            if deform_layers is not None:
                temp_dvert = deform_layers.active or (deform_layers[0] if len(deform_layers) > 0 else None)
            cls._copy_chunk_deform_weights(vert_map, chunk_vg_names, temp_dvert, merged_dvert, vg_lookup)
            cls._copy_chunk_faces_with_uvs(merged_bm, temp_bm, vert_map, chunk_obj.name)
        finally:
            safe_free_bmesh(temp_bm)

    @staticmethod
    def _finalize_hlod_object(
        merged_bm: bmesh.types.BMesh,
        hlod_name: str,
        ref_mat_world: Matrix,
        master_materials: list[bpy.types.Material],
        master_vg_names: list[str],
        target_collection: bpy.types.Collection | None,
        blend_data: BlendData,
    ) -> bpy.types.Object | None:
        """Creates the final HLOD Mesh & Object, assigns slots/groups, links collection, and recenters pivot."""
        bdata_meshes = blend_data.meshes
        bdata_objs = blend_data.objects
        bdata_scenes = blend_data.scenes
        if bdata_meshes is None or bdata_objs is None or len(merged_bm.verts) == 0:
            return None

        hlod_mesh = bdata_meshes.new(name=f"{hlod_name}_Mesh")
        merged_bm.to_mesh(hlod_mesh)
        hlod_mesh.update()

        hlod_obj = bdata_objs.new(name=hlod_name, object_data=hlod_mesh)
        if hlod_obj is None:
            return None
        hlod_obj.matrix_world = ref_mat_world

        for vg_name in master_vg_names:
            hlod_obj.vertex_groups.new(name=vg_name)
        for mat in master_materials:
            hlod_mesh.materials.append(mat)

        dest_coll = (
            target_collection
            if (target_collection is not None and target_collection.objects is not None)
            else (bdata_scenes[0].collection if bdata_scenes else None)
        )
        if dest_coll is not None and dest_coll.objects is not None:
            dest_coll.objects.link(hlod_obj)

        NormalManager.ensure_sharp_edge_attribute(hlod_mesh)
        hlod_mesh.update()
        recenter_pivot_stationary(hlod_obj)
        return hlod_obj

    @classmethod
    def merge_chunks_for_hlod(
        cls,
        chunk_objs: list[bpy.types.Object],
        hlod_name: str,
        target_collection: bpy.types.Collection | None,
        weld_dist: float = 0.002,
        *,
        blend_data: BlendData,
    ) -> bpy.types.Object | None:
        """Combines child chunks into one unified mesh, welds seams, unlocks interior vertices, and consolidates."""
        if blend_data is None:
            raise DependencyInjectionError(
                "blend_data must be provided explicitly to HLODClusterMerger.merge_chunks_for_hlod."
            )
        if not bpy or not bmesh or not chunk_objs or blend_data.meshes is None or blend_data.objects is None:
            return None

        valid_chunks = [c for c in chunk_objs if c is not None and c.type == "MESH" and c.data is not None]
        if not valid_chunks:
            return None

        ref_mat_world = valid_chunks[0].matrix_world.copy()
        ref_mat_inv = invert_matrix_or_none(ref_mat_world)
        if ref_mat_inv is None:
            raise TopologyError(
                f"Singular world matrix on chunk '{valid_chunks[0].name}' prevents HLOD cluster merging."
            )

        master_materials, mat_to_idx, master_vg_names = cls._build_chunk_palettes(valid_chunks)
        vg_lookup = {name: idx for idx, name in enumerate(master_vg_names)}
        merged_bm = bmesh.new()
        try:
            merged_dvert = merged_bm.verts.layers.deform.verify() if master_vg_names else None
            for chunk_obj in valid_chunks:
                cls._append_chunk_into_bmesh(
                    merged_bm,
                    chunk_obj,
                    cast("Matrix", ref_mat_inv),
                    mat_to_idx,
                    vg_lookup,
                    merged_dvert,
                )

            merged_bm.verts.ensure_lookup_table()
            merged_bm.edges.ensure_lookup_table()
            merged_bm.faces.ensure_lookup_table()
            bmesh.ops.remove_doubles(merged_bm, verts=merged_bm.verts[:], dist=max(1e-5, weld_dist))
            _prune_interior_seam_weights(merged_bm, merged_dvert, master_vg_names)

            return cls._finalize_hlod_object(
                merged_bm,
                hlod_name,
                cast("Matrix", ref_mat_world),
                master_materials,
                master_vg_names,
                target_collection,
                blend_data,
            )
        finally:
            safe_free_bmesh(merged_bm)
