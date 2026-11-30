"""
HLOD Cluster Merger for OmniMesh.

Merges chunk meshes into unified HLOD parent meshes with seam welding,
material slot unification, and bone-mapped skeletal vertex weight consolidation.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, cast

from .compat import MutableDeformVertProtocol, recenter_pivot_stationary
from .normals import NormalManager

if TYPE_CHECKING:
    import bmesh
    import bpy
    from bpy.types import BlendData
    from mathutils import Matrix, Vector
else:
    try:
        import bmesh
        import bpy
        from mathutils import Matrix, Vector
    except ImportError:
        bpy = None
        bmesh = None
        Matrix = None
        Vector = None
    BlendData = object

logger = logging.getLogger(__name__)


class HLODClusterMerger:
    """Merges chunk meshes into unified HLOD parent meshes with seam welding."""

    @staticmethod
    def _build_chunk_palettes(
        valid_chunks: list[bpy.types.Object],
    ) -> tuple[list[bpy.types.Material], list[str]]:
        """Builds consolidated material and vertex group palettes across chunk meshes."""
        master_materials: list[bpy.types.Material] = []
        master_vg_names: list[str] = []
        for chunk in valid_chunks:
            chunk_mesh = cast("bpy.types.Mesh", chunk.data)
            for mat in chunk_mesh.materials or ():
                if mat and mat not in master_materials:
                    master_materials.append(mat)
            for vg in chunk.vertex_groups or ():
                if vg.name not in master_vg_names:
                    master_vg_names.append(vg.name)
        return master_materials, master_vg_names

    @staticmethod
    def _copy_chunk_deform_weights(
        vert_map: dict[bmesh.types.BMVert, bmesh.types.BMVert],
        chunk_vg_names: list[str],
        temp_dvert: bmesh.types.BMLayerItem[bmesh.types.BMDeformVert] | None,
        merged_dvert: bmesh.types.BMLayerItem[bmesh.types.BMDeformVert] | None,
        master_vg_names: list[str],
    ) -> None:
        """Transfers and remaps skeletal vertex weights by bone name into merged_bm."""
        if temp_dvert is None or merged_dvert is None or not chunk_vg_names:
            return
        vg_lookup = {name: idx for idx, name in enumerate(master_vg_names)}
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
    ) -> None:
        """Copies faces, material indices, smoothing, and UV coordinates into merged_bm."""
        temp_uv_layers = list(temp_bm.loops.layers.uv.values()) if temp_bm.loops.layers.uv is not None else []
        uv_pairs = [
            (temp_uv, merged_bm.loops.layers.uv.get(temp_uv.name) or merged_bm.loops.layers.uv.new(temp_uv.name))
            for temp_uv in temp_uv_layers
        ]
        for f in temp_bm.faces:
            new_verts = [vert_map[v] for v in f.verts]
            try:
                new_f = merged_bm.faces.new(new_verts)
            except (ValueError, IndexError):
                continue
            new_f.material_index = f.material_index
            new_f.smooth = f.smooth
            for temp_uv, merged_uv in uv_pairs:
                for lp, new_lp in zip(f.loops, new_f.loops, strict=False):
                    new_lp[merged_uv].uv = lp[temp_uv].uv

    @classmethod
    def _append_chunk_into_bmesh(
        cls,
        merged_bm: bmesh.types.BMesh,
        chunk_obj: bpy.types.Object,
        ref_mat_inv: Matrix,
        master_materials: list[bpy.types.Material],
        master_vg_names: list[str],
        merged_dvert: bmesh.types.BMLayerItem[bmesh.types.BMDeformVert] | None,
    ) -> None:
        """Transforms one chunk mesh into reference local space and appends it to merged_bm."""
        chunk_mesh = cast("bpy.types.Mesh", chunk_obj.data)
        temp_bm = bmesh.new()
        try:
            temp_bm.from_mesh(chunk_mesh)
            temp_bm.transform(ref_mat_inv @ chunk_obj.matrix_world)

            slot_map = {
                old_idx: (master_materials.index(mat) if mat in master_materials else 0)
                for old_idx, mat in enumerate(list(chunk_mesh.materials))
            }
            for f in temp_bm.faces:
                f.material_index = slot_map.get(f.material_index, 0)

            vert_map = {v: merged_bm.verts.new((v.co.x, v.co.y, v.co.z)) for v in temp_bm.verts}
            merged_bm.verts.ensure_lookup_table()

            chunk_vg_names = [vg.name for vg in chunk_obj.vertex_groups or ()]
            temp_dvert = temp_bm.verts.layers.deform.active if temp_bm.verts.layers.deform is not None else None
            cls._copy_chunk_deform_weights(vert_map, chunk_vg_names, temp_dvert, merged_dvert, master_vg_names)
            cls._copy_chunk_faces_with_uvs(merged_bm, temp_bm, vert_map)
        finally:
            temp_bm.free()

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
        """
        Combines child chunk objects into a single unified mesh,
        welds seam vertices, consolidates materials, and preserves skeletal vertex groups.
        """
        bdata = blend_data
        if not bpy or not bmesh or not chunk_objs or not bdata or bdata.meshes is None or bdata.objects is None:
            return None

        valid_chunks = [c for c in chunk_objs if c and c.type == "MESH" and c.data is not None]
        if not valid_chunks:
            return None

        master_materials, master_vg_names = cls._build_chunk_palettes(valid_chunks)
        merged_bm = bmesh.new()
        try:
            ref_mat_world = valid_chunks[0].matrix_world.copy()
            try:
                ref_mat_inv = ref_mat_world.inverted()
            except (ValueError, AttributeError, TypeError):
                ref_mat_inv = Matrix.Identity(4) if Matrix is not None else ref_mat_world

            merged_dvert = merged_bm.verts.layers.deform.verify() if master_vg_names else None
            for chunk_obj in valid_chunks:
                cls._append_chunk_into_bmesh(
                    merged_bm,
                    chunk_obj,
                    ref_mat_inv,
                    master_materials,
                    master_vg_names,
                    merged_dvert,
                )

            merged_bm.verts.ensure_lookup_table()
            merged_bm.edges.ensure_lookup_table()
            merged_bm.faces.ensure_lookup_table()
            bmesh.ops.remove_doubles(merged_bm, verts=merged_bm.verts[:], dist=max(1e-5, weld_dist))

            hlod_mesh = bdata.meshes.new(name=f"{hlod_name}_Mesh")
            merged_bm.to_mesh(hlod_mesh)
            hlod_mesh.update()

            hlod_obj = bdata.objects.new(name=hlod_name, object_data=hlod_mesh)
            hlod_obj.matrix_world = ref_mat_world

            for vg_name in master_vg_names:
                hlod_obj.vertex_groups.new(name=vg_name)
            for mat in master_materials:
                hlod_mesh.materials.append(mat)

            fallback_coll = target_collection or (bdata.scenes[0].collection if bdata.scenes else None)
            dest_coll = (
                target_collection if (target_collection and target_collection.objects is not None) else fallback_coll
            )
            if dest_coll and dest_coll.objects is not None:
                dest_coll.objects.link(hlod_obj)

            NormalManager.ensure_sharp_edge_attribute(hlod_mesh)
            hlod_mesh.update()
            HLODClusterMerger._recenter_pivot_stationary(hlod_obj)
            return hlod_obj
        finally:
            merged_bm.free()

    @staticmethod
    def _recenter_pivot_stationary(obj: bpy.types.Object | None) -> None:
        """Recalculates object origin to its local AABB center while keeping geometry stationary."""
        recenter_pivot_stationary(obj)
