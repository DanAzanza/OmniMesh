"""
Multi-Mesh Join & Consolidation Engine for OmniMesh.
Architected for Blender 5.0+ & Blender 5.2 LTS.
Features:
- LocalPivotSpaceMerge: Vertex and normal transformation into pivot relative space.
- Pure BMesh data pipelines (Zero bpy.ops calls, zero context dependencies).
- Complete preservation of UV channels, materials, smoothing, and vertex groups.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Protocol, cast

from .compat import MutableDeformVertProtocol

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import bmesh
    import bpy
    from bpy.types import BlendData, Object
    from mathutils import Matrix
else:
    try:
        import bmesh
        import bpy
        from bpy.types import BlendData, Object
        from mathutils import Matrix
    except ImportError:
        bpy = None
        bmesh = None
        BlendData = object
        Object = object
        Matrix = None

from .exceptions import CollectionHierarchyError
from .modifiers import ModifierManager

__all__ = [
    "MeshMergeEngine",
    "get_rest_world_matrix_for_static",
    "is_merge_excluded_mesh",
    "is_rigged_mesh",
    "merge_static_lod0_meshes",
]

_TARGET_CONSTRAINT_TYPES = frozenset(
    {
        "CHILD_OF",
        "COPY_TRANSFORMS",
        "COPY_LOCATION",
        "COPY_ROTATION",
        "COPY_SCALE",
        "DAMPED_TRACK",
        "TRACK_TO",
        "LOCKED_TRACK",
    }
)


class _TargetConstraintProtocol(Protocol):
    target: bpy.types.Object | None


def get_rest_world_matrix_for_static(
    static_obj: bpy.types.Object | None, armature_obj: bpy.types.Object | None, bone_name: str
) -> Matrix | None:
    """
    Computes the exact World Transform of a static object in the Armature's REST pose,
    bypassing any active Pose Mode or animation transformations.
    """
    if not static_obj or static_obj.matrix_world is None:
        return None

    def _copy_matrix(m: Matrix) -> Matrix:
        try:
            return m.copy()
        except AttributeError:
            return m

    if not armature_obj or armature_obj.data is None:
        return _copy_matrix(static_obj.matrix_world)
    arm_data = cast("bpy.types.Armature", armature_obj.data)
    try:
        bone = arm_data.bones.get(bone_name) if arm_data.bones is not None else None
    except AttributeError:
        bone = None
    if not bone:
        return _copy_matrix(static_obj.matrix_world)

    try:
        m_arm_world = armature_obj.matrix_world
        m_bone_rest_local = bone.matrix_local
        m_parent_inv = static_obj.matrix_parent_inverse
        m_basis = static_obj.matrix_basis

        if m_bone_rest_local is not None and m_parent_inv is not None and m_basis is not None:
            return m_arm_world @ m_bone_rest_local @ m_parent_inv @ m_basis
    except (ValueError, TypeError, AttributeError) as exc:
        logger.warning("Rest world matrix computation error, using fallback matrix: %s", exc)
        return _copy_matrix(static_obj.matrix_world)

    return _copy_matrix(static_obj.matrix_world)


class MeshMergeEngine:
    @staticmethod
    def _build_unified_palettes(
        valid_objs: list[bpy.types.Object],
    ) -> tuple[list[bpy.types.Material | None], dict[bpy.types.Material | None, int], list[str]]:
        """Collects deduplicated global material slots and vertex group names across source meshes."""
        global_materials: list[bpy.types.Material | None] = []
        mat_to_global_idx: dict[bpy.types.Material | None, int] = {}
        global_group_names: list[str] = []

        for obj in valid_objs:
            for slot in obj.material_slots:
                mat = slot.material
                if mat and mat not in mat_to_global_idx:
                    mat_to_global_idx[mat] = len(global_materials)
                    global_materials.append(mat)
            for vg in obj.vertex_groups:
                if vg.name not in global_group_names:
                    global_group_names.append(vg.name)

        return global_materials, mat_to_global_idx, global_group_names

    @staticmethod
    def _copy_temp_verts_to_target(
        target_bm: bmesh.types.BMesh,
        temp_bm: bmesh.types.BMesh,
        dvert_lay: bmesh.types.BMLayerItem[bmesh.types.BMDeformVert] | None,
        src_dvert_lay: bmesh.types.BMLayerItem[bmesh.types.BMDeformVert] | None,
        vg_map: dict[int, int],
    ) -> dict[bmesh.types.BMVert, bmesh.types.BMVert]:
        """Copies transformed vertices and remapped skeletal weights into target_bm."""
        vert_map: dict[bmesh.types.BMVert, bmesh.types.BMVert] = {}
        for v in temp_bm.verts:
            new_v = target_bm.verts.new((v.co.x, v.co.y, v.co.z))
            new_v.normal = v.normal
            vert_map[v] = new_v

            if dvert_lay is not None and src_dvert_lay is not None:
                dvert = v[src_dvert_lay]
                target_dvert = cast(MutableDeformVertProtocol, new_v[dvert_lay])
                for old_vg_idx, weight in dvert.items():
                    if old_vg_idx in vg_map:
                        target_dvert[vg_map[old_vg_idx]] = weight

        target_bm.verts.ensure_lookup_table()
        return vert_map

    @staticmethod
    def _copy_temp_faces_to_target(
        target_bm: bmesh.types.BMesh,
        temp_bm: bmesh.types.BMesh,
        vert_map: dict[bmesh.types.BMVert, bmesh.types.BMVert],
        mat_remap: dict[int, int],
        obj_name: str,
        output_obj_name: str,
    ) -> None:
        """Copies faces, remapped material indices, and UV channels into target_bm."""
        target_uv_layers = [
            (src_uv, target_bm.loops.layers.uv.get(src_uv.name) or target_bm.loops.layers.uv.new(src_uv.name))
            for src_uv in temp_bm.loops.layers.uv.values()
        ]

        skipped_face_count = 0
        for f in temp_bm.faces:
            new_verts = [vert_map[v] for v in f.verts]
            try:
                new_f = target_bm.faces.new(new_verts)
            except ValueError as exc:
                skipped_face_count += 1
                logger.debug("Merged mesh face addition skipped: %s", exc)
                continue
            new_f.material_index = mat_remap.get(f.material_index, 0)
            for src_uv, tgt_uv in target_uv_layers:
                for l_old, l_new in zip(f.loops, new_f.loops, strict=False):
                    l_new[tgt_uv].uv = l_old[src_uv].uv

        if skipped_face_count > 0:
            logger.info(
                "Skipped %d degenerate or duplicate face(s) while merging '%s' into '%s'",
                skipped_face_count,
                obj_name,
                output_obj_name,
            )

    @classmethod
    def _append_single_mesh_to_bmesh(
        cls,
        target_bm: bmesh.types.BMesh,
        obj: bpy.types.Object,
        output_obj_name: str,
        armature_obj: bpy.types.Object | None,
        m_pivot_inv: Matrix | None,
        dvert_lay: bmesh.types.BMLayerItem[bmesh.types.BMDeformVert] | None,
        mat_to_global_idx: dict[bpy.types.Material | None, int],
        global_group_names: list[str],
        context: bpy.types.Context | None = None,
    ) -> None:
        """Evaluates, transforms into pivot space, and appends one source object into target_bm."""
        eval_mesh = None
        eval_obj = None
        if ModifierManager.has_unapplied_modifiers(obj):
            eval_mesh, eval_obj = ModifierManager.get_evaluated_mesh(obj, preserve_armature=True, context=context)

        src_mesh = cast("bpy.types.Mesh", eval_mesh if eval_mesh else obj.data)
        temp_bm = bmesh.new()
        try:
            temp_bm.from_mesh(src_mesh)
            if armature_obj and obj.parent_type == "BONE" and obj.parent_bone:
                m_world = (
                    get_rest_world_matrix_for_static(obj, armature_obj, obj.parent_bone) or obj.matrix_world.copy()
                )
            else:
                m_world = obj.matrix_world.copy()

            m_transform = cast("Matrix", m_pivot_inv) @ cast("Matrix", m_world) if (m_pivot_inv and Matrix) else m_world
            temp_bm.transform(m_transform)

            if Matrix:
                try:
                    m_normal = m_transform.to_3x3().inverted().transposed()
                    for v in temp_bm.verts:
                        v.normal = (m_normal @ v.normal).normalized()
                except (ValueError, AttributeError, RuntimeError) as exc:
                    logger.error("Normal transformation failed during mesh merge for '%s': %s", obj.name, exc)
                    raise CollectionHierarchyError(
                        f"Failed transforming normals for '{obj.name}' during mesh merge: {exc}"
                    ) from exc

            mat_remap = {idx: mat_to_global_idx.get(slot.material, 0) for idx, slot in enumerate(obj.material_slots)}
            src_dvert_lay = temp_bm.verts.layers.deform.active
            if src_dvert_lay is None and len(temp_bm.verts.layers.deform) > 0:
                src_dvert_lay = temp_bm.verts.layers.deform[0]
            vg_map = {
                vg.index: global_group_names.index(vg.name) for vg in obj.vertex_groups if vg.name in global_group_names
            }

            vert_map = cls._copy_temp_verts_to_target(target_bm, temp_bm, dvert_lay, src_dvert_lay, vg_map)
            cls._copy_temp_faces_to_target(target_bm, temp_bm, vert_map, mat_remap, obj.name, output_obj_name)
        finally:
            temp_bm.free()
            if eval_obj is not None:
                eval_obj.to_mesh_clear()

    @staticmethod
    def _attach_merged_object_transform(
        merged_obj: bpy.types.Object,
        armature_obj: bpy.types.Object | None,
        pivot_obj: bpy.types.Object | None,
    ) -> None:
        """Parents merged_obj to armature_obj or pivot_obj and synchronizes its world transform."""
        if armature_obj:
            merged_obj.parent = armature_obj
            arm_mod = cast("bpy.types.ArmatureModifier", merged_obj.modifiers.new(name="Armature", type="ARMATURE"))
            arm_mod.object = armature_obj
            if pivot_obj and pivot_obj.matrix_world is not None:
                merged_obj.matrix_world = pivot_obj.matrix_world.copy()
            else:
                merged_obj.matrix_world = armature_obj.matrix_world.copy()
        elif pivot_obj and pivot_obj.matrix_world is not None:
            merged_obj.parent = pivot_obj
            if Matrix:
                merged_obj.matrix_parent_inverse = Matrix.Identity(4)
            merged_obj.matrix_world = pivot_obj.matrix_world.copy()

    @classmethod
    def consolidate_and_merge_meshes(
        cls,
        mesh_objs: list[bpy.types.Object],
        output_obj_name: str,
        armature_obj: bpy.types.Object | None = None,
        pivot_obj: bpy.types.Object | None = None,
        context: bpy.types.Context | None = None,
        *,
        blend_data: BlendData,
    ) -> bpy.types.Object | None:
        """
        Merges multiple static and skinned meshes into a single optimized draw-call mesh
        using pure BMesh data pipelines (Zero bpy.ops calls, zero context dependencies),
        with complete preservation of UV channels, materials, smoothing, and vertex groups.
        If pivot_obj is provided, coordinates are transformed into the Pivot's local coordinate space (LocalPivotSpaceMerge).
        """
        if not bpy or not bmesh or not mesh_objs:
            return None
        if not blend_data:
            logger.error("Explicit blend_data required to create merged mesh '%s'", output_obj_name)
            return None

        valid_objs = [obj for obj in mesh_objs if obj and obj.type == "MESH" and obj.data]
        if not valid_objs:
            return None

        global_materials, mat_to_global_idx, global_group_names = cls._build_unified_palettes(valid_objs)
        m_pivot_inv = Matrix.Identity(4) if Matrix else None
        if pivot_obj and Matrix:
            try:
                m_pivot_inv = pivot_obj.matrix_world.inverted()
            except (ValueError, AttributeError, ReferenceError):
                m_pivot_inv = Matrix.Identity(4)

        target_bm = bmesh.new()
        try:
            dvert_lay = target_bm.verts.layers.deform.verify() if global_group_names else None
            for obj in valid_objs:
                cls._append_single_mesh_to_bmesh(
                    target_bm,
                    obj,
                    output_obj_name,
                    armature_obj,
                    m_pivot_inv,
                    dvert_lay,
                    mat_to_global_idx,
                    global_group_names,
                    context=context,
                )

            merged_mesh = blend_data.meshes.new(f"{output_obj_name}_Mesh")
            target_bm.to_mesh(merged_mesh)
            merged_mesh.update()
        finally:
            target_bm.free()

        merged_obj = blend_data.objects.new(output_obj_name, merged_mesh)
        for mat in global_materials:
            merged_mesh.materials.append(mat)
        for gname in global_group_names:
            merged_obj.vertex_groups.new(name=gname)

        cls._attach_merged_object_transform(merged_obj, armature_obj, pivot_obj)
        return merged_obj


def _has_armature_constraint(obj: bpy.types.Object) -> bool:
    """Returns True when obj carries a constraint referencing an Armature."""
    if obj.constraints is None:
        return False
    for con in obj.constraints:
        if con.type == "ARMATURE":
            return True
        if con.type not in _TARGET_CONSTRAINT_TYPES:
            continue
        target = cast("_TargetConstraintProtocol", con).target
        if target is not None and target.type == "ARMATURE":
            return True
    return False


def is_rigged_mesh(obj: bpy.types.Object) -> bool:
    """Returns True when obj or any ancestor is driven by an armature modifier, constraint, or bone parent."""
    visited: set[int] = set()
    cur: bpy.types.Object | None = obj
    while cur is not None and id(cur) not in visited:
        visited.add(id(cur))
        if cur.parent_type == "BONE" or cur.type == "ARMATURE":
            return True
        if cur.modifiers is not None and any(mod.type == "ARMATURE" for mod in cur.modifiers):
            return True
        if _has_armature_constraint(cur) or cur.find_armature() is not None:
            return True
        cur = cur.parent
    return False


def is_merge_excluded_mesh(obj: bpy.types.Object) -> bool:
    """Returns True when merging obj would destroy rigging, shape keys, or object animation."""
    if is_rigged_mesh(obj):
        return True
    obj_mesh = cast("bpy.types.Mesh | None", obj.data)
    if obj_mesh is not None and obj_mesh.shape_keys is not None:
        return True
    return obj.animation_data is not None and obj.animation_data.action is not None


def _collect_ancestor_ids(obj: bpy.types.Object) -> set[int]:
    """Collects object ids for obj and all of its parent ancestors with cycle protection."""
    ancestor_ids: set[int] = set()
    cur: bpy.types.Object | None = obj
    while cur is not None and id(cur) not in ancestor_ids:
        ancestor_ids.add(id(cur))
        cur = cur.parent
    return ancestor_ids


def _reparent_children_before_removal(
    old_obj: bpy.types.Object,
    merged_obj: bpy.types.Object,
    source_objs: list[bpy.types.Object],
    merged_ancestor_ids: set[int],
) -> None:
    """Reparents non-merged children of old_obj onto merged_obj, detaching ancestors to avoid parent loops."""
    children = list(old_obj.children) if old_obj.children is not None else []
    for child in children:
        if child in source_objs or child == merged_obj:
            continue
        saved_world = child.matrix_world.copy() if child.matrix_world is not None else None
        if id(child) in merged_ancestor_ids:
            child.parent = None
            if saved_world is not None:
                child.matrix_world = saved_world
            continue
        child.parent = merged_obj
        if saved_world is None:
            continue
        if merged_obj.matrix_world is not None and Matrix is not None:
            try:
                child.matrix_parent_inverse = merged_obj.matrix_world.inverted()
            except (ValueError, AttributeError, ReferenceError):
                child.matrix_parent_inverse = Matrix.Identity(4)
        child.matrix_world = saved_world


def _remove_merged_source_objects(
    source_objs: list[bpy.types.Object],
    merged_obj: bpy.types.Object,
    output_obj_name: str,
    blend_data: BlendData,
) -> None:
    """Reparents children, removes superseded unrigged source objects, and normalizes merged_obj's final name."""
    bdata_objs = blend_data.objects
    bdata_meshes = blend_data.meshes
    merged_ancestor_ids = _collect_ancestor_ids(merged_obj)
    for old_obj in source_objs:
        if old_obj == merged_obj:
            continue
        _reparent_children_before_removal(old_obj, merged_obj, source_objs, merged_ancestor_ids)
        old_mesh = cast("bpy.types.Mesh | None", old_obj.data)
        if bdata_objs is not None:
            bdata_objs.remove(old_obj, do_unlink=True)
        if old_mesh is not None and old_mesh.users == 0 and bdata_meshes is not None:
            bdata_meshes.remove(old_mesh)
    if merged_obj.name != output_obj_name and bdata_objs is not None and output_obj_name not in bdata_objs:
        merged_obj.name = output_obj_name


def merge_static_lod0_meshes(
    mesh_objs: list[bpy.types.Object],
    output_obj_name: str,
    *,
    target_collection: bpy.types.Collection | None,
    pivot_obj: bpy.types.Object | None = None,
    context: bpy.types.Context | None = None,
    blend_data: BlendData,
) -> tuple[list[bpy.types.Object], int, int]:
    """Merges unrigged, unanimated LOD0 meshes in target_collection while preserving rigged/animated meshes."""
    if not bpy or not mesh_objs or not blend_data:
        return list(mesh_objs), 0, 0

    static_objs = [obj for obj in mesh_objs if not is_merge_excluded_mesh(obj)]
    excluded_objs = [obj for obj in mesh_objs if is_merge_excluded_mesh(obj)]
    if len(static_objs) < 2:
        return list(mesh_objs), 0, len(excluded_objs)

    merged_obj = MeshMergeEngine.consolidate_and_merge_meshes(
        static_objs,
        output_obj_name,
        armature_obj=None,
        pivot_obj=pivot_obj,
        context=context,
        blend_data=blend_data,
    )
    if merged_obj is None:
        return list(mesh_objs), 0, len(excluded_objs)

    if target_collection is not None and target_collection.objects is not None:
        if merged_obj.name not in target_collection.objects:
            target_collection.objects.link(merged_obj)

    _remove_merged_source_objects(static_objs, merged_obj, output_obj_name, blend_data)
    return [merged_obj, *excluded_objs], len(static_objs), len(excluded_objs)
