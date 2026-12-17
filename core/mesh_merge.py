"""
Multi-Mesh Join & Consolidation Engine for OmniMesh.
Architected for Blender 5.0+ & Blender 5.2 LTS.
Features:
- LocalPivotSpaceMerge: Vertex and normal transformation into pivot relative space.
- Pure BMesh data pipelines (Zero bpy.ops calls, zero context dependencies).
- Complete preservation of UV channels, materials, smoothing, and vertex groups.
"""

from __future__ import annotations

from collections.abc import Sequence
import logging
from typing import TYPE_CHECKING, Protocol, cast

from .compat import Matrix, MutableDeformVertProtocol, invert_matrix_or_none, safe_free_bmesh
from .exceptions import CollectionHierarchyError, DependencyInjectionError
from .modifiers import ModifierManager
from .normals import NormalManager

logger = logging.getLogger(__name__)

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


def _copy_matrix(m: Matrix) -> Matrix:
    """Returns a detached copy when supported by the matrix object."""
    try:
        return m.copy()
    except AttributeError:
        return m


def _object_has_animation(obj: bpy.types.Object) -> bool:
    """Returns True when an object carries an action, non-empty NLA tracks, or drivers."""
    anim = obj.animation_data
    if anim is None:
        return False
    if anim.action is not None:
        return True
    if anim.nla_tracks is not None and len(anim.nla_tracks) > 0:
        return True
    return anim.drivers is not None and len(anim.drivers) > 0


def _transform_bmesh_and_normals(
    temp_bm: bmesh.types.BMesh,
    m_transform: Matrix,
    obj_name: str,
) -> None:
    """Transforms temp_bm geometry, fixes winding on negative-determinant scales, and transforms vertex normals."""
    temp_bm.transform(m_transform)
    if m_transform.determinant() < 0 and temp_bm.faces and bmesh is not None:
        bmesh.ops.reverse_faces(temp_bm, faces=temp_bm.faces[:])
        temp_bm.normal_update()

    try:
        m_normal = m_transform.to_3x3().inverted().transposed()
        for v in temp_bm.verts:
            transformed = m_normal @ v.normal
            v.normal = transformed.normalized() if transformed.length > 1e-8 else v.normal
    except (ValueError, AttributeError, RuntimeError) as exc:
        raise CollectionHierarchyError(
            f"Failed transforming normals for '{obj_name}' during mesh merge: {exc}. "
            "Verify object scale is non-zero and transform matrix is invertible."
        ) from exc


def get_rest_world_matrix_for_static(
    static_obj: bpy.types.Object | None,
    armature_obj: bpy.types.Object | None,
    bone_name: str,
) -> Matrix | None:
    """Computes the exact World Transform of a bone-parented object in the Armature's REST pose."""
    if not static_obj or static_obj.matrix_world is None:
        return None
    if not armature_obj or armature_obj.data is None:
        return _copy_matrix(static_obj.matrix_world)

    arm_data = cast("bpy.types.Armature", armature_obj.data)
    bone = arm_data.bones.get(bone_name) if arm_data.bones is not None else None
    if bone is None:
        return _copy_matrix(static_obj.matrix_world)

    try:
        m_arm_world = armature_obj.matrix_world
        m_bone_rest_local = bone.matrix_local
        m_parent_inv = static_obj.matrix_parent_inverse
        m_basis = static_obj.matrix_basis
        if m_bone_rest_local is None or m_parent_inv is None or m_basis is None:
            return _copy_matrix(static_obj.matrix_world)

        m_bone_eff = m_bone_rest_local
        if not bone.use_relative_parent and abs(float(bone.length)) > 1e-8 and Matrix is not None:
            m_bone_eff = m_bone_rest_local @ Matrix.Translation((0.0, float(bone.length), 0.0))

        return cast("Matrix", cast("object", m_arm_world) @ m_bone_eff @ m_parent_inv @ m_basis)
    except (ValueError, TypeError, AttributeError) as exc:
        logger.warning("Rest world matrix computation error, using fallback matrix: %s", exc)
        return _copy_matrix(static_obj.matrix_world)


class MeshMergeEngine:
    @staticmethod
    def _build_unified_palettes(
        valid_objs: list[bpy.types.Object],
    ) -> tuple[
        list[bpy.types.Material | None],
        dict[bpy.types.Material | None, int],
        list[str],
        dict[str, int],
    ]:
        """Collects deduplicated global material slots and vertex group names with O(1) index maps."""
        global_materials: list[bpy.types.Material | None] = []
        mat_to_global_idx: dict[bpy.types.Material | None, int] = {}
        global_group_names: list[str] = []
        vg_to_global_idx: dict[str, int] = {}

        for obj in valid_objs:
            for slot in obj.material_slots or ():
                mat = slot.material
                if mat and mat not in mat_to_global_idx:
                    mat_to_global_idx[mat] = len(global_materials)
                    global_materials.append(mat)
            for vg in obj.vertex_groups or ():
                if vg.name not in vg_to_global_idx:
                    vg_to_global_idx[vg.name] = len(global_group_names)
                    global_group_names.append(vg.name)

        return global_materials, mat_to_global_idx, global_group_names, vg_to_global_idx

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
            if dvert_lay is None or src_dvert_lay is None:
                continue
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
        """Copies faces, remapped material indices, smoothing, and UV channels into target_bm."""
        uv_layer_colls = (
            temp_bm.loops.layers.uv.values()
            if temp_bm.loops is not None and temp_bm.loops.layers is not None and temp_bm.loops.layers.uv is not None
            else ()
        )
        target_uv_layers = [
            (src_uv, target_bm.loops.layers.uv.get(src_uv.name) or target_bm.loops.layers.uv.new(src_uv.name))
            for src_uv in uv_layer_colls
        ]

        skipped_face_count = 0
        for f in temp_bm.faces:
            try:
                new_f = target_bm.faces.new([vert_map[v] for v in f.verts])
            except ValueError as exc:
                skipped_face_count += 1
                logger.debug("Merged mesh face addition skipped: %s", exc)
                continue
            new_f.material_index = mat_remap.get(f.material_index, 0)
            new_f.smooth = f.smooth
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
        m_ref_inv: Matrix | None,
        dvert_lay: bmesh.types.BMLayerItem[bmesh.types.BMDeformVert] | None,
        mat_to_global_idx: dict[bpy.types.Material | None, int],
        vg_to_global_idx: dict[str, int],
        context: bpy.types.Context | None = None,
    ) -> None:
        """Evaluates, transforms into reference local space, and appends one source object into target_bm."""
        if bmesh is None:
            return
        eval_obj: bpy.types.Object | None = None
        temp_bm: bmesh.types.BMesh | None = None
        try:
            eval_mesh = None
            if ModifierManager.has_unapplied_modifiers(obj):
                eval_mesh, eval_obj = ModifierManager.get_evaluated_mesh(obj, preserve_armature=True, context=context)

            src_mesh = cast("bpy.types.Mesh", eval_mesh if eval_mesh else obj.data)
            temp_bm = bmesh.new()
            temp_bm.from_mesh(src_mesh)

            if armature_obj is not None and obj.parent_type == "BONE" and obj.parent_bone:
                m_world = (
                    get_rest_world_matrix_for_static(obj, armature_obj, obj.parent_bone) or obj.matrix_world.copy()
                )
            else:
                m_world = obj.matrix_world.copy()

            m_transform = cast("Matrix", m_ref_inv) @ cast("Matrix", m_world) if m_ref_inv is not None else m_world
            _transform_bmesh_and_normals(temp_bm, cast("Matrix", m_transform), obj.name)

            mat_remap = {
                idx: mat_to_global_idx.get(slot.material, 0) for idx, slot in enumerate(obj.material_slots or ())
            }
            deform_layers = temp_bm.verts.layers.deform if temp_bm.verts.layers is not None else None
            src_dvert_lay = None
            if deform_layers is not None:
                src_dvert_lay = deform_layers.active or (deform_layers[0] if len(deform_layers) > 0 else None)
            vg_map = {
                vg.index: vg_to_global_idx[vg.name] for vg in obj.vertex_groups or () if vg.name in vg_to_global_idx
            }

            vert_map = cls._copy_temp_verts_to_target(target_bm, temp_bm, dvert_lay, src_dvert_lay, vg_map)
            cls._copy_temp_faces_to_target(target_bm, temp_bm, vert_map, mat_remap, obj.name, output_obj_name)
        finally:
            safe_free_bmesh(temp_bm)
            if eval_obj is not None:
                eval_obj.to_mesh_clear()

    @staticmethod
    def _attach_merged_object_transform(
        merged_obj: bpy.types.Object,
        armature_obj: bpy.types.Object | None,
        pivot_obj: bpy.types.Object | None,
    ) -> None:
        """Parents merged_obj to armature_obj/pivot_obj without double-transforming vertex coordinates."""
        if armature_obj is not None:
            merged_obj.parent = armature_obj
            arm_mod = cast("bpy.types.ArmatureModifier", merged_obj.modifiers.new(name="Armature", type="ARMATURE"))
            arm_mod.object = armature_obj
            if pivot_obj is not None and pivot_obj.matrix_world is not None:
                inv_arm = invert_matrix_or_none(armature_obj.matrix_world)
                if inv_arm is not None:
                    merged_obj.matrix_parent_inverse = inv_arm
                merged_obj.matrix_world = pivot_obj.matrix_world.copy()
                return
            merged_obj.matrix_parent_inverse = Matrix.Identity(4)
            merged_obj.matrix_basis = Matrix.Identity(4)
            if armature_obj.matrix_world is not None:
                merged_obj.matrix_world = armature_obj.matrix_world.copy()
            return

        if pivot_obj is not None and pivot_obj.matrix_world is not None:
            merged_obj.parent = pivot_obj
            merged_obj.matrix_parent_inverse = Matrix.Identity(4)
            merged_obj.matrix_basis = Matrix.Identity(4)
            merged_obj.matrix_world = pivot_obj.matrix_world.copy()

    @staticmethod
    def _create_merged_mesh_object(
        target_bm: bmesh.types.BMesh,
        output_obj_name: str,
        global_materials: Sequence[bpy.types.Material | None],
        global_group_names: list[str],
        blend_data: BlendData,
    ) -> bpy.types.Object:
        """Instantiates the merged Mesh datablock and Object with materials and vertex groups."""
        merged_mesh = blend_data.meshes.new(f"{output_obj_name}_Mesh")
        target_bm.to_mesh(merged_mesh)
        NormalManager.ensure_sharp_edge_attribute(merged_mesh)
        merged_mesh.update()

        merged_obj = blend_data.objects.new(output_obj_name, merged_mesh)
        for mat in global_materials:
            merged_mesh.materials.append(mat)
        for gname in global_group_names:
            merged_obj.vertex_groups.new(name=gname)
        return merged_obj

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
        """Merges multiple static and skinned meshes into one consolidated mesh in reference local space."""
        if blend_data is None:
            raise DependencyInjectionError(
                "blend_data must be provided explicitly to MeshMergeEngine.consolidate_and_merge_meshes."
            )
        if not bpy or not bmesh or not mesh_objs or blend_data.meshes is None or blend_data.objects is None:
            return None

        valid_objs = [obj for obj in mesh_objs if obj is not None and obj.type == "MESH" and obj.data is not None]
        if not valid_objs:
            return None

        ref_obj = pivot_obj if pivot_obj is not None else armature_obj
        m_ref_inv = invert_matrix_or_none(ref_obj.matrix_world) if ref_obj is not None else None
        if ref_obj is not None and m_ref_inv is None:
            raise CollectionHierarchyError(
                f"Singular world matrix on reference object '{ref_obj.name}' prevents space-preserving merge."
            )

        global_materials, mat_to_global_idx, global_group_names, vg_to_global_idx = cls._build_unified_palettes(
            valid_objs
        )
        target_bm = bmesh.new()
        try:
            dvert_lay = target_bm.verts.layers.deform.verify() if global_group_names else None
            for obj in valid_objs:
                cls._append_single_mesh_to_bmesh(
                    target_bm,
                    obj,
                    output_obj_name,
                    armature_obj,
                    m_ref_inv,
                    dvert_lay,
                    mat_to_global_idx,
                    vg_to_global_idx,
                    context=context,
                )
            if len(target_bm.verts) == 0:
                return None
            merged_obj = cls._create_merged_mesh_object(
                target_bm, output_obj_name, global_materials, global_group_names, blend_data
            )
        finally:
            safe_free_bmesh(target_bm)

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
    """Returns True when merging obj would destroy rigging, shape keys, colliders/impostors, or animations."""
    if obj.type != "MESH" or obj.data is None:
        return True
    if obj.get("_is_collider", False) or obj.get("_is_impostor", False):
        return True
    if is_rigged_mesh(obj):
        return True
    obj_mesh = cast("bpy.types.Mesh | None", obj.data)
    if obj_mesh is not None and obj_mesh.shape_keys is not None:
        return True

    visited: set[int] = set()
    cur: bpy.types.Object | None = obj
    while cur is not None and id(cur) not in visited:
        visited.add(id(cur))
        if _object_has_animation(cur):
            return True
        cur = cur.parent
    return False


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
    source_ids: set[int],
    merged_ancestor_ids: set[int],
) -> None:
    """Reparents non-merged children of old_obj onto merged_obj, detaching ancestors to avoid parent loops."""
    children = list(old_obj.children) if old_obj.children is not None else []
    for child in children:
        if id(child) in source_ids or child == merged_obj:
            continue
        saved_world = child.matrix_world.copy() if child.matrix_world is not None else None
        if id(child) in merged_ancestor_ids:
            child.parent = None
            if saved_world is not None:
                child.matrix_world = saved_world
            continue
        child.parent = merged_obj
        child.parent_type = "OBJECT"
        if saved_world is None:
            continue
        inv_merged = invert_matrix_or_none(merged_obj.matrix_world) if merged_obj.matrix_world is not None else None
        if inv_merged is not None:
            child.matrix_parent_inverse = inv_merged
        elif Matrix is not None:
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
    source_ids = {id(obj) for obj in source_objs}
    merged_ancestor_ids = _collect_ancestor_ids(merged_obj)
    for old_obj in source_objs:
        if old_obj == merged_obj:
            continue
        _reparent_children_before_removal(old_obj, merged_obj, source_ids, merged_ancestor_ids)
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
    """Merges unrigged, unanimated LOD0 MESH objects while preserving non-mesh/rigged/animated objects."""
    if blend_data is None:
        raise DependencyInjectionError("blend_data must be provided explicitly to merge_static_lod0_meshes.")
    if not bpy or not mesh_objs:
        return list(mesh_objs), 0, 0

    static_objs = [
        obj
        for obj in mesh_objs
        if obj is not None and obj.type == "MESH" and obj.data is not None and not is_merge_excluded_mesh(obj)
    ]
    static_set = {id(obj) for obj in static_objs}
    excluded_objs = [obj for obj in mesh_objs if id(obj) not in static_set]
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
