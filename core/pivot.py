"""
OmniMesh Pivot & Socket Preservation Engine.
Architected for Blender 5.0+ & Blender 5.2 LTS.
Features:
- Pivot empty detection (Pivot, Root, Origin, is_pivot tag).
- Sockets and accessory mount points identifier (SOCKET_*, SOCK_*, MOUNT_*, ATTACH_*).
- LocalPivotSpaceMerge: Vertex and Normal transformation into Pivot coordinate space.
- Non-destructive socket and accessory reparenting.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, cast

from .compat import invert_matrix_or_none, run_cleanup_step
from .exceptions import DependencyInjectionError

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import bpy
    from bpy.types import BlendData
    from mathutils import Matrix, Vector
else:
    try:
        import bpy
        from mathutils import Matrix, Vector
    except ImportError:
        bpy = None
        Matrix = None
        Vector = None
    BlendData = object


class PivotPreservationEngine:
    """
    Detects and preserves Pivot/Root empties and accessory attachment sockets across LOD tiers.
    """

    PIVOT_TAGS = {"PIVOT", "ROOT", "ORIGIN"}
    SOCKET_PREFIXES = ("SOCKET_", "SOCK_", "MOUNT_", "ATTACH_")

    @classmethod
    def _classify_empty_object(cls, obj: bpy.types.Object) -> str | None:
        """Returns ``'PIVOT'``, ``'SOCKET'``, or ``None`` for an EMPTY object."""
        name_upper = obj.name.upper()
        has_pivot_prop = bool(obj.get("is_pivot", False) or obj.get("_is_pivot", False))
        if any(tag in name_upper for tag in cls.PIVOT_TAGS) or has_pivot_prop:
            return "PIVOT"
        has_socket_prop = bool(obj.get("is_socket", False))
        if name_upper.startswith(cls.SOCKET_PREFIXES) or has_socket_prop:
            return "SOCKET"
        return None

    @classmethod
    def identify_pivots_and_sockets(
        cls, collection: bpy.types.Collection | None
    ) -> tuple[
        bpy.types.Object | None,
        list[bpy.types.Object],
        list[bpy.types.Object],
        list[bpy.types.Object],
    ]:
        """Scans collection returning (pivot_empty, sockets, meshes, armatures)."""
        if not collection:
            return None, [], [], []

        pivot_obj: bpy.types.Object | None = None
        sockets: list[bpy.types.Object] = []
        meshes: list[bpy.types.Object] = []
        armatures: list[bpy.types.Object] = []
        all_objs = list(collection.all_objects)

        for obj in all_objs:
            if not obj:
                continue
            if obj.type == "EMPTY":
                role = cls._classify_empty_object(obj)
                if role == "PIVOT" and pivot_obj is None:
                    pivot_obj = obj
                elif role == "SOCKET":
                    sockets.append(obj)
            elif obj.type == "MESH":
                if not obj.get("_is_collider", False) and not obj.name.upper().startswith("UCX_"):
                    meshes.append(obj)
            elif obj.type == "ARMATURE":
                armatures.append(obj)

        if not pivot_obj and meshes:
            pivot_obj = cls._find_common_in_collection_pivot(meshes, set(all_objs), set(sockets))
        return pivot_obj, sockets, meshes, armatures

    @classmethod
    def _find_common_in_collection_pivot(
        cls,
        meshes: list[bpy.types.Object],
        coll_obj_set: set[bpy.types.Object],
        socket_set: set[bpy.types.Object],
    ) -> bpy.types.Object | None:
        """Returns a single in-collection root empty parenting all meshes, or None."""
        common_root: bpy.types.Object | None = None
        for mesh_obj in meshes:
            cur = mesh_obj.parent
            top: bpy.types.Object | None = None
            visited: set[int] = set()
            while cur is not None and cur in coll_obj_set and id(cur) not in visited:
                visited.add(id(cur))
                top = cur
                cur = cur.parent
            if top is None or top.type != "EMPTY" or top.parent is not None or top in socket_set:
                return None
            if common_root is None:
                common_root = top
            elif top != common_root:
                return None
        return common_root

    @classmethod
    def get_relative_matrix(
        cls, obj: bpy.types.Object | None, pivot_obj: bpy.types.Object | None
    ) -> Matrix | list[list[int]]:
        """Computes M_relative = M_pivot^-1 * M_obj from object local space to pivot local space."""
        fallback_identity = Matrix.Identity(4) if Matrix else [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
        if not obj or obj.matrix_world is None:
            return fallback_identity

        obj_world = obj.matrix_world
        if not pivot_obj or pivot_obj.matrix_world is None:
            return obj_world.copy()

        pivot_inv = invert_matrix_or_none(pivot_obj.matrix_world)
        if pivot_inv is None:
            return obj_world.copy()
        try:
            return cast("Matrix", pivot_inv) @ obj_world
        except (ValueError, AttributeError, RuntimeError) as exc:
            logger.debug("Relative matrix multiply failed, using object world matrix: %s", exc)
            return obj_world.copy()

    @classmethod
    def transform_vertex_to_pivot_space(
        cls, co: Vector, obj: bpy.types.Object | None, pivot_obj: bpy.types.Object | None
    ) -> Vector:
        """Transforms a vertex coordinate from mesh local space into pivot relative space."""
        rel_matrix = cls.get_relative_matrix(obj, pivot_obj)
        if rel_matrix is None:
            return co
        return cast("Vector", cast("Matrix", rel_matrix) @ cast("Vector", co))

    @classmethod
    def transform_normal_to_pivot_space(
        cls, no: Vector, obj: bpy.types.Object | None, pivot_obj: bpy.types.Object | None
    ) -> Vector:
        """Transforms a surface normal into pivot space via inverse-transpose 3x3 rotation/scale."""
        rel_matrix = cls.get_relative_matrix(obj, pivot_obj)
        if rel_matrix is None:
            return no

        try:
            mat3 = cast("Matrix", rel_matrix).to_3x3()
            inv_trans_3x3 = mat3.inverted().transposed()
            transformed_no = inv_trans_3x3 @ no
            return no if transformed_no.length < 1e-8 else transformed_no.normalized()
        except (ValueError, AttributeError, ReferenceError) as exc:
            logger.debug("Normal transform to pivot space fell back to source normal: %s", exc)
            return no

    @classmethod
    def clone_pivot_empty(
        cls,
        pivot_obj: bpy.types.Object | None,
        target_collection: bpy.types.Collection | None,
        tier_idx: int,
        base_name: str,
        *,
        blend_data: BlendData,
    ) -> bpy.types.Object | None:
        """Duplicates or creates a matching Pivot Empty in the target LOD collection."""
        if blend_data is None:
            raise DependencyInjectionError("blend_data must not be None when cloning pivot empty.")
        if not bpy or not target_collection:
            return None

        tier_name = f"{base_name}_LOD{tier_idx}" if tier_idx > 0 else base_name
        pivot_name = f"{tier_name}_Pivot"
        bdata_objs = blend_data.objects
        existing = bdata_objs.get(pivot_name) if bdata_objs else None
        if existing:
            if existing.name not in target_collection.objects:
                target_collection.objects.link(existing)
            return existing

        if pivot_obj:
            cloned_pivot = pivot_obj.copy()
            if cloned_pivot is not None:
                cloned_pivot.name = pivot_name
                cloned_pivot.matrix_world = pivot_obj.matrix_world.copy()
                cloned_pivot["is_pivot"] = True
                target_collection.objects.link(cloned_pivot)
                return cloned_pivot

        if bdata_objs is None:
            return None
        empty_obj = bdata_objs.new(pivot_name, None)
        empty_obj.empty_display_type = "ARROWS"
        empty_obj.empty_display_size = 0.5
        empty_obj["is_pivot"] = True
        target_collection.objects.link(empty_obj)
        return empty_obj

    @staticmethod
    def _reparent_single_socket(
        sock: bpy.types.Object,
        target_pivot: bpy.types.Object | None,
        target_collection: bpy.types.Collection | None,
    ) -> bpy.types.Object | None:
        """Clones one socket into target_collection and binds its parent while preserving world transform."""
        sock_clone = sock.copy()
        if sock_clone is None:
            return None
        sock_world = sock.matrix_world.copy()
        if target_collection is not None:
            target_collection.objects.link(sock_clone)

        if sock.parent_type == "BONE" and sock.parent is not None:
            sock_clone.parent = sock.parent
            sock_clone.parent_type = "BONE"
            sock_clone.parent_bone = sock.parent_bone
            sock_clone.matrix_parent_inverse = sock.matrix_parent_inverse.copy()
            sock_clone.matrix_world = sock_world
            return sock_clone

        sock_clone.parent_type = "OBJECT"
        sock_clone.parent_bone = ""
        sock_clone.parent = target_pivot
        if target_pivot is not None and target_pivot.matrix_world is not None:
            inv = invert_matrix_or_none(target_pivot.matrix_world)
            if inv is not None:
                sock_clone.matrix_parent_inverse = inv
        elif Matrix is not None:
            sock_clone.matrix_parent_inverse = Matrix.Identity(4)
        sock_clone.matrix_world = sock_world
        return sock_clone

    @classmethod
    def reparent_sockets_to_pivot(
        cls,
        sockets: list[bpy.types.Object],
        target_pivot: bpy.types.Object | None,
        target_collection: bpy.types.Collection | None,
        context: bpy.types.Context | None = None,
    ) -> list[bpy.types.Object]:
        """Clones sockets into target_collection and parents them to target_pivot preserving world poses."""
        vl = context.view_layer if context is not None else None
        if vl:
            vl_warnings: list[str] = []
            run_cleanup_step(vl_warnings, "view_layer_update", vl.update)
            if vl_warnings:
                logger.debug("View layer update skipped: %s", "; ".join(vl_warnings))

        cloned_sockets: list[bpy.types.Object] = []
        for sock in sockets:
            if not sock:
                continue
            sock_clone = cls._reparent_single_socket(sock, target_pivot, target_collection)
            if sock_clone is not None:
                cloned_sockets.append(sock_clone)
        return cloned_sockets
