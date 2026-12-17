"""
Multi-Convex Collision Hull Generator & Physics Hierarchy Manager for OmniMesh.

Provides Blender scene integration, collection linking, transform hierarchy synchronization,
and engine-specific collider naming (UE5, Unity, MSFS).
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, cast

from .collision_decomposer import CollisionDecomposer
from .compat import get_lod_tool, remove_datablock_safe, safe_free_bmesh
from .exceptions import DependencyInjectionError
from .units import get_scene_unit_scale, meters_to_bu

if TYPE_CHECKING:
    import bmesh
    import bpy
    from bpy.types import BlendData
else:
    try:
        import bmesh
        import bpy
    except ImportError:
        bpy = None
        bmesh = None

    BlendData = object

logger = logging.getLogger(__name__)

__all__ = ["CollisionManager"]


def _ensure_collider_collection(
    blend_data: BlendData,
    scene: bpy.types.Scene | None,
    base_name: str,
    coll_name: str,
) -> bpy.types.Collection | None:
    """Creates or reuses the asset's collider collection and attaches it under root or scene collection."""
    bdata_colls = blend_data.collections
    if bdata_colls is None:
        return None
    target_coll = bdata_colls.get(coll_name)
    if target_coll is None:
        target_coll = bdata_colls.new(coll_name)
    if target_coll is None:
        return None

    root_coll = bdata_colls.get(base_name)
    scene_coll = scene.collection if scene is not None else None
    if root_coll is not None and root_coll.children is not None:
        if target_coll.name not in root_coll.children:
            root_coll.children.link(target_coll)
        if scene_coll is not None and scene_coll.children is not None and target_coll.name in scene_coll.children:
            scene_coll.children.unlink(target_coll)
        return target_coll

    if scene_coll is not None and scene_coll.children is not None and target_coll.name not in scene_coll.children:
        scene_coll.children.link(target_coll)
    return target_coll


def _copy_transformed_bmesh(
    bm_dst: bmesh.types.BMesh,
    bm_src: bmesh.types.BMesh,
) -> None:
    """Appends vertices and faces from a world-transformed temporary BMesh into bm_dst."""
    vert_map = {v: bm_dst.verts.new((v.co.x, v.co.y, v.co.z)) for v in bm_src.verts}
    bm_dst.verts.ensure_lookup_table()
    for f in bm_src.faces:
        try:
            bm_dst.faces.new([vert_map[v] for v in f.verts])
        except (ValueError, IndexError):
            continue


def _append_evaluated_object_to_bmesh(
    bm_unified: bmesh.types.BMesh,
    obj: bpy.types.Object,
    context: bpy.types.Context | None,
) -> None:
    """Evaluates modifiers on obj and appends its world-space geometry into bm_unified."""
    from .modifiers import ModifierManager

    bm_temp = bmesh.new()
    eval_obj = None
    try:
        try:
            eval_mesh, eval_obj = ModifierManager.get_evaluated_mesh(obj, preserve_armature=True, context=context)
        except (RuntimeError, ValueError, AttributeError) as exc:
            eval_mesh = None
            eval_obj = None
            logger.debug("Failed evaluating modifier mesh for consolidated collision: %s", exc)
        src_mesh = eval_mesh or cast("bpy.types.Mesh", obj.data)
        bm_temp.from_mesh(src_mesh)
        bm_temp.transform(obj.matrix_world)
        _copy_transformed_bmesh(bm_unified, bm_temp)
    finally:
        safe_free_bmesh(bm_temp)
        if eval_obj is not None:
            eval_obj.to_mesh_clear()


def _build_consolidated_bmesh(
    valid_objs: list[bpy.types.Object],
    context: bpy.types.Context | None,
) -> bmesh.types.BMesh:
    """Combines evaluated world-space source meshes directly into one BMesh without temporary Mesh datablocks."""
    bm_unified = bmesh.new()
    succeeded = False
    try:
        for obj in valid_objs:
            _append_evaluated_object_to_bmesh(bm_unified, obj, context)
        succeeded = True
        return bm_unified
    finally:
        if not succeeded:
            safe_free_bmesh(bm_unified)


def _apply_collider_transform(
    c_obj: bpy.types.Object,
    source_obj: bpy.types.Object | None,
) -> None:
    """Copies parent hierarchy and world-space transform from source_obj onto c_obj."""
    if source_obj is None:
        return
    if source_obj.parent is not None:
        c_obj.parent = source_obj.parent
        c_obj.parent_type = source_obj.parent_type
        if source_obj.parent_bone:
            c_obj.parent_bone = source_obj.parent_bone
        c_obj.matrix_parent_inverse = source_obj.matrix_parent_inverse.copy()
        c_obj.matrix_basis = source_obj.matrix_basis.copy()
    c_obj.matrix_world = source_obj.matrix_world.copy()


def _instantiate_collider_hulls(
    hulls: list[bmesh.types.BMesh],
    hull_name_base: str,
    asset_base_name: str,
    target_coll: bpy.types.Collection,
    resolved_engine: str,
    start_hull_index: int,
    source_obj: bpy.types.Object | None,
    blend_data: BlendData,
) -> tuple[list[bpy.types.Object], int]:
    """Converts convex hull BMeshes to wired Mesh objects in target_coll and frees hull BMeshes."""
    created: list[bpy.types.Object] = []
    hull_index = start_hull_index
    try:
        for bm_hull in hulls:
            c_name = CollisionManager.map_collider_name_for_engine(hull_name_base, hull_index, resolved_engine)
            c_mesh = blend_data.meshes.new(f"{c_name}_Mesh")
            bm_hull.to_mesh(c_mesh)
            c_mesh.update()

            c_obj = blend_data.objects.new(c_name, c_mesh)
            _apply_collider_transform(c_obj, source_obj)
            c_obj.display_type = "WIRE"
            c_obj.show_wire = True
            c_obj.hide_render = True
            c_obj["_is_collider"] = True
            c_obj["_om_asset_base"] = asset_base_name
            if target_coll.objects is not None:
                target_coll.objects.link(c_obj)
            created.append(c_obj)
            hull_index += 1
    finally:
        for bm_hull in hulls:
            safe_free_bmesh(bm_hull)
    return created, hull_index


class CollisionManager:
    """Manages creation, removal, hierarchy synchronization, and engine name mapping for colliders."""

    @staticmethod
    def _allocate_hull_budgets(areas: list[float], hull_count: int) -> list[int]:
        """Distributes ``hull_count`` across objects by area using largest-remainder allocation."""
        n = len(areas)
        if n == 0:
            return []
        if hull_count <= n:
            return [1] * n

        safe_areas = [max(0.0, float(a)) if math.isfinite(float(a)) else 0.0 for a in areas]
        total = sum(safe_areas)
        extra = hull_count - n

        if total <= 0.0:
            base, rem = divmod(extra, n)
            return [1 + base + (1 if i < rem else 0) for i in range(n)]

        exact = [extra * (a / total) for a in safe_areas]
        floors = [int(x) for x in exact]
        rem = extra - sum(floors)
        if rem > 0:
            ranked = sorted(range(n), key=lambda i: -(exact[i] - floors[i]))
            for i in ranked[:rem]:
                floors[i] += 1
        return [1 + f for f in floors]

    @staticmethod
    def _get_world_area(obj: bpy.types.Object) -> float:
        """Computes approximate world-space surface area of ``obj``."""
        if obj.type != "MESH" or obj.data is None:
            return 0.0
        obj_data = cast("bpy.types.Mesh", obj.data)
        local_area = float(sum(p.area for p in obj_data.polygons))
        try:
            sx, sy, sz = obj.matrix_world.to_scale()
            scale_factor = (abs(float(sx)) * abs(float(sy)) * abs(float(sz))) ** (2.0 / 3.0)
            return local_area * scale_factor
        except (AttributeError, TypeError, ValueError):
            return local_area

    @classmethod
    def _generate_per_object_colliders(
        cls,
        valid_objs: list[bpy.types.Object],
        base_name: str,
        hull_count: int,
        max_verts_per_hull: int,
        threshold_bu: float,
        target_coll: bpy.types.Collection,
        resolved_engine: str,
        context: bpy.types.Context | None,
        blend_data: BlendData,
    ) -> list[bpy.types.Object]:
        """Decomposes and instantiates convex collision hulls per source mesh using area-proportional budgets."""
        created: list[bpy.types.Object] = []
        hull_index = 1
        areas = [cls._get_world_area(obj) for obj in valid_objs]
        budgets = cls._allocate_hull_budgets(areas, hull_count)
        for obj, obj_hull_budget in zip(valid_objs, budgets, strict=True):
            sub_base = obj.name.split("_LOD")[0]
            hulls = CollisionDecomposer.decompose_mesh_to_hulls(
                obj,
                k_target=obj_hull_budget,
                max_verts_per_hull=max_verts_per_hull,
                concavity_threshold=threshold_bu,
                context=context,
            )
            objs, hull_index = _instantiate_collider_hulls(
                hulls, sub_base, base_name, target_coll, resolved_engine, hull_index, obj, blend_data
            )
            created.extend(objs)
        return created

    @staticmethod
    def _generate_consolidated_colliders(
        valid_objs: list[bpy.types.Object],
        base_name: str,
        hull_count: int,
        max_verts_per_hull: int,
        threshold_bu: float,
        target_coll: bpy.types.Collection,
        resolved_engine: str,
        context: bpy.types.Context | None,
        blend_data: BlendData,
    ) -> list[bpy.types.Object]:
        """Merges multiple valid objects in world space and decomposes them into unified convex hulls."""
        bm_unified = _build_consolidated_bmesh(valid_objs, context)
        try:
            hulls = CollisionDecomposer.decompose_mesh_to_hulls(
                k_target=hull_count,
                max_verts_per_hull=max_verts_per_hull,
                concavity_threshold=threshold_bu,
                bm_source=bm_unified,
                context=context,
            )
        finally:
            safe_free_bmesh(bm_unified)
        created, _ = _instantiate_collider_hulls(
            hulls, base_name, base_name, target_coll, resolved_engine, 1, None, blend_data
        )
        return created

    @classmethod
    def generate_colliders_for_objects(
        cls,
        mesh_objs: list[bpy.types.Object],
        base_name: str,
        hull_count: int = 4,
        max_verts_per_hull: int = 32,
        concavity_threshold: float = 0.05,
        mode: str = "PER_OBJECT",
        target_collection_name: str = "",
        target_engine: str = "",
        scene: bpy.types.Scene | None = None,
        context: bpy.types.Context | None = None,
        *,
        blend_data: BlendData,
    ) -> list[bpy.types.Object]:
        """Generates single-hull or multi-convex collision objects scoped to the asset."""
        if blend_data is None:
            raise DependencyInjectionError("Explicit 'blend_data' dependency is required for collider generation.")
        if mode not in {"PER_OBJECT", "CONSOLIDATED"}:
            raise ValueError(f"Unsupported collision mode {mode!r}. Use 'PER_OBJECT' or 'CONSOLIDATED'.")

        valid_objs = [o for o in mesh_objs if o is not None and o.type == "MESH" and o.data is not None]
        if not bpy or not valid_objs:
            return []

        sc = scene or (blend_data.scenes[0] if len(blend_data.scenes) > 0 else None)
        coll_name = target_collection_name or f"{base_name}_Colliders"
        cls.remove_colliders_for_objects(valid_objs, base_name, target_collection_name=coll_name, blend_data=blend_data)

        target_coll = _ensure_collider_collection(blend_data, sc, base_name, coll_name)
        if target_coll is None:
            return []

        props = get_lod_tool(sc) if (not target_engine and sc is not None) else None
        resolved_engine = target_engine or (props.target_engine if props is not None else "")
        threshold_bu = meters_to_bu(concavity_threshold, get_scene_unit_scale(sc))

        if mode == "CONSOLIDATED" and len(valid_objs) > 1:
            created = cls._generate_consolidated_colliders(
                valid_objs,
                base_name,
                hull_count,
                max_verts_per_hull,
                threshold_bu,
                target_coll,
                resolved_engine,
                context,
                blend_data,
            )
        else:
            created = cls._generate_per_object_colliders(
                valid_objs,
                base_name,
                hull_count,
                max_verts_per_hull,
                threshold_bu,
                target_coll,
                resolved_engine,
                context,
                blend_data,
            )

        logger.info("Generated %d collision hulls in collection '%s'", len(created), coll_name)
        return created

    @classmethod
    def remove_colliders_for_objects(
        cls,
        mesh_objs: list[bpy.types.Object],
        base_name: str,
        *,
        target_collection_name: str = "",
        blend_data: BlendData,
    ) -> int:
        """Purges existing collider objects and orphaned meshes scoped strictly to `{base_name}`."""
        if blend_data is None:
            raise DependencyInjectionError("Explicit 'blend_data' dependency is required for collider removal.")
        if not bpy:
            return 0

        coll_name = target_collection_name or f"{base_name}_Colliders"
        to_remove: list[bpy.types.Object] = []
        seen_ids: set[int] = set()

        target_coll = blend_data.collections.get(coll_name)
        if target_coll is not None:
            for obj in list(target_coll.objects):
                owner = obj.get("_om_asset_base")
                if owner is None or owner == base_name:
                    to_remove.append(obj)
                    seen_ids.add(id(obj))

        name_prefixes: list[str] = [f"{base_name}_Collider_", f"UCX_{base_name}_"]
        for obj in mesh_objs:
            if obj is None:
                continue
            stem = obj.name.split("_LOD")[0]
            if not stem:
                continue
            name_prefixes.append(f"{stem}_Collider_")
            name_prefixes.append(f"UCX_{stem}_")
        prefixes_tuple = tuple(dict.fromkeys(name_prefixes))

        for obj in list(blend_data.objects):
            if id(obj) in seen_ids:
                continue
            owner = obj.get("_om_asset_base")
            if owner is not None and owner != base_name:
                continue
            is_tagged = owner == base_name and bool(obj.get("_is_collider", False))
            if is_tagged or obj.name.startswith(prefixes_tuple):
                to_remove.append(obj)
                seen_ids.add(id(obj))

        for obj in to_remove:
            mesh_data = obj.data
            blend_data.objects.remove(obj, do_unlink=True)
            if mesh_data is not None and mesh_data.users == 0:
                remove_datablock_safe(blend_data.meshes, mesh_data, label="collider mesh", only_if_unused=True)

        return len(to_remove)

    @staticmethod
    def map_collider_name_for_engine(base_name: str, index: int, target_engine: str = "") -> str:
        """Translates collider naming conventions cleanly for UE5 vs Unity 6 / MSFS 2024 / Generic."""
        if target_engine == "UE5":
            return f"UCX_{base_name}_{index:02d}"
        return f"{base_name}_Collider_{index:02d}"
