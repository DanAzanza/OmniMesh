"""
Core Engine for Live Viewport LOD Simulator & Camera Distance Evaluation.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
import math
import re
from typing import TYPE_CHECKING, Any, cast

from .compat import Vector, count_mesh_triangles, get_lod_tool
from .exceptions import DependencyInjectionError
from .metrics import compute_bounding_sphere
from .simulator_math import (
    calculate_effective_distance_pure,
    compute_virtual_screen_override_pct,
    evaluate_lod_tier_index_pure,
    extract_viewport_camera_params,
)

if TYPE_CHECKING:
    import bpy
    from bpy.types import BlendData
else:
    try:
        import bpy
    except ImportError:
        bpy = None
    BlendData = object

__all__ = [
    "LODAssetRecord",
    "LODSimulatorEngine",
    "calculate_effective_distance_pure",
    "compute_virtual_screen_override_pct",
    "evaluate_lod_tier_index_pure",
    "extract_viewport_camera_params",
]

_LOD_TIER_RE = re.compile(r"_LOD([0-9]|10)(?:\.\d{3,})?$")
_DEFAULT_SCREEN_PCTS: tuple[float, ...] = (100.0, 50.0, 25.0, 10.0, 5.0, 2.0, 0.5)


class LODAssetRecord:
    def __init__(self, collection_name: str, root_name: str):
        self.collection_name = collection_name
        self.root_name = root_name
        self.tier_objects: dict[int, list[bpy.types.Object]] = {}
        self.tier_collections: dict[int, bpy.types.Collection] = {}
        self.center: Vector | tuple[float, float, float] = Vector((0, 0, 0)) if Vector else (0.0, 0.0, 0.0)
        self.radius: float = 1.0
        self.tier_screen_pcts: list[float] = []
        self.tier_distances: list[float] = []
        self.current_tier: int = 0
        self.is_valid: bool = False

    def update_bounds_and_tiers(self, *, blend_data: BlendData) -> None:
        if blend_data is None:
            raise DependencyInjectionError("LODAssetRecord.update_bounds_and_tiers requires explicit blend_data.")
        if not bpy:
            return
        bdata_cols = blend_data.collections
        if bdata_cols is None:
            self.is_valid = False
            return
        coll = bdata_cols.get(self.collection_name)
        if coll is None:
            self.is_valid = False
            return
        coll_objs = list(coll.objects)
        if not coll_objs:
            self.is_valid = False
            return

        self.tier_objects.clear()
        self.tier_collections.clear()
        all_coords: list[Sequence[float] | Vector | None] = []
        for obj in coll_objs:
            self._ingest_tier_object(obj, coll, all_coords)

        if not all_coords:
            self.is_valid = False
            return
        center, radius = compute_bounding_sphere(all_coords)
        self.center = center
        self.radius = max(0.01, radius)
        self.is_valid = True

    def _ingest_tier_object(
        self,
        obj: bpy.types.Object,
        coll: bpy.types.Collection,
        all_coords: list[Sequence[float] | Vector | None],
    ) -> None:
        """Registers a valid renderable MESH object onto its parsed LOD tier and appends world verts."""
        if obj.type != "MESH" or obj.data is None:
            return
        if bool(obj.get("_is_collider", False)) or bool(obj.get("_is_trigger", False)):
            return
        if bool(obj.get("_is_impostor", False)):
            return

        match = _LOD_TIER_RE.search(obj.name)
        tier_idx = int(match.group(1)) if match else 0
        self.tier_objects.setdefault(tier_idx, []).append(obj)
        self.tier_collections[tier_idx] = coll

        m_w = obj.matrix_world
        mesh_data = cast("bpy.types.Mesh", obj.data)
        all_coords.extend(m_w @ v.co for v in mesh_data.vertices)


def _unhide_collection_path(layer_coll: bpy.types.LayerCollection | None, coll: bpy.types.Collection) -> bool:
    """Recursively un-excludes and un-hides coll and all ancestor LayerCollections along its path."""
    if layer_coll is None:
        return False
    try:
        is_target = layer_coll.collection == coll
        children = list(layer_coll.children or ())
    except (ReferenceError, AttributeError, TypeError):
        return False

    child_matched = False
    for child in children:
        if _unhide_collection_path(child, coll):
            child_matched = True

    if not is_target and not child_matched:
        return False
    try:
        if layer_coll.exclude:
            layer_coll.exclude = False
        if layer_coll.hide_viewport:
            layer_coll.hide_viewport = False
    except (ReferenceError, AttributeError):
        return False
    return True


def _ensure_collection_visible(
    coll: bpy.types.Collection | None,
    view_layer: bpy.types.ViewLayer | None,
) -> None:
    """Ensures collection and its ViewLayer ancestor path are visible in the viewport."""
    if coll is None:
        return
    try:
        if coll.hide_viewport:
            coll.hide_viewport = False
    except (ReferenceError, AttributeError):
        return
    if view_layer is None:
        return
    try:
        root_lc = view_layer.layer_collection
    except (ReferenceError, AttributeError):
        return
    if root_lc is not None:
        _unhide_collection_path(root_lc, coll)


def _evaluate_record_target_tier(record: LODAssetRecord, screen_pct: float) -> int:
    """Evaluates target tier restricted to tiers actually present on the asset record."""
    if not record.tier_objects:
        return evaluate_lod_tier_index_pure(screen_pct, record.tier_screen_pcts, current_tier=record.current_tier)
    sorted_tiers = sorted(record.tier_objects.keys())
    active_pcts: list[float] = []
    for pos, tier_idx in enumerate(sorted_tiers):
        if 0 <= tier_idx < len(record.tier_screen_pcts):
            active_pcts.append(float(record.tier_screen_pcts[tier_idx]))
        else:
            fallback = active_pcts[-1] * 0.5 if active_pcts else 100.0 / (2.0**pos)
            active_pcts.append(max(0.1, fallback))
    cur_pos = sorted_tiers.index(record.current_tier) if record.current_tier in sorted_tiers else 0
    chosen_pos = evaluate_lod_tier_index_pure(screen_pct, active_pcts, current_tier=cur_pos)
    return sorted_tiers[chosen_pos]


def _sync_record_thresholds(record: LODAssetRecord, scene: bpy.types.Scene | None) -> None:
    """Refreshes tier screen_size_pct thresholds from scene.lod_tool.lods when configured."""
    sc_lod_tool = get_lod_tool(scene)
    sc_lods = sc_lod_tool.lods if sc_lod_tool is not None else ()
    if len(sc_lods) > 0:
        record.tier_screen_pcts = [float(t.screen_size_pct) for t in sc_lods]


def _snapshot_tracked_visibility(
    records: Iterable[LODAssetRecord],
    view_layer: bpy.types.ViewLayer | None,
) -> dict[str, bool]:
    """Captures initial object visibility flags safely while skipping stale RNA references."""
    snapshot: dict[str, bool] = {}
    for obj in (o for rec in records for objs in rec.tier_objects.values() for o in objs):
        try:
            snapshot[obj.name] = obj.hide_get(view_layer=view_layer)
        except (ReferenceError, AttributeError):
            continue
    return snapshot


def _is_record_stale(record: LODAssetRecord) -> bool:
    """Returns True if any cached mesh object on the record has been removed from Blender RNA."""
    for objs in record.tier_objects.values():
        for obj in objs:
            try:
                _ = obj.name
                _ = obj.type
            except (ReferenceError, AttributeError):
                return True
    return False


def _set_obj_hidden_safe(obj: bpy.types.Object, should_hide: bool, view_layer: bpy.types.ViewLayer | None) -> None:
    """Updates viewport hide state while tolerating removed or stale RNA references."""
    try:
        if obj.hide_get(view_layer=view_layer) != should_hide:
            obj.hide_set(should_hide, view_layer=view_layer)
    except (ReferenceError, AttributeError):
        return


def _apply_record_visibility(
    record: LODAssetRecord,
    target_tier: int,
    view_layer: bpy.types.ViewLayer | None,
) -> int:
    """Applies tier visibility for a single asset record and returns active triangle count."""
    record.current_tier = target_tier
    for tier_idx, objs in record.tier_objects.items():
        _ensure_collection_visible(record.tier_collections.get(tier_idx), view_layer)
        should_hide = tier_idx != target_tier
        for obj in objs:
            _set_obj_hidden_safe(obj, should_hide, view_layer)

    active_tris = 0
    for obj in record.tier_objects.get(target_tier, []):
        try:
            if obj.type == "MESH" and obj.data is not None:
                active_tris += count_mesh_triangles(cast("bpy.types.Mesh", obj.data))
        except (ReferenceError, AttributeError):
            continue
    return active_tris


def _find_first_view3d(context: bpy.types.Context) -> tuple[object | None, object | None, object | None]:
    """Finds the first VIEW_3D space, RegionView3D, and WINDOW Region in the active WindowManager."""
    wm = context.window_manager
    if not wm or not wm.windows:
        return None, None, None
    for window in wm.windows:
        screen = window.screen
        if not screen or not screen.areas:
            continue
        for area in screen.areas:
            if area.type != "VIEW_3D":
                continue
            space_3d = area.spaces.active if area.spaces else None
            reg = next((r for r in (area.regions or ()) if r.type == "WINDOW"), None)
            return space_3d, (reg.data if reg is not None else None), reg
    return None, None, None


class LODSimulatorEngine:
    _tracked_assets: dict[str, LODAssetRecord] = {}
    _visibility_snapshot: dict[str, bool] = {}

    @classmethod
    def _collect_lod0_group(
        cls,
        root_name: str,
        lod0_coll: bpy.types.Collection,
        bdata_cols: bpy.types.BlendDataCollections | None,
        record: LODAssetRecord,
    ) -> list[Sequence[float] | Vector | None]:
        """Collects LOD0 meshes and world coordinates from lod0_coll or sibling {root}_LOD0."""
        l0_objs = [o for o in list(lod0_coll.objects) if o.type == "MESH" and not o.get("_is_collider", False)]
        if not l0_objs and lod0_coll.name != f"{root_name}_LOD0" and bdata_cols is not None:
            alt_c0 = bdata_cols.get(f"{root_name}_LOD0")
            if alt_c0 is not None:
                l0_objs = [o for o in list(alt_c0.objects) if o.type == "MESH" and not o.get("_is_collider", False)]
                if l0_objs:
                    record.tier_collections[0] = alt_c0
        if not l0_objs:
            return []

        record.tier_objects[0] = l0_objs
        record.tier_collections.setdefault(0, lod0_coll)
        all_coords: list[Sequence[float] | Vector | None] = []
        for o in l0_objs:
            m_d = cast("bpy.types.Mesh | None", o.data)
            if m_d is not None:
                all_coords.extend(o.matrix_world @ v.co for v in m_d.vertices)
        return all_coords

    @classmethod
    def _collect_higher_lod_and_impostor_tiers(
        cls,
        root_name: str,
        bdata_cols: bpy.types.BlendDataCollections,
        record: LODAssetRecord,
    ) -> None:
        """Populates {root_name}_LOD1..10 and fallback _LOD_Impostor objects onto record."""
        for i in range(1, 11):
            s_c = bdata_cols.get(f"{root_name}_LOD{i}")
            if s_c is None:
                continue
            s_objs = [o for o in list(s_c.objects) if o.type == "MESH" and not o.get("_is_collider", False)]
            if s_objs:
                record.tier_objects[i] = s_objs
                record.tier_collections[i] = s_c

        has_impostor = any(bool(o.get("_is_impostor", False)) for objs in record.tier_objects.values() for o in objs)
        imp_c = None if has_impostor else bdata_cols.get(f"{root_name}_LOD_Impostor")
        if imp_c is not None:
            imp_objs = [o for o in list(imp_c.objects) if o.type == "MESH" and not o.get("_is_collider", False)]
            if imp_objs:
                imp_idx = (max(record.tier_objects.keys()) + 1) if record.tier_objects else 1
                record.tier_objects[imp_idx] = imp_objs
                record.tier_collections[imp_idx] = imp_c

    @classmethod
    def _index_sibling_group(
        cls,
        root_name: str,
        lod0_coll: bpy.types.Collection,
        bdata_cols: bpy.types.BlendDataCollections | None,
        default_tiers_pct: list[float],
    ) -> None:
        """Indexes a {Root} / {Root}_LOD0 + {Root}_LOD1..10 (+ optional _LOD_Impostor) group."""
        record = LODAssetRecord(lod0_coll.name, root_name)
        all_coords = cls._collect_lod0_group(root_name, lod0_coll, bdata_cols, record)
        if bdata_cols is not None:
            cls._collect_higher_lod_and_impostor_tiers(root_name, bdata_cols, record)

        if all_coords:
            center, radius = compute_bounding_sphere(all_coords)
            record.center = center
            record.radius = max(0.01, radius)
            record.is_valid = True
            record.tier_screen_pcts = list(default_tiers_pct)
            cls._tracked_assets[root_name] = record

    @staticmethod
    def _gather_scene_collections(
        scene: bpy.types.Scene | None,
        bdata_cols: bpy.types.BlendDataCollections | None,
    ) -> set[bpy.types.Collection]:
        """Collects all Collections under scene.collection or falls back to BlendData.collections."""
        if not scene or not scene.collection:
            return set(bdata_cols) if bdata_cols is not None else set()
        found: set[bpy.types.Collection] = set()
        stack = [scene.collection]
        while stack:
            curr = stack.pop()
            if curr is None or curr in found:
                continue
            found.add(curr)
            stack.extend(list(curr.children or ()))
        return found

    @staticmethod
    def _has_sibling_lod_collections(bdata_cols: bpy.types.BlendDataCollections | None, root_name: str) -> bool:
        """Returns True if any {root_name}_LOD1..10 or {root_name}_LOD_Impostor exists in bdata_cols."""
        if bdata_cols is None:
            return False
        return (
            any(bdata_cols.get(f"{root_name}_LOD{i}") is not None for i in range(1, 11))
            or bdata_cols.get(f"{root_name}_LOD_Impostor") is not None
        )

    @classmethod
    def index_scene_assets(cls, scene: bpy.types.Scene | None = None, *, blend_data: BlendData) -> int:
        if blend_data is None:
            raise DependencyInjectionError("LODSimulatorEngine.index_scene_assets requires explicit blend_data.")
        if not bpy:
            return 0
        cls._tracked_assets.clear()

        sc_lod_tool = get_lod_tool(scene)
        sc_lods = sc_lod_tool.lods if sc_lod_tool is not None else ()
        default_tiers_pct = (
            [float(t.screen_size_pct) for t in sc_lods] if len(sc_lods) > 0 else list(_DEFAULT_SCREEN_PCTS)
        )

        bdata_cols = blend_data.collections
        scene_colls = cls._gather_scene_collections(scene, bdata_cols)
        higher_lods = tuple(f"_LOD{n}" for n in range(1, 11))

        for coll in sorted(scene_colls, key=lambda c: (c.name.endswith("_LOD0"), c.name)):
            if coll.name.endswith("_LOD0"):
                root_name = coll.name[:-5]
                if root_name not in cls._tracked_assets and (
                    cls._has_sibling_lod_collections(bdata_cols, root_name) or coll.get("_is_lod_root", False)
                ):
                    cls._index_sibling_group(root_name, coll, bdata_cols, default_tiers_pct)
            elif not coll.name.endswith(higher_lods) and not coll.name.endswith(
                ("_LODs", "_Colliders", "_LOD_Impostor")
            ):
                if coll.name not in cls._tracked_assets and (
                    cls._has_sibling_lod_collections(bdata_cols, coll.name) or coll.get("_is_lod_root", False)
                ):
                    cls._index_sibling_group(coll.name, coll, bdata_cols, default_tiers_pct)
            elif coll.name.endswith("_LODs"):
                record = LODAssetRecord(coll.name, coll.name[:-5])
                record.update_bounds_and_tiers(blend_data=blend_data)
                record.tier_screen_pcts = list(default_tiers_pct)
                if record.is_valid:
                    cls._tracked_assets[coll.name] = record

        return len(cls._tracked_assets)

    @classmethod
    def get_tracked_assets(cls) -> dict[str, LODAssetRecord]:
        return cls._tracked_assets

    @classmethod
    def update_simulation_tick(
        cls,
        context: bpy.types.Context | None,
        cam_pos: Sequence[float] | Vector | object,
        fov_v_rad: float,
        is_perspective: bool,
        virtual_override_pct: float | None = None,
    ) -> list[dict[str, Any]]:
        if not bpy or not context:
            return []

        view_layer = context.view_layer
        scene = context.scene
        updates: list[dict[str, Any]] = []
        half_fov = max(1e-4, min(math.pi / 2.0 - 1e-4, float(fov_v_rad) / 2.0))

        for record in cls._tracked_assets.values():
            if not record.is_valid or _is_record_stale(record):
                continue

            _sync_record_thresholds(record, scene)
            eff_dist = calculate_effective_distance_pure(cam_pos, record.center, record.radius)
            if virtual_override_pct is not None:
                screen_pct = float(virtual_override_pct)
                if is_perspective:
                    eff_dist = record.radius / max(0.001, (screen_pct / 100.0) * math.tan(half_fov))
            else:
                screen_pct = compute_virtual_screen_override_pct(record.radius, eff_dist, fov_v_rad, is_perspective)

            target_tier = _evaluate_record_target_tier(record, screen_pct)
            active_tris = _apply_record_visibility(record, target_tier, view_layer)
            updates.append(
                {
                    "root_name": record.root_name,
                    "current_tier": target_tier,
                    "distance_m": eff_dist,
                    "screen_pct": screen_pct,
                    "active_tris": active_tris,
                }
            )
        return updates

    @classmethod
    def evaluate_distance_scrub(
        cls,
        context: bpy.types.Context | None,
        distance_m: float,
        *,
        blend_data: BlendData,
    ) -> dict[str, Any]:
        """Applies distance-based LOD visibility without a modal timer loop using a non-destructive snapshot."""
        if blend_data is None:
            raise DependencyInjectionError("LODSimulatorEngine.evaluate_distance_scrub requires explicit blend_data.")
        if not bpy or not context or not math.isfinite(distance_m):
            return {}
        if distance_m <= 0.0:
            cls.reset_distance_scrub(context, blend_data=blend_data)
            return {}

        scene = context.scene
        if not scene:
            return {}
        if not cls._tracked_assets or any(_is_record_stale(r) for r in cls._tracked_assets.values()):
            cls.index_scene_assets(scene, blend_data=blend_data)
        if not cls._tracked_assets:
            return {}

        view_layer = context.view_layer
        if not cls._visibility_snapshot:
            cls._visibility_snapshot = _snapshot_tracked_visibility(cls._tracked_assets.values(), view_layer)

        space_3d, region_3d, region = _find_first_view3d(context)
        _cam_pos, fov_v_rad, is_perspective = extract_viewport_camera_params(space_3d, region_3d, region, scene)

        updates: list[dict[str, Any]] = []
        for record in cls._tracked_assets.values():
            if not record.is_valid or _is_record_stale(record):
                continue
            _sync_record_thresholds(record, scene)
            s_pct = compute_virtual_screen_override_pct(record.radius, distance_m, fov_v_rad, is_perspective)
            target_tier = _evaluate_record_target_tier(record, s_pct)
            active_tris = _apply_record_visibility(record, target_tier, view_layer)
            updates.append(
                {
                    "root_name": record.root_name,
                    "current_tier": target_tier,
                    "distance_m": distance_m,
                    "screen_pct": s_pct,
                    "active_tris": active_tris,
                }
            )

        if not updates:
            return {}
        act_obj = context.active_object
        if act_obj is not None:
            for up in updates:
                rec = cls._tracked_assets.get(up["root_name"])
                if rec and any(act_obj in objs for objs in rec.tier_objects.values()):
                    return up
        return updates[0]

    @classmethod
    def reset_distance_scrub(cls, context: bpy.types.Context | None, *, blend_data: BlendData) -> None:
        """Restores exact pre-scrub visibility state from snapshot."""
        if blend_data is None:
            raise DependencyInjectionError("LODSimulatorEngine.reset_distance_scrub requires explicit blend_data.")
        if not bpy or not context:
            return

        bdata_objs = blend_data.objects
        if bdata_objs is None:
            return
        view_layer = context.view_layer
        if cls._visibility_snapshot:
            for obj_name, was_hidden in cls._visibility_snapshot.items():
                obj = bdata_objs.get(obj_name)
                if obj is not None:
                    _set_obj_hidden_safe(obj, was_hidden, view_layer)
            cls._visibility_snapshot.clear()
        else:
            cls.restore_all_visibility(context)

    @classmethod
    def restore_lod0_only_visibility(cls, context: bpy.types.Context | None) -> None:
        """Restores viewport visibility so only LOD0 is shown and lower tiers are hidden."""
        if not bpy or not context:
            return
        view_layer = context.view_layer
        for record in cls._tracked_assets.values():
            for tier_idx, objs in record.tier_objects.items():
                _ensure_collection_visible(record.tier_collections.get(tier_idx), view_layer)
                should_hide = tier_idx != 0
                for obj in objs:
                    _set_obj_hidden_safe(obj, should_hide, view_layer)

    @classmethod
    def restore_all_visibility(cls, context: bpy.types.Context | None) -> None:
        """Unhides all tracked LOD objects safely across stale RNA boundaries."""
        if not bpy or not context:
            return
        view_layer = context.view_layer
        for record in cls._tracked_assets.values():
            for objs in record.tier_objects.values():
                for obj in objs:
                    _set_obj_hidden_safe(obj, False, view_layer)
