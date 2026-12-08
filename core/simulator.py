"""
Core Engine for Live Viewport LOD Simulator & Camera Distance Evaluation.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Sequence, cast

from .compat import count_mesh_triangles, get_lod_tool
from .metrics import compute_bounding_sphere

if TYPE_CHECKING:
    from collections.abc import Iterable

    import bpy
    from bpy.types import BlendData, Collection, Context, Mesh, Object, Scene
    from mathutils import Matrix, Vector
else:
    try:
        import bpy
        from bpy.types import Collection, Context, Mesh, Object, Scene
        from mathutils import Matrix, Vector
    except ImportError:
        bpy = None
        Collection = object
        Context = object
        Mesh = object
        Object = object
        Scene = object
        Vector = None
        Matrix = None
    BlendData = object


def compute_virtual_screen_override_pct(
    radius: float,
    virtual_distance_m: float,
    fov_v_rad: float,
    is_perspective: bool,
) -> float:
    """Convert a virtual camera distance into a clamped screen-size percentage."""
    if is_perspective:
        s_frac = radius / max(0.001, virtual_distance_m * math.tan(fov_v_rad / 2.0))
    else:
        s_frac = (2.0 * radius) / max(0.01, fov_v_rad)
    return min(100.0, max(0.01, s_frac * 100.0))


def calculate_effective_distance_pure(
    cam_pos: Sequence[float] | Vector | object,
    center: Sequence[float] | Vector | object,
    radius: float,
) -> float:
    """
    Near-point conservative distance solver:
    d_eff = max(0.01, ||P_cam - C_A|| - 0.5 * r_A)
    """
    try:
        r_val = float(radius)
        if math.isnan(r_val) or math.isinf(r_val):
            r_val = 0.0
    except (TypeError, ValueError):
        r_val = 0.0
    safe_radius = max(0.0, r_val)

    try:
        c_seq = cast("Sequence[float] | Vector", center)
        cx, cy, cz = float(c_seq[0]), float(c_seq[1]), float(c_seq[2])
    except (IndexError, TypeError, KeyError):
        try:
            c_vec = cast("Vector", center)
            cx = float(c_vec.x)
            cy = float(c_vec.y)
            cz = float(c_vec.z)
        except (AttributeError, TypeError):
            cx, cy, cz = 0.0, 0.0, 0.0

    try:
        p_seq = cast("Sequence[float] | Vector", cam_pos)
        px, py, pz = float(p_seq[0]), float(p_seq[1]), float(p_seq[2])
    except (IndexError, TypeError, KeyError):
        try:
            p_vec = cast("Vector", cam_pos)
            px = float(p_vec.x)
            py = float(p_vec.y)
            pz = float(p_vec.z)
        except (AttributeError, TypeError):
            px, py, pz = 0.0, 0.0, 0.0

    try:
        dx = float(px) - float(cx)
        dy = float(py) - float(cy)
        dz = float(pz) - float(cz)
        if not (math.isfinite(dx) and math.isfinite(dy) and math.isfinite(dz)):
            return 0.01
        d_center = math.sqrt(dx * dx + dy * dy + dz * dz)
        if not math.isfinite(d_center):
            return 0.01
        return max(0.01, d_center - 0.5 * safe_radius)
    except (ValueError, TypeError, OverflowError):
        return 0.01


def evaluate_lod_tier_index_pure(
    screen_size_pct: float, tier_thresholds_pct: list[float], current_tier: int = 0, hysteresis_pct: float = 2.0
) -> int:
    """
    Selects the active LOD tier index based on descending switch-points.
    LOD 0 is active for S >= threshold[1]
    LOD i is active for threshold[i+1] <= S < threshold[i]
    LOD N-1 is active for S < threshold[N-1]
    """
    if not tier_thresholds_pct or len(tier_thresholds_pct) <= 1:
        return 0

    try:
        s_pct = float(screen_size_pct)
        if math.isnan(s_pct):
            s_pct = 0.0
    except (TypeError, ValueError):
        s_pct = 0.0

    num_tiers = len(tier_thresholds_pct)
    clamped_tier = max(0, min(num_tiers - 1, int(current_tier)))
    try:
        h_pct = float(hysteresis_pct)
        if math.isnan(h_pct) or math.isinf(h_pct):
            h_pct = 0.0
    except (TypeError, ValueError):
        h_pct = 0.0
    safe_hysteresis = max(0.0, min(50.0, h_pct))

    for i in range(num_tiers - 1):
        switch_threshold = float(tier_thresholds_pct[i + 1])

        if clamped_tier == i:
            effective_threshold = switch_threshold * (1.0 - safe_hysteresis / 100.0)
        elif clamped_tier == i + 1:
            effective_threshold = switch_threshold * (1.0 + safe_hysteresis / 100.0)
        else:
            effective_threshold = switch_threshold

        if s_pct >= effective_threshold:
            return i

    return num_tiers - 1


def extract_viewport_camera_params(
    space_3d_in: bpy.types.SpaceView3D | object | None,
    region_3d_in: bpy.types.RegionView3D | object | None,
    region_in: bpy.types.Region | object | None,
    scene: bpy.types.Scene | None,
) -> tuple[Vector | tuple[float, float, float], float, bool]:
    """
    Extracts camera world position, vertical FOV (rad), and perspective status.
    Supports Perspective Free Viewport, Orthographic Free Viewport, and Scene Camera.
    """
    space_3d = cast("bpy.types.SpaceView3D | None", space_3d_in)
    region_3d = cast("bpy.types.RegionView3D | None", region_3d_in)
    region = cast("bpy.types.Region | None", region_in)
    if not region_3d:
        if scene and scene.camera:
            cam_pos = scene.camera.matrix_world.translation.copy()
        elif Vector:
            cam_pos = Vector((0.0, -5.0, 2.0))
        else:
            cam_pos = (0.0, -5.0, 2.0)
        return cam_pos, math.radians(60.0), True

    is_perspective = region_3d.is_perspective

    # Scene Camera View
    if region_3d.view_perspective == "CAMERA" and (not space_3d or not space_3d.use_local_camera):
        cam = (space_3d.camera if space_3d else None) or (scene.camera if scene else None)
        if cam and cam.type == "CAMERA" and scene:
            cam_pos = cam.matrix_world.translation.copy()
            cam_data = cast("bpy.types.Camera", cam.data)
            render = scene.render
            aspect = (render.resolution_x * render.pixel_aspect_x) / max(
                1.0, (render.resolution_y * render.pixel_aspect_y)
            )
            sensor_fit = cam_data.sensor_fit
            if sensor_fit == "AUTO":
                sensor_fit = "HORIZONTAL" if aspect >= 1.0 else "VERTICAL"

            if cam_data.type == "PERSP":
                if sensor_fit == "VERTICAL":
                    fov_v = cam_data.angle_y
                else:
                    fov_v = 2.0 * math.atan(math.tan(cam_data.angle / 2.0) / max(1e-4, aspect))
                return cam_pos, max(1e-4, fov_v), True
            else:
                return cam_pos, max(1e-3, cam_data.ortho_scale), False

    # Free Viewport Orbit / Pan View
    cam_pos = region_3d.view_matrix.inverted().translation.copy()

    if is_perspective:
        sensor_height = 24.0
        focal_mm = max(1.0, float(space_3d.lens) if space_3d else 50.0)
        h = max(1.0, float(region.height)) if region else 1080.0
        w = max(1.0, float(region.width)) if region else 1920.0
        aspect = w / h
        fov_v = 2.0 * math.atan((sensor_height / 2.0) / focal_mm)
        if aspect < 1.0:
            fov_v = fov_v / aspect
        return cam_pos, max(1e-4, fov_v), True
    else:
        ortho_extent = region_3d.view_distance * 2.0
        return cam_pos, max(1e-3, ortho_extent), False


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
        if not bpy:
            return
        bdata_cols = blend_data.collections if blend_data else None
        if not bdata_cols:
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
        all_coords = []

        for obj in coll_objs:
            if obj.type != "MESH":
                continue
            tier_idx = 0
            for i in range(10):
                if f"_LOD{i}" in obj.name:
                    tier_idx = i
                    break

            if tier_idx not in self.tier_objects:
                self.tier_objects[tier_idx] = []
            self.tier_objects[tier_idx].append(obj)
            self.tier_collections[tier_idx] = coll

            m_w = obj.matrix_world
            all_coords.extend([m_w @ v.co for v in obj.data.vertices])

        if not all_coords:
            self.is_valid = False
            return

        center, radius = compute_bounding_sphere(all_coords)
        self.center = center
        self.radius = max(0.01, radius)
        self.is_valid = True


def _ensure_collection_visible(
    coll: bpy.types.Collection | None,
    view_layer: bpy.types.ViewLayer | None,
) -> None:
    """Ensures collection and its ViewLayer LayerCollection are visible in the viewport."""
    if coll is not None:
        try:
            if coll.hide_viewport:
                coll.hide_viewport = False
        except (ReferenceError, AttributeError):
            return
    if view_layer is None or coll is None:
        return
    try:
        root_lc = view_layer.layer_collection
    except (ReferenceError, AttributeError):
        return
    if root_lc is None:
        return
    stack: list[bpy.types.LayerCollection] = [root_lc]
    while stack:
        lc = stack.pop()
        try:
            if lc.collection == coll:
                if lc.exclude:
                    lc.exclude = False
                if lc.hide_viewport:
                    lc.hide_viewport = False
            children = lc.children
            if children:
                stack.extend(list(children))
        except (ReferenceError, AttributeError, TypeError):
            continue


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


class LODSimulatorEngine:
    _tracked_assets: dict[str, LODAssetRecord] = {}

    @classmethod
    def _index_sibling_group(
        cls,
        root_name: str,
        lod0_coll: bpy.types.Collection,
        bdata_cols: bpy.types.bpy_prop_collection[bpy.types.Collection] | None,
        default_tiers_pct: list[float],
    ) -> None:
        """Indexes a {Root} / {Root}_LOD0 + {Root}_LOD1..7 (+ optional _LOD_Impostor) group."""
        record = LODAssetRecord(lod0_coll.name, root_name)
        all_coords = []

        l0_objs = [o for o in list(lod0_coll.objects) if o.type == "MESH" and not o.get("_is_collider", False)]
        if not l0_objs and lod0_coll.name != f"{root_name}_LOD0" and bdata_cols is not None:
            alt_c0 = bdata_cols.get(f"{root_name}_LOD0")
            if alt_c0 is not None:
                l0_objs = [o for o in list(alt_c0.objects) if o.type == "MESH" and not o.get("_is_collider", False)]
                if l0_objs:
                    record.tier_collections[0] = alt_c0
        if l0_objs:
            record.tier_objects[0] = l0_objs
            record.tier_collections.setdefault(0, lod0_coll)
            for o in l0_objs:
                m_d = cast("bpy.types.Mesh | None", o.data)
                if m_d is not None:
                    all_coords.extend([o.matrix_world @ v.co for v in m_d.vertices])

        for i in range(1, 11):
            s_c = bdata_cols.get(f"{root_name}_LOD{i}") if bdata_cols is not None else None
            if s_c is not None:
                s_objs = [o for o in list(s_c.objects) if o.type == "MESH" and not o.get("_is_collider", False)]
                if s_objs:
                    record.tier_objects[i] = s_objs
                    record.tier_collections[i] = s_c

        has_impostor_tier = any(
            bool(o.get("_is_impostor", False)) for objs in record.tier_objects.values() for o in objs
        )
        imp_c = (
            bdata_cols.get(f"{root_name}_LOD_Impostor") if (not has_impostor_tier and bdata_cols is not None) else None
        )
        if imp_c is not None:
            imp_objs = [o for o in list(imp_c.objects) if o.type == "MESH" and not o.get("_is_collider", False)]
            if imp_objs:
                imp_idx = (max(record.tier_objects.keys()) + 1) if record.tier_objects else 1
                record.tier_objects[imp_idx] = imp_objs
                record.tier_collections[imp_idx] = imp_c

        if all_coords:
            center, radius = compute_bounding_sphere(all_coords)
            record.center = center
            record.radius = max(0.01, radius)
            record.is_valid = True
            record.tier_screen_pcts = list(default_tiers_pct)
            cls._tracked_assets[root_name] = record

    @classmethod
    def index_scene_assets(
        cls,
        scene: bpy.types.Scene | None = None,
        *,
        blend_data: BlendData,
    ) -> int:
        if not bpy:
            return 0
        cls._tracked_assets.clear()

        default_tiers_pct = [100.0, 50.0, 25.0, 10.0, 5.0, 2.0, 0.5]
        sc_lod_tool = get_lod_tool(scene)
        sc_lods = sc_lod_tool.lods if sc_lod_tool is not None else ()
        if len(sc_lods) > 0:
            default_tiers_pct = [float(t.screen_size_pct) for t in sc_lods]

        scene_colls: set[bpy.types.Collection] = set()
        bdata_cols = blend_data.collections if blend_data else None

        if scene and scene.collection:

            def collect_children(p_coll: bpy.types.Collection | None) -> None:
                if p_coll is None:
                    return
                scene_colls.add(p_coll)
                for c in p_coll.children:
                    collect_children(c)

            collect_children(scene.collection)
        else:
            scene_colls = set(bdata_cols) if bdata_cols else set()

        # 1. Index Sibling Collections ({Root} or {Root}_LOD0 with {Root}_LOD1..k)
        for coll in sorted(scene_colls, key=lambda c: (c.name.endswith("_LOD0"), c.name)):
            if coll.name.endswith("_LOD0"):
                root_name = coll.name[:-5]
                if root_name in cls._tracked_assets:
                    continue
                has_siblings = (
                    (
                        any(bdata_cols.get(f"{root_name}_LOD{i}") is not None for i in range(1, 11))
                        or bdata_cols.get(f"{root_name}_LOD_Impostor") is not None
                    )
                    if bdata_cols is not None
                    else False
                )
                if has_siblings or coll.get("_is_lod_root", False):
                    cls._index_sibling_group(root_name, coll, bdata_cols, default_tiers_pct)
            elif not coll.name.endswith(tuple(f"_LOD{n}" for n in range(1, 11))) and not coll.name.endswith(
                ("_LODs", "_Colliders", "_LOD_Impostor")
            ):
                if coll.name in cls._tracked_assets:
                    continue
                has_siblings = (
                    (
                        any(bdata_cols.get(f"{coll.name}_LOD{i}") is not None for i in range(1, 11))
                        or bdata_cols.get(f"{coll.name}_LOD_Impostor") is not None
                    )
                    if bdata_cols is not None
                    else False
                )
                if has_siblings or coll.get("_is_lod_root", False):
                    cls._index_sibling_group(coll.name, coll, bdata_cols, default_tiers_pct)
            elif coll.name.endswith("_LODs"):
                root_name = coll.name[:-5]
                record = LODAssetRecord(coll.name, root_name)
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
        updates = []

        for _coll_name, record in cls._tracked_assets.items():
            if not record.is_valid or _is_record_stale(record):
                continue

            _sync_record_thresholds(record, scene)

            if virtual_override_pct is not None:
                target_tier = _evaluate_record_target_tier(record, virtual_override_pct)
                eff_dist = record.radius / max(0.001, (virtual_override_pct / 100.0) * math.tan(fov_v_rad / 2.0))
                screen_pct = virtual_override_pct
            else:
                d_eff = calculate_effective_distance_pure(cam_pos, record.center, record.radius)
                eff_dist = d_eff

                if is_perspective:
                    s_frac = record.radius / max(0.001, d_eff * math.tan(fov_v_rad / 2.0))
                    screen_pct = min(100.0, s_frac * 100.0)
                else:
                    s_frac = (2.0 * record.radius) / max(0.01, fov_v_rad)
                    screen_pct = min(100.0, s_frac * 100.0)

                target_tier = _evaluate_record_target_tier(record, screen_pct)

            record.current_tier = target_tier
            for tier_idx, objs in record.tier_objects.items():
                _ensure_collection_visible(record.tier_collections.get(tier_idx), view_layer)
                is_active = tier_idx == target_tier
                should_hide = not is_active

                for obj in objs:
                    try:
                        if obj.hide_get(view_layer=view_layer) != should_hide:
                            obj.hide_set(should_hide, view_layer=view_layer)
                    except (ReferenceError, AttributeError):
                        continue

            active_objs = record.tier_objects.get(target_tier, [])
            active_tris = 0
            for o in active_objs:
                try:
                    if o.type == "MESH" and o.data is not None:
                        active_tris += count_mesh_triangles(cast("bpy.types.Mesh", o.data))
                except (ReferenceError, AttributeError):
                    continue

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

    _visibility_snapshot: dict[str, bool] = {}

    @classmethod
    def evaluate_distance_scrub(
        cls,
        context: bpy.types.Context | None,
        distance_m: float,
        *,
        blend_data: BlendData,
    ) -> dict[str, Any]:
        """Evaluates and applies distance-based LOD tier visibility across tracked assets

        without requiring an active modal timer loop. Preserves previous visibility state
        via non-destructive snapshot.
        """
        if not bpy or not context:
            return {}

        if distance_m <= 0.0:
            cls.reset_distance_scrub(context, blend_data=blend_data)
            return {}

        scene = context.scene if context else None
        if not scene:
            return {}

        if not cls._tracked_assets or any(_is_record_stale(r) for r in cls._tracked_assets.values()):
            cls.index_scene_assets(scene, blend_data=blend_data)

        if not cls._tracked_assets:
            return {}

        view_layer = context.view_layer if context else None

        # 1. Take snapshot of original visibility state on initial transition from 0.0m
        if not cls._visibility_snapshot:
            cls._visibility_snapshot = _snapshot_tracked_visibility(cls._tracked_assets.values(), view_layer)

        # 2. Extract viewport or default camera parameters safely
        space_3d = None
        region_3d = None
        region = None
        wm = context.window_manager if context else None
        if wm and wm.windows:
            for window in wm.windows:
                screen = window.screen
                if not screen or not screen.areas:
                    continue
                for area in screen.areas:
                    if area.type == "VIEW_3D":
                        spaces = area.spaces
                        space_3d = spaces.active if spaces else None
                        for reg in area.regions or ():
                            if reg.type == "WINDOW":
                                region_3d = reg.data
                                region = reg
                                break
                        break
                if space_3d:
                    break

        _cam_pos, fov_v_rad, is_perspective = extract_viewport_camera_params(space_3d, region_3d, region, scene)

        # 3. Apply distance evaluation per-asset
        updates: list[dict[str, Any]] = []
        for record in cls._tracked_assets.values():
            if not record.is_valid:
                continue

            if is_perspective:
                s_frac = record.radius / max(0.001, distance_m * math.tan(fov_v_rad / 2.0))
                s_pct = min(100.0, max(0.01, s_frac * 100.0))
            else:
                s_frac = (2.0 * record.radius) / max(0.01, fov_v_rad)
                s_pct = min(100.0, max(0.01, s_frac * 100.0))

            target_tier = _evaluate_record_target_tier(record, s_pct)
            record.current_tier = target_tier

            for tier_idx, objs in record.tier_objects.items():
                _ensure_collection_visible(record.tier_collections.get(tier_idx), view_layer)
                is_active = tier_idx == target_tier
                should_hide = not is_active
                for obj in objs:
                    if obj.hide_get(view_layer=view_layer) != should_hide:
                        obj.hide_set(should_hide, view_layer=view_layer)

            active_objs = record.tier_objects.get(target_tier, [])
            active_tris = sum(
                count_mesh_triangles(cast("bpy.types.Mesh", o.data))
                for o in active_objs
                if o.type == "MESH" and o.data is not None
            )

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

        # Resolve primary focus asset (active or selected object match)
        primary = updates[0]
        act_obj = context.active_object if context else None
        if act_obj:
            for up in updates:
                rec = cls._tracked_assets.get(up["root_name"])
                if rec and any(act_obj in objs for objs in rec.tier_objects.values()):
                    primary = up
                    break

        return primary

    @classmethod
    def reset_distance_scrub(
        cls,
        context: bpy.types.Context | None,
        *,
        blend_data: BlendData,
    ) -> None:
        """Restores exact pre-scrub visibility state from snapshot."""
        if not bpy or not context:
            return
        bdata = blend_data
        resolved_objs: dict[str, Any] = {}
        if bdata:
            bdata_objs = bdata.objects
        else:
            for record in cls._tracked_assets.values():
                for t_objs in record.tier_objects.values():
                    for o in t_objs:
                        resolved_objs[o.name] = o
            bdata_objs = resolved_objs

        view_layer = context.view_layer if context else None
        if cls._visibility_snapshot:
            for obj_name, was_hidden in cls._visibility_snapshot.items():
                obj = bdata_objs.get(obj_name)
                if obj and obj.hide_get(view_layer=view_layer) != was_hidden:
                    obj.hide_set(was_hidden, view_layer=view_layer)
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
                    try:
                        if obj.hide_get(view_layer=view_layer) != should_hide:
                            obj.hide_set(should_hide, view_layer=view_layer)
                    except (ReferenceError, AttributeError):
                        continue

    @classmethod
    def restore_all_visibility(cls, context: bpy.types.Context | None):
        if not bpy or not context:
            return
        view_layer = context.view_layer
        for record in cls._tracked_assets.values():
            for objs in record.tier_objects.values():
                for obj in objs:
                    if obj.hide_get(view_layer=view_layer):
                        obj.hide_set(False, view_layer=view_layer)
