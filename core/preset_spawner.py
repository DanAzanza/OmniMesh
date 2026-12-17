"""
OmniMesh Vehicle & Asset Config Preset Spawning Subsystem.
Instantiates vehicle spatial markers, lights, cameras, exits, and engines from preset definitions
into the active asset collection hierarchy ({AssetName}_Config -> _Spatial, _Lights, _Cameras).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import logging
import math
from typing import TYPE_CHECKING, Any, Literal, cast
import uuid

from .compat import Vector, invert_matrix_or_none, remove_datablock_safe
from .exceptions import DependencyInjectionError, OmniMeshError
from .hierarchy import get_or_create_engine_import_collection, safe_remove_collection_objects
from .preset_anchor import compute_preset_anchor_position

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import bpy
    from bpy.types import BlendData
    from mathutils import Euler
else:
    try:
        import bpy
        from mathutils import Euler
    except ImportError:
        bpy = None
        Euler = None
    BlendData = object

_EmptyDisplayType = Literal["PLAIN_AXES", "CIRCLE", "CUBE", "SINGLE_ARROW", "SPHERE"]
_HALF_PI = math.pi * 0.5
_DATUM_ID = "WEIGHT_AND_BALANCE:reference_datum_position"
_WHEEL_TOKEN_MATCHES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("nose",), "WHEEL_NOSE"),
    (("front_l", "_fl"), "WHEEL_FRONT_L"),
    (("front_r", "_fr"), "WHEEL_FRONT_R"),
    (("rear_l", "_rl"), "WHEEL_REAR_L"),
    (("rear_r", "_rr"), "WHEEL_REAR_R"),
    (("tail",), "WHEEL_TAIL"),
    (("left",), "WHEEL_LEFT"),
    (("right",), "WHEEL_RIGHT"),
)


@dataclass(frozen=True, slots=True)
class _SimpleMarkerSpec:
    display_type: _EmptyDisplayType
    display_size: float
    default_anchor: str
    default_name: str
    section: str
    msfs_type: str
    int_fields: tuple[tuple[str, str, int], ...] = ()
    float_fields: tuple[tuple[str, str, float], ...] = ()
    str_fields: tuple[tuple[str, str, str], ...] = ()


_MARKER_SPECS: dict[str, _SimpleMarkerSpec] = {
    "exits": _SimpleMarkerSpec(
        "CUBE",
        0.4,
        "AABB_CENTER",
        "Exit",
        "EXITS",
        "EXIT",
        int_fields=(("msfs_exit_type", "exit_type", 0),),
        float_fields=(("msfs_open_rate", "open_rate", 0.5),),
    ),
    "engines": _SimpleMarkerSpec(
        "SINGLE_ARROW",
        0.6,
        "EXTREMA_NOSE",
        "Engine",
        "GENERALENGINEDATA",
        "ENGINE",
        int_fields=(("msfs_engine_index", "engine_index", 1), ("msfs_engine_type", "engine_type", 0)),
    ),
    "station_loads": _SimpleMarkerSpec(
        "SPHERE",
        0.25,
        "EXTREMA_COCKPIT",
        "Station",
        "WEIGHT_AND_BALANCE",
        "PAYLOAD_STATION",
        int_fields=(("msfs_station_type", "station_type", 0),),
        float_fields=(("msfs_weight_lbs", "weight_lbs", 170.0),),
        str_fields=(("msfs_station_name", "station_name", ""),),
    ),
}


@dataclass(frozen=True, slots=True)
class _SpawnFlags:
    spatial: bool
    lights: bool
    cameras: bool
    exits: bool
    engines: bool
    interactions: bool


@dataclass(slots=True)
class _SpawnEnv:
    context: bpy.types.Context
    blend_data: BlendData
    asset_name: str
    anchor_fn: Callable[[str, list[float]], Vector]
    detected_wheels: dict[str, tuple[float, float, float]]
    existing_ids: set[str]
    created_objs: list[bpy.types.Object]


def _cfg_flag(cfg_props: object, name: str) -> bool:
    """Reads an optional boolean category filter toggle from preset spawn config."""
    return bool(getattr(cfg_props, name, True)) if cfg_props is not None else True


def _create_config_empty(
    bdata_objs: bpy.types.BlendDataObjects,
    name: str,
    display_type: _EmptyDisplayType,
    display_size: float,
    location: Vector | tuple[float, float, float],
    meta: tuple[str, str, str, str],
    target_col: bpy.types.Collection | None,
) -> bpy.types.Object:
    """Creates a standardized OmniMesh config marker Empty and links it into target_col."""
    msfs_id, section, key, msfs_type = meta
    obj = bdata_objs.new(name, None)
    obj.empty_display_type = display_type
    obj.empty_display_size = display_size
    obj.location = location
    obj["_omnimesh_role"] = "CONFIG_MARKER"
    obj["msfs_id"], obj["msfs_section"], obj["msfs_key"], obj["msfs_type"] = msfs_id, section, key, msfs_type
    if target_col is not None and target_col.objects is not None:
        target_col.objects.link(obj)
    return obj


def _match_detected_wheel(
    item: dict[str, Any],
    detected_wheels: dict[str, tuple[float, float, float]] | None,
) -> tuple[float, float, float] | None:
    """Matches a Class 1 preset contact point against detected wheel submesh bottom positions."""
    if item.get("point_class") != 1 or not detected_wheels:
        return None
    anchor_name = str(item.get("anchor", ""))
    if anchor_name in detected_wheels:
        return detected_wheels[anchor_name]
    item_text = f"{item.get('name', '')} {item.get('id', '')}".lower()
    for needles, wheel_key in _WHEEL_TOKEN_MATCHES:
        if wheel_key in detected_wheels and any(tok in item_text for tok in needles):
            return detected_wheels[wheel_key]
    return None


def _derive_camera_item_id(item: dict[str, Any], ordinal: int) -> str:
    """Returns explicit camera item ID or derives a deterministic ID for presets lacking 'id'."""
    explicit_id = str(item.get("id", "")).strip()
    if explicit_id:
        return explicit_id
    if "index" in item:
        return f"CAMERAS:CameraDefinition.{item['index']}"
    title_or_name = str(item.get("title") or item.get("name") or f"cam_{ordinal}").strip()
    return f"CAMERAS:{title_or_name}"


class ConfigPresetSpawner:
    """Instantiates preset configuration objects into standardized collections."""

    @classmethod
    def _parent_to_datum(cls, obj: bpy.types.Object, datum_obj: bpy.types.Object | None) -> None:
        """Safely parents obj to datum_obj preserving world transform."""
        if datum_obj is None or obj == datum_obj:
            return
        obj.parent = datum_obj
        inv = invert_matrix_or_none(datum_obj.matrix_world)
        if inv is not None:
            obj.matrix_parent_inverse = inv

    @classmethod
    def _record_spawned(
        cls,
        obj: bpy.types.Object,
        datum_obj: bpy.types.Object | None,
        env: _SpawnEnv,
        item_id: str,
    ) -> None:
        """Parents spawned empty to datum and tracks item_id/object for deduplication and rollback."""
        cls._parent_to_datum(obj, datum_obj)
        env.existing_ids.add(item_id)
        env.created_objs.append(obj)

    @classmethod
    def _spawn_datum_if_missing(
        cls,
        env: _SpawnEnv,
        spatial_col: bpy.types.Collection | None,
    ) -> tuple[bpy.types.Object | None, int]:
        """Ensures the datum reference empty exists in spatial_col."""
        for o in spatial_col.objects if spatial_col is not None else ():
            if o.get("msfs_id") == _DATUM_ID:
                return o, 0
        bdata_objs = env.blend_data.objects
        if bdata_objs is None:
            return None, 0

        datum_pos = env.anchor_fn("AABB_ORIGIN", [0.0, 0.0, 0.0])
        meta = (_DATUM_ID, "WEIGHT_AND_BALANCE", "reference_datum_position", "DATUM")
        datum_obj = _create_config_empty(
            bdata_objs, f"{env.asset_name}_Datum", "PLAIN_AXES", 1.0, datum_pos, meta, spatial_col
        )
        env.existing_ids.add(_DATUM_ID)
        env.created_objs.append(datum_obj)
        return datum_obj, 1

    @classmethod
    def _spawn_spatial_points(
        cls,
        env: _SpawnEnv,
        items: list[dict[str, Any]],
        spatial_col: bpy.types.Collection | None,
        datum_obj: bpy.types.Object | None,
    ) -> int:
        """Spawns spatial contact points and markers, snapping Class 1 points to detected tire bottoms."""
        bdata_objs = env.blend_data.objects
        if bdata_objs is None:
            return 0
        count = 0
        for item in items:
            item_id = item.get("id", "")
            if not item_id or item_id in env.existing_ids or item_id == _DATUM_ID:
                continue

            matched = _match_detected_wheel(item, env.detected_wheels)
            pos = (
                Vector(matched)
                if matched is not None
                else env.anchor_fn(item.get("anchor", "AABB_CENTER"), item.get("offset_normalized", [0.0, 0.0, 0.0]))
            )
            is_c1 = item.get("point_class") == 1
            meta = (
                item_id,
                item.get("section", "CONTACT_POINTS"),
                item.get("key", ""),
                item.get("point_type", "CONTACT_POINT"),
            )
            obj = _create_config_empty(
                bdata_objs,
                f"{env.asset_name}_{item.get('name', 'Point')}",
                "CIRCLE" if is_c1 else "PLAIN_AXES",
                0.3 if is_c1 else 0.2,
                pos,
                meta,
                spatial_col,
            )
            if "point_class" in item:
                pt_class = int(item["point_class"])
                obj["msfs_class"], obj["msfs_point_class"] = pt_class, pt_class
            if "default_properties" in item:
                obj["msfs_raw_properties"] = list(item["default_properties"])

            cls._record_spawned(obj, datum_obj, env, item_id)
            count += 1
        return count

    @classmethod
    def _spawn_simple_markers(
        cls,
        env: _SpawnEnv,
        category_key: str,
        items: list[dict[str, Any]],
        spatial_col: bpy.types.Collection | None,
        datum_obj: bpy.types.Object | None,
    ) -> int:
        """Spawns exits, engines, or payload stations described by _MARKER_SPECS."""
        bdata_objs = env.blend_data.objects
        if bdata_objs is None:
            return 0
        spec = _MARKER_SPECS[category_key]
        count = 0
        for item in items:
            item_id = item.get("id", "")
            if not item_id or item_id in env.existing_ids:
                continue
            pos = env.anchor_fn(item.get("anchor", spec.default_anchor), item.get("offset_normalized", [0.0, 0.0, 0.0]))
            meta = (item_id, spec.section, item.get("key", ""), spec.msfs_type)
            obj = _create_config_empty(
                bdata_objs,
                f"{env.asset_name}_{item.get('name', spec.default_name)}",
                spec.display_type,
                spec.display_size,
                pos,
                meta,
                spatial_col,
            )
            for prop_key, item_key, default in spec.int_fields:
                obj[prop_key] = int(item.get(item_key, default))
            for prop_key, item_key, default in spec.float_fields:
                obj[prop_key] = float(item.get(item_key, default))
            for prop_key, item_key, default in spec.str_fields:
                obj[prop_key] = str(item.get(item_key, default))
            cls._record_spawned(obj, datum_obj, env, item_id)
            count += 1
        return count

    @classmethod
    def _spawn_interactions(
        cls,
        context: bpy.types.Context | None,
        asset_name: str,
        items: list[dict[str, Any]],
        *,
        blend_data: BlendData,
        created_objs: list[bpy.types.Object] | None = None,
    ) -> int:
        """Spawns interaction volumes from preset if defined."""
        from .interaction_volumes import create_interaction_volume

        count = 0
        for item in items:
            i_name = item.get("name", "Interaction")
            try:
                vol = create_interaction_volume(
                    context=context,
                    asset_name=asset_name,
                    name=i_name,
                    shape=item.get("shape", "BOX"),
                    role=item.get("role", "BUTTON"),
                    size=item.get("size", (0.08, 0.08, 0.08)),
                    blend_data=blend_data,
                )
            except (RuntimeError, ValueError, AttributeError, TypeError) as exc:
                raise OmniMeshError(f"Failed spawning interaction '{i_name}' from preset: {exc}") from exc
            if vol is None:
                continue
            count += 1
            if created_objs is not None:
                created_objs.append(vol)
        return count

    @classmethod
    def _spawn_lights(
        cls,
        env: _SpawnEnv,
        items: list[dict[str, Any]],
        lights_col: bpy.types.Collection | None,
    ) -> int:
        """Spawns lighting objects from preset."""
        bdata_objs, bdata_lights = env.blend_data.objects, env.blend_data.lights
        if bdata_objs is None or bdata_lights is None:
            return 0
        count = 0
        for item in items:
            item_id = item.get("id", "")
            if not item_id or item_id in env.existing_ids:
                continue
            pos = env.anchor_fn(item.get("anchor", "AABB_CENTER"), item.get("offset_normalized", [0.0, 0.0, 0.0]))
            p_name = f"{env.asset_name}_{item.get('name', 'Light')}"
            l_type = int(item.get("light_type", item.get("type", 1)))
            is_spot = l_type in (5, 6)
            light_data = bdata_lights.new(name=p_name, type="SPOT" if is_spot else "POINT")

            raw_col = list(item.get("color", [1.0, 1.0, 1.0]))
            light_data.color = (
                float(raw_col[0]) if len(raw_col) > 0 else 1.0,
                float(raw_col[1]) if len(raw_col) > 1 else 1.0,
                float(raw_col[2]) if len(raw_col) > 2 else 1.0,
            )
            cast("bpy.types.PointLight", light_data).energy = 250.0 if is_spot else 15.0

            light_obj = bdata_objs.new(p_name, light_data)
            light_obj.location = pos
            if is_spot:
                rot = (_HALF_PI, 0.0, 0.0)
                light_obj.rotation_euler = Euler(rot, "XYZ") if Euler else rot
            light_obj["_omnimesh_role"] = "CONFIG_MARKER"
            light_obj["msfs_id"], light_obj["msfs_section"] = item_id, "LIGHTS"
            light_obj["msfs_key"], light_obj["msfs_type"] = item.get("key", ""), "LIGHT"
            light_obj["msfs_light_type"] = l_type
            if lights_col is not None and lights_col.objects is not None:
                lights_col.objects.link(light_obj)
            cls._record_spawned(light_obj, None, env, item_id)
            count += 1
        return count

    @classmethod
    def _ensure_eyepoint(
        cls,
        env: _SpawnEnv,
        bdata_objs: bpy.types.BlendDataObjects,
        cameras_col: bpy.types.Collection | None,
    ) -> tuple[bpy.types.Object, int]:
        """Retrieves or spawns the CAMERAS:eyepoint marker Empty in cameras_col."""
        eyepoint_id = "CAMERAS:eyepoint"
        for o in cameras_col.objects if cameras_col is not None else ():
            if o.get("msfs_id") == eyepoint_id:
                return o, 0
        eye_pos = env.anchor_fn("COCKPIT_ESTIMATE", [0.0, 0.0, 0.0])
        meta = (eyepoint_id, "VIEWS", "eyepoint", "EYEPOINT")
        eyepoint_obj = _create_config_empty(
            bdata_objs, f"{env.asset_name}_Eyepoint", "PLAIN_AXES", 0.3, eye_pos, meta, cameras_col
        )
        cls._record_spawned(eyepoint_obj, None, env, eyepoint_id)
        return eyepoint_obj, 1

    @classmethod
    def _spawn_cameras(
        cls,
        env: _SpawnEnv,
        items: list[dict[str, Any]],
        cameras_col: bpy.types.Collection | None,
    ) -> int:
        """Spawns cameras and ensures eyepoint marker exists."""
        bdata_objs, bdata_cams = env.blend_data.objects, env.blend_data.cameras
        if bdata_objs is None or bdata_cams is None:
            return 0

        eyepoint_obj, count = cls._ensure_eyepoint(env, bdata_objs, cameras_col)
        for idx, item in enumerate(items):
            item_id = _derive_camera_item_id(item, idx)
            if item_id in env.existing_ids or item_id == "CAMERAS:eyepoint":
                continue

            cam_name = f"{env.asset_name}_{item.get('name') or item.get('title') or 'Camera'}"
            cam_data = bdata_cams.new(cam_name)
            cam_data.lens = 28.0
            cam_obj = bdata_objs.new(cam_name, cam_data)

            base_pos = (
                eyepoint_obj.location
                if item.get("parent_to_eyepoint", False)
                else env.anchor_fn(
                    item.get("anchor", "COCKPIT_ESTIMATE"), item.get("offset_normalized", [0.0, 0.0, 0.0])
                )
            )
            off_m = item.get("offset_m")
            cam_obj.location = (
                Vector(
                    (
                        float(base_pos[0]) + float(off_m[0]),
                        float(base_pos[1]) + float(off_m[1]),
                        float(base_pos[2]) + float(off_m[2]),
                    )
                )
                if isinstance(off_m, (list, tuple)) and len(off_m) >= 3
                else base_pos
            )
            cam_rot = (_HALF_PI, 0.0, 0.0)
            cam_obj.rotation_euler = Euler(cam_rot, "XYZ") if Euler else cam_rot
            cam_obj["_omnimesh_role"] = "CONFIG_MARKER"
            cam_obj["msfs_id"], cam_obj["msfs_section"] = item_id, "CAMERAS"
            cam_obj["msfs_title"] = item.get("title", "Camera")
            cam_obj["msfs_guid"] = f"{{{uuid.uuid4()}}}"
            cam_obj["msfs_origin"] = item.get("origin", "Virtual Cockpit")
            cam_obj["msfs_category"] = item.get("category", "Cockpit")
            cam_obj["msfs_subcategory"] = item.get("subcategory", "Pilot")
            if cameras_col is not None and cameras_col.objects is not None:
                cameras_col.objects.link(cam_obj)
            cls._record_spawned(cam_obj, None, env, item_id)
            count += 1
        return count

    @staticmethod
    def _compute_geometry_context(
        context: bpy.types.Context,
        asset_name: str,
        preset_data: dict[str, Any],
        blend_data: BlendData,
        get_base_meshes_fn: Callable[[bpy.types.Context | None, str], list[bpy.types.Object]] | None,
    ) -> tuple[Callable[[str, list[float]], Vector], dict[str, tuple[float, float, float]]]:
        """Computes extrema, wheels, and bounds for the asset and returns (anchor_fn, detected_wheels)."""
        from .asset_scanner import get_asset_base_meshes
        from .vehicle_geometry import (
            detect_airframe_extrema,
            detect_ground_vehicle_extrema,
            detect_wheel_submeshes,
            extract_world_vertices_numpy,
        )

        base_meshes = (
            get_base_meshes_fn(context, asset_name)
            if get_base_meshes_fn is not None
            else get_asset_base_meshes(context, asset_name, blend_data=blend_data)
        )
        extrema: dict[str, tuple[float, float, float]] = {}
        detected_wheels: dict[str, tuple[float, float, float]] = {}
        bbox_min, bbox_max = Vector((-5.0, -5.0, -1.0)), Vector((5.0, 5.0, 3.0))

        if base_meshes:
            try:
                coords = extract_world_vertices_numpy(base_meshes)
                if coords.shape[0] >= 4:
                    archetype = str(preset_data.get("archetype", "")).lower()
                    extrema = (
                        detect_ground_vehicle_extrema(coords)
                        if ("car" in archetype or "ground" in archetype)
                        else detect_airframe_extrema(coords)
                    )
                    bbox_min = Vector((float(coords[:, 0].min()), float(coords[:, 1].min()), float(coords[:, 2].min())))
                    bbox_max = Vector((float(coords[:, 0].max()), float(coords[:, 1].max()), float(coords[:, 2].max())))
                detected_wheels = detect_wheel_submeshes(base_meshes)
            except (RuntimeError, ValueError, AttributeError, TypeError) as exc:
                raise OmniMeshError(f"Could not compute geometry extrema for '{asset_name}': {exc}") from exc

        def anchor_fn(anchor_name: str, offset_norm: list[float]) -> Vector:
            return compute_preset_anchor_position(
                anchor_name, offset_norm, extrema, bbox_min, bbox_max, detected_wheels
            )

        return anchor_fn, detected_wheels

    @staticmethod
    def _clear_enabled_categories(
        bpy_module: object,
        blend_data: BlendData,
        cols: tuple[
            bpy.types.Collection | None,
            bpy.types.Collection | None,
            bpy.types.Collection | None,
            bpy.types.Collection | None,
        ],
        flags: _SpawnFlags,
    ) -> set[str]:
        """Removes objects in enabled categories (Smart Replace) and returns surviving msfs_id values."""
        spatial_col, lights_col, cameras_col, interact_col = cols
        if spatial_col is not None:

            def _spatial_predicate(o: bpy.types.Object) -> bool:
                m_type, m_sec = str(o.get("msfs_type", "")), str(o.get("msfs_section", ""))
                if flags.spatial and (
                    m_type in ("CONTACT_POINT", "PAYLOAD_STATION", "DATUM", "CG")
                    or m_sec in ("CONTACT_POINTS", "WEIGHT_AND_BALANCE", "FUEL")
                ):
                    return True
                return (flags.exits and (m_type == "EXIT" or m_sec == "EXITS")) or (
                    flags.engines and (m_type == "ENGINE" or m_sec == "GENERALENGINEDATA")
                )

            safe_remove_collection_objects(
                spatial_col, bpy_module=bpy_module, predicate=_spatial_predicate, blend_data=blend_data
            )

        for col, enabled in (
            (lights_col, flags.lights),
            (cameras_col, flags.cameras),
            (interact_col, flags.interactions),
        ):
            if col is not None and enabled:
                safe_remove_collection_objects(col, bpy_module=bpy_module, blend_data=blend_data)

        return {
            str(mid)
            for col in cols
            if col is not None and col.objects is not None
            for o in col.objects
            if (mid := o.get("msfs_id"))
        }

    @classmethod
    def spawn_preset_objects(
        cls,
        context: bpy.types.Context | None,
        asset_name: str,
        preset_data: dict[str, Any],
        cfg_props: object = None,
        *,
        blend_data: BlendData,
        bpy_module: object = None,
        get_base_meshes_fn: Callable[[bpy.types.Context | None, str], list[bpy.types.Object]] | None = None,
        get_import_collection_fn: Callable[
            [bpy.types.Context | bpy.types.Scene | None, str, str], bpy.types.Collection | None
        ]
        | None = None,
    ) -> int:
        """Coordinates Smart Replace and instantiation of config markers from preset_data."""
        if blend_data is None:
            raise DependencyInjectionError("spawn_preset_objects requires explicit blend_data injection.")
        _bpy: object = bpy_module if bpy_module is not None else bpy
        if not _bpy or not context:
            return 0

        anchor_fn, detected_wheels = cls._compute_geometry_context(
            context, asset_name, preset_data, blend_data, get_base_meshes_fn
        )
        col_fn = get_import_collection_fn or (
            lambda ctx, name, role: get_or_create_engine_import_collection(ctx, name, role, blend_data=blend_data)
        )
        cols = (
            col_fn(context, asset_name, "SPATIAL"),
            col_fn(context, asset_name, "LIGHTS"),
            col_fn(context, asset_name, "CAMERAS"),
            col_fn(context, asset_name, "INTERACTIONS"),
        )
        flags = _SpawnFlags(
            spatial=_cfg_flag(cfg_props, "include_spatial"),
            lights=_cfg_flag(cfg_props, "include_lights"),
            cameras=_cfg_flag(cfg_props, "include_cameras"),
            exits=_cfg_flag(cfg_props, "include_exits"),
            engines=_cfg_flag(cfg_props, "include_engines"),
            interactions=_cfg_flag(cfg_props, "include_interactions"),
        )
        existing_ids = cls._clear_enabled_categories(_bpy, blend_data, cols, flags)
        env = _SpawnEnv(context, blend_data, asset_name, anchor_fn, detected_wheels, existing_ids, [])
        return cls._run_spawn_sequence(env, preset_data, cols[:3], flags)

    @classmethod
    def _run_spawn_sequence(
        cls,
        env: _SpawnEnv,
        preset_data: dict[str, Any],
        cols: tuple[bpy.types.Collection | None, bpy.types.Collection | None, bpy.types.Collection | None],
        flags: _SpawnFlags,
    ) -> int:
        """Executes enabled section spawners with atomic rollback of newly created objects on failure."""
        spatial_col, lights_col, cameras_col = cols
        total_added = 0
        datum_obj: bpy.types.Object | None = None
        try:
            if flags.spatial or flags.exits or flags.engines:
                datum_obj, datum_added = cls._spawn_datum_if_missing(env, spatial_col)
                total_added += datum_added
                if datum_added > 0 and env.context.view_layer is not None:
                    env.context.view_layer.update()

            if flags.spatial:
                total_added += cls._spawn_spatial_points(env, preset_data.get("spatial", []), spatial_col, datum_obj)
                total_added += cls._spawn_simple_markers(
                    env, "station_loads", preset_data.get("station_loads", []), spatial_col, datum_obj
                )
            if flags.exits:
                total_added += cls._spawn_simple_markers(
                    env, "exits", preset_data.get("exits", []), spatial_col, datum_obj
                )
            if flags.engines:
                total_added += cls._spawn_simple_markers(
                    env, "engines", preset_data.get("engines", []), spatial_col, datum_obj
                )
            if flags.interactions:
                total_added += cls._spawn_interactions(
                    env.context,
                    env.asset_name,
                    preset_data.get("interactions", []),
                    blend_data=env.blend_data,
                    created_objs=env.created_objs,
                )
            if flags.lights:
                total_added += cls._spawn_lights(env, preset_data.get("lights", []), lights_col)
            if flags.cameras:
                total_added += cls._spawn_cameras(env, preset_data.get("cameras", []), cameras_col)
        except (RuntimeError, ValueError, AttributeError, TypeError, OmniMeshError):
            cls._rollback_created_objects(env.blend_data, env.created_objs)
            raise
        return total_added

    @staticmethod
    def _rollback_created_objects(blend_data: BlendData, created_objs: list[bpy.types.Object]) -> None:
        """Removes partially created objects when preset spawning fails mid-sequence."""
        bdata_objs = blend_data.objects
        if bdata_objs is None:
            return
        for created in created_objs:
            remove_datablock_safe(bdata_objs, created, do_unlink=True, label=f"rollback preset obj {created.name}")
