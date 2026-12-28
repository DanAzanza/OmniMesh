"""GUI-Blender Visual QA Capture Worker (deterministic, no VLM/MCP dependencies).

Executed inside a real GUI Blender window via `scripts/run_visual_qa.py`.
Pure-Python evaluation helpers live in `scripts/visual_qa_metrics.py`.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import contextlib
import json
import logging
import math
import os
from pathlib import Path
import sys
import traceback
from typing import Protocol, cast

import numpy as np


class _PanelCategoryRegionProto(Protocol):
    active_panel_category: str


class _ColorspaceNameProto(Protocol):
    name: str


class _OmniMeshOpsProto(Protocol):
    def analyze_and_configure(self) -> set[str]: ...
    def generate_all(self) -> set[str]: ...
    def solo_lod_tier(self, *, tier_index: int) -> set[str]: ...
    def toggle_side_by_side(self) -> set[str]: ...


class _BpyOpsWithOmniMeshProto(Protocol):
    omnimesh: _OmniMeshOpsProto


logger = logging.getLogger(__name__)

_UI_CAPTURES: tuple[tuple[str, str, str | None], ...] = (
    ("01_ui_lods_simple.png", "LODS", "SIMPLE"),
    ("02_ui_lods_advanced.png", "LODS", "ADVANCED"),
    ("03_ui_modify.png", "MODIFY", None),
    ("04_ui_export.png", "EXPORT", None),
)
_BASELINE_FILES: tuple[str, ...] = (
    "lod_contact_sheet.png",
    "01_ui_lods_simple.png",
    "02_ui_lods_advanced.png",
    "03_ui_modify.png",
    "04_ui_export.png",
)
_MAX_CONTACT_SHEET_TIERS = 5
_RENDER_SIZE = 768
_WIRE_SHADE: dict[str, object] = {
    "type": "SOLID",
    "light": "STUDIO",
    "color_type": "MATERIAL",
    "background_type": "THEME",
}
_SIL_SHADE: dict[str, object] = {
    "type": "SOLID",
    "light": "FLAT",
    "color_type": "SINGLE",
    "single_color": (1.0, 1.0, 1.0),
    "background_type": "VIEWPORT",
    "background_color": (0.0, 0.0, 0.0),
}
_OVERLAY_KEYS: tuple[str, ...] = (
    "show_overlays",
    "show_wireframes",
    "show_floor",
    "show_axis_x",
    "show_axis_y",
    "show_cursor",
    "show_outline_selected",
    "show_relationship_lines",
    "show_text",
    "show_stats",
)
_CAM_VIEWS: tuple[tuple[str, float, float], ...] = (
    ("view_34", 38.0, 25.0),
    ("view_side", 90.0, 8.0),
)


def _save_attrs(obj: object, names: tuple[str, ...]) -> dict[str, object]:
    return {
        name: tuple(v) if name.endswith("_color") and (v := getattr(obj, name)) is not None else getattr(obj, name)
        for name in names
    }


def _restore_attrs(obj: object, saved: dict[str, object]) -> None:
    for name, val in saved.items():
        setattr(obj, name, val)


def _parse_worker_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="OmniMesh GUI-Blender Visual QA worker.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--blend-file", type=Path, default=None)
    parser.add_argument("--preset", type=str, default="")
    parser.add_argument("--baselines-dir", type=Path, default=None)
    parser.add_argument("--update-baselines", action="store_true")
    parser.add_argument("--no-baseline-check", action="store_true")
    return parser.parse_args(argv)


def _run_gui_worker() -> None:
    """Execute the timer-driven Visual QA capture state machine inside GUI Blender."""
    import bmesh
    import bpy
    import mathutils

    args = _parse_worker_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    repo_root = os.environ.get("OMNIMESH_QA_REPO_ROOT") or str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    import __init__ as omnimesh
    from core import occlusion as occlusion_mod
    from core.gpu_occlusion import render_visible_face_counts
    from core.lod_presets import DEFAULT_LOD_PRESET_ID, LODPresetManager
    from core.material_presets import create_or_update_material_preset
    from ui.properties.guards import StateRestorationGuard
    from ui.properties.lod_properties import sync_preset_tiers_from_preset
    from scripts.visual_qa_metrics import (
        build_contact_sheet_rgba,
        compute_bbox_drift_pct,
        compute_silhouette_iou,
        crop_rgba_region,
        evaluate_deterministic_alerts,
        extract_silhouette_mask,
        render_qa_summary_md,
        run_baseline_step,
        to_int,
    )
    from tests.in_blender.mesh_health import inspect_collection_mesh_health, snapshot_lod0_state

    def _disable_splash() -> None:
        if bpy.context.preferences is not None:
            bpy.context.preferences.view.show_splash = False

    _disable_splash()
    with contextlib.suppress(RuntimeError, AttributeError, ValueError):
        omnimesh.unregister()
    omnimesh.register()

    def _fail_and_quit(exc: BaseException) -> None:
        tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        (output_dir / "qa_error.txt").write_text(tb, encoding="utf-8")
        print(f"[ERROR] Visual QA worker failed:\n{tb}", file=sys.stderr)
        bpy.ops.wm.quit_blender()

    def _free_image(img: bpy.types.Image) -> None:
        with contextlib.suppress(AttributeError, RuntimeError):
            img.buffers_free()
        bpy.data.images.remove(img, do_unlink=True)

    def _load_png_rgba(path: Path) -> np.ndarray:
        img = bpy.data.images.load(str(path), check_existing=False)
        try:
            if img.colorspace_settings is not None:
                cast("_ColorspaceNameProto", img.colorspace_settings).name = "Non-Color"
            size = cast("Sequence[int]", img.size)
            width, height = int(size[0]), int(size[1])
            buf = np.empty(width * height * 4, dtype=np.float32)
            img.pixels.foreach_get(buf)
            return buf.reshape((height, width, 4))
        finally:
            _free_image(img)

    def _save_png_rgba(path: Path, rgba: np.ndarray) -> None:
        arr = np.ascontiguousarray(rgba, dtype=np.float32)
        height, width = int(arr.shape[0]), int(arr.shape[1])
        img = bpy.data.images.new(name=f"_qa_{path.stem}", width=width, height=height, alpha=True)
        try:
            if img.colorspace_settings is not None:
                cast("_ColorspaceNameProto", img.colorspace_settings).name = "Non-Color"
            img.pixels.foreach_set(cast("Sequence[float]", arr.ravel()))
            img.filepath_raw = str(path)
            img.file_format = "PNG"
            img.save()
        finally:
            _free_image(img)

    def _find_view3d_context() -> tuple[
        bpy.types.Window | None,
        bpy.types.Area | None,
        bpy.types.SpaceView3D | None,
        bpy.types.Region | None,
        bpy.types.Region | None,
    ]:
        wm = bpy.context.window_manager
        if wm is None:
            return None, None, None, None, None
        for win in wm.windows:
            if win.screen is None:
                continue
            for area in win.screen.areas:
                if area.type != "VIEW_3D" or not isinstance(area.spaces.active, bpy.types.SpaceView3D):
                    continue
                win_reg = next((r for r in area.regions if r.type == "WINDOW"), None)
                ui_reg = next((r for r in area.regions if r.type == "UI"), None)
                return win, area, area.spaces.active, win_reg, ui_reg
        return None, None, None, None, None

    def _configure_viewport(*, target: tuple[float, float, float] = (0.0, 0.0, 0.25), dist: float = 5.5) -> None:
        _win, area, space, _win_reg, ui_reg = _find_view3d_context()
        if area is None or space is None:
            return
        space.show_region_ui = True
        space.shading.type = "SOLID"
        space.shading.color_type = "MATERIAL"
        if space.region_3d is not None:
            space.region_3d.view_perspective = "PERSP"
            space.region_3d.view_location = mathutils.Vector(target)
            space.region_3d.view_distance = dist
            space.region_3d.view_rotation = mathutils.Euler(
                (math.radians(65.0), 0.0, math.radians(38.0)), "XYZ"
            ).to_quaternion()
        if ui_reg is not None:
            with contextlib.suppress(AttributeError, TypeError, ValueError):
                cast("_PanelCategoryRegionProto", ui_reg).active_panel_category = "OmniMesh"
        area.tag_redraw()

    def _compute_world_bounds(
        coll: bpy.types.Collection | None,
    ) -> tuple[mathutils.Vector, float, tuple[float, float, float] | None]:
        if coll is None:
            return mathutils.Vector((0.0, 0.0, 0.0)), 1.0, None
        mins = [float("inf"), float("inf"), float("inf")]
        maxs = [float("-inf"), float("-inf"), float("-inf")]
        found = False
        for obj in coll.objects:
            if obj.type != "MESH":
                continue
            found = True
            for corner in obj.bound_box:
                wp = obj.matrix_world @ mathutils.Vector(corner)
                for idx in range(3):
                    mins[idx] = min(mins[idx], float(wp[idx]))
                    maxs[idx] = max(maxs[idx], float(wp[idx]))
        if not found:
            return mathutils.Vector((0.0, 0.0, 0.0)), 1.0, None
        center = mathutils.Vector(tuple((mins[i] + maxs[i]) * 0.5 for i in range(3)))
        dims = (round(maxs[0] - mins[0], 4), round(maxs[1] - mins[1], 4), round(maxs[2] - mins[2], 4))
        diag = math.sqrt(sum(d * d for d in dims))
        return center, max(diag * 0.5, 0.05), dims

    def _aim_qa_camera(
        cam_obj: bpy.types.Object,
        center: mathutils.Vector,
        radius: float,
        azimuth_deg: float,
        elevation_deg: float,
    ) -> None:
        cam_data = cam_obj.data
        assert isinstance(cam_data, bpy.types.Camera)
        fov_half = math.atan(float(cam_data.sensor_width) / (2.0 * float(cam_data.lens)))
        dist = radius / max(math.sin(fov_half), 1e-4) * 1.25
        az = math.radians(azimuth_deg)
        el = math.radians(elevation_deg)
        offset = mathutils.Vector((math.cos(el) * math.sin(az), -math.cos(el) * math.cos(az), math.sin(el)))
        cam_obj.location = center + offset * dist
        direction = center - cam_obj.location
        cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        cam_data.clip_start = max(dist * 0.005, 0.01)
        cam_data.clip_end = max(dist * 20.0, 100.0)

    def _build_fixture() -> tuple[str, list[bpy.types.Object], int]:
        asset_name = "QA_HardSurface"
        scene = bpy.context.scene
        assert scene is not None
        for obj in list(bpy.data.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        coll = bpy.data.collections.new(f"{asset_name}_LOD0")
        scene.collection.children.link(coll)
        dom_mat = create_or_update_material_preset(
            "QA_Dominant_Hull", "PBR_STANDARD", base_color=(0.35, 0.42, 0.50, 1.0)
        )
        accent_mats = [
            create_or_update_material_preset(f"QA_Accent_{i + 1}", "PBR_STANDARD", base_color=col)
            for i, col in enumerate(((0.90, 0.20, 0.15, 1.0), (0.95, 0.75, 0.10, 1.0), (0.15, 0.80, 0.35, 1.0)))
        ]
        mesh = bpy.data.meshes.new(f"{asset_name}_Mesh")
        bm = bmesh.new()
        try:
            bmesh.ops.create_cube(bm, size=2.0)
            bmesh.ops.subdivide_edges(bm, edges=list(bm.edges), cuts=4, use_grid_fill=True)
            for face in bm.faces:
                face.material_index = 0
            inner = bmesh.ops.create_cube(bm, size=0.6)
            for face in {f for v in inner["verts"] for f in v.link_faces}:
                face.material_index = 0
            ant = bmesh.ops.create_cone(
                bm,
                cap_ends=True,
                cap_tris=False,
                segments=8,
                radius1=0.04,
                radius2=0.025,
                depth=1.1,
                matrix=mathutils.Matrix.Translation((0.0, 0.0, 1.55)),
            )
            for face in {f for v in ant["verts"] for f in v.link_faces}:
                face.material_index = 0
            for idx in range(3):
                ox = -0.10 + float(idx) * 0.08
                verts = [
                    bm.verts.new((ox, 1.005, 0.0)),
                    bm.verts.new((ox + 0.02, 1.005, 0.0)),
                    bm.verts.new((ox + 0.02, 1.005, 0.02)),
                    bm.verts.new((ox, 1.005, 0.02)),
                ]
                bm.faces.new(verts).material_index = idx + 1
            bm.to_mesh(mesh)
        finally:
            bm.free()
        uv_layer = mesh.uv_layers.new(name="UVMap")
        assert uv_layer is not None
        for poly in mesh.polygons:
            for li in poly.loop_indices:
                co = mesh.vertices[mesh.loops[li].vertex_index].co
                uv_layer.data[li].uv = (float(co.x), float(co.y))
        mesh.update()
        assert dom_mat is not None
        mesh.materials.append(dom_mat)
        for mat in accent_mats:
            assert mat is not None
            mesh.materials.append(mat)
        obj = bpy.data.objects.new(f"{asset_name}_Body", mesh)
        coll.objects.link(obj)
        if bpy.context.view_layer is not None:
            for existing in bpy.data.objects:
                existing.select_set(False)
            obj.select_set(True)
            bpy.context.view_layer.objects.active = obj
            bpy.context.view_layer.update()
        return asset_name, [obj], 3

    def _count_collection_tris(coll: bpy.types.Collection | None) -> int:
        if coll is None:
            return 0
        total = 0
        for obj in coll.objects:
            if obj.type == "MESH" and isinstance(obj.data, bpy.types.Mesh):
                obj.data.calc_loop_triangles()
                total += len(obj.data.loop_triangles)
        return total

    def _save_cropped_ui_screenshot(filename: str) -> str:
        tmp_path = output_dir / f"_full_{filename}"
        final_path = output_dir / filename
        bpy.ops.screen.screenshot(filepath=str(tmp_path))
        _win, _area, _space, _win_reg, ui_reg = _find_view3d_context()
        if ui_reg is not None and ui_reg.width > 0 and ui_reg.height > 0:
            full_rgba = _load_png_rgba(tmp_path)
            cropped = crop_rgba_region(full_rgba, ui_reg.x, ui_reg.y, ui_reg.width, ui_reg.height)
            _save_png_rgba(final_path, cropped)
            tmp_path.unlink(missing_ok=True)
        else:
            tmp_path.replace(final_path)
        return filename

    def _solo_tier(tier_idx: int) -> None:
        ops_local = cast("_BpyOpsWithOmniMeshProto", bpy.ops).omnimesh
        props = getattr(bpy.context.scene, "lod_tool", None)
        if props is not None and 0 <= tier_idx < len(props.lods) and not bool(props.lods[tier_idx].is_soloed):
            ops_local.solo_lod_tier(tier_index=tier_idx)

    def _clear_solo() -> None:
        ops_local = cast("_BpyOpsWithOmniMeshProto", bpy.ops).omnimesh
        props = getattr(bpy.context.scene, "lod_tool", None)
        if props is None:
            return
        for idx, tier in enumerate(props.lods):
            if tier.is_soloed:
                ops_local.solo_lod_tier(tier_index=idx)

    def _render_opengl_to_rgba(
        win: bpy.types.Window,
        area: bpy.types.Area,
        win_reg: bpy.types.Region,
        path: Path,
    ) -> np.ndarray:
        scene = bpy.context.scene
        assert scene is not None
        scene.render.filepath = str(path)
        with bpy.context.temp_override(window=win, area=area, region=win_reg):
            bpy.ops.render.opengl(write_still=True)
        rgba = _load_png_rgba(path)
        path.unlink(missing_ok=True)
        return rgba

    def _resolve_lod0_coll(asset_name: str, scene: bpy.types.Scene) -> bpy.types.Collection:
        return (
            bpy.data.collections.get(f"{asset_name}_LOD0") or bpy.data.collections.get(asset_name) or scene.collection
        )

    def _capture_contact_sheet_and_silhouettes() -> tuple[dict[int, dict[str, float]], list[str]]:
        scene = bpy.context.scene
        assert scene is not None
        props = getattr(scene, "lod_tool", None)
        assert props is not None
        asset_name = str(state["asset_name"])
        lod0_coll = _resolve_lod0_coll(asset_name, scene)
        center, radius, _dims = _compute_world_bounds(lod0_coll)
        win, area, space, win_reg, _ui_reg = _find_view3d_context()
        if win is None or area is None or space is None or win_reg is None or space.region_3d is None:
            raise RuntimeError("VIEW_3D window context unavailable for OpenGL capture.")

        saved_render = _save_attrs(
            scene.render, ("resolution_x", "resolution_y", "resolution_percentage", "filepath", "film_transparent")
        )
        saved_fmt = scene.render.image_settings.file_format
        saved_cam = scene.camera
        saved_view = _save_attrs(scene.view_settings, ("view_transform", "look"))
        saved_shade = _save_attrs(space.shading, tuple(_SIL_SHADE.keys()))
        saved_persp = space.region_3d.view_perspective
        saved_overlay = _save_attrs(space.overlay, _OVERLAY_KEYS)
        saved_sel = [o for o in bpy.data.objects if o.select_get()]

        cam_data = bpy.data.cameras.new("_QA_Camera_Data")
        cam_data.lens, cam_data.sensor_width = 50.0, 36.0
        cam_obj = bpy.data.objects.new("_QA_Camera", cam_data)
        scene.collection.objects.link(cam_obj)
        row_34: list[np.ndarray] = []
        row_side: list[np.ndarray] = []
        lod0_masks: dict[str, np.ndarray] = {}
        iou_by_tier: dict[int, dict[str, float]] = {}
        try:
            for obj in saved_sel:
                obj.select_set(False)
            scene.render.resolution_x = scene.render.resolution_y = _RENDER_SIZE
            scene.render.resolution_percentage = 100
            scene.render.image_settings.file_format = "PNG"
            scene.render.film_transparent = False
            scene.camera = cam_obj
            space.region_3d.view_perspective = "CAMERA"

            for idx, tier in enumerate(props.lods):
                _solo_tier(idx)
                is_impostor = bool(tier.is_impostor)
                if idx < _MAX_CONTACT_SHEET_TIERS:
                    _restore_attrs(space.shading, _WIRE_SHADE)
                    _restore_attrs(space.overlay, {k: k in {"show_overlays", "show_wireframes"} for k in _OVERLAY_KEYS})
                    _restore_attrs(scene.view_settings, saved_view)
                    for v_name, az, el in _CAM_VIEWS:
                        _aim_qa_camera(cam_obj, center, radius, az, el)
                        tile = _render_opengl_to_rgba(win, area, win_reg, output_dir / f"_tmp_{idx}_{v_name}.png")
                        (row_34 if v_name == "view_34" else row_side).append(tile)

                if idx == 0 or not is_impostor:
                    _restore_attrs(space.shading, _SIL_SHADE)
                    space.overlay.show_overlays = False
                    _restore_attrs(scene.view_settings, {"view_transform": "Standard", "look": "None"})
                    tier_ious: dict[str, float] = {}
                    for v_name, az, el in _CAM_VIEWS:
                        _aim_qa_camera(cam_obj, center, radius, az, el)
                        sil_rgba = _render_opengl_to_rgba(win, area, win_reg, output_dir / f"_sil_{idx}_{v_name}.png")
                        mask = extract_silhouette_mask(sil_rgba)
                        if idx == 0:
                            lod0_masks[v_name] = mask
                            tier_ious[v_name] = 1.0
                        elif v_name in lod0_masks:
                            tier_ious[v_name], _missing = compute_silhouette_iou(lod0_masks[v_name], mask)
                    iou_by_tier[idx] = tier_ious
        finally:
            _restore_attrs(scene.render, saved_render)
            scene.render.image_settings.file_format = saved_fmt
            scene.camera = saved_cam
            _restore_attrs(scene.view_settings, saved_view)
            _restore_attrs(space.shading, saved_shade)
            space.region_3d.view_perspective = saved_persp
            _restore_attrs(space.overlay, saved_overlay)
            bpy.data.objects.remove(cam_obj, do_unlink=True)
            bpy.data.cameras.remove(cam_data, do_unlink=True)
            for obj in saved_sel:
                with contextlib.suppress(ReferenceError):
                    obj.select_set(True)

        written: list[str] = []
        if row_34 and row_side:
            _save_png_rgba(output_dir / "lod_contact_sheet.png", build_contact_sheet_rgba([row_34, row_side], pad_px=8))
            written.append("lod_contact_sheet.png")
        return iou_by_tier, written

    def _run_baseline_step(metrics: dict[str, object]) -> dict[str, object]:
        return run_baseline_step(
            output_dir=output_dir,
            baselines_dir=args.baselines_dir,
            baseline_files=_BASELINE_FILES,
            metrics=metrics,
            update_baselines=bool(args.update_baselines),
            no_baseline_check=bool(args.no_baseline_check),
            load_rgba=_load_png_rgba,
            save_rgba=_save_png_rgba,
        )

    state: dict[str, object] = {
        "asset_name": "",
        "lod0_tris_before": 0,
        "lod0_snapshot_before": {},
        "lod0_has_uvs": False,
        "micro_mat_count": 0,
        "screenshots": [],
        "iou_by_tier": {},
        "gpu_calls": 0,
        "gpu_succeeded": False,
        "gpu_fallback": False,
        "use_occlusion": True,
        "preset_name": args.preset or "default",
    }
    actions: list[Callable[[], None]] = []

    def _step_setup_and_generate() -> None:
        if args.blend_file is not None:
            bpy.ops.wm.open_mainfile(filepath=str(args.blend_file.resolve()))
            _disable_splash()
            scene = bpy.context.scene
            assert scene is not None
            mesh_objs = [o for o in scene.objects if o.type == "MESH"]
            asset_name, micro_count = args.blend_file.stem, 0
            if mesh_objs and bpy.context.view_layer is not None:
                bpy.context.view_layer.objects.active = mesh_objs[0]
        else:
            asset_name, mesh_objs, micro_count = _build_fixture()

        scene = bpy.context.scene
        assert scene is not None
        props = getattr(scene, "lod_tool", None)
        if props is None:
            raise RuntimeError("scene.lod_tool property group not registered.")
        target_lod_preset = args.preset or DEFAULT_LOD_PRESET_ID
        with StateRestorationGuard():
            with contextlib.suppress(TypeError, ValueError):
                props.lod_preset = target_lod_preset
            sync_preset_tiers_from_preset(props, LODPresetManager.get_preset(target_lod_preset))
            with contextlib.suppress(TypeError, ValueError):
                props.pbr_export_preset = "unreal_engine_5"
            props.export_directory = "//Export/"
        props.export_base_name = asset_name
        props.enable_occlusion_culling = True
        props.preserve_slot_indexing = False

        if bpy.context.view_layer is not None:
            bpy.context.view_layer.update()
        lod0_coll = _resolve_lod0_coll(asset_name, scene)
        state["asset_name"] = asset_name
        state["micro_mat_count"] = micro_count
        state["use_occlusion"] = bool(props.enable_occlusion_culling)
        state["preset_name"] = str(getattr(props, "lod_preset", "") or args.preset or "default")
        state["lod0_tris_before"] = _count_collection_tris(lod0_coll)
        state["lod0_snapshot_before"] = snapshot_lod0_state(lod0_coll)
        state["lod0_has_uvs"] = any(isinstance(o.data, bpy.types.Mesh) and len(o.data.uv_layers) > 0 for o in mesh_objs)

        orig_render = occlusion_mod.render_visible_face_counts
        gpu_calls, gpu_ok, gpu_fb = 0, False, False

        def _wrapped_render(
            bm: bmesh.types.BMesh,
            center: tuple[float, float, float],
            radius: float,
            trans_slots: dict[int, bool],
            *,
            num_views: int = 32,
            delta_world: float | None = None,
            resolution: int | None = None,
        ) -> tuple[object, int] | None:
            nonlocal gpu_calls, gpu_ok, gpu_fb
            gpu_calls += 1
            res = render_visible_face_counts(
                bm, center, radius, trans_slots, num_views=num_views, delta_world=delta_world, resolution=resolution
            )
            if res is None:
                gpu_fb = True
            else:
                gpu_ok = True
            return res

        ops = cast("_BpyOpsWithOmniMeshProto", bpy.ops).omnimesh
        occlusion_mod.render_visible_face_counts = _wrapped_render
        try:
            ops.analyze_and_configure()
            ops.generate_all()
        finally:
            occlusion_mod.render_visible_face_counts = orig_render

        state["gpu_calls"] = gpu_calls
        state["gpu_succeeded"] = gpu_ok
        state["gpu_fallback"] = gpu_fb
        _configure_viewport()

        shots_list = cast("list[str]", state["screenshots"])

        def _set_ui(tab: str, mode: str | None = None) -> None:
            p = getattr(bpy.context.scene, "lod_tool", None)
            if p is not None:
                p.ui_active_tab = tab
                if mode is not None:
                    p.lod_ui_mode = mode
            _configure_viewport()

        for filename, tab, mode in _UI_CAPTURES:
            actions.append(lambda t=tab, m=mode: _set_ui(t, m))
            actions.append(lambda f=filename: shots_list.append(_save_cropped_ui_screenshot(f)))

        def _capture_viewport_pack() -> None:
            ious, sheet_files = _capture_contact_sheet_and_silhouettes()
            state["iou_by_tier"] = ious
            shots_list.extend(sheet_files)

        def _enter_sbs() -> None:
            _clear_solo()
            ops_local = cast("_BpyOpsWithOmniMeshProto", bpy.ops).omnimesh
            if hasattr(ops_local, "toggle_side_by_side"):
                ops_local.toggle_side_by_side()
            _configure_viewport(target=(0.0, 0.0, 0.25), dist=10.5)
            _win, _area, space, _win_reg, _ui_reg = _find_view3d_context()
            if space is not None:
                space.show_region_ui = False

        def _save_sbs() -> None:
            bpy.ops.screen.screenshot(filepath=str(output_dir / "viewport_side_by_side.png"))
            shots_list.append("viewport_side_by_side.png")

        def _exit_sbs_and_save_state() -> None:
            ops_local = cast("_BpyOpsWithOmniMeshProto", bpy.ops).omnimesh
            if hasattr(ops_local, "toggle_side_by_side"):
                ops_local.toggle_side_by_side()
            _set_ui("LODS", "SIMPLE")
            bpy.ops.wm.save_as_mainfile(filepath=str(output_dir / "state.blend"))

        actions.extend([_capture_viewport_pack, _enter_sbs, _save_sbs, _exit_sbs_and_save_state, _finalize_and_quit])

    def _finalize_and_quit() -> None:
        scene = bpy.context.scene
        assert scene is not None
        props = getattr(scene, "lod_tool", None)
        assert props is not None
        asset_name = str(state["asset_name"])
        lod0_coll = _resolve_lod0_coll(asset_name, scene)
        lod1_coll = bpy.data.collections.get(f"{asset_name}_LOD1")
        _c0, _r0, lod0_bbox = _compute_world_bounds(lod0_coll)
        _c1, _r1, lod1_bbox = _compute_world_bounds(lod1_coll)
        drift_pct = compute_bbox_drift_pct(lod0_bbox, lod1_bbox)
        snap_before = cast("dict[str, tuple[int, int, int, tuple[float, ...]]]", state["lod0_snapshot_before"])
        lod0_immut_ok = snapshot_lod0_state(lod0_coll) == snap_before
        expect_uvs = bool(state["lod0_has_uvs"])
        iou_by_tier = cast("dict[int, dict[str, float]]", state["iou_by_tier"])

        tier_records: list[dict[str, object]] = []
        non_finite_total = 0
        for idx, tier in enumerate(props.lods):
            t_coll = (
                _resolve_lod0_coll(asset_name, scene)
                if idx == 0
                else bpy.data.collections.get(f"{asset_name}_LOD{idx}")
            )
            health_issues: list[str] = []
            if t_coll is not None:
                report = inspect_collection_mesh_health(
                    t_coll, expect_uvs=expect_uvs, check_leftover_modifiers=(idx > 0)
                )
                health_issues = cast("list[str]", report["issues"])
                non_finite_total += sum(1 for msg in health_issues if "non-finite" in msg.lower())
            _ct, _rt, t_bbox = _compute_world_bounds(t_coll)
            tier_ious = iou_by_tier.get(idx, {})
            tier_records.append(
                {
                    "tier_index": idx,
                    "name": str(tier.name or f"LOD{idx}"),
                    "actual_tris": int(tier.actual_triangles),
                    "mat_slots_count": int(tier.mat_slots_count),
                    "distance_m": round(float(tier.distance_m), 4),
                    "is_impostor": bool(tier.is_impostor),
                    "bbox_dims": list(t_bbox) if t_bbox is not None else None,
                    "silhouette_iou_34": tier_ious.get("view_34"),
                    "silhouette_iou_side": tier_ious.get("view_side"),
                    "mesh_health_issues": health_issues,
                }
            )

        screenshots = list(cast("list[str]", state["screenshots"]))
        metrics: dict[str, object] = {
            "asset_name": asset_name,
            "preset": str(state["preset_name"]),
            "unit_scale": float(scene.unit_settings.scale_length),
            "lod0_tris_before": to_int(state["lod0_tris_before"]),
            "lod0_tris_after": _count_collection_tris(lod0_coll),
            "lod0_immutability_ok": lod0_immut_ok,
            "lod0_bbox_dims": list(lod0_bbox) if lod0_bbox is not None else None,
            "lod1_bbox_dims": list(lod1_bbox) if lod1_bbox is not None else None,
            "lod1_bbox_drift_pct": drift_pct,
            "input_micro_material_count": to_int(state["micro_mat_count"]),
            "material_reduction_enabled": not bool(props.preserve_slot_indexing),
            "non_finite_count": non_finite_total,
            "use_occlusion_culling": bool(state["use_occlusion"]),
            "gpu_occlusion_calls": to_int(state["gpu_calls"]),
            "gpu_occlusion_succeeded": bool(state["gpu_succeeded"]),
            "gpu_occlusion_fallback_to_cpu": bool(state["gpu_fallback"]),
            "tiers": tier_records,
            "screenshots": screenshots,
        }
        metrics["baseline_report"] = _run_baseline_step(metrics)
        alerts = evaluate_deterministic_alerts(metrics)
        metrics["deterministic_alerts"] = alerts

        (output_dir / "qa_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        (output_dir / "qa_summary.md").write_text(render_qa_summary_md(metrics, alerts), encoding="utf-8")
        bpy.ops.wm.quit_blender()

    actions.append(_step_setup_and_generate)
    step_cursor = [0]

    def _tick() -> float | None:
        try:
            idx = step_cursor[0]
            if idx >= len(actions):
                return None
            step_cursor[0] = idx + 1
            actions[idx]()
            return 0.4
        except Exception as exc:
            _fail_and_quit(exc)
            return None

    bpy.app.timers.register(_tick, first_interval=0.5)


if __name__ == "__main__":
    _run_gui_worker()
