"""GUI-Blender Visual QA Worker & Pure-Python Metrics/Brief Evaluator.

Pure-Python helpers (`evaluate_deterministic_alerts`, `render_review_brief_md`)
are safely importable on host Python without Blender (`bpy`). When executed
inside a real GUI Blender window via `scripts/run_visual_qa.py`, the timer-driven
state machine captures deterministic UI and viewport screenshots, saves
`state.blend`, writes `qa_metrics.json` and `qa_review_brief.md`, and quits cleanly.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import json
import logging
import math
import os
from pathlib import Path
import sys
import traceback
from typing import Protocol, cast


class _PanelCategoryRegionProto(Protocol):
    active_panel_category: str


class _OmniMeshOpsProto(Protocol):
    def analyze_and_configure(self) -> set[str]: ...
    def generate_all(self) -> set[str]: ...
    def solo_lod_tier(self, *, tier_index: int) -> set[str]: ...
    def toggle_side_by_side(self) -> set[str]: ...


class _BpyOpsWithOmniMeshProto(Protocol):
    omnimesh: _OmniMeshOpsProto


logger = logging.getLogger(__name__)


def _to_int(value: object, default: int = 0) -> int:
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return int(value)
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError:
            return default
    return default


def _to_float(value: object, default: float = 0.0) -> float:
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        fval = float(value)
        return fval if math.isfinite(fval) else default
    if isinstance(value, str):
        try:
            fval = float(value.strip())
            return fval if math.isfinite(fval) else default
        except ValueError:
            return default
    return default


def _to_bbox_triple(value: object) -> tuple[float, float, float] | None:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or len(value) != 3:
        return None
    coords = (_to_float(value[0], float("nan")), _to_float(value[1], float("nan")), _to_float(value[2], float("nan")))
    if not all(math.isfinite(c) for c in coords):
        return None
    return coords


def compute_bbox_drift_pct(
    base_dims: Sequence[float] | None,
    other_dims: Sequence[float] | None,
) -> float:
    """Compute maximum relative bounding-box extent drift (%) between two axis triples."""
    if base_dims is None or other_dims is None or len(base_dims) != 3 or len(other_dims) != 3:
        return 0.0
    max_drift = 0.0
    for base_val, other_val in zip(base_dims, other_dims, strict=True):
        denom = max(abs(float(base_val)), 1e-6)
        drift = abs(float(other_val) - float(base_val)) / denom * 100.0
        if drift > max_drift:
            max_drift = drift
    return round(max_drift, 3)


def _extract_tiers(metrics: dict[str, object]) -> list[dict[str, object]]:
    raw_tiers = metrics.get("tiers")
    if not isinstance(raw_tiers, list):
        return []
    return [entry for entry in raw_tiers if isinstance(entry, dict)]


def evaluate_deterministic_alerts(metrics: dict[str, object]) -> list[str]:
    """Evaluate hard Visual-QA invariants and return human-readable alert messages."""
    alerts: list[str] = []

    lod0_before = _to_int(metrics.get("lod0_tris_before"), 0)
    lod0_after = _to_int(metrics.get("lod0_tris_after"), lod0_before)
    if lod0_after != lod0_before:
        alerts.append(f"LOD0 triangle count mutated during generation: before={lod0_before}, after={lod0_after}.")

    tiers = _extract_tiers(metrics)
    for tier in tiers:
        tier_idx = _to_int(tier.get("tier_index"), 0)
        if tier_idx < 1:
            continue
        actual_tris = _to_int(tier.get("actual_tris"), 0)
        is_impostor = bool(tier.get("is_impostor", False))
        tier_name = str(tier.get("name") or f"LOD{tier_idx}")
        if actual_tris <= 0:
            alerts.append(f"{tier_name} generated with non-positive triangle count ({actual_tris}).")
        elif not is_impostor and lod0_after > 0 and actual_tris >= lod0_after:
            alerts.append(f"{tier_name} failed to reduce triangles relative to LOD0 ({actual_tris} >= {lod0_after}).")

    micro_mat_count = _to_int(metrics.get("input_micro_material_count"), 0)
    mat_reduction_enabled = bool(metrics.get("material_reduction_enabled", False))
    non_impostor_tiers = [t for t in tiers if not bool(t.get("is_impostor", False))]
    if micro_mat_count >= 3 and mat_reduction_enabled and len(non_impostor_tiers) >= 2:
        lod0_tier = next((t for t in non_impostor_tiers if _to_int(t.get("tier_index"), 0) == 0), non_impostor_tiers[0])
        deepest_tier = max(non_impostor_tiers, key=lambda t: _to_int(t.get("tier_index"), 0))
        lod0_mats = _to_int(lod0_tier.get("mat_slots_count"), 0)
        deepest_mats = _to_int(deepest_tier.get("mat_slots_count"), 0)
        if lod0_mats > 0 and deepest_mats >= lod0_mats:
            deepest_name = str(deepest_tier.get("name") or f"LOD{_to_int(deepest_tier.get('tier_index'), 0)}")
            alerts.append(
                f"{deepest_name} failed to reduce material slots ({deepest_mats} >= LOD0 {lod0_mats}) "
                f"despite {micro_mat_count} micro-materials."
            )

    bbox_drift_pct = metrics.get("lod1_bbox_drift_pct")
    if bbox_drift_pct is not None:
        drift_val = _to_float(bbox_drift_pct, 0.0)
    else:
        lod0_bbox = _to_bbox_triple(metrics.get("lod0_bbox_dims"))
        lod1_bbox = _to_bbox_triple(metrics.get("lod1_bbox_dims"))
        drift_val = compute_bbox_drift_pct(lod0_bbox, lod1_bbox)
    if drift_val > 5.0:
        alerts.append(f"LOD1 bounding-box extent drift exceeds 5.0% threshold ({drift_val:.2f}%).")

    non_finite_count = _to_int(metrics.get("non_finite_count"), 0)
    if non_finite_count > 0 or bool(metrics.get("has_non_finite_geometry", False)):
        alerts.append(f"Non-finite vertex or normal values detected (count={non_finite_count}).")

    if bool(metrics.get("use_occlusion_culling", False)):
        fell_back = bool(metrics.get("gpu_occlusion_fallback_to_cpu", False))
        gpu_succeeded = bool(metrics.get("gpu_occlusion_succeeded", False))
        if fell_back or not gpu_succeeded:
            alerts.append(
                "GPU occlusion culling was requested but fell back to CPU (or GPU rasterization did not execute)."
            )

    return alerts


def render_review_brief_md(
    metrics: dict[str, object],
    screenshots: list[str],
    alerts: list[str],
) -> str:
    """Render structured Markdown Visual-QA review brief with strict defect-only Vision rubric."""
    asset_name = str(metrics.get("asset_name", "Unknown"))
    preset = str(metrics.get("preset", "default"))
    unit_scale = _to_float(metrics.get("unit_scale"), 1.0)
    lod0_before = _to_int(metrics.get("lod0_tris_before"), 0)
    lod0_after = _to_int(metrics.get("lod0_tris_after"), 0)
    drift_pct = _to_float(metrics.get("lod1_bbox_drift_pct"), 0.0)
    non_finite = _to_int(metrics.get("non_finite_count"), 0)
    gpu_calls = _to_int(metrics.get("gpu_occlusion_calls"), 0)
    gpu_ok = bool(metrics.get("gpu_occlusion_succeeded", False))
    gpu_fallback = bool(metrics.get("gpu_occlusion_fallback_to_cpu", False))
    use_occ = bool(metrics.get("use_occlusion_culling", False))

    lines: list[str] = [
        f"# OmniMesh Visual QA Review Brief — `{asset_name}`",
        "",
        "## Run Summary",
        f"- **Asset**: `{asset_name}`",
        f"- **LOD Preset**: `{preset}`",
        f"- **Scene Unit Scale**: `{unit_scale}`",
        f"- **LOD0 Tris (Before -> After)**: `{lod0_before}` -> `{lod0_after}`",
        f"- **LOD1 BBox Drift (%)**: `{drift_pct:.3f}%`",
        f"- **Non-Finite Vertex/Normal Count**: `{non_finite}`",
        f"- **Occlusion Requested**: `{use_occ}` | **GPU Calls**: `{gpu_calls}` | "
        f"**GPU Succeeded**: `{gpu_ok}` | **CPU Fallback**: `{gpu_fallback}`",
        "",
        "## LOD Tiers",
        "| Tier | Actual Tris | Mat Slots | Distance (m) | BBox (m) |",
        "| :--- | ---: | ---: | ---: | :--- |",
    ]

    tiers = _extract_tiers(metrics)
    if tiers:
        for tier in tiers:
            name = str(tier.get("name") or f"LOD{_to_int(tier.get('tier_index'), 0)}")
            tris = _to_int(tier.get("actual_tris"), 0)
            mats = _to_int(tier.get("mat_slots_count"), 0)
            dist = _to_float(tier.get("distance_m"), 0.0)
            bbox = _to_bbox_triple(tier.get("bbox_dims"))
            bbox_str = f"({bbox[0]:.3f}, {bbox[1]:.3f}, {bbox[2]:.3f})" if bbox is not None else "n/a"
            lines.append(f"| `{name}` | {tris} | {mats} | {dist:.2f} | {bbox_str} |")
    else:
        lines.append("| *(no tiers recorded)* | 0 | 0 | 0.00 | n/a |")

    lines.extend(["", "## Deterministic Alerts"])
    if alerts:
        for alert in alerts:
            lines.append(f"- **ALERT**: {alert}")
    else:
        lines.append("- None")

    lines.extend(["", "## Captured Screenshots"])
    if screenshots:
        for shot in screenshots:
            lines.append(f"- `{shot}`")
    else:
        lines.append("- None")

    lines.extend(
        [
            "",
            "## Vision-QA Defect Rubric (Strict Defect-Only)",
            "Report **only** objective, reproducible visual or numeric defects (skip subjective praise):",
            "1. **N-Panel UI Layout**: Clipped, truncated, or overlapping labels, icons, or buttons across "
            "`01_ui_lods_simple.png`, `02_ui_lods_advanced.png`, `03_ui_modify.png`, and `04_ui_export.png`.",
            "2. **Silhouette & Thin Parts**: Missing primary silhouette forms or vanished thin structural "
            "details (e.g., antenna/brackets) across `LOD1+` viewport captures.",
            "3. **Shading & Normals**: Inverted faces, black/NaN shading patches, harsh normal seams, or broken "
            "material consolidation across per-tier and Side-by-Side captures.",
            "4. **Metric Parity**: Any discrepancy between displayed LOD card metrics (triangle count, material "
            "slot count, distance) in UI screenshots and `qa_metrics.json`.",
            "",
        ]
    )
    return "\n".join(lines)


def _parse_worker_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="OmniMesh GUI-Blender Visual QA worker.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--blend-file", type=Path, default=None)
    parser.add_argument("--preset", type=str, default="")
    return parser.parse_args(argv)


def _run_gui_worker() -> None:
    """Execute the timer-driven Visual QA capture state machine inside GUI Blender."""
    import bmesh
    import bpy
    import mathutils

    def _disable_splash_screen() -> None:
        prefs = bpy.context.preferences
        if prefs is not None:
            prefs.view.show_splash = False

    _disable_splash_screen()

    args = _parse_worker_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    repo_root = os.environ.get("OMNIMESH_QA_REPO_ROOT") or str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    import __init__ as omnimesh
    from core.gpu_occlusion import GPUOcclusionRenderer
    from core.material_presets import create_or_update_material_preset

    try:
        omnimesh.unregister()
    except (RuntimeError, AttributeError, ValueError) as exc:
        logger.debug("Pre-register cleanup skipped: %s", exc)
    omnimesh.register()

    def _fail_and_quit(exc: BaseException) -> None:
        tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        err_path = output_dir / "qa_error.txt"
        err_path.write_text(tb, encoding="utf-8")
        print(f"[ERROR] Visual QA worker failed:\n{tb}", file=sys.stderr)
        bpy.ops.wm.quit_blender()

    def _find_view3d_area_and_space() -> tuple[bpy.types.Area | None, bpy.types.SpaceView3D | None]:
        wm = bpy.context.window_manager
        if wm is None:
            return None, None
        for win in wm.windows:
            if win.screen is None:
                continue
            for area in win.screen.areas:
                if area.type == "VIEW_3D" and area.spaces:
                    space = area.spaces.active
                    if isinstance(space, bpy.types.SpaceView3D):
                        return area, space
        return None, None

    def _tag_all_redraw() -> None:
        wm = bpy.context.window_manager
        if wm is None:
            return
        for win in wm.windows:
            if win.screen is None:
                continue
            for area in win.screen.areas:
                area.tag_redraw()

    def _configure_viewport(*, target: tuple[float, float, float] = (0.0, 0.0, 0.25), dist: float = 5.5) -> None:
        area, space = _find_view3d_area_and_space()
        if area is None or space is None:
            return
        space.show_region_ui = True
        space.shading.type = "SOLID"
        space.shading.color_type = "MATERIAL"
        r3d = space.region_3d
        if r3d is not None:
            r3d.view_perspective = "PERSP"
            r3d.view_location = mathutils.Vector(target)
            r3d.view_distance = dist
            r3d.view_rotation = mathutils.Euler((math.radians(65.0), 0.0, math.radians(38.0)), "XYZ").to_quaternion()
        for region in area.regions:
            if region.type == "UI":
                try:
                    # Select OmniMesh tab via active_panel_category when exposed
                    cast("_PanelCategoryRegionProto", region).active_panel_category = "OmniMesh"
                except (AttributeError, TypeError, ValueError) as exc:
                    logger.debug("Could not switch N-Panel category to OmniMesh: %s", exc)
        _tag_all_redraw()

    def _build_fixture() -> tuple[str, list[bpy.types.Object], int]:
        asset_name = "QA_HardSurface"
        scene = bpy.context.scene
        assert scene is not None
        for obj in list(bpy.data.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        coll = bpy.data.collections.new(f"{asset_name}_LOD0")
        scene.collection.children.link(coll)

        dom_mat = create_or_update_material_preset(
            "QA_Dominant_Hull", "PBR_STANDARD", base_color=(0.35, 0.42, 0.50, 1.0), blend_data=bpy.data
        )
        accent_colors = (
            (0.90, 0.20, 0.15, 1.0),
            (0.95, 0.75, 0.10, 1.0),
            (0.15, 0.80, 0.35, 1.0),
        )
        accent_mats = [
            create_or_update_material_preset(f"QA_Accent_{i + 1}", "PBR_STANDARD", base_color=col, blend_data=bpy.data)
            for i, col in enumerate(accent_colors)
        ]

        mesh = bpy.data.meshes.new(f"{asset_name}_Mesh")
        bm = bmesh.new()
        try:
            # Outer 2.0m subdivided hull
            bmesh.ops.create_cube(bm, size=2.0)
            bmesh.ops.subdivide_edges(bm, edges=list(bm.edges), cuts=4, use_grid_fill=True)
            for face in bm.faces:
                face.material_index = 0
            # Completely occluded interior box island (exercises GPU occlusion culling)
            inner = bmesh.ops.create_cube(bm, size=0.6)
            inner_faces = {f for v in inner["verts"] for f in v.link_faces}
            for face in inner_faces:
                face.material_index = 0
            # Thin top antenna detail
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
            ant_faces = {f for v in ant["verts"] for f in v.link_faces}
            for face in ant_faces:
                face.material_index = 0
            # 3 tiny 2cm x 2cm exterior accent quads on +Y hull face
            for idx in range(3):
                ox = -0.10 + float(idx) * 0.08
                v0 = bm.verts.new((ox, 1.005, 0.0))
                v1 = bm.verts.new((ox + 0.02, 1.005, 0.0))
                v2 = bm.verts.new((ox + 0.02, 1.005, 0.02))
                v3 = bm.verts.new((ox, 1.005, 0.02))
                af = bm.faces.new((v0, v1, v2, v3))
                af.material_index = idx + 1
            bm.to_mesh(mesh)
        finally:
            bm.free()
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

    def _measure_collection_bbox(coll: bpy.types.Collection | None) -> tuple[float, float, float] | None:
        if coll is None:
            return None
        mins = [float("inf"), float("inf"), float("inf")]
        maxs = [float("-inf"), float("-inf"), float("-inf")]
        found = False
        for obj in coll.objects:
            if obj.type != "MESH":
                continue
            found = True
            for corner in obj.bound_box:
                wp = obj.matrix_world @ mathutils.Vector(corner)
                for i in range(3):
                    mins[i] = min(mins[i], float(wp[i]))
                    maxs[i] = max(maxs[i], float(wp[i]))
        if not found:
            return None
        return (round(maxs[0] - mins[0], 4), round(maxs[1] - mins[1], 4), round(maxs[2] - mins[2], 4))

    def _count_non_finite(coll: bpy.types.Collection | None) -> int:
        if coll is None:
            return 0
        bad = 0
        for obj in coll.objects:
            if obj.type != "MESH" or not isinstance(obj.data, bpy.types.Mesh):
                continue
            for vert in obj.data.vertices:
                if not all(math.isfinite(float(c)) for c in vert.co) or not all(
                    math.isfinite(float(c)) for c in vert.normal
                ):
                    bad += 1
        return bad

    def _save_screenshot(filename: str) -> str:
        target = output_dir / filename
        bpy.ops.screen.screenshot(filepath=str(target))
        return filename

    state: dict[str, object] = {
        "asset_name": "",
        "lod0_tris_before": 0,
        "micro_mat_count": 0,
        "screenshots": [],
        "gpu_calls": 0,
        "gpu_succeeded": False,
        "gpu_fallback": False,
        "use_occlusion": True,
        "preset_name": args.preset or "default",
        "tier_count": 0,
    }
    actions: list[Callable[[], None]] = []

    def _step_setup_and_generate() -> None:
        if args.blend_file is not None:
            bpy.ops.wm.open_mainfile(filepath=str(args.blend_file.resolve()))
            _disable_splash_screen()
            scene = bpy.context.scene
            assert scene is not None
            mesh_objs = [o for o in scene.objects if o.type == "MESH"]
            asset_name = args.blend_file.stem
            micro_count = 0
            if mesh_objs and bpy.context.view_layer is not None:
                bpy.context.view_layer.objects.active = mesh_objs[0]
        else:
            asset_name, mesh_objs, micro_count = _build_fixture()

        scene = bpy.context.scene
        assert scene is not None
        props = getattr(scene, "lod_tool", None)
        if props is None:
            raise RuntimeError("scene.lod_tool property group not registered.")

        if args.preset:
            try:
                props.lod_preset = args.preset
            except (TypeError, ValueError) as exc:
                logger.warning("Preset '%s' could not be applied: %s", args.preset, exc)

        props.export_base_name = asset_name
        props.enable_occlusion_culling = True
        props.preserve_slot_indexing = False
        state["asset_name"] = asset_name
        state["micro_mat_count"] = micro_count
        state["use_occlusion"] = bool(props.enable_occlusion_culling)
        state["preset_name"] = str(getattr(props, "lod_preset", "") or args.preset or "default")

        lod0_coll = bpy.data.collections.get(f"{asset_name}_LOD0")
        state["lod0_tris_before"] = (
            _count_collection_tris(lod0_coll)
            if lod0_coll
            else sum(
                _count_collection_tris(c) for c in bpy.data.collections if mesh_objs and mesh_objs[0] in set(c.objects)
            )
        )

        orig_render = GPUOcclusionRenderer.render_visible_face_counts
        orig_descriptor = GPUOcclusionRenderer.__dict__["render_visible_face_counts"]
        gpu_calls = 0
        gpu_ok = False
        gpu_fb = False

        def _wrapped_render(
            _cls: type[GPUOcclusionRenderer],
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
            res = orig_render(
                bm,
                center,
                radius,
                trans_slots,
                num_views=num_views,
                delta_world=delta_world,
                resolution=resolution,
            )
            if res is None:
                gpu_fb = True
            else:
                gpu_ok = True
            return res

        ops = cast("_BpyOpsWithOmniMeshProto", bpy.ops).omnimesh
        type.__setattr__(GPUOcclusionRenderer, "render_visible_face_counts", classmethod(_wrapped_render))
        try:
            ops.analyze_and_configure()
            ops.generate_all()
        finally:
            type.__setattr__(GPUOcclusionRenderer, "render_visible_face_counts", orig_descriptor)

        state["gpu_calls"] = gpu_calls
        state["gpu_succeeded"] = gpu_ok
        state["gpu_fallback"] = gpu_fb
        state["tier_count"] = len(props.lods)
        _configure_viewport()

        # Enqueue remaining UI, state save, per-tier solo, side-by-side, and final report steps
        shots_list = state["screenshots"]
        assert isinstance(shots_list, list)

        def _set_ui(tab: str, mode: str | None = None) -> None:
            p = getattr(bpy.context.scene, "lod_tool", None)
            if p is not None:
                p.ui_active_tab = tab
                if mode is not None:
                    p.lod_ui_mode = mode
            _configure_viewport()

        for filename, tab, mode in (
            ("01_ui_lods_simple.png", "LODS", "SIMPLE"),
            ("02_ui_lods_advanced.png", "LODS", "ADVANCED"),
            ("03_ui_modify.png", "MODIFY", None),
            ("04_ui_export.png", "EXPORT", None),
        ):
            actions.append(lambda t=tab, m=mode: _set_ui(t, m))
            actions.append(lambda f=filename: shots_list.append(_save_screenshot(f)))

        def _save_state() -> None:
            _set_ui("LODS", "SIMPLE")
            bpy.ops.wm.save_as_mainfile(filepath=str(output_dir / "state.blend"))

        actions.append(_save_state)

        tier_count = int(state["tier_count"]) if isinstance(state["tier_count"], int) else 0
        for idx in range(tier_count):
            shot_name = f"{5 + idx:02d}_viewport_lod{idx}.png"

            def _solo(k: int = idx) -> None:
                p = getattr(bpy.context.scene, "lod_tool", None)
                already_soloed = bool(p is not None and 0 <= k < len(p.lods) and p.lods[k].is_soloed is True)
                if not already_soloed:
                    cast("_BpyOpsWithOmniMeshProto", bpy.ops).omnimesh.solo_lod_tier(tier_index=k)
                _configure_viewport()

            actions.append(_solo)
            actions.append(lambda f=shot_name: shots_list.append(_save_screenshot(f)))

        def _enter_side_by_side() -> None:
            ops_local = cast("_BpyOpsWithOmniMeshProto", bpy.ops).omnimesh
            p = getattr(bpy.context.scene, "lod_tool", None)
            if p is not None:
                for idx, tier in enumerate(p.lods):
                    if tier.is_soloed:
                        ops_local.solo_lod_tier(tier_index=idx)
            if hasattr(ops_local, "toggle_side_by_side"):
                ops_local.toggle_side_by_side()
            _configure_viewport(target=(0.0, 0.0, 0.25), dist=8.5)

        def _exit_side_by_side() -> None:
            ops_local = cast("_BpyOpsWithOmniMeshProto", bpy.ops).omnimesh
            if hasattr(ops_local, "toggle_side_by_side"):
                ops_local.toggle_side_by_side()
            _configure_viewport()

        actions.append(_enter_side_by_side)
        actions.append(lambda: shots_list.append(_save_screenshot("09_viewport_side_by_side.png")))
        actions.append(_exit_side_by_side)
        actions.append(_finalize_and_quit)

    def _finalize_and_quit() -> None:
        scene = bpy.context.scene
        assert scene is not None
        props = getattr(scene, "lod_tool", None)
        assert props is not None
        asset_name = str(state["asset_name"])
        lod0_coll = bpy.data.collections.get(f"{asset_name}_LOD0")
        lod1_coll = bpy.data.collections.get(f"{asset_name}_LOD1")
        lod0_bbox = _measure_collection_bbox(lod0_coll)
        lod1_bbox = _measure_collection_bbox(lod1_coll)
        drift_pct = compute_bbox_drift_pct(lod0_bbox, lod1_bbox)

        tier_records: list[dict[str, object]] = []
        non_finite_total = 0
        for idx, tier in enumerate(props.lods):
            t_coll = bpy.data.collections.get(f"{asset_name}_LOD{idx}")
            non_finite_total += _count_non_finite(t_coll)
            t_bbox = _measure_collection_bbox(t_coll)
            tier_records.append(
                {
                    "tier_index": idx,
                    "name": str(tier.name or f"LOD{idx}"),
                    "actual_tris": int(tier.actual_triangles),
                    "mat_slots_count": int(tier.mat_slots_count),
                    "distance_m": round(float(tier.distance_m), 4),
                    "is_impostor": bool(tier.is_impostor),
                    "bbox_dims": list(t_bbox) if t_bbox is not None else None,
                }
            )

        screenshots = [str(s) for s in state["screenshots"]] if isinstance(state["screenshots"], list) else []
        metrics: dict[str, object] = {
            "asset_name": asset_name,
            "preset": str(state["preset_name"]),
            "unit_scale": float(scene.unit_settings.scale_length),
            "lod0_tris_before": _to_int(state["lod0_tris_before"]),
            "lod0_tris_after": _count_collection_tris(lod0_coll),
            "lod0_bbox_dims": list(lod0_bbox) if lod0_bbox is not None else None,
            "lod1_bbox_dims": list(lod1_bbox) if lod1_bbox is not None else None,
            "lod1_bbox_drift_pct": drift_pct,
            "input_micro_material_count": _to_int(state["micro_mat_count"]),
            "material_reduction_enabled": not bool(props.preserve_slot_indexing),
            "non_finite_count": non_finite_total,
            "use_occlusion_culling": bool(state["use_occlusion"]),
            "gpu_occlusion_calls": _to_int(state["gpu_calls"]),
            "gpu_occlusion_succeeded": bool(state["gpu_succeeded"]),
            "gpu_occlusion_fallback_to_cpu": bool(state["gpu_fallback"]),
            "tiers": tier_records,
            "screenshots": screenshots,
        }
        alerts = evaluate_deterministic_alerts(metrics)
        metrics["deterministic_alerts"] = alerts

        (output_dir / "qa_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        brief_md = render_review_brief_md(metrics, screenshots, alerts)
        (output_dir / "qa_review_brief.md").write_text(brief_md, encoding="utf-8")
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
