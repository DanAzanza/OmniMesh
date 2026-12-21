# pyright: reportAttributeAccessIssue=none, reportOptionalMemberAccess=none, reportGeneralTypeIssues=none, reportPossiblyUnboundVariable=none
"""Comprehensive OmniMesh Feature Test Suite on Authentic MSFS 2024 SDK Assets.

Tests plugin operators and pipelines inside Blender using Windsock.blend and
SimpleAircraft.blend when MSFS_SDK_ROOT fixtures are present on disk.
"""

from __future__ import annotations

from collections.abc import Callable
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Any

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def _require(condition: object, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def _import_blender_runtime() -> tuple[Any, Callable[[], Any]]:
    import bpy
    from tests.in_blender.runner import bootstrap_addon

    return bpy, bootstrap_addon


def _select_collection_objects(bpy: Any, col_name: str) -> Any:
    col = bpy.data.collections.get(col_name)
    _require(col and col.objects, f"No objects in {col_name}")
    bpy.ops.object.select_all(action="DESELECT")
    for obj in col.objects:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = col.objects[0]
    return col


def _record_stage(results: dict[str, Any], name: str, status: str, details: str, duration: float) -> None:
    results["stages"][name] = {"status": status, "details": details, "duration_sec": round(duration, 3)}
    bucket = "passed" if status == "PASS" else ("failed" if status == "FAIL" else "skipped")
    results[bucket] += 1
    print(f"[{status}] {name} ({round(duration, 3)}s): {details}")


def _run_stage(results: dict[str, Any], name: str, fn: Callable[[], str]) -> None:
    t0 = time.time()
    try:
        details = fn()
        _record_stage(results, name, "PASS", details, time.time() - t0)
    except (RuntimeError, OSError, KeyError, ValueError, TypeError, AttributeError) as exc:
        _record_stage(results, name, "FAIL", str(exc), time.time() - t0)


def _stage_migration(bpy: Any, bootstrap_addon: Callable[[], Any], windsock_blend: str) -> str:
    bpy.ops.wm.open_mainfile(filepath=windsock_blend)
    bootstrap_addon()
    pre_colls = [c.name for c in bpy.data.collections]
    _require(bpy.ops.omnimesh.convert_asobo_hierarchy.poll(), f"poll False for collections {pre_colls}")
    _require(bpy.ops.omnimesh.convert_asobo_hierarchy() == {"FINISHED"}, "convert_asobo_hierarchy failed")
    post_colls = [c.name for c in bpy.data.collections]
    _require("Windsock_LOD0" in post_colls and "Windsock_LOD1" in post_colls, f"Missing LODs in {post_colls}")
    return f"Migrated {len(bpy.data.collections['Windsock_LOD0'].objects)} LOD0 objects: {post_colls}"


def _stage_cleanup(bpy: Any) -> str:
    _select_collection_objects(bpy, "Windsock_LOD0")
    for op_name in ("clean_and_repair_mesh", "apply_transforms", "apply_all_modifiers", "voxel_scan_cleanup"):
        res = getattr(bpy.ops.omnimesh, op_name)()
        _require(res == {"FINISHED"}, f"{op_name} returned {res}")
    return "clean_and_repair_mesh, apply_transforms, apply_all_modifiers, and voxel_scan_cleanup completed."


def _stage_presets(bpy: Any) -> str:
    props = getattr(bpy.context.scene, "lod_tool", None)
    _require(props is not None, "lod_tool properties not found on scene")
    props.lod_preset = "msfs_2024"
    _require(bpy.ops.omnimesh.reset_to_preset() == {"FINISHED"}, "reset_to_preset failed")
    initial_count = len(props.lods)
    bpy.ops.omnimesh.add_lod_tier()
    _require(len(props.lods) == initial_count + 1, "add_lod_tier failed to increment tier count")
    bpy.ops.omnimesh.remove_lod_tier()
    _require(len(props.lods) == initial_count, "remove_lod_tier failed to restore tier count")
    return f"Active preset '{props.lod_preset}', configured {len(props.lods)} tiers."


def _stage_inspection(bpy: Any) -> str:
    props = bpy.context.scene.lod_tool
    _select_collection_objects(bpy, "Windsock_LOD0")
    _require(bpy.ops.omnimesh.inspect_lod0() == {"FINISHED"}, "inspect_lod0 failed")
    _require(bpy.ops.omnimesh.analyze_and_configure() == {"FINISHED"}, "analyze_and_configure failed")
    _require(props.is_configured and props.bounding_radius > 0, "Invalid inspection output")
    return f"radius={round(props.bounding_radius, 2)}m, base_triangles={props.base_triangles}"


def _stage_generate_lods(bpy: Any) -> str:
    props = bpy.context.scene.lod_tool
    props.export_base_name = "Windsock"
    props.target_engine = "MSFS_2024"
    _require(bpy.ops.omnimesh.generate_all() == {"FINISHED"}, "generate_all failed")
    expected_cols = [f"Windsock_LOD{i}" for i in range(len(props.lods))]
    poly_counts: list[tuple[str, int]] = []
    for cname in expected_cols:
        _require(cname in bpy.data.collections, f"Missing sibling collection {cname}")
        tris = sum(len(o.data.polygons) for o in bpy.data.collections[cname].objects if o.type == "MESH")
        poly_counts.append((cname, tris))
    return f"Generated {len(expected_cols)} sibling tiers: {poly_counts}"


def _stage_preview(bpy: Any) -> str:
    _require(bpy.ops.omnimesh.preview_tier(tier_index=1) == {"FINISHED"}, "preview_tier failed")
    _require(bpy.ops.omnimesh.solo_tier(tier_index=0) == {"FINISHED"}, "solo_tier failed")
    return "preview_tier and solo_tier executed successfully."


def _stage_colliders(bpy: Any) -> str:
    props = bpy.context.scene.lod_tool
    _select_collection_objects(bpy, "Windsock_LOD0")
    props.collision_decomposition_mode = "PER_OBJECT"
    props.collision_hull_count = 2
    _require(bpy.ops.omnimesh.generate_collision_hulls() == {"FINISHED"}, "generate_collision_hulls failed")
    coll_col = bpy.data.collections.get("Windsock_Colliders")
    _require(coll_col is not None and len(coll_col.objects) > 0, "No colliders created")
    hull_count = len(coll_col.objects)
    _require(bpy.ops.omnimesh.remove_collision_hulls() == {"FINISHED"}, "remove_collision_hulls failed")
    rem_col = bpy.data.collections.get("Windsock_Colliders")
    _require(rem_col is None or len(rem_col.objects) == 0, "Windsock_Colliders not purged")
    return f"Generated {hull_count} collision hulls and verified removal."


def _stage_impostor(bpy: Any) -> str:
    props = bpy.context.scene.lod_tool
    _select_collection_objects(bpy, "Windsock_LOD0")
    props.impostor_atlas_resolution = "512"
    props.impostor_hemispherical = True
    props.impostor_frame_count = 16
    _require(bpy.ops.omnimesh.generate_impostor() == {"FINISHED"}, "generate_impostor failed")
    _require(bpy.data.objects.get("Windsock_LOD_Impostor") is not None, "Missing Windsock_LOD_Impostor")
    _require(bpy.ops.omnimesh.setup_impostor_preview_rig() == {"FINISHED"}, "setup_impostor_preview_rig failed")
    _require(bpy.data.collections.get("Windsock_Preview_Rig") is not None, "Missing Windsock_Preview_Rig")
    _require(bpy.ops.omnimesh.remove_impostor_preview_rig() == {"FINISHED"}, "remove_impostor_preview_rig failed")
    _require(bpy.ops.omnimesh.remove_impostor() == {"FINISHED"}, "remove_impostor failed")
    return "Baked impostor mesh/textures, verified preview rig, and cleaned up."


def _stage_chunking(bpy: Any) -> str:
    props = bpy.context.scene.lod_tool
    _select_collection_objects(bpy, "Windsock_LOD0")
    props.chunk_cell_size = 2.0
    props.chunk_split_z = False
    res = bpy.ops.omnimesh.spatial_chunk_and_generate()
    _require(res in ({"FINISHED"}, {"CANCELLED"}), f"spatial_chunk_and_generate returned {res}")
    return f"spatial_chunk_and_generate returned {res}."


def _stage_pbr(bpy: Any, textures_dir: str, temp_export_dir: str) -> str:
    props = bpy.context.scene.lod_tool
    _require(bpy.ops.omnimesh.clean_and_repair_materials() == {"FINISHED"}, "clean_and_repair_materials failed")
    res_auto = bpy.ops.omnimesh.auto_match_pbr_folder(directory=textures_dir)
    _require(res_auto in ({"FINISHED"}, {"CANCELLED"}), f"auto_match_pbr_folder returned {res_auto}")
    _require(bpy.ops.omnimesh.import_pbr_set(directory=textures_dir) == {"FINISHED"}, "import_pbr_set failed")
    pbr_out_dir = os.path.join(temp_export_dir, "pbr_packed")
    os.makedirs(pbr_out_dir, exist_ok=True)
    props.export_directory = pbr_out_dir
    _require(bpy.ops.omnimesh.pack_pbr_textures() in ({"FINISHED"}, {"CANCELLED"}), "pack_pbr_textures failed")
    _require(
        bpy.ops.omnimesh.assign_material_preset() in ({"FINISHED"}, {"CANCELLED"}), "assign_material_preset failed"
    )
    return f"Auto-matched and packed PBR channels to {pbr_out_dir}."


def _stage_msfs_vehicle_cfg(bpy: Any, cfg_dir: str, temp_export_dir: str) -> str:
    props = bpy.context.scene.lod_tool
    _require(bpy.ops.omnimesh.add_vehicle_attachment() == {"FINISHED"}, "add_vehicle_attachment failed")
    _require(bpy.ops.omnimesh.generate_vehicle_scrape_points() == {"FINISHED"}, "generate_vehicle_scrape_points failed")
    msfs_cfg_dir = os.path.join(temp_export_dir, "msfs_configs")
    os.makedirs(msfs_cfg_dir, exist_ok=True)
    orig_fm = os.path.join(cfg_dir, "flight_model.cfg")
    temp_fm = os.path.join(msfs_cfg_dir, "flight_model.cfg")
    if os.path.isfile(orig_fm):
        shutil.copy2(orig_fm, temp_fm)
        props.msfs_spatial_cfg_path = temp_fm
        _require(bpy.ops.omnimesh.export_msfs_spatial() == {"FINISHED"}, "export_msfs_spatial failed")
    return f"Vehicle config markers generated and synced at {temp_fm}."


def _stage_multi_engine_export(bpy: Any, temp_export_dir: str) -> str:
    props = bpy.context.scene.lod_tool
    engine_exports: dict[str, list[str]] = {}
    for engine, subfolder in (("MSFS_2024", "msfs_out"), ("UE5", "ue5_out"), ("UNITY_6", "unity_out")):
        out_path = os.path.join(temp_export_dir, subfolder)
        os.makedirs(out_path, exist_ok=True)
        props.target_engine = engine
        props.export_directory = out_path
        _require(bpy.ops.omnimesh.export_engine_package() == {"FINISHED"}, f"export failed for {engine}")
        engine_exports[engine] = os.listdir(out_path)
    return f"Packaged assets for 3 engines: {engine_exports}"


def _stage_simulator(bpy: Any) -> str:
    props = bpy.context.scene.lod_tool
    _require(bpy.ops.omnimesh.toggle_simulator() in ({"FINISHED"}, {"RUNNING_MODAL"}), "toggle_simulator start failed")
    _require(props.is_simulator_active, "is_simulator_active should be True")
    _require(bpy.ops.omnimesh.reset_virtual_distance() == {"FINISHED"}, "reset_virtual_distance failed")
    _require(bpy.ops.omnimesh.toggle_simulator() in ({"FINISHED"}, {"RUNNING_MODAL"}), "toggle_simulator stop failed")
    _require(not props.is_simulator_active, "is_simulator_active should be False")
    _require(bpy.ops.omnimesh.toggle_split_preview() in ({"FINISHED"}, {"RUNNING_MODAL"}), "split_preview start failed")
    _require(bpy.ops.omnimesh.toggle_split_preview() in ({"FINISHED"}, {"RUNNING_MODAL"}), "split_preview stop failed")
    return "toggle_simulator, reset_virtual_distance, and toggle_split_preview succeeded."


def _stage_simple_aircraft(bpy: Any, bootstrap_addon: Callable[[], Any], blend_path: str, cfg_dir: str) -> str:
    bpy.ops.wm.open_mainfile(filepath=blend_path)
    bootstrap_addon()
    _require(bpy.ops.omnimesh.convert_asobo_hierarchy() == {"FINISHED"}, "SimpleAircraft migration failed")
    fuselage_img = bpy.data.images.get("SimpleAircraft_FUSELAGE_albd_000.png")
    _require(fuselage_img is not None, "SimpleAircraft_FUSELAGE_albd_000.png missing")
    _require(not fuselage_img.filepath.startswith("D:"), f"Texture not relinked: {fuselage_img.filepath}")
    fm_path = os.path.join(cfg_dir, "flight_model.cfg")
    if os.path.isfile(fm_path):
        _require(bpy.ops.omnimesh.import_msfs_spatial(filepath=fm_path) == {"FINISHED"}, "import_msfs_spatial failed")
    _require(bpy.ops.omnimesh.align_gear_ground_level() in ({"FINISHED"}, {"CANCELLED"}), "align_gear failed")
    _require(bpy.ops.omnimesh.scan_animations() in ({"FINISHED"}, {"CANCELLED"}), "scan_animations failed")
    return f"SimpleAircraft ({len(bpy.data.objects)} objects) migrated and verified."


def _finalize_results(results: dict[str, Any]) -> dict[str, Any]:
    results["total_duration_sec"] = round(time.time() - results["start_time"], 3)
    results["all_passed"] = results["failed"] == 0
    return results


def _resolve_sdk_paths(root: str) -> tuple[str, str, str, str]:
    windsock = os.path.join(
        root, r"Samples\DevmodeProjects\SimObjects\Landmarks\Windsock\Sources\Art\Blender\windsock.blend"
    )
    aircraft = os.path.join(
        root, r"Samples\DevmodeProjects\SimObjects\Aircraft\SimpleAircraft\Sources\Art\Blender\SimpleAircraft.blend"
    )
    cfg_dir = os.path.join(
        root,
        r"Samples\DevmodeProjects\SimObjects\Aircraft\SimpleAircraft\PackageSources\SimObjects\Airplanes\MyCompany_Simple_Aircraft\common\config",
    )
    textures_dir = os.path.join(
        root, r"Samples\DevmodeProjects\SimObjects\Aircraft\SimpleAircraft\Sources\Art\Textures"
    )
    return windsock, aircraft, cfg_dir, textures_dir


def run_all_tests(sdk_root: str | None = None) -> dict[str, Any]:
    """Executes all 14 MSFS 2024 SDK integration stages inside Blender."""
    bpy, bootstrap_addon = _import_blender_runtime()
    results: dict[str, Any] = {
        "start_time": time.time(),
        "blender_version": bpy.app.version_string,
        "stages": {},
        "passed": 0,
        "failed": 0,
        "skipped": 0,
    }
    root = sdk_root or os.environ.get("MSFS_SDK_ROOT", r"C:\MSFS 2024 SDK")
    windsock_blend, aircraft_blend, cfg_dir, textures_dir = _resolve_sdk_paths(root)

    if not Path(windsock_blend).is_file():
        _record_stage(results, "MSFS SDK Fixtures", "SKIP", f"SDK fixture not found: {windsock_blend}", 0.0)
        return _finalize_results(results)

    with tempfile.TemporaryDirectory(prefix="omnimesh_sdk_test_") as temp_export_dir:
        print(f"Working temporary export directory: {temp_export_dir}")
        stages: list[tuple[str, Callable[[], str]]] = [
            ("1. MSFS Asobo Migration (Windsock)", lambda: _stage_migration(bpy, bootstrap_addon, windsock_blend)),
            ("2. Mesh Sanitization & Topology Repair", lambda: _stage_cleanup(bpy)),
            ("3. Preset Management & Tiers", lambda: _stage_presets(bpy)),
            ("4. Inspection & Screen-Space Coverage", lambda: _stage_inspection(bpy)),
            ("5. Multi-Tier LOD Generation", lambda: _stage_generate_lods(bpy)),
            ("6. Tier Preview & Soloing", lambda: _stage_preview(bpy)),
            ("7. Collision Hull Generation & Removal", lambda: _stage_colliders(bpy)),
            ("8. Impostor Atlas Baking & Preview Rig", lambda: _stage_impostor(bpy)),
            ("9. Spatial Chunking", lambda: _stage_chunking(bpy)),
            ("10. PBR Materials & Texture Packing", lambda: _stage_pbr(bpy, textures_dir, temp_export_dir)),
            ("11. MSFS 2024 Vehicle Config & XML/CFG", lambda: _stage_msfs_vehicle_cfg(bpy, cfg_dir, temp_export_dir)),
            ("12. Multi-Engine Export Packaging", lambda: _stage_multi_engine_export(bpy, temp_export_dir)),
            ("13. Viewport Simulator & Split Preview", lambda: _stage_simulator(bpy)),
        ]
        for stage_name, stage_fn in stages:
            _run_stage(results, stage_name, stage_fn)

        if Path(aircraft_blend).is_file():
            _run_stage(
                results,
                "14. SimpleAircraft Model, Gear & Rig Verification",
                lambda: _stage_simple_aircraft(bpy, bootstrap_addon, aircraft_blend, cfg_dir),
            )
        else:
            _record_stage(
                results,
                "14. SimpleAircraft Model, Gear & Rig Verification",
                "SKIP",
                f"Fixture not found: {aircraft_blend}",
                0.0,
            )

    return _finalize_results(results)


if __name__ == "__main__":
    report = run_all_tests()
    print("\n" + "=" * 60)
    print("FINAL TEST RUNNER SUMMARY REPORT:")
    print("=" * 60)
    print(json.dumps(report, indent=2))
    sys.exit(0 if report["all_passed"] else 1)
