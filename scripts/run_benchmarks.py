"""OmniMesh Empirical Performance & Decimation Benchmark Suite.

Blender 5.2+ (5.2 LTS / 5.3) Compatible. Executes reproducible, headless performance
profiling on procedural multi-feature test meshes (10k, 100k, and 500k polygons).
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
from typing import Any

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.run_blender_tests import find_blender_binary  # noqa: E402


def generate_benchmark_cylinder_bmesh(
    bm: Any,
    radial_segments: int,
    height_cuts: int,
    radius: float = 1.0,
    height: float = 3.0,
    ripple_amplitude: float = 0.15,
) -> tuple[int, int]:
    """Constructs a multi-feature procedural cylinder with planar caps and sinusoidal body ripple."""
    if radial_segments < 3:
        raise ValueError(f"radial_segments must be >= 3, got {radial_segments}")
    if height_cuts < 1:
        raise ValueError(f"height_cuts must be >= 1, got {height_cuts}")

    import bmesh

    n, m = radial_segments, height_cuts
    rings: list[list[Any]] = []
    for i in range(m + 1):
        z = -height * 0.5 + height * (i / float(m))
        is_cap_ring = i in (0, m)
        ring: list[Any] = []
        for j in range(n):
            theta = 2.0 * math.pi * (j / float(n))
            r = radius if is_cap_ring else radius + ripple_amplitude * math.sin(6.0 * z + 8.0 * theta)
            ring.append(bm.verts.new((r * math.cos(theta), r * math.sin(theta), z)))
        rings.append(ring)

    v_bot = bm.verts.new((0.0, 0.0, -height * 0.5))
    v_top = bm.verts.new((0.0, 0.0, height * 0.5))
    for j in range(n):
        j_next = (j + 1) % n
        bm.faces.new((v_bot, rings[0][j_next], rings[0][j]))
        bm.faces.new((v_top, rings[m][j], rings[m][j_next]))
    for i in range(m):
        for j in range(n):
            j_next = (j + 1) % n
            bm.faces.new((rings[i][j], rings[i][j_next], rings[i + 1][j_next], rings[i + 1][j]))

    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    return v_bot.index, v_top.index


def _bench_planar_dissolve(mesh_lod0: Any, raw_tri_count: int) -> dict[str, Any]:
    import bmesh
    from core.decimator import MeshDecimator

    bm_planar = bmesh.new()
    try:
        bm_planar.from_mesh(mesh_lod0)
        t0 = time.perf_counter()
        MeshDecimator.apply_planar_limited_dissolve(bm_planar, angle_limit_rad=math.radians(5.0))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        after_faces = len(bm_planar.faces)
    finally:
        bm_planar.free()
    return {
        "before_faces": raw_tri_count,
        "after_faces": after_faces,
        "faces_collapsed": raw_tri_count - after_faces,
        "elapsed_ms": round(elapsed_ms, 2),
        "throughput_faces_per_sec": int(raw_tri_count / max(1e-6, elapsed_ms / 1000.0)),
    }


def _bench_weight_clamping(obj_lod0: Any, mesh_lod0: Any, raw_vert_count: int) -> dict[str, Any]:
    from core.rigging import WeightSanitizer

    vg_names = ("Root", "Spine", "Arm_L", "Arm_R", "Leg_L", "Leg_R")
    vgs = [obj_lod0.vertex_groups.new(name=n) for n in vg_names]
    for v in mesh_lod0.vertices:
        z = v.co.z
        for idx, vg in enumerate(vgs):
            dist = abs(z - (-1.5 + 0.6 * idx))
            vg.add([v.index], max(0.02, 1.0 - 0.5 * dist), "REPLACE")

    t0 = time.perf_counter()
    weight_res = WeightSanitizer.normalize_and_clamp_weights(obj_lod0, max_influences=4, micro_weight_epsilon=0.01)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "vertices_processed": raw_vert_count,
        "max_influences_enforced": 4,
        "singularities_fixed": weight_res.get("singularities_fixed", 0),
        "purged_groups": weight_res.get("purged_vgs", 0),
        "elapsed_ms": round(elapsed_ms, 2),
        "throughput_verts_per_sec": int(raw_vert_count / max(1e-6, elapsed_ms / 1000.0)),
    }


def _bench_qem_tier(
    obj_name: str,
    mesh_lod0: Any,
    raw_tri_count: int,
    pinned_indices: set[int],
    target_ratio: float,
) -> tuple[Any, Any, dict[str, Any]]:
    import bmesh
    import bpy
    from core.decimator import MeshDecimator

    mesh_copy = mesh_lod0.copy()
    if mesh_copy is None:
        raise RuntimeError(f"Failed copying mesh for {obj_name}")
    obj = bpy.data.objects.new(obj_name, mesh_copy)
    bpy.context.scene.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)

    bm_qem = bmesh.new()
    try:
        bm_qem.from_mesh(mesh_copy)
        t0 = time.perf_counter()
        MeshDecimator.inject_curvature_weights(
            obj, bm_qem, pinned_vert_indices=pinned_indices, group_name="OmniMesh_Protection"
        )
    finally:
        bm_qem.free()

    MeshDecimator.execute_decimate_qem(
        obj, target_ratio=target_ratio, use_curvature_weight=True, group_name="OmniMesh_Protection", cleanup_group=True
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    post_tris = len(mesh_copy.polygons)
    metrics = {
        "before_triangles": raw_tri_count,
        "after_triangles": post_tris,
        "ratio_achieved": round(post_tris / float(raw_tri_count), 4),
        "elapsed_ms": round(elapsed_ms, 2),
        "throughput_tris_per_sec": int(raw_tri_count / max(1e-6, elapsed_ms / 1000.0)),
    }
    return obj, mesh_copy, metrics


def _bench_normal_reprojection(obj_lod0: Any, obj_lod1: Any, raw_tri_count: int, post_tri_qem50: int) -> dict[str, Any]:
    from core.normals import NormalManager

    t0 = time.perf_counter()
    norm_success = NormalManager.reproject_custom_split_normals(obj_lod1, source_lod0=obj_lod0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "source_triangles": raw_tri_count,
        "target_triangles": post_tri_qem50,
        "success": norm_success,
        "elapsed_ms": round(elapsed_ms, 2),
        "throughput_tris_per_sec": int(post_tri_qem50 / max(1e-6, elapsed_ms / 1000.0)),
    }


def run_single_tier_benchmark(target_name: str, radial_segments: int, height_cuts: int) -> dict[str, Any]:
    """Profiles all core LOD operations for a specific polygon tier."""
    import bmesh
    import bpy

    created_objs: list[Any] = []
    created_meshes: list[Any] = []
    bm = bmesh.new()
    try:
        t0_gen = time.perf_counter()
        v_bot_idx, v_top_idx = generate_benchmark_cylinder_bmesh(
            bm, radial_segments=radial_segments, height_cuts=height_cuts
        )
        raw_tri_count, raw_vert_count = len(bm.faces), len(bm.verts)
        mesh_lod0 = bpy.data.meshes.new(f"BenchMesh_{target_name}_LOD0")
        created_meshes.append(mesh_lod0)
        bm.to_mesh(mesh_lod0)
        mesh_lod0.update()
        obj_lod0 = bpy.data.objects.new(f"BenchObj_{target_name}_LOD0", mesh_lod0)
        created_objs.append(obj_lod0)
        bpy.context.scene.collection.objects.link(obj_lod0)
        bpy.context.view_layer.objects.active = obj_lod0
        obj_lod0.select_set(True)
        dt_gen_ms = (time.perf_counter() - t0_gen) * 1000.0

        pinned = {v_bot_idx, v_top_idx}
        planar = _bench_planar_dissolve(mesh_lod0, raw_tri_count)
        weights = _bench_weight_clamping(obj_lod0, mesh_lod0, raw_vert_count)
        obj_lod1, mesh_lod1, qem50 = _bench_qem_tier(
            f"BenchObj_{target_name}_LOD1", mesh_lod0, raw_tri_count, pinned, 0.5
        )
        created_objs.append(obj_lod1)
        created_meshes.append(mesh_lod1)
        normals = _bench_normal_reprojection(obj_lod0, obj_lod1, raw_tri_count, qem50["after_triangles"])
        obj_lod3, mesh_lod3, qem10 = _bench_qem_tier(
            f"BenchObj_{target_name}_LOD3", mesh_lod0, raw_tri_count, pinned, 0.1
        )
        created_objs.append(obj_lod3)
        created_meshes.append(mesh_lod3)
        return {
            "tier": target_name,
            "input_triangles": raw_tri_count,
            "input_vertices": raw_vert_count,
            "mesh_generation_ms": round(dt_gen_ms, 2),
            "planar_dissolve": planar,
            "bone_weight_clamping": weights,
            "qem_decimate_50": qem50,
            "normal_reprojection": normals,
            "qem_decimate_10": qem10,
        }
    finally:
        for obj in created_objs:
            bpy.data.objects.remove(obj, do_unlink=True)
        for mesh in created_meshes:
            bpy.data.meshes.remove(mesh, do_unlink=True)
        bm.free()


def _write_json_atomic(output_path: str, payload: dict[str, Any]) -> None:
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".omnimesh_bench_", suffix=".json", dir=dest.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp_path, dest)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def run_worker_in_blender(tier_mode: str, output_path: str) -> None:
    """Entry point when executed inside Blender subprocess."""
    import bpy

    configs = (
        [("10k", 100, 50), ("100k", 314, 160)]
        if tier_mode == "QUICK"
        else [("10k", 100, 50), ("100k", 314, 160), ("500k", 708, 354)]
    )
    results: dict[str, Any] = {
        "metadata": {
            "blender_version": ".".join(str(x) for x in bpy.app.version),
            "python_version": platform.python_version(),
            "os": platform.system(),
            "os_release": platform.release(),
            "architecture": platform.machine(),
            "processor": platform.processor(),
            "tier_mode": tier_mode,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "tiers": {},
    }

    print(f"\n[BENCHMARK] Executing OmniMesh Benchmarks ({tier_mode} mode)...")
    for name, n, m in configs:
        print(f"[BENCHMARK] Running tier '{name}' (segments={n}, cuts={m})...")
        tier_data = run_single_tier_benchmark(name, radial_segments=n, height_cuts=m)
        results["tiers"][name] = tier_data
        print(f"[BENCHMARK] Tier '{name}' completed successfully ({tier_data['input_triangles']} triangles).")

    _write_json_atomic(output_path, results)
    print(f"\n[BENCHMARK] Results saved to: {output_path}")


def print_markdown_summary(json_path: str) -> None:
    """Parses benchmark JSON and renders a clean empirical markdown summary table."""
    path = Path(json_path)
    if not path.is_file():
        return
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[ERROR] Failed reading benchmark JSON '{json_path}': {exc}", file=sys.stderr)
        return
    if not isinstance(data, dict):
        print(f"[ERROR] Invalid benchmark JSON root in '{json_path}': expected object.", file=sys.stderr)
        return

    meta = data.get("metadata", {})
    tiers = data.get("tiers", {})
    print("\n" + "=" * 70)
    print("OmniMesh Empirical Performance Benchmark Results")
    print("=" * 70)
    print(f"Platform: {meta.get('os')} ({meta.get('architecture')}) | Blender: {meta.get('blender_version')}")
    print(f"Date: {meta.get('timestamp')}")
    print("\n### Empirical Benchmark Table\n")
    print(
        "| Poly Tier | Triangles | Planar Dissolve | Bone Clamping | QEM LOD1 (50%) | QEM LOD3 (10%) | Split Normal Xfer |"
    )
    print("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
    for tier_name, t in tiers.items():
        tris = f"{t.get('input_triangles', 0):,}"
        planar = f"{t.get('planar_dissolve', {}).get('elapsed_ms', 0):.1f} ms"
        weight = f"{t.get('bone_weight_clamping', {}).get('elapsed_ms', 0):.1f} ms"
        qem50 = f"{t.get('qem_decimate_50', {}).get('elapsed_ms', 0):.1f} ms"
        qem10 = f"{t.get('qem_decimate_10', {}).get('elapsed_ms', 0):.1f} ms"
        norm = f"{t.get('normal_reprojection', {}).get('elapsed_ms', 0):.1f} ms"
        print(f"| **{tier_name}** | {tris} | {planar} | {weight} | {qem50} | {qem10} | {norm} |")
    print("\n" + "=" * 70)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="OmniMesh Headless Performance Benchmark Suite")
    parser.add_argument("--in-blender", action="store_true", help="Internal flag for headless Blender execution.")
    parser.add_argument("--full", action="store_true", help="Run full suite including 500k tier.")
    parser.add_argument("--quick", action="store_true", help="Run quick suite (10k and 100k tiers).")
    parser.add_argument("--output", default="benchmark_results.json", help="Target output JSON path.")
    raw = list(sys.argv[1:] if argv is None else argv)
    if "--" in raw:
        raw = raw[raw.index("--") + 1 :]
    args, _ = parser.parse_known_args(raw)
    return args


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for spawning or executing the benchmark suite."""
    args = _parse_args(argv)
    tier_mode = "FULL" if args.full else "QUICK"
    output_path = os.path.abspath(args.output)

    if args.in_blender:
        run_worker_in_blender(tier_mode=tier_mode, output_path=output_path)
        return 0

    blender_bin = find_blender_binary()
    if not blender_bin:
        print("[ERROR] Blender binary not found. Set BLENDER_PATH or install Blender.", file=sys.stderr)
        return 1

    print(f"[INFO] Using Blender: {blender_bin}")
    cmd = [
        blender_bin,
        "-b",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "--python",
        os.path.abspath(__file__),
        "--",
        "--in-blender",
        "--output",
        output_path,
        "--full" if args.full else "--quick",
    ]
    res = subprocess.run(cmd, check=False)
    if res.returncode != 0:
        print(f"[ERROR] Benchmark subprocess failed with exit code {res.returncode}", file=sys.stderr)
        return res.returncode

    print_markdown_summary(output_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
