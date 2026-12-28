"""Pure-Python unit and boundary tests for deterministic Visual Regression QA tooling."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

import numpy as np
import pytest

from scripts import run_visual_qa, visual_qa_metrics


def _clean_metrics() -> dict[str, object]:
    return {
        "asset_name": "QA_HardSurface",
        "preset": "Game Balanced",
        "unit_scale": 1.0,
        "lod0_tris_before": 1200,
        "lod0_tris_after": 1200,
        "lod0_immutability_ok": True,
        "lod0_bbox_dims": [2.0, 2.0, 3.1],
        "lod1_bbox_dims": [2.0, 2.0, 3.08],
        "lod1_bbox_drift_pct": 0.645,
        "input_micro_material_count": 3,
        "material_reduction_enabled": True,
        "non_finite_count": 0,
        "use_occlusion_culling": True,
        "gpu_occlusion_calls": 2,
        "gpu_occlusion_succeeded": True,
        "gpu_occlusion_fallback_to_cpu": False,
        "tiers": [
            {
                "tier_index": 0,
                "name": "LOD0",
                "actual_tris": 1200,
                "mat_slots_count": 4,
                "distance_m": 5.0,
                "silhouette_iou_34": 1.0,
                "silhouette_iou_side": 1.0,
                "mesh_health_issues": [],
            },
            {
                "tier_index": 1,
                "name": "LOD1",
                "actual_tris": 600,
                "mat_slots_count": 4,
                "distance_m": 15.0,
                "silhouette_iou_34": 0.96,
                "silhouette_iou_side": 0.94,
                "mesh_health_issues": [],
            },
            {
                "tier_index": 2,
                "name": "LOD2",
                "actual_tris": 240,
                "mat_slots_count": 1,
                "distance_m": 40.0,
                "silhouette_iou_34": 0.88,
                "silhouette_iou_side": 0.85,
                "mesh_health_issues": [],
            },
        ],
    }


def test_silhouette_mask_and_iou_metrics_and_boundaries() -> None:
    rgba = np.zeros((4, 4, 4), dtype=np.float32)
    rgba[..., 3] = 1.0
    rgba[1:3, 1:3, :3] = 1.0
    mask_a = visual_qa_metrics.extract_silhouette_mask(rgba)
    assert int(np.count_nonzero(mask_a)) == 4
    assert visual_qa_metrics.compute_silhouette_iou(mask_a, mask_a) == (1.0, 0.0)

    mask_b = np.zeros((4, 4), dtype=bool)
    mask_b[1:3, 1] = True  # covers 2 of 4 reference pixels
    iou, missing_pct = visual_qa_metrics.compute_silhouette_iou(mask_a, mask_b)
    assert iou == pytest.approx(0.5)
    assert missing_pct == pytest.approx(50.0)

    # Disjoint and empty masks
    mask_disjoint = np.zeros((4, 4), dtype=bool)
    mask_disjoint[0, 0] = True
    assert visual_qa_metrics.compute_silhouette_iou(mask_a, mask_disjoint) == (0.0, 100.0)
    empty = np.zeros((4, 4), dtype=bool)
    assert visual_qa_metrics.compute_silhouette_iou(empty, empty) == (1.0, 0.0)

    # Shape and channel boundary validation
    with pytest.raises(ValueError, match="Expected"):
        visual_qa_metrics.extract_silhouette_mask(np.zeros((4, 4), dtype=np.float32))
    with pytest.raises(ValueError, match="shapes must match"):
        visual_qa_metrics.compute_silhouette_iou(mask_a, np.zeros((2, 2), dtype=bool))


def test_build_contact_sheet_rgba_layout_and_validation() -> None:
    red = np.zeros((4, 6, 4), dtype=np.float32)
    red[..., 0] = 1.0
    red[..., 3] = 1.0
    green = np.zeros((4, 6, 4), dtype=np.float32)
    green[..., 1] = 1.0
    green[..., 3] = 1.0
    blue = np.zeros((4, 6, 4), dtype=np.float32)
    blue[..., 2] = 1.0
    blue[..., 3] = 1.0

    sheet = visual_qa_metrics.build_contact_sheet_rgba([[red, green], [blue]], pad_px=2)
    assert sheet.shape == (14, 18, 4)  # 2*4 + 3*2, 2*6 + 3*2
    # Row 0 sits visually at top (high Y in bottom-left origin)
    np.testing.assert_allclose(sheet[8:12, 2:8, :], red)
    np.testing.assert_allclose(sheet[8:12, 10:16, :], green)
    # Row 1 sits visually at bottom
    np.testing.assert_allclose(sheet[2:6, 2:8, :], blue)
    # Empty slot retains dark neutral canvas background
    assert sheet[2, 10, 0] == pytest.approx(0.08)

    with pytest.raises(ValueError, match="non-empty"):
        visual_qa_metrics.build_contact_sheet_rgba([])
    with pytest.raises(ValueError, match="match shape"):
        visual_qa_metrics.build_contact_sheet_rgba([[red, np.zeros((5, 6, 4), dtype=np.float32)]])
    with pytest.raises(ValueError, match="non-negative"):
        visual_qa_metrics.build_contact_sheet_rgba([[red]], pad_px=-1)


def test_crop_rgba_region_exact_and_clamped() -> None:
    img = np.zeros((10, 12, 4), dtype=np.float32)
    img[2:7, 3:9, 0] = 0.75
    img[..., 3] = 1.0

    cropped = visual_qa_metrics.crop_rgba_region(img, 3, 2, 6, 5)
    assert cropped.shape == (5, 6, 4)
    assert float(np.min(cropped[..., 0])) == pytest.approx(0.75)

    # Clamping beyond bounds
    clamped = visual_qa_metrics.crop_rgba_region(img, -5, 5, 50, 20)
    assert clamped.shape == (5, 12, 4)

    # Zero-size crop
    empty_crop = visual_qa_metrics.crop_rgba_region(img, 4, 4, 0, 5)
    assert empty_crop.shape == (5, 0, 4)

    with pytest.raises(ValueError, match="Expected"):
        visual_qa_metrics.crop_rgba_region(np.zeros((10, 12, 3), dtype=np.float32), 0, 0, 2, 2)


def test_compare_rgba_to_baseline_modes() -> None:
    base = np.full((10, 10, 4), 0.5, dtype=np.float32)
    base[..., 3] = 1.0

    # 1. Identical -> PASS, no diff image
    res_same, diff_same = visual_qa_metrics.compare_rgba_to_baseline(base, base)
    assert res_same["passed"] is True
    assert res_same["diff_pixel_pct"] == 0.0
    assert res_same["shape_mismatch"] is False
    assert diff_same is None

    # 2. Sub-threshold jitter (<= 0.03) -> PASS, no diff image
    jitter = base.copy()
    jitter[..., :3] += 0.02
    res_jit, diff_jit = visual_qa_metrics.compare_rgba_to_baseline(jitter, base, channel_tol=0.03, max_diff_pct=0.5)
    assert res_jit["passed"] is True
    assert res_jit["diff_pixel_pct"] == 0.0
    assert diff_jit is None

    # 3. Large patch delta -> FAIL with magenta diff overlay
    changed = base.copy()
    changed[0:2, 0:5, 0] = 1.0  # 10 / 100 = 10% pixels changed
    res_diff, diff_img = visual_qa_metrics.compare_rgba_to_baseline(changed, base, channel_tol=0.03, max_diff_pct=0.5)
    assert res_diff["passed"] is False
    assert res_diff["diff_pixel_pct"] == pytest.approx(10.0)
    assert diff_img is not None
    assert diff_img.shape == base.shape
    assert diff_img[0, 0, 0] == pytest.approx(1.0)
    assert diff_img[0, 0, 2] == pytest.approx(0.55)
    assert diff_img[9, 9, 0] == pytest.approx(0.5 * 0.25)

    # 4. Shape mismatch -> FAIL, no diff image
    res_shape, diff_shape = visual_qa_metrics.compare_rgba_to_baseline(base[:5, :, :], base)
    assert res_shape["passed"] is False
    assert res_shape["shape_mismatch"] is True
    assert diff_shape is None


def test_evaluate_deterministic_alerts_clean_and_all_invariants() -> None:
    assert visual_qa_metrics.evaluate_deterministic_alerts(_clean_metrics()) == []

    # 1. LOD0 triangle mutation and snapshot mutation
    m_mut = _clean_metrics()
    m_mut["lod0_tris_after"] = 1150
    m_mut["lod0_immutability_ok"] = False
    mut_alerts = visual_qa_metrics.evaluate_deterministic_alerts(m_mut)
    assert any("LOD0 triangle count mutated" in a for a in mut_alerts)
    assert any("LOD0_MUTATED" in a for a in mut_alerts)

    # 2. Mesh health issues
    m_health = _clean_metrics()
    m_health["tiers"] = [
        {"tier_index": 0, "name": "LOD0", "actual_tris": 1200, "mat_slots_count": 4, "mesh_health_issues": []},
        {
            "tier_index": 1,
            "name": "LOD1",
            "actual_tris": 600,
            "mat_slots_count": 4,
            "mesh_health_issues": ["Body_LOD1: mesh.validate() reported invalid geometry"],
        },
    ]
    assert any("MESH_HEALTH" in a for a in visual_qa_metrics.evaluate_deterministic_alerts(m_health))

    # 3. LOD1 zero tris and no reduction vs LOD0
    m_zero = _clean_metrics()
    m_zero["tiers"] = [
        {"tier_index": 0, "name": "LOD0", "actual_tris": 1200, "mat_slots_count": 4},
        {"tier_index": 1, "name": "LOD1", "actual_tris": 0, "mat_slots_count": 1},
    ]
    assert any("non-positive triangle count" in a for a in visual_qa_metrics.evaluate_deterministic_alerts(m_zero))

    m_nored = _clean_metrics()
    m_nored["tiers"] = [
        {"tier_index": 0, "name": "LOD0", "actual_tris": 1200, "mat_slots_count": 4},
        {"tier_index": 1, "name": "LOD1", "actual_tris": 1200, "mat_slots_count": 1},
    ]
    assert any("failed to reduce triangles" in a for a in visual_qa_metrics.evaluate_deterministic_alerts(m_nored))

    # 4. Deepest non-impostor LOD failed to reduce material slots
    m_mat = _clean_metrics()
    m_mat["tiers"] = [
        {"tier_index": 0, "name": "LOD0", "actual_tris": 1200, "mat_slots_count": 4},
        {"tier_index": 1, "name": "LOD1", "actual_tris": 600, "mat_slots_count": 4},
        {"tier_index": 2, "name": "LOD2", "actual_tris": 240, "mat_slots_count": 4},
    ]
    assert any("failed to reduce material slots" in a for a in visual_qa_metrics.evaluate_deterministic_alerts(m_mat))

    # 5. Bounding-box drift > 5% on LOD1 vs LOD0
    m_bbox = _clean_metrics()
    m_bbox["lod1_bbox_drift_pct"] = 7.25
    assert any("bounding-box extent drift" in a for a in visual_qa_metrics.evaluate_deterministic_alerts(m_bbox))

    # 6. Non-finite vertex/normal values & GPU occlusion fallback
    m_nan = _clean_metrics()
    m_nan["non_finite_count"] = 3
    assert any("Non-finite" in a for a in visual_qa_metrics.evaluate_deterministic_alerts(m_nan))

    m_gpu = _clean_metrics()
    m_gpu["gpu_occlusion_fallback_to_cpu"] = True
    m_gpu["gpu_occlusion_succeeded"] = False
    assert any("GPU occlusion" in a for a in visual_qa_metrics.evaluate_deterministic_alerts(m_gpu))

    # 7. Per-tier Silhouette IoU thresholds (and impostor skip)
    m_iou = _clean_metrics()
    m_iou["tiers"] = [
        {"tier_index": 0, "name": "LOD0", "actual_tris": 1200, "mat_slots_count": 4},
        {"tier_index": 1, "name": "LOD1", "actual_tris": 600, "mat_slots_count": 4, "silhouette_iou_34": 0.89},
        {"tier_index": 2, "name": "LOD2", "actual_tris": 240, "mat_slots_count": 2, "silhouette_iou_side": 0.79},
        {"tier_index": 3, "name": "LOD3", "actual_tris": 100, "mat_slots_count": 1, "silhouette_iou_34": 0.64},
        {
            "tier_index": 4,
            "name": "LOD4_IMP",
            "actual_tris": 12,
            "mat_slots_count": 1,
            "is_impostor": True,
            "silhouette_iou_34": 0.10,
        },
    ]
    iou_alerts = visual_qa_metrics.evaluate_deterministic_alerts(m_iou)
    assert any("SILHOUETTE_IOU LOD1" in a for a in iou_alerts)
    assert any("SILHOUETTE_IOU LOD2" in a for a in iou_alerts)
    assert any("SILHOUETTE_IOU LOD3" in a for a in iou_alerts)
    assert not any("LOD4_IMP" in a for a in iou_alerts)

    # 8. Baseline missing/fail/update-blocked/disabled
    m_base = _clean_metrics()
    m_base["baseline_report"] = {
        "enabled": True,
        "mode": "compare",
        "items": [
            {"file": "01_ui_lods_simple.png", "status": "MISSING"},
            {"file": "lod_contact_sheet.png", "status": "FAIL", "diff_pixel_pct": 2.5},
        ],
    }
    b_alerts = visual_qa_metrics.evaluate_deterministic_alerts(m_base)
    assert "MISSING_BASELINE: 01_ui_lods_simple.png" in b_alerts
    assert any("BASELINE_DIFF: lod_contact_sheet.png" in a for a in b_alerts)

    m_upd_blocked = _clean_metrics()
    m_upd_blocked["baseline_report"] = {"enabled": True, "mode": "update", "status": "BLOCKED_BY_ALERTS", "items": []}
    assert any("BASELINE_UPDATE_BLOCKED" in a for a in visual_qa_metrics.evaluate_deterministic_alerts(m_upd_blocked))

    m_upd_ok = _clean_metrics()
    m_upd_ok["baseline_report"] = {"enabled": True, "mode": "update", "status": "UPDATED", "items": []}
    assert visual_qa_metrics.evaluate_deterministic_alerts(m_upd_ok) == []


def test_render_qa_summary_md_is_concise_and_structured() -> None:
    metrics = _clean_metrics()
    metrics["baseline_report"] = {
        "enabled": True,
        "mode": "compare",
        "status": "PASS",
        "baselines_dir": "qa_baselines/default_fixture",
        "items": [{"file": "lod_contact_sheet.png", "status": "PASS", "diff_pixel_pct": 0.0, "max_channel_delta": 0.0}],
    }
    summary = visual_qa_metrics.render_qa_summary_md(metrics, [])
    assert "# OmniMesh Visual QA Summary — `QA_HardSurface` (PASS)" in summary
    assert "IoU 3/4 | IoU Side | Mesh Health" in summary
    assert "Golden Baselines (PASS)" in summary
    assert "Vision-QA Defect Rubric" not in summary


def _write_fake_qa_bundle(out_dir: Path, *, alerts: list[str] | None = None) -> None:
    shots = ["lod_contact_sheet.png", "01_ui_lods_simple.png"]
    for shot in shots:
        (out_dir / shot).write_bytes(b"\x89PNG\r\n\x1a\n")
    (out_dir / "state.blend").write_bytes(b"BLENDER")
    (out_dir / "qa_summary.md").write_text("# Summary\n", encoding="utf-8")
    payload = _clean_metrics()
    payload["screenshots"] = shots
    payload["deterministic_alerts"] = list(alerts or [])
    payload["baseline_report"] = {"enabled": True, "mode": "compare", "status": "PASS", "baselines_dir": "base"}
    (out_dir / "qa_metrics.json").write_text(json.dumps(payload), encoding="utf-8")


def test_resolve_baselines_dir() -> None:
    default_dir = run_visual_qa.resolve_baselines_dir(None, None)
    assert default_dir.name == "default_fixture"
    assert default_dir.parent.name == "qa_baselines"

    asset_dir = run_visual_qa.resolve_baselines_dir(Path("my aircraft!.blend"), None)
    assert asset_dir.name == "my_aircraft"

    explicit = Path("custom/baselines")
    assert run_visual_qa.resolve_baselines_dir(Path("x.blend"), explicit) == explicit.resolve()


def test_run_visual_qa_cli_args_and_exit_codes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out_dir = tmp_path / "qa_out"
    base_dir = tmp_path / "baselines"
    blend_file = tmp_path / "sample.blend"
    blend_file.write_bytes(b"BLENDER")

    captured: dict[str, object] = {}
    monkeypatch.setattr(run_visual_qa, "find_blender_binary", lambda: "/usr/bin/blender")
    monkeypatch.setattr(run_visual_qa, "ensure_extension_zip", lambda _root: "/tmp/omnimesh.zip")

    def _fake_run_clean(
        cmd: list[str],
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout: int | None = None,
        check: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        captured["cmd"] = cmd
        captured["env"] = env
        captured["timeout"] = timeout
        _write_fake_qa_bundle(out_dir, alerts=[])
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(run_visual_qa.subprocess, "run", _fake_run_clean)
    rc_clean = run_visual_qa.main(
        [
            "--blend-file",
            str(blend_file),
            "--output-dir",
            str(out_dir),
            "--baselines-dir",
            str(base_dir),
            "--update-baselines",
            "--no-baseline-check",
            "--timeout",
            "90",
            "--preset",
            "Game Balanced",
        ]
    )
    assert rc_clean == 0
    cmd = captured["cmd"]
    assert isinstance(cmd, list)
    assert "-b" not in cmd
    assert "--window-geometry" in cmd
    assert "1920" in cmd and "1080" in cmd
    assert "--baselines-dir" in cmd and str(base_dir.resolve()) in cmd
    assert "--update-baselines" in cmd
    assert "--no-baseline-check" in cmd
    assert "--preset" in cmd and "Game Balanced" in cmd
    assert captured["timeout"] == 90

    # Exit code 2 when deterministic alerts are present
    def _fake_run_alerts(
        cmd: list[str],
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout: int | None = None,
        check: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        _write_fake_qa_bundle(out_dir, alerts=["MISSING_BASELINE: lod_contact_sheet.png"])
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(run_visual_qa.subprocess, "run", _fake_run_alerts)
    assert run_visual_qa.main(["--output-dir", str(out_dir)]) == 2

    # Exit code 1 on timeout, qa_error.txt, and missing required artifacts
    def _fake_timeout(
        cmd: list[str],
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout: int | None = None,
        check: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(cmd, timeout or 120)

    monkeypatch.setattr(run_visual_qa.subprocess, "run", _fake_timeout)
    assert run_visual_qa.main(["--output-dir", str(out_dir)]) == 1

    def _fake_worker_error(
        cmd: list[str],
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout: int | None = None,
        check: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        (out_dir / "qa_error.txt").write_text("Traceback\nRuntimeError: boom\n", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(run_visual_qa.subprocess, "run", _fake_worker_error)
    assert run_visual_qa.main(["--output-dir", str(out_dir)]) == 1

    def _fake_missing_sheet(
        cmd: list[str],
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout: int | None = None,
        check: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        _write_fake_qa_bundle(out_dir, alerts=[])
        (out_dir / "lod_contact_sheet.png").unlink()
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(run_visual_qa.subprocess, "run", _fake_missing_sheet)
    assert run_visual_qa.main(["--output-dir", str(out_dir)]) == 1
