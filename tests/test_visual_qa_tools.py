"""Pure-Python unit and boundary tests for Phase B Visual QA tooling."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest

from scripts import run_visual_qa, visual_qa_worker


def _clean_metrics() -> dict[str, object]:
    return {
        "asset_name": "QA_HardSurface",
        "preset": "Game Balanced",
        "unit_scale": 1.0,
        "lod0_tris_before": 1200,
        "lod0_tris_after": 1200,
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
            {"tier_index": 0, "name": "LOD0", "actual_tris": 1200, "mat_slots_count": 4, "distance_m": 5.0},
            {"tier_index": 1, "name": "LOD1", "actual_tris": 600, "mat_slots_count": 4, "distance_m": 15.0},
            {"tier_index": 2, "name": "LOD2", "actual_tris": 240, "mat_slots_count": 1, "distance_m": 40.0},
        ],
    }


def test_evaluate_deterministic_alerts_clean_returns_empty() -> None:
    assert visual_qa_worker.evaluate_deterministic_alerts(_clean_metrics()) == []


def test_evaluate_deterministic_alerts_catches_each_invariant() -> None:
    # 1. LOD0 triangle mutation
    m_mut = _clean_metrics()
    m_mut["lod0_tris_after"] = 1150
    assert any("LOD0 triangle count mutated" in a for a in visual_qa_worker.evaluate_deterministic_alerts(m_mut))

    # 2. LOD1 zero tris and no reduction vs LOD0
    m_zero = _clean_metrics()
    m_zero["tiers"] = [
        {"tier_index": 0, "name": "LOD0", "actual_tris": 1200, "mat_slots_count": 4},
        {"tier_index": 1, "name": "LOD1", "actual_tris": 0, "mat_slots_count": 1},
    ]
    assert any("non-positive triangle count" in a for a in visual_qa_worker.evaluate_deterministic_alerts(m_zero))

    m_nored = _clean_metrics()
    m_nored["tiers"] = [
        {"tier_index": 0, "name": "LOD0", "actual_tris": 1200, "mat_slots_count": 4},
        {"tier_index": 1, "name": "LOD1", "actual_tris": 1200, "mat_slots_count": 1},
    ]
    assert any("failed to reduce triangles" in a for a in visual_qa_worker.evaluate_deterministic_alerts(m_nored))

    # 3. Deepest non-impostor LOD failed to reduce material slots
    m_mat = _clean_metrics()
    m_mat["tiers"] = [
        {"tier_index": 0, "name": "LOD0", "actual_tris": 1200, "mat_slots_count": 4},
        {"tier_index": 1, "name": "LOD1", "actual_tris": 600, "mat_slots_count": 4},
        {"tier_index": 2, "name": "LOD2", "actual_tris": 240, "mat_slots_count": 4},
    ]
    assert any("failed to reduce material slots" in a for a in visual_qa_worker.evaluate_deterministic_alerts(m_mat))

    # 4. Bounding-box drift > 5% on LOD1 vs LOD0
    m_bbox = _clean_metrics()
    m_bbox["lod1_bbox_drift_pct"] = 7.25
    assert any("bounding-box extent drift" in a for a in visual_qa_worker.evaluate_deterministic_alerts(m_bbox))

    # 5. Non-finite vertex/normal values
    m_nan = _clean_metrics()
    m_nan["non_finite_count"] = 3
    assert any("Non-finite" in a for a in visual_qa_worker.evaluate_deterministic_alerts(m_nan))

    # 6. GPU occlusion requested but fell back to CPU
    m_gpu = _clean_metrics()
    m_gpu["gpu_occlusion_fallback_to_cpu"] = True
    m_gpu["gpu_occlusion_succeeded"] = False
    assert any("GPU occlusion" in a for a in visual_qa_worker.evaluate_deterministic_alerts(m_gpu))


def test_render_review_brief_md_embeds_metrics_shots_alerts_and_rubric() -> None:
    metrics = _clean_metrics()
    shots = ["01_ui_lods_simple.png", "05_viewport_lod0.png"]
    clean_md = visual_qa_worker.render_review_brief_md(metrics, shots, [])
    assert "QA_HardSurface" in clean_md
    assert "01_ui_lods_simple.png" in clean_md
    assert "05_viewport_lod0.png" in clean_md
    assert "- None" in clean_md
    assert "Vision-QA Defect Rubric" in clean_md
    assert "Metric Parity" in clean_md

    alert_md = visual_qa_worker.render_review_brief_md(metrics, shots, ["LOD1 drift > 5%"])
    assert "**ALERT**: LOD1 drift > 5%" in alert_md


def _write_fake_qa_bundle(out_dir: Path, *, alerts: list[str] | None = None) -> None:
    shots = ["01_ui_lods_simple.png", "05_viewport_lod0.png"]
    for shot in shots:
        (out_dir / shot).write_bytes(b"\x89PNG\r\n\x1a\n")
    (out_dir / "state.blend").write_bytes(b"BLENDER")
    (out_dir / "qa_review_brief.md").write_text("# Brief\n", encoding="utf-8")
    payload = _clean_metrics()
    payload["screenshots"] = shots
    payload["deterministic_alerts"] = list(alerts or [])
    (out_dir / "qa_metrics.json").write_text(json.dumps(payload), encoding="utf-8")


def test_run_visual_qa_cli_gui_args_and_exit_codes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out_dir = tmp_path / "qa_out"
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
    assert "--background" not in cmd
    assert "--window-geometry" in cmd
    assert "1920" in cmd and "1080" in cmd
    assert "--preset" in cmd and "Game Balanced" in cmd
    assert captured["timeout"] == 90
    env = captured["env"]
    assert isinstance(env, dict)
    assert "OMNIMESH_QA_REPO_ROOT" in env
    assert env["OMNIMESH_QA_EXTENSION_ZIP"] == "/tmp/omnimesh.zip"

    # Exit code 2 when deterministic alerts are present
    def _fake_run_alerts(
        cmd: list[str],
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout: int | None = None,
        check: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        _write_fake_qa_bundle(out_dir, alerts=["LOD0 mutated"])
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(run_visual_qa.subprocess, "run", _fake_run_alerts)
    assert run_visual_qa.main(["--output-dir", str(out_dir)]) == 2

    # Exit code 1 on timeout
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

    # Exit code 1 on qa_error.txt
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

    # Exit code 1 when required artifacts are missing
    def _fake_incomplete(
        cmd: list[str],
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout: int | None = None,
        check: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(run_visual_qa.subprocess, "run", _fake_incomplete)
    assert run_visual_qa.main(["--output-dir", str(out_dir)]) == 1
