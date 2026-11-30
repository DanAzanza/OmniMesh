"""Unit and negative boundary tests for scripts/verify_ci.py dual-runtime coverage gating."""

from __future__ import annotations

from pathlib import Path

from coverage.data import CoverageData

from scripts.verify_ci import main as verify_ci_main
from scripts.verify_ci import merge_dual_runtime_coverage


def _write_cov_db(db_path: Path, file_hits: dict[str, list[int]]) -> None:
    cov_data = CoverageData(str(db_path))
    cov_data.add_lines(file_hits)
    cov_data.write()


def test_merge_dual_runtime_coverage_fails_closed_when_host_missing(tmp_path: Path) -> None:
    _write_cov_db(tmp_path / ".coverage.in_blender", {str(tmp_path / "mod.py"): [1, 2]})

    assert merge_dual_runtime_coverage(str(tmp_path)) is False
    assert (tmp_path / ".coverage.in_blender").is_file()


def test_merge_dual_runtime_coverage_fails_closed_when_blender_missing(tmp_path: Path) -> None:
    _write_cov_db(tmp_path / ".coverage", {str(tmp_path / "mod.py"): [1, 2]})

    assert merge_dual_runtime_coverage(str(tmp_path)) is False
    assert (tmp_path / ".coverage").is_file()


def test_merge_coverage_only_does_not_delete_existing_artifacts_on_missing_pair(tmp_path: Path) -> None:
    host_cov = tmp_path / ".coverage"
    _write_cov_db(host_cov, {str(tmp_path / "mod.py"): [1]})

    rc = verify_ci_main(["--merge-coverage-only"], repo_root_override=str(tmp_path))

    assert rc == 1
    assert host_cov.is_file()


def test_merge_coverage_only_combines_data_and_enforces_threshold(tmp_path: Path) -> None:
    target_mod = tmp_path / "sample_mod.py"
    target_mod.write_text(
        "def part_a():\n    return 1\n\ndef part_b():\n    return 2\n",
        encoding="utf-8",
    )
    (tmp_path / "pyproject.toml").write_text(
        '[tool.coverage.run]\nsource = ["."]\nrelative_files = true\n',
        encoding="utf-8",
    )

    _write_cov_db(tmp_path / ".coverage", {"sample_mod.py": [1, 2]})
    _write_cov_db(tmp_path / ".coverage.in_blender", {"sample_mod.py": [4, 5]})

    rc_pass = verify_ci_main(["--merge-coverage-only", "--fail-under", "81"], repo_root_override=str(tmp_path))
    assert rc_pass == 0
    assert not (tmp_path / ".coverage.in_blender").exists()

    # Re-create partial data only covering 50% (lines 1-2 of 4 executable lines) and verify fail-closed at 81%
    _write_cov_db(tmp_path / ".coverage", {"sample_mod.py": [1, 2]})
    _write_cov_db(tmp_path / ".coverage.in_blender", {"sample_mod.py": [1]})

    rc_fail = verify_ci_main(["--merge-coverage-only", "--fail-under", "81"], repo_root_override=str(tmp_path))
    assert rc_fail == 1
