"""Unit and negative boundary tests for two-tier local CI workflow tooling."""

from __future__ import annotations

from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

import pytest

from scripts import install_git_hooks, run_blender_tests
from tests.in_blender import runner as blender_runner


class _DummyPivotCase(unittest.TestCase):
    __test__ = False

    def test_align_origin(self) -> None:
        self.assertTrue(True)

    def test_keep_transform(self) -> None:
        self.assertTrue(True)


class _DummyOtherCase(unittest.TestCase):
    __test__ = False

    def test_export_glb(self) -> None:
        self.assertTrue(True)


def _build_nested_suite() -> unittest.TestSuite:
    loader = unittest.TestLoader()
    inner = unittest.TestSuite([loader.loadTestsFromTestCase(_DummyPivotCase)])
    return unittest.TestSuite([inner, loader.loadTestsFromTestCase(_DummyOtherCase)])


def test_filter_test_suite_matches_module_class_and_method_case_insensitively() -> None:
    suite = _build_nested_suite()

    assert blender_runner.filter_test_suite(suite, "test_ci_workflow_tools").countTestCases() == 3
    assert blender_runner.filter_test_suite(suite, "dummypivotcase").countTestCases() == 2
    method_suite = blender_runner.filter_test_suite(suite, "KEEP_TRANSFORM")
    assert method_suite.countTestCases() == 1
    matched = next(iter(method_suite))
    assert isinstance(matched, unittest.TestCase)
    assert "test_keep_transform" in matched.id()
    assert blender_runner.filter_test_suite(suite, "").countTestCases() == 3
    assert blender_runner.filter_test_suite(suite, "nonexistent_pattern_xyz").countTestCases() == 0


def test_run_all_in_blender_tests_fails_closed_on_zero_filter_matches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OMNIMESH_SKIP_EXTENSION_SMOKE", "1")
    monkeypatch.setenv("OMNIMESH_BLENDER_TEST_FILTER", "__no_such_test_xyz__")
    monkeypatch.setattr(blender_runner, "bootstrap_addon", lambda: None)
    monkeypatch.setattr(blender_runner, "_load_in_blender_suite", _build_nested_suite)

    result = blender_runner.run_all_in_blender_tests()

    assert result["success"] is False
    assert result["tests_run"] == 0
    assert result["errors_count"] == 1
    assert "__no_such_test_xyz__" in result["errors"][0]["error"]


def _capture_runner_env(
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
    *,
    preset_env: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], list[str]]:
    captured_env: dict[str, str] = {}
    zip_calls: list[str] = []

    monkeypatch.delenv("OMNIMESH_BLENDER_TEST_FILTER", raising=False)
    monkeypatch.delenv("OMNIMESH_SKIP_EXTENSION_SMOKE", raising=False)
    monkeypatch.delenv("OMNIMESH_COVERAGE", raising=False)
    for key, val in (preset_env or {}).items():
        monkeypatch.setenv(key, val)

    monkeypatch.setattr(run_blender_tests, "find_blender_binary", lambda: "/usr/bin/blender")

    def _fake_ensure_zip(repo_root: str) -> str:
        zip_calls.append(repo_root)
        return "/tmp/omnimesh-test.zip"

    monkeypatch.setattr(run_blender_tests, "ensure_extension_zip", _fake_ensure_zip)

    def _fake_run(
        cmd: list[str],
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        check: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        assert env is not None
        captured_env.update(env)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(run_blender_tests.subprocess, "run", _fake_run)
    rc = run_blender_tests.main(argv)
    return rc, captured_env, zip_calls


def test_run_blender_tests_filter_sets_env_and_auto_skips_smoke(monkeypatch: pytest.MonkeyPatch) -> None:
    rc, env, zip_calls = _capture_runner_env(monkeypatch, ["-k", " TestPivotPipeline "])

    assert rc == 0
    assert env["OMNIMESH_BLENDER_TEST_FILTER"] == "TestPivotPipeline"
    assert env["OMNIMESH_SKIP_EXTENSION_SMOKE"] == "1"
    assert zip_calls == []


def test_run_blender_tests_filter_with_coverage_keeps_smoke_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    rc, env, zip_calls = _capture_runner_env(monkeypatch, ["--filter", "TestPivotPipeline", "--coverage"])

    assert rc == 0
    assert env["OMNIMESH_BLENDER_TEST_FILTER"] == "TestPivotPipeline"
    assert "OMNIMESH_SKIP_EXTENSION_SMOKE" not in env
    assert env["OMNIMESH_COVERAGE"] == "1"
    assert len(zip_calls) == 1


def test_run_blender_tests_skip_smoke_flag_and_stale_env_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    rc_skip, env_skip, zip_calls_skip = _capture_runner_env(
        monkeypatch,
        ["--skip-smoke"],
        preset_env={"OMNIMESH_BLENDER_TEST_FILTER": "stale"},
    )
    assert rc_skip == 0
    assert env_skip["OMNIMESH_SKIP_EXTENSION_SMOKE"] == "1"
    assert "OMNIMESH_BLENDER_TEST_FILTER" not in env_skip
    assert zip_calls_skip == []

    rc_full, env_full, zip_calls_full = _capture_runner_env(
        monkeypatch,
        [],
        preset_env={"OMNIMESH_SKIP_EXTENSION_SMOKE": "1", "OMNIMESH_BLENDER_TEST_FILTER": "stale"},
    )
    assert rc_full == 0
    assert "OMNIMESH_SKIP_EXTENSION_SMOKE" not in env_full
    assert "OMNIMESH_BLENDER_TEST_FILTER" not in env_full
    assert len(zip_calls_full) == 1


def _init_fake_repo(tmp_path: Path) -> Path:
    hooks_dir = tmp_path / ".git" / "hooks"
    hooks_dir.mkdir(parents=True)
    return hooks_dir


def test_install_git_hooks_writes_lf_only_and_is_idempotent(tmp_path: Path) -> None:
    hooks_dir = _init_fake_repo(tmp_path)
    hook_path = hooks_dir / "pre-push"

    with patch.object(install_git_hooks, "resolve_hooks_dir", return_value=hooks_dir):
        assert install_git_hooks.main([], repo_root_override=tmp_path) == 0
        raw = hook_path.read_bytes()
        assert b"\r" not in raw
        assert install_git_hooks.HOOK_MARKER.encode("utf-8") in raw
        assert b"--require-blender" in raw

        # Re-installing over our own managed hook succeeds without --force
        assert install_git_hooks.main([], repo_root_override=tmp_path) == 0
        assert hook_path.read_bytes() == raw


def test_install_git_hooks_protects_unmanaged_hook_until_forced(tmp_path: Path) -> None:
    hooks_dir = _init_fake_repo(tmp_path)
    hook_path = hooks_dir / "pre-push"
    custom_content = "#!/bin/sh\necho custom-hook\n"
    hook_path.write_text(custom_content, encoding="utf-8", newline="\n")

    with patch.object(install_git_hooks, "resolve_hooks_dir", return_value=hooks_dir):
        assert install_git_hooks.main([], repo_root_override=tmp_path) == 1
        assert hook_path.read_text(encoding="utf-8") == custom_content

        assert install_git_hooks.main(["--force"], repo_root_override=tmp_path) == 0
        assert install_git_hooks.HOOK_MARKER in hook_path.read_text(encoding="utf-8")


def test_uninstall_git_hooks_removes_only_managed_hooks(tmp_path: Path) -> None:
    hooks_dir = _init_fake_repo(tmp_path)
    hook_path = hooks_dir / "pre-push"

    with patch.object(install_git_hooks, "resolve_hooks_dir", return_value=hooks_dir):
        # Missing hook is a clean no-op
        assert install_git_hooks.main(["--uninstall"], repo_root_override=tmp_path) == 0

        # Unmanaged hook must not be removed
        custom_content = "#!/bin/sh\necho keep-me\n"
        hook_path.write_text(custom_content, encoding="utf-8", newline="\n")
        assert install_git_hooks.main(["--uninstall"], repo_root_override=tmp_path) == 1
        assert hook_path.is_file()

        # Managed hook is cleanly removed
        assert install_git_hooks.main(["--force"], repo_root_override=tmp_path) == 0
        assert install_git_hooks.main(["--uninstall"], repo_root_override=tmp_path) == 0
        assert not hook_path.exists()
