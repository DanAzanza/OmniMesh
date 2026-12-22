"""Dual-Mode In-Blender Test Runner for OmniMesh (Blender MCP & Headless CLI)."""

from __future__ import annotations

import importlib
import importlib.util
import io
import logging
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import TYPE_CHECKING, Any
import unittest
import zipfile

logger = logging.getLogger(__name__)

# 1. Bootstrap Repository Root to sys.path
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

if TYPE_CHECKING:
    import bpy
else:
    try:
        import bpy
    except ImportError:
        bpy = None

# Optional coverage collector inside Blender
_cov = None
if os.environ.get("OMNIMESH_COVERAGE") == "1":
    try:
        host_site = [p for p in os.environ.get("OMNIMESH_HOST_SITE_PACKAGES", "").split(os.pathsep) if p]
        for p in host_site:
            if p not in sys.path:
                sys.path.append(p)
        import coverage

        config_file = os.path.join(REPO_ROOT, "pyproject.toml")
        _cov = coverage.Coverage(config_file=config_file, data_suffix="in_blender")
        _cov.start()
        logger.info("In-Blender coverage tracing active.")
    except Exception as exc:
        logger.debug("In-Blender coverage tracing init skipped: %s", exc)


def bootstrap_addon() -> None:
    """Ensure OmniMesh add-on properties and operators are freshly registered in live/headless sessions."""
    if not bpy:
        return

    import __init__ as omnimesh

    try:
        omnimesh.unregister()
    except Exception as exc:
        logger.debug("Safe unregister skipped: %s", exc)

    # Reload modules in dependency order to reflect disk changes
    for attr in (
        "metrics",
        "sanitizer",
        "occlusion",
        "collision",
        "impostor_math",
        "impostor",
        "decimator",
        "materials",
        "pbr_importer",
        "pivot",
        "slender",
        "normals",
        "hierarchy",
        "rigging",
        "textures",
        "animations",
        "simulator",
        "properties",
        "lists",
        "utils",
        "cleanup_ops",
        "hull_impostor_ops",
        "lod_ops",
        "pbr_ops",
        "operators",
        "panel",
        "simulator_ops",
        "setup_ops",
        "msfs_export",
        "ue5_export",
        "unity_export",
        "engine_export",
    ):
        mod = getattr(omnimesh, attr, None)
        if mod:
            try:
                importlib.reload(mod)
            except Exception as exc:
                logger.debug("Module %s reload skipped: %s", attr, exc)

    try:
        omnimesh.register()
        logger.info("Registered fresh OmniMesh add-on for in-blender testing.")
    except Exception as exc:
        logger.error("Failed to register OmniMesh add-on: %s", exc)


def run_extension_installation_smoke_test() -> None:
    """Install the built ZIP into Blender's extension namespace and register it."""
    if not bpy:
        raise RuntimeError("Blender bpy runtime is required for the extension smoke test.")

    repo_root = Path(REPO_ROOT)
    configured_zip = os.environ.get("OMNIMESH_EXTENSION_ZIP")
    if configured_zip:
        zip_path = Path(configured_zip)
    else:
        manifest_path = repo_root / "blender_manifest.toml"
        version = None
        if manifest_path.is_file():
            import re

            content = manifest_path.read_text(encoding="utf-8")
            match = re.search(r'^\s*version\s*=\s*["\']([^"\']+)["\']', content, re.MULTILINE)
            if match:
                version = match.group(1)
        if version:
            zip_path = repo_root / "dist" / f"omnimesh-v{version}.zip"
        else:
            candidates = sorted((repo_root / "dist").glob("omnimesh-v*.zip"))
            zip_path = candidates[-1] if candidates else Path()

    if not zip_path.is_file():
        raise FileNotFoundError(
            f"Built extension ZIP not found at '{zip_path}'. "
            "Run 'python scripts/build_extension.py' or execute via 'python scripts/run_blender_tests.py'."
        )

    module_name = "bl_ext.user_default.omnimesh"
    with tempfile.TemporaryDirectory(prefix="omnimesh-extension-", ignore_cleanup_errors=True) as temp_dir:
        install_dir = Path(temp_dir) / "extensions" / "user_default" / "omnimesh"
        install_dir.mkdir(parents=True)
        with zipfile.ZipFile(zip_path) as archive:
            archive.extractall(install_dir)

        if not (install_dir / "blender_manifest.toml").is_file():
            raise AssertionError("Installed extension is missing blender_manifest.toml.")

        previous_path = list(sys.path)
        sys.path.insert(0, temp_dir)
        module = None
        try:
            spec = importlib.util.spec_from_file_location(
                module_name,
                install_dir / "__init__.py",
                submodule_search_locations=[str(install_dir)],
            )
            if spec is None or spec.loader is None:
                raise ImportError(f"Could not create import specification for {module_name}.")
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            spec.loader.exec_module(module)
            logger.info("Installed extension smoke test passed for %s.", zip_path.name)
        finally:
            if module is not None:
                try:
                    module.unregister()
                except Exception as exc:
                    logger.debug("Extension smoke-test unregister skipped: %s", exc)
            for loaded_name in list(sys.modules):
                if loaded_name == module_name or loaded_name.startswith(f"{module_name}."):
                    del sys.modules[loaded_name]
            for attr in list(vars(sys)):
                if attr.startswith("_init_"):
                    delattr(sys, attr)
            sys.path[:] = previous_path


def filter_test_suite(suite: unittest.TestSuite, pattern: str) -> unittest.TestSuite:
    """Flatten nested test suites and keep test cases whose id() matches pattern case-insensitively."""
    needle = pattern.strip().lower()
    if not needle:
        return suite

    filtered = unittest.TestSuite()

    def _collect(item: unittest.TestSuite | unittest.TestCase) -> None:
        if isinstance(item, unittest.TestSuite):
            for child in item:
                _collect(child)
        elif needle in item.id().lower():
            filtered.addTest(item)

    _collect(suite)
    return filtered


def _load_in_blender_suite() -> unittest.TestSuite:
    """Import and assemble all in-Blender integration test suites."""
    from tests.in_blender.test_cleanup_pipeline import TestCleanupPipeline
    from tests.in_blender.test_collision_pipeline import TestCollisionPipeline
    from tests.in_blender.test_decimator_pipeline import TestDecimatorPipeline
    from tests.in_blender.test_export_pipeline import TestExportPipeline
    from tests.in_blender.test_impostor_pipeline import TestImpostorPipeline
    from tests.in_blender.test_live_mcp_pipeline import TestLiveMCPPipeline
    from tests.in_blender.test_lod_generation_pipeline import TestLODGenerationPipeline
    from tests.in_blender.test_material_pipeline import TestMaterialPipeline
    from tests.in_blender.test_msfs_pipeline import TestMSFSPipeline
    from tests.in_blender.test_normals_pipeline import TestNormalsPipeline
    from tests.in_blender.test_pbr_pipeline import TestPBRPipeline
    from tests.in_blender.test_pivot_pipeline import TestPivotPipeline
    from tests.in_blender.test_rigging_pipeline import TestRiggingPipeline
    from tests.in_blender.test_simulator_pipeline import TestSimulatorPipeline
    from tests.in_blender.test_spatial_chunking_pipeline import TestSpatialChunkingPipeline
    from tests.in_blender.test_ui_pipeline import TestUIPipeline
    from tests.in_blender.test_msfs_cfg_roundtrip_pipeline import TestMSFSCFGRoundtripPipeline
    from tests.in_blender.test_chunk_and_hlod_ops_pipeline import TestChunkAndHLODOpsPipeline
    from tests.in_blender.test_shader_and_pbr_ops_pipeline import TestShaderAndPBROpsPipeline
    from tests.in_blender.test_gltf_assembly_pipeline import TestGLTFAssemblyPipeline
    from tests.in_blender.test_presets_and_batch_pipeline import TestPresetsAndBatchPipeline
    from tests.in_blender.test_gltf_roundtrip_and_hierarchy_pipeline import TestGLTFRoundtripAndHierarchyPipeline
    from tests.in_blender.test_shader_deep_baking_pipeline import TestShaderDeepBakingPipeline
    from tests.in_blender.test_engine_export_and_simulator_pipeline import TestEngineExportAndSimulatorPipeline
    from tests.in_blender.test_geometry_prep_and_cleanup_ops_pipeline import TestGeometryPrepAndCleanupOpsPipeline
    from tests.in_blender.test_v1_e2e_contracts_pipeline import TestV1E2EContractsPipeline

    suite = unittest.TestSuite()
    loader = unittest.TestLoader()

    suite.addTests(loader.loadTestsFromTestCase(TestCleanupPipeline))
    suite.addTests(loader.loadTestsFromTestCase(TestCollisionPipeline))
    suite.addTests(loader.loadTestsFromTestCase(TestDecimatorPipeline))
    suite.addTests(loader.loadTestsFromTestCase(TestExportPipeline))
    suite.addTests(loader.loadTestsFromTestCase(TestImpostorPipeline))
    suite.addTests(loader.loadTestsFromTestCase(TestLiveMCPPipeline))
    suite.addTests(loader.loadTestsFromTestCase(TestLODGenerationPipeline))
    suite.addTests(loader.loadTestsFromTestCase(TestMaterialPipeline))
    suite.addTests(loader.loadTestsFromTestCase(TestMSFSPipeline))
    suite.addTests(loader.loadTestsFromTestCase(TestNormalsPipeline))
    suite.addTests(loader.loadTestsFromTestCase(TestPBRPipeline))
    suite.addTests(loader.loadTestsFromTestCase(TestPivotPipeline))
    suite.addTests(loader.loadTestsFromTestCase(TestRiggingPipeline))
    suite.addTests(loader.loadTestsFromTestCase(TestSimulatorPipeline))
    suite.addTests(loader.loadTestsFromTestCase(TestSpatialChunkingPipeline))
    suite.addTests(loader.loadTestsFromTestCase(TestUIPipeline))
    suite.addTests(loader.loadTestsFromTestCase(TestMSFSCFGRoundtripPipeline))
    suite.addTests(loader.loadTestsFromTestCase(TestChunkAndHLODOpsPipeline))
    suite.addTests(loader.loadTestsFromTestCase(TestShaderAndPBROpsPipeline))
    suite.addTests(loader.loadTestsFromTestCase(TestGLTFAssemblyPipeline))
    suite.addTests(loader.loadTestsFromTestCase(TestPresetsAndBatchPipeline))
    suite.addTests(loader.loadTestsFromTestCase(TestGLTFRoundtripAndHierarchyPipeline))
    suite.addTests(loader.loadTestsFromTestCase(TestShaderDeepBakingPipeline))
    suite.addTests(loader.loadTestsFromTestCase(TestEngineExportAndSimulatorPipeline))
    suite.addTests(loader.loadTestsFromTestCase(TestGeometryPrepAndCleanupOpsPipeline))
    suite.addTests(loader.loadTestsFromTestCase(TestV1E2EContractsPipeline))
    return suite


def run_all_in_blender_tests() -> dict[str, Any]:
    """Execute all in-blender integration test suites.

    Safe for interactive MCP sessions (does NOT call sys.exit).
    Returns a JSON-serializable dictionary of test results.
    """
    try:
        skip_smoke = os.environ.get("OMNIMESH_SKIP_EXTENSION_SMOKE") == "1"
        if skip_smoke:
            logger.info("Extension installation smoke test skipped for targeted run.")
            print("[SKIP] Extension installation smoke test skipped for targeted run.")
        else:
            run_extension_installation_smoke_test()
        bootstrap_addon()

        suite = _load_in_blender_suite()

        test_filter = os.environ.get("OMNIMESH_BLENDER_TEST_FILTER", "").strip()
        if test_filter:
            suite = filter_test_suite(suite, test_filter)
            if suite.countTestCases() == 0:
                error_msg = (
                    f"No in-Blender tests matched filter '{test_filter}'. "
                    "Check the module, class, or method substring and retry."
                )
                print(f"[ERROR] {error_msg}", file=sys.stderr)
                return {
                    "success": False,
                    "tests_run": 0,
                    "failures_count": 0,
                    "errors_count": 1,
                    "skipped_count": 0,
                    "duration_sec": 0.0,
                    "failures": [],
                    "errors": [{"test": "filter_test_suite", "error": error_msg}],
                }
            print(f"[INFO] Running {suite.countTestCases()} filtered in-Blender test(s) matching '{test_filter}'.")

        stream = io.StringIO()
        runner = unittest.TextTestRunner(stream=stream, verbosity=2)

        with tempfile.TemporaryDirectory(prefix="omnimesh-test-presets-") as temp_presets_dir:
            old_presets_env = os.environ.get("OMNIMESH_PRESETS_DIR")
            os.environ["OMNIMESH_PRESETS_DIR"] = temp_presets_dir
            try:
                start_time = time.time()
                test_result = runner.run(suite)
                duration = time.time() - start_time
            finally:
                if old_presets_env is not None:
                    os.environ["OMNIMESH_PRESETS_DIR"] = old_presets_env
                else:
                    os.environ.pop("OMNIMESH_PRESETS_DIR", None)

        output_text = stream.getvalue()
        print(output_text)

        failures_list = []
        for test_case, err_trace in test_result.failures:
            failures_list.append({"test": str(test_case), "error": err_trace})

        errors_list = []
        for test_case, err_trace in test_result.errors:
            errors_list.append({"test": str(test_case), "error": err_trace})

        summary = {
            "success": test_result.wasSuccessful(),
            "tests_run": test_result.testsRun,
            "failures_count": len(test_result.failures),
            "errors_count": len(test_result.errors),
            "skipped_count": len(test_result.skipped),
            "duration_sec": round(duration, 3),
            "failures": failures_list,
            "errors": errors_list,
        }

        return summary
    finally:
        if _cov is not None:
            try:
                _cov.stop()
                _cov.save()
                print("[Coverage] In-Blender coverage data saved.")
            except Exception as exc:
                logger.debug("In-Blender coverage save failed: %s", exc)


if __name__ == "__main__":
    result = run_all_in_blender_tests()
    print(
        f"\nIn-Blender Suite Completed in {result['duration_sec']}s: "
        f"{result['tests_run']} tests run, {result['failures_count']} failures, {result['errors_count']} errors."
    )

    # Only exit if running in headless CLI mode; keep Blender GUI open during interactive sessions
    if bpy and getattr(bpy.app, "background", False):
        sys.exit(0 if result["success"] else 1)
