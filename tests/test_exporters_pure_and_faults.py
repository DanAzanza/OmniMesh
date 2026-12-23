"""Pure-Python exporter contract tests and scoped fault-injection boundaries.

Keeps fast, zero-mock pure domain tests and deterministic OS/RNA fault-injection
checks on the host while real Blender export contracts live in `tests/in_blender/`.
"""

from __future__ import annotations

import ast
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock, patch
import xml.etree.ElementTree as ET

import pytest

from core.exceptions import ExportPipelineError
from core.io_utils import atomic_write_text
from core.lod_generator import _count_triangles
from core.metrics import compute_bounding_sphere
from core.msfs.project_scanner import parse_model_xml
from exporters import ue5_export, unity_export
from exporters.engine_export import AssetMeshResolver, resolve_export_asset_name
from exporters.manager import ExporterManager
from exporters.msfs_cfg_export import export_msfs_package_configs
from exporters.msfs_export import MSFSExporter
from exporters.shaders.unity_octahedral import generate_unity_octahedral_hlsl
from exporters.shaders.unreal_octahedral import generate_ue5_setup_guide, generate_unreal_octahedral_hlsl


def test_msfs2024_model_info_xml_schema() -> None:
    """Validates generated MSFS 2024 ModelInfo.xml matches SDK schema and descending minSize."""
    sample_tiers = [
        {"screen_size_pct": 100.0, "obj_name": "SM_Aircraft_LOD0"},
        {"screen_size_pct": 50.0, "obj_name": "SM_Aircraft_LOD1"},
        {"screen_size_pct": 20.0, "obj_name": "SM_Aircraft_LOD2"},
        {"screen_size_pct": 5.0, "obj_name": "SM_Aircraft_LOD3"},
    ]
    root = ET.fromstring(MSFSExporter.generate_model_info_xml("SM_Aircraft", sample_tiers))
    assert root.tag == "ModelInfo"
    guid = root.get("guid", "")
    assert re.match(r"^\{[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}\}$", guid)

    lods = root.find("LODS")
    assert lods is not None
    elements = list(lods.findall("LOD"))
    assert len(elements) == len(sample_tiers)
    prev = float("inf")
    for lod in elements:
        model_file = lod.get("ModelFile") or ""
        assert model_file.endswith(".gltf")
        val = float(lod.get("minSize") or "-1")
        assert val < prev
        prev = val
    assert float(elements[-1].get("minSize") or "-1") == 0.0


def test_msfs_xml_minsize_descending_monotonicity() -> None:
    """Terminal cull size is clamped strictly below the final explicit LOD minSize."""
    tiers = [{"screen_size_pct": 100.0}, {"screen_size_pct": 20.0}, {"screen_size_pct": 2.0}]
    xml_str = MSFSExporter.generate_model_info_xml("Aircraft", tiers, cull_screen_size_pct=5.0)
    assert 'minSize="20"' in xml_str
    assert 'minSize="2"' in xml_str
    assert 'minSize="1.9"' in xml_str


def test_compute_msfs_lod_entries_tiny_equal_and_invalid_tiers() -> None:
    """Tiny, duplicate, negative, NaN, and Inf screen sizes remain finite and strictly descending."""
    entries = MSFSExporter._compute_msfs_lod_entries(
        "C172",
        [
            {"index": 0, "screen_size_pct": 100.0},
            {"index": 1, "screen_size_pct": 0.01},
            {"index": 2, "screen_size_pct": 0.01},
            {"index": 3, "screen_size_pct": 0.01},
        ],
        cull_screen_size_pct=0.0,
    )
    min_sizes = [float(cast(float, e["min_size"])) for e in entries]
    assert len(min_sizes) == 4
    assert all(min_sizes[i] > min_sizes[i + 1] for i in range(len(min_sizes) - 1))

    dirty = MSFSExporter._compute_msfs_lod_entries(
        "C172",
        [
            {"index": 0, "screen_size_pct": -5.0},
            {"index": 1, "screen_size_pct": math.nan},
            {"index": 2, "screen_size_pct": math.inf},
        ],
        cull_screen_size_pct=-10.0,
    )
    assert all(math.isfinite(float(cast(float, e["min_size"]))) for e in dirty)
    assert all(float(cast(float, e["min_size"])) >= 0.0 for e in dirty)


def test_parse_model_xml_bom_and_encoding(tmp_path: Path) -> None:
    """parse_model_xml handles UTF-8 BOM gracefully."""
    xml_file = tmp_path / "ModelWithBOM.xml"
    content = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<ModelInfo>\n  <LODS>\n    <LOD minSize="25" ModelFile="Model_LOD0.gltf"/>\n  </LODS>\n</ModelInfo>'
    )
    xml_file.write_bytes(b"\xef\xbb\xbf" + content.encode("utf-8"))
    lods = parse_model_xml(xml_file)
    assert len(lods) == 1
    assert lods[0].min_size == 25.0
    assert lods[0].gltf_path.name == "Model_LOD0.gltf"


def test_aabb_centered_bounding_sphere() -> None:
    """Dense vertex clusters do not skew the AABB-centered bounding sphere."""
    center, radius = compute_bounding_sphere([(0.0, 0.0, 0.0)] * 100 + [(50.0, 0.0, 0.0)])
    assert center == pytest.approx((25.0, 0.0, 0.0), abs=1e-4)
    assert radius == pytest.approx(25.0, abs=1e-4)


def test_o1_triangle_counting() -> None:
    """Verifies O(1) loop-poly invariant and degenerate 2-gon fallback guard."""
    quad = SimpleNamespace(loops=[object()] * 4, polygons=[object()])
    tri = SimpleNamespace(loops=[object()] * 3, polygons=[object()])
    empty = SimpleNamespace(loops=[], polygons=[])
    fallback = SimpleNamespace(
        loops=None,
        polygons=[SimpleNamespace(vertices=[0, 1]), SimpleNamespace(vertices=[0, 1, 2, 3])],
    )
    assert _count_triangles(cast("object", quad)) == 2  # type: ignore[arg-type]
    assert _count_triangles(cast("object", tri)) == 1  # type: ignore[arg-type]
    assert _count_triangles(cast("object", empty)) == 0  # type: ignore[arg-type]
    assert _count_triangles(cast("object", fallback)) == 2  # type: ignore[arg-type]


def test_octahedral_shader_generators_sanitize_injected_newlines() -> None:
    """Shader comments and setup guides neutralize injected newlines/control characters."""
    dirty_name = "Ship\n#error injected\r\n"
    unity_hlsl = generate_unity_octahedral_hlsl(dirty_name, grid_size=0)
    unreal_hlsl = generate_unreal_octahedral_hlsl(dirty_name, grid_size=-2)
    guide = generate_ue5_setup_guide(dirty_name, grid_size=0, normal_filename="bad\nfile.png")

    assert not any(line.lstrip().startswith("#error") for line in unity_hlsl.splitlines())
    assert not any(line.lstrip().startswith("#error") for line in unreal_hlsl.splitlines())
    assert "bad\nfile.png" not in guide
    assert "Grid: 1x1" in unity_hlsl
    assert "Grid: 1x1" in unreal_hlsl


def test_ue5_generate_import_script_py_neutralizes_adversarial_asset_name() -> None:
    """Adversarial asset names cannot inject Python code into the generated UE5 import script."""
    adversarial = 'Bad"; import os; os.system("calc"); """\n__import__("sys")'
    safe_script = ue5_export.UE5Exporter.generate_import_script_py(adversarial, is_skeletal=False)
    tree = ast.parse(safe_script)
    assigns = [
        node.value.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "ASSET_NAME"
        and isinstance(node.value, ast.Constant)
    ]
    assert len(assigns) == 1
    assert not any(isinstance(n, ast.Expr) for n in tree.body)


def test_resolve_export_asset_name_priority_and_all_sentinel() -> None:
    """Prioritizes explicit active_asset and falls back from 'AUTO'/'ALL' to export_base_name."""
    props = SimpleNamespace(active_asset="Wasm_Aircraft_Interior", export_base_name="Wasm_Aircraft")
    assert resolve_export_asset_name(None, props) == "Wasm_Aircraft_Interior"
    props.active_asset = "AUTO"
    assert resolve_export_asset_name(None, props) == "Wasm_Aircraft"
    props.active_asset = "ALL"
    ctx = SimpleNamespace(scene=SimpleNamespace(lod_tool=props))
    assert resolve_export_asset_name(cast("object", ctx), props) == "Wasm_Aircraft"  # type: ignore[arg-type]


def test_live_unity_cli_integration() -> None:
    """Live check for Unity 6 CLI (skipped unless RUN_LIVE_ENGINE_TESTS=1)."""
    if not os.environ.get("RUN_LIVE_ENGINE_TESTS"):
        pytest.skip("Live Unity engine process test skipped by default. Set RUN_LIVE_ENGINE_TESTS=1 to execute.")
    unity_bin = shutil.which("unity")
    if not unity_bin and sys.platform == "win32":
        default_unity = os.path.expandvars(r"%LOCALAPPDATA%\Unity\bin\unity.exe")
        if os.path.exists(default_unity):
            unity_bin = default_unity
    if not unity_bin:
        pytest.skip("Unity CLI executable not found in PATH or environment")
    res = subprocess.run([unity_bin, "editors"], capture_output=True, text=True, timeout=15)
    assert res.returncode == 0


def test_exporter_manager_catches_export_pipeline_error() -> None:
    """ExporterManager catches ExportPipelineError and returns (False, message)."""
    with patch.object(ue5_export.UE5Exporter, "export_asset", side_effect=ExportPipelineError("Geometry corrupted")):
        ok, msg = ExporterManager.export_asset(MagicMock(), "UE5", "/tmp", "TestAsset")
    assert ok is False
    assert "Geometry corrupted" in msg


def test_msfs_export_package_oserror_boundaries(tmp_path: Path) -> None:
    """Deterministic OSError fault injection across makedirs, model.cfg, variant cfg, and partial CFG export."""
    bdata = MagicMock()
    bdata.collections = []
    ctx = MagicMock()

    with (
        patch("exporters.msfs_export.bpy", MagicMock()),
        patch.object(MSFSExporter, "export_asset", return_value=(True, "ok")),
        patch("exporters.msfs_export.atomic_write_text", side_effect=OSError("Disk full")),
    ):
        ok, msg = MSFSExporter.export_project_package(ctx, str(tmp_path / "Pkg1"), "Airframe")
    assert ok is False
    assert "Failed writing model.cfg for package 'Airframe'" in msg

    var_col = MagicMock()
    var_col.name = "Airframe_Floats"
    bdata_var = MagicMock()
    bdata_var.collections.get.return_value = None
    bdata_var.collections.__iter__.return_value = iter([var_col])

    def _selective_fail(target_path: str, content: str, **kwargs: object) -> str:
        if "model.floats" in str(target_path) and "model.cfg" in str(target_path):
            raise OSError("Variant write failed")
        return atomic_write_text(target_path, content, **kwargs)  # type: ignore[arg-type]

    with (
        patch("exporters.msfs_export.bpy", MagicMock(data=bdata_var)),
        patch.object(MSFSExporter, "export_asset", return_value=(True, "ok")),
        patch("exporters.msfs_export.atomic_write_text", side_effect=_selective_fail),
    ):
        ok_v, msg_v = MSFSExporter.export_project_package(ctx, str(tmp_path / "Pkg2"), "Airframe")
    assert ok_v is False
    assert "Failed writing variant model.cfg for 'Airframe_Floats'" in msg_v

    with (
        patch("exporters.msfs_export.bpy", MagicMock(data=bdata_var)),
        patch("exporters.msfs_export.os.makedirs", side_effect=OSError("disk full")),
    ):
        ok_mk, msg_mk = MSFSExporter.export_project_package(ctx, str(tmp_path / "nope"), "Craft")
    assert ok_mk is False
    assert "Failed creating MSFS model directory" in msg_mk

    # Partial CFG failure warns and continues writing remaining CFGs
    class _HashableLight:
        name = "L0"
        type = "LIGHT"
        location = (0.0, 0.0, 0.0)
        rotation_euler = (0.0, 0.0, 0.0)
        parent = None
        data = SimpleNamespace(type="POINT")
        matrix_world = SimpleNamespace(translation=(0.0, 0.0, 0.0))

        def get(self, k: str, d: object = None) -> object:
            return {"msfs_id": "LIGHTS:lightdef.0", "msfs_light_type": 3}.get(k, d)

    light_obj = _HashableLight()
    li_col = SimpleNamespace(name="Airframe_Lights", objects=[light_obj], children=[], get=lambda _k, d=None: d)
    sp_col = SimpleNamespace(name="Airframe_Spatial", objects=[], children=[], get=lambda _k, d=None: d)
    col_map = {"Airframe_Lights": li_col, "Airframe_Spatial": sp_col}
    bdata_p = SimpleNamespace(
        collections=SimpleNamespace(get=lambda n, d=None: col_map.get(n, d), __iter__=lambda _s: iter(col_map.values()))
    )
    ctx_p = SimpleNamespace(scene=SimpleNamespace(unit_settings=SimpleNamespace(scale_length=1.0)))
    pkg_p = tmp_path / "Pkg_Partial"
    with (
        patch("exporters.msfs_cfg_export.bpy", MagicMock(data=bdata_p)),
        patch("exporters._msfs_cfg_helpers.bpy", MagicMock(data=bdata_p)),
        patch("exporters.msfs_cfg_export._export_flight_model_cfg", side_effect=OSError("locked fm")),
    ):
        written, warnings = export_msfs_package_configs(
            ctx_p,  # type: ignore[arg-type]
            str(pkg_p),
            "Airframe",
            # type: ignore[arg-type]
        )
    assert "flight_model.cfg" not in written
    assert "systems.cfg" in written
    assert len(warnings) == 1 and "locked fm" in warnings[0]


def test_unity_and_ue5_export_failure_and_dead_rna_rollback(tmp_path: Path) -> None:
    """FBX write errors skip companion scripts; ReferenceError during Unity name rollback does not crash."""

    class _DeadOnRestoreObj:
        def __init__(self, initial_name: str) -> None:
            self._name = initial_name
            self.hide_viewport = False
            self.users_collection: list[object] = []
            self.constraints: list[object] = []
            self.rotation_euler: tuple[float, float, float] = (0.0, 0.0, 0.0)
            self.parent: object = None
            self.matrix_world: object = None
            self._renamed = False

        @property
        def name(self) -> str:
            if self._renamed:
                raise ReferenceError("StructRNA removed")
            return self._name

        @name.setter
        def name(self, value: str) -> None:
            if self._renamed:
                raise ReferenceError("StructRNA removed")
            self._name = value
            self._renamed = True

        def hide_get(self, *, view_layer: object = None) -> bool:
            _ = view_layer
            return False

        def hide_set(self, _hide: bool, *, view_layer: object = None) -> None:
            _ = view_layer

        def select_set(self, _state: bool) -> None:
            pass

        def get(self, _k: str, d: object = None) -> object:
            return d

    ctx = SimpleNamespace(
        mode="OBJECT",
        view_layer=SimpleNamespace(objects=SimpleNamespace(active=None)),
        selected_objects=[],
    )
    dead_payload = SimpleNamespace(
        lod_tiers={0: [_DeadOnRestoreObj("Plane")], 1: [_DeadOnRestoreObj("Plane_LOD1")]},
        collider_objects=[_DeadOnRestoreObj("Hull_Box")],
        armature_obj=None,
        has_impostor_tier=False,
        impostor_object=None,
    )
    fake_bpy_ok = SimpleNamespace(
        data=SimpleNamespace(objects={}),
        ops=SimpleNamespace(
            object=SimpleNamespace(select_all=MagicMock()), export_scene=SimpleNamespace(fbx=MagicMock())
        ),
    )
    with (
        patch.object(unity_export, "bpy", fake_bpy_ok),
        patch.object(AssetMeshResolver, "resolve_payload", return_value=dead_payload),
    ):
        ok_dead, _ = unity_export.UnityExporter.export_asset(
            ctx,  # type: ignore[arg-type]
            str(tmp_path / "unity_dead"),
            "Plane",
        )
    assert ok_dead is True

    # Failing Unity FBX skips Editor/OmniMeshPostprocessor.cs and restores names
    def _mk_obj(n: str) -> MagicMock:
        o = MagicMock()
        o.name = n
        o.hide_viewport = False
        o.hide_get.return_value = False
        o.users_collection = []
        o.parent = None
        o.matrix_world = None
        return o

    f_obj = _mk_obj("Fuselage")
    c_obj = _mk_obj("Collider")
    payload = SimpleNamespace(
        lod_tiers={0: [f_obj]},
        collider_objects=[c_obj],
        armature_obj=None,
        has_impostor_tier=False,
        impostor_object=None,
    )
    fake_bpy_fail = SimpleNamespace(
        data=SimpleNamespace(objects={}),
        ops=SimpleNamespace(
            object=SimpleNamespace(select_all=MagicMock()),
            export_scene=SimpleNamespace(fbx=MagicMock(side_effect=RuntimeError("fbx write error"))),
        ),
    )
    fail_unity = tmp_path / "unity_fail"
    with (
        patch.object(unity_export, "bpy", fake_bpy_fail),
        patch.object(AssetMeshResolver, "resolve_payload", return_value=payload),
    ):
        ok_uf, msg_uf = unity_export.UnityExporter.export_asset(
            ctx,  # type: ignore[arg-type]
            str(fail_unity),
            "Hero",
        )
    assert ok_uf is False and "fbx write error" in msg_uf
    assert not (fail_unity / "Editor" / "OmniMeshPostprocessor.cs").exists()
    assert f_obj.name == "Fuselage" and c_obj.name == "Collider"

    # Failing UE5 FBX leaves no orphan UE5 helper script
    fail_ue5 = tmp_path / "ue5_fail"
    with (
        patch.object(ue5_export, "bpy", fake_bpy_fail),
        patch.object(AssetMeshResolver, "resolve_payload", return_value=payload),
    ):
        ok_ef, _ = ue5_export.UE5Exporter.export_asset(
            ctx,  # type: ignore[arg-type]
            str(fail_ue5),
            "Hero",
        )
    assert ok_ef is False
    assert not (fail_ue5 / "Hero_ue5_import.py").exists()
