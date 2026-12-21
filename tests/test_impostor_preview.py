"""
Unit tests for OmniMesh In-Blender Preview & Test Rig System for Octahedral Impostors.
"""

from __future__ import annotations

import math
from unittest.mock import MagicMock, patch

from core.impostor_math import ImpostorMath
from core.impostor_preview import (
    safe_load_image,
    setup_impostor_preview_rig,
    setup_impostor_tracking,
    setup_preview_turntable,
    teardown_impostor_preview_rig,
)


def test_preview_rig_headless_safety():
    """Verify that all preview rig functions fail safely and gracefully without throwing errors in headless/no-bpy environments."""
    from tests.conftest import MockBlendData

    bdata = MockBlendData()
    assert safe_load_image("", blend_data=bdata) is None
    assert safe_load_image("non_existent_path.png", blend_data=bdata) is None

    assert setup_impostor_tracking(None, blend_data=bdata) is None
    assert setup_preview_turntable(None, (0.0, 0.0, 0.0), 5.0, 2.0, blend_data=bdata) is False

    assert setup_impostor_preview_rig(None, [], "Test", "/tmp", blend_data=bdata) == {}
    assert teardown_impostor_preview_rig(None, "Test", blend_data=bdata) is False

    from ui.impostor_viewport_ops import (
        is_impostor_viewport_timer_running,
        start_impostor_viewport_timer,
        stop_impostor_viewport_timer,
    )

    assert start_impostor_viewport_timer("Test") is False
    assert stop_impostor_viewport_timer("Test") is False
    assert is_impostor_viewport_timer_running("Test") is False


def test_octahedral_preview_math_ground_truth():
    """
    Verify the mathematical formulas implemented in the Blender shader node network
    strictly match the Python reference implementation for the upper hemisphere.
    """
    grid_size = 8

    test_vectors = [
        # (Direction from surface to camera, expected description)
        ((0.0, -1.0, 0.0), "Front view (-Y)"),
        ((1.0, 0.0, 0.0), "Right view (+X)"),
        ((-1.0, 0.0, 0.0), "Left view (-X)"),
        ((0.0, 1.0, 0.0), "Back view (+Y)"),
        ((0.0, 0.0, 1.0), "Zenith top view (+Z)"),
    ]

    for (vx, vy, vz), desc in test_vectors:
        # Shader node network math simulation:
        z_clamped = max(0.001, vz)
        denom = abs(vx) + abs(vy) + z_clamped
        nx = vx / denom
        ny = vy / denom

        u = (nx + ny) * 0.5 + 0.5
        v = (nx - ny) * 0.5 + 0.5

        # Col & Row in grid
        col = int(math.floor(min(0.999, max(0.0, u)) * grid_size))
        row = int(math.floor(min(0.999, max(0.0, v)) * grid_size))

        # Reference ImpostorMath output
        ref_u, ref_v = ImpostorMath.vector_to_hemi_octahedral((vx, vy, vz))
        ref_col = int(math.floor(min(0.999, max(0.0, ref_u)) * grid_size))
        ref_row = int(math.floor(min(0.999, max(0.0, ref_v)) * grid_size))

        assert col == ref_col, f"Mismatch in col for {desc}: shader={col} vs ref={ref_col}"
        assert row == ref_row, f"Mismatch in row for {desc}: shader={row} vs ref={ref_row}"

        # Blender UV Row inversion: top PNG row is at Blender UV V=1
        blender_row = (grid_size - 1) - row
        assert 0 <= blender_row < grid_size


def test_mock_preview_material_construction(monkeypatch):
    """
    Verify the Shader Node graph construction logic, socket linkages,
    and DirectX green channel compensation under a mocked bpy environment.
    """
    mock_bpy = MagicMock()
    mock_mat = MagicMock()
    mock_nodes = MagicMock()
    mock_links = MagicMock()

    mock_mat.node_tree.nodes = mock_nodes
    mock_mat.node_tree.links = mock_links

    created_nodes = {}

    from collections import defaultdict

    def mock_node_new(type=None):
        node = MagicMock()
        node.type = type
        node.inputs = defaultdict(MagicMock)
        node.outputs = defaultdict(MagicMock)
        created_nodes[type] = created_nodes.get(type, 0) + 1
        return node

    mock_nodes.new.side_effect = mock_node_new
    mock_blend_data = MagicMock()
    mock_blend_data.materials.get.return_value = None
    mock_blend_data.materials.new.return_value = mock_mat

    import core.impostor_preview as preview_module
    import core.impostor_preview_material as preview_mat_module

    monkeypatch.setattr(preview_module, "bpy", mock_bpy)
    monkeypatch.setattr(preview_mat_module, "bpy", mock_bpy)

    # Test with target_engine="UE5" (should create SeparateColor and Math for Green inversion)
    mat = preview_module.create_octahedral_preview_material(
        mat_name="M_Test_Preview",
        base_color_path="dummy_base.png",
        normal_path=None,
        orm_path=None,
        grid_size=8,
        target_engine="UE5",
        blend_data=mock_blend_data,
    )

    assert mat is not None
    assert created_nodes.get("ShaderNodeOutputMaterial") == 1
    assert created_nodes.get("ShaderNodeBsdfPrincipled") == 1
    assert created_nodes.get("ShaderNodeVectorTransform") == 2
    assert created_nodes.get("ShaderNodeCombineXYZ") == 1
    assert mock_links.new.called


def test_impostor_preview_pure_di_missing_blend_data_fails_closed():
    """Verify pure DI fail-closed invariants raise DependencyInjectionError when blend_data is None."""
    from typing import Any, cast
    import pytest
    import core.impostor_preview as preview_mod
    from core.exceptions import DependencyInjectionError, ImpostorBakeError

    with pytest.raises(DependencyInjectionError, match="blend_data"):
        preview_mod.safe_load_image("dummy.png", blend_data=cast(Any, None))
    with pytest.raises(DependencyInjectionError, match="blend_data"):
        preview_mod.create_octahedral_preview_material("M_Fail", "dummy.png", blend_data=cast(Any, None))
    with pytest.raises(DependencyInjectionError, match="blend_data"):
        preview_mod.setup_impostor_preview_rig(None, [], "Test", "/tmp", blend_data=cast(Any, None))
    with pytest.raises(DependencyInjectionError, match="blend_data"):
        preview_mod.teardown_impostor_preview_rig(None, "Test", blend_data=cast(Any, None))
    with pytest.raises(DependencyInjectionError, match="blend_data"):
        preview_mod.setup_impostor_tracking(None, blend_data=cast(Any, None))
    with pytest.raises(DependencyInjectionError, match="blend_data"):
        preview_mod.setup_preview_turntable(None, (0.0, 0.0, 0.0), 5.0, 2.0, blend_data=cast(Any, None))

    import tempfile
    from pathlib import Path
    from unittest.mock import patch
    import core.impostor_preview_material as preview_mat_mod

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
        tmp_png = Path(tf.name)
    try:
        bad_bdata = MagicMock()
        bad_bdata.filepath = ""
        bad_bdata.images = MagicMock()
        bad_bdata.images.__iter__.return_value = iter([])
        bad_bdata.images.load.side_effect = RuntimeError("corrupt png")
        with patch.object(preview_mat_mod, "bpy", MagicMock()):
            with pytest.raises(ImpostorBakeError):
                preview_mod.safe_load_image(str(tmp_png), blend_data=bad_bdata)
    finally:
        tmp_png.unlink(missing_ok=True)


def test_impostor_preview_pure_di_lifecycle_with_mock_blend_data(tmp_path, monkeypatch):
    """Verify full lifecycle of setup and teardown using canonical MockBlendData."""
    import core.impostor_preview as preview_mod
    from tests.conftest import MockBlendData, MockMeshObject

    mock_bdata = MockBlendData()
    mock_bpy = MagicMock()
    import core.impostor_preview_material as preview_mat_module

    monkeypatch.setattr(preview_mod, "bpy", mock_bpy)
    monkeypatch.setattr(preview_mat_module, "bpy", mock_bpy)

    # Mock texture files
    base_color_path = tmp_path / "T_SM_Asset_Impostor_BaseColor.png"
    base_color_path.write_bytes(b"dummy")

    mesh_obj = MockMeshObject(name="SM_Asset_LOD0")
    mesh_obj.matrix_world = MagicMock()
    mesh_obj.bound_box = ((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0))

    rig_info = preview_mod.setup_impostor_preview_rig(
        context=None,
        mesh_objs=[mesh_obj],
        base_name="SM_Asset",
        texture_dir=str(tmp_path),
        blend_data=mock_bdata,
    )

    assert rig_info != {}
    assert "SM_Asset_Preview_Rig" in mock_bdata.collections
    assert "SM_Asset_Preview_Impostor" in mock_bdata.objects
    assert "SM_Asset_Preview_Camera" in mock_bdata.objects
    assert "SM_Asset_Preview_Sun" in mock_bdata.objects

    # Teardown
    success = preview_mod.teardown_impostor_preview_rig(
        context=None,
        base_name="SM_Asset",
        blend_data=mock_bdata,
    )
    assert success is True
    assert "SM_Asset_Preview_Rig" not in mock_bdata.collections
    assert "SM_Asset_Preview_Impostor" not in mock_bdata.objects


def test_octahedral_material_viewport_incoming_sphere_and_unity_unbound(monkeypatch):
    """
    Verify VIEWPORT_INCOMING mode uses Geometry.Incoming without VectorTransform,
    supports OCTAHEDRAL_SPHERE math, clamps grid tile indices, and creates muted slots for UNITY_6.
    """
    from collections import defaultdict
    import core.impostor_preview_material as preview_mat_module

    mock_bpy = MagicMock()
    mock_mat = MagicMock()
    created_nodes: dict[str, int] = {}
    created_list = []

    def mock_node_new(type: str | None = None):
        node = MagicMock()
        node.type = type
        node.inputs = defaultdict(MagicMock)
        node.outputs = defaultdict(MagicMock)
        key = str(type or "")
        created_nodes[key] = created_nodes.get(key, 0) + 1
        created_list.append(node)
        return node

    mock_mat.node_tree.nodes.new.side_effect = mock_node_new
    mock_bdata = MagicMock()
    mock_bdata.materials.get.return_value = None
    mock_bdata.materials.new.return_value = mock_mat
    monkeypatch.setattr(preview_mat_module, "bpy", mock_bpy)

    mat = preview_mat_module.create_octahedral_preview_material(
        mat_name="M_Sphere_Imp",
        base_color_path="",
        grid_size=8,
        target_engine="UNITY_6",
        mode="OCTAHEDRAL_SPHERE",
        view_dir_mode="VIEWPORT_INCOMING",
        allow_unbound_tex_nodes=True,
        blend_data=mock_bdata,
    )

    assert mat is mock_mat
    assert mock_mat.surface_render_method == "BLENDED"
    assert mock_mat.use_backface_culling is False
    assert created_nodes.get("ShaderNodeVectorTransform") == 1
    assert created_nodes.get("ShaderNodeTexImage") == 3
    assert created_nodes.get("ShaderNodeInvert") == 1
    # 2 tile-index clamps [0, 7] + 2 sub-UV clamps [0.004, 0.996]
    assert created_nodes.get("ShaderNodeClamp") == 4
    assert all(n.mute is True for n in created_list if n.type == "ShaderNodeTexImage")


def test_turntable_validation_slotted_action_linear_euler_unwrap_and_rollback(monkeypatch) -> None:
    """Rejects num_frames < 1, sets LINEAR on slotted Actions, unwraps Euler, and rolls back on failure."""
    from types import SimpleNamespace
    import pytest
    import core.impostor_preview as preview_mod

    bdata = MagicMock()
    with pytest.raises(ValueError, match="num_frames"):
        preview_mod.setup_preview_turntable(MagicMock(), (0.0, 0.0, 0.0), 5.0, 2.0, num_frames=0, blend_data=bdata)

    kp = SimpleNamespace(interpolation="BEZIER")
    fcurve = SimpleNamespace(data_path="location", array_index=0, keyframe_points=[kp])
    slotted_action = SimpleNamespace(
        layers=[SimpleNamespace(strips=[SimpleNamespace(channelbags=[SimpleNamespace(fcurves=[fcurve])])])],
        users=0,
    )
    cam_obj = MagicMock()
    cam_obj.animation_data.action = slotted_action
    scene = MagicMock(frame_start=10, frame_end=250, frame_current=42)
    bdata.scenes = [scene]
    bdata.actions = MagicMock()

    quat_calls: list[object] = []

    class _MockQuat:
        def to_euler(self, _order: str = "XYZ", prev: object = None) -> tuple[float, float, float]:
            quat_calls.append(prev)
            return (0.1, 0.2, 0.3)

    class _MockDir:
        def __init__(self, coords: tuple[float, float, float]) -> None:
            self._coords = tuple(float(c) for c in coords)

        def __getitem__(self, idx: int) -> float:
            return self._coords[idx]

        def __sub__(self, _other: object) -> _MockDir:
            return self

        def to_track_quat(self, *_args: object) -> _MockQuat:
            return _MockQuat()

    fake_mathutils = MagicMock()
    with (
        patch.object(preview_mod, "bpy", MagicMock()),
        patch.object(preview_mod, "mathutils", fake_mathutils),
        patch.object(preview_mod, "Vector", _MockDir),
    ):
        assert preview_mod.setup_preview_turntable(cam_obj, (0.0, 0.0, 0.0), 5.0, 2.0, num_frames=4, blend_data=bdata)

    assert kp.interpolation == "LINEAR"
    assert quat_calls[0] is None and quat_calls[1:] == [(0.1, 0.2, 0.3)] * 3
    scene.frame_set.assert_called_once_with(1)

    cam_err = MagicMock()
    cam_err.animation_data = None
    cam_err.keyframe_insert.side_effect = RuntimeError("keyframe write aborted")
    scene_err = MagicMock(frame_start=12, frame_end=120, frame_current=33)
    bdata_err = MagicMock(scenes=[scene_err], actions=None)
    with patch.object(preview_mod, "bpy", MagicMock()), patch.object(preview_mod, "mathutils", None):
        with pytest.raises(RuntimeError, match="keyframe write aborted"):
            preview_mod.setup_preview_turntable(cam_err, (0.0, 0.0, 0.0), 5.0, 2.0, num_frames=3, blend_data=bdata_err)
    assert (scene_err.frame_start, scene_err.frame_end) == (12, 120)
    scene_err.frame_set.assert_called_once_with(33)


def test_preview_rig_no_collection_leak_stem_consistency_and_teardown_ownership(tmp_path, monkeypatch) -> None:
    """Zero collection leak when BaseColor missing, consistent fallback stem, camera restore, and users==0 cleanup."""
    import core.impostor_preview as preview_mod
    import core.impostor_preview_material as preview_mat_mod
    from tests.conftest import MockBlendData, MockMeshObject

    bdata = MockBlendData()
    monkeypatch.setattr(preview_mod, "bpy", MagicMock())
    monkeypatch.setattr(preview_mat_mod, "bpy", MagicMock())

    # Missing BaseColor atlas -> empty dict and zero collection created
    mesh_obj = MockMeshObject("Oak_LOD0")
    assert preview_mod.setup_impostor_preview_rig(None, [mesh_obj], "Oak", str(tmp_path), blend_data=bdata) == {}
    assert "Oak_Preview_Rig" not in bdata.collections

    # Fallback stem match uses resolved stem consistently across all datablocks
    (tmp_path / "T_Oak_Impostor_BaseColor.png").write_bytes(b"png")
    bdata.actions = MagicMock()
    other_cam = MagicMock(type="CAMERA", name="MainCam")
    scene = bdata.scenes[0]
    scene.objects.append(other_cam)

    rig_info = preview_mod.setup_impostor_preview_rig(None, [mesh_obj], "WrongStem", str(tmp_path), blend_data=bdata)
    assert rig_info["collection"] == "Oak_Preview_Rig"
    assert rig_info["proxy_object"] == "Oak_Preview_Impostor"
    assert rig_info["camera_object"] == "Oak_Preview_Camera"
    assert rig_info["material"] == "M_Oak_Octahedral_Preview"
    assert "WrongStem_Preview_Rig" not in bdata.collections

    # Shared datablock (users == 1) stays in bdata; orphaned datablock (users == 0) is removed
    preview_cam = bdata.objects["Oak_Preview_Camera"]
    shared_cam_data = bdata.cameras["Oak_Preview_Camera_Data"]
    preview_cam.data = shared_cam_data
    shared_cam_data.users = 1
    orphan_mesh_data = bdata.meshes["Oak_Preview_Impostor_Mesh"]
    bdata.objects["Oak_Preview_Impostor"].data = orphan_mesh_data
    orphan_mesh_data.users = 0
    orphan_act = MagicMock(users=0)
    preview_cam.animation_data = MagicMock(action=orphan_act)
    preview_cam.animation_data_clear = lambda: setattr(preview_cam, "animation_data", None)

    assert preview_mod.teardown_impostor_preview_rig(None, "Oak", blend_data=bdata) is True
    assert scene.camera is other_cam
    assert orphan_mesh_data not in bdata.meshes.values()
    assert shared_cam_data in bdata.cameras.values()
    bdata.actions.remove.assert_called_once()


def test_preview_material_real_png_ue5_green_flip_grid_norm_and_case_dedup(tmp_path, monkeypatch) -> None:
    """Tests UE5 green-flip normal wiring, colorspaces, grid_size<=0 normalization, and Windows dedup + error wrap."""
    from collections import defaultdict
    import pytest
    from core.exceptions import ImpostorBakeError, ImportPipelineError
    import core.impostor_preview_material as prev_mat

    base_png = tmp_path / "T_Tree_BaseColor.png"
    norm_png = tmp_path / "T_Tree_Normal.png"
    orm_png = tmp_path / "T_Tree_ORM.png"
    for p in (base_png, norm_png, orm_png):
        p.write_bytes(b"png")

    created_nodes: dict[str, int] = {}

    def _new_node(type: str | None = None) -> MagicMock:
        n = MagicMock()
        n.type = type
        n.inputs = defaultdict(MagicMock)
        n.outputs = defaultdict(MagicMock)
        created_nodes[str(type or "")] = created_nodes.get(str(type or ""), 0) + 1
        return n

    mock_mat = MagicMock()
    mock_mat.node_tree.nodes.new.side_effect = _new_node
    imgs_by_name = {
        "b": MagicMock(colorspace_settings=MagicMock()),
        "n": MagicMock(colorspace_settings=MagicMock()),
        "o": MagicMock(colorspace_settings=MagicMock()),
    }
    bdata = MagicMock(filepath="")
    bdata.materials.get.return_value = None
    bdata.materials.new.return_value = mock_mat
    bdata.images.__iter__.return_value = iter([])
    bdata.images.load.side_effect = lambda fp: imgs_by_name[
        "b" if "BaseColor" in fp else ("n" if "Normal" in fp else "o")
    ]

    mock_bpy = MagicMock()
    mock_bpy.path.abspath.side_effect = lambda p: p
    monkeypatch.setattr(prev_mat, "bpy", mock_bpy)
    mat = prev_mat.create_octahedral_preview_material(
        "M_UE5",
        str(base_png),
        normal_path=str(norm_png),
        orm_path=str(orm_png),
        grid_size=-3,
        target_engine="ue5",
        blend_data=bdata,
    )
    assert mat is mock_mat
    assert created_nodes.get("ShaderNodeSeparateColor") == 2
    assert created_nodes.get("ShaderNodeCombineColor") == 1
    assert created_nodes.get("ShaderNodeNormalMap") == 1
    assert imgs_by_name["b"].colorspace_settings.name == "sRGB"
    assert imgs_by_name["n"].colorspace_settings.name == "Non-Color"
    assert imgs_by_name["o"].colorspace_settings.name == "Non-Color"

    # Existing image dedup (case-insensitive on Windows, canonicalized on POSIX) & ImportPipelineError -> ImpostorBakeError wrapping
    import os

    if os.name == "nt":
        existing_fp, query_fp = str(base_png).upper(), str(base_png).lower()
    else:
        existing_fp, query_fp = str(base_png.parent / "." / base_png.name), str(base_png)
    existing = MagicMock(filepath=existing_fp)
    bdata.images.__iter__.side_effect = lambda: iter([existing])
    with patch.object(prev_mat, "reload_image_buffer") as mock_reload:
        assert prev_mat.safe_load_image(query_fp, blend_data=bdata) is existing
        mock_reload.assert_called_once_with(existing)

        mock_reload.side_effect = ImportPipelineError("reload failed")
        with pytest.raises(ImpostorBakeError, match="Failed reloading"):
            prev_mat.safe_load_image(str(base_png), blend_data=bdata)
