"""
Deep unit tests for core/impostor_baker.py.
Tests view angle computation, atlas grid dimension mapping,
atlas compositing with morphological dilation, and Cycles compute device configuration.
"""

from __future__ import annotations

import math
from unittest.mock import MagicMock, patch

import numpy as np

from core.impostor_baker import ImpostorAtlasBaker


def test_get_grid_dimensions():
    assert ImpostorAtlasBaker.get_grid_dimensions("STAR_QUADS") == (2, 2)
    assert ImpostorAtlasBaker.get_grid_dimensions("ORTHO_3_AXES") == (2, 2)
    assert ImpostorAtlasBaker.get_grid_dimensions("OCTAHEDRAL_HEMI") == (8, 8)
    assert ImpostorAtlasBaker.get_grid_dimensions("OCTAHEDRAL_SPHERE") == (8, 8)
    assert ImpostorAtlasBaker.get_grid_dimensions("OCTAHEDRAL_HEMI", grid_size=12) == (12, 12)
    assert ImpostorAtlasBaker.get_grid_dimensions("OCTAHEDRAL_SPHERE", grid_size=99) == (32, 32)
    assert ImpostorAtlasBaker.get_grid_dimensions("OCTAHEDRAL_HEMI", grid_size=1) == (2, 2)
    assert ImpostorAtlasBaker.get_grid_dimensions("UNKNOWN_MODE") == (2, 1)


def test_get_view_angles_star_quads_and_ortho():
    angles_star = ImpostorAtlasBaker.get_view_angles_for_mode("STAR_QUADS")
    assert len(angles_star) == 3
    assert angles_star[0] == (0.0, 0.0, (0, 0))
    assert abs(angles_star[1][0] - math.radians(90.0)) < 1e-5

    angles_fallback = ImpostorAtlasBaker.get_view_angles_for_mode("UNKNOWN")
    assert len(angles_fallback) == 2


def test_get_view_angles_octahedral_hemi():
    angles = ImpostorAtlasBaker.get_view_angles_for_mode("OCTAHEDRAL_HEMI")
    assert len(angles) == 64  # 8x8 grid
    for yaw, pitch, (col, row) in angles:
        assert 0 <= col < 8
        assert 0 <= row < 8
        assert -math.pi <= yaw <= math.pi
        # Hemi angles should stay on or above the horizon
        assert pitch >= -1e-5


def test_get_view_angles_octahedral_sphere():
    angles = ImpostorAtlasBaker.get_view_angles_for_mode("OCTAHEDRAL_SPHERE")
    assert len(angles) == 64
    for _yaw, _pitch, (col, row) in angles:
        assert 0 <= col < 8
        assert 0 <= row < 8

    # Custom grid size and negative underside pitch coverage
    angles_12 = ImpostorAtlasBaker.get_view_angles_for_mode("OCTAHEDRAL_SPHERE", grid_size=12)
    assert len(angles_12) == 144
    assert any(pitch < -0.1 for _yaw, pitch, _cell in angles_12)
    assert any(pitch > 0.1 for _yaw, pitch, _cell in angles_12)


def test_compose_atlas_array_no_dilation():
    tile_w, tile_h = 16, 16
    tile_1 = np.full((tile_h, tile_w, 4), 100, dtype=np.uint8)
    tile_2 = np.full((tile_h, tile_w, 4), 200, dtype=np.uint8)

    tiles = [(tile_1, (0, 0)), (tile_2, (1, 0))]
    atlas = ImpostorAtlasBaker.compose_atlas_array(
        tiles=tiles,
        grid_cols=2,
        grid_rows=1,
        tile_w=tile_w,
        tile_h=tile_h,
        dilation_iterations=0,
    )

    assert atlas.shape == (16, 32, 4)
    assert np.all(atlas[:, :16, :] == 100)
    assert np.all(atlas[:, 16:, :] == 200)


def test_compose_atlas_array_with_dilation():
    tile_w, tile_h = 8, 8
    # Center pixel is white, rest is transparent
    tile = np.zeros((tile_h, tile_w, 4), dtype=np.uint8)
    tile[4, 4] = [255, 255, 255, 255]

    atlas = ImpostorAtlasBaker.compose_atlas_array(
        tiles=[(tile, (0, 0))],
        grid_cols=1,
        grid_rows=1,
        tile_w=tile_w,
        tile_h=tile_h,
        dilation_iterations=2,
    )

    assert atlas.shape == (8, 8, 4)
    # Check that dilation expanded color outward
    assert atlas[4, 4, 3] == 255
    # Pixels around center should have color expanded even if alpha was 0
    assert atlas[4, 5, 0] > 0


def test_configure_cycles_compute_device_no_bpy():
    with patch("core.impostor_baker.bpy", None):
        backend, devs = ImpostorAtlasBaker.configure_cycles_compute_device(None)
        assert backend == "CPU"
        assert devs == ["CPU"]


def test_configure_cycles_compute_device_gpu_detected():
    mock_bpy = MagicMock()
    mock_context = MagicMock()
    mock_cycles_addon = MagicMock()
    mock_cpref = mock_cycles_addon.preferences
    mock_cpref.get_device_types.return_value = [("OPTIX", "OptiX"), ("CUDA", "CUDA")]

    mock_dev = MagicMock()
    mock_dev.type = "OPTIX"
    mock_dev.name = "NVIDIA RTX 4090"
    mock_dev.use = False
    mock_cpref.devices = [mock_dev]

    mock_context.preferences.addons = {"cycles": mock_cycles_addon}
    mock_scene = MagicMock()

    with patch("core.impostor_baker.bpy", mock_bpy):
        backend, devs = ImpostorAtlasBaker.configure_cycles_compute_device(mock_scene, mock_context)
        assert backend == "OPTIX"
        assert "NVIDIA RTX 4090" in devs
        assert mock_dev.use is True
        assert mock_scene.cycles.device == "GPU"


def test_configure_cycles_compute_device_fallback_cpu():
    mock_bpy = MagicMock()
    mock_context = MagicMock()
    mock_context.preferences.addons = {}
    mock_scene = MagicMock()

    with patch("core.impostor_baker.bpy", mock_bpy):
        backend, devs = ImpostorAtlasBaker.configure_cycles_compute_device(mock_scene, mock_context)
        assert backend == "CPU"
        assert devs == ["CPU"]
        assert mock_scene.cycles.device == "CPU"


def test_bake_octahedral_animation_atlas_empty_objs():
    bdata = MagicMock()
    res = ImpostorAtlasBaker.bake_octahedral_animation_atlas(
        mesh_objs=[],
        base_name="Tree",
        output_dir="C:/tmp",
        blend_data=bdata,
    )
    assert res == {}


def test_impostor_baker_and_rig_negative_errors(tmp_path):
    from types import SimpleNamespace
    import pytest
    from core.exceptions import ImpostorBakeError
    from core.impostor_baker import _set_bake_view_transform
    from core.impostor_rig import _configure_bake_render_engine

    class _ReadOnlyViewSettings:
        @property
        def view_transform(self) -> str:
            return "Standard"

    bad_scene = SimpleNamespace(view_settings=_ReadOnlyViewSettings())
    with pytest.raises(ImpostorBakeError):
        _set_bake_view_transform(bad_scene, "Raw")  # type: ignore[arg-type]

    bad_out = tmp_path / "not_a_dir"
    bad_out.write_text("file", encoding="utf-8")
    with pytest.raises(ImpostorBakeError):
        ImpostorAtlasBaker._export_ue5_impostor_guide(
            "Tree",
            str(bad_out),
            4,
            1.0,
            MagicMock(x=0.0, y=0.0, z=0.0),
            "OCTAHEDRAL_HEMI",
        )

    class _BadRender:
        film_transparent = True
        dither_intensity = 0.0
        use_persistent_data = True

        @property
        def engine(self) -> str:
            return "NONE"

    rig_scene = SimpleNamespace(render=_BadRender())
    with pytest.raises(ImpostorBakeError):
        _configure_bake_render_engine(rig_scene, is_bg=True)  # type: ignore[arg-type]


def test_compose_atlas_array_bounds_and_invalid_dims() -> None:
    """Rejects non-positive atlas dimensions and skips out-of-bounds tile slots without failing."""
    import pytest

    with pytest.raises(ValueError, match="positive integers"):
        ImpostorAtlasBaker.compose_atlas_array([], grid_cols=0, grid_rows=2, tile_w=8, tile_h=8)
    with pytest.raises(ValueError, match="positive integers"):
        ImpostorAtlasBaker.compose_atlas_array([], grid_cols=2, grid_rows=2, tile_w=0, tile_h=8)

    valid_tile = np.full((8, 8, 4), 210, dtype=np.uint8)
    oob_tile = np.full((8, 8, 4), 50, dtype=np.uint8)
    atlas = ImpostorAtlasBaker.compose_atlas_array(
        [(valid_tile, (1, 0)), (oob_tile, (2, 0)), (oob_tile, (-1, 1))],
        grid_cols=2,
        grid_rows=2,
        tile_w=8,
        tile_h=8,
        dilation_iterations=0,
    )
    assert atlas.shape == (16, 16, 4)
    assert tuple(atlas[0, 8]) == (210, 210, 210, 210)
    assert tuple(atlas[8, 0]) == (0, 0, 0, 0)
    assert tuple(atlas[0, 0]) == (0, 0, 0, 0)


def test_compose_octahedral_tiles_neutral_normal_and_orm_fallbacks() -> None:
    """Fills empty Normal background with (128,128,255) before dilation and synthesizes neutral ORM fallback."""
    base_tile = np.zeros((8, 8, 4), dtype=np.uint8)
    base_tile[3:5, 3:5] = (180, 120, 60, 255)
    norm_tile = np.zeros((8, 8, 4), dtype=np.uint8)
    norm_tile[3:5, 3:5] = (128, 250, 255, 255)
    raw = {"BaseColor": {(0, 0): base_tile}, "Normal": {(0, 0): norm_tile}, "Depth": {}, "ORM": {}}

    ue5_tiles = ImpostorAtlasBaker._compose_octahedral_tiles(
        raw, grid_size=1, target_engine="UE5", dilation_iterations=1
    )
    assert tuple(ue5_tiles["Normal"][0][0][0, 0]) == (128, 128, 255, 255)
    assert tuple(ue5_tiles["Normal"][0][0][3, 3]) == (128, 250, 255, 255)
    assert tuple(ue5_tiles["ORM"][0][0][0, 0]) == (255, 128, 0, 255)

    unity_tiles = ImpostorAtlasBaker._compose_octahedral_tiles(
        raw, grid_size=1, target_engine="UNITY_6", dilation_iterations=0
    )
    assert tuple(unity_tiles["ORM"][0][0][0, 0]) == (0, 255, 0, 128)


def test_try_enable_cycles_backend_disables_other_devices_and_handles_runtime_error() -> None:
    """Disables non-matching Cycles devices on success and records failure reason on RuntimeError."""
    cuda_dev = MagicMock(type="CUDA", name="CUDA_0", use=True)
    optix_dev = MagicMock(type="OPTIX", name="RTX_OPTIX", use=False)
    optix_dev.name = "RTX_OPTIX"
    cpref = MagicMock(devices=[cuda_dev, optix_dev])
    scene = MagicMock()
    failed: list[str] = []

    names = ImpostorAtlasBaker._try_enable_cycles_backend(cpref, "OPTIX", scene, failed)
    assert names == ["RTX_OPTIX"]
    assert optix_dev.use is True
    assert cuda_dev.use is False
    assert failed == []

    cpref.get_devices.side_effect = RuntimeError("driver crash")
    assert ImpostorAtlasBaker._try_enable_cycles_backend(cpref, "CUDA", scene, failed) is None
    assert len(failed) == 1 and "CUDA" in failed[0]


def test_write_octahedral_atlases_error_paths(tmp_path) -> None:
    """Raises ImpostorBakeError when BaseColor tiles are empty or PNG export returns False."""
    import pytest
    from core.exceptions import ImpostorBakeError

    empty_composed: dict[str, list[tuple[np.ndarray, tuple[int, int]]]] = {"BaseColor": [], "Normal": [], "ORM": []}
    with pytest.raises(ImpostorBakeError, match="0 valid view tiles"):
        ImpostorAtlasBaker._write_octahedral_atlases(empty_composed, "Tree", str(tmp_path), grid_size=1, tile_res=4)

    tile = np.zeros((4, 4, 4), dtype=np.uint8)
    composed = {"BaseColor": [(tile, (0, 0))], "Normal": [(tile, (0, 0))], "ORM": [(tile, (0, 0))]}
    with patch("core.impostor_baker.write_png_direct", return_value=False):
        with pytest.raises(ImpostorBakeError, match="Failed writing octahedral atlas"):
            ImpostorAtlasBaker._write_octahedral_atlases(composed, "Tree", str(tmp_path), grid_size=1, tile_res=4)
