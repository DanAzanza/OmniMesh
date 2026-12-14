"""
Unit tests for OmniMesh GPUOffScreen Icosahedron Occlusion Renderer and its BVH fallback integration.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from core.compat import Vector
from core.gpu_occlusion import (
    GPUOcclusionRenderer,
    build_ortho_look_at_arrays,
    decode_rgba_buffer_to_face_indices,
    encode_face_ids_to_rgba,
    generate_icosahedron_directions,
)
from core.occlusion import HardenedOcclusionCuller


class _BMSeq(list):
    def ensure_lookup_table(self) -> None:
        pass

    def index_update(self) -> None:
        pass


def test_generate_icosahedron_directions_unit_and_unique():
    verts_only = generate_icosahedron_directions(include_face_centers=False)
    all_views = generate_icosahedron_directions(include_face_centers=True)

    assert len(verts_only) == 12
    assert len(all_views) == 32

    for vec in all_views:
        length = math.sqrt(vec[0] ** 2 + vec[1] ** 2 + vec[2] ** 2)
        assert math.isclose(length, 1.0, rel_tol=1e-6)

    rounded = {tuple(round(c, 5) for c in v) for v in all_views}
    assert len(rounded) == 32


def test_encode_and_decode_face_ids_roundtrip_and_boundaries():
    assert encode_face_ids_to_rgba([]).shape == (0, 4)
    assert decode_rgba_buffer_to_face_indices(np.empty((0, 4), dtype=np.uint8), 10) == set()
    assert decode_rgba_buffer_to_face_indices(np.zeros((2, 2, 4), dtype=np.uint8), -1) == set()

    sample_ids = [0, 1, 254, 255, 256, 65535, 1_084_806]
    encoded = encode_face_ids_to_rgba(sample_ids)
    assert encoded.shape == (len(sample_ids), 4)

    # Convert back to uint8 RGBA buffer plus background (0) and out-of-range sentinel (fid = 2_000_000)
    u8_rows = np.rint(encoded * 255.0).astype(np.uint8)
    bg_row = np.array([[0, 0, 0, 0]], dtype=np.uint8)
    oof_fid = np.uint32(2_000_000)
    oof_row = np.array([[oof_fid & 0xFF, (oof_fid >> 8) & 0xFF, (oof_fid >> 16) & 0xFF, 255]], dtype=np.uint8)
    buf = np.vstack([bg_row, u8_rows, oof_row])

    decoded = decode_rgba_buffer_to_face_indices(buf, max_face_index=1_500_000)
    assert decoded == set(sample_ids)


def test_build_ortho_look_at_arrays_all_views_and_poles():
    center = (1.5, -2.0, 0.5)
    radius = 3.0
    dirs = [*generate_icosahedron_directions(include_face_centers=True), (0.0, 0.0, 1.0), (0.0, 0.0, -1.0)]

    for direction in dirs:
        view, proj = build_ortho_look_at_arrays(center, direction, radius)
        assert view.shape == (4, 4) and np.all(np.isfinite(view))
        assert proj.shape == (4, 4) and np.all(np.isfinite(proj))
        assert abs(float(np.linalg.det(view))) > 0.99
        assert abs(float(np.linalg.det(proj))) > 1e-6

        # Center point must map to z_cam = -(10 * radius) directly in front of camera
        center_h = np.array([center[0], center[1], center[2], 1.0], dtype=np.float32)
        cam_center = view @ center_h
        assert math.isclose(float(cam_center[0]), 0.0, abs_tol=1e-4)
        assert math.isclose(float(cam_center[1]), 0.0, abs_tol=1e-4)
        assert math.isclose(float(cam_center[2]), -10.0 * radius, rel_tol=1e-4)


def test_gpu_renderer_returns_none_in_background_and_on_runtime_error(monkeypatch):
    bm = MagicMock()
    bm.faces = []

    monkeypatch.setattr("core.gpu_occlusion.bpy", SimpleNamespace(app=SimpleNamespace(background=True)))
    assert GPUOcclusionRenderer.is_available() is False
    assert GPUOcclusionRenderer.render_visible_face_indices(bm, (0.0, 0.0, 0.0), 1.0, {}) is None

    # Active GUI context, but GPUOffScreen raises RuntimeError (handled by HardenedOcclusionCuller fallback)
    f_tri = MagicMock()
    f_tri.index = 0
    f_tri.material_index = 0
    f_tri.verts = [MagicMock(co=(0.0, 0.0, 0.0)), MagicMock(co=(1.0, 0.0, 0.0)), MagicMock(co=(0.0, 1.0, 0.0))]
    bm.faces = _BMSeq([f_tri])

    bad_gpu = MagicMock()
    bad_gpu.types.GPUOffScreen.side_effect = RuntimeError("No OpenGL context")
    monkeypatch.setattr("core.gpu_occlusion.bpy", SimpleNamespace(app=SimpleNamespace(background=False)))
    monkeypatch.setattr("core.gpu_occlusion.bmesh", MagicMock())
    monkeypatch.setattr("core.gpu_occlusion.Matrix", lambda rows: rows)
    monkeypatch.setattr("core.gpu_occlusion.gpu", bad_gpu)
    monkeypatch.setattr("core.gpu_occlusion.batch_for_shader", MagicMock())

    with pytest.raises(RuntimeError, match="No OpenGL context"):
        GPUOcclusionRenderer.render_visible_face_indices(bm, (0.0, 0.0, 0.0), 1.0, {})


def test_gpu_renderer_renders_opaque_and_transparent_passes_and_frees(monkeypatch):
    f_opaque = MagicMock()
    f_opaque.index = 0
    f_opaque.material_index = 0
    f_opaque.verts = [MagicMock(co=(0.0, 0.0, 0.0)), MagicMock(co=(1.0, 0.0, 0.0)), MagicMock(co=(0.0, 1.0, 0.0))]

    f_glass = MagicMock()
    f_glass.index = 2
    f_glass.material_index = 1
    f_glass.verts = [MagicMock(co=(0.0, 0.0, 1.0)), MagicMock(co=(1.0, 0.0, 1.0)), MagicMock(co=(0.0, 1.0, 1.0))]

    bm = MagicMock()
    bm.faces = _BMSeq([f_opaque, f_glass])

    op_px = np.zeros((4, 4, 4), dtype=np.uint8)
    op_px[0, 0] = [1, 0, 0, 255]  # face index 0 (fid 1)
    tr_px = np.zeros((4, 4, 4), dtype=np.uint8)
    tr_px[1, 1] = [3, 0, 0, 255]  # face index 2 (fid 3)

    fb_mock = MagicMock()
    fb_mock.read_color.side_effect = [op_px, tr_px] * 12

    offscreen_mock = MagicMock()

    gpu_mock = MagicMock()
    gpu_mock.types.GPUOffScreen.return_value = offscreen_mock
    gpu_mock.state.active_framebuffer_get.return_value = fb_mock

    monkeypatch.setattr("core.gpu_occlusion.bpy", SimpleNamespace(app=SimpleNamespace(background=False)))
    monkeypatch.setattr("core.gpu_occlusion.bmesh", MagicMock())
    monkeypatch.setattr("core.gpu_occlusion.Matrix", lambda rows: rows)
    monkeypatch.setattr("core.gpu_occlusion.gpu", gpu_mock)
    monkeypatch.setattr("core.gpu_occlusion.batch_for_shader", MagicMock(side_effect=[MagicMock(), MagicMock()]))

    visible = GPUOcclusionRenderer.render_visible_face_indices(
        bm,
        (0.0, 0.0, 0.5),
        1.0,
        {0: False, 1: True},
        num_views=12,
        resolution=4,
    )

    assert visible == {0, 2}
    offscreen_mock.bind.assert_called_once()
    offscreen_mock.unbind.assert_called_once()
    offscreen_mock.free.assert_called_once()
    gpu_mock.matrix.push.assert_called_once()
    gpu_mock.matrix.pop.assert_called_once()
    gpu_mock.matrix.push_projection.assert_called_once()
    gpu_mock.matrix.pop_projection.assert_called_once()
    # Both opaque (depth_mask=True) and transparent (depth_mask=False) passes executed across 12 views
    assert fb_mock.read_color.call_count == 24
    gpu_mock.state.depth_mask_set.assert_any_call(False)


def test_cull_interior_faces_prefers_gpu_and_skips_bvh_and_falls_back(monkeypatch):
    f_ext = MagicMock()
    f_ext.index = 0
    f_ext.material_index = 0
    f_ext.edges = []
    f_ext.calc_area.return_value = 1.0

    f_int = MagicMock()
    f_int.index = 1
    f_int.material_index = 0
    f_int.edges = []
    f_int.calc_area.return_value = 1.0

    bm = MagicMock()
    bm.faces = _BMSeq([f_ext, f_int])
    bm.verts = _BMSeq([MagicMock(co=Vector((-1.0, -1.0, -1.0))), MagicMock(co=Vector((1.0, 1.0, 1.0)))])
    bm.edges = _BMSeq([])

    mock_bmesh = MagicMock()
    mock_bvh = MagicMock()
    monkeypatch.setattr("core.occlusion.bmesh", mock_bmesh)
    monkeypatch.setattr("core.occlusion.BVHTree", mock_bvh)
    monkeypatch.setattr(
        HardenedOcclusionCuller,
        "_find_connected_islands",
        staticmethod(lambda _bm: [[f_ext], [f_int]]),
    )
    monkeypatch.setattr("core.occlusion.MeshSanitizer.clean_loose_and_degenerates", MagicMock())

    # 1. GPU succeeds -> skips BVHTree completely and culls only interior face
    monkeypatch.setattr(GPUOcclusionRenderer, "render_visible_face_indices", classmethod(lambda *a, **kw: {0}))
    res_gpu = HardenedOcclusionCuller.cull_interior_faces(None, bm, evaluate_alpha=False)
    assert res_gpu == {"culled_faces": 1, "culled_islands": 1}
    mock_bvh.FromBMesh.assert_not_called()
    assert mock_bmesh.ops.delete.call_args.kwargs["geom"] == [f_int]

    # 2. GPU returns None -> cleanly falls back to BVH
    mock_bmesh.reset_mock()
    monkeypatch.setattr(GPUOcclusionRenderer, "render_visible_face_indices", classmethod(lambda *a, **kw: None))
    bvh_tree_inst = MagicMock()
    bvh_tree_inst.ray_cast.return_value = (Vector((0.0, 0.0, 0.0)), Vector((0.0, 0.0, 1.0)), 0, 0.5)
    mock_bvh.FromBMesh.return_value = bvh_tree_inst
    f_ext.calc_center_median.return_value = Vector((0.0, 0.0, 1.0))
    f_ext.normal = Vector((0.0, 0.0, 1.0))
    f_int.calc_center_median.return_value = Vector((0.0, 0.0, 0.0))
    f_int.normal = Vector((0.0, 0.0, 1.0))

    res_fallback = HardenedOcclusionCuller.cull_interior_faces(None, bm, evaluate_alpha=False)
    assert mock_bvh.FromBMesh.called
    assert res_fallback == {"culled_faces": 1, "culled_islands": 1}

    # 3. GPU raises RuntimeError -> cleanly falls back to BVH
    mock_bmesh.reset_mock()
    mock_bvh.reset_mock()

    def _raise_gl(*_a, **_kw):
        raise RuntimeError("No GL context")

    monkeypatch.setattr(GPUOcclusionRenderer, "render_visible_face_indices", classmethod(_raise_gl))
    res_gl_err = HardenedOcclusionCuller.cull_interior_faces(None, bm, evaluate_alpha=False)
    assert mock_bvh.FromBMesh.called
    assert res_gl_err == {"culled_faces": 1, "culled_islands": 1}
