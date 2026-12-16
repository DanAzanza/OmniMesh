"""
Unit tests for OmniMesh GPUOffScreen Icosahedron Occlusion Renderer and its BVH fallback integration.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

import core.lod_generator as lg_mod
import core.lod_setup as lod_setup_mod
from core.compat import Vector
from core.gpu_occlusion import (
    GPUOcclusionRenderer,
    accumulate_rgba_buffer_face_hits,
    build_ortho_look_at_arrays,
    compute_visibility_resolution,
    decode_rgba_buffer_to_face_indices,
    encode_face_ids_to_rgba,
    generate_icosahedron_directions,
)
from core.metrics import compute_coupled_tolerances
from core.occlusion import HardenedOcclusionCuller
from core.slender import SlenderFeatureCuller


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


def _attach_loop_tris(bm: MagicMock, faces: list[MagicMock]) -> None:
    """Populate bm.calc_loop_triangles() using ear-clipped fan fallback for mock convex faces."""
    tris: list[tuple[Any, Any, Any]] = []
    for f in faces:
        verts = f.verts
        for i in range(1, len(verts) - 1):
            tris.append(
                (
                    SimpleNamespace(vert=verts[0], face=f),
                    SimpleNamespace(vert=verts[i], face=f),
                    SimpleNamespace(vert=verts[i + 1], face=f),
                )
            )
    bm.calc_loop_triangles.return_value = tris


def test_gpu_renderer_returns_none_in_background_and_on_runtime_error(monkeypatch):
    bm = MagicMock()
    bm.faces = []

    monkeypatch.setattr("core.gpu_occlusion.bpy", SimpleNamespace(app=SimpleNamespace(background=True)))
    assert GPUOcclusionRenderer.is_available() is False
    assert GPUOcclusionRenderer.render_visible_face_indices(bm, (0.0, 0.0, 0.0), 1.0, {}) is None

    # Active GUI context, but GPUOffScreen raises RuntimeError (handled by HardenedOcclusionCuller fallback)
    f_tri = MagicMock()
    f_tri.index = 0
    f_tri.is_valid = True
    f_tri.material_index = 0
    f_tri.verts = [MagicMock(co=(0.0, 0.0, 0.0)), MagicMock(co=(1.0, 0.0, 0.0)), MagicMock(co=(0.0, 1.0, 0.0))]
    bm.faces = _BMSeq([f_tri])
    _attach_loop_tris(bm, [f_tri])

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
    f_opaque.is_valid = True
    f_opaque.material_index = 0
    f_opaque.verts = [MagicMock(co=(0.0, 0.0, 0.0)), MagicMock(co=(1.0, 0.0, 0.0)), MagicMock(co=(0.0, 1.0, 0.0))]

    f_glass = MagicMock()
    f_glass.index = 2
    f_glass.is_valid = True
    f_glass.material_index = 1
    f_glass.verts = [MagicMock(co=(0.0, 0.0, 1.0)), MagicMock(co=(1.0, 0.0, 1.0)), MagicMock(co=(0.0, 1.0, 1.0))]

    bm = MagicMock()
    bm.faces = _BMSeq([f_opaque, f_glass])
    _attach_loop_tris(bm, [f_opaque, f_glass])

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

    # Also verify dynamic resolution coupling via delta_world (no explicit resolution)
    fb_mock2 = MagicMock()
    dyn_px = np.zeros((42, 42, 4), dtype=np.uint8)
    dyn_px[0, 0] = [1, 0, 0, 255]
    fb_mock2.read_color.return_value = dyn_px
    gpu_mock2 = MagicMock()
    gpu_mock2.types.GPUOffScreen.return_value = MagicMock()
    gpu_mock2.state.active_framebuffer_get.return_value = fb_mock2
    monkeypatch.setattr("core.gpu_occlusion.gpu", gpu_mock2)
    monkeypatch.setattr("core.gpu_occlusion.batch_for_shader", MagicMock(return_value=MagicMock()))
    dyn_res = GPUOcclusionRenderer.render_visible_face_counts(
        bm,
        (0.0, 0.0, 0.5),
        2.0,
        {0: False, 1: False},
        num_views=12,
        delta_world=0.1,
    )
    assert dyn_res is not None
    counts_dyn, used_res_dyn = dyn_res
    assert used_res_dyn == 42
    assert int(counts_dyn[0]) == 12
    gpu_mock2.types.GPUOffScreen.assert_called_once_with(42, 42, format="RGBA8")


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
    monkeypatch.setattr("core.occlusion.MeshSanitizer.execute_tier0_pure_hygiene", MagicMock())

    # 1. GPU succeeds -> skips BVHTree completely and culls only interior face
    monkeypatch.setattr(
        GPUOcclusionRenderer,
        "render_visible_face_counts",
        classmethod(lambda *a, **kw: (np.array([12, 0], dtype=np.int64), 1024)),
    )
    res_gpu = HardenedOcclusionCuller.cull_interior_faces(None, bm, evaluate_alpha=False)
    assert res_gpu == {"culled_faces": 1, "culled_islands": 1, "used_gpu_subpixel": 0}
    mock_bvh.FromBMesh.assert_not_called()
    assert mock_bmesh.ops.delete.call_args.kwargs["geom"] == [f_int]

    # 2. GPU returns None -> cleanly falls back to BVH
    mock_bmesh.reset_mock()
    monkeypatch.setattr(GPUOcclusionRenderer, "render_visible_face_counts", classmethod(lambda *a, **kw: None))
    bvh_tree_inst = MagicMock()
    bvh_tree_inst.ray_cast.return_value = (Vector((0.0, 0.0, 0.0)), Vector((0.0, 0.0, 1.0)), 0, 0.5)
    mock_bvh.FromBMesh.return_value = bvh_tree_inst
    f_ext.calc_center_median.return_value = Vector((0.0, 0.0, 1.0))
    f_ext.normal = Vector((0.0, 0.0, 1.0))
    f_int.calc_center_median.return_value = Vector((0.0, 0.0, 0.0))
    f_int.normal = Vector((0.0, 0.0, 1.0))

    res_fallback = HardenedOcclusionCuller.cull_interior_faces(None, bm, evaluate_alpha=False)
    assert mock_bvh.FromBMesh.called
    assert res_fallback == {"culled_faces": 1, "culled_islands": 1, "used_gpu_subpixel": 0}

    # 3. GPU raises RuntimeError -> cleanly falls back to BVH
    mock_bmesh.reset_mock()
    mock_bvh.reset_mock()

    def _raise_gl(*_a, **_kw):
        raise RuntimeError("No GL context")

    monkeypatch.setattr(GPUOcclusionRenderer, "render_visible_face_counts", classmethod(_raise_gl))
    res_gl_err = HardenedOcclusionCuller.cull_interior_faces(None, bm, evaluate_alpha=False)
    assert mock_bvh.FromBMesh.called
    assert res_gl_err == {"culled_faces": 1, "culled_islands": 1, "used_gpu_subpixel": 0}


def test_compute_visibility_resolution_scaling_clamping_and_edge_cases():
    radius = 2.0
    # Coupled tolerances across LOD1..LOD4 show decreasing raster resolution
    lod_screens = (0.50, 0.25, 0.12, 0.04)
    res_fine = [
        compute_visibility_resolution(radius, compute_coupled_tolerances(radius, s, tau_sse_pct=0.08).delta_world)
        for s in lod_screens
    ]
    assert res_fine == [656, 328, 158, 52]
    assert res_fine[0] > res_fine[1] > res_fine[2] > res_fine[3]

    # Higher tau_sse_pct permits coarser pixel budget at the same screen fraction
    coarser_delta = compute_coupled_tolerances(radius, 0.50, tau_sse_pct=0.20).delta_world
    assert compute_visibility_resolution(radius, coarser_delta) < res_fine[0]

    # Clamping bounds [32, 1024]
    assert compute_visibility_resolution(10.0, 1e-4) == 1024
    assert compute_visibility_resolution(2.0, 10.0) == 32

    # Non-positive, non-finite, and overflow edge cases fall back safely to max_res
    assert compute_visibility_resolution(0.0, 0.05) == 1024
    assert compute_visibility_resolution(2.0, 0.0) == 1024
    assert compute_visibility_resolution(-1.0, 0.05) == 1024
    assert compute_visibility_resolution(float("nan"), 0.05) == 1024
    assert compute_visibility_resolution(2.0, float("inf")) == 1024
    assert compute_visibility_resolution(1e308, 1e-12) == 1024


def test_accumulate_rgba_buffer_face_hits_counts_and_ignores_invalid():
    fid1 = encode_face_ids_to_rgba([0])[0]
    fid4 = encode_face_ids_to_rgba([3])[0]
    px1 = np.rint(fid1 * 255.0).astype(np.uint8)
    px4 = np.rint(fid4 * 255.0).astype(np.uint8)
    bg = np.array([0, 0, 0, 0], dtype=np.uint8)
    oof = np.array([255, 255, 0, 255], dtype=np.uint8)  # fid = 65535 > max_face_index+1
    frame = np.stack([px1, px1, px1, px1, px1, px4, px4, bg, oof]).reshape(3, 3, 4)

    hits = accumulate_rgba_buffer_face_hits(frame, max_face_index=4)
    accumulate_rgba_buffer_face_hits(frame, max_face_index=4, counts=hits)
    assert hits.shape == (5,)
    assert int(hits[0]) == 10
    assert int(hits[3]) == 4
    assert int(hits[1]) == 0
    assert int(hits[2]) == 0
    assert int(hits[4]) == 0


def _make_mock_face(idx: int, area: float = 1.0, mat_idx: int = 0) -> MagicMock:
    f = MagicMock()
    f.index = idx
    f.material_index = mat_idx
    f.edges = []
    f.calc_area.return_value = area
    return f


def test_gpu_island_coverage_culls_subpixel_confetti_and_guards_extinction(monkeypatch):
    # ext_main: face 0 has 20 hits, face 1 has 0 hits (visible bevel/panel must suffer ZERO Swiss-cheese holes)
    f_main_vis = _make_mock_face(0, area=10.0)
    f_main_bevel = _make_mock_face(1, area=10.0)
    f_wire = _make_mock_face(2, area=1.0)
    f_glass = _make_mock_face(3, area=2.0, mat_idx=1)
    f_interior = _make_mock_face(4, area=1.0)
    islands = [[f_main_vis, f_main_bevel], [f_wire], [f_glass], [f_interior]]

    bm = MagicMock()
    bm.faces = _BMSeq([f_main_vis, f_main_bevel, f_wire, f_glass, f_interior])
    bm.verts = _BMSeq([MagicMock(co=Vector((-1.0, -1.0, -1.0))), MagicMock(co=Vector((1.0, 1.0, 1.0)))])
    bm.edges = _BMSeq([])

    obj = MagicMock()
    obj.name = "Wing_Scaled"
    obj.modifiers = []
    obj.parent = None
    obj.material_slots = [MagicMock(material=None), MagicMock(material=MagicMock())]
    obj.matrix_world.to_scale.return_value = Vector((0.01, 0.01, 0.01))

    mock_bmesh = MagicMock()
    monkeypatch.setattr("core.occlusion.bmesh", mock_bmesh)
    monkeypatch.setattr(HardenedOcclusionCuller, "_find_connected_islands", staticmethod(lambda _bm: islands))
    monkeypatch.setattr("core.occlusion.MeshSanitizer.execute_tier0_pure_hygiene", MagicMock())
    monkeypatch.setattr(
        "core.occlusion.RobustTransparencyEvaluator.is_material_transparent",
        classmethod(lambda _cls, m: m is obj.material_slots[1].material),
    )

    seen_deltas: list[float | None] = []

    def _dynamic_gpu(*_args, **kwargs):
        seen_deltas.append(kwargs.get("delta_world"))
        return np.array([20, 0, 2, 8, 0], dtype=np.int64), 128

    monkeypatch.setattr(GPUOcclusionRenderer, "render_visible_face_counts", classmethod(_dynamic_gpu))
    res = HardenedOcclusionCuller.cull_interior_faces(obj, bm, delta_world=0.02, min_island_pixels=4)
    assert math.isclose(float(seen_deltas[0] or 0.0), 2.0, rel_tol=1e-6)
    assert res == {"culled_faces": 2, "culled_islands": 2, "used_gpu_subpixel": 1}
    deleted = mock_bmesh.ops.delete.call_args.kwargs["geom"]
    assert set(deleted) == {f_wire, f_interior}

    # Full-resolution (1024) must NOT drop thin_wire (2 hits, vis_ratio=1.0)
    mock_bmesh.reset_mock()
    monkeypatch.setattr(
        GPUOcclusionRenderer,
        "render_visible_face_counts",
        classmethod(lambda *_a, **_kw: (np.array([20, 0, 2, 8, 0], dtype=np.int64), 1024)),
    )
    res_hi = HardenedOcclusionCuller.cull_interior_faces(obj, bm, delta_world=0.001, min_island_pixels=4)
    assert res_hi == {"culled_faces": 1, "culled_islands": 1, "used_gpu_subpixel": 0}
    assert mock_bmesh.ops.delete.call_args.kwargs["geom"] == [f_interior]

    # Total extinction protection rescues largest island when every island falls below min_island_pixels
    mock_bmesh.reset_mock()
    monkeypatch.setattr(
        GPUOcclusionRenderer,
        "render_visible_face_counts",
        classmethod(lambda *_a, **_kw: (np.array([2, 0, 1, 2, 0], dtype=np.int64), 64)),
    )
    res_ext = HardenedOcclusionCuller.cull_interior_faces(obj, bm, delta_world=0.1, min_island_pixels=4)
    assert res_ext == {"culled_faces": 3, "culled_islands": 3, "used_gpu_subpixel": 1}
    assert set(mock_bmesh.ops.delete.call_args.kwargs["geom"]) == {f_wire, f_glass, f_interior}


def test_rigged_or_skinned_guard_skips_culling_but_allows_empty_parent(monkeypatch):
    f0 = _make_mock_face(0)
    f1 = _make_mock_face(1)
    bm = MagicMock()
    bm.faces = _BMSeq([f0, f1])
    bm.verts = _BMSeq([MagicMock(co=Vector((-1.0, -1.0, -1.0))), MagicMock(co=Vector((1.0, 1.0, 1.0)))])
    bm.edges = _BMSeq([])

    mock_gpu = MagicMock()
    mock_bvh = MagicMock()
    monkeypatch.setattr("core.occlusion.bmesh", MagicMock())
    monkeypatch.setattr("core.occlusion.BVHTree", mock_bvh)
    monkeypatch.setattr(GPUOcclusionRenderer, "render_visible_face_counts", mock_gpu)
    monkeypatch.setattr(HardenedOcclusionCuller, "_find_connected_islands", staticmethod(lambda _bm: [[f0], [f1]]))
    monkeypatch.setattr("core.occlusion.MeshSanitizer.execute_tier0_pure_hygiene", MagicMock())

    # 1. Object with ARMATURE modifier bypasses culling
    arm_mod_obj = cast(
        Any, SimpleNamespace(name="Hero_Skinned", modifiers=[SimpleNamespace(type="ARMATURE")], parent=None)
    )
    assert HardenedOcclusionCuller.cull_interior_faces(arm_mod_obj, bm, evaluate_alpha=False) == {
        "culled_faces": 0,
        "culled_islands": 0,
        "used_gpu_subpixel": 0,
    }
    mock_gpu.assert_not_called()
    mock_bvh.FromBMesh.assert_not_called()

    # 2. Object parented directly to ARMATURE bypasses culling
    arm_parent_obj = cast(
        Any,
        SimpleNamespace(
            name="Helmet_Rigged",
            modifiers=[],
            parent=SimpleNamespace(type="ARMATURE"),
        ),
    )
    assert HardenedOcclusionCuller.cull_interior_faces(arm_parent_obj, bm, evaluate_alpha=False) == {
        "culled_faces": 0,
        "culled_islands": 0,
        "used_gpu_subpixel": 0,
    }
    mock_gpu.assert_not_called()

    # 3. Rigid EMPTY-parented mesh remains eligible for per-object GPU visibility culling
    mw = MagicMock()
    mw.to_scale.return_value = Vector((1.0, 1.0, 1.0))
    empty_parent_obj = cast(
        Any,
        SimpleNamespace(
            name="LandingDoor_Right",
            modifiers=[],
            parent=SimpleNamespace(type="EMPTY"),
            material_slots=[],
            matrix_world=mw,
        ),
    )
    mock_gpu.return_value = (np.array([20, 0], dtype=np.int64), 1024)
    res_door = HardenedOcclusionCuller.cull_interior_faces(empty_parent_obj, bm, evaluate_alpha=False)
    assert res_door == {"culled_faces": 1, "culled_islands": 1, "used_gpu_subpixel": 0}
    mock_gpu.assert_called_once()


def test_progressive_gpu_visibility_runs_per_tier_caps_delta_and_skips_redundant_slender():
    def _tier(screen: float, ratio: float) -> SimpleNamespace:
        return SimpleNamespace(
            screen_size_pct=screen,
            target_tris_pct=ratio,
            distance_m=10.0,
            actual_tris=0,
            actual_triangles=0,
            mat_slots_count=0,
            generated_obj=None,
            state="PENDING",
            target_tris=0,
            is_impostor=False,
        )

    def _mesh_obj(name: str, tris: int) -> MagicMock:
        mesh = MagicMock()
        mesh.loops = [0] * (tris * 3)
        mesh.polygons = [MagicMock(vertices=[0, 1, 2]) for _ in range(tris)]
        mesh.vertices = [MagicMock(co=Vector((0.0, 0.0, 0.0))), MagicMock(co=Vector((1.0, 1.0, 1.0)))]
        mesh.shape_keys = None
        obj = MagicMock()
        obj.name = name
        obj.type = "MESH"
        obj.data = mesh
        obj.bound_box = [(-1.0, -1.0, -1.0), (1.0, 1.0, 1.0)]
        obj.matrix_world = MagicMock()
        obj.matrix_world.__matmul__.side_effect = lambda v: v
        obj.material_slots = [MagicMock()]
        obj.vertex_groups = []
        obj.modifiers = []
        obj.parent = None
        return obj

    ctx = MagicMock()
    ctx.scene.unit_settings.scale_length = 1.0
    ctx.scene.render.resolution_x = 1920
    ctx.scene.render.resolution_y = 1080
    ctx.scene.camera.type = "CAMERA"
    ctx.scene.camera.data.angle = 1.0
    ctx.scene.camera.data.sensor_fit = "AUTO"

    fake_bmesh = MagicMock()
    fake_bmesh.new.return_value = MagicMock()

    props = cast(
        Any,
        SimpleNamespace(
            enable_slender_culling=True,
            tau_sse=0.20,
            enable_occlusion_culling=True,
            occlusion_lod_start=1,
            occlusion_ray_density=16,
            occlusion_evaluate_alpha=True,
            pin_uv_seams=True,
            pin_material_borders=True,
            preserve_silhouette=True,
            msfs_preserve_decals=True,
            purge_shape_keys=True,
            preserve_slot_indexing=False,
            enable_bone_pruning=False,
            max_bone_influences=4,
            enable_impostor_lod=False,
            impostor_replace_last_lod=True,
            lod_preset_budget_mode="PERCENTAGE",
            lods=[_tier(100.0, 100.0), _tier(50.0, 50.0), _tier(1.0, 15.0)],
            last_culled_slender_count=0,
            last_generated_base_tris=0,
            last_generated_final_tris=0,
            last_generated_reduction_pct=0.0,
            last_generated_tier_count=0,
        ),
    )

    lod0 = _mesh_obj("Fuselage", 100)
    lod1 = _mesh_obj("Fuselage_LOD1", 50)
    lod2 = _mesh_obj("Fuselage_LOD2", 15)
    lod0.copy.return_value = lod1
    lod0.data.copy.return_value = lod1.data
    lod1.copy.return_value = lod2
    lod1.data.copy.return_value = lod2.data

    # 1. Unified GPU pass runs on both LOD1 & LOD2 with capped delta_world and skips SlenderFeatureCuller
    with (
        patch.object(lg_mod, "bpy", MagicMock()),
        patch.object(lg_mod, "bmesh", fake_bmesh),
        patch.object(lod_setup_mod, "Vector", lambda b: Vector((b[0], b[1], b[2]))),
        patch.object(lg_mod.GPUOcclusionRenderer, "is_available", return_value=True),
        patch.object(
            lg_mod.CollectionCloneDAG,
            "wrap_loose_objects_into_root_collection",
            return_value=(MagicMock(), MagicMock()),
        ),
        patch.object(lg_mod.CollectionCloneDAG, "get_or_create_sibling_collection", return_value=MagicMock()),
        patch.object(lg_mod.CollectionCloneDAG, "clone_collection_hierarchy", return_value={"pivot": MagicMock()}),
        patch.object(lg_mod.MeshSanitizer, "sanitize_mesh_full", return_value={}),
        patch.object(
            lg_mod.HardenedOcclusionCuller,
            "cull_interior_faces",
            return_value={"culled_faces": 2, "culled_islands": 1, "used_gpu_subpixel": 1},
        ) as m_occ,
        patch.object(lg_mod.SlenderFeatureCuller, "cull_slender_features") as m_sl,
        patch.object(lg_mod.MeshDecimator, "execute_decimate_qem"),
        patch.object(lg_mod.MaterialOptimizer, "consolidate_micro_materials"),
        patch.object(lg_mod.NormalManager, "reproject_custom_split_normals"),
    ):
        ok, _ = lg_mod.generate_all_lods(ctx, props, [lod0], base_name="Fuselage", blend_data=MagicMock())
        assert ok is True
        assert m_occ.call_count == 2
        m_sl.assert_not_called()
        assert props.last_culled_slender_count == 2
        expected_cap = math.sqrt(3.0) * SlenderFeatureCuller.MAX_RELATIVE_CULL_FRACTION
        assert all((c.kwargs["delta_world"] or 0.0) <= expected_cap + 1e-6 for c in m_occ.call_args_list)

    # 2. When used_gpu_subpixel == 0 (e.g. clamped 1024px or rigged mesh guard), SlenderFeatureCuller runs
    with (
        patch.object(lg_mod, "bpy", MagicMock()),
        patch.object(lg_mod, "bmesh", fake_bmesh),
        patch.object(lod_setup_mod, "Vector", lambda b: Vector((b[0], b[1], b[2]))),
        patch.object(lg_mod.GPUOcclusionRenderer, "is_available", return_value=True),
        patch.object(
            lg_mod.CollectionCloneDAG,
            "wrap_loose_objects_into_root_collection",
            return_value=(MagicMock(), MagicMock()),
        ),
        patch.object(lg_mod.CollectionCloneDAG, "get_or_create_sibling_collection", return_value=MagicMock()),
        patch.object(lg_mod.CollectionCloneDAG, "clone_collection_hierarchy", return_value={"pivot": MagicMock()}),
        patch.object(lg_mod.MeshSanitizer, "sanitize_mesh_full", return_value={}),
        patch.object(
            lg_mod.HardenedOcclusionCuller,
            "cull_interior_faces",
            return_value={"culled_faces": 0, "culled_islands": 0, "used_gpu_subpixel": 0},
        ),
        patch.object(
            lg_mod.SlenderFeatureCuller, "cull_slender_features", return_value={"culled_islands": 1}
        ) as m_sl_fallback,
        patch.object(lg_mod.MeshDecimator, "execute_decimate_qem"),
        patch.object(lg_mod.MaterialOptimizer, "consolidate_micro_materials"),
        patch.object(lg_mod.NormalManager, "reproject_custom_split_normals"),
    ):
        ok_fb, _ = lg_mod.generate_all_lods(ctx, props, [lod0], base_name="Fuselage", blend_data=MagicMock())
        assert ok_fb is True
        assert m_sl_fallback.call_count == 2

    # 3. With enable_slender_culling=False on GPU, occlusion runs once at occlusion_lod_start with delta_world=None
    props.enable_slender_culling = False
    with (
        patch.object(lg_mod, "bpy", MagicMock()),
        patch.object(lg_mod, "bmesh", fake_bmesh),
        patch.object(lod_setup_mod, "Vector", lambda b: Vector((b[0], b[1], b[2]))),
        patch.object(lg_mod.GPUOcclusionRenderer, "is_available", return_value=True),
        patch.object(
            lg_mod.CollectionCloneDAG,
            "wrap_loose_objects_into_root_collection",
            return_value=(MagicMock(), MagicMock()),
        ),
        patch.object(lg_mod.CollectionCloneDAG, "get_or_create_sibling_collection", return_value=MagicMock()),
        patch.object(lg_mod.CollectionCloneDAG, "clone_collection_hierarchy", return_value={"pivot": MagicMock()}),
        patch.object(lg_mod.MeshSanitizer, "sanitize_mesh_full", return_value={}),
        patch.object(
            lg_mod.HardenedOcclusionCuller,
            "cull_interior_faces",
            return_value={"culled_faces": 1, "culled_islands": 1, "used_gpu_subpixel": 0},
        ) as m_occ_only,
        patch.object(lg_mod.MeshDecimator, "execute_decimate_qem"),
        patch.object(lg_mod.MaterialOptimizer, "consolidate_micro_materials"),
        patch.object(lg_mod.NormalManager, "reproject_custom_split_normals"),
    ):
        ok_once, _ = lg_mod.generate_all_lods(ctx, props, [lod0], base_name="Fuselage", blend_data=MagicMock())
        assert ok_once is True
        m_occ_only.assert_called_once()
        assert m_occ_only.call_args.kwargs["delta_world"] is None


def test_gpu_occlusion_input_validation_and_offscreen_cleanup_on_failure(monkeypatch):
    # 1. encode_face_ids_to_rgba range guards & accumulate validation guards
    for bad_ids in ([-1], [16_777_215]):
        with pytest.raises(ValueError, match="24-bit RGBA"):
            encode_face_ids_to_rgba(bad_ids)

    with pytest.raises(ValueError, match="multiple of 4"):
        accumulate_rgba_buffer_face_hits(np.zeros(5, dtype=np.uint8), max_face_index=1)
    with pytest.raises(ValueError, match="Provided counts buffer"):
        accumulate_rgba_buffer_face_hits(
            np.zeros(8, dtype=np.uint8), max_face_index=1, counts=np.zeros(99, dtype=np.int64)
        )
    with pytest.raises(ValueError, match="Provided counts buffer"):
        accumulate_rgba_buffer_face_hits(
            np.zeros(8, dtype=np.uint8), max_face_index=1, counts=cast(Any, np.zeros(2, dtype=np.int32))
        )
    with pytest.raises(ValueError, match="must be finite"):
        build_ortho_look_at_arrays((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), float("inf"))

    # 2. _build_triangle_arrays skips invalid faces and splits loop triangles accurately
    f_invalid = MagicMock(index=0, is_valid=False, material_index=0)
    f_quad = MagicMock(index=1, is_valid=True, material_index=0)
    v = [MagicMock(co=c) for c in ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0))]
    bm_tris = MagicMock()
    bm_tris.calc_loop_triangles.return_value = [
        (
            SimpleNamespace(vert=v[0], face=f_invalid),
            SimpleNamespace(vert=v[1], face=f_invalid),
            SimpleNamespace(vert=v[2], face=f_invalid),
        ),
        (
            SimpleNamespace(vert=v[0], face=f_quad),
            SimpleNamespace(vert=v[1], face=f_quad),
            SimpleNamespace(vert=v[2], face=f_quad),
        ),
        (
            SimpleNamespace(vert=v[0], face=f_quad),
            SimpleNamespace(vert=v[2], face=f_quad),
            SimpleNamespace(vert=v[3], face=f_quad),
        ),
    ]
    op_pts, op_col, tr_pts, tr_col = GPUOcclusionRenderer._build_triangle_arrays(bm_tris, {0: False})
    assert len(op_pts) == 6
    assert len(op_col) == 6
    assert tr_pts == []
    assert tr_col == []

    # 3. Sparse face index > 16_777_214 returns None before allocating GPUOffScreen
    f_huge = MagicMock(index=16_777_215, is_valid=True, material_index=0)
    bm_huge = MagicMock(faces=_BMSeq([f_huge]))
    gpu_unused = MagicMock()
    monkeypatch.setattr("core.gpu_occlusion.bpy", SimpleNamespace(app=SimpleNamespace(background=False)))
    monkeypatch.setattr("core.gpu_occlusion.bmesh", MagicMock())
    monkeypatch.setattr("core.gpu_occlusion.Matrix", lambda rows: rows)
    monkeypatch.setattr("core.gpu_occlusion.gpu", gpu_unused)
    monkeypatch.setattr("core.gpu_occlusion.batch_for_shader", MagicMock())
    assert GPUOcclusionRenderer.render_visible_face_counts(bm_huge, (0.0, 0.0, 0.0), 1.0, {}) is None
    gpu_unused.types.GPUOffScreen.assert_not_called()

    # 4. offscreen.free() & matrix pop() run even when draw() AND depth_test_set("NONE") fail
    f_ok = MagicMock(index=0, is_valid=True, material_index=0, verts=v[:3])
    bm_ok = MagicMock(faces=_BMSeq([f_ok]))
    _attach_loop_tris(bm_ok, [f_ok])
    offscreen_bad = MagicMock()
    batch_bad = MagicMock()
    batch_bad.draw.side_effect = RuntimeError("draw failed")
    gpu_bad = MagicMock()
    gpu_bad.types.GPUOffScreen.return_value = offscreen_bad
    gpu_bad.state.depth_test_set.side_effect = [None, RuntimeError("reset failed")]
    monkeypatch.setattr("core.gpu_occlusion.gpu", gpu_bad)
    monkeypatch.setattr("core.gpu_occlusion.batch_for_shader", MagicMock(return_value=batch_bad))
    with pytest.raises(RuntimeError, match="reset failed"):
        GPUOcclusionRenderer.render_visible_face_counts(bm_ok, (0.0, 0.0, 0.0), 1.0, {}, num_views=12, resolution=0)
    offscreen_bad.unbind.assert_called_once()
    offscreen_bad.free.assert_called_once()
    gpu_bad.matrix.pop_projection.assert_called_once()
    gpu_bad.matrix.pop.assert_called_once()
