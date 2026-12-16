"""
Unit tests for OmniMesh Sub-Pixel Slender & Thin Feature Culler.
Architected for Blender 4.2+ LTS & Blender 5.2 LTS.
"""

from __future__ import annotations

import math
from typing import Any, cast
from unittest.mock import MagicMock, patch

import pytest

from core.exceptions import TopologyError
from core.slender import SlenderFeatureCuller


class _BMSeq(list):
    def ensure_lookup_table(self) -> None:
        pass

    def index_update(self) -> None:
        pass


def test_hydraulic_thickness_straight_cylinder():
    # Cylinder: radius R = 0.005m (diameter 10mm), length L = 2.0m
    radius = 0.005
    length = 2.0
    volume = math.pi * (radius**2) * length
    area = (2.0 * math.pi * radius * length) + (2.0 * math.pi * (radius**2))

    t_hydro = SlenderFeatureCuller.compute_hydraulic_thickness(volume, area)
    # 4V / A should match diameter (0.010m) within 0.5%
    expected_diameter = 2.0 * radius
    assert math.isclose(t_hydro, expected_diameter, rel_tol=0.01)

    ar = SlenderFeatureCuller.compute_slenderness_aspect_ratio(area, volume)
    expected_ar = length / expected_diameter  # 2.0 / 0.010 = 200
    assert ar >= expected_ar * 0.75


def test_hydraulic_thickness_catenary_cable():
    # Sagging cable: radius R = 0.004m (diameter 8mm), geodesic length L = 10.0m
    radius = 0.004
    length = 10.0
    volume = math.pi * (radius**2) * length
    area = 2.0 * math.pi * radius * length

    t_hydro = SlenderFeatureCuller.compute_hydraulic_thickness(volume, area)
    expected_diameter = 2.0 * radius
    assert math.isclose(t_hydro, expected_diameter, rel_tol=0.001)

    ar = SlenderFeatureCuller.compute_slenderness_aspect_ratio(area, volume)
    # L / D = 10.0 / 0.008 = 1250
    assert ar > 1000.0


def test_screen_projected_thickness():
    # 10mm cable at 10% screen coverage on a 1080p display with root radius 5m
    thickness_m = 0.010  # 10mm
    screen_size_pct = 10.0  # 10%
    resolution_y = 1080
    root_radius_m = 5.0

    w_proj = SlenderFeatureCuller.compute_screen_projected_thickness(
        thickness_m=thickness_m,
        screen_size_pct=screen_size_pct,
        resolution_y=resolution_y,
        root_radius_m=root_radius_m,
    )
    # w_proj = 0.010 * (0.10 * 1080 / 10.0) = 0.108 px
    assert math.isclose(w_proj, 0.108, rel_tol=1e-3)
    assert w_proj < 1.0  # Sub-pixel aliasing hazard!


def test_world_tolerance_calculation():
    # tau_sse 0.1% of viewport height, screen_size_pct 25%, radius 2m
    delta_world = SlenderFeatureCuller.compute_world_tolerance(
        tau_sse=0.1,
        screen_size_pct=25.0,
        root_radius_m=2.0,
    )
    # delta = (0.001 * 4.0) / 0.25 = 0.016m (16.0mm)
    assert math.isclose(delta_world, 0.016, rel_tol=1e-3)

    # Non-finite guards MUST run BEFORE clamping so NaN never clamps to finite value
    assert SlenderFeatureCuller.compute_world_tolerance(float("nan"), 25.0, 2.0) == 0.0
    assert SlenderFeatureCuller.compute_world_tolerance(0.1, float("nan"), 2.0) == 0.0
    assert SlenderFeatureCuller.compute_world_tolerance(0.1, 25.0, float("inf")) == 0.0
    assert SlenderFeatureCuller.compute_world_tolerance(0.1, 25.0, 1e-9) == 0.0


def test_hydraulic_thickness_zero_volume_and_area():
    assert SlenderFeatureCuller.compute_hydraulic_thickness(0.0, 10.0) == 0.0
    assert SlenderFeatureCuller.compute_hydraulic_thickness(10.0, 0.0) == 0.0
    assert SlenderFeatureCuller.compute_hydraulic_thickness(float("nan"), 10.0) == 0.0
    assert SlenderFeatureCuller.compute_slenderness_aspect_ratio(10.0, 0.0) == 0.0
    assert SlenderFeatureCuller.compute_slenderness_aspect_ratio(0.0, 1.0) == 0.0
    assert SlenderFeatureCuller.compute_slenderness_aspect_ratio(float("nan"), 1.0) == 0.0
    assert math.isclose(SlenderFeatureCuller.compute_slenderness_aspect_ratio(20.0, 5.0, max_dim=4.0), 4.0)
    assert SlenderFeatureCuller.compute_screen_projected_thickness(0.01, 10.0, 0, 5.0) == 0.0
    assert SlenderFeatureCuller.compute_screen_projected_thickness(float("nan"), 10.0, 1080, 5.0) == 0.0
    assert SlenderFeatureCuller.compute_screen_projected_thickness(0.01, 10.0, 1080, 1e-9) == 999.0


def test_analyze_island_geometry_empty():
    res = SlenderFeatureCuller.analyze_island_geometry([])
    assert res["thickness"] == 0.0
    assert res["aspect_ratio"] == 0.0


def test_cull_slender_features_null_and_empty():
    res1 = SlenderFeatureCuller.cull_slender_features(None, screen_size_pct=50.0)
    assert res1 == {"culled_islands": 0, "culled_faces": 0}

    mock_bm = MagicMock()
    mock_bm.faces = []
    res2 = SlenderFeatureCuller.cull_slender_features(mock_bm, screen_size_pct=50.0)
    assert res2 == {"culled_islands": 0, "culled_faces": 0}


def test_small_compact_island_culling():
    """Verify a sub-pixel compact 5mm micro-part is actually culled while main body survives."""
    main_box = _make_mock_island(
        [(0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0), (0, 0, 2), (2, 0, 2), (2, 2, 2), (0, 2, 2)],
        [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)],
    )
    s = 0.005
    micro_box = _make_mock_island(
        [(5, 0, 0), (5 + s, 0, 0), (5 + s, s, 0), (5, s, 0), (5, 0, s), (5 + s, 0, s), (5 + s, s, s), (5, s, s)],
        [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)],
    )
    bm = MagicMock()
    bm.faces = _BMSeq(main_box + micro_box)
    mock_bm = MagicMock()
    with (
        patch("core.slender.bmesh", mock_bm),
        patch("core.sanitizer.MeshSanitizer.execute_tier0_pure_hygiene"),
    ):
        res = SlenderFeatureCuller.cull_slender_features(bm, screen_size_pct=25.0, root_radius_m=2.0, tau_sse=0.1)
    assert res == {"culled_islands": 1, "culled_faces": 6}
    deleted = mock_bm.ops.delete.call_args.kwargs["geom"]
    assert set(deleted) == set(micro_box)


def test_slender_total_extinction_safeguard():
    """Verify slender culler rescues the world-largest island when all islands would be culled."""
    small_part = _make_mock_island([(0, 0, 0), (0.002, 0, 0), (0.002, 0.002, 0), (0, 0.002, 0)], [(0, 1, 2, 3)])
    bigger_part = _make_mock_island([(1, 0, 0), (1.005, 0, 0), (1.005, 0.005, 0), (1, 0.005, 0)], [(0, 1, 2, 3)])

    bm = MagicMock()
    bm.faces = _BMSeq(small_part + bigger_part)
    mock_bm = MagicMock()
    with (
        patch("core.slender.bmesh", mock_bm),
        patch("core.sanitizer.MeshSanitizer.execute_tier0_pure_hygiene"),
    ):
        res = SlenderFeatureCuller.cull_slender_features(bm, screen_size_pct=1.0, root_radius_m=1.0, tau_sse=0.08)

    assert res == {"culled_islands": 1, "culled_faces": 1}
    assert mock_bm.ops.delete.call_args.kwargs["geom"] == small_part


def test_rotated_ribbon_and_error_guards():
    """Verify 45-degree rotated thin ribbon detects true width and delete errors raise TopologyError."""
    # 2.0m x 0.01m ribbon rotated 45 deg in XY: world AABB mid_dim is ~1.42m, true ribbon width is ~0.01m
    c = math.cos(math.pi / 4.0)
    s = math.sin(math.pi / 4.0)
    raw = [(0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (2.0, 0.01, 0.0), (0.0, 0.01, 0.0)]
    rot = [(x * c - y * s, x * s + y * c, z) for x, y, z in raw]
    rot_ribbon = _make_mock_island(rot, [(0, 1, 2, 3)])
    res = SlenderFeatureCuller.analyze_island_geometry(rot_ribbon)
    assert res["thickness"] < 0.02
    assert res["aspect_ratio"] > 50.0

    # Zero delta / bmesh=None return empty cleanly; delete RuntimeError wraps into TopologyError
    f1 = _make_mock_island([(0, 0, 0), (0.002, 0, 0), (0.002, 0.002, 0), (0, 0.002, 0)], [(0, 1, 2, 3)])
    f2 = _make_mock_island([(1, 0, 0), (2, 0, 0), (2, 1, 0), (1, 1, 0)], [(0, 1, 2, 3)])
    bm = MagicMock()
    bm.faces = _BMSeq(f1 + f2)
    with patch("core.slender.bmesh", None):
        assert SlenderFeatureCuller.cull_slender_features(bm, screen_size_pct=1.0, root_radius_m=1.0) == {
            "culled_islands": 0,
            "culled_faces": 0,
        }
    with patch("core.slender.bmesh", MagicMock()):
        assert SlenderFeatureCuller.cull_slender_features(bm, screen_size_pct=1.0, root_radius_m=0.0) == {
            "culled_islands": 0,
            "culled_faces": 0,
        }
    err_bm_mod = MagicMock()
    err_bm_mod.ops.delete.side_effect = RuntimeError("delete failed")
    with (
        patch("core.slender.bmesh", err_bm_mod),
        pytest.raises(TopologyError, match="Failed deleting slender geometry islands"),
    ):
        SlenderFeatureCuller.cull_slender_features(bm, screen_size_pct=1.0, root_radius_m=1.0)


def test_analyze_island_geometry_world_matrix_scaling():
    """Verify analyze_island_geometry evaluates dimensions, area, and volume in world space when world_matrix is given."""

    class _ScaleMatrix:
        def __init__(self, sx: float, sy: float, sz: float) -> None:
            self.scale = (sx, sy, sz)

        def __matmul__(self, vec: tuple[float, float, float]) -> tuple[float, float, float]:
            return (vec[0] * self.scale[0], vec[1] * self.scale[1], vec[2] * self.scale[2])

    # Unit-cube-like closed box (8 verts, 6 quad faces) with local extents 1.0 x 1.0 x 1.0
    coords = [
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (1.0, 1.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (1.0, 0.0, 1.0),
        (1.0, 1.0, 1.0),
        (0.0, 1.0, 1.0),
    ]
    verts = [MagicMock(co=c) for c in coords]
    face_defs = [
        (0, 3, 2, 1),
        (4, 5, 6, 7),
        (0, 1, 5, 4),
        (1, 2, 6, 5),
        (2, 3, 7, 6),
        (3, 0, 4, 7),
    ]
    faces = []
    for idxs in face_defs:
        f = MagicMock()
        f.verts = [verts[i] for i in idxs]
        f.edges = []
        f.calc_area.return_value = 1.0
        faces.append(f)

    # Edge mocks so topology check sees 2 neighbors per edge (watertight)
    edge_map: dict[tuple[int, int], MagicMock] = {}
    for fi, idxs in enumerate(face_defs):
        f_edges = []
        for k in range(4):
            a, b = idxs[k], idxs[(k + 1) % 4]
            key = (min(a, b), max(a, b))
            if key not in edge_map:
                e = MagicMock()
                e.link_faces = []
                edge_map[key] = e
            edge_map[key].link_faces.append(faces[fi])
            f_edges.append(edge_map[key])
        faces[fi].edges = f_edges

    small_res = SlenderFeatureCuller.analyze_island_geometry(
        faces, world_matrix=cast(Any, _ScaleMatrix(0.01, 0.01, 0.01))
    )
    large_res = SlenderFeatureCuller.analyze_island_geometry(
        faces, world_matrix=cast(Any, _ScaleMatrix(10.0, 10.0, 10.0))
    )

    assert math.isclose(small_res["max_dim"], 0.01, rel_tol=1e-5)
    assert math.isclose(large_res["max_dim"], 10.0, rel_tol=1e-5)
    assert math.isclose(small_res["area"], 6.0 * (0.01**2), rel_tol=1e-4)
    assert math.isclose(large_res["area"], 6.0 * (10.0**2), rel_tol=1e-4)
    assert math.isclose(large_res["volume"], 1000.0, rel_tol=1e-4)


def _make_mock_island(coords: list[tuple[float, float, float]], face_defs: list[tuple[int, ...]]) -> list[MagicMock]:
    """Build a connected mock BMFace island with realistic vertices, edges, and areas."""
    verts = [MagicMock(co=c) for c in coords]
    faces: list[MagicMock] = []
    edge_map: dict[tuple[int, int], MagicMock] = {}

    for idxs in face_defs:
        f = MagicMock()
        f.verts = [verts[i] for i in idxs]
        f.edges = []
        p0 = coords[idxs[0]]
        area = 0.0
        for i in range(1, len(idxs) - 1):
            p1, p2 = coords[idxs[i]], coords[idxs[i + 1]]
            ax = (p1[1] - p0[1]) * (p2[2] - p0[2]) - (p1[2] - p0[2]) * (p2[1] - p0[1])
            ay = (p1[2] - p0[2]) * (p2[0] - p0[0]) - (p1[0] - p0[0]) * (p2[2] - p0[2])
            az = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])
            area += 0.5 * math.sqrt(ax * ax + ay * ay + az * az)
        f.calc_area.return_value = area
        faces.append(f)

    for fi, idxs in enumerate(face_defs):
        f_edges = []
        for k in range(len(idxs)):
            a, b = idxs[k], idxs[(k + 1) % len(idxs)]
            key = (min(a, b), max(a, b))
            if key not in edge_map:
                e = MagicMock()
                e.verts = [verts[a], verts[b]]
                e.link_faces = []
                e.calc_length.return_value = math.dist(coords[a], coords[b])
                edge_map[key] = e
            edge_map[key].link_faces.append(faces[fi])
            f_edges.append(edge_map[key])
        faces[fi].edges = f_edges

    return faces


def test_flat_sheet_preserved_while_thin_ribbon_and_open_tube_culled():
    """Verify Case 3 preserves large flat single-sided panels while culling thin ribbons and open tubes."""
    # 1. Large flat single-sided quad (2.0m x 1.0m x 0.0m) -> mid_dim = 1.0, AR = 2.0 (must NOT cull)
    flat_quad = _make_mock_island(
        [(0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (2.0, 1.0, 0.0), (0.0, 1.0, 0.0)],
        [(0, 1, 2, 3)],
    )
    quad_res = SlenderFeatureCuller.analyze_island_geometry(flat_quad)
    assert math.isclose(quad_res["thickness"], 1.0, rel_tol=1e-5)
    assert math.isclose(quad_res["aspect_ratio"], 2.0, rel_tol=1e-5)

    # 2. Thin flat single-sided ribbon (2.0m x 0.01m x 0.0m) -> mid_dim = 0.01, AR = 200.0 (MUST cull)
    thin_ribbon = _make_mock_island(
        [(0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (2.0, 0.01, 0.0), (0.0, 0.01, 0.0)],
        [(0, 1, 2, 3)],
    )
    ribbon_res = SlenderFeatureCuller.analyze_island_geometry(thin_ribbon)
    assert math.isclose(ribbon_res["thickness"], 0.01, rel_tol=1e-5)
    assert math.isclose(ribbon_res["aspect_ratio"], 200.0, rel_tol=1e-5)

    # 3. Thin open-ended 8-sided tube (radius=0.005m, length=2.0m, uncapped) -> diameter ~= 0.01 (MUST cull)
    sides = 8
    radius = 0.005
    tube_coords = []
    for z in (0.0, 2.0):
        for s in range(sides):
            ang = 2.0 * math.pi * s / sides
            tube_coords.append((radius * math.cos(ang), radius * math.sin(ang), z))
    tube_faces = [(s, (s + 1) % sides, sides + ((s + 1) % sides), sides + s) for s in range(sides)]
    open_tube = _make_mock_island(tube_coords, tube_faces)
    tube_res = SlenderFeatureCuller.analyze_island_geometry(open_tube)
    assert math.isclose(tube_res["thickness"], 0.01, rel_tol=0.05)
    assert tube_res["aspect_ratio"] > 150.0

    # 4. Degenerate zero-width line triangle (2.0m x 0.0m x 0.0m) -> thickness = 0.0, AR = 0.0
    degenerate_island = _make_mock_island(
        [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0)],
        [(0, 1, 2)],
    )
    deg_res = SlenderFeatureCuller.analyze_island_geometry(degenerate_island)
    assert deg_res["thickness"] == 0.0
    assert deg_res["aspect_ratio"] == 0.0

    # 5. End-to-end cull check with all 3 non-degenerate islands in one BMesh
    bm = MagicMock()
    bm.faces = _BMSeq(flat_quad + thin_ribbon + open_tube)
    mock_bmesh_mod = MagicMock()

    with (
        patch("core.slender.bmesh", mock_bmesh_mod),
        patch("core.sanitizer.MeshSanitizer.execute_tier0_pure_hygiene"),
    ):
        res = SlenderFeatureCuller.cull_slender_features(
            bm,
            screen_size_pct=10.0,
            root_radius_m=5.0,
            tau_sse=0.5,
        )

    assert res["culled_islands"] == 2
    deleted_geom = mock_bmesh_mod.ops.delete.call_args.kwargs["geom"]
    assert flat_quad[0] not in deleted_geom
    assert all(f in deleted_geom for f in thin_ribbon)
    assert all(f in deleted_geom for f in open_tube)


def test_watertight_glass_sheet_preserved_while_closed_wire_culled():
    """Verify watertight 2D thin plates (windshields) are preserved while closed 1D wires are culled."""
    # Closed 2D solidified glass sheet: 1.5m x 0.8m x 0.004m (t_hydro ~= 0.008m, t_area ~= 0.51m)
    gx, gy, gz = 1.5, 0.8, 0.004
    box_coords = [
        (0.0, 0.0, 0.0),
        (gx, 0.0, 0.0),
        (gx, gy, 0.0),
        (0.0, gy, 0.0),
        (0.0, 0.0, gz),
        (gx, 0.0, gz),
        (gx, gy, gz),
        (0.0, gy, gz),
    ]
    box_faces = [
        (0, 3, 2, 1),
        (4, 5, 6, 7),
        (0, 1, 5, 4),
        (1, 2, 6, 5),
        (2, 3, 7, 6),
        (3, 0, 4, 7),
    ]
    glass_sheet = _make_mock_island(box_coords, box_faces)
    glass_res = SlenderFeatureCuller.analyze_island_geometry(glass_sheet)
    assert glass_res["thickness"] > 0.3
    assert glass_res["aspect_ratio"] < SlenderFeatureCuller.MIN_ASPECT_RATIO

    # Closed 1D thin bar/wire: 2.0m x 0.008m x 0.008m (t_eff ~= 0.01m, AR ~= 200)
    wx, wy, wz = 2.0, 0.008, 0.008
    wire_coords = [
        (0.0, 0.0, 0.0),
        (wx, 0.0, 0.0),
        (wx, wy, 0.0),
        (0.0, wy, 0.0),
        (0.0, 0.0, wz),
        (wx, 0.0, wz),
        (wx, wy, wz),
        (0.0, wy, wz),
    ]
    closed_wire = _make_mock_island(wire_coords, box_faces)
    wire_res = SlenderFeatureCuller.analyze_island_geometry(closed_wire)
    assert wire_res["thickness"] < 0.02
    assert wire_res["aspect_ratio"] >= 100.0

    bm = MagicMock()
    bm.faces = _BMSeq(glass_sheet + closed_wire)
    mock_bmesh_mod = MagicMock()
    with (
        patch("core.slender.bmesh", mock_bmesh_mod),
        patch("core.sanitizer.MeshSanitizer.execute_tier0_pure_hygiene"),
    ):
        res = SlenderFeatureCuller.cull_slender_features(
            bm,
            screen_size_pct=10.0,
            root_radius_m=5.0,
            tau_sse=0.5,
        )

    assert res["culled_islands"] == 1
    deleted = mock_bmesh_mod.ops.delete.call_args.kwargs["geom"]
    assert all(f in deleted for f in closed_wire)
    assert all(f not in deleted for f in glass_sheet)


def test_pinhole_body_panel_and_far_lod_structural_parts_preserved():
    """Verify pinholes in large panels do not trigger Case 2 and far LODs cap delta_world at 3% of radius."""
    # 1. Large panel (1.5m x 1.0m) with a 2-edge tiny pinhole (omitted top cap face leaving 1 open tri cutout)
    # Build two stacked faces with an internal tiny slit so total_area ~= 3.0 m2 and boundary perimeter ~= 0.04 m
    pinhole_panel = _make_mock_island(
        [
            (0.0, 0.0, 0.0),
            (1.5, 0.0, 0.0),
            (1.5, 1.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.75, 0.5, 0.01),
            (0.76, 0.5, 0.01),
        ],
        [
            (0, 1, 2, 3),
            (0, 1, 4),
            (1, 2, 4),
            (2, 3, 5),
            (3, 0, 5),
        ],
    )
    panel_res = SlenderFeatureCuller.analyze_island_geometry(pinhole_panel)
    assert panel_res["thickness"] > 0.3
    assert panel_res["aspect_ratio"] < SlenderFeatureCuller.MIN_ASPECT_RATIO

    # 2. Structural side skirt (2.0m x 0.12m x 0.12m) at extreme far screen 1.56% (radius 2.75m -> cap ~0.0825m)
    sx, sy, sz = 2.0, 0.12, 0.12
    box_faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    skirt_coords = [
        (0.0, 0.0, 0.0),
        (sx, 0.0, 0.0),
        (sx, sy, 0.0),
        (0.0, sy, 0.0),
        (0.0, 0.0, sz),
        (sx, 0.0, sz),
        (sx, sy, sz),
        (0.0, sy, sz),
    ]
    side_skirt = _make_mock_island(skirt_coords, box_faces)

    # Thin trim wire (2.0m x 0.01m x 0.01m) IS below 0.0825m cap and MUST still be culled
    wx, wy, wz = 2.0, 0.01, 0.01
    wire_coords = [
        (0.0, 0.0, 0.0),
        (wx, 0.0, 0.0),
        (wx, wy, 0.0),
        (0.0, wy, 0.0),
        (0.0, 0.0, wz),
        (wx, 0.0, wz),
        (wx, wy, wz),
        (0.0, wy, wz),
    ]
    thin_wire = _make_mock_island(wire_coords, box_faces)

    bm = MagicMock()
    bm.faces = _BMSeq(side_skirt + thin_wire)
    mock_bmesh_mod = MagicMock()
    with (
        patch("core.slender.bmesh", mock_bmesh_mod),
        patch("core.sanitizer.MeshSanitizer.execute_tier0_pure_hygiene"),
    ):
        res = SlenderFeatureCuller.cull_slender_features(
            bm,
            screen_size_pct=1.56,
            root_radius_m=2.75,
            tau_sse=0.08,
        )

    assert res["culled_islands"] == 1
    deleted = mock_bmesh_mod.ops.delete.call_args.kwargs["geom"]
    assert all(f in deleted for f in thin_wire)
    assert all(f not in deleted for f in side_skirt)


def test_cull_slender_features_single_island_early_exit():
    """Single-island meshes always survive extinction safeguard and must skip analyze_island_geometry."""
    f1 = MagicMock(edges=[])
    f2 = MagicMock(edges=[])
    e_shared = MagicMock(link_faces=[f1, f2])
    f1.edges = [e_shared]
    f2.edges = [e_shared]

    bm = MagicMock()
    bm.faces = [f1, f2]

    with patch.object(SlenderFeatureCuller, "analyze_island_geometry") as m_analyze:
        res = SlenderFeatureCuller.cull_slender_features(bm, screen_size_pct=1.0, root_radius_m=1.0)
    assert res == {"culled_islands": 0, "culled_faces": 0}
    m_analyze.assert_not_called()
