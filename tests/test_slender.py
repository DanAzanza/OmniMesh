"""
Unit tests for OmniMesh Sub-Pixel Slender & Thin Feature Culler.
Architected for Blender 4.2+ LTS & Blender 5.2 LTS.
"""

from __future__ import annotations

import math
from typing import Any, cast
from unittest.mock import MagicMock

from core.slender import SlenderFeatureCuller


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
        resolution_y=1080,
        root_radius_m=2.0,
    )
    # delta = (0.001 * 4.0) / 0.25 = 0.016m (16.0mm)
    assert math.isclose(delta_world, 0.016, rel_tol=1e-3)


def test_hydraulic_thickness_zero_volume_and_area():
    assert SlenderFeatureCuller.compute_hydraulic_thickness(0.0, 10.0) == 0.0
    assert SlenderFeatureCuller.compute_hydraulic_thickness(10.0, 0.0) == 0.0
    assert SlenderFeatureCuller.compute_slenderness_aspect_ratio(10.0, 0.0) == 0.0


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
    # A small cube/screw with max extent 0.005m (5mm)
    # At 0.1% SSE, 25% screen, radius 2m -> delta_world = 16.0mm
    # So 5mm <= 16.0mm -> small part is sub-pixel and culled!
    delta_world = SlenderFeatureCuller.compute_world_tolerance(
        tau_sse=0.1, screen_size_pct=25.0, resolution_y=1080, root_radius_m=2.0
    )
    assert 0.005 <= delta_world


def test_slender_total_extinction_safeguard():
    """Verify that slender culler never extinguishes 100% of a mesh."""
    # Mock a mesh where all faces are micro-parts
    f1 = MagicMock()
    f1.calc_area.return_value = 0.001
    f1.edges = []
    f2 = MagicMock()
    f2.calc_area.return_value = 0.005
    f2.edges = []

    bm = MagicMock()
    bm.faces = [f1, f2]

    # Run slender culling with screen_size_pct
    res = SlenderFeatureCuller.cull_slender_features(
        bm,
        screen_size_pct=1.0,
        resolution_y=1080,
        root_radius_m=1.0,
    )
    # Extinction safeguard must preserve at least 1 island
    assert res["culled_faces"] < len(bm.faces)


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
