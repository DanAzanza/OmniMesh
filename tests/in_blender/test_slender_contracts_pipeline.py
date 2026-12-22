"""In-Blender Integration Tests for SlenderFeatureCuller on Real BMesh Geometry.

Exercises hydraulic thickness, aspect ratios, world-matrix evaluation, compact micro-island
culling, total-extinction safeguards, flat panels vs thin ribbons vs open tubes,
watertight glass sheets vs 1D wires, pinhole panels, and far-LOD radius capping.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING
import unittest

if TYPE_CHECKING:
    import bmesh
    from mathutils import Matrix
else:
    try:
        import bmesh
        from mathutils import Matrix
    except ImportError:
        bmesh = None
        Matrix = None

try:
    from core.slender import SlenderFeatureCuller
except (ImportError, ValueError):
    from ...core.slender import SlenderFeatureCuller


def _add_island(
    bm: bmesh.types.BMesh,
    coords: list[tuple[float, float, float]],
    face_defs: list[tuple[int, ...]],
) -> list[bmesh.types.BMFace]:
    verts = [bm.verts.new(c) for c in coords]
    faces = [bm.faces.new([verts[i] for i in idxs]) for idxs in face_defs]
    bm.normal_update()
    return faces


def _box_faces() -> list[tuple[int, ...]]:
    return [
        (0, 3, 2, 1),
        (4, 5, 6, 7),
        (0, 1, 5, 4),
        (1, 2, 6, 5),
        (2, 3, 7, 6),
        (3, 0, 4, 7),
    ]


def _box_coords(dx: float, dy: float, dz: float, ox: float = 0.0) -> list[tuple[float, float, float]]:
    return [
        (ox, 0.0, 0.0),
        (ox + dx, 0.0, 0.0),
        (ox + dx, dy, 0.0),
        (ox, dy, 0.0),
        (ox, 0.0, dz),
        (ox + dx, 0.0, dz),
        (ox + dx, dy, dz),
        (ox, dy, dz),
    ]


class TestSlenderContractsPipeline(unittest.TestCase):
    """Real BMesh geometry verification for sub-pixel slender & micro-island culling."""

    def test_slender_compact_micro_island_extinction_guard_and_single_island(self) -> None:
        """Culls 5mm micro cube, protects largest island on extinction, and skips single-island meshes."""
        if bmesh is None:
            return

        bm = bmesh.new()
        try:
            _add_island(bm, _box_coords(2.0, 2.0, 2.0, ox=0.0), _box_faces())
            _add_island(bm, _box_coords(0.005, 0.005, 0.005, ox=5.0), _box_faces())
            res = SlenderFeatureCuller.cull_slender_features(bm, screen_size_pct=25.0, root_radius_m=2.0, tau_sse=0.1)
            self.assertEqual(res, {"culled_islands": 1, "culled_faces": 6})
            self.assertEqual(len(bm.faces), 6)
            xs = [v.co.x for v in bm.verts]
            self.assertGreater(max(xs) - min(xs), 1.5)
        finally:
            bm.free()

        # Total-extinction safeguard rescues larger island
        bm_ext = bmesh.new()
        try:
            _add_island(
                bm_ext, [(0.0, 0.0, 0.0), (0.002, 0.0, 0.0), (0.002, 0.002, 0.0), (0.0, 0.002, 0.0)], [(0, 1, 2, 3)]
            )
            _add_island(
                bm_ext, [(1.0, 0.0, 0.0), (1.005, 0.0, 0.0), (1.005, 0.005, 0.0), (1.0, 0.005, 0.0)], [(0, 1, 2, 3)]
            )
            res_ext = SlenderFeatureCuller.cull_slender_features(
                bm_ext, screen_size_pct=1.0, root_radius_m=1.0, tau_sse=0.08
            )
            self.assertEqual(res_ext, {"culled_islands": 1, "culled_faces": 1})
            self.assertEqual(len(bm_ext.faces), 1)
            self.assertGreater(bm_ext.faces[0].verts[0].co.x, 0.5)
        finally:
            bm_ext.free()

        # Single-island early exit
        bm_one = bmesh.new()
        try:
            _add_island(bm_one, _box_coords(0.002, 0.002, 0.002), _box_faces())
            self.assertEqual(
                SlenderFeatureCuller.cull_slender_features(bm_one, screen_size_pct=1.0, root_radius_m=1.0),
                {"culled_islands": 0, "culled_faces": 0},
            )
            self.assertEqual(len(bm_one.faces), 6)
        finally:
            bm_one.free()

    def test_slender_world_matrix_flat_sheet_ribbon_open_tube_and_rotated_ribbon(self) -> None:
        """Evaluates world_matrix scaling, rotated thin ribbons, open tubes, and preserves flat panels."""
        if bmesh is None or Matrix is None:
            return

        bm_scale = bmesh.new()
        try:
            cube_faces = _add_island(bm_scale, _box_coords(1.0, 1.0, 1.0), _box_faces())
            small_res = SlenderFeatureCuller.analyze_island_geometry(cube_faces, world_matrix=Matrix.Scale(0.01, 4))
            large_res = SlenderFeatureCuller.analyze_island_geometry(cube_faces, world_matrix=Matrix.Scale(10.0, 4))
            self.assertAlmostEqual(small_res["max_dim"], 0.01, places=5)
            self.assertAlmostEqual(large_res["max_dim"], 10.0, places=3)
            self.assertAlmostEqual(small_res["area"], 6.0 * (0.01**2), places=6)
            self.assertAlmostEqual(large_res["area"], 600.0, places=2)
            self.assertAlmostEqual(large_res["volume"], 1000.0, places=1)
        finally:
            bm_scale.free()

        # 45-degree rotated ribbon & degenerate triangle
        bm_rot = bmesh.new()
        try:
            c = math.cos(math.pi / 4.0)
            s = math.sin(math.pi / 4.0)
            raw = [(0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (2.0, 0.01, 0.0), (0.0, 0.01, 0.0)]
            rot = [(x * c - y * s, x * s + y * c, z) for x, y, z in raw]
            rot_faces = _add_island(bm_rot, rot, [(0, 1, 2, 3)])
            rot_res = SlenderFeatureCuller.analyze_island_geometry(rot_faces)
            self.assertLess(rot_res["thickness"], 0.02)
            self.assertGreater(rot_res["aspect_ratio"], 50.0)

            deg_faces = _add_island(bm_rot, [(0.0, 0.0, 2.0), (1.0, 0.0, 2.0), (2.0, 0.0, 2.0)], [(0, 1, 2)])
            deg_res = SlenderFeatureCuller.analyze_island_geometry(deg_faces)
            self.assertEqual(deg_res["thickness"], 0.0)
            self.assertEqual(deg_res["aspect_ratio"], 0.0)
        finally:
            bm_rot.free()

        # Combined BMesh: flat panel survives; thin ribbon & uncapped open tube are culled
        bm_mix = bmesh.new()
        try:
            flat_quad = _add_island(
                bm_mix,
                [(0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (2.0, 1.0, 0.0), (0.0, 1.0, 0.0)],
                [(0, 1, 2, 3)],
            )
            quad_res = SlenderFeatureCuller.analyze_island_geometry(flat_quad)
            self.assertAlmostEqual(quad_res["thickness"], 1.0, places=4)
            self.assertAlmostEqual(quad_res["aspect_ratio"], 2.0, places=4)

            thin_ribbon = _add_island(
                bm_mix,
                [(0.0, 5.0, 0.0), (2.0, 5.0, 0.0), (2.0, 5.01, 0.0), (0.0, 5.01, 0.0)],
                [(0, 1, 2, 3)],
            )
            rib_res = SlenderFeatureCuller.analyze_island_geometry(thin_ribbon)
            self.assertAlmostEqual(rib_res["thickness"], 0.01, places=4)
            self.assertAlmostEqual(rib_res["aspect_ratio"], 200.0, places=1)

            sides = 8
            radius = 0.005
            tube_coords = [
                (10.0 + radius * math.cos(2.0 * math.pi * k / sides), radius * math.sin(2.0 * math.pi * k / sides), z)
                for z in (0.0, 2.0)
                for k in range(sides)
            ]
            tube_faces = [(k, (k + 1) % sides, sides + ((k + 1) % sides), sides + k) for k in range(sides)]
            open_tube = _add_island(bm_mix, tube_coords, tube_faces)
            tube_res = SlenderFeatureCuller.analyze_island_geometry(open_tube)
            self.assertAlmostEqual(tube_res["thickness"], 0.01, delta=0.001)
            self.assertGreater(tube_res["aspect_ratio"], 150.0)

            res_mix = SlenderFeatureCuller.cull_slender_features(
                bm_mix, screen_size_pct=10.0, root_radius_m=5.0, tau_sse=0.5
            )
            self.assertEqual(res_mix["culled_islands"], 2)
            self.assertEqual(len(bm_mix.faces), 1)
        finally:
            bm_mix.free()

    def test_slender_watertight_glass_sheet_pinhole_panel_and_far_lod_cap(self) -> None:
        """Preserves watertight glass sheets, pinhole panels, and structural skirts under 3% radius cap."""
        if bmesh is None:
            return

        bm_glass = bmesh.new()
        try:
            glass = _add_island(bm_glass, _box_coords(1.5, 0.8, 0.004, ox=0.0), _box_faces())
            wire = _add_island(bm_glass, _box_coords(2.0, 0.008, 0.008, ox=5.0), _box_faces())
            self.assertGreater(SlenderFeatureCuller.analyze_island_geometry(glass)["thickness"], 0.3)
            self.assertLess(
                SlenderFeatureCuller.analyze_island_geometry(glass)["aspect_ratio"],
                SlenderFeatureCuller.MIN_ASPECT_RATIO,
            )
            self.assertLess(SlenderFeatureCuller.analyze_island_geometry(wire)["thickness"], 0.02)
            self.assertGreaterEqual(SlenderFeatureCuller.analyze_island_geometry(wire)["aspect_ratio"], 100.0)

            res = SlenderFeatureCuller.cull_slender_features(
                bm_glass, screen_size_pct=10.0, root_radius_m=5.0, tau_sse=0.5
            )
            self.assertEqual(res["culled_islands"], 1)
            self.assertEqual(len(bm_glass.faces), 6)
        finally:
            bm_glass.free()

        bm_pinhole = bmesh.new()
        try:
            pinhole = _add_island(
                bm_pinhole,
                [
                    (0.0, 0.0, 0.0),
                    (1.5, 0.0, 0.0),
                    (1.5, 1.0, 0.0),
                    (0.0, 1.0, 0.0),
                    (0.75, 0.5, 0.01),
                    (0.76, 0.5, 0.01),
                ],
                [(0, 1, 2, 3), (0, 1, 4), (1, 2, 4), (2, 3, 5), (3, 0, 5)],
            )
            pin_res = SlenderFeatureCuller.analyze_island_geometry(pinhole)
            self.assertGreater(pin_res["thickness"], 0.3)
            self.assertLess(pin_res["aspect_ratio"], SlenderFeatureCuller.MIN_ASPECT_RATIO)
        finally:
            bm_pinhole.free()

        bm_cap = bmesh.new()
        try:
            _add_island(bm_cap, _box_coords(2.0, 0.12, 0.12, ox=0.0), _box_faces())  # structural skirt
            _add_island(bm_cap, _box_coords(2.0, 0.01, 0.01, ox=5.0), _box_faces())  # thin trim wire
            res_cap = SlenderFeatureCuller.cull_slender_features(
                bm_cap, screen_size_pct=1.56, root_radius_m=2.75, tau_sse=0.08
            )
            self.assertEqual(res_cap["culled_islands"], 1)
            self.assertEqual(len(bm_cap.faces), 6)
        finally:
            bm_cap.free()
