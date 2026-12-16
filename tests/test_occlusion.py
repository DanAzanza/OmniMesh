"""
Unit tests for OmniMesh Occlusion & Interior Geometry Removal Engine with Material Transparency.
"""

from __future__ import annotations
from typing import TYPE_CHECKING as _TC, Any as _Any

if _TC:
    _MockBase: type[_Any] = object
else:
    _MockBase = object

import math
from typing import Any
from unittest.mock import MagicMock
import numpy as np

from core.occlusion import HardenedOcclusionCuller, RobustTransparencyEvaluator, Vector


class DummySocket(_MockBase):
    def __init__(self, default_value: Any = 1.0, is_linked: bool = False, links: list[Any] | None = None):
        self.default_value = default_value
        self.is_linked = is_linked
        self.links = links or []


class DummyNode(_MockBase):
    def __init__(self, node_type: str, inputs: dict[str, Any] | None = None, image: Any = None):
        self.type = node_type
        self.inputs = inputs or {}
        self.image = image


class DummyImage(_MockBase):
    def __init__(
        self,
        width: int = 16,
        height: int = 16,
        channels: int = 4,
        alpha_values: np.ndarray | None = None,
        name: str = "DummyImage",
    ):
        self.name = name
        self.size = (width, height)
        self.channels = channels
        self.depth = 32
        self.alpha_mode = "STRAIGHT"
        if alpha_values is None:
            data = np.ones((width * height, 4), dtype=np.float32)
        else:
            data = np.ones((width * height, 4), dtype=np.float32)
            data[:, 3] = alpha_values
        self._pixels = data.flatten()

        class PixelsProxy:
            def __init__(self, parent_data: np.ndarray):
                self.data = parent_data

            def foreach_get(self, buf: np.ndarray):
                buf[:] = self.data[:]

        self.pixels = PixelsProxy(self._pixels)


class DummyNodeTree(_MockBase):
    def __init__(self, nodes: list[Any]):
        self.nodes = nodes


class DummyMaterial(_MockBase):
    def __init__(
        self,
        name: str = "Material",
        use_nodes: bool = True,
        node_tree: Any = None,
        blend_method: str = "OPAQUE",
        surface_render_method: str = "OPAQUE",
        diffuse_color: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
    ):
        self.name = name
        self.use_nodes = use_nodes
        self.node_tree = node_tree
        self.blend_method = blend_method
        self.surface_render_method = surface_render_method
        self.diffuse_color = diffuse_color


def test_transparency_evaluator_blend_modes():
    mat_blend = DummyMaterial(surface_render_method="BLENDED")
    assert RobustTransparencyEvaluator.is_material_transparent(mat_blend) is True

    mat_dithered_opaque = DummyMaterial(
        surface_render_method="DITHERED",
        node_tree=DummyNodeTree([DummyNode("BSDF_PRINCIPLED")]),
    )
    assert RobustTransparencyEvaluator.is_material_transparent(mat_dithered_opaque) is False

    mat_opaque = DummyMaterial(surface_render_method="OPAQUE")
    assert RobustTransparencyEvaluator.is_material_transparent(mat_opaque) is False


def test_transparency_evaluator_glass_and_transparent_bsdf():
    node_glass = DummyNode("BSDF_GLASS")
    mat_glass = DummyMaterial(node_tree=DummyNodeTree([node_glass]))
    assert RobustTransparencyEvaluator.is_material_transparent(mat_glass) is True

    node_trans = DummyNode("BSDF_TRANSPARENT")
    mat_trans = DummyMaterial(node_tree=DummyNodeTree([node_trans]))
    assert RobustTransparencyEvaluator.is_material_transparent(mat_trans) is True


def test_transparency_evaluator_principled_transmission():
    node_p = DummyNode("BSDF_PRINCIPLED", inputs={"Transmission Weight": DummySocket(default_value=0.5)})
    mat_p = DummyMaterial(node_tree=DummyNodeTree([node_p]))
    assert RobustTransparencyEvaluator.is_material_transparent(mat_p) is True

    node_p_opaque = DummyNode("BSDF_PRINCIPLED", inputs={"Transmission Weight": DummySocket(default_value=0.0)})
    mat_p_opaque = DummyMaterial(node_tree=DummyNodeTree([node_p_opaque]))
    assert RobustTransparencyEvaluator.is_material_transparent(mat_p_opaque) is False


def test_transparency_evaluator_alpha_cutout_vs_opaque_32bit():
    alpha_mask = np.ones(256, dtype=np.float32)
    alpha_mask[10:30] = 0.0
    img_cutout = DummyImage(16, 16, 4, alpha_values=alpha_mask)

    assert RobustTransparencyEvaluator.fast_sample_image_alpha(img_cutout) is True

    img_opaque_32 = DummyImage(16, 16, 4, alpha_values=None)
    assert RobustTransparencyEvaluator.fast_sample_image_alpha(img_opaque_32) is False

    tex_node = DummyNode("TEX_IMAGE", image=img_cutout)

    class DummyLink:
        def __init__(self, from_node: Any):
            self.from_node = from_node

    alpha_sock = DummySocket(is_linked=True, links=[DummyLink(tex_node)])
    node_p_tex = DummyNode("BSDF_PRINCIPLED", inputs={"Alpha": alpha_sock})
    mat_cutout = DummyMaterial(node_tree=DummyNodeTree([node_p_tex]))

    assert RobustTransparencyEvaluator.is_material_transparent(mat_cutout) is True


def test_fibonacci_sphere_distribution():
    center = Vector((0.0, 0.0, 0.0))
    radius = 5.0
    pts = HardenedOcclusionCuller._generate_fibonacci_sphere(center, radius, 32)
    assert len(pts) == 32
    for p in pts:
        assert math.isclose((p - center).length, radius, rel_tol=1e-3)


def test_stratified_hemisphere_dirs():
    norm = Vector((0.0, 0.0, 1.0))
    dirs = HardenedOcclusionCuller._stratified_hemisphere_dirs(norm, 16)
    assert len(dirs) == 16
    for d in dirs:
        assert math.isclose(d.length, 1.0, rel_tol=1e-3)
        assert d.dot(norm) >= -1e-4


def test_occlusion_culler_null_mesh_safety():
    res = HardenedOcclusionCuller.cull_interior_faces(None, None)
    assert res == {"culled_faces": 0, "culled_islands": 0, "used_gpu_subpixel": 0}


def test_occlusion_zero_vector_normal_safety():
    """Verify occlusion culler guards against zero-vector face normals."""
    zero_vec = MagicMock()
    zero_vec.length_squared = 0.0

    dirs = HardenedOcclusionCuller._stratified_hemisphere_dirs(zero_vec, 16)
    assert dirs == []


def test_transparency_evaluator_alpha_sample_raises_material_error(monkeypatch):
    import pytest
    from core.exceptions import MaterialError

    monkeypatch.setattr("core.occlusion.bpy", MagicMock())
    bad_img = MagicMock()
    bad_img.channels = 4
    bad_img.alpha_mode = "STRAIGHT"
    bad_img.size = (4, 4)
    bad_img.pixels.foreach_get.side_effect = RuntimeError("no pixels")
    with pytest.raises(MaterialError):
        RobustTransparencyEvaluator.fast_sample_image_alpha(bad_img)


def test_high_poly_sampled_island_quorum_bounds_raycasts(monkeypatch):
    """Verify high-poly meshes use bounded per-island strided sampling and cull only occluded islands."""
    ext_island = []
    for idx in range(6):
        f = MagicMock()
        f.index = idx
        f.material_index = 0
        f.edges = []
        f.calc_center_median.return_value = Vector((0.0, 0.0, 2.0))
        f.normal = Vector((0.0, 0.0, 1.0))
        f.calc_area.return_value = 1.0
        ext_island.append(f)

    int_island = []
    for idx in range(6, 12):
        f = MagicMock()
        f.index = idx
        f.material_index = 0
        f.edges = []
        f.calc_center_median.return_value = Vector((0.0, 0.0, 0.0))
        f.normal = Vector((0.0, 0.0, 1.0))
        f.calc_area.return_value = 1.0
        int_island.append(f)

    v1 = MagicMock(co=Vector((-2.0, -2.0, -2.0)))
    v2 = MagicMock(co=Vector((2.0, 2.0, 2.0)))

    class _BMSeq(list):
        def ensure_lookup_table(self) -> None:
            pass

        def index_update(self) -> None:
            pass

    bm = MagicMock()
    bm.faces = _BMSeq(ext_island + int_island)
    bm.verts = _BMSeq([v1, v2])
    bm.edges = _BMSeq([])

    def _ray_cast(origin, _direction):
        # Rays aimed at exterior island (z=2) escape or hit exterior faces; rays from interior hit exterior shell
        if origin.z > 0.5:
            # Ingress ray from outer sphere hits ext_island[0]
            return (Vector((0.0, 0.0, 2.0)), Vector((0.0, 0.0, 1.0)), 0, 0.1)
        # Egress ray from interior island hits outer wall at distance 1.0 (< 2*radius)
        return (Vector((0.0, 0.0, 1.5)), Vector((0.0, 0.0, -1.0)), 0, 1.5)

    bvh_mock = MagicMock()
    bvh_mock.ray_cast.side_effect = _ray_cast
    bvh_cls = MagicMock()
    bvh_cls.FromBMesh.return_value = bvh_mock
    mock_bmesh = MagicMock()

    monkeypatch.setattr("core.occlusion.bmesh", mock_bmesh)
    monkeypatch.setattr("core.occlusion.BVHTree", bvh_cls)
    monkeypatch.setattr(HardenedOcclusionCuller, "_HIGH_POLY_FACE_THRESHOLD", 4)
    monkeypatch.setattr(HardenedOcclusionCuller, "_MAX_SAMPLED_FACES", 8)
    monkeypatch.setattr(
        HardenedOcclusionCuller,
        "_find_connected_islands",
        staticmethod(lambda _bm: [ext_island, int_island]),
    )
    mock_fill_holes = MagicMock()
    monkeypatch.setattr("core.topology_repair.TopologyRepairEngine.fill_small_boundary_holes", mock_fill_holes)
    monkeypatch.setattr("core.occlusion.MeshSanitizer.execute_tier0_pure_hygiene", MagicMock())

    res = HardenedOcclusionCuller.cull_interior_faces(
        None,
        bm,
        ray_density=32,
        evaluate_alpha=False,
        mode="FACE_LEVEL",
    )

    assert res == {"culled_faces": 6, "culled_islands": 1, "used_gpu_subpixel": 0}
    deleted = mock_bmesh.ops.delete.call_args.kwargs["geom"]
    assert all(f in deleted for f in int_island)
    assert not any(f in deleted for f in ext_island)
    mock_fill_holes.assert_not_called()
    # High-poly caps: max 8 sampled faces (4 per island) * 24 views + <=4*8 egress = bounded raycasts
    assert bvh_mock.ray_cast.call_count <= (8 * 24 + 8 * 8)


def test_transparency_evaluator_boundary_and_node_edge_cases(monkeypatch):
    assert RobustTransparencyEvaluator.is_material_transparent(None) is False
    assert (
        RobustTransparencyEvaluator.is_material_transparent(
            DummyMaterial(use_nodes=False, diffuse_color=(1.0, 1.0, 1.0, 0.5))
        )
        is True
    )
    assert (
        RobustTransparencyEvaluator.is_material_transparent(
            DummyMaterial(use_nodes=False, diffuse_color=(1.0, 1.0, 1.0, 1.0))
        )
        is False
    )

    # Linked procedural Alpha (e.g. Math/ColorRamp) conservatively treated as transparent
    class DummyLink:
        def __init__(self, from_node: Any):
            self.from_node = from_node

    math_node = DummyNode("MATH")
    node_proc_alpha = DummyNode(
        "BSDF_PRINCIPLED", inputs={"Alpha": DummySocket(is_linked=True, links=[DummyLink(math_node)])}
    )
    assert (
        RobustTransparencyEvaluator.is_material_transparent(DummyMaterial(node_tree=DummyNodeTree([node_proc_alpha])))
        is True
    )

    # Empty links list when is_linked=True must not IndexError
    node_empty_links = DummyNode("BSDF_PRINCIPLED", inputs={"Alpha": DummySocket(is_linked=True, links=[])})
    assert (
        RobustTransparencyEvaluator.is_material_transparent(DummyMaterial(node_tree=DummyNodeTree([node_empty_links])))
        is False
    )

    # Unlinked Alpha < 0.999 and linked Transmission Weight
    assert (
        RobustTransparencyEvaluator.is_material_transparent(
            DummyMaterial(
                node_tree=DummyNodeTree(
                    [DummyNode("BSDF_PRINCIPLED", inputs={"Alpha": DummySocket(default_value=0.4)})]
                )
            )
        )
        is True
    )
    assert (
        RobustTransparencyEvaluator.is_material_transparent(
            DummyMaterial(
                node_tree=DummyNodeTree(
                    [DummyNode("BSDF_PRINCIPLED", inputs={"Transmission Weight": DummySocket(is_linked=True)})]
                )
            )
        )
        is True
    )

    # EEVEE_SPECULAR respects Transparency socket instead of unconditional True
    spec_opaque = DummyNode("EEVEE_SPECULAR", inputs={"Transparency": DummySocket(default_value=0.0)})
    spec_glass = DummyNode("EEVEE_SPECULAR", inputs={"Transparency": DummySocket(default_value=0.5)})
    assert (
        RobustTransparencyEvaluator.is_material_transparent(DummyMaterial(node_tree=DummyNodeTree([spec_opaque])))
        is False
    )
    assert (
        RobustTransparencyEvaluator.is_material_transparent(DummyMaterial(node_tree=DummyNodeTree([spec_glass])))
        is True
    )

    # GROUP recursion & depth cutoff & cyclic node group protection
    leaf_glass_tree = DummyNodeTree([DummyNode("BSDF_GLASS")])
    g_node = DummyNode("GROUP")
    g_node.node_tree = leaf_glass_tree
    assert RobustTransparencyEvaluator._evaluate_node_tree(DummyNodeTree([g_node]), depth=4) is False
    assert RobustTransparencyEvaluator._evaluate_node_tree(DummyNodeTree([g_node]), depth=3) is True
    cyc_node = DummyNode("GROUP")
    cyc_tree = DummyNodeTree([cyc_node])
    cyc_node.node_tree = cyc_tree
    assert RobustTransparencyEvaluator._evaluate_node_tree(cyc_tree, depth=0) is False

    # 1024x1024 regression: center cutout with opaque column x=0 must be detected (no power-of-two column aliasing)
    grid = np.ones((1024, 1024), dtype=np.float32)
    grid[480:560, 480:560] = 0.0
    img_1k = DummyImage(1024, 1024, 4, alpha_values=grid.reshape(-1))
    assert RobustTransparencyEvaluator.fast_sample_image_alpha(img_1k) is True

    # Invalid image dimensions/channels/alpha_mode
    assert RobustTransparencyEvaluator.fast_sample_image_alpha(None) is False
    assert RobustTransparencyEvaluator.fast_sample_image_alpha(DummyImage(4, 4, channels=3)) is False
    img_none_alpha = DummyImage(4, 4)
    img_none_alpha.alpha_mode = "NONE"
    assert RobustTransparencyEvaluator.fast_sample_image_alpha(img_none_alpha) is False
    assert RobustTransparencyEvaluator.fast_sample_image_alpha(DummyImage(0, 0)) is False


def test_occlusion_invalid_mode_single_island_extinction_and_opaque_bvh(monkeypatch):
    import pytest

    with pytest.raises(ValueError, match="Invalid occlusion culling mode"):
        HardenedOcclusionCuller.cull_interior_faces(None, None, mode="INVALID_MODE")

    # Fibonacci sphere boundaries (0, 1, 2) and horizontal normal hemisphere
    assert HardenedOcclusionCuller._generate_fibonacci_sphere(Vector((0.0, 0.0, 0.0)), 2.0, 0) == []
    pts1 = HardenedOcclusionCuller._generate_fibonacci_sphere(Vector((1.0, 2.0, 3.0)), 2.0, 1)
    assert len(pts1) == 1
    assert HardenedOcclusionCuller._stratified_hemisphere_dirs(Vector((1.0, 0.0, 0.0)), 4)
    assert HardenedOcclusionCuller._stratified_hemisphere_dirs(Vector((0.0, 0.0, 1.0)), 0) == []

    # _mark_exterior_visibility ignores hit_idx == -1
    f_cand = MagicMock(index=0, material_index=0)
    f_cand.calc_center_median.return_value = Vector((0.0, 0.0, 0.0))
    f_cand.normal = Vector((0.0, 0.0, 1.0))
    bvh_neg = MagicMock()
    bvh_neg.ray_cast.return_value = (Vector((0.0, 0.0, 0.0)), Vector((0.0, 0.0, 1.0)), -1, 1.0)
    vis = HardenedOcclusionCuller._mark_exterior_visibility(
        [f_cand], [Vector((0.0, 0.0, 5.0))], bvh_neg, [0], {}, 0.05, 1.0
    )
    assert vis == set()

    # _build_opaque_subset_bvh skips repeated-vert faces and always frees temp_bm even on error
    v_a, v_b, v_c = (
        MagicMock(co=Vector((0.0, 0.0, 0.0))),
        MagicMock(co=Vector((1.0, 0.0, 0.0))),
        MagicMock(co=Vector((0.0, 1.0, 0.0))),
    )
    f_rep = MagicMock(index=0, verts=[v_a, v_b, v_c, v_a])
    temp_bm = MagicMock()
    temp_bm.faces.get.return_value = None
    temp_bmesh_mod = MagicMock()
    temp_bmesh_mod.new.return_value = temp_bm
    monkeypatch.setattr("core.occlusion.bmesh", temp_bmesh_mod)
    monkeypatch.setattr("core.occlusion.BVHTree", MagicMock())
    _, fmap = HardenedOcclusionCuller._build_opaque_subset_bvh([f_rep])
    assert fmap == []
    temp_bm.free.assert_called_once()

    # Single-island FACE_LEVEL where all faces are occluded must skip deletion AND report 0 culled_faces
    f_only = MagicMock(index=0, material_index=0, edges=[])
    f_only.is_valid = True
    f_only.calc_center_median.return_value = Vector((0.0, 0.0, 0.0))
    f_only.normal = Vector((0.0, 0.0, 1.0))
    f_only.calc_area.return_value = 1.0

    class _BMSeq(list):
        def ensure_lookup_table(self) -> None:
            pass

        def index_update(self) -> None:
            pass

    bm = MagicMock()
    bm.faces = _BMSeq([f_only])
    bm.verts = _BMSeq([MagicMock(co=Vector((-1.0, -1.0, -1.0))), MagicMock(co=Vector((1.0, 1.0, 1.0)))])
    bm.edges = _BMSeq([])
    monkeypatch.setattr(
        "core.occlusion.GPUOcclusionRenderer.render_visible_face_counts",
        classmethod(lambda *_a, **_kw: (np.array([0], dtype=np.int64), 1024)),
    )
    res_ext = HardenedOcclusionCuller.cull_interior_faces(None, bm, evaluate_alpha=False, mode="FACE_LEVEL")
    assert res_ext == {"culled_faces": 0, "culled_islands": 0, "used_gpu_subpixel": 0}
    temp_bmesh_mod.ops.delete.assert_not_called()
