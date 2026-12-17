"""
Unit tests for OmniMesh Billboard & Octahedral Impostor Subsystem.
"""

from __future__ import annotations

import math
import numpy as np

from core.impostor import (
    ImpostorMath,
    ImpostorMeshBuilder,
    ImpostorManager,
    Vector,
    resolve_impostor_export_dir,
)
from tests.conftest import MockBlendData, MockMaterial


def test_hemi_octahedral_mapping_forward_inverse():
    # Test zenith (0, 0, 1) -> center of UV space
    vec_zenith = (0.0, 0.0, 1.0)
    u, v = ImpostorMath.vector_to_hemi_octahedral(vec_zenith)
    assert math.isclose(u, 0.5, abs_tol=1e-5)
    assert math.isclose(v, 0.5, abs_tol=1e-5)

    # Invert back to vector
    rec_vec = ImpostorMath.hemi_octahedral_to_vector(u, v)
    assert math.isclose(rec_vec[0], 0.0, abs_tol=1e-5)
    assert math.isclose(rec_vec[1], 0.0, abs_tol=1e-5)
    assert math.isclose(rec_vec[2], 1.0, abs_tol=1e-5)

    # Test cardinal directions (X > 0, Y=0, Z=0)
    vec_east = (1.0, 0.0, 0.0)
    u_e, v_e = ImpostorMath.vector_to_hemi_octahedral(vec_east)
    rec_east = ImpostorMath.hemi_octahedral_to_vector(u_e, v_e)
    assert math.isclose(rec_east[0], 1.0, abs_tol=1e-4)
    assert math.isclose(rec_east[1], 0.0, abs_tol=1e-4)


def test_full_sphere_octahedral_mapping():
    rec_top = ImpostorMath.full_octahedral_to_vector(0.5, 0.5)
    assert math.isclose(rec_top[0], 0.0, abs_tol=1e-5)
    assert math.isclose(rec_top[1], 0.0, abs_tol=1e-5)
    assert math.isclose(rec_top[2], 1.0, abs_tol=1e-5)


def test_camera_space_tangent_normal_encoding():
    # Camera looking along -Y (cam_forward = (0, -1, 0), cam_right = (1, 0, 0), cam_up = (0, 0, 1))
    cam_right = (1.0, 0.0, 0.0)
    cam_up = (0.0, 0.0, 1.0)
    cam_forward = (0.0, -1.0, 0.0)

    # Surface normal pointing directly toward camera (0, 1, 0)
    n_world = (0.0, 1.0, 0.0)
    nx, ny, nz = ImpostorMath.compute_camera_space_tangent_normal(
        n_world, cam_right, cam_up, cam_forward, flip_green=False
    )
    # Must be flat tangent blue: nx=0, ny=0, nz=1
    assert math.isclose(nx, 0.0, abs_tol=1e-5)
    assert math.isclose(ny, 0.0, abs_tol=1e-5)
    assert math.isclose(nz, 1.0, abs_tol=1e-5)

    # Test DirectX green flip on non-zero ny
    n_tilted = Vector((0.0, 0.5, 0.8660254))
    _nx_o, ny_ogl, _nz_o = ImpostorMath.compute_camera_space_tangent_normal(
        n_tilted, cam_right, cam_up, cam_forward, flip_green=False
    )
    _nx_d, ny_dx, _nz_d = ImpostorMath.compute_camera_space_tangent_normal(
        n_tilted, cam_right, cam_up, cam_forward, flip_green=True
    )
    assert math.isclose(ny_dx, -ny_ogl, abs_tol=1e-5)
    assert abs(ny_ogl) > 0.1


def test_morphological_dilation_alpha_protection():
    # Create 8x8 dummy texture with a 2x2 solid center and transparent borders
    tex = np.zeros((8, 8, 4), dtype=np.float32)
    tex[3:5, 3:5, :3] = 1.0  # White color
    tex[3:5, 3:5, 3] = 1.0  # Solid Alpha

    dilated = ImpostorMath.morphological_dilate_rgb(tex, iterations=2)

    # Alpha mask must be strictly identical
    np.testing.assert_array_equal(dilated[:, :, 3], tex[:, :, 3])

    # Pixels adjacent to center (e.g. (2, 3)) should now have color > 0
    assert dilated[2, 3, 0] > 0.0
    assert dilated[2, 3, 3] == 0.0  # Still fully transparent!


def test_impostor_mesh_builder_null_safety():
    iq = ImpostorMeshBuilder.build_intersecting_quads()
    oct_bm = ImpostorMeshBuilder.build_octahedral_cutout_polygon()
    assert iq is None or hasattr(iq, "verts")
    assert oct_bm is None or hasattr(oct_bm, "verts")


def test_impostor_manager_null_safety():
    from typing import Any, cast
    import pytest
    from core.exceptions import DependencyInjectionError

    with pytest.raises(DependencyInjectionError, match="blend_data"):
        ImpostorManager.create_impostor_material("TestAsset", blend_data=cast(Any, None))
    with pytest.raises(DependencyInjectionError, match="blend_data"):
        ImpostorManager.generate_impostor_for_objects([], "TestAsset", blend_data=cast(Any, None))
    with pytest.raises(DependencyInjectionError, match="blend_data"):
        ImpostorManager.bind_baked_textures_to_material(None, blend_data=cast(Any, None))


def test_morphological_dilate_no_toroidal_wrap():
    """Verify that morphological dilation does not wrap colors across opposite image edges."""
    # 4x4 RGBA image, only bottom row (y=3) has red color
    img = np.zeros((4, 4, 4), dtype=np.float32)
    img[3, :, 0] = 1.0  # Red channel
    img[3, :, 3] = 1.0  # Alpha channel

    dilated = ImpostorMath.morphological_dilate_rgb(img, iterations=1)
    # y=2 should receive red bleed from y=3
    assert dilated[2, 1, 0] == 1.0
    # y=0 (top row) must NOT receive bleed from y=3 (proves no toroidal wrap)
    assert dilated[0, 1, 0] == 0.0


def test_morphological_dilate_rgb_in_place_performance():
    """Verify in-place morphological dilation accumulates correctly without throwing exceptions."""
    # 16x16 image with a central 2x2 solid green square
    img = np.zeros((16, 16, 4), dtype=np.float32)
    img[7:9, 7:9, :3] = [0.0, 1.0, 0.0]
    img[7:9, 7:9, 3] = 1.0

    dilated = ImpostorMath.morphological_dilate_rgb(img, iterations=3)
    # Check that pixel immediately adjacent to green square has been filled
    assert dilated[6, 7, 1] == 1.0
    assert dilated[7, 6, 1] == 1.0
    assert dilated[9, 8, 1] == 1.0
    # Check that far corner remains empty
    assert dilated[0, 0, 1] == 0.0


def test_vector_to_full_octahedral_roundtrip():
    """Verify forward and inverse full-octahedral directional mappings."""
    directions = [
        Vector((1.0, 0.0, 0.0)),
        Vector((-1.0, 0.0, 0.0)),
        Vector((0.0, 1.0, 0.0)),
        Vector((0.0, -1.0, 0.0)),
        Vector((0.0, 0.0, 1.0)),
        Vector((0.0, 0.0, -1.0)),
        Vector((0.5773, 0.5773, 0.5773)).normalized(),
        Vector((-0.5773, -0.5773, -0.5773)).normalized(),
    ]

    for d in directions:
        u, v = ImpostorMath.vector_to_full_octahedral(d)
        assert 0.0 <= u <= 1.0
        assert 0.0 <= v <= 1.0
        reconstructed = ImpostorMath.full_octahedral_to_vector(u, v)
        dot_val = d.dot(reconstructed)
        assert dot_val >= 0.99, f"Failed roundtrip for {d}: dot={dot_val}"


def test_hemi_octahedral_nadir_and_equator():
    """Verify vector_to_hemi_octahedral handles nadir singularity and horizontal equator."""
    # Equator directions (Z=0) must NOT collapse into nadir
    east = Vector((1.0, 0.0, 0.0))
    u_e, v_e = ImpostorMath.vector_to_hemi_octahedral(east)
    assert abs(u_e - 1.0) < 1e-4 and abs(v_e - 1.0) < 1e-4

    # Degenerate zero vector or nadir (< 1e-9) falls back to horizon (0.5, 0.0)
    zero_vec = Vector((0.0, 0.0, 0.0))
    u_z, v_z = ImpostorMath.vector_to_hemi_octahedral(zero_vec)
    assert (u_z, v_z) == (0.5, 0.0)


def test_resolve_impostor_export_dir_di():
    """Verify resolve_impostor_export_dir correctly uses injected BlendData."""
    bdata = MockBlendData()
    bdata.filepath = "C:/Projects/Game/Assets/Model.blend"

    res = resolve_impostor_export_dir("//Textures", blend_data=bdata)
    assert "C:" in res or "Projects" in res
    assert res.endswith("Textures")

    # Empty filepath -> tempdir fallback
    bdata_unsaved = MockBlendData()
    bdata_unsaved.filepath = ""
    res_unsaved = resolve_impostor_export_dir("//Textures", blend_data=bdata_unsaved)
    assert "OmniMesh" in res_unsaved
    assert res_unsaved.endswith("Textures")


def test_create_impostor_material_di(monkeypatch):
    """Verify ImpostorManager.create_impostor_material creates material via injected BlendData."""
    from unittest.mock import MagicMock
    import core.impostor as imp_mod

    monkeypatch.setattr(imp_mod, "bpy", MagicMock())
    bdata = MockBlendData()
    mat = ImpostorManager.create_impostor_material("HeroProp", blend_data=bdata)
    assert mat is not None
    assert mat.name == "M_HeroProp_Impostor"
    assert "M_HeroProp_Impostor" in bdata.materials

    # Calling again returns existing material
    mat2 = ImpostorManager.create_impostor_material("HeroProp", blend_data=bdata)
    assert mat2 is mat


def test_bind_baked_textures_to_material_di(tmp_path, monkeypatch):
    """Verify ImpostorManager.bind_baked_textures_to_material loads textures via injected BlendData."""
    from unittest.mock import MagicMock
    import core.impostor as imp_mod

    monkeypatch.setattr(imp_mod, "bpy", MagicMock())
    bdata = MockBlendData()
    mat = MockMaterial("M_HeroProp_Impostor")
    mat.use_nodes = True
    assert mat.node_tree is not None

    # Setup TexImage nodes
    t_base = mat.node_tree.nodes.new("ShaderNodeTexImage")
    t_base.name = "Tex_BaseColor"
    t_base.type = "TEX_IMAGE"

    t_norm = mat.node_tree.nodes.new("ShaderNodeTexImage")
    t_norm.name = "Tex_Normal"
    t_norm.type = "TEX_IMAGE"

    # Create dummy files
    base_file = str(tmp_path / "base.png")
    norm_file = str(tmp_path / "norm.png")
    with open(base_file, "w") as f:
        f.write("dummy")
    with open(norm_file, "w") as f:
        f.write("dummy")

    ImpostorManager.bind_baked_textures_to_material(
        mat,
        base_color_path=base_file,
        normal_path=norm_file,
        blend_data=bdata,
    )

    assert t_base.image is not None
    assert t_base.image.filepath == base_file
    assert t_base.mute is False
    assert t_norm.image is not None
    assert t_norm.image.filepath == norm_file
    assert t_norm.mute is False


def test_create_impostor_material_mutes_unbound_tex_nodes(monkeypatch):
    """Verify unbound ShaderNodeTexImage nodes start muted to prevent Cycles empty-image errors."""
    from unittest.mock import MagicMock
    import core.impostor as imp_mod

    monkeypatch.setattr(imp_mod, "bpy", MagicMock())
    bdata = MockBlendData()
    mat = ImpostorManager.create_impostor_material("MutedTest", target_engine="UNITY_6", blend_data=bdata)
    assert mat is not None and mat.node_tree is not None
    for node_name in ("Tex_BaseColor", "Tex_Normal", "Tex_ORM"):
        n = mat.node_tree.nodes.get(node_name)
        assert n is not None
        assert getattr(n, "mute", False) is True


def test_create_impostor_material_octahedral_delegates_to_viewport_shader(monkeypatch):
    """Verify OCTAHEDRAL_HEMI and OCTAHEDRAL_SPHERE materials build live octahedral node trees."""
    from unittest.mock import MagicMock
    import core.impostor as imp_mod
    import core.impostor_preview_material as prev_mat_mod

    mock_bpy = MagicMock()
    monkeypatch.setattr(imp_mod, "bpy", mock_bpy)
    monkeypatch.setattr(prev_mat_mod, "bpy", mock_bpy)
    bdata = MockBlendData()

    mat = ImpostorManager.create_impostor_material(
        "OctaPlane",
        target_engine="UE5",
        mode="OCTAHEDRAL_HEMI",
        blend_data=bdata,
    )
    assert mat is not None and mat.node_tree is not None
    node_types = {n.type for n in mat.node_tree.nodes}
    assert "ShaderNodeVectorTransform" in node_types
    for node_name in ("Tex_BaseColor", "Tex_Normal", "Tex_ORM"):
        n = mat.node_tree.nodes.get(node_name)
        assert n is not None
        assert n.mute is True


def test_bake_impostor_textures_routes_6_face_ortho_mesh_to_ortho_baker(tmp_path, monkeypatch):
    """Verify ORTHO_3_AXES with a 6-face UV-mapped mesh routes to Cycles multi-view ortho baker."""
    from unittest.mock import MagicMock, patch
    from core.impostor_baker import ImpostorAtlasBaker
    import core.impostor_baker as baker_mod

    mock_bpy = MagicMock()
    monkeypatch.setattr(baker_mod, "bpy", mock_bpy)
    bdata = MockBlendData()

    src_mesh = MagicMock()
    src_mesh.bound_box = [(-1.0, -1.0, 0.0), (1.0, 1.0, 2.0)]
    src_mesh.matrix_world.__matmul__.side_effect = lambda v: v
    src_mesh.data = MagicMock()

    imp_obj = MagicMock()
    imp_obj.name = "Hero_LOD_Impostor"
    imp_obj.data.polygons = [MagicMock() for _ in range(6)]
    imp_obj.data.uv_layers = [MagicMock()]

    expected = {"BaseColor": str(tmp_path / "base.png")}
    with patch("core.impostor_ortho_baker.bake_ortho_quads_atlas", return_value=expected) as ortho_fn:
        res = ImpostorAtlasBaker.bake_impostor_textures(
            mesh_objs=[src_mesh],
            base_name="Hero",
            output_dir=str(tmp_path),
            mode="ORTHO_3_AXES",
            atlas_resolution=512,
            impostor_obj=imp_obj,
            blend_data=bdata,
        )

    assert res == expected
    ortho_fn.assert_called_once()


def test_clear_stale_impostor_masters_removes_and_guards(tmp_path, monkeypatch):
    """Verify clear_stale_impostor_masters deletes matching *_Master.png files and enforces safety guards."""
    from pathlib import Path

    import pytest

    from core.exceptions import ImpostorBakeError
    from core.impostor import clear_stale_impostor_masters

    stale_bc = tmp_path / "T_Hero_Impostor_BaseColor_Master.png"
    stale_nrm = tmp_path / "T_Hero_Impostor_Normal_Master.png"
    keep_atlas = tmp_path / "T_Hero_Impostor_BaseColor.png"
    for fp in (stale_bc, stale_nrm, keep_atlas):
        fp.write_bytes(b"PNG")

    removed = clear_stale_impostor_masters(str(tmp_path), "Hero")
    assert removed == 2
    assert not stale_bc.exists()
    assert not stale_nrm.exists()
    assert keep_atlas.exists()

    # Path traversal outside export root must fail fast with ImpostorBakeError
    monkeypatch.setattr("core.impostor.sanitize_filename", lambda _name: "../../../outside")
    with pytest.raises(ImpostorBakeError, match="outside export directory"):
        clear_stale_impostor_masters(str(tmp_path), "Hero")

    # Unlink failure must raise ImpostorBakeError instead of silently ignoring
    monkeypatch.setattr("core.impostor.sanitize_filename", lambda name: name)
    stale_orm = tmp_path / "T_Hero_Impostor_ORM_Master.png"
    stale_orm.write_bytes(b"PNG")

    def _deny_unlink(self: Path, missing_ok: bool = False) -> None:
        raise PermissionError("locked")

    monkeypatch.setattr(Path, "unlink", _deny_unlink)
    with pytest.raises(ImpostorBakeError, match="Failed removing stale impostor master"):
        clear_stale_impostor_masters(str(tmp_path), "Hero")


def test_bind_baked_textures_reuses_and_reloads_existing_images(tmp_path, monkeypatch):
    """Verify bind_baked_textures_to_material passes check_existing=True and reloads existing images."""
    from unittest.mock import MagicMock
    import core.impostor as imp_mod

    monkeypatch.setattr(imp_mod, "bpy", MagicMock())
    bdata = MockBlendData()
    mat = MockMaterial("M_Rebake_Impostor")
    mat.use_nodes = True
    assert mat.node_tree is not None

    t_base = mat.node_tree.nodes.new("ShaderNodeTexImage")
    t_base.name = "Tex_BaseColor"
    t_base.type = "TEX_IMAGE"

    base_file = tmp_path / "base.png"
    base_file.write_bytes(b"PNG")

    ImpostorManager.bind_baked_textures_to_material(mat, base_color_path=str(base_file), blend_data=bdata)
    first_img = t_base.image
    assert first_img is not None
    assert first_img.reload.call_count == 1

    ImpostorManager.bind_baked_textures_to_material(mat, base_color_path=str(base_file), blend_data=bdata)
    assert t_base.image is first_img
    assert first_img.reload.call_count == 2


def test_generate_impostor_cleans_stale_mesh_and_logs_octahedral_mode(caplog, monkeypatch):
    """Verify regenerating an impostor removes orphaned stale mesh datablocks and logs octahedral mode."""
    import logging
    from unittest.mock import MagicMock
    import core.impostor as imp_mod

    monkeypatch.setattr(imp_mod, "bpy", MagicMock())
    monkeypatch.setattr(imp_mod.ImpostorMeshBuilder, "build_octahedral_cutout_polygon", lambda **_kw: MagicMock())

    bdata = MagicMock()
    bdata.collections.get.return_value = MagicMock()
    stale_mesh = MagicMock(users=0)
    stale_mesh.name = "Hero_LOD_Impostor_Mesh"
    stale_obj = MagicMock(data=stale_mesh)
    bdata.objects.get.return_value = stale_obj
    bdata.meshes.get.return_value = stale_mesh
    bdata.meshes.new.return_value = MagicMock()
    bdata.objects.new.return_value = MagicMock()
    bdata.materials.get.return_value = None
    bdata.materials.new.return_value = MagicMock()

    src_mesh = MagicMock()
    src_mesh.bound_box = [(-1.0, -1.0, 0.0), (1.0, 1.0, 2.0)]
    src_mesh.matrix_world = None

    with caplog.at_level(logging.INFO, logger="core.impostor"):
        res = ImpostorManager.generate_impostor_for_objects(
            [src_mesh],
            "Hero",
            mode="OCTAHEDRAL_HEMI",
            grid_size=8,
            blend_data=bdata,
        )

    assert res is not None
    bdata.objects.remove.assert_called_once_with(stale_obj, do_unlink=True)
    bdata.meshes.remove.assert_called_once_with(stale_mesh)
    assert any("octahedral 8x8" in rec.message for rec in caplog.records)
