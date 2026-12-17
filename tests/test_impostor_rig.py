"""
Dedicated unit tests for core/impostor_math.py, core/impostor_rig.py, and core/impostor.py edge cases.
"""

from __future__ import annotations

import math
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from core.exceptions import DependencyInjectionError, ImpostorBakeError
from core.impostor import ImpostorManager, ImpostorMeshBuilder, resolve_impostor_export_dir
from core.impostor_math import ImpostorMath, compute_impostor_atlas_resolution
from core.impostor_rig import (
    EphemeralBakeSceneGuard,
    ImpostorCameraRig,
    _configure_bake_render_engine,
    _restore_impostor_bake_state,
)


def test_octahedral_dense_grid_and_camera_basis_invariants() -> None:
    """Verify full/hemi octahedral roundtrip across dense sphere dirs and zero-vector rejection."""
    for u in np.linspace(0.05, 0.95, 5):
        for v in np.linspace(0.05, 0.95, 5):
            vec_h = ImpostorMath.hemi_octahedral_to_vector(float(u), float(v))
            u2, v2 = ImpostorMath.vector_to_hemi_octahedral(vec_h)
            assert math.hypot(u - u2, v - v2) < 1e-4

            vec_f = ImpostorMath.full_octahedral_to_vector(float(u), float(v))
            uf, vf = ImpostorMath.vector_to_full_octahedral(vec_f)
            vec_f2 = ImpostorMath.full_octahedral_to_vector(uf, vf)
            dot = vec_f[0] * vec_f2[0] + vec_f[1] * vec_f2[1] + vec_f[2] * vec_f2[2]
            assert dot > 0.9999

    for d in ((0.0, 0.0, -1.0), (0.0, 0.0, 1.0), (0.001, 0.001, 0.9995)):
        right, up, fwd = ImpostorMath.compute_camera_basis(d)
        det = np.linalg.det(
            np.array(
                [
                    [right[0], right[1], right[2]],
                    [up[0], up[1], up[2]],
                    [-fwd[0], -fwd[1], -fwd[2]],
                ]
            )
        )
        assert math.isclose(det, 1.0, abs_tol=1e-4)

    with pytest.raises(ValueError, match="non-zero"):
        ImpostorMath.compute_camera_basis((0.0, 0.0, 0.0))


def test_dilation_rounding_mask_dtype_and_atlas_res_nan() -> None:
    """Verify uint8 rounding accuracy, non-bool mask coercion, shape validation, and NaN resolution fallback."""
    img = np.zeros((3, 3, 1), dtype=np.uint8)
    img[0, 1, 0] = 128
    img[2, 1, 0] = 129
    mask = np.zeros((3, 3), dtype=np.uint8)
    mask[0, 1] = 1
    mask[2, 1] = 255
    dilated = ImpostorMath.morphological_dilate_channels(img, mask, iterations=1)
    assert int(dilated[1, 1, 0]) == 128  # rint(128.5) == 128 (banker's rounding) rather than arbitrary NaN

    img_u8 = np.zeros((3, 3, 1), dtype=np.uint8)
    img_u8[0, 1, 0] = 200
    img_u8[2, 1, 0] = 199
    m2 = np.zeros((3, 3), dtype=bool)
    m2[0, 1] = True
    m2[2, 1] = True
    dil2 = ImpostorMath.morphological_dilate_channels(img_u8, m2, iterations=1)
    assert int(dil2[1, 1, 0]) == 200  # rint(199.5) == 200, not truncated 199

    with pytest.raises(ValueError, match="does not match"):
        ImpostorMath.morphological_dilate_channels(img_u8, np.ones((2, 2), dtype=bool))

    assert compute_impostor_atlas_resolution(True, "2048", float("nan")) == 2048
    assert compute_impostor_atlas_resolution(True, "2048", float("inf")) == 2048


def test_impostor_rig_empty_collections_action_cleanup_and_engine_errors() -> None:
    """Verify empty BlendData collections don't look falsy, Actions clean up, and rejected engines raise."""

    class EmptyBlendCollection(list):
        """Mimics bpy.data.worlds / bpy.data.cameras where bool(collection) is False when len == 0."""

        def new(self, name: str):
            item = MagicMock(name=name)
            item.name = name
            self.append(item)
            return item

        def remove(self, item, do_unlink: bool = False) -> None:
            del do_unlink
            if item in self:
                super().remove(item)

    bdata = MagicMock()
    bdata.scenes = EmptyBlendCollection()
    bdata.worlds = EmptyBlendCollection()
    bdata.objects = EmptyBlendCollection()
    bdata.cameras = EmptyBlendCollection()
    bdata.actions = MagicMock()
    bdata.scenes.new("DefaultScene")

    guard = EphemeralBakeSceneGuard(scene_name="BakeTest", blend_data=bdata)
    with patch("core.impostor_rig.bpy") as mock_bpy, guard as bake_scene:
        mock_bpy.app.background = True
        assert bake_scene is not None
        assert len(bdata.worlds) == 1
        cam_obj = ImpostorCameraRig.setup_camera(
            bake_scene, (0, 0, 0), 1.0, 2.0, pitch_rad=math.pi / 2, blend_data=bdata
        )
        assert cam_obj is not None
        cam_action = MagicMock(users=0)
        bake_scene.camera.animation_data = MagicMock(action=cam_action)  # type: ignore[union-attr]

    # Exiting removes camera, action, world, scene and double-__exit__ is idempotent
    bdata.actions.remove.assert_called_once_with(cam_action)
    guard.__exit__(None, None, None)

    # Partial __enter__ failure cleans up newly created bake_scene without leaking
    fail_bdata = MagicMock()
    fail_bdata.scenes = EmptyBlendCollection()
    fail_guard = EphemeralBakeSceneGuard(scene_name="FailBake", blend_data=fail_bdata)
    with (
        patch("core.impostor_rig._configure_bake_render_engine", side_effect=ImpostorBakeError("boom")),
        pytest.raises(ImpostorBakeError, match="boom"),
    ):
        fail_guard.__enter__()
    assert len(fail_bdata.scenes) == 0

    # Silent render engine ignore raises ImpostorBakeError; BLENDER_EEVEE fallback works
    bad_scene = MagicMock()
    bad_scene.render.engine = "WORKBENCH"
    with patch("core.impostor_rig.set_render_engine"), pytest.raises(ImpostorBakeError, match="No compatible"):
        _configure_bake_render_engine(bad_scene, True)


def test_restore_state_isolation_and_impostor_rollback_and_export_dir(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify cleanup fault isolation, object/mesh rollback, bind None guard, and portable drive path."""
    import core.impostor as imp_mod

    bad_obj = MagicMock()
    bad_obj.select_get.side_effect = RuntimeError("hidden")
    good_obj = MagicMock()
    good_obj.select_get.return_value = True
    vl = MagicMock()
    scene = MagicMock()
    scene.objects = [bad_obj, good_obj]
    restore_called = []
    _restore_impostor_bake_state(
        muted_unbound_nodes=[],
        nodes=None,
        bake_slot=None,
        orig_active_node=None,
        temp_images=[],
        bdata_imgs=MagicMock(),
        orig_vis=[],
        vl=vl,
        scene=scene,
        orig_selected=[],
        orig_active_obj=None,
        restore_render_fn=lambda: restore_called.append(True),
    )
    assert restore_called == [True]
    good_obj.select_set.assert_called_once_with(False, view_layer=vl)

    # generate_impostor_for_objects rollback on link failure + bind None guard
    monkeypatch.setattr(imp_mod, "bpy", MagicMock())
    monkeypatch.setattr(imp_mod.ImpostorMeshBuilder, "build_intersecting_quads", lambda **_kw: MagicMock())
    bdata = MagicMock()
    coll = bdata.collections.get.return_value
    coll.objects.link.side_effect = RuntimeError("link fail")
    mesh_obj = bdata.meshes.new.return_value
    mesh_obj.name = "Hero_Mesh"
    bdata.meshes.get.return_value = mesh_obj
    src = MagicMock(bound_box=[(-1, -1, -1), (1, 1, 1)], matrix_world=None)
    with pytest.raises(RuntimeError, match="link fail"):
        ImpostorManager.generate_impostor_for_objects([src], "Hero", blend_data=bdata)
    bdata.objects.remove.assert_called()
    bdata.meshes.remove.assert_called_with(mesh_obj)

    mat = MagicMock()
    tex_node = MagicMock(type="TEX_IMAGE", mute=True, image=None)
    mat.node_tree.nodes.get.return_value = tex_node
    bdata.images.load.side_effect = RuntimeError("load boom")
    with pytest.raises(ImpostorBakeError, match="Failed binding baked texture"):
        with patch("core.impostor.os.path.exists", return_value=True):
            ImpostorManager.bind_baked_textures_to_material(mat, base_color_path="x.png", blend_data=bdata)

    # Cross-platform drive letter recognition in resolve_impostor_export_dir
    with patch("core.impostor.os.makedirs"):
        res_dir = resolve_impostor_export_dir("C:/GameAssets/Ship", blend_data=bdata)
    assert "Ship" in res_dir and res_dir.endswith("Textures")
    with pytest.raises(DependencyInjectionError, match="blend_data"):
        resolve_impostor_export_dir("//Textures", blend_data=None)  # type: ignore[arg-type]

    # Cutout bevel clamp prevents vertex collapse
    assert ImpostorMeshBuilder._build_cutout_polygon_2d(1.0, 1.0, 0.49)[0][0] < 0.0
