"""Unit tests for core.impostor_selected_baker."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from core.exceptions import DependencyInjectionError, ImpostorBakeError
from core.impostor_selected_baker import (
    _BakeRenderSnapshot,
    _activate_bake_selection,
    _capture_view_layer_selection,
    _prepare_bake_images,
    _prepare_target_impostor_bake_node,
    bake_selected_to_active_impostor,
)


def _make_scene_for_selected_bake(
    *, device: str = "GPU", use_clear: bool = False
) -> tuple[MagicMock, MagicMock, MagicMock]:
    cycles = MagicMock()
    cycles.samples = 64
    cycles.use_denoising = True
    cycles.device = device

    bk = MagicMock()
    bk.use_selected_to_active = False
    bk.margin = 16
    bk.target = "IMAGE_TEXTURES"
    bk.cage_extrusion = 0.5
    bk.max_ray_distance = 1.0
    bk.use_pass_direct = True
    bk.use_pass_indirect = True
    bk.use_pass_color = False
    bk.normal_space = "OBJECT"
    bk.use_clear = use_clear

    scene = MagicMock()
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.film_transparent = False
    scene.render.bake = bk
    scene.cycles = cycles
    scene.view_layers = []
    scene.objects = []
    return scene, cycles, bk


def test_selected_bake_requires_explicit_blend_data(tmp_path: Path) -> None:
    """Rejects None blend_data immediately before touching bpy."""
    with pytest.raises(DependencyInjectionError, match="blend_data"):
        bake_selected_to_active_impostor(
            mesh_objs=[],
            target_impostor=MagicMock(),
            base_name="Asset",
            output_dir=str(tmp_path),
            atlas_resolution=64,
            max_span=2.0,
            configure_cycles_fn=lambda *_a, **_k: ("CYCLES", []),
            set_render_engine_fn=lambda *_a: None,
            context=None,
            blend_data=None,  # type: ignore[arg-type]
        )


def test_selected_bake_snapshot_restores_cycles_device_clear_and_hide_render_on_failure(tmp_path: Path) -> None:
    """Restores cycles.device, bk.use_clear, and mesh hide_render even on ValueError (res <= 0) or RuntimeError."""
    scene, cycles, bk = _make_scene_for_selected_bake(device="GPU", use_clear=False)
    src_obj = MagicMock()
    src_obj.hide_render = True
    src_obj.hide_viewport = False
    target_obj = MagicMock()
    target_obj.hide_viewport = True

    ctx = MagicMock()
    ctx.scene = scene
    ctx.view_layer = None
    ctx.temp_override.return_value = nullcontext()

    bdata = MagicMock()
    bdata.scenes = [scene]
    bdata.images = MagicMock()

    set_engines: list[str] = []

    def _set_engine(sc: object, eng: str) -> None:
        set_engines.append(eng)
        scene.render.engine = eng

    with patch("core.impostor_selected_baker.bpy", MagicMock()):
        with pytest.raises(ImpostorBakeError, match="positive integer"):
            bake_selected_to_active_impostor(
                mesh_objs=[src_obj],
                target_impostor=target_obj,
                base_name="Asset",
                output_dir=str(tmp_path),
                atlas_resolution=0,
                max_span=2.0,
                configure_cycles_fn=lambda *_a, **_k: setattr(cycles, "device", "CPU") or ("CYCLES", ["CPU"]),
                set_render_engine_fn=_set_engine,
                context=ctx,
                blend_data=bdata,
            )

    assert scene.render.engine == "BLENDER_WORKBENCH"
    assert cycles.device == "GPU"
    assert cycles.samples == 64
    assert cycles.use_denoising is True
    assert bk.use_clear is False
    assert src_obj.hide_render is True
    assert target_obj.hide_viewport is True
    assert set_engines == ["CYCLES", "BLENDER_WORKBENCH"]


def test_bake_render_snapshot_capture_and_restore_roundtrip() -> None:
    """Captures and restores Cycles, BakeSettings, and object hide_render state faithfully."""
    scene, cycles, bk = _make_scene_for_selected_bake(device="GPU", use_clear=True)
    obj = SimpleNamespace(hide_render=True)
    snap = _BakeRenderSnapshot.capture(scene, [obj])  # type: ignore[list-item]

    cycles.device = "CPU"
    cycles.samples = 1
    cycles.use_denoising = False
    bk.use_clear = False
    bk.normal_space = "TANGENT"
    obj.hide_render = False
    scene.render.film_transparent = True

    restored: list[str] = []
    snap.restore(scene, lambda _s, eng: restored.append(eng))
    assert cycles.device == "GPU"
    assert cycles.samples == 64
    assert cycles.use_denoising is True
    assert bk.use_clear is True
    assert bk.normal_space == "OBJECT"
    assert obj.hide_render is True
    assert scene.render.film_transparent is False
    assert restored == ["BLENDER_WORKBENCH"]


def test_prepare_bake_images_tracks_partial_creation_before_failure() -> None:
    """Tracks each newly allocated bake image immediately so partial failures can unlink created images."""
    created_imgs: list[MagicMock] = []

    def _new_img(name: str, **_kwargs: object) -> MagicMock:
        if name.startswith("__om_rough_"):
            raise RuntimeError("out of image memory")
        img = MagicMock(name=name)
        created_imgs.append(img)
        return img

    bdata_imgs = MagicMock()
    bdata_imgs.new.side_effect = _new_img
    temp_images: list[MagicMock] = []

    with pytest.raises(RuntimeError, match="out of image memory"):
        _prepare_bake_images(bdata_imgs, "Tree", 64, temp_images)  # type: ignore[arg-type]

    assert len(temp_images) == 2
    assert temp_images == created_imgs


def test_prepare_target_impostor_bake_node_reuses_empty_slot_zero_and_mutes_unbound() -> None:
    """Assigns new material to Blender 5.x empty slot [None] at index 0 and mutes unbound TEX_IMAGE nodes."""
    new_mat = MagicMock()
    new_mat.node_tree.nodes = MagicMock()

    unbound_node = MagicMock(type="TEX_IMAGE", image=None, mute=False)
    bound_node = MagicMock(type="TEX_IMAGE", image=MagicMock(), mute=False)
    bake_slot = MagicMock(type="TEX_IMAGE", image=None, mute=False)
    new_mat.node_tree.nodes.new.return_value = bake_slot
    new_mat.node_tree.nodes.__iter__.return_value = iter([unbound_node, bound_node, bake_slot])

    bdata = MagicMock()
    bdata.materials.new.return_value = new_mat

    imp_mesh = SimpleNamespace(materials=[None])
    imp_obj = SimpleNamespace(data=imp_mesh)

    with pytest.raises(DependencyInjectionError, match="blend_data"):
        _prepare_target_impostor_bake_node(imp_obj, "Imp", blend_data=None)  # type: ignore[arg-type]

    _nodes, slot, _orig_active, muted = _prepare_target_impostor_bake_node(
        imp_obj,  # type: ignore[arg-type]
        "Imp",
        blend_data=bdata,
    )
    assert slot is bake_slot
    assert imp_mesh.materials == [new_mat]
    assert len(imp_mesh.materials) == 1
    assert unbound_node.mute is True
    assert bound_node.mute is False
    assert muted == [(unbound_node, False)]


def test_capture_and_activate_view_layer_selection_uses_rna_without_select_all() -> None:
    """Uses RNA ViewLayer select_get/select_set and active assignment without bpy.ops.object.select_all."""
    existing_obj = MagicMock()
    existing_obj.select_get.return_value = True
    src_obj = MagicMock(hide_viewport=True, hide_render=True)
    src_obj.select_get.return_value = False
    target_obj = MagicMock(hide_viewport=True)
    target_obj.select_get.return_value = False

    vl = MagicMock()
    vl.objects.active = existing_obj
    scene = MagicMock()
    scene.objects = [existing_obj, src_obj, target_obj]
    scene.view_layers = [vl]
    ctx = MagicMock()
    ctx.view_layer = vl

    captured_vl, orig_active, orig_selected = _capture_view_layer_selection(scene, ctx)
    assert captured_vl is vl
    assert orig_active is existing_obj
    assert orig_selected == [existing_obj]

    orig_vis = _activate_bake_selection(scene, captured_vl, [src_obj], target_obj)
    assert orig_vis == [(src_obj, True), (target_obj, True)]
    assert src_obj.hide_viewport is False
    assert src_obj.hide_render is False
    assert target_obj.hide_viewport is False
    existing_obj.select_set.assert_called_once_with(False, view_layer=vl)
    src_obj.select_set.assert_called_once_with(True, view_layer=vl)
    target_obj.select_set.assert_called_once_with(True, view_layer=vl)
    assert vl.objects.active is target_obj
