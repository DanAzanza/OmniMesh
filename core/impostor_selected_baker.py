"""Cycles Selected-to-Active Impostor Texture Atlas Baker for OmniMesh."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
import logging
import os
from typing import TYPE_CHECKING, Protocol, cast

import numpy as np

from .compat import set_colorspace_name, set_image_generated_color
from .exceptions import ImpostorBakeError
from .impostor_rig import _restore_impostor_bake_state

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import bpy
    from bpy.types import BlendData
else:
    try:
        import bpy
    except ImportError:
        bpy = None
    BlendData = object


class _CyclesSettingsProto(Protocol):
    samples: int
    use_denoising: bool


class _PixelsForeachSetProto(Protocol):
    def foreach_set(self, seq: object) -> None: ...


class _BpyAppProto(Protocol):
    background: bool


class _BpyObjectOpsProto(Protocol):
    def select_all(self, *, action: str) -> object: ...
    def bake(self, *, type: str) -> object: ...


class _BpyOpsProto(Protocol):
    object: _BpyObjectOpsProto


class _BpyRuntimeProto(Protocol):
    app: _BpyAppProto | None
    ops: _BpyOpsProto


def _resolve_scene_and_images(
    ctx: bpy.types.Context | None,
    blend_data: BlendData,
) -> tuple[bpy.types.Scene | None, bpy.types.BlendDataImages | None]:
    bdata_scenes = blend_data.scenes if blend_data else None
    scene = (ctx.scene if ctx else None) or (bdata_scenes[0] if bdata_scenes and len(bdata_scenes) > 0 else None)
    bdata_imgs = blend_data.images if blend_data else None
    return scene, bdata_imgs


def _prepare_bake_images(
    bdata_imgs: bpy.types.BlendDataImages,
    base_name: str,
    res: int,
    temp_images: list[bpy.types.Image],
) -> tuple[bpy.types.Image, bpy.types.Image, bpy.types.Image, bpy.types.Image]:
    """Creates temporary float/byte bake target images with proper OCIO colorspaces."""
    img_diff = bdata_imgs.new(f"__om_diff_{base_name}", width=res, height=res, alpha=True)
    set_colorspace_name(img_diff.colorspace_settings, "sRGB")
    set_image_generated_color(img_diff, (0.0, 0.0, 0.0, 0.0))

    img_norm = bdata_imgs.new(f"__om_norm_{base_name}", width=res, height=res, alpha=True)
    set_colorspace_name(img_norm.colorspace_settings, "Non-Color")
    set_image_generated_color(img_norm, (0.5, 0.5, 1.0, 0.0))

    img_rough = bdata_imgs.new(f"__om_rough_{base_name}", width=res, height=res, alpha=True)
    set_colorspace_name(img_rough.colorspace_settings, "Non-Color")

    img_ao = bdata_imgs.new(f"__om_ao_{base_name}", width=res, height=res, alpha=True)
    set_colorspace_name(img_ao.colorspace_settings, "Non-Color")

    temp_images.extend([img_diff, img_norm, img_rough, img_ao])
    return img_diff, img_norm, img_rough, img_ao


def _prepare_target_impostor_bake_node(
    target_impostor: bpy.types.Object,
    base_name: str,
    *,
    blend_data: BlendData,
) -> tuple[bpy.types.Nodes, bpy.types.ShaderNodeTexImage, bpy.types.Node | None, list[tuple[bpy.types.Node, bool]]]:
    """Creates an active ShaderNodeTexImage slot on the impostor material and mutes unbound image nodes."""
    imp_data = cast("bpy.types.Mesh | None", target_impostor.data)
    mat = imp_data.materials[0] if (imp_data and imp_data.materials) else None
    bdata_mats = blend_data.materials if blend_data else None
    if not mat and bdata_mats:
        mat = bdata_mats.new(name=f"M_{base_name}_Impostor")
        if imp_data and imp_data.materials is not None:
            imp_data.materials.append(mat)

    if not mat:
        raise ImpostorBakeError(f"Failed creating target impostor material for '{base_name}'.")

    mat.use_nodes = True
    if not mat.node_tree:
        raise ImpostorBakeError("Target impostor material has no node tree.")

    nodes = mat.node_tree.nodes
    orig_active_node = nodes.active
    bake_slot = cast("bpy.types.ShaderNodeTexImage", nodes.new("ShaderNodeTexImage"))
    nodes.active = bake_slot

    muted_unbound_nodes: list[tuple[bpy.types.Node, bool]] = []
    for node in nodes:
        if node != bake_slot and node.type == "TEX_IMAGE" and cast("bpy.types.ShaderNodeTexImage", node).image is None:
            muted_unbound_nodes.append((node, bool(node.mute)))
            node.mute = True

    return nodes, bake_slot, orig_active_node, muted_unbound_nodes


def _execute_selected_to_active_passes(
    ctx: bpy.types.Context | None,
    bpy_rt: _BpyRuntimeProto,
    bk: bpy.types.BakeSettings,
    mesh_objs: list[bpy.types.Object],
    target_impostor: bpy.types.Object,
    bake_slot: bpy.types.ShaderNodeTexImage,
    base_name: str,
    output_dir: str,
    images: tuple[bpy.types.Image, bpy.types.Image, bpy.types.Image, bpy.types.Image],
) -> dict[str, str]:
    """Runs Cycles Selected-to-Active bakes for BaseColor, Tangent Normal, Roughness, and AO."""
    img_diff, img_norm, img_rough, img_ao = images
    results: dict[str, str] = {}
    override_ctx = (
        ctx.temp_override(
            active_object=target_impostor,
            selected_objects=[*mesh_objs, target_impostor],
            selected_editable_objects=[*mesh_objs, target_impostor],
        )
        if ctx is not None
        else nullcontext()
    )
    with override_ctx:
        bake_slot.image = img_diff
        bk.use_pass_direct, bk.use_pass_indirect, bk.use_pass_color = False, False, True
        bpy_rt.ops.object.bake(type="DIFFUSE")
        base_path = os.path.join(output_dir, f"T_{base_name}_Impostor_BaseColor.png")
        img_diff.filepath_raw, img_diff.file_format = base_path, "PNG"
        img_diff.save()
        results["BaseColor"] = base_path

        bake_slot.image, bk.normal_space = img_norm, "TANGENT"
        bpy_rt.ops.object.bake(type="NORMAL")
        norm_path = os.path.join(output_dir, f"T_{base_name}_Impostor_Normal.png")
        img_norm.filepath_raw, img_norm.file_format = norm_path, "PNG"
        img_norm.save()
        results["Normal"] = norm_path

        bake_slot.image = img_rough
        bpy_rt.ops.object.bake(type="ROUGHNESS")

        bake_slot.image = img_ao
        bpy_rt.ops.object.bake(type="AO")

    return results


def _pack_and_save_orm_image(
    bdata_imgs: bpy.types.BlendDataImages,
    base_name: str,
    output_dir: str,
    res: int,
    img_diff: bpy.types.Image,
    img_rough: bpy.types.Image,
    img_ao: bpy.types.Image,
    temp_images: list[bpy.types.Image],
) -> str:
    """Packs AO (R), Roughness (G), and Alpha (A) buffers into T_{base_name}_Impostor_ORM.png."""
    base_pix, rough_pix, ao_pix = (np.empty(res * res * 4, dtype=np.float32) for _ in range(3))
    img_diff.pixels.foreach_get(base_pix)
    img_rough.pixels.foreach_get(rough_pix)
    img_ao.pixels.foreach_get(ao_pix)

    orm_pix = np.zeros((res, res, 4), dtype=np.float32)
    orm_pix[:, :, 0] = ao_pix.reshape((res, res, 4))[:, :, 0]
    orm_pix[:, :, 1] = rough_pix.reshape((res, res, 4))[:, :, 0]
    orm_pix[:, :, 3] = base_pix.reshape((res, res, 4))[:, :, 3]

    img_orm = bdata_imgs.new(f"__om_orm_{base_name}", width=res, height=res, alpha=True)
    temp_images.append(img_orm)
    set_colorspace_name(img_orm.colorspace_settings, "Non-Color")
    cast(_PixelsForeachSetProto, img_orm.pixels).foreach_set(orm_pix.flatten())
    orm_path = os.path.join(output_dir, f"T_{base_name}_Impostor_ORM.png")
    img_orm.filepath_raw, img_orm.file_format = orm_path, "PNG"
    img_orm.save()
    return orm_path


def bake_selected_to_active_impostor(
    mesh_objs: list[bpy.types.Object],
    target_impostor: bpy.types.Object,
    base_name: str,
    output_dir: str,
    atlas_resolution: int,
    max_span: float,
    *,
    configure_cycles_fn: Callable[..., tuple[str, list[str]]],
    set_render_engine_fn: Callable[[bpy.types.Scene, str], None],
    context: bpy.types.Context | None,
    blend_data: BlendData,
    bpy_mod: object | None = None,
) -> dict[str, str]:
    """Bakes BaseColor, Tangent Normal, and ORM maps via Cycles Selected-to-Active."""
    active_bpy = bpy_mod if bpy_mod is not None else bpy
    if active_bpy is None:
        return {}
    bpy_rt = cast(_BpyRuntimeProto, active_bpy)

    scene, bdata_imgs = _resolve_scene_and_images(context, blend_data)
    if not scene or not bdata_imgs:
        return {}

    orig_engine = scene.render.engine
    orig_film_transparent = scene.render.film_transparent
    cycles = cast("_CyclesSettingsProto | None", getattr(scene, "cycles", None))
    orig_samples = cycles.samples if cycles else None
    orig_denoising = cycles.use_denoising if cycles else None
    bk = scene.render.bake
    orig_bk_state = (
        bk.use_selected_to_active,
        bk.margin,
        bk.target,
        bk.cage_extrusion,
        bk.max_ray_distance,
        bk.use_pass_direct,
        bk.use_pass_indirect,
        bk.use_pass_color,
        bk.normal_space,
    )

    vl = context.view_layer if context else None
    if not vl and scene.view_layers and len(scene.view_layers) > 0:
        vl = scene.view_layers[0]
    orig_active_obj = vl.objects.active if (vl and vl.objects is not None) else None
    orig_selected = [o for o in scene.objects if vl is not None and o.select_get(view_layer=vl)]

    orig_vis: list[tuple[bpy.types.Object, bool]] = []
    bake_slot: bpy.types.ShaderNodeTexImage | None = None
    orig_active_node: bpy.types.Node | None = None
    nodes: bpy.types.Nodes | None = None
    muted_unbound_nodes: list[tuple[bpy.types.Node, bool]] = []
    temp_images: list[bpy.types.Image] = []

    def _restore_render() -> None:
        (
            bk.use_selected_to_active,
            bk.margin,
            bk.target,
            bk.cage_extrusion,
            bk.max_ray_distance,
            bk.use_pass_direct,
            bk.use_pass_indirect,
            bk.use_pass_color,
            bk.normal_space,
        ) = orig_bk_state
        if cycles:
            if orig_samples is not None:
                cycles.samples = orig_samples
            if orig_denoising is not None:
                cycles.use_denoising = orig_denoising
        scene.render.film_transparent = orig_film_transparent
        set_render_engine_fn(scene, orig_engine)

    try:
        set_render_engine_fn(scene, "CYCLES")
        configure_cycles_fn(scene, context=context)

        is_bg = bool(bpy_rt.app.background) if bpy_rt.app else False
        if cycles:
            cycles.samples = 1 if is_bg else 16
            cycles.use_denoising = not is_bg
        scene.render.film_transparent = True

        for obj in mesh_objs + [target_impostor]:
            orig_vis.append((obj, obj.hide_viewport))
            obj.hide_viewport = False

        bpy_rt.ops.object.select_all(action="DESELECT")
        for obj in mesh_objs:
            obj.select_set(True)
        target_impostor.select_set(True)
        if vl and vl.objects is not None:
            vl.objects.active = target_impostor

        bk.use_selected_to_active, bk.margin, bk.target = True, 4, "IMAGE_TEXTURES"
        bk.cage_extrusion, bk.max_ray_distance = max(1.0, max_span * 1.0), max(4.0, max_span * 2.5)
        images = _prepare_bake_images(bdata_imgs, base_name, atlas_resolution, temp_images)
        nodes, bake_slot, orig_active_node, muted_unbound_nodes = _prepare_target_impostor_bake_node(
            target_impostor, base_name, blend_data=blend_data
        )
        results = _execute_selected_to_active_passes(
            context, bpy_rt, bk, mesh_objs, target_impostor, bake_slot, base_name, output_dir, images
        )
        results["ORM"] = _pack_and_save_orm_image(
            bdata_imgs, base_name, output_dir, atlas_resolution, images[0], images[2], images[3], temp_images
        )
        return results
    except (RuntimeError, ValueError, OSError) as b_err:
        raise ImpostorBakeError(f"Selected-to-active impostor bake failed for '{base_name}': {b_err}") from b_err
    finally:
        _restore_impostor_bake_state(
            muted_unbound_nodes=muted_unbound_nodes,
            nodes=nodes,
            bake_slot=bake_slot,
            orig_active_node=orig_active_node,
            temp_images=temp_images,
            bdata_imgs=bdata_imgs,
            orig_vis=orig_vis,
            vl=vl,
            scene=scene,
            orig_selected=orig_selected,
            orig_active_obj=orig_active_obj,
            restore_render_fn=_restore_render,
        )
