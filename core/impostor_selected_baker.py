"""Cycles Selected-to-Active Impostor Texture Atlas Baker for OmniMesh."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
import logging
import os
from typing import TYPE_CHECKING, Literal, Protocol, cast

import numpy as np

from .compat import get_scene_cycles, set_colorspace_name, set_image_generated_color
from .exceptions import DependencyInjectionError, ImpostorBakeError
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


class _PixelsForeachSetProto(Protocol):
    def foreach_set(self, seq: object) -> None: ...


class _BpyAppProto(Protocol):
    background: bool


class _BpyObjectOpsProto(Protocol):
    def bake(self, *, type: str) -> object: ...


class _BpyOpsProto(Protocol):
    object: _BpyObjectOpsProto


class _BpyRuntimeProto(Protocol):
    app: _BpyAppProto | None
    ops: _BpyOpsProto


@dataclass(frozen=True)
class _BakeRenderSnapshot:
    """Captures and restores scene/Cycles/bake/hide_render settings around selected-to-active baking."""

    engine: str
    film_transparent: bool
    samples: int | None
    use_denoising: bool | None
    cycles_device: str | None
    use_selected_to_active: bool
    margin: int
    target: Literal["IMAGE_TEXTURES", "VERTEX_COLORS"]
    cage_extrusion: float
    max_ray_distance: float
    use_pass_direct: bool
    use_pass_indirect: bool
    use_pass_color: bool
    normal_space: Literal["OBJECT", "TANGENT"]
    use_clear: bool
    orig_hide_render: list[tuple[bpy.types.Object, bool]]

    @classmethod
    def capture(cls, scene: bpy.types.Scene, mesh_objs: list[bpy.types.Object]) -> _BakeRenderSnapshot:
        """Records current Cycles, BakeSettings, and object hide_render state."""
        cycles = get_scene_cycles(scene)
        bk = scene.render.bake
        return cls(
            engine=scene.render.engine,
            film_transparent=scene.render.film_transparent,
            samples=cycles.samples if cycles else None,
            use_denoising=cycles.use_denoising if cycles else None,
            cycles_device=cycles.device if cycles else None,
            use_selected_to_active=bk.use_selected_to_active,
            margin=bk.margin,
            target=bk.target,
            cage_extrusion=bk.cage_extrusion,
            max_ray_distance=bk.max_ray_distance,
            use_pass_direct=bk.use_pass_direct,
            use_pass_indirect=bk.use_pass_indirect,
            use_pass_color=bk.use_pass_color,
            normal_space=bk.normal_space,
            use_clear=bool(bk.use_clear),
            orig_hide_render=[(o, bool(o.hide_render)) for o in mesh_objs],
        )

    def restore(self, scene: bpy.types.Scene, set_render_engine_fn: Callable[[bpy.types.Scene, str], None]) -> None:
        """Restores all captured scene, Cycles, BakeSettings, and hide_render flags."""
        bk = scene.render.bake
        bk.use_selected_to_active = self.use_selected_to_active
        bk.margin = self.margin
        bk.target = self.target
        bk.cage_extrusion = self.cage_extrusion
        bk.max_ray_distance = self.max_ray_distance
        bk.use_pass_direct = self.use_pass_direct
        bk.use_pass_indirect = self.use_pass_indirect
        bk.use_pass_color = self.use_pass_color
        bk.normal_space = self.normal_space
        bk.use_clear = self.use_clear
        cycles = get_scene_cycles(scene)
        if cycles:
            if self.samples is not None:
                cycles.samples = self.samples
            if self.use_denoising is not None:
                cycles.use_denoising = self.use_denoising
            if self.cycles_device is not None:
                cycles.device = self.cycles_device
        for obj, orig_hr in self.orig_hide_render:
            obj.hide_render = orig_hr
        scene.render.film_transparent = self.film_transparent
        set_render_engine_fn(scene, self.engine)


def _resolve_scene_and_images(
    ctx: bpy.types.Context | None,
    blend_data: BlendData,
) -> tuple[bpy.types.Scene | None, bpy.types.BlendDataImages | None]:
    bdata_scenes = blend_data.scenes
    scene = (ctx.scene if ctx else None) or (
        bdata_scenes[0] if bdata_scenes is not None and len(bdata_scenes) > 0 else None
    )
    bdata_imgs = blend_data.images
    return scene, bdata_imgs


def _prepare_bake_images(
    bdata_imgs: bpy.types.BlendDataImages,
    base_name: str,
    res: int,
    temp_images: list[bpy.types.Image],
) -> tuple[bpy.types.Image, bpy.types.Image, bpy.types.Image, bpy.types.Image]:
    """Creates temporary bake target images, registering each immediately for guaranteed cleanup."""
    if res <= 0:
        raise ValueError("atlas_resolution must be a positive integer.")

    img_diff = bdata_imgs.new(f"__om_diff_{base_name}", width=res, height=res, alpha=True)
    temp_images.append(img_diff)
    set_colorspace_name(img_diff.colorspace_settings, "sRGB")
    set_image_generated_color(img_diff, (0.0, 0.0, 0.0, 0.0))

    img_norm = bdata_imgs.new(f"__om_norm_{base_name}", width=res, height=res, alpha=True)
    temp_images.append(img_norm)
    set_colorspace_name(img_norm.colorspace_settings, "Non-Color")
    set_image_generated_color(img_norm, (0.5, 0.5, 1.0, 0.0))

    img_rough = bdata_imgs.new(f"__om_rough_{base_name}", width=res, height=res, alpha=True)
    temp_images.append(img_rough)
    set_colorspace_name(img_rough.colorspace_settings, "Non-Color")

    img_ao = bdata_imgs.new(f"__om_ao_{base_name}", width=res, height=res, alpha=True)
    temp_images.append(img_ao)
    set_colorspace_name(img_ao.colorspace_settings, "Non-Color")
    return img_diff, img_norm, img_rough, img_ao


def _prepare_target_impostor_bake_node(
    target_impostor: bpy.types.Object,
    base_name: str,
    *,
    blend_data: BlendData,
) -> tuple[bpy.types.Nodes, bpy.types.ShaderNodeTexImage, bpy.types.Node | None, list[tuple[bpy.types.Node, bool]]]:
    """Creates an active ShaderNodeTexImage slot on the impostor material and mutes unbound image nodes."""
    if blend_data is None:
        raise DependencyInjectionError("blend_data must not be None.")

    imp_data = cast("bpy.types.Mesh | None", target_impostor.data)
    mat = imp_data.materials[0] if (imp_data and imp_data.materials) else None
    bdata_mats = blend_data.materials
    if not mat and bdata_mats is not None:
        mat = bdata_mats.new(name=f"M_{base_name}_Impostor")
        if imp_data and imp_data.materials is not None:
            if len(imp_data.materials) > 0 and imp_data.materials[0] is None:
                imp_data.materials[0] = mat
            else:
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
    """Packs AO (R), Roughness (G), and BaseColor Alpha (A) into ORM; Metallic (B) stays 0.0 in selected-to-active."""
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
    cast(_PixelsForeachSetProto, img_orm.pixels).foreach_set(orm_pix.ravel())
    orm_path = os.path.join(output_dir, f"T_{base_name}_Impostor_ORM.png")
    img_orm.filepath_raw, img_orm.file_format = orm_path, "PNG"
    img_orm.save()
    return orm_path


def _capture_view_layer_selection(
    scene: bpy.types.Scene, context: bpy.types.Context | None
) -> tuple[bpy.types.ViewLayer | None, bpy.types.Object | None, list[bpy.types.Object]]:
    """Captures active ViewLayer, active object, and selected objects."""
    vl = context.view_layer if context else None
    if not vl and scene.view_layers and len(scene.view_layers) > 0:
        vl = scene.view_layers[0]
    orig_active_obj = vl.objects.active if (vl and vl.objects is not None) else None
    orig_selected = [o for o in scene.objects if vl is not None and o.select_get(view_layer=vl)]
    return vl, orig_active_obj, orig_selected


def _activate_bake_selection(
    scene: bpy.types.Scene,
    vl: bpy.types.ViewLayer | None,
    mesh_objs: list[bpy.types.Object],
    target_impostor: bpy.types.Object,
) -> list[tuple[bpy.types.Object, bool]]:
    """Unhides participants and configures RNA ViewLayer selection for selected-to-active baking."""
    orig_vis: list[tuple[bpy.types.Object, bool]] = []
    for obj in [*mesh_objs, target_impostor]:
        orig_vis.append((obj, obj.hide_viewport))
        obj.hide_viewport = False
    for obj in mesh_objs:
        obj.hide_render = False

    if vl is not None:
        desired_ids = {id(o) for o in (*mesh_objs, target_impostor)}
        for o in scene.objects:
            if id(o) not in desired_ids and o.select_get(view_layer=vl):
                o.select_set(False, view_layer=vl)
        for obj in (*mesh_objs, target_impostor):
            obj.select_set(True, view_layer=vl)
        if vl.objects is not None:
            vl.objects.active = target_impostor
    else:
        for obj in (*mesh_objs, target_impostor):
            obj.select_set(True)
    return orig_vis


def _configure_selected_bake_scene(
    scene: bpy.types.Scene,
    context: bpy.types.Context | None,
    bpy_rt: _BpyRuntimeProto,
    max_span: float,
    configure_cycles_fn: Callable[..., tuple[str, list[str]]],
    set_render_engine_fn: Callable[[bpy.types.Scene, str], None],
) -> None:
    """Switches scene to Cycles selected-to-active bake configuration."""
    set_render_engine_fn(scene, "CYCLES")
    configure_cycles_fn(scene, context=context)

    is_bg = bool(bpy_rt.app.background) if bpy_rt.app else False
    cycles = get_scene_cycles(scene)
    if cycles:
        cycles.samples = 1 if is_bg else 16
        cycles.use_denoising = not is_bg
    scene.render.film_transparent = True

    bk = scene.render.bake
    bk.use_selected_to_active, bk.margin, bk.target, bk.use_clear = True, 4, "IMAGE_TEXTURES", True
    bk.cage_extrusion, bk.max_ray_distance = max(1.0, max_span * 1.0), max(4.0, max_span * 2.5)


def _run_selected_bake_passes(
    scene: bpy.types.Scene,
    context: bpy.types.Context | None,
    bpy_rt: _BpyRuntimeProto,
    bdata_imgs: bpy.types.BlendDataImages,
    mesh_objs: list[bpy.types.Object],
    target_impostor: bpy.types.Object,
    base_name: str,
    output_dir: str,
    atlas_resolution: int,
    bake_slot: bpy.types.ShaderNodeTexImage,
    temp_images: list[bpy.types.Image],
) -> dict[str, str]:
    images = _prepare_bake_images(bdata_imgs, base_name, atlas_resolution, temp_images)
    results = _execute_selected_to_active_passes(
        context, bpy_rt, scene.render.bake, mesh_objs, target_impostor, bake_slot, base_name, output_dir, images
    )
    results["ORM"] = _pack_and_save_orm_image(
        bdata_imgs, base_name, output_dir, atlas_resolution, images[0], images[2], images[3], temp_images
    )
    return results


def _execute_selected_bake_guarded(
    scene: bpy.types.Scene,
    bdata_imgs: bpy.types.BlendDataImages,
    mesh_objs: list[bpy.types.Object],
    target_impostor: bpy.types.Object,
    base_name: str,
    output_dir: str,
    atlas_resolution: int,
    max_span: float,
    bpy_rt: _BpyRuntimeProto,
    configure_cycles_fn: Callable[..., tuple[str, list[str]]],
    set_render_engine_fn: Callable[[bpy.types.Scene, str], None],
    context: bpy.types.Context | None,
    blend_data: BlendData,
) -> dict[str, str]:
    snapshot = _BakeRenderSnapshot.capture(scene, mesh_objs)
    vl, orig_active_obj, orig_selected = _capture_view_layer_selection(scene, context)
    orig_vis: list[tuple[bpy.types.Object, bool]] = []
    bake_slot: bpy.types.ShaderNodeTexImage | None = None
    orig_active_node: bpy.types.Node | None = None
    nodes: bpy.types.Nodes | None = None
    muted_unbound_nodes: list[tuple[bpy.types.Node, bool]] = []
    temp_images: list[bpy.types.Image] = []
    try:
        _configure_selected_bake_scene(scene, context, bpy_rt, max_span, configure_cycles_fn, set_render_engine_fn)
        orig_vis = _activate_bake_selection(scene, vl, mesh_objs, target_impostor)
        nodes, bake_slot, orig_active_node, muted_unbound_nodes = _prepare_target_impostor_bake_node(
            target_impostor, base_name, blend_data=blend_data
        )
        return _run_selected_bake_passes(
            scene,
            context,
            bpy_rt,
            bdata_imgs,
            mesh_objs,
            target_impostor,
            base_name,
            output_dir,
            atlas_resolution,
            bake_slot,
            temp_images,
        )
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
            restore_render_fn=lambda: snapshot.restore(scene, set_render_engine_fn),
        )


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
    if blend_data is None:
        raise DependencyInjectionError("blend_data must not be None.")
    active_bpy = bpy_mod if bpy_mod is not None else bpy
    if active_bpy is None:
        return {}
    scene, bdata_imgs = _resolve_scene_and_images(context, blend_data)
    if not scene or bdata_imgs is None:
        return {}
    return _execute_selected_bake_guarded(
        scene,
        bdata_imgs,
        mesh_objs,
        target_impostor,
        base_name,
        output_dir,
        atlas_resolution,
        max_span,
        cast(_BpyRuntimeProto, active_bpy),
        configure_cycles_fn,
        set_render_engine_fn,
        context,
        blend_data,
    )
