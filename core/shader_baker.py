"""
Cycles Emission Socket Baker for OmniMesh Shader Tracer.
Handles isolated Cycles EMIT baking for procedural shader sockets, state snapshotting,
and deterministic restoration of material graphs, temporary images, and scene selection.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
import logging
from typing import TYPE_CHECKING, Literal, Protocol, cast

import numpy as np

from .compat import (
    free_image_buffers,
    get_scene_cycles,
    remove_datablock_safe,
    run_cleanup_step,
    set_colorspace_name,
    set_render_engine,
)
from .exceptions import DependencyInjectionError, MaterialError
from .lod_protocols import CyclesSettingsProtocol
from .material_hasher import find_active_output_node

if TYPE_CHECKING:
    import bpy
    from bpy.types import BlendData
else:
    try:
        import bpy
    except ImportError:
        bpy = None
    BlendData = object

logger = logging.getLogger(__name__)

_CANONICAL_SOCKET_ALIASES: dict[str, list[str]] = {
    "Specular IOR Level": ["Specular IOR Level", "Specular", "Specular Tint", "specular_ior_level"],
    "Transmission Weight": ["Transmission Weight", "Transmission", "transmission_weight"],
    "Emission Color": ["Emission Color", "Emission", "emission_color"],
    "Base Color": ["Base Color", "BaseColor", "Albedo", "Diffuse", "base_color"],
    "Roughness": ["Roughness", "roughness"],
    "Metallic": ["Metallic", "metallic"],
    "Alpha": ["Alpha", "Opacity", "alpha"],
}


class _HideRenderProto(Protocol):
    hide_render: bool


class _BakeOpsProto(Protocol):
    def bake(self, *, type: str = ..., margin: int = ..., use_clear: bool = ...) -> object: ...


class _OpsObjectContainerProto(Protocol):
    object: _BakeOpsProto


class _BpyOpsRuntimeProto(Protocol):
    ops: _OpsObjectContainerProto


@dataclass(slots=True)
class _SocketBakeSnapshot:
    bk: bpy.types.BakeSettings
    old_use_selected_to_active: bool
    old_bake_target: Literal["IMAGE_TEXTURES", "VERTEX_COLORS"]
    old_use_clear: bool | None
    scene: bpy.types.Scene
    old_engine: str
    cycles_mod: CyclesSettingsProtocol | None
    old_samples: int
    old_denoising: bool | None
    vl: bpy.types.ViewLayer | None
    orig_selected: list[bpy.types.Object]
    orig_active_obj: bpy.types.Object | None
    act_obj: bpy.types.Object
    orig_hide_viewport: bool
    orig_hide_render: bool | None
    links: bpy.types.NodeLinks
    orig_surf_from: bpy.types.NodeSocket | None
    surf_sock: bpy.types.NodeSocket
    nodes: bpy.types.Nodes
    old_active_node: bpy.types.Node | None
    temp_nodes: list[bpy.types.Node] = field(default_factory=list)
    temp_img: bpy.types.Image | None = None
    bdata_images: bpy.types.BlendDataImages | None = None


def find_bsdf_socket(bsdf: bpy.types.Node, socket_name: str) -> bpy.types.NodeSocket | None:
    """Resolves a Principled BSDF input socket using canonical Blender 5.x and legacy aliases."""
    candidates = _CANONICAL_SOCKET_ALIASES.get(
        socket_name, [socket_name, socket_name.replace(" ", ""), socket_name.lower()]
    )
    for alias in candidates:
        sock = bsdf.inputs.get(alias)
        if sock is not None:
            return sock
    return None


def linear_to_srgb(ch_data: np.ndarray) -> np.ndarray:
    """Applies IEC 61966-2-1 linear-to-sRGB OETF transfer curve."""
    return np.where(
        ch_data <= 0.0031308,
        ch_data * 12.92,
        1.055 * np.power(np.maximum(ch_data, 1e-8), 1.0 / 2.4) - 0.055,
    )


def _resolve_bake_target(
    material: bpy.types.Material,
    node_tree: bpy.types.NodeTree,
    socket_name: str,
    context: bpy.types.Context | None,
    active_obj: bpy.types.Object | None,
    scene: bpy.types.Scene | None,
    blend_data: BlendData,
) -> tuple[bpy.types.Scene, bpy.types.Object, bpy.types.NodeSocket, bpy.types.NodeSocket] | None:
    bdata = cast("bpy.types.BlendData", blend_data)
    sc = scene or (context.scene if context else None) or (bdata.scenes[0] if bdata.scenes else None)
    if not sc:
        return None
    act_obj = active_obj or (context.active_object if context else None)
    if (not act_obj or act_obj.type != "MESH") and sc.objects:
        for obj in sc.objects:
            if obj.type == "MESH" and obj.data and material in (cast("bpy.types.Mesh", obj.data).materials or ()):
                act_obj = obj
                break
    if not act_obj or act_obj.type != "MESH":
        return None

    nodes = node_tree.nodes
    bsdf = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
    sock = find_bsdf_socket(bsdf, socket_name) if bsdf else None
    if not sock or not sock.is_linked or not sock.links:
        return None
    out_node = find_active_output_node(nodes)
    surf_sock = out_node.inputs.get("Surface") if out_node else None
    if surf_sock is None:
        return None
    return sc, act_obj, sock, surf_sock


def _capture_selected_objects(scene: bpy.types.Scene, vl: bpy.types.ViewLayer | None) -> list[bpy.types.Object]:
    if vl is None:
        return []
    orig_selected: list[bpy.types.Object] = []
    for o in scene.objects:
        try:
            if o.select_get(view_layer=vl):
                orig_selected.append(o)
        except RuntimeError:
            continue
    return orig_selected


def _capture_bake_snapshot(
    node_tree: bpy.types.NodeTree,
    scene: bpy.types.Scene,
    act_obj: bpy.types.Object,
    surf_sock: bpy.types.NodeSocket,
    context: bpy.types.Context | None,
    bdata_images: bpy.types.BlendDataImages | None,
) -> _SocketBakeSnapshot:
    nodes = node_tree.nodes
    links = node_tree.links
    bk = scene.render.bake
    cycles_mod = get_scene_cycles(scene)
    vl = context.view_layer if context else (scene.view_layers[0] if scene.view_layers else None)
    orig_selected = _capture_selected_objects(scene, vl)
    try:
        old_use_clear: bool | None = bool(bk.use_clear)
    except AttributeError:
        old_use_clear = None
    try:
        old_denoising: bool | None = bool(cycles_mod.use_denoising) if cycles_mod is not None else None
    except AttributeError:
        old_denoising = None
    try:
        old_hide_render: bool | None = bool(cast(_HideRenderProto, act_obj).hide_render)
    except AttributeError:
        old_hide_render = None

    return _SocketBakeSnapshot(
        bk=bk,
        old_use_selected_to_active=bk.use_selected_to_active,
        old_bake_target=bk.target,
        old_use_clear=old_use_clear,
        scene=scene,
        old_engine=scene.render.engine,
        cycles_mod=cycles_mod,
        old_samples=cycles_mod.samples if cycles_mod else 1,
        old_denoising=old_denoising,
        vl=vl,
        orig_selected=orig_selected,
        orig_active_obj=vl.objects.active if (vl and vl.objects is not None) else None,
        act_obj=act_obj,
        orig_hide_viewport=act_obj.hide_viewport,
        orig_hide_render=old_hide_render,
        links=links,
        orig_surf_from=surf_sock.links[0].from_socket if (surf_sock.is_linked and surf_sock.links) else None,
        surf_sock=surf_sock,
        nodes=nodes,
        old_active_node=nodes.active,
        bdata_images=bdata_images,
    )


def _setup_temp_bake_nodes(
    snap: _SocketBakeSnapshot,
    sock: bpy.types.NodeSocket,
    bdata_images: bpy.types.BlendDataImages,
    target_w: int,
    target_h: int,
    bit_depth: int,
) -> bpy.types.Image:
    emit_node = snap.nodes.new(type="ShaderNodeEmission")
    snap.temp_nodes.append(emit_node)
    emit_in = emit_node.inputs.get("Color")
    emit_out = emit_node.outputs.get("Emission")
    src_out = sock.links[0].from_socket if sock.links else None
    if emit_in is None or emit_out is None or src_out is None:
        raise MaterialError("Emission shader node sockets unavailable for baking.")
    snap.links.new(src_out, emit_in)
    snap.links.new(emit_out, snap.surf_sock)

    temp_img = bdata_images.new(
        "_OM_Bake_Temp", width=target_w, height=target_h, alpha=False, float_buffer=(bit_depth == 16)
    )
    snap.temp_img = temp_img
    if temp_img.colorspace_settings is not None:
        set_colorspace_name(temp_img.colorspace_settings, "Non-Color")
    tex_node = cast("bpy.types.ShaderNodeTexImage", snap.nodes.new(type="ShaderNodeTexImage"))
    snap.temp_nodes.append(tex_node)
    tex_node.image = temp_img
    snap.nodes.active = tex_node
    return temp_img


def _read_baked_rgb(
    temp_img: bpy.types.Image, target_w: int, target_h: int, socket_name: str, bit_depth: int
) -> np.ndarray:
    raw_floats = np.empty(target_w * target_h * 4, dtype=np.float32)
    temp_img.pixels.foreach_get(raw_floats)
    max_val = 65535.0 if bit_depth == 16 else 255.0
    dtype = np.uint16 if bit_depth == 16 else np.uint8
    is_color_socket = socket_name.lower() in (
        "base color",
        "basecolor",
        "albedo",
        "emission",
        "emission color",
        "emission_color",
    )
    baked_channels = []
    for c_i in range(3):
        ch_d = raw_floats[c_i::4]
        if is_color_socket and bit_depth == 8:
            ch_d = linear_to_srgb(ch_d)
        baked_channels.append(ch_d)
    res_rgb = np.stack(baked_channels, axis=-1)
    res = (np.clip(res_rgb, 0.0, 1.0) * max_val + 0.5).astype(dtype).reshape((target_h, target_w, 3))
    free_image_buffers(temp_img)
    return res


def _restore_socket_bake_state(snap: _SocketBakeSnapshot) -> None:
    """Independently restores material graph, temp image, render settings, and selection after socket bake."""
    cleanup_warnings: list[str] = []

    def _restore_mat_links() -> None:
        if snap.orig_surf_from:
            snap.links.new(snap.orig_surf_from, snap.surf_sock)
        snap.nodes.active = snap.old_active_node
        for tn in snap.temp_nodes:
            snap.nodes.remove(tn)

    def _restore_render() -> None:
        snap.bk.use_selected_to_active = snap.old_use_selected_to_active
        snap.bk.target = snap.old_bake_target
        if snap.old_use_clear is not None:
            snap.bk.use_clear = snap.old_use_clear
        set_render_engine(snap.scene.render, snap.old_engine)
        if snap.cycles_mod is not None:
            snap.cycles_mod.samples = snap.old_samples
            if snap.old_denoising is not None:
                snap.cycles_mod.use_denoising = snap.old_denoising

    run_cleanup_step(cleanup_warnings, "material_nodes", _restore_mat_links)
    if snap.temp_img is not None:
        free_image_buffers(snap.temp_img)
        if snap.bdata_images is not None:
            run_cleanup_step(
                cleanup_warnings,
                "temp_image_remove",
                lambda: remove_datablock_safe(snap.bdata_images, snap.temp_img, do_unlink=True, label="_OM_Bake_Temp"),
            )
    run_cleanup_step(cleanup_warnings, "render", _restore_render)
    run_cleanup_step(
        cleanup_warnings, "hide_viewport", lambda: setattr(snap.act_obj, "hide_viewport", snap.orig_hide_viewport)
    )
    if snap.orig_hide_render is not None:
        run_cleanup_step(
            cleanup_warnings,
            "hide_render",
            lambda: setattr(snap.act_obj, "hide_render", snap.orig_hide_render),
        )

    if snap.vl is not None:
        orig_sel_set = set(snap.orig_selected)
        vl = snap.vl
        for o in snap.scene.objects:
            run_cleanup_step(
                cleanup_warnings,
                "select",
                lambda target=o: target.select_set(target in orig_sel_set, view_layer=vl),
            )
        if vl.objects is not None:
            run_cleanup_step(
                cleanup_warnings, "active_obj", lambda: setattr(vl.objects, "active", snap.orig_active_obj)
            )

    if cleanup_warnings:
        logger.warning("Socket bake cleanup warnings (%d): %s", len(cleanup_warnings), "; ".join(cleanup_warnings))


def _isolate_bake_selection(sc: bpy.types.Scene, vl: bpy.types.ViewLayer | None, act_obj: bpy.types.Object) -> None:
    if vl is None:
        return
    for o in sc.objects:
        try:
            o.select_set(o == act_obj, view_layer=vl)
        except RuntimeError:
            continue
    if vl.objects is not None:
        vl.objects.active = act_obj


def bake_material_socket(
    material: bpy.types.Material | None,
    socket_name: str,
    target_size: tuple[int, int],
    bit_depth: int = 8,
    context: bpy.types.Context | None = None,
    active_obj: bpy.types.Object | None = None,
    scene: bpy.types.Scene | None = None,
    *,
    blend_data: BlendData,
    bpy_runtime: object | None = None,
) -> np.ndarray | None:
    """Bakes an evaluated shader socket to a bottom-up RGB image array using Cycles Emission bake."""
    if blend_data is None:
        raise DependencyInjectionError("blend_data is required for bake_material_socket.")
    active_bpy = bpy if bpy_runtime is None else bpy_runtime
    if not active_bpy or not material or not material.use_nodes or not material.node_tree:
        return None

    node_tree = material.node_tree
    resolved = _resolve_bake_target(material, node_tree, socket_name, context, active_obj, scene, blend_data)
    bdata_images = cast("bpy.types.BlendData", blend_data).images
    if resolved is None or not bdata_images:
        return None
    sc, act_obj, sock, surf_sock = resolved
    target_w, target_h = max(1, int(target_size[0])), max(1, int(target_size[1]))

    snap = _capture_bake_snapshot(node_tree, sc, act_obj, surf_sock, context, bdata_images)
    try:
        temp_img = _setup_temp_bake_nodes(snap, sock, bdata_images, target_w, target_h, bit_depth)
        act_obj.hide_viewport = False
        if snap.orig_hide_render is not None:
            cast(_HideRenderProto, act_obj).hide_render = False
        _isolate_bake_selection(sc, snap.vl, act_obj)

        set_render_engine(sc.render, "CYCLES")
        if snap.cycles_mod:
            snap.cycles_mod.samples = 1
            if snap.old_denoising is not None:
                snap.cycles_mod.use_denoising = False
        snap.bk.use_selected_to_active = False
        snap.bk.target = "IMAGE_TEXTURES"
        if snap.old_use_clear is not None:
            snap.bk.use_clear = True

        override_ctx = (
            context.temp_override(
                active_object=act_obj, selected_objects=[act_obj], selected_editable_objects=[act_obj]
            )
            if context is not None
            else nullcontext()
        )
        with override_ctx:
            cast(_BpyOpsRuntimeProto, active_bpy).ops.object.bake(type="EMIT", margin=0, use_clear=True)

        return _read_baked_rgb(temp_img, target_w, target_h, socket_name, bit_depth)
    except (RuntimeError, ValueError, AttributeError, TypeError) as exc:
        raise MaterialError(f"Socket bake failed for '{socket_name}': {exc}.") from exc
    finally:
        _restore_socket_bake_state(snap)
