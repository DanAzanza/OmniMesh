"""
OmniMesh PBR Texture Importer & Multi-Channel Shader Graph Builder.
Architected for Blender 5.0+ & Blender 5.2 LTS (EEVEE Next, Principled BSDF V2, AgX / OpenColorIO).
Features:
- Dynamic JSON preset-driven semantic classification with UDIM and tag stripping.
- Priority-based socket conflict arbitration.
- Hardened channel demuxing (RGB, R, G, B via SeparateColor, Alpha tapped directly).
- Anti-chrome mirror guard on missing alpha.
- Type-safe ShaderNodeMix RGBA socket resolution across Blender 5.0+ & 5.2 LTS.
- Non-destructive DirectX normal map green-channel inversion.
- Longest-prefix tokenized material slot matcher.
"""

from __future__ import annotations

import logging
import os
import re
from typing import TYPE_CHECKING, Any, ClassVar, Optional, Protocol, cast, runtime_checkable

from .compat import remove_datablock_safe, set_colorspace_name, set_node_prop, set_socket_default_value
from .io_utils import resolve_blender_path, split_drive_portable


@runtime_checkable
class _HasBlRnaProto(Protocol):
    @property
    def bl_rna(self) -> object: ...


if TYPE_CHECKING:
    import bpy
    from bpy.types import BlendData, Material, Node, NodeSocket, NodeTree, Object
else:
    try:
        import bpy
        from bpy.types import Material, Node, NodeSocket, NodeTree, Object
    except ImportError:
        bpy = None
        Material = object
        Node = object
        NodeSocket = object
        NodeTree = object
        Object = object
    BlendData = object

from .pbr_classifier import PBRSemanticClassifier
from .pbr_presets import (
    DEFAULT_PRESET_ID,
    PBRImporterPresetManager,
    PBRImportPresetManager,
)

logger = logging.getLogger(__name__)


class OCIOColorSpaceResolver:
    """
    Dynamically resolves valid OpenColorIO color spaces across AgX, Filmic, ACES,
    and Standard configs without raising runtime exceptions.
    """

    COLOR_FALLBACKS = ["sRGB", "sRGB - Texture", "Utility - sRGB - Texture", "sRGB Encoded", "colorspace_srgb"]
    LINEAR_FALLBACKS = ["Linear Rec.709", "Linear", "Linear CIE-XYZ", "ACEScg", "Utility - Linear - sRGB"]
    DATA_FALLBACKS = ["Non-Color", "Raw", "Generic Data", "Utility - Raw", "Linear Rec.709"]

    @classmethod
    def apply_colorspace(cls, image: bpy.types.Image | None, is_data: bool, is_float: bool = False) -> None:
        """Safely assigns the color space to a Blender image datablock."""
        if not image or not image.colorspace_settings:
            return

        available_spaces: set[str] = set()
        cs_settings: object = image.colorspace_settings
        if isinstance(cs_settings, _HasBlRnaProto):
            prop = cast(
                "bpy.types.EnumProperty | None",
                image.colorspace_settings.bl_rna.properties.get("name"),
            )
            if prop and prop.enum_items is not None:
                available_spaces = {item.identifier for item in prop.enum_items}

        target_chain = cls.DATA_FALLBACKS if is_data else (cls.LINEAR_FALLBACKS if is_float else cls.COLOR_FALLBACKS)

        cs_settings = image.colorspace_settings
        for candidate in target_chain:
            if not available_spaces or candidate in available_spaces:
                try:
                    set_colorspace_name(cs_settings, candidate)
                    return
                except (TypeError, ValueError):
                    continue

        logger.warning(
            "Failed to resolve OCIO color space for image '%s'. Preserving default.", image.name or "unknown"
        )


class ShaderGraphBuilder:
    """
    Constructs or updates canonical Principled BSDF V2 node trees with clean grid layout,
    arbitrary channel demuxing, type-safe mix nodes, and conflict arbitration.
    """

    NODE_X_SPACING = 300
    NODE_Y_SPACING = 280

    BSDF_SOCKET_ALIASES: ClassVar[dict[str, list[str]]] = {
        "Base Color": ["Base Color", "BaseColor", "Albedo"],
        "Roughness": ["Roughness"],
        "Metallic": ["Metallic", "Metalness"],
        "Specular": ["Specular IOR Level", "Specular"],
        "Specular Tint": ["Specular Tint"],
        "Transmission": ["Transmission Weight", "Transmission"],
        "Subsurface": ["Subsurface Weight", "Subsurface"],
        "Subsurface Radius": ["Subsurface Radius"],
        "Subsurface Scale": ["Subsurface Scale"],
        "Clearcoat": ["Coat Weight", "Clearcoat", "Coat"],
        "Coat": ["Coat Weight", "Coat", "Clearcoat"],
        "Clearcoat Roughness": ["Coat Roughness", "Clearcoat Roughness"],
        "Coat Roughness": ["Coat Roughness", "Clearcoat Roughness"],
        "Sheen": ["Sheen Weight", "Sheen"],
        "Sheen Tint": ["Sheen Tint"],
        "Emission": ["Emission Color", "Emission"],
        "Emission Color": ["Emission Color", "Emission"],
        "Emission Strength": ["Emission Strength"],
        "Alpha": ["Alpha", "Opacity"],
        "Normal": ["Normal"],
        "IOR": ["IOR"],
        "Anisotropic": ["Anisotropic"],
        "Anisotropic Rotation": ["Anisotropic Rotation"],
    }

    @classmethod
    def resolve_bsdf_socket(cls, bsdf: bpy.types.Node | None, target: str) -> bpy.types.NodeSocket | None:
        """Resolves target socket across Blender 3.x, 4.x, and 5.2 LTS Principled BSDF v2 aliases."""
        aliases = cls.BSDF_SOCKET_ALIASES.get(target, [target])
        return cls.get_bsdf_socket(bsdf, aliases)

    @staticmethod
    def get_bsdf_socket(bsdf: bpy.types.Node | None, aliases: list[str]) -> bpy.types.NodeSocket | None:
        """Safely queries Principled BSDF inputs across Blender 3.x, 4.x, and 5.x."""
        if not bsdf or bsdf.inputs is None:
            return None
        for alias in aliases:
            sock = bsdf.inputs.get(alias)
            if sock:
                return sock
        return None

    @staticmethod
    def get_mix_rgba_socket(
        mix_node: bpy.types.Node, identifier: str, is_output: bool = False
    ) -> bpy.types.NodeSocket | None:
        """
        Type-safe RGBA socket resolver for ShaderNodeMix across Blender 5.0+ and 5.2 LTS.
        Guards against duplicate socket names where inputs.get('A') returns the Float socket!
        """
        sockets = mix_node.outputs if is_output else mix_node.inputs
        for s in sockets:
            if s.name == identifier and s.type == "RGBA":
                return s

        candidates = [s for s in sockets if s.type == "RGBA"]
        if identifier == "A" and len(candidates) >= 1:
            return candidates[0]
        if identifier == "B" and len(candidates) >= 2:
            return candidates[1]
        if identifier == "Result" and len(candidates) >= 1:
            return candidates[0]

        # Final index fallback if names and types cannot be determined
        if is_output and len(mix_node.outputs) > 2:
            return mix_node.outputs[2]
        if not is_output and len(mix_node.inputs) > 7:
            return mix_node.inputs[6] if identifier == "A" else mix_node.inputs[7]

        return None

    @classmethod
    def resolve_texture_path(
        cls,
        raw_path: str,
        mode: str = "RELATIVE",
        *,
        blend_data: BlendData,
    ) -> tuple[str, bool]:
        """
        Resolves a texture path according to requested mode ('RELATIVE' vs 'ABSOLUTE').
        Returns (resolved_path, is_relative).
        Guards against unsaved files and Windows cross-drive boundaries.
        """
        if not raw_path or not bpy:
            return raw_path, False

        bdata = blend_data
        bdata_filepath = bdata.filepath if bdata else ""

        # Expand Blender's relative '//' safely without UNC stalls on unsaved scenes
        resolved = resolve_blender_path(
            raw_path,
            bdata_filepath,
            abspath_fn=bpy.path.abspath,
            fallback_raw_on_unsaved=True,
        )
        abs_path = (
            os.path.abspath(resolved).replace("\\", "/")
            if not resolved.startswith("//")
            else resolved.replace("\\", "/")
        )

        if mode == "ABSOLUTE":
            return abs_path, False

        # If RELATIVE requested:
        if not bdata_filepath:
            return abs_path, False

        blend_dir = os.path.dirname(bpy.path.abspath(bdata_filepath))

        # Check cross-drive boundary on Windows portably
        abs_drive, _ = split_drive_portable(abs_path)
        blend_drive, _ = split_drive_portable(blend_dir)
        if abs_drive.lower() != blend_drive.lower():
            return abs_path, False

        try:
            rel = bpy.path.relpath(abs_path).replace("\\", "/")
            return rel, True
        except (ValueError, RuntimeError, OSError):
            return abs_path, False

    @classmethod
    def _ensure_base_shader_nodes(
        cls,
        nodes: bpy.types.Nodes,
        links: bpy.types.NodeLinks,
        preserve_existing: bool,
    ) -> tuple[Node, Node, Node]:
        """Locates or initializes Material Output, Principled BSDF, TexCoord, and Mapping nodes."""
        output_node = next((n for n in nodes if n.type == "OUTPUT_MATERIAL"), None)
        if not output_node:
            output_node = nodes.new(type="ShaderNodeOutputMaterial")
            output_node.location = (600, 300)

        bsdf_node = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
        if not bsdf_node:
            bsdf_node = nodes.new(type="ShaderNodeBsdfPrincipled")
            bsdf_node.location = (200, 300)
            if "BSDF" in bsdf_node.outputs and "Surface" in output_node.inputs:
                links.new(bsdf_node.outputs["BSDF"], output_node.inputs["Surface"])

        if not preserve_existing:
            keep_nodes = {bsdf_node, output_node}
            for node in list(nodes):
                if node not in keep_nodes:
                    nodes.remove(node)

        tex_coord = next((n for n in nodes if n.type == "TEX_COORD"), None)
        if not tex_coord:
            tex_coord = nodes.new(type="ShaderNodeTexCoord")
            tex_coord.location = (-1200, 0)

        mapping = next((n for n in nodes if n.type == "MAPPING"), None)
        if not mapping:
            mapping = nodes.new(type="ShaderNodeMapping")
            mapping.location = (-1000, 0)

        uv_out = tex_coord.outputs.get("UV")
        vec_in = mapping.inputs.get("Vector")
        if uv_out and vec_in and not vec_in.is_linked:
            links.new(uv_out, vec_in)

        return output_node, bsdf_node, mapping

    @staticmethod
    def _resolve_channel_route_winners(
        texture_map: dict[str, str],
        preset: dict[str, Any],
    ) -> dict[str, dict[str, Any]]:
        """Resolves highest-priority texture channel routes per Principled BSDF target socket."""
        preset_maps = preset.get("maps", [])
        maps_by_id = {m.get("id"): m for m in preset_maps}
        active_routes: list[dict[str, Any]] = []

        for key, filepath in texture_map.items():
            map_def = maps_by_id.get(key) or next(
                (m for m in preset_maps if m.get("id", "").lower() == key.lower()),
                None,
            )
            if not map_def:
                continue

            priority = int(map_def.get("priority", 10))
            for ch_key, ch_info in map_def.get("channels", {}).items():
                active_routes.append(
                    {
                        "map_id": map_def.get("id"),
                        "priority": priority,
                        "filepath": filepath,
                        "color_space": map_def.get("color_space", "Non-Color"),
                        "normal_format": map_def.get("normal_format", "NONE"),
                        "channel": ch_key.lower(),
                        "target": ch_info.get("target", ""),
                        "invert": bool(ch_info.get("invert", False)),
                    }
                )

        active_routes.sort(key=lambda x: x["priority"])
        return {route["target"]: route for route in active_routes}

    @classmethod
    def _get_or_create_tex_node(
        cls,
        filepath: str,
        color_space: str,
        path_mode: str,
        nodes: bpy.types.Nodes,
        links: bpy.types.NodeLinks,
        mapping: Node,
        loaded_tex_nodes: dict[str, Node],
        y_cursor: int,
        *,
        blend_data: BlendData,
    ) -> tuple[Node | None, int]:
        """Loads/reuses an image texture node linked to the shared UV mapping node."""
        if filepath in loaded_tex_nodes:
            return loaded_tex_nodes[filepath], y_cursor

        bdata_images = blend_data.images if blend_data else None
        final_path, is_rel = cls.resolve_texture_path(filepath, mode=path_mode, blend_data=blend_data)
        abs_disk_path = bpy.path.abspath(final_path)
        try:
            img = bdata_images.load(abs_disk_path, check_existing=True) if bdata_images else None
        except (RuntimeError, OSError) as exc:
            logger.warning("Failed to load image '%s': %s", abs_disk_path, exc)
            return None, y_cursor

        if not img:
            return None, y_cursor

        if is_rel:
            img.filepath = final_path
        OCIOColorSpaceResolver.apply_colorspace(img, is_data=(color_space != "sRGB"))

        t_node = nodes.new(type="ShaderNodeTexImage")
        set_node_prop(t_node, "image", img)
        t_node.location = (-750, y_cursor)
        links.new(mapping.outputs["Vector"], t_node.inputs["Vector"])
        loaded_tex_nodes[filepath] = t_node
        return t_node, y_cursor - cls.NODE_Y_SPACING

    @staticmethod
    def _resolve_source_socket(
        t_node: bpy.types.ShaderNodeTexImage,
        ch: str,
        invert: bool,
        nodes: bpy.types.Nodes,
        links: bpy.types.NodeLinks,
        loaded_sep_nodes: dict[Node, Node],
    ) -> NodeSocket | None:
        """Extracts RGB, Alpha, or single-channel SeparateColor socket with optional 1-x inversion."""
        img = t_node.image
        if img is None:
            return None

        source_sock: NodeSocket | None = None
        if ch == "rgb":
            source_sock = t_node.outputs.get("Color") if t_node.outputs else None
        elif ch == "a":
            num_channels = img.channels if img.channels is not None else 4
            if invert and num_channels < 4:
                logger.warning(
                    "Image '%s' has %s channels (no Alpha). Skipping inverted Alpha routing.",
                    img.name or "unknown",
                    num_channels,
                )
                return None
            source_sock = t_node.outputs.get("Alpha") if t_node.outputs else None
        elif ch in {"r", "g", "b"}:
            sep_node = loaded_sep_nodes.get(t_node)
            if sep_node is None:
                sep_node = nodes.new(type="ShaderNodeSeparateColor")
                sep_node.location = (-450, t_node.location.y)
                t_color = t_node.outputs.get("Color") if t_node.outputs else None
                sep_color = sep_node.inputs.get("Color") if sep_node.inputs else None
                if t_color and sep_color:
                    links.new(t_color, sep_color)
                loaded_sep_nodes[t_node] = sep_node
            sock_name = {"r": "Red", "g": "Green", "b": "Blue"}[ch]
            source_sock = sep_node.outputs.get(sock_name) if sep_node.outputs else None

        if not source_sock or not invert:
            return source_sock

        inv_node = nodes.new(type="ShaderNodeMath")
        set_node_prop(inv_node, "operation", "SUBTRACT")
        set_socket_default_value(inv_node.inputs[0], 1.0)
        inv_node.location = (-150, t_node.location.y)
        links.new(source_sock, inv_node.inputs[1])
        return inv_node.outputs.get("Value")

    @classmethod
    def _wire_normal_map_route(
        cls,
        bsdf_node: Node,
        source_sock: NodeSocket,
        norm_fmt: str,
        y_loc: float,
        nodes: bpy.types.Nodes,
        links: bpy.types.NodeLinks,
    ) -> bool:
        """Wires OpenGL or green-inverted DirectX normal maps through ShaderNodeNormalMap."""
        norm_node = nodes.new(type="ShaderNodeNormalMap")
        norm_node.location = (-150, y_loc)

        if norm_fmt == "DIRECTX":
            sep_norm = nodes.new(type="ShaderNodeSeparateColor")
            sep_norm.location = (-450, y_loc)
            links.new(source_sock, sep_norm.inputs["Color"])

            inv_green = nodes.new(type="ShaderNodeMath")
            set_node_prop(inv_green, "operation", "SUBTRACT")
            set_socket_default_value(inv_green.inputs[0], 1.0)
            inv_green.location = (-270, y_loc - 60)
            links.new(sep_norm.outputs["Green"], inv_green.inputs[1])

            comb_norm = nodes.new(type="ShaderNodeCombineColor")
            comb_norm.location = (-90, y_loc)
            links.new(sep_norm.outputs["Red"], comb_norm.inputs["Red"])
            links.new(inv_green.outputs["Value"], comb_norm.inputs["Green"])
            links.new(sep_norm.outputs["Blue"], comb_norm.inputs["Blue"])
            links.new(comb_norm.outputs["Color"], norm_node.inputs["Color"])
        else:
            links.new(source_sock, norm_node.inputs["Color"])

        dest_sock = cls.resolve_bsdf_socket(bsdf_node, "Normal")
        if not dest_sock:
            return False
        links.new(norm_node.outputs["Normal"], dest_sock)
        return True

    @classmethod
    def _wire_standard_route(
        cls,
        target: str,
        source_sock: NodeSocket,
        nodes: bpy.types.Nodes,
        links: bpy.types.NodeLinks,
        bsdf_node: Node,
        output_node: Node,
        material: Material,
    ) -> bool:
        """Wires non-BaseColor/AO/Normal sockets (Emission, Alpha, Displacement, Roughness, Metallic)."""
        if target in {"Displacement", "Height"}:
            disp_node = nodes.new(type="ShaderNodeDisplacement")
            disp_node.location = (300, 100)
            links.new(source_sock, disp_node.inputs["Height"])
            if "Displacement" not in output_node.inputs:
                return False
            links.new(disp_node.outputs["Displacement"], output_node.inputs["Displacement"])
            return True

        if target in {"Emission Color", "Emission"}:
            strength_sock = cast(
                "bpy.types.NodeSocketFloat | None", cls.resolve_bsdf_socket(bsdf_node, "Emission Strength")
            )
            if strength_sock and not strength_sock.is_linked:
                set_socket_default_value(strength_sock, 1.0)
        elif target in {"Alpha", "Opacity"}:
            material.surface_render_method = "DITHERED"

        dest_sock = cls.resolve_bsdf_socket(bsdf_node, target)
        if not dest_sock:
            return False
        links.new(source_sock, dest_sock)
        return True

    @classmethod
    def _wire_base_color_and_ao(
        cls,
        bsdf_node: Node,
        base_color_source: NodeSocket | None,
        ao_source: NodeSocket | None,
        ao_blend_mode: str,
        nodes: bpy.types.Nodes,
        links: bpy.types.NodeLinks,
    ) -> bool:
        """Connects Base Color directly or multiplied with Ambient Occlusion."""
        bsdf_base = cls.resolve_bsdf_socket(bsdf_node, "Base Color")
        if not bsdf_base or not base_color_source:
            return False

        if ao_source and ao_blend_mode == "MULTIPLY":
            mix_node = nodes.new(type="ShaderNodeMix")
            set_node_prop(mix_node, "data_type", "RGBA")
            set_node_prop(mix_node, "blend_type", "MULTIPLY")
            set_node_prop(mix_node, "clamp_result", True)
            mix_node.location = (-150, 600)

            for in_s in mix_node.inputs:
                if in_s.name == "Factor" and in_s.type == "VALUE":
                    set_socket_default_value(in_s, 1.0)
                    break

            col_a = cls.get_mix_rgba_socket(mix_node, "A", is_output=False)
            col_b = cls.get_mix_rgba_socket(mix_node, "B", is_output=False)
            res_sock = cls.get_mix_rgba_socket(mix_node, "Result", is_output=True)
            if col_a and col_b and res_sock:
                links.new(base_color_source, col_a)
                links.new(ao_source, col_b)
                links.new(res_sock, bsdf_base)
                return True

        links.new(base_color_source, bsdf_base)
        return True

    @classmethod
    def build_pbr_graph(
        cls,
        material: bpy.types.Material | None,
        texture_map: dict[str, str],
        preset: Optional[dict[str, Any]] = None,
        preserve_existing: bool = False,
        ao_blend_mode: str = "MULTIPLY",
        path_mode: str = "RELATIVE",
        *,
        blend_data: BlendData,
    ) -> bool:
        """Constructs a deterministic PBR shader network driven by the active preset."""
        if not bpy or not material or not texture_map:
            return False

        active_preset = preset if preset is not None else PBRImportPresetManager.get_preset(DEFAULT_PRESET_ID)
        material.use_nodes = True
        nt = material.node_tree
        if not nt:
            return False

        target_winners = cls._resolve_channel_route_winners(texture_map, active_preset)
        if not target_winners:
            return False

        nodes, links = nt.nodes, nt.links
        output_node, bsdf_node, mapping = cls._ensure_base_shader_nodes(nodes, links, preserve_existing)

        y_cursor = 600
        loaded_tex_nodes: dict[str, Node] = {}
        loaded_sep_nodes: dict[Node, Node] = {}
        base_color_source: NodeSocket | None = None
        ao_source: NodeSocket | None = None
        has_any_link = False

        for target, route in target_winners.items():
            raw_tex_node, y_cursor = cls._get_or_create_tex_node(
                route["filepath"],
                route["color_space"],
                path_mode,
                nodes,
                links,
                mapping,
                loaded_tex_nodes,
                y_cursor,
                blend_data=blend_data,
            )
            t_node = cast("bpy.types.ShaderNodeTexImage | None", raw_tex_node)
            if not t_node:
                continue

            source_sock = cls._resolve_source_socket(
                t_node, route["channel"], route["invert"], nodes, links, loaded_sep_nodes
            )
            if not source_sock:
                continue

            if target == "Base Color":
                base_color_source = source_sock
            elif target == "Ambient Occlusion":
                ao_source = source_sock
            elif target == "Normal":
                has_any_link |= cls._wire_normal_map_route(
                    bsdf_node, source_sock, route.get("normal_format", "OPENGL"), t_node.location.y, nodes, links
                )
            else:
                has_any_link |= cls._wire_standard_route(
                    target, source_sock, nodes, links, bsdf_node, output_node, material
                )

        has_any_link |= cls._wire_base_color_and_ao(
            bsdf_node, base_color_source, ao_source, ao_blend_mode, nodes, links
        )

        bdata_images = blend_data.images if blend_data else None
        if not preserve_existing and bdata_images:
            for img in list(bdata_images):
                if img.users == 0:
                    remove_datablock_safe(bdata_images, img, label="orphan image")

        return has_any_link


class BatchMaterialSlotMatcher:
    """
    Performs tokenized, longest-prefix matching to map texture sets to active mesh material slots
    using the active preset's map rules.
    """

    @classmethod
    def match_directory_to_slots(
        cls, obj: bpy.types.Object | None, folder_path: str, preset: Optional[dict[str, Any]] = None
    ) -> dict[str, dict[str, str]]:
        """
        Returns a mapping of material_name -> {map_id: filepath} using active preset.
        """
        if not folder_path or not os.path.isdir(folder_path) or not obj or not obj.material_slots:
            return {}

        if preset is None:
            preset = PBRImporterPresetManager.get_preset(DEFAULT_PRESET_ID)

        valid_exts = {".png", ".jpg", ".jpeg", ".tga", ".exr", ".tif", ".tiff", ".webp", ".dds"}
        try:
            all_files = [
                os.path.join(folder_path, f)
                for f in os.listdir(folder_path)
                if os.path.splitext(f)[1].lower() in valid_exts
            ]
        except OSError:
            return {}

        slot_names = [slot.name for slot in obj.material_slots if slot.name]
        slot_names.sort(key=len, reverse=True)

        results: dict[str, dict[str, str]] = {name: {} for name in slot_names}

        for filepath in all_files:
            filename = os.path.basename(filepath)
            stem = PBRSemanticClassifier.clean_stem(filename)
            res = PBRSemanticClassifier.classify_with_preset(filename, preset)

            if not res:
                continue
            map_id = res[0]

            matched_slot = None
            for s_name in slot_names:
                pattern = re.compile(rf"(?:^|[._-]){re.escape(s_name)}(?:[._-]|$)", re.IGNORECASE)
                if pattern.search(stem):
                    matched_slot = s_name
                    break

            if not matched_slot and len(slot_names) == 1:
                matched_slot = slot_names[0]

            if matched_slot:
                existing = results[matched_slot].get(map_id)
                if existing:
                    is_aux = any(k in filename.lower() for k in ("billboard", "proxy", "preview", "thumbnail"))
                    existing_is_aux = any(
                        k in os.path.basename(existing).lower() for k in ("billboard", "proxy", "preview", "thumbnail")
                    )
                    slot_is_aux = any(k in matched_slot.lower() for k in ("billboard", "proxy", "preview", "thumbnail"))

                    if not slot_is_aux:
                        if is_aux and not existing_is_aux:
                            continue
                        if not is_aux and existing_is_aux:
                            results[matched_slot][map_id] = filepath
                            continue

                results[matched_slot][map_id] = filepath

        return results
