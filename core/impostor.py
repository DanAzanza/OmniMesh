"""
8-Way & Octahedral Billboard Impostor Generator & Atlas Baking Pipeline for OmniMesh.
Blender 5.0+ and 5.2 LTS Compatible.

Provides:
- Impostor Math: Hemi-octahedral & Full-sphere octahedral coordinate mappings
- Camera-Space Tangent normal encoding with OpenGL (+Y) and DirectX (-Y) orientation
- Vectorized morphological gutter dilation to eliminate dark fringe mipmap bleeding
- Billboard Mesh Builder: Cross-Quads (+), Star-Quads (*), and Single-Quad Octahedral cards
- Multi-Engine Material and Exporter Configuration (MSFS 2024, UE5, Unity 6)
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
import tempfile
from typing import TYPE_CHECKING, Sequence, cast

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import bmesh
    import bpy
    from bpy.types import BlendData
else:
    try:
        import bmesh
        import bpy
    except ImportError:
        bpy = None
        bmesh = None
    BlendData = object  # runtime fallback for type annotations

from .compat import remove_datablock_safe, set_colorspace_name
from .exceptions import DependencyInjectionError, ImpostorBakeError
from .impostor_math import ImpostorMath, Vector, normalize_impostor_grid_size
from .impostor_preview_material import create_octahedral_preview_material
from .io_utils import sanitize_filename, split_drive_portable
from .metrics import compute_bounding_sphere

__all__ = [
    "ImpostorMath",
    "Vector",
    "ImpostorMeshBuilder",
    "ImpostorManager",
    "clear_stale_impostor_masters",
    "resolve_impostor_export_dir",
]


class ImpostorMeshBuilder:
    """Constructs billboard geometry with exact UV layouts matching atlas projections."""

    @staticmethod
    def _resolve_input_points(
        coords: Sequence[Sequence[float] | Vector] | None,
        min_coords: tuple[float, float, float],
        max_coords: tuple[float, float, float],
    ) -> list[Vector]:
        """Normalizes caller points or derives the 8 bounding-box corners."""
        if coords:
            return [Vector((c[0], c[1], c[2])) for c in coords]
        return [
            Vector((x, y, z))
            for x in (min_coords[0], max_coords[0])
            for y in (min_coords[1], max_coords[1])
            for z in (min_coords[2], max_coords[2])
        ]

    @staticmethod
    def _add_double_sided_atlas_plane(
        bm: bmesh.types.BMesh,
        uv_layer: bmesh.types.BMLayerItem,
        plane_idx: int,
        basis: tuple[Vector, Vector, Vector],
        pts: list[Vector],
        padding_pct: float,
    ) -> None:
        """Adds forward and backfacing UV-mapped quads for one orthogonal projection axis."""
        u_dir, v_dir, normal = basis
        u_vals = [p.dot(u_dir) for p in pts]
        v_vals = [p.dot(v_dir) for p in pts]
        n_vals = [p.dot(normal) for p in pts]

        u_min, u_max = min(u_vals), max(u_vals)
        v_min, v_max = min(v_vals), max(v_vals)
        n_cen = (min(n_vals) + max(n_vals)) * 0.5
        u_cen = (u_min + u_max) * 0.5
        v_cen = (v_min + v_max) * 0.5

        w = max(0.01, (u_max - u_min) * (1.0 + padding_pct))
        h = max(0.01, (v_max - v_min) * (1.0 + padding_pct))
        hw, hh = w * 0.5, h * 0.5

        cell_w, cell_h, margin = 1.0 / 3.0, 0.5, 0.04
        scale = min((cell_w * (1.0 - 2.0 * margin)) / w, (cell_h * (1.0 - 2.0 * margin)) / h)
        uv_w, uv_h = w * scale, h * scale

        u0 = plane_idx * cell_w + (cell_w - uv_w) * 0.5
        u1 = u0 + uv_w
        v0_fwd = (cell_h - uv_h) * 0.5
        v1_fwd = v0_fwd + uv_h
        v0_rev = cell_h + v0_fwd
        v1_rev = v0_rev + uv_h

        center_pt = u_cen * u_dir + v_cen * v_dir + n_cen * normal
        p_bl = center_pt - hw * u_dir - hh * v_dir
        p_br = center_pt + hw * u_dir - hh * v_dir
        p_tr = center_pt + hw * u_dir + hh * v_dir
        p_tl = center_pt - hw * u_dir + hh * v_dir

        for quad_pts, v0, v1 in (
            ((p_bl, p_br, p_tr, p_tl), v0_fwd, v1_fwd),
            ((p_br, p_bl, p_tl, p_tr), v0_rev, v1_rev),
        ):
            verts = [bm.verts.new((pt.x, pt.y, pt.z)) for pt in quad_pts]
            face = bm.faces.new(verts)
            uv_coords = ((u0, v0), (u1, v0), (u1, v1), (u0, v1))
            for loop, uv in zip(face.loops, uv_coords, strict=True):
                loop[uv_layer].uv = uv

    @classmethod
    def build_intersecting_quads(
        cls,
        coords: Sequence[Sequence[float] | Vector] | None = None,
        min_coords: tuple[float, float, float] = (-1.0, -1.0, -1.0),
        max_coords: tuple[float, float, float] = (1.0, 1.0, 1.0),
        padding_pct: float = 0.02,
    ) -> bmesh.types.BMesh | None:
        """
        Constructs intersecting orthogonal billboard quads centered on bounds:
        3 axial double-sided planes (XY, YZ, XZ) totaling 6 faces and 24 vertices.
        """
        if not bmesh:
            return None

        bm = bmesh.new()
        uv_layer = bm.loops.layers.uv.new("UVMap")
        plane_defs = (
            (Vector((1.0, 0.0, 0.0)), Vector((0.0, 1.0, 0.0)), Vector((0.0, 0.0, 1.0))),
            (Vector((0.0, 1.0, 0.0)), Vector((0.0, 0.0, 1.0)), Vector((1.0, 0.0, 0.0))),
            (Vector((1.0, 0.0, 0.0)), Vector((0.0, 0.0, 1.0)), Vector((0.0, -1.0, 0.0))),
        )
        pts = cls._resolve_input_points(coords, min_coords, max_coords)
        for plane_idx, basis in enumerate(plane_defs):
            cls._add_double_sided_atlas_plane(bm, uv_layer, plane_idx, basis, pts, padding_pct)

        bm.normal_update()
        bm.verts.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        return bm

    @staticmethod
    def _build_cutout_polygon_2d(hw: float, hh: float, bevel_pct: float) -> list[tuple[float, float]]:
        """Computes 2D corner points for a chamfered octagonal cutout card or quad."""
        if bevel_pct > 0.001:
            bw, bh = hw * bevel_pct, hh * bevel_pct
            return [
                (-hw + bw, -hh),
                (hw - bw, -hh),
                (hw, -hh + bh),
                (hw, hh - bh),
                (hw - bw, hh),
                (-hw + bw, hh),
                (-hw, hh - bh),
                (-hw, -hh + bh),
            ]
        return [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]

    @classmethod
    def build_octahedral_cutout_polygon(
        cls,
        coords: Sequence[Sequence[float] | Vector] | None = None,
        min_coords: tuple[float, float, float] = (-1.0, -1.0, -1.0),
        max_coords: tuple[float, float, float] = (1.0, 1.0, 1.0),
        padding_pct: float = 0.04,
        bevel_pct: float = 0.25,
        center_origin: bool = False,
    ) -> bmesh.types.BMesh | None:
        """
        Constructs an 8-vertex cut-out convex polygon (octagon) facing -Y matching the
        bounding-sphere orthographic projection frustum (square aspect 1:1).
        UV coordinates are strictly mapped into [0, 1]^2.
        """
        if not bmesh:
            return None

        safe_padding = max(0.0, float(padding_pct))
        safe_bevel = max(0.0, min(0.49, float(bevel_pct)))
        bm = bmesh.new()
        uv_layer = bm.loops.layers.uv.new("UVMap")

        pts = cls._resolve_input_points(coords, min_coords, max_coords)
        sphere_center, sphere_radius = compute_bounding_sphere(pts)
        radius = max(0.25, float(sphere_radius))

        size = max(0.5, 2.0 * radius * (1.0 + safe_padding))
        hw, hh = size * 0.5, size * 0.5
        cx, cy, cz = (0.0, 0.0, 0.0) if center_origin else (sphere_center[0], sphere_center[1], sphere_center[2])

        poly_pts = cls._build_cutout_polygon_2d(hw, hh, safe_bevel)
        verts = [bm.verts.new((cx + px, cy, cz + pz)) for px, pz in poly_pts]
        face = bm.faces.new(verts)
        for loop, (px, pz) in zip(face.loops, poly_pts, strict=True):
            loop[uv_layer].uv = ((px + hw) / size, (pz + hh) / size)

        bm.normal_update()
        bm.verts.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        return bm


class ImpostorManager:
    """Manages scene creation, texture assignment, and engine material setup for Impostors."""

    @staticmethod
    def _wire_ortho_pbr_nodes(
        nodes: bpy.types.Nodes,
        links: bpy.types.NodeLinks,
        target_engine: str,
    ) -> None:
        """Builds Principled BSDF and unbound BaseColor/Normal/ORM shader slots for orthogonal impostors."""
        node_output = nodes.new(type="ShaderNodeOutputMaterial")
        node_output.location = (400, 0)
        node_bsdf = nodes.new(type="ShaderNodeBsdfPrincipled")
        node_bsdf.location = (0, 0)
        links.new(node_bsdf.outputs["BSDF"], node_output.inputs["Surface"])

        tex_base = nodes.new(type="ShaderNodeTexImage")
        tex_base.name = "Tex_BaseColor"
        tex_base.label = "Base Color & Alpha"
        tex_base.location = (-400, 200)
        tex_base.mute = True
        links.new(tex_base.outputs["Color"], node_bsdf.inputs["Base Color"])
        if "Alpha" in node_bsdf.inputs:
            links.new(tex_base.outputs["Alpha"], node_bsdf.inputs["Alpha"])

        tex_norm = nodes.new(type="ShaderNodeTexImage")
        tex_norm.name = "Tex_Normal"
        tex_norm.label = "Normal Map"
        tex_norm.location = (-400, -100)
        tex_norm.mute = True
        node_norm_map = nodes.new(type="ShaderNodeNormalMap")
        node_norm_map.location = (-150, -100)
        links.new(tex_norm.outputs["Color"], node_norm_map.inputs["Color"])
        if "Normal" in node_bsdf.inputs:
            links.new(node_norm_map.outputs["Normal"], node_bsdf.inputs["Normal"])

        tex_orm = nodes.new(type="ShaderNodeTexImage")
        tex_orm.name = "Tex_ORM"
        tex_orm.label = "ORM / MaskMap"
        tex_orm.location = (-400, -350)
        tex_orm.mute = True
        node_separate = nodes.new(type="ShaderNodeSeparateColor")
        node_separate.location = (-150, -350)
        links.new(tex_orm.outputs["Color"], node_separate.inputs["Color"])

        if target_engine.upper() in {"UNITY", "UNITY_6"}:
            if "Metallic" in node_bsdf.inputs:
                links.new(node_separate.outputs["Red"], node_bsdf.inputs["Metallic"])
            if "Roughness" in node_bsdf.inputs:
                node_invert = nodes.new(type="ShaderNodeInvert")
                node_invert.location = (50, -350)
                links.new(tex_orm.outputs["Alpha"], node_invert.inputs["Color"])
                links.new(node_invert.outputs["Color"], node_bsdf.inputs["Roughness"])
        else:
            if "Roughness" in node_bsdf.inputs:
                links.new(node_separate.outputs["Green"], node_bsdf.inputs["Roughness"])
            if "Metallic" in node_bsdf.inputs:
                links.new(node_separate.outputs["Blue"], node_bsdf.inputs["Metallic"])

    @classmethod
    def create_impostor_material(
        cls,
        base_name: str,
        target_engine: str = "UE5",
        mode: str = "ORTHO_3_AXES",
        grid_size: int = 8,
        *,
        blend_data: BlendData,
    ) -> bpy.types.Material | None:
        """
        Creates or updates a dedicated PBR Impostor Material in Blender.
        Routes Octahedral modes to dynamic GPU atlas decoding and multi-plane modes to 1:1 PBR slots.
        """
        if blend_data is None:
            raise DependencyInjectionError("blend_data must not be None.")
        if not bpy:
            return None

        norm_grid = normalize_impostor_grid_size(grid_size)
        if mode in {"OCTAHEDRAL_HEMI", "OCTAHEDRAL_SPHERE"}:
            return create_octahedral_preview_material(
                mat_name=f"M_{base_name}_Impostor",
                base_color_path="",
                grid_size=norm_grid,
                target_engine=target_engine,
                mode=mode,
                view_dir_mode="VIEWPORT_INCOMING",
                allow_unbound_tex_nodes=True,
                blend_data=blend_data,
            )

        mat_name = f"M_{base_name}_Impostor"
        mat = blend_data.materials.get(mat_name)
        if not mat:
            mat = blend_data.materials.new(name=mat_name)

        mat.use_nodes = True
        if not mat.node_tree:
            raise ImpostorBakeError("Impostor material has no node tree.")

        mat.surface_render_method = "DITHERED"
        mat.use_transparent_shadow = True
        mat.use_backface_culling = True
        mat.use_backface_culling_shadow = True

        mat.node_tree.nodes.clear()
        cls._wire_ortho_pbr_nodes(mat.node_tree.nodes, mat.node_tree.links, target_engine)
        return mat

    @classmethod
    def bind_baked_textures_to_material(
        cls,
        mat: bpy.types.Material | None,
        base_color_path: str = "",
        normal_path: str = "",
        orm_path: str = "",
        *,
        blend_data: BlendData,
    ) -> None:
        """Loads and assigns baked PNG files into TexImage shader nodes on Impostor material."""
        if blend_data is None:
            raise DependencyInjectionError("blend_data must not be None.")
        if not bpy or not mat or not mat.node_tree:
            return

        nodes = mat.node_tree.nodes
        bindings = (
            ("Tex_BaseColor", base_color_path, "sRGB"),
            ("Tex_Normal", normal_path, "Non-Color"),
            ("Tex_ORM", orm_path, "Non-Color"),
        )
        for node_name, img_path, colorspace in bindings:
            if not img_path or not os.path.exists(img_path):
                continue
            tex_node = nodes.get(node_name)
            if not tex_node or tex_node.type != "TEX_IMAGE":
                continue
            try:
                img = blend_data.images.load(img_path, check_existing=True)
                if img is None:
                    continue
                img.reload()
                set_colorspace_name(img.colorspace_settings, colorspace)
            except (RuntimeError, ValueError, OSError) as exc:
                raise ImpostorBakeError(f"Failed binding baked texture '{img_path}': {exc}") from exc
            tex_img_node = cast("bpy.types.ShaderNodeTexImage", tex_node)
            tex_img_node.image = img
            tex_img_node.mute = False

    @staticmethod
    def _resolve_target_collection(
        coll_name: str,
        scene: bpy.types.Scene | None,
        context: bpy.types.Context | None,
        blend_data: BlendData,
    ) -> bpy.types.Collection | None:
        """Finds or creates target collection and links it to the active scene."""
        sc = (
            scene
            or (context.scene if context else None)
            or (blend_data.scenes[0] if len(blend_data.scenes) > 0 else None)
        )
        target_coll = blend_data.collections.get(coll_name)
        if not target_coll:
            target_coll = blend_data.collections.new(coll_name)
            if sc and sc.collection:
                sc.collection.children.link(target_coll)
        return target_coll

    @staticmethod
    def _extract_object_coords(obj: bpy.types.Object) -> list[Vector]:
        """Extracts world-space bound_box or vertex coordinates from a single source object."""
        mat_w = obj.matrix_world
        if obj.bound_box:
            return [(mat_w @ Vector(c)) if mat_w is not None else Vector(c) for c in obj.bound_box]
        if obj.data is None:
            return []
        obj_data = cast("bpy.types.Mesh", obj.data)
        coords: list[Vector] = []
        for v_elem in obj_data.vertices or ():
            if v_elem.co is not None:
                v = Vector((v_elem.co.x, v_elem.co.y, v_elem.co.z))
                coords.append((mat_w @ v) if mat_w is not None else v)
        return coords

    @classmethod
    def _collect_world_bounds_coords(cls, mesh_objs: Sequence[bpy.types.Object]) -> list[Vector]:
        """Collects world-space bounding-box corners (or vertex coords) for source meshes."""
        all_coords: list[Vector] = []
        for obj in mesh_objs:
            all_coords.extend(cls._extract_object_coords(obj))
        return all_coords

    @staticmethod
    def _replace_impostor_mesh_datablock(
        impostor_name: str,
        bm: bmesh.types.BMesh,
        blend_data: BlendData,
    ) -> bpy.types.Mesh | None:
        """Removes any prior impostor object/mesh cleanly and converts BMesh to a fresh Mesh datablock."""
        try:
            existing = blend_data.objects.get(impostor_name)
            if existing is not None:
                old_mesh = existing.data
                blend_data.objects.remove(existing, do_unlink=True)
                if (
                    old_mesh is not None
                    and isinstance(old_mesh.users, int)
                    and old_mesh.users == 0
                    and blend_data.meshes.get(old_mesh.name)
                ):
                    remove_datablock_safe(blend_data.meshes, old_mesh, label="stale impostor mesh")

            impostor_mesh = blend_data.meshes.new(f"{impostor_name}_Mesh")
            if impostor_mesh is not None:
                bm.to_mesh(impostor_mesh)
            return impostor_mesh
        finally:
            bm.free()

    @classmethod
    def _populate_impostor_object(
        cls,
        impostor_obj: bpy.types.Object,
        impostor_mesh: bpy.types.Mesh,
        target_coll: bpy.types.Collection,
        *,
        base_name: str,
        mode: str,
        target_engine: str,
        atlas_resolution: int,
        norm_grid: int,
        sphere_center: Sequence[float] | Vector,
        is_octahedral: bool,
        bounds_dims: tuple[float, float, float],
        blend_data: BlendData,
    ) -> None:
        """Configures metadata, material, and collection linkage on a new impostor object."""
        impostor_obj.location = (
            Vector((sphere_center[0], sphere_center[1], sphere_center[2])) if is_octahedral else Vector((0.0, 0.0, 0.0))
        )
        impostor_obj["_is_impostor"] = True
        impostor_obj["_impostor_base_name"] = base_name
        impostor_obj["_impostor_mode"] = mode
        impostor_obj["_impostor_grid_size"] = norm_grid
        impostor_obj["_impostor_atlas_resolution"] = max(1, int(atlas_resolution))
        impostor_obj["_impostor_target_engine"] = target_engine
        impostor_obj["_impostor_canonical"] = target_engine.upper() == "CANONICAL"

        mat = cls.create_impostor_material(
            base_name, target_engine=target_engine, mode=mode, grid_size=norm_grid, blend_data=blend_data
        )
        if mat:
            impostor_mesh.materials.append(mat)
        target_coll.objects.link(impostor_obj)
        mode_label = f"octahedral {norm_grid}x{norm_grid}" if is_octahedral else "3 orthogonal planes"
        logger.info(
            "Generated Impostor '%s' (%s, Bounds: %.2fm x %.2fm x %.2fm)",
            impostor_obj.name,
            mode_label,
            bounds_dims[0],
            bounds_dims[1],
            bounds_dims[2],
        )

    @staticmethod
    def _cleanup_failed_impostor(
        blend_data: BlendData,
        impostor_obj: bpy.types.Object | None,
        impostor_mesh: bpy.types.Mesh,
    ) -> None:
        if impostor_obj is not None and blend_data.objects is not None:
            remove_datablock_safe(blend_data.objects, impostor_obj, do_unlink=True, label="impostor obj")
        if blend_data.meshes.get(impostor_mesh.name):
            remove_datablock_safe(blend_data.meshes, impostor_mesh, label="impostor mesh")

    @classmethod
    def _build_impostor_mesh_and_bounds(
        cls,
        all_coords: Sequence[Vector],
        mode: str,
        impostor_name: str,
        blend_data: BlendData,
    ) -> tuple[bpy.types.Mesh | None, tuple[float, float, float], Vector | tuple[float, float, float], bool]:
        bounds_dims = (
            max(max(c.x for c in all_coords) - min(c.x for c in all_coords), 0.5),
            max(max(c.y for c in all_coords) - min(c.y for c in all_coords), 0.5),
            max(max(c.z for c in all_coords) - min(c.z for c in all_coords), 0.5),
        )
        is_octahedral = mode in {"OCTAHEDRAL_HEMI", "OCTAHEDRAL_SPHERE"}
        sphere_center, _ = compute_bounding_sphere(all_coords)
        bm = (
            ImpostorMeshBuilder.build_octahedral_cutout_polygon(
                coords=all_coords, padding_pct=0.04, bevel_pct=0.25, center_origin=True
            )
            if is_octahedral
            else ImpostorMeshBuilder.build_intersecting_quads(coords=all_coords, padding_pct=0.02)
        )
        impostor_mesh = cls._replace_impostor_mesh_datablock(impostor_name, bm, blend_data) if bm else None
        return impostor_mesh, bounds_dims, sphere_center, is_octahedral

    @classmethod
    def generate_impostor_for_objects(
        cls,
        mesh_objs: Sequence[bpy.types.Object],
        base_name: str,
        mode: str = "ORTHO_3_AXES",
        target_engine: str = "UE5",
        target_collection_name: str = "",
        atlas_resolution: int = 2048,
        scene: bpy.types.Scene | None = None,
        context: bpy.types.Context | None = None,
        grid_size: int = 8,
        impostor_object_name: str = "",
        *,
        blend_data: BlendData,
    ) -> bpy.types.Object | None:
        """Constructs and links the Impostor billboard object and material into target collection."""
        if blend_data is None:
            raise DependencyInjectionError("blend_data must not be None.")
        if not bpy or not mesh_objs:
            return None

        coll_name = target_collection_name or f"{base_name}_LOD_Impostor"
        target_coll = cls._resolve_target_collection(coll_name, scene, context, blend_data)
        all_coords = cls._collect_world_bounds_coords(mesh_objs) if target_coll else []
        if not target_coll or not all_coords:
            return None

        impostor_name = impostor_object_name or target_collection_name or f"{base_name}_LOD_Impostor"
        impostor_mesh, bounds_dims, sphere_center, is_octahedral = cls._build_impostor_mesh_and_bounds(
            all_coords, mode, impostor_name, blend_data
        )
        if not impostor_mesh:
            return None

        norm_grid = normalize_impostor_grid_size(grid_size)
        impostor_obj: bpy.types.Object | None = None
        completed = False
        try:
            impostor_obj = blend_data.objects.new(impostor_name, impostor_mesh)
            cls._populate_impostor_object(
                impostor_obj,
                impostor_mesh,
                target_coll,
                base_name=base_name,
                mode=mode,
                target_engine=target_engine,
                atlas_resolution=atlas_resolution,
                norm_grid=norm_grid,
                sphere_center=sphere_center,
                is_octahedral=is_octahedral,
                bounds_dims=bounds_dims,
                blend_data=blend_data,
            )
            completed = True
            return impostor_obj
        finally:
            if not completed:
                cls._cleanup_failed_impostor(blend_data, impostor_obj, impostor_mesh)


def resolve_impostor_export_dir(
    raw_dir: str = "",
    default_subfolder: str = "Textures",
    *,
    blend_data: BlendData,
    blend_filepath: str = "",
) -> str:
    """Safely resolves export directories handling Blender '//' paths, unsaved scenes, and Windows drive/UNC paths."""
    if blend_data is None:
        raise DependencyInjectionError("blend_data must not be None.")

    path_str = (raw_dir or "").strip() or f"//{default_subfolder}/"
    effective_fp = blend_filepath or (blend_data.filepath or "")

    if path_str.startswith("//"):
        rel_part = path_str[2:].lstrip("/\\") or default_subfolder
        if effective_fp:
            resolved = os.path.abspath(os.path.join(os.path.dirname(effective_fp), rel_part))
        else:
            resolved = os.path.join(tempfile.gettempdir(), "OmniMesh", rel_part)
    else:
        norm_slashes = path_str.replace("/", "\\")
        has_drive = len(split_drive_portable(path_str)[0]) >= 2
        is_unc = norm_slashes.startswith(r"\\") and len(norm_slashes.split("\\")) > 3
        if is_unc or has_drive or os.path.isabs(path_str):
            resolved = path_str
        elif effective_fp:
            resolved = os.path.abspath(os.path.join(os.path.dirname(effective_fp), path_str))
        else:
            resolved = os.path.join(tempfile.gettempdir(), "OmniMesh", path_str)

    clean_path = os.path.normpath(resolved)
    if default_subfolder and os.path.basename(clean_path).lower() != default_subfolder.lower():
        clean_path = os.path.join(clean_path, default_subfolder)

    try:
        os.makedirs(clean_path, exist_ok=True)
        return clean_path
    except OSError as exc:
        logger.warning("Could not create directory '%s', falling back to tempdir: %s", clean_path, exc)
        fallback_path = os.path.join(tempfile.gettempdir(), "OmniMesh", default_subfolder)

    try:
        os.makedirs(fallback_path, exist_ok=True)
    except OSError as fb_exc:
        raise ImpostorBakeError(f"Could not create impostor export directory '{fallback_path}': {fb_exc}") from fb_exc
    return fallback_path


def clear_stale_impostor_masters(export_dir: str, base_name: str) -> int:
    """Remove stale canonical ``*_Master.png`` impostor textures under ``export_dir``."""
    safe_base = sanitize_filename(base_name) or "Asset"
    root = Path(export_dir).resolve()
    removed = 0
    for master_sfx in ("_BaseColor_Master.png", "_Normal_Master.png", "_ORM_Master.png"):
        candidate = (root / f"T_{safe_base}_Impostor{master_sfx}").resolve()
        if not candidate.is_relative_to(root):
            raise ImpostorBakeError(f"Refusing to delete impostor master outside export directory: {candidate}")
        if candidate.is_file():
            try:
                candidate.unlink()
                removed += 1
            except OSError as exc:
                raise ImpostorBakeError(f"Failed removing stale impostor master '{candidate.name}': {exc}") from exc
    return removed
