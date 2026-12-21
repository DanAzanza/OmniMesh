# pyright: reportInvalidTypeForm=none
"""OmniMesh MSFS 2024 Configuration Settings Properties.

Maintains MSFS 2024 flight model, lighting, cameras, options, and attached_objects.cfg path and status.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from bpy.props import BoolProperty, EnumProperty, FloatProperty, StringProperty
    from bpy.types import PropertyGroup
else:
    try:
        from bpy.props import BoolProperty, EnumProperty, FloatProperty, StringProperty
        from bpy.types import PropertyGroup
    except ImportError:
        from ..rna_helpers import mock_prop

        PropertyGroup = object
        BoolProperty = EnumProperty = FloatProperty = StringProperty = mock_prop

from .enums import MSFS_GEAR_STATE_ITEMS, MSFS_TARGET_VERSION_ITEMS


class OMNIMESH_MSFSConfigSettings(PropertyGroup):
    """Configuration properties for MSFS 2024 spatial, lights, cameras, and modular attachments."""

    export_full_package: BoolProperty(name="Export Full Package", default=True)
    target_version: EnumProperty(name="Target Version", items=MSFS_TARGET_VERSION_ITEMS, default="2024")
    with_exterior_show_interior: BoolProperty(name="Show Interior with Exterior", default=True)
    with_exterior_show_interior_hide_first_lod: BoolProperty(name="Hide First LOD Int", default=False)
    with_interior_force_first_lod: BoolProperty(name="Force First LOD Int", default=False)
    with_interior_show_exterior: BoolProperty(name="Show Exterior with Interior", default=True)
    preserve_decals: BoolProperty(name="Preserve Decals", default=True)

    spatial_cfg_path: StringProperty(
        name="Flight Model",
        subtype="FILE_PATH",
        default="",
        options={"PATH_SUPPORTS_BLEND_RELATIVE"},
    )
    systems_cfg_path: StringProperty(
        name="Systems / Lights",
        subtype="FILE_PATH",
        default="",
        options={"PATH_SUPPORTS_BLEND_RELATIVE"},
    )
    cameras_cfg_path: StringProperty(
        name="Cameras",
        subtype="FILE_PATH",
        default="",
        options={"PATH_SUPPORTS_BLEND_RELATIVE"},
    )
    spatial_status: StringProperty(name="Status", default="Ready")
    scrape_margin_m: FloatProperty(name="Scrape Margin (m)", default=0.0, min=-0.5, max=0.5)
    gear_state: EnumProperty(name="Gear State", items=MSFS_GEAR_STATE_ITEMS, default="STATIC_COMPRESSED")
    gear_compression_m: FloatProperty(name="Strut Compression (m)", default=0.12, min=0.0, max=1.0)
    calculated_cg_height_ft: FloatProperty(name="Static CG Height (ft)", default=0.0, precision=3)

    attached_objects_cfg_path: StringProperty(
        name="attached_objects.cfg",
        subtype="FILE_PATH",
        default="",
        options={"PATH_SUPPORTS_BLEND_RELATIVE"},
    )
    auto_parent_to_socket: BoolProperty(name="Auto-Parent Sockets", default=True)
    show_submodel_previews: BoolProperty(name="Show Previews", default=False)
    attachment_status: StringProperty(name="Attachment Status", default="Ready")


__all__ = ["OMNIMESH_MSFSConfigSettings"]
