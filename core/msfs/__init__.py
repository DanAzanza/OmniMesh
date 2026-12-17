"""
MSFS Subsystem for OmniMesh.
Provides aircraft package scanning, CST parsing/serialization for flight_model.cfg
and cameras.cfg, coordinate transformations, and scrape geometry analysis.
"""

from ..io_utils import detect_text_file_format as detect_file_format
from .camera_cst import MSFSCameraCST
from .cst_parser import MSFSCSTParser
from .models import (
    AircraftSpatialConfig,
    CameraConfigFile,
    CameraDefinition,
    CFGLineRecord,
    LightPoint,
    SpatialPoint,
)
from .project_scanner import (
    MSFSLODInfo,
    MSFSModelTargetInfo,
    MSFSProjectManifest,
    MSFSProjectScanner,
    find_package_root,
    parse_model_cfg,
    parse_model_xml,
    resolve_path_ci,
    sanitize_asset_name,
)
from .transforms import (
    FEET_TO_METERS,
    METERS_TO_FEET,
    blender_focal_length_to_msfs_zoom,
    blender_rotation_to_msfs_pbh,
    blender_to_msfs,
    format_coordinate_float,
    mirror_pbh_rotation,
    mirror_spatial_coords,
    msfs_pbh_to_blender_rotation,
    msfs_to_blender,
    msfs_zoom_to_blender_focal_length,
)
from .xml_merger import ModelXMLMerger

__all__ = [
    "FEET_TO_METERS",
    "METERS_TO_FEET",
    "AircraftSpatialConfig",
    "CFGLineRecord",
    "CameraConfigFile",
    "CameraDefinition",
    "LightPoint",
    "MSFSCSTParser",
    "MSFSCameraCST",
    "MSFSLODInfo",
    "MSFSModelTargetInfo",
    "MSFSProjectManifest",
    "MSFSProjectScanner",
    "ModelXMLMerger",
    "SpatialPoint",
    "blender_focal_length_to_msfs_zoom",
    "blender_rotation_to_msfs_pbh",
    "blender_to_msfs",
    "detect_file_format",
    "find_package_root",
    "format_coordinate_float",
    "mirror_pbh_rotation",
    "mirror_spatial_coords",
    "msfs_pbh_to_blender_rotation",
    "msfs_to_blender",
    "msfs_zoom_to_blender_focal_length",
    "parse_model_cfg",
    "parse_model_xml",
    "resolve_path_ci",
    "sanitize_asset_name",
]
