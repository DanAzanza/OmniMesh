"""
OmniMesh Core Optimization & LOD Engine.
Blender 5.0+ and 5.2 LTS Compatible.

Provides modular mathematical metrics, mesh sanitization, decimation,
material optimization, collision decomposition, and normal handling.
"""

from .exceptions import (
    AnimationError,
    CollectionHierarchyError,
    DecimationError,
    DependencyInjectionError,
    ExportPipelineError,
    ImportPipelineError,
    ImpostorBakeError,
    MaterialError,
    OmniMeshError,
    RiggingError,
    TopologyError,
)

__all__ = [
    "OmniMeshError",
    "DecimationError",
    "TopologyError",
    "CollectionHierarchyError",
    "ExportPipelineError",
    "ImpostorBakeError",
    "RiggingError",
    "AnimationError",
    "MaterialError",
    "ImportPipelineError",
    "DependencyInjectionError",
]
