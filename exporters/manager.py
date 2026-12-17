"""
OmniMesh Exporter Manager & Master Engine Dispatcher.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import bpy
    from .base import EngineExporterBase

from .msfs_export import MSFSExporter
from .ue5_export import UE5Exporter
from .unity_export import UnityExporter

try:
    from ..core.exceptions import OmniMeshError
except (ImportError, ValueError):
    from core.exceptions import OmniMeshError

logger = logging.getLogger(__name__)


class ExporterManager:
    """Master router dispatching export requests across target game engines."""

    _EXPORTERS: dict[str, type[EngineExporterBase]] = {
        "UE5": UE5Exporter,
        "UNITY_6": UnityExporter,
        "MSFS_2024": MSFSExporter,
    }

    @classmethod
    def get_exporter(cls, target_engine: str) -> type[EngineExporterBase] | None:
        """Returns corresponding exporter class for target engine identifier."""
        return cls._EXPORTERS.get(str(target_engine or "").strip())

    @classmethod
    def export_asset(
        cls,
        context: bpy.types.Context | None,
        target_engine: str,
        export_dir: str,
        asset_name: str,
        **kwargs: object,
    ) -> tuple[bool, str]:
        """Dispatches export request to the registered engine exporter."""
        engine_key = str(target_engine or "").strip()
        exporter = cls.get_exporter(engine_key)
        if exporter is None:
            return False, f"Unknown target engine exporter: {target_engine}"

        if not isinstance(export_dir, str) or not export_dir.strip() or "\x00" in export_dir:
            return False, "Export directory path is empty or contains invalid null bytes."

        try:
            if engine_key == "MSFS_2024" and kwargs.get("full_package", True) and issubclass(exporter, MSFSExporter):
                raw_pkg = kwargs.get("package_name")
                pkg_name = raw_pkg.strip() if isinstance(raw_pkg, str) else ""
                return exporter.export_project_package(context, export_dir, pkg_name or asset_name, **kwargs)

            return exporter.export_asset(context, export_dir, asset_name, **kwargs)
        except OmniMeshError as exc:
            logger.error("Export pipeline error for %s (%s): %s", asset_name, engine_key, exc)
            return False, str(exc)
