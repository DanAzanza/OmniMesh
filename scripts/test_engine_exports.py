"""Multi-Engine Autonomous Export & Ingestion Test Runner for OmniMesh.

Tests export artifact integrity and downstream engine validation across MSFS 2024
ModelInfo XML schemas, descending minSize invariants, and glTF structure.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import re
import sys
import tempfile
import xml.etree.ElementTree as ET

REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("EngineExportTester")

_GUID_RE = re.compile(r"^\{[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}\}$")
_XML_UNSAFE_DECL_RE = re.compile(r"<!\s*(DOCTYPE|ENTITY)\b", re.IGNORECASE)


def _validate_gltf_file(gltf_path: str) -> bool:
    if not os.path.exists(gltf_path):
        return True
    with open(gltf_path, "r", encoding="utf-8") as gf:
        gltf_data = json.load(gf)
    if not isinstance(gltf_data, dict) or "asset" not in gltf_data:
        logger.error("Invalid glTF file structure: %s", gltf_path)
        return False
    return True


def _validate_lod_element(lod: ET.Element, idx: int, prev_min_size: float, export_dir: str) -> tuple[bool, float]:
    min_size_str = lod.get("minSize")
    model_file = lod.get("ModelFile")
    if min_size_str is None or model_file is None:
        logger.error("LOD element missing minSize or ModelFile: %s", ET.tostring(lod))
        return False, prev_min_size

    min_size = float(min_size_str)
    if min_size >= prev_min_size:
        logger.error("Non-descending minSize detected: LOD %d minSize=%s >= prev=%s", idx, min_size, prev_min_size)
        return False, min_size

    if not _validate_gltf_file(os.path.join(export_dir, model_file)):
        return False, min_size
    return True, min_size


def test_msfs_export(export_dir: str, asset_name: str, expected_final_min_size: float = 0.0) -> bool:
    """Validates an exported MSFS 2024 ModelInfo XML file and sibling glTF artifacts."""
    logger.info("=== Testing MSFS 2024 Export Artifacts ===")
    xml_file = os.path.join(export_dir, f"{asset_name}.xml")
    if not os.path.isfile(xml_file):
        logger.error("MSFS XML file not found: %s", xml_file)
        return False

    try:
        raw_xml = Path(xml_file).read_text(encoding="utf-8")
        if _XML_UNSAFE_DECL_RE.search(raw_xml):
            logger.error("Rejected unsafe XML containing DOCTYPE/ENTITY declaration: %s", xml_file)
            return False

        root = ET.fromstring(raw_xml)  # noqa: S314
        if root.tag != "ModelInfo":
            logger.error("Root tag is not ModelInfo, got: %s", root.tag)
            return False

        guid = root.get("guid", "")
        if not _GUID_RE.match(guid):
            logger.error("Invalid MSFS GUID format: %s", guid)
            return False

        lods = root.find("LODS")
        lod_elements = list(lods.findall("LOD")) if lods is not None else []
        if not lod_elements:
            logger.error("<LODS> section missing or empty in %s", xml_file)
            return False

        prev_min_size = float("inf")
        for idx, lod in enumerate(lod_elements):
            ok, prev_min_size = _validate_lod_element(lod, idx, prev_min_size, export_dir)
            if not ok:
                return False

        if float(lod_elements[-1].get("minSize", -1)) != expected_final_min_size:
            logger.error(
                "Final LOD tier minSize must be %s, got: %s",
                expected_final_min_size,
                lod_elements[-1].get("minSize"),
            )
            return False

        logger.info("[PASS] MSFS 2024 XML and glTF validation succeeded (%d tiers).", len(lod_elements))
        return True
    except (OSError, ValueError, ET.ParseError, json.JSONDecodeError) as exc:
        logger.error("MSFS validation failed with exception: %s", exc)
        return False


def main() -> int:
    """Runs standalone synthetic MSFS export artifact validation."""
    logger.info("Starting OmniMesh Export Artifact Test Suite")
    from exporters.msfs_export import MSFSExporter

    with tempfile.TemporaryDirectory() as tmpdir:
        sample_tiers = [
            {"index": 0, "screen_size_pct": 100.0, "obj_name": "SM_Test_LOD0"},
            {"index": 1, "screen_size_pct": 50.0, "obj_name": "SM_Test_LOD1"},
            {"index": 2, "screen_size_pct": 25.0, "obj_name": "SM_Test_LOD2"},
            {"index": 3, "screen_size_pct": 10.0, "obj_name": "SM_Test_LOD3"},
        ]
        xml_content = MSFSExporter.generate_model_info_xml("SM_Test", sample_tiers)
        Path(tmpdir, "SM_Test.xml").write_text(xml_content, encoding="utf-8")

        for i in range(len(sample_tiers)):
            payload = {"asset": {"version": "2.0"}, "scenes": [{"nodes": [0]}], "nodes": [{"name": f"LOD{i}"}]}
            Path(tmpdir, f"SM_Test_LOD{i}.gltf").write_text(json.dumps(payload), encoding="utf-8")

        msfs_ok = test_msfs_export(tmpdir, "SM_Test")

    if msfs_ok:
        logger.info("ALL MULTI-ENGINE EXPORT & INTEGRATION TESTS PASSED!")
        return 0
    logger.error("Some engine export tests failed. Check logs above.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
