"""
PBR Texture Semantic Classifier for OmniMesh.
Identifies texture map roles (Albedo, ORM, Normal, etc.) using tokenized regexes,
UDIM stripping, resolution filtering, and dynamic JSON preset definitions.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any

from .pbr_presets import (
    DEFAULT_PRESET_ID,
    PBRImportPresetManager,
)

logger = logging.getLogger(__name__)


class PBRSemanticClassifier:
    """
    Dynamic semantic texture classifier supporting JSON preset templates,
    UDIM stripping, resolution filtering, and token-bounded regex matching.
    """

    STRIP_PATTERNS = [
        re.compile(r"[._-](?:10\d{2}|u\d+_v\d+)(?=\.[^.]+$|$)", re.IGNORECASE),
        re.compile(r"[._-](?:[1-8]k|1024|2048|4096|8192)(?=\.[^.]+$|$)", re.IGNORECASE),
        re.compile(r"[._-](?:lod[0-4]|proxy|high|low)(?=\.[^.]+$|$)", re.IGNORECASE),
        re.compile(r"\.\d{3}$", re.IGNORECASE),
    ]

    @classmethod
    def clean_stem(cls, filename: str) -> str:
        """Strips path, extension, UDIMs, and resolution tags from filename."""
        normalized = str(filename).replace("\\", "/")
        basename = normalized.rsplit("/", 1)[-1]
        if basename.lower().endswith(".png.dds"):
            stem = basename[:-8]
        else:
            stem = os.path.splitext(basename)[0]
        for _ in range(4):
            prev = stem
            for pattern in cls.STRIP_PATTERNS:
                stem = pattern.sub("", stem)
            if stem == prev:
                break
        return stem

    @classmethod
    def classify_with_preset(cls, filename: str, preset: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
        """
        Classifies filename against a preset's map definitions.
        Sorts all candidate suffixes by length descending to ensure longer tokens
        match before shorter prefixes.
        Returns (map_id, map_dict) or None.
        """
        if not isinstance(preset, dict):
            return None
        maps = preset.get("maps", [])
        if not isinstance(maps, list):
            return None

        clean = cls.clean_stem(filename)
        candidates: list[tuple[str, str, dict[str, Any]]] = []
        for m in maps:
            if not isinstance(m, dict):
                continue
            raw_id = m.get("id", "")
            map_id = raw_id if isinstance(raw_id, str) else ""
            suffixes = m.get("suffixes", [])
            if not isinstance(suffixes, list):
                continue
            for s in suffixes:
                if not isinstance(s, str):
                    continue
                s_clean = s.lstrip("._-")
                if s_clean:
                    candidates.append((s_clean, map_id, m))

        candidates.sort(key=lambda x: len(x[0]), reverse=True)

        for s_clean, map_id, map_def in candidates:
            pattern = re.compile(rf"(?:^|[._-]){re.escape(s_clean)}(?:[._-]|$)", re.IGNORECASE)
            if pattern.search(clean):
                return map_id, map_def

        return None

    @classmethod
    def classify(cls, filename: str) -> str | None:
        """Backward-compatible fallback classification using default preset."""
        preset = PBRImportPresetManager.get_preset(DEFAULT_PRESET_ID)
        res = cls.classify_with_preset(filename, preset)
        if not res:
            return None
        map_id = res[0].upper()
        if map_id == "BASE_COLOR":
            return "BASE_COLOR"
        if map_id == "ORM":
            return "PACKED_ORM"
        if map_id == "NORMAL":
            normal_fmt = str(res[1].get("normal_format", "OPENGL")).upper()
            return "NORMAL_DIRECTX" if normal_fmt == "DIRECTX" else "NORMAL_OPENGL"
        return map_id
