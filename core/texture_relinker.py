"""
OmniMesh Project Texture Verification & Relinking Engine.
Provides high-performance, multimap-indexed discovery and automatic relinking
of missing, broken, or external project textures across nested directories.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, cast

from .compat import reload_image_buffer
from .exceptions import DependencyInjectionError, OmniMeshError
from .io_utils import resolve_blender_path, split_drive_portable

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


class _TiledImageProto(Protocol):
    tiles: Iterable[object]


class _TileNumberProto(Protocol):
    number: int


IGNORED_DIRECTORIES: frozenset[str] = frozenset(
    {
        ".git",
        ".svn",
        ".hg",
        "node_modules",
        "__pycache__",
        ".venv",
        "venv",
        "env",
        ".idea",
        ".vscode",
        "_packageint",
        "intermediate",
        "binaries",
        "saved",
        "deriveddatacache",
        ".pytest_cache",
        ".ruff_cache",
    }
)

SUPPORTED_TEXTURE_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".dds", ".jpg", ".jpeg", ".tga", ".tif", ".tiff", ".bmp", ".webp", ".exr", ".hdr"}
)

EXTENSION_FALLBACKS: dict[str, tuple[str, ...]] = {
    ".png": (".dds", ".png.dds", ".tga", ".jpg"),
    ".png.dds": (".png", ".dds", ".tga"),
    ".dds": (".png", ".png.dds", ".tga"),
    ".jpg": (".png", ".dds", ".jpeg"),
    ".jpeg": (".jpg", ".png", ".dds"),
    ".tga": (".png", ".dds"),
    ".tif": (".tiff", ".png", ".dds"),
    ".tiff": (".tif", ".png", ".dds"),
}


@dataclass(frozen=True)
class RelinkSummary:
    """Immutable audit and execution summary of texture verification and relinking."""

    total_checked: int = 0
    already_valid: int = 0
    relinked: int = 0
    missing_unresolved: int = 0
    relinked_pairs: tuple[tuple[str, str], ...] = ()


class ProjectTextureRelinker:
    """High-performance indexer and relinker for project asset textures."""

    @staticmethod
    def _is_udim_valid(img: bpy.types.Image, abs_pattern: str) -> bool:
        tile_numbers: list[int] = []
        try:
            for tile in cast(_TiledImageProto, img).tiles:
                tile_numbers.append(int(cast(_TileNumberProto, tile).number))
        except (AttributeError, TypeError, ValueError):
            tile_numbers = []
        if "<UDIM>" in abs_pattern:
            candidates = tile_numbers or [1001]
            return any(os.path.isfile(abs_pattern.replace("<UDIM>", str(t))) for t in candidates)
        return os.path.isfile(abs_pattern)

    @staticmethod
    def is_image_valid(
        img: bpy.types.Image | None,
        blend_filepath: str | None = None,
        *,
        blend_data: BlendData,
    ) -> bool:
        """Determines if a Blender Image datablock has valid pixel data or exists on disk."""
        if blend_data is None:
            raise DependencyInjectionError("blend_data is required for is_image_valid.")
        if img is None:
            return False
        if img.source in ("GENERATED", "VIEWER"):
            return True
        if img.packed_file is not None or (img.packed_files is not None and len(img.packed_files) > 0):
            return True

        raw_filepath = img.filepath or ""
        if not raw_filepath:
            return False

        abs_path = ProjectTextureRelinker.resolve_absolute_image_path(
            raw_filepath, blend_filepath, blend_data=blend_data
        )
        if not abs_path:
            return False
        if img.source == "TILED":
            return ProjectTextureRelinker._is_udim_valid(img, abs_path)
        return os.path.isfile(abs_path)

    @staticmethod
    def resolve_absolute_image_path(
        raw_filepath: str,
        blend_filepath: str | None = None,
        *,
        blend_data: BlendData,
    ) -> str:
        """Converts a Blender relative or absolute path into a normalized filesystem path."""
        if blend_data is None:
            raise DependencyInjectionError("blend_data is required for resolve_absolute_image_path.")
        if not raw_filepath:
            return ""

        effective_blend = blend_filepath or blend_data.filepath or ""
        abspath_fn = bpy.path.abspath if bpy else None
        return resolve_blender_path(
            raw_filepath,
            effective_blend,
            abspath_fn=abspath_fn,
            fallback_raw_on_unsaved=True,
        )

    @staticmethod
    def _resolve_safe_texture_path(root_path: Path, dirpath: str, fname: str, seen_paths: set[Path]) -> Path | None:
        fname_lower = fname.lower()
        if not any(fname_lower.endswith(ext) for ext in SUPPORTED_TEXTURE_EXTENSIONS):
            return None
        full_path = Path(dirpath, fname)
        if full_path.is_symlink():
            return None
        try:
            resolved_file = full_path.resolve()
            if not resolved_file.is_relative_to(root_path):
                return None
        except (OSError, RuntimeError):
            return None
        if resolved_file in seen_paths:
            return None
        seen_paths.add(resolved_file)
        return full_path

    @classmethod
    def _index_root_directory(
        cls,
        root_path: Path,
        max_depth: int,
        index: dict[str, list[Path]],
        seen_paths: set[Path],
    ) -> None:
        root_depth = len(root_path.parts)
        for dirpath, dirnames, filenames in os.walk(str(root_path), followlinks=False):
            depth = len(Path(dirpath).parts) - root_depth
            if depth > max_depth:
                dirnames.clear()
                continue
            if depth == max_depth:
                dirnames.clear()
            else:
                dirnames[:] = [d for d in dirnames if d.lower() not in IGNORED_DIRECTORIES]

            for fname in filenames:
                safe_path = cls._resolve_safe_texture_path(root_path, dirpath, fname, seen_paths)
                if safe_path is not None:
                    index.setdefault(fname.lower(), []).append(safe_path)

    @classmethod
    def build_texture_index(
        cls,
        search_roots: Sequence[Path | str],
        max_depth: int = 5,
    ) -> dict[str, list[Path]]:
        """Recursively indexes recognized texture files into a symlink-confined multimap."""
        index: dict[str, list[Path]] = {}
        seen_paths: set[Path] = set()
        for root in search_roots:
            try:
                root_path = Path(root).resolve()
            except (OSError, RuntimeError):
                continue
            if root_path.is_dir():
                cls._index_root_directory(root_path, max_depth, index, seen_paths)
        return index

    @staticmethod
    def score_candidate(candidate: Path, original_filepath: str) -> int:
        """Scores candidate path against original filepath based on folder hierarchy similarity."""
        norm_orig = original_filepath.replace("\\", "/").lower()
        orig_parts = {p for p in norm_orig.split("/") if p and p != ".."}
        cand_parts = {p.lower() for p in candidate.parts}
        score = len(orig_parts.intersection(cand_parts)) * 10
        if any(folder in cand_parts for folder in ("textures", "texture", "tex")):
            score += 5
        return score

    @staticmethod
    def _lookup_extension_fallbacks(clean_name: str, texture_index: dict[str, list[Path]]) -> list[Path] | None:
        if clean_name.endswith(".png.dds"):
            base_stem = clean_name[: -len(".png.dds")]
            ext = ".png.dds"
        else:
            dot_idx = clean_name.rfind(".")
            if dot_idx == -1:
                return None
            base_stem = clean_name[:dot_idx]
            ext = clean_name[dot_idx:]
        for alt_ext in EXTENSION_FALLBACKS.get(ext, ()):
            alt_candidates = texture_index.get(f"{base_stem}{alt_ext}")
            if alt_candidates:
                return alt_candidates
        return None

    @classmethod
    def find_matching_file(
        cls,
        filename: str,
        original_filepath: str,
        texture_index: dict[str, list[Path]],
    ) -> Path | None:
        """Finds the best matching path from the texture index, supporting extension aliases."""
        clean_name = filename.strip().lower()
        if not clean_name:
            return None

        candidates = texture_index.get(clean_name) or cls._lookup_extension_fallbacks(clean_name, texture_index)
        if not candidates:
            return None
        if len(candidates) == 1:
            return candidates[0]

        scored = sorted(
            candidates,
            key=lambda c: (-cls.score_candidate(c, original_filepath), str(c).lower()),
        )
        return scored[0]

    @staticmethod
    def _split_drive_portable(p: str) -> tuple[str, str]:
        """Splits drive letter portably across Windows and POSIX platforms."""
        return split_drive_portable(p)

    @staticmethod
    def make_relative_path(target_path: Path, blend_filepath: str | None) -> str:
        """Safely formats path relative to blend file if available, falling back to absolute."""
        if not blend_filepath:
            return str(target_path)

        try:
            target_str = str(target_path)
            blend_str = str(blend_filepath)
            target_drive, _ = ProjectTextureRelinker._split_drive_portable(target_str)
            blend_drive, _ = ProjectTextureRelinker._split_drive_portable(blend_str)

            if target_drive.lower() != blend_drive.lower():
                return str(target_path)

            if target_drive and os.name != "nt":
                t_no_drive = target_str[len(target_drive) :].replace("\\", "/")
                b_dir_no_drive = os.path.dirname(blend_str[len(blend_drive) :].replace("\\", "/"))
                if not b_dir_no_drive:
                    return str(target_path)
                rel_str = os.path.relpath(t_no_drive, b_dir_no_drive)
                return f"//{rel_str.replace(chr(92), '/')}"

            if not blend_drive and not os.path.isabs(blend_str):
                blend_dir = os.path.dirname(os.path.abspath(blend_str))
            else:
                blend_dir = os.path.dirname(blend_str)
            if not blend_dir:
                return str(target_path)
            rel_str = os.path.relpath(target_str, blend_dir)
            return f"//{rel_str.replace(chr(92), '/')}"
        except (ValueError, RuntimeError, OSError):
            return str(target_path)

    @staticmethod
    def _extract_filename(raw_path: str) -> str:
        """Extracts filename from Blender '//subdir/file.png' or OS paths without Windows UNC misparsing."""
        cleaned = raw_path.strip().replace("\\", "/").lstrip("/")
        return cleaned.rsplit("/", 1)[-1] if cleaned else ""

    @classmethod
    def _collect_missing_images(
        cls,
        images: Sequence[bpy.types.Image],
        resolved_blend_path: str | None,
        blend_data: BlendData,
    ) -> tuple[list[tuple[bpy.types.Image, str]], int, int]:
        missing_images: list[tuple[bpy.types.Image, str]] = []
        already_valid = 0
        unidentifiable_missing = 0
        for img in images:
            if cls.is_image_valid(img, resolved_blend_path, blend_data=blend_data):
                already_valid += 1
                continue
            fname = cls._extract_filename(img.filepath or "") or img.name or ""
            if fname:
                missing_images.append((img, fname))
            else:
                unidentifiable_missing += 1
        return missing_images, already_valid, unidentifiable_missing

    @staticmethod
    def _apply_relinked_path(img: bpy.types.Image, new_path_str: str) -> bool:
        prev_path = img.filepath or ""
        try:
            img.filepath = new_path_str
            reload_image_buffer(img)
            return True
        except (OmniMeshError, RuntimeError, TypeError, ValueError, AttributeError, OSError) as exc:
            img.filepath = prev_path
            logger.warning("Failed assigning relinked path to image '%s': %s", img.name, exc)
            return False

    @classmethod
    def relink_images(
        cls,
        images: Sequence[bpy.types.Image],
        search_roots: Sequence[Path | str],
        blend_filepath: str | None = None,
        make_relative: bool = True,
        max_depth: int = 5,
        *,
        blend_data: BlendData,
    ) -> RelinkSummary:
        """Audits images and relinks any missing files discovered within search roots."""
        if blend_data is None:
            raise DependencyInjectionError("blend_data is required for relink_images.")
        if not images or not search_roots:
            return RelinkSummary()

        resolved_blend_path = blend_filepath or blend_data.filepath or None
        missing_images, already_valid, unresolved_count = cls._collect_missing_images(
            images, resolved_blend_path, blend_data
        )
        if not missing_images:
            return RelinkSummary(
                total_checked=len(images),
                already_valid=already_valid,
                relinked=0,
                missing_unresolved=unresolved_count,
                relinked_pairs=(),
            )

        texture_index = cls.build_texture_index(search_roots, max_depth=max_depth)
        relinked_pairs: list[tuple[str, str]] = []
        for img, fname in missing_images:
            raw_path = img.filepath or ""
            match = cls.find_matching_file(fname, raw_path, texture_index)
            if match is None:
                unresolved_count += 1
                continue
            new_path_str = cls.make_relative_path(match, resolved_blend_path) if make_relative else str(match)
            if cls._apply_relinked_path(img, new_path_str):
                relinked_pairs.append((img.name, new_path_str))
            else:
                unresolved_count += 1

        return RelinkSummary(
            total_checked=len(images),
            already_valid=already_valid,
            relinked=len(relinked_pairs),
            missing_unresolved=unresolved_count,
            relinked_pairs=tuple(relinked_pairs),
        )
