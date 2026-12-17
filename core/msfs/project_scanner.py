"""
OmniMesh MSFS Project Scanner Subsystem.
Provides pure Python, headless auto-discovery and manifest parsing for MSFS 2020 / 2024 aircraft packages.
Discovers model XMLs, LOD glTFs, screen sizes (minSize), flight_model.cfg, systems.cfg, and cameras.cfg.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import math
from pathlib import Path
import re
import xml.etree.ElementTree as ET

from ..exceptions import ImportPipelineError
from ..io_utils import detect_text_file_format
from ._cst_common import parse_section_header, read_cfg_file, split_cfg_inline_comment

logger = logging.getLogger(__name__)

_DTD_OR_ENTITY_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)
_KNOWN_PACKAGE_SUBDIRS = frozenset(
    {
        "config",
        "model",
        "common",
        "flt",
        "panel",
        "sound",
        "soundai",
        "texture",
        "texture.base",
        "liveries",
        "presets",
    }
)


def _safe_glob(directory: Path, pattern: str, *, recursive: bool = False) -> list[Path]:
    """Lists matching entries in ``directory``, raising ImportPipelineError on OS errors."""
    if not directory.is_dir():
        return []
    try:
        iterator = directory.rglob(pattern) if recursive else directory.glob(pattern)
        return list(iterator)
    except OSError as exc:
        raise ImportPipelineError(
            f"Failed scanning '{directory}' ({pattern}): {exc}. Verify directory permissions."
        ) from exc


def _iter_subdirs(current: Path) -> list[Path]:
    """Lists immediate subdirectories of ``current``, raising ImportPipelineError on OS errors."""
    try:
        return [entry for entry in current.iterdir() if entry.is_dir()]
    except OSError as exc:
        raise ImportPipelineError(f"Failed scanning '{current}': {exc}. Verify directory permissions.") from exc


def _walk_dirs_bounded(root_dir: Path, max_depth: int = 4) -> list[Path]:
    """Lists subdirectories under ``root_dir`` up to ``max_depth`` levels deep."""
    found: list[Path] = []
    frontier = [root_dir]
    for _ in range(max_depth):
        next_frontier: list[Path] = []
        for current in frontier:
            children = _iter_subdirs(current)
            found.extend(children)
            next_frontier.extend(children)
        if not next_frontier:
            break
        frontier = next_frontier
    return found


@dataclass(frozen=True)
class MSFSLODInfo:
    """Represents a single LOD entry declared in a ModelInfo XML."""

    index: int
    min_size: float
    gltf_path: Path
    exists: bool


@dataclass(frozen=True)
class MSFSModelTargetInfo:
    """Represents a model target (e.g. 'normal' for exterior or 'interior' for flight deck)."""

    target_type: str  # "normal" or "interior"
    xml_path: Path | None
    lods: list[MSFSLODInfo] = field(default_factory=list)


@dataclass(frozen=True)
class MSFSModelOptions:
    """Represents options parsed from [model.options] in model.cfg."""

    with_exterior_show_interior: bool = True
    with_exterior_show_interior_hide_first_lod: bool = False
    with_interior_force_first_lod: bool = False
    with_interior_show_exterior: bool = True
    is_msfs_2024: bool = True
    has_explicit_section: bool = False


@dataclass(frozen=True)
class MSFSProjectManifest:
    """Comprehensive manifest discovered for an MSFS aircraft project package."""

    package_root: Path
    asset_name: str
    model_cfg_path: Path | None
    models: dict[str, MSFSModelTargetInfo]  # "normal" -> info, "interior" -> info
    flight_model_cfg_path: Path | None
    systems_cfg_path: Path | None
    cameras_cfg_path: Path | None
    variants: dict[str, MSFSModelTargetInfo] = field(default_factory=dict)
    model_options: MSFSModelOptions = field(default_factory=MSFSModelOptions)
    attached_objects_cfg_path: Path | None = None

    @property
    def has_geometry(self) -> bool:
        """Returns True if at least one model target or variant has at least one valid glTF LOD."""
        has_base = any(any(lod.exists for lod in m.lods) for m in self.models.values())
        has_var = any(any(lod.exists for lod in v.lods) for v in self.variants.values())
        return has_base or has_var

    @property
    def exterior_model(self) -> MSFSModelTargetInfo | None:
        """Returns the 'normal' (exterior) model info if present."""
        return self.models.get("normal")

    @property
    def interior_model(self) -> MSFSModelTargetInfo | None:
        """Returns the 'interior' model info if present."""
        return self.models.get("interior")


def _find_child_ci(directory: Path, target_lower: str) -> Path | None:
    """Finds a direct child of ``directory`` matching ``target_lower`` case-insensitively."""
    if not directory.is_dir():
        return None
    try:
        for entry in directory.iterdir():
            if entry.name.lower() == target_lower:
                return entry
    except OSError as exc:
        raise ImportPipelineError(f"Failed traversing '{directory}': {exc}. Verify directory permissions.") from exc
    return None


def _is_within_boundary(candidate: Path, boundary_root: Path | None) -> bool:
    """Returns True when ``candidate`` resolves inside ``boundary_root`` (or no boundary is set)."""
    if boundary_root is None:
        return True
    try:
        return candidate.resolve().is_relative_to(boundary_root.resolve())
    except OSError:
        return False


def _has_unsafe_path_syntax(part_clean: str) -> bool:
    """Rejects null bytes, leading root/UNC slashes, and drive-letter prefixes."""
    if "\x00" in part_clean or part_clean.startswith(("/", "\\")):
        return True
    return len(part_clean) >= 2 and part_clean[1] == ":" and part_clean[0].isalpha()


def _step_segment_ci(current: Path, segment: str) -> Path | None:
    """Advances one normalized path segment case-insensitively."""
    if segment == "..":
        return current.parent
    if not current.is_dir():
        return None
    return _find_child_ci(current, segment.lower())


def resolve_path_ci(
    base: Path,
    *parts: str,
    boundary_root: Path | None = None,
) -> Path | None:
    """Resolves a relative path case-insensitively within an optional boundary root."""
    current = base.resolve()
    resolved_boundary = boundary_root.resolve() if boundary_root is not None else None
    if not _is_within_boundary(current, resolved_boundary):
        return None

    for part in parts:
        part_clean = part.strip()
        if not part_clean:
            continue
        if _has_unsafe_path_syntax(part_clean):
            logger.warning("Rejected unsafe relative path segment: %r", part)
            return None
        for sp in re.split(r"[/\\]+", part_clean):
            if not sp or sp == ".":
                continue
            nxt = _step_segment_ci(current, sp)
            if nxt is None:
                return None
            current = nxt
            if not _is_within_boundary(current, resolved_boundary):
                logger.warning("Rejected path escaping package boundary '%s': %r", resolved_boundary, part)
                return None
    return current


def _safe_parse_xml(xml_str: str) -> ET.Element:
    """Parses XML while rejecting DTD/ENTITY declarations."""
    if _DTD_OR_ENTITY_RE.search(xml_str):
        raise ValueError("Forbidden DTD or XML entity declaration in ModelInfo XML")
    return ET.fromstring(xml_str)  # noqa: S314


def sanitize_asset_name(raw_name: str) -> str:
    """Sanitizes a string into a clean, valid Blender identifier without unwanted vendor prefixes."""
    clean = raw_name.strip()
    clean = re.sub(r"^(?:mycompany[_\-]|asobo[_\-]|microsoft[_\-])+", "", clean, flags=re.IGNORECASE)
    clean = re.sub(r"[^\w]", "_", clean)
    clean = re.sub(r"_+", "_", clean).strip("_")
    if not clean:
        clean = "Aircraft"
    if clean[0].isdigit():
        clean = f"Asset_{clean}"
    return clean[:64]


def _is_package_root_dir(d: Path) -> bool:
    """Returns True when ``d`` looks like an MSFS aircraft package root directory."""
    if d.name.lower() in _KNOWN_PACKAGE_SUBDIRS:
        return False
    if resolve_path_ci(d, "common", "model", "model.cfg") or resolve_path_ci(d, "common", "config", "flight_model.cfg"):
        return True
    return bool(resolve_path_ci(d, "model", "model.cfg") or resolve_path_ci(d, "config", "flight_model.cfg"))


def _score_package_candidate(candidate: Path) -> tuple[int, int, int]:
    """Ranks package root candidates, preferring full airplanes with `common/`."""
    part_penalty = 1 if "airplaneparts" in [p.lower() for p in candidate.parts] else 0
    has_common = 0 if resolve_path_ci(candidate, "common", "model", "model.cfg") else 1
    return (part_penalty, has_common, len(candidate.parts))


def find_package_root(start_path: Path | str) -> Path | None:
    """Heuristically detects the aircraft package directory around ``start_path``."""
    path = Path(start_path).resolve()
    if not path.exists():
        return None
    if not path.is_dir():
        path = path.parent

    curr = path
    for _ in range(4):
        if _is_package_root_dir(curr):
            return curr
        if curr.parent == curr:
            break
        curr = curr.parent

    candidates = [c for c in _walk_dirs_bounded(path, max_depth=4) if _is_package_root_dir(c)]
    if candidates:
        candidates.sort(key=_score_package_candidate)
        return candidates[0]

    if (path / "model.cfg").is_file() or (path / "flight_model.cfg").is_file():
        return path
    return path if path.is_dir() else None


def _extract_ini_section_entries(lines: list[str], target_lower: str) -> tuple[bool, list[tuple[str, str]]]:
    """Collects lowercased key/value pairs belonging to ``target_lower`` from INI lines."""
    found = False
    current_section = ""
    entries: list[tuple[str, str]] = []
    for raw_line in lines:
        sec_hdr = parse_section_header(raw_line)
        if sec_hdr is not None:
            current_section = sec_hdr.lower()
            if current_section == target_lower:
                found = True
            continue
        code, _cmt = split_cfg_inline_comment(raw_line)
        if current_section == target_lower and "=" in code:
            key_raw, val_raw = code.split("=", 1)
            entries.append((key_raw.strip().lower(), val_raw.strip()))
    return found, entries


def _read_ini_section(cfg_path: Path, target_section: str) -> tuple[bool, list[tuple[str, str]]]:
    """Reads lowercased key/value pairs from ``target_section`` tolerantly."""
    if not cfg_path.is_file():
        return False, []

    target_lower = target_section.strip().lower()
    try:
        lines, _enc, _bom, _nl = read_cfg_file(cfg_path)
        return _extract_ini_section_entries(lines, target_lower)
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        logger.warning("Error reading [%s] from '%s': %s", target_section, cfg_path, exc)
        return False, []


def _parse_ini_bool(val: str) -> bool:
    return val.strip().lower() in ("true", "1", "yes")


def parse_model_options(model_cfg_path: Path) -> MSFSModelOptions:
    """Parses [model.options] section in model.cfg if present."""
    has_section, entries = _read_ini_section(model_cfg_path, "model.options")
    if not has_section:
        return MSFSModelOptions(has_explicit_section=False, is_msfs_2024=False)

    options_dict = {key: _parse_ini_bool(val) for key, val in entries}
    return MSFSModelOptions(
        with_exterior_show_interior=options_dict.get("withexterior_showinterior", True),
        with_exterior_show_interior_hide_first_lod=options_dict.get("withexterior_showinterior_hidefirstlod", False),
        with_interior_force_first_lod=options_dict.get("withinterior_forcefirstlod", False),
        with_interior_show_exterior=options_dict.get("withinterior_showexterior", True),
        is_msfs_2024=True,
        has_explicit_section=True,
    )


def parse_model_cfg(model_cfg_path: Path) -> dict[str, str]:
    """Parses [models] section in model.cfg to extract XML references (normal, interior)."""
    _found, entries = _read_ini_section(model_cfg_path, "models")
    result: dict[str, str] = {}
    for key_raw, val_raw in entries:
        key = "normal" if key_raw == "exterior" else key_raw
        val = val_raw.strip("\"'")
        if key and val:
            result[key] = val
    return result


def _resolve_bounded_child(base_dir: Path, rel_path: str, boundary_root: Path | None) -> Path | None:
    """Resolves ``rel_path`` relative to ``base_dir`` (with CI fallback) inside ``boundary_root``."""
    cleaned = rel_path.strip()
    if not cleaned or _has_unsafe_path_syntax(cleaned):
        return None
    resolved_ci = resolve_path_ci(base_dir, cleaned, boundary_root=boundary_root)
    if resolved_ci is not None:
        return resolved_ci
    candidate = (base_dir / cleaned).resolve()
    if not _is_within_boundary(candidate, boundary_root):
        logger.warning("Rejected path outside package boundary '%s': %r", boundary_root, rel_path)
        return None
    return candidate


def _local_xml_tag(tag: str) -> str:
    """Strips an optional XML namespace prefix and lowercases the tag name."""
    return tag.rsplit("}", 1)[-1].lower()


def _parse_lod_element(
    child: ET.Element,
    index: int,
    xml_dir: Path,
    eff_boundary: Path,
) -> MSFSLODInfo | None:
    """Parses one `<LOD>` element into MSFSLODInfo, enforcing finite minSize and path confinement."""
    attrib_lower = {k.lower(): v for k, v in child.attrib.items()}
    raw_min = attrib_lower.get("minsize", "0")
    try:
        min_size = float(raw_min)
        if not math.isfinite(min_size) or min_size < 0.0:
            min_size = 0.0
    except ValueError:
        min_size = 0.0

    model_file = attrib_lower.get("modelfile", "").strip()
    if not model_file:
        return None
    target_path = _resolve_bounded_child(xml_dir, model_file, eff_boundary)
    if target_path is None:
        return None
    return MSFSLODInfo(index=index, min_size=min_size, gltf_path=target_path, exists=target_path.is_file())


def _collect_lods_from_xml(xml_str: str, xml_dir: Path, eff_boundary: Path) -> list[MSFSLODInfo]:
    """Extracts `<LOD>` entries from a parsed ModelInfo XML string."""
    root = _safe_parse_xml(xml_str)
    lods_elem = next((elem for elem in root.iter() if _local_xml_tag(elem.tag) == "lods"), None)
    if lods_elem is None:
        return []
    lods: list[MSFSLODInfo] = []
    for child in lods_elem:
        if _local_xml_tag(child.tag) != "lod":
            continue
        lod_item = _parse_lod_element(child, len(lods), xml_dir, eff_boundary)
        if lod_item is not None:
            lods.append(lod_item)
    return lods


def parse_model_xml(xml_path: Path, *, boundary_root: Path | None = None) -> list[MSFSLODInfo]:
    """Parses ModelInfo XML file and extracts <LODS> entries sorted by descending minSize."""
    if not xml_path.is_file():
        return []

    lods: list[MSFSLODInfo] = []
    xml_dir = xml_path.parent
    eff_boundary = boundary_root if boundary_root is not None else xml_dir.parent

    try:
        encoding, _bom, _nl = detect_text_file_format(xml_path)
        xml_str = xml_path.read_text(encoding=encoding, errors="replace")
        if xml_str.startswith("\ufeff"):
            xml_str = xml_str[1:]
        lods = _collect_lods_from_xml(xml_str, xml_dir, eff_boundary)
    except (ET.ParseError, OSError, UnicodeDecodeError, ValueError) as exc:
        logger.warning("Failed parsing ModelInfo XML '%s': %s", xml_path, exc)

    lods.sort(key=lambda item: item.min_size, reverse=True)
    return [
        MSFSLODInfo(index=i, min_size=item.min_size, gltf_path=item.gltf_path, exists=item.exists)
        for i, item in enumerate(lods)
    ]


class MSFSProjectScanner:
    """High-level scanner that resolves an MSFS aircraft package and yields a typed project manifest."""

    @classmethod
    def _discover_model_cfg(cls, root: Path) -> Path | None:
        """Finds the primary model.cfg within ``root``."""
        cfg = (
            resolve_path_ci(root, "common", "model", "model.cfg", boundary_root=root)
            or resolve_path_ci(root, "model", "model.cfg", boundary_root=root)
            or resolve_path_ci(root, "model.cfg", boundary_root=root)
        )
        if cfg is not None:
            return cfg
        for candidate in _safe_glob(root, "model.cfg", recursive=True):
            if candidate.is_file() and _is_within_boundary(candidate, root):
                return candidate
        return None

    @classmethod
    def _scan_base_models(
        cls,
        root: Path,
        model_cfg_path: Path | None,
    ) -> tuple[dict[str, MSFSModelTargetInfo], MSFSModelOptions]:
        """Loads primary model targets and [model.options] from ``model.cfg`` or fallback XMLs."""
        models_dict: dict[str, MSFSModelTargetInfo] = {}
        model_options = MSFSModelOptions(has_explicit_section=False)

        if model_cfg_path and model_cfg_path.is_file():
            model_dir = model_cfg_path.parent
            model_options = parse_model_options(model_cfg_path)
            for target_type, xml_rel in parse_model_cfg(model_cfg_path).items():
                xml_path = _resolve_bounded_child(model_dir, xml_rel, root)
                if xml_path is None:
                    continue
                lods = parse_model_xml(xml_path, boundary_root=root) if xml_path.is_file() else []
                models_dict[target_type] = MSFSModelTargetInfo(
                    target_type=target_type,
                    xml_path=xml_path if xml_path.is_file() else None,
                    lods=lods,
                )
            return models_dict, model_options

        for sdir in (root / "common" / "model", root / "model", root):
            if not sdir.is_dir():
                continue
            for xf in _safe_glob(sdir, "*.xml"):
                if not _is_within_boundary(xf, root):
                    continue
                lods = parse_model_xml(xf, boundary_root=root)
                if lods:
                    models_dict["normal"] = MSFSModelTargetInfo(target_type="normal", xml_path=xf, lods=lods)
                    return models_dict, model_options
        return models_dict, model_options

    @classmethod
    def _collect_variant_dirs(cls, root: Path, model_cfg_path: Path | None) -> list[Path]:
        """Discovers distinct `model.<variant>` subdirectories within ``root``."""
        search_roots = [root]
        common_dir = resolve_path_ci(root, "common", boundary_root=root)
        if common_dir and common_dir.is_dir():
            search_roots.append(common_dir)
        if model_cfg_path and model_cfg_path.is_file():
            for p_dir in (model_cfg_path.parent, model_cfg_path.parent.parent):
                if p_dir.is_dir() and _is_within_boundary(p_dir, root) and p_dir not in search_roots:
                    search_roots.append(p_dir)

        variant_dirs: list[Path] = []
        for sroot in search_roots:
            for entry in _safe_glob(sroot, "*"):
                if not (entry.is_dir() and entry.name.lower().startswith("model.")):
                    continue
                if not _is_within_boundary(entry, root):
                    continue
                if entry.name.split(".", 1)[1].strip() and entry not in variant_dirs:
                    variant_dirs.append(entry)
        return variant_dirs

    @classmethod
    def _scan_variant_models(
        cls,
        root: Path,
        model_cfg_path: Path | None,
        models_dict: dict[str, MSFSModelTargetInfo],
    ) -> dict[str, MSFSModelTargetInfo]:
        """Discovers sibling ``model.<variant>`` directories and classifies base vs variant targets."""
        variants_dict: dict[str, MSFSModelTargetInfo] = {}
        for vdir in cls._collect_variant_dirs(root, model_cfg_path):
            variant_key = vdir.name.split(".", 1)[1].strip().lower()
            v_cfg = resolve_path_ci(vdir, "model.cfg", boundary_root=root)
            if v_cfg is None or not v_cfg.is_file():
                continue
            v_targets = parse_model_cfg(v_cfg)
            v_xml_rel = v_targets.get("normal") or v_targets.get("exterior") or v_targets.get("interior")
            v_xml_path = _resolve_bounded_child(vdir, v_xml_rel, root) if v_xml_rel else None
            if v_xml_path is None:
                continue
            v_lods = parse_model_xml(v_xml_path, boundary_root=root) if v_xml_path.is_file() else []
            xml_if_exists = v_xml_path if v_xml_path.is_file() else None
            if variant_key in ("interior", "cockpit") or (
                "interior" in v_targets and "normal" not in v_targets and "exterior" not in v_targets
            ):
                models_dict["interior"] = MSFSModelTargetInfo("interior", xml_if_exists, v_lods)
            elif variant_key in ("exterior", "normal", "base") and "normal" not in models_dict:
                models_dict["normal"] = MSFSModelTargetInfo("normal", xml_if_exists, v_lods)
            else:
                variants_dict[variant_key] = MSFSModelTargetInfo("variant", xml_if_exists, v_lods)
        return variants_dict

    @classmethod
    def _discover_attached_objects_cfg(cls, root: Path) -> Path | None:
        """Finds MSFS 2024 ``attached_objects.cfg`` or ``attachment.cfg`` within ``root``."""
        direct = (
            resolve_path_ci(root, "common", "config", "attached_objects.cfg", boundary_root=root)
            or resolve_path_ci(root, "config", "attached_objects.cfg", boundary_root=root)
            or resolve_path_ci(root, "attached_objects.cfg", boundary_root=root)
        )
        if direct is not None:
            return direct
        att_root = resolve_path_ci(root, "attachments", boundary_root=root)
        if not (att_root and att_root.is_dir()):
            return None
        for cand in _safe_glob(att_root, "*.cfg", recursive=True):
            if (
                cand.name.lower() in ("attached_objects.cfg", "attachment.cfg")
                and cand.is_file()
                and _is_within_boundary(cand, root)
            ):
                return cand
        return None

    @classmethod
    def scan(cls, folder_path: Path | str) -> MSFSProjectManifest:
        """Scans the given folder or auto-discovered package root and builds an MSFSProjectManifest."""
        root = find_package_root(folder_path) or Path(folder_path).resolve()
        asset_name = sanitize_asset_name(root.name)

        model_cfg_path = cls._discover_model_cfg(root)
        models_dict, model_options = cls._scan_base_models(root, model_cfg_path)
        variants_dict = cls._scan_variant_models(root, model_cfg_path, models_dict)

        flight_model_cfg = (
            resolve_path_ci(root, "common", "config", "flight_model.cfg", boundary_root=root)
            or resolve_path_ci(root, "config", "flight_model.cfg", boundary_root=root)
            or resolve_path_ci(root, "flight_model.cfg", boundary_root=root)
        )
        systems_cfg = (
            resolve_path_ci(root, "common", "config", "systems.cfg", boundary_root=root)
            or resolve_path_ci(root, "config", "systems.cfg", boundary_root=root)
            or resolve_path_ci(root, "systems.cfg", boundary_root=root)
            or resolve_path_ci(root, "common", "config", "light.cfg", boundary_root=root)
            or resolve_path_ci(root, "config", "light.cfg", boundary_root=root)
            or resolve_path_ci(root, "light.cfg", boundary_root=root)
        )
        cameras_cfg = (
            resolve_path_ci(root, "common", "config", "cameras.cfg", boundary_root=root)
            or resolve_path_ci(root, "config", "cameras.cfg", boundary_root=root)
            or resolve_path_ci(root, "cameras.cfg", boundary_root=root)
        )

        return MSFSProjectManifest(
            package_root=root,
            asset_name=asset_name,
            model_cfg_path=model_cfg_path,
            models=models_dict,
            flight_model_cfg_path=flight_model_cfg,
            systems_cfg_path=systems_cfg,
            cameras_cfg_path=cameras_cfg,
            variants=variants_dict,
            model_options=model_options,
            attached_objects_cfg_path=cls._discover_attached_objects_cfg(root),
        )
