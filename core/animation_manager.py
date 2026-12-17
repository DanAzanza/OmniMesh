"""
OmniMesh Multi-Engine Animation & Action Tagging Manager.
Discovers, sanitizes, and categorizes Blender Actions and NLA tracks on active assets,
ensuring clean cross-engine export (glTF/FBX) and deterministic MSFS ModelInfo XML
<Animation> and <PartInfo> generation without broken GUID references.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import logging
import math
from typing import TYPE_CHECKING, TypedDict
import uuid
from xml.sax.saxutils import escape as xml_escape

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from bpy.types import Action, BlendData, Object
else:
    try:
        from bpy.types import Action, BlendData, Object
    except ImportError:
        Action = object
        BlendData = object
        Object = object

from .animations import AnimationRigSanitizer
from .exceptions import AnimationError, DependencyInjectionError


class AnimationActionInfo(TypedDict):
    """Typed metadata dictionary extracted for a discovered Blender Action."""

    name: str
    sanitized_name: str
    start_frame: int
    end_frame: int
    length: int
    category: str
    guid: str
    bound_object: str


SIMVAR_MAPPINGS: dict[str, str] = {
    "LANDING_GEAR": "GEAR TOTAL PCT EXTENDED",
    "FLIGHT_CONTROL": "AILERON POSITION",
    "DOOR": "CANOPY OPEN",
    "COCKPIT_CONTROL": "GENERAL ENG THROTTLE LEVER POSITION:1",
    "PROP_BLUR": "PROP ROTATION ANGLE:1",
    "GENERIC": "TIME OF DAY",
}


def _collect_object_actions(obj: Object, discovered_actions: dict[str, AnimationActionInfo]) -> None:
    """Collects active action and NLA strip actions bound to a single scene object."""
    anim_data = obj.animation_data
    if not anim_data:
        return

    act = anim_data.action
    if act is not None and act.name and act.name not in discovered_actions:
        discovered_actions[act.name] = _extract_action_info(act, obj)

    for track in anim_data.nla_tracks or ():
        for strip in track.strips or ():
            strip_act = strip.action
            if strip_act is not None and strip_act.name and strip_act.name not in discovered_actions:
                discovered_actions[strip_act.name] = _extract_action_info(strip_act, obj)


def scan_asset_animations(
    blend_data: BlendData,
    asset_name: str,
) -> list[AnimationActionInfo]:
    """Scans armatures and animated meshes associated with ``asset_name`` in ``blend_data``."""
    if blend_data is None:
        raise DependencyInjectionError("blend_data must not be None when scanning asset animations.")

    clean_asset = str(asset_name).strip() or "Asset"
    discovered_actions: dict[str, AnimationActionInfo] = {}

    target_objects: list[Object] = []
    root_col = blend_data.collections.get(clean_asset)
    if root_col is not None and root_col.all_objects:
        target_objects = list(root_col.all_objects)

    if not target_objects:
        target_objects = [
            obj for obj in blend_data.objects if obj.name == clean_asset or obj.name.startswith(f"{clean_asset}_")
        ]

    for obj in target_objects:
        _collect_object_actions(obj, discovered_actions)

    return list(discovered_actions.values())


def _extract_action_info(action: Action | None, bound_object: Object | None) -> AnimationActionInfo:
    """Extracts frame range, semantic tags, and deterministic GUID for an action."""
    if not action:
        return {
            "name": "Action",
            "sanitized_name": "Action",
            "start_frame": 0,
            "end_frame": 100,
            "length": 100,
            "category": "GENERIC",
            "guid": "",
            "bound_object": bound_object.name if bound_object else "",
        }
    raw_name = action.name or "Action"
    sanitized = AnimationRigSanitizer.sanitize_action_name(raw_name)

    frame_range = action.frame_range
    if (
        frame_range is not None
        and len(frame_range) >= 2
        and math.isfinite(float(frame_range[0]))
        and math.isfinite(float(frame_range[1]))
    ):
        start_frame = int(round(float(frame_range[0])))
        end_frame = int(round(float(frame_range[1])))
    else:
        start_frame = 0
        end_frame = 0
    length = max(1, end_frame - start_frame)

    category = str(action.get("_omnimesh_category", "GENERIC"))
    guid = str(action.get("_omnimesh_guid", ""))
    if not guid:
        guid = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"omnimesh.anim.{sanitized}"))
        try:
            action["_omnimesh_guid"] = guid
        except (TypeError, ValueError, AttributeError) as exc:
            raise AnimationError(f"Could not cache _omnimesh_guid on action '{raw_name}': {exc}.") from exc

    return {
        "name": raw_name,
        "sanitized_name": sanitized,
        "start_frame": start_frame,
        "end_frame": end_frame,
        "length": length,
        "category": category,
        "guid": guid,
        "bound_object": bound_object.name if bound_object else "",
    }


def tag_action_category(
    action_name: str,
    category: str,
    blend_data: BlendData,
    custom_guid: str | None = None,
) -> bool:
    """Assigns semantic category and optional custom GUID to a Blender action."""
    if blend_data is None:
        raise DependencyInjectionError("blend_data must not be None when tagging actions.")

    act: Action | None = blend_data.actions.get(action_name)
    if act is None:
        return False

    cat_upper = str(category).strip().upper() or "GENERIC"
    act["_omnimesh_category"] = cat_upper

    if custom_guid:
        act["_omnimesh_guid"] = str(custom_guid).strip()
    elif not act.get("_omnimesh_guid"):
        sanitized = AnimationRigSanitizer.sanitize_action_name(action_name)
        act["_omnimesh_guid"] = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"omnimesh.anim.{sanitized}"))

    return True


def build_msfs_animation_xml_block(actions: Sequence[Mapping[str, object]]) -> tuple[str, str]:
    """
    Constructs valid MSFS ModelInfo.xml <Animation> and <PartInfo> XML strings.
    Returns: (animations_xml, part_info_xml)
    """
    anim_lines = ["  <Animation>"]
    part_lines: list[str] = []
    attr_escape = {'"': "&quot;", "'": "&apos;"}

    for item in actions:
        name = str(item.get("sanitized_name") or item.get("name") or "Action")
        raw_guid = item.get("guid")
        guid = str(raw_guid) if raw_guid else str(uuid.uuid5(uuid.NAMESPACE_DNS, f"omnimesh.anim.{name}"))
        length = item.get("length", 100)
        category = str(item.get("category", "GENERIC"))
        simvar = SIMVAR_MAPPINGS.get(category, "TIME OF DAY")

        name_attr = xml_escape(name, attr_escape)
        guid_attr = xml_escape(guid, attr_escape)
        length_attr = xml_escape(str(length), attr_escape)
        name_text = xml_escape(name)
        length_text = xml_escape(str(length))
        simvar_text = xml_escape(simvar)

        anim_lines.append(
            f'    <Animation name="{name_attr}" guid="{guid_attr}" length="{length_attr}" type="Sim" typeParam="AutoPlay" />'
        )
        part_lines.extend(
            [
                "  <PartInfo>",
                f"    <Name>{name_text}</Name>",
                f"    <AnimLength>{length_text}</AnimLength>",
                "    <Animation>",
                "      <Parameter>",
                "        <Sim>",
                f"          <Variable>{simvar_text}</Variable>",
                "        </Sim>",
                "      </Parameter>",
                "    </Animation>",
                "  </PartInfo>",
            ]
        )

    anim_lines.append("  </Animation>")
    return "\n".join(anim_lines), "\n".join(part_lines)
