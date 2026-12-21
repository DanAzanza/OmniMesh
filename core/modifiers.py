"""
OmniMesh Modifier Manager & Non-Destructive Evaluated Mesh Extraction.
Architected for Blender 5.0+ & Blender 5.2 LTS.
Features:
- ModifierManager.get_evaluated_mesh: Extracts baked surface geometry via depsgraph,
  preserving custom normals, UVs, and vertex attributes without mutating source objects.
- ModifierManager.apply_all_modifiers_in_place: Safely applies modifier stack on target object,
  unlinking multi-user meshes and preserving Armature deform modifiers.
- ModifierManager.has_unapplied_modifiers: Fast stack inspection for non-destructive pipelines.
"""

from __future__ import annotations

from contextlib import AbstractContextManager
import logging
from typing import TYPE_CHECKING, Protocol, cast

from .compat import ensure_unique_mesh_data

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import bpy
else:
    try:
        import bpy
    except ImportError:
        bpy = None


class _TempOverrideContextProtocol(Protocol):
    def temp_override(self, **kwargs: object) -> AbstractContextManager[None]: ...


def _sync_single_modifier_render_settings(mod: bpy.types.Modifier) -> tuple[bool, int]:
    """Synchronizes viewport parameters and visibility onto render properties for one modifier."""
    mod_synced = False
    sync_errors = 0

    try:
        if mod.type in ("SUBSURF", "MULTIRES"):
            sub_mod = cast("bpy.types.SubsurfModifier", mod)
            if sub_mod.render_levels != sub_mod.levels:
                sub_mod.render_levels = sub_mod.levels
                mod_synced = True
        elif mod.type == "SCREW":
            screw_mod = cast("bpy.types.ScrewModifier", mod)
            if screw_mod.render_steps != screw_mod.steps:
                screw_mod.render_steps = screw_mod.steps
                mod_synced = True
        elif mod.type == "OCEAN":
            ocean_mod = cast("bpy.types.OceanModifier", mod)
            if ocean_mod.resolution != ocean_mod.viewport_resolution:
                ocean_mod.resolution = ocean_mod.viewport_resolution
                mod_synced = True
    except (TypeError, ValueError, AttributeError) as exc:
        sync_errors += 1
        logger.debug("Could not sync resolution settings on %s: %s", mod.name, exc)

    try:
        if mod.show_render != mod.show_viewport:
            mod.show_render = mod.show_viewport
            mod_synced = True
    except (TypeError, ValueError, AttributeError) as exc:
        sync_errors += 1
        logger.debug("Could not sync show_render on %s: %s", mod.name, exc)

    return mod_synced, sync_errors


class ModifierManager:
    """Handles safe evaluation, inspection, and application of Blender modifiers."""

    @staticmethod
    def has_unapplied_modifiers(obj: bpy.types.Object | None, ignore_armature: bool = True) -> bool:
        """Returns True if the object has one or more unapplied non-armature modifiers."""
        if not obj or obj.modifiers is None:
            return False
        for mod in obj.modifiers:
            if ignore_armature and mod.type == "ARMATURE":
                continue
            return True
        return False

    @staticmethod
    def sync_viewport_to_render_settings(obj: bpy.types.Object | None) -> int:
        """Synchronizes render settings to match viewport settings across all modifiers on obj."""
        if not obj or obj.modifiers is None:
            return 0

        synced_count = 0
        sync_errors = 0
        for mod in obj.modifiers:
            mod_synced, err_delta = _sync_single_modifier_render_settings(mod)
            if mod_synced:
                synced_count += 1
            sync_errors += err_delta

        if synced_count > 0 or sync_errors > 0:
            logger.info(
                "Synchronized viewport settings to render on %d modifier(s) for %s (%d error(s))",
                synced_count,
                obj.name,
                sync_errors,
            )
        return synced_count

    @staticmethod
    def get_evaluated_mesh(
        obj: bpy.types.Object | None,
        depsgraph: bpy.types.Depsgraph | None = None,
        preserve_armature: bool = True,
        max_poly_limit: int = 25_000_000,
        context: bpy.types.Context | None = None,
    ) -> tuple[bpy.types.Mesh | None, bpy.types.Object | None]:
        """Extracts an evaluated mesh datablock with non-armature modifiers baked."""
        if not bpy or not obj or obj.type != "MESH":
            return cast("bpy.types.Mesh | None", obj.data) if obj else None, None

        ModifierManager.sync_viewport_to_render_settings(obj)
        disabled_armatures: list[bpy.types.Modifier] = []
        if preserve_armature and obj.modifiers is not None:
            for mod in obj.modifiers:
                if mod.type == "ARMATURE" and mod.show_viewport:
                    mod.show_viewport = False
                    disabled_armatures.append(mod)

        try:
            if depsgraph is None and context is not None:
                if context.view_layer is not None:
                    context.view_layer.update()
                depsgraph = context.evaluated_depsgraph_get()
            if not depsgraph:
                return cast("bpy.types.Mesh | None", obj.data), None

            eval_obj = obj.evaluated_get(depsgraph)
            if not eval_obj:
                return cast("bpy.types.Mesh | None", obj.data), None

            eval_data = cast("bpy.types.Mesh | None", eval_obj.data)
            raw_polys = len(eval_data.polygons) if eval_data and eval_data.polygons is not None else 0
            if raw_polys > max_poly_limit:
                logger.warning("Evaluated polygon count (%d) exceeds safety threshold (%d)", raw_polys, max_poly_limit)

            eval_mesh = eval_obj.to_mesh()
            if eval_mesh is not None:
                return eval_mesh, eval_obj
            return eval_data, None
        except (RuntimeError, AttributeError, ValueError) as exc:
            logger.error("Failed to extract evaluated mesh for %s: %s", obj.name, exc)
            return cast("bpy.types.Mesh | None", obj.data), None
        finally:
            for mod in disabled_armatures:
                mod.show_viewport = True

    @staticmethod
    def _apply_single_modifier(obj: bpy.types.Object, mod_name: str, context: bpy.types.Context | None) -> None:
        if context is not None:
            override_ctx = cast(_TempOverrideContextProtocol, context)
            with override_ctx.temp_override(active_object=obj, object=obj, selected_objects=[obj]):
                bpy.ops.object.modifier_apply(modifier=mod_name)
        else:
            bpy.ops.object.modifier_apply(modifier=mod_name)

    @staticmethod
    def apply_all_modifiers_in_place(
        obj: bpy.types.Object | None,
        preserve_armature: bool = True,
        context: bpy.types.Context | None = None,
        *,
        sync_viewport_settings: bool = True,
    ) -> bool:
        """Applies all non-armature modifiers directly to obj in stack order, returning True if none failed."""
        if not bpy or not obj or obj.type != "MESH":
            return False
        if not obj.modifiers or len(obj.modifiers) == 0:
            return True

        if sync_viewport_settings:
            ModifierManager.sync_viewport_to_render_settings(obj)

        if not ensure_unique_mesh_data(obj):
            logger.warning("Aborting modifier application on multi-user mesh %s", obj.name)
            return False

        applied_count = 0
        failed_count = 0
        for mod in list(obj.modifiers):
            if preserve_armature and mod.type == "ARMATURE":
                continue
            if not mod.show_viewport:
                try:
                    obj.modifiers.remove(mod)
                    logger.info("Removed viewport-hidden modifier %s from %s", mod.name, obj.name)
                except (RuntimeError, AttributeError, ReferenceError) as exc:
                    mod.show_render = False
                    logger.debug("Could not remove hidden modifier %s: %s", mod.name, exc)
                continue
            mod_name = mod.name
            try:
                ModifierManager._apply_single_modifier(obj, mod_name, context)
                applied_count += 1
            except (RuntimeError, AttributeError, TypeError) as exc:
                failed_count += 1
                logger.warning("Could not apply modifier %s on %s: %s", mod_name, obj.name, exc)

        logger.info("Applied %d modifiers in-place on %s (%d failed)", applied_count, obj.name, failed_count)
        return failed_count == 0
