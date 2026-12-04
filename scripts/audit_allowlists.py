"""Scoped architecture audit allowlists for OmniMesh.

Extracted from scripts/audit_architecture.py to keep both modules compact.
Maintained exclusively as the single source of truth alongside ratchet baselines
in scripts/audit_architecture.py (PROJECT.md §0.3).
"""

from __future__ import annotations

# Strictly scoped allowlist for log-only exception handlers in core/ and exporters/.
# Key: relative file path -> { enclosing_qualname: (max_allowed_occurrences, rationale) }
# Allowed rationale prefixes ONLY:
#   - "teardown:" (best-effort cleanup / scene-state restoration after the primary operation)
#   - "optional-parse:" (tolerant parsing of optional external config/XML/preset fields; must log at warning)
LOG_ONLY_EXCEPT_ALLOWLIST: dict[str, dict[str, tuple[int, str]]] = {
    "core/compat.py": {
        "free_image_buffers": (1, "teardown: best-effort C++ image float buffer release"),
        "safe_free_bmesh": (1, "teardown: best-effort BMesh memory release during cleanup"),
        "remove_datablock_safe": (1, "teardown: best-effort temporary datablock removal"),
    },
    "core/io_utils.py": {
        "_cleanup_temp_file": (1, "teardown: best-effort leftover temp file cleanup in atomic write rollback"),
    },
    "core/msfs/project_scanner.py": {
        "parse_model_options": (1, "optional-parse: tolerant reading of optional [model.options] section"),
        "parse_model_cfg": (1, "optional-parse: tolerant reading of external MSFS model.cfg"),
        "parse_model_xml": (1, "optional-parse: fail-closed warning on corrupt or DTD-blocked ModelInfo XML"),
    },
    "core/pbr_presets.py": {
        "BasePresetManager.get_pipeline_state": (
            1,
            "optional-parse: corrupted persisted pipeline state JSON falls back to empty defaults",
        ),
    },
    "core/texture_pool.py": {
        "TexturePoolManager.compact_memory": (2, "teardown: best-effort OS heap compaction after texture pool tasks"),
    },
}

# Strictly scoped allowlist for cast(Any, ...) justified exclusively by verified Blender stub defects:
# Key: relative file path -> { target_expr: (max_allowed_occurrences, documented_defect_rationale) }
ALLOWED_CAST_ANY: dict[str, dict[str, tuple[int, str]]] = {
    "core/decimator.py": {
        "ctx.temp_override": (3, "Blender stub defect: Context.temp_override callable/context manager return type"),
    },
    "core/impostor.py": {
        "impostor_obj.data": (1, "Blender stub defect: ID base class lacks materials attribute"),
    },
    "core/impostor_baker.py": {
        "cycles_addon.preferences": (1, "Blender stub defect: AddonPreferences subclass lacks Cycles device methods"),
        "bake_scene.view_settings": (1, "Blender stub defect: Scene.view_settings attributes"),
        "ctx": (1, "Blender stub defect: Context.temp_override callable return type"),
        "scene.render": (1, "Blender stub defect: RenderSettings.engine read-only setter"),
    },
    "core/impostor_preview.py": {
        "cam_obj.animation_data.action": (1, "Blender stub defect: Action.fcurves legacy/layered action attribute"),
    },
    "core/impostor_preview_material.py": {
        "norm_img.colorspace_settings": (1, "Blender stub defect: ColorManagedInputColorspaceSettings name setter"),
        "orm_img.colorspace_settings": (1, "Blender stub defect: ColorManagedInputColorspaceSettings name setter"),
    },
    "core/material_presets.py": {
        "mat": (1, "Dynamic RNA property: msfs_material_type injected by MSFS exporter"),
    },
    "core/materials.py": {
        "out.links": (1, "Blender stub defect: NodeSocket.links sequence typing"),
    },
    "core/modifiers.py": {
        "obj.data": (4, "Blender stub defect: Object.data ID base class downcast"),
        "eval_obj.data": (1, "Blender stub defect: Object.data ID base class downcast"),
        "ctx.temp_override": (1, "Blender stub defect: Context.temp_override callable return type"),
    },
    "core/normals.py": {
        "ctx": (2, "Blender stub defect: Context.temp_override callable return type"),
    },
    "core/rigging.py": {
        "armature_world": (1, "Mathutils stub defect: Matrix @ operator type resolution"),
        "bone_rest_local": (1, "Mathutils stub defect: Matrix @ operator type resolution"),
        "prop_parent_inverse": (1, "Mathutils stub defect: Matrix @ operator type resolution"),
        "prop_basis": (1, "Mathutils stub defect: Matrix @ operator type resolution"),
        "inverted_target": (1, "Mathutils stub defect: Matrix @ operator type resolution"),
    },
    "core/scene_setup.py": {
        "COLLECTION_COLOR_TAGS.get('ROOT', 'COLOR_08')": (1, "Blender stub defect: Collection.color_tag literal enum"),
        "COLLECTION_COLOR_TAGS.get(role_key, 'NONE')": (1, "Blender stub defect: Collection.color_tag literal enum"),
    },
    "core/shader_tracer.py": {
        "scene.render": (2, "Blender stub defect: RenderSettings.engine read-only setter"),
    },
}
