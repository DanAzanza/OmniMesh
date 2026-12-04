"""Static Architecture & Clean Code Compliance Auditor for OmniMesh.

Validates AGENTS.md, PROJECT.md, and BLENDER_KNOWLEDGE.md architectural invariants:
1. Zero direct or obfuscated bpy.context leaks in core/ and exporters/ (must use explicit injection).
2. Zero deprecated Blender API patterns (e.g., shadow_method, blend_method='CLIP').
3. Zero silent bare except/pass, log-only exception swallowing, or broad except Exception in core/ and exporters/.
4. Zero untyped Any annotations in core/ and exporters/ function signatures (except JSON dict[str, Any] values).
5. Zero unallowed cast(Any, ...) escape hatches in core/ and exporters/ (strict allowlist required).
6. Monotonic ratchet baseline on direct and indirect bpy.data access in core/ and exporters/.
7. Clean code hygiene (no commented-out dead code blocks, file size <= 750 lines).
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# Monotonic ratchet baseline for direct and indirect bpy.data references in core/ and exporters/
BPY_DATA_RATCHET_BASELINE = 0

# Monotonic ratchet baseline for defensive hasattr and getattr calls in core/ and exporters/
HASATTR_RATCHET_BASELINE = 0
GETATTR_RATCHET_BASELINE = 5

# Monotonic ratchet baseline for log-only (including log-and-exit) exception handlers in core/ and exporters/
# Raised from 62 to 99 when detection expanded to include log + return/continue/break swallowing.
LOG_ONLY_EXCEPT_RATCHET_BASELINE = 99

# Monotonic ratchet baseline for except-pass exception handlers in core/ and exporters/
EXCEPT_PASS_RATCHET_BASELINE = 0

# Monotonic ratchet baseline for # type: ignore suppressions in core/ and exporters/
TYPE_IGNORE_RATCHET_BASELINE = 0

_PYRIGHT_DIRECTIVE_RE = re.compile(r"#\s*pyright\s*:")
_TYPE_IGNORE_RE = re.compile(r"#\s*type\s*:\s*ignore\b")

# Strictly scoped allowlist for log-only exception handlers in core/ and exporters/.
# Key: relative file path -> { enclosing_qualname: (max_allowed_occurrences, rationale) }
# Allowed rationale prefixes ONLY:
#   - "teardown:" (best-effort cleanup / scene-state restoration after the primary operation)
#   - "optional-parse:" (tolerant parsing of optional external config/XML/preset fields; must log at warning)
LOG_ONLY_EXCEPT_ALLOWLIST: dict[str, dict[str, tuple[int, str]]] = {}

_ALLOWED_LOG_ONLY_PREFIXES = ("teardown:", "optional-parse:")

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


def _is_simple_any(node: ast.AST) -> bool:
    """Return True if ``node`` represents a bare ``Any`` annotation expression."""
    return (
        (isinstance(node, ast.Name) and node.id == "Any")
        or (isinstance(node, ast.Attribute) and node.attr == "Any")
        or (isinstance(node, ast.Constant) and node.value == "Any")
    )


def _has_non_dict_any(annotation: ast.AST | None) -> bool:
    """Returns True if an AST annotation contains Any outside of dict/Mapping value parameters."""
    if annotation is None:
        return False
    if _is_simple_any(annotation):
        return True
    if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str) and "Any" in annotation.value:
        try:
            parsed = ast.parse(annotation.value, mode="eval").body
        except SyntaxError:
            return True
        return _has_non_dict_any(parsed)
    if isinstance(annotation, ast.Subscript):
        base_name = ast.unparse(annotation.value).rsplit(".", 1)[-1]
        if base_name in ("dict", "Dict", "Mapping"):
            if isinstance(annotation.slice, ast.Tuple) and len(annotation.slice.elts) == 2:
                key_ann, val_ann = annotation.slice.elts
                if _has_non_dict_any(key_ann):
                    return True
                return False if _is_simple_any(val_ann) else _has_non_dict_any(val_ann)
            return False
    return any(_has_non_dict_any(child) for child in ast.iter_child_nodes(annotation))


def _is_bpy_data_access(node: ast.AST, bpy_names: set[str] | None = None) -> bool:
    """Detects direct or indirect access to Blender global datablock pool (bpy.data)."""
    names = bpy_names or {"bpy", "_bpy"}

    # 1. Direct attribute: bpy.data or alias.data
    if isinstance(node, ast.Attribute) and node.attr == "data":
        if isinstance(node.value, ast.Name) and node.value.id in names:
            return True

    # 2. Indirect getattr: getattr(bpy, "data"), getattr(alias, "data"), or getattr(_bpy_in if ... else bpy, "data")
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr":
        if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and node.args[1].value == "data":
            first_arg = node.args[0]
            if isinstance(first_arg, ast.Name) and first_arg.id in names:
                return True
            if isinstance(first_arg, ast.IfExp):
                target_names = {n.id for n in ast.walk(first_arg) if isinstance(n, ast.Name)}
                if any(n in target_names for n in names | {"_bpy_in"}):
                    return True

    # 3. Import: from bpy import data
    if isinstance(node, ast.ImportFrom) and node.module in ("bpy", "_bpy"):
        if any(alias.name == "data" for alias in node.names):
            return True

    return False


def _is_log_call_stmt(stmt: ast.stmt) -> bool:
    """Returns True if statement is a standalone logger/log/logging call."""
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Call)
        and ast.unparse(stmt.value.func).startswith(("logger.", "log.", "logging."))
    )


def _is_empty_or_constant_expr(expr: ast.expr) -> bool:
    """Returns True if expression is a constant or empty container literal."""
    if isinstance(expr, ast.Constant):
        return True
    if isinstance(expr, (ast.List, ast.Tuple, ast.Set)):
        return len(expr.elts) == 0
    if isinstance(expr, ast.Dict):
        return len(expr.keys) == 0
    return False


def _is_swallow_exit_stmt(stmt: ast.stmt) -> bool:
    """Returns True if statement exits early with no value, constant, or empty container."""
    if isinstance(stmt, (ast.Continue, ast.Break)):
        return True
    if isinstance(stmt, ast.Return):
        return stmt.value is None or _is_empty_or_constant_expr(stmt.value)
    return False


def _is_log_only_except_body(body: list[ast.stmt]) -> bool:
    """Returns True if an except handler body only logs (optionally with pass or empty/constant exit)."""
    if not body or not any(_is_log_call_stmt(s) for s in body):
        return False
    if all(isinstance(s, ast.Pass) or _is_log_call_stmt(s) for s in body):
        return True
    return _is_swallow_exit_stmt(body[-1]) and all(isinstance(s, ast.Pass) or _is_log_call_stmt(s) for s in body[:-1])


def _build_parent_map(tree: ast.AST) -> dict[int, ast.AST]:
    """Build a child-id -> parent AST map for enclosing scope lookup."""
    parents: dict[int, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parents[id(child)] = parent
    return parents


def _enclosing_qualname(node: ast.AST, parent_map: dict[int, ast.AST]) -> str:
    """Return dotted qualname of enclosing class/function scopes, or '<module>'."""
    parts: list[str] = []
    cur: ast.AST | None = parent_map.get(id(node))
    while cur is not None:
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            parts.append(cur.name)
        cur = parent_map.get(id(cur))
    return ".".join(reversed(parts)) if parts else "<module>"


def _logs_at_warning(body: list[ast.stmt]) -> bool:
    """Return True if at least one logging call in body logs at warning level."""
    for stmt in body:
        if _is_log_call_stmt(stmt) and isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            if ast.unparse(stmt.value.func).endswith(".warning"):
                return True
    return False


def _validate_log_only_allowlist(
    root: Path,
    *,
    check_all_stale: bool,
    log_only_occurrences: dict[str, list[tuple[int, str, bool]]],
    violations: dict[str, list[tuple[object, ...]]],
) -> int:
    """Validate log-only handlers against LOG_ONLY_EXCEPT_ALLOWLIST and return unallowlisted count."""
    unallowlisted_count = 0
    matched_counts: dict[tuple[str, str], int] = {}

    for r_path, entries in LOG_ONLY_EXCEPT_ALLOWLIST.items():
        for qualname, (_max_allowed, rationale) in entries.items():
            if not rationale.startswith(_ALLOWED_LOG_ONLY_PREFIXES):
                violations["unallowed_log_only_except_in_core_exporters"].append(
                    (r_path, 0, f"Invalid allowlist rationale prefix for '{qualname}': {rationale!r}")
                )

    for r_path, items in log_only_occurrences.items():
        allowed_for_file = LOG_ONLY_EXCEPT_ALLOWLIST.get(r_path, {})
        for lineno, qualname, has_warning in items:
            if qualname not in allowed_for_file:
                unallowlisted_count += 1
                continue
            max_allowed, rationale = allowed_for_file[qualname]
            key = (r_path, qualname)
            matched_counts[key] = matched_counts.get(key, 0) + 1
            if rationale.startswith("optional-parse:") and not has_warning:
                violations["unallowed_log_only_except_in_core_exporters"].append(
                    (r_path, lineno, f"optional-parse allowlist entry '{qualname}' must log at warning level")
                )
            if matched_counts[key] > max_allowed:
                violations["unallowed_log_only_except_in_core_exporters"].append(
                    (
                        r_path,
                        lineno,
                        f"log-only handler in '{qualname}' ({matched_counts[key]}) exceeds allowlist quota ({max_allowed})",
                    )
                )

    for r_path, entries in LOG_ONLY_EXCEPT_ALLOWLIST.items():
        if not check_all_stale and not (root / r_path).exists():
            continue
        for qualname in entries:
            if matched_counts.get((r_path, qualname), 0) == 0:
                violations["unallowed_log_only_except_in_core_exporters"].append(
                    (r_path, 0, f"Stale LOG_ONLY_EXCEPT_ALLOWLIST entry for '{qualname}' matches 0 handlers")
                )

    return unallowlisted_count


def scan_repository(repo_root: Path | None = None) -> dict[str, list[tuple[object, ...]]]:
    root = repo_root or REPO_ROOT
    violations: dict[str, list[tuple[object, ...]]] = {
        "context_leak_in_core_exporters": [],
        "context_blend_data_leak_in_core": [],
        "layer_violation_ui_in_core_exporters": [],
        "deprecated_blender_apis": [],
        "bare_except_pass": [],
        "broad_except_in_core_exporters": [],
        "any_in_core_exporter_signatures": [],
        "unallowed_cast_any_in_core_exporters": [],
        "pyright_suppression_in_core_exporters": [],
        "type_ignore_ratchet_in_core_exporters": [],
        "bpy_data_ratchet_in_core_exporters": [],
        "hasattr_ratchet_in_core_exporters": [],
        "getattr_ratchet_in_core_exporters": [],
        "log_only_except_ratchet_in_core_exporters": [],
        "unallowed_log_only_except_in_core_exporters": [],
        "except_pass_ratchet_in_core_exporters": [],
        "hasattr_blend_data_leak_in_core_exporters": [],
        "optional_blend_data_in_core": [],
        "legacy_lod_tool_operator_idname": [],
        "commented_out_code_blocks": [],
        "file_length_over_750": [],
    }

    py_files = [
        p
        for p in root.rglob("*.py")
        if not any(part.startswith(".") or part in ("venv", ".venv", "build", "dist", "scratch") for part in p.parts)
    ]

    total_bpy_data_count = 0
    total_hasattr_count = 0
    total_getattr_count = 0
    total_log_only_except_count = 0
    total_except_pass_count = 0
    total_type_ignore_count = 0
    cast_any_occurrences: dict[str, list[tuple[int, str]]] = {}
    log_only_occurrences: dict[str, list[tuple[int, str, bool]]] = {}

    for fpath in py_files:
        rel_path = fpath.relative_to(root).as_posix()
        try:
            content = fpath.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue

        lines = content.splitlines()

        # 1. File Length Check (> 750 lines)
        if len(lines) > 750:
            violations["file_length_over_750"].append((rel_path, len(lines)))

        # 2. Deprecated Blender APIs / Invariants from BLENDER_KNOWLEDGE.md (only in core, ui, exporters)
        if not rel_path.startswith("scripts/") and not rel_path.startswith("tests/"):
            if "shadow_method" in content:
                violations["deprecated_blender_apis"].append((rel_path, "shadow_method found"))
            if "blend_method" in content and "'CLIP'" in content:
                violations["deprecated_blender_apis"].append((rel_path, "blend_method='CLIP' found"))

        # 3. Commented-out Code Blocks
        comment_streak: list[str] = []
        streak_start = 0
        for idx, line in enumerate(lines, 1):
            stripped = line.strip()
            if stripped.startswith("#") and any(
                stripped.startswith(f"# {kw}")
                for kw in ("def ", "class ", "if ", "for ", "while ", "return ", "import ", "from ")
            ):
                if not comment_streak:
                    streak_start = idx
                comment_streak.append(stripped)
            else:
                if len(comment_streak) >= 3:
                    violations["commented_out_code_blocks"].append((rel_path, streak_start, len(comment_streak)))
                comment_streak = []
        if len(comment_streak) >= 3:
            violations["commented_out_code_blocks"].append((rel_path, streak_start, len(comment_streak)))

        # 4. AST Analysis
        try:
            tree = ast.parse(content, filename=rel_path)
        except SyntaxError:
            continue

        is_core = rel_path.startswith("core/")
        is_core_or_exporter = is_core or rel_path.startswith("exporters/")
        is_ui = rel_path.startswith("ui/")

        if is_core_or_exporter:
            for idx, line in enumerate(lines, 1):
                if _PYRIGHT_DIRECTIVE_RE.search(line):
                    violations["pyright_suppression_in_core_exporters"].append((rel_path, idx, line.strip()))
                if _TYPE_IGNORE_RE.search(line):
                    total_type_ignore_count += 1

        bpy_names = {"bpy", "_bpy"}
        if is_core_or_exporter:
            parent_map = _build_parent_map(tree) if is_core_or_exporter else {}

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in ("bpy", "_bpy") and alias.asname:
                        bpy_names.add(alias.asname)

        parent_map = _build_parent_map(tree) if is_core_or_exporter else {}

        for node in ast.walk(tree):
            # Check for hasattr duck typing in core/ and exporters/
            if (
                is_core_or_exporter
                and isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "hasattr"
            ):
                total_hasattr_count += 1
                if len(node.args) >= 2 and isinstance(node.args[0], ast.Name):
                    if node.args[0].id in ("blend_data", "bdata", "effective_bdata", "effective_blend_data"):
                        violations["hasattr_blend_data_leak_in_core_exporters"].append(
                            (rel_path, node.lineno, f"{ast.unparse(node)}")
                        )
                if (
                    len(node.args) >= 2
                    and isinstance(node.args[1], ast.Constant)
                    and node.args[1].value == "blend_data"
                ):
                    violations["hasattr_blend_data_leak_in_core_exporters"].append(
                        (rel_path, node.lineno, f"{ast.unparse(node)}")
                    )

            # Check for context.blend_data backdoor leaks in core/
            if is_core and isinstance(node, ast.Attribute) and node.attr == "blend_data":
                val = node.value
                is_ctx = (isinstance(val, ast.Name) and val.id in ("context", "ctx", "context_or_scene")) or (
                    isinstance(val, ast.Attribute) and val.attr in ("context", "ctx")
                )
                if is_ctx:
                    violations["context_blend_data_leak_in_core"].append(
                        (rel_path, node.lineno, f"{ast.unparse(node.value)}.blend_data")
                    )

            if is_core and isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr":
                if (
                    len(node.args) >= 2
                    and isinstance(node.args[1], ast.Constant)
                    and node.args[1].value == "blend_data"
                ):
                    violations["context_blend_data_leak_in_core"].append(
                        (rel_path, node.lineno, 'getattr(..., "blend_data")')
                    )

            # Check for legacy lod_tool.* operator IDs or bpy.ops.lod_tool calls in ui/
            if is_ui and isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name) and tgt.id == "bl_idname":
                        if (
                            isinstance(node.value, ast.Constant)
                            and isinstance(node.value.value, str)
                            and node.value.value.startswith("lod_tool.")
                        ):
                            violations["legacy_lod_tool_operator_idname"].append(
                                (rel_path, node.lineno, f"bl_idname = {node.value.value!r}")
                            )
            if is_ui and isinstance(node, ast.Attribute) and node.attr == "lod_tool":
                target_expr = node.value
                if (
                    isinstance(target_expr, ast.Call)
                    and len(target_expr.args) >= 2
                    and (
                        (isinstance(target_expr.func, ast.Name) and target_expr.func.id == "cast")
                        or (isinstance(target_expr.func, ast.Attribute) and target_expr.func.attr == "cast")
                    )
                ):
                    target_expr = target_expr.args[1]
                val_str = ast.unparse(target_expr)
                if val_str == "bpy.ops" or val_str.endswith(".ops") or val_str == "ops":
                    violations["legacy_lod_tool_operator_idname"].append(
                        (rel_path, node.lineno, f"{ast.unparse(node.value)}.lod_tool")
                    )
            if is_ui and isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id == "getattr" and len(node.args) >= 2:
                    if isinstance(node.args[1], ast.Constant) and node.args[1].value == "lod_tool":
                        first_arg = node.args[0]
                        if (
                            isinstance(first_arg, ast.Call)
                            and len(first_arg.args) >= 2
                            and (
                                (isinstance(first_arg.func, ast.Name) and first_arg.func.id == "cast")
                                or (isinstance(first_arg.func, ast.Attribute) and first_arg.func.attr == "cast")
                            )
                        ):
                            first_arg = first_arg.args[1]
                        first_str = ast.unparse(first_arg)
                        if first_str == "bpy.ops" or first_str.endswith(".ops") or first_str == "ops":
                            violations["legacy_lod_tool_operator_idname"].append(
                                (rel_path, node.lineno, f'getattr({ast.unparse(node.args[0])}, "lod_tool")')
                            )
                elif isinstance(node.func, ast.Attribute) and node.func.attr == "operator" and node.args:
                    arg0 = node.args[0]
                    if (
                        isinstance(arg0, ast.Constant)
                        and isinstance(arg0.value, str)
                        and arg0.value.startswith("lod_tool.")
                    ):
                        violations["legacy_lod_tool_operator_idname"].append(
                            (rel_path, node.lineno, f".operator({arg0.value!r})")
                        )

            # Check for presentation/UI layer imports in core/ and exporters/
            if is_core_or_exporter and isinstance(node, ast.ImportFrom):
                if node.module and (node.module == "ui" or node.module.startswith("ui.")):
                    violations["layer_violation_ui_in_core_exporters"].append(
                        (rel_path, node.lineno, f"from {node.module} import ...")
                    )
            if is_core_or_exporter and isinstance(node, ast.Import):
                if any(alias.name == "ui" or alias.name.startswith("ui.") for alias in node.names):
                    violations["layer_violation_ui_in_core_exporters"].append((rel_path, node.lineno, "import ui"))
            # Check for direct bpy.context, aliased bpy.context, from bpy import context, or getattr(..., "context") in core/ and exporters/
            if is_core_or_exporter and isinstance(node, ast.Attribute):
                if isinstance(node.value, ast.Name) and node.value.id in bpy_names and node.attr == "context":
                    violations["context_leak_in_core_exporters"].append(
                        (rel_path, node.lineno, f"{node.value.id}.context")
                    )

            if is_core_or_exporter and isinstance(node, ast.ImportFrom):
                if node.module == "bpy" and any(alias.name == "context" for alias in node.names):
                    violations["context_leak_in_core_exporters"].append(
                        (rel_path, node.lineno, "from bpy import context")
                    )

            if is_core_or_exporter and isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id == "getattr":
                    total_getattr_count += 1
                    if len(node.args) >= 2:
                        second_arg = node.args[1]
                        if isinstance(second_arg, ast.Constant) and second_arg.value == "context":
                            violations["context_leak_in_core_exporters"].append(
                                (rel_path, node.lineno, 'getattr(..., "context")')
                            )

            # Check for global bpy.data references in core/ and exporters/
            if is_core_or_exporter and _is_bpy_data_access(node, bpy_names):
                total_bpy_data_count += 1

            # Check for cast(Any, ...) escape hatches in core/ and exporters/
            if is_core_or_exporter and isinstance(node, ast.Call):
                func = node.func
                is_cast = (isinstance(func, ast.Name) and func.id == "cast") or (
                    isinstance(func, ast.Attribute) and func.attr == "cast"
                )
                if is_cast and len(node.args) >= 2:
                    arg0 = node.args[0]
                    is_any_type = _is_simple_any(arg0) or _has_non_dict_any(arg0)
                    if is_any_type:
                        target_str = ast.unparse(node.args[1])
                        cast_any_occurrences.setdefault(rel_path, []).append((node.lineno, target_str))

            # Generic except: pass / except Exception: pass or broad except Exception in domain modules
            if is_core_or_exporter and isinstance(node, ast.ExceptHandler):
                is_pass = bool(node.body) and all(isinstance(s, ast.Pass) for s in node.body)
                is_log_only = _is_log_only_except_body(node.body)
                if is_pass:
                    total_except_pass_count += 1
                elif is_log_only:
                    qualname = _enclosing_qualname(node, parent_map)
                    log_only_occurrences.setdefault(rel_path, []).append(
                        (node.lineno, qualname, _logs_at_warning(node.body))
                    )

                caught_names: list[str] = []
                if node.type is None:
                    caught_names.append("bare")
                elif isinstance(node.type, ast.Name):
                    caught_names.append(node.type.id)
                elif isinstance(node.type, ast.Tuple):
                    for elt in node.type.elts:
                        if isinstance(elt, ast.Name):
                            caught_names.append(elt.id)
                        else:
                            caught_names.append(ast.unparse(elt))
                else:
                    caught_names.append(ast.unparse(node.type))

                broad_matches = [n for n in caught_names if n in ("bare", "Exception", "BaseException")]
                if broad_matches:
                    violations["broad_except_in_core_exporters"].append((rel_path, node.lineno, broad_matches[0]))
                    if is_pass or is_log_only:
                        kind = "pass" if is_pass else "log-only"
                        violations["bare_except_pass"].append((rel_path, node.lineno, f"{broad_matches[0]} ({kind})"))

            # Check for non-dict Any annotations in core/ and exporters/ function signatures (PROJECT.md §0.5)
            if is_core_or_exporter and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                all_args = (
                    list(node.args.posonlyargs)
                    + list(node.args.args)
                    + list(node.args.kwonlyargs)
                    + ([node.args.vararg] if node.args.vararg else [])
                    + ([node.args.kwarg] if node.args.kwarg else [])
                )
                for arg in all_args:
                    if arg.annotation is not None and _has_non_dict_any(arg.annotation):
                        violations["any_in_core_exporter_signatures"].append(
                            (rel_path, node.lineno, f"{node.name}({arg.arg}: {ast.unparse(arg.annotation)})")
                        )
                if node.returns is not None and _has_non_dict_any(node.returns):
                    violations["any_in_core_exporter_signatures"].append(
                        (rel_path, node.lineno, f"{node.name}() -> {ast.unparse(node.returns)}")
                    )

                if is_core:
                    pos_defaults_offset = len(node.args.args) - len(node.args.defaults)
                    for idx_arg, arg in enumerate(node.args.args):
                        if arg.arg == "blend_data":
                            has_default = idx_arg >= pos_defaults_offset
                            ann_str = ast.unparse(arg.annotation) if arg.annotation else ""
                            if has_default or "None" in ann_str or "Optional" in ann_str:
                                violations["optional_blend_data_in_core"].append(
                                    (rel_path, node.lineno, f"{node.name}(blend_data: {ann_str})")
                                )
                    for idx_kw, kw_arg in enumerate(node.args.kwonlyargs):
                        if kw_arg.arg == "blend_data":
                            has_default = (
                                idx_kw < len(node.args.kw_defaults) and node.args.kw_defaults[idx_kw] is not None
                            )
                            ann_str = ast.unparse(kw_arg.annotation) if kw_arg.annotation else ""
                            if has_default or "None" in ann_str or "Optional" in ann_str:
                                violations["optional_blend_data_in_core"].append(
                                    (rel_path, node.lineno, f"{node.name}(*, blend_data: {ann_str})")
                                )

            # Check for non-dict Any in annotated variable assignments in core/ and exporters/
            if is_core_or_exporter and isinstance(node, ast.AnnAssign):
                if node.annotation is not None and _has_non_dict_any(node.annotation):
                    target_repr = ast.unparse(node.target) if hasattr(ast, "unparse") else "var"
                    violations["any_in_core_exporter_signatures"].append(
                        (rel_path, node.lineno, f"{target_repr}: {ast.unparse(node.annotation)}")
                    )

    # Validate cast(Any, ...) occurrences against strict allowlist
    for r_path, items in cast_any_occurrences.items():
        allowed_for_file = ALLOWED_CAST_ANY.get(r_path, {})
        counts: Counter[str] = Counter()
        for lineno, target in items:
            counts[target] += 1
            if target not in allowed_for_file:
                violations["unallowed_cast_any_in_core_exporters"].append(
                    (
                        r_path,
                        lineno,
                        f"Unregistered cast(Any, {target}) escape hatch. Use concrete types or register in audit allowlist.",
                    )
                )
            elif counts[target] > allowed_for_file[target][0]:
                max_allowed, reason = allowed_for_file[target]
                violations["unallowed_cast_any_in_core_exporters"].append(
                    (
                        r_path,
                        lineno,
                        f"cast(Any, {target}) count ({counts[target]}) exceeds allowed quota ({max_allowed}): {reason}",
                    )
                )

    total_log_only_except_count = _validate_log_only_allowlist(
        root,
        check_all_stale=(repo_root is None),
        log_only_occurrences=log_only_occurrences,
        violations=violations,
    )

    ratchet_checks = (
        (total_bpy_data_count, BPY_DATA_RATCHET_BASELINE, "bpy_data_ratchet_in_core_exporters", "bpy.data references"),
        (total_hasattr_count, HASATTR_RATCHET_BASELINE, "hasattr_ratchet_in_core_exporters", "hasattr references"),
        (total_getattr_count, GETATTR_RATCHET_BASELINE, "getattr_ratchet_in_core_exporters", "getattr references"),
        (
            total_log_only_except_count,
            LOG_ONLY_EXCEPT_RATCHET_BASELINE,
            "log_only_except_ratchet_in_core_exporters",
            "log-only exception handlers",
        ),
        (
            total_except_pass_count,
            EXCEPT_PASS_RATCHET_BASELINE,
            "except_pass_ratchet_in_core_exporters",
            "except-pass exception handlers",
        ),
        (
            total_type_ignore_count,
            TYPE_IGNORE_RATCHET_BASELINE,
            "type_ignore_ratchet_in_core_exporters",
            "# type: ignore suppressions",
        ),
    )
    for count, baseline, key, label in ratchet_checks:
        if count > baseline:
            violations[key].append(("GLOBAL_RATCHET", count, f"{label} ({count}) exceed ratchet baseline ({baseline})"))

    return violations


def main() -> int:
    parser = argparse.ArgumentParser(description="OmniMesh Architecture & Clean Code Auditor")
    parser.add_argument("--strict", action="store_true", help="Fail on any architectural warning")
    args = parser.parse_args()

    violations = scan_repository()
    critical_categories = [
        "context_leak_in_core_exporters",
        "context_blend_data_leak_in_core",
        "layer_violation_ui_in_core_exporters",
        "deprecated_blender_apis",
        "bare_except_pass",
        "broad_except_in_core_exporters",
        "any_in_core_exporter_signatures",
        "unallowed_cast_any_in_core_exporters",
        "pyright_suppression_in_core_exporters",
        "type_ignore_ratchet_in_core_exporters",
        "bpy_data_ratchet_in_core_exporters",
        "hasattr_ratchet_in_core_exporters",
        "getattr_ratchet_in_core_exporters",
        "log_only_except_ratchet_in_core_exporters",
        "unallowed_log_only_except_in_core_exporters",
        "except_pass_ratchet_in_core_exporters",
        "hasattr_blend_data_leak_in_core_exporters",
        "optional_blend_data_in_core",
        "legacy_lod_tool_operator_idname",
    ]
    warning_categories = ["commented_out_code_blocks", "file_length_over_750"]

    has_critical = any(len(violations.get(cat, [])) > 0 for cat in critical_categories)
    has_warning = any(len(violations.get(cat, [])) > 0 for cat in warning_categories)

    print("=" * 60)
    print("OmniMesh Architectural Compliance Audit")
    print("=" * 60)

    for cat, items in violations.items():
        count = len(items)
        status = "[FAIL]" if (cat in critical_categories and count > 0) else "[INFO]"
        print(f"\n{status} {cat} ({count} issue{'s' if count != 1 else ''}):")
        for it in items[:10]:
            print(f"  - {it}")
        if count > 10:
            print(f"  ... and {count - 10} more")

    if has_critical:
        print("\n[FAILED] Critical architectural invariants violated!")
        return 1

    if args.strict and has_warning:
        print("\n[FAILED] Architectural warnings found in strict mode!")
        return 1

    print("\n[PASSED] Architecture and clean code compliance verified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
