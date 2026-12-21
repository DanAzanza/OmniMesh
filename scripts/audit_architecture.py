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
from dataclasses import dataclass, field
from pathlib import Path
import re
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.audit_allowlists import ALLOWED_CAST_ANY, LOG_ONLY_EXCEPT_ALLOWLIST  # noqa: E402

BPY_DATA_RATCHET_BASELINE = 0
HASATTR_RATCHET_BASELINE = 0
GETATTR_RATCHET_BASELINE = 4
UI_HASATTR_RATCHET_BASELINE = 214
UI_GETATTR_RATCHET_BASELINE = 714
LOG_ONLY_EXCEPT_RATCHET_BASELINE = 0
EXCEPT_PASS_RATCHET_BASELINE = 0
TYPE_IGNORE_RATCHET_BASELINE = 0

_PYRIGHT_DIRECTIVE_RE = re.compile(r"#\s*pyright\s*:")
_TYPE_IGNORE_RE = re.compile(r"#\s*type\s*:\s*ignore\b")
_ALLOWED_LOG_ONLY_PREFIXES = ("teardown:", "optional-parse:")
_COMMENT_CODE_PREFIXES = ("# def ", "# class ", "# if ", "# for ", "# while ", "# return ", "# import ", "# from ")
_BLEND_DATA_VAR_NAMES = ("blend_data", "bdata", "effective_bdata", "effective_blend_data")
_EXCLUDED_PATH_PARTS = ("venv", ".venv", "build", "dist", "scratch")
_VIOLATION_KEYS: tuple[str, ...] = (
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
    "hasattr_ratchet_in_ui",
    "getattr_ratchet_in_ui",
    "log_only_except_ratchet_in_core_exporters",
    "unallowed_log_only_except_in_core_exporters",
    "except_pass_ratchet_in_core_exporters",
    "hasattr_blend_data_leak_in_core_exporters",
    "optional_blend_data_in_core",
    "legacy_lod_tool_operator_idname",
    "commented_out_code_blocks",
    "file_length_over_750",
)
_WARNING_CATEGORIES: frozenset[str] = frozenset({"commented_out_code_blocks", "file_length_over_750"})


@dataclass
class _ScanCounters:
    bpy_data: int = 0
    hasattr_core: int = 0
    getattr_core: int = 0
    ui_hasattr: int = 0
    ui_getattr: int = 0
    log_only_except: int = 0
    except_pass: int = 0
    type_ignore: int = 0
    cast_any_occurrences: dict[str, list[tuple[int, str]]] = field(default_factory=dict)
    log_only_occurrences: dict[str, list[tuple[int, str, bool]]] = field(default_factory=dict)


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
                return _has_non_dict_any(key_ann) or (False if _is_simple_any(val_ann) else _has_non_dict_any(val_ann))
            return False
    return any(_has_non_dict_any(child) for child in ast.iter_child_nodes(annotation))


def _is_bpy_data_getattr(node: ast.Call, names: set[str]) -> bool:
    if not (isinstance(node.func, ast.Name) and node.func.id == "getattr" and len(node.args) >= 2):
        return False
    if not (isinstance(node.args[1], ast.Constant) and node.args[1].value == "data"):
        return False
    first_arg = node.args[0]
    if isinstance(first_arg, ast.Name) and first_arg.id in names:
        return True
    if isinstance(first_arg, ast.IfExp):
        target_names = {n.id for n in ast.walk(first_arg) if isinstance(n, ast.Name)}
        return any(n in target_names for n in names | {"_bpy_in"})
    return False


def _is_bpy_data_access(node: ast.AST, bpy_names: set[str] | None = None) -> bool:
    """Detects direct or indirect access to Blender global datablock pool (bpy.data)."""
    names = bpy_names or {"bpy", "_bpy"}
    if isinstance(node, ast.Attribute) and node.attr == "data":
        return isinstance(node.value, ast.Name) and node.value.id in names
    if isinstance(node, ast.Call):
        return _is_bpy_data_getattr(node, names)
    if isinstance(node, ast.ImportFrom) and node.module in ("bpy", "_bpy"):
        return any(alias.name == "data" for alias in node.names)
    return False


def _is_log_call_stmt(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Call)
        and ast.unparse(stmt.value.func).startswith(("logger.", "log.", "logging."))
    )


def _is_empty_or_constant_expr(expr: ast.expr) -> bool:
    if isinstance(expr, ast.Constant):
        return True
    if isinstance(expr, (ast.List, ast.Tuple, ast.Set)):
        return len(expr.elts) == 0
    return isinstance(expr, ast.Dict) and len(expr.keys) == 0


def _is_swallow_exit_stmt(stmt: ast.stmt) -> bool:
    if isinstance(stmt, (ast.Continue, ast.Break)):
        return True
    return isinstance(stmt, ast.Return) and (stmt.value is None or _is_empty_or_constant_expr(stmt.value))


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
    return any(
        _is_log_call_stmt(stmt)
        and isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Call)
        and ast.unparse(stmt.value.func).endswith(".warning")
        for stmt in body
    )


def _validate_log_only_entry(
    r_path: str,
    lineno: int,
    qualname: str,
    has_warning: bool,
    matched_counts: dict[tuple[str, str], int],
    violations: dict[str, list[tuple[object, ...]]],
) -> bool:
    """Validates one log-only occurrence; returns True when unallowlisted."""
    allowed_for_file = LOG_ONLY_EXCEPT_ALLOWLIST.get(r_path, {})
    if qualname not in allowed_for_file:
        return True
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
    return False


def _validate_log_only_allowlist(
    root: Path,
    *,
    check_all_stale: bool,
    log_only_occurrences: dict[str, list[tuple[int, str, bool]]],
    violations: dict[str, list[tuple[object, ...]]],
) -> int:
    unallowlisted_count = 0
    matched_counts: dict[tuple[str, str], int] = {}

    for r_path, entries in LOG_ONLY_EXCEPT_ALLOWLIST.items():
        for qualname, (_max_allowed, rationale) in entries.items():
            if not rationale.startswith(_ALLOWED_LOG_ONLY_PREFIXES):
                violations["unallowed_log_only_except_in_core_exporters"].append(
                    (r_path, 0, f"Invalid allowlist rationale prefix for '{qualname}': {rationale!r}")
                )

    for r_path, items in log_only_occurrences.items():
        for lineno, qualname, has_warning in items:
            if _validate_log_only_entry(r_path, lineno, qualname, has_warning, matched_counts, violations):
                unallowlisted_count += 1

    for r_path, entries in LOG_ONLY_EXCEPT_ALLOWLIST.items():
        if not check_all_stale and not (root / r_path).exists():
            continue
        for qualname in entries:
            if matched_counts.get((r_path, qualname), 0) == 0:
                violations["unallowed_log_only_except_in_core_exporters"].append(
                    (r_path, 0, f"Stale LOG_ONLY_EXCEPT_ALLOWLIST entry for '{qualname}' matches 0 handlers")
                )
    return unallowlisted_count


def _check_line_hygiene(
    rel_path: str, content: str, lines: list[str], violations: dict[str, list[tuple[object, ...]]]
) -> None:
    if len(lines) > 750:
        violations["file_length_over_750"].append((rel_path, len(lines)))

    if not rel_path.startswith(("scripts/", "tests/")):
        if "shadow_method" in content:
            violations["deprecated_blender_apis"].append((rel_path, "shadow_method found"))
        if "blend_method" in content and "'CLIP'" in content:
            violations["deprecated_blender_apis"].append((rel_path, "blend_method='CLIP' found"))

    comment_streak = 0
    streak_start = 0
    for idx, line in enumerate(lines, 1):
        stripped = line.strip()
        if stripped.startswith(_COMMENT_CODE_PREFIXES):
            if comment_streak == 0:
                streak_start = idx
            comment_streak += 1
            continue
        if comment_streak >= 3:
            violations["commented_out_code_blocks"].append((rel_path, streak_start, comment_streak))
        comment_streak = 0
    if comment_streak >= 3:
        violations["commented_out_code_blocks"].append((rel_path, streak_start, comment_streak))


def _check_core_directives(
    rel_path: str, lines: list[str], counters: _ScanCounters, violations: dict[str, list[tuple[object, ...]]]
) -> None:
    for idx, line in enumerate(lines, 1):
        if _PYRIGHT_DIRECTIVE_RE.search(line):
            violations["pyright_suppression_in_core_exporters"].append((rel_path, idx, line.strip()))
        if _TYPE_IGNORE_RE.search(line):
            counters.type_ignore += 1


def _unwrap_cast_expr(expr: ast.expr) -> ast.expr:
    if isinstance(expr, ast.Call) and len(expr.args) >= 2:
        is_cast = (isinstance(expr.func, ast.Name) and expr.func.id == "cast") or (
            isinstance(expr.func, ast.Attribute) and expr.func.attr == "cast"
        )
        if is_cast:
            return expr.args[1]
    return expr


def _is_ops_target(expr: ast.expr) -> bool:
    val_str = ast.unparse(_unwrap_cast_expr(expr))
    return val_str == "bpy.ops" or val_str.endswith(".ops") or val_str == "ops"


def _check_ui_node(
    node: ast.AST, rel_path: str, counters: _ScanCounters, violations: dict[str, list[tuple[object, ...]]]
) -> None:
    if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
        if node.value.value.startswith("lod_tool.") and any(
            isinstance(t, ast.Name) and t.id == "bl_idname" for t in node.targets
        ):
            violations["legacy_lod_tool_operator_idname"].append(
                (rel_path, node.lineno, f"bl_idname = {node.value.value!r}")
            )
        return

    if isinstance(node, ast.Attribute) and node.attr == "lod_tool" and _is_ops_target(node.value):
        violations["legacy_lod_tool_operator_idname"].append(
            (rel_path, node.lineno, f"{ast.unparse(node.value)}.lod_tool")
        )
        return

    if not isinstance(node, ast.Call):
        return
    if isinstance(node.func, ast.Name):
        if node.func.id == "hasattr":
            counters.ui_hasattr += 1
        elif node.func.id == "getattr":
            counters.ui_getattr += 1
            if (
                len(node.args) >= 2
                and isinstance(node.args[1], ast.Constant)
                and node.args[1].value == "lod_tool"
                and _is_ops_target(node.args[0])
            ):
                violations["legacy_lod_tool_operator_idname"].append(
                    (rel_path, node.lineno, f'getattr({ast.unparse(node.args[0])}, "lod_tool")')
                )
    elif isinstance(node.func, ast.Attribute) and node.func.attr == "operator" and node.args:
        arg0 = node.args[0]
        if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str) and arg0.value.startswith("lod_tool."):
            violations["legacy_lod_tool_operator_idname"].append((rel_path, node.lineno, f".operator({arg0.value!r})"))


def _check_core_call_and_attr_node(
    node: ast.AST,
    rel_path: str,
    is_core: bool,
    bpy_names: set[str],
    counters: _ScanCounters,
    violations: dict[str, list[tuple[object, ...]]],
) -> None:
    if isinstance(node, ast.Attribute):
        if isinstance(node.value, ast.Name) and node.value.id in bpy_names and node.attr == "context":
            violations["context_leak_in_core_exporters"].append((rel_path, node.lineno, f"{node.value.id}.context"))
        if is_core and node.attr == "blend_data":
            val = node.value
            is_ctx = (isinstance(val, ast.Name) and val.id in ("context", "ctx", "context_or_scene")) or (
                isinstance(val, ast.Attribute) and val.attr in ("context", "ctx")
            )
            if is_ctx:
                violations["context_blend_data_leak_in_core"].append(
                    (rel_path, node.lineno, f"{ast.unparse(val)}.blend_data")
                )
        return

    if not isinstance(node, ast.Call):
        return
    func = node.func
    if isinstance(func, ast.Name) and func.id == "hasattr":
        counters.hasattr_core += 1
        if len(node.args) >= 2 and isinstance(node.args[0], ast.Name) and node.args[0].id in _BLEND_DATA_VAR_NAMES:
            violations["hasattr_blend_data_leak_in_core_exporters"].append((rel_path, node.lineno, ast.unparse(node)))
        if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and node.args[1].value == "blend_data":
            violations["hasattr_blend_data_leak_in_core_exporters"].append((rel_path, node.lineno, ast.unparse(node)))
    elif isinstance(func, ast.Name) and func.id == "getattr":
        counters.getattr_core += 1
        if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant):
            if node.args[1].value == "context":
                violations["context_leak_in_core_exporters"].append((rel_path, node.lineno, 'getattr(..., "context")'))
            elif is_core and node.args[1].value == "blend_data":
                violations["context_blend_data_leak_in_core"].append(
                    (rel_path, node.lineno, 'getattr(..., "blend_data")')
                )

    is_cast = (isinstance(func, ast.Name) and func.id == "cast") or (
        isinstance(func, ast.Attribute) and func.attr == "cast"
    )
    if is_cast and len(node.args) >= 2 and (_is_simple_any(node.args[0]) or _has_non_dict_any(node.args[0])):
        counters.cast_any_occurrences.setdefault(rel_path, []).append((node.lineno, ast.unparse(node.args[1])))


def _extract_caught_names(exc_type: ast.expr | None) -> list[str]:
    if exc_type is None:
        return ["bare"]
    if isinstance(exc_type, ast.Name):
        return [exc_type.id]
    if isinstance(exc_type, ast.Tuple):
        return [elt.id if isinstance(elt, ast.Name) else ast.unparse(elt) for elt in exc_type.elts]
    return [ast.unparse(exc_type)]


def _check_core_import_and_except_node(
    node: ast.AST,
    rel_path: str,
    parent_map: dict[int, ast.AST],
    counters: _ScanCounters,
    violations: dict[str, list[tuple[object, ...]]],
) -> None:
    if isinstance(node, ast.ImportFrom):
        if node.module and (node.module == "ui" or node.module.startswith("ui.")):
            violations["layer_violation_ui_in_core_exporters"].append(
                (rel_path, node.lineno, f"from {node.module} import ...")
            )
        if node.module == "bpy" and any(alias.name == "context" for alias in node.names):
            violations["context_leak_in_core_exporters"].append((rel_path, node.lineno, "from bpy import context"))
        return

    if isinstance(node, ast.Import):
        if any(alias.name == "ui" or alias.name.startswith("ui.") for alias in node.names):
            violations["layer_violation_ui_in_core_exporters"].append((rel_path, node.lineno, "import ui"))
        return

    if not isinstance(node, ast.ExceptHandler):
        return
    is_pass = bool(node.body) and all(isinstance(s, ast.Pass) for s in node.body)
    is_log_only = _is_log_only_except_body(node.body)
    if is_pass:
        counters.except_pass += 1
    elif is_log_only:
        qualname = _enclosing_qualname(node, parent_map)
        counters.log_only_occurrences.setdefault(rel_path, []).append(
            (node.lineno, qualname, _logs_at_warning(node.body))
        )

    broad_matches = [n for n in _extract_caught_names(node.type) if n in ("bare", "Exception", "BaseException")]
    if broad_matches:
        violations["broad_except_in_core_exporters"].append((rel_path, node.lineno, broad_matches[0]))
        if is_pass or is_log_only:
            kind = "pass" if is_pass else "log-only"
            violations["bare_except_pass"].append((rel_path, node.lineno, f"{broad_matches[0]} ({kind})"))


def _check_optional_blend_data_arg(
    rel_path: str,
    func_name: str,
    lineno: int,
    arg: ast.arg,
    has_default: bool,
    label: str,
    violations: dict[str, list[tuple[object, ...]]],
) -> None:
    if arg.arg != "blend_data":
        return
    ann_str = ast.unparse(arg.annotation) if arg.annotation else ""
    if has_default or "None" in ann_str or "Optional" in ann_str:
        violations["optional_blend_data_in_core"].append((rel_path, lineno, f"{func_name}({label}: {ann_str})"))


def _check_core_def_and_ann_node(
    node: ast.AST, rel_path: str, is_core: bool, violations: dict[str, list[tuple[object, ...]]]
) -> None:
    if isinstance(node, ast.AnnAssign):
        if node.annotation is not None and _has_non_dict_any(node.annotation):
            violations["any_in_core_exporter_signatures"].append(
                (rel_path, node.lineno, f"{ast.unparse(node.target)}: {ast.unparse(node.annotation)}")
            )
        return

    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return
    all_args = [
        *node.args.posonlyargs,
        *node.args.args,
        *node.args.kwonlyargs,
        *([node.args.vararg] if node.args.vararg else []),
        *([node.args.kwarg] if node.args.kwarg else []),
    ]
    for arg in all_args:
        if arg.annotation is not None and _has_non_dict_any(arg.annotation):
            violations["any_in_core_exporter_signatures"].append(
                (rel_path, node.lineno, f"{node.name}({arg.arg}: {ast.unparse(arg.annotation)})")
            )
    if node.returns is not None and _has_non_dict_any(node.returns):
        violations["any_in_core_exporter_signatures"].append(
            (rel_path, node.lineno, f"{node.name}() -> {ast.unparse(node.returns)}")
        )
    if not is_core:
        return
    pos_defaults_offset = len(node.args.args) - len(node.args.defaults)
    for idx_arg, arg in enumerate(node.args.args):
        _check_optional_blend_data_arg(
            rel_path, node.name, node.lineno, arg, idx_arg >= pos_defaults_offset, "blend_data", violations
        )
    for idx_kw, kw_arg in enumerate(node.args.kwonlyargs):
        has_default = idx_kw < len(node.args.kw_defaults) and node.args.kw_defaults[idx_kw] is not None
        _check_optional_blend_data_arg(
            rel_path, node.name, node.lineno, kw_arg, has_default, "*, blend_data", violations
        )


def _validate_cast_any_allowlist(
    cast_any_occurrences: dict[str, list[tuple[int, str]]], violations: dict[str, list[tuple[object, ...]]]
) -> None:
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


def _apply_ratchet_checks(counters: _ScanCounters, violations: dict[str, list[tuple[object, ...]]]) -> None:
    ratchet_checks = (
        (counters.bpy_data, BPY_DATA_RATCHET_BASELINE, "bpy_data_ratchet_in_core_exporters", "bpy.data references"),
        (counters.hasattr_core, HASATTR_RATCHET_BASELINE, "hasattr_ratchet_in_core_exporters", "hasattr references"),
        (counters.getattr_core, GETATTR_RATCHET_BASELINE, "getattr_ratchet_in_core_exporters", "getattr references"),
        (counters.ui_hasattr, UI_HASATTR_RATCHET_BASELINE, "hasattr_ratchet_in_ui", "UI hasattr references"),
        (counters.ui_getattr, UI_GETATTR_RATCHET_BASELINE, "getattr_ratchet_in_ui", "UI getattr references"),
        (
            counters.log_only_except,
            LOG_ONLY_EXCEPT_RATCHET_BASELINE,
            "log_only_except_ratchet_in_core_exporters",
            "log-only exception handlers",
        ),
        (
            counters.except_pass,
            EXCEPT_PASS_RATCHET_BASELINE,
            "except_pass_ratchet_in_core_exporters",
            "except-pass exception handlers",
        ),
        (
            counters.type_ignore,
            TYPE_IGNORE_RATCHET_BASELINE,
            "type_ignore_ratchet_in_core_exporters",
            "# type: ignore suppressions",
        ),
    )
    for count, baseline, key, label in ratchet_checks:
        if count > baseline:
            violations[key].append(("GLOBAL_RATCHET", count, f"{label} ({count}) exceed ratchet baseline ({baseline})"))


def _scan_file(
    fpath: Path, root: Path, counters: _ScanCounters, violations: dict[str, list[tuple[object, ...]]]
) -> None:
    rel_path = fpath.relative_to(root).as_posix()
    try:
        content = fpath.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return
    lines = content.splitlines()
    _check_line_hygiene(rel_path, content, lines, violations)

    try:
        tree = ast.parse(content, filename=rel_path)
    except SyntaxError:
        return

    is_core = rel_path.startswith("core/")
    is_core_or_exporter = is_core or rel_path.startswith("exporters/")
    is_ui = rel_path.startswith("ui/")

    if is_core_or_exporter:
        _check_core_directives(rel_path, lines, counters, violations)

    bpy_names = {"bpy", "_bpy"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            bpy_names.update(a.asname for a in node.names if a.name in ("bpy", "_bpy") and a.asname)

    parent_map = _build_parent_map(tree) if is_core_or_exporter else {}
    for node in ast.walk(tree):
        if is_ui:
            _check_ui_node(node, rel_path, counters, violations)
            continue
        if not is_core_or_exporter:
            continue
        if _is_bpy_data_access(node, bpy_names):
            counters.bpy_data += 1
        _check_core_call_and_attr_node(node, rel_path, is_core, bpy_names, counters, violations)
        _check_core_import_and_except_node(node, rel_path, parent_map, counters, violations)
        _check_core_def_and_ann_node(node, rel_path, is_core, violations)


def scan_repository(repo_root: Path | None = None) -> dict[str, list[tuple[object, ...]]]:
    """Scans the repository for architectural, typing, and clean-code invariant violations."""
    root = repo_root or REPO_ROOT
    violations: dict[str, list[tuple[object, ...]]] = {key: [] for key in _VIOLATION_KEYS}
    counters = _ScanCounters()

    py_files = [
        p
        for p in root.rglob("*.py")
        if not any(part.startswith(".") or part in _EXCLUDED_PATH_PARTS for part in p.parts)
    ]
    for fpath in py_files:
        _scan_file(fpath, root, counters, violations)

    _validate_cast_any_allowlist(counters.cast_any_occurrences, violations)
    counters.log_only_except = _validate_log_only_allowlist(
        root,
        check_all_stale=(repo_root is None),
        log_only_occurrences=counters.log_only_occurrences,
        violations=violations,
    )
    _apply_ratchet_checks(counters, violations)
    return violations


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for OmniMesh architectural compliance auditing."""
    parser = argparse.ArgumentParser(description="OmniMesh Architecture & Clean Code Auditor")
    parser.add_argument("--strict", action="store_true", help="Fail on any architectural warning")
    args = parser.parse_args(argv)

    violations = scan_repository()
    critical_categories = [k for k in _VIOLATION_KEYS if k not in _WARNING_CATEGORIES]
    has_critical = any(len(violations.get(cat, [])) > 0 for cat in critical_categories)
    has_warning = any(len(violations.get(cat, [])) > 0 for cat in _WARNING_CATEGORIES)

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
