"""Unit and negative boundary tests for ui/rna_helpers.py RNA lifecycle resolution and teardown."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

from ui.rna_helpers import _resolve_rna_type_names, unregister_classes, unregister_existing_class


def test_resolve_rna_type_names_includes_bl_idname_operator_type() -> None:
    class LOD_OT_demo_action:
        bl_idname = "omnimesh.demo_action"

    assert _resolve_rna_type_names(LOD_OT_demo_action) == ("LOD_OT_demo_action", "OMNIMESH_OT_demo_action")


def test_resolve_rna_type_names_boundary_and_malformed_inputs() -> None:
    class MissingDot:
        bl_idname = "omnimesh_demo"

    class EmptyPrefix:
        bl_idname = ".action"

    class EmptySuffix:
        bl_idname = "omnimesh."

    class NonStringId:
        bl_idname = 123

    class AlreadyMatching:
        bl_idname = "lod_tool.AlreadyMatching"

    class OMNIMESH_OT_same:
        bl_idname = "omnimesh.same"

    assert _resolve_rna_type_names(MissingDot) == ("MissingDot",)
    assert _resolve_rna_type_names(EmptyPrefix) == ("EmptyPrefix",)
    assert _resolve_rna_type_names(EmptySuffix) == ("EmptySuffix",)
    assert _resolve_rna_type_names(NonStringId) == ("NonStringId",)
    assert _resolve_rna_type_names(OMNIMESH_OT_same) == ("OMNIMESH_OT_same",)
    assert _resolve_rna_type_names(AlreadyMatching) == ("AlreadyMatching", "LOD_TOOL_OT_AlreadyMatching")
    assert _resolve_rna_type_names(object()) == ()


def test_unregister_existing_class_clears_bl_idname_mismatch_entry() -> None:
    class StaleOp:
        is_registered = True

    class LOD_OT_demo_action:
        bl_idname = "omnimesh.demo_action"
        is_registered = False

    bpy_mock = SimpleNamespace(
        types=SimpleNamespace(OMNIMESH_OT_demo_action=StaleOp),
        utils=SimpleNamespace(unregister_class=MagicMock()),
    )

    unregister_existing_class(bpy_mock, LOD_OT_demo_action)
    bpy_mock.utils.unregister_class.assert_called_once_with(StaleOp)


def test_unregister_existing_class_ignores_unregistered_and_handles_missing_bpy_and_errors() -> None:
    class UnregisteredStale:
        is_registered = False

    class LOD_OT_noop:
        bl_idname = "omnimesh.noop"
        is_registered = False

    bpy_unreg = SimpleNamespace(
        types=SimpleNamespace(OMNIMESH_OT_noop=UnregisteredStale),
        utils=SimpleNamespace(unregister_class=MagicMock()),
    )
    unregister_existing_class(bpy_unreg, LOD_OT_noop)
    bpy_unreg.utils.unregister_class.assert_not_called()

    # Missing bpy / missing utils / missing types must be no-ops
    unregister_existing_class(None, LOD_OT_noop)
    unregister_existing_class(SimpleNamespace(), LOD_OT_noop)

    # RuntimeError inside unregister_class must not propagate
    class RegisteredBad:
        is_registered = True

    class LOD_OT_bad:
        bl_idname = "omnimesh.bad"
        is_registered = True

    bpy_err = SimpleNamespace(
        types=SimpleNamespace(OMNIMESH_OT_bad=RegisteredBad),
        utils=SimpleNamespace(unregister_class=MagicMock(side_effect=RuntimeError("locked"))),
    )
    unregister_existing_class(bpy_err, LOD_OT_bad)
    assert bpy_err.utils.unregister_class.call_count == 2


def test_unregister_classes_clears_bl_idname_and_handles_same_or_double_registered() -> None:
    class StaleOp:
        is_registered = True

    class LOD_OT_demo_action:
        bl_idname = "omnimesh.demo_action"
        is_registered = False

    class LOD_OT_both:
        bl_idname = "omnimesh.both"
        is_registered = True

    class StaleBoth:
        is_registered = True

    class OMNIMESH_OT_same:
        bl_idname = "omnimesh.same"
        is_registered = True

    bpy_mock = SimpleNamespace(
        types=SimpleNamespace(
            OMNIMESH_OT_demo_action=StaleOp,
            OMNIMESH_OT_both=StaleBoth,
            OMNIMESH_OT_same=OMNIMESH_OT_same,
        ),
        utils=SimpleNamespace(unregister_class=MagicMock()),
    )

    unregister_classes(bpy_mock, (LOD_OT_demo_action, LOD_OT_both, OMNIMESH_OT_same))
    calls = [c.args[0] for c in bpy_mock.utils.unregister_class.call_args_list]
    assert calls == [OMNIMESH_OT_same, StaleBoth, LOD_OT_both, StaleOp]

    # Missing bpy / utils must safely no-op
    unregister_classes(None, (LOD_OT_demo_action,))
