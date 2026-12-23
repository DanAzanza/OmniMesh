"""Shared helpers for binding mock ``bpy.data`` across modules in host tests."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

import pytest


def patch_bpy_data(monkeypatch: pytest.MonkeyPatch, bdata: Any, *modules: Any) -> None:
    """Binds ``bpy.data = bdata`` on each target module while preserving existing mock bpy attributes."""
    for mod in modules:
        cur = getattr(mod, "bpy", None)
        if cur is None:
            monkeypatch.setattr(mod, "bpy", SimpleNamespace(data=bdata))
        else:
            monkeypatch.setattr(cur, "data", bdata, raising=False)


@contextmanager
def mock_bpy_data(bdata: Any, *modules: Any) -> Generator[Any, None, None]:
    """Context manager binding ``bpy.data = bdata`` on target modules and restoring afterwards."""
    saved: list[tuple[Any, bool, tuple[bool, Any]]] = []
    for mod in modules:
        cur = getattr(mod, "bpy", None)
        if cur is None:
            saved.append((mod, True, (False, None)))
            mod.bpy = SimpleNamespace(data=bdata)
        else:
            saved.append((cur, False, (hasattr(cur, "data"), getattr(cur, "data", None))))
            cur.data = bdata
    try:
        yield bdata
    finally:
        for target, replaced_mod, (had_data, old_data) in reversed(saved):
            if replaced_mod:
                target.bpy = None
            elif had_data:
                target.data = old_data
            else:
                try:
                    delattr(target, "data")
                except AttributeError:
                    pass
