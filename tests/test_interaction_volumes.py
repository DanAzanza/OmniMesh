"""
Automated Pytest Suite for OmniMesh Interaction Volumes & Clickspots.
Verifies engine naming schemes, trigger geometry generation (Box/Sphere/Cylinder),
collection hierarchy routing, and non-blocking physics semantics.
"""

from __future__ import annotations
from typing import TYPE_CHECKING as _TC, Any as _Any

if _TC:
    _MockBase: type[_Any] = object
else:
    _MockBase = object

from typing import Any
from unittest.mock import MagicMock


import core.interaction_volumes as iv
from core.interaction_volumes import (
    create_interaction_volume,
    get_engine_interaction_name,
)


# =============================================================================
# ENGINE NAMING TESTS
# =============================================================================


def test_engine_interaction_naming_schemes():
    """Verify engine-specific naming conventions guarantee trigger semantics and avoid false UE matches."""
    asset = "Cessna172"
    role = "BUTTON"
    name = "MasterBattery"

    msfs_name = get_engine_interaction_name(asset, role, name, "MSFS")
    assert msfs_name == "Collision_BUTTON_MasterBattery"

    ue_name = get_engine_interaction_name(asset, role, name, "UNREAL")
    assert ue_name == "INTERACT_BUTTON_MasterBattery"
    assert not ue_name.startswith("UCX_")
    assert get_engine_interaction_name(asset, role, name, "UE5") == "INTERACT_BUTTON_MasterBattery"
    assert get_engine_interaction_name(asset, role, name, "QUEUE") == "Cessna172_BUTTON_MasterBattery"

    unity_name = get_engine_interaction_name(asset, role, name, "UNITY")
    assert unity_name == "TRIGGER_BUTTON_MasterBattery"


# =============================================================================
# VOLUME CREATION & OUTLINER ROUTING TESTS
# =============================================================================


class MockCollection(_MockBase):
    def __init__(self, name: str):
        self.name = name
        self.objects = MagicMock()
        self.linked_objs: list[Any] = []
        self.objects.link.side_effect = self.linked_objs.append


class MockObject(_MockBase):
    def __init__(self, name: str, data: Any = None):
        self.name = name
        self.type: str = "MESH"
        self.data = data
        self.custom_props: dict[str, Any] = {}
        self.display_type = "TEXTURED"
        self.show_wire = False
        self.location = (0.0, 0.0, 0.0)
        self.rotation_euler = (0.0, 0.0, 0.0)
        self.parent = None
        self.matrix_world = MagicMock()
        self.matrix_parent_inverse = MagicMock()

    def __setitem__(self, key: str, value: Any):
        self.custom_props[key] = value

    def __getitem__(self, key: str):
        return self.custom_props[key]

    def get(self, key: str, default: Any = None):
        return self.custom_props.get(key, default)


def test_create_interaction_volume_box(monkeypatch):
    """Verify Box interaction volume creation, metadata tags, and collection linkage."""
    mock_mesh = MagicMock()
    mock_mesh.materials = []

    mock_bdata = MagicMock()
    mock_bdata.meshes.new.return_value = mock_mesh
    mock_bdata.objects.new.side_effect = lambda name, data: MockObject(name, data)
    monkeypatch.setattr(iv, "bpy", MagicMock())

    target_coll = MockCollection("Cessna_Interactions")
    monkeypatch.setattr(
        iv,
        "get_or_create_engine_import_collection",
        lambda ctx, asset, role, **kw: target_coll,
    )
    monkeypatch.setattr(
        iv,
        "create_or_update_material_preset",
        lambda **kwargs: MagicMock(name="InvisMat"),
    )

    ctx = MagicMock(blend_data=mock_bdata)
    vol = create_interaction_volume(
        context=ctx,
        asset_name="Cessna",
        name="ParkingBrake",
        shape="BOX",
        role="LEVER",
        size=(0.05, 0.12, 0.05),
        blend_data=mock_bdata,
    )

    assert vol is not None
    assert vol.name == "Cessna_LEVER_ParkingBrake"
    assert vol.display_type == "WIRE"
    assert vol.show_wire is True

    # Multi-engine metadata invariants
    assert vol["_omnimesh_role"] == "INTERACTION_VOLUME"
    assert vol["_omnimesh_interaction_role"] == "LEVER"
    assert vol["_omnimesh_interaction_shape"] == "BOX"
    assert vol["_is_trigger"] is True
    assert vol["msfs_interaction_name"] == "Collision_LEVER_ParkingBrake"
    assert vol["ue5_trigger_name"] == "INTERACT_LEVER_ParkingBrake"
    assert vol["unity_is_trigger"] is True

    # Linked into Cessna_Interactions collection
    assert vol in target_coll.linked_objs


def test_create_interaction_volume_parenting(monkeypatch):
    """Verify interaction volume parents to the active control object."""
    mock_mesh = MagicMock()
    mock_mesh.materials = []

    mock_bdata = MagicMock()
    mock_bdata.meshes.new.return_value = mock_mesh
    mock_bdata.objects.new.side_effect = lambda name, data: MockObject(name, data)
    monkeypatch.setattr(iv, "bpy", MagicMock())

    monkeypatch.setattr(
        iv,
        "get_or_create_engine_import_collection",
        lambda ctx, asset, role, **kw: MockCollection("Airbus_Interactions"),
    )
    monkeypatch.setattr(
        iv,
        "create_or_update_material_preset",
        lambda **kwargs: None,
    )

    parent_mesh = MockObject("Cockpit_Throttle_Lever")
    parent_mesh.type = "MESH"
    parent_mesh.location = (0.2, 1.5, 0.8)

    ctx = MagicMock(blend_data=mock_bdata)
    vol = create_interaction_volume(
        context=ctx,
        asset_name="Airbus",
        name="Throttle",
        shape="CYLINDER",
        role="LEVER",
        parent_obj=parent_mesh,
        blend_data=mock_bdata,
    )

    assert vol is not None
    assert vol.parent == parent_mesh
    assert vol.location == (0.2, 1.5, 0.8)


def test_create_interaction_volume_without_blend_data_fails_closed(monkeypatch):
    from typing import cast
    import pytest
    from core.exceptions import DependencyInjectionError

    monkeypatch.setattr(iv, "bpy", MagicMock())

    with pytest.raises(DependencyInjectionError, match="blend_data"):
        create_interaction_volume(
            context=None,
            asset_name="FailAsset",
            name="Click",
            blend_data=cast(Any, None),
        )


def test_create_interaction_volume_size_shape_and_rollback(monkeypatch) -> None:
    """Verify positive-finite size validation, unknown shape normalization to BOX, and failure rollback."""
    import pytest

    mock_mesh = MagicMock(materials=[])
    mock_bdata = MagicMock()
    mock_bdata.meshes.new.return_value = mock_mesh
    created_obj = MockObject("Plane_BUTTON_Test", mock_mesh)
    mock_bdata.objects.new.return_value = created_obj
    monkeypatch.setattr(iv, "bpy", MagicMock())
    monkeypatch.setattr(iv, "create_or_update_material_preset", lambda **kwargs: None)

    for bad_size in ((0.0, 0.1, 0.1), (-0.1, 0.1, 0.1), (float("nan"), 0.1, 0.1), (0.1, 0.1)):
        with pytest.raises(ValueError, match="size"):
            create_interaction_volume(None, "Plane", size=bad_size, blend_data=mock_bdata)

    monkeypatch.setattr(
        iv, "get_or_create_engine_import_collection", lambda *a, **kw: MockCollection("Plane_Interactions")
    )
    vol = create_interaction_volume(
        None,
        "Plane",
        name="Knob",
        shape="OCTAHEDRON",
        role="KNOB",
        blend_data=mock_bdata,
    )
    assert vol is not None and vol["_omnimesh_interaction_shape"] == "BOX"

    failing_coll = MockCollection("Broken")
    failing_coll.objects.link.side_effect = RuntimeError("link denied")
    monkeypatch.setattr(iv, "get_or_create_engine_import_collection", lambda *a, **kw: failing_coll)
    with pytest.raises(RuntimeError, match="link denied"):
        create_interaction_volume(None, "Plane", name="Broken", blend_data=mock_bdata)
    mock_bdata.objects.remove.assert_called_once_with(created_obj, do_unlink=True)
    mock_bdata.meshes.remove.assert_called_once_with(mock_mesh)
