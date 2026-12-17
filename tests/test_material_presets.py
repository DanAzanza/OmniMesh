"""
Automated Pytest Suite for OmniMesh Material Presets.
Verifies Principled BSDF socket resolving across Blender versions,
EEVEE Next transparency guards, shader preset configuration, and object assignment.
"""

from __future__ import annotations
from typing import TYPE_CHECKING as _TC, Any as _Any

if _TC:
    _MockBase: type[_Any] = object
else:
    _MockBase = object

from typing import Any, cast
from unittest.mock import MagicMock

import pytest

import core.material_presets as mp
from core.exceptions import MaterialError
from core.material_presets import (
    assign_material_to_objects,
    configure_material_transparency,
    create_or_update_material_preset,
    get_or_create_principled_node,
    set_principled_socket,
)


class MockSocket(_MockBase):
    def __init__(self, name: str, default_val: Any = None):
        self.name = name
        self.default_value = default_val


class MockNode(_MockBase):
    def __init__(self, node_type: str = "BSDF_PRINCIPLED"):
        self.type = node_type
        self.inputs: dict[str, MockSocket] = {}
        self.outputs: dict[str, MockSocket] = {"BSDF": MockSocket("BSDF")}


class MockMaterial(_MockBase):
    def __init__(self, name: str):
        self.name = name
        self.use_nodes = True
        self.custom_props: dict[str, Any] = {}
        self.node_tree = MagicMock()
        self.bsdf = MockNode("BSDF_PRINCIPLED")
        self.bsdf.inputs = {
            "Base Color": MockSocket("Base Color"),
            "Roughness": MockSocket("Roughness"),
            "Metallic": MockSocket("Metallic"),
            "Transmission Weight": MockSocket("Transmission Weight"),
            "Alpha": MockSocket("Alpha"),
            "IOR": MockSocket("IOR"),
            "Emission Color": MockSocket("Emission Color"),
            "Emission Strength": MockSocket("Emission Strength"),
        }
        self.node_tree.nodes = [self.bsdf]
        self.surface_render_method = "DITHERED"
        self.use_transparent_shadow = False

    def __setitem__(self, key: str, value: Any):
        self.custom_props[key] = value

    def __getitem__(self, key: str):
        return self.custom_props[key]

    def __contains__(self, key: str) -> bool:
        return key in self.custom_props

    def __delitem__(self, key: str) -> None:
        del self.custom_props[key]

    def get(self, key: str, default: Any = None):
        return self.custom_props.get(key, default)


# =============================================================================
# SOCKET & TRANSPARENCY TESTS
# =============================================================================


def test_set_principled_socket_v2_fallback_to_v1():
    """Verify v2 socket name takes precedence, but falls back gracefully to v1."""
    node = MockNode()
    node.inputs["Transmission"] = MockSocket("Transmission", 0.0)

    # v2 is "Transmission Weight", but only "Transmission" (v1) exists on node
    success = set_principled_socket(node, "Transmission", "Transmission Weight", 0.85)
    assert success is True
    assert node.inputs["Transmission"].default_value == 0.85

    # Now add v2 and verify v2 is chosen
    node.inputs["Transmission Weight"] = MockSocket("Transmission Weight", 0.0)
    success = set_principled_socket(node, "Transmission", "Transmission Weight", 1.0)
    assert success is True
    assert node.inputs["Transmission Weight"].default_value == 1.0


def test_set_principled_socket_missing_socket():
    """Verify missing socket returns False without throwing exceptions."""
    node = MockNode()
    node.inputs = {}
    success = set_principled_socket(node, "NonExistentV1", "NonExistentV2", 1.0)
    assert success is False

    success_none = set_principled_socket(None, "Alpha", "Alpha", 1.0)
    assert success_none is False

    class _ReadOnlySocket:
        @property
        def default_value(self) -> float:
            return 0.0

    bad_node = MockNode()
    bad_node.inputs["Alpha"] = cast("Any", _ReadOnlySocket())
    with pytest.raises(MaterialError):
        set_principled_socket(bad_node, "Alpha", "Alpha", 0.5)


def test_configure_material_transparency_eevee_next():
    """Verify EEVEE Next surface_render_method and use_transparent_shadow are assigned safely."""
    mat = MockMaterial("GlassMat")
    configure_material_transparency(mat, mode="BLEND", shadow="NONE")

    assert mat.surface_render_method == "BLENDED"
    assert mat.use_transparent_shadow is False

    configure_material_transparency(mat, mode="DITHERED", shadow="OPAQUE")
    assert mat.surface_render_method == "DITHERED"
    assert mat.use_transparent_shadow is True


def test_get_or_create_principled_node_existing():
    """Verify existing BSDF_PRINCIPLED is returned immediately."""
    mat = MockMaterial("TestMat")
    node = get_or_create_principled_node(mat)
    assert node is not None
    assert node.type == "BSDF_PRINCIPLED"


# =============================================================================
# PRESET GENERATION TESTS
# =============================================================================


def test_create_pbr_standard_preset(monkeypatch):
    """Verify PBR_STANDARD preset sets opaque properties and standard tags."""
    mock_mat = MockMaterial("Mat_PBR_Standard")
    mock_bdata = MagicMock()
    mock_bdata.materials.get.return_value = None
    mock_bdata.materials.new.return_value = mock_mat
    monkeypatch.setattr(mp, "bpy", MagicMock())

    mat: Any = create_or_update_material_preset(
        material_name="Aircraft_Fuselage",
        preset_type="PBR_STANDARD",
        base_color=(0.5, 0.5, 0.5, 1.0),
        roughness=0.3,
        metallic=0.8,
        blend_data=mock_bdata,
    )
    assert mat is not None
    assert mat["_omnimesh_shader_preset"] == "PBR_STANDARD"
    assert mat["msfs_material_type"] == 1
    assert mat.bsdf.inputs["Metallic"].default_value == 0.8
    assert mat.bsdf.inputs["Roughness"].default_value == 0.3


def test_create_glass_preset(monkeypatch):
    """Verify GLASS_TRANSPARENT preset sets high transmission, low roughness, and windshield tags."""
    mock_mat = MockMaterial("Mat_Glass")
    mock_bdata = MagicMock()
    mock_bdata.materials.get.return_value = None
    mock_bdata.materials.new.return_value = mock_mat
    monkeypatch.setattr(mp, "bpy", MagicMock())

    mat: Any = create_or_update_material_preset(
        material_name="Cockpit_Canopy",
        preset_type="GLASS_TRANSPARENT",
        roughness=0.05,
        blend_data=mock_bdata,
    )
    assert mat is not None
    assert mat["_omnimesh_shader_preset"] == "GLASS_TRANSPARENT"
    assert mat["_omnimesh_translucent"] is True
    assert mat["msfs_material_type"] == 4
    assert mat.bsdf.inputs["Transmission Weight"].default_value == 1.0
    assert mat.surface_render_method == "BLENDED"


def test_create_decal_and_invisible_presets(monkeypatch):
    """Verify FLOATING_DECAL and INVISIBLE_COLLIDER presets."""
    mock_mat_decal = MockMaterial("Mat_Decal")
    mock_mat_invis = MockMaterial("Mat_Invis")

    mock_bdata = MagicMock()
    mock_bdata.materials.get.return_value = None
    mock_bdata.materials.new.side_effect = lambda name: mock_mat_decal if "Decal" in name else mock_mat_invis
    monkeypatch.setattr(mp, "bpy", MagicMock())

    decal: Any = create_or_update_material_preset("Decal", "FLOATING_DECAL", blend_data=mock_bdata)
    assert decal["_omnimesh_decal"] is True
    assert decal["msfs_material_type"] == 2

    invis: Any = create_or_update_material_preset("Invis", "INVISIBLE_COLLIDER", blend_data=mock_bdata)
    assert invis["_omnimesh_invisible"] is True
    assert invis["msfs_material_type"] == 12
    assert invis.bsdf.inputs["Alpha"].default_value == 0.0


def test_create_emissive_preset(monkeypatch):
    """Verify EMISSIVE_LIGHT preset sets emission color and strength."""
    mock_mat = MockMaterial("Mat_Light")
    mock_bdata = MagicMock()
    mock_bdata.materials.get.return_value = None
    mock_bdata.materials.new.return_value = mock_mat
    monkeypatch.setattr(mp, "bpy", MagicMock())

    mat: Any = create_or_update_material_preset(
        material_name="Warning_Annunciator",
        preset_type="EMISSIVE_LIGHT",
        base_color=(1.0, 0.2, 0.0, 1.0),
        emission_strength=12.0,
        blend_data=mock_bdata,
    )
    assert mat["_omnimesh_emissive"] is True
    assert mat.bsdf.inputs["Emission Strength"].default_value == 12.0


# =============================================================================
# OBJECT ASSIGNMENT TESTS
# =============================================================================


def test_assign_material_to_objects():
    """Verify assign_material_to_objects handles new and existing material slots."""
    mat = MockMaterial("AssignedMat")

    mesh_obj1 = MagicMock()
    mesh_obj1.type = "MESH"
    mesh_obj1.data.users = 1
    mesh_obj1.data.materials = []

    mesh_obj2 = MagicMock()
    mesh_obj2.type = "MESH"
    mesh_obj2.data.users = 1
    mesh_obj2.data.materials = [MockMaterial("OldMat")]

    empty_obj = MagicMock()
    empty_obj.type = "EMPTY"

    count = assign_material_to_objects(mat, [mesh_obj1, mesh_obj2, empty_obj])
    assert count == 2
    assert mesh_obj1.data.materials[0] == mat
    assert mesh_obj2.data.materials[0] == mat


def test_create_material_preset_without_blend_data_fails_closed(monkeypatch):
    """Verify calling create_or_update_material_preset without blend_data fails fast with DependencyInjectionError."""
    from typing import Any, cast
    from core.exceptions import DependencyInjectionError

    monkeypatch.setattr(mp, "bpy", MagicMock())

    with pytest.raises(DependencyInjectionError):
        create_or_update_material_preset("FailMat", "PBR_STANDARD", blend_data=cast(Any, None))


def test_preset_validation_state_reset_and_rna_assignment(monkeypatch):
    from tests.conftest import MockBlendData

    monkeypatch.setattr(mp, "bpy", MagicMock())
    bdata = MockBlendData()

    # Unknown preset & short base_color raise MaterialError; invalid transparency mode raises MaterialError
    with pytest.raises(MaterialError):
        create_or_update_material_preset("Bad", "UNKNOWN_PRESET", blend_data=bdata)
    with pytest.raises(MaterialError):
        create_or_update_material_preset("Short", "PBR_STANDARD", base_color=(0.5, 0.5), blend_data=bdata)
    with pytest.raises(MaterialError):
        configure_material_transparency(MockMaterial("M"), mode="INVALID_MODE")

    # Switching GLASS_TRANSPARENT / EMISSIVE_LIGHT -> PBR_STANDARD clears stale tags & resets sockets
    dyn_mat = MockMaterial("DynMat")
    mock_bdata_dyn = MagicMock()
    mock_bdata_dyn.materials.get.side_effect = lambda n: dyn_mat if dyn_mat.get("_omnimesh_shader_preset") else None
    mock_bdata_dyn.materials.new.return_value = dyn_mat

    mat = create_or_update_material_preset("DynMat", "EMISSIVE_LIGHT", emission_strength=9.0, blend_data=mock_bdata_dyn)
    assert mat is not None and mat.get("_omnimesh_emissive") is True
    bsdf = get_or_create_principled_node(mat)
    assert bsdf is not None and cast(Any, bsdf.inputs["Emission Strength"]).default_value == 9.0

    mat2 = create_or_update_material_preset("DynMat", "PBR_STANDARD", blend_data=mock_bdata_dyn)
    assert mat2 is mat
    assert mat2 is not None and "_omnimesh_emissive" not in cast(Any, mat2)
    assert cast(Any, bsdf.inputs["Emission Strength"]).default_value == 0.0
    assert cast(Any, bsdf.inputs["Transmission Weight"]).default_value == 0.0

    # _set_msfs_material_type assigns RNA attribute when present on bl_rna.properties
    rna_holder = MagicMock()
    rna_holder.bl_rna.properties = ["msfs_material_type"]
    data_store: dict[str, int] = {}
    rna_holder.__setitem__ = lambda _s, k, v: data_store.__setitem__(k, v)
    mp._set_msfs_material_type(rna_holder, 12)
    assert data_store["msfs_material_type"] == 12
    assert rna_holder.msfs_material_type == 12

    # Renamed OUTPUT_MATERIAL is reused without creating duplicate output node
    existing_out = MockNode("OUTPUT_MATERIAL")
    existing_out.is_active_output = True
    bsdf_new = MockNode("BSDF_PRINCIPLED")
    bsdf_new.outputs["BSDF"] = MockSocket("BSDF")
    bsdf_new.inputs["Base Color"] = MockSocket("Base Color")

    class _NodeList(list):
        def new(self, *, type: str):
            assert type != "ShaderNodeOutputMaterial"
            self.append(bsdf_new)
            return bsdf_new

    m_reused = MagicMock(node_tree=MagicMock(nodes=_NodeList([existing_out]), links=MagicMock()))
    assert get_or_create_principled_node(m_reused) is bsdf_new


def test_get_or_create_principled_node_raises_material_error_on_failure():
    bad_mat = MagicMock()
    bad_mat.use_nodes = True
    bad_mat.node_tree.nodes = MagicMock()
    bad_mat.node_tree.nodes.__iter__.return_value = iter([])
    bad_mat.node_tree.nodes.new.side_effect = RuntimeError("node creation failed")
    with pytest.raises(MaterialError):
        get_or_create_principled_node(bad_mat)
