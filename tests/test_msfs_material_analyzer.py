"""
Unit tests for MSFSMaterialAnalyzer and MaterialProfile.
"""

from typing import TYPE_CHECKING as _TC, Any as _Any

if _TC:
    _MockBase: type[_Any] = object
else:
    _MockBase = object

from core.material_analyzer import MSFSMaterialAnalyzer, MSFSMaterialKind


class MockMaterial(_MockBase):
    def __init__(self, name: str, custom_props: dict | None = None):
        self.name = name
        self._props = custom_props or {}

    def get(self, key, default=None):
        return self._props.get(key, default)


class MockMeshObject(_MockBase):
    def __init__(self, name: str, materials: list[MockMaterial]):
        self.name = name
        self.type = "MESH"
        self.material_slots = [type("Slot", (), {"material": m})() for m in materials]


def test_classify_by_asobo_type_id():
    mat_decal = MockMaterial("MyMat", {"msfs_material_type": 2})
    profile_decal = MSFSMaterialAnalyzer.classify_material(mat_decal)
    assert profile_decal.kind == MSFSMaterialKind.DECAL
    assert profile_decal.requires_planar_protection is True

    mat_windshield = MockMaterial("MyGlass", {"msfs_material_type": 4})
    profile_glass = MSFSMaterialAnalyzer.classify_material(mat_windshield)
    assert profile_glass.kind == MSFSMaterialKind.WINDSHIELD
    assert profile_glass.requires_boundary_protection is True

    mat_invisible = MockMaterial("ClickSpot", {"msfs_material_type": 12})
    profile_inv = MSFSMaterialAnalyzer.classify_material(mat_invisible)
    assert profile_inv.kind == MSFSMaterialKind.INVISIBLE


def test_classify_by_name_heuristic():
    mat_rivet = MockMaterial("Decals_Rivet_02")
    profile_rivet = MSFSMaterialAnalyzer.classify_material(mat_rivet)
    assert profile_rivet.kind == MSFSMaterialKind.DECAL

    mat_prop = MockMaterial("Propeller_Blur")
    profile_prop = MSFSMaterialAnalyzer.classify_material(mat_prop)
    assert profile_prop.kind == MSFSMaterialKind.PROPELLER


def test_analyze_mesh_object():
    obj = MockMeshObject("x0_Windshield", [MockMaterial("Windshield_Mat", {"msfs_material_type": 4})])
    assert MSFSMaterialAnalyzer.is_windshield_mesh(obj) is True
    assert MSFSMaterialAnalyzer.is_decal_mesh(obj) is False


def test_classify_edge_cases_string_enums_and_heuristics():
    # None material & non-mesh / empty objects
    none_prof = MSFSMaterialAnalyzer.classify_material(None)
    assert none_prof.kind == MSFSMaterialKind.STANDARD
    assert MSFSMaterialAnalyzer.analyze_mesh_object(None) == []
    empty_obj = type("Obj", (), {"type": "EMPTY", "material_slots": []})()
    assert MSFSMaterialAnalyzer.analyze_mesh_object(empty_obj) == []  # type: ignore[arg-type]
    no_mat_mesh = MockMeshObject("BareMesh", [])
    assert MSFSMaterialAnalyzer.analyze_mesh_object(no_mat_mesh)[0].material_name == "Default"

    # All TYPE_ID_MAP IDs (including 3, 7, 9, 17, 19)
    assert (
        MSFSMaterialAnalyzer.classify_material(MockMaterial("W1", {"msfs_material_type": 3})).kind
        == MSFSMaterialKind.WEATHER
    )
    assert (
        MSFSMaterialAnalyzer.classify_material(MockMaterial("Liv", {"msfs_material_type": 7})).kind
        == MSFSMaterialKind.LIVERY
    )
    assert (
        MSFSMaterialAnalyzer.classify_material(MockMaterial("Anis", {"msfs_material_type": 9})).kind
        == MSFSMaterialKind.ANISOTROPIC
    )
    assert (
        MSFSMaterialAnalyzer.classify_material(MockMaterial("Rain", {"msfs_material_type": 17})).kind
        == MSFSMaterialKind.WEATHER
    )
    assert (
        MSFSMaterialAnalyzer.classify_material(MockMaterial("Prop", {"msfs_material_type": 19})).kind
        == MSFSMaterialKind.PROPELLER
    )

    # Asobo string enum IDs & invalid/bool guards
    assert (
        MSFSMaterialAnalyzer.classify_material(MockMaterial("M", {"msfs_material_type": "msfs_decal"})).kind
        == MSFSMaterialKind.DECAL
    )
    assert (
        MSFSMaterialAnalyzer.classify_material(MockMaterial("M", {"msfs_material_type": "msfs_windshield"})).kind
        == MSFSMaterialKind.WINDSHIELD
    )
    assert (
        MSFSMaterialAnalyzer.classify_material(MockMaterial("M", {"msfs_material_type": "msfs_invisible"})).kind
        == MSFSMaterialKind.INVISIBLE
    )
    assert (
        MSFSMaterialAnalyzer.classify_material(MockMaterial("Plain", {"msfs_material_type": True})).kind
        == MSFSMaterialKind.STANDARD
    )
    assert (
        MSFSMaterialAnalyzer.classify_material(MockMaterial("Plain", {"msfs_material_type": "bad"})).kind
        == MSFSMaterialKind.STANDARD
    )

    # OmniMesh fallback tags & name heuristics + should_cull_distant_lods
    assert (
        MSFSMaterialAnalyzer.classify_material(MockMaterial("T", {"_omnimesh_decal": True})).kind
        == MSFSMaterialKind.DECAL
    )
    assert (
        MSFSMaterialAnalyzer.classify_material(MockMaterial("T", {"_omnimesh_translucent": True})).kind
        == MSFSMaterialKind.WINDSHIELD
    )
    click = MSFSMaterialAnalyzer.classify_material(MockMaterial("Switch_Clickspot"))
    assert click.kind == MSFSMaterialKind.INVISIBLE and click.should_cull_distant_lods is True
    coll = MSFSMaterialAnalyzer.classify_material(MockMaterial("Hull_Collision"))
    assert coll.kind == MSFSMaterialKind.INVISIBLE and coll.should_cull_distant_lods is False
    assert MSFSMaterialAnalyzer.classify_material(MockMaterial("Wing_Frost_Layer")).kind == MSFSMaterialKind.WEATHER

    # Reject string "false"/"0" on OmniMesh boolean/int flags while honoring True and 1
    assert (
        MSFSMaterialAnalyzer.classify_material(MockMaterial("F1", {"_omnimesh_decal": "false"})).kind
        == MSFSMaterialKind.STANDARD
    )
    assert (
        MSFSMaterialAnalyzer.classify_material(MockMaterial("F2", {"_omnimesh_translucent": "0"})).kind
        == MSFSMaterialKind.STANDARD
    )
    assert (
        MSFSMaterialAnalyzer.classify_material(MockMaterial("F3", {"_omnimesh_invisible": "false"})).kind
        == MSFSMaterialKind.STANDARD
    )
    assert (
        MSFSMaterialAnalyzer.classify_material(MockMaterial("T1", {"_omnimesh_decal": 1})).kind
        == MSFSMaterialKind.DECAL
    )
    assert (
        MSFSMaterialAnalyzer.classify_material(MockMaterial("T2", {"_omnimesh_translucent": 1})).kind
        == MSFSMaterialKind.WINDSHIELD
    )
    assert (
        MSFSMaterialAnalyzer.classify_material(MockMaterial("T3", {"_omnimesh_invisible": 1})).kind
        == MSFSMaterialKind.INVISIBLE
    )
    assert (
        MSFSMaterialAnalyzer.classify_material(MockMaterial("T4", {"_omnimesh_invisible": True})).kind
        == MSFSMaterialKind.INVISIBLE
    )
