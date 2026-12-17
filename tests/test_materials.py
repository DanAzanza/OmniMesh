"""
Unit tests for OmniMesh Material Optimization, Cleanup & Slot Consolidation Module.
"""

from __future__ import annotations
from typing import TYPE_CHECKING as _TC, Any as _Any

if _TC:
    _MockBase: type[_Any] = object
else:
    _MockBase = object

from unittest.mock import MagicMock
import numpy as np
import pytest

from core.exceptions import DependencyInjectionError
from core.material_hasher import DeepMaterialHasher
from core.materials import (
    HeadlessSlotCompactor,
    MaterialCleanOptions,
    MaterialOptimizer,
    SemanticTextureAuditor,
)


class DummyPolygon(_MockBase):
    def __init__(self, material_index: int, area: float):
        self.material_index = material_index
        self.area = area


class DummyMaterial(_MockBase):
    def __init__(self, name: str):
        self.name = name
        self.diffuse_color = (0.8, 0.8, 0.8, 1.0)
        self.node_tree = None


class DummyMaterialSlot(_MockBase):
    def __init__(self, material: DummyMaterial | None = None):
        self.material = material


class DummyMeshData(_MockBase):
    def __init__(self, polygons: list[DummyPolygon]):
        self.polygons = polygons
        self.materials = []
        self.users = 1

    def update(self) -> None:
        pass


class DummyMeshObject(_MockBase):
    def __init__(self, material_slots: list[DummyMaterialSlot], polygons: list[DummyPolygon]):
        self.type = "MESH"
        self.material_slots = material_slots
        self.data = DummyMeshData(polygons)
        self.data.materials = [s.material for s in material_slots if s.material is not None]
        self.active_material_index = 0
        self.matrix_world = None


def test_calculate_material_areas():
    slots = [DummyMaterialSlot(DummyMaterial("Mat0")), DummyMaterialSlot(DummyMaterial("Mat1"))]
    polys = [
        DummyPolygon(0, 10.0),
        DummyPolygon(0, 5.0),
        DummyPolygon(1, 2.5),
        DummyPolygon(1, 3.5),
    ]
    obj = DummyMeshObject(slots, polys)

    areas = MaterialOptimizer.calculate_material_areas(obj)
    assert areas[0] == pytest.approx(15.0)
    assert areas[1] == pytest.approx(6.0)


def test_calculate_material_areas_empty_or_null():
    assert MaterialOptimizer.calculate_material_areas(None) == {}

    obj_no_slots = DummyMeshObject([], [DummyPolygon(0, 5.0)])
    assert MaterialOptimizer.calculate_material_areas(obj_no_slots) == {}


def test_get_dominant_material_index():
    areas = {0: 12.5, 1: 45.2, 2: 3.1}
    assert MaterialOptimizer.get_dominant_material_index(areas) == 1
    assert MaterialOptimizer.get_dominant_material_index({}) == 0


def test_deep_material_hasher_non_nodes():
    mat1 = DummyMaterial("Wood")
    mat2 = DummyMaterial("Wood.001")
    mat3 = DummyMaterial("Metal")
    mat3.diffuse_color = (0.1, 0.2, 0.3, 1.0)

    h1 = DeepMaterialHasher.hash_material(mat1)
    h2 = DeepMaterialHasher.hash_material(mat2)
    h3 = DeepMaterialHasher.hash_material(mat3)

    assert h1 == h2
    assert h1 != h3
    assert DeepMaterialHasher.hash_material(None) is not None


def test_deep_material_hasher_with_mocked_nodes():
    mock_mat = MagicMock()
    mock_out_node = MagicMock()
    mock_out_node.type = "OUTPUT_MATERIAL"
    mock_out_node.name = "Material Output"
    mock_out_node.is_active_output = True

    mock_bsdf_node = MagicMock()
    mock_bsdf_node.type = "BSDF_PRINCIPLED"
    mock_bsdf_node.name = "Principled BSDF"

    mock_socket = MagicMock()
    mock_socket.name = "Surface"
    mock_socket.is_linked = True

    mock_link = MagicMock()
    mock_link.from_node = mock_bsdf_node
    mock_link.from_socket.name = "BSDF"
    mock_socket.links = [mock_link]
    mock_out_node.inputs = [mock_socket]
    mock_bsdf_node.inputs = []

    mock_mat.node_tree.nodes = [mock_out_node, mock_bsdf_node]
    mock_mat.node_tree.links = [mock_link]

    h = DeepMaterialHasher.hash_material(mock_mat)
    assert isinstance(h, str)
    assert len(h) == 64


def test_headless_slot_compactor_empty_and_deduplication():
    mat_gold = DummyMaterial("Gold")
    mat_chrome = DummyMaterial("Chrome")

    # Slots: [Gold, None, Chrome, Gold]
    # Polys reference: Slot 0 (Gold), Slot 2 (Chrome), Slot 3 (Gold)
    slots = [
        DummyMaterialSlot(mat_gold),
        DummyMaterialSlot(None),
        DummyMaterialSlot(mat_chrome),
        DummyMaterialSlot(mat_gold),
    ]
    polys = [
        DummyPolygon(0, 10.0),
        DummyPolygon(2, 5.0),
        DummyPolygon(3, 8.0),
    ]
    obj = DummyMeshObject(slots, polys)

    res = HeadlessSlotCompactor.compact_slots(obj, purge_empty=True, deduplicate_identical=True)
    assert res["slots_removed"] == 2
    # New materials list should be: [Gold, Chrome]
    assert len(obj.data.materials) == 2
    assert obj.data.materials[0] == mat_gold
    assert obj.data.materials[1] == mat_chrome

    # Polygon 0: old 0 -> new 0
    # Polygon 1: old 2 -> new 1
    # Polygon 2: old 3 -> new 0 (deduplicated to Gold)
    assert polys[0].material_index == 0
    assert polys[1].material_index == 1
    assert polys[2].material_index == 0


def test_semantic_texture_auditor_validation():
    assert SemanticTextureAuditor.is_image_valid(None) is False

    mock_packed = MagicMock()
    mock_packed.packed_file = b"data"
    assert SemanticTextureAuditor.is_image_valid(mock_packed) is True

    mock_has_data = MagicMock()
    mock_has_data.packed_file = None
    mock_has_data.has_data = True
    assert SemanticTextureAuditor.is_image_valid(mock_has_data) is True

    mock_gen = MagicMock()
    mock_gen.packed_file = None
    mock_gen.has_data = False
    mock_gen.source = "GENERATED"
    assert SemanticTextureAuditor.is_image_valid(mock_gen) is True


def test_semantic_texture_auditor_repair_missing():
    mock_mat = MagicMock()
    mock_tex_node = MagicMock()
    mock_tex_node.type = "TEX_IMAGE"
    mock_tex_node.image = None  # Broken image

    mock_out_sock = MagicMock()
    mock_link = MagicMock()
    mock_target_sock = MagicMock()
    mock_target_sock.name = "Roughness"
    mock_link.to_socket = mock_target_sock
    mock_link.to_node.type = "BSDF_PRINCIPLED"
    mock_out_sock.links = [mock_link]
    mock_tex_node.outputs = [mock_out_sock]

    mock_mat.node_tree.nodes = [mock_tex_node]
    mock_mat.node_tree.links = [mock_link]

    repaired = SemanticTextureAuditor.repair_missing_textures_in_material(mock_mat)
    assert repaired == 1
    assert mock_target_sock.default_value == 0.5


def test_semantic_texture_auditor_orphan_nodes():
    mock_mat = MagicMock()
    mock_dead_node = MagicMock()
    mock_dead_node.type = "TEX_IMAGE"
    mock_out_sock = MagicMock()
    mock_out_sock.links = []
    mock_dead_node.outputs = [mock_out_sock]

    mock_mat.node_tree.nodes = [mock_dead_node]

    removed = SemanticTextureAuditor.remove_orphan_texture_nodes(mock_mat)
    assert removed == 1


def test_material_protection_keywords():
    mat_body = DummyMaterial("Car_Body")
    mat_glass = DummyMaterial("Windshield_Glass")
    mat_light = DummyMaterial("Brake_Light_Emissive")
    mat_decal = DummyMaterial("Logo_Decal")

    assert MaterialOptimizer.is_material_protected(mat_body) is False
    assert MaterialOptimizer.is_material_protected(mat_glass) is True
    assert MaterialOptimizer.is_material_protected(mat_light) is True
    assert MaterialOptimizer.is_material_protected(mat_decal) is True


def test_clean_materials_full_null_and_summary():
    from tests.conftest import MockBlendData

    bdata = MockBlendData()
    stats = MaterialOptimizer.clean_materials_full([], blend_data=bdata)
    assert stats["slots_removed"] == 0
    assert stats["faces_remapped"] == 0
    assert stats["consolidated_slots"] == 0
    assert stats["repaired_textures"] == 0
    assert stats["orphan_nodes_removed"] == 0
    assert stats["merged_datablocks"] == 0
    assert stats["purged_orphans"] == 0

    # With explicit MaterialCleanOptions
    options = MaterialCleanOptions(
        purge_unused_slots=True,
        deduplicate_slots=True,
        merge_duplicate_datablocks=False,
    )
    stats2 = MaterialOptimizer.clean_materials_full([], options=options, blend_data=bdata)
    assert stats2["slots_removed"] == 0


def test_material_optimizer_purge_unused_materials():
    mat_gold = DummyMaterial("Gold")
    slots = [DummyMaterialSlot(mat_gold), DummyMaterialSlot(None)]
    polys = [DummyPolygon(0, 10.0)]
    obj = DummyMeshObject(slots, polys)

    res = MaterialOptimizer.purge_unused_materials(obj)
    assert res["slots_removed"] == 1
    assert len(obj.data.materials) == 1
    assert obj.data.materials[0] == mat_gold


def test_material_optimizer_consolidate_micro_materials_null_and_area_crit():
    assert MaterialOptimizer.consolidate_micro_materials(None) == {"consolidated_slots": 0, "faces_reassigned": 0}

    # Empty slots
    empty_obj = DummyMeshObject([], [])
    assert MaterialOptimizer.consolidate_micro_materials(empty_obj) == {"consolidated_slots": 0, "faces_reassigned": 0}

    # Area crit argument handling (pure-Python polygon remapping without bpy)
    slots = [DummyMaterialSlot(DummyMaterial("Mat0")), DummyMaterialSlot(DummyMaterial("Mat1"))]
    polys = [DummyPolygon(0, 100.0), DummyPolygon(1, 0.001)]
    obj = DummyMeshObject(slots, polys)
    res = MaterialOptimizer.consolidate_micro_materials(obj, area_crit=0.01)
    assert res == {"consolidated_slots": 1, "faces_reassigned": 1}
    assert polys[1].material_index == 0


def test_headless_slot_compactor_vectorized_and_in_place():
    """Verify HeadlessSlotCompactor remaps polygon indices and preserves in-place slots."""
    # Mock object with 3 slots: [MatA, None, MatA]
    mat_a = MagicMock()
    mat_a.name = "MatA"

    slot0 = MagicMock(material=mat_a)
    slot1 = MagicMock(material=None)
    slot2 = MagicMock(material=mat_a)

    obj = MagicMock()
    obj.material_slots = [slot0, slot1, slot2]

    # Mock mesh with 4 polygons referencing slots 0 and 2
    mesh = MagicMock()
    mesh.users = 1
    indices = np.array([0, 2, 0, 2], dtype=np.int32)
    mesh.polygons = MagicMock()
    mesh.polygons.__len__.return_value = 4
    mesh.polygons.__iter__.return_value = iter([MagicMock(material_index=indices[i]) for i in range(4)])

    def foreach_get(attr, buf):
        if attr == "material_index":
            np.copyto(buf, indices)

    def foreach_set(attr, buf):
        nonlocal indices
        if attr == "material_index":
            indices = np.copy(buf)

    mesh.polygons.foreach_get = foreach_get
    mesh.polygons.foreach_set = foreach_set

    materials_list = [mat_a, None, mat_a]
    mesh.materials = materials_list

    obj.data = mesh

    res = HeadlessSlotCompactor.compact_slots(obj, purge_empty=True, deduplicate_identical=True)
    assert res["slots_removed"] == 2
    assert res["faces_remapped"] == 2
    # All polygons should now reference slot 0
    assert np.all(indices == 0)


def test_consolidate_micro_materials_all_protected_guard():
    """Verify consolidate_micro_materials guards against empty candidate_areas when all materials are protected."""
    mat_glass = MagicMock()
    mat_glass.name = "Glass_Window"
    mat_emissive = MagicMock()
    mat_emissive.name = "Lamp_Emissive"

    slot0 = MagicMock(material=mat_glass)
    slot1 = MagicMock(material=mat_emissive)

    obj = MagicMock()
    obj.material_slots = [slot0, slot1]
    mesh = MagicMock()
    poly0 = MagicMock(material_index=0, area=10.0)
    poly1 = MagicMock(material_index=1, area=0.01)
    mesh.polygons = [poly0, poly1]
    obj.data = mesh

    # Must return without raising ValueError: max() arg is an empty sequence
    res = MaterialOptimizer.consolidate_micro_materials(obj, area_threshold_pct=1.0, protect_semantic_materials=True)
    assert res["consolidated_slots"] == 0
    assert res["faces_reassigned"] == 0


def test_material_optimizer_pure_di():
    from tests.conftest import MockBlendData

    bdata = MockBlendData()

    # Test orphan purge
    mat_orphan = MagicMock(name="OrphanMat", users=0, library=None)
    mat_orphan.name = "OrphanMat"
    bdata.materials._items["OrphanMat"] = mat_orphan

    mat_active = MagicMock(name="ActiveMat", users=2, library=None)
    mat_active.name = "ActiveMat"
    bdata.materials._items["ActiveMat"] = mat_active

    purged = MaterialOptimizer.purge_orphan_materials(blend_data=bdata)
    assert purged == 1
    assert "OrphanMat" not in bdata.materials
    assert "ActiveMat" in bdata.materials

    # Test clean_orphan_shader_nodes with None
    assert MaterialOptimizer.clean_orphan_shader_nodes(None, blend_data=bdata) == 0

    # Test None guards (fail-fast DI)
    from typing import Any, cast

    with pytest.raises(DependencyInjectionError):
        MaterialOptimizer.merge_duplicate_materials_scene(blend_data=cast(Any, None))
    with pytest.raises(DependencyInjectionError):
        MaterialOptimizer.purge_orphan_materials(blend_data=cast(Any, None))
    with pytest.raises(DependencyInjectionError):
        MaterialOptimizer.clean_orphan_shader_nodes(blend_data=cast(Any, None))
    with pytest.raises(DependencyInjectionError):
        MaterialOptimizer.clean_materials_full([], blend_data=cast(Any, None))


def test_consolidate_micro_materials_compacts_when_indexing_disabled(monkeypatch):
    from types import SimpleNamespace
    from typing import Any
    import core.materials as materials_mod

    mat_big = MagicMock(use_nodes=False, users=1)
    mat_big.name = "Hull"
    mat_tiny = MagicMock(use_nodes=False, users=1)
    mat_tiny.name = "Bolt"

    polys = [SimpleNamespace(material_index=0, area=100.0), SimpleNamespace(material_index=1, area=0.05)]
    mesh = SimpleNamespace(polygons=polys, materials=[mat_big, mat_tiny], users=1, update=lambda: None)
    slots = [SimpleNamespace(material=mat_big), SimpleNamespace(material=mat_tiny)]
    obj: Any = SimpleNamespace(type="MESH", data=mesh, matrix_world=None, material_slots=slots)

    monkeypatch.setattr(materials_mod, "bpy", SimpleNamespace(path=SimpleNamespace(abspath=lambda p: p)))

    res = MaterialOptimizer.consolidate_micro_materials(
        obj, area_threshold_pct=1.0, protect_semantic_materials=False, preserve_slot_indexing=False
    )
    assert res == {"consolidated_slots": 1, "faces_reassigned": 1}
    assert len(mesh.materials) == 1
    assert polys[1].material_index == 0


def test_consolidate_micro_materials_caps_area_crit_at_25_pct(monkeypatch):
    """Extreme area_crit on small sub-meshes must not wipe secondary materials covering >= 25% area."""
    from types import SimpleNamespace
    from typing import Any
    import core.materials as materials_mod

    mat_main = MagicMock(use_nodes=False, users=1)
    mat_main.name = "Body"
    mat_sec = MagicMock(use_nodes=False, users=1)
    mat_sec.name = "Trim"

    polys = [
        SimpleNamespace(material_index=0, area=0.6),
        SimpleNamespace(material_index=1, area=0.4),  # 40% of 1.0m² -> must survive area_crit=2.0
    ]
    mesh = SimpleNamespace(polygons=polys, materials=[mat_main, mat_sec], users=1, update=lambda: None)
    slots = [SimpleNamespace(material=mat_main), SimpleNamespace(material=mat_sec)]
    obj: Any = SimpleNamespace(type="MESH", data=mesh, matrix_world=None, material_slots=slots)

    monkeypatch.setattr(materials_mod, "bpy", SimpleNamespace())

    res = MaterialOptimizer.consolidate_micro_materials(
        obj, area_crit=2.0, protect_semantic_materials=False, preserve_slot_indexing=True
    )
    assert res == {"consolidated_slots": 0, "faces_reassigned": 0}
    assert polys[1].material_index == 1


def test_material_protection_token_boundaries_and_tags():
    mat_panel = DummyMaterial("FlightDeck_Panel")
    mat_highlight = DummyMaterial("Trim_Highlight")
    assert MaterialOptimizer.is_material_protected(mat_panel) is False
    assert MaterialOptimizer.is_material_protected(mat_highlight) is False

    mat_tag = MagicMock(use_nodes=False, node_tree=None)
    mat_tag.name = "PlainPanel"
    mat_tag.get.side_effect = lambda key, default=None: True if key == "_omnimesh_decal" else default
    assert MaterialOptimizer.is_material_protected(mat_tag) is True

    mat_msfs = MagicMock(use_nodes=False, node_tree=None)
    mat_msfs.name = "CockpitMat"
    mat_msfs.get.side_effect = lambda key, default=None: 4 if key == "msfs_material_type" else default
    assert MaterialOptimizer.is_material_protected(mat_msfs) is True


def test_headless_slot_compactor_cow_noop_and_blender53_empty_slot():
    from types import SimpleNamespace

    # Shared CoW mesh with 0 structural changes must NOT trigger duplicate/copy
    mat = DummyMaterial("Single")
    mesh = SimpleNamespace(
        polygons=[DummyPolygon(0, 5.0)],
        materials=[mat],
        users=2,
        copy=MagicMock(side_effect=AssertionError("CoW copy should not fire on no-op")),
    )
    obj = SimpleNamespace(type="MESH", data=mesh, material_slots=[DummyMaterialSlot(mat)], matrix_world=None)
    assert HeadlessSlotCompactor.compact_slots(obj) == {"slots_removed": 0, "faces_remapped": 0}  # type: ignore[arg-type]

    # Blender 5.3 phantom empty slot [None] with len(mesh.materials) == 0 is a no-op
    empty_mesh = SimpleNamespace(polygons=[DummyPolygon(0, 5.0)], materials=[], users=1)
    obj_empty = SimpleNamespace(
        type="MESH", data=empty_mesh, material_slots=[DummyMaterialSlot(None)], matrix_world=None
    )
    assert HeadlessSlotCompactor.compact_slots(obj_empty) == {"slots_removed": 0, "faces_remapped": 0}  # type: ignore[arg-type]
