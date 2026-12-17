"""
Unit tests for GLTFAssemblyEngine dependency injection and utility methods.
"""

from __future__ import annotations

from typing import TYPE_CHECKING as _TC, Any as _Any

if _TC:
    _MockBase: type[_Any] = object
else:
    _MockBase = object

from typing import Any
from unittest.mock import MagicMock

from core.gltf_assembly import GLTFAssemblyEngine
from tests.conftest import MockBlendData


class DummyMaterialSlot(_MockBase):
    def __init__(self, material: Any = None) -> None:
        self.material = material


class DummyModifier(_MockBase):
    def __init__(self, mod_type: str = "ARMATURE", target: Any = None) -> None:
        self.type = mod_type
        self.object = target


class DummyObject(_MockBase):
    def __init__(
        self,
        name: str,
        obj_type: str = "MESH",
        material_slots: list[Any] | None = None,
        modifiers: list[Any] | None = None,
        data: Any = None,
        parent: Any = None,
    ) -> None:
        self.name = name
        self.type = obj_type
        self.material_slots = material_slots or []
        self.modifiers = modifiers or []
        self.data = data
        self.parent = parent


class DummyMaterial(_MockBase):
    def __init__(self, name: str, users: int = 1) -> None:
        self.name = name
        self.users = users


def test_deduplicate_materials_remaps_and_purges() -> None:
    bdata = MockBlendData()
    base_mat = DummyMaterial("Fuselage", users=2)
    bdata.materials.new("Fuselage")
    bdata.materials._items["Fuselage"] = base_mat

    dup_mat = DummyMaterial("Fuselage.001", users=0)
    bdata.materials.new("Fuselage.001")
    bdata.materials._items["Fuselage.001"] = dup_mat

    slot = DummyMaterialSlot(material=dup_mat)
    obj = DummyObject("Fuselage_Mesh", material_slots=[slot])

    remapped = GLTFAssemblyEngine.deduplicate_materials([obj], blend_data=bdata)

    assert remapped == 1
    assert slot.material == base_mat
    assert "Fuselage.001" not in bdata.materials


def test_deduplicate_materials_empty_or_none_bdata() -> None:
    from typing import Any, cast
    import pytest
    from core.exceptions import DependencyInjectionError

    # None blend_data must fail closed with DependencyInjectionError
    slot = DummyMaterialSlot(material=DummyMaterial("Fuselage.001"))
    obj = DummyObject("Mesh", material_slots=[slot])
    with pytest.raises(DependencyInjectionError, match="blend_data"):
        GLTFAssemblyEngine.deduplicate_materials([obj], blend_data=cast(Any, None))
    with pytest.raises(DependencyInjectionError, match="blend_data"):
        GLTFAssemblyEngine.deduplicate_materials([], blend_data=cast(Any, None))


def test_retarget_armatures_to_master() -> None:
    bdata = MockBlendData()

    master_arm_data = MagicMock(users=1)
    master_arm_data.name = "MasterRigData"
    master_arm = DummyObject("MasterRig", obj_type="ARMATURE", data=master_arm_data)
    bdata.objects._items["MasterRig"] = master_arm

    redundant_arm_data = MagicMock(users=0)
    redundant_arm_data.name = "LOD1RigData"
    redundant_arm = DummyObject("LOD1Rig", obj_type="ARMATURE", data=redundant_arm_data)
    bdata.objects._items["LOD1Rig"] = redundant_arm
    bdata.armatures._items["LOD1RigData"] = redundant_arm_data

    mod = DummyModifier(mod_type="ARMATURE", target=redundant_arm)
    lod1_mesh = DummyObject("LOD1_Mesh", modifiers=[mod])
    bdata.objects._items["LOD1_Mesh"] = lod1_mesh

    retargeted = GLTFAssemblyEngine.retarget_armatures_to_master(
        master_arm,
        [master_arm, lod1_mesh],
        blend_data=bdata,
    )

    assert retargeted == 1
    assert mod.object == master_arm
    assert "LOD1Rig" not in bdata.objects
    assert "LOD1RigData" not in bdata.armatures


def test_retarget_armatures_none_or_empty() -> None:
    from types import SimpleNamespace
    from typing import Any, cast
    from unittest.mock import patch
    import pytest
    from core import gltf_assembly
    from core.exceptions import DependencyInjectionError, ImportPipelineError

    with pytest.raises(DependencyInjectionError, match="blend_data"):
        GLTFAssemblyEngine.retarget_armatures_to_master(None, [], blend_data=cast(Any, None))
    obj = DummyObject("Mesh")
    assert GLTFAssemblyEngine.retarget_armatures_to_master(None, [obj], blend_data=MockBlendData()) == 0
    with pytest.raises(DependencyInjectionError, match="blend_data"):
        GLTFAssemblyEngine.import_gltf_into_collection(None, "model.gltf", None, blend_data=cast(Any, None))

    # Null-byte path fails fast with ImportPipelineError
    with pytest.raises(ImportPipelineError, match="null byte"):
        GLTFAssemblyEngine.import_gltf_into_collection(None, "bad\x00path.gltf", None, blend_data=MockBlendData())

    # 1. Deduplicate 4-digit suffix (.1000)
    bdata = MockBlendData()
    canon = DummyMaterial("Wing", users=2)
    dup4 = DummyMaterial("Wing.1000", users=0)
    bdata.materials._items["Wing"] = canon
    bdata.materials._items["Wing.1000"] = dup4
    slot = DummyMaterialSlot(material=dup4)
    assert GLTFAssemblyEngine.deduplicate_materials([DummyObject("M", material_slots=[slot])], blend_data=bdata) == 1
    assert slot.material is canon and "Wing.1000" not in bdata.materials

    # 2. 2-pass retarget handles mesh BEFORE redundant armature, preserves BONE parent, retargets constraints, skips already-master mods
    master = DummyObject("MasterRig", obj_type="ARMATURE")
    dup_rig = DummyObject("DupRig", obj_type="ARMATURE")
    bdata.objects._items["DupRig"] = dup_rig
    mod_changed = DummyModifier("ARMATURE", target=dup_rig)
    mod_unchanged = DummyModifier("ARMATURE", target=master)
    mpi_sentinel = MagicMock()
    mpi_sentinel.copy.return_value = "copied_mpi"
    bone_child = SimpleNamespace(
        name="Socket_Gear",
        type="EMPTY",
        parent=dup_rig,
        parent_type="BONE",
        parent_bone="GearBone",
        matrix_parent_inverse=mpi_sentinel,
        modifiers=[],
        constraints=[],
    )
    con_child = DummyObject("WingMesh", modifiers=[mod_changed, mod_unchanged], parent=dup_rig)
    con_child.constraints = [SimpleNamespace(type="CHILD_OF", target=dup_rig)]  # type: ignore[attr-defined]
    assert (
        GLTFAssemblyEngine.retarget_armatures_to_master(
            master,
            [con_child, bone_child, dup_rig],  # type: ignore[list-item]
            blend_data=bdata,
        )
        == 1
    )
    assert mod_changed.object is master
    assert bone_child.parent is master and bone_child.parent_type == "BONE" and bone_child.parent_bone == "GearBone"
    assert bone_child.matrix_parent_inverse == "copied_mpi"
    assert con_child.constraints[0].target is master  # type: ignore[attr-defined]
    assert "DupRig" not in bdata.objects

    # 3. bind_manifest_to_omnimesh handles unsorted LODs, sparse lod_mesh_map, and missing tier 0
    class _PropList(list):
        def add(self):
            item = SimpleNamespace(
                name="",
                lod_index=0,
                level_index=0,
                screen_size_pct=100.0,
                generated_obj=None,
                actual_tris=0,
                actual_triangles=0,
                state="PLANNED",
            )
            self.append(item)
            return item

    lod_tool = SimpleNamespace(
        export_base_name="",
        is_configured=False,
        lods=_PropList(),
        base_triangles=999,
        cull_screen_size_pct=0.0,
        active_lod_index=2,
    )
    ctx = SimpleNamespace(scene=SimpleNamespace(lod_tool=lod_tool))
    manifest = SimpleNamespace(
        asset_name="Jet",
        exterior_model=SimpleNamespace(lods=[SimpleNamespace(min_size=5.0), SimpleNamespace(min_size=40.0)]),
        models={},
    )
    sparse_m = SimpleNamespace(type="MESH", data=SimpleNamespace(polygons=[None] * 12, loops=[], loop_triangles=[]))
    with patch.object(gltf_assembly, "bpy", MagicMock()):
        gltf_assembly.bind_manifest_to_omnimesh(ctx, manifest, {2: [sparse_m]})  # type: ignore[arg-type]
    assert lod_tool.base_triangles == 0
    assert len(lod_tool.lods) == 3
    assert lod_tool.lods[0].screen_size_pct == 100.0 and lod_tool.lods[0].state == "PLANNED"
    assert lod_tool.lods[1].screen_size_pct == 40.0
    assert lod_tool.lods[2].actual_tris == 12 and lod_tool.lods[2].state == "BAKED"
