"""
Unit tests for OmniMesh Automated PBR Texture Importer & Multi-Channel Shader Graph Builder.
"""

from __future__ import annotations

import os
import tempfile
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock

if TYPE_CHECKING:
    _MockBase: type[Any] = object
else:
    _MockBase = object

from core.exceptions import DependencyInjectionError
from core.pbr_importer import (
    BatchMaterialSlotMatcher,
    OCIOColorSpaceResolver,
    PBRSemanticClassifier,
    ShaderGraphBuilder,
)
from core.pbr_presets import PBRImportPresetManager


def test_pbr_semantic_classifier_tokens():
    # Base Color / Albedo
    assert PBRSemanticClassifier.classify("T_Wood_BaseColor.png") == "BASE_COLOR"
    assert PBRSemanticClassifier.classify("T_Wood_Albedo.png") == "BASE_COLOR"
    assert PBRSemanticClassifier.classify("T_Wood_diffuse.jpg") == "BASE_COLOR"
    assert PBRSemanticClassifier.classify("T_Wood_col.tga") == "BASE_COLOR"

    # Strict token isolation: Gun.png should NOT match normal or albedo by accident
    assert PBRSemanticClassifier.classify("Gun.png") is None
    assert PBRSemanticClassifier.classify("Head.png") is None
    assert PBRSemanticClassifier.classify("Door.png") is None

    # Normal maps
    assert PBRSemanticClassifier.classify("T_Brick_Normal.png") == "NORMAL_DIRECTX"  # default UE5 normal
    assert PBRSemanticClassifier.classify("T_Brick_Normal_DX.png") == "NORMAL_DIRECTX"

    # Roughness & Metallic
    assert PBRSemanticClassifier.classify("T_Metal_Roughness.png") == "ROUGHNESS_LOOSE"
    assert PBRSemanticClassifier.classify("T_Gold_Metallic.png") == "METALLIC_LOOSE"

    # Packed maps
    assert PBRSemanticClassifier.classify("T_Vehicle_ORM.png") == "PACKED_ORM"
    assert PBRSemanticClassifier.classify("T_Vehicle_arm.png") == "PACKED_ORM"


def test_udim_and_resolution_tag_stripping():
    # UDIM tiles
    assert PBRSemanticClassifier.classify("T_Character_BaseColor_1001.png") == "BASE_COLOR"
    assert PBRSemanticClassifier.classify("T_Character_Normal_1002.png") == "NORMAL_DIRECTX"
    assert PBRSemanticClassifier.classify("T_Character_Roughness_u1_v1.png") == "ROUGHNESS_LOOSE"

    # Resolution & LOD suffixes
    assert PBRSemanticClassifier.classify("T_Rock_BaseColor_4k.png") == "BASE_COLOR"
    assert PBRSemanticClassifier.classify("T_Rock_Normal_2048.png") == "NORMAL_DIRECTX"
    assert PBRSemanticClassifier.classify("T_Rock_Roughness_LOD0.png") == "ROUGHNESS_LOOSE"


def test_directx_precedence_over_generic_normal():
    ue5_preset = PBRImportPresetManager.get_preset("unreal_engine_5")
    res_dx = PBRSemanticClassifier.classify_with_preset("T_Wall_normal_dx.png", ue5_preset)
    assert res_dx is not None
    assert res_dx[0] == "normal"
    assert res_dx[1]["normal_format"] == "DIRECTX"

    res_norm = PBRSemanticClassifier.classify_with_preset("T_Wall_normal.png", ue5_preset)
    assert res_norm is not None
    assert res_norm[0] == "normal"


def test_classify_with_unity_hdrp_preset():
    unity_preset = PBRImportPresetManager.get_preset("unity_hdrp_maskmap")
    res_base = PBRSemanticClassifier.classify_with_preset("T_Hero_BaseMap.png", unity_preset)
    assert res_base is not None and res_base[0] == "base_map"

    res_mask = PBRSemanticClassifier.classify_with_preset("T_Hero_MaskMap.png", unity_preset)
    assert res_mask is not None and res_mask[0] == "mask_map"
    assert res_mask[1]["channels"]["a"]["invert"] is True  # Smoothness -> Roughness inversion

    res_norm = PBRSemanticClassifier.classify_with_preset("T_Hero_Normal_GL.png", unity_preset)
    assert res_norm is not None and res_norm[0] == "normal"
    assert res_norm[1]["normal_format"] == "OPENGL"


def test_classify_with_msfs_preset():
    msfs_preset = PBRImportPresetManager.get_preset("msfs_2024_comp")
    res_comp = PBRSemanticClassifier.classify_with_preset("A320_Fuselage_COMP.png", msfs_preset)
    assert res_comp is not None and res_comp[0] == "comp"


def test_batch_material_slot_matcher_longest_prefix():
    class DummySlot:
        def __init__(self, name: str):
            self.name = name

    class DummyObj(_MockBase):
        def __init__(self, slot_names: list[str]):
            self.material_slots = [DummySlot(n) for n in slot_names]

    with tempfile.TemporaryDirectory() as tmpdir:
        fnames = [
            "Mat_Hull_Interior_BaseColor.png",
            "Mat_Hull_Interior_Normal.png",
            "Mat_Hull_BaseColor.png",
            "Mat_Hull_Normal.png",
            "Mat_Hull_Roughness.png",
        ]
        for fn in fnames:
            with open(os.path.join(tmpdir, fn), "w") as f:
                f.write("dummy")

        obj = DummyObj(["Mat_Hull", "Mat_Hull_Interior"])
        matches = BatchMaterialSlotMatcher.match_directory_to_slots(obj, tmpdir)

        # Mat_Hull_Interior should get its specific textures
        assert "base_color" in matches["Mat_Hull_Interior"]
        assert "Mat_Hull_Interior_BaseColor.png" in matches["Mat_Hull_Interior"]["base_color"]

        # Mat_Hull should get its specific textures
        assert "base_color" in matches["Mat_Hull"]
        assert "Mat_Hull_BaseColor.png" in matches["Mat_Hull"]["base_color"]
        assert "roughness_loose" in matches["Mat_Hull"]


def test_batch_material_slot_matcher_single_slot_fallback():
    class DummySlot:
        def __init__(self, name: str):
            self.name = name

    class DummyObj(_MockBase):
        def __init__(self, slot_names: list[str]):
            self.material_slots = [DummySlot(n) for n in slot_names]

    with tempfile.TemporaryDirectory() as tmpdir:
        with open(os.path.join(tmpdir, "Albedo.png"), "w") as f:
            f.write("dummy")
        with open(os.path.join(tmpdir, "Normal.png"), "w") as f:
            f.write("dummy")

        obj = DummyObj(["Material_Main"])
        matches = BatchMaterialSlotMatcher.match_directory_to_slots(obj, tmpdir)

        assert "base_color" in matches["Material_Main"]
        assert "normal" in matches["Material_Main"]


def test_ocio_colorspace_resolver_safe_mock():
    mock_img = MagicMock()
    mock_prop = MagicMock()
    mock_item1 = MagicMock()
    mock_item1.identifier = "Non-Color"
    mock_prop.enum_items = [mock_item1]
    mock_img.colorspace_settings.bl_rna.properties = {"name": mock_prop}

    OCIOColorSpaceResolver.apply_colorspace(mock_img, is_data=True)
    assert mock_img.colorspace_settings.name == "Non-Color"

    # Non-data texture
    mock_item2 = MagicMock()
    mock_item2.identifier = "sRGB"
    mock_prop.enum_items = [mock_item2]
    OCIOColorSpaceResolver.apply_colorspace(mock_img, is_data=False)
    assert mock_img.colorspace_settings.name == "sRGB"


def test_get_mix_rgba_socket_duplicate_names_guard():
    """Verify get_mix_rgba_socket avoids returning Float sockets with identical names 'A' / 'B'."""

    class DummySocket(_MockBase):
        def __init__(self, name: str, sock_type: str):
            self.name = name
            self.type = sock_type

    class DummyMixNode(_MockBase):
        def __init__(self):
            self.inputs = [
                DummySocket("Factor", "VALUE"),
                DummySocket("A", "VALUE"),  # Float socket A
                DummySocket("B", "VALUE"),  # Float socket B
                DummySocket("A", "VECTOR"),  # Vector socket A
                DummySocket("B", "VECTOR"),  # Vector socket B
                DummySocket("A", "RGBA"),  # Color RGBA socket A
                DummySocket("B", "RGBA"),  # Color RGBA socket B
            ]
            self.outputs = [
                DummySocket("Result", "VALUE"),
                DummySocket("Result", "VECTOR"),
                DummySocket("Result", "RGBA"),
            ]

    mix_node = DummyMixNode()
    sock_a = ShaderGraphBuilder.get_mix_rgba_socket(mix_node, "A", is_output=False)
    assert sock_a is not None
    assert sock_a.type == "RGBA"
    assert sock_a == mix_node.inputs[5]

    sock_b = ShaderGraphBuilder.get_mix_rgba_socket(mix_node, "B", is_output=False)
    assert sock_b is not None
    assert sock_b.type == "RGBA"
    assert sock_b == mix_node.inputs[6]

    res_out = ShaderGraphBuilder.get_mix_rgba_socket(mix_node, "Result", is_output=True)
    assert res_out is not None
    assert res_out.type == "RGBA"
    assert res_out == mix_node.outputs[2]


def test_shader_graph_builder_bsdf_socket_query():
    mock_bsdf = MagicMock()
    mock_sock = MagicMock()
    mock_bsdf.inputs = {"Base Color": mock_sock}

    # Query with alias fallback
    res = ShaderGraphBuilder.get_bsdf_socket(mock_bsdf, ["Albedo", "Base Color", "BaseColor"])
    assert res == mock_sock

    res_none = ShaderGraphBuilder.get_bsdf_socket(mock_bsdf, ["NonExistent"])
    assert res_none is None


def test_pbr_bsdf_v2_socket_resolution():
    """Verify ShaderGraphBuilder canonical BSDF socket alias resolution."""
    mock_bsdf = MagicMock()
    # Mock inputs dictionary simulating Blender 4.x / 5.x Principled BSDF v2
    v2_sockets = {
        "Base Color": MagicMock(name="Base Color"),
        "Specular IOR Level": MagicMock(name="Specular IOR Level"),
        "Transmission Weight": MagicMock(name="Transmission Weight"),
        "Coat Weight": MagicMock(name="Coat Weight"),
        "Sheen Weight": MagicMock(name="Sheen Weight"),
    }
    mock_bsdf.inputs = v2_sockets

    # Querying legacy targets should resolve to modern v2 sockets
    assert ShaderGraphBuilder.resolve_bsdf_socket(mock_bsdf, "Specular") == v2_sockets["Specular IOR Level"]
    assert ShaderGraphBuilder.resolve_bsdf_socket(mock_bsdf, "Transmission") == v2_sockets["Transmission Weight"]
    assert ShaderGraphBuilder.resolve_bsdf_socket(mock_bsdf, "Clearcoat") == v2_sockets["Coat Weight"]
    assert ShaderGraphBuilder.resolve_bsdf_socket(mock_bsdf, "Sheen") == v2_sockets["Sheen Weight"]
    assert ShaderGraphBuilder.resolve_bsdf_socket(mock_bsdf, "Base Color") == v2_sockets["Base Color"]


def test_resolve_texture_path_pure_di():
    from typing import Any, cast
    import pytest
    from tests.conftest import MockBlendData

    # Without blend_data, must fail fast with DependencyInjectionError
    with pytest.raises(DependencyInjectionError, match="blend_data"):
        ShaderGraphBuilder.resolve_texture_path("textures/albedo.png", mode="RELATIVE", blend_data=cast(Any, None))

    # Unsaved blend_data keeps absolute path rather than returning broken // relative
    unsaved_bdata = MockBlendData()
    unsaved_bdata.filepath = ""
    unsaved_res, unsaved_rel = ShaderGraphBuilder.resolve_texture_path(
        "C:/Project/textures/albedo.png", mode="RELATIVE", blend_data=unsaved_bdata
    )
    assert unsaved_rel is False
    assert unsaved_res.endswith("textures/albedo.png")

    # With blend_data and saved filepath
    bdata = MockBlendData()
    bdata.filepath = "C:/Project/Scene.blend"
    bdata.is_saved = True

    # Mode ABSOLUTE always returns absolute
    res_abs, is_abs_rel = ShaderGraphBuilder.resolve_texture_path(
        "C:/Project/textures/albedo.png", mode="ABSOLUTE", blend_data=bdata
    )
    assert is_abs_rel is False

    # Empty raw path
    empty_path, empty_rel = ShaderGraphBuilder.resolve_texture_path("", blend_data=bdata)
    assert empty_path == ""
    assert empty_rel is False


def test_build_pbr_graph_guards_and_di():
    from typing import Any, cast
    import pytest
    from tests.conftest import MockBlendData

    with pytest.raises(DependencyInjectionError, match="blend_data"):
        ShaderGraphBuilder.build_pbr_graph(MagicMock(), {}, blend_data=cast(Any, None))

    bdata = MockBlendData()
    assert ShaderGraphBuilder.build_pbr_graph(None, {}, blend_data=bdata) is False
    assert ShaderGraphBuilder.build_pbr_graph(MagicMock(), {}, blend_data=bdata) is False


def test_pbr_classifier_stacked_tags_empty_suffix_and_malformed_preset():
    """Verify multi-pass tag stripping, empty suffix protection, and malformed preset safety."""
    assert PBRSemanticClassifier.clean_stem(r"C:\Tex\T_Rock_BaseColor_4k_LOD0.png.dds") == "T_Rock_BaseColor"
    assert PBRSemanticClassifier.clean_stem("T_Wall_Normal_LOD0_1001.png") == "T_Wall_Normal"

    malformed = {
        "name": "Bad",
        "maps": [
            "not-a-dict",
            {"id": "empty_sfx", "suffixes": ["", "_", "...", 123]},
            {"id": "albedo", "suffixes": ["_Diff", "_BC"]},
        ],
    }
    assert PBRSemanticClassifier.classify_with_preset("unrelated_file.png", malformed) is None
    res = PBRSemanticClassifier.classify_with_preset("T_Crate_Diff_4k_LOD0.png.dds", malformed)
    assert res is not None and res[0] == "albedo"


def test_resolve_channel_route_winners_and_rgb_invert_and_scoped_purge(tmp_path):
    """Verify route arbitration, ShaderNodeInvert on RGB invert, and scoped orphan image purge."""
    from tests.conftest import MockBlendData

    preset = {
        "name": "Test",
        "maps": [
            {
                "id": "orm",
                "priority": 50,
                "color_space": "Non-Color",
                "channels": {"g": {"target": "Roughness", "invert": False}},
            },
            {
                "id": "rough",
                "priority": 100,
                "color_space": "Non-Color",
                "channels": {"r": {"target": "Roughness", "invert": False}},
            },
            {
                "id": "invalid_prio",
                "priority": None,
                "color_space": "Non-Color",
                "channels": {"r": {"target": ""}},
            },
        ],
    }
    winners = ShaderGraphBuilder._resolve_channel_route_winners(
        {"orm": "a_orm.png", "rough": "a_r.png", "invalid_prio": "bad.png"}, preset
    )
    assert winners["Roughness"]["map_id"] == "rough"
    assert "" not in winners

    # _resolve_source_socket: ch="rgb", invert=True must create ShaderNodeInvert; ch="a", invert=True with 3-ch -> None
    created_types: list[str] = []

    def _new_node(type: str):
        created_types.append(type)
        n = MagicMock()
        n.type = type
        socks = {"Color": MagicMock(), "Value": MagicMock()}
        n.inputs = MagicMock()
        n.inputs.get.side_effect = lambda k, d=None: socks.get(k, d)
        n.outputs = MagicMock()
        n.outputs.get.side_effect = lambda k, d=None: socks.get(k, d)
        return n

    fake_nodes = MagicMock()
    fake_nodes.new.side_effect = _new_node
    tex_node = MagicMock()
    tex_node.image = MagicMock(channels=3, name="NoAlpha")
    tex_node.location.y = 0
    rgb_sock = MagicMock()
    tex_node.outputs = {"Color": rgb_sock, "Alpha": MagicMock()}

    out_rgb = ShaderGraphBuilder._resolve_source_socket(tex_node, "rgb", True, fake_nodes, MagicMock(), {})
    assert out_rgb is not None
    assert "ShaderNodeInvert" in created_types
    assert ShaderGraphBuilder._resolve_source_socket(tex_node, "a", True, fake_nodes, MagicMock(), {}) is None

    # Scoped orphan image purge: unrelated 0-user image in blend_data.images is preserved
    bdata = MockBlendData()
    bdata.filepath = str(tmp_path / "scene.blend")
    unrelated_img = MagicMock(users=0, name="UnrelatedHeroImage")
    old_mat_img = MagicMock(users=0, name="OldMatImage")
    bdata.images = MagicMock()
    bdata.images.__iter__.return_value = [unrelated_img, old_mat_img]
    ShaderGraphBuilder._purge_material_orphan_images(bdata, {old_mat_img})
    bdata.images.remove.assert_called_once_with(old_mat_img)


def test_batch_matcher_deterministic_confinement_and_ocio_is_float(tmp_path):
    """Verify BatchMaterialSlotMatcher prefers non-aux, skips dirs named .png, and applies Linear OCIO."""

    class DummySlot:
        def __init__(self, name: str):
            self.name = name

    class DummyObj(_MockBase):
        def __init__(self, slot_names: list[str]):
            self.material_slots = [DummySlot(n) for n in slot_names]

    # Create a directory mischievously named like a texture + an aux preview vs primary texture
    (tmp_path / "Mat_Albedo.png").mkdir()
    (tmp_path / "Mat_BaseColor_preview.png").write_text("aux", encoding="utf-8")
    (tmp_path / "Mat_BaseColor.png").write_text("primary", encoding="utf-8")

    obj = DummyObj(["Mat"])
    matched = BatchMaterialSlotMatcher.match_directory_to_slots(obj, str(tmp_path))
    assert matched["Mat"]["base_color"].endswith("Mat_BaseColor.png")

    # Non-Protocol object raising AttributeError still works via try/except and resolves is_float=True
    class BrokenRnaSettings:
        def __init__(self) -> None:
            self.name = ""

        @property
        def bl_rna(self):
            raise AttributeError("no bl_rna")

    img = MagicMock()
    img.colorspace_settings = BrokenRnaSettings()
    OCIOColorSpaceResolver.apply_colorspace(img, is_data=False, is_float=True)
    assert img.colorspace_settings.name == "Linear Rec.709"
