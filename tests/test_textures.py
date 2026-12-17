"""
Unit tests for OmniMesh PBR Texture Channel Packer, Thread Safety & Normal Map Converter.
"""

from __future__ import annotations
from typing import TYPE_CHECKING as _TC, Any as _Any

if _TC:
    _MockBase: type[_Any] = object
else:
    _MockBase = object

import concurrent.futures
import os
import tempfile
from typing import Any, cast
import numpy as np
from PIL import Image
import pytest

from core.pbr_presets import PBRImportPresetManager
from core.shader_tracer import ShaderTracer
from core.textures import TextureChannelPacker, TexturePoolManager
from tests.conftest import MockBlendData


class DummySocket(_MockBase):
    def __init__(self, default_value: float | list[float], linked_node: object | None = None):
        self.default_value = default_value
        self.is_linked = linked_node is not None
        self.links = []
        if linked_node:

            class DummyLink:
                def __init__(self, node: object):
                    self.from_node = node

            self.links = [DummyLink(linked_node)]


class DummyTexImageNode(_MockBase):
    def __init__(self, image: object, name: str = "Image Texture"):
        self.type = "TEX_IMAGE"
        self.image = image
        self.name = name


class DummyRerouteNode(_MockBase):
    def __init__(self, target_node: object | None = None):
        self.type = "REROUTE"
        self.inputs = [DummySocket(0.0, linked_node=target_node)] if target_node else []


class DummyNormalMapNode(_MockBase):
    def __init__(self, tex_node: object):
        self.type = "NORMAL_MAP"
        self.inputs = {"Color": DummySocket([0.5, 0.5, 1.0, 1.0], linked_node=tex_node)}


class DummyBumpNode(_MockBase):
    def __init__(self, tex_node: object):
        self.type = "BUMP"
        self.inputs = {"Height": DummySocket(0.5, linked_node=tex_node)}


class DummyBSDFNode(_MockBase):
    def __init__(self, normal_node: object | None = None):
        self.type = "BSDF_PRINCIPLED"
        self.inputs = {
            "Base Color": DummySocket([0.8, 0.2, 0.2, 1.0]),
            "Metallic": DummySocket(0.75),
            "Roughness": DummySocket(0.25),
            "Ambient Occlusion": DummySocket(1.0),
            "Normal": DummySocket([0.0, 0.0, 0.0], linked_node=normal_node),
        }


class DummyNodeTree(_MockBase):
    def __init__(self, nodes: list[object] | None = None, normal_node: object | None = None):
        if nodes is not None:
            self.nodes = nodes
        else:
            self.nodes = [DummyBSDFNode(normal_node)]


class DummyMaterial(_MockBase):
    def __init__(self, normal_node: object | None = None, nodes: list[object] | None = None, use_nodes: bool = True):
        self.name = "M_TestPBR"
        self.use_nodes = use_nodes
        self.node_tree = DummyNodeTree(nodes=nodes, normal_node=normal_node) if use_nodes else None


class DummyImage(_MockBase):
    def __init__(self, size: tuple[int, int] = (64, 64), name: str = "T_Texture", fill_val: float = 0.5):
        self.size = size
        self.name = name
        self.colorspace_settings = None
        floats = np.full(size[0] * size[1] * 4, fill_val, dtype=np.float32)
        self._pixels = floats

    @property
    def pixels(self):
        class PixelsWrapper:
            def __init__(self, data):
                self.data = data

            def foreach_get(self, dest):
                np.copyto(dest, self.data)

        return PixelsWrapper(self._pixels)


def test_extract_socket_data_fallback():
    mat = DummyMaterial()
    roughness_arr = TextureChannelPacker.extract_socket_data(mat, "Roughness", (64, 64), default_val=0.5)
    assert roughness_arr.shape == (64, 64)
    assert roughness_arr.dtype == np.uint8
    assert np.allclose(roughness_arr, 64, atol=1)

    metal_arr = TextureChannelPacker.extract_socket_data(mat, "Metallic", (64, 64), default_val=0.0)
    assert np.allclose(metal_arr, 191, atol=1)


def test_extract_socket_data_nan_inf_guards():
    # Socket with NaN default value should not crash with int conversion error
    bsdf = DummyBSDFNode()
    bsdf.inputs["Roughness"] = DummySocket(float("nan"))
    mat = DummyMaterial(nodes=[bsdf])

    arr = TextureChannelPacker.extract_socket_data(mat, "Roughness", (32, 32), default_val=0.5)
    assert arr.shape == (32, 32)
    assert np.allclose(arr, 127, atol=1)  # Falls back to default_val (0.5)


def test_extract_socket_data_unlinked_ao_node_search():
    # Principled BSDF does not have "Ambient Occlusion" socket, but an unlinked AO texture node is in the tree
    bsdf = DummyBSDFNode()
    del bsdf.inputs["Ambient Occlusion"]
    ao_img = DummyImage(size=(32, 32), name="T_Character_AO", fill_val=0.8)
    ao_node = DummyTexImageNode(ao_img, name="AO Texture")
    mat = DummyMaterial(nodes=[bsdf, ao_node])

    ao_arr = TextureChannelPacker.extract_socket_data(mat, "Ambient Occlusion", (32, 32), default_val=1.0)
    assert np.allclose(ao_arr, int(0.8 * 255), atol=1)


def test_get_material_normal_image_reroute_and_bump():
    dummy_img = object()
    tex_node = DummyTexImageNode(dummy_img)

    # Direct normal map
    norm_node = DummyNormalMapNode(tex_node)
    mat1 = DummyMaterial(normal_node=norm_node)
    assert TextureChannelPacker.get_material_normal_image(mat1) is dummy_img

    # Normal map through REROUTE node
    reroute_node = DummyRerouteNode(norm_node)
    mat2 = DummyMaterial(normal_node=reroute_node)
    assert TextureChannelPacker.get_material_normal_image(mat2) is dummy_img

    # Bump node
    bump_node = DummyBumpNode(tex_node)
    mat3 = DummyMaterial(normal_node=bump_node)
    assert TextureChannelPacker.get_material_normal_image(mat3) is dummy_img

    # No nodes or None
    assert TextureChannelPacker.get_material_normal_image(None) is None
    assert TextureChannelPacker.get_material_normal_image(DummyMaterial(use_nodes=False)) is None


def test_reroute_cycle_protection():
    # Create cyclic reroutes A -> B -> A
    reroute_a = DummyRerouteNode(None)
    reroute_b = DummyRerouteNode(reroute_a)
    reroute_a.inputs = [DummySocket(0.0, linked_node=reroute_b)]

    mat_cycle = DummyMaterial(normal_node=reroute_a)
    # Should safely break cycle and return None without hanging in infinite loop
    assert TextureChannelPacker.get_material_normal_image(mat_cycle) is None


def test_pack_orm_ue5():
    from tests.conftest import MockBlendData

    mat = DummyMaterial()
    preset = {
        "maps": [
            {
                "id": "orm",
                "export_suffix": "_ORM",
                "channels": {
                    "r": {"target": "Ambient Occlusion", "default": 1.0},
                    "g": {"target": "Roughness", "default": 0.5},
                    "b": {"target": "Metallic", "default": 0.0},
                },
            }
        ]
    }
    with tempfile.TemporaryDirectory() as tmpdir:
        futs = TextureChannelPacker.pack_material_preset(
            mat, preset, tmpdir, asset_name="T_Test", target_size=(128, 128), blend_data=MockBlendData()
        )
        assert all(TexturePoolManager.wait_all(futs, timeout=10.0))
        out_path = os.path.join(tmpdir, "T_Test_M_TestPBR_ORM.png")
        assert os.path.exists(out_path)

        with Image.open(out_path) as img:
            assert img.size == (128, 128)
            assert img.mode == "RGBA"
            arr = np.asarray(img)
            assert np.all(arr[:, :, 0] == 255)
            assert np.allclose(arr[:, :, 1], 64, atol=1)
            assert np.allclose(arr[:, :, 2], 191, atol=1)
            assert np.all(arr[:, :, 3] == 255)


def test_pack_maskmap_unity_smoothness():
    from tests.conftest import MockBlendData

    mat = DummyMaterial()
    preset = {
        "maps": [
            {
                "id": "maskmap",
                "export_suffix": "_MaskMap",
                "channels": {
                    "r": {"target": "Metallic", "default": 0.0},
                    "g": {"target": "Ambient Occlusion", "default": 1.0},
                    "b": {"target": "Detail Mask", "default": 0.0},
                    "a": {"target": "Roughness", "invert": True, "default": 0.5},
                },
            }
        ]
    }
    with tempfile.TemporaryDirectory() as tmpdir:
        futs = TextureChannelPacker.pack_material_preset(
            mat, preset, tmpdir, asset_name="T_Test", target_size=(64, 64), blend_data=MockBlendData()
        )
        assert all(TexturePoolManager.wait_all(futs, timeout=10.0))
        out_path = os.path.join(tmpdir, "T_Test_M_TestPBR_MaskMap.png")
        with Image.open(out_path) as img:
            arr = np.asarray(img)
            assert np.allclose(arr[:, :, 0], 191, atol=1)
            assert np.all(arr[:, :, 1] == 255)
            assert np.all(arr[:, :, 2] == 0)
            assert np.allclose(arr[:, :, 3], 191, atol=1)


def test_pack_comp_msfs():
    from tests.conftest import MockBlendData

    mat = DummyMaterial()
    preset = PBRImportPresetManager.get_preset("msfs_2024_comp")
    assert preset is not None
    comp_map = next(m for m in preset["maps"] if m["id"] == "comp")  # type: ignore[index]
    with tempfile.TemporaryDirectory() as tmpdir:
        futs = TextureChannelPacker.pack_material_preset(
            mat, {"maps": [comp_map]}, tmpdir, asset_name="T_Test", target_size=(64, 64), blend_data=MockBlendData()
        )
        assert all(TexturePoolManager.wait_all(futs, timeout=10.0))
        out_path_msfs = os.path.join(tmpdir, "T_Test_M_TestPBR_COMP.png")
        with Image.open(out_path_msfs) as img1:
            arr1 = np.asarray(img1)
            assert np.all(arr1[:, :, 0] == 255)
            assert np.allclose(arr1[:, :, 1], 64, atol=1)
            assert np.allclose(arr1[:, :, 2], 191, atol=1)


def test_convert_normal_directx():
    class DummyNormalImage(_MockBase):
        def __init__(self):
            self.size = (64, 64)
            self.name = "T_Normal"
            self.colorspace_settings = None
            floats = np.zeros(64 * 64 * 4, dtype=np.float32)
            floats[0::4] = 0.5
            floats[1::4] = 0.75
            floats[2::4] = 1.0
            floats[3::4] = 1.0
            self._pixels = floats

        @property
        def pixels(self):
            class PixelsWrapper:
                def __init__(self, data):
                    self.data = data

                def foreach_get(self, dest):
                    np.copyto(dest, self.data)

            return PixelsWrapper(self._pixels)

    src_img = DummyNormalImage()
    mat = DummyMaterial(normal_node=DummyTexImageNode(src_img))
    dx_preset = {
        "maps": [
            {
                "id": "normal",
                "export_suffix": "_NormalDX",
                "normal_format": "DIRECTX",
                "channels": {"rgb": {"target": "Normal"}, "a": {"target": "Alpha", "default": 1.0}},
            }
        ]
    }
    from tests.conftest import MockBlendData

    with tempfile.TemporaryDirectory() as tmpdir:
        futs = TextureChannelPacker.pack_material_preset(
            mat, dx_preset, tmpdir, asset_name="T", target_size=(64, 64), blend_data=MockBlendData()
        )
        assert all(TexturePoolManager.wait_all(futs, timeout=10.0))
        out_path = os.path.join(tmpdir, "T_M_TestPBR_NormalDX.png")
        with Image.open(out_path) as img:
            arr = np.asarray(img)
            assert np.allclose(arr[:, :, 0], 128, atol=1)
            assert np.allclose(arr[:, :, 1], 64, atol=1)
            assert np.all(arr[:, :, 2] == 255)
            assert np.all(arr[:, :, 3] == 255)


def test_convert_normal_directx_nan_inf_sanitization():
    class CorruptNormalImage(_MockBase):
        def __init__(self):
            self.size = (32, 32)
            self.name = "T_Corrupt_Normal"
            self.colorspace_settings = None
            floats = np.zeros(32 * 32 * 4, dtype=np.float32)
            floats[0::4] = float("nan")
            floats[1::4] = float("inf")
            floats[2::4] = float("-inf")
            floats[3::4] = float("nan")
            self._pixels = floats

        @property
        def pixels(self):
            class PixelsWrapper:
                def __init__(self, data):
                    self.data = data

                def foreach_get(self, dest):
                    np.copyto(dest, self.data)

            return PixelsWrapper(self._pixels)

    src_img = CorruptNormalImage()
    mat = DummyMaterial(normal_node=DummyTexImageNode(src_img))
    dx_preset = {
        "maps": [
            {
                "id": "normal",
                "export_suffix": "_NormalSanitized",
                "normal_format": "DIRECTX",
                "channels": {"rgb": {"target": "Normal"}},
            }
        ]
    }
    from tests.conftest import MockBlendData

    with tempfile.TemporaryDirectory() as tmpdir:
        futs = TextureChannelPacker.pack_material_preset(
            mat, dx_preset, tmpdir, asset_name="T", target_size=(32, 32), blend_data=MockBlendData()
        )
        assert all(TexturePoolManager.wait_all(futs, timeout=10.0))
        out_path = os.path.join(tmpdir, "T_M_TestPBR_NormalSanitized.png")
        with Image.open(out_path) as img:
            arr = np.asarray(img)
            assert np.allclose(arr[:, :, 0], 128, atol=1)
            assert np.allclose(arr[:, :, 1], 0, atol=1)
            assert np.all(arr[:, :, 2] == 0)


def test_texture_pool_manager_worker_exception_handling():
    # Future that raises an exception
    f_err: concurrent.futures.Future[bool] = concurrent.futures.Future()
    f_err.set_exception(IOError("Simulated disk error"))

    # Future that succeeds
    f_ok: concurrent.futures.Future[bool] = concurrent.futures.Future()
    f_ok.set_result(True)

    results = TexturePoolManager.wait_all([f_err, f_ok], timeout=5.0)
    assert len(results) == 2
    assert results[0] is False  # Handled without throwing unhandled exception
    assert results[1] is True


def test_memory_compaction(monkeypatch):
    calls: list[int] = []
    monkeypatch.setattr("core.textures.TexturePoolManager.compact_memory", lambda: calls.append(1))
    TextureChannelPacker.compact_memory()
    assert calls == [1]


def test_texture_pool_manager_submit_and_wait_all():
    with tempfile.TemporaryDirectory() as tmpdir:
        arr1 = np.full((32, 32, 4), 128, dtype=np.uint8)
        arr2 = np.full((32, 32, 4), 255, dtype=np.uint8)
        p1 = os.path.join(tmpdir, "pool_test1.png")
        p2 = os.path.join(tmpdir, "pool_test2.png")

        f1 = TexturePoolManager.submit_save(arr1, p1)
        f2 = TexturePoolManager.submit_save(arr2, p2)

        results = TexturePoolManager.wait_all([f1, f2], timeout=10.0)
        assert len(results) == 2
        assert all(results)
        assert os.path.exists(p1)
        assert os.path.exists(p2)


def test_texture_pool_manager_wait_empty():
    assert TexturePoolManager.wait_all([]) == []
    TexturePoolManager.shutdown()


def test_pack_material_preset_ue5():
    preset = PBRImportPresetManager.get_preset("unreal_engine_5")
    mat = DummyMaterial()
    with tempfile.TemporaryDirectory() as tmpdir:
        futures = TextureChannelPacker.pack_material_preset(
            material=mat,
            preset=preset,
            export_dir=tmpdir,
            asset_name="SM_Hero",
            target_size=(64, 64),
            bit_depth=8,
            strategy="CONVERT_PNG",
            naming_pattern="{asset}_{material}{suffix}",
            blend_data=MockBlendData(),
        )
        assert len(futures) > 0
        results = TexturePoolManager.wait_all(futures, timeout=10.0)
        assert all(results)

        orm_file = os.path.join(tmpdir, "SM_Hero_M_TestPBR_ORM.png")
        assert os.path.exists(orm_file)
        with Image.open(orm_file) as img:
            arr = np.asarray(img)
            assert np.allclose(arr[:, :, 0], 255, atol=1)
            assert np.allclose(arr[:, :, 1], 64, atol=1)
            assert np.allclose(arr[:, :, 2], 191, atol=1)


def test_pack_material_preset_16bit():
    preset = PBRImportPresetManager.get_preset("unreal_engine_5")
    mat = DummyMaterial()
    with tempfile.TemporaryDirectory() as tmpdir:
        futures = TextureChannelPacker.pack_material_preset(
            material=mat,
            preset=preset,
            export_dir=tmpdir,
            asset_name="SM_Prop",
            target_size=(32, 32),
            bit_depth=16,
            strategy="CONVERT_PNG",
            naming_pattern="{material}{suffix}",
            blend_data=MockBlendData(),
        )
        assert len(futures) > 0
        results = TexturePoolManager.wait_all(futures, timeout=10.0)
        assert all(results)

        orm_file = os.path.join(tmpdir, "M_TestPBR_ORM.png")
        assert os.path.exists(orm_file)
        with open(orm_file, "rb") as f:
            header = f.read(30)
            assert header[24] == 16


def test_pack_material_preset_passthrough():
    preset = PBRImportPresetManager.get_preset("standard_pbr_split")
    mat = DummyMaterial()
    with tempfile.TemporaryDirectory() as tmpdir:
        futures = TextureChannelPacker.pack_material_preset(
            material=mat,
            preset=preset,
            export_dir=tmpdir,
            asset_name="SM_Hero",
            target_size=(32, 32),
            bit_depth=8,
            strategy="PASSTHROUGH",
            blend_data=MockBlendData(),
        )
        assert len(futures) > 0
        results = TexturePoolManager.wait_all(futures, timeout=10.0)
        assert all(results)


def test_trace_upstream_channel_decouple_ao():
    # Build node graph with ShaderNodeMix (MULTIPLY): Socket A = BaseColor image, Socket B = AO image
    base_img = DummyImage(size=(32, 32), name="T_Character_BaseColor", fill_val=0.9)
    base_tex_node = DummyTexImageNode(base_img, name="BaseColor Node")

    ao_img = DummyImage(size=(32, 32), name="T_Character_AO", fill_val=0.4)
    ao_tex_node = DummyTexImageNode(ao_img, name="AO Node")

    class DummyMixNode:
        def __init__(self, node_a: object, node_b: object):
            self.type = "MIX"
            self.blend_type = "MULTIPLY"
            self.inputs = {
                "A": DummySocket([0.0, 0.0, 0.0, 1.0], linked_node=node_a),
                "B": DummySocket(1.0, linked_node=node_b),
            }

    mix_node = DummyMixNode(base_tex_node, ao_tex_node)
    bsdf = DummyBSDFNode()
    bsdf.inputs["Base Color"] = DummySocket([0.0, 0.0, 0.0, 1.0], linked_node=mix_node)
    mat = DummyMaterial(nodes=[bsdf, mix_node, base_tex_node, ao_tex_node])

    # Tracing Base Color must extract clean BaseColor node, bypassing the AO multiply
    img_bc, ch_bc, inv_bc, _ = TextureChannelPacker.trace_upstream_channel(mat, "Base Color")
    assert img_bc is base_img

    # Tracing Ambient Occlusion must extract the AO image from Socket B of the mix node
    img_ao, ch_ao, inv_ao, _ = TextureChannelPacker.trace_upstream_channel(mat, "Ambient Occlusion")
    assert img_ao is ao_img


def test_bake_material_socket_graceful_fallback():
    mat = DummyMaterial()
    result = TextureChannelPacker.bake_material_socket(mat, "Roughness", (32, 32), blend_data=MockBlendData())
    assert result is None


def test_is_procedural_socket():
    # Socket linked to a TexImage node -> NOT procedural
    img = DummyImage(size=(32, 32), name="T_Noise_Map")
    tex_node = DummyTexImageNode(img)
    bsdf = DummyBSDFNode()
    bsdf.inputs["Roughness"] = DummySocket(0.5, linked_node=tex_node)
    mat = DummyMaterial(nodes=[bsdf, tex_node])
    assert TextureChannelPacker.is_procedural_socket(mat, "Roughness") is False

    # Socket linked to non-image node (e.g. ColorRamp or Math) -> IS procedural
    class DummyColorRampNode:
        def __init__(self):
            self.type = "VALTORGB"
            self.inputs = []

    ramp = DummyColorRampNode()
    bsdf2 = DummyBSDFNode()
    bsdf2.inputs["Roughness"] = DummySocket(0.5, linked_node=ramp)
    mat2 = DummyMaterial(nodes=[bsdf2, ramp])
    assert TextureChannelPacker.is_procedural_socket(mat2, "Roughness") is True

    # Unlinked socket -> NOT procedural
    bsdf3 = DummyBSDFNode()
    mat3 = DummyMaterial(nodes=[bsdf3])
    assert TextureChannelPacker.is_procedural_socket(mat3, "Roughness") is False


def test_pack_material_preset_dominant_resolution():
    """Verify channels with mismatched resolutions adopt the dominant maximum resolution."""
    # AO image is 64x64, Roughness image is 128x128
    ao_img = DummyImage(size=(64, 64), name="T_AO", fill_val=1.0)
    ao_node = DummyTexImageNode(ao_img)
    rough_img = DummyImage(size=(128, 128), name="T_Roughness", fill_val=0.5)
    rough_node = DummyTexImageNode(rough_img)

    bsdf = DummyBSDFNode()
    bsdf.inputs["Ambient Occlusion"] = DummySocket(1.0, linked_node=ao_node)
    bsdf.inputs["Roughness"] = DummySocket(0.5, linked_node=rough_node)
    mat = DummyMaterial(nodes=[bsdf, ao_node, rough_node])

    preset = {
        "id": "test_dominant",
        "name": "Dominant Res Preset",
        "maps": [
            {
                "id": "orm",
                "export": True,
                "export_suffix": "_ORM",
                "channels": {
                    "r": {"target": "Ambient Occlusion", "invert": False},
                    "g": {"target": "Roughness", "invert": False},
                    "b": {"target": "Metallic", "default": 0.0},
                },
            }
        ],
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        futures = TextureChannelPacker.pack_material_preset(
            material=mat,
            preset=preset,
            export_dir=tmpdir,
            asset_name="SM_Dominant",
            target_size=(32, 32),
            strategy="SMART_AUTO",
            blend_data=MockBlendData(),
        )
        assert len(futures) > 0
        results = TexturePoolManager.wait_all(futures, timeout=10.0)
        assert all(results)

        orm_file = os.path.join(tmpdir, "SM_Dominant_M_TestPBR_ORM.png")
        assert os.path.exists(orm_file)
        with Image.open(orm_file) as img:
            # Dominant resolution rule: must match maximum linked texture size (128x128)
            assert img.size == (128, 128)


def test_texture_pool_lifecycle():
    """Verify TexturePoolManager singleton lifecycle and shutdown."""
    executor = TexturePoolManager.get_executor()
    assert executor is not None
    executor2 = TexturePoolManager.get_executor()
    assert executor is executor2

    # Shutdown clears executor
    TexturePoolManager.shutdown()
    assert TexturePoolManager._executor is None

    # Clean re-initialization
    new_exec = TexturePoolManager.get_executor()
    assert new_exec is not None
    TexturePoolManager.shutdown()


def test_texture_pool_high_throughput_and_stress():
    """Verify TexturePoolManager handles high-concurrency tasks without deadlocks or thread pool leakage."""
    TexturePoolManager.shutdown()

    def dummy_task(val: int) -> bool:
        return True

    executor = TexturePoolManager.get_executor()
    futures = [executor.submit(dummy_task, i) for i in range(50)]
    assert len(futures) == 50
    results = TexturePoolManager.wait_all(futures, timeout=10.0)
    assert len(results) == 50
    assert all(results)
    TexturePoolManager.shutdown()


def test_shader_tracer_methods():
    """Verify ShaderTracer methods handle None/empty materials defensively."""
    assert ShaderTracer.get_material_normal_image(None) is None
    assert ShaderTracer.is_procedural_socket(None, "Base Color") is False
    assert ShaderTracer.trace_upstream_channel(None, "Base Color") == (None, 0, False, None)


def test_shader_tracer_bake_socket_di_without_bpy_data():
    """Verify bake_material_socket safely fails closed when images container is absent."""
    from unittest.mock import MagicMock

    mat = MagicMock(use_nodes=True, node_tree=MagicMock())
    assert ShaderTracer.bake_material_socket(mat, "Base Color", (32, 32), blend_data=MockBlendData()) is None


def test_packer_vertical_flip_normal16_and_security_guards():
    from unittest.mock import MagicMock
    from core.exceptions import DependencyInjectionError
    from core.textures import _SRGB_TARGETS

    with pytest.raises(DependencyInjectionError):
        TextureChannelPacker.pack_material_preset(MagicMock(), {"maps": []}, "out", blend_data=cast(Any, None))

    # "Emission Color" must trigger sRGB OETF
    assert "emission color" in _SRGB_TARGETS

    # Non-symmetric bottom-up source image -> top row in packed PNG must equal Blender's top row!
    # Row 0 (bottom) = 0.0 (black), Row 1 (top) = 1.0 (white)
    mat = DummyMaterial()
    top_bot_img = MagicMock()
    top_bot_img.size = (2, 2)
    top_bot_img.name = "Grad.png"
    top_bot_img.colorspace_settings = None
    buf = np.zeros(16, dtype=np.float32)
    buf[8:] = 1.0  # row 1 (Blender top) = white, row 0 (Blender bottom) = black
    top_bot_img.pixels.foreach_get = lambda dest: np.copyto(dest, buf)
    assert mat.node_tree is not None
    cast(Any, mat.node_tree.nodes[0]).inputs["Base Color"] = DummySocket(
        [1.0, 1.0, 1.0, 1.0], linked_node=DummyTexImageNode(top_bot_img)
    )

    preset = {"maps": [{"id": "albedo", "export_suffix": "_BC", "channels": {"rgb": {"target": "Base Color"}}}]}
    with tempfile.TemporaryDirectory() as tmpdir:
        futs = TextureChannelPacker.pack_material_preset(
            mat, preset, tmpdir, asset_name="Grad", target_size=(2, 2), blend_data=MockBlendData()
        )
        assert all(TexturePoolManager.wait_all(futs, timeout=10.0))
        with Image.open(os.path.join(tmpdir, "Grad_M_TestPBR_BC.png")) as im_out:
            arr_out = np.asarray(im_out)
            assert int(arr_out[0, 0, 0]) == 255  # top row of PNG is white
            assert int(arr_out[1, 0, 0]) == 0  # bottom row of PNG is black

        # 16-bit normal fallback uses 32768 / 65535 (not 128 / 255)
        n16 = TextureChannelPacker._assemble_normal_map(
            mat, {"rgb": {"target": "Normal"}}, (2, 2), "NONE", 16, 65535, np.uint16
        )
        assert tuple(n16[0, 0]) == (32768, 32768, 65535)
