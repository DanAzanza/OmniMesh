"""
Unit tests for pure-Python & Pillow-backed PNG encoder/decoder (`core/png_writer.py`).
"""

from __future__ import annotations

import os
import struct
import tempfile
from typing import Any, cast
import zlib

import numpy as np
from PIL import Image
import pytest

from core.png_writer import read_png_direct, write_png_direct


def test_save_array_to_disk_dimensions():
    with tempfile.TemporaryDirectory() as tmpdir:
        arr_2d = np.full((32, 32), 100, dtype=np.uint8)
        p_2d = os.path.join(tmpdir, "test_2d.png")
        assert write_png_direct(p_2d, arr_2d, bit_depth=8) is True
        with Image.open(p_2d) as img_2d:
            assert img_2d.mode == "L"

        arr_3d_1 = np.full((32, 32, 1), 150, dtype=np.uint8)
        p_3d_1 = os.path.join(tmpdir, "test_3d_1.png")
        assert write_png_direct(p_3d_1, arr_3d_1, bit_depth=8) is True
        with Image.open(p_3d_1) as img_3d_1:
            assert img_3d_1.mode == "L"

        arr_rgb = np.full((32, 32, 3), 200, dtype=np.uint8)
        p_rgb = os.path.join(tmpdir, "test_rgb.png")
        assert write_png_direct(p_rgb, arr_rgb, bit_depth=8) is True
        with Image.open(p_rgb) as img_rgb:
            assert img_rgb.mode == "RGB"

        arr_rgba = np.full((32, 32, 4), 255, dtype=np.uint8)
        p_rgba = os.path.join(tmpdir, "test_rgba.png")
        assert write_png_direct(p_rgba, arr_rgba, bit_depth=8) is True
        with Image.open(p_rgba) as img_rgba:
            assert img_rgba.mode == "RGBA"

        assert write_png_direct(p_rgba, cast(Any, None)) is False
        assert write_png_direct(p_rgba, np.empty((0, 0), dtype=np.uint8)) is False


def test_write_png_direct_8bit_and_16bit():
    with tempfile.TemporaryDirectory() as tmpdir:
        arr_8_rgb = np.full((32, 32, 3), 128, dtype=np.uint8)
        p_8_rgb = os.path.join(tmpdir, "test_8_rgb.png")
        assert write_png_direct(p_8_rgb, arr_8_rgb, bit_depth=8) is True
        assert os.path.exists(p_8_rgb)
        with Image.open(p_8_rgb) as img_read:
            assert img_read.size == (32, 32)
            assert img_read.mode == "RGB"

        arr_16_rgba = np.full((16, 16, 4), 32768, dtype=np.uint16)
        p_16_rgba = os.path.join(tmpdir, "test_16_rgba.png")
        assert write_png_direct(p_16_rgba, arr_16_rgba, bit_depth=16) is True
        assert os.path.exists(p_16_rgba)

        with open(p_16_rgba, "rb") as f:
            header = f.read(30)
            assert header[:8] == b"\x89PNG\r\n\x1a\n"
            assert header[24] == 16

        assert write_png_direct(os.path.join(tmpdir, "invalid.png"), cast(Any, None)) is False


def test_png_writer_crc_filters_and_dtype_boundaries():
    with tempfile.TemporaryDirectory() as tmpdir:
        # 1. Explicit bit_depth=8 downconverts uint16 -> uint8 accurately
        arr16 = np.full((4, 4, 3), 65535, dtype=np.uint16)
        p8 = os.path.join(tmpdir, "down8.png")
        assert write_png_direct(p8, arr16, bit_depth=8) is True
        decoded8 = read_png_direct(p8)
        assert decoded8.dtype == np.uint8 and np.all(decoded8 == 255)

        # 2. Invalid dtype / bit_depth / channel count raise ValueError
        with pytest.raises(ValueError):
            write_png_direct(p8, np.zeros((4, 4, 3), dtype=np.float32), bit_depth=8)
        with pytest.raises(ValueError):
            write_png_direct(p8, np.zeros((4, 4, 2), dtype=np.uint8), bit_depth=8)
        with pytest.raises(ValueError):
            write_png_direct(p8, np.zeros((4, 4), dtype=np.uint8), bit_depth=12)

        # 3. Palette mode='P' PNG decoded safely as RGBA under PIL
        pal_path = os.path.join(tmpdir, "pal.png")
        pal_img = Image.new("P", (4, 4), color=1)
        pal_img.putpalette([255, 0, 0, 0, 255, 0] + [0] * 762)
        pal_img.save(pal_path, format="PNG")
        pal_arr = read_png_direct(pal_path)
        assert pal_arr.shape == (4, 4, 4) and tuple(pal_arr[0, 0, :3]) == (0, 255, 0)

        # 4. CRC mismatch & corrupt zlib raise ValueError
        raw_blob = bytearray(open(p8, "rb").read())
        raw_blob[-5] ^= 0xFF
        bad_crc = os.path.join(tmpdir, "bad_crc.png")
        open(bad_crc, "wb").write(raw_blob)
        with pytest.raises(ValueError, match="CRC mismatch"):
            read_png_direct(bad_crc)

        # 5. 16-bit Up (filter=2) unfiltering roundtrip
        w, h = 4, 2
        row0 = struct.pack(">HHHH", 1000, 2000, 3000, 4000)
        row1 = struct.pack(">HHHH", 1000, 2000, 3000, 4000)
        filtered = b"\x00" + row0 + b"\x02" + bytes([0] * len(row1))
        ihdr = struct.pack(">IIBBBBB", w, h, 16, 0, 0, 0, 0)
        idat = zlib.compress(filtered)

        def _chunk(ct: bytes, d: bytes) -> bytes:
            return struct.pack(">I", len(d)) + ct + d + struct.pack(">I", zlib.crc32(ct + d) & 0xFFFFFFFF)

        p16_up = os.path.join(tmpdir, "flt16.png")
        open(p16_up, "wb").write(
            b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")
        )
        arr_flt16 = read_png_direct(p16_up)
        assert arr_flt16.dtype == np.uint16 and tuple(arr_flt16[1, :, 0]) == (1000, 2000, 3000, 4000)
