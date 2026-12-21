"""
Pure-Python, thread-safe atomic 8-bit and 16-bit PNG encoder & decoder.
Bypasses Pillow's limitation where PIL.Image.fromarray crashes on 16-bit RGB/RGBA uint16 arrays.
Completely thread-safe and avoids calling Blender's bpy C-API from worker threads.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
import struct
import sys
import tempfile
import zlib

import numpy as np

from .io_utils import DEFAULT_RETRY_DELAYS, _cleanup_temp_file, _replace_with_retry, atomic_write_bytes

try:
    from PIL import Image
except ImportError:
    Image = None

logger = logging.getLogger(__name__)

_MAX_PNG_PIXELS = 67_108_864  # 8192 x 8192 decompression-bomb ceiling
_CHANNELS_MAP = {0: 1, 2: 3, 4: 2, 6: 4}
_PIL_MODE_MAP = {0: "L", 2: "RGB", 6: "RGBA"}


def _prepare_png_save_array(arr: np.ndarray, bit_depth: int) -> tuple[np.ndarray, int, int, int, int, bool]:
    if bit_depth not in (8, 16):
        raise ValueError(f"Unsupported PNG bit_depth={bit_depth}; expected 8 or 16.")
    if arr.dtype not in (np.uint8, np.uint16):
        raise ValueError(f"Unsupported PNG array dtype={arr.dtype}; expected uint8 or uint16.")

    is_16 = bit_depth == 16
    if is_16 and arr.dtype == np.uint8:
        arr = arr.astype(np.uint16) * 257
    elif not is_16 and arr.dtype == np.uint16:
        arr = ((arr.astype(np.uint32) * 255 + 32767) // 65535).astype(np.uint8)

    if arr.ndim == 2:
        h, w = arr.shape
        return arr, w, h, 1, 0, is_16
    if arr.ndim == 3:
        h, w, channels = arr.shape
        if channels == 1:
            return arr.squeeze(axis=-1), w, h, 1, 0, is_16
        if channels == 3:
            return arr, w, h, 3, 2, is_16
        if channels == 4:
            return arr, w, h, 4, 6, is_16
        raise ValueError(f"Unsupported channel count for PNG: {channels}")
    raise ValueError(f"Unsupported array ndim for PNG: {arr.ndim}")


def _make_png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    length = struct.pack(">I", len(data))
    crc = struct.pack(">I", zlib.crc32(chunk_type + data) & 0xFFFFFFFF)
    return length + chunk_type + data + crc


def _encode_png_bytes(
    save_arr: np.ndarray, width: int, height: int, channels: int, color_type: int, is_16: bool
) -> bytes:
    contig = np.ascontiguousarray(save_arr)
    if is_16 and sys.byteorder == "little":
        contig = contig.byteswap()
    bytes_per_sample = 2 if is_16 else 1
    row_bytes = width * channels * bytes_per_sample

    rows = np.empty((height, 1 + row_bytes), dtype=np.uint8)
    rows[:, 0] = 0
    rows[:, 1:] = np.frombuffer(contig.tobytes(), dtype=np.uint8).reshape((height, row_bytes))

    actual_depth = 16 if is_16 else 8
    ihdr_data = struct.pack(">IIBBBBB", width, height, actual_depth, color_type, 0, 0, 0)
    idat_data = zlib.compress(rows.tobytes(), level=5)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _make_png_chunk(b"IHDR", ihdr_data)
        + _make_png_chunk(b"IDAT", idat_data)
        + _make_png_chunk(b"IEND", b"")
    )


def _save_pil_atomic(save_arr: np.ndarray, color_type: int, filepath: str) -> bool:
    if Image is None:
        return False
    dest = Path(filepath)
    dest.parent.mkdir(parents=True, exist_ok=True)
    pil_img = Image.fromarray(np.ascontiguousarray(save_arr), mode=_PIL_MODE_MAP[color_type])
    tmp_path: str | None = None
    saved = False
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=str(dest.parent), prefix="om_png_", suffix=".tmp", delete=False
        ) as handle:
            tmp_path = handle.name
        pil_img.save(tmp_path, format="PNG", compress_level=4)
        _replace_with_retry(tmp_path, dest, DEFAULT_RETRY_DELAYS)
        saved = True
    except OSError as exc:
        logger.error("Failed to write PNG via PIL to '%s': %s", filepath, exc)
        saved = False
    finally:
        if tmp_path is not None:
            _cleanup_temp_file(tmp_path)
    return saved


def write_png_direct(filepath: str, arr: np.ndarray, bit_depth: int = 8) -> bool:
    """Thread-safe atomic PNG encoder supporting 8-bit and 16-bit Grayscale, RGB, and RGBA."""
    if arr is None or not isinstance(arr, np.ndarray) or arr.size == 0 or not filepath:
        return False

    save_arr, width, height, channels, color_type, is_16 = _prepare_png_save_array(arr, bit_depth)
    if width <= 0 or height <= 0:
        return False

    if not is_16 and Image is not None:
        return _save_pil_atomic(save_arr, color_type, filepath)

    png_bytes = _encode_png_bytes(save_arr, width, height, channels, color_type, is_16)
    saved = False
    try:
        atomic_write_bytes(filepath, png_bytes, prefix="om_png_", create_parents=True)
        saved = True
    except OSError as exc:
        logger.error("Failed to write PNG to '%s': %s", filepath, exc)
        saved = False
    return saved


def _paeth_predictor(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Vectorized PNG Paeth predictor over matching integer arrays."""
    pa = np.abs(b - c)
    pb = np.abs(a - c)
    pc = np.abs(a + b - 2 * c)
    return np.where((pa <= pb) & (pa <= pc), a, np.where(pb <= pc, b, c))


def _unfilter_average_row(cur: np.ndarray, prev: np.ndarray, width: int, bpp: int, stride: int) -> np.ndarray:
    row_i = cur.astype(np.int32)
    prev_i = prev.astype(np.int32)
    out_row = np.zeros(stride, dtype=np.uint8)
    out_row[:bpp] = ((row_i[:bpp] + (prev_i[:bpp] >> 1)) & 0xFF).astype(np.uint8)
    for px in range(1, width):
        s = px * bpp
        e = s + bpp
        left = out_row[s - bpp : s].astype(np.int32)
        out_row[s:e] = ((row_i[s:e] + ((left + prev_i[s:e]) >> 1)) & 0xFF).astype(np.uint8)
    return out_row


def _unfilter_paeth_row(cur: np.ndarray, prev: np.ndarray, width: int, bpp: int, stride: int) -> np.ndarray:
    row_i = cur.astype(np.int32)
    prev_i = prev.astype(np.int32)
    out_row = np.zeros(stride, dtype=np.uint8)
    out_row[:bpp] = ((row_i[:bpp] + prev_i[:bpp]) & 0xFF).astype(np.uint8)
    for px in range(1, width):
        s = px * bpp
        e = s + bpp
        a = out_row[s - bpp : s].astype(np.int32)
        b = prev_i[s:e]
        c = prev_i[s - bpp : s]
        out_row[s:e] = ((row_i[s:e] + _paeth_predictor(a, b, c)) & 0xFF).astype(np.uint8)
    return out_row


def _unfilter_row(ftype: int, cur: np.ndarray, prev: np.ndarray, width: int, bpp: int, stride: int) -> np.ndarray:
    if ftype == 0:
        return cur.copy()
    if ftype == 1:
        return cur.reshape((width, bpp)).cumsum(axis=0, dtype=np.uint8).reshape(stride)
    if ftype == 2:
        return (cur.astype(np.uint16) + prev.astype(np.uint16)).astype(np.uint8)
    if ftype == 3:
        return _unfilter_average_row(cur, prev, width, bpp, stride)
    if ftype == 4:
        return _unfilter_paeth_row(cur, prev, width, bpp, stride)
    raise ValueError(f"Unsupported PNG filter type: {ftype}")


def _unfilter_png_scanlines(raw: bytes, width: int, height: int, channels: int, bit_depth: int) -> np.ndarray:
    """Decodes raw decompressed PNG scanlines (filters 0-4) into (H, W, C) array."""
    if bit_depth not in (8, 16):
        raise ValueError(f"Unsupported PNG bit_depth={bit_depth}")
    bytes_per_sample = bit_depth // 8
    bpp = channels * bytes_per_sample
    stride = width * bpp
    expected = height * (1 + stride)
    if len(raw) < expected:
        raise ValueError(f"Truncated PNG scanline stream: expected {expected} bytes, got {len(raw)}")

    rows = np.frombuffer(raw[:expected], dtype=np.uint8).reshape((height, 1 + stride))
    filter_types = rows[:, 0]
    scan_data = rows[:, 1:]

    if not np.any(filter_types):
        recon = np.ascontiguousarray(scan_data)
    else:
        recon = np.zeros((height, stride), dtype=np.uint8)
        prev = np.zeros(stride, dtype=np.uint8)
        for y in range(height):
            row_out = _unfilter_row(int(filter_types[y]), scan_data[y], prev, width, bpp, stride)
            recon[y] = row_out
            prev = row_out

    if bit_depth == 16:
        arr_16 = recon.view(">u2").astype(np.uint16).reshape((height, width, channels))
        return np.ascontiguousarray(arr_16)
    return np.ascontiguousarray(recon.reshape((height, width, channels)))


def _parse_and_validate_png_chunks(blob: bytes, filepath: str) -> tuple[int, int, int, int, list[bytes]]:
    pos = 8
    width = height = bit_depth = color_type = 0
    found_ihdr = False
    idat_chunks: list[bytes] = []

    while pos + 12 <= len(blob):
        length = struct.unpack(">I", blob[pos : pos + 4])[0]
        chunk_type = blob[pos + 4 : pos + 8]
        data_end = pos + 8 + length
        if data_end + 4 > len(blob):
            raise ValueError(f"Truncated PNG chunk '{chunk_type!r}' in '{filepath}'")
        chunk_data = blob[pos + 8 : data_end]
        stored_crc = struct.unpack(">I", blob[data_end : data_end + 4])[0]
        computed_crc = zlib.crc32(chunk_type + chunk_data) & 0xFFFFFFFF
        if computed_crc != stored_crc:
            raise ValueError(f"PNG CRC mismatch in chunk '{chunk_type!r}' of '{filepath}'")
        pos = data_end + 4

        if chunk_type == b"IHDR":
            if len(chunk_data) != 13:
                raise ValueError(f"Invalid PNG IHDR chunk size ({len(chunk_data)}) in '{filepath}'")
            width, height, bit_depth, color_type, comp, flt, interlace = struct.unpack(">IIBBBBB", chunk_data)
            if comp != 0 or flt != 0 or interlace != 0:
                raise ValueError(f"Unsupported PNG compression/filter/interlace in '{filepath}'")
            found_ihdr = True
        elif chunk_type == b"IDAT":
            idat_chunks.append(chunk_data)
        elif chunk_type == b"IEND":
            break

    if not found_ihdr or width <= 0 or height <= 0:
        raise ValueError(f"Missing or invalid PNG IHDR in '{filepath}'")
    if (width * height) > _MAX_PNG_PIXELS:
        raise ValueError(f"PNG dimensions ({width}x{height}) exceed safety limit in '{filepath}'")
    if not idat_chunks:
        raise ValueError(f"Missing PNG IDAT chunk in '{filepath}'")
    return width, height, bit_depth, color_type, idat_chunks


def _decode_png_via_pillow(filepath: str) -> np.ndarray:
    if Image is None:
        raise ValueError(f"Pillow is unavailable for decoding PNG '{filepath}'")
    try:
        with Image.open(filepath) as pil_img:
            decoded = pil_img.convert("RGBA") if pil_img.mode == "P" else pil_img
            arr = np.asarray(decoded)
            if arr.ndim == 2:
                arr = arr[:, :, None]
            return np.ascontiguousarray(arr)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Failed decoding PNG '{filepath}': {exc}") from exc


def read_png_direct(filepath: str) -> np.ndarray:
    """Reads an 8-bit or 16-bit PNG file into a NumPy array with CRC and size validation."""
    if not filepath or not os.path.isfile(filepath):
        raise FileNotFoundError(f"PNG file not found: {filepath}")

    blob = Path(filepath).read_bytes()
    if len(blob) < 8 or blob[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Invalid PNG signature in '{filepath}'")

    width, height, bit_depth, color_type, idat_chunks = _parse_and_validate_png_chunks(blob, filepath)

    if Image is not None and bit_depth == 8:
        return _decode_png_via_pillow(filepath)

    if color_type not in _CHANNELS_MAP or bit_depth not in (8, 16):
        raise ValueError(f"Unsupported PNG color_type={color_type}, bit_depth={bit_depth} in '{filepath}'")

    channels = _CHANNELS_MAP[color_type]
    expected_bytes = height * (1 + width * channels * (bit_depth // 8))
    decomp = zlib.decompressobj()
    try:
        raw = decomp.decompress(b"".join(idat_chunks), expected_bytes + 1) + decomp.flush()
    except zlib.error as exc:
        raise ValueError(f"Corrupt PNG zlib stream in '{filepath}': {exc}") from exc
    if len(raw) > expected_bytes:
        raise ValueError(f"Decompressed PNG stream exceeds expected size in '{filepath}'")
    return _unfilter_png_scanlines(raw, width, height, channels, bit_depth)
