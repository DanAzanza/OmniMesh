"""
OmniMesh Background Texture Pool Manager.
Provides thread-safe multi-threaded image compression, background disk writes,
and synchronous join barriers with native memory compaction.
"""

from __future__ import annotations

import atexit
import concurrent.futures
import ctypes
import gc
import logging
import os
import sys
import threading

import numpy as np

from .exceptions import OmniMeshError
from .png_writer import write_png_direct

logger = logging.getLogger(__name__)


class TexturePoolManager:
    """Manages background multi-threaded texture compression and disk writes with thread safety."""

    _executor: concurrent.futures.ThreadPoolExecutor | None = None
    _lock: threading.Lock = threading.Lock()
    _linux_libc: ctypes.CDLL | None = None

    @classmethod
    def get_executor(cls) -> concurrent.futures.ThreadPoolExecutor:
        with cls._lock:
            if cls._executor is None:
                max_w = min(4, max(1, os.cpu_count() or 2))
                cls._executor = concurrent.futures.ThreadPoolExecutor(
                    max_workers=max_w, thread_name_prefix="OmniMesh_TexPool"
                )
            return cls._executor

    @classmethod
    def submit_save(cls, arr: np.ndarray, filepath: str, bit_depth: int = 8) -> concurrent.futures.Future[bool]:
        """Submits an owned copy of numpy array for parallel PNG compression and saving."""
        if bit_depth not in (8, 16):
            raise ValueError(f"Unsupported PNG bit_depth={bit_depth}; expected 8 or 16.")
        if arr is None or not isinstance(arr, np.ndarray) or arr.size == 0 or not filepath:
            f: concurrent.futures.Future[bool] = concurrent.futures.Future()
            f.set_result(False)
            return f

        owned_arr = np.ascontiguousarray(arr).copy()
        with cls._lock:
            if cls._executor is None:
                max_w = min(4, max(1, os.cpu_count() or 2))
                cls._executor = concurrent.futures.ThreadPoolExecutor(
                    max_workers=max_w, thread_name_prefix="OmniMesh_TexPool"
                )
            try:
                return cls._executor.submit(write_png_direct, filepath, owned_arr, bit_depth)
            except RuntimeError:
                max_w = min(4, max(1, os.cpu_count() or 2))
                cls._executor = concurrent.futures.ThreadPoolExecutor(
                    max_workers=max_w, thread_name_prefix="OmniMesh_TexPool"
                )
                return cls._executor.submit(write_png_direct, filepath, owned_arr, bit_depth)

    @staticmethod
    def _resolve_future(
        future: concurrent.futures.Future[bool],
        done_set: set[concurrent.futures.Future[bool]],
    ) -> bool:
        if future not in done_set:
            future.cancel()
            logger.warning("Texture pool worker timed out before completion.")
            return False
        ok = False
        try:
            ok = bool(future.result(timeout=0.01))
        except (
            concurrent.futures.CancelledError,
            OmniMeshError,
            RuntimeError,
            ValueError,
            TypeError,
            AttributeError,
            LookupError,
            OSError,
            ReferenceError,
            ZeroDivisionError,
        ) as exc:
            logger.error("Texture pool worker failed: %s", exc)
            ok = False
        return ok

    @classmethod
    def wait_all(cls, futures: list[concurrent.futures.Future[bool]], timeout: float = 60.0) -> list[bool]:
        """Synchronous barrier ensuring all background texture writes are completed safely."""
        if not futures:
            return []

        results: list[bool] = []
        try:
            done, _ = concurrent.futures.wait(futures, timeout=timeout, return_when=concurrent.futures.ALL_COMPLETED)
            for f in futures:
                results.append(cls._resolve_future(f, done))
        except (TimeoutError, RuntimeError, ValueError) as exc:
            logger.error("Exception in TexturePoolManager.wait_all: %s", exc)
            while len(results) < len(futures):
                results.append(False)
        finally:
            cls.compact_memory()

        return results

    @classmethod
    def compact_memory(cls) -> None:
        """Force OS-level heap compaction to prevent memory fragmentation."""
        gc.collect()
        if sys.platform == "win32":
            try:
                ctypes.cdll.msvcrt._heapmin()
            except (AttributeError, OSError) as exc:
                logger.debug("Win32 heap compaction skipped: %s", exc)
        elif sys.platform.startswith("linux"):
            try:
                if cls._linux_libc is None:
                    cls._linux_libc = ctypes.CDLL(None)
                cls._linux_libc.malloc_trim(0)
            except (OSError, AttributeError) as exc:
                logger.debug("Linux malloc_trim skipped: %s", exc)

    @classmethod
    def shutdown(cls) -> None:
        with cls._lock:
            if cls._executor:
                cls._executor.shutdown(wait=True)
                cls._executor = None


atexit.register(TexturePoolManager.shutdown)
