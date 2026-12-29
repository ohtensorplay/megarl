# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Recycled pinned host-memory pool backed by ``tensorplay.ops.mega.pinned_host_alloc``.

Eliminates third-party runtime dependencies for host page-locking: exact-size
``(numel, dtype)`` free lists recycle TensorPlay CPU buffers across offload and
weight-sync cycles while resolving slice views back to their owning base
storage pointer.
"""

from __future__ import annotations

import threading
from typing import Any

import tensorplay as tp
from tensorplay.ops.mega import is_pinned_host_supported, pinned_host_alloc

Bucket = tuple[int, Any]
_GIB = 1 << 30


def _is_pinned(buf: tp.Tensor) -> bool:
    fn = getattr(buf, "is_pinned", None)
    if callable(fn):
        try:
            return bool(fn())
        except Exception:
            return False
    return False


class HostMemPool:
    """Exact-size pinned CPU buffer pool backed by ``tensorplay.ops.mega``."""

    def __init__(self, *, enable_pinning: bool | None = None) -> None:
        self._owned: dict[int, tp.Tensor] = {}
        self._owned_pinned: dict[int, bool] = {}
        self._free: dict[Bucket, list[tp.Tensor]] = {}
        self._free_ptrs: set[int] = set()
        self._lock = threading.RLock()
        self._enable_pinning = enable_pinning
        self._pinning_available = (
            enable_pinning is not False and is_pinned_host_supported()
        )
        self.pinned_bytes = 0
        self.pinned_free_bytes = 0
        self.allocations = 0
        self.reuses = 0
        self._closed = False

    @staticmethod
    def _storage_ptr(tensor: tp.Tensor) -> int:
        storage_fn = getattr(tensor, "untyped_storage", None)
        if callable(storage_fn):
            try:
                return int(storage_fn().data_ptr())
            except Exception:
                pass
        return int(tensor.data_ptr())

    @staticmethod
    def _nbytes(tensor: tp.Tensor) -> int:
        return int(tensor.numel()) * int(tensor.element_size())

    def _alloc_new(self, numel: int, dtype: Any) -> tuple[tp.Tensor, bool]:
        if numel == 0:
            return tp.empty((0,), dtype=dtype, device="cpu"), False
        if self._enable_pinning is False:
            return tp.empty((numel,), dtype=dtype, device="cpu"), False
        buf = pinned_host_alloc(
            (numel,),
            dtype=dtype,
            require_pinned=(self._enable_pinning is True),
        )
        pinned = _is_pinned(buf) or (self._enable_pinning is True and self._pinning_available)
        return buf, pinned

    def alloc(self, numel: int, dtype: Any | None = None) -> tp.Tensor:
        """Return a flat CPU ``tp.Tensor`` of exactly ``numel`` elements."""
        if numel < 0:
            raise ValueError("numel must be non-negative")
        resolved_dtype = dtype if dtype is not None else tp.uint8
        bucket: Bucket = (int(numel), resolved_dtype)
        with self._lock:
            if self._closed:
                raise RuntimeError("host memory pool is closed")
            free = self._free.get(bucket)
            if free:
                buf = free.pop()
                if not free:
                    del self._free[bucket]
                ptr = self._storage_ptr(buf)
                self._free_ptrs.discard(ptr)
                if self._owned_pinned.get(ptr, False):
                    self.pinned_free_bytes -= self._nbytes(buf)
                self.reuses += 1
                return buf

            buf, pinned = self._alloc_new(int(numel), resolved_dtype)
            if numel:
                ptr = self._storage_ptr(buf)
                self._owned[ptr] = buf
                self._owned_pinned[ptr] = pinned
                if pinned:
                    self.pinned_bytes += self._nbytes(buf)
            self.allocations += 1
            return buf

    def alloc_bytes(self, nbytes: int) -> tp.Tensor:
        """Flat ``uint8`` staging buffer for byte payloads and deltas."""
        return self.alloc(nbytes, tp.uint8)

    def free(self, buf: tp.Tensor) -> bool:
        """Recycle a pool-owned buffer; slice views resolve to their owning base."""
        with self._lock:
            ptr = self._storage_ptr(buf)
            base = self._owned.get(ptr)
            if base is None:
                return False
            if ptr in self._free_ptrs:
                return True
            if self._owned_pinned.get(ptr, False):
                self.pinned_free_bytes += self._nbytes(base)
            self._free.setdefault((int(base.numel()), base.dtype), []).append(base)
            self._free_ptrs.add(ptr)
            return True

    def stats(self) -> dict[str, float | int]:
        """Pool telemetry snapshot."""
        with self._lock:
            return {
                "host_pinned_gb": self.pinned_bytes / _GIB,
                "host_pinned_free_gb": self.pinned_free_bytes / _GIB,
                "host_buffers": len(self._owned),
                "host_free_buffers": sum(len(v) for v in self._free.values()),
                "host_allocations": self.allocations,
                "host_reuses": self.reuses,
            }

    def close(self) -> None:
        """Release all idle buffers at teardown; refuses when buffers are still in use."""
        with self._lock:
            outstanding = len(self._owned) - len(self._free_ptrs)
            if outstanding:
                raise RuntimeError(f"cannot close host pool with {outstanding} buffers in use")
            if self._closed:
                return
            self._owned.clear()
            self._owned_pinned.clear()
            self._free.clear()
            self._free_ptrs.clear()
            self.pinned_bytes = 0
            self.pinned_free_bytes = 0
            self._closed = True

    def __enter__(self) -> HostMemPool:
        return self

    def __exit__(self, *exc: Any) -> bool:
        self.close()
        return False


_pool: HostMemPool | None = None
_pool_lock = threading.Lock()


def shared_host_mem_pool() -> HostMemPool:
    """Process-wide recycled host-memory pool."""
    global _pool
    with _pool_lock:
        if _pool is None:
            _pool = HostMemPool()
        return _pool


__all__ = ["HostMemPool", "shared_host_mem_pool"]
