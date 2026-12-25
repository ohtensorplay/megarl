"""Loader for the native Rust extension with portable pure-Python fallback."""

from __future__ import annotations

try:
    from . import megarl_rs as native  # type: ignore[attr-defined]
    NATIVE_EXTENSION_LOADED = True
except ImportError:
    from . import _native_fallback as native  # type: ignore[no-redef]
    NATIVE_EXTENSION_LOADED = False

__all__ = ["native", "NATIVE_EXTENSION_LOADED"]
