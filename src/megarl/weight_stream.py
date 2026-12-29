# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Canonical ``WeightDeltaStream`` wire protocol unifying RL weight transfers.

Replaces separate bespoke framing formats (``MGDP`` / ``MGTS`` / ``MGDQ`` /
transport-specific JSON wrappers) with ONE versioned, checksummed binary stream
format (``MGWS`` v1) supporting:

* ``tensor``      — full or partial named tensor snapshots;
* ``delta``       — sparse byte-range parameter deltas;
* ``quant_delta`` — quantized FP8 / NVFP4 stacked-expert deltas;
* ``gpu_handle``  — zero-copy CUDA-IPC / NCCL / RDMA metadata descriptors.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import struct
from collections.abc import Iterable, Iterator, Mapping
from enum import StrEnum
from typing import Any

WEIGHT_STREAM_MAGIC = b"MGWS"
WEIGHT_STREAM_VERSION = 1

_HEADER_STRUCT = struct.Struct("<4sBBHI")
# magic(4) | version(1) | kind_code(1) | flags(2) | meta_len(4)
_PAYLOAD_LEN_STRUCT = struct.Struct("<Q")


class WeightStreamKind(StrEnum):
    TENSOR = "tensor"
    DELTA = "delta"
    QUANT_DELTA = "quant_delta"
    GPU_HANDLE = "gpu_handle"


_KIND_TO_CODE: dict[WeightStreamKind, int] = {
    WeightStreamKind.TENSOR: 1,
    WeightStreamKind.DELTA: 2,
    WeightStreamKind.QUANT_DELTA: 3,
    WeightStreamKind.GPU_HANDLE: 4,
}
_CODE_TO_KIND: dict[int, WeightStreamKind] = {v: k for k, v in _KIND_TO_CODE.items()}


class WeightStreamError(ValueError):
    """Raised on malformed, truncated, or corrupted ``WeightDeltaStream`` frames."""


@dataclasses.dataclass(frozen=True, slots=True)
class WeightStreamFrame:
    """Single self-verifying frame inside a :class:`WeightDeltaStream`."""

    kind: WeightStreamKind
    version: int
    metadata: dict[str, Any]
    payload: bytes = b""
    flags: int = 0

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.payload).hexdigest()


class WeightDeltaStream:
    """Canonical binary encoder/decoder and chunked streamer for RL weight sync."""

    magic: bytes = WEIGHT_STREAM_MAGIC
    version: int = WEIGHT_STREAM_VERSION

    @classmethod
    def encode_frame(cls, frame: WeightStreamFrame) -> bytes:
        kind = (
            frame.kind
            if isinstance(frame.kind, WeightStreamKind)
            else WeightStreamKind(str(frame.kind))
        )
        code = _KIND_TO_CODE[kind]
        meta_obj = dict(frame.metadata)
        meta_obj["policy_version"] = int(frame.version)
        meta_obj["payload_sha256"] = hashlib.sha256(frame.payload).hexdigest()
        meta_bytes = json.dumps(meta_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
        header = _HEADER_STRUCT.pack(
            cls.magic, cls.version, code, int(frame.flags), len(meta_bytes)
        )
        payload_len = _PAYLOAD_LEN_STRUCT.pack(len(frame.payload))
        return header + meta_bytes + payload_len + frame.payload

    @classmethod
    def decode_frame(
        cls,
        data: bytes | memoryview,
        *,
        expected_kind: WeightStreamKind | str | None = None,
        verify_checksum: bool = True,
    ) -> WeightStreamFrame:
        view = memoryview(data)
        if len(view) < _HEADER_STRUCT.size + _PAYLOAD_LEN_STRUCT.size:
            raise WeightStreamError("truncated WeightDeltaStream frame header")
        magic, ver, code, flags, meta_len = _HEADER_STRUCT.unpack_from(view, 0)
        if magic != cls.magic:
            raise WeightStreamError(f"bad WeightDeltaStream magic: {magic!r}")
        if ver != cls.version:
            raise WeightStreamError(f"unsupported WeightDeltaStream version: {ver}")
        kind = _CODE_TO_KIND.get(code)
        if kind is None:
            raise WeightStreamError(f"unknown WeightDeltaStream kind code: {code}")
        if expected_kind is not None:
            exp = (
                expected_kind
                if isinstance(expected_kind, WeightStreamKind)
                else WeightStreamKind(str(expected_kind))
            )
            if kind != exp:
                raise WeightStreamError(f"expected frame kind {exp.value!r}, got {kind.value!r}")

        meta_start = _HEADER_STRUCT.size
        meta_end = meta_start + meta_len
        plen_end = meta_end + _PAYLOAD_LEN_STRUCT.size
        if len(view) < plen_end:
            raise WeightStreamError("truncated WeightDeltaStream metadata")
        try:
            meta_obj = json.loads(bytes(view[meta_start:meta_end]).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise WeightStreamError(f"corrupt WeightDeltaStream metadata: {exc}") from exc

        (payload_len,) = _PAYLOAD_LEN_STRUCT.unpack_from(view, meta_end)
        payload_end = plen_end + payload_len
        if len(view) != payload_end:
            raise WeightStreamError(
                f"WeightDeltaStream payload length mismatch: expected {payload_len}, "
                f"got {len(view) - plen_end}"
            )
        payload = bytes(view[plen_end:payload_end])
        expected_sha = meta_obj.pop("payload_sha256", None)
        if verify_checksum and expected_sha is not None:
            actual_sha = hashlib.sha256(payload).hexdigest()
            if actual_sha != expected_sha:
                raise WeightStreamError(
                    f"WeightDeltaStream checksum mismatch: {actual_sha} != {expected_sha}"
                )
        policy_version = int(meta_obj.pop("policy_version", 0))
        return WeightStreamFrame(
            kind=kind,
            version=policy_version,
            metadata=meta_obj,
            payload=payload,
            flags=flags,
        )

    @classmethod
    def encode_stream(cls, frames: Iterable[WeightStreamFrame]) -> bytes:
        """Concatenate length-prefixed frames into a single multi-frame byte stream."""
        parts: list[bytes] = []
        for frame in frames:
            encoded = cls.encode_frame(frame)
            parts.append(_PAYLOAD_LEN_STRUCT.pack(len(encoded)))
            parts.append(encoded)
        return b"".join(parts)

    @classmethod
    def iter_stream(
        cls,
        data: bytes | memoryview,
        *,
        verify_checksum: bool = True,
    ) -> Iterator[WeightStreamFrame]:
        """Yield decoded :class:`WeightStreamFrame` objects from a multi-frame stream."""
        view = memoryview(data)
        pos = 0
        total = len(view)
        while pos < total:
            if pos + _PAYLOAD_LEN_STRUCT.size > total:
                raise WeightStreamError("truncated frame length prefix in stream")
            (frame_len,) = _PAYLOAD_LEN_STRUCT.unpack_from(view, pos)
            pos += _PAYLOAD_LEN_STRUCT.size
            if pos + frame_len > total:
                raise WeightStreamError("truncated frame body in stream")
            yield cls.decode_frame(
                view[pos : pos + frame_len], verify_checksum=verify_checksum
            )
            pos += frame_len

    @classmethod
    def pack_gpu_handle(
        cls,
        *,
        transport: str,
        version: int,
        handles: Mapping[str, Any],
        digest: str = "",
    ) -> bytes:
        """Pack a zero-copy GPU handle descriptor (CUDA-IPC / NCCL / RDMA)."""
        frame = WeightStreamFrame(
            kind=WeightStreamKind.GPU_HANDLE,
            version=version,
            metadata={
                "transport": str(transport),
                "digest": str(digest),
                "handles": dict(handles),
            },
            payload=b"",
        )
        return cls.encode_frame(frame)


__all__ = [
    "WEIGHT_STREAM_MAGIC",
    "WEIGHT_STREAM_VERSION",
    "WeightDeltaStream",
    "WeightStreamError",
    "WeightStreamFrame",
    "WeightStreamKind",
]
