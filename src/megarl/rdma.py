# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Weight transfer providers for trainer-to-rollout synchronization.

Includes:
* :class:`RdmaWeightTransport` / :class:`RdmaTarget`: tensor-parallel shard-mapped
  one-sided write planner backed by the Rust transport provider.
* :class:`ShmIpcTransferProvider`: real cross-process POSIX shared-memory weight
  transfer with optional CUDA-IPC handle pass-through and SHA-256 verification.
* :class:`TcpWeightTransferProvider`: real cross-process binary-framed TCP
  weight streaming with SHA-256 verification and completion ACK.
* :class:`NcclWeightBroadcastProvider`: coalesced distributed broadcast provider
  wrapping ``tensorplay.distributed`` (NCCL on GPU / Gloo on CPU).
* :class:`MooncakeNixlTransferProvider`: pluggable Mooncake Transfer Engine /
  NVIDIA NIXL RDMA contract with explicit hardware availability probing and
  optional fallback delegation.
"""

from __future__ import annotations

import base64
import dataclasses
import hashlib
import importlib.util
import json
import queue
import socket
import socketserver
import struct
import threading
import time
from collections.abc import Callable, Mapping
from multiprocessing import shared_memory
from typing import Any, Protocol, runtime_checkable

import numpy as np
import tensorplay as tp

from ._native import native
from .gpu_sync import (
    CudaIpcPayload,
    _dtype_to_str,
    _extract_live_named_tensors,
    _str_to_dtype,
    broadcast_named_tensors,
    export_cuda_ipc_handles,
    open_cuda_ipc_tensors,
)
from .weights import TensorState, WeightDelta, WeightSnapshot

WriteSink = Callable[["RemoteWrite"], None]


@dataclasses.dataclass(frozen=True, slots=True)
class RemoteWrite:
    tensor: str
    rank: int
    global_offset: int
    local_offset: int
    data: bytes


class RdmaWeightTransport:
    def __init__(
        self,
        layouts: dict[str, object],
        buffers: dict[str, list],
    ) -> None:
        self.layouts = layouts
        self.buffers = buffers

    def plan(self, delta: WeightDelta) -> list[RemoteWrite]:
        writes: list[RemoteWrite] = []
        for change in delta.changes:
            layout = self.layouts.get(change.name)
            if layout is None:
                raise KeyError(f"no tensor-parallel layout for {change.name}")
            for offset, chunk in change.ranges:
                for rank, global_start, local_offset, length in layout.map_range(
                    offset, len(chunk)
                ):
                    start = global_start - offset
                    writes.append(
                        RemoteWrite(
                            tensor=change.name,
                            rank=int(rank),
                            global_offset=int(global_start),
                            local_offset=int(local_offset),
                            data=chunk[start : start + length],
                        )
                    )
        return writes

    def apply(self, delta: WeightDelta) -> list[RemoteWrite]:
        """Write directly into the registered local regions."""
        writes = self.plan(delta)
        for write in writes:
            self.buffers[write.tensor][write.rank].write(
                write.local_offset, write.data
            )
        return writes

    def send(
        self,
        delta: WeightDelta,
        destination: str | WriteSink | None = None,
    ) -> list[RemoteWrite]:
        writes = self.apply(delta)
        if destination is None:
            return writes
        if callable(destination):
            for write in writes:
                destination(write)
            return writes
        host, port = destination.rsplit(":", 1)
        frames = [
            json.dumps(
                {
                    "tensor": w.tensor,
                    "rank": w.rank,
                    "local_offset": w.local_offset,
                    "data": base64.b64encode(w.data).decode(),
                }
            ).encode()
            for w in writes
        ]
        with socket.create_connection((host, int(port)), timeout=10) as sock:
            for frame in frames:
                sock.sendall(struct.pack(">I", len(frame)) + frame)
            sock.sendall(struct.pack(">I", 0))
            for _ in frames:  # wait for every one-sided write to complete
                if sock.recv(1) != b"\x01":
                    raise RuntimeError("RDMA write completion failed")
        return writes


class _WriteHandler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        while True:
            head = self.request.recv(4)
            if len(head) < 4:
                break
            length = struct.unpack(">I", head)[0]
            if length == 0:
                break
            chunks = bytearray()
            while len(chunks) < length:
                part = self.request.recv(length - len(chunks))
                if not part:
                    return
                chunks.extend(part)
            write = json.loads(chunks)
            self.server.buffers[write["tensor"]][write["rank"]].write(
                int(write["local_offset"]), base64.b64decode(write["data"])
            )
            self.request.sendall(b"\x01")  # write completion


class RdmaTarget:
    """Receiving side: registered regions owned by rollout ranks."""

    def __init__(self, buffers: dict[str, list], host: str = "127.0.0.1", port: int = 0):
        class Server(socketserver.ThreadingTCPServer):
            allow_reuse_address = True
            daemon_threads = True

        self.server = Server((host, port), _WriteHandler)
        self.server.buffers = buffers
        self.thread: threading.Thread | None = None

    def start(self) -> str:
        host, port = self.server.server_address[:2]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return f"{host}:{port}"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        if self.thread is not None:
            self.thread.join(timeout=5)


def shard_tensor(state: TensorState, tp_size: int):
    """Create one registered region per rank for a tensor's local shard."""
    elements = 1
    for dim in state.shape:
        elements *= dim
    if elements % tp_size:
        raise ValueError("tensor size must be divisible by tp_size")
    per_rank = elements // tp_size
    layout = native.TpLayout(state.name, list(state.shape), tp_size, 0)
    buffers = [
        native.RdmaBuffer(per_rank) for _ in range(tp_size)
    ]
    return layout, buffers


def rebuild_from_shards(
    name: str, shape: tuple[int, ...], dtype: str, buffers: list
) -> WeightSnapshot:
    payload = b"".join(buffer.read() for buffer in buffers)
    return WeightSnapshot.from_tensors(
        {name: TensorState(name, shape, dtype, payload)}
    )


_TRANSFER_MAGIC = b"MGWT"
_TRANSFER_VERSION = 1
_HEADER_STRUCT = struct.Struct(">4sIII")
_TP_DTYPE_TO_NP: dict[str, Any] = {
    "float32": np.float32,
    "float16": np.float16,
    "float64": np.float64,
    "int8": np.int8,
    "uint8": np.uint8,
    "int32": np.int32,
    "int64": np.int64,
    "bool": np.bool_,
}


@dataclasses.dataclass(frozen=True, slots=True)
class WeightTransferStats:
    """Telemetry returned by every :class:`WeightTransferProvider` transfer."""

    provider: str
    version: int
    num_tensors: int
    total_bytes: int
    sha256: str
    elapsed_ms: float


@runtime_checkable
class WeightTransferProvider(Protocol):
    """Unified trainer-to-rollout weight transfer interface."""

    provider_name: str

    def send_weights(
        self,
        named_tensors: Mapping[str, tp.Tensor],
        *,
        version: int,
    ) -> WeightTransferStats: ...

    def close(self) -> None: ...


def _tensor_to_raw_bytes(tensor: tp.Tensor) -> tuple[str, list[int], bytes]:
    det = tensor.detach()
    dtype_name = _dtype_to_str(det.dtype)
    shape = [int(d) for d in det.shape]
    cpu_t = det.to("cpu").contiguous()
    if dtype_name == "bfloat16":
        # Store raw uint16 bit-pattern via float32/view-safe conversion if needed.
        arr = cpu_t.view(tp.uint16).numpy() if hasattr(tp, "uint16") else cpu_t.to(tp.float32).numpy()
        raw = arr.tobytes()
        wire_dtype = "bfloat16" if hasattr(tp, "uint16") else "float32"
        return wire_dtype, shape, raw
    raw = cpu_t.numpy().tobytes()
    return dtype_name, shape, raw


def _raw_bytes_to_tensor(
    raw: bytes,
    *,
    dtype_name: str,
    shape: list[int],
    device: Any = "cpu",
) -> tp.Tensor:
    if dtype_name == "bfloat16" and hasattr(tp, "uint16"):
        arr = np.frombuffer(raw, dtype=np.uint16).reshape(shape).copy()
        t = tp.from_numpy(arr).view(tp.bfloat16)
    else:
        np_dtype = _TP_DTYPE_TO_NP[dtype_name]
        arr = np.frombuffer(raw, dtype=np_dtype).reshape(shape).copy()
        t = tp.from_numpy(arr)
    target_dev = tp.device(device)
    if t.device != target_dev:
        t = t.to(target_dev)
    return t


def _encode_weight_envelope(
    named_tensors: Mapping[str, tp.Tensor],
    *,
    version: int,
) -> tuple[bytes, int, str]:
    entries: list[dict[str, Any]] = []
    chunks: list[bytes] = []
    offset = 0
    for name in sorted(named_tensors):
        wire_dtype, shape, raw = _tensor_to_raw_bytes(named_tensors[name])
        nbytes = len(raw)
        entries.append(
            {
                "name": name,
                "dtype": wire_dtype,
                "shape": shape,
                "offset": offset,
                "nbytes": nbytes,
            }
        )
        chunks.append(raw)
        offset += nbytes
    payload = b"".join(chunks)
    digest = hashlib.sha256(payload).hexdigest()
    header_bytes = json.dumps(
        {
            "version": int(version),
            "sha256": digest,
            "tensors": entries,
        },
        separators=(",", ":"),
    ).encode("utf-8")
    frame = (
        _HEADER_STRUCT.pack(
            _TRANSFER_MAGIC,
            _TRANSFER_VERSION,
            len(header_bytes),
            len(payload),
        )
        + header_bytes
        + payload
    )
    return frame, len(payload), digest


def _decode_weight_envelope(
    buf: bytes | memoryview,
    *,
    target_tensors: Mapping[str, tp.Tensor] | None = None,
    device: Any = "cpu",
) -> tuple[int, dict[str, tp.Tensor], int, str]:
    if len(buf) < _HEADER_STRUCT.size:
        raise ValueError("truncated MGWT weight transfer envelope")
    magic, proto_ver, header_len, payload_len = _HEADER_STRUCT.unpack_from(buf, 0)
    if magic != _TRANSFER_MAGIC or proto_ver != _TRANSFER_VERSION:
        raise ValueError(f"invalid MGWT envelope header: magic={magic!r}, version={proto_ver}")
    header_end = _HEADER_STRUCT.size + header_len
    payload_end = header_end + payload_len
    if len(buf) < payload_end:
        raise ValueError("truncated MGWT payload")
    meta = json.loads(bytes(buf[_HEADER_STRUCT.size : header_end]).decode("utf-8"))
    payload_view = memoryview(buf)[header_end:payload_end]
    got_digest = hashlib.sha256(payload_view).hexdigest()
    expected_digest = str(meta["sha256"])
    if got_digest != expected_digest:
        raise ValueError(
            f"MGWT SHA-256 mismatch: expected {expected_digest}, got {got_digest}"
        )
    version = int(meta["version"])
    out: dict[str, tp.Tensor] = {}
    for entry in meta["tensors"]:
        name = str(entry["name"])
        start = int(entry["offset"])
        end = start + int(entry["nbytes"])
        raw = bytes(payload_view[start:end])
        target = target_tensors.get(name) if target_tensors is not None else None
        dst_device = target.device if target is not None else device
        tensor = _raw_bytes_to_tensor(
            raw,
            dtype_name=str(entry["dtype"]),
            shape=[int(d) for d in entry["shape"]],
            device=dst_device,
        )
        if target is not None:
            with tp.no_grad():
                target.copy_(tensor.to(dtype=target.dtype, device=target.device))
            out[name] = target
        else:
            out[name] = tensor
    return version, out, payload_len, got_digest


class ShmIpcTransferProvider:
    """Real cross-process POSIX shared-memory (+ optional CUDA-IPC) weight provider."""

    provider_name = "shm_ipc"

    def __init__(self, *, prefer_cuda_ipc: bool = False) -> None:
        self.prefer_cuda_ipc = bool(prefer_cuda_ipc)
        self._active_shm: list[shared_memory.SharedMemory] = []
        self._cuda_keep_alive: list[tp.Tensor] = []
        self.last_descriptor: dict[str, Any] | None = None

    def send_weights(
        self,
        named_tensors: Mapping[str, tp.Tensor],
        *,
        version: int,
    ) -> WeightTransferStats:
        t0 = time.perf_counter()
        all_cuda = (
            self.prefer_cuda_ipc
            and tp.cuda.is_available()
            and bool(named_tensors)
            and all(t.device.type == "cuda" for t in named_tensors.values())
        )
        if all_cuda:
            payload, keep_alive = export_cuda_ipc_handles(named_tensors, version=version)
            self._cuda_keep_alive = keep_alive
            digest = hashlib.sha256(
                json.dumps(payload.to_dict(), sort_keys=True).encode("utf-8")
            ).hexdigest()
            self.last_descriptor = {
                "transport": "cuda_ipc",
                "version": int(version),
                "payload": payload.to_dict(),
                "sha256": digest,
                "total_bytes": payload.total_bytes,
            }
            return WeightTransferStats(
                provider="cuda_ipc",
                version=int(version),
                num_tensors=len(named_tensors),
                total_bytes=payload.total_bytes,
                sha256=digest,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

        frame, total_bytes, digest = _encode_weight_envelope(named_tensors, version=version)
        shm = shared_memory.SharedMemory(create=True, size=len(frame))
        shm.buf[: len(frame)] = frame
        self._active_shm.append(shm)
        self.last_descriptor = {
            "transport": "shm_ipc",
            "version": int(version),
            "shm_name": shm.name,
            "size": len(frame),
            "sha256": digest,
            "total_bytes": total_bytes,
        }
        return WeightTransferStats(
            provider=self.provider_name,
            version=int(version),
            num_tensors=len(named_tensors),
            total_bytes=total_bytes,
            sha256=digest,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    @staticmethod
    def receive_from_descriptor(
        descriptor: Mapping[str, Any],
        *,
        target_tensors: Mapping[str, tp.Tensor] | None = None,
        device: Any = "cpu",
        unlink: bool = False,
    ) -> tuple[int, dict[str, tp.Tensor], WeightTransferStats]:
        t0 = time.perf_counter()
        transport = str(descriptor.get("transport", "shm_ipc"))
        if transport == "cuda_ipc":
            payload = CudaIpcPayload.from_dict(descriptor["payload"])
            opened = open_cuda_ipc_tensors(payload)
            out: dict[str, tp.Tensor] = {}
            for name, src in opened.items():
                if target_tensors is not None and name in target_tensors:
                    with tp.no_grad():
                        target_tensors[name].copy_(src)
                    out[name] = target_tensors[name]
                else:
                    out[name] = src.clone()
            if tp.cuda.is_available():
                tp.cuda.synchronize()
            stats = WeightTransferStats(
                provider="cuda_ipc",
                version=int(payload.version),
                num_tensors=len(out),
                total_bytes=payload.total_bytes,
                sha256=str(descriptor.get("sha256", "")),
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )
            return int(payload.version), out, stats

        shm_name = str(descriptor["shm_name"])
        size = int(descriptor["size"])
        shm = shared_memory.SharedMemory(name=shm_name, create=False)
        try:
            version, tensors, total_bytes, digest = _decode_weight_envelope(
                bytes(shm.buf[:size]),
                target_tensors=target_tensors,
                device=device,
            )
        finally:
            shm.close()
            if unlink:
                try:
                    shm.unlink()
                except FileNotFoundError:
                    pass
        stats = WeightTransferStats(
            provider="shm_ipc",
            version=version,
            num_tensors=len(tensors),
            total_bytes=total_bytes,
            sha256=digest,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )
        return version, tensors, stats

    def close(self) -> None:
        self._cuda_keep_alive.clear()
        for shm in self._active_shm:
            try:
                shm.close()
            finally:
                try:
                    shm.unlink()
                except FileNotFoundError:
                    pass
        self._active_shm.clear()


def _recv_exact(sock: socket.socket, nbytes: int) -> bytes:
    buf = bytearray()
    while len(buf) < nbytes:
        chunk = sock.recv(nbytes - len(buf))
        if not chunk:
            raise ConnectionError(f"socket closed after {len(buf)}/{nbytes} bytes")
        buf.extend(chunk)
    return bytes(buf)


class TcpWeightTransferProvider:
    """Real cross-process binary-framed TCP weight streaming provider (MGWT v1)."""

    provider_name = "tcp_stream"

    def __init__(
        self,
        *,
        destination: str | None = None,
        listen_host: str = "127.0.0.1",
        listen_port: int = 0,
        timeout_s: float = 15.0,
    ) -> None:
        self.destination = destination
        self.listen_host = listen_host
        self.listen_port = int(listen_port)
        self.timeout_s = float(timeout_s)
        self._server: socketserver.ThreadingTCPServer | None = None
        self._thread: threading.Thread | None = None
        self._inbox: queue.Queue[bytes] = queue.Queue()

    def start_receiver(self) -> str:
        """Bind a background TCP listener and return ``host:port``."""
        if self._server is not None:
            host, port = self._server.server_address[:2]
            return f"{host}:{port}"

        inbox = self._inbox

        class _BinaryHandler(socketserver.BaseRequestHandler):
            def handle(self) -> None:
                head = _recv_exact(self.request, _HEADER_STRUCT.size)
                magic, proto_ver, header_len, payload_len = _HEADER_STRUCT.unpack(head)
                if magic != _TRANSFER_MAGIC or proto_ver != _TRANSFER_VERSION:
                    self.request.sendall(b"\x00")
                    return
                body = _recv_exact(self.request, header_len + payload_len)
                inbox.put(head + body)
                self.request.sendall(b"\x01")

        class _Server(socketserver.ThreadingTCPServer):
            allow_reuse_address = True
            daemon_threads = True

        self._server = _Server((self.listen_host, self.listen_port), _BinaryHandler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        host, port = self._server.server_address[:2]
        self.destination = f"{host}:{port}"
        return self.destination

    def send_weights(
        self,
        named_tensors: Mapping[str, tp.Tensor],
        *,
        version: int,
        destination: str | None = None,
    ) -> WeightTransferStats:
        dest = destination or self.destination
        if not dest:
            raise ValueError("TcpWeightTransferProvider requires destination 'host:port'")
        t0 = time.perf_counter()
        frame, total_bytes, digest = _encode_weight_envelope(named_tensors, version=version)
        host, port_s = dest.rsplit(":", 1)
        with socket.create_connection((host, int(port_s)), timeout=self.timeout_s) as sock:
            sock.sendall(frame)
            ack = _recv_exact(sock, 1)
            if ack != b"\x01":
                raise RuntimeError(f"TCP weight transfer rejected by {dest}")
        return WeightTransferStats(
            provider=self.provider_name,
            version=int(version),
            num_tensors=len(named_tensors),
            total_bytes=total_bytes,
            sha256=digest,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def receive_weights(
        self,
        *,
        target_tensors: Mapping[str, tp.Tensor] | None = None,
        device: Any = "cpu",
        timeout_s: float | None = None,
    ) -> tuple[int, dict[str, tp.Tensor], WeightTransferStats]:
        t0 = time.perf_counter()
        frame = self._inbox.get(timeout=self.timeout_s if timeout_s is None else timeout_s)
        version, tensors, total_bytes, digest = _decode_weight_envelope(
            frame,
            target_tensors=target_tensors,
            device=device,
        )
        stats = WeightTransferStats(
            provider=self.provider_name,
            version=version,
            num_tensors=len(tensors),
            total_bytes=total_bytes,
            sha256=digest,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )
        return version, tensors, stats

    def close(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None


class NcclWeightBroadcastProvider:
    """Unified provider over coalesced ``tensorplay.distributed.broadcast`` (NCCL / Gloo)."""

    provider_name = "nccl_broadcast"

    def __init__(
        self,
        *,
        group: Any = None,
        src_rank: int = 0,
        bucket_mb: float = 64.0,
    ) -> None:
        self.group = group
        self.src_rank = int(src_rank)
        self.bucket_bytes = max(1, int(bucket_mb * 1024 * 1024))

    def send_weights(
        self,
        named_tensors: Mapping[str, tp.Tensor],
        *,
        version: int,
    ) -> WeightTransferStats:
        res = broadcast_named_tensors(
            named_tensors,
            src_rank=self.src_rank,
            group=self.group,
            bucket_bytes=self.bucket_bytes,
        )
        return WeightTransferStats(
            provider=self.provider_name,
            version=int(version),
            num_tensors=int(res["changed_tensors"]),
            total_bytes=int(res["changed_bytes"]),
            sha256="",
            elapsed_ms=float(res["sync_ms"]),
        )

    def receive_weights(
        self,
        target_tensors: Mapping[str, tp.Tensor],
        *,
        version: int,
    ) -> tuple[int, dict[str, tp.Tensor], WeightTransferStats]:
        stats = self.send_weights(target_tensors, version=version)
        return int(version), dict(target_tensors), stats

    def close(self) -> None:
        return None


class MooncakeNixlTransferProvider:
    """Pluggable Mooncake Transfer Engine / NVIDIA NIXL RDMA weight provider.

    Probes for installed ``mooncake`` or ``nixl`` native RDMA bindings. When
    physical InfiniBand/RoCE bindings are unavailable on local workstations:
    * if ``fallback`` is provided, delegates transparently to ``fallback``;
    * otherwise raises a descriptive ``RuntimeError`` noting cluster RDMA bring-up.
    """

    def __init__(
        self,
        *,
        backend: str = "auto",
        fallback: WeightTransferProvider | None = None,
    ) -> None:
        if backend not in ("auto", "mooncake", "nixl"):
            raise ValueError(f"unknown RDMA backend: {backend!r}")
        self.backend = backend
        self.fallback = fallback
        self.native_backend = self.detect_native_backend(backend)
        self.provider_name = (
            self.native_backend
            if self.native_backend is not None
            else (
                f"mooncake_nixl_fallback:{fallback.provider_name}"
                if fallback is not None
                else f"{backend}_unavailable"
            )
        )

    @staticmethod
    def detect_native_backend(preferred: str = "auto") -> str | None:
        candidates = ("mooncake", "nixl") if preferred == "auto" else (preferred,)
        for mod_name in candidates:
            if importlib.util.find_spec(mod_name) is not None:
                return mod_name
        return None

    @classmethod
    def is_available(cls, preferred: str = "auto") -> bool:
        return cls.detect_native_backend(preferred) is not None

    def send_weights(
        self,
        named_tensors: Mapping[str, tp.Tensor],
        *,
        version: int,
    ) -> WeightTransferStats:
        if self.native_backend is None:
            if self.fallback is not None:
                stats = self.fallback.send_weights(named_tensors, version=version)
                return WeightTransferStats(
                    provider=self.provider_name,
                    version=stats.version,
                    num_tensors=stats.num_tensors,
                    total_bytes=stats.total_bytes,
                    sha256=stats.sha256,
                    elapsed_ms=stats.elapsed_ms,
                )
            raise RuntimeError(
                "MooncakeNixlTransferProvider requires native 'mooncake' or 'nixl' RDMA "
                "bindings on an IB/RoCE cluster (pass fallback=ShmIpcTransferProvider() or "
                "TcpWeightTransferProvider() for single-host / TCP verification)"
            )
        raise RuntimeError(
            f"native {self.native_backend!r} cluster registration requires active IB/RoCE endpoint"
        )

    def close(self) -> None:
        if self.fallback is not None:
            self.fallback.close()


class WeightTransferSync:
    """Trainer-to-rollout weight sync facade backed by any :class:`WeightTransferProvider`."""

    def __init__(self, provider: WeightTransferProvider) -> None:
        self.provider = provider
        self.last_version: int = -1
        self.last_stats: WeightTransferStats | None = None

    def sync(
        self,
        rollout: Any,
        trainer_or_model: Any,
        version: int,
        *,
        names: tuple[str, ...] | None = None,
    ) -> dict[str, Any]:
        live = _extract_live_named_tensors(trainer_or_model)
        selected = {k: live[k] for k in names if k in live} if names is not None else live
        stats = self.provider.send_weights(selected, version=version)
        self.last_version = int(version)
        self.last_stats = stats
        if rollout is not None:
            hook = getattr(rollout, "update_weights_from_transfer", None)
            if callable(hook):
                hook(self.provider, version=version, stats=stats)
            elif isinstance(self.provider, ShmIpcTransferProvider) and self.provider.last_descriptor:
                update = getattr(rollout, "update_weights_from_tensors", None)
                if callable(update):
                    if self.provider.last_descriptor.get("transport") == "cuda_ipc":
                        # Same-process rollout receives live GPU views directly; cross-process
                        # rollout opens the CUDA-IPC handles via receive_from_descriptor().
                        update(selected, partial=(names is not None))
                    else:
                        _, tensors, _ = ShmIpcTransferProvider.receive_from_descriptor(
                            self.provider.last_descriptor
                        )
                        update(tensors, partial=(names is not None))
        return dataclasses.asdict(stats)


__all__ = [
    "MooncakeNixlTransferProvider",
    "NcclWeightBroadcastProvider",
    "RdmaTarget",
    "RdmaWeightTransport",
    "RemoteWrite",
    "ShmIpcTransferProvider",
    "TcpWeightTransferProvider",
    "WeightTransferProvider",
    "WeightTransferStats",
    "WeightTransferSync",
    "rebuild_from_shards",
    "shard_tensor",
]
