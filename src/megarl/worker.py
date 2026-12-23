"""Python GPU worker behind the Rust rollout gateway.

It speaks only versioned MGRL frames: metadata in, metadata out. The heavy
generation loop runs here (megaInfer `Engine` is Python), while HTTP, validation,
routing and coordination stay in Rust.
"""

from __future__ import annotations

import json
import socketserver
import struct
import threading
import time
from typing import Any

from . import megarl_rs as native
from .contracts import (
    LifecycleAck,
    LifecycleCommand,
    WeightUpdate,
    WeightUpdateAck,
    decode as decode_contract,
    encode,
)
from .lifecycle import EngineLifecycle
from .rollout import RolloutService

ZERO_LENGTH = struct.pack(">I", 0)


def _recv_exact(sock, size: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < size:
        chunk = sock.recv(size - len(chunks))
        if not chunk:
            raise EOFError("worker connection closed")
        chunks.extend(chunk)
    return bytes(chunks)


class FrameHandler(socketserver.BaseRequestHandler):
    def _send_frame(self, frame: bytes) -> None:
        self.request.sendall(struct.pack(">I", len(frame)) + frame)

    def handle(self) -> None:
        try:
            while True:
                head = self.request.recv(4)
                if not head or len(head) < 4:
                    break
                size = struct.unpack(">I", head)[0]
                if size == 0:
                    break
                frame = _recv_exact(self.request, size)
                kind, payload_json = native.decode(frame)
                if kind == "RolloutRequest":
                    _, request = decode_contract(frame)
                    lifecycle = self.server.lifecycle
                    if lifecycle is not None:
                        with lifecycle.generation():
                            for record in self.server.rollout.generate(request):
                                self._send_frame(encode(record))
                    else:
                        for record in self.server.rollout.generate(request):
                            self._send_frame(encode(record))
                elif kind == "LifecycleCommand":
                    command = LifecycleCommand(**json.loads(payload_json))
                    result = self.server.lifecycle.apply(
                        command.action,
                        epoch=command.epoch,
                        offload=command.offload,
                        drain_ms=command.drain_ms,
                    )
                    self._send_frame(
                        encode(
                            LifecycleAck(
                                request_id=command.request_id,
                                epoch=result["epoch"],
                                action=result["action"],
                                ok=result["ok"],
                                phase=result["phase"],
                                drained=result["drained"],
                                error=result["error"],
                                elapsed_ms=result["elapsed_ms"],
                            )
                        )
                    )
                elif kind == "WeightUpdate":
                    data = json.loads(payload_json)
                    update = WeightUpdate(**data)
                    started = time.perf_counter()
                    barrier_ms = 0
                    error: str | None = None
                    apply_started: float | None = None
                    try:
                        if update.abort_inflight:
                            abort = getattr(
                                self.server.rollout, "abort_inflight", None
                            )
                            if abort is None:
                                raise RuntimeError(
                                    "rollout does not support abort_inflight"
                                )
                            abort()
                        # Only an explicitly fenced engine has a barrier to time.
                        lifecycle = self.server.lifecycle
                        if (
                            lifecycle is not None
                            and lifecycle.snapshot().phase != "running"
                        ):
                            fenced = time.perf_counter()
                            lifecycle.wait_drained(timeout_ms=5_000)
                            barrier_ms = int(
                                (time.perf_counter() - fenced) * 1000
                            )
                        if update.transport in ("shm", "tensor"):
                            if not update.shm_name:
                                raise ValueError(
                                    "missing shm_name for shared-memory update"
                                )
                            from .weights import SharedMemoryTransport

                            # Broadcast fan-out has one shared segment per
                            # update; let the gateway client own its lifetime
                            # so every worker can read the same frame.
                            if update.transport == "shm":
                                from .weights import apply_weight_delta_to_rollout

                                delta = SharedMemoryTransport().receive(
                                    update.shm_name, unlink=False
                                )
                                if update.digest and delta.digest != update.digest:
                                    raise ValueError(
                                        "received delta digest does not match "
                                        "expected digest"
                                    )
                                apply_started = time.perf_counter()
                                apply_weight_delta_to_rollout(
                                    self.server.rollout,
                                    delta,
                                    compute_digest=not update.trusted_digest,
                                )
                            else:
                                from .weights import (
                                    deserialize_tensor_states,
                                    tensor_states_to_tensors,
                                )

                                payload = SharedMemoryTransport().receive_bytes(
                                    update.shm_name, unlink=False
                                )
                                states = deserialize_tensor_states(payload)
                                tensors = tensor_states_to_tensors(states)
                                apply_started = time.perf_counter()
                                self.server.rollout.update_weights_from_tensors(
                                    tensors,
                                    expected_digest=update.digest or None,
                                    partial=update.partial,
                                    compute_digest=not update.trusted_digest,
                                )
                        else:
                            if not update.path:
                                raise ValueError("missing checkpoint path")
                            apply_started = time.perf_counter()
                            kwargs: dict[str, Any] = {
                                "expected_digest": update.digest or None,
                            }
                            if update.trusted_digest:
                                kwargs["compute_digest"] = False
                            self.server.rollout.reload_weights(
                                update.path, **kwargs
                            )
                    except Exception as exc:  # reported in the ack, then raised
                        error = str(exc)
                    apply_ms = (
                        int((time.perf_counter() - apply_started) * 1000)
                        if apply_started is not None
                        else 0
                    )
                    total_ms = int((time.perf_counter() - started) * 1000)
                    transfer_ms = max(0, total_ms - apply_ms - barrier_ms)
                    self._send_frame(
                        encode(
                            WeightUpdateAck(
                                request_id=update.to_version,
                                ok=error is None,
                                pause_ms=0,
                                barrier_ms=barrier_ms,
                                transfer_ms=transfer_ms,
                                apply_ms=apply_ms,
                                total_ms=total_ms,
                                error=error,
                            )
                        )
                    )
                    if error is not None:
                        self.request.sendall(ZERO_LENGTH)
                        return
                elif kind == "HealthCheck":
                    # Echo the nonce without touching the rollout engine so the
                    # gateway can prove this worker is responsive right now.
                    probe = json.loads(payload_json)["probe"]
                    self._send_frame(
                        native.encode("HealthCheck", json.dumps({"probe": probe, "ok": True}))
                    )
                else:
                    break
                self.request.sendall(ZERO_LENGTH)
        except (EOFError, ConnectionError, OSError):
            return


class FrameTCPServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        address,
        rollout: RolloutService,
        lifecycle: EngineLifecycle | None = None,
    ) -> None:
        self.rollout = rollout
        self.lifecycle = lifecycle
        super().__init__(address, FrameHandler)


class FrameWorker:
    def __init__(
        self,
        rollout: RolloutService,
        host: str = "127.0.0.1",
        port: int = 0,
        lifecycle: EngineLifecycle | None = None,
    ) -> None:
        self.server = FrameTCPServer((host, port), rollout, lifecycle)
        self.thread: threading.Thread | None = None

    @property
    def address(self) -> str:
        host, port = self.server.server_address[:2]
        return f"{host}:{port}"

    def start(self) -> str:
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return self.address

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        if self.thread is not None:
            self.thread.join(timeout=5)
