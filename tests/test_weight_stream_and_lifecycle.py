# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for canonical WeightDeltaStream (MGWS v1) and UnifiedRuntimeLifecycle."""

from __future__ import annotations

import pytest
import tensorplay as tp
import tensorplay.nn as nn
from tensorplay.serve import GraphRuntime, GraphRuntimeConfig

from megarl import (
    WEIGHT_STREAM_MAGIC,
    UnifiedRuntimeLifecycle,
    WeightDeltaStream,
    WeightStreamError,
    WeightStreamFrame,
    WeightStreamKind,
)
from megarl.quant import QuantConfig, deserialize_quantized_delta, quantize_snapshot, quantized_delta, serialize_quantized_delta
from megarl.weights import (
    DigestMismatch,
    TensorState,
    WeightSnapshot,
    compute_delta,
    deserialize_delta,
    deserialize_tensor_states,
    serialize_delta,
    serialize_tensor_states,
)


def test_weight_delta_stream_unifies_all_frame_kinds():
    s0 = WeightSnapshot.from_tensors(
        {"w": TensorState("w", (2, 2), "float32", b"\x00" * 16)},
        version=0,
    )
    s1 = WeightSnapshot.from_tensors(
        {"w": TensorState("w", (2, 2), "float32", b"\x01" * 16)},
        version=1,
    )
    delta = compute_delta(s0, s1)
    delta_bytes = serialize_delta(delta)
    tensor_bytes = serialize_tensor_states(s1)
    handle_bytes = WeightDeltaStream.pack_gpu_handle(
        transport="cuda_ipc", version=1, handles={"w": {"offset": 0}}, digest=s1.digest
    )

    assert delta_bytes.startswith(WEIGHT_STREAM_MAGIC)
    assert tensor_bytes.startswith(WEIGHT_STREAM_MAGIC)
    assert handle_bytes.startswith(WEIGHT_STREAM_MAGIC)

    assert deserialize_delta(delta_bytes) == delta
    assert deserialize_tensor_states(tensor_bytes) == s1.tensors

    decoded_handle = WeightDeltaStream.decode_frame(
        handle_bytes, expected_kind=WeightStreamKind.GPU_HANDLE
    )
    assert decoded_handle.version == 1
    assert decoded_handle.metadata["transport"] == "cuda_ipc"

    # Quantized delta also travels over MGWS v1
    q_cfg = QuantConfig(mode="nvfp4")
    w0 = tp.zeros((1, 16), dtype=tp.float32)
    w1 = tp.ones((1, 16), dtype=tp.float32)
    qs0 = quantize_snapshot(
        WeightSnapshot.from_tensors(
            {"q": TensorState("q", (1, 16), "float32", bytes(memoryview(w0.view(tp.uint8).numpy()).cast("B")))},
            version=0,
        ),
        q_cfg,
    )
    qs1 = quantize_snapshot(
        WeightSnapshot.from_tensors(
            {"q": TensorState("q", (1, 16), "float32", bytes(memoryview(w1.view(tp.uint8).numpy()).cast("B")))},
            version=1,
        ),
        q_cfg,
    )
    qd = quantized_delta(qs0, qs1)
    q_bytes = serialize_quantized_delta(qd)
    assert q_bytes.startswith(WEIGHT_STREAM_MAGIC)
    assert deserialize_quantized_delta(q_bytes) == qd

    # Multi-frame stream roundtrip
    stream = WeightDeltaStream.encode_stream(
        [
            WeightDeltaStream.decode_frame(delta_bytes),
            WeightDeltaStream.decode_frame(tensor_bytes),
            decoded_handle,
        ]
    )
    kinds = [f.kind for f in WeightDeltaStream.iter_stream(stream)]
    assert kinds == [
        WeightStreamKind.DELTA,
        WeightStreamKind.TENSOR,
        WeightStreamKind.GPU_HANDLE,
    ]

    # Corruption is rejected
    bad = bytearray(delta_bytes)
    bad[-1] ^= 0xFF
    with pytest.raises(DigestMismatch):
        deserialize_delta(bytes(bad))
    with pytest.raises(WeightStreamError):
        WeightDeltaStream.decode_frame(bytes(bad))


def test_unified_runtime_lifecycle_coordinates_token_and_graph_runtimes():
    events: list[str] = []

    class _FakeTokenRuntime:
        def sleep(self, *, level: int = 1) -> None:
            events.append(f"token:sleep:{level}")

        def wake(self) -> None:
            events.append("token:wake")

    model = nn.Linear(4, 2)
    graph_rt = GraphRuntime(
        model,
        GraphRuntimeConfig(device="cpu", backend="eager", use_accelerator_graph=False),
    )
    graph_rt.register_allocator_hook(
        on_sleep=lambda _rt: events.append("graph:sleep"),
        on_wake=lambda _rt: events.append("graph:wake"),
    )

    x = tp.randn(2, 4)
    y_before = graph_rt.infer(x).clone()

    lifecycle = UnifiedRuntimeLifecycle.for_runtimes(
        token_runtime=_FakeTokenRuntime(),
        graph_runtime=graph_rt,
        sleep_level=2,
        offload_graph_weights=True,
    )
    pause_ack = lifecycle.apply("pause", epoch=1, offload=True, drain_ms=1000)
    assert pause_ack["ok"] is True
    assert pause_ack["phase"] == "offloaded"
    assert events == ["token:sleep:2", "graph:sleep"]

    resume_ack = lifecycle.apply("resume", epoch=2, offload=False, drain_ms=1000)
    assert resume_ack["ok"] is True
    assert resume_ack["phase"] == "running"
    assert events == ["token:sleep:2", "graph:sleep", "graph:wake", "token:wake"]

    y_after = graph_rt.infer(x)
    assert float((y_after - y_before).abs().max().item()) == 0.0
    graph_rt.close()
