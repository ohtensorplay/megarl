# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""GPU-direct weight synchronization tests (CUDA-IPC cross-process + NCCL broadcast)."""

from __future__ import annotations

import multiprocessing as mp

import pytest
import tensorplay as tp

from megarl.gpu_sync import (
    CudaIpcPayload,
    CudaIpcWeightSync,
    NcclWeightSync,
    broadcast_named_tensors,
    export_cuda_ipc_handles,
    open_cuda_ipc_tensors,
)


def _ipc_consumer_worker(payload_dict: dict, out_q) -> None:
    import tensorplay as tp

    from megarl.gpu_sync import CudaIpcPayload, open_cuda_ipc_tensors

    payload = CudaIpcPayload.from_dict(payload_dict)
    tensors = open_cuda_ipc_tensors(payload)
    tp.cuda.synchronize()
    result = {
        name: {
            "device": tensor.device.type,
            "shape": list(tensor.shape),
            "values": tensor.float().cpu().tolist(),
        }
        for name, tensor in tensors.items()
    }
    out_q.put(result)


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_cuda_ipc_cross_process_zero_cpu_copy() -> None:
    """Export GPU tensors via TensorPlay native CUDA-IPC and open in a spawned child."""
    w0 = tp.tensor([[1.25, -2.5], [3.0, 0.5]], dtype=tp.float32, device="cuda:0")
    w1 = tp.tensor([10.0, 20.0, 30.0], dtype=tp.bfloat16, device="cuda:0")

    payload, keep_alive = export_cuda_ipc_handles(
        {"model.w0": w0, "model.w1": w1}, version=3, partial=True
    )
    wire = payload.to_dict()
    assert wire["version"] == 3
    assert wire["partial"] is True
    assert len(wire["handles"]) == 2
    assert payload.total_bytes == 4 * 4 + 3 * 2

    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    proc = ctx.Process(target=_ipc_consumer_worker, args=(wire, q))
    proc.start()
    try:
        received = q.get(timeout=30)
        proc.join(timeout=15)
        assert proc.exitcode == 0
    finally:
        keep_alive.clear()
        if proc.is_alive():
            proc.terminate()

    assert received["model.w0"]["device"] == "cuda"
    assert received["model.w0"]["values"] == [[1.25, -2.5], [3.0, 0.5]]
    assert received["model.w1"]["device"] == "cuda"
    assert received["model.w1"]["values"] == [10.0, 20.0, 30.0]


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required")
def test_cuda_ipc_weight_sync_inproc_and_ipc_hooks() -> None:
    """Verify CudaIpcWeightSync preserves data_ptr() on GPU without CPU staging."""
    src_model = tp.nn.Linear(8, 4, bias=True, device="cuda:0", dtype=tp.bfloat16)
    dst_model = tp.nn.Linear(8, 4, bias=True, device="cuda:0", dtype=tp.bfloat16)
    with tp.no_grad():
        dst_model.weight.zero_()
        dst_model.bias.zero_()
    weight_ptr_before = dst_model.weight.data_ptr()

    class _DirectGpuRollout:
        def update_weights_from_tensors(self, tensors, *, partial=False, compute_digest=False):
            with tp.no_grad():
                for name, tensor in tensors.items():
                    assert tensor.device.type == "cuda"
                    dict(dst_model.named_parameters())[name].copy_(tensor)
            return {"ok": True, "partial": partial}

    sync = CudaIpcWeightSync(compute_digest=False)
    stats = sync.sync(_DirectGpuRollout(), src_model, version=1)
    assert stats["ok"] is True
    assert stats["transport"] == "cuda_direct_inproc"
    assert stats["changed_tensors"] == 2
    assert dst_model.weight.data_ptr() == weight_ptr_before
    assert float((dst_model.weight - src_model.weight).abs().max().item()) == 0.0

    # Also test the explicit CUDA-IPC hook path (same-process roundtrip + JSON wire).
    seen_payloads: list[CudaIpcPayload] = []

    class _IpcRollout:
        def update_weights_from_cuda_ipc(self, payload, *, compute_digest=False):
            seen_payloads.append(CudaIpcPayload.from_dict(payload.to_dict()))
            return {"ok": True}

    stats_ipc = sync.sync(_IpcRollout(), src_model, version=2, names=("weight",))
    assert stats_ipc["transport"] == "cuda_ipc"
    assert stats_ipc["partial"] is True
    assert stats_ipc["changed_tensors"] == 1
    assert len(seen_payloads) == 1
    assert seen_payloads[0].handles[0].name == "weight"


def test_nccl_broadcast_coalesced_bucketing_with_mock_dist(monkeypatch) -> None:
    """Verify broadcast_named_tensors coalesces by dtype & preserves tensor addresses."""
    import tensorplay.distributed as dist

    broadcast_calls: list[tuple[int, str, int]] = []
    sent_buckets: list[tp.Tensor] = []

    src_tensors = {
        "a": tp.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=tp.float32),
        "b": tp.tensor([5.0, 6.0], dtype=tp.float32),
        "c": tp.tensor([7.0, 8.0], dtype=tp.bfloat16),
    }
    dst_tensors = {
        "a": tp.zeros_like(src_tensors["a"]),
        "b": tp.zeros_like(src_tensors["b"]),
        "c": tp.zeros_like(src_tensors["c"]),
    }
    dst_ptrs = {k: v.data_ptr() for k, v in dst_tensors.items()}

    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)

    # Rank 0 (sender)
    monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)

    def _fake_bcast_src(bucket, src=0, group=None):
        broadcast_calls.append((int(bucket.numel()), str(bucket.dtype), src))
        sent_buckets.append(bucket.clone())

    monkeypatch.setattr(dist, "broadcast", _fake_bcast_src)
    send_stats = broadcast_named_tensors(src_tensors, src_rank=0, bucket_bytes=1024)
    # Two dtypes (bfloat16, float32) -> 2 coalesced buckets instead of 3 launches!
    assert send_stats["buckets"] == 2
    assert len(sent_buckets) == 2

    # Rank 1 (receiver)
    monkeypatch.setattr(dist, "get_rank", lambda group=None: 1)
    recv_iter = iter(sent_buckets)

    def _fake_bcast_dst(bucket, src=0, group=None):
        bucket.copy_(next(recv_iter))

    monkeypatch.setattr(dist, "broadcast", _fake_bcast_dst)
    sync = NcclWeightSync(src_rank=0, bucket_mb=1.0)
    recv_stats = sync.sync(None, dst_tensors, version=5)
    assert recv_stats["version"] == 5
    assert recv_stats["buckets"] == 2
    for key in src_tensors:
        assert dst_tensors[key].data_ptr() == dst_ptrs[key]
        assert float((dst_tensors[key].float() - src_tensors[key].float()).abs().max().item()) == 0.0
