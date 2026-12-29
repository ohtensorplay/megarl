# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Cross-process verification for megaRL weight transfer providers."""

from __future__ import annotations

import gc
import multiprocessing as mp
import socket

import pytest
import tensorplay as tp
import tensorplay.nn as nn

from megarl import (
    MooncakeNixlTransferProvider,
    NcclWeightBroadcastProvider,
    ShmIpcTransferProvider,
    TcpWeightTransferProvider,
    WeightTransferSync,
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _shm_receiver_proc(desc: dict, out_q: mp.Queue) -> None:
    target = {
        "w1": tp.zeros((8, 16), dtype=tp.float32),
        "w2": tp.zeros((16,), dtype=tp.float32),
    }
    ptr_before = (int(target["w1"].data_ptr()), int(target["w2"].data_ptr()))
    version, received, stats = ShmIpcTransferProvider.receive_from_descriptor(
        desc, target_tensors=target, unlink=False
    )
    ptr_after = (int(received["w1"].data_ptr()), int(received["w2"].data_ptr()))
    out_q.put(
        (
            version,
            stats.provider,
            stats.sha256,
            ptr_before == ptr_after,
            received["w1"].tolist(),
            received["w2"].tolist(),
        )
    )


def test_shm_ipc_transfer_cross_process_exact() -> None:
    tp.manual_seed(101)
    src = {
        "w1": tp.randn((8, 16), dtype=tp.float32),
        "w2": tp.randn((16,), dtype=tp.float32),
    }
    provider = ShmIpcTransferProvider(prefer_cuda_ipc=False)
    try:
        stats = provider.send_weights(src, version=7)
        assert stats.provider == "shm_ipc"
        assert stats.version == 7
        assert stats.num_tensors == 2
        assert provider.last_descriptor is not None

        ctx = mp.get_context("spawn")
        q: mp.Queue = ctx.Queue()
        p = ctx.Process(target=_shm_receiver_proc, args=(provider.last_descriptor, q))
        p.start()
        p.join(timeout=30)
        assert p.exitcode == 0

        ver, prov, digest, same_ptrs, w1_list, w2_list = q.get(timeout=5)
        assert ver == 7
        assert prov == "shm_ipc"
        assert digest == stats.sha256
        assert same_ptrs is True
        assert float((tp.tensor(w1_list) - src["w1"]).abs().max().item()) == 0.0
        assert float((tp.tensor(w2_list) - src["w2"]).abs().max().item()) == 0.0
    finally:
        provider.close()


def _tcp_receiver_proc(addr_q: mp.Queue, out_q: mp.Queue) -> None:
    receiver = TcpWeightTransferProvider(listen_host="127.0.0.1", listen_port=0)
    try:
        addr = receiver.start_receiver()
        addr_q.put(addr)
        target = {
            "layer.weight": tp.zeros((6, 12), dtype=tp.float32),
            "layer.bias": tp.zeros((6,), dtype=tp.float32),
        }
        version, received, stats = receiver.receive_weights(target_tensors=target, timeout_s=20.0)
        out_q.put(
            (
                version,
                stats.provider,
                stats.sha256,
                received["layer.weight"].tolist(),
                received["layer.bias"].tolist(),
            )
        )
    finally:
        receiver.close()


def test_tcp_weight_transfer_cross_process_exact() -> None:
    tp.manual_seed(202)
    src = {
        "layer.weight": tp.randn((6, 12), dtype=tp.float32),
        "layer.bias": tp.randn((6,), dtype=tp.float32),
    }
    ctx = mp.get_context("spawn")
    addr_q: mp.Queue = ctx.Queue()
    out_q: mp.Queue = ctx.Queue()
    proc = ctx.Process(target=_tcp_receiver_proc, args=(addr_q, out_q))
    proc.start()
    try:
        addr = addr_q.get(timeout=15)
        sender = TcpWeightTransferProvider(destination=addr)
        stats = sender.send_weights(src, version=11)
        assert stats.provider == "tcp_stream"
        assert stats.version == 11

        proc.join(timeout=20)
        assert proc.exitcode == 0
        ver, prov, digest, w_list, b_list = out_q.get(timeout=5)
        assert ver == 11
        assert prov == "tcp_stream"
        assert digest == stats.sha256
        assert float((tp.tensor(w_list) - src["layer.weight"]).abs().max().item()) == 0.0
        assert float((tp.tensor(b_list) - src["layer.bias"]).abs().max().item()) == 0.0
    finally:
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=5)


def _broadcast_worker(rank: int, world: int, port: int, out_q: mp.Queue) -> None:
    import tensorplay.distributed as dist

    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world,
    )
    try:
        tp.manual_seed(303)
        expected = tp.randn((8, 8), dtype=tp.float32)
        tensor = expected.clone() if rank == 0 else tp.zeros((8, 8), dtype=tp.float32)
        ptr_before = int(tensor.data_ptr())
        provider = NcclWeightBroadcastProvider(group=dist.group.WORLD, src_rank=0, bucket_mb=1.0)
        if rank == 0:
            stats = provider.send_weights({"proj.weight": tensor}, version=5)
            out_q.put((rank, stats.version, True, 0.0))
        else:
            ver, rec, _ = provider.receive_weights({"proj.weight": tensor}, version=5)
            ptr_after = int(rec["proj.weight"].data_ptr())
            err = float((rec["proj.weight"] - expected).abs().max().item())
            out_q.put((rank, ver, ptr_before == ptr_after, err))
    finally:
        dist.destroy_process_group()


def test_distributed_broadcast_provider_two_ranks_exact() -> None:
    ctx = mp.get_context("spawn")
    q: mp.Queue = ctx.Queue()
    port = _free_port()
    procs = [ctx.Process(target=_broadcast_worker, args=(r, 2, port, q)) for r in range(2)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=45)
        assert p.exitcode == 0

    results = sorted([q.get(timeout=5) for _ in range(2)], key=lambda row: row[0])
    assert results[0] == (0, 5, True, 0.0)
    assert results[1][0] == 1 and results[1][1] == 5
    assert results[1][2] is True  # in-place data_ptr preserved
    assert results[1][3] == 0.0


def test_mooncake_nixl_provider_contract_and_fallback() -> None:
    assert MooncakeNixlTransferProvider.is_available() is False
    strict = MooncakeNixlTransferProvider(backend="auto", fallback=None)
    with pytest.raises(RuntimeError, match="mooncake.*nixl"):
        strict.send_weights({"w": tp.ones((4, 4))}, version=1)

    receiver = TcpWeightTransferProvider(listen_host="127.0.0.1", listen_port=0)
    try:
        addr = receiver.start_receiver()
        fallback = TcpWeightTransferProvider(destination=addr)
        provider = MooncakeNixlTransferProvider(backend="mooncake", fallback=fallback)
        src = {"w": tp.arange(16, dtype=tp.float32).reshape(4, 4)}
        stats = provider.send_weights(src, version=3)
        assert "mooncake_nixl_fallback" in stats.provider
        ver, rec, _ = receiver.receive_weights(timeout_s=10.0)
        assert ver == 3
        assert float((rec["w"] - src["w"]).abs().max().item()) == 0.0
    finally:
        receiver.close()


def _cuda_ipc_receiver_proc(desc: dict, out_q: mp.Queue) -> None:
    target = {
        "weight": tp.zeros((8, 16), device="cuda", dtype=tp.float32),
        "bias": tp.zeros((8,), device="cuda", dtype=tp.float32),
    }
    ptr_before = int(target["weight"].data_ptr())
    version, rec, stats = ShmIpcTransferProvider.receive_from_descriptor(
        desc, target_tensors=target
    )
    ptr_after = int(rec["weight"].data_ptr())
    out_q.put(
        (
            version,
            stats.provider,
            ptr_before == ptr_after,
            rec["weight"].to("cpu").tolist(),
            rec["bias"].to("cpu").tolist(),
        )
    )


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA required for CUDA-IPC check")
def test_shm_ipc_cuda_and_weight_transfer_sync() -> None:
    tp.manual_seed(404)
    model = nn.Linear(16, 8, device="cuda", dtype=tp.float32)

    class _DummyRollout:
        def __init__(self) -> None:
            self.received: dict[str, tp.Tensor] = {}

        def update_weights_from_tensors(self, tensors, *, partial=False):
            self.received = {k: v.clone() for k, v in tensors.items()}

    provider = ShmIpcTransferProvider(prefer_cuda_ipc=True)
    try:
        sync = WeightTransferSync(provider)
        rollout = _DummyRollout()
        out = sync.sync(rollout, model, version=9)
        assert out["provider"] == "cuda_ipc"
        assert out["version"] == 9
        assert "weight" in rollout.received
        assert float((rollout.received["weight"] - model.weight).abs().max().item()) == 0.0
        assert provider.last_descriptor is not None

        # Also verify real cross-process CUDA-IPC handle opening on GPU!
        ctx = mp.get_context("spawn")
        q: mp.Queue = ctx.Queue()
        p = ctx.Process(target=_cuda_ipc_receiver_proc, args=(provider.last_descriptor, q))
        p.start()
        p.join(timeout=30)
        assert p.exitcode == 0
        ver, prov, same_ptr, w_list, b_list = q.get(timeout=5)
        assert ver == 9
        assert prov == "cuda_ipc"
        assert same_ptr is True
        assert float((tp.tensor(w_list) - model.weight.to("cpu")).abs().max().item()) == 0.0
        assert float((tp.tensor(b_list) - model.bias.to("cpu")).abs().max().item()) == 0.0
    finally:
        provider.close()
        del model
        gc.collect()
        tp.cuda.empty_cache()
