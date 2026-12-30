# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for Pangu-Infra DeviceTensorCache and EP AlltoAllV weight sync in megaRL."""

from __future__ import annotations

import pytest
import tensorplay as tp
from megarl.gpu_sync import (
    DeviceTensorCache,
    EpAlltoAllVWeightSync,
    sync_expert_weights_alltoallv,
)
from megarl.moe import plan_ep_alltoallv_transfer

DEVICES = ["cpu"] + (["cuda"] if tp.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
def test_device_tensor_cache_graph_safe_inplace_updates(device: str) -> None:
    cache = DeviceTensorCache()
    w1_v1 = tp.ones((16, 32), device=device, dtype=tp.float32)
    w2_v1 = tp.full((32,), 2.0, device=device, dtype=tp.float32)

    pub1 = cache.publish({"layer.weight": w1_v1, "layer.bias": w2_v1}, version=1)
    assert pub1["ok"] is True
    assert pub1["allocations"] == 2
    assert pub1["reused_copies"] == 0

    ptr_w1 = cache.get("layer.weight").data_ptr()
    ptr_w2 = cache.get("layer.bias").data_ptr()

    # Version 2: must reuse exact same device addresses (Graph-safe, 0 reallocs).
    w1_v2 = tp.full((16, 32), 5.0, device=device, dtype=tp.float32)
    w2_v2 = tp.full((32,), 7.0, device=device, dtype=tp.float32)
    pub2 = cache.publish({"layer.weight": w1_v2, "layer.bias": w2_v2}, version=2)
    assert pub2["allocations"] == 2
    assert pub2["reused_copies"] == 2
    assert cache.get("layer.weight").data_ptr() == ptr_w1
    assert cache.get("layer.bias").data_ptr() == ptr_w2

    # Apply directly into rollout target tensors preserving rollout data_ptr.
    rollout_targets = {
        "layer.weight": tp.zeros((16, 32), device=device, dtype=tp.float32),
        "layer.bias": tp.zeros((32,), device=device, dtype=tp.float32),
    }
    r_ptr = rollout_targets["layer.weight"].data_ptr()
    res = cache.apply_to(rollout_targets)
    assert res["applied_tensors"] == 2
    assert rollout_targets["layer.weight"].data_ptr() == r_ptr
    assert tp.allclose(rollout_targets["layer.weight"], w1_v2)
    assert tp.allclose(rollout_targets["layer.bias"], w2_v2)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    ("num_experts", "src_ep", "dst_ep"),
    [(8, 4, 4), (8, 4, 2), (8, 2, 4), (8, 4, 1)],
)
def test_ep_alltoallv_zero_redundancy_resharding(
    device: str, num_experts: int, src_ep: int, dst_ep: int
) -> None:
    tp.manual_seed(99)
    world_size = max(src_ep, dst_ep)
    full_experts = tp.randn((num_experts, 8, 12), device=device, dtype=tp.float32)
    src_per = num_experts // src_ep
    dst_per = num_experts // dst_ep

    # Verify total experts transferred == num_experts (zero redundancy!).
    plan = plan_ep_alltoallv_transfer(num_experts, src_ep, dst_ep)
    assert sum(sl.count for sl in plan) == num_experts

    # Simulate exact collective AlltoAllV across all ranks in-process.
    send_by_rank: dict[int, tuple[tp.Tensor, list[int], list[int]]] = {}
    recv_targets: dict[int, tp.Tensor] = {}

    def _make_local(r: int) -> tp.Tensor:
        if r < src_ep:
            return full_experts[r * src_per : (r + 1) * src_per].clone()
        return tp.empty((0, 8, 12), device=device, dtype=tp.float32)

    # Pass 1: record every rank's send buffer & splits, then route slices directly.
    recorded: dict[int, tuple[tp.Tensor, list[int], list[int]]] = {}
    syncer = EpAlltoAllVWeightSync(num_experts=num_experts, src_ep_size=src_ep, dst_ep_size=dst_ep)

    def _record_alltoall(rank_id: int):
        def _fn(recv_buf, send_buf, output_split_sizes, input_split_sizes, group=None):
            recorded[rank_id] = (send_buf.clone(), list(input_split_sizes), list(output_split_sizes))
        return _fn

    for r in range(world_size):
        sync_expert_weights_alltoallv(
            _make_local(r),
            num_experts=num_experts,
            src_ep_size=src_ep,
            dst_ep_size=dst_ep,
            rank=r,
            world_size=world_size,
            all_to_all_single_fn=_record_alltoall(r),
        )

    # Pass 2: replay exact AlltoAllV exchange using recorded peer send buffers.
    def _replay_alltoall(rank_id: int):
        def _fn(recv_buf, send_buf, output_split_sizes, input_split_sizes, group=None):
            parts = []
            for src_r in range(world_size):
                peer_send, peer_in_splits, _ = recorded[src_r]
                off = sum(peer_in_splits[:rank_id])
                cnt = peer_in_splits[rank_id]
                assert cnt == output_split_sizes[src_r]
                if cnt > 0:
                    parts.append(peer_send[off : off + cnt])
            if parts:
                recv_buf.copy_(tp.cat(parts, dim=0))
        return _fn

    for r in range(world_size):
        syncer.all_to_all_single_fn = _replay_alltoall(r)
        got = syncer.sync_tensor(_make_local(r), rank=r, world_size=world_size)
        if r < dst_ep:
            expected = full_experts[r * dst_per : (r + 1) * dst_per]
            assert got.shape == expected.shape
            assert tp.allclose(got, expected, atol=0.0, rtol=0.0)
        else:
            assert got.shape[0] == 0
