# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for megaRL search-evidence integration and locked TensorWeightSync."""

from __future__ import annotations

from pathlib import Path

import pytest
import tensorplay as tp
import tensorplay.nn as nn
from megainfer.contracts.search import EvidenceError, EvidenceLedger, HardwareTarget
from tp_observability import MetricRegistry

from megarl.observability import Telemetry
from megarl.search import (
    benchmark_sync_candidate,
    build_locked_tensor_weight_sync,
    default_rl_sync_search_space,
    seal_rl_sync_lock,
)


class _DummyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(4, 4, bias=False)

    def hf_named_tensors(self) -> dict[str, tp.Tensor]:
        return {"model.proj.weight": self.proj.weight.detach()}


class _DummyRollout:
    def __init__(self) -> None:
        self.updates: list[dict[str, object]] = []

    def update_weights_from_tensors(
        self,
        tensors: dict[str, tp.Tensor],
        *,
        partial: bool = False,
        compute_digest: bool = True,
    ) -> dict[str, object]:
        payload = {
            "ok": True,
            "partial": partial,
            "compute_digest": compute_digest,
            "num_tensors": len(tensors),
        }
        self.updates.append(payload)
        return payload


def test_rl_sync_search_telemetry_and_evidence_lock(tmp_path: Path) -> None:
    tp.manual_seed(0)
    model = _DummyModel()
    rollout = _DummyRollout()
    hw = HardwareTarget(accelerator="cpu", device_name="ci", world_size=1)
    space = default_rl_sync_search_space()
    reg = MetricRegistry()
    telemetry = Telemetry(registry=reg, prefix="megarl")
    ledger = EvidenceLedger(tmp_path / "rl_trials.jsonl", registry=reg)

    def bump(m: _DummyModel) -> None:
        with tp.no_grad():
            m.proj.weight.add_(0.01)

    base = benchmark_sync_candidate(
        candidate_id="base-0",
        params={"sparse": False, "compute_digest": True, "abort_inflight": False},
        model=model,
        mutate_fn=bump,
        rollout=rollout,
        hardware=hw,
        model_digest="c" * 64,
        workload_signature="grpo_sync",
        space=space,
        proposer="baseline",
        ledger=ledger,
        telemetry=telemetry,
    )
    assert base.passed

    cand = benchmark_sync_candidate(
        candidate_id="cand-1",
        params={"sparse": True, "compute_digest": True, "abort_inflight": True},
        model=model,
        mutate_fn=bump,
        rollout=rollout,
        hardware=hw,
        model_digest="c" * 64,
        workload_signature="grpo_sync",
        space=space,
        proposer="agent",
        baseline=base,
        ledger=ledger,
        telemetry=telemetry,
    )
    assert cand.passed

    lock, lock_path = seal_rl_sync_lock(ledger, tmp_path / "rl_evidence.lock.json")
    assert len(lock.entries) == 1

    sync = build_locked_tensor_weight_sync(
        lock_path,
        hardware=hw,
        model_digest="c" * 64,
        workload_signature="grpo_sync",
        telemetry=telemetry,
    )
    assert sync.compute_digest is True

    prom = telemetry.render_prometheus()
    assert "megarl_evidence_lock_loaded 1" in prom
    assert "megarl_search_trials" in prom

    # Tampered lock triggers evidence_lock_drift counter
    lock_path.write_text('{"schema_version": 1, "domain": "bad", "entries": [], "lock_digest": "' + "0" * 64 + '"}', encoding="utf-8")
    with pytest.raises(EvidenceError):
        build_locked_tensor_weight_sync(
            lock_path,
            hardware=hw,
            model_digest="c" * 64,
            workload_signature="grpo_sync",
            telemetry=telemetry,
        )
    assert "megarl_evidence_lock_drift 1" in telemetry.render_prometheus()
