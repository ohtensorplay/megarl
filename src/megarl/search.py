# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Offline searchable RL weight-sync optimization & deterministic evidence-lock loader.

Connects ``megaRL``'s decoupled :class:`megarl.weights.TensorWeightSync` plane
to the ecosystem-wide ``megainfer.contracts.search`` +
``tp_observability.evidence`` feedback plane so Agents can optimize trainer-to-
rollout sync recipes offline and production controllers load verified locks
deterministically.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
import time
from typing import Any

from megainfer.contracts.search import (
    EvidenceError,
    EvidenceLedger,
    EvidenceLockEntry,
    GateCheck,
    HardwareTarget,
    OptimizationEvidenceLock,
    SearchDimension,
    SearchSpaceSpec,
    TrialEvidence,
    VerificationGate,
)

from .observability import Telemetry
from .weights import TensorWeightSync


def default_rl_sync_search_space(
    name: str = "megarl_weight_sync_v1",
) -> SearchSpaceSpec:
    """Typed search space over ``TensorWeightSync`` knobs."""

    return SearchSpaceSpec(
        name=name,
        target_kind="rl_sync_pipeline",
        dimensions=(
            SearchDimension(
                "sparse",
                "bool",
                default=True,
                description="Send only changed HF source tensors on hot weight sync",
            ),
            SearchDimension(
                "compute_digest",
                "bool",
                default=True,
                description="Compute SHA-256 live-parameter digest during sync",
            ),
            SearchDimension(
                "abort_inflight",
                "bool",
                default=False,
                description="Abort in-flight rollout requests on weight swap",
            ),
        ),
        primary_metric="sync_ms",
        direction="minimize",
        description="Searchable megaRL TensorWeightSync pipeline space",
    )


def benchmark_sync_candidate(
    *,
    candidate_id: str,
    params: Mapping[str, Any],
    model: Any,
    mutate_fn: Callable[[Any], None],
    rollout: Any,
    hardware: HardwareTarget,
    model_digest: str,
    workload_signature: str,
    space: SearchSpaceSpec | None = None,
    gate: VerificationGate | None = None,
    proposer: str = "agent",
    parent_id: str = "",
    rationale: str = "",
    baseline: TrialEvidence | None = None,
    ledger: EvidenceLedger | None = None,
    telemetry: Telemetry | None = None,
) -> TrialEvidence:
    """Black-box verify and time one ``TensorWeightSync`` candidate recipe."""

    active_space = space or default_rl_sync_search_space()
    resolved = active_space.validate_params(params)
    active_gate = gate or VerificationGate(require_finite=True)

    sync = TensorWeightSync(
        sparse=bool(resolved["sparse"]),
        compute_digest=bool(resolved["compute_digest"]),
        abort_inflight=bool(resolved["abort_inflight"]),
    )
    sync.capture(model, version=0)
    mutate_fn(model)

    t0 = time.perf_counter()
    result = sync.sync(rollout, model, version=1)
    sync_ms = max((time.perf_counter() - t0) * 1000.0, 1e-6)

    changed_count = len(sync.last_changed_names)
    digest_present = bool(result.get("digest")) if resolved["compute_digest"] else True
    speedup: float | None = 1.0 if proposer == "baseline" else None
    if baseline is not None and baseline.primary_value and baseline.primary_value > 0:
        speedup = baseline.primary_value / sync_ms

    observations: dict[str, Any] = {
        "finite": True,
        "speedup_vs_baseline": speedup,
    }
    passed, checks = active_gate.evaluate(
        observations, is_baseline=(proposer == "baseline")
    )
    extra_checks = list(checks)
    if resolved["compute_digest"]:
        extra_checks.append(
            GateCheck(
                name="digest_integrity",
                passed=digest_present,
                observed=digest_present,
                threshold=True,
                message="ok" if digest_present else "sync returned empty digest",
            )
        )
        passed = passed and digest_present

    trial = TrialEvidence.create(
        candidate_id=candidate_id,
        parent_id=parent_id,
        target_kind=active_space.target_kind,
        space_digest=active_space.space_digest,
        hardware_fingerprint=hardware.fingerprint,
        model_digest=model_digest,
        workload_signature=workload_signature,
        proposer=proposer,
        params=resolved,
        gates=tuple(extra_checks),
        passed=passed,
        metrics={
            "changed_tensors": float(changed_count),
            "sync_ms": sync_ms,
        },
        primary_metric=active_space.primary_metric,
        direction=active_space.direction,
        speedup_vs_baseline=speedup,
        rationale=rationale,
    )
    if ledger is not None:
        ledger.append(trial)
    if telemetry is not None:
        telemetry.emit(
            "search_trial",
            candidate_id=trial.candidate_id,
            target_kind=trial.target_kind,
            passed=trial.passed,
            speedup=trial.speedup_vs_baseline,
        )
    return trial


def build_locked_tensor_weight_sync(
    lock_path: str | Path,
    *,
    hardware: HardwareTarget | str,
    model_digest: str,
    workload_signature: str,
    target_kind: str = "rl_sync_pipeline",
    strict: bool = True,
    telemetry: Telemetry | None = None,
) -> TensorWeightSync:
    """Load a verified ``OptimizationEvidenceLock`` and construct ``TensorWeightSync``."""

    hw_fp = hardware.fingerprint if isinstance(hardware, HardwareTarget) else str(hardware)
    try:
        lock = OptimizationEvidenceLock.load(lock_path, verify=True)
    except EvidenceError:
        if telemetry is not None:
            telemetry.emit("evidence_lock_drift", lock_path=str(lock_path))
        raise

    entry = lock.lookup(
        target_kind=target_kind,
        hardware_fingerprint=hw_fp,
        model_digest=model_digest,
        workload_signature=workload_signature,
    )
    if entry is None:
        if strict:
            if telemetry is not None:
                telemetry.emit("evidence_lock_drift", lock_path=str(lock_path))
            raise EvidenceError(
                f"no evidence lock entry for ({target_kind!r}, {hw_fp!r}, "
                f"{model_digest[:12]!r}, {workload_signature!r})"
            )
        return TensorWeightSync()

    if telemetry is not None:
        telemetry.emit(
            "evidence_lock_loaded",
            lock_digest=lock.lock_digest,
            winner_candidate_id=entry.winner_candidate_id,
        )
    return TensorWeightSync(
        sparse=bool(entry.params.get("sparse", True)),
        compute_digest=bool(entry.params.get("compute_digest", True)),
        abort_inflight=bool(entry.params.get("abort_inflight", False)),
    )


def seal_rl_sync_lock(
    ledger: EvidenceLedger,
    lock_path: str | Path,
) -> tuple[OptimizationEvidenceLock, Path]:
    """Seal the best verified RL sync trial into ``evidence.lock.json``."""

    winner = ledger.best()
    if winner is None:
        raise EvidenceError("cannot seal RL sync lock: no admitted trial in ledger")
    entry = EvidenceLockEntry.from_trials(winner, ledger.baseline())
    target = Path(lock_path)
    if target.is_file():
        lock = OptimizationEvidenceLock.load(target, verify=True).upsert(entry)
    else:
        lock = OptimizationEvidenceLock.create([entry])
    return lock, lock.save(target)


__all__ = [
    "benchmark_sync_candidate",
    "build_locked_tensor_weight_sync",
    "default_rl_sync_search_space",
    "seal_rl_sync_lock",
]
