"""Sparse weight deltas, digest verification and transport roundtrip."""

import pytest

from megarl import contracts
from megarl.weights import (
    DigestMismatch,
    FileSystemTransport,
    TensorState,
    WeightSnapshot,
    apply_delta,
    apply_weight_delta_to_rollout,
    compute_delta,
    parameter_digest_for_tensors,
)


def tensors(changed=False):
    a = bytearray(64)
    b = bytearray([1] * 64)
    if changed:
        a[10] = 9
        a[40] = 7
        b[30] = 3
    return {
        "layer0": TensorState("layer0", (64,), "bfloat16", bytes(a)),
        "layer1": TensorState("layer1", (64,), "bfloat16", bytes(b)),
    }


def test_delta_is_sparse_and_exact():
    previous = WeightSnapshot.from_tensors(tensors(), version=3)
    current = WeightSnapshot.from_tensors(tensors(changed=True), version=4)
    delta = compute_delta(previous, current)
    assert delta.changed_bytes == 3
    assert len(delta.changes) == 2  # only the two tensors that changed
    applied = apply_delta(previous, delta)
    assert applied.digest == current.digest
    assert applied.version == 4
    assert applied.tensors == current.tensors


def test_digest_mismatch_is_detected():
    previous = WeightSnapshot.from_tensors(tensors(), version=1)
    current = WeightSnapshot.from_tensors(tensors(changed=True), version=2)
    delta = compute_delta(previous, current)
    import dataclasses

    bad = dataclasses.replace(delta, digest="0" * 64)
    with pytest.raises(DigestMismatch):
        apply_delta(previous, bad)


def test_contract_descriptors_and_filesystem_transport(tmp_path):
    previous = WeightSnapshot.from_tensors(tensors(), version=1)
    current = WeightSnapshot.from_tensors(tensors(changed=True), version=2)
    delta = compute_delta(previous, current)

    message = delta.to_contract(transport="fs", abort_inflight=True)
    contracts.validate(message)  # drift check against Rust struct
    assert len(message.tensors) == delta.changed_bytes

    transport = FileSystemTransport(tmp_path)
    transport.send(delta, "v2")
    received = transport.receive("v2")
    assert received == delta
    assert apply_delta(previous, received).digest == current.digest


def test_snapshot_digest_matches_canonical_parameter_digest_vector():
    tensors_ = {
        "b": TensorState("b", (1,), "uint8", b"\x05"),
        "a": TensorState("a", (2,), "bfloat16", bytes([1, 2, 3, 4])),
    }
    snapshot = WeightSnapshot.from_tensors(tensors_, version=7)
    assert snapshot.digest == parameter_digest_for_tensors(tensors_)
    # Shared canonical framing with megaLM's parameter_digest.
    assert (
        snapshot.digest
        == "d32b83d3a6c32ab24257381d81489f61fb791b72265eeb717cd6f6b449ed2604"
    )


def test_apply_weight_delta_to_rollout_forwards_delta_and_digest():
    previous = WeightSnapshot.from_tensors(tensors(), version=1)
    current = WeightSnapshot.from_tensors(tensors(changed=True), version=2)
    delta = compute_delta(previous, current)

    class Rollout:
        calls = []

        def apply_weight_deltas(self, deltas, *, expected_digest=None, compute_digest=True):
            self.calls.append((deltas, expected_digest, compute_digest))
            return {"ok": True, "digest": expected_digest}

    rollout = Rollout()
    result = apply_weight_delta_to_rollout(rollout, delta)
    assert result == {"ok": True, "digest": delta.digest}
    assert rollout.calls[-1] == (delta, delta.digest, True)
    apply_weight_delta_to_rollout(rollout, delta, compute_digest=False)
    assert rollout.calls[-1] == (delta, delta.digest, False)
