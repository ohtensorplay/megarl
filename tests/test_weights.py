"""Sparse weight deltas, digest verification and transport roundtrip."""

import pytest

from megarl import contracts
import hashlib
import struct
import uuid

from megarl.weights import (
    DeltaWeightSync,
    DigestMismatch,
    FileSystemTransport,
    SharedMemoryTransport,
    TensorState,
    WeightSnapshot,
    WeightSyncCoordinator,
    apply_delta,
    apply_weight_delta_to_rollout,
    compute_delta,
    deserialize_tensor_states,
    parameter_digest_for_tensors,
    serialize_tensor_states,
    snapshot_from_model,
    snapshot_from_named_tensors,
    tensor_states_to_tensors,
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
    # Shared canonical framing with megaInfer's parameter_digest.
    assert (
        snapshot.digest
        == "754c800f9ee9c1eb08604172fab95e1aea94fbe8d430cb31adf2c7af3f51e526"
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


class _TinyModel:
    def __init__(self):
        import tensorplay as tp

        self.weight = tp.tensor([1.0, 2.0, 3.0, 4.0], dtype=tp.float32)
        self.bias = tp.tensor([0.5, -0.5], dtype=tp.float32)

    def named_parameters(self):
        return iter((("weight", self.weight), ("bias", self.bias)))


class _DeltaRollout:
    def __init__(self):
        self.calls = []

    def apply_weight_deltas(self, deltas, *, expected_digest=None, compute_digest=True):
        self.calls.append((deltas, expected_digest, compute_digest))
        return {"ok": True, "digest": expected_digest}


def test_tensor_snapshot_frame_roundtrip_and_checksum():
    state = {
        "w": TensorState("w", (2,), "float32", struct.pack("<ff", 1.5, -2.0)),
        "b": TensorState("b", (3,), "u8", bytes([1, 2, 3])),
    }
    frame = serialize_tensor_states(state)
    assert frame[:4] == b"MGTS"
    assert deserialize_tensor_states(frame) == state
    converted = tensor_states_to_tensors(state)
    assert converted["w"].tolist() == [1.5, -2.0]
    assert converted["b"].tolist() == [1, 2, 3]
    corrupted = bytearray(frame)
    corrupted[-1] ^= 0xFF
    with pytest.raises(DigestMismatch):
        deserialize_tensor_states(bytes(corrupted))
    body = frame[:-32] + b"\x00"
    trailing = body + hashlib.sha256(body).digest()
    with pytest.raises(ValueError, match="trailing"):
        deserialize_tensor_states(trailing)


def test_snapshot_from_named_tensors_accepts_tensorplay_mapping():
    model = _TinyModel()
    snapshot = snapshot_from_named_tensors({"weight": model.weight})
    assert set(snapshot.tensors) == {"weight"}
    assert snapshot.tensors["weight"].shape == (4,)
    assert snapshot.tensors["weight"].dtype == "float32"
    assert snapshot_from_named_tensors(snapshot.tensors).digest == snapshot.digest


def test_shared_memory_transport_carries_tensor_frames():
    state = {"w": TensorState("w", (2,), "float32", struct.pack("<ff", 1.0, 2.0))}
    payload = serialize_tensor_states(state)
    name = f"megarl_tensors_{uuid.uuid4().hex[:12]}"
    transport = SharedMemoryTransport()
    transport.send_bytes(payload, name)
    assert transport.receive_bytes(name, unlink=True) == payload
    with pytest.raises(FileNotFoundError):
        transport.receive_bytes(name, unlink=False)


def test_snapshot_from_model_captures_named_parameters():
    import tensorplay as tp

    model = _TinyModel()
    snapshot = snapshot_from_model(model, version=3)
    assert snapshot.version == 3
    assert set(snapshot.tensors) == {"weight", "bias"}
    assert snapshot.tensors["weight"].shape == (4,)
    assert snapshot.tensors["weight"].dtype == "float32"
    assert snapshot.tensors["weight"].data == bytes(
        memoryview(model.weight.view(tp.uint8).numpy()).cast("B")
    )
    assert len(snapshot.digest) == 64


def test_delta_weight_sync_publishes_and_applies_only_changed_bytes():
    import tensorplay as tp

    model = _TinyModel()
    baseline = snapshot_from_model(model, version=0)
    coordinator = WeightSyncCoordinator(baseline)
    rollout = _DeltaRollout()
    sync = DeltaWeightSync(coordinator=coordinator)

    initial = sync.sync(rollout, model, version=0)
    assert initial["noop"] is True
    assert rollout.calls == []

    with tp.no_grad():
        model.weight.copy_(model.weight + 1.0)
    result = sync.sync(rollout, model, version=1)
    assert result["changed_tensors"] == 1
    assert 0 < result["changed_bytes"] <= 16
    deltas, expected_digest, compute_digest = rollout.calls[-1]
    assert expected_digest == result["digest"]
    assert deltas.digest == result["digest"]
    assert deltas.changed_bytes == result["changed_bytes"]
    assert compute_digest is True
    assert coordinator.status()["base_version"] == 1
    assert sync.baseline == snapshot_from_model(model, version=1)

    unchanged = sync.sync(rollout, model, version=2)
    assert unchanged["noop"] is True
    assert len(rollout.calls) == 1
