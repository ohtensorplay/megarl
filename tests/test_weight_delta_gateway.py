"""End-to-end sparse delta updates over the Rust gateway shared-memory path."""

import uuid
from multiprocessing.shared_memory import SharedMemory

import pytest

from megarl.gateway import RustGateway
from megarl.weights import (
    TensorState,
    WeightSnapshot,
    compute_delta,
)


def _snapshots():
    base = WeightSnapshot.from_tensors(
        {"w": TensorState("w", (32,), "bfloat16", bytes(64))}, version=1
    )
    current = WeightSnapshot.from_tensors(
        {"w": TensorState("w", (32,), "bfloat16", bytes([0] * 10 + [9] + [0] * 53))},
        version=2,
    )
    return base, current, compute_delta(base, current)


class DeltaRollout:
    def __init__(self) -> None:
        self.reloads: list[tuple] = []
        self.deltas: list[tuple] = []
        self.tensor_updates: list[tuple] = []

    def generate(self, request):
        return []

    def reload_weights(self, path, *, expected_digest=None, compute_digest=True):
        self.reloads.append((path, expected_digest, compute_digest))

    def apply_weight_deltas(
        self, deltas, *, expected_digest=None, compute_digest=True
    ):
        self.deltas.append((deltas, expected_digest, compute_digest))
        return {"ok": True, "digest": expected_digest}

    def update_weights_from_tensors(
        self,
        tensors,
        *,
        expected_digest=None,
        partial=False,
        compute_digest=True,
    ):
        self.tensor_updates.append(
            (tensors, expected_digest, partial, compute_digest)
        )
        return {"ok": True, "digest": expected_digest}


def test_gateway_forwards_checkpoint_path_and_digest_mode():
    rollout = DeltaRollout()
    gateway = RustGateway(rollout)
    port = gateway.start()
    try:
        result = gateway.reload_weights("/tmp/policy.mega")
        assert result["ok"] is True
        assert rollout.reloads[-1] == ("/tmp/policy.mega", None, True)
        gateway.reload_weights(
            "/tmp/policy.mega", expected_digest="a" * 64
        )
        assert rollout.reloads[-1] == (
            "/tmp/policy.mega",
            "a" * 64,
            True,
        )
        gateway.reload_weights(
            "/tmp/policy.mega",
            expected_digest="a" * 64,
            compute_digest=False,
        )
        assert rollout.reloads[-1] == (
            "/tmp/policy.mega",
            "a" * 64,
            False,
        )
        assert port > 0
    finally:
        gateway.close()


def test_gateway_applies_shared_memory_weight_delta():
    base, current, delta = _snapshots()
    rollout = DeltaRollout()
    gateway = RustGateway(rollout)
    gateway.start()
    try:
        name = f"megarl_delta_test_{uuid.uuid4().hex[:12]}"
        result = gateway.apply_weight_delta(delta, name=name)
        assert result["ok"] is True
        deltas, expected_digest, compute_digest = rollout.deltas[-1]
        assert deltas == delta
        assert expected_digest == delta.digest
        assert compute_digest is True
        with pytest.raises(FileNotFoundError):
            SharedMemory(name=name, create=False)

        result = gateway.apply_weight_delta(
            delta, compute_digest=False
        )
        assert result["ok"] is True
        assert rollout.deltas[-1][0] == delta
        assert rollout.deltas[-1][2] is False
        assert current.digest == delta.digest
    finally:
        gateway.close()


def test_gateway_applies_in_memory_tensor_snapshot():
    import struct

    snapshot = WeightSnapshot.from_tensors(
        {
            "w": TensorState(
                "w", (2,), "float32", struct.pack("<ff", 1.5, -2.0)
            )
        },
        version=3,
    )
    rollout = DeltaRollout()
    gateway = RustGateway(rollout)
    gateway.start()
    try:
        name = f"megarl_tensors_test_{uuid.uuid4().hex[:12]}"
        result = gateway.update_weights_from_tensors(snapshot, name=name)
        assert result["ok"] is True
        tensors, expected_digest, partial, compute_digest = (
            rollout.tensor_updates[-1]
        )
        assert tensors["w"].tolist() == [1.5, -2.0]
        assert expected_digest == snapshot.digest
        assert partial is False
        assert compute_digest is True
        with pytest.raises(FileNotFoundError):
            SharedMemory(name=name, create=False)

        result = gateway.update_weights_from_tensors(
            snapshot,
            expected_digest="d" * 64,
            partial=True,
            compute_digest=False,
        )
        assert result["ok"] is True
        _, expected_digest, partial, compute_digest = rollout.tensor_updates[-1]
        assert expected_digest == "d" * 64
        assert partial is True
        assert compute_digest is False

        with pytest.raises(ValueError, match="expected_digest"):
            gateway.update_weights_from_tensors(snapshot, partial=True)
    finally:
        gateway.close()


def test_gateway_rejects_conflicting_weight_sources():
    from urllib.error import HTTPError

    from megarl.gateway import post_json

    rollout = DeltaRollout()
    gateway = RustGateway(rollout)
    port = gateway.start()
    try:
        with pytest.raises(HTTPError) as excinfo:
            post_json(
                f"http://127.0.0.1:{port}/rollout/weights",
                {"path": "/tmp/a", "shm_name": "both"},
            )
        assert excinfo.value.code == 400
        with pytest.raises(HTTPError) as excinfo:
            post_json(
                f"http://127.0.0.1:{port}/rollout/weights",
                {"shm_name": "delta", "transport": "fs"},
            )
        assert excinfo.value.code == 400
    finally:
        gateway.close()


def test_gateway_abort_inflight_runs_before_weight_reload():
    class AbortRollout(DeltaRollout):
        def __init__(self):
            super().__init__()
            self.events: list[str] = []

        def abort_inflight(self):
            self.events.append("abort")
            return {"ok": True, "aborted": 3, "remaining": 0}

        def reload_weights(self, path, *, expected_digest=None, compute_digest=True):
            self.events.append("reload")
            super().reload_weights(
                path,
                expected_digest=expected_digest,
                compute_digest=compute_digest,
            )

    rollout = AbortRollout()
    gateway = RustGateway(rollout)
    port = gateway.start()
    try:
        result = gateway.reload_weights(
            "/tmp/policy.mega", abort_inflight=True
        )
        assert result["ok"] is True
        assert rollout.events == ["abort", "reload"]
        assert rollout.reloads[-1] == ("/tmp/policy.mega", None, True)
        assert port > 0
    finally:
        gateway.close()


def test_gateway_fans_out_path_and_delta_updates_to_all_workers():
    base, current, delta = _snapshots()
    rollout = DeltaRollout()
    gateway = RustGateway(rollout, workers=2)
    gateway.start()
    try:
        result = gateway.apply_weight_delta(delta)
        assert result["ok"] is True
        assert result["workers"] == 2
        assert len(rollout.deltas) == 2
        assert all(entry[0] == delta for entry in rollout.deltas)
        assert all(entry[1] == delta.digest for entry in rollout.deltas)
        assert all(entry[2] is True for entry in rollout.deltas)

        result = gateway.reload_weights(
            "/tmp/policy.mega", expected_digest=current.digest
        )
        assert result["ok"] is True
        assert result["workers"] == 2
        assert len(rollout.reloads) == 2
        assert all(
            entry == ("/tmp/policy.mega", current.digest, True)
            for entry in rollout.reloads
        )

        result = gateway.update_weights_from_tensors(current)
        assert result["ok"] is True
        assert result["workers"] == 2
        assert len(rollout.tensor_updates) == 2
        assert all(
            entry[1] == current.digest
            and entry[2] is False
            and entry[3] is True
            for entry in rollout.tensor_updates
        )
    finally:
        gateway.close()


def test_gateway_surfaces_worker_weight_update_error():
    from urllib.error import HTTPError

    class FailingRollout(DeltaRollout):
        def reload_weights(self, path, *, expected_digest=None, compute_digest=True):
            raise ValueError("bad checkpoint")

    gateway = RustGateway(FailingRollout())
    port = gateway.start()
    try:
        with pytest.raises(HTTPError) as excinfo:
            gateway.reload_weights("/tmp/policy.mega")
        assert excinfo.value.code == 502
        import json

        body = json.loads(excinfo.value.read().decode())
        assert body["ok"] is False
        assert "bad checkpoint" in body["failures"][0]["error"]
        assert port > 0
    finally:
        gateway.close()
