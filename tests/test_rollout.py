"""Rollout adapter correctness: logprob alignment and per-token versions."""

from types import SimpleNamespace
from pathlib import Path

import pytest

from megarl.contracts import RolloutRequest, SamplingParams
from megarl.rollout import EmbeddedRollout, EmbeddedRolloutConfig, RolloutError


def request(n: int = 1) -> RolloutRequest:
    return RolloutRequest(
        request_id=1,
        policy_version=0,
        prompt_token_ids=[3, 4],
        max_new_tokens=2,
        n=n,
        sampling=SamplingParams(1.0, 1.0, 0, None, True, 0),
        session_id=None,
    )


class FakeEngine:
    def __init__(self, logprobs=(-0.1, -0.2), with_terminal=True):
        self.logprobs = logprobs
        self.with_terminal = with_terminal
        self.submitted: list[str] = []
        self.cancelled: list[str] = []
        self.fingerprints: list[str] = []

    def add_request(self, tokens, *, max_new_tokens, sampling, request_id, **kwargs):
        assert sampling["logprobs"] is True
        self.submitted.append(request_id)
        self.fingerprints.append(kwargs.get("prefix_fingerprint"))
        return request_id

    def cancel(self, request_id):
        self.cancelled.append(request_id)

    def update_weights(self, path, *, expected_digest=None, compute_digest=True):
        self.updated = (path, expected_digest, compute_digest)
        return {"ok": True, "digest": expected_digest or "digest"}

    def update_weights_from_tensors(
        self, tensors, *, expected_digest=None, partial=False, compute_digest=True
    ):
        self.tensor_update = (tensors, expected_digest, partial, compute_digest)
        return {"ok": True}

    def apply_weight_deltas(self, deltas, *, expected_digest=None, compute_digest=True):
        self.delta_update = (deltas, expected_digest, compute_digest)
        return {"ok": True}

    def sleep(self, level=1):
        self.slept = level
        return {"ok": True, "level": level}

    def wake(self, *, verify_digest=True):
        self.woke = verify_digest
        return {"ok": True, "level": 0}

    def step(self):
        events = []
        for rid in self.submitted:
            events.append(
                SimpleNamespace(
                    request_id=rid,
                    kind="token",
                    token_ids=(11, 12),
                    logprobs=self.logprobs,
                    top_logprobs=((), ()),
                    finish_reason=None,
                )
            )
            if self.with_terminal:
                events.append(
                    SimpleNamespace(
                        request_id=rid,
                        kind="terminal",
                        token_ids=(),
                        logprobs=(),
                        top_logprobs=(),
                        finish_reason="stop",
                    )
                )
        self.submitted = []
        return tuple(events)


def adapter(engine, versions):
    cfg = EmbeddedRolloutConfig(model_path=Path("/nonexistent"))
    obj = EmbeddedRollout(cfg, version_provider=lambda: next(versions))
    obj._engine = engine
    obj._megasampling_cls = lambda **kw: kw
    return obj


def test_stamps_each_token_with_current_version():
    engine = FakeEngine()
    obj = adapter(engine, iter([0, 7]))
    records = list(obj.generate(request()))
    assert len(records) == 1
    record = records[0]
    assert record.token_ids == [11, 12]
    assert record.logprobs == [-0.1, -0.2]
    assert record.policy_versions == [0, 7]  # mid-generation update is visible


def test_n_fans_out_with_shared_prefix():
    engine = FakeEngine()
    obj = adapter(engine, iter([0] * 20))
    records = list(obj.generate(request(n=3)))
    assert len(records) == 3
    assert len(engine.submitted) == 0  # all consumed
    assert [r.request_id for r in records] == [1, 1, 1]
    assert len(set(engine.fingerprints)) == 1
    assert len(engine.fingerprints[0]) == 64
    int(engine.fingerprints[0], 16)


def test_refuses_misaligned_logprobs():
    engine = FakeEngine(logprobs=(-0.1,))  # one logprob for two tokens
    obj = adapter(engine, iter([0, 0]))
    with pytest.raises(RolloutError, match="misaligned"):
        list(obj.generate(request()))


def test_vmm_weight_and_lifecycle_methods_delegate_to_engine():
    engine = FakeEngine()
    obj = adapter(engine, iter([0]))
    obj.reload_weights("/models/policy", expected_digest="abc")
    assert engine.updated == ("/models/policy", "abc", True)
    obj.reload_weights(
        "/models/policy",
        expected_digest="abc",
        compute_digest=False,
    )
    assert engine.updated == ("/models/policy", "abc", False)
    obj.update_weights_from_tensors(
        {"w": 1}, expected_digest="def", partial=True, compute_digest=False
    )
    assert engine.tensor_update == ({"w": 1}, "def", True, False)
    obj.apply_weight_deltas(
        {"w": [(0, b"\x01")]},
        expected_digest="ghi",
        compute_digest=False,
    )
    assert engine.delta_update == (
        {"w": [(0, b"\x01")]},
        "ghi",
        False,
    )
    assert obj.sleep(2)["level"] == 2
    assert engine.slept == 2
    assert obj.wake(verify_digest=False)["level"] == 0
    assert engine.woke is False


def test_lifecycle_offload_and_resume_use_vmm_sleep_wake():
    engine = FakeEngine()
    obj = adapter(engine, iter([0]))
    lifecycle = obj.lifecycle(level=2)
    assert lifecycle.apply("pause", epoch=1, offload=True, drain_ms=1000)["ok"]
    assert engine.slept == 2
    assert lifecycle.phase == "offloaded"
    assert lifecycle.apply("resume", epoch=2, offload=True, drain_ms=1000)["ok"]
    assert engine.woke is True
    assert lifecycle.phase == "running"


def test_abort_inflight_cancels_tracked_requests():
    engine = FakeEngine()
    obj = adapter(engine, iter([0] * 10))
    assert obj.abort_inflight() == {"ok": True, "aborted": 0, "remaining": 0}

    obj._active_requests.update({"1:0", "1:1"})
    result = obj.abort_inflight()
    assert result == {"ok": True, "aborted": 2, "remaining": 0}
    assert sorted(engine.cancelled) == ["1:0", "1:1"]
    assert obj._active_requests == set()


def test_generate_clears_active_request_tracking():
    engine = FakeEngine()
    obj = adapter(engine, iter([0] * 10))
    records = list(obj.generate(request(n=2)))
    assert len(records) == 2
    assert obj._active_requests == set()
