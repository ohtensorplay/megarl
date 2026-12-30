"""Reward layer: pluggable verifiers, group scoring, zero-variance filtering.

Reward and advantage are decoupled from placement: a verifier can be a local
function, a TensorPlay model, or an external service returning `RewardOutcome`.
Zero-variance groups are detected here (before the trainer) so the controller
can drop and refill them.
"""

from __future__ import annotations

import dataclasses
import json
from typing import Any, Callable, Protocol, Sequence
from urllib.request import Request, urlopen

from ._native import native as _native
from .contracts import RewardOutcome, TrajectoryRecord


class RewardFn(Protocol):
    def __call__(self, record: TrajectoryRecord) -> float: ...


class MathRuleReward:
    """Verifiable math reward backed by the Rust symbolic/numeric verifier.

    `render` converts response token ids to text, e.g. `tokenizer.decode`.
    Keeping it injectable makes the layer tokenizer-agnostic and testable.
    Equivalence is semantic: `1/2`, `0.5` and `\\frac{1}{2}` all score 1.0.
    """

    def __init__(
        self,
        answers: dict[int, str],
        render: Callable[[Sequence[int]], str],
        *,
        tolerance: float = 1e-5,
    ) -> None:
        self.answers = answers
        self.render = render
        self.tolerance = tolerance

    def __call__(self, record: TrajectoryRecord) -> float:
        expected = self.answers.get(record.request_id)
        if expected is None:
            raise KeyError(f"no expected answer for request {record.request_id}")
        return float(
            _native.verify_math(self.render(record.token_ids), expected, self.tolerance)
        )


class CodeRuleReward:
    """Code reward executed through an external :class:`SandboxExecutor`.

    megaRL does not embed a local code sandbox: pass
    an ``E2BSandboxBackend`` (E2B / ``kvcache-ai/AgentENV``) or any custom
    executor implementing ``run(...) -> SandboxResult``.
    """

    def __init__(
        self,
        render: Callable[[Sequence[int]], str],
        *,
        sandbox: Any,
        language: str = "python",
        timeout_ms: int = 5_000,
        memory_mb: int = 512,
    ) -> None:
        if sandbox is None:
            raise ValueError(
                "CodeRuleReward requires an external SandboxExecutor "
                "(e.g. E2BSandboxBackend for E2B / AgentENV)"
            )
        self.render = render
        self.sandbox = sandbox
        self.language = language
        self.timeout_ms = timeout_ms
        self.memory_mb = memory_mb

    def run(self, text: str) -> dict:
        return self.sandbox.run(
            text,
            language=self.language,
            timeout_ms=self.timeout_ms,
            memory_mb=self.memory_mb,
        ).to_dict()

    def __call__(self, record: TrajectoryRecord) -> float:
        return 1.0 if self.run(self.render(record.token_ids))["succeeded"] else 0.0


class BenchmarkReward:
    """`RewardFn` that scores trajectories via an external :class:`SandboxExecutor`.

    HumanEval / MBPP compare the entry point's return value (JSON-normalized);
    APPS / custom specs compare stdout. Rewards are fractional pass rates.
    """

    def __init__(
        self,
        spec: dict,
        render: Callable[[Sequence[int]], str],
        *,
        sandbox: Any,
    ) -> None:
        if sandbox is None:
            raise ValueError(
                "BenchmarkReward requires an external SandboxExecutor "
                "(e.g. E2BSandboxBackend for E2B / AgentENV)"
            )
        self.spec = spec
        self.render = render
        self.sandbox = sandbox

    def _grade_with_sandbox(self, candidate: str) -> dict:
        tests = self.spec.get("tests") or []
        if not tests:
            return {"reward": 0.0, "per_test": [], "sandbox": getattr(self.sandbox, "layer", "external")}
        mode = self.spec.get("mode")
        if not mode:
            bench = str(self.spec.get("benchmark", "")).lower().replace("-", "_")
            mode = "return" if bench in ("human_eval", "humaneval", "mbpp") else "stdout"
        entry_point = str(self.spec.get("entry_point", ""))
        timeout_ms = int(self.spec.get("timeout_ms", 5_000))
        memory_mb = int(self.spec.get("memory_mb", 512))
        per_test: list[dict] = []
        passed = 0
        for case in tests:
            args_json = json.dumps(case.get("args", []))
            expected = str(case.get("expected", ""))
            if mode == "return":
                harness = (
                    f"{candidate}\n"
                    f"import json as _j\n"
                    f"_res = {entry_point}(*_j.loads({args_json!r}))\n"
                    f"print(_j.dumps(_res))\n"
                )
            else:
                harness = (
                    f"{candidate}\n"
                )
            res = self.sandbox.run(
                harness,
                language="python",
                timeout_ms=timeout_ms,
                memory_mb=memory_mb,
                stdin="" if mode == "return" else args_json,
            )
            observed = res.stdout.strip()
            expected_stripped = expected.strip()
            if res.succeeded:
                if mode == "return":
                    try:
                        ok = json.loads(observed) == json.loads(expected_stripped)
                    except ValueError:
                        ok = observed == expected_stripped
                else:
                    ok = observed == expected_stripped
            else:
                ok = False
            if ok:
                passed += 1
            per_test.append(
                {
                    "ok": ok,
                    "observed": observed,
                    "expected": expected.strip(),
                    "timed_out": res.timed_out,
                    "stderr": res.stderr,
                }
            )
        return {
            "reward": passed / len(tests),
            "per_test": per_test,
            "sandbox": getattr(self.sandbox, "layer", "external"),
        }

    def __call__(self, record: TrajectoryRecord) -> float:
        candidate = self.render(record.token_ids)
        return float(self._grade_with_sandbox(candidate)["reward"])


class RemoteReward:
    """Client for the standalone Rust reward-router service.

    The verifier pool can run as its own process (with auth, health and
    metrics) so CPU-heavy grading never competes with rollout or training.
    """

    def __init__(
        self,
        url: str,
        *,
        token: str | None = None,
        domain: str = "math",
        answers: dict[int, str] | None = None,
        render: Callable[[Sequence[int]], str] | None = None,
        timeout: float = 10.0,
    ) -> None:
        self.url = url.rstrip("/")
        self.token = token
        self.domain = domain
        self.answers = answers or {}
        self.render = render
        self.timeout = timeout

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    def _get(self, path: str) -> dict:
        request = Request(self.url + path, headers=self._headers())
        with urlopen(request, timeout=self.timeout) as response:
            return json.loads(response.read())

    def health(self) -> dict:
        return self._get("/health")

    def metrics(self) -> dict:
        return self._get("/metrics")

    def verify(self, requests: Sequence[dict]) -> tuple[list[RewardOutcome], dict]:
        request = Request(
            self.url + "/verify",
            data=json.dumps({"requests": list(requests)}).encode(),
            headers=self._headers(),
        )
        with urlopen(request, timeout=self.timeout) as response:
            payload = json.loads(response.read())
        outcomes = [
            RewardOutcome(
                request_id=item["request_id"],
                reward=float(item["reward"]),
                domain=item["domain"],
                metadata={
                    "verifier": item["verifier"],
                    "retries": str(item.get("retries", 0)),
                    "timed_out": str(item.get("timed_out", False)),
                    **({"sandbox": item["sandbox"]} if item.get("sandbox") else {}),
                    **({"error": item["error"]} if item.get("error") else {}),
                },
            )
            for item in payload["outcomes"]
        ]
        return outcomes, payload["stats"]

    def __call__(self, record: TrajectoryRecord) -> float:
        if self.render is None:
            raise ValueError("RemoteReward needs render to score a trajectory")
        expected = self.answers.get(record.request_id)
        if expected is None:
            raise KeyError(f"no expected answer for request {record.request_id}")
        request = {
            "request_id": record.request_id,
            "domain": self.domain,
            "response": self.render(record.token_ids),
            "expected": expected,
        }
        outcomes, _ = self.verify([request])
        return outcomes[0].reward


def verify_rewards(
    requests: Sequence[dict], *, workers: int = 4, max_retries: int = 1
) -> tuple[list[RewardOutcome], dict]:
    """Run the Rust domain-routed, retrying verification pool.

    Each request is a dict matching the Rust ``VerifyRequest`` JSON shape;
    domain routing, sandboxing and concurrency all happen in Rust.
    """
    outcomes_json, stats_json = _native.verify_batch_json(
        json.dumps(list(requests)), workers, max_retries
    )
    outcomes = [
        RewardOutcome(
            request_id=item["request_id"],
            reward=float(item["reward"]),
            domain=item["domain"],
            metadata={
                "verifier": item["verifier"],
                "retries": str(item.get("retries", 0)),
                "timed_out": str(item.get("timed_out", False)),
                **({"error": item["error"]} if item.get("error") else {}),
            },
        )
        for item in json.loads(outcomes_json)
    ]
    return outcomes, json.loads(stats_json)


class ModelReward:
    """Model-based reward (PRM / judge) on a TensorPlay module.

    `score_fn` receives a [1, L] int64 tensor of response token ids and returns
    one score per row. Inference runs under no_grad; the module can live on any
    TensorPlay backend, including out-of-tree devices.
    """

    def __init__(self, score_fn: Callable, *, device: str = "cpu") -> None:
        self.score_fn = score_fn
        self.device = device

    def __call__(self, record: TrajectoryRecord) -> float:
        import tensorplay as tp

        tokens = tp.tensor([record.token_ids], dtype=tp.long, device=self.device)
        with tp.no_grad():
            score = self.score_fn(tokens)
        return float(score.flatten()[0])


class ModelRewardPool:
    """Batched model-based reward across many trajectories.

    Pads variable-length responses into token-budget microbatches and runs the
    scoring model under no_grad in a worker pool, so a verifier model does not
    serialize the rollout stream.
    """

    def __init__(
        self,
        score_fn: Callable,
        *,
        batch_size: int = 16,
        workers: int = 1,
        device: str = "cpu",
    ) -> None:
        if batch_size <= 0 or workers <= 0:
            raise ValueError("batch_size and workers must be positive")
        self.score_fn = score_fn
        self.batch_size = batch_size
        self.workers = workers
        self.device = device

    def score(self, records: Sequence[TrajectoryRecord]) -> list[float]:
        import concurrent.futures

        import tensorplay as tp

        if not records:
            return []
        groups = [
            records[i : i + self.batch_size]
            for i in range(0, len(records), self.batch_size)
        ]

        def score_group(group: Sequence[TrajectoryRecord]) -> list[float]:
            width = max(len(record.token_ids) for record in group)
            tokens = [
                list(record.token_ids) + [0] * (width - len(record.token_ids))
                for record in group
            ]
            lengths = [len(record.token_ids) for record in group]
            tensor = tp.tensor(tokens, dtype=tp.long, device=self.device)
            with tp.no_grad():
                scores = self.score_fn(tensor, lengths)
            return [float(value) for value in scores.flatten().tolist()]

        if self.workers == 1:
            return [score for group in groups for score in score_group(group)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.workers) as pool:
            futures = [pool.submit(score_group, group) for group in groups]
            return [score for future in futures for score in future.result()]


class ExternalReward:
    """Adapter from an external verifier service to `RewardFn`."""

    def __init__(self, call: Callable[[TrajectoryRecord], RewardOutcome]) -> None:
        self.call = call

    def __call__(self, record: TrajectoryRecord) -> float:
        return self.call(record).reward


def score_group(
    records: Sequence[TrajectoryRecord], reward_fn: RewardFn
) -> list[TrajectoryRecord]:
    """Return records with rewards filled, preserving order."""
    return [
        dataclasses.replace(record, reward=float(reward_fn(record)))
        for record in records
    ]


def has_signal(records: Sequence[TrajectoryRecord], eps: float = 1e-6) -> bool:
    """False if every sample in a GRPO group has the same reward and no OPD signal."""
    rewards = [r.reward for r in records]
    if not rewards or any(reward is None for reward in rewards):
        return False
    if max(rewards) - min(rewards) > eps:
        return True
    # Pure OPD mode: token-level precomputed teacher logprobs or Top-K targets provide
    # dense signal even when all outcome rewards are 0.0.
    return any(
        (
            bool(getattr(r, "teacher_logprobs", None))
            or bool(getattr(r, "teacher_topk_ids", None))
        )
        and float(getattr(r, "opd_weight", 1.0)) > 0.0
        for r in records
    )


def zero_variance_fraction(groups: Sequence[Sequence[TrajectoryRecord]]) -> float:
    if not groups:
        return 0.0
    return sum(not has_signal(group) for group in groups) / len(groups)
