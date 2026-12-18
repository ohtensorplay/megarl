"""Rollout adapters.

Contract: a rollout service emits `TrajectoryRecord`s whose `logprobs` are the
*processed* logprobs of the policy that actually generated each token, and whose
`policy_versions` are stamped per token. The latter is what makes partial
rollout and in-flight weight updates mathematically usable.

megaLM's embedded `Engine` is the default backend. We consume `Engine.step()`
events directly: `generate_chat`/`run_until_complete` drop logprobs, and
speculative decoding cannot supply them, so both are deliberately avoided.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import threading
from typing import Callable, Iterator, Protocol

from .contracts import RolloutRequest, SamplingParams, TrajectoryRecord

VersionProvider = Callable[[], int]


class RolloutService(Protocol):
    def generate(self, request: RolloutRequest) -> Iterator[TrajectoryRecord]: ...

    def reload_weights(self, path: str, expected_digest: str | None = None) -> None: ...


class RolloutError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class EmbeddedRolloutConfig:
    model_path: Path
    max_new_tokens: int = 512
    device: str = "cuda"
    dtype: str = "bfloat16"
    max_num_sequences: int = 16
    max_model_len: int = 32768
    gpu_memory_utilization: float = 0.9
    enable_prefix_cache: bool = True
    enable_cuda_graph: bool = True
    weight_vmm: bool = False
    kv_vmm: bool = False


class EmbeddedRollout:
    """In-process rollout on megaLM's `Engine`.

    `version_provider` is queried before each decode step, so a policy update
    that lands mid-generation is reflected in the token versions rather than
    mislabelling the whole trajectory as one version.
    """

    def __init__(
        self,
        config: EmbeddedRolloutConfig,
        *,
        version_provider: VersionProvider | None = None,
    ) -> None:
        self.config = config
        self._version_provider = version_provider or (lambda: 0)
        self._engine = None
        self._megasampling_cls = None
        self._engine_lock = threading.RLock()
        self._active_requests: set[str] = set()

    def _ensure_engine(self):
        if self._engine is not None:
            return self._engine
        from megalm.contracts.request import SamplingParams as MegaSamplingParams
        from megalm.runtime.engine import Engine, EngineConfig

        cfg = EngineConfig(
            model_path=self.config.model_path,
            device=self.config.device,
            dtype=self.config.dtype,
            max_num_sequences=self.config.max_num_sequences,
            max_model_len=self.config.max_model_len,
            gpu_memory_utilization=self.config.gpu_memory_utilization,
            enable_prefix_cache=self.config.enable_prefix_cache,
            enable_cuda_graph=self.config.enable_cuda_graph,
            weight_vmm=self.config.weight_vmm,
            kv_vmm=self.config.kv_vmm,
            speculative_mode="off",  # speculative completion has no logprobs
        )
        self._megasampling_cls = MegaSamplingParams
        self._engine = Engine(cfg)
        return self._engine

    def _sampling(self, sampling: SamplingParams):
        return self._megasampling_cls(
            temperature=sampling.temperature,
            top_p=sampling.top_p,
            top_k=sampling.top_k,
            seed=sampling.seed,
            logprobs=True,  # never optional: importance ratios require them
            top_logprobs=sampling.top_logprobs,
        )

    def generate(self, request: RolloutRequest) -> Iterator[TrajectoryRecord]:
        max_new = min(request.max_new_tokens, self.config.max_new_tokens)
        sampling = self._sampling(request.sampling)
        # megaLM validates prefix_fingerprint as a SHA-256 hex digest; derive
        # it from the prompt so n samples and repeat prompts share the prefix.
        fingerprint = hashlib.sha256(
            json.dumps(
                list(request.prompt_token_ids), separators=(",", ":")
            ).encode("utf-8")
        ).hexdigest()

        pending: dict[str, dict] = {}
        try:
            with self._engine_lock:
                engine = self._ensure_engine()
                for i in range(max(1, request.n)):
                    rid = f"{request.request_id}:{i}"
                    engine.add_request(
                        list(request.prompt_token_ids),
                        max_new_tokens=max_new,
                        sampling=sampling,
                        request_id=rid,
                        prefix_fingerprint=fingerprint,  # n samples share the prefix
                    )
                    self._active_requests.add(rid)
                    pending[rid] = {
                        "token_ids": [],
                        "logprobs": [],
                        "top_logprobs": [],
                        "versions": [],
                    }

            # Bound the loop so a stuck request cannot hang the controller forever.
            max_steps = max_new * max(1, request.n) * 4 + 64
            for _ in range(max_steps):
                if not pending:
                    return
                with self._engine_lock:
                    events = engine.step()
                if not events:
                    raise RolloutError(
                        "engine.step() produced no events with live requests"
                    )
                for event in events:
                    rid = event.request_id
                    if rid not in pending:
                        continue
                    state = pending[rid]
                    kind = str(getattr(event.kind, "value", event.kind))
                    if kind == "token":
                        tokens = list(event.token_ids)
                        logps = list(event.logprobs)
                        tops = [
                            [tuple(pair) for pair in row]
                            for row in event.top_logprobs
                        ]
                        if not tokens:
                            continue
                        if len(logps) != len(tokens):
                            raise RolloutError(
                                f"{rid}: logprobs/token_ids misaligned "
                                f"({len(logps)} vs {len(tokens)}); refusing to emit "
                                "a record with an invalid importance ratio"
                            )
                        if tops and len(tops) != len(tokens):
                            raise RolloutError(f"{rid}: top_logprobs misaligned")
                        state["token_ids"].extend(tokens)
                        state["logprobs"].extend(logps)
                        state["top_logprobs"].extend(tops)
                        # One version per token: a chunk event may carry several
                        # tokens produced across an in-flight weight update.
                        state["versions"].extend(
                            self._version_provider() for _ in tokens
                        )
                    elif kind == "terminal":
                        with self._engine_lock:
                            self._active_requests.discard(rid)
                        yield TrajectoryRecord(
                            request_id=request.request_id,
                            prompt_len=len(request.prompt_token_ids),
                            token_ids=state["token_ids"],
                            logprobs=state["logprobs"],
                            top_logprobs=state["top_logprobs"],
                            policy_versions=state["versions"],
                            reward=None,  # filled by the reward layer
                            finish_reason=int(
                                getattr(event.finish_reason, "value", 0)
                                if event.finish_reason is not None
                                else 0
                            ),
                            payload_handle=None,
                        )
                        del pending[rid]
            if pending:
                raise RolloutError(f"rollout did not finish: {sorted(pending)}")
        finally:
            with self._engine_lock:
                self._active_requests.difference_update(pending.keys())

    def abort_inflight(self) -> dict:
        """Cancel active generations so a weight update can apply immediately."""

        with self._engine_lock:
            if self._engine is None:
                return {"ok": True, "aborted": 0, "remaining": 0}
            cancel = getattr(self._engine, "cancel", None)
            if cancel is None:
                raise RolloutError("engine does not support aborting requests")
            aborted = 0
            for rid in tuple(self._active_requests):
                try:
                    cancel(rid)
                except Exception:
                    pass
                else:
                    aborted += 1
                self._active_requests.discard(rid)
            return {
                "ok": True,
                "aborted": aborted,
                "remaining": len(self._active_requests),
            }

    def reload_weights(
        self,
        path: str,
        expected_digest: str | None = None,
        *,
        compute_digest: bool = True,
    ) -> None:
        """Reload a full safetensors checkpoint in place.

        megaLM returns a live parameter digest and verifies it against
        ``expected_digest`` when supplied, preserving parameter addresses for
        captured graphs and invalidating/unmapping the VMM KV cache.
        """
        with self._engine_lock:
            engine = self._ensure_engine()
            engine.update_weights(
                path,
                expected_digest=expected_digest,
                compute_digest=compute_digest,
            )

    def update_weights_from_tensors(
        self,
        tensors,
        *,
        expected_digest: str | None = None,
        partial: bool = False,
        compute_digest: bool = True,
    ) -> dict:
        """Apply an in-memory checkpoint tensor mapping to the live engine."""
        with self._engine_lock:
            engine = self._ensure_engine()
            return engine.update_weights_from_tensors(
                tensors,
                expected_digest=expected_digest,
                partial=partial,
                compute_digest=compute_digest,
            )

    def apply_weight_deltas(
        self,
        deltas,
        *,
        expected_digest: str | None = None,
        compute_digest: bool = True,
    ) -> dict:
        """Apply sparse byte-range parameter deltas in place."""
        with self._engine_lock:
            engine = self._ensure_engine()
            return engine.apply_weight_deltas(
                deltas,
                expected_digest=expected_digest,
                compute_digest=compute_digest,
            )

    def sleep(self, level: int = 1) -> dict:
        """Release VMM-backed KV (level 1) or weights + KV (level 2) pages."""
        with self._engine_lock:
            if self._engine is None:
                return {"ok": True, "already_asleep": True, "level": 0}
            return self._engine.sleep(level)

    def wake(self, *, verify_digest: bool = True) -> dict:
        """Re-map VMM pages and restore weights after :meth:`sleep`."""
        with self._engine_lock:
            if self._engine is None:
                return {"ok": True, "already_awake": True, "level": 0}
            return self._engine.wake(verify_digest=verify_digest)

    def lifecycle(self, *, level: int = 2):
        """Build an EngineLifecycle whose offload/onload use VMM sleep/wake."""
        from .lifecycle import EngineLifecycle

        return EngineLifecycle(
            offload=lambda: self.sleep(level),
            onload=self.wake,
        )
