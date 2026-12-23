"""Rollout adapters.

Contract: a rollout service emits `TrajectoryRecord`s whose `logprobs` are the
*processed* logprobs of the policy that actually generated each token, and whose
`policy_versions` are stamped per token. The latter is what makes partial
rollout and in-flight weight updates mathematically usable.

megaInfer's embedded `Engine` is the default backend. We consume `Engine.step()`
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


_FINISH_REASON_CODES = {
    "stop": 0,
    "eos": 0,
    "length": 1,
    "cancelled": 2,
    "rejected": 3,
    "error": 4,
}


def _encode_finish_reason(reason) -> int:
    if reason is None:
        return 0
    raw = getattr(reason, "value", reason)
    if isinstance(raw, int):
        return raw
    text = str(raw).strip().lower()
    if text in _FINISH_REASON_CODES:
        return _FINISH_REASON_CODES[text]
    try:
        return int(text)
    except ValueError:
        return 0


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
    use_triton: bool | None = None
    page_size: int = 16
    max_cache_tokens: int | None = None
    max_num_batched_tokens: int | None = None
    prefill_chunk_size: int | None = None
    mixed_prefill_chunk_size: int | None = None
    min_runtime_memory_bytes: int | None = None


class EmbeddedRollout:
    """In-process rollout on megaInfer's `Engine`.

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
        from megainfer.contracts.request import SamplingParams as MegaSamplingParams
        from megainfer.runtime.engine import Engine, EngineConfig

        backend = self.config.device.split(":", 1)[0].strip().lower()
        is_cuda = backend == "cuda"
        use_triton = is_cuda if self.config.use_triton is None else self.config.use_triton
        enable_cuda_graph = self.config.enable_cuda_graph and is_cuda

        kwargs: dict = {
            "model_path": self.config.model_path,
            "device": self.config.device,
            "dtype": self.config.dtype,
            "max_num_sequences": self.config.max_num_sequences,
            "max_model_len": self.config.max_model_len,
            "gpu_memory_utilization": self.config.gpu_memory_utilization,
            "enable_prefix_cache": self.config.enable_prefix_cache,
            "enable_cuda_graph": enable_cuda_graph,
            "use_triton": use_triton,
            "page_size": self.config.page_size,
            "weight_vmm": self.config.weight_vmm,
            "kv_vmm": self.config.kv_vmm,
            "speculative_mode": "off",  # speculative completion has no logprobs
        }
        for optional_key in (
            "max_cache_tokens",
            "max_num_batched_tokens",
            "prefill_chunk_size",
            "mixed_prefill_chunk_size",
            "min_runtime_memory_bytes",
        ):
            val = getattr(self.config, optional_key)
            if val is not None:
                kwargs[optional_key] = val

        cfg = EngineConfig(**kwargs)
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
        # megaInfer validates prefix_fingerprint as a SHA-256 hex digest; derive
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
                sampling = self._sampling(request.sampling)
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
                            finish_reason=_encode_finish_reason(
                                event.finish_reason
                            ),
                            payload_handle=None,
                        )
                        del pending[rid]
            if pending:
                raise RolloutError(f"rollout did not finish: {sorted(pending)}")
        finally:
            with self._engine_lock:
                self._active_requests.difference_update(pending.keys())

    def generate_multimodal(
        self,
        messages,
        *,
        images=(),
        videos=(),
        audios=(),
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        top_p: float = 1.0,
        request_id: str | None = None,
    ) -> TrajectoryRecord:
        """Run one multimodal (Image / Video / Audio) rollout through the live Engine."""

        with self._engine_lock:
            engine = self._ensure_engine()
            sampling = self._sampling(
                SamplingParams(
                    temperature=temperature,
                    top_p=top_p,
                    top_k=0,
                    seed=None,
                    logprobs=True,
                    top_logprobs=0,
                )
            )
            rid = engine.add_multimodal_chat(
                messages,
                images=tuple(images),
                videos=tuple(videos),
                audios=tuple(audios),
                max_new_tokens=max_new_tokens,
                sampling=sampling,
                request_id=request_id,
            )
            self._active_requests.add(rid)
        token_ids: list[int] = []
        logprobs: list[float] = []
        versions: list[int] = []
        finish_reason = "stop"
        try:
            while True:
                with self._engine_lock:
                    events = engine.step()
                if not events:
                    raise RolloutError("engine.step() produced no events for multimodal rollout")
                done = False
                for event in events:
                    if event.request_id != rid:
                        continue
                    kind = str(getattr(event.kind, "value", event.kind))
                    if kind == "token":
                        toks = list(event.token_ids)
                        lps = list(event.logprobs)
                        token_ids.extend(toks)
                        logprobs.extend(lps)
                        versions.extend(self._version_provider() for _ in toks)
                    elif kind == "terminal":
                        finish_reason = _encode_finish_reason(event.finish_reason)
                        done = True
                if done:
                    break
        finally:
            with self._engine_lock:
                self._active_requests.discard(rid)
        return TrajectoryRecord(
            request_id=rid,
            prompt_len=0,
            token_ids=token_ids,
            logprobs=logprobs,
            top_logprobs=[],
            policy_versions=versions,
            reward=None,
            finish_reason=finish_reason,
            payload_handle=None,
        )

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

        megaInfer returns a live parameter digest and verifies it against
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

    def update_weights_from_snapshot(
        self,
        snapshot,
        *,
        partial: bool = False,
        compute_digest: bool = True,
    ) -> dict:
        """Apply a :class:`WeightSnapshot` directly into live engine memory."""
        from .weights import tensor_states_to_tensors

        tensors = tensor_states_to_tensors(snapshot)
        return self.update_weights_from_tensors(
            tensors,
            partial=partial,
            compute_digest=compute_digest,
        )

    def update_weights_from_cuda_ipc(
        self,
        payload,
        *,
        compute_digest: bool = False,
    ) -> dict:
        """Open CUDA-IPC GPU handles and adopt weights in-place (zero CPU copy)."""
        from .gpu_sync import CudaIpcPayload, open_cuda_ipc_tensors

        ipc_payload = (
            payload
            if isinstance(payload, CudaIpcPayload)
            else CudaIpcPayload.from_dict(payload)
        )
        tensors = open_cuda_ipc_tensors(ipc_payload)
        return self.update_weights_from_tensors(
            tensors,
            expected_digest=ipc_payload.digest,
            partial=ipc_payload.partial,
            compute_digest=compute_digest,
        )

    @property
    def weight_digest(self) -> str | None:
        """Current live parameter digest reported by the engine, if loaded."""
        with self._engine_lock:
            if self._engine is None:
                return None
            return getattr(self._engine, "weight_digest", None)

    def close(self) -> None:
        """Release the underlying megaInfer Engine if initialized."""
        with self._engine_lock:
            engine = self._engine
            self._engine = None
            self._active_requests.clear()
        if engine is not None:
            close_fn = getattr(engine, "close", None)
            if callable(close_fn):
                close_fn()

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
