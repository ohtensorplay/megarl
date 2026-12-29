# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Decoupled Embodied AI environment backends for megaRL (zero sim/hardware deps).

Follows the exact ``megaRL`` anti-bloat boundary established in
``devdocs/env-backends.md``:
* No physics simulator (Isaac Lab, ManiSkill, LIBERO, MuJoCo, Genesis) and no
  robot SDK / ROS 2 driver is ever imported into ``megaRL``.
* External RUA harnesses (Fast-RUA, OpenRUA / uni-robot-agent, Hebbian RUA) and
  out-of-process simulators plug in behind :class:`EnvBackend` and
  :class:`ForkableEnvBackend` so ``AgentLoop``, ``TokenSessionTree``, and
  ``CoForkCoordinator`` work identically for coding agents and embodied agents.
* Generative World Models plug in behind :class:`WorldModelEnvBackend` with
  zero-copy latent ``snapshot()`` / ``fork()`` for imagined GRPO rollouts.
"""

from __future__ import annotations

import dataclasses
import json
import random
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import tensorplay as tp

from megarl.env import (
    EnvBackend,
    EnvResetResult,
    EnvStepResult,
    ForkableEnvBackend,
    SandboxTerminatedError,
    _rpc_retry,
)
from megarl.tools import ParsedToolCall, ToolResult

JobSafetyValidator = Callable[[str, Mapping[str, Any]], tuple[bool, str]]


def _http_json(
    url: str,
    *,
    method: str = "POST",
    payload: Mapping[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    body = (
        json.dumps(payload, separators=(",", ":")).encode("utf-8")
        if payload is not None
        else None
    )
    req_headers = {"Accept": "application/json"}
    if body is not None:
        req_headers["Content-Type"] = "application/json"
    if headers:
        req_headers.update(headers)
    req = Request(url, data=body, headers=req_headers, method=method)
    try:
        with urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw.strip() else {}
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace") if exc.fp else str(exc)
        if exc.code in (404, 410):
            raise SandboxTerminatedError(f"HTTP {exc.code}: {detail}") from exc
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc


class RUAHarnessEnvBackend:
    """System-2 Robot-Use Agent (RUA) harness adapter conforming to ``ForkableEnvBackend``.

    Wraps an external RUA harness (``OpenEnvBackend``, ``MCPEnvBackend``,
    ``SimRPCEnvBackend``, or a custom local harness) with:
    * Declarative tool allowlisting (Clean / Direct / Code-as-Policy / Hybrid)
    * Optional Hebbian-style System 2 -> System 1 typed-job safety validator
      (rejects unsafe calls before any motion reaches hardware/sim)
    * Observation timestamp tracking (``obs_ts_ns``) and turn latency telemetry
    * Transparent ``snapshot()`` / ``fork()`` forwarding for ``CoForkCoordinator``
    """

    def __init__(
        self,
        inner: EnvBackend,
        *,
        allowed_tools: Sequence[str] | None = None,
        job_validator: JobSafetyValidator | None = None,
        embodiment_id: str = "default",
        profile: str = "hybrid",
    ) -> None:
        self.inner = inner
        self.allowed_tools: frozenset[str] | None = (
            frozenset(str(t) for t in allowed_tools) if allowed_tools is not None else None
        )
        self.job_validator = job_validator
        self.embodiment_id = str(embodiment_id)
        self.profile = str(profile)
        self.last_obs_ts_ns: int = 0
        self.rejected_calls: int = 0

    def reset(
        self, prompt_ids: Sequence[int] | None = None, *, request_id: int = 0
    ) -> EnvResetResult:
        res = self.inner.reset(prompt_ids, request_id=request_id)
        self.last_obs_ts_ns = int(res.info.get("obs_ts_ns", time.time_ns()))
        info = dict(res.info)
        info.setdefault("embodiment_id", self.embodiment_id)
        info.setdefault("rua_profile", self.profile)
        info["obs_ts_ns"] = self.last_obs_ts_ns
        return EnvResetResult(observation=res.observation, info=info)

    def step(
        self,
        action_text: str,
        *,
        parsed_calls: Sequence[ParsedToolCall] = (),
        turn: int = 0,
    ) -> EnvStepResult:
        # Gate every parsed tool / typed robot job before forwarding to hardware or sim
        for call in parsed_calls:
            if self.allowed_tools is not None and call.name not in self.allowed_tools:
                self.rejected_calls += 1
                msg = (
                    f"RUA safety reject: tool {call.name!r} is not permitted under "
                    f"profile {self.profile!r}"
                )
                tr = ToolResult(
                    call_id=call.id,
                    name=call.name,
                    ok=False,
                    content=msg,
                    error=msg,
                )
                return EnvStepResult(
                    observation=msg,
                    reward=0.0,
                    done=False,
                    info={"safety_rejected": True, "tool": call.name},
                    tool_results=(tr,),
                    error=msg,
                )
            if self.job_validator is not None:
                ok, reason = self.job_validator(call.name, call.arguments)
                if not ok:
                    self.rejected_calls += 1
                    msg = f"RUA typed-job safety reject ({call.name}): {reason}"
                    tr = ToolResult(
                        call_id=call.id,
                        name=call.name,
                        ok=False,
                        content=msg,
                        error=msg,
                    )
                    return EnvStepResult(
                        observation=msg,
                        reward=0.0,
                        done=False,
                        info={"safety_rejected": True, "tool": call.name, "reason": reason},
                        tool_results=(tr,),
                        error=msg,
                    )

        t0 = time.perf_counter()
        res = self.inner.step(action_text, parsed_calls=parsed_calls, turn=turn)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.last_obs_ts_ns = int(res.info.get("obs_ts_ns", time.time_ns()))
        info = dict(res.info)
        info["obs_ts_ns"] = self.last_obs_ts_ns
        info["rua_step_ms"] = dt_ms
        info.setdefault("embodiment_id", self.embodiment_id)
        return EnvStepResult(
            observation=res.observation,
            reward=res.reward,
            done=res.done,
            truncated=res.truncated,
            info=info,
            tool_results=res.tool_results,
            error=res.error,
        )

    def snapshot(self) -> str:
        if not hasattr(self.inner, "snapshot"):
            raise NotImplementedError("wrapped RUA harness does not support snapshot()")
        return str(self.inner.snapshot())  # type: ignore[attr-defined]

    def fork(self, snapshot_id: str | None = None) -> RUAHarnessEnvBackend:
        if not hasattr(self.inner, "fork"):
            raise NotImplementedError("wrapped RUA harness does not support fork()")
        child_inner = self.inner.fork(snapshot_id)  # type: ignore[attr-defined]
        return RUAHarnessEnvBackend(
            child_inner,
            allowed_tools=tuple(self.allowed_tools) if self.allowed_tools is not None else None,
            job_validator=self.job_validator,
            embodiment_id=self.embodiment_id,
            profile=self.profile,
        )

    def close(self) -> None:
        self.inner.close()


class SimRPCEnvBackend:
    """Process-isolated physics simulator backend (``ForkableEnvBackend``).

    Talks to an out-of-process simulator server (LIBERO / ManiSkill / RoboLab /
    Isaac Lab / MuJoCo-MJX running in its own venv or container) over a narrow
    HTTP JSON protocol:
    * ``POST /sessions`` -> ``{"env_id": "..."}`` (or reuses ``env_id``)
    * ``POST /sessions/{id}/reset`` -> ``{"observation", "info"}``
    * ``POST /sessions/{id}/step`` -> ``{"observation", "reward", "done", "truncated", "info"}``
    * ``POST /sessions/{id}/snapshot`` -> ``{"snapshot_id": "..."}``
    * ``POST /sessions/{id}/fork`` -> ``{"env_id": "..."}``
    * ``DELETE /sessions/{id}``
    """

    def __init__(
        self,
        base_url: str,
        *,
        task: str = "",
        env_id: str | None = None,
        headers: Mapping[str, str] | None = None,
        timeout_s: float = 30.0,
        max_retries: int = 3,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.task = str(task)
        self._env_id = env_id
        self._headers = dict(headers) if headers else {}
        self.timeout_s = float(timeout_s)
        self.max_retries = int(max_retries)
        self._closed = False

    @property
    def env_id(self) -> str:
        if self._env_id is None:
            data = _rpc_retry(
                lambda: _http_json(
                    f"{self.base_url}/sessions",
                    method="POST",
                    payload={"task": self.task},
                    headers=self._headers,
                    timeout_s=self.timeout_s,
                ),
                idempotent=True,
                max_retries=self.max_retries,
            )
            self._env_id = str(data["env_id"])
        return self._env_id

    def reset(
        self, prompt_ids: Sequence[int] | None = None, *, request_id: int = 0
    ) -> EnvResetResult:
        eid = self.env_id
        data = _rpc_retry(
            lambda: _http_json(
                f"{self.base_url}/sessions/{eid}/reset",
                method="POST",
                payload={"request_id": int(request_id), "task": self.task},
                headers=self._headers,
                timeout_s=self.timeout_s,
            ),
            idempotent=True,
            max_retries=self.max_retries,
        )
        return EnvResetResult(
            observation=str(data.get("observation", "")),
            info=dict(data.get("info", {})),
        )

    def step(
        self,
        action_text: str,
        *,
        parsed_calls: Sequence[ParsedToolCall] = (),
        turn: int = 0,
    ) -> EnvStepResult:
        eid = self.env_id
        calls_payload = [
            {"id": c.id, "name": c.name, "arguments": dict(c.arguments)}
            for c in parsed_calls
        ]
        # Simulator step mutates physics state -> non-idempotent (do not blindly retry)
        data = _http_json(
            f"{self.base_url}/sessions/{eid}/step",
            method="POST",
            payload={
                "action_text": action_text,
                "tool_calls": calls_payload,
                "turn": int(turn),
            },
            headers=self._headers,
            timeout_s=self.timeout_s,
        )
        raw_results = data.get("tool_results") or ()
        tool_results = tuple(
            ToolResult(
                call_id=str(r.get("call_id", "")),
                name=str(r.get("name", "")),
                ok=bool(r.get("ok", True)),
                content=str(r.get("content", r.get("output", ""))),
                error=str(r.get("error", "")),
            )
            for r in raw_results
        )
        return EnvStepResult(
            observation=str(data.get("observation", "")),
            reward=None if data.get("reward") is None else float(data["reward"]),
            done=bool(data.get("done", False)),
            truncated=bool(data.get("truncated", False)),
            info=dict(data.get("info", {})),
            tool_results=tool_results,
            error=str(data.get("error", "")),
        )

    def snapshot(self) -> str:
        eid = self.env_id
        data = _rpc_retry(
            lambda: _http_json(
                f"{self.base_url}/sessions/{eid}/snapshot",
                method="POST",
                payload={},
                headers=self._headers,
                timeout_s=self.timeout_s,
            ),
            idempotent=True,
            max_retries=self.max_retries,
        )
        return str(data["snapshot_id"])

    def fork(self, snapshot_id: str | None = None) -> SimRPCEnvBackend:
        eid = self.env_id
        snap = snapshot_id if snapshot_id is not None else self.snapshot()
        data = _rpc_retry(
            lambda: _http_json(
                f"{self.base_url}/sessions/{eid}/fork",
                method="POST",
                payload={"snapshot_id": snap},
                headers=self._headers,
                timeout_s=self.timeout_s,
            ),
            idempotent=True,
            max_retries=self.max_retries,
        )
        return SimRPCEnvBackend(
            self.base_url,
            task=self.task,
            env_id=str(data["env_id"]),
            headers=self._headers,
            timeout_s=self.timeout_s,
            max_retries=self.max_retries,
        )

    def close(self) -> None:
        if self._closed or self._env_id is None:
            return
        self._closed = True
        try:
            _http_json(
                f"{self.base_url}/sessions/{self._env_id}",
                method="DELETE",
                payload=None,
                headers=self._headers,
                timeout_s=self.timeout_s,
            )
        except Exception:
            pass


class WorldModelEnvBackend:
    """Generative World-Model simulator implementing ``ForkableEnvBackend``.

    Wraps ``megainfer.contracts.embodied_modules.UniversalWorldModel`` so
    imagined rollouts share the exact same ``EnvBackend`` / ``ForkableEnvBackend``
    lifecycle as real physics simulators — with instant latent-state ``snapshot()``
    and ``fork()`` for parallel GRPO / DiffNFT branches.
    """

    def __init__(
        self,
        world_model: Any,
        *,
        initial_latent_fn: Callable[[int], tp.Tensor] | None = None,
        action_parser: Callable[[str, Sequence[ParsedToolCall]], tp.Tensor] | None = None,
        num_denoise_steps: int = 3,
        max_steps: int = 16,
        done_threshold: float = 0.5,
    ) -> None:
        self.world_model = world_model
        self.initial_latent_fn = initial_latent_fn
        self.action_parser = action_parser
        self.num_denoise_steps = int(num_denoise_steps)
        self.max_steps = int(max_steps)
        self.done_threshold = float(done_threshold)
        self._context: tp.Tensor | None = None
        self._step_count = 0
        self._snapshots: dict[str, tuple[tp.Tensor, int]] = {}
        self._snap_seq = 0

    def _default_initial_latent(self, request_id: int) -> tp.Tensor:
        cfg = self.world_model.config
        if self.initial_latent_fn is not None:
            return self.initial_latent_fn(request_id)
        return tp.zeros(
            (1, cfg.context_frames, cfg.latent_dim),
            dtype=self.world_model.dtype,
            device=self.world_model.device,
        )

    def _parse_action(
        self, action_text: str, parsed_calls: Sequence[ParsedToolCall]
    ) -> tp.Tensor:
        if self.action_parser is not None:
            return self.action_parser(action_text, parsed_calls)
        cfg = self.world_model.config
        try:
            raw = json.loads(action_text)
            t = tp.tensor(raw, dtype=self.world_model.dtype, device=self.world_model.device)
            if t.ndim == 1:
                t = t.reshape(1, 1, -1).expand(1, cfg.frame_chunk_size, cfg.action_dim)
            elif t.ndim == 2:
                t = t.unsqueeze(0)
            return t
        except Exception:
            return tp.zeros(
                (1, cfg.frame_chunk_size, cfg.action_dim),
                dtype=self.world_model.dtype,
                device=self.world_model.device,
            )

    def reset(
        self, prompt_ids: Sequence[int] | None = None, *, request_id: int = 0
    ) -> EnvResetResult:
        self._context = self._default_initial_latent(request_id).clone()
        self._step_count = 0
        norm = float(self._context.float().norm().item())
        return EnvResetResult(
            observation=json.dumps({"wm_step": 0, "latent_norm": round(norm, 5)}),
            info={"wm_step": 0, "latent_shape": list(self._context.shape)},
        )

    def step(
        self,
        action_text: str,
        *,
        parsed_calls: Sequence[ParsedToolCall] = (),
        turn: int = 0,
    ) -> EnvStepResult:
        if self._context is None:
            self.reset()
        assert self._context is not None
        actions = self._parse_action(action_text, parsed_calls)
        out = self.world_model.step_chunk(
            self._context,
            actions,
            num_steps=self.num_denoise_steps,
        )
        cfg = self.world_model.config
        merged = tp.cat((self._context, out.next_latents), dim=1)
        self._context = merged[:, -cfg.context_frames :].detach().clone()
        self._step_count += 1

        reward = float(out.reward[0].item()) if out.reward is not None else 0.0
        done_prob = (
            float(tp.sigmoid(out.done_logits[0]).item())
            if out.done_logits is not None
            else 0.0
        )
        done = done_prob >= self.done_threshold
        truncated = not done and self._step_count >= self.max_steps
        obs_dict = {
            "wm_step": self._step_count,
            "reward": round(reward, 5),
            "done_prob": round(done_prob, 5),
            "latent_norm": round(float(self._context.float().norm().item()), 5),
        }
        return EnvStepResult(
            observation=json.dumps(obs_dict),
            reward=reward,
            done=done or truncated,
            truncated=truncated,
            info={"wm_step": self._step_count, "latency_ms": out.latency_ms},
        )

    def snapshot(self) -> str:
        if self._context is None:
            self.reset()
        assert self._context is not None
        self._snap_seq += 1
        sid = f"wm-snap-{self._snap_seq}"
        self._snapshots[sid] = (self._context.detach().clone(), self._step_count)
        return sid

    def fork(self, snapshot_id: str | None = None) -> WorldModelEnvBackend:
        sid = snapshot_id if snapshot_id is not None else self.snapshot()
        if sid not in self._snapshots:
            raise KeyError(f"unknown world-model snapshot_id: {sid!r}")
        ctx, step_count = self._snapshots[sid]
        child = WorldModelEnvBackend(
            self.world_model,
            initial_latent_fn=self.initial_latent_fn,
            action_parser=self.action_parser,
            num_denoise_steps=self.num_denoise_steps,
            max_steps=self.max_steps,
            done_threshold=self.done_threshold,
        )
        child._context = ctx.detach().clone()
        child._step_count = step_count
        return child

    def close(self) -> None:
        self._snapshots.clear()
        self._context = None


@dataclasses.dataclass(frozen=True, slots=True)
class HILTransition:
    """One online robot transition tagged with policy vs. human intervention provenance."""

    obs_ts_ns: int
    embodiment_id: str
    policy_version: int
    payload_handle: int
    reward: float
    done: bool
    source: str = "policy"  # "policy" | "human"

    def validate(self) -> None:
        if self.source not in {"policy", "human"}:
            raise ValueError(f"HILTransition.source must be 'policy' or 'human', got {self.source!r}")


class HILCorrectionBuffer:
    """Thread-safe HIL-SERL / CEL mixed replay buffer (policy rollouts + human overrides)."""

    def __init__(self, *, capacity: int = 10_000, seed: int = 0) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = int(capacity)
        self._lock = threading.RLock()
        self._rng = random.Random(seed)
        self._policy: deque[HILTransition] = deque(maxlen=self.capacity)
        self._human: deque[HILTransition] = deque(maxlen=self.capacity)

    def add(self, transition: HILTransition) -> None:
        transition.validate()
        with self._lock:
            if transition.source == "human":
                self._human.append(transition)
            else:
                self._policy.append(transition)

    def counts(self) -> dict[str, int]:
        with self._lock:
            return {
                "policy": len(self._policy),
                "human": len(self._human),
                "total": len(self._policy) + len(self._human),
            }

    def sample_mixed(
        self,
        batch_size: int,
        *,
        human_ratio: float = 0.5,
    ) -> list[HILTransition]:
        """Sample a balanced batch mixing human interventions and autonomous policy rollouts."""
        if batch_size <= 0:
            return []
        if not 0.0 <= human_ratio <= 1.0:
            raise ValueError("human_ratio must be in [0, 1]")
        with self._lock:
            want_human = int(round(batch_size * human_ratio))
            have_human = list(self._human)
            have_policy = list(self._policy)
            if not have_human and not have_policy:
                return []
            if not have_human:
                want_human = 0
            elif not have_policy:
                want_human = batch_size
            want_policy = batch_size - want_human
            picked: list[HILTransition] = []
            if want_human > 0:
                picked.extend(self._rng.choices(have_human, k=want_human))
            if want_policy > 0:
                picked.extend(self._rng.choices(have_policy, k=want_policy))
            self._rng.shuffle(picked)
            return picked


__all__ = [
    "ForkableEnvBackend",
    "HILCorrectionBuffer",
    "HILTransition",
    "JobSafetyValidator",
    "RUAHarnessEnvBackend",
    "SimRPCEnvBackend",
    "WorldModelEnvBackend",
]
