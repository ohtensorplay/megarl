# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Decoupled Next-Gen Computer-Use Agent (CUA 2.0) RL backends, RLVR rewards, & bBoN.

Follows the exact ``megaRL`` anti-bloat boundary established in
``devdocs/env-backends.md`` and ``devdocs/embodied-rl.md``:
* Zero PyAutoGUI, Playwright, X11, VNC, Docker, VMware, or OSWorld imports ever
  enter ``megaRL``. Desktop/browser/mobile VMs run out-of-process behind narrow
  HTTP JSON or MCP boundaries.
* :class:`CUAHarnessEnvBackend` wraps any external desktop/browser backend with
  multi-dialect action parsing (UI-TARS / OpenAI / Anthropic / cua-bench),
  canonical coordinate projection (:class:`CoordinateSpaceSpec`), fail-closed
  :class:`CUASafetyPolicy` gating, sliding-window visual context management with
  content-hash frame deduplication, interleaved :class:`MediaObservation`
  attachment, and transparent ``snapshot()`` / ``fork()`` forwarding for
  ``CoForkCoordinator`` (KV Prefix × VM/Desktop Co-Forking).
* :class:`DesktopRPCEnvBackend` connects to out-of-process OSWorld, CUA-Gym,
  Playwright, Docker-Desktop, or ``cua-bench-rl`` HTTP worker servers (supporting
  both the unified forkable session protocol and native ``cua-bench-rl`` routes)
  with RLVR ``evaluate()`` support.
* Verifiable grounding & trajectory rewards (:func:`grounding_point_in_box_reward`,
  :func:`grounding_iou_reward`, :class:`CUATrajectoryReward`) and Agent-S3 style
  :class:`BehaviorBestOfNSelector` close the RLVR + test-time scaling + DPO loop.
"""

from __future__ import annotations

import base64
import dataclasses
import hashlib
import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from mega_spec.cua import (
    CUAAction,
    CUAActionSpaceSpec,
    CUAConfigError,
    CUASafetyPolicy,
    CUAToolProfile,
    CoordinateSpaceSpec,
    ScreenGeometry,
    parse_cua_actions,
)
from megainfer_recipes.cua import VisualContextWindow

from megarl.contracts import AgentTrajectory
from megarl.env import (
    EnvBackend,
    EnvResetResult,
    EnvStepResult,
    MediaObservation,
    SandboxTerminatedError,
    _rpc_retry,
)
from megarl.tools import ParsedToolCall, ToolResult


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


def _extract_screenshot_hash(info: Mapping[str, Any]) -> tuple[str | None, bytes | None]:
    if "screenshot_hash" in info and info["screenshot_hash"]:
        return str(info["screenshot_hash"]), None
    if "content_hash" in info and info["content_hash"]:
        return str(info["content_hash"]), None
    b64 = info.get("screenshot_b64") or info.get("screenshot")
    if isinstance(b64, str) and b64:
        try:
            raw = base64.b64decode(b64, validate=False)
            return hashlib.sha256(raw).hexdigest(), raw
        except Exception:
            return hashlib.sha256(b64.encode("utf-8")).hexdigest(), b64.encode("utf-8")
    raw_bytes = info.get("screenshot_bytes")
    if isinstance(raw_bytes, (bytes, bytearray)):
        raw = bytes(raw_bytes)
        return hashlib.sha256(raw).hexdigest(), raw
    return None, None


class CUAHarnessEnvBackend:
    """Next-Gen CUA 2.0 harness adapter conforming to ``ForkableEnvBackend``.

    Wraps any external desktop/browser environment (``DesktopRPCEnvBackend``,
    ``MCPEnvBackend`` for ``cua-driver``, ``E2BSandboxBackend`` Desktop, or
    ``OpenEnvBackend``) with:
    * Multi-dialect action parsing (UI-TARS / Anthropic / OpenAI / cua-bench /
      parsed tool calls) into canonical :class:`CUAAction` objects;
    * Declarative :class:`CUAToolProfile` & fail-closed :class:`CUASafetyPolicy`
      gating before any action reaches the OS/browser (safety violations return
      structured error observations as RL signal rather than crashing rollouts);
    * Automatic coordinate translation via :class:`CoordinateSpaceSpec` so
      policies always train in one canonical space regardless of VM resolution;
    * Sliding-window :class:`VisualContextWindow` with SHA-256 frame
      deduplication (emits ``screen_unchanged`` / ``unchanged_streak`` RL signals
      and attaches :class:`MediaObservation` placeholder spans for
      ``TokenSessionTree``);
    * Transparent ``snapshot()`` / ``fork()`` forwarding (cloning both the VM
      snapshot and the visual window) for ``CoForkCoordinator``.
    """

    def __init__(
        self,
        inner: EnvBackend,
        *,
        action_space: CUAActionSpaceSpec | None = None,
        safety_policy: CUASafetyPolicy | None = None,
        max_active_frames: int = 4,
        pin_initial_frame: bool = True,
        visual_placeholder_token_id: int = 151655,
        visual_tokens_per_frame: int | None = None,
        project_to_native_pixels: bool = True,
        visual_window: VisualContextWindow | None = None,
    ) -> None:
        self.inner = inner
        self.action_space = action_space or CUAActionSpaceSpec()
        self.action_space.validate()
        self.safety_policy = safety_policy or CUASafetyPolicy()
        self.safety_policy.validate()
        self.max_active_frames = int(max_active_frames)
        self.pin_initial_frame = bool(pin_initial_frame)
        self.visual_placeholder_token_id = int(visual_placeholder_token_id)
        self.visual_tokens_per_frame = (
            None if visual_tokens_per_frame is None else int(visual_tokens_per_frame)
        )
        self.project_to_native_pixels = bool(project_to_native_pixels)
        self.visual_window = (
            visual_window
            if visual_window is not None
            else VisualContextWindow(
                max_active_frames=self.max_active_frames,
                pin_initial_frame=self.pin_initial_frame,
            )
        )
        self.rejected_actions: int = 0
        self.total_steps: int = 0
        self.noop_steps: int = 0
        self.last_obs_ts_ns: int = 0

    @property
    def coord_spec(self) -> CoordinateSpaceSpec:
        return self.action_space.coord_spec

    def _build_media_from_result(
        self,
        existing_media: tuple[MediaObservation, ...],
        info: dict[str, Any],
        *,
        turn: int,
    ) -> tuple[MediaObservation, ...]:
        if existing_media:
            return existing_media
        content_hash, raw_bytes = _extract_screenshot_hash(info)
        if content_hash is None:
            return ()

        raw_scr = info.get("screen")
        screen = (
            ScreenGeometry.from_dict(raw_scr)
            if isinstance(raw_scr, Mapping)
            else self.action_space.coord_spec.screen
        )
        frame = self.visual_window.ingest(
            screen=screen,
            content_hash=content_hash,
            raw_bytes=raw_bytes,
            turn=turn,
            obs_ts_ns=int(info.get("obs_ts_ns", time.time_ns())),
            axtree_digest=str(info.get("axtree_digest", "")),
            active_app=str(info.get("active_app", "")),
            active_url=str(info.get("active_url", "")),
            media_handle=(
                None if info.get("media_handle") is None else int(info["media_handle"])
            ),
        )
        self.last_obs_ts_ns = frame.obs_ts_ns
        if frame.screen_unchanged:
            self.noop_steps += 1

        info["obs_ts_ns"] = frame.obs_ts_ns
        info["screenshot_hash"] = frame.content_hash
        info["screen_unchanged"] = frame.screen_unchanged
        info["unchanged_streak"] = self.visual_window.unchanged_streak
        info["active_visual_frames"] = len(self.visual_window.active_frames())
        info["evicted_visual_frames"] = self.visual_window.evicted_count()
        info["coord_digest"] = self.action_space.coord_spec.digest()

        n_toks = (
            self.visual_tokens_per_frame
            if self.visual_tokens_per_frame is not None
            else frame.num_visual_tokens
        )
        media_obs = MediaObservation(
            token_ids=(self.visual_placeholder_token_id,) * max(1, n_toks),
            grid_hw=frame.grid_hw,
            content_hash=frame.content_hash,
            media_handle=frame.media_handle,
            evicted=frame.evicted,
            screen_unchanged=frame.screen_unchanged,
        )
        return (media_obs,)

    def reset(
        self, prompt_ids: Sequence[int] | None = None, *, request_id: int = 0
    ) -> EnvResetResult:
        self.visual_window = VisualContextWindow(
            max_active_frames=self.max_active_frames,
            pin_initial_frame=self.pin_initial_frame,
        )
        self.total_steps = 0
        self.noop_steps = 0
        res = self.inner.reset(prompt_ids, request_id=request_id)
        info = dict(res.info)
        info.setdefault("cua_platform", self.action_space.platform)
        info.setdefault("cua_profile", self.action_space.tool_profile.profile)
        media = self._build_media_from_result(res.media, info, turn=0)
        return EnvResetResult(observation=res.observation, info=info, media=media)

    def _extract_actions(
        self, action_text: str, parsed_calls: Sequence[ParsedToolCall]
    ) -> list[CUAAction]:
        if parsed_calls:
            out: list[CUAAction] = []
            for call in parsed_calls:
                envelope = {"name": call.name, "arguments": dict(call.arguments)}
                out.extend(parse_cua_actions(json.dumps(envelope)))
            return out
        return parse_cua_actions(action_text)

    def step(
        self,
        action_text: str,
        *,
        parsed_calls: Sequence[ParsedToolCall] = (),
        turn: int = 0,
    ) -> EnvStepResult:
        self.total_steps += 1
        try:
            actions = self._extract_actions(action_text, parsed_calls)
        except CUAConfigError as exc:
            self.rejected_actions += 1
            msg = f"CUA action parse error: {exc}"
            return EnvStepResult(
                observation=msg,
                reward=0.0,
                done=False,
                info={"parse_error": True, "safety_rejected": False},
                error=msg,
            )

        if len(actions) > self.action_space.max_actions_per_turn:
            self.rejected_actions += 1
            msg = (
                f"CUA safety reject: {len(actions)} actions exceed "
                f"max_actions_per_turn={self.action_space.max_actions_per_turn}"
            )
            return EnvStepResult(
                observation=msg,
                reward=0.0,
                done=False,
                info={"safety_rejected": True, "reason": msg},
                error=msg,
            )

        for idx, act in enumerate(actions):
            ok, reason = self.safety_policy.check_action(
                act,
                coord_spec=self.action_space.coord_spec,
                profile=self.action_space.tool_profile,
            )
            if not ok:
                self.rejected_actions += 1
                msg = f"CUA safety reject ({act.kind}): {reason}"
                call_id = parsed_calls[idx].id if idx < len(parsed_calls) else f"cua:{turn}:{idx}"
                tr = ToolResult(
                    call_id=call_id,
                    name=act.kind,
                    ok=False,
                    content=msg,
                    error=msg,
                )
                return EnvStepResult(
                    observation=msg,
                    reward=0.0,
                    done=False,
                    info={"safety_rejected": True, "action_kind": act.kind, "reason": reason},
                    tool_results=(tr,),
                    error=msg,
                )

        latest_scr = (
            self.visual_window.frames[-1].screen
            if self.visual_window.frames
            else self.action_space.coord_spec.screen
        )
        projected = (
            [act.to_native_pixels(self.action_space.coord_spec, target_screen=latest_scr) for act in actions]
            if self.project_to_native_pixels
            else actions
        )
        canonical_payload = json.dumps(
            {"actions": [a.to_dict() for a in projected]}, separators=(",", ":")
        )

        t0 = time.perf_counter()
        res = self.inner.step(canonical_payload, parsed_calls=parsed_calls, turn=turn)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        info = dict(res.info)
        info["cua_step_ms"] = dt_ms
        info["cua_actions"] = [a.to_dict() for a in projected]
        info.setdefault("cua_platform", self.action_space.platform)
        media = self._build_media_from_result(res.media, info, turn=turn + 1)

        done = bool(res.done) or any(a.kind in {"done", "fail"} for a in projected)
        return EnvStepResult(
            observation=res.observation,
            reward=res.reward,
            done=done,
            truncated=res.truncated,
            info=info,
            tool_results=res.tool_results,
            error=res.error,
            media=media,
        )

    def evaluate(self) -> tuple[float, dict[str, Any]]:
        """Forward verifiable RLVR evaluation when supported by the inner backend."""
        if hasattr(self.inner, "evaluate"):
            return self.inner.evaluate()  # type: ignore[attr-defined]
        raise NotImplementedError("wrapped CUA backend does not implement evaluate()")

    def snapshot(self) -> str:
        if not hasattr(self.inner, "snapshot"):
            raise NotImplementedError("wrapped CUA backend does not support snapshot()")
        return str(self.inner.snapshot())  # type: ignore[attr-defined]

    def fork(self, snapshot_id: str | None = None) -> CUAHarnessEnvBackend:
        if not hasattr(self.inner, "fork"):
            raise NotImplementedError("wrapped CUA backend does not support fork()")
        child_inner = self.inner.fork(snapshot_id)  # type: ignore[attr-defined]
        return CUAHarnessEnvBackend(
            child_inner,
            action_space=self.action_space,
            safety_policy=self.safety_policy,
            max_active_frames=self.max_active_frames,
            pin_initial_frame=self.pin_initial_frame,
            visual_placeholder_token_id=self.visual_placeholder_token_id,
            visual_tokens_per_frame=self.visual_tokens_per_frame,
            project_to_native_pixels=self.project_to_native_pixels,
            visual_window=self.visual_window.clone(),
        )

    def close(self) -> None:
        self.inner.close()


class DesktopRPCEnvBackend:
    """Out-of-process desktop/browser VM worker client (``ForkableEnvBackend``).

    Supports two narrow HTTP JSON wire modes with zero VM/OS dependencies:
    1. ``protocol="unified"`` (default, recommended for OSWorld / CUA-Gym /
       Playwright / Docker-Desktop / BunshinFork workers):
       * ``POST /sessions`` -> ``{"env_id": "..."}``
       * ``POST /sessions/{id}/reset`` -> ``{"observation", "screenshot_b64", "screen", "info"}``
       * ``POST /sessions/{id}/step`` (non-idempotent, no silent retry)
       * ``POST /sessions/{id}/evaluate`` -> ``{"reward": 0..1, "info": {...}}``
       * ``POST /sessions/{id}/snapshot`` -> ``{"snapshot_id": "..."}``
       * ``POST /sessions/{id}/fork`` -> ``{"env_id": "..."}``
       * ``DELETE /sessions/{id}``
    2. ``protocol="cua_bench"`` (directly compatible with ``cua-bench-rl``
       ``worker_server.py`` routes: ``/reset``, ``/step``, ``/screenshot``,
       ``/shutdown``).
    """

    def __init__(
        self,
        base_url: str,
        *,
        task: str = "",
        task_index: int = 0,
        split: str = "train",
        protocol: str = "unified",
        env_id: str | int | None = None,
        headers: Mapping[str, str] | None = None,
        timeout_s: float = 60.0,
        max_retries: int = 3,
    ) -> None:
        if protocol not in {"unified", "cua_bench"}:
            raise ValueError(f"unsupported DesktopRPC protocol: {protocol!r}")
        self.base_url = base_url.rstrip("/")
        self.task = str(task)
        self.task_index = int(task_index)
        self.split = str(split)
        self.protocol = protocol
        self._env_id: str | int | None = env_id
        self._headers = dict(headers) if headers else {}
        self.timeout_s = float(timeout_s)
        self.max_retries = int(max_retries)
        self._closed = False

    @property
    def env_id(self) -> str | int:
        if self._env_id is None:
            if self.protocol == "cua_bench":
                raise RuntimeError("cua_bench env_id is allocated by reset()")
            data = _rpc_retry(
                lambda: _http_json(
                    f"{self.base_url}/sessions",
                    method="POST",
                    payload={"task": self.task, "task_index": self.task_index, "split": self.split},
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
        if self.protocol == "cua_bench":
            data = _rpc_retry(
                lambda: _http_json(
                    f"{self.base_url}/reset",
                    method="POST",
                    payload={
                        "env_path": self.task,
                        "task_index": self.task_index,
                        "split": self.split,
                        "timeout": int(self.timeout_s),
                    },
                    headers=self._headers,
                    timeout_s=self.timeout_s,
                ),
                idempotent=True,
                max_retries=self.max_retries,
            )
            self._env_id = int(data["env_id"])
            info: dict[str, Any] = {
                "env_id": self._env_id,
                "instruction": str(data.get("instruction", "")),
            }
            if data.get("screenshot"):
                info["screenshot_b64"] = str(data["screenshot"])
            return EnvResetResult(observation=info["instruction"], info=info)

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
        info = dict(data.get("info", {}))
        info.setdefault("env_id", eid)
        for k in ("screenshot_b64", "screenshot_hash", "screen", "axtree_digest", "active_url", "active_app"):
            if k in data and data[k] is not None:
                info[k] = data[k]
        return EnvResetResult(observation=str(data.get("observation", "")), info=info)

    def step(
        self,
        action_text: str,
        *,
        parsed_calls: Sequence[ParsedToolCall] = (),
        turn: int = 0,
    ) -> EnvStepResult:
        if self.protocol == "cua_bench":
            if self._env_id is None:
                raise RuntimeError("DesktopRPCEnvBackend(cua_bench) requires reset() before step()")
            try:
                parsed = json.loads(action_text)
                action_obj = (
                    parsed["actions"][0]
                    if isinstance(parsed, Mapping) and isinstance(parsed.get("actions"), list) and parsed["actions"]
                    else parsed
                )
            except Exception:
                action_obj = {"raw": action_text}
            # Non-idempotent: never replay a GUI click/keystroke silently.
            data = _http_json(
                f"{self.base_url}/step",
                method="POST",
                payload={"env_id": int(self._env_id), "action": action_obj},
                headers=self._headers,
                timeout_s=self.timeout_s,
            )
            info: dict[str, Any] = {"env_id": self._env_id}
            if data.get("screenshot"):
                info["screenshot_b64"] = str(data["screenshot"])
            return EnvStepResult(
                observation=str(data.get("observation", "")),
                reward=None if data.get("reward") is None else float(data["reward"]),
                done=bool(data.get("done", False)),
                truncated=bool(data.get("truncated", False)),
                info=info,
                error=str(data.get("error", "")),
            )

        eid = self.env_id
        payload: dict[str, Any] = {
            "action_text": action_text,
            "turn": int(turn),
            "tool_calls": [
                {"id": c.id, "name": c.name, "arguments": dict(c.arguments)} for c in parsed_calls
            ],
        }
        # Non-idempotent desktop step: fail fast without replaying.
        data = _http_json(
            f"{self.base_url}/sessions/{eid}/step",
            method="POST",
            payload=payload,
            headers=self._headers,
            timeout_s=self.timeout_s,
        )
        info = dict(data.get("info", {}))
        info.setdefault("env_id", eid)
        for k in ("screenshot_b64", "screenshot_hash", "screen", "axtree_digest", "active_url", "active_app"):
            if k in data and data[k] is not None:
                info[k] = data[k]
        return EnvStepResult(
            observation=str(data.get("observation", "")),
            reward=None if data.get("reward") is None else float(data["reward"]),
            done=bool(data.get("done", False)),
            truncated=bool(data.get("truncated", False)),
            info=info,
            error=str(data.get("error", "")),
        )

    def evaluate(self) -> tuple[float, dict[str, Any]]:
        """Invoke verifiable RLVR evaluation (OSWorld / CUA-Gym evaluator endpoint)."""
        if self.protocol == "cua_bench":
            raise NotImplementedError("cua_bench worker returns reward directly from /step")
        eid = self.env_id
        data = _rpc_retry(
            lambda: _http_json(
                f"{self.base_url}/sessions/{eid}/evaluate",
                method="POST",
                payload={},
                headers=self._headers,
                timeout_s=self.timeout_s,
            ),
            idempotent=True,
            max_retries=self.max_retries,
        )
        return float(data.get("reward", 0.0)), dict(data.get("info", {}))

    def snapshot(self) -> str:
        if self.protocol == "cua_bench":
            raise NotImplementedError("cua_bench worker protocol does not expose /snapshot")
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

    def fork(self, snapshot_id: str | None = None) -> DesktopRPCEnvBackend:
        if self.protocol == "cua_bench":
            raise NotImplementedError("cua_bench worker protocol does not expose /fork")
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
        return DesktopRPCEnvBackend(
            self.base_url,
            task=self.task,
            task_index=self.task_index,
            split=self.split,
            protocol=self.protocol,
            env_id=str(data["env_id"]),
            headers=self._headers,
            timeout_s=self.timeout_s,
            max_retries=self.max_retries,
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._env_id is None:
            return
        try:
            if self.protocol == "cua_bench":
                _http_json(
                    f"{self.base_url}/shutdown",
                    method="POST",
                    payload={"env_id": int(self._env_id)},
                    headers=self._headers,
                    timeout_s=min(10.0, self.timeout_s),
                )
            else:
                _http_json(
                    f"{self.base_url}/sessions/{self._env_id}",
                    method="DELETE",
                    headers=self._headers,
                    timeout_s=min(10.0, self.timeout_s),
                )
        except Exception:
            pass


# ---------------------------------------------------------------------------
# RLVR Verifiable CUA Grounding & Trajectory Rewards
# ---------------------------------------------------------------------------


def grounding_iou_reward(
    pred_box: tuple[float, float, float, float],
    target_box: tuple[float, float, float, float],
) -> float:
    """Exact 2D IoU reward in ``[0.0, 1.0]`` for bounding-box grounding RLVR."""
    px1, py1, px2, py2 = (
        min(pred_box[0], pred_box[2]),
        min(pred_box[1], pred_box[3]),
        max(pred_box[0], pred_box[2]),
        max(pred_box[1], pred_box[3]),
    )
    tx1, ty1, tx2, ty2 = (
        min(target_box[0], target_box[2]),
        min(target_box[1], target_box[3]),
        max(target_box[0], target_box[2]),
        max(target_box[1], target_box[3]),
    )
    ix1 = max(px1, tx1)
    iy1 = max(py1, ty1)
    ix2 = min(px2, tx2)
    iy2 = min(py2, ty2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_p = max(0.0, px2 - px1) * max(0.0, py2 - py1)
    area_t = max(0.0, tx2 - tx1) * max(0.0, ty2 - ty1)
    union = area_p + area_t - inter
    if union <= 0.0:
        return 0.0
    return float(max(0.0, min(1.0, inter / union)))


def grounding_point_in_box_reward(
    action: CUAAction | str,
    target_box_unit: tuple[float, float, float, float],
    *,
    coord_spec: CoordinateSpaceSpec | None = None,
    expected_kind: str | None = None,
    format_weight: float = 0.1,
    distance_shaping: float = 0.0,
) -> float:
    """UI-TARS / ScreenSpot verifiable click-grounding RLVR reward in ``[0.0, 1.0]``.

    * ``target_box_unit`` is ``(x1, y1, x2, y2)`` in unit ``[0, 1]`` space.
    * Awards ``format_weight`` for a valid parse matching ``expected_kind``,
      and full ``1.0`` when the predicted coordinate falls inside the target box
      (optionally shaped by smooth center-distance when ``distance_shaping > 0``).
    """
    spec = coord_spec or CoordinateSpaceSpec()
    if isinstance(action, str):
        try:
            parsed = parse_cua_actions(action)
        except CUAConfigError:
            return 0.0
        if not parsed:
            return 0.0
        act = parsed[0]
    else:
        act = action

    if expected_kind is not None and act.kind != expected_kind:
        return 0.0
    if act.x is None or act.y is None:
        return 0.0

    ux, uy = spec.to_unit_xy(act.x, act.y)
    x1, y1, x2, y2 = (
        min(target_box_unit[0], target_box_unit[2]),
        min(target_box_unit[1], target_box_unit[3]),
        max(target_box_unit[0], target_box_unit[2]),
        max(target_box_unit[1], target_box_unit[3]),
    )
    if x1 <= ux <= x2 and y1 <= uy <= y2:
        return 1.0

    score = float(max(0.0, min(1.0, format_weight)))
    if distance_shaping > 0.0:
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        dist = math.hypot(ux - cx, uy - cy)
        proximity = math.exp(-4.0 * dist)
        score = min(0.99, score + float(distance_shaping) * proximity)
    return score


@dataclasses.dataclass(frozen=True, slots=True)
class CUATrajectoryRewardConfig:
    """Composable RLVR trajectory reward shaping weights."""

    efficiency_bonus: float = 0.1
    max_turns_ref: int = 20
    noop_penalty: float = 0.02
    safety_penalty: float = 0.25
    min_reward: float = -1.0
    max_reward: float = 1.1


class CUATrajectoryReward:
    """Verifiable CUA episode reward combining RLVR success, efficiency, and safety."""

    def __init__(self, config: CUATrajectoryRewardConfig | None = None) -> None:
        self.config = config or CUATrajectoryRewardConfig()

    def score(
        self,
        trajectory: AgentTrajectory,
        *,
        verifiable_success: float,
        noop_steps: int = 0,
        safety_violations: int = 0,
    ) -> float:
        base = float(verifiable_success)
        num_turns = (max(trajectory.turn_ids) + 1) if trajectory.turn_ids else 1
        eff = 0.0
        if base > 0.5 and self.config.max_turns_ref > 0:
            ratio = max(0.0, 1.0 - (num_turns / float(self.config.max_turns_ref)))
            eff = self.config.efficiency_bonus * ratio
        penalty = (
            self.config.noop_penalty * max(0, int(noop_steps))
            + self.config.safety_penalty * max(0, int(safety_violations))
        )
        total = base + eff - penalty
        return float(max(self.config.min_reward, min(self.config.max_reward, total)))


# ---------------------------------------------------------------------------
# Behavior Best-of-N (Agent-S3 bBoN pattern): test-time scaling & DPO pairs
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, slots=True)
class BehaviorNarrative:
    """Compact deterministic summary of one CUA trajectory for bBoN comparison."""

    index: int
    branch_id: int | None
    num_turns: int
    num_frames: int
    unique_frames: int
    tool_calls_summary: tuple[str, ...]
    finish_reason: int
    reward: float | None
    narrative_text: str


ComparativeJudge = Callable[[Sequence[BehaviorNarrative]], int]


class BehaviorBestOfNSelector:
    """Agent-S3 Behavior Best-of-N (bBoN) trajectory narrator, selector, & DPO pair miner.

    Distills ``n`` parallel Co-Forked CUA rollouts into concise behavioral
    narratives (unique screen transitions, action sequence, finish reason,
    verifiable reward) so either:
    * A VLM/LLM comparative judge picks the winning trajectory at test time, OR
    * Deterministic verifiable-score + efficiency ranking selects the winner
      and mines ``(chosen, rejected)`` preference pairs for ``megatrain.alignment.dpo_loss``.
    """

    @staticmethod
    def narrate(trajectory: AgentTrajectory, *, index: int = 0) -> BehaviorNarrative:
        turns = (max(trajectory.turn_ids) + 1) if trajectory.turn_ids else 0
        frames = len(trajectory.media_attachments)
        unique_hashes = len({att.content_hash for att in trajectory.media_attachments})
        calls_summary = tuple(
            f"t{c.turn}:{c.name}({'ok' if c.ok else 'err'})" for c in trajectory.tool_calls
        )
        lines = [
            f"candidate={index} branch={trajectory.branch_id} turns={turns} "
            f"frames={frames} unique_screens={unique_hashes} finish={trajectory.finish_reason} "
            f"reward={trajectory.reward}",
            "actions=" + (", ".join(calls_summary) if calls_summary else "none"),
        ]
        return BehaviorNarrative(
            index=index,
            branch_id=trajectory.branch_id,
            num_turns=turns,
            num_frames=frames,
            unique_frames=unique_hashes,
            tool_calls_summary=calls_summary,
            finish_reason=trajectory.finish_reason,
            reward=trajectory.reward,
            narrative_text="\n".join(lines),
        )

    def select(
        self,
        trajectories: Sequence[AgentTrajectory],
        *,
        judge: ComparativeJudge | None = None,
    ) -> tuple[int, list[BehaviorNarrative]]:
        """Return ``(best_index, narratives)`` across ``n`` parallel CUA rollouts."""
        if not trajectories:
            raise ValueError("BehaviorBestOfNSelector.select requires at least one trajectory")
        narratives = [self.narrate(t, index=i) for i, t in enumerate(trajectories)]
        if judge is not None:
            chosen = int(judge(narratives))
            if not 0 <= chosen < len(trajectories):
                raise ValueError(f"comparative judge returned out-of-range index {chosen}")
            return chosen, narratives

        # Deterministic fallback: highest verifiable reward, then clean stop,
        # then more unique screen progress, then fewer turns.
        def _rank_key(n: BehaviorNarrative) -> tuple[float, int, int, int]:
            rew = float(n.reward) if n.reward is not None else float("-inf")
            clean_stop = 1 if n.finish_reason == 0 else 0
            return (rew, clean_stop, n.unique_frames, -n.num_turns)

        best = max(narratives, key=_rank_key)
        return best.index, narratives

    def mine_preference_pairs(
        self,
        trajectories: Sequence[AgentTrajectory],
        *,
        min_reward_margin: float = 0.25,
    ) -> list[tuple[AgentTrajectory, AgentTrajectory]]:
        """Extract ``(chosen, rejected)`` trajectory pairs for offline/online DPO."""
        if len(trajectories) < 2:
            return []
        best_idx, _ = self.select(trajectories)
        best = trajectories[best_idx]
        if best.reward is None:
            return []
        pairs: list[tuple[AgentTrajectory, AgentTrajectory]] = []
        for idx, cand in enumerate(trajectories):
            if idx == best_idx or cand.reward is None:
                continue
            if float(best.reward) - float(cand.reward) >= float(min_reward_margin):
                pairs.append((best, cand))
        return pairs


__all__ = [
    "BehaviorBestOfNSelector",
    "BehaviorNarrative",
    "CUAHarnessEnvBackend",
    "CUATrajectoryReward",
    "CUATrajectoryRewardConfig",
    "ComparativeJudge",
    "DesktopRPCEnvBackend",
    "grounding_iou_reward",
    "grounding_point_in_box_reward",
]
