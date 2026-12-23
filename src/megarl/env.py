"""Decoupled environment and sandbox backends for agentic RL.

``AgentLoop`` owns the training-critical token contract (token-in-token-out
ids, exact rollout logprobs, per-token policy versions, assistant-only loss
masks and prefix reconciliation). Everything *outside* that contract — tools,
worlds, grading environments and isolated code execution — sits behind the
narrow protocols defined here so megaRL can plug directly into major
open-source ecosystems instead of maintaining bespoke infrastructure:

* :class:`OpenEnvBackend` — Meta-PyTorch / Hugging Face **OpenEnv**
  (``POST /reset``, ``POST /step``, ``GET /state``, ``GET /health``, and
  optional WebSocket ``/ws``).
* :class:`MCPEnvBackend` — **Model Context Protocol (MCP)** via the official
  ``mcp`` Python SDK (Streamable HTTP, stdio, or custom in-process streams).
* :class:`E2BSandboxBackend` — **E2B** and **kvcache-ai/AgentENV (AENV)**
  Firecracker microVM sandboxes with pause, snapshot and fork primitives
  (uses the official ``e2b`` SDK when installed, or the compatible REST API).
* :class:`ToolRegistryEnv` — thin adapter wrapping :class:`megarl.tools.ToolRegistry`
  for in-process Python tool callbacks.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import random
import shlex
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from pathlib import Path
from typing import Any, Protocol, runtime_checkable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .tools import ParsedToolCall, Tool, ToolError, ToolRegistry, ToolResult, UnknownTool


# ---------------------------------------------------------------------------
# Core environment & sandbox protocols
# ---------------------------------------------------------------------------


class SandboxTerminatedError(RuntimeError):
    """The sandbox stopped or disappeared during execution (do not retry)."""


_TRANSIENT_HTTP_CODES = frozenset({408, 429, 500, 502, 503, 504})
_TRANSIENT_ERROR_NAMES = frozenset(
    {
        "ProtocolError",
        "LocalProtocolError",
        "WriteError",
        "ReadError",
        "ConnectError",
        "ConnectTimeout",
        "ReadTimeout",
        "WriteTimeout",
        "PoolTimeout",
        "RemoteProtocolError",
        "SSLError",
        "TimeoutError",
        "ConnectionResetError",
        "ConnectionAbortedError",
    }
)


def _is_transient_rpc_error(exc: BaseException) -> bool:
    """Classify retryable transport errors vs terminal sandbox failures."""
    if isinstance(exc, SandboxTerminatedError):
        return False
    name = type(exc).__name__
    msg = str(exc)
    if name == "SandboxException":
        return "does not exist" not in msg and "STOPPED state" not in msg
    if name in _TRANSIENT_ERROR_NAMES:
        return True
    if isinstance(exc, URLError):
        return True
    if isinstance(exc, RuntimeError) and msg.startswith("HTTP "):
        parts = msg.split(" ", 2)
        if len(parts) >= 2 and parts[1].isdigit():
            return int(parts[1]) in _TRANSIENT_HTTP_CODES
    return False


def _rpc_retry(
    op: Callable[[], Any],
    *,
    idempotent: bool = True,
    max_retries: int = 4,
    base_delay_sec: float = 0.25,
    cap_delay_sec: float = 8.0,
) -> Any:
    """Retry transient RPC failures with jittered backoff (slime-style).

    Non-idempotent operations fail fast on severed responses so a stateful
    command is never silently executed twice.
    """
    attempts = max(1, int(max_retries))
    last_err: BaseException | None = None
    for attempt in range(attempts):
        try:
            return op()
        except Exception as exc:
            if not idempotent or not _is_transient_rpc_error(exc):
                raise
            last_err = exc
            if attempt + 1 < attempts:
                ceiling = min(cap_delay_sec, base_delay_sec * (2**attempt))
                time.sleep(random.uniform(0.0, ceiling))
    assert last_err is not None
    raise last_err


def truncate_observation(text: str, max_chars: int, *, side: str = "right") -> str:
    """Truncate observation text according to ``side`` ('right', 'left', 'middle').

    Inspired by verl's ``tool_response_truncate_side``: compiler and test
    outputs usually carry the root cause at the tail, so ``left`` or ``middle``
    preserves more signal than blind right-truncation.
    """
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    marker = "\n...[truncated]...\n"
    if len(marker) >= max_chars:
        return text[-max_chars:] if side == "left" else text[:max_chars]
    budget = max_chars - len(marker)
    if side == "left":
        return marker + text[-budget:]
    if side == "middle":
        head = budget // 2
        tail = budget - head
        return text[:head] + marker + (text[-tail:] if tail else "")
    return text[:budget] + marker


@dataclasses.dataclass(frozen=True, slots=True)
class MediaObservation:
    """Interleaved visual/multimodal observation emitted by an environment turn.

    Bulk pixels travel out of band via ``media_handle`` or content-addressed
    cache keyed by ``content_hash``; only the visual placeholder ``token_ids``
    and grid geometry enter ``TokenSessionTree`` with ``loss_mask=0``.
    """

    token_ids: tuple[int, ...]
    grid_hw: tuple[int, int]
    content_hash: str
    media_handle: int | None = None
    evicted: bool = False
    screen_unchanged: bool = False


@dataclasses.dataclass(frozen=True, slots=True)
class EnvResetResult:
    """Initial observation returned by :meth:`EnvBackend.reset`."""

    observation: str = ""
    info: dict[str, Any] = dataclasses.field(default_factory=dict)
    media: tuple[MediaObservation, ...] = ()


@dataclasses.dataclass(frozen=True, slots=True)
class EnvStepResult:
    """One environment transition returned by :meth:`EnvBackend.step`."""

    observation: str = ""
    reward: float | None = None
    done: bool = False
    truncated: bool = False
    info: dict[str, Any] = dataclasses.field(default_factory=dict)
    tool_results: tuple[ToolResult, ...] = ()
    error: str = ""
    media: tuple[MediaObservation, ...] = ()


class EnvBackend(Protocol):
    """Minimal episode-environment boundary consumed by ``AgentLoop``."""

    def reset(
        self, prompt_ids: Sequence[int] | None = None, *, request_id: int = 0
    ) -> EnvResetResult: ...

    def step(
        self,
        action_text: str,
        *,
        parsed_calls: Sequence[ParsedToolCall] = (),
        turn: int = 0,
    ) -> EnvStepResult: ...

    def close(self) -> None: ...


class ForkableEnvBackend(EnvBackend, Protocol):
    """Optional capability for environments supporting fast snapshot/fork."""

    def snapshot(self) -> str: ...

    def fork(self, snapshot_id: str | None = None) -> ForkableEnvBackend: ...


@dataclasses.dataclass(frozen=True, slots=True)
class SandboxResult:
    """Outcome of running untrusted code inside a :class:`SandboxExecutor`."""

    exit_code: int
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False
    layer: str = ""
    metadata: dict[str, Any] = dataclasses.field(default_factory=dict)

    @property
    def succeeded(self) -> bool:
        return self.exit_code == 0 and not self.timed_out

    def to_dict(self) -> dict[str, Any]:
        return {
            "exit_code": self.exit_code,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "timed_out": self.timed_out,
            "succeeded": self.succeeded,
            "sandbox": self.layer,
            "metadata": dict(self.metadata),
        }


@runtime_checkable
class SandboxExecutor(Protocol):
    """Isolated code execution backend (AgentENV, E2B, or local fallback)."""

    def run(
        self,
        code: str,
        *,
        language: str = "python",
        timeout_ms: int = 5_000,
        memory_mb: int = 512,
        stdin: str = "",
        idempotent: bool = True,
    ) -> SandboxResult: ...

    def close(self) -> None: ...


@runtime_checkable
class StatefulSandbox(SandboxExecutor, Protocol):
    """Optional file read/write contract (slime-style) for detached execution."""

    def write_file(self, path: str, content: str | bytes | Path) -> None: ...

    def read_file(self, path: str) -> str: ...


def exec_and_wait(
    sandbox: StatefulSandbox,
    *,
    cmd: str,
    time_budget_sec: float,
    tag: str,
    workdir: str | None = None,
    poll_interval_sec: float = 0.5,
    want_output: bool = True,
    out_file: str | None = None,
) -> tuple[int, str]:
    """Run ``cmd`` detached and poll a completion marker (slime-style).

    Long-running builds/tests outlive a single HTTP/2 stream on cloud microVM
    gateways. Writing a launcher script, guarding spawn with ``mkdir``, and
    polling ``.done`` via short idempotent ``read_file`` RPCs survives severed
    streams without risking double execution and keeps idle-GC sandboxes alive.
    """
    out_path = out_file or f"/tmp/.{tag}.out"
    done_path = f"/tmp/.{tag}.done"
    launcher = f"/tmp/.{tag}.sh"
    lock_dir = f"/tmp/.{tag}.spawned"
    prefix = f"cd {shlex.quote(workdir)}\n" if workdir else ""
    body = f"#!/bin/bash\n{prefix}(\n{cmd}\n)\necho $? > {shlex.quote(done_path)}\n"
    sandbox.write_file(launcher, body)

    # Reset previous markers for this tag as a separate idempotent call.
    reset_res = sandbox.run(
        f"rm -rf {shlex.quote(lock_dir)} && rm -f {shlex.quote(out_path)} {shlex.quote(done_path)}",
        language="bash",
        timeout_ms=30_000,
        idempotent=True,
    )
    if not reset_res.succeeded:
        raise RuntimeError(f"exec_and_wait cleanup failed: {reset_res.stderr}")

    # mkdir guard dedupes any transport retry of the launcher spawn itself.
    spawn_res = sandbox.run(
        f"chmod +x {shlex.quote(launcher)}; "
        f"mkdir {shlex.quote(lock_dir)} 2>/dev/null || exit 0; "
        f"setsid bash {shlex.quote(launcher)} < /dev/null > {shlex.quote(out_path)} 2>&1 &",
        language="bash",
        timeout_ms=30_000,
        idempotent=True,
    )
    if not spawn_res.succeeded:
        raise RuntimeError(f"exec_and_wait spawn failed: {spawn_res.stderr}")

    deadline = time.monotonic() + max(0.0, float(time_budget_sec))
    while True:
        marker = sandbox.read_file(done_path).strip()
        if marker:
            try:
                exit_code = int(marker.splitlines()[-1].strip())
            except ValueError as exc:
                raise RuntimeError(f"invalid exit marker in {done_path}: {marker!r}") from exc
            output = sandbox.read_file(out_path) if want_output else ""
            return exit_code, output
        if time.monotonic() >= deadline:
            return -1, ""
        time.sleep(max(0.01, min(float(poll_interval_sec), max(0.01, deadline - time.monotonic()))))


def default_observation_renderer(
    calls: Sequence[ParsedToolCall], results: Sequence[ToolResult]
) -> str:
    """Render tool calls and results as the default XML observation block."""
    parts: list[str] = []
    for call, result in zip(calls, results):
        status = "ok" if result.ok else f"error: {result.error}"
        parts.append(
            f'<tool_result call_id="{call.id}" name="{call.name}" '
            f'status="{status}">\n{result.content}\n</tool_result>'
        )
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Local adapter: ToolRegistry -> EnvBackend
# ---------------------------------------------------------------------------


class ToolRegistryEnv:
    """Wrap a local :class:`ToolRegistry` behind the :class:`EnvBackend` API."""

    def __init__(
        self,
        registry: ToolRegistry,
        *,
        observation_renderer: Callable[
            [Sequence[ParsedToolCall], Sequence[ToolResult]], str
        ]
        | None = None,
        strict: bool = True,
    ) -> None:
        self.registry = registry
        self.observation_renderer = observation_renderer or default_observation_renderer
        self.strict = strict

    def reset(
        self, prompt_ids: Sequence[int] | None = None, *, request_id: int = 0
    ) -> EnvResetResult:
        del prompt_ids, request_id
        return EnvResetResult()

    def step(
        self,
        action_text: str,
        *,
        parsed_calls: Sequence[ParsedToolCall] = (),
        turn: int = 0,
    ) -> EnvStepResult:
        del action_text, turn
        if not parsed_calls:
            return EnvStepResult(done=True)
        try:
            results = tuple(self.registry.execute(parsed_calls))
        except (UnknownTool, ToolError, ValueError) as exc:
            if self.strict:
                return EnvStepResult(done=True, error=str(exc))
            results = tuple(
                ToolResult(call.id, call.name, False, "", str(exc), 0)
                for call in parsed_calls
            )
            observation = self.observation_renderer(parsed_calls, results)
            return EnvStepResult(
                observation=observation, tool_results=results, error=str(exc)
            )
        observation = self.observation_renderer(parsed_calls, results)
        return EnvStepResult(observation=observation, tool_results=results)

    def schemas(self) -> list[dict[str, Any]]:
        return self.registry.schemas()

    def close(self) -> None:
        self.registry.close()


# ---------------------------------------------------------------------------
# Internal HTTP JSON helper (stdlib, zero extra required dependency)
# ---------------------------------------------------------------------------


def _http_json(
    method: str,
    url: str,
    *,
    body: Mapping[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
    timeout: float = 30.0,
) -> tuple[int, Any]:
    req_headers = {"Accept": "application/json"}
    if headers:
        req_headers.update(headers)
    data: bytes | None = None
    if body is not None:
        data = json.dumps(body, separators=(",", ":")).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")
    request = Request(url, data=data, headers=req_headers, method=method.upper())
    try:
        with urlopen(request, timeout=timeout) as response:
            raw = response.read()
            status = int(response.status)
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"HTTP {exc.code} from {method.upper()} {url}: {detail}"
        ) from exc
    except URLError as exc:
        raise RuntimeError(f"failed {method.upper()} {url}: {exc.reason}") from exc
    if not raw:
        return status, {}
    try:
        return status, json.loads(raw.decode("utf-8"))
    except ValueError:
        return status, {"text": raw.decode("utf-8", errors="replace")}


# ---------------------------------------------------------------------------
# Meta-PyTorch / Hugging Face OpenEnv client
# ---------------------------------------------------------------------------


def _default_openenv_decoder(observation: Any) -> str:
    if observation is None:
        return ""
    if isinstance(observation, str):
        return observation
    if isinstance(observation, Mapping):
        for key in ("text", "content", "output", "message"):
            if key in observation and isinstance(observation[key], str):
                return observation[key]
        if "result" in observation:
            result = observation["result"]
            if isinstance(result, str):
                return result
            return json.dumps(result, ensure_ascii=False)
        filtered = {
            k: v for k, v in observation.items() if k not in ("done", "reward", "metadata")
        }
        return json.dumps(filtered or dict(observation), ensure_ascii=False)
    return json.dumps(observation, ensure_ascii=False)


def _default_openenv_encoder(
    action_text: str, parsed_calls: Sequence[ParsedToolCall], turn: int
) -> dict[str, Any]:
    del turn
    if parsed_calls:
        first = parsed_calls[0]
        return {
            "action_type": "tool_call",
            "tool_name": first.name,
            "arguments": first.arguments,
        }
    return {"action": action_text}


class OpenEnvBackend:
    """Client for **OpenEnv** servers (Meta-PyTorch / Hugging Face standard).

    Supports both stateless HTTP (``POST /reset``, ``POST /step``,
    ``GET /state``, ``GET /health``) and persistent WebSocket sessions
    (``transport="ws"`` over ``/ws``, requiring the optional ``websockets``
    package).
    """

    def __init__(
        self,
        base_url: str,
        *,
        transport: str = "http",
        token: str | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: float = 30.0,
        action_encoder: Callable[
            [str, Sequence[ParsedToolCall], int], dict[str, Any]
        ]
        | None = None,
        observation_decoder: Callable[[Any], str] | None = None,
        ws_path: str = "/ws",
    ) -> None:
        if transport not in ("http", "ws"):
            raise ValueError("transport must be 'http' or 'ws'")
        self.base_url = base_url.rstrip("/")
        self.transport = transport
        self.token = token
        self.timeout = float(timeout)
        self._headers = dict(headers or {})
        if token:
            self._headers.setdefault("Authorization", f"Bearer {token}")
        self.action_encoder = action_encoder or _default_openenv_encoder
        self.observation_decoder = observation_decoder or _default_openenv_decoder
        self.ws_path = ws_path if ws_path.startswith("/") else f"/{ws_path}"
        self._ws: Any = None
        self._ws_loop: asyncio.AbstractEventLoop | None = None
        self._ws_thread: threading.Thread | None = None

    def _parse_step_payload(self, payload: Mapping[str, Any]) -> EnvStepResult:
        obs_obj = payload.get("observation", payload)
        nested = obs_obj if isinstance(obs_obj, Mapping) else {}
        raw_reward = payload.get("reward", nested.get("reward"))
        reward = float(raw_reward) if raw_reward is not None else None
        done = bool(payload.get("done", nested.get("done", False)))
        truncated = bool(payload.get("truncated", nested.get("truncated", False)))
        info: dict[str, Any] = {}
        if isinstance(nested.get("metadata"), Mapping):
            info.update(nested["metadata"])
        if isinstance(payload.get("info"), Mapping):
            info.update(payload["info"])
        return EnvStepResult(
            observation=self.observation_decoder(obs_obj),
            reward=reward,
            done=done,
            truncated=truncated,
            info=info,
        )

    def _ws_url(self) -> str:
        if self.base_url.startswith("https://"):
            return "wss://" + self.base_url[len("https://") :] + self.ws_path
        if self.base_url.startswith("http://"):
            return "ws://" + self.base_url[len("http://") :] + self.ws_path
        return self.base_url + self.ws_path

    def _ensure_ws(self) -> None:
        if self._ws is not None:
            return
        try:
            import websockets
        except ImportError as exc:  # pragma: no cover - optional extra
            raise ImportError(
                "OpenEnvBackend(transport='ws') requires 'websockets'; "
                "install with `pip install megarl[env-openenv]`"
            ) from exc
        loop = asyncio.new_event_loop()
        thread = threading.Thread(
            target=loop.run_forever, name="megarl-openenv-ws", daemon=True
        )
        thread.start()

        async def _connect() -> Any:
            kwargs: dict[str, Any] = {"open_timeout": self.timeout}
            if self._headers:
                kwargs["additional_headers"] = self._headers
            return await websockets.connect(self._ws_url(), **kwargs)

        try:
            ws = asyncio.run_coroutine_threadsafe(_connect(), loop).result(
                timeout=self.timeout
            )
        except Exception:
            loop.call_soon_threadsafe(loop.stop)
            thread.join(timeout=2.0)
            raise
        self._ws = ws
        self._ws_loop = loop
        self._ws_thread = thread

    def _ws_rpc(self, message: Mapping[str, Any]) -> dict[str, Any]:
        self._ensure_ws()
        assert self._ws is not None and self._ws_loop is not None

        async def _exchange() -> dict[str, Any]:
            await self._ws.send(json.dumps(message, separators=(",", ":")))
            reply = await asyncio.wait_for(self._ws.recv(), timeout=self.timeout)
            return json.loads(reply)

        return asyncio.run_coroutine_threadsafe(_exchange(), self._ws_loop).result(
            timeout=self.timeout + 1.0
        )

    def health(self) -> dict[str, Any]:
        _, payload = _http_json(
            "GET", f"{self.base_url}/health", headers=self._headers, timeout=self.timeout
        )
        return dict(payload) if isinstance(payload, Mapping) else {"raw": payload}

    def state(self) -> dict[str, Any]:
        if self.transport == "ws":
            return self._ws_rpc({"type": "state"})
        _, payload = _http_json(
            "GET", f"{self.base_url}/state", headers=self._headers, timeout=self.timeout
        )
        return dict(payload) if isinstance(payload, Mapping) else {"raw": payload}

    def reset(
        self, prompt_ids: Sequence[int] | None = None, *, request_id: int = 0
    ) -> EnvResetResult:
        del prompt_ids
        if self.transport == "ws":
            payload = self._ws_rpc({"type": "reset", "request_id": request_id})
        else:
            _, payload = _http_json(
                "POST",
                f"{self.base_url}/reset",
                body={"request_id": request_id} if request_id else {},
                headers=self._headers,
                timeout=self.timeout,
            )
        obs_obj = payload.get("observation", payload) if isinstance(payload, Mapping) else payload
        info: dict[str, Any] = {}
        if isinstance(obs_obj, Mapping) and isinstance(obs_obj.get("metadata"), Mapping):
            info.update(obs_obj["metadata"])
        return EnvResetResult(observation=self.observation_decoder(obs_obj), info=info)

    def step(
        self,
        action_text: str,
        *,
        parsed_calls: Sequence[ParsedToolCall] = (),
        turn: int = 0,
    ) -> EnvStepResult:
        action = self.action_encoder(action_text, parsed_calls, turn)
        if self.transport == "ws":
            message = dict(action)
            message.setdefault("type", "step")
            payload = self._ws_rpc(message)
        else:
            _, payload = _http_json(
                "POST",
                f"{self.base_url}/step",
                body=action,
                headers=self._headers,
                timeout=self.timeout,
            )
        if not isinstance(payload, Mapping):
            return EnvStepResult(observation=str(payload))
        return self._parse_step_payload(payload)

    def close(self) -> None:
        ws, loop, thread = self._ws, self._ws_loop, self._ws_thread
        self._ws = self._ws_loop = self._ws_thread = None
        if ws is not None and loop is not None:
            try:
                asyncio.run_coroutine_threadsafe(ws.close(), loop).result(timeout=5.0)
            except Exception:
                pass
        if loop is not None:
            loop.call_soon_threadsafe(loop.stop)
        if thread is not None:
            thread.join(timeout=5.0)

    def __enter__(self) -> OpenEnvBackend:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Model Context Protocol (MCP) backend via the official `mcp` Python SDK
# ---------------------------------------------------------------------------


def _mcp_tool_schema(tool: Any) -> dict[str, Any]:
    """Convert an MCP Tool (v1 or v2 field names) to OpenAI function schema."""
    name = str(getattr(tool, "name"))
    description = str(getattr(tool, "description", "") or "")
    params = getattr(tool, "input_schema", None)
    if params is None:
        params = getattr(tool, "inputSchema", None)
    if not isinstance(params, Mapping):
        params = {"type": "object", "properties": {}}
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": dict(params),
        },
    }


def _mcp_result_text(result: Any) -> tuple[bool, str, str]:
    """Extract (ok, content, error) from an MCP CallToolResult (v1 or v2)."""
    is_error = bool(
        getattr(result, "is_error", None)
        if getattr(result, "is_error", None) is not None
        else getattr(result, "isError", False)
    )
    parts: list[str] = []
    for block in getattr(result, "content", ()) or ():
        text = getattr(block, "text", None)
        if isinstance(text, str):
            parts.append(text)
        else:
            parts.append(str(block))
    if not parts:
        structured = getattr(result, "structured_content", None)
        if structured is None:
            structured = getattr(result, "structuredContent", None)
        if structured is not None:
            parts.append(json.dumps(structured, ensure_ascii=False))
    body = "\n".join(parts)
    if is_error:
        return False, "", body or "MCP tool returned error"
    return True, body, ""


class MCPEnvBackend:
    """Client adapter for **Model Context Protocol (MCP)** tool servers.

    Connects via the official ``mcp`` Python SDK using one of:

    * ``url`` — Streamable HTTP endpoint (``mcp.client.streamable_http``),
    * ``stdio`` — subprocess server (``mcp.StdioServerParameters``), or
    * ``transport_factory`` — async context manager yielding ``(read, write)``
      streams (useful for custom transports or in-process tests).

    The async MCP session lives on a dedicated background event loop thread so
    synchronous ``AgentLoop`` execution stays simple and deadlock-free.
    """

    def __init__(
        self,
        *,
        url: str | None = None,
        stdio: Any = None,
        transport_factory: Callable[[], AbstractAsyncContextManager[Any]] | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: float = 30.0,
        strict: bool = True,
        observation_renderer: Callable[
            [Sequence[ParsedToolCall], Sequence[ToolResult]], str
        ]
        | None = None,
    ) -> None:
        sources = sum(x is not None for x in (url, stdio, transport_factory))
        if sources != 1:
            raise ValueError(
                "MCPEnvBackend needs exactly one of 'url', 'stdio', or 'transport_factory'"
            )
        self.url = url
        self.stdio = stdio
        self.transport_factory = transport_factory
        self.headers = dict(headers or {})
        self.timeout = float(timeout)
        self.strict = strict
        self.observation_renderer = observation_renderer or default_observation_renderer
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._session: Any = None
        self._stop_event: asyncio.Event | None = None
        self._ready = threading.Event()
        self._connect_error: BaseException | None = None
        self._tool_cache: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    def _run_session_thread(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        try:
            loop.run_until_complete(self._session_main())
        except BaseException as exc:  # pragma: no cover - surfaced via _ready
            if not self._ready.is_set():
                self._connect_error = exc
                self._ready.set()
        finally:
            loop.close()

    def _make_transport(self) -> AbstractAsyncContextManager[Any]:
        if self.transport_factory is not None:
            return self.transport_factory()
        if self.stdio is not None:
            from mcp import stdio_client

            return stdio_client(self.stdio)
        from mcp.client.streamable_http import streamable_http_client

        assert self.url is not None
        if self.headers:
            import httpx

            http_client = httpx.AsyncClient(headers=self.headers, timeout=self.timeout)
            return streamable_http_client(self.url, http_client=http_client)
        return streamable_http_client(self.url)

    async def _session_main(self) -> None:
        from mcp import ClientSession

        stop = asyncio.Event()
        self._stop_event = stop
        async with self._make_transport() as streams:
            read_stream, write_stream = streams[0], streams[1]
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                listed = await session.list_tools()
                tools = getattr(listed, "tools", ()) or ()
                self._tool_cache = {
                    str(getattr(tool, "name")): _mcp_tool_schema(tool) for tool in tools
                }
                self._session = session
                self._ready.set()
                await stop.wait()

    def connect(self) -> None:
        """Start the background MCP session and discover remote tools."""
        with self._lock:
            if self._session is not None:
                return
            try:
                import mcp  # noqa: F401
            except ImportError as exc:  # pragma: no cover - optional extra
                raise ImportError(
                    "MCPEnvBackend requires the official 'mcp' SDK; "
                    "install with `pip install megarl[env-mcp]`"
                ) from exc
            self._ready.clear()
            self._connect_error = None
            thread = threading.Thread(
                target=self._run_session_thread, name="megarl-mcp", daemon=True
            )
            self._thread = thread
            thread.start()
        if not self._ready.wait(timeout=self.timeout):
            self.close()
            raise TimeoutError(f"MCP session failed to initialize within {self.timeout}s")
        if self._connect_error is not None:
            err = self._connect_error
            self.close()
            raise RuntimeError(f"MCP connection failed: {err}") from err

    def schemas(self) -> list[dict[str, Any]]:
        self.connect()
        return list(self._tool_cache.values())

    def tool_names(self) -> list[str]:
        self.connect()
        return sorted(self._tool_cache)

    def refresh_tools(self) -> list[dict[str, Any]]:
        self.connect()
        assert self._loop is not None and self._session is not None

        async def _list() -> list[dict[str, Any]]:
            listed = await self._session.list_tools()
            tools = getattr(listed, "tools", ()) or ()
            self._tool_cache = {
                str(getattr(tool, "name")): _mcp_tool_schema(tool) for tool in tools
            }
            return list(self._tool_cache.values())

        return asyncio.run_coroutine_threadsafe(_list(), self._loop).result(
            timeout=self.timeout
        )

    def call_tool(self, call: ParsedToolCall) -> ToolResult:
        self.connect()
        assert self._loop is not None and self._session is not None
        started = time.monotonic()

        async def _call() -> Any:
            return await self._session.call_tool(call.name, call.arguments)

        try:
            raw = asyncio.run_coroutine_threadsafe(_call(), self._loop).result(
                timeout=self.timeout
            )
            ok, content, error = _mcp_result_text(raw)
        except Exception as exc:
            ok, content, error = False, "", f"{type(exc).__name__}: {exc}"
        elapsed = int((time.monotonic() - started) * 1000)
        return ToolResult(call.id, call.name, ok, content, error, elapsed)

    def reset(
        self, prompt_ids: Sequence[int] | None = None, *, request_id: int = 0
    ) -> EnvResetResult:
        del prompt_ids, request_id
        self.connect()
        return EnvResetResult(info={"tools": sorted(self._tool_cache)})

    def step(
        self,
        action_text: str,
        *,
        parsed_calls: Sequence[ParsedToolCall] = (),
        turn: int = 0,
    ) -> EnvStepResult:
        del action_text, turn
        if not parsed_calls:
            return EnvStepResult(done=True)
        self.connect()
        # All-or-nothing check against discovered tool names before invoking any.
        missing = [call.name for call in parsed_calls if call.name not in self._tool_cache]
        if missing:
            err = f"unknown MCP tool(s): {', '.join(missing)}"
            if self.strict:
                return EnvStepResult(done=True, error=err)
            results = tuple(
                ToolResult(call.id, call.name, False, "", err, 0) for call in parsed_calls
            )
            return EnvStepResult(
                observation=self.observation_renderer(parsed_calls, results),
                tool_results=results,
                error=err,
            )
        results = tuple(self.call_tool(call) for call in parsed_calls)
        return EnvStepResult(
            observation=self.observation_renderer(parsed_calls, results),
            tool_results=results,
        )

    def close(self) -> None:
        loop, stop, thread = self._loop, self._stop_event, self._thread
        self._loop = self._stop_event = self._thread = self._session = None
        if loop is not None and stop is not None and not loop.is_closed():
            loop.call_soon_threadsafe(stop.set)
        if thread is not None:
            thread.join(timeout=5.0)

    def __enter__(self) -> MCPEnvBackend:
        self.connect()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


# ---------------------------------------------------------------------------
# E2B & kvcache-ai/AgentENV (AENV) Firecracker microVM sandbox backend
# ---------------------------------------------------------------------------


class E2BSandboxBackend:
    """Adapter for **E2B** and **kvcache-ai/AgentENV (AENV)** sandboxes.

    Supports both:

    * ``backend="sdk"`` — the official ``e2b`` Python SDK (automatically
      honoring ``E2B_API_URL`` and ``E2B_API_KEY``, the documented AgentENV
      integration path);
    * ``backend="rest"`` — direct E2B/AgentENV-compatible REST client
      (``POST /sandboxes``, ``/pause``, ``/snapshots``, ``/connect``,
      ``/fork``, ``DELETE /sandboxes/{id}``, and command execution via
      ``POST /sandboxes/{id}/commands`` or a custom ``exec_url``);
    * ``backend="auto"`` (default) — uses the ``e2b`` SDK if installed,
      otherwise falls back to the REST client.

    Conforms to both :class:`SandboxExecutor` and :class:`ForkableEnvBackend`
    so the same microVM can power code graders, sandboxed Python tools, or
    GRPO trajectory branching via instant snapshot & fork.
    """

    def __init__(
        self,
        *,
        api_url: str | None = None,
        api_key: str | None = None,
        template: str = "base",
        timeout: float = 60.0,
        backend: str = "auto",
        sandbox_id: str | None = None,
        exec_path_template: str = "/sandboxes/{sandbox_id}/commands",
        files_path_template: str = "/sandboxes/{sandbox_id}/files",
        image_metadata_key: str | None = None,
        size: str | None = None,
        rpc_retries: int = 4,
        _sdk_sandbox: Any = None,
    ) -> None:
        if backend not in ("auto", "sdk", "rest"):
            raise ValueError("backend must be 'auto', 'sdk' or 'rest'")
        self.api_url = (
            api_url
            or os.environ.get("E2B_API_URL")
            or "https://api.e2b.app"
        ).rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("E2B_API_KEY", "")
        self.template = template
        self.timeout = float(timeout)
        self.exec_path_template = exec_path_template
        self.files_path_template = files_path_template
        self.image_metadata_key = image_metadata_key or os.environ.get("E2B_IMAGE_METADATA_KEY") or None
        self.size = size
        self.rpc_retries = max(1, int(rpc_retries))
        self._sandbox_id = sandbox_id
        self._sdk_sandbox = _sdk_sandbox
        if backend == "auto":
            try:
                import e2b  # noqa: F401

                self.backend = "sdk"
            except ImportError:
                self.backend = "rest"
        else:
            self.backend = backend

    @property
    def sandbox_id(self) -> str | None:
        if self._sdk_sandbox is not None:
            return getattr(self._sdk_sandbox, "sandbox_id", self._sandbox_id)
        return self._sandbox_id

    @property
    def layer(self) -> str:
        return "e2b_sdk" if self.backend == "sdk" else "e2b_rest"

    def _headers(self) -> dict[str, str]:
        headers: dict[str, str] = {}
        if self.api_key:
            headers["X-API-Key"] = self.api_key
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _create_metadata(self) -> dict[str, str]:
        metadata: dict[str, str] = {}
        if self.image_metadata_key:
            metadata[self.image_metadata_key] = self.template
            if self.size:
                prefix = (
                    self.image_metadata_key.rsplit("/", 1)[0]
                    if "/" in self.image_metadata_key
                    else ""
                )
                size_key = f"{prefix}/size" if prefix else "size"
                metadata[size_key] = self.size
        return metadata

    def _ensure_created(self) -> str:
        if self.backend == "sdk":
            if self._sdk_sandbox is None:
                from e2b import Sandbox

                metadata = self._create_metadata()
                if self._sandbox_id is not None:
                    self._sdk_sandbox = _rpc_retry(
                        lambda: Sandbox.connect(self._sandbox_id),
                        idempotent=True,
                        max_retries=self.rpc_retries,
                    )
                else:
                    kwargs: dict[str, Any] = {"template": self.template}
                    if metadata:
                        kwargs["metadata"] = metadata
                    self._sdk_sandbox = _rpc_retry(
                        lambda: Sandbox.create(**kwargs),
                        idempotent=True,
                        max_retries=self.rpc_retries,
                    )
                self._sandbox_id = str(getattr(self._sdk_sandbox, "sandbox_id", ""))
            return self._sandbox_id or ""
        if self._sandbox_id is None:
            body: dict[str, Any] = {"templateID": self.template, "timeout": int(self.timeout)}
            metadata = self._create_metadata()
            if metadata:
                body["metadata"] = metadata
            _, payload = _rpc_retry(
                lambda: _http_json(
                    "POST",
                    f"{self.api_url}/sandboxes",
                    body=body,
                    headers=self._headers(),
                    timeout=self.timeout,
                ),
                idempotent=True,
                max_retries=self.rpc_retries,
            )
            sid = payload.get("sandboxID") or payload.get("sandbox_id") or payload.get("id")
            if not sid:
                raise RuntimeError(f"E2B/AgentENV create did not return sandbox id: {payload}")
            self._sandbox_id = str(sid)
        return self._sandbox_id

    def run(
        self,
        code: str,
        *,
        language: str = "python",
        timeout_ms: int = 5_000,
        memory_mb: int = 512,
        stdin: str = "",
        idempotent: bool = True,
    ) -> SandboxResult:
        del memory_mb  # microVM sizing is controlled by the template
        sid = self._ensure_created()
        timeout_secs = max(1.0, timeout_ms / 1000.0)
        if self.backend == "sdk":
            if language == "python":
                cmd = f"python3 -c {_shell_quote(code)}"
            elif language in ("sh", "bash"):
                cmd = code
            else:
                raise ValueError(f"unsupported sandbox language: {language!r}")
            try:
                exec_res = _rpc_retry(
                    lambda: self._sdk_sandbox.commands.run(
                        cmd, timeout=timeout_secs, envs={}
                    ),
                    idempotent=idempotent,
                    max_retries=self.rpc_retries,
                )
            except TimeoutError as exc:
                return SandboxResult(
                    exit_code=-1,
                    stderr=str(exc),
                    timed_out=True,
                    layer=self.layer,
                    metadata={"sandbox_id": sid},
                )
            except Exception as exc:
                if type(exc).__name__ == "CommandExitException":
                    return SandboxResult(
                        exit_code=int(getattr(exc, "exit_code", 1)),
                        stdout=str(getattr(exc, "stdout", "") or ""),
                        stderr=str(getattr(exc, "stderr", "") or ""),
                        timed_out=False,
                        layer=self.layer,
                        metadata={"sandbox_id": sid},
                    )
                if "STOPPED state" in str(exc) or "does not exist" in str(exc):
                    raise SandboxTerminatedError(str(exc)) from exc
                raise
            return SandboxResult(
                exit_code=int(getattr(exec_res, "exit_code", 0)),
                stdout=str(getattr(exec_res, "stdout", "")),
                stderr=str(getattr(exec_res, "stderr", "")),
                timed_out=False,
                layer=self.layer,
                metadata={"sandbox_id": sid},
            )

        path = self.exec_path_template.format(sandbox_id=sid)
        body: dict[str, Any] = {
            "language": language,
            "code": code,
            "timeout_ms": int(timeout_ms),
        }
        if stdin:
            body["stdin"] = stdin
        try:
            _, payload = _rpc_retry(
                lambda: _http_json(
                    "POST",
                    f"{self.api_url}{path}",
                    body=body,
                    headers=self._headers(),
                    timeout=timeout_secs + 5.0,
                ),
                idempotent=idempotent,
                max_retries=self.rpc_retries,
            )
        except RuntimeError as exc:
            if "HTTP 404 " in str(exc) or "STOPPED state" in str(exc):
                raise SandboxTerminatedError(str(exc)) from exc
            raise
        exit_code = payload.get("exit_code", payload.get("exitCode", 0))
        return SandboxResult(
            exit_code=int(exit_code),
            stdout=str(payload.get("stdout", "")),
            stderr=str(payload.get("stderr", "")),
            timed_out=bool(payload.get("timed_out", payload.get("timedOut", False))),
            layer=self.layer,
            metadata={"sandbox_id": sid},
        )

    def write_file(self, path: str, content: str | bytes | Path) -> None:
        sid = self._ensure_created()
        if isinstance(content, Path):
            data: str | bytes = content.read_bytes()
        else:
            data = content
        if self.backend == "sdk":
            _rpc_retry(
                lambda: self._sdk_sandbox.files.write(path, data),
                idempotent=True,
                max_retries=self.rpc_retries,
            )
            return
        text = data.decode("utf-8", errors="replace") if isinstance(data, bytes) else data
        files_path = self.files_path_template.format(sandbox_id=sid)
        _rpc_retry(
            lambda: _http_json(
                "PUT",
                f"{self.api_url}{files_path}",
                body={"path": path, "content": text},
                headers=self._headers(),
                timeout=self.timeout,
            ),
            idempotent=True,
            max_retries=self.rpc_retries,
        )

    def read_file(self, path: str) -> str:
        sid = self._ensure_created()
        if self.backend == "sdk":
            try:
                return str(
                    _rpc_retry(
                        lambda: self._sdk_sandbox.files.read(path),
                        idempotent=True,
                        max_retries=self.rpc_retries,
                    )
                )
            except Exception as exc:
                if type(exc).__name__ == "FileNotFoundException":
                    return ""
                raise
        files_path = self.files_path_template.format(sandbox_id=sid)
        from urllib.parse import quote

        try:
            _, payload = _rpc_retry(
                lambda: _http_json(
                    "GET",
                    f"{self.api_url}{files_path}?path={quote(path, safe='')}",
                    headers=self._headers(),
                    timeout=self.timeout,
                ),
                idempotent=True,
                max_retries=self.rpc_retries,
            )
        except RuntimeError as exc:
            if "HTTP 404 " in str(exc):
                return ""
            raise
        if isinstance(payload, Mapping):
            return str(payload.get("content", payload.get("text", "")))
        return str(payload)

    def pause(self, *, mode: str = "full") -> None:
        sid = self._ensure_created()
        if self.backend == "sdk":
            self._sdk_sandbox.pause()
            return
        _http_json(
            "POST",
            f"{self.api_url}/sandboxes/{sid}/pause",
            body={"mode": mode},
            headers=self._headers(),
            timeout=self.timeout,
        )

    def resume(self) -> None:
        sid = self._ensure_created()
        if self.backend == "sdk":
            from e2b import Sandbox

            self._sdk_sandbox = Sandbox.connect(sid)
            return
        _http_json(
            "POST",
            f"{self.api_url}/sandboxes/{sid}/connect",
            body={"timeout": int(self.timeout)},
            headers=self._headers(),
            timeout=self.timeout,
        )

    def snapshot(self, *, mode: str = "full") -> str:
        sid = self._ensure_created()
        if self.backend == "sdk":
            snap = self._sdk_sandbox.create_snapshot()
            return str(getattr(snap, "snapshot_id", snap))
        _, payload = _http_json(
            "POST",
            f"{self.api_url}/sandboxes/{sid}/snapshots",
            body={"mode": mode},
            headers=self._headers(),
            timeout=self.timeout,
        )
        snap_id = payload.get("snapshotID") or payload.get("snapshot_id") or payload.get("id")
        if not snap_id:
            raise RuntimeError(f"E2B/AgentENV snapshot did not return snapshot id: {payload}")
        return str(snap_id)

    def fork(self, snapshot_id: str | None = None) -> E2BSandboxBackend:
        if snapshot_id is not None:
            if self.backend == "sdk":
                from e2b import Sandbox

                child = Sandbox.create(template=snapshot_id)
                return E2BSandboxBackend(
                    api_url=self.api_url,
                    api_key=self.api_key,
                    template=snapshot_id,
                    timeout=self.timeout,
                    backend="sdk",
                    sandbox_id=str(getattr(child, "sandbox_id", "")),
                    exec_path_template=self.exec_path_template,
                    _sdk_sandbox=child,
                )
            _, payload = _http_json(
                "POST",
                f"{self.api_url}/sandboxes",
                body={"templateID": snapshot_id, "timeout": int(self.timeout)},
                headers=self._headers(),
                timeout=self.timeout,
            )
            child_id = payload.get("sandboxID") or payload.get("sandbox_id") or payload.get("id")
            if not child_id:
                raise RuntimeError(f"E2B/AgentENV create-from-snapshot failed: {payload}")
            return E2BSandboxBackend(
                api_url=self.api_url,
                api_key=self.api_key,
                template=snapshot_id,
                timeout=self.timeout,
                backend="rest",
                sandbox_id=str(child_id),
                exec_path_template=self.exec_path_template,
            )

        sid = self._ensure_created()
        if self.backend == "sdk":
            child = self._sdk_sandbox.fork()
            return E2BSandboxBackend(
                api_url=self.api_url,
                api_key=self.api_key,
                template=self.template,
                timeout=self.timeout,
                backend="sdk",
                sandbox_id=str(getattr(child, "sandbox_id", "")),
                exec_path_template=self.exec_path_template,
                _sdk_sandbox=child,
            )
        _, payload = _http_json(
            "POST",
            f"{self.api_url}/sandboxes/{sid}/fork",
            body={},
            headers=self._headers(),
            timeout=self.timeout,
        )
        child_id = payload.get("sandboxID") or payload.get("sandbox_id") or payload.get("id")
        if not child_id:
            raise RuntimeError(f"E2B/AgentENV fork did not return sandbox id: {payload}")
        return E2BSandboxBackend(
            api_url=self.api_url,
            api_key=self.api_key,
            template=self.template,
            timeout=self.timeout,
            backend="rest",
            sandbox_id=str(child_id),
            exec_path_template=self.exec_path_template,
        )

    # EnvBackend adapter methods so a microVM can plug straight into AgentLoop.
    def reset(
        self, prompt_ids: Sequence[int] | None = None, *, request_id: int = 0
    ) -> EnvResetResult:
        del prompt_ids, request_id
        sid = self._ensure_created()
        return EnvResetResult(info={"sandbox_id": sid, "layer": self.layer})

    def step(
        self,
        action_text: str,
        *,
        parsed_calls: Sequence[ParsedToolCall] = (),
        turn: int = 0,
    ) -> EnvStepResult:
        del turn
        if parsed_calls:
            results: list[ToolResult] = []
            for call in parsed_calls:
                started = time.monotonic()
                lang = "bash" if call.name in ("bash", "sh", "shell") else "python"
                code = str(call.arguments.get("code") or call.arguments.get("command") or "")
                timeout_ms = int(call.arguments.get("timeout_ms", 5_000))
                try:
                    res = self.run(code, language=lang, timeout_ms=timeout_ms)
                    body = res.stdout
                    if res.stderr:
                        body = f"{body}\n[stderr]\n{res.stderr}".strip()
                    results.append(
                        ToolResult(
                            call.id,
                            call.name,
                            res.succeeded,
                            body,
                            "" if res.succeeded else (res.stderr or f"exit_code={res.exit_code}"),
                            int((time.monotonic() - started) * 1000),
                        )
                    )
                except Exception as exc:
                    results.append(
                        ToolResult(
                            call.id,
                            call.name,
                            False,
                            "",
                            f"{type(exc).__name__}: {exc}",
                            int((time.monotonic() - started) * 1000),
                        )
                    )
            return EnvStepResult(
                observation=default_observation_renderer(parsed_calls, results),
                tool_results=tuple(results),
            )
        res = self.run(action_text, language="python")
        obs = res.stdout if not res.stderr else f"{res.stdout}\n[stderr]\n{res.stderr}".strip()
        return EnvStepResult(
            observation=obs,
            info=res.to_dict(),
            error="" if res.succeeded else (res.stderr or f"exit_code={res.exit_code}"),
        )

    def close(self) -> None:
        if self.backend == "sdk":
            sbx, self._sdk_sandbox, self._sandbox_id = self._sdk_sandbox, None, None
            if sbx is not None:
                try:
                    sbx.kill()
                except Exception:
                    pass
            return
        sid, self._sandbox_id = self._sandbox_id, None
        if sid is not None:
            try:
                _http_json(
                    "DELETE",
                    f"{self.api_url}/sandboxes/{sid}",
                    headers=self._headers(),
                    timeout=min(self.timeout, 10.0),
                )
            except Exception:
                pass

    def __enter__(self) -> E2BSandboxBackend:
        self._ensure_created()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def make_sandbox_python_tool(
    sandbox: SandboxExecutor,
    *,
    name: str = "python",
    timeout_secs: float = 15.0,
    max_result_chars: int = 4096,
) -> Tool:
    """Create a ``python`` :class:`Tool` backed by any :class:`SandboxExecutor`."""

    def run_python(arguments: dict[str, Any]) -> str:
        code = arguments.get("code")
        if not isinstance(code, str) or not code.strip():
            raise ValueError("code must be a non-empty string")
        result = sandbox.run(
            code,
            language="python",
            timeout_ms=int(arguments.get("timeout_ms", 5_000)),
            memory_mb=int(arguments.get("memory_mb", 256)),
        )
        return json.dumps(result.to_dict(), ensure_ascii=False)

    return Tool(
        name=name,
        description="Run Python code in an isolated sandbox (AgentENV / E2B / local).",
        parameters={
            "type": "object",
            "required": ["code"],
            "properties": {
                "code": {"type": "string", "minLength": 1},
                "timeout_ms": {"type": "integer", "minimum": 100, "maximum": 60_000},
                "memory_mb": {"type": "integer", "minimum": 64, "maximum": 4096},
            },
            "additionalProperties": False,
        },
        handler=run_python,
        timeout_secs=timeout_secs,
        max_result_chars=max_result_chars,
    )


def _shell_quote(value: str) -> str:
    return "'" + value.replace("'", "'\"'\"'") + "'"


__all__ = [
    "E2BSandboxBackend",
    "EnvBackend",
    "EnvResetResult",
    "EnvStepResult",
    "ForkableEnvBackend",
    "MCPEnvBackend",
    "OpenEnvBackend",
    "SandboxExecutor",
    "SandboxResult",
    "SandboxTerminatedError",
    "StatefulSandbox",
    "ToolRegistryEnv",
    "default_observation_renderer",
    "exec_and_wait",
    "make_sandbox_python_tool",
    "truncate_observation",
]
