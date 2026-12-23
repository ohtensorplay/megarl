"""Zero-baggage external agent bridge: TokenSessionProxy & ACPClient.

External agents (Claude Code, Codex, OpenHands, ACP-compliant coding agents)
speak OpenAI/Anthropic HTTP or ACP JSON-RPC — never raw training tensors.
This module bridges them into megaRL without turning megaRL into an agent
framework:

* :class:`TokenSessionProxy` — thin HTTP server in front of any
  :class:`~megarl.rollout.RolloutService` exposing:

  1. Native **Token-First** endpoints (``POST /sessions``,
     ``POST /sessions/{id}/append``, ``POST /sessions/{id}/generate``) with
     zero re-tokenization;
  2. **OpenAI Chat Completions** (``POST /v1/chat/completions`` and
     ``POST /sessions/{id}/v1/chat/completions``);
  3. **Anthropic Messages** (``POST /v1/messages`` and
     ``POST /sessions/{id}/v1/messages``).

  Every turn records exact sampled ``token_ids``, ``logprobs``,
  ``policy_versions``, ``sampling_logprobs``, ``top_logprobs``, and
  ``routed_experts`` inside a :class:`~megarl.session.TokenSessionTree`.
  Message-mode replays are explicitly reconciled via
  :func:`~megarl.agent.reconcile_prefix` (``CLEAN`` / ``REALIGN`` / ``FORK``),
  never silently training on stale logprobs.

* :class:`ACPClient` — minimal **Agent Client Protocol (ACP)** JSON-RPC 2.0
  client over stdio (``initialize``, ``session/new``, ``session/prompt``,
  ``session/update``, reverse request handling, and ``session/cancel``).
"""

from __future__ import annotations

import dataclasses
import hmac
import json
import os
import subprocess
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlsplit

from .agent import DriftKind, reconcile_prefix
from .contracts import AgentTrajectory, SamplingParams
from .rollout import RolloutService
from .session import TokenSessionTree
from .tools import ParsedToolCall, ToolError


# ---------------------------------------------------------------------------
# Default deterministic message renderer (callers may pass HF chat_template)
# ---------------------------------------------------------------------------


def default_chat_renderer(
    messages: Sequence[Mapping[str, Any]],
    *,
    system: str | None = None,
) -> str:
    """Deterministic fallback renderer when no HF chat template is supplied."""
    parts: list[str] = []
    if system:
        parts.append(f"<|system|>\n{system}\n")
    for msg in messages:
        role = str(msg.get("role", "user"))
        content = msg.get("content", "")
        if isinstance(content, list):
            chunks: list[str] = []
            for block in content:
                if isinstance(block, Mapping):
                    if block.get("type") == "text":
                        chunks.append(str(block.get("text", "")))
                    elif block.get("type") == "tool_result":
                        chunks.append(str(block.get("content", "")))
                    elif block.get("type") == "tool_use":
                        chunks.append(json.dumps(block, separators=(",", ":")))
                else:
                    chunks.append(str(block))
            text = "\n".join(chunks)
        else:
            text = str(content)
        parts.append(f"<|{role}|>\n{text}\n")
    parts.append("<|assistant|>\n")
    return "".join(parts)


# ---------------------------------------------------------------------------
# TokenSessionProxy — Token-First + OpenAI + Anthropic thin HTTP proxy
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class _ProxySession:
    session_id: int
    trees: list[TokenSessionTree] = dataclasses.field(default_factory=list)
    active_node: int = 0
    drift_events: list[str] = dataclasses.field(default_factory=list)

    @property
    def current_tree(self) -> TokenSessionTree | None:
        return self.trees[-1] if self.trees else None


class TokenSessionProxy:
    """Thin HTTP inference proxy capturing exact token-in-token-out trajectories."""

    def __init__(
        self,
        rollout: RolloutService,
        tokenizer: Any,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        token: str | None = None,
        version_provider: Callable[[], int] | None = None,
        chat_renderer: Callable[..., str] | None = None,
        fork_threshold: int = 1024,
        default_max_tokens: int = 256,
        tool_format: str = "auto",
    ) -> None:
        self.rollout = rollout
        self.tokenizer = tokenizer
        self.host = host
        self.port = port
        self.token = token
        self.version_provider = version_provider or (lambda: 0)
        self.chat_renderer = chat_renderer or default_chat_renderer
        self.fork_threshold = int(fork_threshold)
        self.default_max_tokens = int(default_max_tokens)
        self.tool_format = tool_format

        self._lock = threading.RLock()
        self._next_sid = 1
        self._sessions: dict[int, _ProxySession] = {}
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

        proxy = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return

            def _authorized(self) -> bool:
                if not proxy.token:
                    return True
                auth = self.headers.get("Authorization", "")
                api_key = self.headers.get("x-api-key", "")
                return hmac.compare_digest(auth, f"Bearer {proxy.token}") or hmac.compare_digest(
                    api_key, proxy.token
                )

            def _send(self, status: int, payload: Any) -> None:
                raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _body(self) -> dict[str, Any]:
                size = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(size) if size > 0 else b"{}"
                parsed = json.loads(raw or b"{}")
                if not isinstance(parsed, dict):
                    raise ValueError("JSON body must be an object")
                return parsed

            def do_GET(self) -> None:  # noqa: N802
                path = urlsplit(self.path).path
                if path == "/health":
                    with proxy._lock:
                        active = len(proxy._sessions)
                    self._send(200, {"ok": True, "active_sessions": active})
                    return
                self._send(404, {"error": "not found"})

            def do_POST(self) -> None:  # noqa: N802
                if not self._authorized():
                    self._send(401, {"error": "unauthorized"})
                    return
                path = urlsplit(self.path).path
                try:
                    body = self._body()
                except (ValueError, json.JSONDecodeError) as exc:
                    self._send(400, {"error": str(exc)})
                    return

                try:
                    # 1. Native Token-First API
                    if path == "/sessions":
                        prompt_ids = body.get("prompt_token_ids")
                        if prompt_ids is None:
                            prompt_ids = proxy.tokenizer.encode(str(body.get("prompt_text", "")))
                        sid = proxy.open_session(
                            prompt_token_ids=prompt_ids,
                            session_id=body.get("session_id"),
                        )
                        self._send(201, {"session_id": sid, "node_id": 0})
                        return

                    parts = [p for p in path.split("/") if p]
                    if len(parts) == 3 and parts[0] == "sessions" and parts[1].isdigit():
                        sid = int(parts[1])
                        action = parts[2]
                        if action == "append":
                            obs_ids = body.get("token_ids")
                            if obs_ids is None:
                                obs_ids = proxy.tokenizer.encode(str(body.get("text", "")))
                            node_id = proxy.append_observation(
                                sid,
                                obs_ids,
                                parent_id=body.get("node_id"),
                                reward=body.get("reward"),
                            )
                            self._send(200, {"session_id": sid, "node_id": node_id})
                            return
                        if action == "generate":
                            out = proxy.generate_token_first(
                                sid,
                                parent_id=body.get("node_id"),
                                max_new_tokens=int(
                                    body.get("max_new_tokens", proxy.default_max_tokens)
                                ),
                                temperature=float(body.get("temperature", 1.0)),
                                top_p=float(body.get("top_p", 1.0)),
                                model=body.get("model"),
                            )
                            self._send(200, out)
                            return

                    # 2. Session-scoped or header-scoped OpenAI / Anthropic endpoints
                    sid_from_path: int | None = None
                    subpath = path
                    if len(parts) >= 3 and parts[0] == "sessions" and parts[1].isdigit():
                        sid_from_path = int(parts[1])
                        subpath = "/" + "/".join(parts[2:])
                    header_sid = self.headers.get("X-MegaRL-Session-Id")
                    sid = (
                        sid_from_path
                        if sid_from_path is not None
                        else (int(header_sid) if header_sid and header_sid.isdigit() else None)
                    )

                    if subpath == "/v1/chat/completions":
                        resp = proxy._handle_openai(sid, body)
                        self._send(200, resp)
                        return
                    if subpath == "/v1/messages":
                        resp = proxy._handle_anthropic(sid, body)
                        self._send(200, resp)
                        return
                    self._send(404, {"error": f"unknown endpoint: {path}"})
                except Exception as exc:
                    self._send(500, {"error": f"{type(exc).__name__}: {exc}"})

        self._handler = Handler

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def open_session(
        self,
        *,
        prompt_token_ids: Sequence[int] | None = None,
        session_id: int | None = None,
    ) -> int:
        with self._lock:
            if session_id is None:
                sid = self._next_sid
                self._next_sid += 1
            else:
                sid = int(session_id)
                self._next_sid = max(self._next_sid, sid + 1)
            session = _ProxySession(session_id=sid)
            if prompt_token_ids:
                tree = TokenSessionTree(
                    prompt_token_ids,
                    request_id=sid,
                    session_id=sid,
                    policy_version=int(self.version_provider()),
                )
                session.trees.append(tree)
                session.active_node = tree.root_id
            self._sessions[sid] = session
            return sid

    def _get_or_open(self, session_id: int | None) -> _ProxySession:
        with self._lock:
            if session_id is None:
                sid = self.open_session()
                return self._sessions[sid]
            if session_id not in self._sessions:
                self.open_session(session_id=session_id)
            return self._sessions[session_id]

    def append_observation(
        self,
        session_id: int,
        token_ids: Sequence[int],
        *,
        parent_id: int | None = None,
        reward: float | None = None,
    ) -> int:
        with self._lock:
            session = self._sessions[session_id]
            tree = session.current_tree
            if tree is None:
                raise KeyError(f"session {session_id} has no initialized token tree")
            pid = session.active_node if parent_id is None else int(parent_id)
            node = tree.append_observation(pid, token_ids, reward=reward)
            session.active_node = node.node_id
            return node.node_id

    def generate_token_first(
        self,
        session_id: int,
        *,
        parent_id: int | None = None,
        max_new_tokens: int | None = None,
        temperature: float = 1.0,
        top_p: float = 1.0,
        model: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            session = self._sessions[session_id]
            tree = session.current_tree
            if tree is None:
                raise KeyError(f"session {session_id} has no initialized token tree")
            pid = session.active_node if parent_id is None else int(parent_id)
        sampling = SamplingParams(temperature, top_p, 0, None, True, 0)
        node = tree.generate(
            pid,
            self.rollout,
            max_new_tokens=max_new_tokens or self.default_max_tokens,
            sampling=sampling,
            policy_version=int(self.version_provider()),
            model=model,
        )
        with self._lock:
            session.active_node = node.node_id
        text = self.tokenizer.decode(node.token_ids)
        return {
            "session_id": session_id,
            "node_id": node.node_id,
            "token_ids": list(node.token_ids),
            "logprobs": list(node.logprobs),
            "policy_versions": list(node.policy_versions),
            "text": text,
        }

    def _step_from_messages(
        self,
        session_id: int | None,
        messages: Sequence[Mapping[str, Any]],
        *,
        system: str | None = None,
        max_tokens: int | None = None,
        temperature: float = 1.0,
        top_p: float = 1.0,
        model: str | None = None,
    ) -> tuple[int, int, str, list[int], list[int]]:
        """Reconcile message history against held tokens and sample one turn.

        Returns ``(session_id, node_id, assistant_text, prompt_ids, output_ids)``.
        """
        rendered = self.chat_renderer(messages, system=system)
        incoming_ids = list(self.tokenizer.encode(rendered))
        if not incoming_ids:
            raise ValueError("rendered prompt is empty")

        session = self._get_or_open(session_id)
        with self._lock:
            tree = session.current_tree
            if tree is None:
                tree = TokenSessionTree(
                    incoming_ids,
                    request_id=session.session_id,
                    session_id=session.session_id,
                    policy_version=int(self.version_provider()),
                )
                session.trees.append(tree)
                session.active_node = tree.root_id
                parent_id = tree.root_id
            else:
                held = tree.context_tokens(session.active_node)
                recon = reconcile_prefix(
                    held, incoming_ids, fork_threshold=self.fork_threshold
                )
                session.drift_events.append(recon.kind.value)
                if recon.kind is DriftKind.CLEAN:
                    tail = incoming_ids[len(held) :]
                    if tail:
                        obs_node = tree.append_observation(session.active_node, tail)
                        session.active_node = obs_node.node_id
                    parent_id = session.active_node
                elif recon.kind is DriftKind.REALIGN:
                    # Mark the drifted tail assistant node untrainable instead
                    # of inheriting stale logprobs, then append the new tail.
                    active = tree.node(session.active_node)
                    if active.role == 1:
                        active.trainable = False
                    tail = incoming_ids[len(held) :]
                    if tail:
                        obs_node = tree.append_observation(session.active_node, tail)
                        session.active_node = obs_node.node_id
                    parent_id = session.active_node
                else:
                    # FORK: start a clean tree so zero stale logprobs leak.
                    tree = TokenSessionTree(
                        incoming_ids,
                        request_id=session.session_id,
                        session_id=session.session_id,
                        policy_version=int(self.version_provider()),
                    )
                    session.trees.append(tree)
                    session.active_node = tree.root_id
                    parent_id = tree.root_id

        sampling = SamplingParams(temperature, top_p, 0, None, True, 0)
        prompt_ids = tree.context_tokens(parent_id)
        node = tree.generate(
            parent_id,
            self.rollout,
            max_new_tokens=max_tokens or self.default_max_tokens,
            sampling=sampling,
            policy_version=int(self.version_provider()),
            model=model,
        )
        with self._lock:
            session.active_node = node.node_id
        text = self.tokenizer.decode(node.token_ids)
        return session.session_id, node.node_id, text, prompt_ids, list(node.token_ids)

    def _handle_openai(self, session_id: int | None, body: Mapping[str, Any]) -> dict[str, Any]:
        messages = body.get("messages")
        if not isinstance(messages, list):
            raise ValueError("OpenAI request requires a 'messages' list")
        sid, node_id, text, prompt_ids, output_ids = self._step_from_messages(
            session_id,
            messages,
            max_tokens=body.get("max_tokens") or body.get("max_completion_tokens"),
            temperature=float(body.get("temperature", 1.0)),
            top_p=float(body.get("top_p", 1.0)),
            model=body.get("model"),
        )
        message: dict[str, Any] = {"role": "assistant", "content": text}
        finish_reason = "stop"
        try:
            parsed = ParsedToolCall.parse(text, self.tool_format)
        except (ToolError, ValueError):
            parsed = []
        if parsed:
            finish_reason = "tool_calls"
            message["tool_calls"] = [
                {
                    "id": call.id or f"call_{sid}_{node_id}_{i}",
                    "type": "function",
                    "function": {"name": call.name, "arguments": call.arguments_json},
                }
                for i, call in enumerate(parsed)
            ]
        return {
            "id": f"chatcmpl-{sid}-{node_id}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": str(body.get("model", "megarl")),
            "choices": [
                {"index": 0, "message": message, "finish_reason": finish_reason}
            ],
            "usage": {
                "prompt_tokens": len(prompt_ids),
                "completion_tokens": len(output_ids),
                "total_tokens": len(prompt_ids) + len(output_ids),
            },
            "x_megarl_session_id": sid,
            "x_megarl_node_id": node_id,
        }

    def _handle_anthropic(
        self, session_id: int | None, body: Mapping[str, Any]
    ) -> dict[str, Any]:
        messages = body.get("messages")
        if not isinstance(messages, list):
            raise ValueError("Anthropic request requires a 'messages' list")
        system = body.get("system")
        system_str = system if isinstance(system, str) else None
        sid, node_id, text, prompt_ids, output_ids = self._step_from_messages(
            session_id,
            messages,
            system=system_str,
            max_tokens=body.get("max_tokens"),
            temperature=float(body.get("temperature", 1.0)),
            top_p=float(body.get("top_p", 1.0)),
            model=body.get("model"),
        )
        content_blocks: list[dict[str, Any]] = []
        stop_reason = "end_turn"
        try:
            parsed = ParsedToolCall.parse(text, self.tool_format)
        except (ToolError, ValueError):
            parsed = []
        if parsed:
            stop_reason = "tool_use"
            for i, call in enumerate(parsed):
                content_blocks.append(
                    {
                        "type": "tool_use",
                        "id": call.id or f"toolu_{sid}_{node_id}_{i}",
                        "name": call.name,
                        "input": call.arguments,
                    }
                )
        else:
            content_blocks.append({"type": "text", "text": text})
        return {
            "id": f"msg_{sid}_{node_id}",
            "type": "message",
            "role": "assistant",
            "model": str(body.get("model", "megarl")),
            "content": content_blocks,
            "stop_reason": stop_reason,
            "usage": {
                "input_tokens": len(prompt_ids),
                "output_tokens": len(output_ids),
            },
            "x_megarl_session_id": sid,
            "x_megarl_node_id": node_id,
        }

    def finish_session(
        self,
        session_id: int,
        *,
        reward: float | None = None,
        once_only: bool = True,
        validate: bool = True,
    ) -> list[AgentTrajectory]:
        """Close ``session_id`` and emit Rust-validated :class:`AgentTrajectory` segments."""
        with self._lock:
            session = self._sessions.pop(session_id, None)
        if session is None:
            raise KeyError(f"unknown session_id: {session_id}")
        trajectories: list[AgentTrajectory] = []
        for tree in session.trees:
            leaves = [lid for lid in tree.leaf_ids() if lid != tree.root_id]
            if not leaves:
                continue
            rewards_map = (
                {lid: float(reward) for lid in leaves} if reward is not None else None
            )
            trajectories.extend(
                tree.linearize(
                    leaves,
                    once_only=once_only,
                    terminal_rewards=rewards_map,
                    validate=validate,
                )
            )
        return trajectories

    def start(self) -> int:
        if self._server is not None:
            raise RuntimeError("TokenSessionProxy already started")
        server = ThreadingHTTPServer((self.host, self.port), self._handler)
        server.daemon_threads = True
        self._server = server
        self.port = int(server.server_address[1])
        self._thread = threading.Thread(
            target=server.serve_forever, name="megarl-token-proxy", daemon=True
        )
        self._thread.start()
        return self.port

    def stop(self) -> None:
        server, thread = self._server, self._thread
        self._server = self._thread = None
        if server is not None:
            server.shutdown()
            server.server_close()
        if thread is not None:
            thread.join(timeout=5.0)

    def close(self) -> None:
        self.stop()

    def __enter__(self) -> TokenSessionProxy:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


# ---------------------------------------------------------------------------
# ACPClient — Agent Client Protocol (JSON-RPC 2.0 over stdio)
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, slots=True)
class ACPPromptResult:
    """Structured result of one ``session/prompt`` turn over ACP."""

    stop_reason: str
    updates: tuple[dict[str, Any], ...]
    raw: dict[str, Any]

    @property
    def text(self) -> str:
        """Concatenate text chunks emitted in ``session/update`` notifications."""
        parts: list[str] = []
        for update in self.updates:
            payload = update.get("update", update)
            if not isinstance(payload, Mapping):
                continue
            content = payload.get("content")
            if isinstance(content, Mapping) and content.get("type") == "text":
                parts.append(str(content.get("text", "")))
            elif isinstance(payload.get("text"), str):
                parts.append(payload["text"])
        return "".join(parts)


class ACPClient:
    """Thin **Agent Client Protocol (ACP)** JSON-RPC 2.0 client over stdio.

    Pairs naturally with :class:`TokenSessionProxy`: launch the ACP agent with
    ``OPENAI_BASE_URL`` / ``ANTHROPIC_BASE_URL`` pointed at the proxy so the
    agent drives tools/files via ACP while megaRL captures exact
    token-in-token-out trajectories on the inference path.
    """

    def __init__(
        self,
        command: Sequence[str],
        *,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        timeout: float = 60.0,
        request_handler: Callable[[str, dict[str, Any]], Any] | None = None,
    ) -> None:
        if not command:
            raise ValueError("ACPClient requires a non-empty command")
        self.command = list(command)
        self.cwd = cwd
        self.env = dict(env or {})
        self.timeout = float(timeout)
        self.request_handler = request_handler
        self._proc: subprocess.Popen[str] | None = None
        self._next_id = 1
        self._lock = threading.Lock()

    def start(self) -> None:
        if self._proc is not None:
            return
        merged_env = dict(os.environ)
        merged_env.update(self.env)
        self._proc = subprocess.Popen(
            self.command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=self.cwd,
            env=merged_env,
            text=True,
            bufsize=1,
        )

    def _send(self, message: Mapping[str, Any]) -> None:
        assert self._proc is not None and self._proc.stdin is not None
        line = json.dumps(message, separators=(",", ":")) + "\n"
        self._proc.stdin.write(line)
        self._proc.stdin.flush()

    def _rpc(
        self,
        method: str,
        params: Mapping[str, Any],
        *,
        collect_updates: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        self.start()
        assert self._proc is not None and self._proc.stdout is not None
        with self._lock:
            req_id = self._next_id
            self._next_id += 1
            self._send(
                {"jsonrpc": "2.0", "id": req_id, "method": method, "params": dict(params)}
            )
            deadline = time.monotonic() + self.timeout
            while True:
                if time.monotonic() > deadline:
                    raise TimeoutError(f"ACP {method} timed out after {self.timeout}s")
                line = self._proc.stdout.readline()
                if not line:
                    err = ""
                    if self._proc.stderr is not None:
                        err = self._proc.stderr.read().strip()
                    raise RuntimeError(f"ACP agent closed stdout during {method}: {err}")
                line = line.strip()
                if not line:
                    continue
                msg = json.loads(line)
                # Server notification (e.g. session/update)
                if "method" in msg and "id" not in msg:
                    if collect_updates is not None and msg["method"] == "session/update":
                        collect_updates.append(dict(msg.get("params", {})))
                    continue
                # Reverse agent -> client JSON-RPC request (permissions, fs, terminal)
                if "method" in msg and "id" in msg:
                    self._handle_reverse_request(msg)
                    continue
                # Response matching our request id
                if msg.get("id") == req_id:
                    if "error" in msg and msg["error"] is not None:
                        raise RuntimeError(f"ACP {method} error: {msg['error']}")
                    result = msg.get("result", {})
                    return dict(result) if isinstance(result, Mapping) else {"value": result}

    def _handle_reverse_request(self, msg: Mapping[str, Any]) -> None:
        req_id = msg["id"]
        method = str(msg["method"])
        params = dict(msg.get("params", {}) or {})
        if self.request_handler is None:
            self._send(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"method not supported: {method}"},
                }
            )
            return
        try:
            result = self.request_handler(method, params)
            self._send({"jsonrpc": "2.0", "id": req_id, "result": result})
        except Exception as exc:
            self._send(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32000, "message": str(exc)},
                }
            )

    def initialize(
        self,
        *,
        protocol_version: int = 1,
        capabilities: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self._rpc(
            "initialize",
            {
                "protocolVersion": int(protocol_version),
                "clientCapabilities": dict(capabilities or {}),
            },
        )

    def new_session(
        self,
        *,
        cwd: str | None = None,
        mcp_servers: Sequence[Mapping[str, Any]] = (),
    ) -> str:
        params: dict[str, Any] = {
            "cwd": cwd or self.cwd or os.getcwd(),
            "mcpServers": list(mcp_servers),
        }
        result = self._rpc("session/new", params)
        sid = result.get("sessionId") or result.get("session_id")
        if not sid:
            raise RuntimeError(f"ACP session/new did not return sessionId: {result}")
        return str(sid)

    def prompt(
        self,
        session_id: str,
        prompt: str | Sequence[Mapping[str, Any]],
    ) -> ACPPromptResult:
        blocks = (
            [{"type": "text", "text": prompt}]
            if isinstance(prompt, str)
            else list(prompt)
        )
        updates: list[dict[str, Any]] = []
        result = self._rpc(
            "session/prompt",
            {"sessionId": session_id, "prompt": blocks},
            collect_updates=updates,
        )
        return ACPPromptResult(
            stop_reason=str(result.get("stopReason", result.get("stop_reason", "end_turn"))),
            updates=tuple(updates),
            raw=result,
        )

    def cancel(self, session_id: str) -> None:
        self.start()
        self._send(
            {
                "jsonrpc": "2.0",
                "method": "session/cancel",
                "params": {"sessionId": session_id},
            }
        )

    def close(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            if proc.stdin is not None and not proc.stdin.closed:
                proc.stdin.close()
        except Exception:
            pass
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)

    def __enter__(self) -> ACPClient:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


__all__ = [
    "ACPClient",
    "ACPPromptResult",
    "TokenSessionProxy",
    "default_chat_renderer",
]
