"""Integration tests for decoupled environment & sandbox backends.

Exercises real HTTP servers, a real WebSocket server, a real MCP server
(via official `mcp` SDK memory streams), an E2B/AgentENV-compatible REST
server (with snapshot/fork, file IO, retries and terminal errors), and the
verl/slime patterns wired into AgentLoop and rewards.
"""

from __future__ import annotations

import asyncio
import json
import threading
from contextlib import asynccontextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import anyio
import pytest
import websockets

from megarl.agent import (
    AgentConfig,
    AgentLoop,
    AgentRollout,
    ByteTokenizer,
    deduplicate_shared_prefix_masks,
)
from megarl.contracts import RolloutRequest, TrajectoryRecord
from megarl.controller import Prompt
from megarl.env import (
    E2BSandboxBackend,
    EnvResetResult,
    EnvStepResult,
    MCPEnvBackend,
    OpenEnvBackend,
    SandboxResult,
    SandboxTerminatedError,
    ToolRegistryEnv,
    exec_and_wait,
    make_sandbox_python_tool,
    truncate_observation,
)
from megarl.observability import Telemetry
from megarl.reward import BenchmarkReward, CodeRuleReward
from megarl.tools import CALCULATOR_TOOL, ToolRegistry


class ScriptedRollout:
    def __init__(self, replies, *, version: int = 7) -> None:
        self.replies = list(replies)
        self.version = version
        self.requests: list[RolloutRequest] = []
        self._lock = threading.Lock()

    def generate(self, request: RolloutRequest):
        with self._lock:
            self.requests.append(request)
            idx = sum(1 for r in self.requests if r.request_id == request.request_id) - 1
            text = self.replies[min(idx, len(self.replies) - 1)]
        tokens = list(text.encode("utf-8"))
        yield TrajectoryRecord(
            request_id=request.request_id,
            prompt_len=len(request.prompt_token_ids),
            token_ids=tokens,
            logprobs=[-0.25] * len(tokens),
            top_logprobs=[],
            policy_versions=[self.version] * len(tokens),
            reward=None,
            finish_reason=0,
            payload_handle=None,
        )


def _start_http_server(handler_cls):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    server.daemon_threads = True
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, f"http://127.0.0.1:{port}"


def _stop_http_server(server, thread) -> None:
    server.shutdown()
    server.server_close()
    thread.join(timeout=5.0)


# ---------------------------------------------------------------------------
# 1. OpenEnv (HTTP + WebSocket)
# ---------------------------------------------------------------------------


def test_openenv_http_end_to_end_in_agent_loop():
    state = {"step": 0, "done": False, "auth": None}

    class OpenEnvHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def _send(self, code: int, payload: dict):
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            state["auth"] = self.headers.get("Authorization")
            if self.path == "/health":
                self._send(200, {"status": "healthy"})
            elif self.path == "/state":
                self._send(200, {"step": state["step"], "done": state["done"]})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            state["auth"] = self.headers.get("Authorization")
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length) or b"{}")
            if self.path == "/reset":
                state["step"] = 0
                state["done"] = False
                self._send(
                    200,
                    {
                        "observation": {
                            "text": "world_ready",
                            "done": False,
                            "reward": 0.0,
                            "metadata": {"episode": body.get("request_id", 0)},
                        }
                    },
                )
            elif self.path == "/step":
                state["step"] += 1
                if body.get("action") == "finish":
                    state["done"] = True
                    self._send(
                        200,
                        {
                            "observation": {"text": "goal_reached"},
                            "reward": 1.0,
                            "done": True,
                        },
                    )
                else:
                    self._send(
                        200,
                        {
                            "observation": {"text": f"moved:{body.get('action')}"},
                            "reward": 0.25,
                            "done": False,
                        },
                    )
            else:
                self._send(404, {"error": "not found"})

    server, thread, url = _start_http_server(OpenEnvHandler)
    telemetry = Telemetry()
    try:
        with OpenEnvBackend(url, token="tok-openenv") as env:
            assert env.health()["status"] == "healthy"
            assert state["auth"] == "Bearer tok-openenv"

            rollout = ScriptedRollout(["north", "finish"])
            loop = AgentLoop(
                rollout,
                ByteTokenizer(),
                env=env,
                config=AgentConfig(max_turns=5),
                telemetry=telemetry,
                version_provider=lambda: 7,
            )
            traj = loop.run(Prompt(42, list(b"Go:")))

            assert traj.finish_reason == 0  # STOP on env done=True
            assert traj.step_rewards == [0.25, 1.0]
            assert traj.reward == pytest.approx(1.25)
            # Initial OpenEnv observation is part of the prompt with loss_mask=0.
            prompt_text = bytes(traj.token_ids[: traj.prompt_len]).decode("utf-8")
            assert prompt_text == "Go:world_ready"
            # Env observations (role=2) must never be trainable.
            for role, mask in zip(traj.token_roles, traj.loss_mask):
                if role in (0, 2):
                    assert mask == 0
            assert env.state() == {"step": 2, "done": True}
            # verl-style timing metrics emitted on agent_finish.
            finish_events = [e for e in telemetry.events if e["event"] == "agent_finish"]
            assert len(finish_events) == 1
            assert "generate_ms" in finish_events[0] and "env_ms" in finish_events[0]
    finally:
        _stop_http_server(server, thread)


def test_openenv_websocket_transport():
    ready = threading.Event()
    port_holder: list[int] = []
    stop_event_holder: list[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = []

    async def ws_handler(websocket):
        step = 0
        async for raw in websocket:
            msg = json.loads(raw)
            if msg["type"] == "reset":
                step = 0
                await websocket.send(json.dumps({"observation": {"text": "ws_init"}}))
            elif msg["type"] == "step":
                step += 1
                await websocket.send(
                    json.dumps(
                        {
                            "observation": {"text": f"echo:{msg.get('action')}"},
                            "reward": 0.5,
                            "done": step >= 1,
                        }
                    )
                )
            elif msg["type"] == "state":
                await websocket.send(json.dumps({"step": step}))

    def run_server():
        async def main():
            stop = asyncio.Event()
            stop_event_holder.append((asyncio.get_running_loop(), stop))
            async with websockets.serve(ws_handler, "127.0.0.1", 0) as srv:
                port_holder.append(srv.sockets[0].getsockname()[1])
                ready.set()
                await stop.wait()

        asyncio.run(main())

    thread = threading.Thread(target=run_server, daemon=True)
    thread.start()
    assert ready.wait(timeout=5.0)
    try:
        with OpenEnvBackend(f"http://127.0.0.1:{port_holder[0]}", transport="ws") as env:
            assert env.reset().observation == "ws_init"
            res = env.step("ping")
            assert res.observation == "echo:ping"
            assert res.reward == pytest.approx(0.5)
            assert res.done is True
            assert env.state() == {"step": 1}
    finally:
        loop, stop = stop_event_holder[0]
        loop.call_soon_threadsafe(stop.set)
        thread.join(timeout=5.0)


# ---------------------------------------------------------------------------
# 2. MCP (real official `mcp` SDK MCPServer + ClientSession)
# ---------------------------------------------------------------------------


def test_mcp_backend_real_server_in_agent_loop():
    from mcp.server import MCPServer

    server = MCPServer("megarl-test-mcp")

    @server.tool()
    def add(a: int, b: int) -> str:
        """Add two integers."""
        return str(a + b)

    @server.tool()
    def fail_now(reason: str) -> str:
        """Always raise to test error-as-observation."""
        raise RuntimeError(reason)

    @asynccontextmanager
    async def client_transport():
        c2s_send, c2s_recv = anyio.create_memory_object_stream(16)
        s2c_send, s2c_recv = anyio.create_memory_object_stream(16)

        async def _serve():
            init_opts = server._lowlevel_server.create_initialization_options()
            await server._lowlevel_server.run(c2s_recv, s2c_send, init_opts)

        async with anyio.create_task_group() as tg:
            tg.start_soon(_serve)
            try:
                yield s2c_recv, c2s_send
            finally:
                await c2s_send.aclose()
                await s2c_recv.aclose()
                tg.cancel_scope.cancel()

    with MCPEnvBackend(transport_factory=client_transport, strict=False) as env:
        names = env.tool_names()
        assert names == ["add", "fail_now"]
        schemas = env.schemas()
        assert {s["function"]["name"] for s in schemas} == {"add", "fail_now"}

        replies = [
            '{"tool_calls":[{"id":"m1","name":"add","arguments":{"a":20,"b":22}}]}',
            '{"tool_calls":[{"id":"m2","name":"fail_now","arguments":{"reason":"boom"}}]}',
            "Result was 42.",
        ]
        loop = AgentLoop(
            ScriptedRollout(replies),
            ByteTokenizer(),
            env=env,
            config=AgentConfig(max_turns=5, strict=False),
        )
        traj = loop.run(Prompt(9, list(b"Compute:")))
        assert traj.finish_reason == 0
        assert len(traj.tool_calls) == 2
        assert traj.tool_calls[0].name == "add" and traj.tool_calls[0].ok is True
        assert traj.tool_calls[1].name == "fail_now" and traj.tool_calls[1].ok is False
        full_text = bytes(traj.token_ids).decode("utf-8")
        assert "42" in full_text and "boom" in full_text
        for role, mask in zip(traj.token_roles, traj.loss_mask):
            if role in (0, 2):
                assert mask == 0


# ---------------------------------------------------------------------------
# 3. E2B / kvcache-ai AgentENV REST backend + pause/snapshot/fork + rewards
# ---------------------------------------------------------------------------


def test_e2b_agentenv_rest_lifecycle_retry_and_rewards():
    sandboxes: dict[str, dict] = {}
    snapshots: dict[str, dict] = {}
    state = {"next_id": 1, "fail_next_exec": True, "deleted": [], "create_body": None}
    lock = threading.Lock()

    class E2BHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def _send(self, code: int, payload: dict):
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _check_auth(self) -> bool:
            if self.headers.get("X-API-Key") != "e2b_secret":
                self._send(401, {"error": "unauthorized"})
                return False
            return True

        def do_POST(self):
            if not self._check_auth():
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length) or b"{}")
            path = urlsplit(self.path).path

            with lock:
                if path == "/sandboxes":
                    state["create_body"] = body
                    sid = f"sbx-{state['next_id']}"
                    state["next_id"] += 1
                    tpl = body.get("templateID", "base")
                    base_files = dict(snapshots[tpl]["files"]) if tpl in snapshots else {}
                    sandboxes[sid] = {"paused": False, "files": base_files}
                    self._send(201, {"sandboxID": sid})
                    return

                parts = path.strip("/").split("/")
                if len(parts) == 3 and parts[0] == "sandboxes":
                    sid, action = parts[1], parts[2]
                    if sid not in sandboxes:
                        self._send(404, {"error": "sandbox does not exist"})
                        return
                    sbx = sandboxes[sid]
                    if action == "pause":
                        sbx["paused"] = True
                        self._send(204, {})
                        return
                    if action == "connect":
                        sbx["paused"] = False
                        self._send(200, {"sandboxID": sid})
                        return
                    if action == "snapshots":
                        snap_id = f"snap-{state['next_id']}"
                        state["next_id"] += 1
                        snapshots[snap_id] = {"files": dict(sbx["files"])}
                        self._send(201, {"snapshotID": snap_id})
                        return
                    if action == "fork":
                        cid = f"sbx-{state['next_id']}"
                        state["next_id"] += 1
                        sandboxes[cid] = {"paused": False, "files": dict(sbx["files"])}
                        self._send(201, {"sandboxID": cid})
                        return
                    if action == "commands":
                        if state["fail_next_exec"]:
                            state["fail_next_exec"] = False
                            self._send(502, {"error": "transient gateway reset"})
                            return
                        code = body.get("code", "")
                        if "def add" in code:
                            out = "5"
                        elif "ok" in code:
                            out = "ok"
                        else:
                            out = f"ran:{code}"
                        self._send(200, {"exit_code": 0, "stdout": out, "stderr": ""})
                        return
            self._send(404, {"error": "not found"})

        def do_PUT(self):
            if not self._check_auth():
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length) or b"{}")
            parts = urlsplit(self.path).path.strip("/").split("/")
            with lock:
                sid = parts[1]
                sandboxes[sid]["files"][body["path"]] = body["content"]
            self._send(200, {"ok": True})

        def do_GET(self):
            if not self._check_auth():
                return
            parsed = urlsplit(self.path)
            parts = parsed.path.strip("/").split("/")
            sid = parts[1]
            fpath = parse_qs(parsed.query).get("path", [""])[0]
            with lock:
                if fpath not in sandboxes[sid]["files"]:
                    self._send(404, {"error": "not found"})
                    return
                self._send(200, {"content": sandboxes[sid]["files"][fpath]})

        def do_DELETE(self):
            if not self._check_auth():
                return
            parts = urlsplit(self.path).path.strip("/").split("/")
            sid = parts[1]
            with lock:
                sandboxes.pop(sid, None)
                state["deleted"].append(sid)
            self._send(204, {})

    server, thread, url = _start_http_server(E2BHandler)
    try:
        with E2BSandboxBackend(
            api_url=url,
            api_key="e2b_secret",
            template="py312-rl",
            backend="rest",
            image_metadata_key="aenv/image",
            size="lg",
            rpc_retries=3,
        ) as sbx:
            # slime-style idempotent retry recovers from transient 502.
            res = sbx.run("print('ok')")
            assert res.succeeded and res.stdout == "ok"
            assert state["create_body"]["metadata"] == {
                "aenv/image": "py312-rl",
                "aenv/size": "lg",
            }

            # File read/write + pause/resume + snapshot/fork.
            sbx.write_file("/workspace/state.txt", "seeded")
            assert sbx.read_file("/workspace/state.txt") == "seeded"
            assert sbx.read_file("/workspace/missing.txt") == ""

            sbx.pause()
            assert sandboxes[sbx.sandbox_id]["paused"] is True
            sbx.resume()
            assert sandboxes[sbx.sandbox_id]["paused"] is False

            snap_id = sbx.snapshot()
            with sbx.fork(snap_id) as child:
                assert child.sandbox_id != sbx.sandbox_id
                assert child.read_file("/workspace/state.txt") == "seeded"

            # Wire into CodeRuleReward & BenchmarkReward without touching local Rust sandbox.
            code_reward = CodeRuleReward(lambda ids: "print('ok')", sandbox=sbx)
            rec = TrajectoryRecord(1, 0, [1], [-0.1], [], [1], None, 0, None)
            assert code_reward(rec) == 1.0

            bench_reward = BenchmarkReward(
                {
                    "benchmark": "humaneval",
                    "entry_point": "add",
                    "tests": [{"args": [2, 3], "expected": "5"}],
                },
                lambda ids: "def add(a, b): return a + b",
                sandbox=sbx,
            )
            assert bench_reward(rec) == 1.0

            # GRPO parallel fork_from: snapshots once, forks n sandboxes, cleans all up.
            tool = make_sandbox_python_tool(sbx)
            assert tool.name == "python"
            loop = AgentLoop(
                ScriptedRollout(["print('ok')"]),
                ByteTokenizer(),
                env=sbx,
                config=AgentConfig(max_turns=1),
            )
            with AgentRollout(loop, max_workers=2, fork_from=sbx) as agent_rollout:
                out = list(
                    agent_rollout.generate(
                        RolloutRequest(11, 1, list(b"run:"), 16, 2, None, None)
                    )
                )
            assert len(out) == 2

        # Parent + child + 2 GRPO forks must all be deleted cleanly.
        assert len(state["deleted"]) == 4

        # Non-idempotent exec must NOT retry on 502; 404 maps to SandboxTerminatedError.
        dead = E2BSandboxBackend(
            api_url=url,
            api_key="e2b_secret",
            backend="rest",
            sandbox_id="sbx-gone",
            rpc_retries=3,
        )
        with pytest.raises(SandboxTerminatedError):
            dead.run("echo hi", idempotent=False)
    finally:
        _stop_http_server(server, thread)


# ---------------------------------------------------------------------------
# 4. verl & slime next-gen patterns: exec_and_wait, truncate, tool_selection,
#    env_factory isolation, and once-only shared-prefix deduplication
# ---------------------------------------------------------------------------


def test_exec_and_wait_detached_with_real_shell(tmp_path: Path):
    import subprocess

    class _ShellSandbox:
        def run(self, code, *, language="python", timeout_ms=5000, memory_mb=512, stdin="", idempotent=True):
            proc = subprocess.run(
                ["bash", "-s"],
                input=code,
                text=True,
                capture_output=True,
                timeout=timeout_ms / 1000.0,
            )
            return SandboxResult(exit_code=proc.returncode, stdout=proc.stdout, stderr=proc.stderr)

        def write_file(self, path, content):
            target = Path(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content if isinstance(content, str) else content.decode("utf-8"))

        def read_file(self, path):
            target = Path(path)
            return target.read_text() if target.exists() else ""

        def close(self):
            return None

    sbx = _ShellSandbox()
    tag = f"megarl_test_{tmp_path.name}"
    out_file = str(tmp_path / "cmd.out")
    try:
        code, output = exec_and_wait(
            sbx,
            cmd="echo hello_detached && exit 0",
            time_budget_sec=5.0,
            tag=tag,
            poll_interval_sec=0.05,
            out_file=out_file,
        )
        assert code == 0
        assert "hello_detached" in output
        # Regression: explicit non-zero `exit` inside cmd must still write .done.
        code_fail, fail_out = exec_and_wait(
            sbx,
            cmd="echo failing_cmd && exit 7",
            time_budget_sec=5.0,
            tag=tag,
            poll_interval_sec=0.05,
            out_file=out_file,
        )
        assert code_fail == 7
        assert "failing_cmd" in fail_out
    finally:
        for suffix in (".sh", ".done", ".out"):
            Path(f"/tmp/.{tag}{suffix}").unlink(missing_ok=True)
        spawned = Path(f"/tmp/.{tag}.spawned")
        if spawned.exists():
            spawned.rmdir()


def test_truncate_observation_sides():
    text = "HEAD_" + ("x" * 100) + "_TAIL"
    assert truncate_observation(text, 40, side="right").startswith("HEAD_")
    assert truncate_observation(text, 40, side="left").endswith("_TAIL")
    mid = truncate_observation(text, 40, side="middle")
    assert mid.startswith("HEAD_") and mid.endswith("_TAIL") and "[truncated]" in mid


def test_tool_selection_and_env_factory_isolation():
    created: list[str] = []
    closed: list[str] = []

    class TrackingEnv:
        def __init__(self, label: str):
            self.label = label
            created.append(label)

        def reset(self, prompt_ids=None, *, request_id=0):
            return EnvResetResult()

        def step(self, action_text, *, parsed_calls=(), turn=0):
            return EnvStepResult(observation=f"obs:{self.label}:{action_text}", done=True)

        def close(self):
            closed.append(self.label)

    # Tool selection rejects disallowed tools cleanly in AgentLoop.
    reg_env = ToolRegistryEnv(ToolRegistry([CALCULATOR_TOOL]), strict=True)
    loop_sel = AgentLoop(
        ScriptedRollout(
            ['{"tool_calls":[{"id":"c1","name":"calculator","arguments":{"expr":"1+1"}}]}']
        ),
        ByteTokenizer(),
        env=reg_env,
        config=AgentConfig(strict=True),
    )
    traj = loop_sel.run(Prompt(1, list(b"q")), tool_selection=["other_tool"])
    assert traj.finish_reason == 3  # TOOL_ERROR

    # env_factory isolates per-episode environments and closes every one.
    counter = {"n": 0}

    def factory():
        counter["n"] += 1
        return TrackingEnv(f"ep-{counter['n']}")

    loop = AgentLoop(ScriptedRollout(["act"]), ByteTokenizer(), config=AgentConfig(max_turns=2))
    with AgentRollout(loop, max_workers=2, env_factory=factory) as ar:
        records = list(ar.generate(RolloutRequest(2, 1, list(b"p"), 8, 2, None, None)))
    assert len(records) == 2
    assert set(created) == {"ep-1", "ep-2"}
    assert set(closed) == {"ep-1", "ep-2"}


def test_deduplicate_shared_prefix_masks_once_only():
    reg = ToolRegistry([CALCULATOR_TOOL])
    shared_turn = '{"tool_calls":[{"id":"c1","name":"calculator","arguments":{"expr":"2+2"}}]}'
    env = ToolRegistryEnv(reg)
    loop_a = AgentLoop(ScriptedRollout([shared_turn, "branch_a"]), ByteTokenizer(), env=env)
    loop_b = AgentLoop(ScriptedRollout([shared_turn, "branch_b"]), ByteTokenizer(), env=env)

    traj_a = loop_a.run(Prompt(1, list(b"prompt:")))
    traj_b = loop_b.run(Prompt(1, list(b"prompt:")))
    dedup_a, dedup_b = deduplicate_shared_prefix_masks([traj_a, traj_b])

    # First sibling keeps loss_mask=1 on both assistant turns.
    assert dedup_a.loss_mask == traj_a.loss_mask
    # Second sibling masks out the shared turn 0 assistant tokens, keeps turn 1.
    t0_b = [m for r, t, m in zip(dedup_b.token_roles, dedup_b.turn_ids, dedup_b.loss_mask) if r == 1 and t == 0]
    t1_b = [m for r, t, m in zip(dedup_b.token_roles, dedup_b.turn_ids, dedup_b.loss_mask) if r == 1 and t == 1]
    assert t0_b and all(m == 0 for m in t0_b)
    assert t1_b and all(m == 1 for m in t1_b)
