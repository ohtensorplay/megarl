"""End-to-end tests for next-gen TokenSessionTree, Co-Fork, Replay wire fields,
TokenSessionProxy (Token-First / OpenAI / Anthropic), and ACPClient.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import sys
import textwrap
import threading
from pathlib import Path
from urllib.request import Request, urlopen

import pytest

from megarl import contracts
from megarl.agent import ByteTokenizer
from megarl.batching import collate, from_trajectory
from megarl.bridge import ACPClient, TokenSessionProxy
from megarl.contracts import AgentTrajectory, RolloutRequest, TrajectoryRecord
from megarl.env import EnvResetResult, EnvStepResult
from megarl.session import CoForkCoordinator, TokenSessionTree


class ReplayRollout:
    """Thread-safe scripted rollout emitting per-token logprobs & MoE routed_experts."""

    def __init__(self, replies, *, version: int = 9) -> None:
        self.replies = list(replies)
        self.version = version
        self.requests: list[RolloutRequest] = []
        self._lock = threading.Lock()
        self._idx = 0

    def generate(self, request: RolloutRequest):
        with self._lock:
            self.requests.append(request)
            text = self.replies[min(self._idx, len(self.replies) - 1)]
            self._idx += 1
        tokens = list(text.encode("utf-8"))
        yield TrajectoryRecord(
            request_id=request.request_id,
            prompt_len=len(request.prompt_token_ids),
            token_ids=tokens,
            logprobs=[-0.3] * len(tokens),
            top_logprobs=[[(t, -0.3)] for t in tokens],
            policy_versions=[self.version] * len(tokens),
            reward=None,
            finish_reason=0,
            payload_handle=None,
            sampling_logprobs=[-0.28] * len(tokens),
            routed_experts=[[i % 4, (i + 1) % 4] for i in range(len(tokens))],
        )


def _post_json(url: str, body: dict, headers: dict | None = None) -> dict:
    req_headers = {"Content-Type": "application/json", **(headers or {})}
    req = Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers=req_headers,
        method="POST",
    )
    with urlopen(req, timeout=10.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


# ---------------------------------------------------------------------------
# 1. Replay-first wire contract (routed_experts + branch_id) & RLBatch
# ---------------------------------------------------------------------------


def test_wire_contract_routed_experts_and_branch_roundtrip():
    traj = AgentTrajectory(
        request_id=3,
        policy_version=9,
        prompt_len=2,
        token_ids=[1, 2, 10, 20, 11],
        logprobs=[-0.1, 0.0, -0.2],
        top_logprobs=[],
        policy_versions=[9, 0, 9],
        token_roles=[0, 0, 1, 2, 1],
        turn_ids=[0, 0, 0, 1, 1],
        loss_mask=[0, 0, 1, 0, 1],
        reward=1.0,
        finish_reason=0,
        payload_handle=None,
        routed_experts=[[0, 2], [], [1, 3]],
        branch_id=5,
        parent_branch_id=2,
    )
    frame = contracts.encode(traj)
    kind, decoded = contracts.decode(frame)
    assert kind == "AgentTrajectory"
    assert decoded == traj

    # Misaligned routed_experts must be rejected by Rust invariants.
    bad = dataclasses.replace(traj, routed_experts=[[0, 2]])
    with pytest.raises(ValueError, match="routed_experts"):
        contracts.validate(bad)

    # Batching preserves routed_experts padded to full sequence length.
    sample = from_trajectory(traj, [1, 2])
    batch = collate([sample])
    assert len(batch.routed_experts) == 1
    assert batch.routed_experts[0] == [[], [], [0, 2], [], [1, 3]]


# ---------------------------------------------------------------------------
# 2. TokenSessionTree: zero re-tokenization + exact node-level once-only mask
# ---------------------------------------------------------------------------


def test_token_session_tree_once_only_branch_linearization():
    rollout = ReplayRollout(["shared_thought", "leaf_a", "leaf_b"])
    tok = ByteTokenizer()
    tree = TokenSessionTree(tok.encode("Q:"), request_id=7, session_id=77, policy_version=9)

    shared_asst = tree.generate(tree.root_id, rollout)
    shared_obs = tree.append_observation(shared_asst.node_id, tok.encode("[obs]"), reward=0.2)
    # Branch two sibling trajectories from the exact same observation node.
    leaf_a = tree.generate(shared_obs.node_id, rollout)
    leaf_b = tree.generate(shared_obs.node_id, rollout)

    trajs = tree.linearize(
        [leaf_a.node_id, leaf_b.node_id],
        once_only=True,
        terminal_rewards={leaf_a.node_id: 1.0, leaf_b.node_id: 0.0},
    )
    assert len(trajs) == 2
    ta, tb = trajs
    assert ta.branch_id == leaf_a.node_id and ta.parent_branch_id == shared_obs.node_id
    assert tb.branch_id == leaf_b.node_id and tb.parent_branch_id == shared_obs.node_id
    assert ta.reward == 1.0 and tb.reward == 0.0
    # Sticky session_id preserved on every generation for KV prefix locality.
    assert all(r.session_id == 77 for r in rollout.requests)

    # Leaf A trains on BOTH turn 0 (shared) and turn 1 (leaf_a).
    a_t0 = [m for r, t, m in zip(ta.token_roles, ta.turn_ids, ta.loss_mask) if r == 1 and t == 0]
    a_t1 = [m for r, t, m in zip(ta.token_roles, ta.turn_ids, ta.loss_mask) if r == 1 and t == 1]
    assert a_t0 and all(m == 1 for m in a_t0)
    assert a_t1 and all(m == 1 for m in a_t1)

    # Leaf B masks out turn 0 (already trained by Leaf A), trains ONLY leaf_b.
    b_t0 = [m for r, t, m in zip(tb.token_roles, tb.turn_ids, tb.loss_mask) if r == 1 and t == 0]
    b_t1 = [m for r, t, m in zip(tb.token_roles, tb.turn_ids, tb.loss_mask) if r == 1 and t == 1]
    assert b_t0 and all(m == 0 for m in b_t0)
    assert b_t1 and all(m == 1 for m in b_t1)
    assert len(ta.routed_experts) == len(ta.token_ids) - ta.prompt_len


# ---------------------------------------------------------------------------
# 3. Co-Fork: KV Prefix × MicroVM joint fork (sync & async)
# ---------------------------------------------------------------------------


class _ForkableMemoryEnv:
    """In-memory ForkableEnvBackend modeling AgentENV snapshot/fork semantics."""

    def __init__(self, state=None, *, tracker=None) -> None:
        self.state = dict(state or {"files": {"setup.py": "ready"}})
        self.tracker = tracker if tracker is not None else {
            "snapshots": 0,
            "forks": 0,
            "closed": 0,
            "snaps": {},
        }
        self._closed = False

    def reset(self, prompt_ids=None, *, request_id=0):
        return EnvResetResult()

    def snapshot(self) -> str:
        self.tracker["snapshots"] += 1
        sid = f"snap-{self.tracker['snapshots']}"
        self.tracker["snaps"][sid] = {"files": dict(self.state["files"])}
        return sid

    def fork(self, snapshot_id: str | None = None):
        self.tracker["forks"] += 1
        base = self.tracker["snaps"][snapshot_id] if snapshot_id else self.state
        return _ForkableMemoryEnv({"files": dict(base["files"])}, tracker=self.tracker)

    def step(self, action_text: str, *, parsed_calls=(), turn: int = 0):
        self.state["files"]["out.txt"] = action_text
        ok = "good" in action_text
        return EnvStepResult(
            observation=f"files={sorted(self.state['files'])}:{action_text}",
            reward=1.0 if ok else 0.0,
            done=True,
        )

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self.tracker["closed"] += 1


def test_cofork_coordinator_sync_and_async():
    tok = ByteTokenizer()
    seed_env = _ForkableMemoryEnv()
    tree = TokenSessionTree(tok.encode("Fix bug:"), request_id=12, session_id=120, policy_version=9)

    # Shared prefix turn before forking GRPO branches.
    rollout = ReplayRollout(["inspect_repo", "good_patch", "bad_patch", "good_async", "bad_async"])
    shared = tree.generate(tree.root_id, rollout)
    obs = tree.append_observation(shared.node_id, tok.encode("tests: 1 failed"))

    with CoForkCoordinator(max_workers=2) as coord:
        ckpt = coord.checkpoint(tree, obs.node_id, seed_env)
        assert seed_env.tracker["snapshots"] == 1

        trajs = coord.run_branches(
            ckpt, seed_env, 2, rollout, tok, max_turns=2, once_only=True
        )
        assert len(trajs) == 2
        assert sorted(t.reward for t in trajs) == [0.0, 1.0]
        assert seed_env.tracker["forks"] == 2
        assert seed_env.tracker["closed"] == 2
        # Exactly one of the two branches kept loss_mask=1 on shared turn 0.
        t0_trainable_branches = sum(
            any(m == 1 for r, t, m in zip(tr.token_roles, tr.turn_ids, tr.loss_mask) if r == 1 and t == 0)
            for tr in trajs
        )
        assert t0_trainable_branches == 1

        # Async disaggregated execution path.
        async_trajs = asyncio.run(
            coord.run_branches_async(
                ckpt, seed_env, 2, rollout, tok, max_concurrency=2, max_turns=2
            )
        )
        assert len(async_trajs) == 2
        assert seed_env.tracker["forks"] == 4
        assert seed_env.tracker["closed"] == 4
        # Every rollout request pinned to the same KV session_id.
        assert all(r.session_id == 120 for r in rollout.requests)


# ---------------------------------------------------------------------------
# 4. TokenSessionProxy: Token-First + OpenAI + Anthropic + Drift Forking
# ---------------------------------------------------------------------------


def test_token_session_proxy_three_protocols_and_drift_fork():
    rollout = ReplayRollout(
        [
            "step1_tf",
            "step2_tf",
            '{"tool_calls":[{"id":"c1","name":"ls","arguments":{}}]}',
            "after_compaction",
            "anthropic_reply",
        ]
    )
    tok = ByteTokenizer()

    with TokenSessionProxy(
        rollout, tok, token="proxy-secret", version_provider=lambda: 9, fork_threshold=4
    ) as proxy:
        auth_openai = {"Authorization": "Bearer proxy-secret"}
        auth_anthropic = {"x-api-key": "proxy-secret"}

        # A. Native Token-First API (zero re-tokenization)
        created = _post_json(
            f"{proxy.base_url}/sessions",
            {"prompt_text": "Solve:"},
            headers=auth_openai,
        )
        sid = created["session_id"]
        g1 = _post_json(
            f"{proxy.base_url}/sessions/{sid}/generate", {}, headers=auth_openai
        )
        assert g1["text"] == "step1_tf"
        _post_json(
            f"{proxy.base_url}/sessions/{sid}/append",
            {"text": "[env:ok]", "reward": 0.4},
            headers=auth_openai,
        )
        g2 = _post_json(
            f"{proxy.base_url}/sessions/{sid}/generate", {}, headers=auth_openai
        )
        assert g2["text"] == "step2_tf"
        tf_trajs = proxy.finish_session(sid, reward=1.0)
        assert len(tf_trajs) == 1
        assert tf_trajs[0].reward == 1.0
        assert len(tf_trajs[0].routed_experts) == len(tf_trajs[0].token_ids) - tf_trajs[0].prompt_len

        # B. OpenAI Chat Completions + explicit FORK when history is compacted
        oai_sid = proxy.open_session()
        r1 = _post_json(
            f"{proxy.base_url}/sessions/{oai_sid}/v1/chat/completions",
            {"model": "qwen-rl", "messages": [{"role": "user", "content": "list files"}]},
            headers=auth_openai,
        )
        assert r1["choices"][0]["finish_reason"] == "tool_calls"
        assert r1["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "ls"

        # Simulate context compaction rewriting the whole prompt -> FORK into 2nd tree!
        r2 = _post_json(
            f"{proxy.base_url}/sessions/{oai_sid}/v1/chat/completions",
            {"model": "qwen-rl", "messages": [{"role": "user", "content": "COMPACTED SUMMARY"}]},
            headers=auth_openai,
        )
        assert r2["choices"][0]["message"]["content"] == "after_compaction"
        oai_trajs = proxy.finish_session(oai_sid, reward=0.8)
        assert len(oai_trajs) == 2  # forked cleanly; zero stale logprobs inherited

        # C. Anthropic Messages API via x-api-key + X-MegaRL-Session-Id header
        anth_sid = proxy.open_session()
        ar = _post_json(
            f"{proxy.base_url}/v1/messages",
            {
                "model": "claude-rl",
                "system": "Be terse.",
                "messages": [{"role": "user", "content": "hi"}],
            },
            headers={**auth_anthropic, "X-MegaRL-Session-Id": str(anth_sid)},
        )
        assert ar["type"] == "message"
        assert ar["content"][0]["text"] == "anthropic_reply"
        anth_trajs = proxy.finish_session(anth_sid, reward=1.0)
        assert len(anth_trajs) == 1 and anth_trajs[0].reward == 1.0


# ---------------------------------------------------------------------------
# 5. Full E2E: ACPClient (stdio JSON-RPC) + TokenSessionProxy -> RLBatch
# ---------------------------------------------------------------------------


def test_acp_client_end_to_end_with_token_session_proxy(tmp_path: Path):
    # Real subprocess ACP agent: handles initialize, session/new, session/prompt,
    # asks client for permission via reverse JSON-RPC, calls OPENAI_BASE_URL
    # (TokenSessionProxy), streams session/update, and returns end_turn.
    agent_script = tmp_path / "mini_acp_agent.py"
    agent_script.write_text(
        textwrap.dedent(
            """
            import json, os, sys
            from urllib.request import Request, urlopen

            def send(obj):
                sys.stdout.write(json.dumps(obj) + "\\n")
                sys.stdout.flush()

            for line in sys.stdin:
                line = line.strip()
                if not line:
                    continue
                msg = json.loads(line)
                method = msg.get("method")
                rid = msg.get("id")
                params = msg.get("params") or {}
                if method == "initialize":
                    send({"jsonrpc": "2.0", "id": rid, "result": {"protocolVersion": 1, "agentCapabilities": {}}})
                elif method == "session/new":
                    send({"jsonrpc": "2.0", "id": rid, "result": {"sessionId": "acp-sess-1"}})
                elif method == "session/prompt":
                    # 1. Reverse JSON-RPC request to client for permission
                    send({"jsonrpc": "2.0", "id": "perm-1", "method": "session/request_permission", "params": {"tool": "edit"}})
                    perm_reply = json.loads(sys.stdin.readline())
                    assert perm_reply["result"]["allowed"] is True

                    # 2. Call the megaRL TokenSessionProxy via OpenAI API
                    base = os.environ["OPENAI_BASE_URL"].rstrip("/")
                    prompt_text = params["prompt"][0]["text"]
                    req = Request(
                        f"{base}/chat/completions",
                        data=json.dumps({"model": "megarl-test", "messages": [{"role": "user", "content": prompt_text}]}).encode(),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urlopen(req, timeout=10.0) as resp:
                        completion = json.loads(resp.read().decode())
                    reply_text = completion["choices"][0]["message"]["content"]

                    # 3. Stream session/update notification and finish prompt
                    send({
                        "jsonrpc": "2.0",
                        "method": "session/update",
                        "params": {"sessionId": params["sessionId"], "update": {"content": {"type": "text", "text": reply_text}}},
                    })
                    send({"jsonrpc": "2.0", "id": rid, "result": {"stopReason": "end_turn"}})
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    rollout = ReplayRollout(["patched_successfully"])
    tok = ByteTokenizer()
    permissions_seen: list[dict] = []

    def handle_reverse(method: str, params: dict):
        if method == "session/request_permission":
            permissions_seen.append(params)
            return {"allowed": True}
        raise ValueError(f"unexpected reverse method: {method}")

    with TokenSessionProxy(rollout, tok, version_provider=lambda: 9) as proxy:
        sid = proxy.open_session()
        with ACPClient(
            [sys.executable, str(agent_script)],
            cwd=str(tmp_path),
            env={"OPENAI_BASE_URL": f"{proxy.base_url}/sessions/{sid}/v1"},
            request_handler=handle_reverse,
        ) as acp:
            init = acp.initialize()
            assert init["protocolVersion"] == 1
            acp_sid = acp.new_session(cwd=str(tmp_path))
            assert acp_sid == "acp-sess-1"
            res = acp.prompt(acp_sid, "Fix failing test")
            assert res.stop_reason == "end_turn"
            assert res.text == "patched_successfully"
            assert permissions_seen == [{"tool": "edit"}]

        # Proxy captured the exact token-in-token-out trajectory -> RLBatch!
        trajs = proxy.finish_session(sid, reward=1.0)
        assert len(trajs) == 1
        traj = trajs[0]
        assert traj.reward == 1.0
        assert bytes(
            t for t, r in zip(traj.token_ids, traj.token_roles) if r == 1
        ).decode("utf-8") == "patched_successfully"
        batch = collate([from_trajectory(traj, traj.token_ids[: traj.prompt_len])])
        assert batch.size == 1
        assert len(batch.routed_experts[0]) == batch.max_len
