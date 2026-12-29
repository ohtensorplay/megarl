# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests for Next-Gen CUA 2.0 RL in megaRL.

Covers:
1. Rust wire contract roundtrip & invariant enforcement for interleaved
   ``AgentMediaAttachment`` spans on ``AgentTrajectory`` (including rejecting
   visual tokens with ``loss_mask=1`` or overlapping spans).
2. ``CUAHarnessEnvBackend`` multi-dialect parsing, canonical coordinate
   projection, fail-closed ``CUASafetyPolicy`` gating, visual frame
   deduplication & sliding window, and interleaved ``MediaObservation`` flow
   through ``AgentLoop`` -> ``TokenSessionTree`` -> ``batching.collate``.
3. ``CoForkCoordinator`` KV Prefix × Desktop Snapshot Co-Forking across
   parallel CUA branches with exact once-only masking and visual-window clone.
4. ``DesktopRPCEnvBackend`` against a real local HTTP server in both
   ``protocol="unified"`` (session/reset/step/evaluate/snapshot/fork/delete)
   and ``protocol="cua_bench"`` compatibility modes.
5. Verifiable RLVR grounding/trajectory rewards & Agent-S3 Behavior Best-of-N
   (``BehaviorBestOfNSelector``) selection and DPO pair mining.
6. Real TensorPlay policy-gradient step verifying zero gradient on visual &
   observation tokens while assistant action tokens receive exact gradients.
"""

from __future__ import annotations

import base64
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import pytest
import tensorplay as tp
from mega_spec.cua import (
    CUAAction,
    CUAActionSpaceSpec,
    CUASafetyPolicy,
    CUAToolProfile,
    CoordinateSpaceSpec,
    ScreenGeometry,
)

from megarl import contracts
from megarl.agent import AgentConfig, AgentLoop, ByteTokenizer
from megarl.batching import collate, from_agent_trajectory
from megarl.contracts import (
    AgentMediaAttachment,
    AgentTrajectory,
    RolloutRequest,
    TrajectoryRecord,
)
from megarl_recipes.rl_envs.cua_env import (
    BehaviorBestOfNSelector,
    CUAHarnessEnvBackend,
    CUATrajectoryReward,
    CUATrajectoryRewardConfig,
    DesktopRPCEnvBackend,
    grounding_iou_reward,
    grounding_point_in_box_reward,
)
from megarl.env import EnvResetResult, EnvStepResult
from megarl.losses import policy_loss
from megarl.losses._common import TensorBatch
from megarl.session import CoForkCoordinator, TokenSessionTree


class _ScriptedRollout:
    """Deterministic scripted rollout service emitting exact token_ids & logprobs."""

    def __init__(self, scripts: list[str], tokenizer: ByteTokenizer) -> None:
        self._scripts = list(scripts)
        self._tok = tokenizer
        self._idx = 0
        self._lock = threading.Lock()

    def generate(self, request: RolloutRequest) -> list[TrajectoryRecord]:
        with self._lock:
            text = self._scripts[self._idx % len(self._scripts)]
            self._idx += 1
        ids = self._tok.encode(text)
        return [
            TrajectoryRecord(
                request_id=request.request_id,
                prompt_len=len(request.prompt_token_ids),
                token_ids=ids,
                logprobs=[-0.25] * len(ids),
                top_logprobs=[],
                policy_versions=[request.policy_version] * len(ids),
                reward=None,
                finish_reason=0,
                payload_handle=None,
            )
        ]


class _InMemoryForkableDesktop:
    """In-memory forkable desktop simulator for testing CUAHarness + CoFork."""

    def __init__(self, state: dict[str, Any] | None = None) -> None:
        self.state = dict(state) if state is not None else {"step": 0, "clicks": []}
        self._snaps: dict[str, dict[str, Any]] = {}
        self.closed = False

    def reset(self, prompt_ids=None, *, request_id: int = 0) -> EnvResetResult:
        self.state = {"step": 0, "clicks": []}
        b64 = base64.b64encode(b"desktop-init-png").decode("ascii")
        return EnvResetResult(
            observation="Desktop ready.",
            info={"screenshot_b64": b64, "screen": {"width": 1000, "height": 1000}},
        )

    def step(self, action_text: str, *, parsed_calls=(), turn: int = 0) -> EnvStepResult:
        payload = json.loads(action_text)
        act = payload["actions"][0]
        self.state["step"] += 1
        self.state["clicks"].append((act["kind"], act.get("x"), act.get("y")))
        # Keep identical frame on "wait" to exercise dedup/no-op detection
        img = b"desktop-init-png" if act["kind"] == "wait" else f"frame-{self.state['step']}".encode()
        b64 = base64.b64encode(img).decode("ascii")
        done = act["kind"] == "done"
        rew = 1.0 if done else 0.0
        return EnvStepResult(
            observation=f"Executed {act['kind']} at step {self.state['step']}",
            reward=rew,
            done=done,
            info={"screenshot_b64": b64, "screen": {"width": 1000, "height": 1000}},
        )

    def snapshot(self) -> str:
        sid = f"snap-{len(self._snaps)}"
        self._snaps[sid] = {
            "step": self.state["step"],
            "clicks": list(self.state["clicks"]),
        }
        return sid

    def fork(self, snapshot_id: str | None = None) -> _InMemoryForkableDesktop:
        snap = self._snaps[snapshot_id] if snapshot_id in self._snaps else self.state
        return _InMemoryForkableDesktop({"step": snap["step"], "clicks": list(snap["clicks"])})

    def close(self) -> None:
        self.closed = True


def test_rust_agent_trajectory_media_attachments_roundtrip_and_guards() -> None:
    traj = AgentTrajectory(
        request_id=7,
        policy_version=3,
        prompt_len=4,
        # [text(2), vis0(2), asst0(2), vis1(2), obs1(1), asst1(2)] -> total 11, resp 7
        token_ids=[1, 2, 99, 99, 10, 11, 99, 99, 20, 12, 13],
        logprobs=[-0.1, -0.2, 0.0, 0.0, 0.0, -0.3, -0.4],
        top_logprobs=[],
        policy_versions=[3, 3, 0, 0, 0, 3, 3],
        token_roles=[0, 0, 0, 0, 1, 1, 2, 2, 2, 1, 1],
        turn_ids=[0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1],
        loss_mask=[0, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1],
        reward=1.0,
        finish_reason=0,
        payload_handle=None,
        media_attachments=[
            AgentMediaAttachment(
                turn=0,
                insert_at=2,
                num_tokens=2,
                grid_hw=(1, 2),
                content_hash="hash-frame-0",
                media_handle=1001,
                evicted=False,
            ),
            AgentMediaAttachment(
                turn=1,
                insert_at=6,
                num_tokens=2,
                grid_hw=(1, 2),
                content_hash="hash-frame-1",
                media_handle=1002,
                evicted=False,
            ),
        ],
    )
    contracts.validate(traj)
    frame = contracts.encode(traj)
    kind, decoded = contracts.decode(frame)
    assert kind == "AgentTrajectory"
    assert decoded == traj

    # Rust must reject a visual attachment overlapping a trainable assistant token!
    bad = AgentTrajectory(
        request_id=7,
        policy_version=3,
        prompt_len=4,
        token_ids=[1, 2, 99, 99, 10, 11],
        logprobs=[-0.1, -0.2],
        top_logprobs=[],
        policy_versions=[3, 3],
        token_roles=[0, 0, 0, 0, 1, 1],
        turn_ids=[0, 0, 0, 0, 0, 0],
        loss_mask=[0, 0, 0, 0, 1, 1],
        reward=1.0,
        finish_reason=0,
        payload_handle=None,
        media_attachments=[
            AgentMediaAttachment(
                turn=0,
                insert_at=4,  # points directly at trainable assistant tokens
                num_tokens=2,
                grid_hw=(1, 2),
                content_hash="bad-overlap",
            )
        ],
    )
    with pytest.raises(Exception):
        contracts.validate(bad)


def test_cua_harness_agent_loop_batching_and_zero_visual_grad() -> None:
    tok = ByteTokenizer()
    inner = _InMemoryForkableDesktop()
    coord = CoordinateSpaceSpec(mode="normalized_1000", screen=ScreenGeometry(1000, 1000))
    policy = CUASafetyPolicy(protected_regions_unit=((0.0, 0.0, 0.05, 0.05),))
    harness = CUAHarnessEnvBackend(
        inner,
        action_space=CUAActionSpaceSpec(
            platform="linux",
            coord_spec=coord,
            tool_profile=CUAToolProfile.default_for("hybrid_code"),
        ),
        safety_policy=policy,
        visual_placeholder_token_id=250,
        visual_tokens_per_frame=4,
        max_active_frames=3,
    )

    # Turn 0: click inside protected region (rejected safely, returns error obs)
    # Turn 1: valid click at (500, 500)
    # Turn 2: done()
    rollout = _ScriptedRollout(
        [
            "Action: click(start_box='(10,10)')",
            "Thought: click center\nAction: click(start_box='(500,500)')",
            "Action: done()",
        ],
        tok,
    )
    loop = AgentLoop(
        rollout,
        tok,
        env=harness,
        config=AgentConfig(max_turns=5, strict=False),
    )
    traj = loop.run(tok.encode("Open settings"), request_id=11, policy_version=2)

    assert harness.rejected_actions == 1
    assert inner.state["clicks"][0] == ("click", 500.0, 500.0)
    # Initial frame + turn 1 click frame + turn 2 done frame = 3 interleaved visual attachments
    assert len(traj.media_attachments) == 3
    contracts.validate(traj)

    # Batching populates modality_mask and guarantees zero loss_mask on visual tokens
    sample = from_agent_trajectory(traj, reward=1.0)
    batch = collate([sample])
    assert len(batch.modality_mask) == 1
    assert sum(batch.modality_mask[0]) == 12  # 3 frames * 4 placeholder tokens
    for m_bit, l_bit in zip(batch.modality_mask[0], batch.loss_mask[0], strict=True):
        if m_bit == 1:
            assert l_bit == 0

    # Real TensorPlay policy_loss gradient check: visual & obs tokens get ZERO gradient!
    tb = TensorBatch(batch, device="cpu")
    assert tb.modality_mask is not None
    vocab = 256
    logits = tp.randn((1, batch.max_len, vocab), dtype=tp.float32, requires_grad=True)
    adv = tp.tensor([1.0], dtype=tp.float32)
    loss, _ = policy_loss(logits, tb, adv, loss_type="grpo")
    loss.backward()
    grad = logits.grad
    assert grad is not None
    # Note: policy_loss gathers token_logprobs(logits, input_ids) aligned at pos t
    for pos in range(batch.max_len):
        m_bit = batch.modality_mask[0][pos]
        l_bit = batch.loss_mask[0][pos]
        max_g = float(grad[0, pos].abs().max().item())
        if m_bit == 1 or l_bit == 0:
            assert max_g == 0.0
        else:
            assert max_g > 0.0


def test_cofork_cua_parallel_branches_and_bbon_selector() -> None:
    tok = ByteTokenizer()
    inner = _InMemoryForkableDesktop()
    harness = CUAHarnessEnvBackend(
        inner,
        action_space=CUAActionSpaceSpec(
            platform="linux",
            coord_spec=CoordinateSpaceSpec(mode="normalized_1000", screen=ScreenGeometry(1000, 1000)),
        ),
        visual_placeholder_token_id=251,
        visual_tokens_per_frame=3,
    )
    reset_res = harness.reset(tok.encode("Complete form"))
    tree = TokenSessionTree(
        tok.encode("Complete form"),
        request_id=20,
        policy_version=1,
        initial_media=reset_res.media,
    )
    # Shared prefix turn before Co-Fork
    shared_rollout = _ScriptedRollout(["Action: click(start_box='(200,200)')"], tok)
    shared_asst = tree.generate(tree.root_id, shared_rollout)
    step0 = harness.step(tok.decode(shared_asst.token_ids), turn=0)
    shared_obs = tree.append_observation(
        shared_asst.node_id, tok.encode(step0.observation), media=step0.media
    )

    coord = CoForkCoordinator(max_workers=1)
    ckpt = coord.checkpoint(tree, shared_obs.node_id, harness)
    # Branch 0 executes wait -> fail (reward 0.0); Branch 1 clicks -> done (reward 1.0)
    branch_rollout = _ScriptedRollout(
        [
            "Action: wait(duration_ms=50)",
            "Action: fail()",
            "Action: click(start_box='(700,700)')",
            "Action: done()",
        ],
        tok,
    )
    trajs = coord.run_branches(
        ckpt,
        harness,
        2,
        branch_rollout,
        tok,
        max_turns=2,
        once_only=True,
        reward_fn=lambda br: 1.0 if br.branch_index == 1 else 0.0,
    )
    assert len(trajs) == 2
    # Shared assistant turn trained ONLY on the first sibling leaf
    shared_start = len(tree.node(tree.root_id).token_ids)
    shared_len = len(shared_asst.token_ids)
    assert sum(trajs[0].loss_mask[shared_start : shared_start + shared_len]) == shared_len
    assert sum(trajs[1].loss_mask[shared_start : shared_start + shared_len]) == 0
    assert all(len(t.media_attachments) >= 3 for t in trajs)

    # Behavior Best-of-N selector picks winning branch & mines DPO pair
    selector = BehaviorBestOfNSelector()
    best_idx, narratives = selector.select(trajs)
    assert best_idx == 1
    assert len(narratives) == 2
    assert "unique_screens=" in narratives[1].narrative_text

    pairs = selector.mine_preference_pairs(trajs, min_reward_margin=0.5)
    assert len(pairs) == 1
    assert pairs[0][0].reward == 1.0 and pairs[0][1].reward == 0.0


def test_desktop_rpc_backend_unified_and_cua_bench_protocols() -> None:
    sessions: dict[str, dict[str, Any]] = {}
    snaps: dict[str, dict[str, Any]] = {}
    cb_envs: dict[int, int] = {}
    lock = threading.Lock()
    counter = {"n": 0}

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send(self, code: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0"))
            return json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}

        def do_POST(self) -> None:
            data = self._read()
            with lock:
                # Unified protocol
                if self.path == "/sessions":
                    counter["n"] += 1
                    eid = f"vm-{counter['n']}"
                    sessions[eid] = {"steps": 0, "done": False}
                    return self._send(200, {"env_id": eid})
                if self.path.startswith("/sessions/") and self.path.endswith("/reset"):
                    eid = self.path.split("/")[2]
                    sessions[eid] = {"steps": 0, "done": False}
                    b64 = base64.b64encode(b"rpc-init").decode("ascii")
                    return self._send(
                        200,
                        {
                            "observation": "ready",
                            "screenshot_b64": b64,
                            "screen": {"width": 1280, "height": 720},
                        },
                    )
                if self.path.startswith("/sessions/") and self.path.endswith("/step"):
                    eid = self.path.split("/")[2]
                    sessions[eid]["steps"] += 1
                    b64 = base64.b64encode(f"rpc-{sessions[eid]['steps']}".encode()).decode("ascii")
                    return self._send(
                        200,
                        {
                            "observation": "stepped",
                            "reward": 0.5,
                            "done": False,
                            "screenshot_b64": b64,
                            "screen": {"width": 1280, "height": 720},
                        },
                    )
                if self.path.startswith("/sessions/") and self.path.endswith("/evaluate"):
                    eid = self.path.split("/")[2]
                    return self._send(
                        200, {"reward": 1.0, "info": {"steps": sessions[eid]["steps"]}}
                    )
                if self.path.startswith("/sessions/") and self.path.endswith("/snapshot"):
                    eid = self.path.split("/")[2]
                    sid = f"s-{len(snaps)}"
                    snaps[sid] = dict(sessions[eid])
                    return self._send(200, {"snapshot_id": sid})
                if self.path.startswith("/sessions/") and self.path.endswith("/fork"):
                    sid = data["snapshot_id"]
                    counter["n"] += 1
                    new_id = f"vm-{counter['n']}"
                    sessions[new_id] = dict(snaps[sid])
                    return self._send(200, {"env_id": new_id})

                # cua-bench-rl protocol
                if self.path == "/reset":
                    cid = len(cb_envs)
                    cb_envs[cid] = 0
                    b64 = base64.b64encode(b"cb-init").decode("ascii")
                    return self._send(
                        200, {"env_id": cid, "instruction": "click ok", "screenshot": b64}
                    )
                if self.path == "/step":
                    cid = int(data["env_id"])
                    cb_envs[cid] += 1
                    b64 = base64.b64encode(b"cb-next").decode("ascii")
                    return self._send(
                        200, {"screenshot": b64, "reward": 1.0, "done": True}
                    )
                if self.path == "/shutdown":
                    cb_envs.pop(int(data["env_id"]), None)
                    return self._send(200, {"ok": True})
            self._send(404, {"error": "unknown"})

        def do_DELETE(self) -> None:
            eid = self.path.split("/")[2]
            with lock:
                sessions.pop(eid, None)
            self._send(200, {"ok": True})

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        # 1. Unified protocol wrapped in CUAHarnessEnvBackend
        rpc = DesktopRPCEnvBackend(base, task="osworld-gimp-01", protocol="unified")
        harness = CUAHarnessEnvBackend(rpc, visual_tokens_per_frame=2)
        r0 = harness.reset()
        assert len(r0.media) == 1
        s1 = harness.step("Action: click(start_box='(500,500)')", turn=0)
        assert len(s1.media) == 1 and s1.reward == 0.5
        score, meta = harness.evaluate()
        assert score == 1.0 and meta["steps"] == 1
        snap = harness.snapshot()
        child = harness.fork(snap)
        assert child.inner.env_id != rpc.env_id
        child.close()
        harness.close()

        # 2. cua-bench-rl compatibility protocol
        cb = DesktopRPCEnvBackend(base, task="./task", protocol="cua_bench")
        cb_reset = cb.reset()
        assert cb_reset.observation == "click ok"
        cb_step = cb.step('{"actions":[{"kind":"click","x":10,"y":20}]}')
        assert cb_step.done is True and cb_step.reward == 1.0
        cb.close()
    finally:
        server.shutdown()
        server.server_close()


def test_cua_rlvr_grounding_and_trajectory_rewards() -> None:
    coord = CoordinateSpaceSpec(mode="normalized_1000", screen=ScreenGeometry(1920, 1080))
    box = (0.4, 0.4, 0.6, 0.6)

    assert grounding_point_in_box_reward(
        "Action: click(start_box='(500,500)')", box, coord_spec=coord, expected_kind="click"
    ) == 1.0
    miss = grounding_point_in_box_reward(
        CUAAction(kind="click", x=100.0, y=100.0),
        box,
        coord_spec=coord,
        format_weight=0.1,
        distance_shaping=0.3,
    )
    assert 0.1 < miss < 0.5
    assert grounding_point_in_box_reward("not a valid action", box, coord_spec=coord) == 0.0
    assert abs(grounding_iou_reward((0.0, 0.0, 0.5, 0.5), (0.0, 0.0, 0.5, 0.5)) - 1.0) < 1e-9
    assert abs(grounding_iou_reward((0.0, 0.0, 0.5, 0.5), (0.5, 0.5, 1.0, 1.0)) - 0.0) < 1e-9

    traj = AgentTrajectory(
        request_id=1,
        policy_version=0,
        prompt_len=1,
        token_ids=[1, 2, 3],
        logprobs=[-0.1, -0.2],
        top_logprobs=[],
        policy_versions=[0, 0],
        token_roles=[0, 1, 1],
        turn_ids=[0, 0, 1],
        loss_mask=[0, 1, 1],
        reward=None,
        finish_reason=0,
        payload_handle=None,
    )
    scorer = CUATrajectoryReward(CUATrajectoryRewardConfig(efficiency_bonus=0.1, max_turns_ref=10))
    fast_clean = scorer.score(traj, verifiable_success=1.0, noop_steps=0, safety_violations=0)
    penalized = scorer.score(traj, verifiable_success=1.0, noop_steps=2, safety_violations=1)
    assert fast_clean > 1.0 and penalized < fast_clean
