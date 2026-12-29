# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests for next-gen Embodied RL (RUA + Co-Fork + SimRPC + WorldModel + Flow-RL)."""

from __future__ import annotations

import copy
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import tensorplay as tp
from mega_spec.embodied import (
    ActionSpaceSpec,
    DiTGeometry,
    JEPAGeometry,
    ProprioSpec,
    VLAGeometry,
    WorldModelGeometry,
)
from mega_models.embodied import (
    ActionConditionedJEPA,
    ActionFlowExpert,
    UniversalWorldModel,
)

from megarl.contracts import RolloutRequest, TrajectoryRecord
from megarl.controller import ControllerConfig, Prompt
from megarl_recipes.rl_envs.embodied_env import (
    HILCorrectionBuffer,
    HILTransition,
    RUAHarnessEnvBackend,
    SimRPCEnvBackend,
    WorldModelEnvBackend,
)
from megarl.env import EnvResetResult, EnvStepResult
from megarl_recipes.flow import (
    ActionFlowGenerator,
    FlowConfig,
    FlowController,
    FlowTrainer,
    FlowTrajectoryRollout,
    FlowTrajectoryStore,
    make_action_flow_step_fn,
)
from megarl.session import CoForkCoordinator, TokenSessionTree
from megarl.tools import ParsedToolCall, ToolResult
from megarl.trainer import TrainerConfig


class _InMemoryForkableSim:
    """Minimal forkable physics-state stub for testing RUA + CoForkCoordinator."""

    def __init__(self, state: dict[str, Any] | None = None) -> None:
        self.state: dict[str, Any] = state if state is not None else {"pos": [0.0, 0.0], "steps": 0}
        self._snaps: dict[str, dict[str, Any]] = {}
        self._seq = 0
        self.closed = False

    def reset(self, prompt_ids=None, *, request_id: int = 0) -> EnvResetResult:
        self.state = {"pos": [0.0, 0.0], "steps": 0}
        return EnvResetResult(observation="robot_ready", info={"obs_ts_ns": 1000})

    def step(self, action_text: str, *, parsed_calls=(), turn: int = 0) -> EnvStepResult:
        self.state["steps"] += 1
        results = []
        for call in parsed_calls:
            if call.name == "move":
                dx = float(call.arguments.get("dx", 0.0))
                self.state["pos"][0] += dx
                results.append(
                    ToolResult(
                        call_id=call.id,
                        name=call.name,
                        ok=True,
                        content=f"pos={self.state['pos']}",
                    )
                )
            elif call.name == "finish":
                results.append(
                    ToolResult(
                        call_id=call.id,
                        name=call.name,
                        ok=True,
                        content="done",
                    )
                )
                return EnvStepResult(
                    observation="finished",
                    reward=1.0 if self.state["pos"][0] > 0.5 else 0.0,
                    done=True,
                    tool_results=tuple(results),
                )
        return EnvStepResult(
            observation=f"pos={self.state['pos']}",
            reward=0.1,
            done=False,
            tool_results=tuple(results),
        )

    def snapshot(self) -> str:
        self._seq += 1
        sid = f"snap-{self._seq}"
        self._snaps[sid] = copy.deepcopy(self.state)
        return sid

    def fork(self, snapshot_id: str | None = None) -> _InMemoryForkableSim:
        sid = snapshot_id or self.snapshot()
        return _InMemoryForkableSim(copy.deepcopy(self._snaps[sid]))

    def close(self) -> None:
        self.closed = True


class _StubRollout:
    """Deterministic scripted rollout service emitting RUA tool calls."""

    def __init__(self, script: list[list[int]]) -> None:
        self._script = script
        self._idx = 0

    def generate(self, request: RolloutRequest):
        toks = self._script[self._idx % len(self._script)]
        self._idx += 1
        yield TrajectoryRecord(
            request_id=request.request_id,
            prompt_len=len(request.prompt_token_ids),
            token_ids=list(toks),
            logprobs=[-0.2] * len(toks),
            top_logprobs=[],
            policy_versions=[request.policy_version] * len(toks),
            reward=None,
            finish_reason=0,
            payload_handle=0,
        )


def test_rua_harness_safety_gate_and_cofork_coordinator() -> None:
    def _safety_check(name: str, args: dict[str, Any]) -> tuple[bool, str]:
        if name == "move" and abs(float(args.get("dx", 0.0))) > 1.0:
            return False, "velocity/step limit exceeded (|dx| > 1.0)"
        return True, "ok"

    base_sim = _InMemoryForkableSim()
    rua = RUAHarnessEnvBackend(
        base_sim,
        allowed_tools=("capture_scene", "move", "hold", "finish"),
        job_validator=_safety_check,
        embodiment_id="franka_fr3",
        profile="clean",
    )
    reset_res = rua.reset()
    assert reset_res.info["embodiment_id"] == "franka_fr3"

    # Disallowed tool rejected before reaching simulator
    bad_tool = rua.step(
        "shell",
        parsed_calls=(
            ParsedToolCall(
                id="c0",
                name="shell",
                arguments={"cmd": "rm -rf"},
                arguments_json='{"cmd":"rm -rf"}',
            ),
        ),
    )
    assert bad_tool.info["safety_rejected"] is True
    assert base_sim.state["steps"] == 0

    # Unsafe physical motion rejected by typed-job validator
    unsafe_move = rua.step(
        "move",
        parsed_calls=(
            ParsedToolCall(
                id="c1",
                name="move",
                arguments={"dx": 9.5},
                arguments_json='{"dx":9.5}',
            ),
        ),
    )
    assert unsafe_move.info["safety_rejected"] is True
    assert "limit exceeded" in unsafe_move.error
    assert base_sim.state["steps"] == 0
    assert rua.rejected_calls == 2

    # Valid motion succeeds and CoForkCoordinator forks parallel RUA branches cleanly
    ok_step = rua.step(
        "move",
        parsed_calls=(
            ParsedToolCall(
                id="c2",
                name="move",
                arguments={"dx": 0.4},
                arguments_json='{"dx":0.4}',
            ),
        ),
    )
    assert ok_step.error == ""
    assert base_sim.state["pos"] == [0.4, 0.0]

    # Token-first tree + CoForkCoordinator over forked RUA environments (with real Rust tool parser)
    decode_map = {
        10: '<tool_call>{"name": "move", "arguments": {"dx": 0.4}}</tool_call>',
        11: '<tool_call>{"name": "finish", "arguments": {}}</tool_call>',
    }

    class _MiniTokenizer:
        def decode(self, ids):
            return " ".join(decode_map.get(i, str(i)) for i in ids)

        def encode(self, text: str):
            return [100 + (ord(ch) % 20) for ch in text[:4]] or [100]

    tree = TokenSessionTree([1, 2, 3], request_id=1)
    coord = CoForkCoordinator(max_workers=2)
    ckpt = coord.checkpoint(tree, tree.root_id, rua)
    trajectories = coord.run_branches(
        ckpt,
        rua,
        2,
        _StubRollout([[10], [11], [10], [11]]),
        _MiniTokenizer(),
        max_turns=3,
    )
    assert len(trajectories) == 2
    assert all(t.reward is not None and t.reward >= 1.0 for t in trajectories)
    assert all(sum(t.loss_mask) > 0 for t in trajectories)
    coord.close()
    rua.close()


def test_sim_rpc_env_backend_over_http() -> None:
    lock = threading.Lock()
    sessions: dict[str, dict[str, Any]] = {}
    snapshots: dict[str, dict[str, Any]] = {}
    seq = {"env": 0, "snap": 0}

    class _SimHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send(self, code: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_POST(self) -> None:
            body = self._read_json()
            parts = [p for p in self.path.split("/") if p]
            with lock:
                if parts == ["sessions"]:
                    seq["env"] += 1
                    eid = f"sim-{seq['env']}"
                    sessions[eid] = {"x": 0.0, "task": body.get("task", "")}
                    self._send(200, {"env_id": eid})
                    return
                if len(parts) == 3 and parts[0] == "sessions":
                    eid, action = parts[1], parts[2]
                    if eid not in sessions:
                        self._send(404, {"error": "not found"})
                        return
                    if action == "reset":
                        sessions[eid]["x"] = 0.0
                        self._send(200, {"observation": "x=0.0", "info": {"task": sessions[eid]["task"]}})
                        return
                    if action == "step":
                        dx = float(body.get("action_text", "0"))
                        sessions[eid]["x"] += dx
                        done = sessions[eid]["x"] >= 1.0
                        self._send(
                            200,
                            {
                                "observation": f"x={sessions[eid]['x']}",
                                "reward": 1.0 if done else 0.0,
                                "done": done,
                                "info": {"x": sessions[eid]["x"]},
                            },
                        )
                        return
                    if action == "snapshot":
                        seq["snap"] += 1
                        sid = f"s-{seq['snap']}"
                        snapshots[sid] = copy.deepcopy(sessions[eid])
                        self._send(200, {"snapshot_id": sid})
                        return
                    if action == "fork":
                        sid = body["snapshot_id"]
                        seq["env"] += 1
                        new_eid = f"sim-{seq['env']}"
                        sessions[new_eid] = copy.deepcopy(snapshots[sid])
                        self._send(200, {"env_id": new_eid})
                        return
            self._send(404, {"error": "unknown route"})

        def do_DELETE(self) -> None:
            parts = [p for p in self.path.split("/") if p]
            with lock:
                if len(parts) == 2 and parts[0] == "sessions":
                    sessions.pop(parts[1], None)
                    self._send(200, {"deleted": True})
                    return
            self._send(404, {"error": "not found"})

    server = ThreadingHTTPServer(("127.0.0.1", 0), _SimHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        env = SimRPCEnvBackend(f"http://127.0.0.1:{port}", task="libero_spatial_t0")
        assert env.reset().observation == "x=0.0"
        assert env.step("0.5").reward == 0.0
        snap = env.snapshot()
        branch_a = env.fork(snap)
        branch_b = env.fork(snap)
        res_a = branch_a.step("0.6")
        res_b = branch_b.step("0.1")
        assert res_a.done is True and res_a.reward == 1.0
        assert res_b.done is False and res_b.reward == 0.0
        branch_a.close()
        branch_b.close()
        env.close()
    finally:
        server.shutdown()
        server.server_close()


def test_world_model_env_backend_snapshot_and_fork() -> None:
    wm_cfg = WorldModelGeometry(
        dit=DiTGeometry(
            modality="world_latent",
            in_channels=8,
            out_channels=8,
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            patch_size=(1,),
            cond_dim=32,
            pooled_cond_dim=32,
        ),
        action_dim=4,
        latent_dim=8,
        frame_chunk_size=2,
        context_frames=2,
    )
    wm = UniversalWorldModel(wm_cfg, device="cpu", dtype=tp.float32)
    wm.eval()

    env = WorldModelEnvBackend(wm, num_denoise_steps=2, max_steps=4, done_threshold=2.0)
    r0 = env.reset(request_id=1)
    assert "wm_step" in r0.observation
    s1 = env.step("[0.1, 0.2, 0.3, 0.4]")
    assert s1.info["wm_step"] == 1
    assert isinstance(s1.reward, float)

    snap = env.snapshot()
    fork1 = env.fork(snap)
    fork2 = env.fork(snap)
    f1_res = fork1.step("[1.0, 0.0, 0.0, 0.0]")
    f2_res = fork2.step("[-1.0, 0.0, 0.0, 0.0]")
    assert f1_res.info["wm_step"] == 2
    assert f2_res.info["wm_step"] == 2
    fork1.close()
    fork2.close()
    env.close()

    # ActionConditionedJEPA (1-NFE latent world model) plugs into the exact same WorldModelEnvBackend
    jepa = ActionConditionedJEPA(
        JEPAGeometry(
            latent_dim=8,
            action_dim=4,
            predictor_dim=32,
            predictor_layers=1,
            predictor_heads=4,
            tokens_per_frame=1,
            context_frames=2,
            frame_chunk_size=1,
            predict_reward=True,
            predict_done=True,
        ),
        device="cpu",
        dtype=tp.float32,
    )
    jepa.eval()
    jepa_env = WorldModelEnvBackend(jepa, max_steps=4, done_threshold=2.0)
    jepa_env.reset(request_id=2)
    j_step = jepa_env.step("[0.2, -0.1, 0.3, 0.0]")
    assert j_step.info["wm_step"] == 1
    assert isinstance(j_step.reward, float)
    jsnap = jepa_env.snapshot()
    jfork = jepa_env.fork(jsnap)
    assert jfork.step("[0.5, 0.0, 0.0, 0.0]").info["wm_step"] == 2
    jfork.close()
    jepa_env.close()


def test_promoted_megarl_flow_trains_action_flow_expert_grpo_and_diffnft() -> None:
    cfg = VLAGeometry(
        action_expert=DiTGeometry(
            modality="action_chunk",
            in_channels=4,
            out_channels=4,
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            patch_size=(1,),
            cond_dim=32,
            pooled_cond_dim=32,
        ),
        action_space=ActionSpaceSpec(action_dim=4, chunk_horizon=4),
        proprio=ProprioSpec(state_dim=6),
        prefix_cond_dim=32,
        default_num_denoise_steps=3,
    )

    for objective in ("flow_grpo", "diffnft"):
        expert = ActionFlowExpert(cfg, device="cpu", dtype=tp.float32)
        old_expert = ActionFlowExpert(cfg, device="cpu", dtype=tp.float32)
        old_expert.load_state_dict(expert.state_dict())

        fixed_proprio = tp.randn((1, 6), dtype=tp.float32)
        fixed_prefix = tp.randn((1, 3, 32), dtype=tp.float32)

        store = FlowTrajectoryStore()
        flow_cfg = FlowConfig(
            objective=objective,
            noise_level=0.7,
            timestep_scale=cfg.action_expert.timestep_scale,
        )
        gen = ActionFlowGenerator(
            expert,
            context_provider=lambda _p: (fixed_proprio, fixed_prefix),
            num_steps=3,
        )
        rollout = FlowTrajectoryRollout(gen, store=store, config=flow_cfg)
        step_fn = make_action_flow_step_fn(
            horizon=4,
            padded_action_dim=4,
            proprio_fn=lambda b: fixed_proprio.expand(b, 6),
            prefix_context_fn=lambda b: fixed_prefix.expand(b, 3, 32),
        )
        trainer = FlowTrainer(
            expert,
            TrainerConfig(device="cpu", learning_rate=1e-3, amp=False),
            flow_config=flow_cfg,
            model_step_fn=step_fn,
            store=store,
            old_model=old_expert if objective == "diffnft" else None,
        )

        # Deterministic varying rewards across group so zero-variance filter keeps the group
        counter = {"n": 0}

        def _reward_fn(_rec: TrajectoryRecord) -> float:
            counter["n"] += 1
            return 1.0 if counter["n"] % 2 == 0 else 0.0

        controller = FlowController(
            ControllerConfig(group_size=2, max_tokens_per_batch=128),
            rollout=rollout,
            reward_fn=_reward_fn,
            trainer=trainer,
            store=store,
            flow_config=flow_cfg,
        )
        result = controller.step([Prompt(1, [1, 2])])
        assert result is not None
        assert result.version == 1
        assert result.groups == 1


def test_hil_correction_buffer_mixed_sampling() -> None:
    buf = HILCorrectionBuffer(capacity=16, seed=42)
    for i in range(6):
        buf.add(
            HILTransition(
                obs_ts_ns=i,
                embodiment_id="so101",
                policy_version=1,
                payload_handle=i,
                reward=0.5,
                done=False,
                source="policy",
            )
        )
    for i in range(4):
        buf.add(
            HILTransition(
                obs_ts_ns=100 + i,
                embodiment_id="so101",
                policy_version=1,
                payload_handle=100 + i,
                reward=1.0,
                done=False,
                source="human",
            )
        )
    assert buf.counts() == {"policy": 6, "human": 4, "total": 10}
    batch = buf.sample_mixed(8, human_ratio=0.5)
    assert len(batch) == 8
    assert sum(1 for x in batch if x.source == "human") == 4
    assert sum(1 for x in batch if x.source == "policy") == 4
