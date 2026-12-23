# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests for System-0.5 Legged / WBC vectorized RL (PPO, Symmetry, Distillation)."""

from __future__ import annotations

import threading

import numpy as np
import tensorplay as tp
from megainfer.contracts import LocomotionPolicyGeometry
from megainfer.contracts.embodied_modules import AsymmetricActorCritic

from megarl.locomotion import (
    LocomotionPPOConfig,
    LocomotionPPOTrainer,
    RolloutMiniBatch,
    SharedMemoryVecEnvClient,
    SharedMemoryVecEnvServer,
    StudentTeacherDistiller,
)


class _VectorizedQuadrupedStub:
    """Zero-dependency contiguous-tensor 32-env locomotion stub with privileged critic obs."""

    def __init__(self, num_envs: int = 32, actor_dim: int = 12, priv_dim: int = 6, act_dim: int = 6) -> None:
        self.num_envs = num_envs
        self.num_actions = act_dim
        self.actor_dim = actor_dim
        self.critic_dim = actor_dim + priv_dim
        self.device = tp.device("cpu")
        self._state = tp.randn((num_envs, actor_dim), dtype=tp.float32)
        self._priv = tp.randn((num_envs, priv_dim), dtype=tp.float32)
        self._step_count = tp.zeros((num_envs,), dtype=tp.int64)
        self._target = tp.zeros((1, act_dim), dtype=tp.float32)

    def get_observations(self) -> dict[str, tp.Tensor]:
        critic = tp.cat((self._state, self._priv), dim=-1)
        return {
            "actor": self._state.clone(),
            "critic": critic,
            "student": self._state.clone(),
            "teacher": critic,
        }

    def step(self, actions: tp.Tensor):
        # Reward tracking zero target joint offsets while updating state smoothly
        err = (actions - self._target).square().mean(dim=-1)
        rewards = tp.exp(-err)
        self._state = 0.8 * self._state + 0.2 * tp.randn_like(self._state)
        self._step_count = self._step_count + 1
        time_outs = (self._step_count >= 10).float()
        dones = time_outs.clone()
        # Reset timed-out envs
        reset_mask = (time_outs > 0.5).unsqueeze(-1)
        self._state = tp.where(reset_mask, tp.randn_like(self._state), self._state)
        self._step_count = tp.where(time_outs > 0.5, tp.zeros_like(self._step_count), self._step_count)
        return self.get_observations(), rewards, dones, {"time_outs": time_outs}


def test_locomotion_ppo_asymmetric_ac_symmetry_and_norm_export() -> None:
    env = _VectorizedQuadrupedStub(num_envs=32, actor_dim=12, priv_dim=6, act_dim=6)
    geom = LocomotionPolicyGeometry(
        actor_obs_dim=12,
        critic_obs_dim=18,
        action_dim=6,
        actor_hidden_dims=(32, 32),
        critic_hidden_dims=(32, 32),
        activation="elu",
        control_hz=50.0,
        embodiment_id="unitree_go2",
    )
    policy = AsymmetricActorCritic(geom, device="cpu", dtype=tp.float32)

    def _left_right_symmetry(a_obs: tp.Tensor, c_obs: tp.Tensor, act: tp.Tensor):
        return -a_obs, -c_obs, -act

    trainer = LocomotionPPOTrainer(
        policy,
        env,
        LocomotionPPOConfig(
            num_steps_per_env=8,
            num_learning_epochs=2,
            num_mini_batches=2,
            desired_kl=0.01,
        ),
        symmetry_fn=_left_right_symmetry,
    )
    m1 = trainer.step()
    m2 = trainer.step()
    assert trainer.iteration == 2
    assert "locomotion/surrogate_loss" in m1
    assert "locomotion/mean_kl" in m2
    assert m2["rollout/mean_step_reward"] > 0.0

    # Deterministic edge inference + SSOT EmbodimentNormStats export
    det_act = policy.act_inference(env.get_observations()["actor"])
    assert det_act.shape == (32, 6)
    assert policy.actor_obs_norm is not None
    exported = policy.actor_obs_norm.export_state_stats("unitree_go2", action_dim=6)
    assert exported.state_dim == 12
    assert len(exported.digest()) == 64


def test_privileged_teacher_to_student_distillation() -> None:
    env = _VectorizedQuadrupedStub(num_envs=16, actor_dim=12, priv_dim=6, act_dim=6)
    teacher = AsymmetricActorCritic(
        LocomotionPolicyGeometry(
            actor_obs_dim=18,
            critic_obs_dim=18,
            action_dim=6,
            actor_hidden_dims=(32,),
            critic_hidden_dims=(32,),
        ),
        device="cpu",
        dtype=tp.float32,
    )
    student = AsymmetricActorCritic(
        LocomotionPolicyGeometry(
            actor_obs_dim=12,
            critic_obs_dim=12,
            action_dim=6,
            actor_hidden_dims=(32,),
            critic_hidden_dims=(32,),
        ),
        device="cpu",
        dtype=tp.float32,
    )
    distiller = StudentTeacherDistiller(student, teacher, env, learning_rate=5e-3)
    m_first = distiller.distill_step(num_steps=8)
    m_later = distiller.distill_step(num_steps=24)
    assert m_first["distill/action_mse"] >= 0.0
    assert m_later["distill/action_mse"] < m_first["distill/action_mse"]


class _StatefulPerceptiveQuadrupedStub:
    """Stub emitting multi-dimensional perceptive maps + proprio history + episodes."""

    def __init__(self, num_envs: int = 16) -> None:
        self.num_envs = num_envs
        self.num_actions = 6
        self.device = tp.device("cpu")
        self._step = 0

    def get_observations(self) -> dict[str, tp.Tensor]:
        return {
            "actor": tp.randn((self.num_envs, 12), dtype=tp.float32),
            "critic": tp.randn((self.num_envs, 18), dtype=tp.float32),
            "height_patches": tp.randn((self.num_envs, 4, 4, 5, 5), dtype=tp.float32),
        }

    def step(self, actions: tp.Tensor):
        self._step += 1
        rewards = tp.exp(-actions.square().mean(dim=-1))
        # Trigger mid-chunk resets on half the envs to exercise sequence BPTT masks
        dones = tp.zeros((self.num_envs,), dtype=tp.float32)
        if self._step % 3 == 0:
            dones[: self.num_envs // 2] = 1.0
        return self.get_observations(), rewards, dones, {"time_outs": tp.zeros_like(dones)}


class _MemoryCTSWrapper(AsymmetricActorCritic):
    """Minimal stateful wrapper verifying hidden-state reset & CTS aux hook."""

    def __init__(self, config: LocomotionPolicyGeometry, num_envs: int, hidden_dim: int = 8):
        super().__init__(config, device="cpu", dtype=tp.float32)
        self.hidden = tp.zeros((num_envs, hidden_dim), dtype=tp.float32)
        self.reset_calls = 0
        self.aux_head = tp.nn.Linear(4 * 4 * 5 * 5, 4)

    def get_hidden_state(self) -> tp.Tensor:
        return self.hidden.clone()

    def reset_hidden(self, dones: tp.Tensor) -> None:
        self.reset_calls += 1
        keep = (1.0 - dones.float()).unsqueeze(-1)
        self.hidden = self.hidden * keep


def test_perceptive_multi_obs_sequence_bptt_cts_and_aux_hook() -> None:
    env = _StatefulPerceptiveQuadrupedStub(num_envs=16)
    geom = LocomotionPolicyGeometry(
        actor_obs_dim=12,
        critic_obs_dim=18,
        action_dim=6,
        actor_hidden_dims=(32,),
        critic_hidden_dims=(32,),
    )
    policy = _MemoryCTSWrapper(geom, num_envs=16, hidden_dim=8)
    seen_shapes: list[tuple[int, ...]] = []
    seen_role_fractions: list[float] = []
    seen_mask_drops: list[bool] = []

    def _cts_aux_loss(mb: RolloutMiniBatch, pol: _MemoryCTSWrapper):
        patches = mb.obs_groups["height_patches"]  # [B_seq, L, 4, 4, 5, 5]
        seen_shapes.append(tuple(int(d) for d in patches.shape))
        assert mb.hidden_states is not None and mb.hidden_states.shape[-1] == 8
        assert mb.masks is not None
        seen_mask_drops.append(bool((mb.masks < 0.5).any().item()))
        assert mb.role_mask is not None
        seen_role_fractions.append(float(mb.role_mask.mean().item()))

        flat = patches.reshape(-1, 4 * 4 * 5 * 5)
        pred_h = pol.aux_head(flat)
        loss = pred_h.square().mean()
        return loss, {"cts/height_l1": float(loss.item())}

    trainer = LocomotionPPOTrainer(
        policy,
        env,
        LocomotionPPOConfig(
            num_steps_per_env=8,
            num_learning_epochs=2,
            num_mini_batches=2,
            student_env_ratio=0.25,  # 75% teacher / 25% student CTS split
            sequence_length=4,
            aux_loss_epochs=1,
        ),
        obs_shapes={"height_patches": (4, 4, 5, 5)},
        hidden_shape=(8,),
        aux_loss_fn=_cts_aux_loss,
    )
    metrics = trainer.step()
    assert policy.reset_calls == 8
    assert "locomotion/aux_loss" in metrics
    assert "cts/height_l1" in metrics
    assert all(s[1:] == (4, 4, 4, 5, 5) for s in seen_shapes)
    assert any(seen_mask_drops)
    # Across all mini-batches of 1 epoch, mean student ratio equals 0.25
    assert abs(sum(seen_role_fractions) / len(seen_role_fractions) - 0.25) < 1e-5


def test_shared_memory_vec_env_bridge_with_locomotion_ppo() -> None:
    """Real POSIX SharedMemory + loopback socket bridge across isolated simulator thread."""

    class _NumpySimWorker:
        def __init__(self, n: int = 16) -> None:
            self.n = n
            self.rng = np.random.default_rng(7)
            self.state = self.rng.standard_normal((n, 12)).astype(np.float32)

        def get_observations(self) -> dict[str, np.ndarray]:
            return {
                "actor": self.state,
                "critic": np.concatenate([self.state, np.zeros((self.n, 6), np.float32)], axis=1),
                "height_patches": np.zeros((self.n, 2, 3, 3), np.float32),
            }

        def step(self, actions: np.ndarray):
            rewards = np.exp(-np.mean(actions**2, axis=-1)).astype(np.float32)
            self.state = (0.9 * self.state + 0.1 * self.rng.standard_normal(self.state.shape)).astype(
                np.float32
            )
            dones = np.zeros((self.n,), dtype=np.float32)
            return self.get_observations(), rewards, dones, {"time_outs": np.zeros((self.n,), np.float32)}

    server = SharedMemoryVecEnvServer(
        _NumpySimWorker(16),
        num_envs=16,
        num_actions=6,
        obs_shapes={"actor": (12,), "critic": (18,), "height_patches": (2, 3, 3)},
    )
    t = threading.Thread(target=server.serve_once, daemon=True)
    t.start()
    try:
        with SharedMemoryVecEnvClient(server.address, device="cpu") as client:
            obs0 = client.get_observations()
            assert obs0["height_patches"].shape == (16, 2, 3, 3)

            policy = AsymmetricActorCritic(
                LocomotionPolicyGeometry(
                    actor_obs_dim=12,
                    critic_obs_dim=18,
                    action_dim=6,
                    actor_hidden_dims=(32,),
                    critic_hidden_dims=(32,),
                ),
                device="cpu",
                dtype=tp.float32,
            )
            trainer = LocomotionPPOTrainer(
                policy,
                client,
                LocomotionPPOConfig(num_steps_per_env=6, num_learning_epochs=2, num_mini_batches=2),
                obs_shapes={"height_patches": (2, 3, 3)},
            )
            metrics = trainer.step()
            assert metrics["rollout/mean_step_reward"] > 0.0
            assert "locomotion/surrogate_loss" in metrics
    finally:
        t.join(timeout=5.0)
        server.close()
