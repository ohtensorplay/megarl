# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""System-0.5 GPU-vectorized Legged / Whole-Body Control (WBC) RL engine.

Inspired by ETH Zurich RSL-RL / Legged Gym / MuJoCo Playground / Unitree RL Gym,
and generalized for perceptive, memory-augmented, and concurrent teacher-student
(CTS / MoE-CTS / HIM / DreamWaQ / GRAFT) locomotion with zero simulator imports:

* :class:`VectorizedControlEnv`: contiguous tensor-batch environment boundary
  supporting arbitrary multi-dimensional observation groups (``"actor"``,
  ``"critic"``, ``"height_patches"``, ``"proprio_history"``, ``"student"``,
  ``"teacher"``) and ``extras["time_outs"]`` bootstrapping.
* :class:`OnPolicyRolloutStorage`: pre-allocated ``[T, N_envs, *shape]`` buffers
  for arbitrary multi-key observation groups, optional hidden states (GRU /
  Delta-Rule associative memory), CTS ``role_mask`` (teacher vs. student envs),
  timeout-bootstrapped GAE, and both flat and sequence-preserving mini-batch
  generators (for clean BPTT without shuffling time steps).
* :class:`LocomotionPPOTrainer`: asymmetric Actor-Critic clipped PPO with
  RSL-RL KL-adaptive learning-rate schedule (``desired_kl``), optional left-right
  symmetry augmentation, stateful ``policy.reset_hidden(dones)`` support,
  single-stage Concurrent Teacher-Student (CTS) role routing, and a pluggable
  post-PPO ``aux_loss_fn`` hook (latent reconstruction, MoE load balance,
  action imitation, or height supervision).
* :class:`StudentTeacherDistiller`: two-stage privileged-teacher to deployable-
  student DAgger distillation over the same :class:`VectorizedControlEnv`.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterator, Mapping
from typing import Any, Protocol

import tensorplay as tp
import tensorplay.nn as nn

SymmetryFn = Callable[
    [tp.Tensor, tp.Tensor, tp.Tensor],
    tuple[tp.Tensor, tp.Tensor, tp.Tensor],
]
"""``(actor_obs, critic_obs, actions) -> (aug_actor_obs, aug_critic_obs, aug_actions)``."""

AuxLossFn = Callable[
    ["RolloutMiniBatch", Any],
    tuple[tp.Tensor, Mapping[str, float]],
]
"""Post-PPO auxiliary loss hook ``(mini_batch, policy) -> (scalar_loss, metrics)``."""


def _clip_grad_norm_fast(params: list[Any], max_norm: float) -> None:
    """Fast L2 global gradient norm clipping over a cached parameter list."""
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return
    total_sq = grads[0].square().sum()
    for g in grads[1:]:
        total_sq = total_sq + g.square().sum()
    total_norm = float(total_sq.sqrt().item())
    if total_norm > max_norm:
        scale = max_norm / (total_norm + 1e-6)
        with tp.no_grad():
            for g in grads:
                g.mul_(scale)


class VectorizedControlEnv(Protocol):
    """Zero-copy contiguous-tensor vectorized control environment (RSL-RL VecEnv)."""

    num_envs: int
    num_actions: int
    device: Any

    def get_observations(self) -> Mapping[str, tp.Tensor]: ...

    def step(
        self, actions: tp.Tensor
    ) -> tuple[Mapping[str, tp.Tensor], tp.Tensor, tp.Tensor, Mapping[str, Any]]: ...


@dataclasses.dataclass(slots=True)
class RolloutMiniBatch:
    """One PPO / auxiliary / sequence mini-batch drawn from :class:`OnPolicyRolloutStorage`."""

    actor_obs: tp.Tensor
    critic_obs: tp.Tensor
    actions: tp.Tensor
    old_values: tp.Tensor
    advantages: tp.Tensor
    returns: tp.Tensor
    old_log_probs: tp.Tensor
    old_mu: tp.Tensor
    old_sigma: tp.Tensor
    obs_groups: dict[str, tp.Tensor] = dataclasses.field(default_factory=dict)
    hidden_states: tp.Tensor | None = None
    masks: tp.Tensor | None = None  # [B_seq, L] valid-step mask for sequence BPTT
    role_mask: tp.Tensor | None = None  # 1.0 = student env, 0.0 = teacher env (CTS)


class OnPolicyRolloutStorage:
    """Pre-allocated ``[T, N_envs, ...]`` rollout buffer supporting multi-obs, memory, and CTS."""

    def __init__(
        self,
        num_steps: int,
        num_envs: int,
        actor_obs_dim: int,
        critic_obs_dim: int,
        action_dim: int,
        *,
        obs_shapes: Mapping[str, tuple[int, ...]] | None = None,
        hidden_shape: tuple[int, ...] | None = None,
        device: Any = "cpu",
    ) -> None:
        self.num_steps = int(num_steps)
        self.num_envs = int(num_envs)
        self.device = tp.device(device)
        t, n = self.num_steps, self.num_envs

        self.actor_obs = tp.zeros((t, n, actor_obs_dim), dtype=tp.float32, device=self.device)
        self.critic_obs = tp.zeros((t, n, critic_obs_dim), dtype=tp.float32, device=self.device)
        self.actions = tp.zeros((t, n, action_dim), dtype=tp.float32, device=self.device)
        self.rewards = tp.zeros((t, n), dtype=tp.float32, device=self.device)
        self.dones = tp.zeros((t, n), dtype=tp.float32, device=self.device)
        self.values = tp.zeros((t, n), dtype=tp.float32, device=self.device)
        self.log_probs = tp.zeros((t, n), dtype=tp.float32, device=self.device)
        self.mu = tp.zeros((t, n, action_dim), dtype=tp.float32, device=self.device)
        self.sigma = tp.zeros((t, n, action_dim), dtype=tp.float32, device=self.device)
        self.returns = tp.zeros((t, n), dtype=tp.float32, device=self.device)
        self.advantages = tp.zeros((t, n), dtype=tp.float32, device=self.device)
        self.role_mask = tp.zeros((t, n), dtype=tp.float32, device=self.device)

        self.obs_groups: dict[str, tp.Tensor] = {}
        if obs_shapes is not None:
            for key, shape in obs_shapes.items():
                dims = tuple(int(d) for d in shape)
                self.obs_groups[str(key)] = tp.zeros(
                    (t, n, *dims), dtype=tp.float32, device=self.device
                )

        self.hidden_states: tp.Tensor | None = None
        if hidden_shape is not None:
            h_dims = tuple(int(d) for d in hidden_shape)
            self.hidden_states = tp.zeros(
                (t, n, *h_dims), dtype=tp.float32, device=self.device
            )

        self.step_idx = 0

    def clear(self) -> None:
        self.step_idx = 0

    @tp.no_grad()
    def add(
        self,
        *,
        actor_obs: tp.Tensor,
        critic_obs: tp.Tensor,
        actions: tp.Tensor,
        rewards: tp.Tensor,
        dones: tp.Tensor,
        values: tp.Tensor,
        log_probs: tp.Tensor,
        mu: tp.Tensor,
        sigma: tp.Tensor,
        time_outs: tp.Tensor | None = None,
        gamma: float = 0.99,
        obs_groups: Mapping[str, tp.Tensor] | None = None,
        hidden_state: tp.Tensor | None = None,
        role_mask: tp.Tensor | None = None,
    ) -> None:
        if self.step_idx >= self.num_steps:
            raise OverflowError("OnPolicyRolloutStorage capacity exceeded")
        s = self.step_idx
        self.actor_obs[s].copy_(actor_obs)
        self.critic_obs[s].copy_(critic_obs)
        self.actions[s].copy_(actions)
        if time_outs is not None:
            rew = rewards + float(gamma) * values * time_outs
            self.rewards[s].copy_(rew)
        else:
            self.rewards[s].copy_(rewards)
        self.dones[s].copy_(dones)
        self.values[s].copy_(values)
        self.log_probs[s].copy_(log_probs)
        self.mu[s].copy_(mu)
        self.sigma[s].copy_(sigma)
        if role_mask is not None:
            self.role_mask[s].copy_(role_mask)
        if obs_groups is not None:
            for key, buf in self.obs_groups.items():
                if key in obs_groups:
                    buf[s].copy_(obs_groups[key])
        if hidden_state is not None and self.hidden_states is not None:
            self.hidden_states[s].copy_(hidden_state)
        self.step_idx += 1

    @tp.no_grad()
    def compute_returns(
        self,
        last_values: tp.Tensor,
        *,
        gamma: float = 0.99,
        lam: float = 0.95,
        normalize_advantage: bool = True,
    ) -> None:
        non_terminal = 1.0 - self.dones
        next_vals = tp.empty_like(self.values)
        if self.num_steps > 1:
            next_vals[:-1].copy_(self.values[1:])
        next_vals[-1].copy_(last_values.detach().float())
        deltas = self.rewards + (gamma * non_terminal) * next_vals - self.values
        gl_nt = (gamma * lam) * non_terminal
        gae = tp.zeros((self.num_envs,), dtype=tp.float32, device=self.device)
        for step in reversed(range(self.num_steps)):
            gae = deltas[step] + gl_nt[step] * gae
            self.advantages[step].copy_(gae)
        self.returns.copy_(self.advantages + self.values)
        if normalize_advantage:
            adv = self.advantages
            mean = adv.mean()
            std = adv.std() + 1e-8
            adv.sub_(mean).div_(std)

    def mini_batch_generator(
        self,
        num_mini_batches: int,
        num_epochs: int,
        *,
        include_role_mask: bool = True,
    ) -> Iterator[RolloutMiniBatch]:
        """Flat randomized mini-batches for feed-forward (Markov) policies."""
        total = self.num_steps * self.num_envs
        mini_size = max(1, total // max(1, int(num_mini_batches)))

        flat_a = self.actor_obs.reshape(total, -1)
        flat_c = self.critic_obs.reshape(total, -1)
        flat_act = self.actions.reshape(total, -1)
        flat_val = self.values.reshape(total)
        flat_adv = self.advantages.reshape(total)
        flat_ret = self.returns.reshape(total)
        flat_lp = self.log_probs.reshape(total)
        flat_mu = self.mu.reshape(total, -1)
        flat_sig = self.sigma.reshape(total, -1)
        flat_role = self.role_mask.reshape(total) if include_role_mask else None
        flat_groups = {
            k: buf.reshape(total, *buf.shape[2:]) for k, buf in self.obs_groups.items()
        }
        flat_hidden = (
            self.hidden_states.reshape(total, *self.hidden_states.shape[2:])
            if self.hidden_states is not None
            else None
        )

        has_groups = bool(flat_groups)
        for _ in range(max(1, int(num_epochs))):
            perm = tp.randperm(total, device=self.device)
            p_a = flat_a.index_select(0, perm)
            p_c = flat_c.index_select(0, perm)
            p_act = flat_act.index_select(0, perm)
            p_val = flat_val.index_select(0, perm)
            p_adv = flat_adv.index_select(0, perm)
            p_ret = flat_ret.index_select(0, perm)
            p_lp = flat_lp.index_select(0, perm)
            p_mu = flat_mu.index_select(0, perm)
            p_sig = flat_sig.index_select(0, perm)
            p_groups = (
                {k: v.index_select(0, perm) for k, v in flat_groups.items()}
                if has_groups
                else None
            )
            p_hidden = None if flat_hidden is None else flat_hidden.index_select(0, perm)
            p_role = None if flat_role is None else flat_role.index_select(0, perm)
            for start in range(0, total, mini_size):
                stop = start + mini_size
                yield RolloutMiniBatch(
                    actor_obs=p_a[start:stop],
                    critic_obs=p_c[start:stop],
                    actions=p_act[start:stop],
                    old_values=p_val[start:stop],
                    advantages=p_adv[start:stop],
                    returns=p_ret[start:stop],
                    old_log_probs=p_lp[start:stop],
                    old_mu=p_mu[start:stop],
                    old_sigma=p_sig[start:stop],
                    obs_groups=(
                        {k: v[start:stop] for k, v in p_groups.items()}
                        if p_groups is not None
                        else {}
                    ),
                    hidden_states=(
                        None if p_hidden is None else p_hidden[start:stop]
                    ),
                    role_mask=(
                        None if p_role is None else p_role[start:stop]
                    ),
                )

    def sequence_mini_batch_generator(
        self,
        num_mini_batches: int,
        num_epochs: int,
        *,
        seq_len: int | None = None,
    ) -> Iterator[RolloutMiniBatch]:
        """Time-preserving ``[B_seq, L, ...]`` mini-batches for GRU / Delta-Rule memory BPTT.

        Never shuffles individual timesteps across a trajectory; builds a binary
        ``masks`` tensor of shape ``[B_seq, L]`` whose entries drop to 0 after the
        first terminal transition within each chunk so gradients never leak across
        episode resets. ``hidden_states`` holds the initial hidden state at ``t=0``
        of each chunk.
        """
        eff_len = self.num_steps if seq_len is None else max(1, min(int(seq_len), self.num_steps))
        num_chunks = self.num_steps // eff_len
        usable_t = num_chunks * eff_len

        def _chunk_time(tensor: tp.Tensor) -> tp.Tensor:
            # [T, N, ...] -> [num_chunks, eff_len, N, ...] -> [num_chunks * N, eff_len, ...]
            tail = tensor.shape[2:]
            trimmed = tensor[:usable_t].reshape(num_chunks, eff_len, self.num_envs, *tail)
            # swap axes 1 and 2 -> [num_chunks, N, eff_len, ...]
            perm_axes = [0, 2, 1, *range(3, 3 + len(tail))]
            return trimmed.permute(*perm_axes).reshape(num_chunks * self.num_envs, eff_len, *tail)

        seq_a = _chunk_time(self.actor_obs)
        seq_c = _chunk_time(self.critic_obs)
        seq_act = _chunk_time(self.actions)
        seq_val = _chunk_time(self.values)
        seq_adv = _chunk_time(self.advantages)
        seq_ret = _chunk_time(self.returns)
        seq_lp = _chunk_time(self.log_probs)
        seq_mu = _chunk_time(self.mu)
        seq_sig = _chunk_time(self.sigma)
        seq_dones = _chunk_time(self.dones)
        seq_role = _chunk_time(self.role_mask)
        seq_groups = {k: _chunk_time(buf) for k, buf in self.obs_groups.items()}
        seq_hidden = (
            _chunk_time(self.hidden_states)[:, 0] if self.hidden_states is not None else None
        )

        # Build episode-continuity mask [total_seqs, eff_len]: step 0 always valid;
        # step t valid iff no done occurred at any prior step < t in this chunk.
        total_seqs = num_chunks * self.num_envs
        masks = tp.ones((total_seqs, eff_len), dtype=tp.float32, device=self.device)
        if eff_len > 1:
            alive = tp.ones((total_seqs,), dtype=tp.float32, device=self.device)
            for t_idx in range(1, eff_len):
                alive = alive * (1.0 - seq_dones[:, t_idx - 1])
                masks[:, t_idx].copy_(alive)

        mini_seqs = max(1, total_seqs // max(1, int(num_mini_batches)))
        for _ in range(max(1, int(num_epochs))):
            perm = tp.randperm(total_seqs, device=self.device)
            for start in range(0, total_seqs, mini_seqs):
                idx = perm[start : start + mini_seqs]
                yield RolloutMiniBatch(
                    actor_obs=seq_a.index_select(0, idx),
                    critic_obs=seq_c.index_select(0, idx),
                    actions=seq_act.index_select(0, idx),
                    old_values=seq_val.index_select(0, idx),
                    advantages=seq_adv.index_select(0, idx),
                    returns=seq_ret.index_select(0, idx),
                    old_log_probs=seq_lp.index_select(0, idx),
                    old_mu=seq_mu.index_select(0, idx),
                    old_sigma=seq_sig.index_select(0, idx),
                    obs_groups={k: v.index_select(0, idx) for k, v in seq_groups.items()},
                    hidden_states=(
                        None if seq_hidden is None else seq_hidden.index_select(0, idx)
                    ),
                    masks=masks.index_select(0, idx),
                    role_mask=seq_role.index_select(0, idx),
                )


@dataclasses.dataclass(frozen=True, slots=True)
class LocomotionPPOConfig:
    """Hyperparameters for RSL-RL / CTS / Perceptive Locomotion & WBC PPO."""

    num_steps_per_env: int = 24
    num_learning_epochs: int = 5
    num_mini_batches: int = 4
    gamma: float = 0.99
    lam: float = 0.95
    clip_param: float = 0.2
    value_loss_coef: float = 1.0
    entropy_coef: float = 0.01
    use_clipped_value_loss: bool = True
    learning_rate: float = 1e-3
    min_learning_rate: float = 1e-5
    max_learning_rate: float = 1e-2
    desired_kl: float | None = 0.01
    max_grad_norm: float = 1.0
    normalize_advantage: bool = True
    actor_obs_key: str = "actor"
    critic_obs_key: str = "critic"
    # Concurrent Teacher-Student (CTS): fraction of envs acting as students (0.0 disables)
    student_env_ratio: float = 0.0
    # Sequence length for stateful/memory policies (None -> flat Markov mini-batches)
    sequence_length: int | None = None
    # Number of post-PPO epochs over the same mini-batches when aux_loss_fn is provided
    aux_loss_epochs: int = 1


class LocomotionPPOTrainer:
    """GPU-vectorized Asymmetric Actor-Critic PPO trainer for 50–500 Hz locomotion & WBC.

    Supports:
    * Standard asymmetric Actor-Critic PPO + RSL-RL KL-adaptive LR
    * Multi-dimensional observation groups (``obs_shapes``) for perceptive control
    * Stateful / memory policies (``hidden_shape``, ``policy.reset_hidden(dones)``,
      and sequence-preserving mini-batches when ``config.sequence_length`` is set)
    * Single-stage Concurrent Teacher-Student (CTS) via ``student_env_ratio`` and
      pluggable post-PPO ``aux_loss_fn`` (latent reconstruction, MoE load balance,
      action imitation, or height supervision).
    """

    def __init__(
        self,
        policy: Any,
        env: VectorizedControlEnv,
        config: LocomotionPPOConfig | None = None,
        *,
        symmetry_fn: SymmetryFn | None = None,
        obs_shapes: Mapping[str, tuple[int, ...]] | None = None,
        hidden_shape: tuple[int, ...] | None = None,
        aux_loss_fn: AuxLossFn | None = None,
        aux_optimizer: Any | None = None,
    ) -> None:
        self.policy = policy
        self.env = env
        self.config = config or LocomotionPPOConfig()
        self.symmetry_fn = symmetry_fn
        self.aux_loss_fn = aux_loss_fn
        self.learning_rate = float(self.config.learning_rate)
        self.optimizer = tp.optim.AdamW(self.policy.parameters(), lr=self.learning_rate)
        self.aux_optimizer = aux_optimizer if aux_optimizer is not None else self.optimizer

        # Deterministic CTS role assignment: last floor(ratio * N) envs act as students
        num_students = int(round(env.num_envs * max(0.0, min(1.0, self.config.student_env_ratio))))
        role_list = [0.0] * (env.num_envs - num_students) + [1.0] * num_students
        self.role_mask = tp.tensor(role_list, dtype=tp.float32, device=policy.device)

        self.storage = OnPolicyRolloutStorage(
            self.config.num_steps_per_env,
            env.num_envs,
            policy.config.actor_obs_dim,
            policy.config.effective_critic_obs_dim,
            policy.config.action_dim,
            obs_shapes=obs_shapes,
            hidden_shape=hidden_shape,
            device=policy.device,
        )
        self._obs_cache: Mapping[str, tp.Tensor] | None = None
        self._params = list(self.policy.parameters())
        self._has_get_hidden = hasattr(self.policy, "get_hidden_state")
        self._has_act_with_groups = hasattr(self.policy, "act_with_groups")
        self._has_reset_hidden = hasattr(self.policy, "reset_hidden")
        self._use_role_mask = num_students > 0
        self.iteration = 0

    def _split_obs(self, obs_dict: Mapping[str, tp.Tensor]) -> tuple[tp.Tensor, tp.Tensor]:
        actor_obs = obs_dict[self.config.actor_obs_key]
        critic_obs = obs_dict.get(self.config.critic_obs_key, actor_obs)
        return actor_obs, critic_obs

    def collect_rollouts(self) -> dict[str, float]:
        """Run ``num_steps_per_env`` vectorized control steps across all ``num_envs``."""
        cfg = self.config
        if self._obs_cache is None:
            self._obs_cache = self.env.get_observations()
        self.storage.clear()
        reward_acc: tp.Tensor | None = None

        with tp.no_grad():
            for _ in range(cfg.num_steps_per_env):
                actor_obs, critic_obs = self._split_obs(self._obs_cache)
                self.policy.update_normalization(actor_obs, critic_obs)
                cur_hidden = (
                    self.policy.get_hidden_state() if self._has_get_hidden else None
                )
                if self._has_act_with_groups:
                    actions, log_probs, mu, sigma = self.policy.act_with_groups(
                        self._obs_cache, role_mask=self.role_mask
                    )
                else:
                    actions, log_probs, mu, sigma = self.policy.act(actor_obs)
                values = self.policy.evaluate_value(critic_obs)
                next_obs, rewards, dones, extras = self.env.step(actions)
                time_outs = extras.get("time_outs") if isinstance(extras, Mapping) else None
                self.storage.add(
                    actor_obs=actor_obs,
                    critic_obs=critic_obs,
                    actions=actions,
                    rewards=rewards,
                    dones=dones,
                    values=values,
                    log_probs=log_probs,
                    mu=mu,
                    sigma=sigma,
                    time_outs=time_outs,
                    gamma=cfg.gamma,
                    obs_groups=self._obs_cache if self.storage.obs_groups else None,
                    hidden_state=cur_hidden,
                    role_mask=self.role_mask if self._use_role_mask else None,
                )
                if self._has_reset_hidden:
                    self.policy.reset_hidden(dones)
                reward_acc = rewards if reward_acc is None else (reward_acc + rewards)
                self._obs_cache = next_obs

            _, last_critic = self._split_obs(self._obs_cache)
            last_values = self.policy.evaluate_value(last_critic)
            self.storage.compute_returns(
                last_values,
                gamma=cfg.gamma,
                lam=cfg.lam,
                normalize_advantage=cfg.normalize_advantage,
            )

        mean_rew = (
            float(reward_acc.mean().item()) / max(1, cfg.num_steps_per_env)
            if reward_acc is not None
            else 0.0
        )
        return {"rollout/mean_step_reward": mean_rew}

    def _maybe_adapt_lr(self, mean_kl: float) -> None:
        cfg = self.config
        if cfg.desired_kl is None or cfg.desired_kl <= 0.0:
            return
        if mean_kl > cfg.desired_kl * 2.0:
            self.learning_rate = max(cfg.min_learning_rate, self.learning_rate / 1.5)
        elif mean_kl < cfg.desired_kl * 0.5 and mean_kl > 0.0:
            self.learning_rate = min(cfg.max_learning_rate, self.learning_rate * 1.5)
        for group in self.optimizer.param_groups:
            group["lr"] = self.learning_rate

    def _iter_batches(self, num_epochs: int) -> Iterator[RolloutMiniBatch]:
        cfg = self.config
        if cfg.sequence_length is not None:
            return self.storage.sequence_mini_batch_generator(
                cfg.num_mini_batches, num_epochs, seq_len=cfg.sequence_length
            )
        return self.storage.mini_batch_generator(
            cfg.num_mini_batches,
            num_epochs,
            include_role_mask=self._use_role_mask or self.aux_loss_fn is not None,
        )

    def update(self) -> dict[str, float]:
        """Run PPO epochs (+ optional symmetry, sequence masking, and post-PPO aux step)."""
        cfg = self.config
        surrogate_sum = 0.0
        value_sum = 0.0
        entropy_sum = 0.0
        kl_sum = 0.0
        updates = 0

        for mb in self._iter_batches(cfg.num_learning_epochs):
            is_seq = mb.masks is not None
            actor_obs = mb.actor_obs
            critic_obs = mb.critic_obs
            actions = mb.actions
            old_lp = mb.old_log_probs
            old_val = mb.old_values
            adv = mb.advantages
            ret = mb.returns
            old_mu = mb.old_mu
            old_sig = mb.old_sigma
            mask = mb.masks

            if self.symmetry_fn is not None and not is_seq:
                sym_a, sym_c, sym_act = self.symmetry_fn(actor_obs, critic_obs, actions)
                actor_obs = tp.cat((actor_obs, sym_a), dim=0)
                critic_obs = tp.cat((critic_obs, sym_c), dim=0)
                actions = tp.cat((actions, sym_act), dim=0)
                old_lp = tp.cat((old_lp, old_lp), dim=0)
                old_val = tp.cat((old_val, old_val), dim=0)
                adv = tp.cat((adv, adv), dim=0)
                ret = tp.cat((ret, ret), dim=0)
                old_mu = tp.cat((old_mu, old_mu), dim=0)
                old_sig = tp.cat((old_sig, old_sig), dim=0)

            if is_seq:
                if hasattr(self.policy, "evaluate_sequence"):
                    new_lp, entropy, values, mu, sigma = self.policy.evaluate_sequence(mb)
                else:
                    bsz, seq_l = int(actor_obs.shape[0]), int(actor_obs.shape[1])
                    new_lp, entropy, values, mu, sigma = self.policy.evaluate_actions(
                        actor_obs.reshape(bsz * seq_l, -1),
                        critic_obs.reshape(bsz * seq_l, -1),
                        actions.reshape(bsz * seq_l, -1),
                    )
                    new_lp = new_lp.reshape(bsz, seq_l)
                    entropy = entropy.reshape(bsz, seq_l)
                    values = values.reshape(bsz, seq_l)
                    mu = mu.reshape(bsz, seq_l, -1)
                    sigma = sigma.reshape(bsz, seq_l, -1)
            else:
                new_lp, entropy, values, mu, sigma = self.policy.evaluate_actions(
                    actor_obs, critic_obs, actions
                )

            with tp.no_grad():
                if self.symmetry_fn is not None and not is_seq:
                    n_orig = int(mb.old_mu.shape[0])
                    mu0, sig0 = mu[:n_orig], sigma[:n_orig]
                    old_m0, old_s0 = old_mu[:n_orig], old_sig[:n_orig]
                else:
                    mu0, sig0 = mu, sigma
                    old_m0, old_s0 = old_mu, old_sig
                sig0_sq = sig0.square()
                kl_per_dim = (
                    (sig0 / (old_s0 + 1e-5)).log()
                    + (old_s0.square() + (old_m0 - mu0).square()) / (2.0 * sig0_sq)
                    - 0.5
                )
                kl_elems = kl_per_dim.sum(dim=-1)
                if mask is not None:
                    mean_kl = float(
                        ((kl_elems * mask).sum() / mask.sum().clamp_min(1.0)).item()
                    )
                else:
                    mean_kl = float(kl_elems.mean().item())
            self._maybe_adapt_lr(mean_kl)

            ratio = (new_lp - old_lp).exp()
            surr1 = -adv * ratio
            surr2 = -adv * ratio.clamp(1.0 - cfg.clip_param, 1.0 + cfg.clip_param)
            surr_elem = tp.maximum(surr1, surr2)

            if cfg.use_clipped_value_loss:
                val_clipped = old_val + (values - old_val).clamp(-cfg.clip_param, cfg.clip_param)
                val_elem = tp.maximum((values - ret).square(), (val_clipped - ret).square())
            else:
                val_elem = (values - ret).square()

            if mask is not None:
                denom_m = mask.sum().clamp_min(1.0)
                surrogate_loss = (surr_elem * mask).sum() / denom_m
                val_loss = (val_elem * mask).sum() / denom_m
                entropy_mean = (entropy * mask).sum() / denom_m
            else:
                surrogate_loss = surr_elem.mean()
                val_loss = val_elem.mean()
                entropy_mean = entropy.mean()

            loss = (
                surrogate_loss
                + cfg.value_loss_coef * val_loss
                - cfg.entropy_coef * entropy_mean
            )

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.max_grad_norm > 0.0:
                _clip_grad_norm_fast(self._params, cfg.max_grad_norm)
            self.optimizer.step()

            surrogate_sum += float(surrogate_loss.item())
            value_sum += float(val_loss.item())
            entropy_sum += float(entropy_mean.item())
            kl_sum += mean_kl
            updates += 1

        metrics: dict[str, float] = {
            "locomotion/surrogate_loss": surrogate_sum / max(1, updates),
            "locomotion/value_loss": value_sum / max(1, updates),
            "locomotion/entropy": entropy_sum / max(1, updates),
            "locomotion/mean_kl": kl_sum / max(1, updates),
            "locomotion/learning_rate": self.learning_rate,
        }

        # Optional post-PPO auxiliary / CTS student step over the same rollout storage
        if self.aux_loss_fn is not None and cfg.aux_loss_epochs > 0:
            aux_totals: dict[str, float] = {}
            aux_steps = 0
            for mb in self._iter_batches(cfg.aux_loss_epochs):
                aux_loss, aux_diag = self.aux_loss_fn(mb, self.policy)
                self.aux_optimizer.zero_grad(set_to_none=True)
                aux_loss.backward()
                if cfg.max_grad_norm > 0.0:
                    nn.utils.clip_grad_norm_(self.policy.parameters(), cfg.max_grad_norm)
                self.aux_optimizer.step()
                aux_totals["locomotion/aux_loss"] = (
                    aux_totals.get("locomotion/aux_loss", 0.0) + float(aux_loss.item())
                )
                for k, v in aux_diag.items():
                    aux_totals[str(k)] = aux_totals.get(str(k), 0.0) + float(v)
                aux_steps += 1
            if aux_steps > 0:
                for k, v in aux_totals.items():
                    metrics[k] = v / aux_steps

        self.iteration += 1
        return metrics

    def step(self) -> dict[str, float]:
        """Run one complete vectorized collect + PPO (+ optional CTS/aux) iteration."""
        metrics = self.collect_rollouts()
        metrics.update(self.update())
        return metrics


class StudentTeacherDistiller:
    """Privileged Teacher -> Deployable Student DAgger distillation (RSL-RL / RMA style)."""

    def __init__(
        self,
        student: Any,
        teacher: Any,
        env: VectorizedControlEnv,
        *,
        learning_rate: float = 1e-3,
        max_grad_norm: float = 1.0,
        student_obs_key: str = "student",
        teacher_obs_key: str = "teacher",
    ) -> None:
        self.student = student
        self.teacher = teacher
        self.env = env
        self.max_grad_norm = float(max_grad_norm)
        self.student_obs_key = student_obs_key
        self.teacher_obs_key = teacher_obs_key
        self.optimizer = tp.optim.AdamW(self.student.parameters(), lr=float(learning_rate))
        self._obs_cache: Mapping[str, tp.Tensor] | None = None

    def distill_step(self, *, num_steps: int = 16) -> dict[str, float]:
        """Roll out the student policy online while matching frozen privileged teacher actions."""
        if self._obs_cache is None:
            self._obs_cache = self.env.get_observations()
        losses: list[float] = []
        for _ in range(max(1, int(num_steps))):
            s_obs = self._obs_cache[self.student_obs_key]
            t_obs = self._obs_cache[self.teacher_obs_key]
            self.student.update_normalization(s_obs)
            with tp.no_grad():
                target_actions = self.teacher.act_inference(t_obs).detach()
            pred_actions = self.student.actor_mean(s_obs)
            loss = (pred_actions - target_actions).square().mean()

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if self.max_grad_norm > 0.0:
                nn.utils.clip_grad_norm_(self.student.parameters(), self.max_grad_norm)
            self.optimizer.step()
            losses.append(float(loss.item()))

            with tp.no_grad():
                next_obs, _, _, _ = self.env.step(pred_actions.detach())
                self._obs_cache = next_obs
        return {"distill/action_mse": sum(losses) / max(1, len(losses))}


__all__ = [
    "AuxLossFn",
    "LocomotionPPOConfig",
    "LocomotionPPOTrainer",
    "OnPolicyRolloutStorage",
    "RolloutMiniBatch",
    "StudentTeacherDistiller",
    "SymmetryFn",
    "VectorizedControlEnv",
]
