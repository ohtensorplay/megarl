# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Deterministic rollout collection & on-policy diffusion distillation for ``megarl_recipes.flow``.

Complements stochastic Flow-GRPO / DiffNFT with exposure-bias mitigation and
on-policy trajectory distillation over deterministic DDIM / Flow-Matching ODE
rollouts (e.g. SurvAD Stage B, DREAM, Input Perturbation, and student-teacher
diffusion distillation).

Reuses the SSOT scheduler ``rollout(..., return_traj=True)`` so collected
on-policy states match evaluation-time reverse trajectories bit-for-bit.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import tensorplay as tp
import tensorplay.nn.functional as F

VALID_STATE_POLICIES = ("on", "off", "mix", "ip", "dream", "bc")
VALID_TARGET_MODES = ("gt", "teacher", "teacher_noref", "teacher_randref")


@dataclass(frozen=True, slots=True)
class DistillConfig:
    """Configuration for deterministic diffusion rollout collection & distillation."""

    state_policy: str = "on"  # "on" | "off" | "mix" | "ip" | "dream" | "bc"
    target_mode: str = "gt"  # "gt" | "teacher" | "teacher_noref" | "teacher_randref"
    t_start: int = 250
    num_steps: int = 5
    mix_beta: float = 0.5
    states_per_sample: str = "all"  # "all" | "one"
    ip_gamma: float = 0.1
    dream_lambda: str | float = "sqrt"  # "sqrt" -> sqrt(1 - ab_t), or numeric constant
    chunk_size: int = 64
    lambda_sup: float = 1.0
    sampler: str = "ddim"
    eps_scale: float = 1.0

    def validate(self) -> None:
        if self.state_policy not in VALID_STATE_POLICIES:
            raise ValueError(
                f"unsupported state_policy {self.state_policy!r}; expected one of {VALID_STATE_POLICIES}"
            )
        if self.target_mode not in VALID_TARGET_MODES:
            raise ValueError(
                f"unsupported target_mode {self.target_mode!r}; expected one of {VALID_TARGET_MODES}"
            )
        if self.t_start <= 0 or self.num_steps <= 0:
            raise ValueError("t_start and num_steps must be positive")
        if not 0.0 <= self.mix_beta <= 1.0:
            raise ValueError("mix_beta must be in [0, 1]")
        if self.states_per_sample not in ("all", "one"):
            raise ValueError("states_per_sample must be 'all' or 'one'")
        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if self.ip_gamma < 0.0:
            raise ValueError("ip_gamma must be non-negative")
        if self.lambda_sup < 0.0:
            raise ValueError("lambda_sup must be non-negative")


@dataclass(slots=True)
class DistillStateBatch:
    """Flattened rollout states paired with distillation targets."""

    x_t: tp.Tensor  # [N, ...]
    t: tp.Tensor  # [N] long
    target: tp.Tensor  # [N, ...]
    sample_idx: tp.Tensor  # [N] long mapping back to [0..B-1]
    step_idx: tp.Tensor  # [N] long mapping back to [0..K-1]
    on_policy_frac: float = 1.0

    @property
    def num_states(self) -> int:
        return int(self.x_t.shape[0])


class DeterministicRolloutCollector:
    """Collect on-policy / mixed / perturbed reverse states from an SSOT diffusion scheduler."""

    def __init__(self, scheduler: Any, config: DistillConfig | None = None) -> None:
        self.scheduler = scheduler
        self.config = config or DistillConfig()
        self.config.validate()

    def _dream_weight(self, t_val: int, device: Any) -> tp.Tensor:
        if isinstance(self.config.dream_lambda, (int, float)):
            return tp.tensor(float(self.config.dream_lambda), device=device, dtype=tp.float32)
        ab_t = self.scheduler.ab[t_val].to(device=device, dtype=tp.float32)
        return (1.0 - ab_t).clamp_min(0.0).sqrt()

    @tp.no_grad()
    def collect(
        self,
        *,
        student_fn: Callable[[tp.Tensor, tp.Tensor], tp.Tensor],
        z_in: tp.Tensor,
        z_gt: tp.Tensor,
        teacher_fn: Callable[[tp.Tensor, tp.Tensor, tp.Tensor | None], tp.Tensor] | None = None,
        z_ref: tp.Tensor | None = None,
        noise: tp.Tensor | None = None,
        generator: Any | None = None,
    ) -> DistillStateBatch:
        """Run frozen rollout from ``z_in`` and pair visited states with ``target_mode`` targets."""

        cfg = self.config
        dev = z_in.device
        bsz = int(z_in.shape[0])
        eps0 = (
            noise
            if noise is not None
            else tp.randn(z_in.shape, device=dev, dtype=z_in.dtype, generator=generator)
        )
        t0 = tp.full((bsz,), cfg.t_start, device=dev, dtype=tp.long)
        x_start = self.scheduler.q_sample(z_in, t0, eps0)

        # Collect on-policy student trajectory via the SSOT scheduler.rollout
        _, traj = self.scheduler.rollout(
            student_fn,
            x_start,
            cfg.t_start,
            cfg.num_steps,
            return_traj=True,
            sampler=cfg.sampler,
            eps_scale=cfg.eps_scale,
            noise0=eps0,
        )

        # Optionally compute mix mask per sample
        if cfg.state_policy == "mix":
            use_on = tp.rand((bsz,), device=dev, generator=generator) < cfg.mix_beta
            on_frac = float(use_on.float().mean().item())
        elif cfg.state_policy in ("on", "bc"):
            use_on = tp.ones((bsz,), device=dev, dtype=tp.bool)
            on_frac = 1.0
        else:
            use_on = tp.zeros((bsz,), device=dev, dtype=tp.bool)
            on_frac = 0.0

        # Optionally choose 1 step per sample vs all K steps
        num_k = len(traj)
        if cfg.states_per_sample == "one":
            chosen_k = tp.randint(0, num_k, (bsz,), device=dev, generator=generator)
        else:
            chosen_k = None

        xs: list[tp.Tensor] = []
        ts: list[tp.Tensor] = []
        targets: list[tp.Tensor] = []
        s_idxs: list[tp.Tensor] = []
        k_idxs: list[tp.Tensor] = []

        for k, entry in enumerate(traj):
            t_val = int(entry["t"])
            t_vec = tp.full((bsz,), t_val, device=dev, dtype=tp.long)
            x_on = entry["x_t"].float()
            x0_student = entry["x0_hat"].float()

            # Build state according to state_policy
            if cfg.state_policy in ("on", "bc"):
                x_state = x_on
            elif cfg.state_policy == "off":
                eps_off = tp.randn(z_in.shape, device=dev, dtype=tp.float32, generator=generator)
                x_state = self.scheduler.q_sample(z_in.float(), t_vec, eps_off)
            elif cfg.state_policy == "mix":
                eps_off = tp.randn(z_in.shape, device=dev, dtype=tp.float32, generator=generator)
                x_off = self.scheduler.q_sample(z_in.float(), t_vec, eps_off)
                mask = use_on.view(bsz, *([1] * (z_in.ndim - 1)))
                x_state = tp.where(mask, x_on, x_off)
            elif cfg.state_policy == "ip":
                xi = tp.randn(z_in.shape, device=dev, dtype=tp.float32, generator=generator)
                eps_ip = eps0.float() + cfg.ip_gamma * xi
                x_state = self.scheduler.q_sample(z_in.float(), t_vec, eps_ip)
            elif cfg.state_policy == "dream":
                # DREAM: rectify training state along student prediction error
                lam = self._dream_weight(t_val, dev)
                delta = (z_gt.float() - x0_student) * lam
                eps_d = tp.randn(z_in.shape, device=dev, dtype=tp.float32, generator=generator)
                x_state = self.scheduler.q_sample(z_in.float() - delta, t_vec, eps_d)
            else:  # pragma: no cover - guarded by validate()
                raise ValueError(cfg.state_policy)

            # Build target according to target_mode
            if cfg.target_mode == "gt":
                tgt = z_gt.float()
            else:
                if teacher_fn is None:
                    raise ValueError(
                        f"target_mode={cfg.target_mode!r} requires a teacher_fn callback"
                    )
                if cfg.target_mode == "teacher":
                    ref_in = z_ref
                elif cfg.target_mode == "teacher_noref":
                    ref_in = None
                else:
                    # teacher_randref: permute references across batch
                    if z_ref is None:
                        ref_in = None
                    else:
                        perm = tp.randperm(bsz, device=dev, generator=generator)
                        ref_in = z_ref[perm]
                tgt = teacher_fn(x_state, t_vec, ref_in).float()

            if chosen_k is not None:
                keep = chosen_k == k
                if not bool(keep.any().item()):
                    continue
                idx = tp.nonzero(keep).flatten()
                xs.append(x_state[idx])
                ts.append(t_vec[idx])
                targets.append(tgt[idx])
                s_idxs.append(idx)
                k_idxs.append(tp.full((int(idx.shape[0]),), k, device=dev, dtype=tp.long))
            else:
                xs.append(x_state)
                ts.append(t_vec)
                targets.append(tgt)
                s_idxs.append(tp.arange(bsz, device=dev, dtype=tp.long))
                k_idxs.append(tp.full((bsz,), k, device=dev, dtype=tp.long))

        return DistillStateBatch(
            x_t=tp.cat(xs, dim=0),
            t=tp.cat(ts, dim=0),
            target=tp.cat(targets, dim=0),
            sample_idx=tp.cat(s_idxs, dim=0),
            step_idx=tp.cat(k_idxs, dim=0),
            on_policy_frac=on_frac,
        )


def trajectory_distill_loss(
    pred: tp.Tensor,
    target: tp.Tensor,
) -> tuple[tp.Tensor, dict[str, tp.Tensor]]:
    """Per-state MSE distillation loss compatible with ``megaTrain.BaseTrainer``."""

    reduce_dims = tuple(range(1, pred.ndim))
    per = F.mse_loss(pred.float(), target.float(), reduction="none").mean(reduce_dims)
    loss = per.mean()
    return loss, {"loss_distill": loss.detach(), "distill_max": per.max().detach()}


def chunked_distill_backward(
    model_fn: Callable[[tp.Tensor, tp.Tensor], tp.Tensor],
    states: DistillStateBatch,
    *,
    chunk_size: int = 64,
    loss_scale: float = 1.0,
    amp_dtype: Any | None = None,
) -> tuple[float, dict[str, float]]:
    """Backpropagate distillation MSE over ``states`` in bounded-memory chunks.

    Exact equivalence to full-batch MSE backward over ``N = B * K`` rollout
    states while capping peak activation memory to ``chunk_size``.
    """

    total = states.num_states
    if total == 0:
        return 0.0, {"loss_distill": 0.0, "num_states": 0.0}
    dev_type = "cuda" if str(states.x_t.device).startswith("cuda") else "cpu"
    use_amp = amp_dtype is not None and dev_type == "cuda"
    loss_accum = 0.0
    for start in range(0, total, chunk_size):
        stop = min(start + chunk_size, total)
        weight = float(stop - start) / float(total)
        with tp.autocast(dev_type, dtype=amp_dtype, enabled=use_amp):
            pred = model_fn(states.x_t[start:stop], states.t[start:stop])
        chunk_loss, _ = trajectory_distill_loss(pred, states.target[start:stop])
        (chunk_loss * (weight * loss_scale)).backward()
        loss_accum += float(chunk_loss.detach().item()) * weight
    return loss_accum, {
        "loss_distill": loss_accum,
        "num_states": float(total),
        "on_policy_frac": states.on_policy_frac,
    }


__all__ = [
    "DeterministicRolloutCollector",
    "DistillConfig",
    "DistillStateBatch",
    "VALID_STATE_POLICIES",
    "VALID_TARGET_MODES",
    "chunked_distill_backward",
    "trajectory_distill_loss",
]
