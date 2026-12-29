# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Embodied Action-Flow adapters for ``megarl_recipes.flow`` (Flow-GRPO & DiffNFT).

Connects ``mega_models.embodied.ActionFlowExpert`` (and
``UniversalVLAModel.action_expert``) directly to ``FlowTrajectoryRollout`` and
``FlowTrainer`` so VLA action experts reuse the exact same out-of-band
``FlowTrajectoryStore``, Rust wire contract, and Flow-GRPO / DiffNFT objectives
as Video-DiT and Talking Avatar models.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import tensorplay as tp

from megarl_recipes.dllm.algorithms.continuous.config import FlowConfig
from megarl_recipes.dllm.algorithms.continuous.types import (
    FlowStep,
    FlowTrajectoryRecord,
    FlowTrajectoryResult,
)

ContextProvider = Callable[[Sequence[int]], tuple[tp.Tensor, tp.Tensor]]


class ActionFlowGenerator:
    """Wrap an ``ActionFlowExpert`` as a ``FlowTrajectoryRollout`` generator.

    ``context_provider(prompt_ids)`` returns ``(proprio [1, D_state], prefix_ctx [1, N, D_ctx])``
    for each prompt/task ID, allowing batched SDE action-chunk rollout without
    leaking raw camera or proprio tensors onto the Rust control plane.
    """

    def __init__(
        self,
        action_expert: Any,
        context_provider: ContextProvider,
        *,
        num_steps: int | None = None,
        embodiment_idx_provider: Callable[[Sequence[int]], tp.Tensor | None] | None = None,
    ) -> None:
        self.action_expert = action_expert
        self.context_provider = context_provider
        self.num_steps = num_steps
        self.embodiment_idx_provider = embodiment_idx_provider

    def generate(
        self,
        prompts: Sequence[Sequence[int]],
        *,
        config: FlowConfig,
    ) -> FlowTrajectoryResult:
        trajectories: list[FlowTrajectoryRecord] = []
        steps_count = int(
            self.num_steps or self.action_expert.config.default_num_denoise_steps
        )
        for idx, prompt_ids in enumerate(prompts):
            proprio, prefix_ctx = self.context_provider(prompt_ids)
            emb_idx = (
                self.embodiment_idx_provider(prompt_ids)
                if self.embodiment_idx_provider is not None
                else None
            )
            sde = self.action_expert.sample_sde_trajectory(
                proprio,
                prefix_ctx,
                embodiment_idx=emb_idx,
                num_steps=steps_count,
                noise_level=config.noise_level,
            )
            assert sde.trajectory is not None and sde.step_logprobs is not None
            traj_rows = sde.trajectory[0].float().cpu().tolist()
            lp_rows = sde.step_logprobs[0].float().cpu().tolist()
            flow_steps = tuple(
                FlowStep(
                    timestep=float(sde.sigmas[i]),
                    next_timestep=float(sde.sigmas[i + 1]),
                    log_prob=float(lp_rows[i]),
                    keep=1,
                )
                for i in range(len(lp_rows))
            )
            record = FlowTrajectoryRecord(
                request_id=idx,
                latents=tuple(tuple(float(v) for v in row) for row in traj_rows),
                steps=flow_steps,
                reward=None,
                group_id=0,
            )
            trajectories.append(record)
        return FlowTrajectoryResult(trajectories=tuple(trajectories))


def make_action_flow_step_fn(
    *,
    horizon: int,
    padded_action_dim: int,
    proprio_fn: Callable[[int], tp.Tensor],
    prefix_context_fn: Callable[[int], tp.Tensor],
    embodiment_idx_fn: Callable[[int], tp.Tensor | None] | None = None,
) -> Callable[[Any, tp.Tensor, tp.Tensor], tp.Tensor]:
    """Build a ``FlowTrainer``-compatible ``model_step_fn`` for ``ActionFlowExpert``.

    Flattens/unflattens ``[B, H * D_act] <-> [B, H, D_act]`` transparently so
    ``FlowTrainer`` runs Flow-GRPO or DiffNFT directly over action chunks.
    """

    def _step(model: Any, latents: tp.Tensor, timesteps: tp.Tensor) -> tp.Tensor:
        bsz = int(latents.shape[0])
        chunks = latents.reshape(bsz, horizon, padded_action_dim)
        proprio = proprio_fn(bsz)
        prefix = prefix_context_fn(bsz)
        emb = embodiment_idx_fn(bsz) if embodiment_idx_fn is not None else None
        pred = model(
            chunks,
            timesteps,
            proprio=proprio,
            prefix_context=prefix,
            embodiment_idx=emb,
        )
        return pred.reshape(bsz, horizon * padded_action_dim)

    return _step


__all__ = [
    "ActionFlowGenerator",
    "ContextProvider",
    "make_action_flow_step_fn",
]
