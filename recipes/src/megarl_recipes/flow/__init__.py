# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""First-class cross-modal Continuous Flow-Matching RL package for megaRL.

Promotes ``megarl.dllm.algorithms.continuous`` (Flow-GRPO & DiffNFT) to a
modality-agnostic top-level package shared across:
* Image / Video DiT and Talking Avatar generators
* VLA Action Experts (:class:`ActionFlowGenerator`, :func:`make_action_flow_step_fn`)
* World Models

Bulk continuous latents/action chunks stay in the out-of-band
:class:`FlowTrajectoryStore`; only lightweight metadata + integer handles cross
the Rust control plane.
"""

from __future__ import annotations

from megarl_recipes.dllm.algorithms.continuous import (
    AsyncFlowController,
    FlowBatch,
    FlowConfig,
    FlowController,
    FlowStep,
    FlowTensorBatch,
    FlowTrajectoryRecord,
    FlowTrajectoryResult,
    FlowTrajectoryRollout,
    FlowTrajectoryStore,
    FlowTrainer,
    collate_flow,
    decode_flow_trajectory,
    diffnft_loss,
    encode_flow_trajectory,
    flow_grpo_loss,
    flow_step_logprob,
    flow_step_stats,
    make_flow_packer,
)
from .distill import (
    VALID_STATE_POLICIES,
    VALID_TARGET_MODES,
    DeterministicRolloutCollector,
    DistillConfig,
    DistillStateBatch,
    chunked_distill_backward,
    trajectory_distill_loss,
)
from .embodied import ActionFlowGenerator, ContextProvider, make_action_flow_step_fn

__all__ = [
    "ActionFlowGenerator",
    "AsyncFlowController",
    "ContextProvider",
    "DeterministicRolloutCollector",
    "DistillConfig",
    "DistillStateBatch",
    "FlowBatch",
    "FlowConfig",
    "FlowController",
    "FlowStep",
    "FlowTensorBatch",
    "FlowTrajectoryRecord",
    "FlowTrajectoryResult",
    "FlowTrajectoryRollout",
    "FlowTrajectoryStore",
    "FlowTrainer",
    "VALID_STATE_POLICIES",
    "VALID_TARGET_MODES",
    "chunked_distill_backward",
    "collate_flow",
    "decode_flow_trajectory",
    "diffnft_loss",
    "encode_flow_trajectory",
    "flow_grpo_loss",
    "flow_step_logprob",
    "flow_step_stats",
    "make_action_flow_step_fn",
    "make_flow_packer",
    "trajectory_distill_loss",
]
