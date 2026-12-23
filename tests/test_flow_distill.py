# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for deterministic diffusion rollout collection & chunked distillation in megarl.flow."""

from __future__ import annotations

import pytest
import tensorplay as tp

from megainfer.contracts.diffusion import DiffusionSchedulerSpec, UNet2DGeometry
from megainfer.contracts.diffusion_modules import UnifiedDiffusionScheduler, UniversalUNet2D
from megarl.flow import (
    VALID_STATE_POLICIES,
    VALID_TARGET_MODES,
    DeterministicRolloutCollector,
    DistillConfig,
    chunked_distill_backward,
    trajectory_distill_loss,
)


def _tiny_unet() -> UniversalUNet2D:
    return UniversalUNet2D(
        UNet2DGeometry(
            sample_size=8,
            in_channels=8,
            out_channels=4,
            layers_per_block=1,
            block_out_channels=(16, 32),
            down_block_types=("DownBlock2D", "AttnDownBlock2D"),
            up_block_types=("AttnUpBlock2D", "UpBlock2D"),
            attention_head_dim=8,
            norm_num_groups=8,
        )
    )


def test_distill_config_validation() -> None:
    DistillConfig().validate()
    with pytest.raises(ValueError):
        DistillConfig(state_policy="invalid").validate()
    with pytest.raises(ValueError):
        DistillConfig(target_mode="invalid").validate()
    with pytest.raises(ValueError):
        DistillConfig(mix_beta=1.5).validate()


@pytest.mark.parametrize("state_policy", VALID_STATE_POLICIES)
def test_collector_all_state_policies(state_policy: str) -> None:
    sched = UnifiedDiffusionScheduler(DiffusionSchedulerSpec(num_train_timesteps=100))
    model = _tiny_unet().eval()
    collector = DeterministicRolloutCollector(
        sched,
        DistillConfig(
            state_policy=state_policy,
            target_mode="gt",
            t_start=40,
            num_steps=4,
            states_per_sample="all",
        ),
    )
    z_in = tp.randn(3, 4, 8, 8)
    z_gt = tp.randn(3, 4, 8, 8)
    states = collector.collect(
        student_fn=lambda x, t: model(x, t),
        z_in=z_in,
        z_gt=z_gt,
    )
    assert states.num_states == 3 * 4
    assert tuple(states.x_t.shape) == (12, 4, 8, 8)
    assert tuple(states.t.shape) == (12,)
    assert tuple(states.target.shape) == (12, 4, 8, 8)


@pytest.mark.parametrize("target_mode", VALID_TARGET_MODES)
def test_collector_all_target_modes_and_one_state_per_sample(target_mode: str) -> None:
    sched = UnifiedDiffusionScheduler(DiffusionSchedulerSpec(num_train_timesteps=100))
    model = _tiny_unet().eval()
    collector = DeterministicRolloutCollector(
        sched,
        DistillConfig(
            state_policy="on",
            target_mode=target_mode,
            t_start=40,
            num_steps=4,
            states_per_sample="one",
        ),
    )
    z_in = tp.randn(5, 4, 8, 8)
    z_gt = tp.randn(5, 4, 8, 8)
    z_ref = tp.randn(5, 4, 8, 8)
    states = collector.collect(
        student_fn=lambda x, t: model(x, t),
        z_in=z_in,
        z_gt=z_gt,
        teacher_fn=lambda x, t, r: model(x, t, r),
        z_ref=z_ref,
    )
    assert states.num_states == 5
    assert tp.isfinite(states.target).all()


def test_chunked_distill_backward_matches_full_batch_gradients() -> None:
    sched = UnifiedDiffusionScheduler(DiffusionSchedulerSpec(num_train_timesteps=100))
    model_full = _tiny_unet()
    model_chunk = _tiny_unet()
    model_chunk.load_state_dict(model_full.state_dict())

    collector = DeterministicRolloutCollector(
        sched,
        DistillConfig(state_policy="on", target_mode="gt", t_start=40, num_steps=3),
    )
    states = collector.collect(
        student_fn=lambda x, t: model_full(x, t),
        z_in=tp.randn(4, 4, 8, 8),
        z_gt=tp.randn(4, 4, 8, 8),
    )
    assert states.num_states == 12

    # Full-batch backward
    pred_full = model_full(states.x_t, states.t)
    loss_full, _ = trajectory_distill_loss(pred_full, states.target)
    loss_full.backward()

    # Chunked backward with uneven chunk size (5 + 5 + 2)
    loss_chunk, diag = chunked_distill_backward(
        lambda x, t: model_chunk(x, t),
        states,
        chunk_size=5,
    )
    assert abs(loss_chunk - float(loss_full.item())) < 1e-5
    assert diag["num_states"] == 12.0

    for (n1, p1), (_, p2) in zip(
        model_full.named_parameters(), model_chunk.named_parameters(), strict=True
    ):
        assert p1.grad is not None and p2.grad is not None, n1
        diff = float((p1.grad - p2.grad).abs().max().item())
        assert diff < 1e-4, f"grad mismatch on {n1}: {diff}"
