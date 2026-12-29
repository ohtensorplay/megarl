# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Real end-to-end MoE R3 Router Replay + TIS/MIS closed-loop RL verification.

Uses a genuine ``megatrain.models.GenericCausalLMForTraining`` MoE model (zero
mocks) to record rollout ``routed_experts``, simulate off-policy router drift,
and execute ``TensorPlayTrainer`` policy updates with exact expert replay and
TIS (``token_truncate``) / MIS (``token_mask``) importance-sampling correction.
"""

from __future__ import annotations

import gc

import pytest
import tensorplay as tp
import tensorplay.nn.functional as F
from mega_spec.geometry import CausalLMGeometry
from megatrain.models import GenericCausalLMForTraining

from megarl.batching import RLSample, collate
from megarl.losses._common import _build_routed_experts_tensor
from megarl.trainer import TensorPlayTrainer, TrainerConfig


def test_build_routed_experts_tensor_pads_empty_slots_with_negative_sentinel() -> None:
    routed = [
        [[], [], [1, 3], [2]],
        [[], [0, 2], [], [3, 1]],
    ]
    experts, mask = _build_routed_experts_tensor(routed, device="cpu")
    assert experts is not None and mask is not None
    assert tuple(experts.shape) == (2, 4, 2)
    assert experts.tolist() == [
        [[-1, -1], [-1, -1], [1, 3], [2, -1]],
        [[-1, -1], [0, 2], [-1, -1], [3, 1]],
    ]
    assert mask.tolist() == [
        [0.0, 0.0, 1.0, 1.0],
        [0.0, 1.0, 0.0, 1.0],
    ]


def _devices() -> list[str]:
    return ["cpu", "cuda"] if tp.cuda.is_available() else ["cpu"]


def _build_tiny_moe_lm(device: str) -> GenericCausalLMForTraining:
    tp.manual_seed(77)
    cfg = CausalLMGeometry(
        model_type="qwen3_moe",
        vocab_size=48,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        intermediate_size=64,
        num_experts=4,
        experts_per_token=2,
        moe_intermediate_size=32,
        max_position_embeddings=32,
    )
    return GenericCausalLMForTraining(cfg, device=device, dtype=tp.float32)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("is_mode", ["token_truncate", "token_mask"])
def test_real_moe_r3_routed_experts_and_tis_mis_closed_loop(
    device: str,
    is_mode: str,
) -> None:
    policy = _build_tiny_moe_lm(device)
    prompt_len = 3
    seqs = [
        [2, 5, 7, 11, 13, 17, 19],
        [2, 5, 7, 21, 23, 29, 31],
        [3, 6, 8, 12, 14, 18, 20],
        [3, 6, 8, 22, 24, 30, 32],
    ]
    rewards = [1.0, -0.5, 0.8, -0.2]

    # 1. Rollout pass: capture real logprobs and real per-layer MoE routed_experts.
    ids_t = tp.tensor(seqs, device=device, dtype=tp.int64)
    with tp.no_grad():
        rollout_logits = policy(ids_t, record_routing=True)
        recorded_layers = policy.get_recorded_routed_experts()
        assert len(recorded_layers) == 2
        # Flatten per-layer [B, T, top_k] -> [B, T, num_moe_layers * top_k]
        packed_experts = tp.cat(recorded_layers, dim=-1)  # [4, 7, 4]
        log_probs = F.log_softmax(rollout_logits[:, :-1, :], dim=-1)
        target_ids = ids_t[:, 1:]
        tok_lps = log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)

    # Build real RLSamples aligned with response tokens [prompt_len:].
    samples: list[RLSample] = []
    for b_idx, seq in enumerate(seqs):
        resp_len = len(seq) - prompt_len
        # logprob of token t is at logit index t - 1.
        old_lps = [float(tok_lps[b_idx, prompt_len - 1 + j].item()) for j in range(resp_len)]
        # Slightly perturbed sampling logprobs simulate real rollout-engine mismatch for TIS/MIS.
        samp_lps = [lp - 0.15 for lp in old_lps]
        resp_experts = [
            [int(v) for v in packed_experts[b_idx, prompt_len + j].tolist()]
            for j in range(resp_len)
        ]
        samples.append(
            RLSample(
                prompt_len=prompt_len,
                token_ids=seq,
                old_logprobs=old_lps,
                sampling_logprobs=samp_lps,
                routed_experts=resp_experts,
                versions=[0] * resp_len,
                reward=rewards[b_idx],
            )
        )
    batch = collate(samples)
    assert len(batch.routed_experts) == 4

    # 2. Simulate off-policy router drift: flip router gate weights so natural routing changes.
    with tp.no_grad():
        for layer in policy.layers:
            layer.mlp.gate.weight.mul_(-1.0)
            layer.mlp.record_routing = True
        policy(ids_t, record_routing=True)
        natural_drifted = tp.cat(policy.get_recorded_routed_experts(), dim=-1)

    gate0_before = policy.layers[0].mlp.gate.weight.detach().clone()
    expert_before = [
        e.down_proj.weight.detach().clone() for e in policy.layers[0].mlp.experts
    ]

    # 3. Run real TensorPlayTrainer step with GRPO + TIS/MIS + automatic R3 replay.
    cfg = TrainerConfig(
        device=device,
        loss_type="grpo",
        learning_rate=1e-2,
        is_mode=is_mode,
        is_clip_min=0.0,
        is_clip_max=2.0,
        kl_coef=0.0,
        max_grad_norm=1.0,
    )
    trainer = TensorPlayTrainer(policy, cfg)
    metrics = trainer.update(batch, advantages=[1.0, -1.0, 0.7, -0.7])

    # 4. Verify exact R3 expert replay happened on response tokens despite flipped router,
    # while prompt tokens follow natural drifted top-k routing (never forced to expert 0).
    replayed_layers = policy.get_recorded_routed_experts()
    assert len(replayed_layers) == 2
    replayed_packed = tp.cat(replayed_layers, dim=-1)  # [4, 7, 4]
    assert bool(
        (replayed_packed[:, prompt_len:, :] == packed_experts[:, prompt_len:, :]).all().item()
    )
    assert bool(
        (replayed_packed[:, :prompt_len, :] == natural_drifted[:, :prompt_len, :]).all().item()
    )

    # 5. Verify finite RL loss + real parameter updates on router & routed experts.
    loss_val = float(metrics.get("train/loss", metrics.get("loss", 0.0)))
    assert tp.isfinite(tp.tensor(loss_val)).item()
    gate_delta = float((policy.layers[0].mlp.gate.weight - gate0_before).abs().max().item())
    expert_delta = max(
        float((e.down_proj.weight - prev).abs().max().item())
        for e, prev in zip(policy.layers[0].mlp.experts, expert_before, strict=True)
    )
    assert gate_delta > 0.0, "Router gate.weight did not receive R3 replay gradient update"
    assert expert_delta > 0.0, "Replayed MoE experts did not receive gradient update"

    if device == "cuda":
        del policy, trainer, ids_t, rollout_logits, packed_experts, replayed_packed
        gc.collect()
        tp.cuda.empty_cache()
