"""GRPO loss on TensorPlay: gradient flows and diagnostics are sane."""

import math

import tensorplay as tp

from megarl.batching import (
    collate,
    from_trajectory,
    pack_balanced,
    pack_balanced_with_order,
)
from megarl.contracts import TrajectoryRecord
from megarl.losses import (
    LOSS_REGISTRY,
    LossContext,
    TensorBatch,
    finalize_per_token_loss,
    group_advantages,
    policy_loss,
    register_loss,
    token_logprobs,
)


def batch():
    records = [
        TrajectoryRecord(1, 2, [3, 4], [-0.2, -0.4], [], [0, 0], 1.0, 0, None),
        TrajectoryRecord(2, 2, [5, 6], [-0.1, -0.3], [], [0, 0], 0.0, 0, None),
    ]
    samples = [from_trajectory(r, [1, 2]) for r in records]
    return collate(samples)


def test_group_advantages_are_normalized():
    advantages = group_advantages([[0.0, 1.0]])
    assert len(advantages) == 2
    assert math.isclose(advantages[0], -1.0, abs_tol=1e-3)
    assert math.isclose(advantages[1], 1.0, abs_tol=1e-3)


def test_token_logprobs_shape_and_normalization():
    logits = tp.zeros((2, 4, 8), dtype=tp.float32)
    tensors = TensorBatch(batch())
    logps = token_logprobs(logits, tensors.input_ids)
    assert tuple(logps.shape) == (2, 4)
    assert all(abs(float(v) - math.log(1 / 8)) < 1e-5 for v in logps.flatten().tolist())


def test_grpo_loss_backward_and_clipping_diagnostic():
    tensors = TensorBatch(batch())
    logits = tp.zeros((2, 4, 8), dtype=tp.float32, requires_grad=True)
    advantages = tp.tensor([-1.0, 1.0], dtype=tp.float32)
    loss, diag = policy_loss(
        logits, tensors, advantages, loss_type="grpo", epsilon_low=0.2, kl_coef=0.01
    )
    assert math.isfinite(float(loss))
    loss.backward()
    assert logits.grad is not None
    assert isinstance(diag, dict)
    assert "clip_fraction" in diag and "kl" in diag
    assert float(diag["mean_ratio"]) > 0
    assert float(diag.get("kl", -1.0)) >= 0.0
    items = dict(diag.items())
    assert "mean_token_logprob" in items and math.isfinite(
        float(items["mean_token_logprob"])
    )


def test_old_logprob_gap_changes_ratio():
    tensors = TensorBatch(batch())
    logits = tp.zeros((2, 4, 8), dtype=tp.float32)
    advantages = tp.tensor([1.0, -1.0], dtype=tp.float32)
    _, diag = policy_loss(logits, tensors, advantages, loss_type="bnpo")
    assert float(diag["mean_ratio"]) != 1.0


def test_pluggable_register_loss_extension():
    @register_loss("test_custom_pg", row_normalized=True)
    def custom_pg(ctx: LossContext):
        per_token = -ctx.adv * ctx.new_logprobs
        return finalize_per_token_loss(ctx, per_token, reduction="seq_mean"), {
            "custom_tag": tp.tensor(1.0)
        }

    try:
        tensors = TensorBatch(batch())
        logits = tp.zeros((2, 4, 8), dtype=tp.float32, requires_grad=True)
        loss, diag = policy_loss(
            logits, tensors, tp.tensor([1.0, -1.0]), loss_type="test_custom_pg"
        )
        assert math.isfinite(float(loss))
        assert float(diag["custom_tag"]) == 1.0
        loss.backward()
        assert logits.grad is not None
    finally:
        LOSS_REGISTRY.pop("test_custom_pg", None)


def test_pack_balanced_distributes_sequence_lengths_across_dp_ranks():
    lengths = [22, 20, 14, 12, 10, 8, 6, 4]
    samples = [
        from_trajectory(
            TrajectoryRecord(
                i, 2, [3] * (n - 2), [-0.1] * (n - 2), [], [0] * (n - 2), 1.0, 0, None
            ),
            [1, 2],
        )
        for i, n in enumerate(lengths)
    ]
    per_rank = pack_balanced_with_order(samples, dp_world_size=4, max_tokens=64)
    assert len(per_rank) == 4
    seen_indices = [
        idx
        for rank_batches in per_rank
        for _, indices in rank_batches
        for idx in indices
    ]
    assert sorted(seen_indices) == list(range(len(samples)))
    rank_tokens = [
        sum(b.token_count for b, _ in rank_batches) for rank_batches in per_rank
    ]
    # Exact LPT balance: (22+4=26, 20+6=26, 14+8=22, 12+10=22) -> spread <= 4 tokens.
    assert max(rank_tokens) - min(rank_tokens) <= 4
    plain = pack_balanced(samples, dp_world_size=4, max_tokens=64)
    assert len(plain) == 4 and all(len(r) >= 1 for r in plain)


def test_reverse_kl_lazy_diagnostics_and_backward():
    tensors = TensorBatch(batch())
    logits = tp.randn((2, 4, 8), dtype=tp.float32, requires_grad=True)
    teacher_lp = tp.full((2, 4), -2.0, dtype=tp.float32)
    advantages = tp.tensor([1.0, -1.0], dtype=tp.float32)
    loss, diag = policy_loss(
        logits,
        tensors,
        advantages,
        loss_type="reverse_kl",
        distill_kl_type="k3",
        teacher_logprobs=teacher_lp,
    )
    assert math.isfinite(float(loss))
    assert abs(float(diag["reverse_kl"]) - float(loss.detach())) < 1e-6
    assert float(diag["mean_ratio"]) > 0.0
    assert 0.0 <= float(diag["clip_fraction"]) <= 1.0
    loss.backward()
    assert logits.grad is not None and bool(tp.isfinite(logits.grad).all())
