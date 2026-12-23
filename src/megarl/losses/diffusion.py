"""Diffusion LM RL losses: d1 / diffu_grpo and wd1 (ICLR 2026)."""

from __future__ import annotations

import tensorplay as tp

from ._common import LossContext, TensorBatch, finalize_per_token_loss, register_loss


@register_loss("diffu_grpo", row_normalized=True, supports_delta_clip=True)
def diffu_grpo_objective(ctx: LossContext):
    coef_2 = ctx.coef_1.clamp(1.0 - ctx.epsilon_low, 1.0 + ctx.epsilon_high)
    per_token = -tp.minimum(ctx.coef_1 * ctx.adv, coef_2 * ctx.adv)
    loss = finalize_per_token_loss(ctx, per_token, reduction="seq_mean")
    return loss, {}


@register_loss("wd1", row_normalized=True)
def wd1_objective(ctx: LossContext):
    # wd1 (ICLR 2026): L = (1/G) Σ (w- - w+) · log πθ(o|q), ratio-free.
    wd1_temperature = float(ctx.options.get("wd1_temperature", 1.0))
    adv_seq = (
        ctx.adv if ctx.adv.shape[-1] == 1 else ctx.adv.mean(-1, keepdim=True)
    )
    scaled = (adv_seq * wd1_temperature).clamp(-30.0, 30.0)
    w_pos = tp.softmax(scaled, dim=0).detach()
    w_neg = tp.softmax(-scaled, dim=0).detach()
    per_token = (w_neg - w_pos) * ctx.new_logprobs
    loss = finalize_per_token_loss(ctx, per_token, reduction="seq_mean")
    return loss, {}


def diffu_grpo_loss(
    logits,
    tensors: TensorBatch,
    advantages,
    *,
    old_logprobs=None,
    ref_logprobs=None,
    epsilon_low: float = 0.2,
    epsilon_high: float | None = None,
    kl_coef: float = 0.0,
    kl_type: str = "k3",
    entropy_coef: float = 0.0,
    extra_mask=None,
) -> tuple:
    """d1 / diffu-GRPO (NeurIPS 2025, arXiv 2504.12216)."""
    from . import policy_loss

    kwargs = dict(
        loss_type="diffu_grpo",
        epsilon_low=epsilon_low,
        epsilon_high=epsilon_high,
        kl_coef=kl_coef,
        kl_type=kl_type,
        entropy_coef=entropy_coef,
        extra_mask=extra_mask,
    )
    if old_logprobs is not None:
        kwargs["old_logprobs"] = old_logprobs
    if ref_logprobs is not None:
        kwargs["ref_logprobs"] = ref_logprobs
    return policy_loss(logits, tensors, advantages, **kwargs)
