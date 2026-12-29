"""Clipped-surrogate RL losses: GRPO, BNPO, Dr.GRPO, DAPO, GSPO, PPO."""

from __future__ import annotations

import tensorplay as tp

from ._common import LossContext, finalize_per_token_loss, masked_mean, register_loss


def _clipped_surrogate(ctx: LossContext):
    coef_2 = ctx.coef_1.clamp(1.0 - ctx.epsilon_low, 1.0 + ctx.epsilon_high)
    return -tp.minimum(ctx.coef_1 * ctx.adv, coef_2 * ctx.adv)


@register_loss("grpo", row_normalized=True, supports_delta_clip=True)
def grpo_objective(ctx: LossContext):
    loss = finalize_per_token_loss(ctx, _clipped_surrogate(ctx), reduction="seq_mean")
    return loss, {}


@register_loss("bnpo", supports_delta_clip=True)
def bnpo_objective(ctx: LossContext):
    loss = finalize_per_token_loss(ctx, _clipped_surrogate(ctx), reduction="token_mean")
    return loss, {}


@register_loss("dr_grpo", row_normalized=True, supports_delta_clip=True)
def dr_grpo_objective(ctx: LossContext):
    loss = finalize_per_token_loss(
        ctx, _clipped_surrogate(ctx), reduction="fixed_length"
    )
    return loss, {}


@register_loss("dapo", supports_delta_clip=True)
def dapo_objective(ctx: LossContext):
    loss = finalize_per_token_loss(
        ctx, _clipped_surrogate(ctx), reduction="global_token_mean"
    )
    return loss, {}


@register_loss("gspo", row_normalized=True, supports_delta_clip=True)
def gspo_objective(ctx: LossContext):
    """Group Sequence Policy Optimization (Qwen Team 2025).

    Computes the sequence-level geometric-mean importance ratio
    ``s_i = exp(mean_t log(pi / pi_old))`` (clamped to ``[-10.0, 10.0]`` before
    ``exp()`` for BF16/FP32 stability), applies asymmetric DAPO Clip-Higher
    bounds ``[1 - epsilon_low, 1 + epsilon_high]`` (plus optional ``delta``
    upper cap), and reduces with unbiased Dr.GRPO ``fixed_length`` normalization.
    """
    mask_f = ctx.mask.to(ctx.log_ratio.dtype)
    seq_len = mask_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
    seq_log_ratio = (ctx.log_ratio * mask_f).sum(dim=-1, keepdim=True) / seq_len
    safe_seq_log_ratio = tp.nan_to_num(
        seq_log_ratio, nan=0.0, posinf=10.0, neginf=-10.0
    ).clamp(-10.0, 10.0)
    s_i = safe_seq_log_ratio.exp()
    if ctx.delta is not None and ctx._supports_delta_clip:
        s_i = s_i.clamp(max=ctx.delta)
    # Expose sequence-level ratio to lazy policy diagnostics (mean_ratio / clip_fraction).
    object.__setattr__(ctx, "_coef_1", s_i)
    s_i_clipped = s_i.clamp(1.0 - ctx.epsilon_low, 1.0 + ctx.epsilon_high)
    per_token = -tp.minimum(s_i * ctx.adv, s_i_clipped * ctx.adv)
    loss = finalize_per_token_loss(ctx, per_token, reduction="fixed_length")
    return loss, {"gspo_seq_ratio_mean": s_i.detach().mean()}


@register_loss("ppo")
def ppo_objective(ctx: LossContext):
    value_preds = ctx.options.get("value_preds")
    returns = ctx.options.get("returns")
    if value_preds is None or returns is None:
        raise ValueError("loss_type='ppo' requires value_preds and returns")
    value_coef = float(ctx.options.get("value_coef", 0.0))
    clip_value = float(ctx.options.get("clip_value", 0.2))

    loss = finalize_per_token_loss(
        ctx, _clipped_surrogate(ctx), reduction="global_token_mean"
    )
    err = returns - value_preds
    if clip_value:
        clipped = value_preds + err.clamp(-clip_value, clip_value)
        vf_err = tp.maximum(err**2, (returns - clipped) ** 2)
    else:
        vf_err = err**2
    value_loss = 0.5 * masked_mean(vf_err, ctx.mask, ctx.denom)
    loss = loss + value_coef * value_loss
    return loss, {
        "value_loss": value_loss.detach(),
        "returns_mean": masked_mean(returns, ctx.mask, ctx.denom),
    }
