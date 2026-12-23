"""Modern ratio-weighted, soft-gate & sequence-level RL losses: CISPO, SAPO, LUSPO, VESPO."""

from __future__ import annotations

import math

import tensorplay as tp

from ._common import LossContext, finalize_per_token_loss, masked_mean, register_loss


@tp.no_grad()
def _gamma_weights(
    advantages,
    log_ratio,
    mask,
    is_ratio,
    k_pos: float,
    lambda_pos: float,
    lambda_neg: float,
    k_neg: float,
):
    """VESPO gamma weight ``phi(w) = exp(lambda + k log w - lambda w)``, per sequence."""
    lower = math.log(1e-8)
    log_ratio_clamped = log_ratio.clamp(-20.0, 20.0)
    seq_log_ratio = (log_ratio_clamped * mask).sum(-1, keepdim=True)
    if is_ratio is not None:
        safe_ratio = is_ratio.clamp(min=1e-8, max=20.0)
        seq_log_ratio = seq_log_ratio + (tp.log(safe_ratio) * mask).sum(
            -1, keepdim=True
        )
    log_w = seq_log_ratio.clamp(lower, 20.0)
    w = log_w.exp()
    nonneg = advantages >= 0
    k = tp.where(nonneg, tp.full_like(log_w, k_pos), tp.full_like(log_w, k_neg))
    lam = tp.where(
        nonneg,
        tp.full_like(log_w, lambda_pos),
        tp.full_like(log_w, lambda_neg),
    ).clamp(min=1e-4)
    log_phi = lam + k * log_w - lam * w
    return tp.nan_to_num(log_phi.exp(), nan=0.0, posinf=0.0, neginf=0.0)


@register_loss("cispo", default_epsilon_high=5.0)
def cispo_objective(ctx: LossContext):
    clamped = ctx.coef_1.clamp(max=ctx.epsilon_high).detach()
    per_token = -clamped * ctx.adv * ctx.new_logprobs
    loss = finalize_per_token_loss(ctx, per_token, reduction="global_token_mean")
    diag = {
        "cispo_clip_ratio": (
            ((ctx.coef_1 > ctx.epsilon_high) & (ctx.adv > 0)).to(tp.float32) * ctx.mask
        ).sum()
        / ctx.denom,
    }
    return loss, diag


@register_loss("sapo", row_normalized=True)
def sapo_objective(ctx: LossContext):
    t_pos = float(ctx.options.get("sapo_temperature_pos", 1.0))
    t_neg = float(ctx.options.get("sapo_temperature_neg", 1.05))
    temp = tp.where(
        ctx.adv > 0,
        tp.full_like(ctx.adv, t_pos),
        tp.full_like(ctx.adv, t_neg),
    )
    soft = tp.sigmoid(temp * (ctx.coef_1 - 1.0)) * (4.0 / temp)
    per_token = -soft * ctx.adv
    loss = finalize_per_token_loss(ctx, per_token, reduction="seq_mean")
    return loss, {"sapo_soft_coef_mean": masked_mean(soft, ctx.mask, ctx.denom)}


@register_loss("luspo", row_normalized=True, supports_delta_clip=True)
def luspo_objective(ctx: LossContext):
    coef_2 = ctx.coef_1.clamp(1.0 - ctx.epsilon_low, 1.0 + ctx.epsilon_high)
    per_token = -tp.minimum(ctx.coef_1 * ctx.adv, coef_2 * ctx.adv)
    loss = finalize_per_token_loss(ctx, per_token, reduction="seq_sum_mean")
    return loss, {}


@register_loss("vespo")
def vespo_objective(ctx: LossContext):
    vespo_mask = (
        ctx.mask
        if ctx.is_ratio is None
        else ctx.mask * (ctx.is_ratio > 0).to(ctx.mask.dtype)
    )
    phi = _gamma_weights(
        ctx.adv,
        ctx.log_ratio,
        vespo_mask,
        ctx.is_ratio,
        float(ctx.options.get("vespo_k_pos", 2.0)),
        float(ctx.options.get("vespo_lambda_pos", 3.0)),
        float(ctx.options.get("vespo_lambda_neg", 2.0)),
        float(ctx.options.get("vespo_k_neg", 3.0)),
    )
    per_token = -phi * ctx.adv * ctx.new_logprobs * vespo_mask
    # VESPO folds is_ratio into its sequence weight in log space.
    loss = finalize_per_token_loss(
        ctx, per_token, reduction="global_token_mean", apply_is_ratio=False
    )
    return loss, {"vespo_phi_seq_mean": phi.mean()}
