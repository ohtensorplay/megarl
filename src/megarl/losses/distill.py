"""On-policy distillation losses: reverse_kl / opd."""

from __future__ import annotations

from ..kl import approx_kl
from ._common import LossContext, finalize_per_token_loss, masked_mean, register_loss


def _reverse_kl_objective(ctx: LossContext):
    teacher = ctx.options.get("teacher_logprobs")
    if teacher is None:
        teacher = ctx.tensors.teacher_logprobs
    if teacher is None:
        raise ValueError(f"loss_type='{ctx.loss_type}' requires teacher_logprobs")
    distill_kl_type = str(ctx.options.get("distill_kl_type", "k1"))
    reverse_kl = approx_kl(ctx.new_logprobs, teacher, kl_type=distill_kl_type)
    loss = finalize_per_token_loss(ctx, reverse_kl, reduction="global_token_mean")
    if (
        ctx.off_policy_threshold is None
        and ctx.is_ratio is None
        and ctx.kl_coef == 0.0
        and ctx.global_token_count is None
    ):
        rk_diag = loss.detach()
    else:
        rk_diag = masked_mean(reverse_kl.detach(), ctx.mask, ctx.denom)
    return loss, {"reverse_kl": rk_diag}


register_loss("reverse_kl")(_reverse_kl_objective)
register_loss("opd")(_reverse_kl_objective)
