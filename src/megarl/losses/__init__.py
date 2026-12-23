"""Pluggable policy-gradient losses on TensorPlay.

Every algorithm family lives in its own focused module and registers itself via
:func:`register_loss`:

* ``clipped.py`` — ``grpo``, ``bnpo``, ``dr_grpo``, ``dapo``, ``ppo``
* ``ratio_weighted.py`` — ``cispo``, ``sapo``, ``luspo``, ``vespo``
* ``distill.py`` — ``reverse_kl``, ``opd``
* ``diffusion.py`` — ``diffu_grpo``, ``wd1``

New RL objectives plug in by adding a module and calling
``@register_loss("my_algo")`` without modifying any existing loss.
"""

from __future__ import annotations

from typing import Any

import tensorplay as tp
import tensorplay.nn.functional as F

from ..advantages import group_advantages
from ..corrections import importance_correction
from ..kl import approx_kl
from ._common import (
    LOSS_REGISTRY,
    LossContext,
    RegisteredLoss,
    TensorBatch,
    as_token_advantages,
    finalize_per_token_loss,
    get_loss,
    is_row_normalized,
    masked_mean,
    off_policy_mask,
    register_loss,
    token_logprobs,
)

# Register all built-in objective families on package import.
from . import clipped as _clipped  # noqa: F401
from . import diffusion as _diffusion  # noqa: F401
from . import distill as _distill  # noqa: F401
from . import ratio_weighted as _ratio_weighted  # noqa: F401
from .diffusion import diffu_grpo_loss

LOSS_TYPES: tuple[str, ...] = tuple(LOSS_REGISTRY.keys())


def policy_loss(
    logits,
    tensors: TensorBatch,
    advantages,
    *,
    loss_type: str = "grpo",
    epsilon_low: float = 0.2,
    epsilon_high: float | None = None,
    importance_sampling_level: str = "token",
    delta: float | None = None,
    kl_coef: float = 0.0,
    entropy_coef: float = 0.0,
    extra_mask=None,
    is_mode: str | None = None,
    is_clip_min: float = 0.0,
    is_clip_max: float = 3.0,
    max_completion_length: int | None = None,
    global_token_count: int | None = None,
    off_policy_threshold: float | None = None,
    old_logprobs=None,
    ref_logprobs=None,
    kl_type: str = "k3",
    **loss_options: Any,
) -> tuple[Any, dict[str, Any]]:
    """Compute ``(scalar loss, diagnostics dict of tensors)`` via the loss registry.

    Algorithm-specific knobs (e.g. ``sapo_temperature_pos``, ``vespo_k_pos``,
    ``wd1_temperature``, ``value_preds``, ``returns``, ``teacher_logprobs``,
    ``distill_kl_type``) pass cleanly through ``**loss_options`` to the
    registered objective plugin.
    """
    spec = get_loss(loss_type)
    if importance_sampling_level not in ("token", "sequence"):
        raise ValueError("importance_sampling_level must be 'token' or 'sequence'")

    high = (
        epsilon_high
        if epsilon_high is not None
        else (
            spec.default_epsilon_high
            if spec.default_epsilon_high is not None
            else epsilon_low
        )
    )

    log_softmax = F.log_softmax(logits, dim=-1)
    new_logprobs = tp.gather(
        log_softmax, -1, tensors.input_ids.unsqueeze(-1)
    ).squeeze(-1)
    mask = tensors.loss_mask
    if extra_mask is not None:
        mask = mask * extra_mask.to(mask.dtype)
    denom = mask.sum().clamp(min=1.0)
    old = old_logprobs if old_logprobs is not None else tensors.old_logprobs
    if tuple(old.shape) != tuple(new_logprobs.shape):
        raise ValueError(
            f"old_logprobs shape {tuple(old.shape)} != logits token grid {tuple(new_logprobs.shape)}"
        )
    log_ratio = new_logprobs - old

    is_ratio = None
    if is_mode is not None:
        if tensors.sampling_logprobs is None:
            raise ValueError("is_mode requires sampling_logprobs on the batch")
        is_ratio = importance_correction(
            tensors.sampling_logprobs,
            old,
            mode=is_mode,
            clip_min=is_clip_min,
            clip_max=is_clip_max,
            mask=mask,
        )

    if importance_sampling_level == "token":
        log_iw = log_ratio
    else:
        log_iw = (
            (log_ratio * mask).sum(-1) / mask.sum(-1).clamp(min=1.0)
        ).unsqueeze(-1)
    coef_1 = log_iw.exp()
    if delta is not None and spec.supports_delta_clip:
        coef_1 = coef_1.clamp(max=delta)

    ref = ref_logprobs if ref_logprobs is not None else old
    per_token_kl = approx_kl(new_logprobs, ref, kl_type=kl_type)
    kl_mean = (per_token_kl * mask).sum() / denom
    adv = as_token_advantages(advantages, new_logprobs)

    ctx = LossContext(
        loss_type=loss_type,
        logits=logits,
        log_softmax=log_softmax,
        new_logprobs=new_logprobs,
        old_logprobs=old,
        log_ratio=log_ratio,
        coef_1=coef_1,
        is_ratio=is_ratio,
        per_token_kl=per_token_kl,
        kl_mean=kl_mean,
        mask=mask,
        denom=denom,
        adv=adv,
        tensors=tensors,
        epsilon_low=epsilon_low,
        epsilon_high=high,
        delta=delta,
        kl_coef=kl_coef,
        off_policy_threshold=off_policy_threshold,
        max_completion_length=max_completion_length,
        global_token_count=global_token_count,
        options=dict(loss_options),
    )

    loss, extra_diag = spec.fn(ctx)

    diag_ratio = coef_1 * is_ratio if is_ratio is not None else coef_1
    diagnostics: dict[str, Any] = {
        "loss": loss,
        "mean_ratio": masked_mean(diag_ratio, mask, denom),
        "clip_fraction": (
            ((diag_ratio > 1.0 + high) | (diag_ratio < 1.0 - epsilon_low)).to(
                tp.float32
            )
            * mask
        ).sum()
        / denom,
        "kl": kl_mean,
        "mean_token_logprob": masked_mean(new_logprobs, mask, denom),
    }
    diagnostics.update(extra_diag)
    if is_ratio is not None:
        diagnostics["is_correction_mean"] = masked_mean(is_ratio, mask, denom)
        diagnostics["is_affected_fraction"] = (
            ((is_ratio - 1.0).abs() > 1e-6).to(tp.float32) * mask
        ).sum() / denom
    if off_policy_threshold is not None:
        behavior = tensors.sampling_logprobs if is_ratio is not None else old
        diagnostics["off_policy_keep_fraction"] = (
            off_policy_mask(adv, new_logprobs, behavior, mask, off_policy_threshold)
            * mask
        ).sum() / denom

    if entropy_coef:
        entropy = -(log_softmax.exp() * log_softmax).sum(-1)
        entropy_mean = masked_mean(entropy, mask, denom)
        loss = loss - entropy_coef * entropy_mean
        diagnostics["entropy"] = entropy_mean
        diagnostics["loss"] = loss

    return loss, diagnostics


__all__ = [
    "LOSS_REGISTRY",
    "LOSS_TYPES",
    "LossContext",
    "RegisteredLoss",
    "TensorBatch",
    "diffu_grpo_loss",
    "finalize_per_token_loss",
    "get_loss",
    "group_advantages",
    "is_row_normalized",
    "masked_mean",
    "policy_loss",
    "register_loss",
    "token_logprobs",
]
