"""Pluggable policy-gradient losses on TensorPlay.

Every algorithm family lives in its own focused module and registers itself via
:func:`register_loss`:

* ``clipped.py`` — ``grpo``, ``bnpo``, ``dr_grpo``, ``dapo``, ``gspo``, ``ppo``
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
    token_logprobs_and_entropy,
    token_logprobs_and_entropy_with_head,
    token_logprobs_with_head,
)

# Register all built-in objective families on package import.
from . import clipped as _clipped  # noqa: F401
from . import diffusion as _diffusion  # noqa: F401
from . import distill as _distill  # noqa: F401
from . import ratio_weighted as _ratio_weighted  # noqa: F401
from .diffusion import diffu_grpo_loss
from .distill import topk_skew_jsd_loss, topk_skew_jsd_loss_with_head
from ..logprobs import token_topk_logprobs_with_head

LOSS_TYPES: tuple[str, ...] = tuple(LOSS_REGISTRY.keys())


class _LazyPolicyDiagnostics(dict):
    """Dict of policy-loss diagnostics whose detached scalar tensors compute on read.

    Avoids launching ~10–15 diagnostic CUDA kernels (and creating autograd graph
    nodes) when callers discard ``diagnostics`` or only read a subset of keys.
    Every deferred state holds only detached tensors, so autograd buffers are
    never retained past ``backward()``.
    """

    __slots__ = ("_pending_keys", "_state", "_denom", "_diag_ratio")

    def __init__(
        self,
        eager: dict[str, Any],
        pending_keys: set[str],
        state: tuple[Any, ...],
    ) -> None:
        super().__init__(eager)
        self._pending_keys = pending_keys
        self._state = state
        self._denom: Any = None
        self._diag_ratio: Any = None

    def _get_denom(self) -> Any:
        d = self._denom
        if d is None:
            # state: (coef_1_opt, is_ratio, mask, row_mask_sum_opt, denom_opt, new_lp, ref,
            #         kl_opt, kl_type, eps_low, eps_high, off_policy_threshold, adv, behavior,
            #         old_lp, importance_sampling_level, delta, supports_delta_clip)
            denom_opt = self._state[4]
            if denom_opt is not None:
                d = denom_opt
            else:
                src = self._state[3] if self._state[3] is not None else self._state[2]
                d = src.sum().clamp(min=1.0)
            self._denom = d
        return d

    def _get_diag_ratio(self) -> Any:
        dr = self._diag_ratio
        if dr is None:
            coef_1, is_ratio = self._state[0], self._state[1]
            if coef_1 is None:
                mask = self._state[2]
                new_lp = self._state[5]
                old_lp = self._state[14]
                is_level = self._state[15]
                delta = self._state[16]
                supports_delta = self._state[17]
                clip = float(self._state[18])
                min_clip = max(20.0, clip)
                raw_ratio = tp.nan_to_num(
                    new_lp.to(tp.float32) - old_lp.to(tp.float32),
                    nan=0.0,
                    posinf=clip,
                    neginf=-min_clip,
                )
                log_ratio = tp.where(mask > 0, raw_ratio, tp.zeros_like(raw_ratio))
                if is_level == "token":
                    log_iw = log_ratio
                else:
                    row_sum = (
                        self._state[3]
                        if self._state[3] is not None
                        else mask.sum(-1)
                    )
                    log_iw = (
                        (log_ratio * mask).sum(-1) / row_sum.clamp(min=1.0)
                    ).unsqueeze(-1)
                coef_1 = log_iw.clamp(-min_clip, clip).exp()
                if delta is not None and supports_delta:
                    coef_1 = coef_1.clamp(max=delta)
            dr = coef_1 * is_ratio if is_ratio is not None else coef_1
            self._diag_ratio = dr
        return dr

    def _compute_key(self, key: str) -> Any:
        (
            _coef_1,
            is_ratio,
            mask,
            _row_mask_sum,
            _denom_opt,
            new_lp,
            ref,
            kl_opt,
            kl_type,
            eps_low,
            eps_high,
            off_policy_threshold,
            adv,
            behavior,
            _old_lp,
            _is_level,
            _delta,
            _supports_delta,
            _log_ratio_clip,
        ) = self._state
        denom = self._get_denom()
        if key == "mean_ratio":
            return masked_mean(self._get_diag_ratio(), mask, denom)
        if key == "clip_fraction":
            dr = self._get_diag_ratio()
            return (
                ((dr > 1.0 + eps_high) | (dr < 1.0 - eps_low)).to(tp.float32) * mask
            ).sum() / denom
        if key == "kl":
            if kl_opt is not None:
                pt_kl = kl_opt
            else:
                zeros = tp.zeros_like(new_lp)
                pt_kl = approx_kl(
                    tp.where(mask > 0, new_lp, zeros),
                    tp.where(mask > 0, ref, zeros),
                    kl_type=kl_type,
                )
            return masked_mean(pt_kl, mask, denom)
        if key == "mean_token_logprob":
            return masked_mean(new_lp, mask, denom)
        if key == "is_correction_mean":
            return masked_mean(is_ratio, mask, denom)
        if key == "is_affected_fraction":
            return (((is_ratio - 1.0).abs() > 1e-6).to(tp.float32) * mask).sum() / denom
        if key == "off_policy_keep_fraction":
            return (
                off_policy_mask(adv, new_lp, behavior, mask, off_policy_threshold)
                * mask
            ).sum() / denom
        raise KeyError(key)

    def _materialize_key(self, key: str) -> Any:
        self._pending_keys.remove(key)
        with tp.no_grad():
            val = self._compute_key(key)
        super().__setitem__(key, val)
        if not self._pending_keys:
            self._state = ()
            self._denom = None
            self._diag_ratio = None
        return val

    def _materialize_all(self) -> None:
        if not self._pending_keys:
            return
        with tp.no_grad():
            for key in list(self._pending_keys):
                super().__setitem__(key, self._compute_key(key))
            self._pending_keys.clear()
            self._state = ()
            self._denom = None
            self._diag_ratio = None

    def __getitem__(self, key: str) -> Any:
        if key in self._pending_keys:
            return self._materialize_key(key)
        return super().__getitem__(key)

    def get(self, key: str, default: Any = None) -> Any:
        if key in self._pending_keys:
            return self._materialize_key(key)
        return super().get(key, default)

    def __contains__(self, key: object) -> bool:
        return super().__contains__(key) or key in self._pending_keys

    def __len__(self) -> int:
        return super().__len__() + len(self._pending_keys)

    def __iter__(self):
        yield from super().__iter__()
        yield from self._pending_keys

    def keys(self):
        if not self._pending_keys:
            return super().keys()
        return list(self)

    def items(self):
        self._materialize_all()
        return super().items()

    def values(self):
        self._materialize_all()
        return super().values()

    def pop(self, key: str, *args: Any) -> Any:
        if key in self._pending_keys:
            val = self._materialize_key(key)
            super().pop(key, None)
            return val
        return super().pop(key, *args)

    def copy(self) -> dict[str, Any]:
        self._materialize_all()
        return dict(super().items())

    def __repr__(self) -> str:
        self._materialize_all()
        return super().__repr__()

    def __eq__(self, other: object) -> bool:
        self._materialize_all()
        return super().__eq__(other)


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
    log_ratio_clip: float = 5.0,
    chunk_tokens: int = 512,
    head_weight=None,
    head_bias=None,
    logit_scale: float = 1.0,
    causal_shift: bool | None = None,
    opd_topk_coef: float = 0.0,
    opd_jsd_beta: float = 0.5,
    opd_temperature: float = 1.0,
    opd_scale_by_temp_sq: bool = True,
    opd_topk_chunk_tokens: int = 128,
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
    if log_ratio_clip <= 0.0:
        raise ValueError("log_ratio_clip must be > 0")

    high = (
        epsilon_high
        if epsilon_high is not None
        else (
            spec.default_epsilon_high
            if spec.default_epsilon_high is not None
            else epsilon_low
        )
    )

    mask = tensors.loss_mask
    if extra_mask is not None:
        em = extra_mask if extra_mask.dtype == mask.dtype else extra_mask.to(mask.dtype)
        mask = mask * em

    use_causal_shift = bool(causal_shift) if causal_shift is not None else False
    do_shift = use_causal_shift and logits.ndim >= 3 and int(logits.shape[1]) > 1
    lp_logits = logits[:, :-1] if do_shift else logits
    lp_ids = tensors.input_ids[:, 1:] if do_shift else tensors.input_ids
    lp_mask = mask[:, 1:] if do_shift else mask

    log_softmax = None
    entropy_tokens = None
    if head_weight is not None:
        if entropy_coef:
            new_logprobs, entropy_tokens = token_logprobs_and_entropy_with_head(
                lp_logits,
                lp_ids,
                head_weight,
                mask=lp_mask,
                head_bias=head_bias,
                logit_scale=logit_scale,
                chunk_tokens=chunk_tokens,
            )
        else:
            new_logprobs = token_logprobs_with_head(
                lp_logits,
                lp_ids,
                head_weight,
                mask=lp_mask,
                head_bias=head_bias,
                logit_scale=logit_scale,
                chunk_tokens=chunk_tokens,
            )
    elif entropy_coef:
        new_logprobs, entropy_tokens = token_logprobs_and_entropy(
            lp_logits, lp_ids, mask=lp_mask, chunk_tokens=chunk_tokens
        )
    else:
        new_logprobs = token_logprobs(
            lp_logits, lp_ids, mask=lp_mask, chunk_tokens=chunk_tokens
        )

    if do_shift:
        pad0 = tp.zeros(
            (int(new_logprobs.shape[0]), 1),
            dtype=new_logprobs.dtype,
            device=new_logprobs.device,
        )
        new_logprobs = tp.cat((pad0, new_logprobs), dim=1)
        if entropy_tokens is not None:
            entropy_tokens = tp.cat((pad0, entropy_tokens), dim=1)

    old = old_logprobs if old_logprobs is not None else tensors.old_logprobs
    if old.device != new_logprobs.device:
        old = old.to(new_logprobs.device)
    if mask.device != new_logprobs.device:
        mask = mask.to(new_logprobs.device)
    if ref_logprobs is not None and ref_logprobs.device != new_logprobs.device:
        ref_logprobs = ref_logprobs.to(new_logprobs.device)
    if advantages.device != new_logprobs.device:
        advantages = advantages.to(new_logprobs.device)
    if tuple(old.shape) != tuple(new_logprobs.shape):
        raise ValueError(
            f"old_logprobs shape {tuple(old.shape)} != logits token grid {tuple(new_logprobs.shape)}"
        )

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

    ref = ref_logprobs if ref_logprobs is not None else old
    if kl_coef != 0.0:
        zeros = tp.zeros_like(new_logprobs)
        per_token_kl = approx_kl(
            tp.where(mask > 0, new_logprobs, zeros),
            tp.where(mask > 0, ref, zeros),
            kl_type=kl_type,
        )
    else:
        per_token_kl = None
    adv = as_token_advantages(advantages, new_logprobs)

    effective_is_level = (
        "sequence" if loss_type == "gspo" else importance_sampling_level
    )

    # Hybrid on-policy + off-policy support:
    # Mask off-policy / teacher-guided rows out of the on-policy RL policy-gradient
    # importance ratio so they never blow up exp(new_lp - old_lp), while still applying
    # Base KL anchor (kl_coef) and Dense Top-K Skew-JSD across all valid tokens!
    full_mask = mask
    raw_off_policy = getattr(tensors, "is_off_policy", None)
    has_off_policy_rows = False
    if raw_off_policy is not None and loss_type not in ("reverse_kl", "opd"):
        off_b = raw_off_policy.to(device=new_logprobs.device, dtype=tp.bool)
        if bool(off_b.any().to("cpu").item()):
            has_off_policy_rows = True
            on_policy_mask = full_mask * (~off_b).to(full_mask.dtype).unsqueeze(-1)
        else:
            on_policy_mask = full_mask
    else:
        on_policy_mask = full_mask

    ctx = LossContext(
        loss_type=loss_type,
        logits=logits,
        _log_softmax=log_softmax,
        new_logprobs=new_logprobs,
        old_logprobs=old,
        _log_ratio=None,
        _coef_1=None,
        is_ratio=is_ratio,
        _per_token_kl=None if has_off_policy_rows else per_token_kl,
        _kl_mean=None,
        mask=on_policy_mask,
        _denom=None,
        adv=adv,
        tensors=tensors,
        epsilon_low=epsilon_low,
        epsilon_high=high,
        delta=delta,
        kl_coef=0.0 if has_off_policy_rows else kl_coef,
        off_policy_threshold=off_policy_threshold,
        max_completion_length=max_completion_length,
        global_token_count=global_token_count,
        options=dict(loss_options) if loss_options else {},
        _row_mask_sum=None,
        _ref_logprobs=ref,
        _kl_type=kl_type,
        _importance_sampling_level=effective_is_level,
        _supports_delta_clip=spec.supports_delta_clip,
        log_ratio_clip=float(log_ratio_clip),
    )

    loss, extra_diag = spec.fn(ctx)

    eager_diag: dict[str, Any] = {"loss": loss}
    if extra_diag:
        eager_diag.update(extra_diag)

    if has_off_policy_rows and kl_coef != 0.0 and per_token_kl is not None:
        full_denom = full_mask.sum().clamp(min=1.0)
        full_kl_mean = masked_mean(per_token_kl, full_mask, full_denom)
        loss = loss + float(kl_coef) * full_kl_mean
        eager_diag["kl"] = full_kl_mean.detach()
        eager_diag["loss"] = loss

    # Optional Dense Top-K Generalized Skew-JSD distillation term (O(1)-VRAM chunked!).
    tk_ids = getattr(tensors, "teacher_topk_ids", None)
    tk_lps = getattr(tensors, "teacher_topk_logprobs", None)
    if float(opd_topk_coef) > 0.0 and tk_ids is not None and tk_lps is not None:
        eff_tok_w = full_mask.to(tp.float32)
        seq_opd_w = getattr(tensors, "opd_weights", None)
        if seq_opd_w is not None:
            eff_tok_w = eff_tok_w * seq_opd_w.to(device=eff_tok_w.device, dtype=tp.float32).unsqueeze(-1)
        tok_opd_w = getattr(tensors, "token_opd_weights", None)
        if tok_opd_w is not None:
            eff_tok_w = eff_tok_w * tok_opd_w.to(device=eff_tok_w.device, dtype=tp.float32)
        if head_weight is not None:
            topk_loss, topk_diag = topk_skew_jsd_loss_with_head(
                logits,
                head_weight,
                tk_ids,
                tk_lps,
                mask=(eff_tok_w > 0.0).to(tp.float32),
                token_weights=eff_tok_w,
                head_bias=head_bias,
                logit_scale=logit_scale,
                beta=float(opd_jsd_beta),
                temperature=float(opd_temperature),
                scale_by_temperature_sq=bool(opd_scale_by_temp_sq),
                seq_chunk_size=int(opd_topk_chunk_tokens),
                causal_shift=use_causal_shift,
            )
        else:
            topk_loss, topk_diag = topk_skew_jsd_loss(
                logits,
                tk_ids,
                tk_lps,
                mask=(eff_tok_w > 0.0).to(tp.float32),
                token_weights=eff_tok_w,
                beta=float(opd_jsd_beta),
                temperature=float(opd_temperature),
                scale_by_temperature_sq=bool(opd_scale_by_temp_sq),
                seq_chunk_size=int(opd_topk_chunk_tokens),
                causal_shift=use_causal_shift,
            )
        loss = loss + float(opd_topk_coef) * topk_loss
        eager_diag.update(topk_diag)
        eager_diag["loss"] = loss

    if entropy_coef:
        assert entropy_tokens is not None
        entropy_mean = masked_mean(entropy_tokens, full_mask, full_mask.sum().clamp(min=1.0))
        loss = loss - entropy_coef * entropy_mean
        eager_diag["entropy"] = entropy_mean
        eager_diag["loss"] = loss

    pending_keys = {"mean_ratio", "clip_fraction", "kl", "mean_token_logprob"}
    if is_ratio is not None:
        pending_keys.add("is_correction_mean")
        pending_keys.add("is_affected_fraction")
    behavior_det = None
    adv_det = None
    if off_policy_threshold is not None:
        pending_keys.add("off_policy_keep_fraction")
        behavior_det = (
            tensors.sampling_logprobs.detach() if is_ratio is not None else old.detach()
        )
        adv_det = adv.detach()
    pending_keys.difference_update(eager_diag)

    state = (
        ctx._coef_1.detach() if ctx._coef_1 is not None else None,
        is_ratio.detach() if is_ratio is not None else None,
        on_policy_mask.detach(),
        ctx._row_mask_sum.detach() if ctx._row_mask_sum is not None else None,
        ctx._denom.detach() if ctx._denom is not None else None,
        new_logprobs.detach(),
        ref.detach(),
        ctx._per_token_kl.detach() if ctx._per_token_kl is not None else None,
        kl_type,
        epsilon_low,
        high,
        off_policy_threshold,
        adv_det,
        behavior_det,
        old.detach(),
        effective_is_level,
        delta,
        spec.supports_delta_clip,
        float(log_ratio_clip),
    )
    return loss, _LazyPolicyDiagnostics(eager_diag, pending_keys, state)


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
    "token_logprobs_and_entropy",
    "token_logprobs_and_entropy_with_head",
    "token_logprobs_with_head",
    "token_topk_logprobs_with_head",
    "topk_skew_jsd_loss",
    "topk_skew_jsd_loss_with_head",
]
