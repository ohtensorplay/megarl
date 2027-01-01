# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""On-policy & dense Top-K distillation losses: reverse_kl, opd, and O(1)-VRAM Skew-JSD."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any

import tensorplay as tp
import tensorplay.nn.functional as F

from ..kl import approx_kl
from ._common import (
    LossContext,
    _active_flat_indices,
    finalize_per_token_loss,
    masked_mean,
    register_loss,
)

_TAIL_EPS: float = 1e-7


def _topk_skew_jsd_per_token(
    logits_f32: Any,
    teacher_topk_ids: Any,
    teacher_topk_logprobs: Any,
    *,
    beta: float = 0.5,
    eps: float = _TAIL_EPS,
) -> Any:
    """Exact ``(K+1)``-way Generalized Skew-JSD / Forward-KL / Reverse-KL per flat token.

    Args:
        logits_f32: ``[N, V]`` float32 student logits (already temperature-scaled).
        teacher_topk_ids: ``[N, K]`` integer indices of Teacher's top-K tokens.
        teacher_topk_logprobs: ``[N, K]`` Teacher log-probs on those top-K indices.
        beta: Skew-JSD interpolation parameter in ``[0.0, 1.0]``:
            - ``beta == 1.0``: pure Forward-KL ``KL(P_T || P_S)``
            - ``beta == 0.0``: pure Reverse-KL ``KL(P_S || P_T)``
            - ``0.0 < beta < 1.0``: ``beta * KL(P_T || M_beta) + (1 - beta) * KL(P_S || M_beta)``
              where ``M_beta = beta * P_T + (1 - beta) * P_S``.

    Returns:
        ``[N]`` float32 per-token divergence tensor.
    """
    vocab = int(logits_f32.shape[-1])
    idx = teacher_topk_ids.to(tp.long) if teacher_topk_ids.dtype != tp.long else teacher_topk_ids
    idx = idx.clamp(min=0, max=vocab - 1)

    # Teacher (K+1)-way distribution (renormalize top-K slightly if BF16 rounding pushes sum >= 1 - eps).
    t_lp = teacher_topk_logprobs.to(tp.float32) if teacher_topk_logprobs.dtype != tp.float32 else teacher_topk_logprobs
    p_t_topk = tp.exp(t_lp).clamp(min=0.0, max=1.0)
    t_sum = p_t_topk.sum(dim=-1, keepdim=True)
    max_topk_mass = 1.0 - eps
    scale_t = tp.where(
        t_sum > max_topk_mass,
        max_topk_mass / t_sum.clamp(min=1e-12),
        tp.ones_like(t_sum),
    )
    p_t_topk = p_t_topk * scale_t
    p_t_tail = (1.0 - p_t_topk.sum(dim=-1, keepdim=True)).clamp(min=eps)
    p_t = tp.cat((p_t_topk, p_t_tail), dim=-1)  # [N, K+1]
    log_p_t = tp.log(p_t.clamp(min=eps))

    # Student exact (K+1)-way probabilities over the same K teacher indices + tail bucket.
    lse_s = tp.logsumexp(logits_f32, dim=-1, keepdim=True)
    s_topk_lp = tp.gather(logits_f32, -1, idx) - lse_s
    p_s_topk = tp.exp(s_topk_lp)
    p_s_tail = (1.0 - p_s_topk.sum(dim=-1, keepdim=True)).clamp(min=eps)
    p_s = tp.cat((p_s_topk, p_s_tail), dim=-1)  # [N, K+1]
    log_p_s = tp.cat((s_topk_lp, tp.log(p_s_tail)), dim=-1)

    b = float(beta)
    if b >= 1.0:
        # Pure Forward-KL: KL(P_T || P_S)
        return (p_t * (log_p_t - log_p_s)).sum(dim=-1)
    if b <= 0.0:
        # Pure Reverse-KL: KL(P_S || P_T)
        return (p_s * (log_p_s - log_p_t)).sum(dim=-1)

    # Generalized Skew-JSD: beta * KL(P_T || M_beta) + (1 - beta) * KL(P_S || M_beta)
    m_beta = (b * p_t + (1.0 - b) * p_s).clamp(min=eps)
    log_m = tp.log(m_beta)
    kl_t_m = (p_t * (log_p_t - log_m)).sum(dim=-1)
    kl_s_m = (p_s * (log_p_s - log_m)).sum(dim=-1)
    return b * kl_t_m + (1.0 - b) * kl_s_m


class _ChunkedTopKSkewJSDFn(tp.autograd.Function):
    """O(1)-VRAM chunked autograd function for Top-K Generalized Skew-JSD with LM head.

    Never retains more than ONE ``[seq_chunk_size, V]`` logit tensor in autograd at a time:
    each chunk executes forward + backward immediately under ``tp.enable_grad()``,
    accumulating exact gradients into ``grad_h`` (``[N_act, H]``) and (only if trainable)
    ``grad_w`` / ``grad_b``, then drops the chunk's logit buffer before the next chunk.
    """

    @staticmethod
    def forward(
        ctx: Any,
        hidden: Any,
        head_weight: Any,
        head_bias: Any | None,
        teacher_topk_ids: Any,
        teacher_topk_logprobs: Any,
        token_weights: Any,
        denom_val: float,
        beta: float,
        temperature: float,
        logit_scale: float,
        scale_by_temp_sq: bool,
        seq_chunk_size: int,
    ) -> Any:
        hidden_dim = int(hidden.shape[-1])
        flat_h = hidden.reshape(-1, hidden_dim)
        n_tok = int(flat_h.shape[0])
        h_dev = flat_h.device
        k_dim = int(teacher_topk_ids.shape[-1])

        flat_ids = teacher_topk_ids.reshape(-1, k_dim)
        flat_tlp = teacher_topk_logprobs.reshape(-1, k_dim)
        flat_w = token_weights.reshape(-1)
        if flat_ids.device != h_dev:
            flat_ids = flat_ids.to(h_dev)
        if flat_tlp.device != h_dev:
            flat_tlp = flat_tlp.to(h_dev)
        if flat_w.device != h_dev:
            flat_w = flat_w.to(h_dev)
        if flat_w.dtype != tp.float32:
            flat_w = flat_w.to(tp.float32)

        w = head_weight.to(h_dev) if head_weight.device != h_dev else head_weight
        b = (
            head_bias.to(h_dev)
            if (head_bias is not None and head_bias.device != h_dev)
            else head_bias
        )

        need_h_grad = bool(getattr(hidden, "requires_grad", False))
        need_w_grad = bool(getattr(head_weight, "requires_grad", False))
        need_b_grad = b is not None and bool(getattr(head_bias, "requires_grad", False))
        need_any_grad = need_h_grad or need_w_grad or need_b_grad

        active_idx = _active_flat_indices(flat_w, n_tok, h_dev)
        if active_idx is not None:
            n_act = int(active_idx.numel())
            if n_act == 0:
                ctx.save_for_backward()
                ctx.meta = (None, None, None, None, hidden.shape, hidden.dtype, h_dev, head_weight.device, head_bias.device if head_bias is not None else None)
                return tp.zeros((), dtype=tp.float32, device=h_dev)
            act_h = flat_h.index_select(0, active_idx)
            act_ids = flat_ids.index_select(0, active_idx)
            act_tlp = flat_tlp.index_select(0, active_idx)
            act_w = flat_w.index_select(0, active_idx)
            work_n = n_act
        else:
            act_h = flat_h
            act_ids = flat_ids
            act_tlp = flat_tlp
            act_w = flat_w
            work_n = n_tok

        eff_logit_scale = float(logit_scale) / float(temperature)
        temp_loss_mult = (float(temperature) ** 2) if scale_by_temp_sq else 1.0
        inv_denom = temp_loss_mult / max(float(denom_val), 1.0)
        step = max(1, int(seq_chunk_size))
        h_dev_s = str(h_dev)
        if h_dev_s.startswith("npu") and hasattr(tp, "npu") and hasattr(tp.npu, "device"):
            dev_cm = tp.npu.device(h_dev)
        elif h_dev_s.startswith(("cuda", "dcu")):
            dev_cm = tp.cuda.device(h_dev)
        else:
            dev_cm = nullcontext()

        grad_h_act = tp.zeros_like(act_h) if need_h_grad else None
        grad_w_acc = tp.zeros_like(w, dtype=tp.float32) if need_w_grad else None
        grad_b_acc = tp.zeros_like(b, dtype=tp.float32) if need_b_grad else None
        total_loss = tp.zeros((), dtype=tp.float32, device=h_dev)

        with dev_cm:
            for start in range(0, work_n, step):
                stop = min(start + step, work_n)
                with tp.enable_grad() if need_any_grad else tp.no_grad():
                    h_c = act_h[start:stop].detach()
                    if need_h_grad:
                        h_c = h_c.requires_grad_(True)
                    h_lin = h_c if h_c.dtype == w.dtype else h_c.to(w.dtype)
                    w_c = w.detach().requires_grad_(True) if need_w_grad else w.detach()
                    b_c = (
                        (b.detach().requires_grad_(True) if need_b_grad else b.detach())
                        if b is not None
                        else None
                    )
                    logits_c = F.linear(h_lin, w_c, b_c)
                    if logits_c.dtype != tp.float32:
                        logits_c = logits_c.to(tp.float32)
                    if eff_logit_scale != 1.0:
                        logits_c = logits_c * eff_logit_scale

                    div_c = _topk_skew_jsd_per_token(
                        logits_c,
                        act_ids[start:stop],
                        act_tlp[start:stop],
                        beta=beta,
                    )
                    chunk_loss = (div_c * act_w[start:stop]).sum() * inv_denom
                    total_loss = total_loss + chunk_loss.detach()

                    if need_any_grad:
                        chunk_loss.backward()
                        if need_h_grad and h_c.grad is not None:
                            grad_h_act[start:stop].copy_(h_c.grad.detach())
                        if need_w_grad and w_c.grad is not None:
                            grad_w_acc.add_(w_c.grad.detach().to(tp.float32))
                        if need_b_grad and b_c is not None and b_c.grad is not None:
                            grad_b_acc.add_(b_c.grad.detach().to(tp.float32))
                    del logits_c, div_c, chunk_loss, h_c, w_c, b_c

        grad_w_out = (
            grad_w_acc.to(dtype=head_weight.dtype, device=head_weight.device)
            if grad_w_acc is not None
            else None
        )
        grad_b_out = (
            grad_b_acc.to(dtype=head_bias.dtype, device=head_bias.device)
            if (grad_b_acc is not None and head_bias is not None)
            else None
        )
        ctx.meta = (
            grad_h_act,
            active_idx,
            grad_w_out,
            grad_b_out,
            tuple(int(d) for d in hidden.shape),
            hidden.dtype,
            h_dev,
            head_weight.device,
            head_bias.device if head_bias is not None else None,
        )
        return total_loss

    @staticmethod
    def backward(ctx: Any, grad_output: Any):
        grad_h_act, active_idx, grad_w_out, grad_b_out, h_shape, h_dtype, h_dev, _, _ = ctx.meta
        g_scale = grad_output.to(dtype=tp.float32, device=h_dev)

        grad_h = None
        if grad_h_act is not None:
            scaled_act = (grad_h_act.to(tp.float32) * g_scale).to(h_dtype)
            if active_idx is not None:
                n_tok = 1
                for d in h_shape[:-1]:
                    n_tok *= d
                grad_h_flat = tp.zeros((n_tok, h_shape[-1]), dtype=h_dtype, device=h_dev)
                grad_h_flat.index_copy_(0, active_idx, scaled_act)
                grad_h = grad_h_flat.reshape(h_shape)
            else:
                grad_h = scaled_act.reshape(h_shape)

        grad_w = None
        if grad_w_out is not None:
            gw_scale = grad_output.to(dtype=tp.float32, device=grad_w_out.device)
            grad_w = (grad_w_out.to(tp.float32) * gw_scale).to(grad_w_out.dtype)

        grad_b = None
        if grad_b_out is not None:
            gb_scale = grad_output.to(dtype=tp.float32, device=grad_b_out.device)
            grad_b = (grad_b_out.to(tp.float32) * gb_scale).to(grad_b_out.dtype)

        return (grad_h, grad_w, grad_b, None, None, None, None, None, None, None, None, None)


def topk_skew_jsd_loss_with_head(
    hidden: Any,
    head_weight: Any,
    teacher_topk_ids: Any,
    teacher_topk_logprobs: Any,
    *,
    mask: Any | None = None,
    token_weights: Any | None = None,
    head_bias: Any | None = None,
    logit_scale: float = 1.0,
    beta: float = 0.5,
    temperature: float = 1.0,
    scale_by_temperature_sq: bool = True,
    seq_chunk_size: int = 128,
    causal_shift: bool = True,
    denom: float | None = None,
) -> tuple[Any, dict[str, Any]]:
    """O(1)-VRAM chunked differentiable Top-K Generalized Skew-JSD loss from hidden states.

    Peak VRAM is bounded to ONE ``[seq_chunk_size, V]`` chunk (~300 MB at ``V=151,936``,
    ``seq_chunk_size=128``) regardless of sequence length ``T`` or batch size ``B``, while
    producing exact gradients w.r.t. ``hidden``, ``head_weight``, and ``head_bias``.
    """
    if float(temperature) <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if not (0.0 <= float(beta) <= 1.0):
        raise ValueError(f"beta must be in [0.0, 1.0], got {beta}")

    do_shift = bool(causal_shift) and hidden.ndim >= 3 and int(hidden.shape[1]) > 1
    work_h = hidden[:, :-1] if do_shift else hidden
    work_ids = teacher_topk_ids[:, 1:] if do_shift else teacher_topk_ids
    work_tlp = teacher_topk_logprobs[:, 1:] if do_shift else teacher_topk_logprobs
    work_mask = mask[:, 1:] if (do_shift and mask is not None) else mask
    work_tw = token_weights[:, 1:] if (do_shift and token_weights is not None) else token_weights

    grid_shape = tuple(int(d) for d in work_h.shape[:-1])
    h_dev = work_h.device

    if work_mask is not None:
        eff_w = work_mask.to(dtype=tp.float32, device=h_dev)
    else:
        eff_w = tp.ones(grid_shape, dtype=tp.float32, device=h_dev)
    if work_tw is not None:
        eff_w = eff_w * work_tw.to(dtype=tp.float32, device=h_dev)
    eff_w = eff_w.clamp(min=0.0)

    if denom is not None:
        denom_val = max(float(denom), 1.0)
    else:
        active_cnt = float((eff_w > 0.0).to(tp.float32).sum().detach().to("cpu").item())
        denom_val = max(active_cnt, 1.0)

    loss = _ChunkedTopKSkewJSDFn.apply(
        work_h,
        head_weight,
        head_bias,
        work_ids,
        work_tlp,
        eff_w,
        denom_val,
        float(beta),
        float(temperature),
        float(logit_scale),
        bool(scale_by_temperature_sq),
        max(1, int(seq_chunk_size)),
    )
    return loss, {"opd_topk_jsd": loss.detach()}


def topk_skew_jsd_loss(
    logits: Any,
    teacher_topk_ids: Any,
    teacher_topk_logprobs: Any,
    *,
    mask: Any | None = None,
    token_weights: Any | None = None,
    beta: float = 0.5,
    temperature: float = 1.0,
    scale_by_temperature_sq: bool = True,
    seq_chunk_size: int = 128,
    causal_shift: bool = True,
    denom: float | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Chunked differentiable Top-K Generalized Skew-JSD loss on pre-materialized logits."""
    if float(temperature) <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if not (0.0 <= float(beta) <= 1.0):
        raise ValueError(f"beta must be in [0.0, 1.0], got {beta}")

    do_shift = bool(causal_shift) and logits.ndim >= 3 and int(logits.shape[1]) > 1
    work_logits = logits[:, :-1] if do_shift else logits
    work_ids = teacher_topk_ids[:, 1:] if do_shift else teacher_topk_ids
    work_tlp = teacher_topk_logprobs[:, 1:] if do_shift else teacher_topk_logprobs
    work_mask = mask[:, 1:] if (do_shift and mask is not None) else mask
    work_tw = token_weights[:, 1:] if (do_shift and token_weights is not None) else token_weights

    dev = work_logits.device
    vocab = int(work_logits.shape[-1])
    k_dim = int(work_ids.shape[-1])
    grid_shape = tuple(int(d) for d in work_logits.shape[:-1])

    eff_w = (
        work_mask.to(dtype=tp.float32, device=dev)
        if work_mask is not None
        else tp.ones(grid_shape, dtype=tp.float32, device=dev)
    )
    if work_tw is not None:
        eff_w = eff_w * work_tw.to(dtype=tp.float32, device=dev)
    eff_w = eff_w.clamp(min=0.0)

    flat_logits = work_logits.reshape(-1, vocab)
    flat_ids = work_ids.reshape(-1, k_dim).to(dev)
    flat_tlp = work_tlp.reshape(-1, k_dim).to(dev)
    flat_w = eff_w.reshape(-1)
    n_tok = int(flat_logits.shape[0])

    active_idx = _active_flat_indices(flat_w, n_tok, dev)
    if active_idx is not None:
        n_act = int(active_idx.numel())
        if n_act == 0:
            zero = tp.zeros((), dtype=tp.float32, device=dev) + flat_logits[:1, :1].to(tp.float32).sum() * 0.0
            return zero, {"opd_topk_jsd": zero.detach()}
        act_logits = flat_logits.index_select(0, active_idx)
        act_ids = flat_ids.index_select(0, active_idx)
        act_tlp = flat_tlp.index_select(0, active_idx)
        act_w = flat_w.index_select(0, active_idx)
        work_n = n_act
    else:
        act_logits = flat_logits
        act_ids = flat_ids
        act_tlp = flat_tlp
        act_w = flat_w
        work_n = n_tok

    denom_val = max(float(denom), 1.0) if denom is not None else max(float(work_n), 1.0)
    temp_loss_mult = (float(temperature) ** 2) if scale_by_temperature_sq else 1.0
    inv_temp = 1.0 / float(temperature)
    step = max(1, int(seq_chunk_size))

    parts: list[Any] = []
    for start in range(0, work_n, step):
        stop = min(start + step, work_n)
        lc = act_logits[start:stop]
        if lc.dtype != tp.float32:
            lc = lc.to(tp.float32)
        if inv_temp != 1.0:
            lc = lc * inv_temp
        div_c = _topk_skew_jsd_per_token(lc, act_ids[start:stop], act_tlp[start:stop], beta=beta)
        parts.append((div_c * act_w[start:stop]).sum())

    total = parts[0] if len(parts) == 1 else sum(parts[1:], parts[0])
    loss = total * (temp_loss_mult / denom_val)
    return loss, {"opd_topk_jsd": loss.detach()}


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

__all__ = [
    "topk_skew_jsd_loss",
    "topk_skew_jsd_loss_with_head",
]
