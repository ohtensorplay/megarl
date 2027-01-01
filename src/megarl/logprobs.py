# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Chunked log-probability and dense Top-K logit extraction on TensorPlay."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any

import tensorplay as tp
import tensorplay.nn.functional as F


def _active_flat_indices(mask: Any, n_tok: int, device: Any) -> Any | None:
    if mask is None:
        return None
    flat_m = mask.reshape(-1) > 0
    if flat_m.device != device:
        flat_m = flat_m.to(device)
    idx = tp.nonzero(flat_m, as_tuple=False).reshape(-1)
    if int(idx.numel()) == n_tok:
        return None
    return idx


def token_topk_logprobs_with_head(
    hidden: Any,
    input_ids: Any,
    head_weight: Any,
    *,
    top_k: int = 32,
    mask: Any | None = None,
    head_bias: Any | None = None,
    logit_scale: float = 1.0,
    temperature: float = 1.0,
    seq_chunk_size: int = 128,
    causal_shift: bool = True,
    topk_dtype: Any | None = None,
) -> tuple[Any, Any, Any]:
    """Chunked O(chunk)-VRAM target + Top-K log-prob extraction directly from hidden states.

    Reuses chunked ``F.linear`` projections over active ``mask > 0`` tokens in chunks of
    ``seq_chunk_size`` (default ``128``) so peak VRAM stays strictly bounded on 27B
    (``V=151,936`` / ``248,320``) without ever materializing full ``[B, T, V]`` logits or
    ``log_softmax`` buffers.

    Args:
        hidden: ``[B, T, H]`` pre-head hidden states.
        input_ids: ``[B, T]`` target token ids.
        head_weight: ``[V, H]`` LM-head weight matrix.
        top_k: number of highest-probability teacher tokens to keep per active position.
        mask: optional ``[B, T]`` binary/float active token mask (zeros are skipped).
        head_bias: optional ``[V]`` LM-head bias.
        logit_scale: optional multiplicative logit scale applied before temperature.
        temperature: softmax temperature ``tau > 0`` (default ``1.0``).
        seq_chunk_size: flat active-token chunk size (default ``128``).
        causal_shift: when ``True`` and ``T > 1``, ``hidden[:, :-1]`` predicts
            ``input_ids[:, 1:]`` and position ``0`` is zero-padded so outputs align 1:1
            with ``input_ids`` and ``loss_mask`` (matching ``TensorPlayTrainer._logprobs``).
        topk_dtype: optional dtype for ``topk_logprobs`` (default ``tp.float32``; pass
            ``tp.bfloat16`` for compact disk caching).

    Returns:
        ``(target_logprobs [B, T], topk_ids [B, T, K] int32, topk_logprobs [B, T, K])``
        where ``target_logprobs`` is always ``float32`` and matches
        :func:`token_logprobs_with_head` when ``temperature == 1.0``.
    """
    if float(temperature) <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if int(top_k) < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")

    vocab = int(head_weight.shape[0])
    k_eff = min(int(top_k), vocab)
    out_topk_dtype = topk_dtype if topk_dtype is not None else tp.float32

    do_shift = bool(causal_shift) and hidden.ndim >= 3 and int(hidden.shape[1]) > 1
    work_hidden = hidden[:, :-1] if do_shift else hidden
    work_ids_grid = input_ids[:, 1:] if do_shift else input_ids
    work_mask_grid = mask[:, 1:] if (do_shift and mask is not None) else mask

    hidden_dim = int(work_hidden.shape[-1])
    grid_shape = tuple(int(d) for d in work_hidden.shape[:-1])
    flat_h = work_hidden.reshape(-1, hidden_dim)
    n_tok = int(flat_h.shape[0])
    h_dev = flat_h.device

    flat_ids = work_ids_grid.reshape(-1)
    if flat_ids.device != h_dev:
        flat_ids = flat_ids.to(h_dev)
    if flat_ids.dtype != tp.long:
        flat_ids = flat_ids.to(tp.long)

    w = head_weight.to(h_dev) if head_weight.device != h_dev else head_weight
    b = (
        head_bias.to(h_dev)
        if (head_bias is not None and head_bias.device != h_dev)
        else head_bias
    )
    eff_scale = float(logit_scale) / float(temperature)
    step = max(1, int(seq_chunk_size))
    h_dev_s = str(h_dev)
    if h_dev_s.startswith("npu") and hasattr(tp, "npu") and hasattr(tp.npu, "device"):
        dev_cm = tp.npu.device(h_dev)
    elif h_dev_s.startswith(("cuda", "dcu")):
        dev_cm = tp.cuda.device(h_dev)
    else:
        dev_cm = nullcontext()

    with tp.no_grad(), dev_cm:
        active_idx = _active_flat_indices(work_mask_grid, n_tok, h_dev)
        if active_idx is not None:
            n_act = int(active_idx.numel())
            if n_act == 0:
                t_lp = tp.zeros(grid_shape, dtype=tp.float32, device=h_dev)
                t_ids = tp.zeros(grid_shape + (k_eff,), dtype=tp.int32, device=h_dev)
                t_k_lp = tp.zeros(grid_shape + (k_eff,), dtype=out_topk_dtype, device=h_dev)
                if do_shift:
                    bsz = int(hidden.shape[0])
                    t_lp = tp.cat((tp.zeros((bsz, 1), dtype=tp.float32, device=h_dev), t_lp), dim=1)
                    t_ids = tp.cat((tp.zeros((bsz, 1, k_eff), dtype=tp.int32, device=h_dev), t_ids), dim=1)
                    t_k_lp = tp.cat((tp.zeros((bsz, 1, k_eff), dtype=out_topk_dtype, device=h_dev), t_k_lp), dim=1)
                return t_lp, t_ids, t_k_lp
            act_h = flat_h.index_select(0, active_idx)
            act_ids = flat_ids.index_select(0, active_idx)
            work_n = n_act
        else:
            act_h = flat_h
            act_ids = flat_ids
            work_n = n_tok

        target_parts: list[Any] = []
        ids_parts: list[Any] = []
        lp_parts: list[Any] = []

        for start in range(0, work_n, step):
            stop = min(start + step, work_n)
            h_c = act_h[start:stop]
            if h_c.dtype != w.dtype:
                h_c = h_c.to(w.dtype)
            logits_c = F.linear(h_c, w, b)
            if logits_c.dtype != tp.float32:
                logits_c = logits_c.to(tp.float32)
            if eff_scale != 1.0:
                logits_c = logits_c * eff_scale

            lse_c = tp.logsumexp(logits_c, dim=-1, keepdim=True)
            ids_c = act_ids[start:stop].clamp(min=0, max=vocab - 1)
            tgt_val = tp.gather(logits_c, -1, ids_c.unsqueeze(-1)).squeeze(-1)
            tgt_lp = tgt_val - lse_c.squeeze(-1)

            # topk(logits) - logsumexp(logits) == topk(log_softmax(logits)) without a 2nd [chunk, V] buffer!
            tk_vals, tk_idx = tp.topk(logits_c, k_eff, dim=-1, largest=True, sorted=True)
            tk_lp = tk_vals - lse_c

            target_parts.append(tgt_lp)
            ids_parts.append(tk_idx.to(tp.int32))
            lp_parts.append(tk_lp.to(out_topk_dtype) if out_topk_dtype != tp.float32 else tk_lp)
            del logits_c, lse_c, tk_vals

        tgt_cat = target_parts[0] if len(target_parts) == 1 else tp.cat(target_parts, dim=0)
        ids_cat = ids_parts[0] if len(ids_parts) == 1 else tp.cat(ids_parts, dim=0)
        lp_cat = lp_parts[0] if len(lp_parts) == 1 else tp.cat(lp_parts, dim=0)

        if active_idx is not None:
            tgt_full = tp.zeros((n_tok,), dtype=tp.float32, device=h_dev)
            tgt_full.index_copy_(0, active_idx, tgt_cat)
            ids_full = tp.zeros((n_tok, k_eff), dtype=tp.int32, device=h_dev)
            ids_full.index_copy_(0, active_idx, ids_cat)
            lp_full = tp.zeros((n_tok, k_eff), dtype=out_topk_dtype, device=h_dev)
            lp_full.index_copy_(0, active_idx, lp_cat)
        else:
            tgt_full = tgt_cat
            ids_full = ids_cat
            lp_full = lp_cat

        tgt_out = tgt_full.reshape(grid_shape)
        ids_out = ids_full.reshape(grid_shape + (k_eff,))
        lp_out = lp_full.reshape(grid_shape + (k_eff,))

        if do_shift:
            bsz = int(hidden.shape[0])
            tgt_out = tp.cat(
                (tp.zeros((bsz, 1), dtype=tp.float32, device=h_dev), tgt_out), dim=1
            )
            ids_out = tp.cat(
                (tp.zeros((bsz, 1, k_eff), dtype=tp.int32, device=h_dev), ids_out), dim=1
            )
            lp_out = tp.cat(
                (tp.zeros((bsz, 1, k_eff), dtype=out_topk_dtype, device=h_dev), lp_out), dim=1
            )

    return tgt_out, ids_out, lp_out


from .losses._common import (  # noqa: E402
    token_logprobs,
    token_logprobs_and_entropy,
    token_logprobs_and_entropy_with_head,
    token_logprobs_with_head,
)

__all__ = [
    "token_logprobs",
    "token_logprobs_and_entropy",
    "token_logprobs_and_entropy_with_head",
    "token_logprobs_with_head",
    "token_topk_logprobs_with_head",
]
