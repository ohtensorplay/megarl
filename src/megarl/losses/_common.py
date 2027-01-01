"""Shared primitives, TensorBatch, and pluggable loss registry."""

from __future__ import annotations

from contextlib import nullcontext
import dataclasses
from collections.abc import Callable
from typing import Any

import tensorplay as tp
import tensorplay.nn.functional as F

from megatrain import TensorBatch as CoreTensorBatch

from ..batching import RLBatch


def _build_routed_experts_tensor(
    routed: list[list[list[int]]], device: str
) -> tuple[Any, Any] | tuple[None, None]:
    """Pack ragged/padded ``[B, L, K]`` MoE expert ids into a TensorPlay tensor + mask."""
    if not routed:
        return None, None
    top_k = max(
        (len(slot) for row in routed for slot in row),
        default=0,
    )
    if top_k == 0:
        return None, None
    padded: list[list[list[int]]] = []
    valid_mask: list[list[int]] = []
    for row in routed:
        p_row: list[list[int]] = []
        m_row: list[int] = []
        for slot in row:
            if slot:
                p_row.append(list(slot) + [-1] * (top_k - len(slot)))
                m_row.append(1)
            else:
                p_row.append([-1] * top_k)
                m_row.append(0)
        padded.append(p_row)
        valid_mask.append(m_row)
    return (
        tp.tensor(padded, dtype=tp.long, device=device),
        tp.tensor(valid_mask, dtype=tp.float32, device=device),
    )


class TensorBatch(CoreTensorBatch):
    """TensorPlay tensors for one RLBatch, ready for a policy step.

    Extends :class:`megatrain.TensorBatch` with RL-only fields: behavior
    log-probabilities, per-token policy versions, optional sampling
    log-probabilities (train/inference IS correction), and optional MoE
    ``routed_experts`` (R3 router replay).
    """

    def __init__(self, batch: RLBatch, device: str = "cpu") -> None:
        super().__init__(batch, device=device)
        self.old_logprobs = tp.tensor(
            batch.old_logprobs, dtype=tp.float32, device=device
        )
        self.versions = tp.tensor(batch.versions, dtype=tp.long, device=device)
        self.sampling_logprobs = (
            tp.tensor(batch.sampling_logprobs, dtype=tp.float32, device=device)
            if any(batch.sampling_logprobs)
            else None
        )
        self.routed_experts, self.routed_experts_mask = _build_routed_experts_tensor(
            batch.routed_experts, device=device
        )
        self.modality_mask = (
            tp.tensor(batch.modality_mask, dtype=tp.long, device=device)
            if any(batch.modality_mask)
            else None
        )
        # Optional reference-model logprobs for an explicit KL(target) term.
        self.ref_logprobs: object | None = None
        # Optional precomputed teacher logprobs for phase-separated reverse-KL / OPD.
        raw_teacher = getattr(batch, "teacher_logprobs", None)
        self.teacher_logprobs: object | None = (
            tp.tensor(raw_teacher, dtype=tp.float32, device=device)
            if raw_teacher and any(raw_teacher)
            else None
        )
        # Optional per-sequence OPD weight vector [B] (e.g. 0.0 for Base-anchor prompts).
        raw_opd_w = getattr(batch, "opd_weights", None)
        self.opd_weights: object | None = (
            tp.tensor(raw_opd_w, dtype=tp.float32, device=device)
            if raw_opd_w
            else None
        )
        # Optional per-token OPD weight matrix [B, L] (Think/Reply decoupling & prefix masking).
        raw_tok_opd_w = getattr(batch, "token_opd_weights", None)
        if isinstance(raw_tok_opd_w, tp.Tensor):
            self.token_opd_weights: object | None = raw_tok_opd_w.to(dtype=tp.float32, device=device)
        elif raw_tok_opd_w and any(raw_tok_opd_w):
            self.token_opd_weights = tp.tensor(raw_tok_opd_w, dtype=tp.float32, device=device)
        else:
            self.token_opd_weights = None
        # Optional precomputed dense Teacher Top-K indices [B, L, K] & logprobs [B, L, K].
        raw_tk_ids = getattr(batch, "teacher_topk_ids", None)
        if isinstance(raw_tk_ids, tp.Tensor):
            self.teacher_topk_ids: object | None = raw_tk_ids.to(dtype=tp.long, device=device)
        elif raw_tk_ids and any(raw_tk_ids):
            self.teacher_topk_ids = tp.tensor(raw_tk_ids, dtype=tp.long, device=device)
        else:
            self.teacher_topk_ids = None
        raw_tk_lps = getattr(batch, "teacher_topk_logprobs", None)
        if isinstance(raw_tk_lps, tp.Tensor):
            self.teacher_topk_logprobs: object | None = raw_tk_lps.to(dtype=tp.float32, device=device)
        elif raw_tk_lps and any(raw_tk_lps):
            self.teacher_topk_logprobs = tp.tensor(raw_tk_lps, dtype=tp.float32, device=device)
        else:
            self.teacher_topk_logprobs = None
        # Optional per-sequence off-policy flag [B] (True = skip on-policy RL PG ratio).
        raw_off = getattr(batch, "is_off_policy", None)
        if isinstance(raw_off, tp.Tensor):
            self.is_off_policy: object | None = raw_off.to(dtype=tp.bool, device=device)
        elif raw_off:
            self.is_off_policy = tp.tensor([bool(x) for x in raw_off], dtype=tp.bool, device=device)
        else:
            self.is_off_policy = None


def _active_flat_indices(mask: Any, n_tok: int, device: Any) -> Any | None:
    """Return 1-D int64 indices where ``mask > 0`` if any tokens are inactive, else None."""
    if mask is None:
        return None
    flat_m = mask.reshape(-1) > 0
    if flat_m.device != device:
        flat_m = flat_m.to(device)
    idx = tp.nonzero(flat_m, as_tuple=False).reshape(-1)
    if int(idx.numel()) == n_tok:
        return None
    return idx


def token_logprobs(logits, input_ids, *, mask=None, chunk_tokens: int = 512):
    """Log-probability assigned to each target token, shape [B, L] in float32.

    Always chunks over flattened tokens (``chunk_tokens=512``) regardless of
    dtype and skips inactive ``mask == 0`` prompt/pad positions when ``mask``
    is supplied, preventing multi-GB ``[B, L, V]`` FP32 log-softmax buffers on
    large-vocabulary models (e.g. Qwen3.8 ``V=248,320``).
    """
    vocab = int(logits.shape[-1])
    flat_logits = logits.reshape(-1, vocab)
    flat_ids = input_ids.reshape(-1)
    if flat_ids.device != flat_logits.device:
        flat_ids = flat_ids.to(flat_logits.device)
    n_tok = int(flat_logits.shape[0])
    step = max(1, int(chunk_tokens))

    active_idx = _active_flat_indices(mask, n_tok, flat_logits.device)
    if active_idx is not None:
        n_act = int(active_idx.numel())
        if n_act == 0:
            zero = tp.zeros((n_tok,), dtype=tp.float32, device=flat_logits.device)
            return (zero + flat_logits[:1, :1].to(tp.float32).sum() * 0.0).reshape(logits.shape[:-1])
        act_logits = flat_logits.index_select(0, active_idx)
        act_ids = flat_ids.index_select(0, active_idx)
        parts = [
            -F.cross_entropy(
                act_logits[start : start + step].to(tp.float32)
                if act_logits.dtype != tp.float32
                else act_logits[start : start + step],
                act_ids[start : start + step],
                reduction="none",
                ignore_index=-100,
            )
            for start in range(0, n_act, step)
        ]
        act_lp = parts[0] if len(parts) == 1 else tp.cat(parts, dim=0)
        out = tp.zeros((n_tok,), dtype=tp.float32, device=flat_logits.device).index_add(
            0, active_idx, act_lp
        )
        return out.reshape(logits.shape[:-1])

    if n_tok <= step:
        logits_f = flat_logits if flat_logits.dtype == tp.float32 else flat_logits.to(tp.float32)
        return -F.cross_entropy(
            logits_f, flat_ids, reduction="none", ignore_index=-100
        ).reshape(logits.shape[:-1])
    parts = [
        -F.cross_entropy(
            flat_logits[start : start + step].to(tp.float32)
            if flat_logits.dtype != tp.float32
            else flat_logits[start : start + step],
            flat_ids[start : start + step],
            reduction="none",
            ignore_index=-100,
        )
        for start in range(0, n_tok, step)
    ]
    return tp.cat(parts, dim=0).reshape(logits.shape[:-1])


def token_logprobs_and_entropy(logits, input_ids, *, mask=None, chunk_tokens: int = 512):
    """Chunked float32 target log-probs and per-token entropy, both shape [B, L].

    Filters to active ``mask > 0`` tokens when ``mask`` is supplied and chunks
    at ``chunk_tokens=512`` to bound peak temporary vocab memory.
    """
    vocab = int(logits.shape[-1])
    flat_logits = logits.reshape(-1, vocab)
    flat_ids = input_ids.reshape(-1)
    if flat_ids.device != flat_logits.device:
        flat_ids = flat_ids.to(flat_logits.device)
    n_tok = int(flat_logits.shape[0])
    step = max(1, int(chunk_tokens))

    active_idx = _active_flat_indices(mask, n_tok, flat_logits.device)
    if active_idx is not None:
        n_act = int(active_idx.numel())
        if n_act == 0:
            zero = tp.zeros((n_tok,), dtype=tp.float32, device=flat_logits.device)
            z = (zero + flat_logits[:1, :1].to(tp.float32).sum() * 0.0).reshape(logits.shape[:-1])
            return z, z
        work_logits = flat_logits.index_select(0, active_idx)
        work_ids = flat_ids.index_select(0, active_idx)
        work_n = n_act
    else:
        work_logits = flat_logits
        work_ids = flat_ids
        work_n = n_tok

    lp_parts = []
    ent_parts = []
    for start in range(0, work_n, step):
        stop = min(start + step, work_n)
        chunk = work_logits[start:stop]
        if chunk.dtype != tp.float32:
            chunk = chunk.to(tp.float32)
        ls = F.log_softmax(chunk, dim=-1)
        lp_c = tp.gather(ls, -1, work_ids[start:stop].unsqueeze(-1)).squeeze(-1)
        probs_c = ls.exp()
        # Guard 0 * -inf = NaN on masked/underflowed logits.
        prod_c = tp.where(probs_c > 0.0, probs_c * ls, tp.zeros_like(ls))
        ent_c = -prod_c.sum(-1)
        lp_parts.append(lp_c)
        ent_parts.append(ent_c)

    lp_cat = lp_parts[0] if len(lp_parts) == 1 else tp.cat(lp_parts, dim=0)
    ent_cat = ent_parts[0] if len(ent_parts) == 1 else tp.cat(ent_parts, dim=0)
    if active_idx is not None:
        zeros = tp.zeros((n_tok,), dtype=tp.float32, device=flat_logits.device)
        lp_full = zeros.index_add(0, active_idx, lp_cat).reshape(logits.shape[:-1])
        ent_full = zeros.index_add(0, active_idx, ent_cat).reshape(logits.shape[:-1])
        return lp_full, ent_full
    return lp_cat.reshape(logits.shape[:-1]), ent_cat.reshape(logits.shape[:-1])


def token_logprobs_with_head(
    hidden,
    input_ids,
    head_weight,
    *,
    mask=None,
    head_bias=None,
    logit_scale: float = 1.0,
    chunk_tokens: int = 512,
):
    """Fused chunked float32 target log-probs ``[B, L]`` directly from hidden states.

    Uses native ``F.linear_cross_entropy(..., reduction='none')`` on active
    ``mask > 0`` tokens in chunks of ``chunk_tokens``, eliminating full
    ``[B, L, V]`` logit materialization (4-8x lower VRAM on 248K vocab).
    """
    hidden_dim = int(hidden.shape[-1])
    grid_shape = tuple(int(d) for d in hidden.shape[:-1])
    flat_h = hidden.reshape(-1, hidden_dim)
    n_tok = int(flat_h.shape[0])
    h_dev = flat_h.device
    flat_ids = input_ids.reshape(-1)
    if flat_ids.device != h_dev:
        flat_ids = flat_ids.to(h_dev)
    w = head_weight.to(h_dev) if head_weight.device != h_dev else head_weight
    b = head_bias.to(h_dev) if (head_bias is not None and head_bias.device != h_dev) else head_bias
    if b is not None and logit_scale != 1.0:
        b = b * float(logit_scale)
    step = max(1, int(chunk_tokens))
    h_dev_s = str(h_dev)
    if h_dev_s.startswith("npu") and hasattr(tp, "npu") and hasattr(tp.npu, "device"):
        dev_cm = tp.npu.device(h_dev)
    elif h_dev_s.startswith(("cuda", "dcu")):
        dev_cm = tp.cuda.device(h_dev)
    else:
        dev_cm = nullcontext()

    active_idx = _active_flat_indices(mask, n_tok, h_dev)
    if active_idx is not None:
        n_act = int(active_idx.numel())
        if n_act == 0:
            zero = tp.zeros((n_tok,), dtype=tp.float32, device=h_dev)
            return (zero + flat_h[:1, :1].to(tp.float32).sum() * 0.0).reshape(grid_shape)
        work_h = flat_h.index_select(0, active_idx)
        work_ids = flat_ids.index_select(0, active_idx)
        work_n = n_act
    else:
        work_h = flat_h
        work_ids = flat_ids
        work_n = n_tok

    if logit_scale != 1.0:
        work_h = work_h * float(logit_scale)

    parts = []
    with dev_cm:
        for start in range(0, work_n, step):
            stop = min(start + step, work_n)
            ce_c = F.linear_cross_entropy(
                work_h[start:stop],
                w,
                work_ids[start:stop],
                linear_bias=b,
                reduction="none",
                ignore_index=-100,
            )
            parts.append(-ce_c.to(tp.float32) if ce_c.dtype != tp.float32 else -ce_c)

    lp_cat = parts[0] if len(parts) == 1 else tp.cat(parts, dim=0)
    if active_idx is not None:
        out = tp.zeros((n_tok,), dtype=tp.float32, device=h_dev).index_add(
            0, active_idx, lp_cat
        )
        return out.reshape(grid_shape)
    return lp_cat.reshape(grid_shape)


def token_logprobs_and_entropy_with_head(
    hidden,
    input_ids,
    head_weight,
    *,
    mask=None,
    head_bias=None,
    logit_scale: float = 1.0,
    chunk_tokens: int = 512,
):
    """Chunked float32 target log-probs and entropy ``[B, L]`` directly from hidden states."""
    hidden_dim = int(hidden.shape[-1])
    grid_shape = tuple(int(d) for d in hidden.shape[:-1])
    flat_h = hidden.reshape(-1, hidden_dim)
    n_tok = int(flat_h.shape[0])
    h_dev = flat_h.device
    flat_ids = input_ids.reshape(-1)
    if flat_ids.device != h_dev:
        flat_ids = flat_ids.to(h_dev)
    w = head_weight.to(h_dev) if head_weight.device != h_dev else head_weight
    b = head_bias.to(h_dev) if (head_bias is not None and head_bias.device != h_dev) else head_bias
    step = max(1, int(chunk_tokens))
    h_dev_s = str(h_dev)
    if h_dev_s.startswith("npu") and hasattr(tp, "npu") and hasattr(tp.npu, "device"):
        dev_cm = tp.npu.device(h_dev)
    elif h_dev_s.startswith(("cuda", "dcu")):
        dev_cm = tp.cuda.device(h_dev)
    else:
        dev_cm = nullcontext()

    active_idx = _active_flat_indices(mask, n_tok, h_dev)
    if active_idx is not None:
        n_act = int(active_idx.numel())
        if n_act == 0:
            zero = tp.zeros((n_tok,), dtype=tp.float32, device=h_dev)
            z = (zero + flat_h[:1, :1].to(tp.float32).sum() * 0.0).reshape(grid_shape)
            return z, z
        work_h = flat_h.index_select(0, active_idx)
        work_ids = flat_ids.index_select(0, active_idx)
        work_n = n_act
    else:
        work_h = flat_h
        work_ids = flat_ids
        work_n = n_tok

    lp_parts = []
    ent_parts = []
    with dev_cm:
        for start in range(0, work_n, step):
            stop = min(start + step, work_n)
            chunk_logits = F.linear(work_h[start:stop], w, b)
            if logit_scale != 1.0:
                chunk_logits = chunk_logits * float(logit_scale)
            if chunk_logits.dtype != tp.float32:
                chunk_logits = chunk_logits.to(tp.float32)
            ls = F.log_softmax(chunk_logits, dim=-1)
            lp_c = tp.gather(ls, -1, work_ids[start:stop].unsqueeze(-1)).squeeze(-1)
            probs_c = ls.exp()
            prod_c = tp.where(probs_c > 0.0, probs_c * ls, tp.zeros_like(ls))
            ent_c = -prod_c.sum(-1)
            lp_parts.append(lp_c)
            ent_parts.append(ent_c)

    lp_cat = lp_parts[0] if len(lp_parts) == 1 else tp.cat(lp_parts, dim=0)
    ent_cat = ent_parts[0] if len(ent_parts) == 1 else tp.cat(ent_parts, dim=0)
    if active_idx is not None:
        zeros = tp.zeros((n_tok,), dtype=tp.float32, device=h_dev)
        return (
            zeros.index_add(0, active_idx, lp_cat).reshape(grid_shape),
            zeros.index_add(0, active_idx, ent_cat).reshape(grid_shape),
        )
    return lp_cat.reshape(grid_shape), ent_cat.reshape(grid_shape)


def masked_mean(x, mask, denom) -> Any:
    return (x * mask).sum() / denom


def off_policy_mask(advantages, new_logprobs, behavior_logprobs, mask, threshold):
    """DeepSeek-V3.2 sequence keep mask: keep positive advantages or low KL."""
    kl = behavior_logprobs - new_logprobs.detach()
    kl = tp.nan_to_num(kl, nan=0.0)
    seq_kl = (kl * mask).sum(-1, keepdim=True) / mask.sum(-1, keepdim=True).clamp(
        min=1.0
    )
    adv_seq = (
        advantages if advantages.shape[-1] == 1 else advantages.mean(-1, keepdim=True)
    )
    keep = (adv_seq >= 0) | (seq_kl <= threshold)
    return keep.to(mask.dtype)


def as_token_advantages(advantages, like):
    """Broadcast [B] / [B, 1] advantages to [B, L] via normal broadcasting."""
    del like
    if len(advantages.shape) == 1:
        return advantages.unsqueeze(-1)
    return advantages


@dataclasses.dataclass(frozen=True, slots=True)
class LossContext:
    """Precomputed policy tensors shared across all pluggable RL loss plugins."""

    loss_type: str
    logits: Any
    _log_softmax: Any
    new_logprobs: Any
    old_logprobs: Any
    _log_ratio: Any
    _coef_1: Any
    is_ratio: Any
    _per_token_kl: Any
    _kl_mean: Any
    mask: Any
    _denom: Any
    adv: Any
    tensors: TensorBatch
    epsilon_low: float
    epsilon_high: float
    delta: float | None
    kl_coef: float
    off_policy_threshold: float | None
    max_completion_length: int | None
    global_token_count: int | None
    options: dict[str, Any]
    _row_mask_sum: Any = None
    _ref_logprobs: Any = None
    _kl_type: str = "k3"
    _importance_sampling_level: str = "token"
    _supports_delta_clip: bool = False
    log_ratio_clip: float = 5.0

    @property
    def row_mask_sum(self) -> Any:
        val = self._row_mask_sum
        if val is None:
            val = self.mask.sum(-1)
            object.__setattr__(self, "_row_mask_sum", val)
        return val

    @property
    def log_ratio(self) -> Any:
        val = self._log_ratio
        if val is None:
            new_lp = (
                self.new_logprobs
                if self.new_logprobs.dtype == tp.float32
                else self.new_logprobs.to(tp.float32)
            )
            old_lp = (
                self.old_logprobs
                if self.old_logprobs.dtype == tp.float32
                else self.old_logprobs.to(tp.float32)
            )
            clip = float(self.log_ratio_clip)
            min_clip = max(20.0, clip)
            raw = tp.nan_to_num(
                new_lp - old_lp, nan=0.0, posinf=clip, neginf=-min_clip
            )
            val = tp.where(self.mask > 0, raw, tp.zeros_like(raw))
            object.__setattr__(self, "_log_ratio", val)
        return val

    @property
    def coef_1(self) -> Any:
        val = self._coef_1
        if val is None:
            if self._importance_sampling_level == "token":
                log_iw = self.log_ratio
            else:
                log_iw = (
                    (self.log_ratio * self.mask).sum(-1)
                    / self.row_mask_sum.clamp(min=1.0)
                ).unsqueeze(-1)
            clip = float(self.log_ratio_clip)
            min_clip = max(20.0, clip)
            safe_log_iw = tp.nan_to_num(
                log_iw, nan=0.0, posinf=clip, neginf=-min_clip
            ).clamp(-min_clip, clip)
            val = safe_log_iw.exp()
            if self.delta is not None and self._supports_delta_clip:
                val = val.clamp(max=self.delta)
            object.__setattr__(self, "_coef_1", val)
        return val

    @property
    def denom(self) -> Any:
        val = self._denom
        if val is None:
            src = self._row_mask_sum if self._row_mask_sum is not None else self.mask
            val = src.sum().clamp(min=1.0)
            object.__setattr__(self, "_denom", val)
        return val

    @property
    def log_softmax(self) -> Any:
        val = self._log_softmax
        if val is None:
            val = F.log_softmax(self.logits, dim=-1)
            object.__setattr__(self, "_log_softmax", val)
        return val

    @property
    def per_token_kl(self) -> Any:
        val = self._per_token_kl
        if val is None:
            from ..kl import approx_kl

            ref = (
                self._ref_logprobs
                if self._ref_logprobs is not None
                else self.old_logprobs
            )
            zeros = tp.zeros_like(self.new_logprobs)
            masked_new = tp.where(self.mask > 0, self.new_logprobs, zeros)
            masked_ref = tp.where(self.mask > 0, ref, zeros)
            val = approx_kl(masked_new, masked_ref, kl_type=self._kl_type)
            object.__setattr__(self, "_per_token_kl", val)
        return val

    @property
    def kl_mean(self) -> Any:
        val = self._kl_mean
        if val is None:
            val = (self.per_token_kl * self.mask).sum() / self.denom
            object.__setattr__(self, "_kl_mean", val)
        return val


@dataclasses.dataclass(frozen=True, slots=True)
class RegisteredLoss:
    """Metadata + implementation for one registered RL loss plugin."""

    name: str
    fn: Callable[[LossContext], tuple[Any, dict[str, Any]]]
    row_normalized: bool = False
    default_epsilon_high: float | None = None
    supports_delta_clip: bool = False


LOSS_REGISTRY: dict[str, RegisteredLoss] = {}


def register_loss(
    name: str,
    *,
    row_normalized: bool = False,
    default_epsilon_high: float | None = None,
    supports_delta_clip: bool = False,
) -> Callable[
    [Callable[[LossContext], tuple[Any, dict[str, Any]]]],
    Callable[[LossContext], tuple[Any, dict[str, Any]]],
]:
    """Register a custom or built-in RL loss plugin under ``name``."""

    def decorator(
        fn: Callable[[LossContext], tuple[Any, dict[str, Any]]],
    ) -> Callable[[LossContext], tuple[Any, dict[str, Any]]]:
        LOSS_REGISTRY[name] = RegisteredLoss(
            name=name,
            fn=fn,
            row_normalized=row_normalized,
            default_epsilon_high=default_epsilon_high,
            supports_delta_clip=supports_delta_clip,
        )
        return fn

    return decorator


def get_loss(name: str) -> RegisteredLoss:
    if name not in LOSS_REGISTRY:
        raise ValueError(f"unknown loss_type: {name}")
    return LOSS_REGISTRY[name]


def is_row_normalized(name: str) -> bool:
    return get_loss(name).row_normalized


def finalize_per_token_loss(
    ctx: LossContext,
    per_token_loss: Any,
    *,
    reduction: str,
    apply_is_ratio: bool = True,
) -> Any:
    """Apply off-policy masking, IS correction, KL penalty, and reduction."""
    if ctx.off_policy_threshold is not None:
        behavior = (
            ctx.tensors.sampling_logprobs
            if ctx.is_ratio is not None
            else ctx.old_logprobs
        )
        keep = off_policy_mask(
            ctx.adv, ctx.new_logprobs, behavior, ctx.mask, ctx.off_policy_threshold
        )
        per_token_loss = per_token_loss * keep
    if apply_is_ratio and ctx.is_ratio is not None:
        per_token_loss = per_token_loss * ctx.is_ratio
    if ctx.kl_coef != 0.0:
        per_token_loss = per_token_loss + ctx.kl_coef * ctx.per_token_kl
    policy_term = per_token_loss * ctx.mask

    if reduction == "seq_mean":
        row_sum = ctx.row_mask_sum if ctx.row_mask_sum is not None else ctx.mask.sum(-1)
        return (policy_term.sum(-1) / row_sum.clamp(min=1.0)).mean()
    if reduction == "token_mean":
        return policy_term.sum() / ctx.denom
    if reduction == "fixed_length":
        width = (
            ctx.max_completion_length
            if ctx.max_completion_length is not None
            else ctx.tensors.max_len
        )
        return policy_term.sum() / (ctx.mask.shape[0] * max(width, 1))
    if reduction == "seq_sum_mean":
        return policy_term.sum(-1).mean()
    if reduction == "global_token_mean":
        if ctx.global_token_count is not None:
            return policy_term.sum() / max(float(ctx.global_token_count), 1.0)
        return policy_term.sum() / ctx.denom
    raise ValueError(f"unknown internal reduction: {reduction}")
