"""Shared primitives, TensorBatch, and pluggable loss registry."""

from __future__ import annotations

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
                p_row.append(list(slot) + [0] * (top_k - len(slot)))
                m_row.append(1)
            else:
                p_row.append([0] * top_k)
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
        # Optional teacher logprobs for reverse-KL / OPD.
        self.teacher_logprobs: object | None = None


def token_logprobs(logits, input_ids):
    """Log-probability assigned to each target token, shape [B, L]."""
    flat_logits = logits.reshape(-1, int(logits.shape[-1]))
    return -F.cross_entropy(
        flat_logits, input_ids.reshape(-1), reduction="none", ignore_index=-100
    ).reshape(logits.shape[:-1])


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
            val = self.new_logprobs - self.old_logprobs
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
            val = log_iw.exp()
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
            val = approx_kl(self.new_logprobs, ref, kl_type=self._kl_type)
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
