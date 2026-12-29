# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Direct preference optimization (DPO) on TensorPlay, delegating loss math to ``megatrain``.

Reuses :func:`megatrain.alignment.dpo_loss` as the single implementation of
sigmoid/cDPO and IPO objectives while keeping RL preference-pair selection and
chunked response-token log-prob reduction.
"""

from __future__ import annotations

from typing import Sequence

import tensorplay as tp
from megatrain.alignment import dpo_loss as _core_dpo_loss

from .batching import RLSample

DPO_LOSS_TYPES = ("sigmoid", "ipo")

__all__ = ["DPO_LOSS_TYPES", "build_preference_pairs", "dpo_loss", "sequence_logps"]


def build_preference_pairs(
    groups: Sequence[Sequence[RLSample]],
) -> list[tuple[RLSample, RLSample]]:
    """Pick the best/worst trajectory of each group as a chosen/rejected pair.

    Groups without a strict reward spread carry no preference signal and are
    dropped to match the zero-variance gate used by the RL controller.
    """
    pairs: list[tuple[RLSample, RLSample]] = []
    for group in groups:
        if len(group) < 2:
            continue
        best = max(group, key=lambda sample: float(sample.reward))
        worst = min(group, key=lambda sample: float(sample.reward))
        if float(best.reward) <= float(worst.reward):
            continue
        pairs.append((best, worst))
    return pairs


def sequence_logps(logits, token_ids, loss_mask, *, chunk_tokens: int = 512):
    """Summed response-token log-probabilities, shape ``[B]`` (chunked & mask-filtered)."""
    from .losses._common import token_logprobs

    logp = token_logprobs(logits, token_ids, mask=loss_mask, chunk_tokens=chunk_tokens)
    m = loss_mask.to(logp.device) if loss_mask.device != logp.device else loss_mask
    return (logp * m).sum(-1)


def dpo_loss(
    policy_chosen_logps,
    policy_rejected_logps,
    *,
    ref_chosen_logps=None,
    ref_rejected_logps=None,
    beta: float = 0.1,
    loss_type: str = "sigmoid",
    label_smoothing: float = 0.0,
) -> tuple:
    """Return ``(scalar loss, diagnostics dict of tensors)`` via ``megatrain.alignment``."""
    loss, diag = _core_dpo_loss(
        policy_chosen_logps,
        policy_rejected_logps,
        ref_chosen_logps=ref_chosen_logps,
        ref_rejected_logps=ref_rejected_logps,
        beta=beta,
        loss_type=loss_type,
        label_smoothing=label_smoothing,
    )
    out = dict(diag)
    out.setdefault("loss", loss)
    out.setdefault("dpo_logits", out["reward_margin"])
    return loss, out
