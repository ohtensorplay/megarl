"""Sampled-token KL estimators with finite/overflow protection.

Wraps :mod:`megatrain.kl` so RL objectives remain numerically bounded even when
a truncated or off-policy rollout produces extreme log-probability gaps or
non-finite entries.
"""

from __future__ import annotations

import tensorplay as tp
from megatrain.kl import KL_ESTIMATORS

__all__ = ["KL_ESTIMATORS", "approx_kl"]

_K3_DELTA_CLIP = 10.0
_K3_MAX_VALUE = 50.0


def approx_kl(logp, ref_logp, *, kl_type: str = "k3"):
    """Element-wise KL estimate for ``d = logp - ref_logp`` in float32."""
    if kl_type not in KL_ESTIMATORS:
        raise ValueError(
            f"unknown kl_type: {kl_type}; choose one of {', '.join(KL_ESTIMATORS)}"
        )
    lp = logp if logp.dtype == tp.float32 else logp.to(tp.float32)
    rp = ref_logp if ref_logp.dtype == tp.float32 else ref_logp.to(tp.float32)
    delta = tp.nan_to_num(
        lp - rp, nan=0.0, posinf=_K3_DELTA_CLIP, neginf=-_K3_DELTA_CLIP
    )
    if kl_type == "k1":
        return delta
    if kl_type == "k2":
        safe = delta.clamp(min=-_K3_DELTA_CLIP, max=_K3_DELTA_CLIP)
        return 0.5 * safe * safe
    safe_delta = delta.clamp(min=-_K3_DELTA_CLIP, max=_K3_DELTA_CLIP)
    value = tp.exp(-safe_delta) + safe_delta - 1.0
    if kl_type == "low_var_kl":
        return value.clamp(min=-10.0, max=10.0)
    return value.clamp(min=0.0, max=_K3_MAX_VALUE)
