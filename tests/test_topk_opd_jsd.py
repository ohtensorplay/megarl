# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Pillar 1: Chunked Top-K extraction, O(1)-VRAM Skew-JSD, Think/Reply token weights & Hybrid Off-Policy."""

from __future__ import annotations

import math
import subprocess
import sys

import pytest
import tensorplay as tp
import tensorplay.nn as nn
import tensorplay.nn.functional as F

from megarl import (
    RLBatch,
    RLSample,
    TrajectoryRecord,
    token_topk_logprobs_with_head,
    topk_skew_jsd_loss,
    topk_skew_jsd_loss_with_head,
)
from megarl.batching import collate, from_trajectory
from megarl.contracts import validate as validate_contract
from megarl.logprobs import token_logprobs_with_head
from megarl.reward import has_signal
from megarl.trainer import TensorPlayTrainer, TrainerConfig


def _dense_reference_topk_skew_jsd(
    hidden: tp.Tensor,
    head_weight: tp.Tensor,
    head_bias: tp.Tensor | None,
    teacher_topk_ids: tp.Tensor,
    teacher_topk_logprobs: tp.Tensor,
    token_weights: tp.Tensor,
    *,
    beta: float,
    temperature: float,
    logit_scale: float,
    scale_by_temp_sq: bool,
    causal_shift: bool,
    eps: float = 1e-7,
) -> tp.Tensor:
    """Naive full-tensor reference implementation for exact gradient verification."""
    work_h = hidden[:, :-1] if causal_shift else hidden
    work_ids = teacher_topk_ids[:, 1:] if causal_shift else teacher_topk_ids
    work_tlp = teacher_topk_logprobs[:, 1:] if causal_shift else teacher_topk_logprobs
    work_w = token_weights[:, 1:] if causal_shift else token_weights

    logits = F.linear(work_h, head_weight, head_bias).to(tp.float32) * (logit_scale / temperature)
    log_probs_all = F.log_softmax(logits, dim=-1)

    p_t_topk = tp.exp(work_tlp.to(tp.float32)).clamp(min=0.0, max=1.0)
    t_sum = p_t_topk.sum(dim=-1, keepdim=True)
    scale_t = tp.where(t_sum > (1.0 - eps), (1.0 - eps) / t_sum.clamp(min=1e-12), tp.ones_like(t_sum))
    p_t_topk = p_t_topk * scale_t
    p_t_tail = (1.0 - p_t_topk.sum(dim=-1, keepdim=True)).clamp(min=eps)
    p_t = tp.cat((p_t_topk, p_t_tail), dim=-1)
    log_p_t = tp.log(p_t.clamp(min=eps))

    s_topk_lp = tp.gather(log_probs_all, -1, work_ids.to(tp.long))
    p_s_topk = tp.exp(s_topk_lp)
    p_s_tail = (1.0 - p_s_topk.sum(dim=-1, keepdim=True)).clamp(min=eps)
    p_s = tp.cat((p_s_topk, p_s_tail), dim=-1)
    log_p_s = tp.cat((s_topk_lp, tp.log(p_s_tail)), dim=-1)

    if beta >= 1.0:
        div = (p_t * (log_p_t - log_p_s)).sum(dim=-1)
    elif beta <= 0.0:
        div = (p_s * (log_p_s - log_p_t)).sum(dim=-1)
    else:
        m = (beta * p_t + (1.0 - beta) * p_s).clamp(min=eps)
        log_m = tp.log(m)
        div = beta * (p_t * (log_p_t - log_m)).sum(dim=-1) + (1.0 - beta) * (p_s * (log_p_s - log_m)).sum(dim=-1)

    eff_w = work_w.to(tp.float32).clamp(min=0.0)
    denom = (eff_w > 0.0).to(tp.float32).sum().clamp(min=1.0)
    mult = (temperature**2) if scale_by_temp_sq else 1.0
    return (div * eff_w).sum() * (mult / denom)


@pytest.mark.parametrize("causal_shift", [True, False])
@pytest.mark.parametrize("temperature", [1.0, 1.5])
def test_token_topk_logprobs_with_head_exact_match_dense(causal_shift: bool, temperature: float) -> None:
    tp.manual_seed(11)
    B, T, H, V, K = 2, 7, 16, 48, 8
    hidden = tp.randn(B, T, H, dtype=tp.float32)
    ids = tp.randint(0, V, (B, T), dtype=tp.long)
    mask = tp.tensor([[0, 0, 1, 1, 1, 1, 0], [0, 1, 1, 1, 1, 0, 0]], dtype=tp.float32)
    head_w = tp.randn(V, H, dtype=tp.float32) * 0.2
    head_b = tp.randn(V, dtype=tp.float32) * 0.1
    logit_scale = 0.85

    tgt_lp, tk_ids, tk_lp = token_topk_logprobs_with_head(
        hidden,
        ids,
        head_w,
        top_k=K,
        mask=mask,
        head_bias=head_b,
        logit_scale=logit_scale,
        temperature=temperature,
        seq_chunk_size=3,
        causal_shift=causal_shift,
    )
    assert tuple(tgt_lp.shape) == (B, T)
    assert tuple(tk_ids.shape) == (B, T, K) and tk_ids.dtype == tp.int32
    assert tuple(tk_lp.shape) == (B, T, K) and tk_lp.dtype == tp.float32

    # Dense reference
    if causal_shift:
        raw_logits = F.linear(hidden[:, :-1], head_w, head_b) * (logit_scale / temperature)
        ref_ls = F.log_softmax(raw_logits, dim=-1)
        ref_tgt = tp.gather(ref_ls, -1, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
        ref_tk_lp, ref_tk_ids = tp.topk(ref_ls, K, dim=-1, largest=True, sorted=True)
        m_eff = mask[:, 1:]
        assert float(tgt_lp[:, 0].abs().max().item()) == 0.0
        assert float(tk_lp[:, 0].abs().max().item()) == 0.0
        got_tgt, got_ids, got_lp = tgt_lp[:, 1:], tk_ids[:, 1:], tk_lp[:, 1:]
    else:
        raw_logits = F.linear(hidden, head_w, head_b) * (logit_scale / temperature)
        ref_ls = F.log_softmax(raw_logits, dim=-1)
        ref_tgt = tp.gather(ref_ls, -1, ids.unsqueeze(-1)).squeeze(-1)
        ref_tk_lp, ref_tk_ids = tp.topk(ref_ls, K, dim=-1, largest=True, sorted=True)
        m_eff = mask
        got_tgt, got_ids, got_lp = tgt_lp, tk_ids, tk_lp

    # Active positions match dense log_softmax identically; inactive positions are strictly 0.
    active = m_eff > 0
    assert float(((got_tgt - ref_tgt).abs() * active.to(tp.float32)).max().item()) < 1e-5
    assert float(((got_lp - ref_tk_lp).abs() * active.unsqueeze(-1).to(tp.float32)).max().item()) < 1e-5
    assert bool((((got_ids.to(tp.long) == ref_tk_ids) | (~active.unsqueeze(-1))).all()).item())
    assert float((got_tgt.abs() * (~active).to(tp.float32)).max().item()) == 0.0

    # At temperature == 1.0, exact alignment with token_logprobs_with_head!
    if temperature == 1.0 and not causal_shift:
        ref_head_lp = token_logprobs_with_head(
            hidden, ids, head_w, mask=mask, head_bias=head_b, logit_scale=logit_scale, chunk_tokens=3
        )
        assert float((tgt_lp - ref_head_lp).abs().max().item()) < 1e-5

    # Compact bf16 topk_dtype option
    _, _, tk_lp_bf16 = token_topk_logprobs_with_head(
        hidden, ids, head_w, top_k=K, mask=mask, topk_dtype=tp.bfloat16, causal_shift=causal_shift
    )
    assert tk_lp_bf16.dtype == tp.bfloat16


@pytest.mark.parametrize("beta", [0.0, 0.1, 0.5, 0.9, 1.0])
@pytest.mark.parametrize("temperature", [1.0, 1.5])
def test_chunked_o1_vram_skew_jsd_exact_grads_vs_dense(beta: float, temperature: float) -> None:
    tp.manual_seed(29)
    B, T, H, V, K = 2, 9, 12, 40, 8
    h_student = tp.randn(B, T, H, dtype=tp.float32) * 0.5
    h_teacher = tp.randn(B, T, H, dtype=tp.float32) * 0.5
    w_student = tp.randn(V, H, dtype=tp.float32) * 0.2
    b_student = tp.randn(V, dtype=tp.float32) * 0.1
    w_teacher = tp.randn(V, H, dtype=tp.float32) * 0.2
    ids = tp.randint(0, V, (B, T), dtype=tp.long)
    mask = tp.tensor(
        [[0, 0, 1, 1, 1, 1, 1, 1, 0], [0, 1, 1, 1, 1, 1, 0, 0, 0]],
        dtype=tp.float32,
    )
    tok_w = tp.tensor(
        [[0.0, 0.0, 0.35, 0.35, 1.25, 1.25, 1.25, 1.25, 0.0],
         [0.0, 0.0, 0.0, 0.80, 1.20, 1.20, 0.0, 0.0, 0.0]],
        dtype=tp.float32,
    )
    logit_scale = 0.9

    _, tk_ids, tk_lp = token_topk_logprobs_with_head(
        h_teacher,
        ids,
        w_teacher,
        top_k=K,
        mask=mask,
        temperature=temperature,
        seq_chunk_size=3,
        causal_shift=True,
    )

    # 1) O(1)-VRAM chunked autograd
    h1 = h_student.clone().requires_grad_(True)
    w1 = w_student.clone().requires_grad_(True)
    b1 = b_student.clone().requires_grad_(True)
    loss_chunked, diag = topk_skew_jsd_loss_with_head(
        h1,
        w1,
        tk_ids,
        tk_lp,
        mask=mask,
        token_weights=tok_w,
        head_bias=b1,
        logit_scale=logit_scale,
        beta=beta,
        temperature=temperature,
        scale_by_temperature_sq=True,
        seq_chunk_size=3,
        causal_shift=True,
    )
    (loss_chunked * 1.7).backward()

    # 2) Naive dense full-tensor autograd reference
    h2 = h_student.clone().requires_grad_(True)
    w2 = w_student.clone().requires_grad_(True)
    b2 = b_student.clone().requires_grad_(True)
    loss_ref = _dense_reference_topk_skew_jsd(
        h2,
        w2,
        b2,
        tk_ids,
        tk_lp,
        mask * tok_w,
        beta=beta,
        temperature=temperature,
        logit_scale=logit_scale,
        scale_by_temp_sq=True,
        causal_shift=True,
    )
    (loss_ref * 1.7).backward()

    assert float((loss_chunked - loss_ref).abs().item()) < 1e-5
    assert float((diag["opd_topk_jsd"] - loss_ref.detach()).abs().item()) < 1e-5
    assert float((h1.grad - h2.grad).abs().max().item()) < 1e-4
    assert float((w1.grad - w2.grad).abs().max().item()) < 1e-4
    assert float((b1.grad - b2.grad).abs().max().item()) < 1e-4

    # 3) Raw-logits helper matches exact same value
    logits_raw = F.linear(h_student, w_student, b_student) * logit_scale
    loss_raw, _ = topk_skew_jsd_loss(
        logits_raw,
        tk_ids,
        tk_lp,
        mask=mask,
        token_weights=tok_w,
        beta=beta,
        temperature=temperature,
        scale_by_temperature_sq=True,
        seq_chunk_size=3,
        causal_shift=True,
    )
    assert float((loss_raw - loss_ref).abs().item()) < 1e-5


def test_step0_self_distill_zero_divergence_and_prefix_think_reply_masking() -> None:
    tp.manual_seed(43)
    B, T, H, V, K = 2, 8, 12, 32, 6
    hidden = tp.randn(B, T, H, dtype=tp.float32) * 0.4
    head_w = tp.randn(V, H, dtype=tp.float32) * 0.2
    ids = tp.randint(0, V, (B, T), dtype=tp.long)
    mask = tp.tensor([[0, 0, 1, 1, 1, 1, 1, 1], [0, 0, 1, 1, 1, 1, 1, 1]], dtype=tp.float32)

    # Teacher == Student -> Step-0 Skew-JSD MUST be strictly ~0.0 with ~0.0 gradients!
    _, tk_ids, tk_lp = token_topk_logprobs_with_head(
        hidden, ids, head_w, top_k=K, mask=mask, causal_shift=True
    )
    h_self = hidden.clone().requires_grad_(True)
    loss_self, _ = topk_skew_jsd_loss_with_head(
        h_self, head_w, tk_ids, tk_lp, mask=mask, beta=0.5, seq_chunk_size=3, causal_shift=True
    )
    loss_self.backward()
    assert float(loss_self.item()) < 1e-6
    assert float(h_self.grad.abs().max().item()) < 1e-5

    # Prefix-Guided + Think/Reply weighting: prefix tokens (weight=0.0) MUST get strictly 0 grad,
    # and scaling reply weight 1.25 vs 0.35 scales gradient proportionally.
    teacher_w = tp.randn(V, H, dtype=tp.float32) * 0.3
    _, tk_ids_t, tk_lp_t = token_topk_logprobs_with_head(
        hidden, ids, teacher_w, top_k=K, mask=mask, causal_shift=True
    )
    # Positions 0..1 prompt, 2..3 forced prefix (w=0.0), 4..5 think (w=0.35), 6..7 reply (w=1.25).
    tok_w = tp.tensor(
        [[0.0, 0.0, 0.0, 0.0, 0.35, 0.35, 1.25, 1.25],
         [0.0, 0.0, 0.0, 0.0, 0.35, 0.35, 1.25, 1.25]],
        dtype=tp.float32,
    )
    h_masked = hidden.clone().requires_grad_(True)
    loss_m, _ = topk_skew_jsd_loss_with_head(
        h_masked, head_w, tk_ids_t, tk_lp_t, mask=mask, token_weights=tok_w, beta=0.5, seq_chunk_size=2, causal_shift=True
    )
    loss_m.backward()
    # Note causal_shift=True: hidden[:, t-1] predicts position t.
    # Forced prefix is t=2,3 => hidden[:, 1] and hidden[:, 2] MUST have strictly 0 grad!
    assert float(h_masked.grad[:, 0:3].abs().max().item()) == 0.0
    # Think (t=4,5 -> hidden[:, 3:5]) and Reply (t=6,7 -> hidden[:, 5:7]) have non-zero grads!
    assert float(h_masked.grad[:, 3:5].abs().sum().item()) > 0.0
    assert float(h_masked.grad[:, 5:7].abs().sum().item()) > 0.0


class _TinyHeadLM(nn.Module):
    def __init__(self, vocab: int = 32, hidden: int = 16) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, hidden)
        self.proj = nn.Linear(hidden, hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward_hidden(self, input_ids: tp.Tensor) -> tp.Tensor:
        return F.silu(self.proj(self.emb(input_ids)))

    def forward(self, input_ids: tp.Tensor) -> tp.Tensor:
        return self.lm_head(self.forward_hidden(input_ids))


def test_mixed_on_policy_and_off_policy_batch_in_trainer() -> None:
    """Mixed on-policy + off-policy/prefix-guided + Base-anchor batch in TensorPlayTrainer."""
    assert hasattr(RLBatch, "teacher_topk_ids")

    tp.manual_seed(77)
    V, H, K = 32, 16, 6
    student = _TinyHeadLM(V, H)
    ref_model = _TinyHeadLM(V, H)
    teacher = _TinyHeadLM(V, H)
    with tp.no_grad():
        for p_s, p_r in zip(student.parameters(), ref_model.parameters()):
            p_r.copy_(p_s)

    prompt = [1, 2, 3]
    r0_ids = [4, 5, 6, 7]
    r1_ids = [8, 9, 10, 11, 12]
    r2_ids = [13, 14, 15]

    def _teacher_topk_for(p_ids, r_ids):
        seq = tp.tensor([p_ids + r_ids], dtype=tp.long)
        mask = tp.tensor([[0] * len(p_ids) + [1] * len(r_ids)], dtype=tp.float32)
        with tp.no_grad():
            th = teacher.forward_hidden(seq)
            t_lp, tk_ids, tk_lps = token_topk_logprobs_with_head(
                th, seq, teacher.lm_head.weight, top_k=K, mask=mask, causal_shift=True
            )
            sh = student.forward_hidden(seq)
            s_lp, _, _ = token_topk_logprobs_with_head(
                sh, seq, student.lm_head.weight, top_k=K, mask=mask, causal_shift=True
            )
        p = len(p_ids)
        return (
            s_lp[0, p:].tolist(),
            t_lp[0, p:].tolist(),
            tk_ids[0, p:].tolist(),
            tk_lps[0, p:].tolist(),
        )

    s0, t0, k0_ids, k0_lps = _teacher_topk_for(prompt, r0_ids)
    _, t1, k1_ids, k1_lps = _teacher_topk_for(prompt, r1_ids)
    s2, _, _, _ = _teacher_topk_for(prompt, r2_ids)

    # Row 0: on-policy OPD with Think/Reply token weights
    rec0 = TrajectoryRecord(
        request_id=1,
        prompt_len=len(prompt),
        token_ids=r0_ids,
        logprobs=s0,
        top_logprobs=[],
        policy_versions=[10] * len(r0_ids),
        reward=0.0,
        finish_reason=0,
        payload_handle=None,
        teacher_logprobs=t0,
        opd_weight=1.0,
        token_opd_weights=[0.35, 0.35, 1.25, 1.25],
        teacher_topk_ids=k0_ids,
        teacher_topk_logprobs=k0_lps,
        is_off_policy=False,
    )
    # Row 1: off-policy Teacher-Guided sequence with intentionally extreme old_logprobs (-50.0)
    # AND stale version 0 (trainer version is 10 -> staleness 10 > max_offpolicy_tokens=4!).
    # Must NOT blow up mean_ratio and MUST still train via Dense Top-K Skew-JSD + Base KL!
    rec1 = TrajectoryRecord(
        request_id=2,
        prompt_len=len(prompt),
        token_ids=r1_ids,
        logprobs=[-50.0] * len(r1_ids),
        top_logprobs=[],
        policy_versions=[0] * len(r1_ids),
        reward=0.0,
        finish_reason=0,
        payload_handle=None,
        teacher_logprobs=t1,
        opd_weight=1.0,
        token_opd_weights=[0.0, 0.0, 0.80, 1.20, 1.20],  # 2 forced prefix tokens masked!
        teacher_topk_ids=k1_ids,
        teacher_topk_logprobs=k1_lps,
        is_off_policy=True,
    )
    # Row 2: Base-anchor prompt (opd_weight=0.0, no teacher targets)
    rec2 = TrajectoryRecord(
        request_id=3,
        prompt_len=len(prompt),
        token_ids=r2_ids,
        logprobs=s2,
        top_logprobs=[],
        policy_versions=[10] * len(r2_ids),
        reward=0.0,
        finish_reason=0,
        payload_handle=None,
        opd_weight=0.0,
    )

    # Wire contract validation strips local-only fields cleanly!
    validate_contract(rec0)
    validate_contract(rec1)
    assert has_signal([rec0]) is True
    assert has_signal([rec1]) is True

    batch = collate([
        from_trajectory(rec0, prompt, reward=0.0),
        from_trajectory(rec1, prompt, reward=0.0),
        from_trajectory(rec2, prompt, reward=0.0),
    ])
    assert batch.is_off_policy == [False, True, False]
    assert batch.token_opd_weights is not None
    assert batch.teacher_topk_ids is not None and batch.teacher_topk_logprobs is not None

    cfg = TrainerConfig(
        device="cpu",
        learning_rate=1e-2,
        loss_type="gspo",
        importance_sampling_level="sequence",
        kl_coef=0.02,
        kl_type="low_var_kl",
        opd_kl_coef=0.5,
        opd_topk_coef=1.0,
        opd_jsd_beta=0.5,
        opd_temperature=1.0,
        opd_topk_chunk_tokens=4,
        allow_precomputed_teacher_logprobs=True,
        micro_batch_size=2,  # Splits [rec0, rec1] and [rec2] -> exercises _slice_batch_trimmed!
        max_offpolicy_tokens=4,
    )

    def _fused_fwd(model: _TinyHeadLM, tensors) -> tuple[tp.Tensor, tp.Tensor]:
        return (model.forward_hidden(tensors.input_ids), model.lm_head.weight)

    trainer = TensorPlayTrainer(
        student,
        cfg,
        forward_fn=_fused_fwd,
        ref_model=ref_model,
        ref_fn=_fused_fwd,
    )
    trainer.set_version(10)
    before = [p.detach().clone() for p in student.parameters()]
    metrics = trainer.update(batch, [0.0, 0.0, 0.0], clip_ratio=0.2, kl_coef=0.02)

    assert math.isfinite(metrics["train/loss"])
    assert math.isfinite(metrics["train/opd_topk_jsd"]) and metrics["train/opd_topk_jsd"] > 0.0
    # Off-policy row's -50.0 old_logprobs MUST NOT explode mean_ratio (stays ~1.0 on on-policy rows!)
    assert abs(metrics["train/mean_ratio"] - 1.0) < 0.05, metrics
    assert math.isfinite(metrics["train/kl"]) and metrics["train/kl"] < 1e-4, metrics
    after = [p.detach() for p in student.parameters()]
    assert sum(float((a - b).abs().sum().item()) for a, b in zip(after, before)) > 0.0

    # Pure off-policy batch (ALL rows is_off_policy=True) also updates cleanly with zero NaN!
    off_only = collate([from_trajectory(rec1, prompt, reward=0.0)])
    before_off = [p.detach().clone() for p in student.parameters()]
    m_off = trainer.update(off_only, [0.0], clip_ratio=0.2, kl_coef=0.02)
    assert math.isfinite(m_off["train/loss"])
    assert math.isfinite(m_off["train/opd_topk_jsd"]) and m_off["train/opd_topk_jsd"] > 0.0
    after_off = [p.detach() for p in student.parameters()]
    assert sum(float((a - b).abs().sum().item()) for a, b in zip(after_off, before_off)) > 0.0


def test_o1_vram_large_vocab_gpu_smoke_and_isolation() -> None:
    """Verify O(1)-VRAM chunked Top-K Skew-JSD at V=151,936 on GPU (if available) + clean import isolation."""
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import megarl; "
                "from megarl.logprobs import token_topk_logprobs_with_head; "
                "from megarl.losses.distill import topk_skew_jsd_loss_with_head; "
                "assert 'torch' not in sys.modules"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe.returncode == 0, f"Isolation probe failed: {probe.stderr}"

    if not tp.cuda.is_available():
        pytest.skip("CUDA/DCU not available for large-vocab VRAM smoke")

    tp.manual_seed(99)
    B, T, H, V, K = 2, 256, 512, 151_936, 32
    head_w = tp.randn(V, H, dtype=tp.bfloat16, device="cuda") * 0.02  # frozen LM head (~155 MB)
    hidden = (tp.randn(B, T, H, dtype=tp.bfloat16, device="cuda") * 0.1).requires_grad_(True)
    tk_ids = tp.randint(0, V, (B, T, K), dtype=tp.int32, device="cuda")
    tk_lps = tp.full((B, T, K), -math.log(K * 2), dtype=tp.bfloat16, device="cuda")
    mask = tp.ones((B, T), dtype=tp.float32, device="cuda")

    tp.cuda.empty_cache()
    base_mem = tp.cuda.memory_allocated()
    tp.cuda.reset_peak_memory_stats()
    loss, _ = topk_skew_jsd_loss_with_head(
        hidden,
        head_w,
        tk_ids,
        tk_lps,
        mask=mask,
        beta=0.5,
        seq_chunk_size=128,
        causal_shift=True,
    )
    loss.backward()
    peak_delta_mb = (tp.cuda.max_memory_allocated() - base_mem) / (1024**2)

    assert math.isfinite(float(loss.item())) and float(loss.item()) > 0.0
    assert hidden.grad is not None and bool(tp.isfinite(hidden.grad).all().item())
    assert float(hidden.grad.abs().sum().item()) > 0.0
    # Full [2, 255, 151936] FP32 logits + grad would exceed 1.2 GB; chunk=128 must stay << 600 MB!
    assert peak_delta_mb < 600.0, f"O(1)-VRAM breached: peak_delta={peak_delta_mb:.1f} MB"
