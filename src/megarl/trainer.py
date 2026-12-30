"""Production RL trainer on TensorPlay, built on the megaTrain core.

megaRL owns the RL semantics — policy objectives, advantages, staleness,
adaptive KL, distillation/DPO state — while :class:`megatrain.BaseTrainer`
owns the generic training step: FSDP/compile integration, autocast +
GradScaler, gradient accumulation with ``no_sync``, gradient clipping,
optimizer/scheduler stepping and atomic checkpoint/resume.

The controller-facing contract is unchanged (``set_version`` / ``update`` /
``dpo_update`` / ``save_checkpoint`` / ``load_checkpoint`` and the duck-typed
``optimizer``/``step_count`` attributes). Checkpoints additionally carry the
rollout prompt cursor and the published model version so a resumed controller
does not replay consumed prompts against a stale engine.

Staleness is *enforced*, not merely observed: tokens produced more than
``max_offpolicy_tokens`` policy versions ago are masked out of the loss. That
makes the single typed knob in ``devdocs/architecture.md`` §1 real instead of a
telemetry-only counter.
"""

from __future__ import annotations

from contextlib import nullcontext
import dataclasses
import inspect
from pathlib import Path
from typing import Any, Callable

import tensorplay as tp

from megatrain import BaseTrainer, MicroBatchItem
from megatrain import TrainerConfig as CoreTrainerConfig
from megatrain.trainer import MANIFEST

from .advantages import gae_advantages, token_rewards
from .batching import RLBatch
from megatrain.alignment import dpo_loss, sequence_logprobs

DPO_LOSS_TYPES = ("sigmoid", "ipo")
from .kl import KL_ESTIMATORS, approx_kl
from .losses import (
    LOSS_REGISTRY,
    TensorBatch,
    is_row_normalized,
    policy_loss,
    token_logprobs as rl_token_logprobs,
    token_logprobs_with_head as rl_token_logprobs_with_head,
)
from .stateless_adam import StatelessAdam


def _policy_accepts_routed_experts(policy: Any) -> bool:
    """Return True if ``policy.forward`` accepts a ``routed_experts`` keyword."""
    fn = getattr(policy, "forward", policy)
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD or param.name == "routed_experts":
            return True
    return False


@dataclasses.dataclass(frozen=True, slots=True)
class TrainerConfig(CoreTrainerConfig):
    """megaTrain's backend config plus the RL objective knobs.

    Inheriting rather than copying means every new core field (device, AMP,
    FSDP, compile, checkpointing, gradient clipping, ...) is available here the
    moment megaTrain adds it, and ``BaseTrainer`` reads the very same object.
    """

    max_offpolicy_tokens: int = 4
    """Single staleness budget, in policy versions, enforced in the loss mask."""
    # Algorithm selection. One implementation per algorithm lives in losses.py;
    # the trainer only supplies data and normalizers.
    loss_type: str = "grpo"
    """Any registered loss in ``megarl.losses.LOSS_REGISTRY`` (grpo | bnpo |
    dr_grpo | dapo | gspo | ppo | cispo | sapo | luspo | vespo | diffu_grpo |
    wd1 | reverse_kl | opd, or custom ``@register_loss`` plugins)."""
    epsilon_low: float = 0.2
    epsilon_high: float | None = None
    """DAPO clip-higher upper bound; defaults to ``epsilon_low`` (5.0 for cispo)."""
    delta: float | None = None
    """Optional two-sided upper clip on the ratio (INTELLECT-2)."""
    importance_sampling_level: str = "token"
    """token | sequence (GSPO). LUSPO expects sequence-level ratios."""
    max_completion_length: int | None = None
    """Fixed normalizer for Dr.GRPO; defaults to the batch's max length."""
    sapo_temperature_pos: float = 1.0
    sapo_temperature_neg: float = 1.05
    vespo_k_pos: float = 2.0
    vespo_lambda_pos: float = 3.0
    vespo_k_neg: float = 3.0
    vespo_lambda_neg: float = 2.0
    off_policy_threshold: float | None = None
    """DeepSeek-V3.2 off-policy sequence mask threshold (delta)."""
    wd1_temperature: float = 1.0
    """ψ in wd1's w+/w- weights; used only by ``loss_type='wd1'``."""
    kl_coef: float = 0.0
    """Reward-penalty KL to the reference model (or behavior policy by default)."""
    kl_type: str = "k3"
    """KL estimator: k1 | k2 | k3 | low_var_kl (Schulman k3 is the default)."""
    adaptive_kl: bool = False
    target_kl: float = 0.06
    kl_horizon: int = 10000
    entropy_coef: float = 0.0
    distill_kl_type: str = "k1"
    """Estimator for loss_type='reverse_kl'/'opd'; k1 is the score function."""
    opd_kl_coef: float = 0.0
    """Orthogonal on-policy distillation: A -= coef * (student - teacher)."""
    opd_estimator: str = "k1"
    """Estimator used by the OPD advantage reward (default: unbiased k1)."""
    allow_precomputed_teacher_logprobs: bool = True
    """Allow phase-separated OPD where `teacher_logprobs` are precomputed on the batch
    instead of holding a live `teacher_model` in HBM simultaneously."""
    opd_advantage_clip: float = 5.0
    """Symmetric clamp `[-clip, +clip]` on per-token OPD advantage bonus (0 disables)."""
    opd_topk_coef: float = 0.0
    """Weight on O(1)-VRAM Dense Top-K Generalized Skew-JSD distillation loss (0 disables)."""
    opd_jsd_beta: float = 0.5
    """Skew-JSD beta in [0, 1]: 0.0=RKL, 0.1=Skew-RKL, 0.5=JSD, 0.9=Skew-FKL, 1.0=FKL."""
    opd_temperature: float = 1.0
    """Softmax temperature tau > 0 for Dense Top-K Skew-JSD distillation."""
    opd_scale_by_temp_sq: bool = True
    """Multiply Dense Top-K Skew-JSD loss by tau^2 (Hinton KD gradient scaling)."""
    opd_topk_chunk_tokens: int = 128
    """Active-token chunk size for O(1)-VRAM Top-K Skew-JSD forward/backward."""
    dpo_beta: float = 0.1
    dpo_loss_type: str = "sigmoid"
    """sigmoid (DPO/cDPO) | ipo."""
    dpo_label_smoothing: float = 0.0
    dpo_length_normalize: bool = False
    """IPO length normalization: divide summed logps by response length."""
    advantage_estimator: str = "grpo"
    """grpo | rloo | reinforce, used by the controller when scoring groups."""
    scale_rewards: str = "group"
    """group (GRPO) | batch (PPO-lite) | none (Dr.GRPO)."""
    gamma: float = 0.99
    lam: float = 0.95
    value_coef: float = 0.0
    clip_value: float = 0.2
    """PPO value-loss coefficient and optional value clipping range."""
    is_mode: str | None = None
    """Train/inference logprob correction: token_truncate | token_mask |
    sequence_truncate | sequence_mask. None disables correction."""
    is_clip_min: float = 0.0
    is_clip_max: float = 3.0
    micro_batch_size: int | None = None
    """Maximum trajectories per forward/backward micro-batch (bounds peak VRAM
    regardless of ``group_size * prompts_per_step``). ``None`` falls back to
    ``gradient_accumulation_steps``."""
    log_ratio_clip: float = 5.0
    """Symmetric clamp applied to ``log(pi_new / pi_old)`` before ``exp()``."""
    chunk_tokens: int = 512
    """Token chunk size for memory-bounded LM-head / log-prob computation."""
    # megaRL's historical default was 1e-6; keep it while inheriting the
    # core field so BaseTrainer still sees one config object.
    learning_rate: float = 1e-6


class AdaptiveKLController:
    """Clamped proportional KL controller, stateful across steps."""

    def __init__(self, coef: float, target: float, horizon: int) -> None:
        self.coef = coef
        self.target = target
        self.horizon = horizon

    def update(self, kl: float) -> float:
        if kl > self.target * 1.5:
            self.coef *= 1.5
        elif kl < self.target / 1.5:
            self.coef /= 1.5
        # Clamp the multiplicative step so a single spike cannot explode the coef.
        self.coef = max(self.coef / 2.0, min(self.coef * 2.0, self.coef))
        return self.coef

    def state_dict(self) -> dict:
        return {"coef": self.coef, "target": self.target, "horizon": self.horizon}

    def load_state_dict(self, state: dict) -> None:
        self.coef = float(state["coef"])
        self.target = float(state["target"])
        self.horizon = int(state["horizon"])


class TensorPlayTrainer(BaseTrainer):
    """Real policy-gradient trainer: megaTrain's step loop + RL's objective.

    ``policy`` must be a TensorPlay module whose ``__call__(input_ids)`` returns
    logits shaped ``[B, L, vocab]``. ``forward_fn`` can override the call when a
    model needs extra arguments (e.g. vision features); it receives the full
    :class:`megarl.losses.TensorBatch` so packed/varlen models can read
    ``attention_mask``, ``position_ids`` and ``cu_seqlens``.

    Frozen models (``ref_model``, ``teacher_model``) are never optimized or
    checkpointed. ``value_model`` (PPO) shares the optimizer with the policy and
    is stored next to it in every checkpoint.
    """

    tensor_batch_cls = TensorBatch

    def __init__(
        self,
        policy: Any,
        config: TrainerConfig | None = None,
        *,
        optimizer: Any | None = None,
        forward_fn: Callable[[Any, TensorBatch], Any] | None = None,
        value_model: Any | None = None,
        value_fn: Callable[[Any, TensorBatch], Any] | None = None,
        ref_model: Any | None = None,
        ref_fn: Callable[[Any, TensorBatch], Any] | None = None,
        teacher_model: Any | None = None,
        teacher_fn: Callable[[Any, TensorBatch], Any] | None = None,
        scheduler: Any | None = None,
    ) -> None:
        cfg = config or TrainerConfig()
        if cfg.gradient_accumulation_steps < 1:
            raise ValueError("gradient_accumulation_steps must be >= 1")
        if cfg.micro_batch_size is not None and cfg.micro_batch_size < 1:
            raise ValueError("micro_batch_size must be >= 1")
        if cfg.log_ratio_clip <= 0.0:
            raise ValueError("log_ratio_clip must be > 0")
        if cfg.chunk_tokens < 1:
            raise ValueError("chunk_tokens must be >= 1")
        if cfg.opd_advantage_clip < 0.0:
            raise ValueError("opd_advantage_clip must be >= 0")
        if cfg.opd_topk_coef < 0.0:
            raise ValueError("opd_topk_coef must be >= 0")
        if not (0.0 <= cfg.opd_jsd_beta <= 1.0):
            raise ValueError("opd_jsd_beta must be in [0.0, 1.0]")
        if cfg.opd_temperature <= 0.0:
            raise ValueError("opd_temperature must be > 0")
        if cfg.opd_topk_chunk_tokens < 1:
            raise ValueError("opd_topk_chunk_tokens must be >= 1")
        if cfg.loss_type not in LOSS_REGISTRY:
            raise ValueError(f"unknown loss_type: {cfg.loss_type}")
        if cfg.importance_sampling_level not in ("token", "sequence"):
            raise ValueError("importance_sampling_level must be token or sequence")
        if cfg.advantage_estimator not in ("grpo", "rloo", "reinforce"):
            raise ValueError(f"unknown advantage_estimator: {cfg.advantage_estimator}")
        if cfg.scale_rewards not in ("group", "batch", "none"):
            raise ValueError(f"unknown scale_rewards: {cfg.scale_rewards}")
        for name in ("kl_type", "opd_estimator", "distill_kl_type"):
            if getattr(cfg, name) not in KL_ESTIMATORS:
                raise ValueError(f"unknown {name}: {getattr(cfg, name)}")
        if cfg.dpo_loss_type not in DPO_LOSS_TYPES:
            raise ValueError(f"unknown dpo_loss_type: {cfg.dpo_loss_type}")
        if (
            cfg.loss_type in ("reverse_kl", "opd")
            and teacher_model is None
            and not cfg.allow_precomputed_teacher_logprobs
        ):
            raise ValueError(f"loss_type='{cfg.loss_type}' requires a teacher_model")
        if (
            cfg.opd_kl_coef > 0
            and teacher_model is None
            and not cfg.allow_precomputed_teacher_logprobs
        ):
            raise ValueError("opd_kl_coef > 0 requires a teacher_model")
        if cfg.loss_type == "ppo" and value_model is None:
            raise ValueError("loss_type='ppo' requires a value_model")
        if cfg.compile_policy and forward_fn is not None:
            # megaTrain compiles the ids-only policy path; a custom forward that
            # needs extra batch fields cannot be captured by that signature.
            raise ValueError(
                "compile_policy requires the default policy(input_ids) forward; "
                "custom forward_fn only runs uncompiled"
            )

        # PPO optimizes the critic jointly with the policy; dedupe parameters in
        # case the value head shares a backbone with the policy.
        params: list = []
        seen: set[int] = set()
        candidates = list(policy.parameters()) + (
            list(value_model.parameters()) if value_model is not None else []
        )
        for candidate in candidates:
            if id(candidate) not in seen:
                seen.add(id(candidate))
                params.append(candidate)
        if optimizer is None:
            if cfg.optimizer_kind == "stateless_adam":
                optimizer = StatelessAdam(
                    params,
                    lr=cfg.learning_rate,
                    betas=cfg.adam_betas,
                    eps=cfg.adam_eps,
                    weight_decay=cfg.weight_decay,
                    bias_correction=cfg.stateless_bias_correction,
                )
            else:
                optimizer = tp.optim.AdamW(
                    params,
                    lr=cfg.learning_rate,
                    betas=cfg.adam_betas,
                    eps=cfg.adam_eps,
                    weight_decay=cfg.weight_decay,
                )

        # R3 MoE Router Replay: when policy.forward accepts ``routed_experts``
        # and no custom forward_fn / compile_policy was set, forward the
        # rollout-recorded expert ids automatically (zero cost for dense models).
        if (
            forward_fn is None
            and not cfg.compile_policy
            and _policy_accepts_routed_experts(policy)
        ):
            def _replay_forward(model: Any, tensors: TensorBatch) -> Any:
                if tensors.routed_experts is not None:
                    return model(
                        tensors.input_ids, routed_experts=tensors.routed_experts
                    )
                return model(tensors.input_ids)

            forward_fn = _replay_forward

        # BaseTrainer owns seeding, device/AMP setup, optimizer/scheduler state,
        # FSDP/compile and checkpoint publication.
        super().__init__(
            policy,
            cfg,
            optimizer=optimizer,
            forward_fn=forward_fn,
            teacher_model=teacher_model,
            teacher_fn=teacher_fn,
            scheduler=scheduler,
        )

        self.value_model = value_model
        self.value_fn = value_fn or (lambda model, tensors: model(tensors.input_ids))
        self.ref_model = ref_model
        self.ref_fn = ref_fn or (lambda model, tensors: model(tensors.input_ids))
        # ``config`` is the same object BaseTrainer reads; ``rl_config`` is the
        # explicit RL-facing alias used by callers and documentation.
        self.rl_config = cfg
        self.version = 0
        self.adaptive_kl = (
            AdaptiveKLController(cfg.kl_coef, cfg.target_kl, cfg.kl_horizon)
            if cfg.adaptive_kl
            else None
        )

    # -- megaTrain hooks ------------------------------------------------
    def _needs_auto_teacher(self) -> bool:
        return self.teacher_model is not None and (
            self.config.loss_type in ("reverse_kl", "opd")
            or self.config.opd_kl_coef > 0
        )

    def _slice_batch(self, batch: RLBatch, start: int, stop: int) -> RLBatch:
        return _slice_batch(batch, start, stop)

    def _micro_spans(self, batch_size: int) -> list[tuple[int, int]]:
        """Partition ``batch_size`` rows into VRAM-bounded micro-batch spans."""
        if batch_size <= 0:
            return []
        cfg = self.config
        if cfg.micro_batch_size is not None:
            mbs = max(1, int(cfg.micro_batch_size))
            n_by_mbs = (batch_size + mbs - 1) // mbs
            n = max(n_by_mbs, min(cfg.gradient_accumulation_steps, batch_size))
        else:
            n = min(cfg.gradient_accumulation_steps, batch_size)
        size = (batch_size + n - 1) // n
        return [
            (start, min(start + size, batch_size))
            for start in range(0, batch_size, size)
        ]

    @staticmethod
    def _logprobs(
        logits: Any,
        input_ids: Any,
        *,
        mask: Any | None = None,
        chunk_tokens: int = 512,
        head_weight: Any | None = None,
        head_bias: Any | None = None,
        logit_scale: float = 1.0,
        causal_shift: bool = True,
    ) -> Any:
        """Chunked float32 per-token log-probabilities from logits or ``(hidden, head)``."""
        do_shift = causal_shift and logits.ndim >= 3 and int(logits.shape[1]) > 1
        lp_logits = logits[:, :-1] if do_shift else logits
        lp_ids = input_ids[:, 1:] if do_shift else input_ids
        lp_mask = mask[:, 1:] if (do_shift and mask is not None) else mask
        if head_weight is not None:
            out = rl_token_logprobs_with_head(
                lp_logits,
                lp_ids,
                head_weight,
                mask=lp_mask,
                head_bias=head_bias,
                logit_scale=logit_scale,
                chunk_tokens=chunk_tokens,
            )
        else:
            out = rl_token_logprobs(
                lp_logits, lp_ids, mask=lp_mask, chunk_tokens=chunk_tokens
            )
        if do_shift:
            pad0 = tp.zeros(
                (int(out.shape[0]), 1), dtype=out.dtype, device=out.device
            )
            return tp.cat((pad0, out), dim=1)
        return out

    def _keep_tokens(self, batch: RLBatch) -> int:
        """Accumulation weight unit for one (micro)batch.

        megaTrain normalizes each microbatch by ``keep_i / sum(keep)``. The RL
        objectives need two different units, so this hook encodes them:

        * row-normalized losses (GRPO/SAPO/LUSPO/Dr.GRPO/GSPO) are weighted by row
          count, because their loss is a mean over rows;
        * every token-normalized objective (BNPO, DAPO, CISPO, VESPO, PPO,
          reverse-KL/OPD) is weighted by its fresh valid token count. Summing
          those shares reproduces the global-token denominator exactly while
          keeping each microbatch's graph private.
        """
        if is_row_normalized(self.config.loss_type):
            return int(batch.size)
        return self._fresh_token_count(batch)

    def _keep_tokens_tensors(self, tensors) -> int:
        """Tensor-path counterpart of :meth:`_keep_tokens` (data-plane batches)."""
        if is_row_normalized(self.config.loss_type):
            return int(tensors.input_ids.shape[0])
        versions = getattr(tensors, "versions", None)
        keep = tensors.loss_mask
        if versions is None:
            return int(keep[:, 1:].sum().flatten()[0])
        fresh = (~((self.version - versions) > self.config.max_offpolicy_tokens)).to(
            keep.dtype
        )
        return int((keep * fresh).sum().flatten()[0])

    # -- RL helpers -----------------------------------------------------
    def set_version(self, version: int) -> None:
        """Called by the controller before each update so staleness is exact."""
        self.version = int(version)

    def _fresh_token_count(self, batch: RLBatch) -> int:
        """Valid, non-stale, non-padding tokens in one batch."""
        return sum(
            1
            for mask_row, version_row in zip(batch.loss_mask, batch.versions)
            for keep, version in zip(mask_row, version_row)
            if keep and self.version - version <= self.config.max_offpolicy_tokens
        )

    @staticmethod
    def _unpack_forward_output(raw: Any) -> tuple[Any, Any | None, Any | None, float]:
        """Support either raw ``logits`` or ``(hidden, head_weight[, head_bias[, logit_scale]])``."""
        if isinstance(raw, tuple) and 2 <= len(raw) <= 4:
            hidden = raw[0]
            head_weight = raw[1]
            head_bias = raw[2] if len(raw) >= 3 else None
            logit_scale = float(raw[3]) if len(raw) >= 4 else 1.0
            return hidden, head_weight, head_bias, logit_scale
        return raw, None, None, 1.0

    def _ref_logprobs(self, tensors: TensorBatch) -> Any:
        raw = self.ref_fn(self.ref_model, tensors)
        out, hw, hb, ls = self._unpack_forward_output(raw)
        return self._logprobs(
            out,
            tensors.input_ids,
            mask=tensors.loss_mask,
            chunk_tokens=self.config.chunk_tokens,
            head_weight=hw,
            head_bias=hb,
            logit_scale=ls,
            causal_shift=self.config.loss_type not in ("diffu_grpo", "wd1"),
        )

    def _teacher_logprobs(self, tensors: TensorBatch) -> Any:
        raw = self.teacher_fn(self.teacher_model, tensors)
        out, hw, hb, ls = self._unpack_forward_output(raw)
        return self._logprobs(
            out,
            tensors.input_ids,
            mask=tensors.loss_mask,
            chunk_tokens=self.config.chunk_tokens,
            head_weight=hw,
            head_bias=hb,
            logit_scale=ls,
            causal_shift=self.config.loss_type not in ("diffu_grpo", "wd1"),
        )

    def _value_preds(self, tensors: TensorBatch) -> Any:
        return self.value_fn(self.value_model, tensors)

    def _chunked_row_eval(
        self,
        batch: RLBatch,
        spans: list[tuple[int, int]],
        fn: Callable[[TensorBatch], Any],
    ) -> Any:
        """Run a frozen ``[B, L]`` forward micro-batch by micro-batch.

        Prevents frozen ref/teacher/value passes from allocating full-batch
        ``[B, L, vocab]`` logits when ``group_size * prompts_per_step`` is large.
        """
        device = self.config.device
        if len(spans) <= 1:
            micro_t = self.tensor_batch_cls(batch, device=device)
            out = fn(micro_t)
            del micro_t
            return out
        parts: list[Any] = []
        full_len = int(batch.max_len)
        can_trim = type(batch) is RLBatch
        for start, stop in spans:
            sub = (
                _slice_batch_trimmed(batch, start, stop)
                if can_trim
                else self._slice_batch(batch, start, stop)
            )
            micro_t = self.tensor_batch_cls(sub, device=device)
            chunk = fn(micro_t)
            if chunk.dtype != tp.float32:
                chunk = chunk.to(tp.float32)
            cur_len = int(chunk.shape[1]) if len(chunk.shape) >= 2 else full_len
            if len(chunk.shape) >= 2 and cur_len < full_len:
                pad_shape = (int(chunk.shape[0]), full_len - cur_len) + tuple(
                    int(d) for d in chunk.shape[2:]
                )
                chunk = tp.cat(
                    [chunk, tp.zeros(pad_shape, dtype=chunk.dtype, device=chunk.device)],
                    dim=1,
                )
            parts.append(chunk)
            del micro_t, sub, chunk
        return tp.cat(parts, dim=0)

    def _rl_aux(
        self,
        batch: RLBatch,
        advantages: Any,
        *,
        kl_coef: float,
        spans: list[tuple[int, int]] | None = None,
    ) -> tuple[dict, int, Any, Any, Any]:
        """Build the per-row tensors and scalars the RL objective needs.

        Returns ``(aux, global_tokens, old_logprobs, teacher_logprobs,
        metric_mask)``. Frozen forwards run micro-batched under ``no_grad`` so
        peak VRAM stays strictly bounded by ``micro_batch_size``, and every
        compact ``[B, L]`` tensor is handed to the training loop via ``aux``.
        """
        cfg = self.config
        device = cfg.device
        eval_spans = spans if spans is not None else self._micro_spans(batch.size)
        tensors = self.tensor_batch_cls(batch, device=device)
        aux: dict[str, Any] = {}
        teacher_full = None
        all_zero_opd_weights = (
            bool(batch.opd_weights)
            and all(float(w) == 0.0 for w in batch.opd_weights)
        )
        need_teacher_for_loss = cfg.loss_type in ("reverse_kl", "opd")
        need_teacher_for_bonus = cfg.opd_kl_coef > 0 and not all_zero_opd_weights
        if need_teacher_for_loss or need_teacher_for_bonus:
            if tensors.teacher_logprobs is not None:
                teacher_full = tensors.teacher_logprobs
            elif self.teacher_model is not None:
                with tp.no_grad():
                    teacher_full = self._chunked_row_eval(
                        batch, eval_spans, self._teacher_logprobs
                    )
            elif need_teacher_for_loss and all_zero_opd_weights:
                teacher_full = tp.zeros_like(tensors.old_logprobs)
            else:
                raise ValueError(
                    "OPD / reverse_kl requires either teacher_model or precomputed batch.teacher_logprobs"
                )
            aux["teacher_logprobs"] = teacher_full
        if (kl_coef or cfg.kl_coef) > 0 and self.ref_model is not None:
            ref_is_cm = hasattr(self.ref_model, "__enter__") and hasattr(
                self.ref_model, "__exit__"
            )
            ref_cm = self.ref_model if ref_is_cm else nullcontext()
            was_training = bool(getattr(self.policy, "training", False))
            if ref_is_cm and callable(getattr(self.policy, "eval", None)):
                self.policy.eval()
            try:
                with ref_cm, tp.no_grad():
                    aux["ref_logprobs"] = self._chunked_row_eval(
                        batch, eval_spans, self._ref_logprobs
                    )
            finally:
                if ref_is_cm and was_training and callable(getattr(self.policy, "train", None)):
                    self.policy.train(True)

        old_full = None
        opd_bonus = None
        opd_weight_col = None
        eff_opd_tok_w = None
        if need_teacher_for_bonus and teacher_full is not None:
            old_full = tensors.old_logprobs
            # OPD is orthogonal to the base estimator:
            # For k1: A' = A - coef * (old_lp - teacher_lp) = A + coef * (teacher_lp - old_lp).
            opd_bonus = -cfg.opd_kl_coef * approx_kl(
                old_full, teacher_full, kl_type=cfg.opd_estimator
            )
            if cfg.opd_advantage_clip > 0.0:
                clip_v = float(cfg.opd_advantage_clip)
                opd_bonus = tp.nan_to_num(
                    opd_bonus, nan=0.0, posinf=clip_v, neginf=-clip_v
                ).clamp(-clip_v, clip_v)
            if tensors.opd_weights is not None:
                opd_weight_col = tensors.opd_weights.unsqueeze(-1)
                opd_bonus = opd_bonus * opd_weight_col
            if tensors.token_opd_weights is not None:
                eff_opd_tok_w = tensors.token_opd_weights
                opd_bonus = opd_bonus * eff_opd_tok_w
            if tensors.is_off_policy is not None:
                opd_bonus = opd_bonus * (~tensors.is_off_policy).to(opd_bonus.dtype).unsqueeze(-1)
            opd_bonus = opd_bonus * tensors.loss_mask

        fresh = (~((self.version - tensors.versions) > cfg.max_offpolicy_tokens)).to(
            tensors.loss_mask.dtype
        )
        # Off-policy / teacher-guided rows are never dropped by on-policy version staleness.
        if tensors.is_off_policy is not None:
            fresh = tp.where(
                tensors.is_off_policy.unsqueeze(-1),
                tp.ones_like(fresh),
                fresh,
            )
        if need_teacher_for_loss and tensors.opd_weights is not None:
            fresh = fresh * tensors.opd_weights.unsqueeze(-1)
        if need_teacher_for_loss and tensors.token_opd_weights is not None:
            fresh = fresh * tensors.token_opd_weights
        aux["extra_mask"] = fresh
        metric_mask = tensors.loss_mask * fresh

        if cfg.loss_type == "ppo":
            # GAE uses the staleness-masked reward stream; the loss additionally
            # re-applies ``fresh`` through ``extra_mask``. Values are read once
            # under no_grad for the advantage estimate; the value *loss* is
            # recomputed per microbatch by the injected loss wrapper so gradient
            # accumulation never backpropagates through a shared graph twice.
            gae_mask = metric_mask
            with tp.no_grad():
                values_full = self._chunked_row_eval(
                    batch, eval_spans, self._value_preds
                )
            if tuple(values_full.shape) != tuple(gae_mask.shape):
                raise ValueError("value_fn must return one value per token, shape [B, L]")
            bootstrap = tp.zeros((batch.size, 1), dtype=gae_mask.dtype, device=device)
            reward_tokens = token_rewards(
                tp.tensor(batch.rewards, dtype=tp.float32, device=device), gae_mask
            )
            adv_full, returns_full = gae_advantages(
                reward_tokens,
                tp.cat([values_full, bootstrap], dim=-1),
                gae_mask,
                gamma=cfg.gamma,
                lam=cfg.lam,
            )
            # The helpers materialize host lists; move the results back once.
            adv_full = tp.tensor(adv_full.tolist(), dtype=tp.float32, device=device)
            returns_full = tp.tensor(returns_full.tolist(), dtype=tp.float32, device=device)
            if opd_bonus is not None:
                adv_full = adv_full + opd_bonus
            aux["advantages"] = adv_full
            aux["returns"] = returns_full
        else:
            adv = [float(a) for a in advantages]
            if len(adv) != batch.size:
                raise ValueError(f"advantages/rows mismatch: {len(adv)} vs {batch.size}")
            adv_full = tp.tensor(adv, dtype=tp.float32, device=device)
            if opd_bonus is not None:
                adv_full = adv_full.unsqueeze(-1) + opd_bonus
            aux["advantages"] = adv_full
        del tensors
        opd_metric_mask = (
            metric_mask * opd_weight_col if opd_weight_col is not None else metric_mask
        )
        if eff_opd_tok_w is not None:
            opd_metric_mask = opd_metric_mask * eff_opd_tok_w
        return aux, self._fresh_token_count(batch), old_full, teacher_full, opd_metric_mask

    def _loss_kwargs(self, *, clip_ratio: float, kl_coef: float) -> dict[str, Any]:
        cfg = self.config
        low = cfg.epsilon_low if cfg.epsilon_low != 0.2 else clip_ratio
        high = cfg.epsilon_high if cfg.epsilon_high is not None else (
            None if cfg.loss_type == "cispo" else low
        )
        coef = self.adaptive_kl.coef if self.adaptive_kl else (kl_coef or cfg.kl_coef)
        is_level = (
            "sequence"
            if cfg.loss_type == "gspo"
            else cfg.importance_sampling_level
        )
        return {
            "loss_type": cfg.loss_type,
            "epsilon_low": low,
            "epsilon_high": high,
            "importance_sampling_level": is_level,
            "delta": cfg.delta,
            "kl_coef": coef,
            "entropy_coef": cfg.entropy_coef,
            "is_mode": cfg.is_mode,
            "is_clip_min": cfg.is_clip_min,
            "is_clip_max": cfg.is_clip_max,
            "max_completion_length": cfg.max_completion_length,
            # The token-normalized losses divide by this microbatch's mask; the
            # core's fresh-token weighting then reconstructs the full-window
            # denominator without a shared graph or double normalization.
            "global_token_count": None,
            "sapo_temperature_pos": cfg.sapo_temperature_pos,
            "sapo_temperature_neg": cfg.sapo_temperature_neg,
            "vespo_k_pos": cfg.vespo_k_pos,
            "vespo_lambda_pos": cfg.vespo_lambda_pos,
            "vespo_k_neg": cfg.vespo_k_neg,
            "vespo_lambda_neg": cfg.vespo_lambda_neg,
            "off_policy_threshold": cfg.off_policy_threshold,
            "wd1_temperature": cfg.wd1_temperature,
            "value_coef": cfg.value_coef,
            "clip_value": cfg.clip_value,
            "kl_type": cfg.kl_type,
            "distill_kl_type": cfg.distill_kl_type,
            "log_ratio_clip": cfg.log_ratio_clip,
            "chunk_tokens": cfg.chunk_tokens,
            "opd_topk_coef": cfg.opd_topk_coef,
            "opd_jsd_beta": cfg.opd_jsd_beta,
            "opd_temperature": cfg.opd_temperature,
            "opd_scale_by_temp_sq": cfg.opd_scale_by_temp_sq,
            "opd_topk_chunk_tokens": cfg.opd_topk_chunk_tokens,
        }

    def _rl_loss(self, logits, tensors: TensorBatch, *, advantages, **kwargs):
        """Injected objective: :func:`policy_loss` plus the PPO critic forward.

        The critic is evaluated on the current microbatch so its graph is
        private to that microbatch; that keeps gradient accumulation exact and
        memory-bounded instead of backpropagating through one shared full-batch
        graph several times.
        """
        if self.config.loss_type == "ppo":
            if "returns" not in kwargs:
                raise ValueError("loss_type='ppo' requires per-token returns")
            kwargs["value_preds"] = self._value_preds(tensors)
        out, hw, hb, ls = self._unpack_forward_output(logits)
        if hw is not None:
            kwargs["head_weight"] = hw
            kwargs["head_bias"] = hb
            kwargs["logit_scale"] = ls
        if "causal_shift" not in kwargs:
            kwargs["causal_shift"] = self.config.loss_type not in ("diffu_grpo", "wd1")
        return policy_loss(out, tensors, advantages, **kwargs)

    def _microbatch_rl_step(
        self,
        batch: RLBatch,
        *,
        spans: list[tuple[int, int]],
        loss_kwargs: dict[str, Any],
        aux: dict[str, Any],
        dry_run: bool = False,
    ) -> dict[str, float]:
        """Memory-bounded micro-batched RL step delegating execution to ``StepExecutor``."""
        cfg = self.config
        device = cfg.device
        batch_size = int(batch.size)
        full_len = int(batch.max_len)
        single_micro = len(spans) == 1

        can_trim = type(batch) is RLBatch
        micros = (
            [batch]
            if single_micro
            else [
                _slice_batch_trimmed(batch, s, e)
                if can_trim
                else self._slice_batch(batch, s, e)
                for s, e in spans
            ]
        )
        total_keep = self._keep_tokens(batch)
        micro_keeps = [self._keep_tokens(m) for m in micros]

        kwargs = dict(loss_kwargs)
        if (
            cfg.loss_type in ("dr_grpo", "gspo")
            and kwargs.get("max_completion_length") is None
        ):
            kwargs["max_completion_length"] = full_len

        items = [
            MicroBatchItem(
                start=s,
                stop=e,
                payload=self.tensor_batch_cls(micro, device=device),
                weight=keep / max(total_keep, 1),
                trimmed_len=int(micro.max_len),
            )
            for (s, e), micro, keep in zip(spans, micros, micro_keeps)
        ]
        return self.executor.execute_microbatches(
            items,
            loss_fn=self._rl_loss,
            loss_kwargs=kwargs,
            aux=aux,
            batch_size=batch_size,
            full_len=full_len,
            dry_run=dry_run,
            on_device_accum=True,
            release_micro_refs=True,
        )

    # -- training -------------------------------------------------------
    def update(
        self,
        batch: RLBatch,
        advantages: Any,
        *,
        clip_ratio: float = 0.2,
        kl_coef: float = 0.0,
        dry_run: bool = False,
    ) -> dict:
        """Run one optimizer step over ``batch`` using real TensorPlay tensors.

        ``dry_run`` keeps gradients for auditing and skips the optimizer step;
        production callers never set it. For PPO the token-level advantages and
        returns are computed here with GAE from the batch's sequence rewards and
        the configured value model, so ``advantages`` is ignored in that case.
        """
        spans = self._micro_spans(batch.size)
        aux, global_tokens, old_full, teacher_full, metric_mask = self._rl_aux(
            batch, advantages, kl_coef=kl_coef
        )
        # Ensure training mode is active so gradient checkpointing is never
        # silently bypassed after an eval or colocated rollout phase.
        train_fn = getattr(self.policy, "train", None)
        if callable(train_fn):
            train_fn(True)
        kwargs = self._loss_kwargs(clip_ratio=clip_ratio, kl_coef=kl_coef)
        metrics = self._microbatch_rl_step(
            batch,
            spans=spans,
            loss_kwargs=kwargs,
            aux=aux,
            dry_run=dry_run,
        )
        metrics["train/version"] = float(self.version)
        metrics["train/global_tokens"] = float(global_tokens)
        if old_full is not None and teacher_full is not None:
            reverse_kl = (old_full - teacher_full).detach()
            opd_kl = (reverse_kl * metric_mask).sum() / metric_mask.sum().clamp(min=1.0)
            metrics["train/opd_reverse_kl"] = float(opd_kl.flatten()[0])
        if self.adaptive_kl:
            self.adaptive_kl.update(metrics.get("train/kl", 0.0))
            metrics["train/kl_coef"] = self.adaptive_kl.coef
        return metrics

    def dpo_update(
        self,
        chosen: RLBatch,
        rejected: RLBatch,
        *,
        beta: float | None = None,
        dry_run: bool = False,
    ) -> dict:
        """One DPO optimizer step delegating accumulation and stepping to ``StepExecutor``."""
        cfg = self.config
        device = cfg.device
        if chosen.size != rejected.size:
            raise ValueError(
                f"chosen/rejected row mismatch: {chosen.size} vs {rejected.size}"
            )
        rows = chosen.size
        spans = self._micro_spans(rows)
        resolved_beta = cfg.dpo_beta if beta is None else beta

        items = [
            MicroBatchItem(
                start=start,
                stop=stop,
                payload=(
                    TensorBatch(_slice_batch_trimmed(chosen, start, stop), device=device),
                    TensorBatch(_slice_batch_trimmed(rejected, start, stop), device=device),
                ),
                weight=(stop - start) / rows,
            )
            for start, stop in spans
        ]

        def _dpo_forward(pair: tuple[TensorBatch, TensorBatch]) -> tuple[Any, Any]:
            chosen_t, rejected_t = pair
            return self._step_forward(chosen_t), self._step_forward(rejected_t)

        def _dpo_loss_fn(
            outputs: tuple[Any, Any],
            pair: tuple[TensorBatch, TensorBatch],
        ) -> tuple[Any, dict[str, Any]]:
            policy_chosen_logits, policy_rejected_logits = outputs
            chosen_t, rejected_t = pair
            pc_sum, _, pc_mean = sequence_logprobs(
                policy_chosen_logits, chosen_t.input_ids, chosen_t.loss_mask
            )
            pr_sum, _, pr_mean = sequence_logprobs(
                policy_rejected_logits, rejected_t.input_ids, rejected_t.loss_mask
            )
            pc = pc_mean if cfg.dpo_length_normalize else pc_sum
            pr = pr_mean if cfg.dpo_length_normalize else pr_sum
            ref_chosen = ref_rejected = None
            if self.ref_model is not None:
                with tp.no_grad():
                    rc_sum, _, rc_mean = sequence_logprobs(
                        self.ref_fn(self.ref_model, chosen_t),
                        chosen_t.input_ids,
                        chosen_t.loss_mask,
                    )
                    rr_sum, _, rr_mean = sequence_logprobs(
                        self.ref_fn(self.ref_model, rejected_t),
                        rejected_t.input_ids,
                        rejected_t.loss_mask,
                    )
                    ref_chosen = rc_mean if cfg.dpo_length_normalize else rc_sum
                    ref_rejected = rr_mean if cfg.dpo_length_normalize else rr_sum
            return dpo_loss(
                pc,
                pr,
                ref_chosen_logps=ref_chosen,
                ref_rejected_logps=ref_rejected,
                beta=resolved_beta,
                loss_type=cfg.dpo_loss_type,
                label_smoothing=cfg.dpo_label_smoothing,
            )

        raw = self.executor.execute_microbatches(
            items,
            loss_fn=_dpo_loss_fn,
            forward_override=_dpo_forward,
            batch_size=rows,
            dry_run=dry_run,
            release_micro_refs=True,
            use_device_context=False,
        )
        metrics: dict[str, float] = {}
        for key, value in raw.items():
            if key in ("train/loss", "train/step", "train/scale", "train/grad_norm"):
                metrics[key] = value
            elif key.startswith("train/"):
                metrics[f"dpo/{key[len('train/'):]}"] = value
        metrics["dpo/loss"] = raw["train/loss"]
        metrics["train/version"] = float(self.version)
        return metrics

    # -- checkpoint / resume (DCP artifacts) -----------------------------
    def checkpoint_artifacts(self) -> dict[str, Any]:
        if self.value_model is None:
            return {}
        return {"value": self.value_model.state_dict()}

    def load_checkpoint_artifacts(self, artifacts: dict[str, Any]) -> None:
        if self.value_model is not None and "value" in artifacts:
            self.value_model.load_state_dict(artifacts["value"])

    def save_checkpoint(
        self,
        path: str | Path,
        *,
        version: int,
        accepted_tokens: int = 0,
        run_tokens: int = 0,
        reward_stats: dict | None = None,
        extra: dict | None = None,
        prompt_cursor: int = 0,
        model_version: str | None = None,
    ) -> Path:
        """Atomically publish a resumable checkpoint with RL state and digests.

        megaTrain writes the policy, optimizer (and critic artifact), RNG and
        SHA-256 manifest; the RL sidecar fields are stored at the manifest top
        level so old readers keep working. ``prompt_cursor`` is the id after the
        last prompt admitted for rollout, and ``model_version`` names the weight
        snapshot the engine is serving; both are restored on resume.
        """
        return super().save_checkpoint(
            path,
            extra=extra,
            version=int(version),
            accepted_tokens=int(accepted_tokens),
            run_tokens=int(run_tokens),
            reward_stats=reward_stats or {},
            kl=self.adaptive_kl.state_dict() if self.adaptive_kl else None,
            prompt_cursor=int(prompt_cursor),
            model_version=model_version,
        )

    def load_checkpoint(self, path: str | Path) -> dict:
        """Restore weights/optimizer/RNG/critic and return the RL metadata."""
        payload = super().load_checkpoint(path)
        if payload.get("kl") and self.adaptive_kl:
            self.adaptive_kl.load_state_dict(payload["kl"])
        return {
            "version": int(payload.get("version", 0)),
            "accepted_tokens": int(payload.get("accepted_tokens", 0)),
            "run_tokens": int(payload.get("run_tokens", 0)),
            "reward_stats": payload.get("reward_stats", {}),
            # Older manifests predate these fields; zero/None means "unknown",
            # which callers treat as "start from the beginning".
            "prompt_cursor": int(payload.get("prompt_cursor", 0)),
            "model_version": payload.get("model_version"),
            "extra": payload.get("extra", {}),
        }


def _slice_optional_rows(val: Any, start: int, stop: int) -> Any:
    if val is None:
        return None
    if isinstance(val, tp.Tensor):
        return val[start:stop]
    if not val:
        return val
    return val[start:stop]


def _trim_optional_seq(val: Any, trim_len: int) -> Any:
    if val is None:
        return None
    if isinstance(val, tp.Tensor):
        return val[:, :trim_len]
    if not val:
        return val
    return [row[:trim_len] for row in val]


def _slice_batch(batch: RLBatch, start: int, stop: int) -> RLBatch:
    return RLBatch(
        input_ids=batch.input_ids[start:stop],
        attention_mask=batch.attention_mask[start:stop],
        loss_mask=batch.loss_mask[start:stop],
        position_ids=batch.position_ids[start:stop],
        old_logprobs=batch.old_logprobs[start:stop],
        versions=batch.versions[start:stop],
        rewards=batch.rewards[start:stop],
        cu_seqlens=[0] + [n - batch.cu_seqlens[start] for n in batch.cu_seqlens[start + 1 : stop + 1]],
        max_len=batch.max_len,
        sampling_logprobs=batch.sampling_logprobs[start:stop],
        routed_experts=batch.routed_experts[start:stop],
        modality_mask=batch.modality_mask[start:stop],
        media_attachments=batch.media_attachments[start:stop],
        teacher_logprobs=batch.teacher_logprobs[start:stop],
        opd_weights=batch.opd_weights[start:stop],
        token_opd_weights=_slice_optional_rows(batch.token_opd_weights, start, stop),
        teacher_topk_ids=_slice_optional_rows(batch.teacher_topk_ids, start, stop),
        teacher_topk_logprobs=_slice_optional_rows(batch.teacher_topk_logprobs, start, stop),
        is_off_policy=_slice_optional_rows(batch.is_off_policy, start, stop),
    )


def _slice_batch_trimmed(batch: RLBatch, start: int, stop: int) -> RLBatch:
    """Slice rows ``[start:stop]`` and strip shared trailing all-zero padding."""
    sub = _slice_batch(batch, start, stop)
    if sub.size == 0 or sub.max_len <= 1:
        return sub
    trim_len = 1
    if len(sub.cu_seqlens) == sub.size + 1:
        seq_lens = [
            sub.cu_seqlens[i + 1] - sub.cu_seqlens[i] for i in range(sub.size)
        ]
        trim_len = max(trim_len, max(seq_lens, default=1))
    # Never trim any position marked active in attention_mask or loss_mask.
    for row in sub.attention_mask:
        for pos in range(len(row) - 1, trim_len - 1, -1):
            if row[pos]:
                trim_len = pos + 1
                break
    for row in sub.loss_mask:
        for pos in range(len(row) - 1, trim_len - 1, -1):
            if row[pos]:
                trim_len = pos + 1
                break
    trim_len = min(trim_len, sub.max_len)
    if trim_len >= sub.max_len:
        return sub
    return RLBatch(
        input_ids=[row[:trim_len] for row in sub.input_ids],
        attention_mask=[row[:trim_len] for row in sub.attention_mask],
        loss_mask=[row[:trim_len] for row in sub.loss_mask],
        position_ids=[row[:trim_len] for row in sub.position_ids],
        old_logprobs=[row[:trim_len] for row in sub.old_logprobs],
        versions=[row[:trim_len] for row in sub.versions],
        rewards=sub.rewards,
        cu_seqlens=sub.cu_seqlens,
        max_len=trim_len,
        sampling_logprobs=[row[:trim_len] for row in sub.sampling_logprobs],
        routed_experts=[row[:trim_len] for row in sub.routed_experts],
        modality_mask=[row[:trim_len] for row in sub.modality_mask],
        media_attachments=sub.media_attachments,
        teacher_logprobs=[row[:trim_len] for row in sub.teacher_logprobs],
        opd_weights=sub.opd_weights,
        token_opd_weights=_trim_optional_seq(sub.token_opd_weights, trim_len),
        teacher_topk_ids=_trim_optional_seq(sub.teacher_topk_ids, trim_len),
        teacher_topk_logprobs=_trim_optional_seq(sub.teacher_topk_logprobs, trim_len),
        is_off_policy=sub.is_off_policy,
    )


__all__ = [
    "AdaptiveKLController",
    "MANIFEST",
    "TensorPlayTrainer",
    "TrainerConfig",
]
