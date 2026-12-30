# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Declarative JSON distillation, on-policy OPD, identity SFT, and DARE-TIES runner.

Executes all 13 subprocess-isolated phases via :class:`DistillRecipe` loaded from
JSON with zero hand-written per-project training or rollout wrapper scripts:
  - Stage 1: ``teacher_rollout``, ``base_anchor_rollout``, ``teacher_topk``,
    ``base_topk``, ``distill_update``, ``probe_s1``
  - Stage 2: ``opd_rollout``, ``opd_teacher_topk``, ``opd_update``, ``probe_s2``
  - Stage 3: ``identity_sft``, ``ties_merge``, ``probe_merged``

Layer-1 isolation: ``megainfer.runtime.batch_rollout`` is imported lazily inside
rollout helpers so cold ``import megarl`` stays isolated.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
import gc
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any

import tensorplay as tp

from .circuit_breaker import (
    CanarySpec,
    Chunk1GateSpec,
    LiveObservabilityEngine,
    ProbeSuiteSpec,
    QualityFilterSpec,
    evaluate_probe_suite,
    filter_rollouts,
    split_think_and_reply,
)
from .distill_cache import (
    extract_hidden_and_head,
    load_topk_shards_by_id,
    score_topk_sharded,
)

RECIPE_SCHEMA_VERSION = 1

DISTILL_PHASES: tuple[str, ...] = (
    "teacher_rollout",
    "base_anchor_rollout",
    "teacher_topk",
    "base_topk",
    "distill_update",
    "probe_s1",
    "opd_rollout",
    "opd_teacher_topk",
    "opd_update",
    "probe_s2",
    "identity_sft",
    "ties_merge",
    "probe_merged",
)

DEFAULT_LORA_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "out_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.tmp_{os.getpid()}{path.suffix}")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


# ---------------------------------------------------------------------------
# 1. Declarative DistillRecipe Schema
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PathsConfig:
    base_model_path: str = ""
    teacher_model_path: str = ""
    output_dir: str = ""
    scratch_dir: str = ""
    teacher_prompts_path: str = ""
    base_anchor_prompts_path: str = ""
    opd_prompts_path: str = ""
    identity_sft_path: str = ""
    adapter_dir: str = ""
    ties_opd_adapter: str = ""
    ties_identity_adapter: str = ""

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> PathsConfig:
        d = data or {}
        return cls(
            base_model_path=str(d.get("base_model_path") or ""),
            teacher_model_path=str(d.get("teacher_model_path") or ""),
            output_dir=str(d.get("output_dir") or ""),
            scratch_dir=str(d.get("scratch_dir") or ""),
            teacher_prompts_path=str(d.get("teacher_prompts_path") or ""),
            base_anchor_prompts_path=str(d.get("base_anchor_prompts_path") or ""),
            opd_prompts_path=str(d.get("opd_prompts_path") or ""),
            identity_sft_path=str(d.get("identity_sft_path") or ""),
            adapter_dir=str(d.get("adapter_dir") or ""),
            ties_opd_adapter=str(d.get("ties_opd_adapter") or ""),
            ties_identity_adapter=str(d.get("ties_identity_adapter") or ""),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "base_model_path": self.base_model_path,
            "teacher_model_path": self.teacher_model_path,
            "output_dir": self.output_dir,
            "scratch_dir": self.scratch_dir,
            "teacher_prompts_path": self.teacher_prompts_path,
            "base_anchor_prompts_path": self.base_anchor_prompts_path,
            "opd_prompts_path": self.opd_prompts_path,
            "identity_sft_path": self.identity_sft_path,
            "adapter_dir": self.adapter_dir,
            "ties_opd_adapter": self.ties_opd_adapter,
            "ties_identity_adapter": self.ties_identity_adapter,
        }


@dataclass(frozen=True)
class RuntimeConfig:
    device: str = "cuda"
    two_gpu_split: bool = True
    split_layer: int = 33
    reasoning_effort: str = "medium"
    seed: int = 20261230
    gc_stride: int = 1
    auto_intervene: bool = True

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> RuntimeConfig:
        d = data or {}
        return cls(
            device=str(d.get("device", "cuda")),
            two_gpu_split=bool(d.get("two_gpu_split", True)),
            split_layer=int(d.get("split_layer", 33)),
            reasoning_effort=str(d.get("reasoning_effort", "medium")),
            seed=int(d.get("seed", 20261230)),
            gc_stride=int(d.get("gc_stride", 1)),
            auto_intervene=bool(d.get("auto_intervene", True)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "device": self.device,
            "two_gpu_split": self.two_gpu_split,
            "split_layer": self.split_layer,
            "reasoning_effort": self.reasoning_effort,
            "seed": self.seed,
            "gc_stride": self.gc_stride,
            "auto_intervene": self.auto_intervene,
        }


@dataclass(frozen=True)
class LoraRecipeConfig:
    r: int = 32
    lora_alpha: int = 16
    use_rslora: bool = True
    init_method: str = "milora_zero"
    milora_top_k: int = 64
    lora_plus_ratio: float = 2.0
    target_modules: tuple[str, ...] = DEFAULT_LORA_TARGET_MODULES

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> LoraRecipeConfig:
        d = data or {}
        raw_targets = d.get("target_modules")
        targets = (
            tuple(str(x) for x in raw_targets)
            if raw_targets
            else DEFAULT_LORA_TARGET_MODULES
        )
        return cls(
            r=int(d.get("r", 32)),
            lora_alpha=int(d.get("lora_alpha", 16)),
            use_rslora=bool(d.get("use_rslora", True)),
            init_method=str(d.get("init_method", "milora_zero")),
            milora_top_k=int(d.get("milora_top_k", 64)),
            lora_plus_ratio=float(d.get("lora_plus_ratio", 2.0)),
            target_modules=targets,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "r": self.r,
            "lora_alpha": self.lora_alpha,
            "use_rslora": self.use_rslora,
            "init_method": self.init_method,
            "milora_top_k": self.milora_top_k,
            "lora_plus_ratio": self.lora_plus_ratio,
            "target_modules": list(self.target_modules),
        }


@dataclass(frozen=True)
class RolloutRecipeConfig:
    batch_size: int = 96
    student_batch_size: int = 64
    max_new_tokens: int = 1536
    max_prompt_tokens: int = 1024
    temperature: float = 0.8
    anchor_temperature: float = 0.4
    top_p: float = 0.95
    top_k: int = 40
    anchor_top_k: int = 20
    eos_check_stride: int = 8
    use_accel_graph: bool = True
    dual_microbatch: bool = True

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> RolloutRecipeConfig:
        d = data or {}
        return cls(
            batch_size=max(1, int(d.get("batch_size", 96))),
            student_batch_size=max(1, int(d.get("student_batch_size", 64))),
            max_new_tokens=max(1, int(d.get("max_new_tokens", 1536))),
            max_prompt_tokens=max(1, int(d.get("max_prompt_tokens", 1024))),
            temperature=float(d.get("temperature", 0.8)),
            anchor_temperature=float(d.get("anchor_temperature", 0.4)),
            top_p=float(d.get("top_p", 0.95)),
            top_k=int(d.get("top_k", 40)),
            anchor_top_k=int(d.get("anchor_top_k", 20)),
            eos_check_stride=max(1, int(d.get("eos_check_stride", 8))),
            use_accel_graph=bool(d.get("use_accel_graph", True)),
            dual_microbatch=bool(d.get("dual_microbatch", True)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_size": self.batch_size,
            "student_batch_size": self.student_batch_size,
            "max_new_tokens": self.max_new_tokens,
            "max_prompt_tokens": self.max_prompt_tokens,
            "temperature": self.temperature,
            "anchor_temperature": self.anchor_temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "anchor_top_k": self.anchor_top_k,
            "eos_check_stride": self.eos_check_stride,
            "use_accel_graph": self.use_accel_graph,
            "dual_microbatch": self.dual_microbatch,
        }


@dataclass(frozen=True)
class TopKCacheConfig:
    top_k: int = 32
    temperature: float = 1.0
    micro_batch_size: int = 4
    chunk_tokens: int = 128
    shard_size: int = 128

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> TopKCacheConfig:
        d = data or {}
        return cls(
            top_k=max(1, int(d.get("top_k", 32))),
            temperature=float(d.get("temperature", 1.0)),
            micro_batch_size=max(1, int(d.get("micro_batch_size", 4))),
            chunk_tokens=max(1, int(d.get("chunk_tokens", 128))),
            shard_size=max(1, int(d.get("shard_size", 128))),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "top_k": self.top_k,
            "temperature": self.temperature,
            "micro_batch_size": self.micro_batch_size,
            "chunk_tokens": self.chunk_tokens,
            "shard_size": self.shard_size,
        }


@dataclass(frozen=True)
class DistillStageConfig:
    lr: float = 1.0e-5
    epochs: int = 2
    opd_topk_coef: float = 1.0
    jsd_beta: float = 0.75
    temperature: float = 1.0
    base_kl_coef: float = 0.005
    micro_batch_size: int = 2
    batch_trajectories: int = 16
    chunk_tokens: int = 128
    think_weight: float = 1.0
    reply_weight: float = 1.25
    max_grad_norm: float = 0.5
    canary_every_steps: int = 25
    max_base_kl_abort: float = 0.85
    min_topk_jsd_drop: float = 0.15

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> DistillStageConfig:
        d = data or {}
        return cls(
            lr=float(d.get("lr", 1.0e-5)),
            epochs=max(1, int(d.get("epochs", 2))),
            opd_topk_coef=float(d.get("opd_topk_coef", 1.0)),
            jsd_beta=float(d.get("jsd_beta", 0.75)),
            temperature=float(d.get("temperature", 1.0)),
            base_kl_coef=float(d.get("base_kl_coef", 0.005)),
            micro_batch_size=max(1, int(d.get("micro_batch_size", 2))),
            batch_trajectories=max(1, int(d.get("batch_trajectories", 16))),
            chunk_tokens=max(1, int(d.get("chunk_tokens", 128))),
            think_weight=float(d.get("think_weight", 1.0)),
            reply_weight=float(d.get("reply_weight", 1.25)),
            max_grad_norm=float(d.get("max_grad_norm", 0.5)),
            canary_every_steps=max(0, int(d.get("canary_every_steps", 25))),
            max_base_kl_abort=float(d.get("max_base_kl_abort", 0.85)),
            min_topk_jsd_drop=float(d.get("min_topk_jsd_drop", 0.15)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "lr": self.lr,
            "epochs": self.epochs,
            "opd_topk_coef": self.opd_topk_coef,
            "jsd_beta": self.jsd_beta,
            "temperature": self.temperature,
            "base_kl_coef": self.base_kl_coef,
            "micro_batch_size": self.micro_batch_size,
            "batch_trajectories": self.batch_trajectories,
            "chunk_tokens": self.chunk_tokens,
            "think_weight": self.think_weight,
            "reply_weight": self.reply_weight,
            "max_grad_norm": self.max_grad_norm,
            "canary_every_steps": self.canary_every_steps,
            "max_base_kl_abort": self.max_base_kl_abort,
            "min_topk_jsd_drop": self.min_topk_jsd_drop,
        }


@dataclass(frozen=True)
class OpdStageConfig:
    prompts_count: int = 240
    lr: float = 8.0e-6
    epochs: int = 1
    opd_topk_coef: float = 1.0
    jsd_beta: float = 0.25
    temperature: float = 1.0
    base_kl_coef: float = 0.02
    micro_batch_size: int = 2
    batch_trajectories: int = 16
    chunk_tokens: int = 128
    think_weight: float = 0.8
    reply_weight: float = 1.25
    max_grad_norm: float = 0.5
    canary_every_steps: int = 0
    max_base_kl_abort: float = 0.85

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> OpdStageConfig:
        d = data or {}
        return cls(
            prompts_count=max(1, int(d.get("prompts_count", 240))),
            lr=float(d.get("lr", 8.0e-6)),
            epochs=max(1, int(d.get("epochs", 1))),
            opd_topk_coef=float(d.get("opd_topk_coef", 1.0)),
            jsd_beta=float(d.get("jsd_beta", 0.25)),
            temperature=float(d.get("temperature", 1.0)),
            base_kl_coef=float(d.get("base_kl_coef", 0.02)),
            micro_batch_size=max(1, int(d.get("micro_batch_size", 2))),
            batch_trajectories=max(1, int(d.get("batch_trajectories", 16))),
            chunk_tokens=max(1, int(d.get("chunk_tokens", 128))),
            think_weight=float(d.get("think_weight", 0.8)),
            reply_weight=float(d.get("reply_weight", 1.25)),
            max_grad_norm=float(d.get("max_grad_norm", 0.5)),
            canary_every_steps=max(0, int(d.get("canary_every_steps", 0))),
            max_base_kl_abort=float(d.get("max_base_kl_abort", 0.85)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompts_count": self.prompts_count,
            "lr": self.lr,
            "epochs": self.epochs,
            "opd_topk_coef": self.opd_topk_coef,
            "jsd_beta": self.jsd_beta,
            "temperature": self.temperature,
            "base_kl_coef": self.base_kl_coef,
            "micro_batch_size": self.micro_batch_size,
            "batch_trajectories": self.batch_trajectories,
            "chunk_tokens": self.chunk_tokens,
            "think_weight": self.think_weight,
            "reply_weight": self.reply_weight,
            "max_grad_norm": self.max_grad_norm,
            "canary_every_steps": self.canary_every_steps,
            "max_base_kl_abort": self.max_base_kl_abort,
        }


@dataclass(frozen=True)
class IdentitySftConfig:
    lr: float = 2.5e-5
    max_epochs: int = 8
    target_loss: float = 0.35
    fail_loss: float = 0.50
    pack_tokens: int = 1536
    max_seq_len: int = 1536
    grad_accum: int = 2
    ce_chunk_tokens: int = 512
    max_grad_norm: float = 1.0
    pipeline_1f1b: bool = True

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> IdentitySftConfig:
        d = data or {}
        return cls(
            lr=float(d.get("lr", 2.5e-5)),
            max_epochs=max(1, int(d.get("max_epochs", 8))),
            target_loss=float(d.get("target_loss", 0.35)),
            fail_loss=float(d.get("fail_loss", 0.50)),
            pack_tokens=max(16, int(d.get("pack_tokens", 1536))),
            max_seq_len=max(16, int(d.get("max_seq_len", 1536))),
            grad_accum=max(1, int(d.get("grad_accum", 2))),
            ce_chunk_tokens=max(16, int(d.get("ce_chunk_tokens", 512))),
            max_grad_norm=float(d.get("max_grad_norm", 1.0)),
            pipeline_1f1b=bool(d.get("pipeline_1f1b", True)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "lr": self.lr,
            "max_epochs": self.max_epochs,
            "target_loss": self.target_loss,
            "fail_loss": self.fail_loss,
            "pack_tokens": self.pack_tokens,
            "max_seq_len": self.max_seq_len,
            "grad_accum": self.grad_accum,
            "ce_chunk_tokens": self.ce_chunk_tokens,
            "max_grad_norm": self.max_grad_norm,
            "pipeline_1f1b": self.pipeline_1f1b,
        }


@dataclass(frozen=True)
class TiesMergeConfig:
    method: str = "dare_ties"
    opd_weight: float = 1.0
    identity_weight: float = 0.55
    density: float = 0.5
    anchor_index: int = 0
    target_rank: int | None = None
    device: str = "cuda:0"

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> TiesMergeConfig:
        d = data or {}
        return cls(
            method=str(d.get("method", "dare_ties")),
            opd_weight=float(d.get("opd_weight", 1.0)),
            identity_weight=float(d.get("identity_weight", 0.55)),
            density=float(d.get("density", 0.5)),
            anchor_index=int(d.get("anchor_index", 0)),
            target_rank=(
                int(d["target_rank"]) if d.get("target_rank") is not None else None
            ),
            device=str(d.get("device", "cuda:0")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "opd_weight": self.opd_weight,
            "identity_weight": self.identity_weight,
            "density": self.density,
            "anchor_index": self.anchor_index,
            "target_rank": self.target_rank,
            "device": self.device,
        }


@dataclass(frozen=True)
class DistillRecipe:
    """Pure declarative JSON recipe for multi-stage Distillation + OPD + DARE-TIES."""

    schema_version: int = RECIPE_SCHEMA_VERSION
    run_id: str = "distill_run"
    ckpt_prefix: str = "ckpt"
    paths: PathsConfig = field(default_factory=PathsConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    lora: LoraRecipeConfig = field(default_factory=LoraRecipeConfig)
    rollout: RolloutRecipeConfig = field(default_factory=RolloutRecipeConfig)
    topk_cache: TopKCacheConfig = field(default_factory=TopKCacheConfig)
    distill: DistillStageConfig = field(default_factory=DistillStageConfig)
    opd: OpdStageConfig = field(default_factory=OpdStageConfig)
    identity_sft: IdentitySftConfig = field(default_factory=IdentitySftConfig)
    ties_merge: TiesMergeConfig = field(default_factory=TiesMergeConfig)
    teacher_filter: QualityFilterSpec = field(default_factory=QualityFilterSpec)
    anchor_filter: QualityFilterSpec = field(
        default_factory=lambda: QualityFilterSpec(
            drop_truncated=True, drop_unclosed_think=True, drop_empty_reply=True
        )
    )
    chunk1_gate: Chunk1GateSpec = field(default_factory=Chunk1GateSpec)
    live_canary: ProbeSuiteSpec = field(default_factory=lambda: ProbeSuiteSpec(name="live_canary"))
    identity_canary: ProbeSuiteSpec = field(
        default_factory=lambda: ProbeSuiteSpec(name="identity_canary", max_new_tokens=512)
    )
    diagnostic_probe: ProbeSuiteSpec = field(
        default_factory=lambda: ProbeSuiteSpec(
            name="diagnostic_probe", max_new_tokens=2048, batch_size=8
        )
    )
    recipe_dir: str | None = None

    def __post_init__(self) -> None:
        if int(self.schema_version) != RECIPE_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported DistillRecipe schema_version={self.schema_version}; "
                f"expected {RECIPE_SCHEMA_VERSION}"
            )
        if not (0.0 <= self.distill.jsd_beta <= 1.0):
            raise ValueError(f"distill.jsd_beta must be in [0, 1], got {self.distill.jsd_beta}")
        if not (0.0 <= self.opd.jsd_beta <= 1.0):
            raise ValueError(f"opd.jsd_beta must be in [0, 1], got {self.opd.jsd_beta}")
        if self.ties_merge.method not in ("linear", "ties", "dare_ties"):
            raise ValueError(f"unsupported ties_merge.method: {self.ties_merge.method!r}")

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        recipe_dir: Path | str | None = None,
    ) -> DistillRecipe:
        anchor_raw = data.get("anchor_filter")
        live_raw = data.get("live_canary")
        id_raw = data.get("identity_canary")
        diag_raw = data.get("diagnostic_probe")
        return cls(
            schema_version=int(data.get("schema_version", RECIPE_SCHEMA_VERSION)),
            run_id=str(data.get("run_id") or "distill_run"),
            ckpt_prefix=str(data.get("ckpt_prefix") or "ckpt"),
            paths=PathsConfig.from_dict(data.get("paths")),
            runtime=RuntimeConfig.from_dict(data.get("runtime")),
            lora=LoraRecipeConfig.from_dict(data.get("lora")),
            rollout=RolloutRecipeConfig.from_dict(data.get("rollout")),
            topk_cache=TopKCacheConfig.from_dict(data.get("topk_cache")),
            distill=DistillStageConfig.from_dict(data.get("distill")),
            opd=OpdStageConfig.from_dict(data.get("opd")),
            identity_sft=IdentitySftConfig.from_dict(data.get("identity_sft")),
            ties_merge=TiesMergeConfig.from_dict(data.get("ties_merge")),
            teacher_filter=QualityFilterSpec.from_dict(data.get("teacher_filter")),
            anchor_filter=(
                QualityFilterSpec.from_dict(anchor_raw)
                if anchor_raw is not None
                else QualityFilterSpec(
                    drop_truncated=True, drop_unclosed_think=True, drop_empty_reply=True
                )
            ),
            chunk1_gate=Chunk1GateSpec.from_dict(data.get("chunk1_gate")),
            live_canary=(
                ProbeSuiteSpec.from_dict(live_raw)
                if live_raw is not None
                else ProbeSuiteSpec(name="live_canary")
            ),
            identity_canary=(
                ProbeSuiteSpec.from_dict(id_raw)
                if id_raw is not None
                else ProbeSuiteSpec(name="identity_canary", max_new_tokens=512)
            ),
            diagnostic_probe=(
                ProbeSuiteSpec.from_dict(diag_raw)
                if diag_raw is not None
                else ProbeSuiteSpec(name="diagnostic_probe", max_new_tokens=2048, batch_size=8)
            ),
            recipe_dir=str(recipe_dir) if recipe_dir is not None else None,
        )

    @classmethod
    def from_json(cls, path: Path | str) -> DistillRecipe:
        p = Path(path).resolve()
        data = json.loads(p.read_text(encoding="utf-8"))
        return cls.from_dict(data, recipe_dir=p.parent)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "ckpt_prefix": self.ckpt_prefix,
            "paths": self.paths.to_dict(),
            "runtime": self.runtime.to_dict(),
            "lora": self.lora.to_dict(),
            "rollout": self.rollout.to_dict(),
            "topk_cache": self.topk_cache.to_dict(),
            "distill": self.distill.to_dict(),
            "opd": self.opd.to_dict(),
            "identity_sft": self.identity_sft.to_dict(),
            "ties_merge": self.ties_merge.to_dict(),
            "teacher_filter": self.teacher_filter.to_dict(),
            "anchor_filter": self.anchor_filter.to_dict(),
            "chunk1_gate": self.chunk1_gate.to_dict(),
            "live_canary": self.live_canary.to_dict(),
            "identity_canary": self.identity_canary.to_dict(),
            "diagnostic_probe": self.diagnostic_probe.to_dict(),
        }

    def to_json(self, path: Path | str) -> Path:
        out = Path(path)
        _atomic_write_json(out, self.to_dict())
        return out

    def resolve_path(self, raw: str, *, must_exist: bool = False) -> Path:
        if not raw:
            raise ValueError("required recipe path is empty")
        cand = Path(raw)
        if cand.is_absolute():
            if must_exist and not cand.exists():
                raise FileNotFoundError(f"path not found: {cand}")
            return cand
        if cand.exists():
            return cand.resolve()
        if self.recipe_dir:
            rel = Path(self.recipe_dir) / cand
            if rel.exists() or not must_exist:
                return rel.resolve()
        if must_exist:
            raise FileNotFoundError(f"path not found: {raw}")
        return cand.resolve()

    def with_overrides(
        self,
        *,
        base_model_path: str | None = None,
        teacher_model_path: str | None = None,
        output_dir: str | None = None,
        scratch_dir: str | None = None,
        teacher_prompts_path: str | None = None,
        base_anchor_prompts_path: str | None = None,
        opd_prompts_path: str | None = None,
        identity_sft_path: str | None = None,
        adapter_dir: str | None = None,
        ties_opd_adapter: str | None = None,
        ties_identity_adapter: str | None = None,
        run_id: str | None = None,
        ckpt_prefix: str | None = None,
        device: str | None = None,
        split_layer: int | None = None,
        two_gpu_split: bool | None = None,
        reasoning_effort: str | None = None,
        seed: int | None = None,
        auto_intervene: bool | None = None,
        use_accel_graph: bool | None = None,
        dual_microbatch: bool | None = None,
        ties_device: str | None = None,
    ) -> DistillRecipe:
        path_updates = {
            k: v
            for k, v in {
                "base_model_path": base_model_path,
                "teacher_model_path": teacher_model_path,
                "output_dir": output_dir,
                "scratch_dir": scratch_dir,
                "teacher_prompts_path": teacher_prompts_path,
                "base_anchor_prompts_path": base_anchor_prompts_path,
                "opd_prompts_path": opd_prompts_path,
                "identity_sft_path": identity_sft_path,
                "adapter_dir": adapter_dir,
                "ties_opd_adapter": ties_opd_adapter,
                "ties_identity_adapter": ties_identity_adapter,
            }.items()
            if v is not None
        }
        rt_updates = {
            k: v
            for k, v in {
                "device": device,
                "split_layer": split_layer,
                "two_gpu_split": two_gpu_split,
                "reasoning_effort": reasoning_effort,
                "seed": seed,
                "auto_intervene": auto_intervene,
            }.items()
            if v is not None
        }
        roll_updates = {
            k: v
            for k, v in {
                "use_accel_graph": use_accel_graph,
                "dual_microbatch": dual_microbatch,
            }.items()
            if v is not None
        }
        ties_updates = {"device": ties_device} if ties_device is not None else {}
        return replace(
            self,
            run_id=run_id if run_id is not None else self.run_id,
            ckpt_prefix=ckpt_prefix if ckpt_prefix is not None else self.ckpt_prefix,
            paths=replace(self.paths, **path_updates) if path_updates else self.paths,
            runtime=replace(self.runtime, **rt_updates) if rt_updates else self.runtime,
            rollout=replace(self.rollout, **roll_updates) if roll_updates else self.rollout,
            ties_merge=(
                replace(self.ties_merge, **ties_updates) if ties_updates else self.ties_merge
            ),
        )


# ---------------------------------------------------------------------------
# 2. Prompt Encoding, Token Boundary Weights, Zero-VRAM Ref & Model Loading
# ---------------------------------------------------------------------------


def resolve_eos_token_ids(chat_engine: Any) -> list[int]:
    """Resolve EOS token IDs from a ``ChatTemplateEngine``."""
    tok = getattr(chat_engine, "_tokenizer", None) or getattr(chat_engine, "tokenizer", None)
    ids: list[int] = []
    for cand in (
        getattr(tok, "eos_token_id", None),
        getattr(getattr(chat_engine, "spec", None), "eos_token_id", None),
    ):
        if isinstance(cand, int) and cand >= 0 and cand not in ids:
            ids.append(int(cand))
        elif isinstance(cand, (list, tuple)):
            for x in cand:
                if isinstance(x, int) and x >= 0 and x not in ids:
                    ids.append(int(x))
    eos_tok_str = getattr(getattr(chat_engine, "spec", None), "eos_token", "")
    candidates = [eos_tok_str, "<|im_end|>", "<|endoftext|>", "</s>", "<|eot_id|>"]
    if tok is not None and hasattr(tok, "token_to_id"):
        for s in candidates:
            if not s:
                continue
            tid = tok.token_to_id(s)
            if tid is not None and int(tid) >= 0 and int(tid) not in ids:
                ids.append(int(tid))
    return ids or [0]


def render_and_encode_prompt(
    chat_engine: Any,
    messages: Sequence[Mapping[str, Any]],
    *,
    reasoning_effort: str = "medium",
    max_prompt_tokens: int = 1024,
    tools: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[list[int], bool]:
    """Render and encode chat messages, returning ``(prompt_token_ids, opened_think)``."""
    think_kwargs: dict[str, Any] = {
        "enable_thinking": reasoning_effort != "none",
        "reasoning_effort": reasoning_effort,
    }
    if tools:
        think_kwargs["tools"] = list(tools)
    rendered = chat_engine.render(
        list(messages), add_generation_prompt=True, template_kwargs=think_kwargs
    ).text
    enc = chat_engine.encode(
        list(messages), add_generation_prompt=True, template_kwargs=think_kwargs
    )
    tok = getattr(chat_engine, "_tokenizer", None) or getattr(chat_engine, "tokenizer", None)
    pad_fallback = int(getattr(tok, "pad_token_id", None) or 0)
    p_ids = [int(t) for t in enc.token_ids][-max(1, int(max_prompt_tokens)) :] or [pad_fallback]
    opened = rendered.rstrip().endswith("<think>")
    return p_ids, opened


def find_think_close_token_index(
    token_ids: Sequence[int],
    *,
    think_close_ids: frozenset[int] = frozenset(),
    tok: Any | None = None,
) -> int | None:
    if not token_ids:
        return None
    if think_close_ids:
        for idx, tid in enumerate(token_ids):
            if int(tid) in think_close_ids:
                return idx
    if tok is not None and hasattr(tok, "decode"):
        full_txt = str(tok.decode([int(t) for t in token_ids], skip_special_tokens=False))
        if "</think>" not in full_txt:
            return None
        lo, hi = 0, len(token_ids) - 1
        ans: int | None = None
        while lo <= hi:
            mid = (lo + hi) // 2
            pref = str(
                tok.decode([int(t) for t in token_ids[: mid + 1]], skip_special_tokens=False)
            )
            if "</think>" in pref:
                ans = mid
                hi = mid - 1
            else:
                lo = mid + 1
        return ans
    return None


def compute_token_opd_weights(
    token_ids: Sequence[int],
    *,
    opened_think: bool = True,
    think_weight: float = 1.0,
    reply_weight: float = 1.25,
    eff_opd_weight: float = 1.0,
    think_close_ids: frozenset[int] = frozenset(),
    tok: Any | None = None,
) -> tuple[list[float], int | None]:
    n = len(token_ids)
    if n == 0 or float(eff_opd_weight) <= 0.0:
        return [0.0] * n, None
    close_idx = find_think_close_token_index(token_ids, think_close_ids=think_close_ids, tok=tok)
    tw = max(0.0, float(think_weight))
    rw = max(0.0, float(reply_weight))
    if close_idx is not None:
        return [tw if i <= close_idx else rw for i in range(n)], close_idx
    if not opened_think:
        return [rw] * n, None
    return [tw] * n, None


def _build_lora_config(cfg: LoraRecipeConfig, *, seed: int) -> Any:
    from megatrain.lora import LoraConfig

    return LoraConfig(
        r=int(cfg.r),
        lora_alpha=int(cfg.lora_alpha),
        target_modules=tuple(cfg.target_modules),
        use_rslora=bool(cfg.use_rslora),
        init_method=str(cfg.init_method),
        milora_top_k=int(cfg.milora_top_k),
        init_seed=int(seed),
    )


def _load_frozen_model(
    model_dir: Path,
    *,
    runtime: RuntimeConfig,
    label: str = "FROZEN",
) -> tuple[Any, str]:
    from megatrain import StagePlacement
    from megatrain.models.generic_causal_lm import (
        CausalLMGeometry,
        GenericCausalLMForTraining,
        load_generic_weights,
    )

    t0 = time.monotonic()
    geom = CausalLMGeometry.from_path(model_dir)
    is_accel = str(runtime.device).startswith(("cuda", "dcu"))
    if runtime.two_gpu_split and is_accel and tp.cuda.device_count() >= 2:
        split = max(1, min(int(runtime.split_layer), geom.num_hidden_layers - 1))
        placement = StagePlacement.balanced(
            geom.num_hidden_layers,
            ("cuda:0", "cuda:1"),
            boundaries=(split,),
        )
        model = GenericCausalLMForTraining(geom, dtype=tp.bfloat16, stage_placement=placement)
    else:
        dtype = tp.bfloat16 if is_accel else tp.float32
        model = GenericCausalLMForTraining(geom, device=runtime.device, dtype=dtype)
    load_stats = load_generic_weights(model, model_dir)
    for p in model.parameters():
        p.requires_grad = False
    model.eval()
    print(
        f"[MEGARL {label}] Loaded {geom.model_type} ({geom.num_hidden_layers}L) "
        f"from {model_dir} in {time.monotonic() - t0:.1f}s ({load_stats})",
        flush=True,
    )
    return model, str(model.device)


def _load_student_model(
    model_dir: Path,
    *,
    recipe: DistillRecipe,
    learning_rate: float,
    adapter_dir: Path | None = None,
    seed: int | None = None,
    obs: LiveObservabilityEngine | None = None,
) -> tuple[Any, Any, Any, dict[str, Any], str]:
    from megatrain import StagePlacement
    from megatrain.lora import LoRAError, inject_lora, load_lora, lora_plus_optimizer
    from megatrain.models.generic_causal_lm import (
        CausalLMGeometry,
        GenericCausalLMForTraining,
        load_generic_weights,
    )

    t0 = time.monotonic()
    rt = recipe.runtime
    eff_seed = int(rt.seed if seed is None else seed)
    geom = CausalLMGeometry.from_path(model_dir)
    is_accel = str(rt.device).startswith(("cuda", "dcu"))
    if rt.two_gpu_split and is_accel and tp.cuda.device_count() >= 2:
        split = max(1, min(int(rt.split_layer), geom.num_hidden_layers - 1))
        placement = StagePlacement.balanced(
            geom.num_hidden_layers,
            ("cuda:0", "cuda:1"),
            boundaries=(split,),
        )
        actual_split = int(placement.boundaries[0])
        policy = GenericCausalLMForTraining(geom, dtype=tp.bfloat16, stage_placement=placement)
    else:
        actual_split = 0
        dtype = tp.bfloat16 if is_accel else tp.float32
        policy = GenericCausalLMForTraining(geom, device=rt.device, dtype=dtype)

    load_stats = load_generic_weights(policy, model_dir)
    t_lora = time.monotonic()
    if adapter_dir is not None:
        try:
            adapter_state = load_lora(policy, adapter_dir, strict_scaling=True)
        except (LoRAError, KeyError, ValueError) as exc:
            from .circuit_breaker import CircuitBreakerError, EXIT_SCALING_MISMATCH

            details = {
                "exit_code": EXIT_SCALING_MISMATCH,
                "reason": "load_lora_scaling_invariant_failed",
                "adapter_dir": str(adapter_dir),
                "error": str(exc),
            }
            if obs is not None:
                obs.emit("circuit_breaker", details)
            if rt.auto_intervene:
                raise CircuitBreakerError(
                    EXIT_SCALING_MISMATCH,
                    "GATE-4B",
                    f"Failed canonical adapter load/scaling invariant for {adapter_dir}: {exc}",
                    details,
                ) from exc
            raise
    else:
        tp.manual_seed(eff_seed)
        lcfg = _build_lora_config(recipe.lora, seed=eff_seed)
        adapter_state = inject_lora(policy, lcfg)
    lora_init_sec = round(time.monotonic() - t_lora, 2)

    if hasattr(policy, "pack_moe_experts"):
        policy.pack_moe_experts(
            adapter_state=adapter_state,
            pack_adapters=True,
            base_quant=None,
            group_size=128,
        )
    gc.collect()
    if is_accel and hasattr(tp.cuda, "empty_cache"):
        tp.cuda.empty_cache()

    optimizer = lora_plus_optimizer(
        adapter_state,
        lr=float(learning_rate),
        ratio=float(recipe.lora.lora_plus_ratio),
        fused=is_accel,
    )
    first_layer = next(iter(adapter_state.layers.values()), None)
    eff_scaling = float(getattr(first_layer, "scaling", 0.0)) if first_layer is not None else 0.0
    load_info = {
        "load_stats": load_stats,
        "split_layer": actual_split,
        "output_device": str(policy.device),
        "trainable_params": adapter_state.parameter_count,
        "effective_scaling": round(eff_scaling, 6),
        "lora_init_sec": lora_init_sec,
        "total_load_sec": round(time.monotonic() - t0, 2),
    }
    return policy, adapter_state, optimizer, load_info, str(policy.device)


def _export_canonical_adapter(
    adapter_state: Any,
    out_dir: Path,
    meta_extra: Mapping[str, Any] | None = None,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_state.export(out_dir)
    if meta_extra:
        _atomic_write_json(out_dir / "distill_meta.json", dict(meta_extra))
    return out_dir


def _snapshot_lora_cpu(adapter_state: Any) -> dict[str, tp.Tensor]:
    return {k: v.detach().to("cpu").clone() for k, v in adapter_state.state_dict().items()}


def _export_snapshot_adapter(
    adapter_state: Any,
    snapshot: Mapping[str, tp.Tensor],
    out_dir: Path,
    meta_extra: Mapping[str, Any] | None = None,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    # Use canonical LoRAState.export for adapter_config.json, then replace weights atomically.
    adapter_state.export(out_dir)
    tmp_st = out_dir / f".adapter_model.tmp_{os.getpid()}.safetensors"
    tp.save(dict(snapshot), str(tmp_st))
    os.replace(tmp_st, out_dir / "adapter_model.safetensors")
    if meta_extra:
        _atomic_write_json(out_dir / "distill_meta.json", dict(meta_extra))
    return out_dir


class ZeroVramBaseRefSwap:
    """In-place LoRA swap zeroing ``lora_B`` to recover exact frozen Base with 0 GB extra HBM."""

    def __init__(self, policy: Any, optimizer: Any) -> None:
        trainable_ids = {
            id(p)
            for group in getattr(optimizer, "param_groups", [])
            for p in group.get("params", [])
        }
        self._lora_b_params: list[Any] = []
        seen: set[int] = set()
        for name, p in policy.named_parameters():
            if id(p) in trainable_ids and id(p) not in seen and "lora_B" in name:
                seen.add(id(p))
                self._lora_b_params.append(p)
        self._live_backup: list[tp.Tensor] | None = None

    @property
    def active(self) -> bool:
        return len(self._lora_b_params) > 0

    def __enter__(self) -> ZeroVramBaseRefSwap:
        self._live_backup = [p.detach().to("cpu").clone() for p in self._lora_b_params]
        with tp.no_grad():
            for p in self._lora_b_params:
                p.zero_()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del exc_type, exc, tb
        if self._live_backup is not None:
            with tp.no_grad():
                for p, live_val in zip(self._lora_b_params, self._live_backup, strict=True):
                    p.copy_(live_val.to(device=p.device, dtype=p.dtype))
            self._live_backup = None


# ---------------------------------------------------------------------------
# 3. Lazy MegaInfer Batched Rollout & Merged-LoRA Adapters
# ---------------------------------------------------------------------------


def _merged_lora_context(adapter_state: Any, *, exact_restore: bool = True) -> Any:
    """Enter canonical ``megatrain.lora.LoRAState.merged(exact_restore=...)``."""
    return adapter_state.merged(exact_restore=exact_restore)


def _invoke_batched_rollout(
    model: Any,
    items: Sequence[Mapping[str, Any]],
    *,
    device: str,
    eos_ids: frozenset[int],
    pad_id: int,
    tok: Any | None,
    eos_strs: Sequence[str],
    think_close_ids: frozenset[int],
    max_new_tokens: int,
    batch_size: int,
    temperature: float = 0.8,
    top_p: float = 0.95,
    top_k: int = 40,
    eos_check_stride: int = 8,
    dual_microbatch: bool = True,
    use_accel_graph: bool = True,
    record_logprobs: bool = True,
    seed: int = 20261230,
    log_prefix: str = "[MEGARL ROLLOUT]",
    resume_jsonl_path: Path | None = None,
    callback_chunk_size: int | None = None,
    on_wave_done: Any | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Lazily import and invoke ``megainfer.runtime.batch_rollout.run_batched_rollout``."""
    from megainfer.runtime.batch_rollout import BatchRolloutConfig, run_batched_rollout

    cfg = BatchRolloutConfig(
        device=str(device),
        eos_ids=frozenset(int(x) for x in eos_ids),
        pad_id=int(pad_id),
        eos_strs=tuple(str(s) for s in eos_strs if s),
        think_close_ids=frozenset(int(x) for x in think_close_ids),
        max_new_tokens=int(max_new_tokens),
        temperature=float(temperature),
        top_p=float(top_p),
        top_k=int(top_k),
        batch_size=max(1, int(batch_size)),
        eos_check_stride=max(1, int(eos_check_stride)),
        dual_microbatch=bool(dual_microbatch),
        use_accel_graph=bool(use_accel_graph),
        record_logprobs=bool(record_logprobs),
        seed=int(seed),
        log_prefix=str(log_prefix),
        resume_jsonl_path=str(resume_jsonl_path) if resume_jsonl_path is not None else None,
        callback_chunk_size=int(callback_chunk_size) if callback_chunk_size is not None else None,
    )
    rows, stats_obj = run_batched_rollout(
        model,
        list(items),
        config=cfg,
        tokenizer=tok,
        on_wave_done=on_wave_done,
    )
    stats = (
        stats_obj.to_dict()
        if hasattr(stats_obj, "to_dict")
        else (dict(stats_obj) if isinstance(stats_obj, Mapping) else vars(stats_obj))
    )
    return list(rows), stats


# ---------------------------------------------------------------------------
# 4. Declarative Probe / Canary Execution
# ---------------------------------------------------------------------------


def _run_probe_suite(
    *,
    policy: Any,
    adapter_state: Any | None,
    chat_engine: Any,
    tok: Any,
    eos_ids: frozenset[int],
    eos_strs: Sequence[str],
    pad_id: int,
    think_close_ids: frozenset[int],
    suite: ProbeSuiteSpec,
    recipe_dir: Path | None,
    device: str,
    reasoning_effort: str,
    seed: int,
    exact_restore: bool = True,
    use_accel_graph: bool = False,
    log_prefix: str = "[MEGARL PROBE]",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run all single-turn and multi-turn probes in ``suite`` under merged LoRA."""
    probes = suite.resolve_probes(base_dir=recipe_dir)
    if not probes:
        return evaluate_probe_suite(suite, (), resolved_probes=()), []

    single_probes = [p for p in probes if p.kind != "multi_turn"]
    multi_probes = [p for p in probes if p.kind == "multi_turn"]
    records: list[dict[str, Any]] = []

    was_training = bool(getattr(policy, "training", False))
    if callable(getattr(policy, "eval", None)):
        policy.eval()

    merge_cm = (
        _merged_lora_context(adapter_state, exact_restore=exact_restore)
        if adapter_state is not None
        else _null_context()
    )
    try:
        with merge_cm:
            if single_probes:
                batch_items: list[dict[str, Any]] = []
                max_tok_cap = int(suite.max_new_tokens)
                for idx, p in enumerate(single_probes):
                    p_ids, opened = render_and_encode_prompt(
                        chat_engine,
                        p.messages,
                        reasoning_effort=reasoning_effort,
                        max_prompt_tokens=1600,
                        tools=p.tools,
                    )
                    p_max = int(p.max_new_tokens or suite.max_new_tokens)
                    max_tok_cap = max(max_tok_cap, p_max)
                    batch_items.append(
                        {
                            "prompt_id": p.probe_id,
                            "prompt_token_ids": p_ids,
                            "opened_think": opened,
                            "max_new_tokens": p_max,
                            "temperature": float(p.temperature),
                            "top_p": float(p.top_p),
                            "top_k": int(p.top_k),
                            "seed": int(seed) + idx * 19,
                        }
                    )
                outs, _ = _invoke_batched_rollout(
                    policy,
                    batch_items,
                    device=device,
                    eos_ids=eos_ids,
                    pad_id=pad_id,
                    tok=tok,
                    eos_strs=eos_strs,
                    think_close_ids=think_close_ids,
                    max_new_tokens=max_tok_cap,
                    batch_size=min(int(suite.batch_size), len(batch_items)),
                    eos_check_stride=8,
                    dual_microbatch=False,
                    use_accel_graph=use_accel_graph,
                    record_logprobs=False,
                    seed=seed,
                    log_prefix=log_prefix,
                )
                for p, out in zip(single_probes, outs, strict=True):
                    raw_text = str(out.get("text") or "")
                    think, reply = split_think_and_reply(raw_text)
                    unclosed = ("<think>" in raw_text) and ("</think>" not in raw_text)
                    user_prompt = str(p.messages[-1].get("content", "")) if p.messages else ""
                    records.append(
                        {
                            "probe_id": p.probe_id,
                            "user_prompt": user_prompt,
                            "raw_output": raw_text,
                            "think": think,
                            "reply": reply,
                            "think_chars": len(think),
                            "reply_chars": len(reply),
                            "finish_reason": int(out.get("finish_reason", 0)),
                            "unclosed_think": unclosed,
                        }
                    )

            for p in multi_probes:
                history: list[dict[str, str]] = []
                if p.system.strip():
                    history.append({"role": "system", "content": p.system})
                for t_idx, user_turn in enumerate(p.user_turns, start=1):
                    history.append({"role": "user", "content": str(user_turn)})
                    p_ids, opened = render_and_encode_prompt(
                        chat_engine,
                        history,
                        reasoning_effort=reasoning_effort,
                        max_prompt_tokens=2048,
                        tools=p.tools,
                    )
                    t_max = int(p.max_new_tokens or suite.max_new_tokens)
                    outs, _ = _invoke_batched_rollout(
                        policy,
                        [
                            {
                                "prompt_id": f"{p.probe_id}_T{t_idx}",
                                "prompt_token_ids": p_ids,
                                "opened_think": opened,
                                "max_new_tokens": t_max,
                                "temperature": float(p.temperature),
                                "top_p": float(p.top_p),
                                "top_k": int(p.top_k),
                                "seed": int(seed) + t_idx * 29,
                            }
                        ],
                        device=device,
                        eos_ids=eos_ids,
                        pad_id=pad_id,
                        tok=tok,
                        eos_strs=eos_strs,
                        think_close_ids=think_close_ids,
                        max_new_tokens=t_max,
                        batch_size=1,
                        eos_check_stride=8,
                        dual_microbatch=False,
                        use_accel_graph=use_accel_graph,
                        record_logprobs=False,
                        seed=seed + t_idx,
                        log_prefix=f"{log_prefix}-MT",
                    )
                    out = outs[0]
                    raw_text = str(out.get("text") or "")
                    think, reply = split_think_and_reply(raw_text)
                    unclosed = ("<think>" in raw_text) and ("</think>" not in raw_text)
                    history.append({"role": "assistant", "content": reply or raw_text})
                    records.append(
                        {
                            "probe_id": f"{p.probe_id}_T{t_idx}",
                            "user_prompt": str(user_turn),
                            "raw_output": raw_text,
                            "think": think,
                            "reply": reply,
                            "think_chars": len(think),
                            "reply_chars": len(reply),
                            "finish_reason": int(out.get("finish_reason", 0)),
                            "unclosed_think": unclosed,
                        }
                    )
    finally:
        if was_training and callable(getattr(policy, "train", None)):
            policy.train(True)

    scorecard = evaluate_probe_suite(suite, records, resolved_probes=probes)
    return scorecard, records


def _write_diagnostic_artifacts(
    out_dir: Path,
    *,
    stage_tag: str,
    max_new_tokens: int,
    elapsed_sec: float,
    scorecard: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    diag_dir = out_dir / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "stage": str(stage_tag),
        "num_turns": len(records),
        "max_new_tokens": int(max_new_tokens),
        "elapsed_sec": round(float(elapsed_sec), 2),
        **{k: v for k, v in scorecard.items() if k != "per_probe"},
    }
    ev_by_id = {str(e.get("probe_id") or ""): e for e in (scorecard.get("per_probe") or ())}
    md_lines = [
        f"# Diagnostic Report `{stage_tag}` (`max_tokens={max_new_tokens}`)",
        "",
        f"- **Turns**: `{len(records)}` | **Pass**: `{summary.get('pass_count')}/{summary.get('total')}` "
        f"(`{float(summary.get('pass_rate', 0.0)):.1%}`)",
        f"- **Think Chars**: avg=`{summary.get('avg_think_chars')}` "
        f"(min `{summary.get('min_think_chars')}` / max `{summary.get('max_think_chars')}`)",
        f"- **trunc_in_think**: `{summary.get('trunc_in_think_count')}` "
        f"(`{float(summary.get('trunc_in_think_rate', 0.0)):.2%}`) | "
        f"**global_forbidden_hits**: `{summary.get('global_forbidden_hits')}`",
        "",
    ]
    for r in records:
        pid = str(r.get("probe_id") or "")
        ev = ev_by_id.get(pid, {})
        status = "PASS" if ev.get("passed", True) else f"FAIL({ev.get('failures')})"
        md_lines.extend(
            [
                f"## {pid} [{status}] (think={r['think_chars']}c, reply={r['reply_chars']}c, finish={r['finish_reason']})",
                f"**User**: {r.get('user_prompt', '')}",
                "",
                "**`<think>`**:",
                "```text",
                r["think"] or "(empty)",
                "```",
                "",
                "**Visible Reply**:",
                "```text",
                r["reply"] or "(empty)",
                "```",
                "",
            ]
        )

    md_path = diag_dir / f"{stage_tag}_diagnostic.md"
    json_path = diag_dir / f"{stage_tag}_diagnostic.json"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    _atomic_write_json(
        json_path,
        {"summary": summary, "per_probe": scorecard.get("per_probe", []), "records": list(records)},
    )
    summary["md_path"] = str(md_path)
    summary["json_path"] = str(json_path)
    return summary


# ---------------------------------------------------------------------------
# 5. Stage 1 & Stage 2 Top-K Skew-JSD Training Loop
# ---------------------------------------------------------------------------


def build_distill_rl_batch(
    rows: Sequence[Mapping[str, Any]],
    *,
    topk_by_pid: Mapping[str, Mapping[str, Any]],
    think_close_ids: frozenset[int],
    tok: Any | None,
    is_off_policy_default: bool,
    think_weight_default: float = 1.0,
    reply_weight_default: float = 1.25,
    think_weight_override: float | None = None,
    reply_weight_override: float | None = None,
) -> tuple[Any, list[float]]:
    from .batching import collate, from_trajectory
    from .contracts import TrajectoryRecord

    samples = []
    advantages: list[float] = []
    for idx, r in enumerate(rows):
        pid = str(r.get("prompt_id") or r.get("id") or f"r{idx}")
        p_ids = [int(t) for t in r["prompt_token_ids"]]
        t_ids = [int(t) for t in r["token_ids"]]
        old_lps = [float(x) for x in (r.get("old_logprobs") or [0.0] * len(t_ids))]
        is_off = bool(r.get("is_off_policy", is_off_policy_default))
        tw = float(
            think_weight_override
            if think_weight_override is not None
            else r.get("think_weight", think_weight_default)
        )
        rw = float(
            reply_weight_override
            if reply_weight_override is not None
            else r.get("reply_weight", reply_weight_default)
        )
        tok_w, _ = compute_token_opd_weights(
            t_ids,
            opened_think=bool(r.get("opened_think", True)),
            think_weight=tw,
            reply_weight=rw,
            eff_opd_weight=1.0,
            think_close_ids=think_close_ids,
            tok=tok,
        )
        tk = topk_by_pid.get(pid)
        teacher_lps = (
            [float(x) for x in tk["target_logprobs"].tolist()]
            if tk is not None
            else [0.0] * len(t_ids)
        )
        tk_ids = tk["topk_ids"].tolist() if tk is not None else None
        tk_lps = tk["topk_logprobs"].float().tolist() if tk is not None else None

        rec = TrajectoryRecord(
            request_id=idx + 1,
            prompt_len=len(p_ids),
            token_ids=t_ids,
            logprobs=old_lps,
            top_logprobs=[],
            policy_versions=[0] * len(t_ids),
            reward=0.0,
            finish_reason=int(r.get("finish_reason", 0)),
            payload_handle=None,
            teacher_logprobs=teacher_lps,
            opd_weight=(1.0 if tk is not None else 0.0),
            token_opd_weights=tok_w,
            teacher_topk_ids=tk_ids,
            teacher_topk_logprobs=tk_lps,
            is_off_policy=is_off,
        )
        samples.append(from_trajectory(rec, p_ids, reward=0.0))
        advantages.append(0.0)
    return collate(samples), advantages


def _set_cosine_lr(
    optimizer: Any,
    base_lrs: Sequence[float],
    step: int,
    total_steps: int,
    min_ratio: float = 0.1,
) -> tuple[float, float]:
    prog = min(1.0, max(0.0, float(step - 1) / max(1, total_steps - 1)))
    mult = min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))
    lrs: list[float] = []
    for g, blr in zip(optimizer.param_groups, base_lrs, strict=True):
        g["lr"] = float(blr) * mult
        lrs.append(float(g["lr"]))
    return (lrs[0] if lrs else 0.0), (lrs[-1] if lrs else 0.0)


def run_topk_jsd_training(
    *,
    policy: Any,
    adapter_state: Any,
    optimizer: Any,
    rows: Sequence[Mapping[str, Any]],
    topk_by_pid: Mapping[str, Mapping[str, Any]],
    device: str,
    lr: float,
    epochs: int,
    opd_topk_coef: float,
    opd_jsd_beta: float,
    opd_temperature: float,
    base_kl_coef: float,
    micro_batch_size: int,
    batch_trajectories: int,
    chunk_tokens: int,
    max_completion_length: int,
    max_grad_norm: float,
    is_off_policy_default: bool,
    think_close_ids: frozenset[int],
    tok: Any | None,
    think_weight_default: float = 1.0,
    reply_weight_default: float = 1.25,
    think_weight_override: float | None = None,
    reply_weight_override: float | None = None,
    gradient_checkpointing: bool = False,
    obs: LiveObservabilityEngine,
    canary_suite: ProbeSuiteSpec | None = None,
    canary_runner: Any | None = None,
    canary_every_steps: int = 25,
    best_ckpt_dir: Path | None = None,
    auto_intervene: bool = True,
    max_base_kl_abort: float = 0.85,
    min_topk_jsd_drop: float = 0.15,
    seed: int = 20261230,
    stage_label: str = "S1-DISTILL",
) -> dict[str, Any]:
    """Run Stage-1 Distill or Stage-2 On-Policy OPD with ``TensorPlayTrainer`` & Gate-2 breakers."""
    from .trainer import TensorPlayTrainer, TrainerConfig

    usable = [
        r
        for r in rows
        if r.get("keep_for_update", True)
        and len(r.get("token_ids") or ()) > 0
        and str(r.get("prompt_id") or r.get("id") or "") in topk_by_pid
    ]
    if not usable:
        return {
            "steps": 0,
            "usable_trajectories": 0,
            "step1_base_kl": None,
            "step1_topk_jsd": None,
            "loss_mean": None,
            "kl_mean": None,
            "opd_topk_jsd_mean": None,
        }

    ref_swap = ZeroVramBaseRefSwap(policy, optimizer)

    def _ref_fwd(ref_holder: Any, tensors: Any) -> Any:
        if getattr(ref_holder, "_live_backup", None) is not None:
            with tp.no_grad():
                return extract_hidden_and_head(policy, tensors)
        with ref_holder, tp.no_grad():
            return extract_hidden_and_head(policy, tensors)

    saved_lrs = [float(g["lr"]) for g in getattr(optimizer, "param_groups", [])]
    base_lrs: list[float] = []
    if saved_lrs:
        b0 = max(saved_lrs[0], 1e-12)
        for g, olr in zip(optimizer.param_groups, saved_lrs, strict=True):
            scaled = float(lr) * (olr / b0)
            g["lr"] = scaled
            base_lrs.append(scaled)

    rl_cfg = TrainerConfig(
        device=device,
        learning_rate=float(lr),
        gradient_accumulation_steps=1,
        micro_batch_size=max(1, int(micro_batch_size)),
        gradient_checkpointing=bool(gradient_checkpointing),
        amp=False,
        amp_dtype="bfloat16",
        fused_optimizer=str(device).startswith(("cuda", "dcu")),
        max_grad_norm=float(max_grad_norm),
        seed=int(seed),
        loss_type="gspo",
        importance_sampling_level="sequence",
        scale_rewards="none",
        epsilon_low=0.20,
        epsilon_high=0.28,
        delta=3.0,
        max_completion_length=int(max_completion_length),
        kl_coef=float(base_kl_coef),
        kl_type="low_var_kl",
        opd_kl_coef=0.0,
        allow_precomputed_teacher_logprobs=True,
        opd_topk_coef=float(opd_topk_coef),
        opd_jsd_beta=float(opd_jsd_beta),
        opd_temperature=float(opd_temperature),
        opd_topk_chunk_tokens=int(chunk_tokens),
        chunk_tokens=int(chunk_tokens),
        max_offpolicy_tokens=4,
    )
    trainer = TensorPlayTrainer(
        policy,
        rl_cfg,
        optimizer=optimizer,
        forward_fn=extract_hidden_and_head,
        ref_model=(ref_swap if base_kl_coef > 0.0 and ref_swap.active else None),
        ref_fn=_ref_fwd,
    )

    step_span = max(1, int(batch_trajectories))
    steps_per_epoch = max(1, (len(usable) + step_span - 1) // step_span)
    total_steps = steps_per_epoch * max(1, int(epochs))

    losses: list[float] = []
    kls: list[float] = []
    jsds: list[float] = []
    step1_base_kl: float | None = None
    step1_jsd: float | None = None
    global_step = 0
    t0 = time.perf_counter()
    last_good_snap = _snapshot_lora_cpu(adapter_state)

    def _save_best_live(*, step: int, metrics: Mapping[str, Any]) -> None:
        if best_ckpt_dir is None:
            return
        if metrics.get("reason") == "pre_abort_best_fallback":
            _export_snapshot_adapter(
                adapter_state, last_good_snap, best_ckpt_dir, {"step": step, **dict(metrics)}
            )
        else:
            _export_canonical_adapter(
                adapter_state, best_ckpt_dir, {"step": step, **dict(metrics)}
            )

    def _run_canary(ep: int, is_epoch1_end: bool) -> None:
        if canary_suite is None or not callable(canary_runner):
            return
        resolved_probes, recs = canary_runner(step=global_step, epoch=ep)
        if not resolved_probes:
            return
        recent_jsd = (
            sum(jsds[-min(5, len(jsds)) :]) / min(5, len(jsds)) if jsds else None
        )
        sc = obs.check_canary_gate(
            stage=stage_label,
            step=global_step,
            epoch=ep,
            suite=canary_suite,
            records=recs,
            resolved_probes=resolved_probes,
            is_epoch1_end=is_epoch1_end,
            step1_topk_jsd=step1_jsd,
            recent_topk_jsd=recent_jsd,
            min_topk_jsd_drop=min_topk_jsd_drop,
            auto_intervene=auto_intervene,
            save_best_cb=_save_best_live,
        )
        print(
            f"  [GATE-2 CANARY step={global_step} ep={ep}] pass={sc['pass_count']}/{sc['total']} "
            f"pass_rate={sc['pass_rate']:.1%} trunc_in_think={sc['trunc_in_think_count']}",
            flush=True,
        )

    if callable(getattr(policy, "train", None)):
        policy.train(True)

    try:
        for ep in range(1, max(1, int(epochs)) + 1):
            ep_rows = list(usable)
            random.Random(int(seed) + ep * 37).shuffle(ep_rows)
            for start in range(0, len(ep_rows), step_span):
                global_step += 1
                step_t0 = time.perf_counter()
                lr_a, lr_b = _set_cosine_lr(optimizer, base_lrs, global_step, total_steps)
                sub = ep_rows[start : start + step_span]
                rl_batch, advs = build_distill_rl_batch(
                    sub,
                    topk_by_pid=topk_by_pid,
                    think_close_ids=think_close_ids,
                    tok=tok,
                    is_off_policy_default=is_off_policy_default,
                    think_weight_default=think_weight_default,
                    reply_weight_default=reply_weight_default,
                    think_weight_override=think_weight_override,
                    reply_weight_override=reply_weight_override,
                )
                trainer.set_version(0)
                tm = trainer.update(rl_batch, advs, clip_ratio=0.20, kl_coef=base_kl_coef)

                lv = float(tm.get("train/loss", 0.0))
                kv = float(tm.get("train/kl", 0.0))
                jsdv = float(tm.get("train/opd_topk_jsd", tm.get("train/opd_topk_loss", 0.0)))
                gnorm = float(tm.get("train/grad_norm", 0.0))
                step_dt = max(1e-6, time.perf_counter() - step_t0)
                step_toks = sum(len(r["prompt_token_ids"]) + len(r["token_ids"]) for r in sub)
                eff_tps = step_toks / step_dt
                vram_gb = (
                    round(getattr(tp.cuda, "memory_allocated", lambda d=0: 0)(0) / (1024**3), 2)
                    if str(device).startswith(("cuda", "dcu"))
                    else 0.0
                )

                obs.check_train_step_gate(
                    stage=stage_label,
                    step=global_step,
                    epoch=ep,
                    loss=lv,
                    base_kl=kv,
                    topk_jsd=jsdv,
                    grad_norm=gnorm,
                    lr_a=lr_a,
                    lr_b=lr_b,
                    eff_tps=eff_tps,
                    vram_gb=vram_gb,
                    max_base_kl_abort=max_base_kl_abort,
                    auto_intervene=auto_intervene,
                    save_best_cb=_save_best_live,
                )
                last_good_snap = _snapshot_lora_cpu(adapter_state)

                if global_step == 1:
                    step1_base_kl = kv
                    step1_jsd = jsdv
                losses.append(lv)
                kls.append(kv)
                jsds.append(jsdv)

                if global_step == 1 or global_step % 5 == 0 or global_step == total_steps:
                    print(
                        f"  [{stage_label} step={global_step}/{total_steps} ep={ep}/{epochs}] "
                        f"loss={lv:.4f} base_kl={kv:.4f} topk_jsd={jsdv:.4f} "
                        f"lr_B={lr_b:.2e} tps={eff_tps:.1f} elapsed={time.perf_counter() - t0:.1f}s",
                        flush=True,
                    )

                if canary_every_steps > 0 and global_step % int(canary_every_steps) == 0:
                    _run_canary(ep, is_epoch1_end=False)

            if ep == 1:
                _run_canary(ep, is_epoch1_end=True)
    finally:
        for g, olr in zip(getattr(optimizer, "param_groups", []), saved_lrs, strict=True):
            g["lr"] = olr

    return {
        "steps": len(losses),
        "usable_trajectories": len(usable),
        "step1_base_kl": round(step1_base_kl, 6) if step1_base_kl is not None else None,
        "step1_topk_jsd": round(step1_jsd, 6) if step1_jsd is not None else None,
        "loss_mean": round(sum(losses) / len(losses), 5) if losses else None,
        "kl_mean": round(sum(kls) / len(kls), 5) if kls else None,
        "kl_last": round(kls[-1], 5) if kls else None,
        "opd_topk_jsd_mean": round(sum(jsds) / len(jsds), 5) if jsds else None,
        "opd_topk_jsd_last": round(jsds[-1], 5) if jsds else None,
        "best_canary_score": obs.best_canary_score,
        "best_canary_step": obs.best_canary_step,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# 6. Stage 3 Identity SFT (via megaTrain StepExecutor) & DARE-TIES Merge
# ---------------------------------------------------------------------------


def run_identity_sft(
    *,
    policy: Any,
    optimizer: Any,
    sft_samples: Sequence[Any],
    cfg: IdentitySftConfig,
    device: str,
    obs: LiveObservabilityEngine,
    identity_canary_fn: Any | None = None,
    auto_intervene: bool = True,
    seed: int = 20261230,
) -> dict[str, Any]:
    """Train standalone post-hoc Identity LoRA via ``megatrain.StepExecutor`` + Gate-4a."""
    from megatrain import (
        MicroBatchItem,
        StepExecutor,
        TensorBatch,
        pack_samples,
        run_two_stage_1f1b,
        sft_loss_with_head,
        supports_two_stage_1f1b,
    )

    if not sft_samples:
        raise ValueError("identity_sft received 0 samples")

    saved_lrs = [float(g["lr"]) for g in getattr(optimizer, "param_groups", [])]
    if saved_lrs:
        b0 = max(saved_lrs[0], 1e-12)
        for g, olr in zip(optimizer.param_groups, saved_lrs, strict=True):
            g["lr"] = float(cfg.lr) * (olr / b0)

    hw_attr = getattr(policy, "output_head_weight", None)
    hw = hw_attr() if callable(hw_attr) else hw_attr
    if hw is None and getattr(policy, "lm_head", None) is not None:
        hw = policy.lm_head.weight

    executor = StepExecutor(
        policy=policy,
        optimizer=optimizer,
        device=device,
        amp=False,
        amp_dtype="bfloat16",
        max_grad_norm=float(cfg.max_grad_norm),
        forward_fn=lambda tb: policy(tb, return_hidden=True, return_mtp=False),
    )

    def _sft_loss_fn(hidden: Any, tb: Any) -> tuple[Any, Mapping[str, Any]]:
        return sft_loss_with_head(hidden, tb, hw, ce_chunk_tokens=int(cfg.ce_chunk_tokens))

    use_1f1b = (
        bool(cfg.pipeline_1f1b) and int(cfg.grad_accum) >= 2 and supports_two_stage_1f1b(policy)
    )
    policy.train()

    ep_losses: list[float] = []
    final_loss = float("inf")
    t0 = time.perf_counter()

    try:
        for ep in range(1, max(1, int(cfg.max_epochs)) + 1):
            batches = pack_samples(list(sft_samples), int(cfg.pack_tokens), seed=int(seed) + ep * 31)
            step_losses: list[float] = []
            for chunk_start in range(0, len(batches), int(cfg.grad_accum)):
                step_batches = batches[chunk_start : chunk_start + int(cfg.grad_accum)]
                inv_accum = 1.0 / float(len(step_batches))
                if use_1f1b and len(step_batches) >= 2:
                    executor.zero_grad_if_needed(force=True)
                    tb_list = [TensorBatch(b, device=device) for b in step_batches]
                    pending_gpu: list[Any] = []

                    def _pipe_loss(hidden_s1: Any, tb: Any) -> tuple[Any, Any]:
                        loss_t, _ = sft_loss_with_head(
                            hidden_s1, tb, hw, ce_chunk_tokens=int(cfg.ce_chunk_tokens)
                        )
                        return loss_t * inv_accum, loss_t.detach()

                    for _, raw_det in run_two_stage_1f1b(
                        policy, tb_list, _pipe_loss, return_hidden=True, return_mtp=False
                    ):
                        pending_gpu.append(raw_det)
                    executor.finalize_step(dry_run=False, mark_cleared=False)
                    vals = (
                        tp.cat([t.to(tp.float32).reshape(1) for t in pending_gpu], dim=0)
                        .to("cpu")
                        .tolist()
                    )
                    finite = [float(v) for v in vals if math.isfinite(float(v))]
                    if finite:
                        step_losses.append(sum(finite) / len(finite))
                else:
                    items = [
                        MicroBatchItem(
                            start=i,
                            stop=i + 1,
                            payload=TensorBatch(b, device=device),
                            weight=inv_accum,
                        )
                        for i, b in enumerate(step_batches)
                    ]
                    m = executor.execute_microbatches(
                        items,
                        loss_fn=_sft_loss_fn,
                        batch_size=len(items),
                        on_device_accum=True,
                        release_micro_refs=True,
                    )
                    lv = float(m.get("train/loss", float("nan")))
                    if math.isfinite(lv):
                        step_losses.append(lv)

            ep_mean = sum(step_losses) / max(1, len(step_losses)) if step_losses else float("inf")
            ep_losses.append(ep_mean)
            final_loss = ep_mean
            print(
                f"  [IDENTITY-SFT ep={ep}/{cfg.max_epochs}] steps={executor.step_count} "
                f"loss={ep_mean:.4f} (target<{cfg.target_loss}) elapsed={time.perf_counter() - t0:.1f}s",
                flush=True,
            )
            obs.emit(
                "identity_sft_epoch",
                {"epoch": ep, "steps": executor.step_count, "loss": round(ep_mean, 5)},
            )
            if ep_mean < float(cfg.target_loss):
                break
    finally:
        for g, olr in zip(getattr(optimizer, "param_groups", []), saved_lrs, strict=True):
            g["lr"] = olr

    canary_scorecard: dict[str, Any] | None = None
    if callable(identity_canary_fn):
        canary_scorecard = identity_canary_fn()

    gate_summary = obs.check_identity_convergence_gate(
        final_loss=final_loss,
        fail_loss=float(cfg.fail_loss),
        canary_scorecard=canary_scorecard,
        auto_intervene=auto_intervene,
    )
    return {
        "steps": executor.step_count,
        "epochs_run": len(ep_losses),
        "loss_first": round(ep_losses[0], 5) if ep_losses else None,
        "final_loss": round(final_loss, 5) if math.isfinite(final_loss) else None,
        "identity_canary": canary_scorecard,
        "gate_summary": gate_summary,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def run_verified_ties_merge(
    *,
    opd_adapter_dir: Path,
    identity_adapter_dir: Path,
    output_dir: Path,
    cfg: TiesMergeConfig,
    seed: int,
    obs: LiveObservabilityEngine,
    auto_intervene: bool = True,
) -> dict[str, Any]:
    """Run ``merge_lora_adapters`` + Gate-4b exact scaling verification (exit 46)."""
    from megatrain.lora import merge_lora_adapters

    merge_device = str(cfg.device)
    if merge_device.startswith(("cuda", "dcu")) and not tp.cuda.is_available():
        merge_device = "cpu"

    output_dir.mkdir(parents=True, exist_ok=True)
    res = merge_lora_adapters(
        [str(opd_adapter_dir), str(identity_adapter_dir)],
        [float(cfg.opd_weight), float(cfg.identity_weight)],
        str(output_dir),
        method=str(cfg.method),
        density=float(cfg.density),
        anchor_index=int(cfg.anchor_index),
        target_rank=cfg.target_rank,
        seed=int(seed),
        device=merge_device,
    )
    anchor_dir = opd_adapter_dir if int(cfg.anchor_index) == 0 else identity_adapter_dir
    verify_info = obs.check_merged_adapter_config(
        anchor_dir, output_dir, auto_intervene=auto_intervene
    )
    return {**(res if isinstance(res, dict) else {}), "scaling_verification": verify_info}


# ---------------------------------------------------------------------------
# 7. Unified Phase Dispatcher
# ---------------------------------------------------------------------------


class _null_context:
    def __enter__(self) -> None:
        return None

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del exc_type, exc, tb


def run_distill_phase(recipe: DistillRecipe, phase: str) -> dict[str, Any]:
    """Execute one subprocess-isolated distillation/OPD/merge/probe phase."""
    if phase not in DISTILL_PHASES:
        raise ValueError(f"unknown phase {phase!r}; expected one of {DISTILL_PHASES}")

    out_dir = recipe.resolve_path(recipe.paths.output_dir)
    scratch_dir = (
        recipe.resolve_path(recipe.paths.scratch_dir)
        if recipe.paths.scratch_dir.strip()
        else (out_dir / "scratch")
    )
    ckpt_root = out_dir / "checkpoints"
    obs_dir = out_dir / "observability"
    for d in (out_dir, scratch_dir, ckpt_root, obs_dir):
        d.mkdir(parents=True, exist_ok=True)

    run_id = recipe.run_id.strip() or out_dir.name
    obs = LiveObservabilityEngine(obs_dir, run_id)
    report_path = out_dir / f"{recipe.ckpt_prefix}_report.json"
    report = (
        json.loads(report_path.read_text(encoding="utf-8"))
        if report_path.is_file()
        else {"run_id": run_id}
    )
    recipe_base_dir = Path(recipe.recipe_dir) if recipe.recipe_dir else None

    # ---- Stage 3b: ties_merge ----
    if phase == "ties_merge":
        if recipe.paths.ties_opd_adapter.strip():
            opd_dir = recipe.resolve_path(recipe.paths.ties_opd_adapter, must_exist=True)
        else:
            s2_cand = ckpt_root / f"{recipe.ckpt_prefix}_s2_opd"
            s1_cand = ckpt_root / f"{recipe.ckpt_prefix}_s1_distill"
            opd_dir = (
                s2_cand
                if (s2_cand / "adapter_model.safetensors").is_file()
                else s1_cand
            )
        id_dir = (
            recipe.resolve_path(recipe.paths.ties_identity_adapter, must_exist=True)
            if recipe.paths.ties_identity_adapter.strip()
            else ckpt_root / f"{recipe.ckpt_prefix}_posthoc_identity"
        )
        merged_dir = ckpt_root / f"{recipe.ckpt_prefix}_merged_final"
        res = run_verified_ties_merge(
            opd_adapter_dir=opd_dir,
            identity_adapter_dir=id_dir,
            output_dir=merged_dir,
            cfg=recipe.ties_merge,
            seed=recipe.runtime.seed,
            obs=obs,
            auto_intervene=recipe.runtime.auto_intervene,
        )
        payload = {"output_dir": str(merged_dir), **res}
        report["ties_merge"] = payload
        _atomic_write_json(report_path, report)
        return payload

    # Phases below require tokenizer / chat template from base_model_path.
    from mega_spec.chat import ChatTemplateEngine
    from megatrain import load_chat_samples

    base_dir = recipe.resolve_path(recipe.paths.base_model_path, must_exist=True)
    chat_engine = ChatTemplateEngine.from_checkpoint(base_dir)
    tok = getattr(chat_engine, "_tokenizer", None) or getattr(chat_engine, "tokenizer", None)
    eos_ids = frozenset(resolve_eos_token_ids(chat_engine))
    eos_strs = tuple(
        s
        for s in (
            getattr(chat_engine.spec, "eos_token", ""),
            "<|im_end|>",
            "<|endoftext|>",
            "</s>",
        )
        if s
    )
    pad_id = int(getattr(tok, "pad_token_id", None) or next(iter(eos_ids), 0))
    think_close_ids: frozenset[int] = frozenset()
    if tok is not None and hasattr(tok, "token_to_id"):
        tc = tok.token_to_id("</think>")
        if tc is not None and int(tc) >= 0:
            think_close_ids = frozenset([int(tc)])

    # ---- Stage 1a: teacher_rollout ----
    if phase == "teacher_rollout":
        teacher_dir = recipe.resolve_path(recipe.paths.teacher_model_path, must_exist=True)
        prompts_path = recipe.resolve_path(recipe.paths.teacher_prompts_path, must_exist=True)
        prompts = _read_jsonl(prompts_path)
        model, dev = _load_frozen_model(teacher_dir, runtime=recipe.runtime, label="TEACHER")
        items: list[dict[str, Any]] = []
        meta_by_pid: dict[str, dict[str, Any]] = {}
        for idx, p in enumerate(prompts):
            pid = str(p.get("id") or f"t_{idx}")
            p_ids, opened = render_and_encode_prompt(
                chat_engine,
                p["messages"],
                reasoning_effort=recipe.runtime.reasoning_effort,
                max_prompt_tokens=recipe.rollout.max_prompt_tokens,
                tools=p.get("tools"),
            )
            items.append(
                {
                    "prompt_id": pid,
                    "prompt_token_ids": p_ids,
                    "opened_think": opened,
                    "max_new_tokens": int(recipe.rollout.max_new_tokens),
                    "temperature": float(recipe.rollout.temperature),
                    "top_p": float(recipe.rollout.top_p),
                    "top_k": int(recipe.rollout.top_k),
                    "seed": int(recipe.runtime.seed) + idx * 31,
                }
            )
            meta_by_pid[pid] = {
                "category": str(p.get("category") or "teacher"),
                "source": str(p.get("source") or "teacher"),
                "think_weight": float(p.get("think_weight", recipe.distill.think_weight)),
                "reply_weight": float(p.get("reply_weight", recipe.distill.reply_weight)),
                "user_preview": str(p["messages"][-1].get("content", ""))[:120],
            }

        gate1_checked = [False]
        chunk1_buf: list[dict[str, Any]] = []
        gate_target = min(int(recipe.chunk1_gate.gate_size), max(1, len(items)))

        def _on_wave_done(
            *,
            wave_num: int = 0,
            wave_rows: Sequence[Mapping[str, Any]] = (),
            wave_eff_tps: float = 0.0,
            **kw: Any,
        ) -> None:
            del wave_num, kw
            if gate1_checked[0]:
                return
            for r in wave_rows:
                pid = str(r.get("prompt_id") or "")
                chunk1_buf.append({**dict(r), **meta_by_pid.get(pid, {})})
            if len(chunk1_buf) >= gate_target:
                gate1_checked[0] = True
                obs.check_chunk1_gate(
                    chunk1_buf,
                    recipe.teacher_filter,
                    recipe.chunk1_gate,
                    eff_tps=wave_eff_tps,
                    auto_intervene=recipe.runtime.auto_intervene,
                )

        outs, stats = _invoke_batched_rollout(
            model,
            items,
            device=dev,
            eos_ids=eos_ids,
            pad_id=pad_id,
            tok=tok,
            eos_strs=eos_strs,
            think_close_ids=think_close_ids,
            max_new_tokens=recipe.rollout.max_new_tokens,
            batch_size=recipe.rollout.batch_size,
            temperature=recipe.rollout.temperature,
            top_p=recipe.rollout.top_p,
            top_k=recipe.rollout.top_k,
            eos_check_stride=recipe.rollout.eos_check_stride,
            dual_microbatch=recipe.rollout.dual_microbatch,
            use_accel_graph=recipe.rollout.use_accel_graph,
            record_logprobs=True,
            seed=recipe.runtime.seed,
            log_prefix="[MEGARL-S1-TEACHER]",
            resume_jsonl_path=scratch_dir / "s1_teacher_rollouts.jsonl",
            callback_chunk_size=gate_target,
            on_wave_done=_on_wave_done,
        )
        enriched = [
            {**dict(r), **meta_by_pid.get(str(r.get("prompt_id") or ""), {}), "is_off_policy": True}
            for r in outs
        ]
        # Guarantee Gate-1 runs even if all rows were resumed or finished in one wave without callback.
        if not gate1_checked[0] and enriched:
            obs.check_chunk1_gate(
                enriched[:gate_target],
                recipe.teacher_filter,
                recipe.chunk1_gate,
                eff_tps=float(stats.get("rollout_eff_tps", stats.get("eff_tps", 0.0))),
                auto_intervene=recipe.runtime.auto_intervene,
            )
        filtered, fsum = filter_rollouts(enriched, recipe.teacher_filter)
        _atomic_write_json(scratch_dir / "s1_teacher_rollouts_filtered.json", filtered)
        payload = {"filter": fsum, "rollout_stats": stats}
        report["teacher_rollout"] = payload
        _atomic_write_json(report_path, report)
        return payload

    # ---- Stage 1b: base_anchor_rollout ----
    if phase == "base_anchor_rollout":
        prompts_path = recipe.resolve_path(recipe.paths.base_anchor_prompts_path, must_exist=True)
        prompts = _read_jsonl(prompts_path)
        model, dev = _load_frozen_model(base_dir, runtime=recipe.runtime, label="BASE-ANCHOR")
        items = []
        meta_by_pid = {}
        for idx, p in enumerate(prompts):
            pid = str(p.get("id") or f"b_{idx}")
            p_ids, opened = render_and_encode_prompt(
                chat_engine,
                p["messages"],
                reasoning_effort=recipe.runtime.reasoning_effort,
                max_prompt_tokens=recipe.rollout.max_prompt_tokens,
                tools=p.get("tools"),
            )
            items.append(
                {
                    "prompt_id": pid,
                    "prompt_token_ids": p_ids,
                    "opened_think": opened,
                    "max_new_tokens": int(recipe.rollout.max_new_tokens),
                    "temperature": float(recipe.rollout.anchor_temperature),
                    "top_p": float(recipe.rollout.top_p),
                    "top_k": int(recipe.rollout.anchor_top_k),
                    "seed": int(recipe.runtime.seed) + 50000 + idx * 31,
                }
            )
            meta_by_pid[pid] = {
                "category": str(p.get("category") or "anchor_base"),
                "source": "anchor_base",
                "think_weight": float(p.get("think_weight", 1.0)),
                "reply_weight": float(p.get("reply_weight", 1.0)),
            }

        outs, stats = _invoke_batched_rollout(
            model,
            items,
            device=dev,
            eos_ids=eos_ids,
            pad_id=pad_id,
            tok=tok,
            eos_strs=eos_strs,
            think_close_ids=think_close_ids,
            max_new_tokens=recipe.rollout.max_new_tokens,
            batch_size=recipe.rollout.batch_size,
            temperature=recipe.rollout.anchor_temperature,
            top_p=recipe.rollout.top_p,
            top_k=recipe.rollout.anchor_top_k,
            eos_check_stride=recipe.rollout.eos_check_stride,
            dual_microbatch=recipe.rollout.dual_microbatch,
            use_accel_graph=recipe.rollout.use_accel_graph,
            record_logprobs=True,
            seed=recipe.runtime.seed + 5,
            log_prefix="[MEGARL-S1-ANCHOR]",
            resume_jsonl_path=scratch_dir / "s1_base_anchor_rollouts.jsonl",
        )
        enriched = [
            {**dict(r), **meta_by_pid.get(str(r.get("prompt_id") or ""), {}), "is_off_policy": True}
            for r in outs
        ]
        filtered, fsum = filter_rollouts(enriched, recipe.anchor_filter)
        _atomic_write_json(scratch_dir / "s1_base_anchor_rollouts.json", filtered)
        payload = {"filter": fsum, "rollout_stats": stats}
        report["base_anchor_rollout"] = payload
        _atomic_write_json(report_path, report)
        return payload

    # ---- Stage 1c/1d & Stage 2b: Top-K sharded safetensors cache ----
    if phase in ("teacher_topk", "base_topk", "opd_teacher_topk"):
        if phase == "teacher_topk":
            in_rows = json.loads(
                (scratch_dir / "s1_teacher_rollouts_filtered.json").read_text(encoding="utf-8")
            )
            model_src = recipe.resolve_path(recipe.paths.teacher_model_path, must_exist=True)
            prefix = "s1_teacher"
        elif phase == "base_topk":
            in_rows = json.loads(
                (scratch_dir / "s1_base_anchor_rollouts.json").read_text(encoding="utf-8")
            )
            model_src = base_dir
            prefix = "s1_base"
        else:
            in_rows = json.loads(
                (scratch_dir / "s2_opd_rollouts.json").read_text(encoding="utf-8")
            )
            model_src = recipe.resolve_path(recipe.paths.teacher_model_path, must_exist=True)
            prefix = "s2_opd"

        model, dev = _load_frozen_model(model_src, runtime=recipe.runtime, label=prefix.upper())
        stats = score_topk_sharded(
            model,
            in_rows,
            cache_dir=scratch_dir / "topk_shards",
            shard_prefix=prefix,
            device=dev,
            top_k=recipe.topk_cache.top_k,
            temperature=recipe.topk_cache.temperature,
            micro_batch_size=recipe.topk_cache.micro_batch_size,
            chunk_tokens=recipe.topk_cache.chunk_tokens,
            shard_size=recipe.topk_cache.shard_size,
            pad_id=pad_id,
        )
        obs.emit(phase, stats)
        report[phase] = stats
        _atomic_write_json(report_path, report)
        return stats

    # ---- Stage 1e: distill_update ----
    if phase == "distill_update":
        t_rows = json.loads(
            (scratch_dir / "s1_teacher_rollouts_filtered.json").read_text(encoding="utf-8")
        )
        b_path = scratch_dir / "s1_base_anchor_rollouts.json"
        b_rows = json.loads(b_path.read_text(encoding="utf-8")) if b_path.is_file() else []
        all_rows = list(t_rows) + list(b_rows)
        topk_map: dict[str, dict[str, Any]] = {}
        topk_map.update(load_topk_shards_by_id(scratch_dir / "topk_shards", "s1_teacher"))
        topk_map.update(load_topk_shards_by_id(scratch_dir / "topk_shards", "s1_base"))

        policy, adapter_state, optimizer, load_info, out_dev = _load_student_model(
            base_dir,
            recipe=recipe,
            learning_rate=recipe.distill.lr,
            seed=recipe.runtime.seed,
        )
        if hasattr(policy, "enable_gradient_checkpointing"):
            policy.enable_gradient_checkpointing(
                recipe.runtime.gc_stride > 0, stride=max(1, int(recipe.runtime.gc_stride))
            )

        def _canary_runner(*, step: int, epoch: int) -> tuple[tuple[CanarySpec, ...], list[dict[str, Any]]]:
            del step, epoch
            resolved = recipe.live_canary.resolve_probes(base_dir=recipe_base_dir)
            if not resolved:
                return (), []
            _, recs = _run_probe_suite(
                policy=policy,
                adapter_state=adapter_state,
                chat_engine=chat_engine,
                tok=tok,
                eos_ids=eos_ids,
                eos_strs=eos_strs,
                pad_id=pad_id,
                think_close_ids=think_close_ids,
                suite=recipe.live_canary,
                recipe_dir=recipe_base_dir,
                device=out_dev,
                reasoning_effort=recipe.runtime.reasoning_effort,
                seed=recipe.runtime.seed,
                exact_restore=True,
                use_accel_graph=False,
                log_prefix="[MEGARL-CANARY]",
            )
            return resolved, recs

        res = run_topk_jsd_training(
            policy=policy,
            adapter_state=adapter_state,
            optimizer=optimizer,
            rows=all_rows,
            topk_by_pid=topk_map,
            device=out_dev,
            lr=recipe.distill.lr,
            epochs=recipe.distill.epochs,
            opd_topk_coef=recipe.distill.opd_topk_coef,
            opd_jsd_beta=recipe.distill.jsd_beta,
            opd_temperature=recipe.distill.temperature,
            base_kl_coef=recipe.distill.base_kl_coef,
            micro_batch_size=recipe.distill.micro_batch_size,
            batch_trajectories=recipe.distill.batch_trajectories,
            chunk_tokens=recipe.distill.chunk_tokens,
            max_completion_length=recipe.rollout.max_new_tokens,
            max_grad_norm=recipe.distill.max_grad_norm,
            is_off_policy_default=True,
            think_close_ids=think_close_ids,
            tok=tok,
            think_weight_default=recipe.distill.think_weight,
            reply_weight_default=recipe.distill.reply_weight,
            gradient_checkpointing=(recipe.runtime.gc_stride > 0),
            obs=obs,
            canary_suite=recipe.live_canary,
            canary_runner=_canary_runner,
            canary_every_steps=recipe.distill.canary_every_steps,
            best_ckpt_dir=ckpt_root / f"{recipe.ckpt_prefix}_s1_best",
            auto_intervene=recipe.runtime.auto_intervene,
            max_base_kl_abort=recipe.distill.max_base_kl_abort,
            min_topk_jsd_drop=recipe.distill.min_topk_jsd_drop,
            seed=recipe.runtime.seed,
            stage_label="S1-DISTILL",
        )
        ckpt_dir = _export_canonical_adapter(
            adapter_state, ckpt_root / f"{recipe.ckpt_prefix}_s1_distill", res
        )
        payload = {"ckpt_dir": str(ckpt_dir), "load_info": load_info, **res}
        report["distill_update"] = payload
        _atomic_write_json(report_path, report)
        return payload

    # ---- Stage 2a: opd_rollout ----
    if phase == "opd_rollout":
        s1_dir = (
            recipe.resolve_path(recipe.paths.adapter_dir, must_exist=True)
            if recipe.paths.adapter_dir.strip()
            else ckpt_root / f"{recipe.ckpt_prefix}_s1_distill"
        )
        policy, adapter_state, _, _, out_dev = _load_student_model(
            base_dir,
            recipe=recipe,
            learning_rate=recipe.opd.lr,
            adapter_dir=s1_dir,
            obs=obs,
        )
        obs.check_adapter_scaling_gate(
            adapter_state, s1_dir, auto_intervene=recipe.runtime.auto_intervene
        )
        src_prompts = recipe.paths.opd_prompts_path.strip() or recipe.paths.teacher_prompts_path
        prompts = _read_jsonl(recipe.resolve_path(src_prompts, must_exist=True))
        rng = random.Random(int(recipe.runtime.seed) + 202)
        rng.shuffle(prompts)
        selected = prompts[: min(int(recipe.opd.prompts_count), len(prompts))]
        items = []
        meta_by_pid = {}
        for idx, p in enumerate(selected):
            pid = str(p.get("id") or f"opd_{idx}")
            p_ids, opened = render_and_encode_prompt(
                chat_engine,
                p["messages"],
                reasoning_effort=recipe.runtime.reasoning_effort,
                max_prompt_tokens=recipe.rollout.max_prompt_tokens,
                tools=p.get("tools"),
            )
            items.append(
                {
                    "prompt_id": pid,
                    "prompt_token_ids": p_ids,
                    "opened_think": opened,
                    "max_new_tokens": int(recipe.rollout.max_new_tokens),
                    "temperature": float(recipe.rollout.temperature),
                    "top_p": float(recipe.rollout.top_p),
                    "top_k": int(recipe.rollout.top_k),
                    "seed": int(recipe.runtime.seed) + 90000 + idx * 31,
                }
            )
            meta_by_pid[pid] = {
                "category": str(p.get("category") or "opd_s2"),
                "think_weight": float(recipe.opd.think_weight),
                "reply_weight": float(recipe.opd.reply_weight),
            }

        with _merged_lora_context(adapter_state, exact_restore=False):
            outs, stats = _invoke_batched_rollout(
                policy,
                items,
                device=out_dev,
                eos_ids=eos_ids,
                pad_id=pad_id,
                tok=tok,
                eos_strs=eos_strs,
                think_close_ids=think_close_ids,
                max_new_tokens=recipe.rollout.max_new_tokens,
                batch_size=recipe.rollout.student_batch_size,
                temperature=recipe.rollout.temperature,
                top_p=recipe.rollout.top_p,
                top_k=recipe.rollout.top_k,
                eos_check_stride=recipe.rollout.eos_check_stride,
                dual_microbatch=recipe.rollout.dual_microbatch,
                use_accel_graph=recipe.rollout.use_accel_graph,
                record_logprobs=True,
                seed=recipe.runtime.seed + 2,
                log_prefix="[MEGARL-S2-OPD-ROLLOUT]",
                resume_jsonl_path=scratch_dir / "s2_opd_rollouts.jsonl",
            )
        enriched = [
            {**dict(r), **meta_by_pid.get(str(r.get("prompt_id") or ""), {}), "is_off_policy": False}
            for r in outs
        ]
        filtered, fsum = filter_rollouts(enriched, recipe.teacher_filter)
        _atomic_write_json(scratch_dir / "s2_opd_rollouts.json", filtered)
        payload = {"filter": fsum, "rollout_stats": stats}
        report["opd_rollout"] = payload
        _atomic_write_json(report_path, report)
        return payload

    # ---- Stage 2c: opd_update ----
    if phase == "opd_update":
        s1_dir = (
            recipe.resolve_path(recipe.paths.adapter_dir, must_exist=True)
            if recipe.paths.adapter_dir.strip()
            else ckpt_root / f"{recipe.ckpt_prefix}_s1_distill"
        )
        policy, adapter_state, optimizer, load_info, out_dev = _load_student_model(
            base_dir,
            recipe=recipe,
            learning_rate=recipe.opd.lr,
            adapter_dir=s1_dir,
            obs=obs,
        )
        obs.check_adapter_scaling_gate(
            adapter_state, s1_dir, auto_intervene=recipe.runtime.auto_intervene
        )
        if hasattr(policy, "enable_gradient_checkpointing"):
            policy.enable_gradient_checkpointing(
                recipe.runtime.gc_stride > 0, stride=max(1, int(recipe.runtime.gc_stride))
            )
        rows = json.loads((scratch_dir / "s2_opd_rollouts.json").read_text(encoding="utf-8"))
        topk_map = load_topk_shards_by_id(scratch_dir / "topk_shards", "s2_opd")
        res = run_topk_jsd_training(
            policy=policy,
            adapter_state=adapter_state,
            optimizer=optimizer,
            rows=rows,
            topk_by_pid=topk_map,
            device=out_dev,
            lr=recipe.opd.lr,
            epochs=recipe.opd.epochs,
            opd_topk_coef=recipe.opd.opd_topk_coef,
            opd_jsd_beta=recipe.opd.jsd_beta,
            opd_temperature=recipe.opd.temperature,
            base_kl_coef=recipe.opd.base_kl_coef,
            micro_batch_size=recipe.opd.micro_batch_size,
            batch_trajectories=recipe.opd.batch_trajectories,
            chunk_tokens=recipe.opd.chunk_tokens,
            max_completion_length=recipe.rollout.max_new_tokens,
            max_grad_norm=recipe.opd.max_grad_norm,
            is_off_policy_default=False,
            think_close_ids=think_close_ids,
            tok=tok,
            think_weight_override=recipe.opd.think_weight,
            reply_weight_override=recipe.opd.reply_weight,
            gradient_checkpointing=(recipe.runtime.gc_stride > 0),
            obs=obs,
            canary_every_steps=recipe.opd.canary_every_steps,
            best_ckpt_dir=ckpt_root / f"{recipe.ckpt_prefix}_s2_best",
            auto_intervene=recipe.runtime.auto_intervene,
            max_base_kl_abort=recipe.opd.max_base_kl_abort,
            seed=recipe.runtime.seed + 22,
            stage_label="S2-OPD",
        )
        ckpt_dir = _export_canonical_adapter(
            adapter_state, ckpt_root / f"{recipe.ckpt_prefix}_s2_opd", res
        )
        payload = {"ckpt_dir": str(ckpt_dir), "load_info": load_info, **res}
        report["opd_update"] = payload
        _atomic_write_json(report_path, report)
        return payload

    # ---- Stage 3a: identity_sft ----
    if phase == "identity_sft":
        id_path = recipe.resolve_path(recipe.paths.identity_sft_path, must_exist=True)
        think_kwargs = {
            "enable_thinking": recipe.runtime.reasoning_effort != "none",
            "reasoning_effort": recipe.runtime.reasoning_effort,
        }
        id_samples = load_chat_samples(
            str(id_path),
            chat_engine,
            template_kwargs=think_kwargs,
            max_length=recipe.identity_sft.max_seq_len,
        )
        policy, adapter_state, optimizer, load_info, out_dev = _load_student_model(
            base_dir,
            recipe=recipe,
            learning_rate=recipe.identity_sft.lr,
            seed=recipe.runtime.seed + 303,
        )
        if hasattr(policy, "enable_gradient_checkpointing"):
            policy.enable_gradient_checkpointing(
                recipe.runtime.gc_stride > 0, stride=max(1, int(recipe.runtime.gc_stride))
            )

        def _identity_canary() -> dict[str, Any] | None:
            resolved = recipe.identity_canary.resolve_probes(base_dir=recipe_base_dir)
            if not resolved:
                return None
            sc, _ = _run_probe_suite(
                policy=policy,
                adapter_state=adapter_state,
                chat_engine=chat_engine,
                tok=tok,
                eos_ids=eos_ids,
                eos_strs=eos_strs,
                pad_id=pad_id,
                think_close_ids=think_close_ids,
                suite=recipe.identity_canary,
                recipe_dir=recipe_base_dir,
                device=out_dev,
                reasoning_effort=recipe.runtime.reasoning_effort,
                seed=recipe.runtime.seed + 404,
                exact_restore=True,
                use_accel_graph=False,
                log_prefix="[MEGARL-ID-CANARY]",
            )
            return sc

        res = run_identity_sft(
            policy=policy,
            optimizer=optimizer,
            sft_samples=id_samples,
            cfg=recipe.identity_sft,
            device=out_dev,
            obs=obs,
            identity_canary_fn=_identity_canary,
            auto_intervene=recipe.runtime.auto_intervene,
            seed=recipe.runtime.seed + 303,
        )
        ckpt_dir = _export_canonical_adapter(
            adapter_state, ckpt_root / f"{recipe.ckpt_prefix}_posthoc_identity", res
        )
        payload = {"ckpt_dir": str(ckpt_dir), "load_info": load_info, **res}
        report["identity_sft"] = payload
        _atomic_write_json(report_path, report)
        return payload

    # ---- Probes (probe_s1 | probe_s2 | probe_merged) ----
    default_map = {
        "probe_s1": ckpt_root / f"{recipe.ckpt_prefix}_s1_distill",
        "probe_s2": ckpt_root / f"{recipe.ckpt_prefix}_s2_opd",
        "probe_merged": ckpt_root / f"{recipe.ckpt_prefix}_merged_final",
    }
    adir = (
        recipe.resolve_path(recipe.paths.adapter_dir, must_exist=True)
        if recipe.paths.adapter_dir.strip()
        else default_map[phase]
    )
    policy, adapter_state, _, _, out_dev = _load_student_model(
        base_dir,
        recipe=recipe,
        learning_rate=recipe.distill.lr,
        adapter_dir=adir,
        obs=obs,
    )
    loaded_scaling = obs.check_adapter_scaling_gate(
        adapter_state, adir, auto_intervene=recipe.runtime.auto_intervene
    )
    t0 = time.perf_counter()
    scorecard, records = _run_probe_suite(
        policy=policy,
        adapter_state=adapter_state,
        chat_engine=chat_engine,
        tok=tok,
        eos_ids=eos_ids,
        eos_strs=eos_strs,
        pad_id=pad_id,
        think_close_ids=think_close_ids,
        suite=recipe.diagnostic_probe,
        recipe_dir=recipe_base_dir,
        device=out_dev,
        reasoning_effort=recipe.runtime.reasoning_effort,
        seed=recipe.runtime.seed,
        exact_restore=False,
        use_accel_graph=recipe.rollout.use_accel_graph,
        log_prefix=f"[MEGARL-{phase.upper()}]",
    )
    diag = _write_diagnostic_artifacts(
        out_dir,
        stage_tag=phase,
        max_new_tokens=recipe.diagnostic_probe.max_new_tokens,
        elapsed_sec=time.perf_counter() - t0,
        scorecard=scorecard,
        records=records,
    )
    diag["loaded_adapter_dir"] = str(adir)
    diag["loaded_scaling"] = round(float(loaded_scaling), 6)
    obs.emit(phase, {k: v for k, v in diag.items() if not isinstance(v, list)})
    report[phase] = diag
    _atomic_write_json(report_path, report)
    return diag


__all__ = [
    "DEFAULT_LORA_TARGET_MODULES",
    "DISTILL_PHASES",
    "DistillRecipe",
    "DistillStageConfig",
    "IdentitySftConfig",
    "LoraRecipeConfig",
    "OpdStageConfig",
    "PathsConfig",
    "RECIPE_SCHEMA_VERSION",
    "RolloutRecipeConfig",
    "RuntimeConfig",
    "TiesMergeConfig",
    "TopKCacheConfig",
    "ZeroVramBaseRefSwap",
    "build_distill_rl_batch",
    "compute_token_opd_weights",
    "find_think_close_token_index",
    "render_and_encode_prompt",
    "resolve_eos_token_ids",
    "run_distill_phase",
    "run_identity_sft",
    "run_topk_jsd_training",
    "run_verified_ties_merge",
]
