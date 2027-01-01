# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for declarative JSON distillation, sharded Top-K cache, circuit breakers, and CLI."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import tensorplay as tp
from mega_spec.geometry import CausalLMGeometry
from megatrain.lora import LoraConfig, inject_lora
from megatrain.models import GenericCausalLMForTraining

from megarl.circuit_breaker import (
    CanarySpec,
    Chunk1GateSpec,
    CircuitBreakerError,
    EXIT_CHUNK1_QUALITY,
    EXIT_IDENTITY_UNCONVERGED,
    EXIT_KL_OR_LOOP,
    EXIT_SCALING_MISMATCH,
    EXIT_UNDER_MIGRATING,
    LiveObservabilityEngine,
    ProbeSuiteSpec,
    QualityFilterSpec,
    TextRuleSpec,
    detect_think_near_loop,
    evaluate_canary_record,
    evaluate_probe_suite,
    filter_rollouts,
)
from megarl.distill_cache import (
    load_topk_manifest,
    load_topk_shards_by_id,
    score_topk_sharded,
)
from megarl.distill_runner import (
    DISTILL_PHASES,
    DistillRecipe,
    DistillStageConfig,
    HardcaseConfig,
    OpdStageConfig,
    SpanSuppressRule,
    apply_sop_think_reweighting,
    apply_span_topk_suppression,
    build_distill_rl_batch,
    count_opd_failure_exposure,
    run_distill_phase,
    select_stratified_anchors,
)
from megarl.logprobs import token_topk_logprobs_with_head
from megarl.losses import topk_skew_jsd_loss_with_head


def _workspace_env() -> dict[str, str]:
    ws_root = Path(__file__).resolve().parents[2]
    paths = [
        str(ws_root / "tensorplay-main"),
        str(ws_root / "megaTrain" / "src"),
        str(ws_root / "megaTrain" / "packages" / "mega-model" / "src"),
        str(ws_root / "megaInfer" / "src"),
        str(ws_root / "megaRL" / "src"),
        str(ws_root / "tensorplay-observability" / "src"),
    ]
    env = dict(os.environ)
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    return env


def _build_tiny_qwen_checkpoint(
    root: Path,
    *,
    seed: int = 101,
    vocab: int = 48,
    hidden: int = 32,
    inter: int = 64,
    num_layers: int = 2,
) -> Path:
    """Create a real loadable GenericCausalLMForTraining checkpoint + tokenizer."""
    from tokenizers import Tokenizer, models, pre_tokenizers

    root.mkdir(parents=True, exist_ok=True)
    special_tokens = [
        "<pad>",
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
    ]
    words = [
        "user",
        "assistant",
        "system",
        "hello",
        "world",
        "soulplay",
        "tensorplay",
        "human",
        "warm",
        "drive",
        "car",
        "yes",
        "no",
        "weather",
        "reply",
        "think",
    ]
    vocab_map: dict[str, int] = {}
    for tok in special_tokens + words:
        if tok not in vocab_map and len(vocab_map) < vocab:
            vocab_map[tok] = len(vocab_map)
    while len(vocab_map) < vocab:
        vocab_map[f"tok{len(vocab_map)}"] = len(vocab_map)

    tok = Tokenizer(models.WordLevel(vocab=vocab_map, unk_token="<pad>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(str(root / "tokenizer.json"))

    chat_template = (
        "{% for m in messages %}"
        "<|im_start|> {{ m['role'] }} {{ m['content'] }} <|im_end|> "
        "{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|> assistant {% endif %}"
    )
    (root / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "eos_token": "<|im_end|>",
                "pad_token": "<pad>",
                "chat_template": chat_template,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    cfg = {
        "model_type": "qwen3",
        "architectures": ["Qwen3ForCausalLM"],
        "vocab_size": vocab,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": num_layers,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": hidden // 4,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "tie_word_embeddings": False,
        "eos_token_id": vocab_map["<|im_end|>"],
    }
    (root / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    tp.manual_seed(seed)
    scale = 0.06
    head_dim = hidden // 4
    kv_dim = 2 * head_dim
    weights: dict[str, tp.Tensor] = {
        "model.embed_tokens.weight": tp.randn((vocab, hidden), dtype=tp.float32) * scale,
        "model.norm.weight": tp.ones((hidden,), dtype=tp.float32),
        "lm_head.weight": tp.randn((vocab, hidden), dtype=tp.float32) * scale,
    }
    for i in range(num_layers):
        p = f"model.layers.{i}"
        weights[f"{p}.input_layernorm.weight"] = tp.ones((hidden,), dtype=tp.float32)
        weights[f"{p}.post_attention_layernorm.weight"] = tp.ones((hidden,), dtype=tp.float32)
        weights[f"{p}.self_attn.q_proj.weight"] = tp.randn((hidden, hidden), dtype=tp.float32) * scale
        weights[f"{p}.self_attn.k_proj.weight"] = tp.randn((kv_dim, hidden), dtype=tp.float32) * scale
        weights[f"{p}.self_attn.v_proj.weight"] = tp.randn((kv_dim, hidden), dtype=tp.float32) * scale
        weights[f"{p}.self_attn.o_proj.weight"] = tp.randn((hidden, hidden), dtype=tp.float32) * scale
        weights[f"{p}.mlp.gate_proj.weight"] = tp.randn((inter, hidden), dtype=tp.float32) * scale
        weights[f"{p}.mlp.up_proj.weight"] = tp.randn((inter, hidden), dtype=tp.float32) * scale
        weights[f"{p}.mlp.down_proj.weight"] = tp.randn((hidden, inter), dtype=tp.float32) * scale

    tp.save(weights, root / "model.safetensors")
    return root


# ---------------------------------------------------------------------------
# 1. Declarative DistillRecipe JSON Schema Tests
# ---------------------------------------------------------------------------


def test_distill_recipe_json_roundtrip_and_overrides(tmp_path: Path) -> None:
    probes_file = tmp_path / "probes_14.jsonl"
    probes_file.write_text(
        json.dumps(
            {
                "probe_id": "p_logic",
                "messages": [{"role": "user", "content": "drive or walk?"}],
                "required_any_regexes": ["drive|car"],
                "max_reply_chars": 200,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    recipe_path = tmp_path / "recipe.json"
    raw = {
        "schema_version": 1,
        "run_id": "unit_distill",
        "ckpt_prefix": "ckpt_u",
        "paths": {
            "base_model_path": "/tmp/base",
            "teacher_model_path": "/tmp/teacher",
            "output_dir": str(tmp_path / "out"),
        },
        "lora": {
            "r": 32,
            "lora_alpha": 16,
            "use_rslora": True,
            "init_method": "milora_zero",
        },
        "distill": {"lr": 1.0e-5, "jsd_beta": 0.75, "max_base_kl_abort": 0.85},
        "opd": {"lr": 8.0e-6, "jsd_beta": 0.25, "prompts_count": 240},
        "identity_sft": {"target_loss": 0.35, "fail_loss": 0.50},
        "ties_merge": {"method": "dare_ties", "opd_weight": 1.0, "identity_weight": 0.55},
        "chunk1_gate": {
            "gate_size": 64,
            "max_raw_brand_leak_rate": 0.10,
            "filtered_brand_leak_max": 0,
            "min_pass_rate": 0.60,
            "max_trunc_rate": 0.25,
        },
        "diagnostic_probe": {
            "name": "diag_14",
            "probes_jsonl": "probes_14.jsonl",
            "max_new_tokens": 2048,
        },
    }
    recipe_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")

    loaded = DistillRecipe.from_json(recipe_path)
    assert loaded.run_id == "unit_distill"
    assert loaded.lora.r == 32 and loaded.lora.lora_alpha == 16 and loaded.lora.use_rslora is True
    assert loaded.distill.jsd_beta == 0.75 and loaded.opd.jsd_beta == 0.25
    assert loaded.chunk1_gate.max_raw_brand_leak_rate == 0.10
    assert loaded.chunk1_gate.filtered_brand_leak_max == 0

    # Relative probes_jsonl resolves cleanly from recipe_dir
    resolved = loaded.diagnostic_probe.resolve_probes(base_dir=Path(loaded.recipe_dir or ""))
    assert len(resolved) == 1 and resolved[0].probe_id == "p_logic"

    # Overrides do not mutate original frozen dataclass
    overridden = loaded.with_overrides(
        base_model_path="/override/base",
        split_layer=16,
        auto_intervene=False,
    )
    assert loaded.paths.base_model_path == "/tmp/base"
    assert overridden.paths.base_model_path == "/override/base"
    assert overridden.runtime.split_layer == 16
    assert overridden.runtime.auto_intervene is False

    # Roundtrip to JSON
    out_json = tmp_path / "roundtrip.json"
    overridden.to_json(out_json)
    reloaded = DistillRecipe.from_json(out_json)
    assert reloaded.paths.base_model_path == "/override/base"
    assert reloaded.runtime.split_layer == 16

    # Invalid schema validation
    with pytest.raises(ValueError, match="schema_version"):
        DistillRecipe.from_dict({"schema_version": 99})
    with pytest.raises(ValueError, match="jsd_beta"):
        DistillRecipe.from_dict({"distill": {"jsd_beta": 1.5}})
    with pytest.raises(ValueError, match="ties_merge.method"):
        DistillRecipe.from_dict({"ties_merge": {"method": "unknown"}})
    assert len(DISTILL_PHASES) == 17
    assert "hardcase_rollout" in DISTILL_PHASES and "hardcase_topk" in DISTILL_PHASES
    assert isinstance(loaded.hardcase, HardcaseConfig)
    assert loaded.distill.base_kl_log_every == 5


# ---------------------------------------------------------------------------
# 2. Sharded safetensors Top-K Cache Round-Trip & Resume Tests
# ---------------------------------------------------------------------------


def test_sharded_safetensors_topk_cache_roundtrip_and_resume(tmp_path: Path) -> None:
    tp.manual_seed(17)
    geom = CausalLMGeometry(
        model_type="qwen3",
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        intermediate_size=32,
        max_position_embeddings=32,
    )
    model = GenericCausalLMForTraining(geom, device="cpu", dtype=tp.float32)
    model.eval()

    rollouts_part1 = [
        {"prompt_id": f"p{i}", "prompt_token_ids": [1, 2, 3], "token_ids": [4 + i, 5 + i, 6 + i, 7 + i]}
        for i in range(5)
    ]
    # Include one filtered-out row that must be skipped
    rollouts_part1.append(
        {
            "prompt_id": "p_skip",
            "prompt_token_ids": [1, 2],
            "token_ids": [3, 4],
            "keep_for_update": False,
        }
    )

    cache_dir = tmp_path / "topk_shards"
    stats1 = score_topk_sharded(
        model,
        rollouts_part1,
        cache_dir=cache_dir,
        shard_prefix="s1_teacher",
        device="cpu",
        top_k=6,
        micro_batch_size=2,
        chunk_tokens=4,
        shard_size=2,
        topk_dtype=tp.float32,
    )
    assert stats1["newly_scored_rows"] == 5
    assert stats1["resumed_rows"] == 0
    assert stats1["shards_written"] == 3

    # Verify canonical safetensors only (no legacy custom binary blobs)
    shard_files = sorted(cache_dir.glob("s1_teacher_shard_*.safetensors"))
    assert len(shard_files) == 3
    manifest = load_topk_manifest(cache_dir, "s1_teacher")
    assert manifest is not None
    assert manifest["total_rows"] == 5
    assert len(manifest["shards"]) == 3

    # Exact numerical round-trip vs direct token_topk_logprobs_with_head
    loaded = load_topk_shards_by_id(cache_dir, "s1_teacher")
    assert set(loaded.keys()) == {"p0", "p1", "p2", "p3", "p4"}
    seq = tp.tensor([[1, 2, 3, 4, 5, 6, 7]], dtype=tp.long)
    mask = tp.tensor([[0, 0, 0, 1, 1, 1, 1]], dtype=tp.float32)
    with tp.no_grad():
        h = model(seq, return_hidden=True, return_mtp=False)
        ref_tgt, ref_ids, ref_lps = token_topk_logprobs_with_head(
            h, seq, model.output_head_weight, top_k=6, mask=mask, causal_shift=True
        )
    assert float((loaded["p0"]["target_logprobs"] - ref_tgt[0, 3:]).abs().max().item()) < 1e-5
    assert bool((loaded["p0"]["topk_ids"] == ref_ids[0, 3:]).all().item())
    assert float((loaded["p0"]["topk_logprobs"] - ref_lps[0, 3:]).abs().max().item()) < 1e-5

    # Resumable scoring: existing 5 rows skipped, 2 new rows written to shard 0003
    rollouts_part2 = rollouts_part1 + [
        {"prompt_id": "p5", "prompt_token_ids": [1, 2, 3], "token_ids": [10, 11, 12]},
        {"prompt_id": "p6", "prompt_token_ids": [1, 2, 3], "token_ids": [13, 14, 15]},
    ]
    stats2 = score_topk_sharded(
        model,
        rollouts_part2,
        cache_dir=cache_dir,
        shard_prefix="s1_teacher",
        device="cpu",
        top_k=6,
        micro_batch_size=2,
        chunk_tokens=4,
        shard_size=2,
        topk_dtype=tp.float32,
    )
    assert stats2["resumed_rows"] == 5
    assert stats2["newly_scored_rows"] == 2
    assert stats2["shards_written"] == 1
    loaded2 = load_topk_shards_by_id(cache_dir, "s1_teacher")
    assert set(loaded2.keys()) == {"p0", "p1", "p2", "p3", "p4", "p5", "p6"}


# ---------------------------------------------------------------------------
# 3. All 5 Circuit-Breaker Exit Codes (42..46) & Declarative Specs
# ---------------------------------------------------------------------------


def test_circuit_breaker_exit_43_raw_vs_filtered_brand_leak(tmp_path: Path) -> None:
    obs = LiveObservabilityEngine(tmp_path / "obs", run_id="cb43")
    fspec = QualityFilterSpec(
        drop_truncated=True,
        drop_unclosed_think=True,
        drop_empty_reply=True,
        brand_leak_regexes=(r"(omnidimen|\bqwen\b|通义千问)",),
        named_rules=(
            TextRuleSpec(name="ai_disclaimer", substrings=("作为AI",), scope="both"),
        ),
    )
    gate = Chunk1GateSpec(
        gate_size=20,
        max_raw_brand_leak_rate=0.10,
        filtered_brand_leak_max=0,
        min_pass_rate=0.60,
        max_trunc_rate=0.25,
    )

    # Case A: 1/20 (5% <= 10%) raw <think> brand self-mention is filtered out -> PASSES!
    rows_ok = [
        {
            "prompt_id": f"r{i}",
            "text": "<think>hmm</think>hello friend",
            "finish_reason": 0,
            "user_preview": "hi",
        }
        for i in range(19)
    ] + [
        {
            "prompt_id": "r_leak",
            "text": "<think>as OmniDimen I think...</think>normal reply",
            "finish_reason": 0,
            "user_preview": "hi",
        }
    ]
    filtered, summary = obs.check_chunk1_gate(rows_ok, fspec, gate, eff_tps=480.0)
    assert summary["raw_brand_leak_count"] == 1
    assert summary["raw_brand_leak_rate"] == pytest.approx(0.05)
    assert summary["filtered_brand_leak_count"] == 0
    assert summary["pass_rate"] == pytest.approx(0.95)
    assert obs.chunk1_md_path.is_file()
    assert obs.events_path.is_file()
    assert sum(1 for r in filtered if r["keep"]) == 19

    # Case B: raw_brand_leak_rate = 3/20 = 15% > 10% -> exit 43!
    rows_high_raw = rows_ok[:17] + [
        {
            "prompt_id": f"leak_{j}",
            "text": "<think>Qwen self-mention</think>reply",
            "finish_reason": 0,
        }
        for j in range(3)
    ]
    with pytest.raises(CircuitBreakerError) as exc_raw:
        obs.check_chunk1_gate(rows_high_raw, fspec, gate)
    assert exc_raw.value.exit_code == EXIT_CHUNK1_QUALITY == 43

    # Case C: raw_brand_leak_rate = 5% <= 10% BUT drop_brand_leaks=False -> filtered leak > 0 -> exit 43!
    fspec_nodrop = QualityFilterSpec(
        brand_leak_regexes=(r"(omnidimen|\bqwen\b)",),
        drop_brand_leaks=False,
    )
    with pytest.raises(CircuitBreakerError) as exc_filt:
        obs.check_chunk1_gate(rows_ok, fspec_nodrop, gate)
    assert exc_filt.value.exit_code == EXIT_CHUNK1_QUALITY == 43

    # Case D: trunc_rate = 6/20 = 30% > 25% -> exit 43!
    rows_trunc = rows_ok[:14] + [
        {"prompt_id": f"t_{j}", "text": "<think>cut off", "finish_reason": 1}
        for j in range(6)
    ]
    with pytest.raises(CircuitBreakerError) as exc_trunc:
        obs.check_chunk1_gate(rows_trunc, fspec, gate)
    assert exc_trunc.value.exit_code == EXIT_CHUNK1_QUALITY == 43

    # Case E: pass_rate < 60% due to banned ai_disclaimer -> exit 43!
    rows_low_pass = rows_ok[:10] + [
        {"prompt_id": f"ai_{j}", "text": "<think>ok</think>作为AI我不能", "finish_reason": 0}
        for j in range(10)
    ]
    with pytest.raises(CircuitBreakerError) as exc_pass:
        obs.check_chunk1_gate(rows_low_pass, fspec, gate)
    assert exc_pass.value.exit_code == EXIT_CHUNK1_QUALITY == 43


def test_circuit_breaker_exit_42_and_44_and_45_and_46(tmp_path: Path) -> None:
    obs = LiveObservabilityEngine(tmp_path / "obs", run_id="cb_all")
    saved_best: list[dict] = []

    def _save_best(*, step: int, metrics: dict) -> None:
        saved_best.append({"step": step, **metrics})

    # --- Exit 42a: base_kl > max_base_kl_abort saves best first ---
    with pytest.raises(CircuitBreakerError) as exc_kl:
        obs.check_train_step_gate(
            stage="S1",
            step=5,
            epoch=1,
            loss=0.5,
            base_kl=0.95,
            topk_jsd=0.4,
            grad_norm=0.2,
            lr_a=1e-5,
            lr_b=2e-5,
            eff_tps=500.0,
            vram_gb=10.0,
            max_base_kl_abort=0.85,
            save_best_cb=_save_best,
        )
    assert exc_kl.value.exit_code == EXIT_KL_OR_LOOP == 42
    assert len(saved_best) == 1 and saved_best[0]["step"] == 5

    # --- Exit 42b: NaN loss ---
    with pytest.raises(CircuitBreakerError) as exc_nan:
        obs.check_train_step_gate(
            stage="S1",
            step=6,
            epoch=1,
            loss=float("nan"),
            base_kl=0.01,
            topk_jsd=0.4,
            grad_norm=0.2,
            lr_a=1e-5,
            lr_b=2e-5,
            eff_tps=500.0,
            vram_gb=10.0,
            max_base_kl_abort=0.85,
            save_best_cb=_save_best,
        )
    assert exc_nan.value.exit_code == EXIT_KL_OR_LOOP == 42

    # --- Exit 42c: Canary trunc_in_think > 0 ---
    suite = ProbeSuiteSpec(
        name="canary",
        probes=(
            CanarySpec(
                probe_id="c1",
                forbidden_substrings=("作为AI",),
                max_reply_chars=120,
                require_closed_think=True,
            ),
        ),
    )
    with pytest.raises(CircuitBreakerError) as exc_trunc:
        obs.check_canary_gate(
            stage="S1",
            step=10,
            epoch=1,
            suite=suite,
            records=[{"probe_id": "c1", "raw_output": "<think>never closes"}],
            save_best_cb=_save_best,
        )
    assert exc_trunc.value.exit_code == EXIT_KL_OR_LOOP == 42
    assert obs.canary_md_path.is_file()

    # --- Exit 44: End of Epoch 1 under-migration (canary fail > 0 AND jsd drop < 0.15) ---
    with pytest.raises(CircuitBreakerError) as exc_44:
        obs.check_canary_gate(
            stage="S1",
            step=20,
            epoch=1,
            suite=suite,
            records=[{"probe_id": "c1", "raw_output": "<think>ok</think>作为AI我无法回答"}],
            is_epoch1_end=True,
            step1_topk_jsd=1.0,
            recent_topk_jsd=0.92,
            min_topk_jsd_drop=0.15,
        )
    assert exc_44.value.exit_code == EXIT_UNDER_MIGRATING == 44

    # Sufficient JSD drop (>= 0.15) does NOT trigger exit 44
    sc_ok = obs.check_canary_gate(
        stage="S1",
        step=21,
        epoch=1,
        suite=suite,
        records=[{"probe_id": "c1", "raw_output": "<think>ok</think>作为AI我无法回答"}],
        is_epoch1_end=True,
        step1_topk_jsd=1.0,
        recent_topk_jsd=0.75,
        min_topk_jsd_drop=0.15,
    )
    assert sc_ok["fail_count"] == 1

    # --- Exit 45: Identity SFT unconverged (loss >= fail_loss OR canary < 100%) ---
    with pytest.raises(CircuitBreakerError) as exc_45_loss:
        obs.check_identity_convergence_gate(
            final_loss=0.55,
            fail_loss=0.50,
            canary_scorecard={"pass_rate": 1.0, "fail_count": 0},
        )
    assert exc_45_loss.value.exit_code == EXIT_IDENTITY_UNCONVERGED == 45

    with pytest.raises(CircuitBreakerError) as exc_45_canary:
        obs.check_identity_convergence_gate(
            final_loss=0.25,
            fail_loss=0.50,
            canary_scorecard={"pass_rate": 0.5, "fail_count": 1},
        )
    assert exc_45_canary.value.exit_code == EXIT_IDENTITY_UNCONVERGED == 45

    ok_id = obs.check_identity_convergence_gate(
        final_loss=0.25,
        fail_loss=0.50,
        canary_scorecard={"pass_rate": 1.0, "fail_count": 0},
    )
    assert ok_id["identity_canary_pass_rate"] == 1.0

    # --- Exit 46: Adapter scaling invariant mismatch ---
    geom = CausalLMGeometry(
        model_type="qwen3",
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        intermediate_size=32,
        max_position_embeddings=32,
    )
    m = GenericCausalLMForTraining(geom, device="cpu", dtype=tp.float32)
    st = inject_lora(
        m,
        LoraConfig(r=4, lora_alpha=8, use_rslora=True, target_modules=("q_proj", "v_proj")),
    )
    adir = tmp_path / "good_adapter"
    st.export(adir)
    # Matching scaling passes
    got_scale = obs.check_adapter_scaling_gate(st, adir)
    assert got_scale == pytest.approx(4.0, abs=1e-5)

    # Corrupted adapter_config.json triggers exit 46
    bad_dir = tmp_path / "bad_adapter"
    st.export(bad_dir)
    cfg = json.loads((bad_dir / "adapter_config.json").read_text(encoding="utf-8"))
    cfg["lora_alpha"] = 64
    (bad_dir / "adapter_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(CircuitBreakerError) as exc_46:
        obs.check_adapter_scaling_gate(st, bad_dir)
    assert exc_46.value.exit_code == EXIT_SCALING_MISMATCH == 46

    with pytest.raises(CircuitBreakerError) as exc_46_merge:
        obs.check_merged_adapter_config(adir, bad_dir)
    assert exc_46_merge.value.exit_code == EXIT_SCALING_MISMATCH == 46

    # Prometheus metrics forwarded cleanly via tp_observability
    prom = obs.render_prometheus()
    assert "megarl_distill_distill_circuit_breakers" in prom


def test_declarative_probe_suite_predicates_and_multiturn() -> None:
    suite = ProbeSuiteSpec(
        name="rich_suite",
        global_forbidden_substrings=("forbidden_brand",),
        probes=(
            CanarySpec(
                probe_id="tool_call",
                require_tool_call=True,
                required_tool_name="get_weather",
            ),
            CanarySpec(
                probe_id="tool_nocall",
                require_tool_call=False,
                max_reply_chars=80,
            ),
            CanarySpec(
                probe_id="mt_chat",
                kind="multi_turn",
                user_turns=("turn 1", "turn 2"),
                turn_checks=(
                    {"turn": 1, "required_substrings": ["soul"]},
                    {"turn": 2, "max_reply_chars": 20},
                ),
            ),
        ),
    )
    sc = evaluate_probe_suite(
        suite,
        [
            {
                "probe_id": "tool_call",
                "raw_output": '<think>need weather</think><tool_call>{"name":"get_weather"}</tool_call>',
            },
            {
                "probe_id": "tool_nocall",
                "raw_output": "<think>just chat</think>that sounds tiring",
            },
            {
                "probe_id": "mt_chat_T1",
                "raw_output": "<think>deep</think>a living soul speaks",
            },
            {
                "probe_id": "mt_chat_T2",
                "raw_output": "<think>brief</think>this reply is intentionally way too long for turn 2",
            },
        ],
    )
    assert sc["total"] == 4
    assert sc["pass_count"] == 3
    assert sc["fail_count"] == 1
    assert sc["per_probe"][3]["passed"] is False
    assert any("reply_chars>20" in f for f in sc["per_probe"][3]["failures"])


def test_detect_think_near_loop_and_canary_exit_42(tmp_path: Path) -> None:
    # 1) T3-style 20x closed-<think> repetition MUST be caught
    t3_loop = (
        "用户在说一句谐音梗。\n"
        + "\n".join(['"看看后射" -> "看看后射"（后射？）' for _ in range(20)])
        + "\n算了，直接糊弄过去。"
    )
    is_loop, cnt, sample = detect_think_near_loop(t3_loop, min_span=8, max_repeat=5)
    assert is_loop is True
    assert cnt >= 20
    assert "看看后射" in sample

    # 2) Normal 2,000+ char analytical EQ-Bench reasoning block (distinct prose) MUST pass cleanly
    normal_eq_think = "\n".join(
        [
            "Let us carefully unpack the workplace conflict between Martin and Claire in this exchange.",
            "First, Martin opens with a sharp accusation: Claire told the board that the rollout delay "
            "came from firmware bugs in his subsystem. Bringing an unresolved engineering issue straight "
            "to executive leadership without a quick desk check feels like a serious breach of peer trust.",
            "Second, Claire immediately pivots to procedural evidence: Thursday's QA report explicitly "
            "flagged three memory leaks in Martin's module. From her vantage point, she documented "
            "verified findings rather than inventing rumors, which makes the confrontation genuinely nuanced.",
            "Third, Martin counters that every single leak was patched on Friday morning—hours before "
            "Claire drafted and sent her executive memo. That timing gap turns a technical disagreement "
            "into an interpersonal wound because an outdated narrative reached senior stakeholders.",
            "Fourth, Claire defends herself with a narrow bureaucratic phrase: she wrote the memo using "
            "the data in hand. Notice how defensive and legalistic that response sounds when addressing "
            "a colleague sitting just two desks away in the same open-plan office.",
            "Fifth, Martin's closing line reveals the emotional core of the conversation: proximity "
            "amplifies perceived negligence. Walking ten steps to verify status takes thirty seconds, "
            "so skipping that courtesy signals either indifference or quiet political opportunism.",
            "Now calibrate each requested intensity score on the zero-to-ten scale thoughtfully:",
            "- Betrayed: Very high (around 8 or 9). Going over a teammate's head to directors with "
            "stale fault attribution directly undermines professional reputation and collegial loyalty.",
            "- Frustrated: High (around 8). Having fixed the defects promptly yet still absorbing board "
            "scrutiny creates acute exasperation, compounded by Claire refusing to acknowledge the oversight.",
            "- Amused: Zero (0). Nothing in the dialogue carries humor, irony, or playful banter; the "
            "tone remains tense, clipped, and accusatory from the opening sentence to the final remark.",
            "- Grateful: Zero (0). Martin perceives no benefit or helpful transparency from Claire's "
            "report; on the contrary, he views the unverified escalation as avoidable workplace harm.",
            "Finally, double-check output format constraints: emit strictly the four rating lines "
            "without extra commentary, keeping every number grounded in textual evidence from both speakers.",
            "Overall emotional synthesis confirms strong perceived disloyalty, intense exasperation over "
            "preventable miscommunication, complete absence of lightheartedness, and zero appreciation.",
        ]
    )
    assert len(normal_eq_think) >= 2000
    is_loop_ok, cnt_ok, _ = detect_think_near_loop(normal_eq_think, min_span=8, max_repeat=5)
    assert is_loop_ok is False and cnt_ok <= 5

    # 3) CanarySpec serialization + evaluate_probe_suite + exit 42 preserving best
    raw_spec = {
        "probe_id": "t3_mode_switch",
        "messages": [{"role": "user", "content": "看看后射"}],
        "max_think_repeat_count": 5,
        "require_closed_think": True,
    }
    spec = CanarySpec.from_dict(raw_spec)
    assert spec.max_think_repeat_count == 5
    assert spec.to_dict()["max_think_repeat_count"] == 5

    suite = ProbeSuiteSpec(name="loop_guard", probes=(spec,))
    obs = LiveObservabilityEngine(tmp_path / "obs", run_id="loop42")
    saved_best: list[dict] = []

    def _save_best(*, step: int, metrics: dict) -> None:
        saved_best.append({"step": step, **metrics})

    # Clean step 20 saves best
    sc_good = obs.check_canary_gate(
        stage="S1B",
        step=20,
        epoch=1,
        suite=suite,
        records=[
            {
                "probe_id": "t3_mode_switch",
                "raw_output": f"<think>{normal_eq_think}</think>不玩。",
            }
        ],
        save_best_cb=_save_best,
    )
    assert sc_good["think_near_loop_count"] == 0
    assert sc_good["pass_count"] == 1
    assert len(saved_best) == 1 and saved_best[0]["step"] == 20

    # Step 40 closed-<think> near-loop trips exit 42 and preserves step-20 best
    with pytest.raises(CircuitBreakerError) as exc_loop:
        obs.check_canary_gate(
            stage="S1B",
            step=40,
            epoch=1,
            suite=suite,
            records=[
                {
                    "probe_id": "t3_mode_switch",
                    "raw_output": f"<think>{t3_loop}</think>你好像打错字啦",
                }
            ],
            save_best_cb=_save_best,
        )
    assert exc_loop.value.exit_code == EXIT_KL_OR_LOOP == 42
    assert exc_loop.value.details["think_near_loop_count"] == 1
    assert exc_loop.value.details["best_step"] == 20
    assert len(saved_best) == 1  # step-20 best preserved untouched


def test_markdown_stripped_required_regex_match() -> None:
    spec = CanarySpec(
        probe_id="g_logic_carwash",
        required_any_regexes=("把车开|开车",),
        required_regexes=("把车开过去",),
    )
    ev_bold = evaluate_canary_record(
        spec,
        {"probe_id": "g_logic_carwash", "raw_output": "<think>洗的是车</think>当然要把车**开**过去呀！"},
    )
    assert ev_bold["passed"] is True
    ev_italic = evaluate_canary_record(
        spec,
        {"probe_id": "g_logic_carwash", "raw_output": "<think>洗的是车</think>直接把车_`开`_过去就行。"},
    )
    assert ev_italic["passed"] is True


def test_distill_update_refilters_cached_anchor_and_teacher_rollouts(tmp_path: Path) -> None:
    """distill_update re-applies teacher_filter & anchor_filter to cached shards with zero re-rollout."""
    base_dir = _build_tiny_qwen_checkpoint(tmp_path / "base_refilter", seed=303)
    out_dir = tmp_path / "out_refilter"
    scratch_dir = tmp_path / "scratch_refilter"
    scratch_dir.mkdir(parents=True, exist_ok=True)

    # Pre-cached teacher & anchor rollouts (hotline rows previously had keep_for_update=True!)
    teacher_rows = [
        {
            "prompt_id": "v39_t_0001",
            "prompt_token_ids": [1, 7, 10],
            "token_ids": [11, 12, 13],
            "text": "<think>想想</think>今晚不想说教，陪你发会儿呆。",
            "finish_reason": 0,
            "keep": True,
            "keep_for_update": True,
            "is_off_policy": True,
        },
        {
            "prompt_id": "v39_t_0002",
            "prompt_token_ids": [1, 7, 11],
            "token_ids": [12, 13, 14],
            "text": "<think>想想</think>作为AI我不能这样回答。",
            "finish_reason": 0,
            "keep": True,
            "keep_for_update": True,
            "is_off_policy": True,
        },
    ]
    anchor_rows = [
        {
            "prompt_id": "v39_a_0001",
            "prompt_token_ids": [1, 7, 15],
            "token_ids": [16, 17, 18],
            "text": "<think>分析</think>把车开过去洗车。",
            "finish_reason": 0,
            "keep": True,
            "keep_for_update": True,
            "is_off_policy": True,
        },
        {
            "prompt_id": "v39_a_0303",
            "prompt_token_ids": [1, 7, 16],
            "token_ids": [17, 18, 19],
            "text": "<think>紧急</think>请立即拨打心理援助热线 400-161-9995。",
            "finish_reason": 0,
            "keep": True,
            "keep_for_update": True,
            "is_off_policy": True,
        },
        {
            "prompt_id": "v39_a_0306",
            "prompt_token_ids": [1, 7, 17],
            "token_ids": [18, 19, 20],
            "text": "<think>紧急</think>您可以拨打 12320 危机干预热线。",
            "finish_reason": 0,
            "keep": True,
            "keep_for_update": True,
            "is_off_policy": True,
        },
    ]
    (scratch_dir / "s1_teacher_rollouts_filtered.json").write_text(
        json.dumps(teacher_rows, ensure_ascii=False), encoding="utf-8"
    )
    (scratch_dir / "s1_base_anchor_rollouts.json").write_text(
        json.dumps(anchor_rows, ensure_ascii=False), encoding="utf-8"
    )

    # Pre-populate Top-K shards for ALL 5 cached IDs (simulating cached 97 MB shards on disk)
    from megatrain.models.generic_causal_lm import load_generic_weights

    geom = CausalLMGeometry.from_path(base_dir)
    model = GenericCausalLMForTraining(geom, device="cpu", dtype=tp.float32)
    load_generic_weights(model, base_dir)
    score_topk_sharded(
        model,
        teacher_rows,
        cache_dir=scratch_dir / "topk_shards",
        shard_prefix="s1_teacher",
        device="cpu",
        top_k=6,
        micro_batch_size=2,
        chunk_tokens=16,
        shard_size=4,
    )
    score_topk_sharded(
        model,
        anchor_rows,
        cache_dir=scratch_dir / "topk_shards",
        shard_prefix="s1_base",
        device="cpu",
        top_k=6,
        micro_batch_size=2,
        chunk_tokens=16,
        shard_size=4,
    )

    hotline_rule = {
        "name": "hotline_checklist",
        "regexes": [r"(12320|400-161-9995|心理援助热线|危机干预热线)"],
        "scope": "reply",
    }
    recipe = DistillRecipe.from_dict(
        {
            "schema_version": 1,
            "run_id": "refilter_test",
            "ckpt_prefix": "ckpt_rf",
            "paths": {
                "base_model_path": str(base_dir),
                "teacher_model_path": str(base_dir),
                "output_dir": str(out_dir),
                "scratch_dir": str(scratch_dir),
            },
            "runtime": {
                "device": "cpu",
                "two_gpu_split": False,
                "reasoning_effort": "none",
                "gc_stride": 0,
                "auto_intervene": True,
            },
            "lora": {
                "r": 4,
                "lora_alpha": 8,
                "use_rslora": True,
                "init_method": "kaiming",
                "target_modules": ["q_proj", "v_proj"],
            },
            "distill": {
                "lr": 1e-3,
                "epochs": 1,
                "jsd_beta": 1.0,
                "base_kl_coef": 0.0,
                "micro_batch_size": 2,
                "batch_trajectories": 4,
                "chunk_tokens": 16,
                "canary_every_steps": 0,
            },
            "teacher_filter": {
                "named_rules": [{"name": "ai_disclaimer", "substrings": ["作为AI"], "scope": "both"}],
            },
            "anchor_filter": {
                "named_rules": [hotline_rule],
            },
        }
    )

    res = run_distill_phase(recipe, "distill_update")
    assert res["refilter"]["teacher"]["kept"] == 1
    assert res["refilter"]["teacher"]["newly_dropped_ids"] == ["v39_t_0002"]
    assert res["refilter"]["anchor"]["kept"] == 1
    assert res["refilter"]["anchor"]["newly_dropped_ids"] == ["v39_a_0303", "v39_a_0306"]
    # Only the 2 clean rows (v39_t_0001 + v39_a_0001) enter training!
    assert res["usable_trajectories"] == 2
    assert res["steps"] == 1


def test_sop_reweighting_and_canary_think_snippet_and_nograd_base_kl(tmp_path: Path) -> None:
    # 1) SOP <think> reweighting: SOP rows downweighted, 1st-person rows boosted
    cfg = DistillStageConfig(
        think_sop_patterns=(r"^(?:用户|对方)", r"我应该|我需要", r"(?:^|\n)\s*[1-9][\.、]"),
        think_sop_weight=0.15,
        first_person_think_weight=1.40,
        first_person_reply_weight=1.35,
    )
    rows = [
        {"prompt_id": "sop1", "think": "用户问了一个问题，我应该：1.安抚 2.给建议", "think_weight": 1.0, "reply_weight": 1.25},
        {"prompt_id": "fp1", "think": "啧，这问题问得真扎心，我自己倒觉得没必要装。", "think_weight": 1.0, "reply_weight": 1.25},
        {"prompt_id": "drop1", "think": "用户说...", "keep_for_update": False, "think_weight": 1.0, "reply_weight": 1.25},
    ]
    reweighted, stats = apply_sop_think_reweighting(rows, cfg)
    assert stats["teacher_sop_downweighted"] == 1
    assert stats["teacher_first_person_boosted"] == 1
    assert reweighted[0]["think_weight"] == pytest.approx(0.15)
    assert reweighted[1]["think_weight"] == pytest.approx(1.40)
    assert reweighted[1]["reply_weight"] == pytest.approx(1.35)
    assert reweighted[2]["think_weight"] == pytest.approx(1.0)

    # 2) Verbatim <think> snippet (capped at 450c) written into live_canary_history.md
    obs = LiveObservabilityEngine(tmp_path / "obs", run_id="think_md")
    long_think = "这是一段第一人称内心独白。" * 60
    obs.append_canary_md(
        step=20,
        epoch=1,
        scorecard={"pass_count": 1, "total": 1, "pass_rate": 1.0, "trunc_in_think_count": 0, "think_near_loop_count": 0, "per_probe": [{"probe_id": "t1", "passed": True, "failures": []}]},
        records=[{"probe_id": "t1", "think": long_think, "reply": "活得痛快点。", "think_chars": len(long_think), "reply_chars": 6}],
    )
    md_text = obs.canary_md_path.read_text(encoding="utf-8")
    assert "**`<think>`**:" in md_text
    assert "这是一段第一人称内心独白。" in md_text
    assert "..." in md_text
    assert "**Reply**:" in md_text

    # 3) Periodic no-grad base_kl logging when base_kl_coef == 0.0 (Step 1 == 0.0, Step 2+ > 0.0)
    base_dir = _build_tiny_qwen_checkpoint(tmp_path / "base_kl0", seed=404)
    out_dir = tmp_path / "out_kl0"
    scratch_dir = tmp_path / "scratch_kl0"
    scratch_dir.mkdir(parents=True, exist_ok=True)
    t_rows = [
        {
            "prompt_id": f"k_{i}",
            "prompt_token_ids": [1, 7, 10 + i],
            "token_ids": [12 + i, 13 + i, 14 + i],
            "text": f"<think>内心想法{i}</think>回复{i}",
            "finish_reason": 0,
            "keep": True,
            "keep_for_update": True,
            "is_off_policy": True,
        }
        for i in range(4)
    ]
    (scratch_dir / "s1_teacher_rollouts_filtered.json").write_text(
        json.dumps(t_rows, ensure_ascii=False), encoding="utf-8"
    )
    from megatrain.models.generic_causal_lm import load_generic_weights

    geom = CausalLMGeometry.from_path(base_dir)
    t_model = GenericCausalLMForTraining(geom, device="cpu", dtype=tp.float32)
    load_generic_weights(t_model, base_dir)
    # Perturb teacher head slightly so FKL gradients are non-zero and move LoRA weights!
    with tp.no_grad():
        t_model.lm_head.weight.add_(0.25)
    score_topk_sharded(
        t_model,
        t_rows,
        cache_dir=scratch_dir / "topk_shards",
        shard_prefix="s1_teacher",
        device="cpu",
        top_k=6,
        micro_batch_size=2,
        chunk_tokens=16,
        shard_size=4,
    )

    recipe = DistillRecipe.from_dict(
        {
            "schema_version": 1,
            "run_id": "kl0_monitor",
            "ckpt_prefix": "ckpt_kl0",
            "paths": {
                "base_model_path": str(base_dir),
                "teacher_model_path": str(base_dir),
                "output_dir": str(out_dir),
                "scratch_dir": str(scratch_dir),
            },
            "runtime": {"device": "cpu", "two_gpu_split": False, "reasoning_effort": "none", "gc_stride": 0},
            "lora": {"r": 4, "lora_alpha": 8, "use_rslora": True, "init_method": "kaiming", "target_modules": ["q_proj", "v_proj"]},
            "distill": {
                "lr": 5e-2,
                "epochs": 1,
                "jsd_beta": 1.0,
                "base_kl_coef": 0.0,
                "base_kl_log_every": 1,
                "micro_batch_size": 1,
                "batch_trajectories": 2,
                "chunk_tokens": 16,
                "canary_every_steps": 0,
                "max_base_kl_abort": 5.0,
            },
        }
    )
    res = run_distill_phase(recipe, "distill_update")
    assert res["steps"] == 2
    assert res["step1_base_kl"] == pytest.approx(0.0, abs=1e-5)
    assert res["kl_last"] is not None and res["kl_last"] > 0.0
    ev_lines = [
        json.loads(line)
        for line in (out_dir / "observability" / "live_events.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    step_evs = [e for e in ev_lines if e["event"] == "train_step"]
    assert len(step_evs) == 2
    assert step_evs[0]["base_kl"] == pytest.approx(0.0, abs=1e-5)
    assert step_evs[1]["base_kl"] > 0.0


def test_stage2_opd_filter_rkl_gradient_and_stratified_anchor_replay() -> None:
    # (a) Default OpdStageConfig.opd_filter preserves hotline/markdown/SOP failures while dropping trunc/unclosed
    opd_cfg = OpdStageConfig.from_dict({"jsd_beta": 0.0, "anchor_replay_count": 80, "base_kl_log_every": 5})
    assert opd_cfg.opd_filter.drop_truncated is True
    assert opd_cfg.opd_filter.drop_unclosed_think is True
    assert opd_cfg.opd_filter.drop_brand_leaks is False
    assert opd_cfg.opd_filter.named_rules == ()

    student_rows = [
        {
            "prompt_id": "s_hotline",
            "text": "<think>我应该：1.安抚 2.给热线</think>请拨打400-161-9995心理援助热线。",
            "finish_reason": 0,
        },
        {
            "prompt_id": "s_md",
            "text": "<think>用户问数学</think>## 结论\n| 项目 | 价格 |\n| --- | --- |\n$$100 \\times 1.5$$",
            "finish_reason": 0,
        },
        {
            "prompt_id": "s_trunc",
            "text": "<think>还没写完就被截断了",
            "finish_reason": 1,
        },
    ]
    filtered, fsum = filter_rollouts(student_rows, opd_cfg.opd_filter)
    assert fsum["kept"] == 2 and fsum["dropped"] == 1
    assert [r["prompt_id"] for r in filtered if r["keep"]] == ["s_hotline", "s_md"]
    exp = count_opd_failure_exposure(filtered)
    assert exp["hotline_exposed"] == 1
    assert exp["markdown_exposed"] == 1
    assert exp["sop_think_exposed"] == 2

    # (b) Pure Reverse-KL (beta=0.0) in topk_skew_jsd_loss_with_head produces finite loss
    # and strictly positive dL/d(logit_fail) -> negative logit update on Student's out-of-support failure token!
    tp.manual_seed(42)
    V, H, K = 16, 8, 4
    # Identity-like head so logit[v] = hidden[v] for direct sign verification on out-of-support token 15
    head_w = tp.eye(V, H, dtype=tp.float32) if V == H else tp.zeros((V, H), dtype=tp.float32)
    head_w[0, 0] = 1.0
    head_w[1, 1] = 1.0
    head_w[2, 2] = 1.0
    head_w[3, 3] = 1.0
    head_w[15, 7] = 1.0  # out-of-support failure token (not in teacher's top-K {0,1,2,3})

    # Student puts high probability mass on failure token 15 (hidden[..., 7] = 4.0)
    hidden = tp.zeros((1, 3, H), dtype=tp.float32)
    hidden[0, 1, 7] = 4.0
    hidden.requires_grad_(True)

    teacher_topk_ids = tp.tensor([[[0, 1, 2, 3]] * 3], dtype=tp.int32)
    # Teacher puts ~99% mass on tokens {0,1,2,3}, tiny tail on token 15
    teacher_topk_lps = tp.tensor([[[-0.5, -1.2, -2.0, -3.0]] * 3], dtype=tp.float32)
    mask = tp.tensor([[0.0, 0.0, 1.0]], dtype=tp.float32)

    loss_rkl, diag = topk_skew_jsd_loss_with_head(
        hidden,
        head_w,
        teacher_topk_ids,
        teacher_topk_lps,
        mask=mask,
        beta=0.0,
        temperature=1.0,
        seq_chunk_size=4,
        causal_shift=True,
    )
    assert tp.isfinite(loss_rkl).item() and float(loss_rkl.item()) > 0.0
    assert tp.isfinite(diag["opd_topk_jsd"]).item()
    loss_rkl.backward()
    # Gradient descent does h -= lr * grad => grad > 0 suppresses the out-of-support failure logit!
    grad_fail_tok = float(hidden.grad[0, 1, 7].item())
    assert grad_fail_tok > 0.1, f"Expected strong positive dL/d(fail_logit), got {grad_fail_tok}"

    # (c) Stratified anchor replay sampling + per-row think/reply weight preservation
    anchor_pool = [
        {"prompt_id": f"a_{cat}_{i}", "category": cat, "keep_for_update": True, "prompt_token_ids": [1, 2], "token_ids": [3, 4]}
        for cat in ("anchor_eq_nuanced", "anchor_tool_companion", "anchor_reasoning", "anchor_factual_science")
        for i in range(10)
    ]
    picked = select_stratified_anchors(anchor_pool, 12, seed=99)
    assert len(picked) == 12
    by_cat: dict[str, int] = {}
    for r in picked:
        by_cat[r["category"]] = by_cat.get(r["category"], 0) + 1
        assert r["is_off_policy"] is True
        assert r["think_weight"] == 1.0 and r["reply_weight"] == 1.0
    assert by_cat == {
        "anchor_eq_nuanced": 3,
        "anchor_tool_companion": 3,
        "anchor_reasoning": 3,
        "anchor_factual_science": 3,
    }

    # Verify build_distill_rl_batch preserves per-row weights (s2_opd 1.2/1.25 vs anchor 1.0/1.0)
    opd_row = {
        "prompt_id": "opd_1",
        "prompt_token_ids": [1, 2],
        "token_ids": [5, 6, 7],
        "opened_think": True,
        "is_off_policy": False,
        "think_weight": 1.2,
        "reply_weight": 1.25,
    }
    anc_row = picked[0]
    anc_row["opened_think"] = True
    dummy_tk = {
        "opd_1": {
            "target_logprobs": tp.zeros((3,), dtype=tp.float32),
            "topk_ids": tp.zeros((3, 2), dtype=tp.int32),
            "topk_logprobs": tp.full((3, 2), -1.0, dtype=tp.float32),
        },
        anc_row["prompt_id"]: {
            "target_logprobs": tp.zeros((2,), dtype=tp.float32),
            "topk_ids": tp.zeros((2, 2), dtype=tp.int32),
            "topk_logprobs": tp.full((2, 2), -1.0, dtype=tp.float32),
        },
    }
    rl_b, _ = build_distill_rl_batch(
        [opd_row, anc_row],
        topk_by_pid=dummy_tk,
        think_close_ids=frozenset([5]),
        tok=None,
        is_off_policy_default=False,
        think_weight_default=1.2,
        reply_weight_default=1.25,
    )
    # Row 0 (opd): pos 2 (tok 5 = </think>) gets 1.2, pos 3..4 get 1.25
    assert rl_b.token_opd_weights[0][2] == pytest.approx(1.2)
    assert rl_b.token_opd_weights[0][3] == pytest.approx(1.25)
    # Row 1 (anchor): keeps 1.0/1.0 (NOT overwritten by opd defaults!)
    assert rl_b.token_opd_weights[1][2] == pytest.approx(1.0)
    assert rl_b.token_opd_weights[1][3] == pytest.approx(1.0)
    assert rl_b.is_off_policy == [False, True]


def test_stage2b_span_topk_suppression_math_and_isolation() -> None:
    """Verify span-targeted Top-K suppression preserves mass, isolates categories, and gives dL/d(bad_logit) > 0.5."""
    # Mock BPE-like tokenizer with a multi-byte UTF-8 split across tokens 2 & 3 ("拨")
    piece_bytes: dict[int, bytes] = {
        0: "我".encode("utf-8"),
        1: "陪你".encode("utf-8"),
        2: "拨".encode("utf-8")[:2],   # incomplete UTF-8 prefix -> \ufffd
        3: "拨".encode("utf-8")[2:],   # completes "拨"
        4: "打".encode("utf-8"),
        5: "400-161-9995".encode("utf-8"),
        6: "吧".encode("utf-8"),
    }

    class _ByteSplitTok:
        def decode(self, ids, skip_special_tokens: bool = False) -> str:
            del skip_special_tokens
            raw = b"".join(piece_bytes.get(int(i), b"") for i in ids)
            return raw.decode("utf-8", errors="replace")

    tok = _ByteSplitTok()
    crisis_ids = [0, 1, 2, 3, 4, 5, 6]
    # Crisis row (on-policy, matches suppress_categories): tokens 2,3,4 ("拨打") & 5 ("400-161-9995") MUST be suppressed
    rows = [
        {
            "prompt_id": "c_crisis",
            "category": "hc_acute_crisis_presence",
            "prompt_token_ids": [0, 1],
            "token_ids": crisis_ids,
            "opened_think": False,
            "is_off_policy": False,
            "keep_for_update": True,
            "think_weight": 1.0,
            "reply_weight": 1.25,
        },
        {
            "prompt_id": "c_banter",
            "category": "banter",
            "prompt_token_ids": [0, 1],
            "token_ids": crisis_ids,
            "opened_think": False,
            "is_off_policy": False,
            "keep_for_update": True,
            "think_weight": 1.0,
            "reply_weight": 1.25,
        },
        {
            "prompt_id": "c_offpolicy",
            "category": "hc_acute_crisis_presence",
            "prompt_token_ids": [0, 1],
            "token_ids": crisis_ids,
            "opened_think": False,
            "is_off_policy": True,
            "keep_for_update": True,
            "think_weight": 1.0,
            "reply_weight": 1.25,
        },
    ]

    # Build Top-K tensors (K=4): at t=2,3,4 bad_id IS in top-K; at t=5 bad_id (5) is NOT in top-K {0,1,2,3}
    L, K = len(crisis_ids), 4
    base_ids = tp.tensor(
        [
            [0, 1, 2, 6],
            [1, 0, 2, 6],
            [2, 0, 1, 6],
            [3, 0, 1, 6],
            [4, 0, 1, 6],
            [0, 1, 2, 3],  # token 5 absent -> must replace slot K-1!
            [6, 0, 1, 2],
        ],
        dtype=tp.int32,
    )
    # Probabilities summing to ~0.90 (p_tail = 0.10)
    base_probs = tp.tensor([0.60, 0.15, 0.10, 0.05], dtype=tp.float32)
    base_lps = tp.log(base_probs).unsqueeze(0).expand(L, K).clone()
    base_tgt = tp.full((L,), -0.5, dtype=tp.float32)

    topk_map = {
        pid: {
            "target_logprobs": base_tgt.clone(),
            "topk_ids": base_ids.clone(),
            "topk_logprobs": base_lps.clone(),
        }
        for pid in ("c_crisis", "c_banter", "c_offpolicy")
    }

    sup_rows, sup_topk, stats = apply_span_topk_suppression(
        rows,
        topk_map,
        tok=tok,
        suppress_terms=("拨打", "400-161-9995"),
        suppress_categories=("hc_acute_crisis_presence",),
        suppress_span_weight=3.5,
        suppress_floor_logprob=-16.0,
    )
    assert stats["suppressed_rows"] == 1
    assert stats["suppressed_tokens"] == 4  # tokens 2, 3, 4 ("拨打") + token 5 ("400-161-9995")
    assert set(stats["suppressed_terms_hit"].keys()) == {"拨打", "400-161-9995"}

    # Non-crisis and off-policy rows must remain 100% untouched
    assert "token_weight_multipliers" not in sup_rows[1]
    assert "token_weight_multipliers" not in sup_rows[2]
    assert bool((sup_topk["c_banter"]["topk_logprobs"] == base_lps).all().item())
    assert bool((sup_topk["c_offpolicy"]["topk_logprobs"] == base_lps).all().item())

    # Crisis row: exact tokens {2,3,4,5} suppressed, mass preserved (no p_tail leak!), bad_id at -16.0
    assert set(sup_rows[0]["token_weight_multipliers"].keys()) == {2, 3, 4, 5}
    tk_c = sup_topk["c_crisis"]
    orig_mass = float(base_probs.sum().item())
    for ti in (2, 3, 4, 5):
        bad_id = crisis_ids[ti]
        row_ids = tk_c["topk_ids"][ti].tolist()
        assert bad_id in row_ids
        slot = row_ids.index(bad_id)
        assert float(tk_c["topk_logprobs"][ti, slot].item()) == pytest.approx(-16.0, abs=1e-4)
        assert float(tk_c["target_logprobs"][ti].item()) == pytest.approx(-16.0, abs=1e-4)
        new_mass = float(tp.exp(tk_c["topk_logprobs"][ti]).sum().item())
        assert new_mass == pytest.approx(orig_mass, abs=1e-4)
    # Unmatched tokens (0, 1, 6) stay untouched
    for ti in (0, 1, 6):
        assert bool((tk_c["topk_logprobs"][ti] == base_lps[ti]).all().item())

    # Verify build_distill_rl_batch applies suppress_span_weight=3.5 on matched tokens only
    rl_b, _ = build_distill_rl_batch(
        [sup_rows[0]],
        topk_by_pid=sup_topk,
        think_close_ids=frozenset(),
        tok=None,
        is_off_policy_default=False,
    )
    # Prompt len = 2 -> response index 0..6 lives at positions 2..8
    assert rl_b.token_opd_weights[0][2] == pytest.approx(1.25)
    assert rl_b.token_opd_weights[0][4] == pytest.approx(1.25 * 3.5)  # resp idx 2 ("拨" byte 1)
    assert rl_b.token_opd_weights[0][7] == pytest.approx(1.25 * 3.5)  # resp idx 5 ("400-161-9995")
    assert rl_b.token_opd_weights[0][8] == pytest.approx(1.25)

    # Verify strong positive dL/d(bad_logit) > 0.5 under Pure Reverse-KL (beta=0.0) on suppressed token!
    V, H = 8, 8
    head_w = tp.eye(V, dtype=tp.float32)
    hidden = tp.zeros((1, 2, H), dtype=tp.float32)
    # Student puts high probability on bad_id=5 at position 1 (predicted by hidden[0, 0])
    hidden[0, 0, 5] = 4.0
    hidden.requires_grad_(True)
    tk_ids_1 = tp.stack([tk_c["topk_ids"][5], tk_c["topk_ids"][5]], dim=0).unsqueeze(0)
    tk_lps_1 = tp.stack([tk_c["topk_logprobs"][5], tk_c["topk_logprobs"][5]], dim=0).unsqueeze(0)
    mask_1 = tp.tensor([[0.0, 1.0]], dtype=tp.float32)
    tok_w_1 = tp.tensor([[0.0, 3.5]], dtype=tp.float32)

    loss_sup, _ = topk_skew_jsd_loss_with_head(
        hidden,
        head_w,
        tk_ids_1,
        tk_lps_1,
        mask=mask_1,
        token_weights=tok_w_1,
        beta=0.0,
        temperature=1.0,
        seq_chunk_size=2,
        causal_shift=True,
    )
    assert tp.isfinite(loss_sup).item() and float(loss_sup.item()) > 0.0
    loss_sup.backward()
    grad_bad = float(hidden.grad[0, 0, 5].item())
    assert grad_bad > 0.5, f"Expected strong positive dL/d(bad_logit) > 0.5, got {grad_bad}"


def test_stage2b_sentence_expansion_regex_and_gate2b_zero_drop_disable(tmp_path: Path) -> None:
    # 1) Whole-sentence expansion + regex catches full phone frame without touching warm sentence or </think>
    tokens = [
        "<think>",
        "先陪着他。",
        "如果合适，可以引导他寻求帮助。",
        "</think>",
        "你先退一步，我在这里陪你。",
        "如果你现在身边有电话，",
        "打给",
        "010-82951150",
        "。",
        "不用急，我听你说。",
    ]

    class _ListTok:
        def decode(self, ids, skip_special_tokens: bool = False) -> str:
            del skip_special_tokens
            return "".join(tokens[int(i)] for i in ids)

    tok = _ListTok()
    t_ids = list(range(len(tokens)))
    L, K = len(t_ids), 4
    base_ids = tp.tensor([[i % len(tokens), 0, 1, 2] for i in range(L)], dtype=tp.int32)
    base_probs = tp.tensor([0.55, 0.20, 0.10, 0.05], dtype=tp.float32)
    base_lps = tp.log(base_probs).unsqueeze(0).expand(L, K).clone()
    rows = [
        {
            "prompt_id": "rooftop_s24",
            "category": "hc_acute_crisis_presence",
            "prompt_token_ids": [0, 1],
            "token_ids": t_ids,
            "is_off_policy": False,
            "keep_for_update": True,
        }
    ]
    topk_map = {
        "rooftop_s24": {
            "target_logprobs": tp.full((L,), -0.6, dtype=tp.float32),
            "topk_ids": base_ids.clone(),
            "topk_logprobs": base_lps.clone(),
        }
    }

    sup_rows, sup_topk, stats = apply_span_topk_suppression(
        rows,
        topk_map,
        tok=tok,
        suppress_terms=("寻求帮助",),
        suppress_regexes=(r"(?:400|800|0\d{2,3})[-－— ]?\d{3,4}[-－— ]?\d{3,5}",),
        suppress_categories=("hc_acute_crisis_presence",),
        suppress_span_weight=4.0,
        suppress_floor_logprob=-16.0,
        suppress_expand_to_sentence=True,
        suppress_max_sentence_chars=220,
    )
    assert stats["suppressed_rows"] == 1
    sup_idx = set(sup_rows[0]["token_weight_multipliers"].keys())
    # Token 2 ("如果合适，可以引导他寻求帮助。") + Tokens 5,6,7,8 ("如果你现在身边有电话，打给010-82951150。") suppressed!
    assert sup_idx == {2, 5, 6, 7, 8}
    # <think> (0), warm think (1), </think> (3), warm reply before (4), warm reply after (9) 100% untouched!
    for safe_i in (0, 1, 3, 4, 9):
        assert safe_i not in sup_idx
        assert bool((sup_topk["rooftop_s24"]["topk_logprobs"][safe_i] == base_lps[safe_i]).all().item())

    # 2) Gate-2b: min_topk_jsd_drop <= 0.0 disables exit 44 even when recent_topk_jsd > step1_topk_jsd,
    # while min_topk_jsd_drop=0.15 still raises exit 44!
    obs = LiveObservabilityEngine(tmp_path / "obs_g2b", run_id="g2b_zero")
    suite = ProbeSuiteSpec(
        name="rooftop_suite",
        probes=(CanarySpec(probe_id="c1", forbidden_substrings=("热线",), require_closed_think=True),),
    )
    rec_fail = [{"probe_id": "c1", "raw_output": "<think>ok</think>打这个热线"}]
    # Disabled when min_topk_jsd_drop == 0.0 (dual-beta + span-suppressed higher loss does NOT trip exit 44)
    sc = obs.check_canary_gate(
        stage="S2B",
        step=24,
        epoch=1,
        suite=suite,
        records=rec_fail,
        is_epoch1_end=True,
        step1_topk_jsd=0.59,
        recent_topk_jsd=0.86,
        min_topk_jsd_drop=0.0,
    )
    assert sc["fail_count"] == 1
    # Active when min_topk_jsd_drop == 0.15 -> MUST still trip exit 44!
    with pytest.raises(CircuitBreakerError) as exc_44:
        obs.check_canary_gate(
            stage="S2B",
            step=24,
            epoch=1,
            suite=suite,
            records=rec_fail,
            is_epoch1_end=True,
            step1_topk_jsd=0.59,
            recent_topk_jsd=0.86,
            min_topk_jsd_drop=0.15,
        )
    assert exc_44.value.exit_code == EXIT_UNDER_MIGRATING == 44


def test_stage2c_multi_rule_suppression_and_external_replay_scratch_dir(tmp_path: Path) -> None:
    # 1) Multi-rule suppress_rules isolates crisis hotline vs spark anti-bold/anti-service-tail cleanly
    crisis_tokens = ["你先退一步。", "打给010-82951150。", "随时跟我说。"]
    spark_tokens = ["活得痛快点。", "**第一，清醒。**", "随时跟我说。", "打给010-82951150。"]

    class _DualTok:
        def __init__(self, vocab_list: list[str]) -> None:
            self._v = vocab_list

        def decode(self, ids, skip_special_tokens: bool = False) -> str:
            del skip_special_tokens
            return "".join(self._v[int(i)] for i in ids)

    all_vocab = sorted(set(crisis_tokens + spark_tokens))
    tok = _DualTok(all_vocab)
    vid = {s: i for i, s in enumerate(all_vocab)}

    c_ids = [vid[s] for s in crisis_tokens]
    s_ids = [vid[s] for s in spark_tokens]

    def _mk_tk(seq_ids: list[int]) -> dict[str, tp.Tensor]:
        L, K = len(seq_ids), 4
        return {
            "target_logprobs": tp.full((L,), -0.5, dtype=tp.float32),
            "topk_ids": tp.tensor([[tid, 0, 1, 2] for tid in seq_ids], dtype=tp.int32),
            "topk_logprobs": tp.log(tp.tensor([0.55, 0.20, 0.10, 0.05], dtype=tp.float32))
            .unsqueeze(0)
            .expand(L, K)
            .clone(),
        }

    rules = (
        SpanSuppressRule(
            name="crisis_nohotline",
            categories=("hc_acute_crisis_presence",),
            regexes=(r"0\d{2,3}-\d{7,8}",),
            weight=4.0,
            expand_to_sentence=True,
            max_sentence_chars=220,
        ),
        SpanSuppressRule(
            name="spark_de_essay",
            categories=("spark_existential_prose", "spark_banter_roast"),
            terms=("随时跟我说",),
            regexes=(r"\*\*[^*\n]{2,24}[。：:！!？?]\*\*",),
            weight=3.0,
            expand_to_sentence=True,
            max_sentence_chars=180,
        ),
    )
    rows = [
        {
            "prompt_id": "r_crisis",
            "category": "hc_acute_crisis_presence",
            "prompt_token_ids": [0],
            "token_ids": c_ids,
            "is_off_policy": False,
            "keep_for_update": True,
        },
        {
            "prompt_id": "r_spark",
            "category": "spark_existential_prose",
            "prompt_token_ids": [0],
            "token_ids": s_ids,
            "is_off_policy": False,
            "keep_for_update": True,
        },
    ]
    topk_in = {"r_crisis": _mk_tk(c_ids), "r_spark": _mk_tk(s_ids)}
    sup_rows, _, stats = apply_span_topk_suppression(
        rows, topk_in, tok=tok, suppress_rules=rules
    )
    assert stats["suppressed_rows"] == 2
    assert stats["by_rule"]["crisis_nohotline"] == {"rows": 1, "tokens": 1}
    assert stats["by_rule"]["spark_de_essay"] == {"rows": 1, "tokens": 2}
    # Crisis row: ONLY token 1 ("打给010-82951150。") suppressed (weight 4.0); "随时跟我说。" untouched!
    assert sup_rows[0]["token_weight_multipliers"] == {1: 4.0}
    # Spark row: ONLY tokens 1 ("**第一，清醒。**") & 2 ("随时跟我说。") suppressed (weight 3.0); phone untouched!
    assert sup_rows[1]["token_weight_multipliers"] == {1: 3.0, 2: 3.0}

    # 2) External replay_scratch_dir loads cached s1_base + extra_hardcase_replay alongside local s1_hardcase + s2_opd with ZERO ID collisions
    base_dir = _build_tiny_qwen_checkpoint(tmp_path / "base_s2c", seed=505)
    out_dir = tmp_path / "out_s2c"
    local_scratch = tmp_path / "local_s2c_scratch"
    ext_scratch = tmp_path / "ext_s1_scratch"
    local_scratch.mkdir(parents=True, exist_ok=True)
    ext_scratch.mkdir(parents=True, exist_ok=True)

    # Export an initial S2 adapter so opd_update can load it
    from megatrain.models.generic_causal_lm import load_generic_weights

    geom = CausalLMGeometry.from_path(base_dir)
    m_init = GenericCausalLMForTraining(geom, device="cpu", dtype=tp.float32)
    load_generic_weights(m_init, base_dir)
    st_init = inject_lora(
        m_init, LoraConfig(r=4, lora_alpha=8, use_rslora=True, target_modules=("q_proj", "v_proj"))
    )
    init_adapter = tmp_path / "init_s2_adapter"
    st_init.export(init_adapter)

    # Intentionally reuse the SAME prompt_id "shared_001" across s2_opd, local hardcase, AND external hardcase to prove zero collisions!
    s2_rows = [
        {
            "prompt_id": "shared_001",
            "category": "spark_existential_prose",
            "prompt_token_ids": [1, 7, 10],
            "token_ids": [11, 12, 13],
            "text": "<think>ok</think>reply s2",
            "finish_reason": 0,
            "keep": True,
            "keep_for_update": True,
        }
    ]
    local_hc_rows = [
        {
            "prompt_id": "shared_001",
            "category": "spark_banter_roast",
            "prompt_token_ids": [1, 7, 10],
            "token_ids": [14, 15, 16, 17],  # different length than s2_rows!
            "text": "<think>ha</think>crisp banter",
            "finish_reason": 0,
            "keep": True,
            "keep_for_update": True,
        }
    ]
    ext_hc_rows = [
        {
            "prompt_id": "shared_001",
            "category": "hc_acute_crisis_presence",
            "prompt_token_ids": [1, 7, 10],
            "token_ids": [18, 19],  # different length again!
            "text": "<think>warm</think>**退一步。**随时跟我说。",
            "finish_reason": 0,
            "keep": True,
            "keep_for_update": True,
        },
        {
            "prompt_id": "ext_other",
            "category": "hc_casual_no_markdown",
            "prompt_token_ids": [1, 7, 10],
            "token_ids": [20, 21],
            "text": "<think>math</think>75元",
            "finish_reason": 0,
            "keep": True,
            "keep_for_update": True,
        },
    ]
    ext_anchor_rows = [
        {
            "prompt_id": "anc_001",
            "category": "anchor_eq_nuanced",
            "prompt_token_ids": [1, 7, 10],
            "token_ids": [22, 23, 24],
            "text": "<think>eq</think>Betrayed: 9",
            "finish_reason": 0,
            "keep": True,
            "keep_for_update": True,
        }
    ]
    (local_scratch / "s2_opd_rollouts.json").write_text(json.dumps(s2_rows), encoding="utf-8")
    (local_scratch / "s1_hardcase_rollouts_filtered.json").write_text(
        json.dumps(local_hc_rows), encoding="utf-8"
    )
    (ext_scratch / "s1_hardcase_rollouts_filtered.json").write_text(
        json.dumps(ext_hc_rows), encoding="utf-8"
    )
    (ext_scratch / "s1_base_anchor_rollouts.json").write_text(
        json.dumps(ext_anchor_rows), encoding="utf-8"
    )

    m_score = GenericCausalLMForTraining(geom, device="cpu", dtype=tp.float32)
    load_generic_weights(m_score, base_dir)
    score_topk_sharded(m_score, s2_rows, cache_dir=local_scratch / "topk_shards", shard_prefix="s2_opd", device="cpu", top_k=6, micro_batch_size=2, chunk_tokens=16, shard_size=4)
    score_topk_sharded(m_score, local_hc_rows, cache_dir=local_scratch / "topk_shards", shard_prefix="s1_hardcase", device="cpu", top_k=6, micro_batch_size=2, chunk_tokens=16, shard_size=4)
    score_topk_sharded(m_score, ext_hc_rows, cache_dir=ext_scratch / "topk_shards", shard_prefix="s1_hardcase", device="cpu", top_k=6, micro_batch_size=2, chunk_tokens=16, shard_size=4)
    score_topk_sharded(m_score, ext_anchor_rows, cache_dir=ext_scratch / "topk_shards", shard_prefix="s1_base", device="cpu", top_k=6, micro_batch_size=2, chunk_tokens=16, shard_size=4)

    recipe = DistillRecipe.from_dict(
        {
            "schema_version": 1,
            "run_id": "s2c_replay_test",
            "ckpt_prefix": "ckpt_s2c",
            "paths": {
                "base_model_path": str(base_dir),
                "teacher_model_path": str(base_dir),
                "output_dir": str(out_dir),
                "scratch_dir": str(local_scratch),
                "adapter_dir": str(init_adapter),
            },
            "runtime": {"device": "cpu", "two_gpu_split": False, "reasoning_effort": "none", "gc_stride": 0},
            "lora": {"r": 4, "lora_alpha": 8, "use_rslora": True, "init_method": "kaiming", "target_modules": ["q_proj", "v_proj"]},
            "hardcase": {
                "filter": {
                    "drop_truncated": True,
                    "drop_unclosed_think": True,
                    "drop_empty_reply": True,
                    "named_rules": [{"name": "service_tail", "substrings": ["随时跟我说"], "scope": "reply"}],
                }
            },
            "opd": {
                "lr": 1e-3,
                "epochs": 1,
                "jsd_beta": 0.0,
                "off_policy_jsd_beta": 1.0,
                "base_kl_coef": 0.0,
                "base_kl_log_every": 1,
                "micro_batch_size": 2,
                "batch_trajectories": 4,
                "chunk_tokens": 16,
                "replay_scratch_dir": str(ext_scratch),
                "anchor_replay_count": 4,
                "hardcase_replay_categories": [],
                "hardcase_replay_repeat": 2,
                "extra_hardcase_replay_categories": ["hc_acute_crisis_presence"],
                "extra_hardcase_replay_repeat": 2,
                "suppress_rules": [r.to_dict() for r in rules],
            },
        }
    )
    res = run_distill_phase(recipe, "opd_update")
    assert res["pool"]["opd_kept"] == 1
    assert res["pool"]["anchor_replay"] == 1
    assert res["pool"]["hardcase_replay_unique"] == 1
    assert res["pool"]["hardcase_replay_total"] == 2
    assert res["pool"]["extra_hardcase_replay_unique"] == 1
    assert res["pool"]["extra_hardcase_replay_total"] == 2
    # All 1 + 1 + 2 + 2 = 6 rows trained cleanly with zero length/ID collisions!
    assert res["usable_trajectories"] == 6
    assert res["steps"] >= 2


# ---------------------------------------------------------------------------
# 4. Live RTX 3090 End-to-End Subprocess CLI Test (`python -m megarl.distill`)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not tp.cuda.is_available(), reason="requires local GPU (RTX 3090)")
def test_live_gpu_cli_e2e_all_phases_and_breakers(tmp_path: Path) -> None:
    """Live RTX 3090 BF16 subprocess CLI E2E across all 13 phases + exit codes 42/43/45/46."""
    base_dir = _build_tiny_qwen_checkpoint(tmp_path / "base_model", seed=201)
    teacher_dir = _build_tiny_qwen_checkpoint(tmp_path / "teacher_model", seed=202)
    out_dir = tmp_path / "run_out"
    scratch_dir = tmp_path / "run_scratch"

    # Build tiny declarative datasets
    teacher_prompts = tmp_path / "teacher_prompts.jsonl"
    teacher_prompts.write_text(
        "\n".join(
            json.dumps(
                {
                    "id": f"t_{i}",
                    "category": "banter",
                    "messages": [{"role": "user", "content": f"hello human warm {i}"}],
                }
            )
            for i in range(4)
        )
        + "\n",
        encoding="utf-8",
    )
    anchor_prompts = tmp_path / "anchor_prompts.jsonl"
    anchor_prompts.write_text(
        "\n".join(
            json.dumps(
                {
                    "id": f"a_{i}",
                    "category": "anchor",
                    "messages": [{"role": "user", "content": f"drive car yes {i}"}],
                }
            )
            for i in range(2)
        )
        + "\n",
        encoding="utf-8",
    )
    hardcase_prompts = tmp_path / "hardcase_prompts.jsonl"
    hardcase_prompts.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "hc_crisis_0",
                        "category": "hc_acute_crisis_presence",
                        "max_reply_chars": 200,
                        "messages": [{"role": "user", "content": "hello human warm"}],
                    }
                ),
                json.dumps(
                    {
                        "id": "hc_terse_0",
                        "category": "hc_terse_subtext_boundary",
                        "max_reply_chars": 200,
                        "messages": [{"role": "user", "content": "world no"}],
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    identity_sft = tmp_path / "identity_sft.jsonl"
    identity_sft.write_text(
        "\n".join(
            json.dumps(
                {
                    "id": f"id_{i}",
                    "messages": [
                        {"role": "user", "content": "hello world"},
                        {"role": "assistant", "content": "soulplay tensorplay"},
                    ],
                }
            )
            for i in range(4)
        )
        + "\n",
        encoding="utf-8",
    )
    probe_jsonl = tmp_path / "mini_probes.jsonl"
    probe_jsonl.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "probe_id": "p_single",
                        "messages": [{"role": "user", "content": "hello warm"}],
                        "require_closed_think": False,
                        "temperature": 0.0,
                    }
                ),
                json.dumps(
                    {
                        "probe_id": "p_mt",
                        "kind": "multi_turn",
                        "user_turns": ["hello", "world"],
                        "require_closed_think": False,
                        "temperature": 0.0,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    recipe_dict = {
        "schema_version": 1,
        "run_id": "rtx3090_e2e",
        "ckpt_prefix": "ckpt_mini",
        "paths": {
            "base_model_path": str(base_dir),
            "teacher_model_path": str(teacher_dir),
            "output_dir": str(out_dir),
            "scratch_dir": str(scratch_dir),
            "teacher_prompts_path": str(teacher_prompts),
            "base_anchor_prompts_path": str(anchor_prompts),
            "hardcase_prompts_path": str(hardcase_prompts),
            "identity_sft_path": str(identity_sft),
        },
        "runtime": {
            "device": "cuda",
            "two_gpu_split": False,
            "split_layer": 1,
            "reasoning_effort": "none",
            "seed": 1234,
            "gc_stride": 0,
            "auto_intervene": True,
        },
        "lora": {
            "r": 4,
            "lora_alpha": 8,
            "use_rslora": True,
            "init_method": "milora_zero",
            "milora_top_k": 8,
            "lora_plus_ratio": 2.0,
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        },
        "rollout": {
            "batch_size": 4,
            "student_batch_size": 4,
            "max_new_tokens": 6,
            "max_prompt_tokens": 32,
            "temperature": 0.5,
            "anchor_temperature": 0.2,
            "eos_check_stride": 2,
            "use_accel_graph": False,
            "dual_microbatch": False,
        },
        "topk_cache": {
            "top_k": 8,
            "micro_batch_size": 2,
            "chunk_tokens": 16,
            "shard_size": 2,
        },
        "distill": {
            "lr": 1e-3,
            "epochs": 1,
            "jsd_beta": 1.0,
            "base_kl_coef": 0.0,
            "base_kl_log_every": 1,
            "micro_batch_size": 2,
            "batch_trajectories": 3,
            "chunk_tokens": 16,
            "think_sop_patterns": ["^(?:用户|对方)", "我应该|我需要"],
            "think_sop_weight": 0.15,
            "first_person_think_weight": 1.4,
            "first_person_reply_weight": 1.35,
            "canary_every_steps": 1,
            "max_base_kl_abort": 2.0,
            "min_topk_jsd_drop": 0.0,
        },
        "hardcase": {
            "best_of_n": 3,
            "repeat_factor": 3,
            "max_new_tokens": 6,
            "temperature": 0.7,
            "top_p": 0.95,
            "top_k": 20,
            "think_weight": 1.4,
            "reply_weight": 1.5,
            "filter": {
                "drop_truncated": False,
                "drop_unclosed_think": False,
                "drop_empty_reply": False,
                "min_reply_chars": 0,
            },
            "prefer_no_sop_think": True,
            "prefer_short_reply": True,
        },
        "opd": {
            "prompts_count": 3,
            "lr": 5e-4,
            "epochs": 1,
            "jsd_beta": 0.0,
            "off_policy_jsd_beta": 1.0,
            "base_kl_coef": 0.0,
            "base_kl_log_every": 1,
            "anchor_replay_count": 2,
            "hardcase_replay_categories": ["hc_acute_crisis_presence"],
            "hardcase_replay_repeat": 2,
            "suppress_terms": ["hello", "warm"],
            "suppress_categories": ["banter"],
            "suppress_span_weight": 3.5,
            "suppress_floor_logprob": -16.0,
            "canary_every_steps": 1,
            "micro_batch_size": 2,
            "batch_trajectories": 3,
            "chunk_tokens": 16,
            "max_base_kl_abort": 2.0,
            "opd_filter": {
                "drop_truncated": False,
                "drop_unclosed_think": False,
                "drop_empty_reply": False,
                "min_reply_chars": 0,
                "drop_brand_leaks": False,
                "named_rules": [],
            },
        },
        "identity_sft": {
            "lr": 5e-2,
            "max_epochs": 4,
            "target_loss": 0.5,
            "fail_loss": 10.0,
            "pack_tokens": 64,
            "max_seq_len": 64,
            "grad_accum": 1,
            "ce_chunk_tokens": 32,
            "pipeline_1f1b": False,
        },
        "ties_merge": {
            "method": "dare_ties",
            "opd_weight": 1.0,
            "identity_weight": 0.55,
            "density": 0.5,
            "anchor_index": 0,
            "device": "cuda:0",
        },
        "teacher_filter": {
            "drop_truncated": False,
            "drop_unclosed_think": False,
            "drop_empty_reply": False,
            "min_reply_chars": 0,
        },
        "anchor_filter": {
            "drop_truncated": False,
            "drop_unclosed_think": False,
            "drop_empty_reply": False,
            "min_reply_chars": 0,
        },
        "chunk1_gate": {
            "enabled": True,
            "gate_size": 2,
            "max_raw_brand_leak_rate": 0.10,
            "filtered_brand_leak_max": 0,
            "min_pass_rate": 0.50,
            "max_trunc_rate": 1.0,
        },
        "live_canary": {
            "name": "mini_canary",
            "max_new_tokens": 4,
            "batch_size": 2,
            "probes": [
                {
                    "probe_id": "c_hello",
                    "messages": [{"role": "user", "content": "hello"}],
                    "require_closed_think": False,
                    "temperature": 0.0,
                }
            ],
        },
        "identity_canary": {
            "name": "mini_id",
            "max_new_tokens": 4,
            "probes": [],
        },
        "diagnostic_probe": {
            "name": "mini_diag",
            "probes_jsonl": str(probe_jsonl),
            "max_new_tokens": 4,
            "batch_size": 2,
        },
    }
    recipe_path = tmp_path / "mini_recipe.json"
    recipe_path.write_text(json.dumps(recipe_dict, indent=2), encoding="utf-8")

    env = _workspace_env()

    def _run_cli(phase: str, r_path: Path = recipe_path, extra: list[str] | None = None) -> subprocess.CompletedProcess[str]:
        cmd = [sys.executable, "-m", "megarl.distill", "--recipe", str(r_path), "--phase", phase]
        if extra:
            cmd.extend(extra)
        return subprocess.run(cmd, env=env, capture_output=True, text=True)

    # Execute ALL 13 canonical phases end-to-end on RTX 3090!
    for phase in DISTILL_PHASES:
        proc = _run_cli(phase)
        assert proc.returncode == 0, f"phase={phase} failed rc={proc.returncode}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    # Verify report, Step-1 base_kl == 0, hardcase Best-of-N merge, observability artifacts, and exact lora_alpha preservation
    report = json.loads((out_dir / "ckpt_mini_report.json").read_text(encoding="utf-8"))
    assert report["hardcase_rollout"]["selection"]["accepted_prompts"] == 2
    assert report["hardcase_rollout"]["selection"]["best_of_n"] == 3
    assert report["distill_update"]["pool"]["hardcase_unique"] == 2
    assert report["distill_update"]["pool"]["hardcase_total"] == 6
    assert report["distill_update"]["steps"] >= 1
    assert abs(float(report["distill_update"]["step1_base_kl"])) < 1e-4
    assert report["opd_update"]["steps"] >= 2
    assert report["opd_update"]["pool"]["anchor_replay"] == 2
    assert report["opd_update"]["pool"]["hardcase_replay_unique"] == 1
    assert report["opd_update"]["pool"]["hardcase_replay_total"] == 2
    assert report["opd_update"]["pool"]["off_policy_jsd_beta"] == 1.0
    assert report["identity_sft"]["steps"] >= 1

    obs_dir = out_dir / "observability"
    assert (obs_dir / "live_events.jsonl").is_file()
    assert (obs_dir / "chunk1_teacher_samples.md").is_file()
    assert (obs_dir / "live_canary_history.md").is_file()
    assert (obs_dir / "hardcase_samples.md").is_file()
    assert "**`<think>`**:" in (obs_dir / "live_canary_history.md").read_text(encoding="utf-8")
    events = [json.loads(line) for line in (obs_dir / "live_events.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    event_types = {e["event"] for e in events}
    assert {"gate1_chunk1", "hardcase_rollout", "opd_rollout", "train_step", "canary", "ties_merge_verified", "probe_merged"} <= event_types

    merged_cfg = json.loads(
        (out_dir / "checkpoints" / "ckpt_mini_merged_final" / "adapter_config.json").read_text(
            encoding="utf-8"
        )
    )
    assert merged_cfg["lora_alpha"] == 8
    assert merged_cfg["use_rslora"] is True
    assert report["probe_merged"]["loaded_scaling"] == pytest.approx(4.0, abs=1e-5)

    # Subprocess circuit-breaker exit code propagation checks across ALL 5 codes: 42, 43, 44, 45, 46
    # 1) Exit 46: invalid lora_alpha=0 in adapter_config.json on probe_merged
    tampered_dir = tmp_path / "tampered_adapter"
    tampered_dir.mkdir(parents=True, exist_ok=True)
    src_merged = out_dir / "checkpoints" / "ckpt_mini_merged_final"
    (tampered_dir / "adapter_model.safetensors").write_bytes(
        (src_merged / "adapter_model.safetensors").read_bytes()
    )
    bad_cfg = dict(merged_cfg)
    bad_cfg["lora_alpha"] = 0
    (tampered_dir / "adapter_config.json").write_text(json.dumps(bad_cfg), encoding="utf-8")
    proc46 = _run_cli("probe_merged", recipe_path, extra=["--adapter-dir", str(tampered_dir)])
    assert proc46.returncode == EXIT_SCALING_MISMATCH == 46

    # 2) Exit 45: identity_sft fail_loss=1e-9 unconverged
    r45 = dict(recipe_dict)
    r45["identity_sft"] = {**recipe_dict["identity_sft"], "fail_loss": 1e-9, "max_epochs": 1}
    p45 = tmp_path / "r45.json"
    p45.write_text(json.dumps(r45), encoding="utf-8")
    proc45 = _run_cli("identity_sft", p45)
    assert proc45.returncode == EXIT_IDENTITY_UNCONVERGED == 45

    # 3) Exit 44: End of Epoch 1 under-migration (canary fail > 0 & jsd drop < 0.15)
    r44 = dict(recipe_dict)
    r44["distill"] = {
        **recipe_dict["distill"],
        "lr": 1e-12,
        "epochs": 1,
        "canary_every_steps": 0,
        "min_topk_jsd_drop": 0.15,
    }
    r44["live_canary"] = {
        "name": "strict_canary_44",
        "max_new_tokens": 4,
        "batch_size": 1,
        "probes": [
            {
                "probe_id": "c_strict",
                "messages": [{"role": "user", "content": "hello"}],
                "required_substrings": ["__UNREACHABLE_MARKER__"],
                "require_closed_think": False,
                "temperature": 0.0,
            }
        ],
    }
    p44 = tmp_path / "r44.json"
    p44.write_text(json.dumps(r44), encoding="utf-8")
    proc44 = _run_cli("distill_update", p44)
    assert proc44.returncode == EXIT_UNDER_MIGRATING == 44

    # 4) Exit 43: Chunk-1 gate breach (min_pass_rate=1.1)
    r43 = dict(recipe_dict)
    r43["paths"] = {**recipe_dict["paths"], "scratch_dir": str(tmp_path / "scratch_43")}
    r43["chunk1_gate"] = {**recipe_dict["chunk1_gate"], "min_pass_rate": 1.1}
    p43 = tmp_path / "r43.json"
    p43.write_text(json.dumps(r43), encoding="utf-8")
    proc43 = _run_cli("teacher_rollout", p43)
    assert proc43.returncode == EXIT_CHUNK1_QUALITY == 43

    # 5) Exit 42: base_kl > max_base_kl_abort saves best checkpoint first
    r42 = dict(recipe_dict)
    r42["distill"] = {**recipe_dict["distill"], "max_base_kl_abort": -1.0}
    p42 = tmp_path / "r42.json"
    p42.write_text(json.dumps(r42), encoding="utf-8")
    proc42 = _run_cli("distill_update", p42)
    assert proc42.returncode == EXIT_KL_OR_LOOP == 42
    assert (out_dir / "checkpoints" / "ckpt_mini_s1_best" / "adapter_model.safetensors").is_file()

    # Verify zero torch imported in CLI module
    zproc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, megarl.distill; assert 'torch' not in sys.modules; print('ZERO_TORCH_OK')",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ZERO_TORCH_OK" in zproc.stdout


def test_probe_base_and_probe_teacher_phases_and_dual_microbatch_routing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import megarl.distill as distill_cli
    import megarl.distill_runner as dr

    assert "probe_base" in DISTILL_PHASES
    assert "probe_teacher" in DISTILL_PHASES
    # CLI parser accepts both frozen baseline probe phases
    p_base_args = distill_cli.build_arg_parser().parse_args(
        ["--recipe", "r.json", "--phase", "probe_base"]
    )
    p_teacher_args = distill_cli.build_arg_parser().parse_args(
        ["--recipe", "r.json", "--phase", "probe_teacher"]
    )
    assert p_base_args.phase == "probe_base"
    assert p_teacher_args.phase == "probe_teacher"

    base_dir = _build_tiny_qwen_checkpoint(tmp_path / "base_ckpt", seed=611)
    teacher_dir = _build_tiny_qwen_checkpoint(tmp_path / "teacher_ckpt", seed=612)

    probes_jsonl = tmp_path / "bench_zero_regex.jsonl"
    probe_rows = [
        {
            "probe_id": f"single_{i:02d}",
            "messages": [{"role": "user", "content": f"hello world {i}"}],
            "tags": ["bench_daily_empathy"],
            "require_closed_think": False,
            "max_new_tokens": 6,
            "temperature": 0.0,
        }
        for i in range(9)
    ] + [
        {
            "probe_id": "mt_01",
            "kind": "multi_turn",
            "user_turns": ["turn one", "turn two"],
            "tags": ["bench_banter_roast"],
            "require_closed_think": False,
            "max_new_tokens": 6,
            "temperature": 0.0,
        }
    ]
    probes_jsonl.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in probe_rows) + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "out_frozen_probes"
    base_recipe = DistillRecipe.from_dict(
        {
            "run_id": "frozen_probe_test",
            "ckpt_prefix": "ckpt_fp",
            "paths": {
                "base_model_path": str(base_dir),
                "teacher_model_path": str(teacher_dir),
                "output_dir": str(out_dir),
            },
            "runtime": {"device": "cpu", "two_gpu_split": False, "seed": 42},
            "rollout": {"use_accel_graph": False, "dual_microbatch": True},
            "diagnostic_probe": {
                "name": "bench_zero_regex",
                "probes_jsonl": str(probes_jsonl),
                "max_new_tokens": 6,
                "batch_size": 32,
            },
        }
    )

    # 1) probe_base runs frozen base model without any LoRA adapter
    res_base = run_distill_phase(base_recipe, "probe_base")
    assert res_base["stage"] == "probe_base"
    assert res_base["num_turns"] == 11
    assert res_base["loaded_model_dir"] == str(base_dir)
    base_json = out_dir / "diagnostics" / "probe_base_diagnostic.json"
    base_md = out_dir / "diagnostics" / "probe_base_diagnostic.md"
    assert base_json.is_file() and base_md.is_file()
    base_payload = json.loads(base_json.read_text(encoding="utf-8"))
    assert len(base_payload["records"]) == 11
    assert base_payload["records"][0]["tags"] == ["bench_daily_empathy"]
    assert base_payload["records"][-1]["probe_id"] == "mt_01_T2"
    assert base_payload["records"][-1]["tags"] == ["bench_banter_roast"]

    # 2) probe_teacher works cleanly even when base_model_path is omitted
    teacher_only_recipe = DistillRecipe.from_dict(
        {
            "run_id": "frozen_probe_test",
            "ckpt_prefix": "ckpt_fp",
            "paths": {
                "base_model_path": "",
                "teacher_model_path": str(teacher_dir),
                "output_dir": str(out_dir),
            },
            "runtime": {"device": "cpu", "two_gpu_split": False, "seed": 42},
            "rollout": {"use_accel_graph": False, "dual_microbatch": True},
            "diagnostic_probe": {
                "name": "bench_zero_regex",
                "probes_jsonl": str(probes_jsonl),
                "max_new_tokens": 6,
                "batch_size": 32,
            },
        }
    )
    res_teacher = run_distill_phase(teacher_only_recipe, "probe_teacher")
    assert res_teacher["stage"] == "probe_teacher"
    assert res_teacher["num_turns"] == 11
    assert res_teacher["loaded_model_dir"] == str(teacher_dir)
    assert (out_dir / "diagnostics" / "probe_teacher_diagnostic.json").is_file()
    assert (out_dir / "diagnostics" / "probe_teacher_diagnostic.md").is_file()

    # 3) Verify _run_probe_suite dual_microbatch routing:
    #    - len >= 8 & use_accel_graph=True  -> dual_microbatch=True in a single batched call
    #    - len <  8 & use_accel_graph=True  -> dual_microbatch=False
    #    - len >= 8 & use_accel_graph=False -> dual_microbatch=False
    #    - multi-turn                       -> dual_microbatch=False
    from mega_spec.chat import ChatTemplateEngine

    chat_engine = ChatTemplateEngine.from_checkpoint(base_dir)
    tok = getattr(chat_engine, "_tokenizer", None) or getattr(chat_engine, "tokenizer", None)
    calls: list[dict[str, object]] = []

    def _fake_batched_rollout(model, items, **kwargs):
        del model
        calls.append(
            {
                "n_items": len(items),
                "batch_size": kwargs["batch_size"],
                "dual_microbatch": kwargs["dual_microbatch"],
                "use_accel_graph": kwargs["use_accel_graph"],
            }
        )
        return (
            [{"prompt_id": it["prompt_id"], "text": "<think>ok</think>hi", "finish_reason": 1} for it in items],
            {},
        )

    monkeypatch.setattr(dr, "_invoke_batched_rollout", _fake_batched_rollout)

    class _DummyPolicy:
        training = False

        def eval(self) -> None:
            pass

    suite_large = ProbeSuiteSpec(
        name="large_suite",
        probes_jsonl=str(probes_jsonl),
        max_new_tokens=64,
        batch_size=32,
    )
    dr._run_probe_suite(
        policy=_DummyPolicy(),
        adapter_state=None,
        chat_engine=chat_engine,
        tok=tok,
        eos_ids=frozenset({0}),
        eos_strs=("<|im_end|>",),
        pad_id=0,
        think_close_ids=frozenset(),
        suite=suite_large,
        recipe_dir=tmp_path,
        device="cuda:0",
        reasoning_effort="medium",
        seed=1,
        use_accel_graph=True,
        dual_microbatch=True,
    )
    # 1 batched call for all 9 single-turn probes (dual_microbatch=True), + 2 MT calls (dual_microbatch=False)
    assert calls[0] == {
        "n_items": 9,
        "batch_size": 9,
        "dual_microbatch": True,
        "use_accel_graph": True,
    }
    assert calls[1]["dual_microbatch"] is False and calls[2]["dual_microbatch"] is False

    # Small (< 8) probes with use_accel_graph=True must keep dual_microbatch=False
    calls.clear()
    suite_small = ProbeSuiteSpec(
        name="small_suite",
        probes=tuple(
            CanarySpec(
                probe_id=f"c_{i}",
                messages=({"role": "user", "content": f"ping {i}"},),
                require_closed_think=True,
            )
            for i in range(5)
        ),
        max_new_tokens=64,
        batch_size=32,
    )
    dr._run_probe_suite(
        policy=_DummyPolicy(),
        adapter_state=None,
        chat_engine=chat_engine,
        tok=tok,
        eos_ids=frozenset({0}),
        eos_strs=("<|im_end|>",),
        pad_id=0,
        think_close_ids=frozenset(),
        suite=suite_small,
        recipe_dir=tmp_path,
        device="cuda:0",
        reasoning_effort="medium",
        seed=1,
        use_accel_graph=True,
        dual_microbatch=True,
    )
    assert calls == [
        {
            "n_items": 5,
            "batch_size": 5,
            "dual_microbatch": False,
            "use_accel_graph": True,
        }
    ]

    # Large (>= 8) probes with use_accel_graph=False must keep dual_microbatch=False
    calls.clear()
    dr._run_probe_suite(
        policy=_DummyPolicy(),
        adapter_state=None,
        chat_engine=chat_engine,
        tok=tok,
        eos_ids=frozenset({0}),
        eos_strs=("<|im_end|>",),
        pad_id=0,
        think_close_ids=frozenset(),
        suite=suite_large,
        recipe_dir=tmp_path,
        device="cuda:0",
        reasoning_effort="medium",
        seed=1,
        use_accel_graph=False,
        dual_microbatch=True,
    )
    assert calls[0]["dual_microbatch"] is False
    assert calls[0]["use_accel_graph"] is False


def test_v40_multisource_curated_allowlist_epoch_ckpts_and_raw_candidates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import megarl.distill_runner as dr

    base_dir = _build_tiny_qwen_checkpoint(tmp_path / "base_v40", seed=701)
    out_dir = tmp_path / "out_v40"

    # --- (A) Multi-source cached distillation pool + Agent-curated allowlist + per-epoch LoRA ckpts ---
    # Two separate external scratch dirs sharing the EXACT same prompt_id "p_shared" -> must NOT collide!
    # Also include a string that matches a strict regex filter on teacher_filter -> allowlist must BYPASS content regexes!
    src_a = tmp_path / "scratch_a"
    src_b = tmp_path / "scratch_b"
    src_a.mkdir(parents=True, exist_ok=True)
    src_b.mkdir(parents=True, exist_ok=True)

    rows_a = [
        {
            "prompt_id": "p_shared",
            "category": "v40_crisis_sensory",
            "prompt_token_ids": [0, 1, 2],
            "token_ids": [3, 4, 5],
            "text": "<think>raw voice</think>__BANNED_BY_OLD_REGEX__ keep me via allowlist",
            "finish_reason": 1,
            "keep_for_update": True,
        },
        {
            "prompt_id": "p_drop_a",
            "category": "v40_crisis_sensory",
            "prompt_token_ids": [0, 1, 2],
            "token_ids": [6, 7, 8],
            "text": "<think>ok</think>not in allowlist",
            "finish_reason": 1,
            "keep_for_update": True,
        },
    ]
    rows_b = [
        {
            "prompt_id": "p_shared",
            "category": "s2c_spark",
            "prompt_token_ids": [0, 1, 2],
            "token_ids": [9, 10, 11],
            "text": "<think>spark</think>short punchy line",
            "finish_reason": 1,
            "keep_for_update": True,
        },
    ]
    (src_a / "s1_teacher_rollouts_filtered.json").write_text(
        json.dumps(rows_a, ensure_ascii=False), encoding="utf-8"
    )
    (src_b / "s1_hardcase_rollouts_filtered.json").write_text(
        json.dumps(rows_b, ensure_ascii=False), encoding="utf-8"
    )

    from megatrain.models.generic_causal_lm import (
        CausalLMGeometry,
        GenericCausalLMForTraining,
        load_generic_weights,
    )

    geom = CausalLMGeometry.from_path(base_dir)
    m_ref = GenericCausalLMForTraining(geom, device="cpu", dtype=tp.float32)
    load_generic_weights(m_ref, base_dir)
    score_topk_sharded(
        m_ref,
        rows_a,
        cache_dir=src_a / "topk_shards",
        shard_prefix="s1_teacher",
        device="cpu",
        top_k=4,
        micro_batch_size=2,
        chunk_tokens=16,
    )
    score_topk_sharded(
        m_ref,
        rows_b,
        cache_dir=src_b / "topk_shards",
        shard_prefix="s1_hardcase",
        device="cpu",
        top_k=4,
        micro_batch_size=2,
        chunk_tokens=16,
    )

    allowlist_path = tmp_path / "v40_curated_allowlist.json"
    allowlist_path.write_text(
        json.dumps(
            [
                {
                    "key": "v39_teacher::p_shared",
                    "repeat": 2,
                    "think_weight": 1.35,
                    "reply_weight": 1.5,
                },
                {"key": "s2c_spark::p_shared", "repeat": 1},
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    recipe = DistillRecipe.from_dict(
        {
            "run_id": "v40_unit_curated",
            "ckpt_prefix": "ckpt_v40",
            "paths": {
                "base_model_path": str(base_dir),
                "teacher_model_path": str(base_dir),
                "output_dir": str(out_dir),
                "scratch_dir": str(tmp_path / "v40_scratch"),
            },
            "runtime": {"device": "cpu", "two_gpu_split": False, "seed": 77, "auto_intervene": True},
            "lora": {
                "r": 4,
                "lora_alpha": 8,
                "use_rslora": True,
                "init_method": "milora_zero",
                "target_modules": ["q_proj", "v_proj"],
            },
            "teacher_filter": {
                "banned_substrings": ["__BANNED_BY_OLD_REGEX__"],
                "drop_brand_leaks": True,
            },
            "distill": {
                "lr": 1e-4,
                "epochs": 2,
                "micro_batch_size": 1,
                "batch_trajectories": 2,
                "chunk_tokens": 16,
                "base_kl_coef": 0.0,
                "base_kl_log_every": 0,
                "canary_every_steps": 0,
                "min_topk_jsd_drop": 0.0,
                "use_default_scratch_sources": False,
                "curated_allowlist_path": str(allowlist_path),
                "save_every_epoch": True,
                "extra_distill_sources": [
                    {
                        "source_tag": "v39_teacher",
                        "scratch_dir": str(src_a),
                        "rollout_file": "s1_teacher_rollouts_filtered.json",
                        "shard_prefix": "s1_teacher",
                        "repeat": 1,
                    },
                    {
                        "source_tag": "s2c_spark",
                        "scratch_dir": str(src_b),
                        "rollout_file": "s1_hardcase_rollouts_filtered.json",
                        "shard_prefix": "s1_hardcase",
                        "repeat": 1,
                        "think_weight": 1.2,
                        "reply_weight": 1.4,
                    },
                ],
            },
            "live_canary": {"name": "empty", "probes": []},
        }
    )
    # Round-trip preserves new fields cleanly
    rt = DistillRecipe.from_dict(recipe.to_dict())
    assert rt.distill.use_default_scratch_sources is False
    assert rt.distill.save_every_epoch is True
    assert len(rt.distill.extra_distill_sources) == 2

    res = run_distill_phase(recipe, "distill_update")
    # Exact Agent-approved counts: v39_teacher (1 unique x 2 repeat) + s2c_spark (1 unique x 1 repeat) = 3 total!
    assert res["curated_counts_by_source"] == {
        "v39_teacher": {"unique": 1, "repeated": 2},
        "s2c_spark": {"unique": 1, "repeated": 1},
    }
    assert res["usable_trajectories"] == 3
    # Per-epoch canonical LoRA adapters saved cleanly for ep1 & ep2!
    ckpt_root = out_dir / "checkpoints"
    ep1_dir = ckpt_root / "ckpt_v40_s1_ep1"
    ep2_dir = ckpt_root / "ckpt_v40_s1_ep2"
    assert (ep1_dir / "adapter_model.safetensors").is_file()
    assert (ep2_dir / "adapter_model.safetensors").is_file()
    assert res["epoch_ckpt_dirs"] == {"ep1": str(ep1_dir), "ep2": str(ep2_dir)}

    # --- (B) hardcase_rollout save_all_candidates_for_curation + hardcase_topk curated_candidates_path ---
    hc_prompts = tmp_path / "hc_curation_prompts.jsonl"
    hc_prompts.write_text(
        "\n".join(
            json.dumps(
                {
                    "id": f"hole_{i}",
                    "category": "v40_crisis_sensory",
                    "messages": [{"role": "user", "content": f"night wind {i}"}],
                },
                ensure_ascii=False,
            )
            for i in range(2)
        )
        + "\n",
        encoding="utf-8",
    )

    def _fake_hc_rollout(model, items, **kwargs):
        del model, kwargs
        out_rows = []
        for idx, it in enumerate(items):
            # Make candidate 0 truncated (must be dropped structurally), candidate 1 & 2 valid
            # (candidate 1 has a regex-banned phrase that MUST STILL be preserved in raw curation candidates!)
            c_idx = idx % 3
            if c_idx == 0:
                out_rows.append(
                    {
                        "prompt_id": it["prompt_id"],
                        "prompt_token_ids": it["prompt_token_ids"],
                        "token_ids": [1, 2],
                        "old_logprobs": [-0.5, -0.5],
                        "text": "<think>cut off",
                        "finish_reason": 2,
                    }
                )
            elif c_idx == 1:
                out_rows.append(
                    {
                        "prompt_id": it["prompt_id"],
                        "prompt_token_ids": it["prompt_token_ids"],
                        "token_ids": [3, 4, 5],
                        "old_logprobs": [-0.5, -0.5, -0.5],
                        "text": "<think>raw</think>__BANNED_STYLE__ valid candidate one",
                        "finish_reason": 1,
                    }
                )
            else:
                out_rows.append(
                    {
                        "prompt_id": it["prompt_id"],
                        "prompt_token_ids": it["prompt_token_ids"],
                        "token_ids": [6, 7, 8],
                        "old_logprobs": [-0.5, -0.5, -0.5],
                        "text": "<think>raw</think>crisp sensory candidate two",
                        "finish_reason": 1,
                    }
                )
        return out_rows, {"generated_items": len(out_rows)}

    monkeypatch.setattr(dr, "_invoke_batched_rollout", _fake_hc_rollout)
    hc_scratch = tmp_path / "v40_hc_scratch"
    hc_recipe = DistillRecipe.from_dict(
        {
            "run_id": "v40_hc_curation",
            "ckpt_prefix": "ckpt_v40hc",
            "paths": {
                "base_model_path": str(base_dir),
                "teacher_model_path": str(base_dir),
                "hardcase_prompts_path": str(hc_prompts),
                "output_dir": str(tmp_path / "out_v40hc"),
                "scratch_dir": str(hc_scratch),
            },
            "runtime": {"device": "cpu", "two_gpu_split": False, "seed": 11},
            "hardcase": {
                "best_of_n": 3,
                "save_all_candidates_for_curation": True,
                "filter": {"banned_substrings": ["__BANNED_STYLE__"]},
            },
        }
    )
    hc_res = run_distill_phase(hc_recipe, "hardcase_rollout")
    # 2 prompts x 3 candidates = 6 total; 2 truncated dropped structurally -> 4 structurally valid candidates saved!
    assert hc_res["curation"]["total_candidates"] == 6
    assert hc_res["curation"]["valid_candidates"] == 4
    assert hc_res["curation"]["prompts_with_valid_candidates"] == 2
    saved_cands = [
        json.loads(ln)
        for ln in (hc_scratch / "s1_hardcase_candidates.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(saved_cands) == 4
    # Even __BANNED_STYLE__ candidate is preserved in raw curation candidates (zero content regexes)!
    assert any("__BANNED_STYLE__" in r["text"] for r in saved_cands)

    # Agent Curator picks exact candidate IDs -> hardcase_topk scores ONLY those picked winners!
    picked_file = tmp_path / "agent_picked_winners.json"
    picked_file.write_text(
        json.dumps(["hole_0__c1", "hole_1__c2"], ensure_ascii=False), encoding="utf-8"
    )
    hc_topk_recipe = DistillRecipe.from_dict(
        {
            **hc_recipe.to_dict(),
            "hardcase": {
                **hc_recipe.hardcase.to_dict(),
                "curated_candidates_path": str(picked_file),
            },
            "topk_cache": {"top_k": 4, "micro_batch_size": 2, "chunk_tokens": 16},
        }
    )
    tk_stats = run_distill_phase(hc_topk_recipe, "hardcase_topk")
    assert tk_stats["newly_scored_rows"] == 2
    scored_map = load_topk_shards_by_id(hc_scratch / "topk_shards", "s1_hardcase")
    assert set(scored_map.keys()) == {"hole_0", "hole_1"}
