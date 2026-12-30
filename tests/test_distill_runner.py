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
)
from megarl.logprobs import token_topk_logprobs_with_head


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
    assert len(DISTILL_PHASES) == 13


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
            "jsd_beta": 0.75,
            "base_kl_coef": 0.01,
            "micro_batch_size": 2,
            "batch_trajectories": 3,
            "chunk_tokens": 16,
            "canary_every_steps": 1,
            "max_base_kl_abort": 2.0,
            "min_topk_jsd_drop": 0.0,
        },
        "opd": {
            "prompts_count": 3,
            "lr": 5e-4,
            "epochs": 1,
            "jsd_beta": 0.25,
            "base_kl_coef": 0.01,
            "micro_batch_size": 2,
            "batch_trajectories": 3,
            "chunk_tokens": 16,
            "max_base_kl_abort": 2.0,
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

    # Verify report, Step-1 base_kl == 0, observability artifacts, and exact lora_alpha preservation
    report = json.loads((out_dir / "ckpt_mini_report.json").read_text(encoding="utf-8"))
    assert report["distill_update"]["steps"] >= 1
    assert abs(float(report["distill_update"]["step1_base_kl"])) < 1e-4
    assert report["opd_update"]["steps"] >= 1
    assert report["identity_sft"]["steps"] >= 1

    obs_dir = out_dir / "observability"
    assert (obs_dir / "live_events.jsonl").is_file()
    assert (obs_dir / "chunk1_teacher_samples.md").is_file()
    assert (obs_dir / "live_canary_history.md").is_file()
    events = [json.loads(line) for line in (obs_dir / "live_events.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    event_types = {e["event"] for e in events}
    assert {"gate1_chunk1", "train_step", "canary", "ties_merge_verified", "probe_merged"} <= event_types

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
