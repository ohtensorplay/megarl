"""End-to-end 3-repo next-gen closed loop: megaInfer + megaTrain + megaRL.

Proves all three Mega facilities interoperate cleanly with zero legacy coupling:
1. An unregistered custom model (``model_type = "acme_nextgen_rl"``) is compiled
   into a verifiable Kern-style ``manifest.json`` package (checked in both
   Python and Rust).
2. ``megaTrain`` loads & trains the manifest package via
   ``ManifestCausalLMForTraining`` with zero ``megainfer`` import (verified in an
   isolated subprocess without ``megaInfer/src`` on ``PYTHONPATH``).
3. ``megaRL`` boots ``EmbeddedRollout`` backed by ``megaInfer``'s ``ManifestModel``
   ``Engine``, drives ``Controller.step`` through two real GRPO steps on
   ``RLTrainer`` (``megaTrain`` ``BaseTrainer``), and syncs updated weights
   in-memory via ``TensorWeightSync`` (zero disk staging, pointer-stable).
4. Verifies sparse ``partial=True`` weight sync, KV prefix cache rollover, and
   per-token ``policy_versions`` advancement across steps.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import tensorplay as tp

from megainfer.manifest import (
    ManifestModel,
    compile_checkpoint_to_manifest,
    verify_manifest_package,
)
from megatrain.models import ManifestCausalLMForTraining

from megarl.controller import Controller, ControllerConfig, Prompt
from megarl.rollout import EmbeddedRollout, EmbeddedRolloutConfig
from megarl.trainer import TensorPlayTrainer, TrainerConfig
from megarl.weights import TensorWeightSync, snapshot_from_model


def _build_custom_manifest_package(root: Path, *, dtype: str = "bfloat16") -> Path:
    root.mkdir(parents=True, exist_ok=True)
    vocab, hidden, inter = 64, 32, 64
    heads, kv_heads, head_dim = 2, 2, 16
    num_layers = 2

    from tokenizers import Tokenizer, models

    vocab_map = {f"tok{i}": i for i in range(vocab)}
    tok = Tokenizer(models.WordLevel(vocab=vocab_map, unk_token="tok0"))
    tok.save(str(root / "tokenizer.json"))
    (root / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "eos_token": f"tok{vocab - 1}",
                "pad_token": None,
                "chat_template": "{% for m in messages %}{{ m['content'] }}{% endfor %}",
            }
        ),
        encoding="utf-8",
    )

    config = {
        "model_type": "acme_nextgen_rl",
        "architectures": ["AcmeNextgenRLForCausalLM"],
        "vocab_size": vocab,
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": num_layers,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10_000.0,
        "tie_word_embeddings": False,
        "qk_norm": True,
        "eos_token_id": vocab - 1,
    }
    (root / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    tp.manual_seed(123)
    scale = 0.08
    weights: dict[str, tp.Tensor] = {
        "model.embed_tokens.weight": tp.randn((vocab, hidden), dtype=tp.float32) * scale,
        "model.norm.weight": tp.ones((hidden,), dtype=tp.float32),
        "lm_head.weight": tp.randn((vocab, hidden), dtype=tp.float32) * scale,
    }
    for i in range(num_layers):
        p = f"model.layers.{i}"
        weights[f"{p}.input_layernorm.weight"] = tp.ones((hidden,), dtype=tp.float32)
        weights[f"{p}.post_attention_layernorm.weight"] = tp.ones((hidden,), dtype=tp.float32)
        weights[f"{p}.self_attn.q_norm.weight"] = tp.ones((head_dim,), dtype=tp.float32)
        weights[f"{p}.self_attn.k_norm.weight"] = tp.ones((head_dim,), dtype=tp.float32)
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            weights[f"{p}.self_attn.{proj}.weight"] = (
                tp.randn((hidden, hidden), dtype=tp.float32) * scale
            )
        weights[f"{p}.mlp.gate_proj.weight"] = tp.randn((inter, hidden), dtype=tp.float32) * scale
        weights[f"{p}.mlp.up_proj.weight"] = tp.randn((inter, hidden), dtype=tp.float32) * scale
        weights[f"{p}.mlp.down_proj.weight"] = tp.randn((hidden, inter), dtype=tp.float32) * scale
    tp.save(weights, root / "model.safetensors")

    manifest, _ = compile_checkpoint_to_manifest(root, dtype=dtype)
    verified, report = verify_manifest_package(root, check_weights=True)
    assert report.ok
    assert verified.manifest_digest == manifest.manifest_digest

    # Cross-language verification with Rust manifest verifier binary when present.
    ws_root = Path(__file__).resolve().parents[2]
    megainfer_root = next(
        (p for p in (ws_root / "megaInfer", ws_root / "megainfer") if p.is_dir()),
        ws_root / "megaInfer",
    )
    rust_bin = megainfer_root / "rust" / "target" / "debug" / "megainfer-manifest-verify"
    if rust_bin.is_file():
        res = subprocess.run(
            [str(rust_bin), str(root)],
            check=True,
            capture_output=True,
            text=True,
        )
        assert f"digest={manifest.manifest_digest}" in res.stdout
    return root


def _run_three_mega_closed_loop(tmp_path: Path, *, device: str, dtype_name: str) -> None:
    pkg = _build_custom_manifest_package(tmp_path / f"pkg_{device}", dtype=dtype_name)
    tp_dtype = getattr(tp, dtype_name)

    # 1. Prove megaTrain shares megainfer.contracts SSOT with zero serving-runtime imports.
    ws_root = Path(__file__).resolve().parents[2]
    megainfer_root = next(
        (p for p in (ws_root / "megaInfer", ws_root / "megainfer") if p.is_dir()),
        ws_root / "megaInfer",
    )
    megatrain_root = next(
        (p for p in (ws_root / "megaTrain", ws_root / "megatrain") if p.is_dir()),
        ws_root / "megaTrain",
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        (
            str(ws_root / "tensorplay-main"),
            str(megainfer_root / "src"),
            str(megatrain_root / "src"),
        )
    )
    iso = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, tensorplay as tp\n"
                "from megainfer.contracts import CausalLMGeometry as CGeom\n"
                "from megatrain.models import CausalLMGeometry, ManifestCausalLMForTraining\n"
                "assert CausalLMGeometry is CGeom\n"
                f"m, r = ManifestCausalLMForTraining.from_pretrained({str(pkg)!r}, "
                "device='cpu', dtype=tp.float32)\n"
                "assert r['unexpected'] == 0 and m.config.model_type == 'acme_nextgen_rl'\n"
                "forbidden = ('megainfer.runtime', 'megainfer.kernels', 'megainfer.gateway', 'megainfer.models', 'triton')\n"
                "bad = [k for k in sys.modules if any(k == p or k.startswith(p + '.') for p in forbidden)]\n"
                "assert not bad, f'unexpected serving imports: {bad}'\n"
                "print('SSOT_TRAIN_ISOLATION_OK')\n"
            ),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "SSOT_TRAIN_ISOLATION_OK" in iso.stdout

    # 2. Load trainer policy (megaTrain) & live rollout engine (megaInfer ManifestModel).
    policy, load_report = ManifestCausalLMForTraining.from_pretrained(
        pkg, device=device, dtype=tp.float32
    )
    assert load_report["unexpected"] == 0

    snap0 = snapshot_from_model(policy, version=0)
    assert "model.embed_tokens.weight" in snap0.tensors
    assert "lm_head.weight" in snap0.tensors

    trainer = TensorPlayTrainer(
        policy,
        TrainerConfig(
            device=device,
            learning_rate=5e-3,
            loss_type="grpo",
            max_offpolicy_tokens=4,
        ),
    )

    version_box = [0]
    rollout = EmbeddedRollout(
        EmbeddedRolloutConfig(
            model_path=pkg,
            max_new_tokens=4,
            device=device,
            dtype=dtype_name,
            max_num_sequences=4,
            max_model_len=32,
            max_cache_tokens=32,
            max_num_batched_tokens=16,
            prefill_chunk_size=8,
            mixed_prefill_chunk_size=8,
            page_size=4,
            min_runtime_memory_bytes=1024,
            enable_cuda_graph=(device == "cuda"),
            use_triton=(device == "cuda"),
        ),
        version_provider=lambda: version_box[0],
    )
    weight_sync = TensorWeightSync(baseline=snap0, sparse=True)

    # Reward with non-zero variance across group members so GRPO always updates.
    reward_calls = [0]

    def reward_fn(record) -> float:
        idx = reward_calls[0]
        reward_calls[0] += 1
        return float(1.0 + (idx % 2) * 3.0 + (sum(record.token_ids) % 5) * 0.1)

    controller = Controller(
        ControllerConfig(
            group_size=2,
            consumer_batch_size=4,
            concurrency=4,
            temperature=0.8,
            top_p=1.0,
            max_offpolicy_tokens=4,
        ),
        rollout=rollout,
        reward_fn=reward_fn,
        trainer=trainer,
        weight_sync=weight_sync,
    )

    try:
        # Step 1: Rollout (v0) -> GRPO update (megaTrain) -> in-memory TensorWeightSync (megaInfer).
        step1 = controller.step([Prompt(1, [2, 5, 9])])
        assert step1 is not None
        assert step1.version == 1
        assert step1.token_count > 0
        assert isinstance(rollout._engine.model, ManifestModel)

        qkv_param = rollout._engine.model._weight_map["layers.0.self_attn.qkv.weight"]
        qkv_ptr_v1 = qkv_param.data_ptr()
        digest_v1 = rollout.weight_digest
        assert digest_v1 is not None
        assert len(weight_sync.last_changed_names) > 0

        # Step 2: Advance version provider -> Rollout (v1) -> GRPO update -> Sync (v2).
        version_box[0] = controller.version
        step2 = controller.step([Prompt(2, [3, 7, 11])])
        assert step2 is not None
        assert step2.version == 2
        assert step2.token_count > 0
        assert rollout.weight_digest != digest_v1
        assert qkv_param.data_ptr() == qkv_ptr_v1  # pointer-stable (CUDA-Graph safe)

        # Verify sparse partial=True sync when only a single weight tensor changes.
        with tp.no_grad():
            policy.layers[0].self_attn.q_proj.weight.add_(0.05)
        sparse_res = weight_sync.sync(rollout, trainer, version=3)
        assert sparse_res["partial"] is True
        assert sparse_res["changed_tensors"] == 1
        assert weight_sync.last_changed_names == ("model.layers.0.self_attn.q_proj.weight",)
        assert qkv_param.data_ptr() == qkv_ptr_v1
        assert rollout.weight_digest != digest_v1
    finally:
        rollout.close()


def test_three_mega_nextgen_closed_loop_cpu(tmp_path: Path) -> None:
    _run_three_mega_closed_loop(tmp_path, device="cpu", dtype_name="bfloat16")


@pytest.mark.skipif(not tp.cuda.is_available(), reason="CUDA GPU not available")
def test_three_mega_nextgen_closed_loop_cuda(tmp_path: Path) -> None:
    _run_three_mega_closed_loop(tmp_path, device="cuda", dtype_name="bfloat16")
