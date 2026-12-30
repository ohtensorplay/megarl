<div align="center">
  <img src="brand/assets/github-banner-1280x320.png" alt="megaRL — Learning in motion. OrchestrationRuntime for TensorPlay Mega" width="1000">

  <p><strong>RL post-training orchestration runtime (<code>OrchestrationRuntime</code>) of the <a href="https://www.tensorplay.cn/">TensorPlay Mega</a> ecosystem.</strong><br><sub>Travel light. Reach the frontier.</sub></p>

<p>
  <a href="https://www.tensorplay.cn/projects/megarl">Website</a> ·
  <a href="https://www.tensorplay.cn/docs/">Docs</a> ·
  <a href="https://mega.tensorplay.cn/">MegaHub</a> ·
  <a href="#about">About</a> ·
  <a href="#ecosystem-layers">Ecosystem</a> ·
  <a href="#key-features">Key Features</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#repository-layout">Layout</a> ·
  <a href="./CONTRIBUTING.md">Contributing</a>
</p>

<p>
  <a href="./README.md"><strong>EN</strong></a> ·
  <a href="./README.zh.md"><strong>中文</strong></a>
</p>

<p>
  <img src="https://img.shields.io/badge/python-%E2%89%A53.12-23347A?style=flat-square&logo=python&logoColor=white" alt="Python 3.12+">
  <img src="https://img.shields.io/badge/rust-stable-23347A?style=flat-square&logo=rust&logoColor=white" alt="Rust stable">
  <img src="https://img.shields.io/badge/platform-Linux-23347A?style=flat-square&logo=linux&logoColor=white" alt="Linux">
  <a href="./LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-23347A?style=flat-square" alt="License: Apache-2.0"></a>
</p>

</div>

---

## About

**megaRL** is the Layer 1 RL post-training orchestration runtime (`OrchestrationRuntime`) of the TensorPlay Mega ecosystem. It runs asynchronous RL loops with token-level policy versioning, staleness-bounded admission, an out-of-band data plane, and a unified binary weight-delta stream — while sharing the Rust control plane in [`MegaInfer`](https://github.com/ohtensorplay/megainfer) (`rust/control-plane/`), delegating generic training execution to [`megaTrain`](https://github.com/ohtensorplay/megatrain), and isolating optional domain/paper workflows (all 10 dLLM algorithms, continuous flow RL, CUA/Embodied/Locomotion environments) in the optional `recipes/` package (`megarl-recipes`).

The architecture enforces one clean boundary: **shared Rust control plane (`megaInfer/rust/control-plane/`), lean Python orchestration (`megaRL`), unified training step (`megaTrain.StepExecutor`), and Layer 0 TensorPlay substrate.**

> Requirements: Linux · Python ≥ 3.12 · stable Rust toolchain. Real rollout/training requires an accelerator (CUDA, ROCm, MetaX, NPU, MUSA, MLU, GCU); the unit test suite runs on CPU. Zero third-party ML framework dependencies.

---

## Ecosystem Layers

| Layer | Repository | Responsibility |
| --- | --- | --- |
| **Layer 0** | [TensorPlay](https://github.com/bluemoon-o2/TensorPlay) | Core runtime, `tensorplay.ops.mega` (13 ops incl. `pinned_host_alloc`), `tp.accelerator.Graph()`, `SlabPagedCache`/VMM, Stax compiler, in-process `tensorplay.serve.GraphRuntime` |
| **Plane 0.5** | `MegaInfer/rust/control-plane/` + [tensorplay-observability](https://github.com/ohtensorplay/tensorplay-observability) | Shared Rust gateway, auth, routing, admission, leases, MGLM/MGRL framing + cross-language telemetry & `tp_observability.search` evidence ledger |
| **Layer 1 (`OrchestrationRuntime`)** | **megaRL** (this repo: `src/megarl/`) | Async/sync RL controllers, token-level versioning, `WeightDeltaStream` (`MGWS` v1), `UnifiedRuntimeLifecycle`, RL policy losses, reward routing, agentic `TokenSessionTree` & Co-Fork |
| **Layer 1 (`TrainRuntime` / `TokenRuntime`)** | [megaTrain](https://github.com/ohtensorplay/megatrain) · [MegaInfer](https://github.com/ohtensorplay/megainfer) | Canonical `StepExecutor`, `ParallelPlan`, DCP checkpoints, alignment losses; continuous-batching KV rollout engine |
| **Layer 2 (`mega-model`)** | `megaTrain/packages/mega-model/` | Isolated pure-stdlib specs (`mega_spec`) + modular `nn.Module` library (`mega_models`), zero runtime dependencies |
| **Layer 3 (`recipes/`)** | `megaRL/recipes/` (`megarl-recipes`) · `MegaInfer/recipes/` (`megainfer-recipes`) | Optional domain & paper packages: all 10 dLLM RL algorithms (`megarl_recipes.dllm`), continuous flow RL (`megarl_recipes.flow`), and CUA/Embodied/Locomotion RL environments (`megarl_recipes.rl_envs`) — never imported by core `src/megarl/` |

---

## Key Features

- **Unified Training Execution (`megaTrain.StepExecutor`)** — `TensorPlayTrainer` delegates AMP/autocast, microbatch `no_sync` accumulation, `GradScaler`, gradient clipping, EMA, DPO (`megatrain.alignment`), and varlen token-budget packing (`megatrain.batch`) directly to `megaTrain`, keeping only RL policy losses, staleness masking, adaptive KL, and critic checkpoint artifacts inside `megaRL`.
- **Shared Rust Control Plane (`megaInfer/rust/control-plane/`)** — `rust/crates/{control,registry,transport,protocol,gateway,reward-service}` delegate framing, admission (`StalenessBudget`, `TokenBucketRateLimiter`, `AsyncPacer`, `TokenSlotSemaphore`, `VersionLedger`), monotonic `ModelRegistry`, `LeaseTable`/RDMA shards, constant-time SHA-256 Bearer `AuthState`, Prometheus rendering, and optional `/v1/vision/infer` + `/v1/graph/*` routes directly to the shared `mega-cp-*` crates in `megaInfer/rust/control-plane/`.
- **One Canonical Weight Sync Protocol (`WeightDeltaStream`, `MGWS` v1)** — `src/megarl/weight_stream.py` unifies full/partial tensor snapshots (`tensor`), sparse byte-range diffs (`delta`), quantized FP8/NVFP4 stacked-expert deltas (`quant_delta`), and zero-copy CUDA-IPC/NCCL/RDMA descriptors (`gpu_handle`) into one versioned, SHA-256-verified binary wire format.
- **Unified Runtime Lifecycle (`UnifiedRuntimeLifecycle`)** — coordinates epoch-guarded `pause`/`drain`/`sleep`/`wake` across both `TokenRuntime` (`MegaInfer`) and `GraphRuntime` (`tensorplay.serve`) so colocated multimodal RL frees and restores device memory atomically.
- **Zero-Dependency Pinned Host Memory (`tensorplay.ops.mega.pinned_host_alloc`)** — `src/megarl/hostmem.py` recycles pinned host staging buffers natively through TensorPlay Layer 0 with zero external framework imports.
- **Token-Level Versioning & Staleness Admission** — every token carries `(policy_version, processed_logprob, sampling_params)`; partial rollouts and in-flight weight updates stay mathematically valid under a single `max_staleness` capacity budget.
- **RL Policy Losses, Dense Top-K Skew-JSD OPD & Declarative Distillation CLI** — GRPO, BNPO, Dr.GRPO, DAPO, GSPO, PPO (GAE + value clip), CISPO, SAPO, LUSPO, VESPO, reverse-KL/OPD (`policy_loss`), O(1)-VRAM chunked Top-K extraction (`token_topk_logprobs_with_head`), resumable sharded `safetensors` Top-K caching (`distill_cache.py`), differentiable Generalized Skew-JSD (`topk_skew_jsd_loss_with_head`, `beta ∈ [0, 1]`, per-token `token_opd_weights`, hybrid `is_off_policy`), declarative JSON distillation/OPD/DARE-TIES CLI (`python -m megarl.distill --recipe <recipe.json> --phase <phase>`), and live observability circuit breakers (`circuit_breaker.py`, exit codes `42–46`), plus selectable k1/k2/k3/low-var KL estimators, IS correction (`corrections.py`), and DPO via `megatrain.alignment`.
- **Agentic RL & Open Environment Protocols** — `TokenSessionTree`, `AgentLoop`, `CoForkCoordinator`, `TokenSessionProxy` (Token-First / OpenAI / Anthropic), `ACPClient`, plus decoupled `OpenEnvBackend`, `MCPEnvBackend`, and `E2BSandboxBackend` (E2B / AgentENV).
- **Unified Observability & Offline Evidence Search** — `src/megarl/observability.py` and `src/megarl/search.py` delegate directly to Plane 0.5 `tensorplay-observability` (`tp_observability.search.EvidenceSearch`, `seal_evidence_lock`, `load_locked_entry`) plus Prometheus `/metrics` and Grafana assets.
- **Isolated Optional Recipes (`recipes/` → `megarl-recipes`)** — all 10 dLLM RL algorithms (`agrpo`, `continuous`, `dopsd`, `gdsd`, `justgrpo`, `process`, `purl`, `remarl`, `t3d`, `tips`), continuous flow RL (`megarl_recipes.flow`), and domain RL environments (`cua_env`, `embodied_env`, `locomotion`) live in the optional [`recipes/`](recipes/README.md) package (`megarl_recipes.{dllm,flow,rl_envs}`), strictly isolated from core `src/megarl/`.

---

## Architecture

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./docs/images/architecture/megarl-arch-en-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="./docs/images/architecture/megarl-arch-en-light.png">
    <img src="./docs/images/architecture/megarl-arch-en-light.png" alt="megaRL OrchestrationRuntime Architecture" width="100%">
  </picture>
</p>

---

## Quick Start

### 1. Install

```bash
python -m pip install -e ".[test]" \
  --extra-index-url https://download.tensorplay.cn/simple
```

Optional extras:

```bash
python -m pip install -e ".[rollout]"     # embedded MegaInfer rollout
python -m pip install -e "./recipes"      # optional dLLM / flow / RL env recipes
python -m pip install -e ".[env]"         # OpenEnv + MCP + E2B/AgentENV
python -m pip install -e ".[otel]"        # OTLP metrics & traces
```

Build the Rust gateway and reward router binaries:

```bash
cargo build --manifest-path rust/Cargo.toml -p megarl-rs --bin megarl-gateway -j 4
cargo build --manifest-path rust/Cargo.toml -p megarl-reward-service --bin megarl-reward-router -j 4
```

### 2. Verify

```bash
ruff check src tests
python -m pytest tests -q
cargo test --manifest-path rust/Cargo.toml --workspace --exclude megarl-rs -j 4
```

### 3. Unified `WeightDeltaStream` (`MGWS` v1) & Async Loop

```python
import asyncio
from megarl import AsyncController, AsyncControllerConfig, Prompt, WeightDeltaStream

config = AsyncControllerConfig(max_offpolicy_tokens=4, group_size=8)
controller = AsyncController(
    config,
    rollout=my_rollout,
    reward_fn=my_reward_fn,
    trainer=my_trainer,
)
results = asyncio.run(controller.run([Prompt(1, [128000, 872])], steps=100))
```

---

## Repository Layout

| Path | Contents |
| --- | --- |
| `src/megarl/contracts.py`, `control.py` | MGRL v1 control frames & Rust-backed staleness/version/lease handles |
| `src/megarl/controller.py`, `async_controller.py` | Sync and async RL orchestration loops |
| `src/megarl/trainer.py`, `logprobs.py`, `losses/`, `distill_cache.py`, `distill_runner.py`, `distill.py`, `circuit_breaker.py` | `TensorPlayTrainer` (reusing `megaTrain.StepExecutor` & `megatrain.alignment`), chunked Top-K extraction & sharded `safetensors` cache, Skew-JSD OPD losses, declarative `python -m megarl.distill` CLI & live circuit breakers |
| `src/megarl/weight_stream.py`, `weights.py`, `quant.py`, `gpu_sync.py`, `rdma.py`, `moe.py` | Canonical `WeightDeltaStream` (`MGWS` v1), sparse/quantized deltas, CUDA-IPC/NCCL/RDMA |
| `src/megarl/lifecycle.py`, `hostmem.py`, `dataplane.py` | `UnifiedRuntimeLifecycle` (`TokenRuntime` + `GraphRuntime`), Layer 0 `pinned_host_alloc` pool, SHM data plane |
| `src/megarl/rollout.py`, `trt_rollout.py`, `gateway.py`, `worker.py` | MegaInfer / TensorRT rollout adapters and shared Rust control-plane gateway client |
| `src/megarl/agent.py`, `session.py`, `bridge.py`, `env.py`, `tools.py` | `TokenSessionTree`, `AgentLoop`, `CoForkCoordinator`, `TokenSessionProxy`, `ACPClient`, OpenEnv/MCP/E2B |
| `src/megarl/reward.py`, `observability.py`, `search.py` | Reward pool, RL telemetry, and `tp_observability.search` delegation |
| `recipes/` (`megarl-recipes`) | Optional isolated package: `megarl_recipes.{dllm,flow,rl_envs}` + 17 test suites (never imported by `src/megarl/`) |
| `rust/crates/` | Thin RL crates (`protocol`, `control`, `registry`, `transport`, `gateway`, `reward`, `reward-service`, `optimizer`, `agent`) wired to `megaInfer/rust/control-plane` |

---

## Documentation

- [Contributing](CONTRIBUTING.md) · [Code of Conduct](CODE_OF_CONDUCT.md) · [Security](SECURITY.md) · [Changelog](CHANGELOG.md)
- [TensorPlay](https://github.com/bluemoon-o2/TensorPlay) · [tensorplay-observability](https://github.com/ohtensorplay/tensorplay-observability) · [MegaInfer](https://github.com/ohtensorplay/megainfer) · [megaTrain](https://github.com/ohtensorplay/megatrain) · [megaRL](https://github.com/ohtensorplay/megarl)

## License

Apache License 2.0.
