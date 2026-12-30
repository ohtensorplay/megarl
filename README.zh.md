<div align="center">
  <img src="brand/assets/github-banner-1280x320.png" alt="megaRL — Learning in motion. TensorPlay Mega 强化学习编排运行时" width="1000">

  <p><strong><a href="https://www.tensorplay.cn/zh-CN/">TensorPlay Mega</a> 生态的强化学习后训练编排运行时（<code>OrchestrationRuntime</code>）。</strong><br><sub>轻装上阵，直抵前沿。</sub></p>

<p>
  <a href="https://www.tensorplay.cn/zh-CN/projects/megarl">官网</a> ·
  <a href="https://www.tensorplay.cn/docs/">文档</a> ·
  <a href="https://mega.tensorplay.cn/">MegaHub</a> ·
  <a href="#关于">关于</a> ·
  <a href="#生态分层">生态分层</a> ·
  <a href="#核心特性">核心特性</a> ·
  <a href="#架构">架构</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="#仓库结构">仓库结构</a> ·
  <a href="./CONTRIBUTING.md">参与贡献</a>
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

## 关于

**megaRL** 是 TensorPlay Mega 生态的 Layer 1 强化学习编排运行时（`OrchestrationRuntime`）。它默认异步运行 RL 闭环，以逐 token 策略版本、陈旧度预算准入、带外数据面和统一增量权重流为核心，同时复用 [`MegaInfer`](https://github.com/ohtensorplay/megainfer) 的共享 Rust 控制面（`rust/control-plane/`）、将通用训练步委托给 [`megaTrain`](https://github.com/ohtensorplay/megatrain) 的规范 `StepExecutor`，并将领域算法与环境（全部 10 个 dLLM 论文子包、连续流 RL、CUA/具身/足式控制环境）隔离在可选独立子包 `recipes/`（`megarl-recipes`）中。

> 环境要求：Linux · Python ≥ 3.12 · 稳定 Rust 工具链。零外部深度学习框架依赖；单元测试可在 CPU 上完整运行。

---

## 生态分层

| 层级 | 仓库 | 职责 |
| --- | --- | --- |
| **Layer 0** | [TensorPlay](https://github.com/bluemoon-o2/TensorPlay) | 核心张量运行时、`tensorplay.ops.mega`（含 `pinned_host_alloc` 等 13 个规范算子）、`tp.accelerator.Graph()`、`SlabPagedCache`/VMM、Stax 编译器、进程内 `tensorplay.serve.GraphRuntime` |
| **Plane 0.5** | `MegaInfer/rust/control-plane/` + [tensorplay-observability](https://github.com/ohtensorplay/tensorplay-observability) | 共享 Rust 网关、鉴权、路由、准入、租约、MGLM/MGRL 帧编解码 + 跨语言指标/日志与 `tp_observability.search` 证据锁 |
| **Layer 1 (`OrchestrationRuntime`)** | **megaRL（本仓库 `src/megarl/`）** | 同步/异步 RL 控制器、逐 token 版本化、`WeightDeltaStream`（`MGWS` v1）、`UnifiedRuntimeLifecycle`、策略损失族、奖励路由、Agentic `TokenSessionTree` 与 Co-Fork |
| **Layer 1 (`TrainRuntime` / `TokenRuntime`)** | [megaTrain](https://github.com/ohtensorplay/megatrain) · [MegaInfer](https://github.com/ohtensorplay/megainfer) | 规范 `StepExecutor`、`ParallelPlan`、核心 DCP 检查点、对齐损失；连续批处理 KV Rollout 引擎 |
| **Layer 2 (`mega-model`)** | `megaTrain/packages/mega-model/` | 独立纯标准库契约 `mega_spec` + 通用模块化 `mega_models`（零运行时依赖） |
| **Layer 3 (`recipes/`)** | `megaRL/recipes/`（`megarl-recipes`）· `MegaInfer/recipes/`（`megainfer-recipes`） | 可选领域配方包：全部 10 个 dLLM RL 算法（`megarl_recipes.dllm`）、连续流 RL（`megarl_recipes.flow`）与 CUA / 具身 / 足式控制 RL 环境（`megarl_recipes.rl_envs`），`src/megarl/` 永不反向导入 |

---

## 核心特性

- **统一训练执行器（复用 `megaTrain.StepExecutor`）**：`TensorPlayTrainer` 直接调用 `megaTrain` 的规范 `StepExecutor` 完成 AMP/autocast、microbatch `no_sync` 累积、`GradScaler`、梯度裁剪、EMA，并直接复用 `megatrain.alignment`（DPO）与 `megatrain.batch`（变长打包），彻底消除重复训练循环。
- **共享 Rust 控制面（`megaInfer/rust/control-plane/`）**：`rust/crates/{control,registry,transport,protocol,gateway,reward-service}` 统一复用 `megaInfer/rust/control-plane/` 中 `mega-cp-*` crate 的准入控制、单调模型版本注册表、租约/RDMA 分片映射、常量时间 SHA-256 Bearer 鉴权、Prometheus 渲染与可选 `/v1/vision/infer` + `/v1/graph/*` 路由。
- **唯一规范权重同步流（`WeightDeltaStream`，`MGWS` v1）**：`src/megarl/weight_stream.py` 将全量/增量张量快照（`tensor`）、稀疏字节差量（`delta`）、FP8/NVFP4 量化专家差量（`quant_delta`）与零拷贝设备句柄（`gpu_handle`）统一到单一带 SHA-256 校验的版本化二进制流协议。
- **跨运行时统一生命周期（`UnifiedRuntimeLifecycle`）**：以单调 epoch 协调 `TokenRuntime`（`MegaInfer`）与 `GraphRuntime`（`tensorplay.serve`）的 `pause`/`drain`/`sleep`/`wake`，支持共置多模态 RL 的原子显存释放与恢复。
- **零外部依赖锁页主机内存（`tensorplay.ops.mega.pinned_host_alloc`）**：`src/megarl/hostmem.py` 直接调用 TensorPlay Layer 0 锁页主机内存池，零第三方框架依赖。
- **逐 Token 版本化与陈旧度准入**：每个采样 token 携带 `(policy_version, processed_logprob, sampling_params)`，在单一 `max_staleness` 容量预算下支持部分 rollout 与并发权重更新。
- **完整策略损失族、稠密 Top-K Skew-JSD OPD 与声明式蒸馏 CLI**：`policy_loss` 覆盖 GRPO、BNPO、Dr.GRPO、DAPO、GSPO、PPO（GAE + value clip）、CISPO、SAPO、LUSPO、VESPO、reverse-KL / OPD，内置 O(1) 显存分块 Top-K 提取（`token_topk_logprobs_with_head`）、可续跑分片 `safetensors` Top-K 缓存（`distill_cache.py`）、可微广义 Skew-JSD 蒸馏（`topk_skew_jsd_loss_with_head`，支持 `beta ∈ [0, 1]`、逐 token `token_opd_weights` 与混合 `is_off_policy`）、纯 JSON 声明式蒸馏/OPD/DARE-TIES CLI（`python -m megarl.distill --recipe <recipe.json> --phase <phase>`）与实时可观测熔断引擎（`circuit_breaker.py`，标准退出码 `42–46`），配套 k1/k2/k3/low-var KL 估计器与训练/推理 logprob 偏差校正（`corrections.py`）。
- **Agentic RL 与开源环境协议**：`TokenSessionTree`、`AgentLoop`、`CoForkCoordinator`、`TokenSessionProxy`（Token-First / OpenAI / Anthropic）、`ACPClient`，以及解耦的 `OpenEnvBackend`、`MCPEnvBackend` 与 `E2BSandboxBackend`（E2B / AgentENV）。
- **统一可观测性与离线证据搜索**：`observability.py` 与 `search.py` 委托给 Plane 0.5 `tensorplay-observability`（`tp_observability.search.EvidenceSearch`、`seal_evidence_lock`、`load_locked_entry`），提供 Prometheus `/metrics` 与开箱 Grafana 资产。
- **领域算法与环境隔离至可选子包 `recipes/`（`megarl-recipes`）**：10 个 dLLM 论文子包、连续流 RL（`megarl_recipes.flow`）与 CUA / 具身 / 足式控制 RL 环境完整保留在可选独立子包 [`recipes/`](recipes/README.md)（`megarl_recipes.{dllm,flow,rl_envs}`），核心 `src/megarl/` 永不依赖配方包。

---

## 架构

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./docs/images/architecture/megarl-arch-zh-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="./docs/images/architecture/megarl-arch-zh-light.png">
    <img src="./docs/images/architecture/megarl-arch-zh-light.png" alt="megaRL 编排运行时架构" width="100%">
  </picture>
</p>

---

## 快速开始

```bash
python -m pip install -e ".[test]" \
  --extra-index-url https://download.tensorplay.cn/simple

# 构建 Rust 网关与奖励路由二进制
cargo build --manifest-path rust/Cargo.toml -p megarl-rs --bin megarl-gateway -j 4
cargo build --manifest-path rust/Cargo.toml -p megarl-reward-service --bin megarl-reward-router -j 4

# 验证
ruff check src tests
python -m pytest tests -q
cargo test --manifest-path rust/Cargo.toml --workspace --exclude megarl-rs -j 4
```

---

## 仓库结构

| 路径 | 内容 |
| --- | --- |
| `src/megarl/contracts.py`、`control.py` | MGRL v1 控制帧与 Rust 陈旧度/版本/租约句柄 |
| `src/megarl/controller.py`、`async_controller.py` | 同步与异步 RL 编排循环 |
| `src/megarl/trainer.py`、`logprobs.py`、`losses/`、`distill_cache.py`、`distill_runner.py`、`distill.py`、`circuit_breaker.py` | `TensorPlayTrainer`（复用 `megaTrain.StepExecutor` 与 `megatrain.alignment`）、分块 Top-K 提取与分片 `safetensors` 缓存、Skew-JSD OPD 损失族、声明式 `python -m megarl.distill` CLI 与实时熔断 |
| `src/megarl/weight_stream.py`、`weights.py`、`quant.py`、`gpu_sync.py`、`rdma.py`、`moe.py` | 统一 `WeightDeltaStream`（`MGWS` v1）、稀疏/量化增量与 CUDA-IPC/NCCL/RDMA 同步 |
| `src/megarl/lifecycle.py`、`hostmem.py`、`dataplane.py` | `UnifiedRuntimeLifecycle`（`TokenRuntime` + `GraphRuntime`）、Layer 0 `pinned_host_alloc` 内存池与 SHM 数据面 |
| `src/megarl/rollout.py`、`trt_rollout.py`、`gateway.py`、`worker.py` | MegaInfer / TensorRT Rollout 适配器与共享 Rust 控制面网关客户端 |
| `src/megarl/agent.py`、`session.py`、`bridge.py`、`env.py`、`tools.py` | `TokenSessionTree`、`AgentLoop`、`CoForkCoordinator`、`TokenSessionProxy`、`ACPClient` 与 OpenEnv/MCP/E2B 后端 |
| `src/megarl/reward.py`、`observability.py`、`search.py` | 奖励池、RL 遥测与 `tp_observability.search` 离线搜索委托 |
| `recipes/`（`megarl-recipes`） | 可选独立子包：`megarl_recipes.{dllm,flow,rl_envs}` 及 17 个测试套件（核心 `src/megarl/` 零依赖） |
| `rust/crates/` | 依赖 `megaInfer/rust/control-plane/` 的精简 Rust 控制面子 crate |

## 生态链接

- [参与贡献](CONTRIBUTING.md) · [行为准则](CODE_OF_CONDUCT.md) · [安全策略](SECURITY.md) · [更新日志](CHANGELOG.md)
- [TensorPlay](https://github.com/bluemoon-o2/TensorPlay) · [tensorplay-observability](https://github.com/ohtensorplay/tensorplay-observability) · [MegaInfer](https://github.com/ohtensorplay/megainfer) · [megaTrain](https://github.com/ohtensorplay/megatrain) · [megaRL](https://github.com/ohtensorplay/megarl)

## 许可

Apache License 2.0。
