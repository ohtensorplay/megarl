# megarl-recipes

Optional Layer 3 domain and research RL recipes packaged alongside `megaRL`, strictly isolated from core `src/megarl/` (core `megarl` never imports `megarl_recipes`).

## Packages

- **`megarl_recipes.dllm`** — All 10 diffusion LM RL algorithm packages (`agrpo`, `continuous`, `dopsd`, `gdsd`, `justgrpo`, `process`, `purl`, `remarl`, `t3d`, `tips`), trajectory recorders, masked/block diffusion GRPO/wd1 estimators, and sync/async controllers.
- **`megarl_recipes.flow`** — Modality-agnostic continuous flow-matching RL adapters (`ActionFlowGenerator`, `make_action_flow_step_fn`, `DeterministicRolloutCollector`, `chunked_distill_backward`, `trajectory_distill_loss`, plus Flow-GRPO / DiffNFT re-exports).
- **`megarl_recipes.rl_envs`** — Domain-specific RL environment harnesses:
  - `cua_env`: desktop/browser CUA RL harness and Behavior Best-of-N selector
  - `embodied_env`: SimRPC, WorldModel, RUA harness, and HIL correction buffer
  - `locomotion`: 50–500 Hz vectorized control env, POSIX SHM VecEnv, PPO trainer, and student-teacher distillation

## Install & Test

```bash
pip install --no-build-isolation --no-deps -e /path/to/megaRL/recipes
pytest -q tests
```
