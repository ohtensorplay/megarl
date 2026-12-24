"""TensorRT-accelerated rollout actor with in-place weight refitting for megaRL.

Compiles a megaRL actor/policy forward function through ``tensorplay-tensorrt``
with CUDA Graph replay, optional ``fallback_backend="stax"`` mixed execution,
and ``refit=True`` so policy weights can be hot-swapped between RL training
iterations without rebuilding the TensorRT engine.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping

__all__ = ["TrtRolloutConfig", "TrtRolloutPolicy"]


@dataclass(frozen=True, slots=True)
class TrtRolloutConfig:
    precision: str = "fp16"
    cuda_graph: bool = True
    refit: bool = True
    timing_cache: bool = True
    fallback_backend: str = "stax"
    min_block_size: int = 1
    cache_dir: str | None = None
    dynamic_shapes: Mapping[
        str, tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]
    ] | None = None


class TrtRolloutPolicy:
    """Wrap a policy callable with ``tensorplay-tensorrt`` + refit + observability."""

    def __init__(
        self,
        policy_fn: Callable[..., Any],
        config: TrtRolloutConfig | None = None,
    ) -> None:
        import tensorplay as tp

        self.config = config or TrtRolloutConfig()
        options: dict[str, Any] = {
            "precision": self.config.precision,
            "cuda_graph": self.config.cuda_graph,
            "refit": self.config.refit,
            "timing_cache": self.config.timing_cache,
            "fallback_backend": self.config.fallback_backend,
            "min_block_size": self.config.min_block_size,
        }
        if self.config.cache_dir is not None:
            options["cache_dir"] = self.config.cache_dir
        if self.config.dynamic_shapes is not None:
            options["dynamic_shapes"] = dict(self.config.dynamic_shapes)
        self._compiled = tp.compile(policy_fn, backend="tensorrt", options=options)
        self._policy_fn = policy_fn

    def _primary_runner(self) -> Any | None:
        cache = getattr(self._compiled, "_tensorplay_cache", None)
        if not cache:
            cache = getattr(
                getattr(self._compiled, "_compiled", None), "_tensorplay_cache", {}
            )
        if not cache:
            return None
        return next(iter(cache.values()))

    def __call__(self, *args: Any) -> Any:
        return self._compiled(*args)

    def update_weights(self, named_weights: Mapping[str, Any]) -> bool:
        """Hot-update TensorRT engine weights in place via ``Runner.refit``."""

        runner = self._primary_runner()
        if runner is None or not hasattr(runner, "refit"):
            raise RuntimeError(
                "TensorRT rollout runner is not initialized yet; run one forward call first"
            )
        return bool(runner.refit(named_weights))

    def explain(self) -> dict[str, Any]:
        runner = self._primary_runner()
        if runner is None or not hasattr(runner, "explain"):
            return {"backend": "uninitialized"}
        return dict(runner.explain())

    def report_observability(
        self,
        *,
        service: str = "megarl-rollout",
        registry: Any = None,
    ) -> dict[str, Any]:
        """Emit TensorRT compile/runtime metrics to ``tp_observability``."""

        report = self.explain()
        try:
            from tp_observability.trt_metrics import (
                log_tensorrt_explain,
                record_tensorrt_explain,
            )

            record_tensorrt_explain(report, registry=registry, service=service)
            log_tensorrt_explain(report, service=service)
        except ImportError:
            pass
        return report
