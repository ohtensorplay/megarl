"""T3D, Tunyu Zhang et al., NeurIPS 2026 arXiv 2602.12262; code
https://github.com/Tyrion58/T3D; see package docstring for details."""

from __future__ import annotations

from megarl.async_controller import AsyncController
from megarl.controller import Controller
from megarl.dataplane import InProcessPayloadStore
from megarl_recipes.dllm import DLLMPayloadQueue, from_dllm_record
from .batching import make_t3d_packer
from .config import T3DConfig
from .types import T3DStore


class T3DController(Controller):
    """Synchronous controller for few-step trajectory self-distillation."""

    def __init__(self, *args, t3d_config: T3DConfig, store: T3DStore, **kwargs) -> None:
        controller_config = kwargs.get("config") or (args[0] if args else None)
        if getattr(controller_config, "dpo", False):
            raise ValueError("DPO is not supported for T3D controllers")
        kwargs.setdefault("sample_builder", from_dllm_record)
        kwargs.setdefault("batch_packer", make_t3d_packer(t3d_config, store))
        super().__init__(*args, **kwargs)


class AsyncT3DController(AsyncController):
    """Asynchronous controller with a handle-preserving payload queue."""

    def __init__(self, *args, t3d_config: T3DConfig, store: T3DStore, **kwargs) -> None:
        config = kwargs.get("config") or (args[0] if args else None)
        if getattr(config, "dpo", False):
            raise ValueError("DPO is not supported for T3D controllers")
        kwargs.setdefault("sample_builder", from_dllm_record)
        kwargs.setdefault("batch_packer", make_t3d_packer(t3d_config, store))
        kwargs.setdefault(
            "queue",
            DLLMPayloadQueue(
                InProcessPayloadStore(),
                ttl_secs=float(getattr(config, "lease_ttl_secs", 300.0)),
            ),
        )
        super().__init__(*args, **kwargs)
