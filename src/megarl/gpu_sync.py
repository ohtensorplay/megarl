# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""GPU-direct weight synchronization for megaRL (CUDA-IPC & NCCL broadcast).

Eliminates CPU host staging (`parameter.to("cpu")` -> Python `bytes` -> POSIX
SHM) when trainer and rollout workers live on GPUs:

* :class:`CudaIpcWeightSync`: same-node, cross-process zero-CPU-copy transfer
  backed by TensorPlay's native ``UntypedStorage._share_cuda_()`` /
  ``UntypedStorage._new_shared_cuda()``.  Only tiny JSON descriptors travel
  over the control channel; rollout workers read trainer VRAM directly and
  copy in-place into CUDA-Graph-safe weight addresses.
* :class:`NcclWeightSync`: multi-GPU / multi-node GPU-direct broadcast over a
  ``tensorplay.distributed`` NCCL process group, coalescing tensors by dtype
  into fixed-size GPU buckets to amortize collective launch overhead.
"""

from __future__ import annotations

import dataclasses
import time
from collections.abc import Mapping
from typing import Any

import tensorplay as tp

_DTYPE_NAME_TO_TP: dict[str, Any] = {
    "float32": tp.float32,
    "float16": tp.float16,
    "bfloat16": tp.bfloat16,
    "float64": tp.float64,
    "int8": tp.int8,
    "uint8": tp.uint8,
    "int32": tp.int32,
    "int64": tp.int64,
    "bool": tp.bool,
}


def _dtype_to_str(dtype: Any) -> str:
    raw = str(dtype).split(".")[-1].lower()
    if raw in _DTYPE_NAME_TO_TP:
        return raw
    aliases = {
        "float": "float32",
        "half": "float16",
        "double": "float64",
        "long": "int64",
        "int": "int32",
        "byte": "uint8",
        "char": "int8",
    }
    if raw in aliases:
        return aliases[raw]
    raise ValueError(f"unsupported GPU weight sync dtype: {dtype!r}")


def _str_to_dtype(name: str) -> Any:
    key = name.strip().lower()
    if key not in _DTYPE_NAME_TO_TP:
        raise ValueError(f"unsupported GPU weight sync dtype name: {name!r}")
    return _DTYPE_NAME_TO_TP[key]


def _cuda_device_index(device: Any) -> int:
    idx = getattr(device, "index", None)
    if idx is not None and int(idx) >= 0:
        return int(idx)
    return int(tp.cuda.current_device())


def _extract_live_named_tensors(trainer_or_model: Any) -> dict[str, tp.Tensor]:
    model = getattr(trainer_or_model, "policy", None)
    if model is None:
        model = getattr(trainer_or_model, "model", trainer_or_model)
    hf_named = getattr(model, "hf_named_tensors", None)
    if callable(hf_named):
        return {str(k): v.detach() for k, v in hf_named().items()}
    named_params = getattr(model, "named_parameters", None)
    if callable(named_params):
        return {str(k): p.detach() for k, p in named_params()}
    state_dict = getattr(model, "state_dict", None)
    if callable(state_dict):
        return {str(k): v.detach() for k, v in state_dict().items()}
    if isinstance(model, Mapping):
        return {str(k): v.detach() for k, v in model.items()}
    raise TypeError(
        "trainer_or_model must expose hf_named_tensors(), named_parameters(), or state_dict()"
    )


@dataclasses.dataclass(frozen=True, slots=True)
class CudaIpcHandle:
    """Serializable GPU-memory handle for one contiguous CUDA tensor."""

    name: str
    device_index: int
    ipc_token: str
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    storage_offset: int
    dtype: str
    nbytes: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "device_index": self.device_index,
            "ipc_token": self.ipc_token,
            "shape": list(self.shape),
            "stride": list(self.stride),
            "storage_offset": self.storage_offset,
            "dtype": self.dtype,
            "nbytes": self.nbytes,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CudaIpcHandle:
        return cls(
            name=str(data["name"]),
            device_index=int(data["device_index"]),
            ipc_token=str(data["ipc_token"]),
            shape=tuple(int(d) for d in data["shape"]),
            stride=tuple(int(s) for s in data["stride"]),
            storage_offset=int(data.get("storage_offset", 0)),
            dtype=str(data["dtype"]),
            nbytes=int(data["nbytes"]),
        )


@dataclasses.dataclass(frozen=True, slots=True)
class CudaIpcPayload:
    """Batch of CUDA-IPC tensor handles for one atomic weight version."""

    version: int
    handles: tuple[CudaIpcHandle, ...]
    partial: bool = False
    digest: str | None = None

    @property
    def total_bytes(self) -> int:
        return sum(h.nbytes for h in self.handles)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "partial": self.partial,
            "digest": self.digest,
            "handles": [h.to_dict() for h in self.handles],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CudaIpcPayload:
        return cls(
            version=int(data["version"]),
            partial=bool(data.get("partial", False)),
            digest=data.get("digest"),
            handles=tuple(CudaIpcHandle.from_dict(h) for h in data["handles"]),
        )


def export_cuda_ipc_handles(
    named_tensors: Mapping[str, tp.Tensor],
    *,
    version: int,
    partial: bool = False,
    digest: str | None = None,
) -> tuple[CudaIpcPayload, list[tp.Tensor]]:
    """Export CUDA tensors as zero-CPU-copy IPC handles.

    Returns ``(payload, keep_alive_refs)``.  The caller must hold
    ``keep_alive_refs`` until the remote consumer finishes copying out of the
    shared GPU buffers.
    """
    if not tp.cuda.is_available():
        raise RuntimeError("CUDA is required to export CUDA-IPC handles")

    handles: list[CudaIpcHandle] = []
    keep_alive: list[tp.Tensor] = []
    for name in sorted(named_tensors):
        tensor = named_tensors[name].detach()
        if tensor.device.type != "cuda":
            raise ValueError(
                f"CUDA-IPC handle export requires CUDA tensors; {name!r} is on {tensor.device}"
            )
        # Ensure contiguous standalone storage so offset/stride stay minimal.
        if not tensor.is_contiguous():
            tensor = tensor.contiguous()
        keep_alive.append(tensor)
        token = tensor.untyped_storage()._share_cuda_()
        dev_idx = _cuda_device_index(tensor.device)
        handles.append(
            CudaIpcHandle(
                name=name,
                device_index=dev_idx,
                ipc_token=str(token),
                shape=tuple(int(d) for d in tensor.shape),
                stride=tuple(int(s) for s in tensor.stride()),
                storage_offset=int(tensor.storage_offset()),
                dtype=_dtype_to_str(tensor.dtype),
                nbytes=int(tensor.numel()) * int(tensor.element_size()),
            )
        )
    # Guarantee producer writes are visible to any consumer opening the handles.
    tp.cuda.synchronize()
    return (
        CudaIpcPayload(
            version=version,
            handles=tuple(handles),
            partial=partial,
            digest=digest,
        ),
        keep_alive,
    )


def open_cuda_ipc_tensors(payload: CudaIpcPayload) -> dict[str, tp.Tensor]:
    """Open a :class:`CudaIpcPayload` into zero-copy GPU tensor views."""
    if not tp.cuda.is_available():
        raise RuntimeError("CUDA is required to open CUDA-IPC handles")
    opened: dict[str, tp.Tensor] = {}
    for h in payload.handles:
        storage = tp.UntypedStorage._new_shared_cuda(h.device_index, h.ipc_token)
        dtype = _str_to_dtype(h.dtype)
        view = tp.empty((0,), dtype=dtype, device=f"cuda:{h.device_index}")
        view.set_(storage, h.storage_offset, list(h.shape), list(h.stride))
        opened[h.name] = view
    return opened


class CudaIpcWeightSync:
    """Zero-CPU-staging GPU-direct weight sync via CUDA-IPC (same-node).

    When the rollout exposes ``update_weights_from_cuda_ipc(payload)``, weights
    transfer across processes directly from trainer VRAM to rollout VRAM with
    zero host serialization.  For colocated rollouts exposing only
    ``update_weights_from_tensors(...)``, it passes live GPU tensor views
    directly without copying through CPU.
    """

    def __init__(
        self,
        *,
        compute_digest: bool = False,
        abort_inflight: bool = False,
        collect_ipc: bool = True,
    ) -> None:
        self.compute_digest = compute_digest
        self.abort_inflight = abort_inflight
        self.collect_ipc = collect_ipc
        self.last_version: int = -1
        self.last_sync_ms: float = 0.0

    def sync(
        self,
        rollout: Any,
        trainer_or_model: Any,
        version: int,
        *,
        partial: bool = False,
        names: tuple[str, ...] | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        live = _extract_live_named_tensors(trainer_or_model)
        if names is not None:
            selected = {k: live[k] for k in names if k in live}
            partial = partial or (len(selected) < len(live))
        else:
            selected = live

        if self.abort_inflight:
            abort = getattr(rollout, "abort_inflight", None)
            if callable(abort):
                abort()

        ipc_hook = getattr(rollout, "update_weights_from_cuda_ipc", None)
        if callable(ipc_hook):
            payload, keep_alive = export_cuda_ipc_handles(
                selected, version=version, partial=partial
            )
            try:
                result = ipc_hook(payload, compute_digest=self.compute_digest)
            finally:
                keep_alive.clear()
                if self.collect_ipc and hasattr(tp.cuda, "ipc_collect"):
                    tp.cuda.ipc_collect()
            total_bytes = payload.total_bytes
            transport = "cuda_ipc"
        else:
            update = getattr(rollout, "update_weights_from_tensors", None)
            if not callable(update):
                raise TypeError(
                    "rollout must expose update_weights_from_cuda_ipc or "
                    "update_weights_from_tensors"
                )
            if tp.cuda.is_available():
                tp.cuda.synchronize()
            result = update(
                selected,
                partial=partial,
                compute_digest=self.compute_digest,
            )
            total_bytes = sum(
                int(t.numel()) * int(t.element_size()) for t in selected.values()
            )
            transport = "cuda_direct_inproc"

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.last_version = version
        self.last_sync_ms = elapsed_ms
        out = dict(result) if isinstance(result, Mapping) else {"ok": True}
        out.update(
            {
                "version": version,
                "transport": transport,
                "partial": partial,
                "changed_tensors": len(selected),
                "changed_bytes": total_bytes,
                "sync_ms": elapsed_ms,
            }
        )
        return out


def broadcast_named_tensors(
    named_tensors: Mapping[str, tp.Tensor],
    *,
    src_rank: int = 0,
    group: Any = None,
    bucket_bytes: int = 64 * 1024 * 1024,
) -> dict[str, Any]:
    """Coalesced GPU-direct NCCL broadcast of ``named_tensors`` in place.

    Tensors are sorted by canonical name, grouped by dtype, packed into
    contiguous GPU buckets up to ``bucket_bytes``, broadcast via
    ``tensorplay.distributed.broadcast``, and unpacked back into the caller's
    tensors in place (preserving ``data_ptr()`` for CUDA Graphs).
    """
    import tensorplay.distributed as dist

    if not hasattr(dist, "is_initialized") or not dist.is_initialized():
        raise RuntimeError(
            "broadcast_named_tensors requires an initialized tensorplay.distributed group"
        )
    if bucket_bytes <= 0:
        raise ValueError("bucket_bytes must be positive")

    t0 = time.perf_counter()
    rank = dist.get_rank(group)
    is_src = rank == src_rank
    by_dtype: dict[str, list[tuple[str, tp.Tensor]]] = {}
    for name in sorted(named_tensors):
        tensor = named_tensors[name].detach()
        by_dtype.setdefault(_dtype_to_str(tensor.dtype), []).append((name, tensor))

    total_bytes = 0
    buckets_sent = 0
    for dtype_name in sorted(by_dtype):
        items = by_dtype[dtype_name]
        dtype = _str_to_dtype(dtype_name)
        elem_size = int(items[0][1].element_size())
        device = items[0][1].device
        max_elems = max(1, bucket_bytes // max(elem_size, 1))

        idx = 0
        while idx < len(items):
            batch: list[tuple[str, tp.Tensor, int]] = []
            used_elems = 0
            while idx < len(items):
                name, tensor = items[idx]
                numel = int(tensor.numel())
                if batch and used_elems + numel > max_elems:
                    break
                batch.append((name, tensor, numel))
                used_elems += numel
                idx += 1

            bucket = tp.empty((used_elems,), dtype=dtype, device=device)
            if is_src:
                offset = 0
                for _, tensor, numel in batch:
                    bucket[offset : offset + numel].copy_(tensor.reshape(-1))
                    offset += numel
            dist.broadcast(bucket, src=src_rank, group=group)
            if not is_src:
                offset = 0
                for _, tensor, numel in batch:
                    tensor.reshape(-1).copy_(bucket[offset : offset + numel])
                    offset += numel
            total_bytes += used_elems * elem_size
            buckets_sent += 1

    return {
        "ok": True,
        "transport": "nccl_broadcast",
        "src_rank": src_rank,
        "buckets": buckets_sent,
        "changed_tensors": len(named_tensors),
        "changed_bytes": total_bytes,
        "sync_ms": (time.perf_counter() - t0) * 1000.0,
    }


class NcclWeightSync:
    """Multi-GPU / multi-node GPU-direct weight sync over an NCCL group.

    On ``src_rank`` (trainer rank 0), packs live GPU weights into coalesced
    buckets and calls ``dist.broadcast``.  On receiver ranks (rollout workers),
    receives directly into GPU staging tensors and applies them in place via
    ``rollout.update_weights_from_tensors(..., compute_digest=...)``.
    """

    def __init__(
        self,
        *,
        group: Any = None,
        src_rank: int = 0,
        bucket_mb: float = 64.0,
        compute_digest: bool = False,
        abort_inflight: bool = False,
    ) -> None:
        self.group = group
        self.src_rank = int(src_rank)
        self.bucket_bytes = max(1, int(bucket_mb * 1024 * 1024))
        self.compute_digest = compute_digest
        self.abort_inflight = abort_inflight

    def sync(
        self,
        rollout: Any,
        trainer_or_model: Any,
        version: int,
    ) -> dict[str, Any]:
        import tensorplay.distributed as dist

        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError(
                "NcclWeightSync requires an initialized tensorplay.distributed process group"
            )
        if self.abort_inflight and rollout is not None:
            abort = getattr(rollout, "abort_inflight", None)
            if callable(abort):
                abort()

        rank = dist.get_rank(self.group)
        if rank == self.src_rank:
            named = _extract_live_named_tensors(trainer_or_model)
        else:
            named = _extract_live_named_tensors(trainer_or_model)

        stats = broadcast_named_tensors(
            named,
            src_rank=self.src_rank,
            group=self.group,
            bucket_bytes=self.bucket_bytes,
        )
        if rollout is not None:
            update = getattr(rollout, "update_weights_from_tensors", None)
            if callable(update):
                res = update(named, partial=False, compute_digest=self.compute_digest)
                if isinstance(res, Mapping):
                    stats.update(res)
        stats["version"] = version
        return stats


def _sync_device_for_tensor(tensor: tp.Tensor) -> None:
    dev_type = tensor.device.type
    if dev_type == "cuda" and tp.cuda.is_available():
        tp.cuda.synchronize()
    else:
        sync_fn = getattr(tp.accelerator, "synchronize", None)
        if callable(sync_fn) and dev_type != "cpu":
            try:
                sync_fn()
            except Exception:
                pass


class DeviceTensorCache:
    """Backend-agnostic Device-resident shared tensor cache for RL train/rollout handoff.

    Eliminates Ray/host serialization overhead during frequent RL train <->
    rollout transitions (similar in spirit to CANN's TensorCache, but native
    to TensorPlay with zero Ray dependency and portable across CUDA, Ascend
    NPU, DCU, MetaX, MPS, and CPU).

    Buffers are allocated once on the accelerator and updated in-place so
    their ``data_ptr()`` stays invariant across policy versions (Graph-safe).
    """

    def __init__(self, *, synchronize_on_publish: bool = True) -> None:
        self.synchronize_on_publish = bool(synchronize_on_publish)
        self._buffers: dict[str, tp.Tensor] = {}
        self._generations: dict[str, int] = {}
        self.version: int = -1
        self.reused_copies: int = 0
        self.allocations: int = 0
        self.last_publish_ms: float = 0.0

    @property
    def total_bytes(self) -> int:
        return sum(int(t.numel()) * int(t.element_size()) for t in self._buffers.values())

    def keys(self) -> tuple[str, ...]:
        return tuple(sorted(self._buffers))

    def get(self, name: str) -> tp.Tensor | None:
        return self._buffers.get(name)

    def publish(
        self,
        trainer_or_tensors: Any,
        *,
        version: int,
        partial: bool = False,
        names: tuple[str, ...] | None = None,
    ) -> dict[str, Any]:
        """Copy live policy tensors in-place into the persistent Device cache."""
        t0 = time.perf_counter()
        live = (
            {str(k): v.detach() for k, v in trainer_or_tensors.items()}
            if isinstance(trainer_or_tensors, Mapping)
            else _extract_live_named_tensors(trainer_or_tensors)
        )
        if names is not None:
            selected = {k: live[k] for k in names if k in live}
            partial = partial or (len(selected) < len(live))
        else:
            selected = live

        changed_bytes = 0
        anchor: tp.Tensor | None = None
        for name in sorted(selected):
            src = selected[name]
            if not src.is_contiguous():
                src = src.contiguous()
            anchor = src
            dst = self._buffers.get(name)
            if (
                dst is not None
                and tuple(dst.shape) == tuple(src.shape)
                and dst.dtype == src.dtype
                and dst.device == src.device
            ):
                dst.copy_(src)
                self.reused_copies += 1
            else:
                self._buffers[name] = src.clone()
                self.allocations += 1
            self._generations[name] = int(version)
            changed_bytes += int(src.numel()) * int(src.element_size())

        if self.synchronize_on_publish and anchor is not None:
            _sync_device_for_tensor(anchor)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.version = int(version)
        self.last_publish_ms = elapsed_ms
        return {
            "ok": True,
            "transport": "device_tensor_cache",
            "version": int(version),
            "partial": bool(partial),
            "changed_tensors": len(selected),
            "changed_bytes": changed_bytes,
            "cached_bytes": self.total_bytes,
            "reused_copies": self.reused_copies,
            "allocations": self.allocations,
            "sync_ms": elapsed_ms,
        }

    def apply_to(
        self,
        rollout_or_targets: Any,
        *,
        partial: bool = False,
        names: tuple[str, ...] | None = None,
        compute_digest: bool = False,
    ) -> dict[str, Any]:
        """Deliver cached Device tensor views directly into a rollout engine or tensor map."""
        t0 = time.perf_counter()
        if names is not None:
            view = {k: self._buffers[k] for k in names if k in self._buffers}
            partial = partial or (len(view) < len(self._buffers))
        else:
            view = dict(self._buffers)

        if isinstance(rollout_or_targets, Mapping):
            copied = 0
            for k, src in view.items():
                if k in rollout_or_targets:
                    rollout_or_targets[k].detach().copy_(src)
                    copied += 1
            out: dict[str, Any] = {"ok": True, "applied_tensors": copied}
        else:
            update = getattr(rollout_or_targets, "update_weights_from_tensors", None)
            if not callable(update):
                raise TypeError(
                    "rollout_or_targets must be a tensor mapping or expose update_weights_from_tensors"
                )
            res = update(view, partial=partial, compute_digest=compute_digest)
            out = dict(res) if isinstance(res, Mapping) else {"ok": True}

        out.update(
            {
                "version": self.version,
                "transport": "device_tensor_cache",
                "partial": bool(partial),
                "apply_ms": (time.perf_counter() - t0) * 1000.0,
            }
        )
        return out

    def evict(self, names: tuple[str, ...] | None = None) -> int:
        if names is None:
            n = len(self._buffers)
            self._buffers.clear()
            self._generations.clear()
            return n
        removed = 0
        for name in names:
            if name in self._buffers:
                del self._buffers[name]
                self._generations.pop(name, None)
                removed += 1
        return removed

    def stats(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "tensors": len(self._buffers),
            "cached_bytes": self.total_bytes,
            "reused_copies": self.reused_copies,
            "allocations": self.allocations,
            "last_publish_ms": self.last_publish_ms,
        }


def sync_expert_weights_alltoallv(
    local_experts: tp.Tensor,
    *,
    num_experts: int,
    src_ep_size: int,
    dst_ep_size: int,
    rank: int,
    world_size: int | None = None,
    group: Any = None,
    all_to_all_single_fn: Any = None,
) -> tp.Tensor:
    """Directed zero-redundancy ``AlltoAllV`` expert parameter transfer across EP ranks.

    Moves only the intersecting expert slices between trainer EP (``src_ep_size``)
    and rollout EP (``dst_ep_size``), avoiding full-expert ``AllGather`` memory
    spikes during RL train -> rollout weight switches.
    """
    from .moe import plan_ep_alltoallv_transfer

    ws = int(world_size) if world_size is not None else max(int(src_ep_size), int(dst_ep_size))
    if rank < 0 or rank >= ws:
        raise ValueError(f"rank {rank} out of range for world_size {ws}")
    transfers = plan_ep_alltoallv_transfer(num_experts, src_ep_size, dst_ep_size)
    tail_shape = tuple(int(d) for d in local_experts.shape[1:])
    dst_per = num_experts // dst_ep_size

    if ws == 1 and src_ep_size == 1 and dst_ep_size == 1:
        return local_experts.contiguous()

    send_splits = [0] * ws
    recv_splits = [0] * ws
    send_chunks: list[tp.Tensor] = []
    recv_slices = []

    for sl in transfers:
        if sl.src_rank == rank:
            send_splits[sl.dst_rank] += sl.count
            send_chunks.append(
                local_experts[sl.src_local_start : sl.src_local_start + sl.count].contiguous()
            )
        if sl.dst_rank == rank:
            recv_splits[sl.src_rank] += sl.count
            recv_slices.append(sl)

    send_buf = (
        tp.cat(send_chunks, dim=0).contiguous()
        if send_chunks
        else tp.empty((0,) + tail_shape, dtype=local_experts.dtype, device=local_experts.device)
    )
    total_recv = sum(recv_splits)
    recv_buf = tp.empty(
        (total_recv,) + tail_shape, dtype=local_experts.dtype, device=local_experts.device
    )

    if all_to_all_single_fn is not None:
        all_to_all_single_fn(
            recv_buf,
            send_buf,
            output_split_sizes=recv_splits,
            input_split_sizes=send_splits,
            group=group,
        )
    else:
        import tensorplay.distributed as dist

        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError(
                "sync_expert_weights_alltoallv requires an initialized tensorplay.distributed group "
                "or an explicit all_to_all_single_fn"
            )
        dist.all_to_all_single(
            recv_buf,
            send_buf,
            output_split_sizes=recv_splits,
            input_split_sizes=send_splits,
            group=group,
        )

    if total_recv == 0:
        return recv_buf

    # Place received slices in canonical dst_local order.
    ordered_dst = tp.empty(
        (dst_per,) + tail_shape, dtype=local_experts.dtype, device=local_experts.device
    )
    cursor = 0
    for src_r in range(ws):
        for sl in recv_slices:
            if sl.src_rank == src_r:
                ordered_dst[sl.dst_local_start : sl.dst_local_start + sl.count].copy_(
                    recv_buf[cursor : cursor + sl.count]
                )
                cursor += sl.count
    return ordered_dst


class EpAlltoAllVWeightSync:
    """Zero-redundancy EP-aware MoE weight synchronizer using directed ``AlltoAllV``."""

    def __init__(
        self,
        *,
        num_experts: int,
        src_ep_size: int,
        dst_ep_size: int,
        group: Any = None,
        all_to_all_single_fn: Any = None,
    ) -> None:
        self.num_experts = int(num_experts)
        self.src_ep_size = int(src_ep_size)
        self.dst_ep_size = int(dst_ep_size)
        self.group = group
        self.all_to_all_single_fn = all_to_all_single_fn

    def sync_tensor(
        self,
        local_experts: tp.Tensor,
        *,
        rank: int,
        world_size: int | None = None,
    ) -> tp.Tensor:
        return sync_expert_weights_alltoallv(
            local_experts,
            num_experts=self.num_experts,
            src_ep_size=self.src_ep_size,
            dst_ep_size=self.dst_ep_size,
            rank=rank,
            world_size=world_size,
            group=self.group,
            all_to_all_single_fn=self.all_to_all_single_fn,
        )


__all__ = [
    "CudaIpcHandle",
    "CudaIpcPayload",
    "CudaIpcWeightSync",
    "DeviceTensorCache",
    "EpAlltoAllVWeightSync",
    "NcclWeightSync",
    "broadcast_named_tensors",
    "export_cuda_ipc_handles",
    "open_cuda_ipc_tensors",
    "sync_expert_weights_alltoallv",
]
