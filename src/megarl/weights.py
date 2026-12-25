"""Weight fabric: shard-local sparse deltas with a version + digest handshake.

The dominant cost in reference frameworks is full-checkpoint staging and
rank-0 all-gather. Here the trainer diffs its own shard against a pinned
snapshot and exports only changed byte ranges in final rollout coordinates.
Rollout applies them in place and verifies the new digest.

Transport frames are binary (not JSON-hex): a small header, length-prefixed
ranges and a CRC/SHA integrity check. Diffing is block-indexed so the common
case (1-3% of bytes changed) never loops in Python over the untouched bytes.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import struct
from pathlib import Path
from typing import Protocol, Sequence

from ._native import native as _native
from .contracts import TensorDescriptor, WeightUpdate

FRAME_MAGIC = b"MGDP"
FRAME_VERSION = 1
TENSOR_FRAME_MAGIC = b"MGTS"
TENSOR_FRAME_VERSION = 1
_DIFF_BLOCK = 4096


@dataclasses.dataclass(frozen=True, slots=True)
class TensorState:
    name: str
    shape: tuple[int, ...]
    dtype: str
    data: bytes


from megainfer.contracts.digest import (
    PARAMETER_DIGEST_DOMAIN as _PARAMETER_DIGEST_DOMAIN,
    hash_named_tensor_bytes as _hash_named_tensor_bytes,
)


def parameter_digest_for_tensors(tensors: dict[str, TensorState]) -> str:
    """Hash named tensor states using the shared ``megainfer.contracts.digest`` SSOT."""

    return _hash_named_tensor_bytes(
        (str(name), state.shape, str(state.dtype), state.data)
        for name, state in tensors.items()
    )


def snapshot_from_named_tensors(named_tensors, version: int = 0) -> WeightSnapshot:
    """Capture named TensorPlay tensors (or ``TensorState`` entries)."""

    import tensorplay

    items = (
        named_tensors.items()
        if hasattr(named_tensors, "items")
        else named_tensors
    )
    tensors: dict[str, TensorState] = {}
    for item in items:
        try:
            name, parameter = item
        except (TypeError, ValueError) as exc:
            raise TypeError(
                "named tensors must be (name, tensor) pairs"
            ) from exc
        if isinstance(parameter, TensorState):
            tensors[str(name)] = parameter
            continue
        if not isinstance(parameter, tensorplay.Tensor):
            continue
        flat = parameter.detach().to("cpu").contiguous().reshape(-1)
        raw = bytes(memoryview(flat.view(tensorplay.uint8).numpy()).cast("B"))
        dtype = str(parameter.dtype).split(".")[-1]
        tensors[str(name)] = TensorState(
            str(name),
            tuple(int(dim) for dim in parameter.shape),
            dtype,
            raw,
        )
    if not tensors:
        raise ValueError("no tensors to snapshot")
    return WeightSnapshot.from_tensors(tensors, version=version)


def snapshot_from_model(
    model, version: int = 0, *, canonical_hf: bool = True
) -> WeightSnapshot:
    """Capture a model's named parameters into a canonical in-memory snapshot.

    When ``canonical_hf`` is true (default) and the model exposes
    ``hf_named_tensors()`` or ``hf_state_dict()`` (as next-generation
    ``megaTrain`` models do), canonical HuggingFace tensor names are captured
    so trainer and rollout align with zero model-specific key translation.
    """

    if canonical_hf:
        hf_named = getattr(model, "hf_named_tensors", None)
        if callable(hf_named):
            return snapshot_from_named_tensors(hf_named(), version=version)
        hf_state = getattr(model, "hf_state_dict", None)
        if callable(hf_state):
            return snapshot_from_named_tensors(hf_state(), version=version)
    named = getattr(model, "named_parameters", None)
    if named is None:
        raise TypeError("model must expose named_parameters()")
    return snapshot_from_named_tensors(named(), version=version)


def changed_tensor_names(
    previous: WeightSnapshot, current: WeightSnapshot
) -> tuple[str, ...]:
    """Return sorted tensor names whose raw payload bytes changed."""

    if set(previous.tensors) != set(current.tensors):
        raise ValueError("weight snapshots have different tensor sets")
    changed: list[str] = []
    for name in sorted(current.tensors):
        prev_state = previous.tensors[name]
        curr_state = current.tensors[name]
        if (
            prev_state.shape != curr_state.shape
            or prev_state.dtype != curr_state.dtype
            or prev_state.data != curr_state.data
        ):
            changed.append(name)
    return tuple(changed)


@dataclasses.dataclass(frozen=True, slots=True)
class WeightSnapshot:
    tensors: dict[str, TensorState]
    digest: str
    version: int = 0

    @classmethod
    def from_tensors(
        cls, tensors: dict[str, TensorState], version: int = 0
    ) -> WeightSnapshot:
        return cls(
            tensors=tensors,
            digest=parameter_digest_for_tensors(tensors),
            version=version,
        )


@dataclasses.dataclass(frozen=True, slots=True)
class TensorDelta:
    name: str
    ranges: tuple[tuple[int, bytes], ...]
    shard_rank: int = 0
    # Descriptor hint only; excluded from equality so delta comparisons stay clean.
    tensor_hint: TensorState | None = dataclasses.field(
        default=None, repr=False, compare=False
    )


@dataclasses.dataclass(frozen=True, slots=True)
class WeightDelta:
    from_version: int
    to_version: int
    changes: tuple[TensorDelta, ...]
    digest: str

    @property
    def changed_bytes(self) -> int:
        return sum(len(chunk) for change in self.changes for _, chunk in change.ranges)

    def to_contract(self, *, transport: str, abort_inflight: bool) -> WeightUpdate:
        descriptors: list[TensorDescriptor] = []
        for change in self.changes:
            tensor = change.tensor_hint
            for offset, chunk in change.ranges:
                descriptors.append(
                    TensorDescriptor(
                        name=change.name,
                        shape=list(tensor.shape) if tensor else [],
                        dtype=tensor.dtype if tensor else "unknown",
                        shard_rank=change.shard_rank,
                        byte_offset=offset,
                        byte_length=len(chunk),
                    )
                )
        return WeightUpdate(
            from_version=self.from_version,
            to_version=self.to_version,
            transport=transport,
            digest=self.digest,
            tensors=descriptors,
            abort_inflight=abort_inflight,
        )


def _diff_bytes(old: bytes, new: bytes) -> list[tuple[int, bytes]]:
    """Byte-exact diff, skipping equal 4 KiB blocks at C speed."""
    if len(old) != len(new):
        raise ValueError("tensor changed size; layout change needs recapture")
    ranges: list[tuple[int, bytes]] = []
    for block_start in range(0, len(old), _DIFF_BLOCK):
        block_end = min(block_start + _DIFF_BLOCK, len(old))
        if old[block_start:block_end] == new[block_start:block_end]:
            continue
        start: int | None = None
        for i in range(block_start, block_end):
            if old[i] != new[i]:
                if start is None:
                    start = i
            elif start is not None:
                ranges.append((start, new[start:i]))
                start = None
        if start is not None:
            ranges.append((start, new[start:block_end]))
    return ranges


@dataclasses.dataclass(frozen=True, slots=True)
class AdamwStepState:
    """Post-step Adam moments and the LR/hyperparameters of the completed step.

    `lr` must be the LR actually consumed by that step (recorded at step time),
    never a scheduler's next-step LR. The inversion is silent-wrong otherwise.
    """

    exp_avg: bytes
    exp_avg_sq: bytes
    step: int
    lr: float
    weight_decay: float
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    # Adam moments stay fp32 even when the visible weight payload is bf16.
    moments_dtype: str = "float32"


def invert_pre_step_bytes(current: TensorState, state: AdamwStepState) -> bytes:
    """Reconstruct the pre-step master weights for one tensor (fp32 in Rust)."""
    return bytes(
        _native.invert_adamw_bytes(
            current.data,
            state.exp_avg,
            state.exp_avg_sq,
            state.step,
            state.lr,
            state.weight_decay,
            state.beta1,
            state.beta2,
            state.eps,
            current.dtype,
            state.moments_dtype,
        )
    )


def compute_delta_by_inversion(
    current: WeightSnapshot,
    optimizer_states: dict[str, AdamwStepState],
    *,
    to_version: int | None = None,
    shard_rank: int = 0,
    detector: _native.AdamwInversionDetector | None = None,
) -> WeightDelta:
    """Diff against a *reconstructed* baseline instead of a stored snapshot.

    For every tensor with optimizer state, Rust inverts the completed AdamW
    step to recover its pre-step weights in the same storage dtype; tensors
    without state are treated as unchanged. The result is fed through the same
    byte-exact `compute_delta` path, so the wire format, digest and receiver
    verification are identical to the snapshot-based flow.
    """
    changes: list[TensorDelta] = []
    for name, tensor in current.tensors.items():
        state = optimizer_states.get(name)
        if state is None:
            continue
        if detector is not None and not detector.should_detect(
            name, tensor.data, tensor.dtype, state.step
        ):
            continue
        raw_ranges = _native.invert_and_diff_bytes(
            tensor.data,
            state.exp_avg,
            state.exp_avg_sq,
            state.step,
            state.lr,
            state.weight_decay,
            state.beta1,
            state.beta2,
            state.eps,
            tensor.dtype,
            state.moments_dtype,
        )
        ranges = tuple((offset, bytes(chunk)) for offset, chunk in raw_ranges)
        if ranges:
            changes.append(
                TensorDelta(
                    name=name,
                    ranges=ranges,
                    shard_rank=shard_rank,
                    tensor_hint=tensor,
                )
            )
    return WeightDelta(
        from_version=current.version - 1,
        to_version=current.version if to_version is None else to_version,
        changes=tuple(changes),
        digest=current.digest,
    )


def mark_inversion_synced(
    current: WeightSnapshot,
    optimizer_states: dict[str, AdamwStepState],
    detector: _native.AdamwInversionDetector,
) -> None:
    """Record a successful commit so an update is not delta-detected twice."""
    for name, state in optimizer_states.items():
        tensor = current.tensors[name]
        detector.mark_synced(name, tensor.data, tensor.dtype, state.step)


def compute_delta(
    previous: WeightSnapshot,
    current: WeightSnapshot,
    *,
    to_version: int | None = None,
    shard_rank: int = 0,
) -> WeightDelta:
    if set(previous.tensors) != set(current.tensors):
        raise ValueError("weight snapshots have different tensor sets")
    changes: list[TensorDelta] = []
    for name in sorted(current.tensors):
        ranges = _diff_bytes(previous.tensors[name].data, current.tensors[name].data)
        if ranges:
            changes.append(
                TensorDelta(
                    name=name,
                    ranges=tuple(ranges),
                    shard_rank=shard_rank,
                    tensor_hint=current.tensors[name],
                )
            )
    return WeightDelta(
        from_version=previous.version,
        to_version=current.version if to_version is None else to_version,
        changes=tuple(changes),
        digest=current.digest,
    )


class DigestMismatch(RuntimeError):
    pass


class VersionMismatch(RuntimeError):
    pass


def apply_delta(base: WeightSnapshot, delta: WeightDelta) -> WeightSnapshot:
    tensors = {name: state for name, state in base.tensors.items()}
    for change in delta.changes:
        data = bytearray(tensors[change.name].data)
        for offset, chunk in change.ranges:
            data[offset : offset + len(chunk)] = chunk
        tensors[change.name] = dataclasses.replace(tensors[change.name], data=bytes(data))
    result = WeightSnapshot(
        tensors=tensors, digest=delta.digest, version=delta.to_version
    )
    if WeightSnapshot.from_tensors(tensors, delta.to_version).digest != delta.digest:
        raise DigestMismatch(
            f"weight digest mismatch after applying delta {delta.from_version}->{delta.to_version}"
        )
    return result


# --- binary wire format ---------------------------------------------------
# MAGIC(4) VER(u16) FROM(u64) TO(u64) DIGEST_LEN(u16) DIGEST(ASCII)
# TENSORS(u32) [NAME_LEN(u16) NAME SHARD(u32) RANGES(u32) [OFFSET(u64) LEN(u32) DATA]]
# CHECKSUM(32) = sha256(all bytes before it)


def serialize_delta(delta: WeightDelta) -> bytes:
    digest = delta.digest.encode("ascii")
    out = bytearray(FRAME_MAGIC)
    out += struct.pack("!HQQH", FRAME_VERSION, delta.from_version, delta.to_version, len(digest))
    out += digest
    out += struct.pack("!I", len(delta.changes))
    for change in delta.changes:
        name = change.name.encode("utf-8")
        out += struct.pack("!HI", len(name), change.shard_rank) + name
        out += struct.pack("!I", len(change.ranges))
        for offset, chunk in change.ranges:
            out += struct.pack("!QI", offset, len(chunk)) + chunk
    out += hashlib.sha256(out).digest()
    return bytes(out)


def deserialize_delta(frame: bytes) -> WeightDelta:
    if len(frame) < 4 + 2 + 8 + 8 + 2 + 32 or frame[:4] != FRAME_MAGIC:
        raise ValueError("not a megaRL weight-delta frame")
    body, checksum = frame[:-32], frame[-32:]
    if hashlib.sha256(body).digest() != checksum:
        raise DigestMismatch("weight-delta frame checksum mismatch")
    pos = 4
    version, from_version, to_version, digest_len = struct.unpack_from("!HQQH", frame, pos)
    pos += 20
    if version != FRAME_VERSION:
        raise ValueError(f"unsupported weight frame version: {version}")
    digest = frame[pos : pos + digest_len].decode("ascii")
    pos += digest_len
    (count,) = struct.unpack_from("!I", frame, pos)
    pos += 4
    changes: list[TensorDelta] = []
    for _ in range(count):
        name_len, shard_rank = struct.unpack_from("!HI", frame, pos)
        pos += 6
        name = frame[pos : pos + name_len].decode("utf-8")
        pos += name_len
        (ranges_count,) = struct.unpack_from("!I", frame, pos)
        pos += 4
        ranges: list[tuple[int, bytes]] = []
        for _ in range(ranges_count):
            offset, length = struct.unpack_from("!QI", frame, pos)
            pos += 12
            ranges.append((offset, frame[pos : pos + length]))
            pos += length
        changes.append(TensorDelta(name, tuple(ranges), shard_rank=shard_rank))
    if pos != len(body):
        raise ValueError("weight-delta frame has trailing bytes")
    return WeightDelta(from_version, to_version, tuple(changes), digest)


# --- in-memory tensor snapshot frame -------------------------------------
# MAGIC(4) VER(u16) COUNT(u32)
# [NAME_LEN(u16) NAME NDIM(u16) DIMS(u64*) DTYPE_LEN(u16) DTYPE
#  DATA_LEN(u64) DATA]
# CHECKSUM(32) = sha256(all bytes before it)


def serialize_tensor_states(tensors) -> bytes:
    """Serialize named :class:`TensorState` payloads for shared-memory transfer."""

    if isinstance(tensors, WeightSnapshot):
        tensors = tensors.tensors
    if not isinstance(tensors, dict):
        tensors = dict(tensors)
    out = bytearray(TENSOR_FRAME_MAGIC)
    out += struct.pack("!HI", TENSOR_FRAME_VERSION, len(tensors))
    for name in sorted(tensors):
        state = tensors[name]
        name_bytes = str(name).encode("utf-8")
        dtype_bytes = str(state.dtype).encode("utf-8")
        shape = tuple(int(dim) for dim in state.shape)
        if len(name_bytes) > 0xFFFF or len(dtype_bytes) > 0xFFFF:
            raise ValueError("tensor name or dtype is too long for the frame")
        out += struct.pack("!H", len(name_bytes)) + name_bytes
        out += struct.pack("!H", len(shape))
        for dim in shape:
            out += struct.pack("!Q", dim)
        out += struct.pack("!H", len(dtype_bytes)) + dtype_bytes
        out += struct.pack("!Q", len(state.data))
        out += state.data
    out += hashlib.sha256(out).digest()
    return bytes(out)


def deserialize_tensor_states(frame: bytes) -> dict[str, TensorState]:
    """Decode a tensor snapshot frame, rejecting checksum/trailing corruption."""

    if len(frame) < 4 + 2 + 4 + 32 or frame[:4] != TENSOR_FRAME_MAGIC:
        raise ValueError("not a megaRL tensor snapshot frame")
    body, checksum = frame[:-32], frame[-32:]
    if hashlib.sha256(body).digest() != checksum:
        raise DigestMismatch("tensor snapshot frame checksum mismatch")
    pos = 4
    version, count = struct.unpack_from("!HI", frame, pos)
    pos += 6
    if version != TENSOR_FRAME_VERSION:
        raise ValueError(f"unsupported tensor frame version: {version}")
    tensors: dict[str, TensorState] = {}
    for _ in range(count):
        if pos + 2 > len(body):
            raise ValueError("truncated tensor frame name length")
        (name_len,) = struct.unpack_from("!H", frame, pos)
        pos += 2
        name = frame[pos : pos + name_len].decode("utf-8")
        pos += name_len
        if name in tensors:
            raise ValueError(f"duplicate tensor name {name!r}")
        (ndim,) = struct.unpack_from("!H", frame, pos)
        pos += 2
        dims = []
        for _ in range(ndim):
            (dim,) = struct.unpack_from("!Q", frame, pos)
            pos += 8
            dims.append(int(dim))
        (dtype_len,) = struct.unpack_from("!H", frame, pos)
        pos += 2
        dtype = frame[pos : pos + dtype_len].decode("utf-8")
        pos += dtype_len
        (data_len,) = struct.unpack_from("!Q", frame, pos)
        pos += 8
        if pos + data_len > len(body):
            raise ValueError("truncated tensor frame payload")
        data = bytes(frame[pos : pos + data_len])
        pos += data_len
        tensors[name] = TensorState(name, tuple(dims), dtype, data)
    if pos != len(body):
        raise ValueError("tensor snapshot frame has trailing bytes")
    return tensors


def tensor_states_to_tensors(tensors) -> dict:
    """Build TensorPlay tensors from deserialized :class:`TensorState` entries."""

    import tensorplay as tp

    if isinstance(tensors, WeightSnapshot):
        tensors = tensors.tensors
    aliases = {
        "u8": "uint8",
        "uint8": "uint8",
        "i8": "int8",
        "int8": "int8",
        "u16": "uint16",
        "uint16": "uint16",
        "i16": "int16",
        "int16": "int16",
        "u32": "uint32",
        "uint32": "uint32",
        "i32": "int32",
        "int32": "int32",
        "u64": "uint64",
        "uint64": "uint64",
        "i64": "int64",
        "int64": "int64",
        "f16": "float16",
        "half": "float16",
        "float16": "float16",
        "bf16": "bfloat16",
        "bfloat16": "bfloat16",
        "f32": "float32",
        "float": "float32",
        "float32": "float32",
        "f64": "float64",
        "double": "float64",
        "float64": "float64",
        "bool": "bool",
        "BOOL": "bool",
    }
    out = {}
    for name, state in tensors.items():
        canonical = aliases.get(str(state.dtype))
        if canonical is None:
            raise ValueError(f"unsupported tensor dtype {state.dtype!r} for {name!r}")
        dtype = getattr(tp, canonical, None)
        if dtype is None:
            raise ValueError(f"TensorPlay does not expose dtype {canonical!r}")
        tensor = tp.frombuffer(memoryview(state.data), dtype=dtype)
        if len(state.shape):
            tensor = tensor.reshape(tuple(int(dim) for dim in state.shape))
        out[str(name)] = tensor
    return out


def _serialize_delta(delta: WeightDelta) -> dict:
    """Legacy JSON form, kept for tooling compatibility."""
    return {
        "from_version": delta.from_version,
        "to_version": delta.to_version,
        "digest": delta.digest,
        "changes": [
            {"name": c.name, "ranges": [[o, ch.hex()] for o, ch in c.ranges]}
            for c in delta.changes
        ],
    }


def _deserialize_delta(raw: dict) -> WeightDelta:
    return WeightDelta(
        raw["from_version"],
        raw["to_version"],
        tuple(
            TensorDelta(
                c["name"], tuple((o, bytes.fromhex(ch)) for o, ch in c["ranges"])
            )
            for c in raw["changes"]
        ),
        raw["digest"],
    )


def apply_weight_delta_to_rollout(
    rollout,
    delta: WeightDelta,
    *,
    compute_digest: bool = True,
):
    """Apply a sparse :class:`WeightDelta` to a live rollout in place.

    The delta is passed through as-is: megaInfer's delta normalizer understands
    both mappings and objects exposing ``changes``/``name``/``ranges``.  The
    advertised digest is always forwarded so the engine verifies the resident
    parameters unless the trainer opts into the trusted-digest fast path.
    """

    apply = getattr(rollout, "apply_weight_deltas", None)
    if apply is None:
        raise TypeError("rollout does not support in-place weight deltas")
    return apply(
        delta,
        expected_digest=delta.digest,
        compute_digest=compute_digest,
    )


class DeltaWeightSync:
    """Publish trainer model changes as sparse deltas to a rollout engine.

    Capture the baseline before training with :meth:`capture` (or pass an
    existing snapshot). Each :meth:`sync` snapshots the trainer's policy,
    computes a block-indexed sparse delta, optionally publishes it through a
    :class:`WeightSyncCoordinator` and transport, and applies it in place to
    the rollout with digest verification. No checkpoint is staged on disk.
    """

    def __init__(
        self,
        *,
        baseline: WeightSnapshot | None = None,
        coordinator: WeightSyncCoordinator | None = None,
        transport: WeightTransport | None = None,
        destination: str | None = None,
        compute_digest: bool = True,
        abort_inflight: bool = False,
    ) -> None:
        self.baseline = baseline
        self.coordinator = coordinator
        self.transport = transport
        self.destination = destination
        self.compute_digest = compute_digest
        self.abort_inflight = abort_inflight
        self.last_delta: WeightDelta | None = None

    def capture(self, model, version: int = 0) -> WeightSnapshot:
        """Record the current model weights as the delta baseline."""
        self.baseline = snapshot_from_model(model, version)
        return self.baseline

    def sync(
        self,
        rollout,
        trainer_or_model,
        version: int,
        *,
        snapshot: WeightSnapshot | None = None,
    ) -> dict:
        if snapshot is not None:
            current = snapshot
        else:
            model = getattr(trainer_or_model, "policy", None)
            if model is None:
                model = getattr(trainer_or_model, "model", trainer_or_model)
            current = snapshot_from_model(model, version)
        if self.baseline is None:
            self.baseline = current
            return {
                "ok": True,
                "initial": True,
                "noop": True,
                "version": current.version,
                "digest": current.digest,
                "changed_bytes": 0,
                "changed_tensors": 0,
            }
        delta = compute_delta(self.baseline, current, to_version=version)
        frame = serialize_delta(delta) if self.transport is not None else None
        if self.coordinator is not None:
            self.coordinator.publish(delta, frame=frame)
        if delta.changes:
            if self.transport is not None:
                if self.destination is None:
                    raise ValueError(
                        "DeltaWeightSync transport requires a destination"
                    )
                self.transport.send(delta, self.destination)
            if self.abort_inflight:
                abort = getattr(rollout, "abort_inflight", None)
                if abort is not None:
                    abort()
            result = apply_weight_delta_to_rollout(
                rollout, delta, compute_digest=self.compute_digest
            )
            payload = dict(result) if isinstance(result, dict) else {"ok": True}
        else:
            payload = {"ok": True, "noop": True}
        if self.coordinator is not None:
            self.coordinator.commit()
        self.baseline = current
        self.last_delta = delta
        payload.update(
            {
                "version": version,
                "digest": delta.digest,
                "changed_bytes": delta.changed_bytes,
                "changed_tensors": len(delta.changes),
            }
        )
        return payload


class TensorWeightSync:
    """Decoupled in-memory tensor sync over canonical HF source names.

    Unlike byte-offset delta sync (which couples trainer parameter names to the
    rollout engine's internal packed storage), :class:`TensorWeightSync` talks
    strictly in canonical HuggingFace source names via
    ``rollout.update_weights_from_tensors(..., partial=...)``.  This works with
    any ``megaInfer`` model — including Kern-style ``manifest.json`` packages with
    packed QKV/gate_up/MoE weights — with zero disk staging and pointer-stable
    in-place updates.
    """

    def __init__(
        self,
        *,
        baseline: WeightSnapshot | None = None,
        sparse: bool = True,
        compute_digest: bool = True,
        abort_inflight: bool = False,
    ) -> None:
        self.baseline = baseline
        self.sparse = sparse
        self.compute_digest = compute_digest
        self.abort_inflight = abort_inflight
        self.last_changed_names: tuple[str, ...] = ()

    def capture(self, model, version: int = 0) -> WeightSnapshot:
        """Record the baseline snapshot before training steps."""

        self.baseline = snapshot_from_model(model, version)
        return self.baseline

    def _live_named_tensors(self, model) -> dict | None:
        hf_named = getattr(model, "hf_named_tensors", None)
        if callable(hf_named):
            return dict(hf_named())
        hf_state = getattr(model, "hf_state_dict", None)
        if callable(hf_state):
            return dict(hf_state())
        return None

    def sync(
        self,
        rollout,
        trainer_or_model,
        version: int,
        *,
        snapshot: WeightSnapshot | None = None,
    ) -> dict:
        model = getattr(trainer_or_model, "policy", None)
        if model is None:
            model = getattr(trainer_or_model, "model", trainer_or_model)
        current = (
            snapshot
            if snapshot is not None
            else snapshot_from_model(model, version)
        )
        partial = False
        if self.baseline is not None and self.sparse:
            names = changed_tensor_names(self.baseline, current)
            if not names:
                self.baseline = current
                self.last_changed_names = ()
                return {
                    "ok": True,
                    "noop": True,
                    "partial": True,
                    "version": version,
                    "digest": current.digest,
                    "changed_tensors": 0,
                    "changed_bytes": 0,
                }
            partial = len(names) < len(current.tensors)
        else:
            names = tuple(sorted(current.tensors))

        live = None if snapshot is not None else self._live_named_tensors(model)
        if live is not None and all(name in live for name in names):
            tensors = {name: live[name] for name in names}
        else:
            selected = {name: current.tensors[name] for name in names}
            tensors = tensor_states_to_tensors(selected)

        changed_bytes = sum(len(current.tensors[name].data) for name in names)
        if self.abort_inflight:
            abort = getattr(rollout, "abort_inflight", None)
            if abort is not None:
                abort()
        update = getattr(rollout, "update_weights_from_tensors", None)
        if update is None:
            raise TypeError("rollout does not support update_weights_from_tensors")
        result = update(
            tensors,
            partial=partial,
            compute_digest=self.compute_digest,
        )
        payload = dict(result) if isinstance(result, dict) else {"ok": True}
        engine_digest = payload.get("digest")
        self.baseline = current
        self.last_changed_names = names
        payload.update(
            {
                "version": version,
                "digest": engine_digest or current.digest,
                "snapshot_digest": current.digest,
                "partial": partial,
                "changed_tensors": len(names),
                "changed_bytes": changed_bytes,
            }
        )
        return payload


class WeightTransport(Protocol):
    def send(self, delta: WeightDelta, destination: str) -> None: ...

    def receive(self, source: str) -> WeightDelta: ...


class FileSystemTransport:
    """Cross-node / heterogeneous path: binary deltas on a shared filesystem."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def send(self, delta: WeightDelta, destination: str) -> None:
        path = self.root / destination
        path.mkdir(parents=True, exist_ok=True)
        target = path / "delta.mgdp"
        tmp = path / ".delta.mgdp.tmp"
        tmp.write_bytes(serialize_delta(delta))
        tmp.replace(target)

    def receive(self, source: str) -> WeightDelta:
        return deserialize_delta((self.root / source / "delta.mgdp").read_bytes())


class SharedMemoryTransport:
    """Same-node cross-process path: binary frames in POSIX shared memory."""

    def send_bytes(self, payload: bytes, destination: str) -> None:
        from multiprocessing.shared_memory import SharedMemory

        shm = SharedMemory(name=destination, create=True, size=max(len(payload), 1))
        try:
            if payload:
                shm.buf[: len(payload)] = payload
        finally:
            shm.close()

    def receive_bytes(self, source: str, *, unlink: bool = True) -> bytes:
        from multiprocessing.shared_memory import SharedMemory

        shm = SharedMemory(name=source, create=False)
        try:
            payload = bytes(shm.buf[: shm.size])
        finally:
            shm.close()
            if unlink:
                try:
                    shm.unlink()
                except FileNotFoundError:
                    pass
        return payload

    def send(self, delta: WeightDelta, destination: str) -> None:
        self.send_bytes(serialize_delta(delta), destination)

    def receive(self, source: str, *, unlink: bool = True) -> WeightDelta:
        return deserialize_delta(
            self.receive_bytes(source, unlink=unlink)
        )


class WeightSyncCoordinator:
    """Version handshake between trainer publication and rollout commit.

    Mirrors the production pattern used by verl and AReaL: at most one
    uncommitted version, monotonic version numbers, and digest verification at
    both ends. A bad frame cannot silently advance the rollout version.
    """

    def __init__(self, base: WeightSnapshot) -> None:
        self.base = base
        self.version = base.version
        self.published: WeightDelta | None = None
        self.committed = base.version

    def publish(self, delta: WeightDelta, *, frame: bytes | None = None) -> WeightDelta:
        if self.published is not None:
            raise VersionMismatch("another version is already uncommitted")
        if delta.from_version != self.version:
            raise VersionMismatch(
                f"publish from {delta.from_version}, expected {self.version}"
            )
        if delta.to_version <= self.version:
            raise VersionMismatch(f"non-monotonic version {delta.to_version}")
        if frame is not None and deserialize_delta(frame) != delta:
            raise DigestMismatch("published frame does not match the delta")
        # Verify the advertised digest against the actual byte ranges before
        # accepting the version, not only when the rollout eventually commits.
        apply_delta(self.base, delta)
        self.published = delta
        return delta

    def commit(self) -> WeightSnapshot:
        delta = self.published
        if delta is None:
            raise VersionMismatch("no published version to commit")
        self.base = apply_delta(self.base, delta)
        self.version = delta.to_version
        self.committed = self.version
        self.published = None
        return self.base

    def status(self) -> dict:
        return {
            "base_version": self.version,
            "committed": self.committed,
            "pending": self.published.to_version if self.published else None,
        }
