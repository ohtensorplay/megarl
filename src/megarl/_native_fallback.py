"""Portable pure-Python fallback for ``megarl_rs`` on hosts without the Rust extension."""

from __future__ import annotations

import hashlib
import json
import math
import re
import struct
import time
from typing import Any

_PROTOCOL_VERSION = 1
_MAGIC = b"MGRL"
_KIND_ORDER = (
    "RolloutRequest",
    "TrajectoryRecord",
    "WeightUpdate",
    "RewardOutcome",
    "MultimodalTrajectory",
    "HealthCheck",
    "AgentTrajectory",
    "LifecycleCommand",
    "LifecycleAck",
    "WeightUpdateAck",
)
_KIND_TO_ID = {name: idx + 1 for idx, name in enumerate(_KIND_ORDER)}
_ID_TO_KIND = {idx + 1: name for idx, name in enumerate(_KIND_ORDER)}


def protocol_version() -> int:
    return _PROTOCOL_VERSION


def kind_ids() -> dict[str, int]:
    return dict(_KIND_TO_ID)


def encode(kind: str, payload_json: str) -> bytes:
    kid = _KIND_TO_ID.get(kind)
    if kid is None:
        raise ValueError(f"unknown message kind: {kind}")
    payload = json.dumps(json.loads(payload_json), separators=(",", ":")).encode("utf-8")
    return _MAGIC + struct.pack(">HBI", _PROTOCOL_VERSION, kid, len(payload)) + payload


def decode(frame: bytes) -> tuple[str, str]:
    if len(frame) < 11 or frame[:4] != _MAGIC:
        raise ValueError("invalid MGRL frame header")
    ver, kid, length = struct.unpack(">HBI", frame[4:11])
    if ver != _PROTOCOL_VERSION:
        raise ValueError(f"unsupported protocol version: {ver}")
    kind = _ID_TO_KIND.get(kid)
    if kind is None:
        raise ValueError(f"unknown kind id: {kid}")
    body = frame[11 : 11 + length]
    if len(body) != length:
        raise ValueError("truncated MGRL frame")
    return kind, body.decode("utf-8")


def validate(kind: str, payload_json: str) -> None:
    if kind not in _KIND_TO_ID:
        raise ValueError(f"unknown message kind: {kind}")
    json.loads(payload_json)


class StalenessBudget:
    def __init__(self, max_staleness: int, consumer_batch_size: int, concurrency: int) -> None:
        self.max_staleness = int(max_staleness)
        self.consumer_batch_size = int(consumer_batch_size)
        self.concurrency = int(concurrency)

    def capacity(self, current_version: int, accepted: int, running: int) -> int:
        cap = (self.max_staleness + 1) * self.consumer_batch_size
        in_flight = max(0, int(accepted) - int(current_version) * self.consumer_batch_size) + int(running)
        return max(0, min(self.concurrency, cap - in_flight))

    def is_stale(self, current_version: int, token_version: int) -> bool:
        return int(current_version) - int(token_version) > self.max_staleness

    def rebase_after_recovery(self, version: int) -> int:
        return int(version) * self.consumer_batch_size


class VersionLedger:
    def __init__(self) -> None:
        self._entries: dict[int, tuple[int, list[int]]] = {}

    def record(self, request_id: int, token_count: int, versions: list[int]) -> None:
        if len(versions) not in (1, token_count) and token_count > 0:
            raise ValueError("versions length must be 1 or token_count")
        self._entries[int(request_id)] = (int(token_count), [int(v) for v in versions])

    def forget(self, request_id: int) -> bool:
        return self._entries.pop(int(request_id), None) is not None

    def stale_tokens(self, budget: StalenessBudget, current_version: int) -> int:
        total = 0
        for count, versions in self._entries.values():
            if len(versions) == 1:
                if budget.is_stale(current_version, versions[0]):
                    total += count
            else:
                total += sum(1 for v in versions if budget.is_stale(current_version, v))
        return total

    def token_count(self) -> int:
        return sum(count for count, _ in self._entries.values())

    def versions(self, request_id: int) -> list[int] | None:
        entry = self._entries.get(int(request_id))
        return list(entry[1]) if entry is not None else None


class LeaseTable:
    def __init__(self) -> None:
        self._next_id = 1
        self._leases: dict[int, tuple[int, float]] = {}

    def acquire(self, handle: int, ttl_secs: float) -> int:
        lid = self._next_id
        self._next_id += 1
        self._leases[lid] = (int(handle), time.monotonic() + float(ttl_secs))
        return lid

    def renew(self, lease_id: int, ttl_secs: float) -> bool:
        entry = self._leases.get(int(lease_id))
        if entry is None:
            return False
        self._leases[int(lease_id)] = (entry[0], time.monotonic() + float(ttl_secs))
        return True

    def release(self, lease_id: int) -> int | None:
        entry = self._leases.pop(int(lease_id), None)
        return entry[0] if entry is not None else None

    def reclaim_expired(self) -> list[int]:
        now = time.monotonic()
        expired = [lid for lid, (_, exp) in self._leases.items() if exp <= now]
        handles = [self._leases.pop(lid)[0] for lid in expired]
        return handles

    def __len__(self) -> int:
        return len(self._leases)


class RateLimiter:
    def __init__(self, rate_per_sec: float, burst: int) -> None:
        self._rate = float(rate_per_sec)
        self._burst = float(burst)
        self._tokens = float(burst)
        self._last = time.monotonic()

    def _refill(self) -> None:
        now = time.monotonic()
        self._tokens = min(self._burst, self._tokens + (now - self._last) * self._rate)
        self._last = now

    def try_acquire(self, count: int) -> bool:
        self._refill()
        if self._tokens >= count:
            self._tokens -= count
            return True
        return False

    def retry_after_ms(self, count: int) -> int:
        self._refill()
        deficit = max(0.0, float(count) - self._tokens)
        return int(math.ceil((deficit / max(1e-9, self._rate)) * 1000.0))

    def available(self) -> float:
        self._refill()
        return self._tokens


class AsyncPacer:
    def __init__(self, rate_per_sec: float, batch_size: int) -> None:
        self._limiter = RateLimiter(rate_per_sec, max(1, int(batch_size)))
        self._batch_size = max(1, int(batch_size))

    def wake(self, waiting: int) -> int:
        want = min(int(waiting), self._batch_size)
        if want <= 0:
            return 0
        avail = int(self._limiter.available())
        grant = min(want, avail)
        if grant > 0 and self._limiter.try_acquire(grant):
            return grant
        return 0

    def retry_after_ms(self) -> int:
        return self._limiter.retry_after_ms(1)


class TokenSlotSemaphore:
    def __init__(self, capacity: int, ttl_secs: float) -> None:
        self._capacity = int(capacity)
        self._ttl = float(ttl_secs)
        self._next_tok = 1
        self._slots: dict[int, tuple[int, float]] = {}

    def _reap(self) -> None:
        now = time.monotonic()
        for idx in [k for k, (_, exp) in self._slots.items() if exp <= now]:
            self._slots.pop(idx, None)

    def try_acquire(self) -> tuple[int, int] | None:
        self._reap()
        for idx in range(self._capacity):
            if idx not in self._slots:
                tok = self._next_tok
                self._next_tok += 1
                self._slots[idx] = (tok, time.monotonic() + self._ttl)
                return (idx, tok)
        return None

    def release(self, index: int, token: int) -> bool:
        entry = self._slots.get(int(index))
        if entry is None or entry[0] != int(token):
            return False
        del self._slots[int(index)]
        return True

    def capacity(self) -> int:
        return self._capacity

    def in_use(self) -> int:
        self._reap()
        return len(self._slots)

    def available(self) -> int:
        return self._capacity - self.in_use()


class TpLayout:
    def __init__(self, name: str, shape: list[int], tp_size: int, shard_dim: int) -> None:
        self.name = name
        self.shape = list(shape)
        self.tp_size = max(1, int(tp_size))
        self.shard_dim = int(shard_dim)
        total = 1
        for d in self.shape:
            total *= int(d)
        per = (total + self.tp_size - 1) // self.tp_size
        self._shards = [
            {
                "name": name,
                "rank": r,
                "tp_size": self.tp_size,
                "shard_dim": self.shard_dim,
                "global_offset": r * per,
                "length": max(0, min(per, total - r * per)),
            }
            for r in range(self.tp_size)
        ]

    def map_range(self, offset: int, length: int) -> list[tuple[int, int, int, int]]:
        end = offset + length
        out: list[tuple[int, int, int, int]] = []
        for s in self._shards:
            lo = max(offset, s["global_offset"])
            hi = min(end, s["global_offset"] + s["length"])
            if hi > lo:
                out.append((s["rank"], lo, lo - s["global_offset"], hi - lo))
        return out

    def shards_json(self) -> str:
        return json.dumps(self._shards)


class RdmaBuffer:
    def __init__(self, size: int) -> None:
        self._buf = bytearray(int(size))

    def write(self, offset: int, data: bytes) -> None:
        end = int(offset) + len(data)
        if offset < 0 or end > len(self._buf):
            raise ValueError("write out of bounds")
        self._buf[int(offset) : end] = data

    def read(self) -> bytes:
        return bytes(self._buf)


class AdamwInversionDetector:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.args = args
        self.kwargs = kwargs


def weight_fingerprint(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def invert_adamw_bytes(*args: Any, **kwargs: Any) -> bytes:
    raise NotImplementedError("invert_adamw_bytes requires native megarl_rs")


def invert_and_diff_bytes(*args: Any, **kwargs: Any) -> list[tuple[int, bytes]]:
    raise NotImplementedError("invert_and_diff_bytes requires native megarl_rs")


def adamw_step_bytes(*args: Any, **kwargs: Any) -> bytes:
    raise NotImplementedError("adamw_step_bytes requires native megarl_rs")


def extract_answer(text: str) -> str:
    m = re.findall(r"\\boxed\{([^}]*)\}", text)
    if m:
        return m[-1].strip()
    m2 = re.findall(r"####\s*([^\n]+)", text)
    if m2:
        return m2[-1].strip()
    return text.strip().splitlines()[-1].strip() if text.strip() else ""


def normalize_math(text: str) -> str:
    return re.sub(r"\s+", "", text.strip()).rstrip(".")


def math_equivalent(pred: str, expected: str, tolerance: float = 1e-5) -> bool:
    p = normalize_math(pred)
    e = normalize_math(expected)
    if p == e:
        return True
    try:
        return abs(float(eval(p, {"__builtins__": {}})) - float(eval(e, {"__builtins__": {}}))) <= tolerance
    except Exception:
        return False


def verify_math(response: str, expected: str, tolerance: float = 1e-5) -> float:
    return 1.0 if math_equivalent(extract_answer(response), expected, tolerance) else 0.0


def verify_batch_json(items_json: str, tolerance: float = 1e-5) -> tuple[str, str]:
    items = json.loads(items_json)
    outcomes = []
    passed = 0
    for item in items:
        score = verify_math(item.get("response", ""), item.get("expected", ""), tolerance)
        passed += int(score > 0.5)
        outcomes.append({"request_id": item.get("request_id"), "reward": score})
    stats = {"total": len(items), "passed": passed}
    return json.dumps(outcomes), json.dumps(stats)


def parse_tool_calls(text: str, fmt: str = "auto") -> str:
    matches = re.findall(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, flags=re.DOTALL)
    calls = []
    for idx, raw in enumerate(matches):
        obj = json.loads(raw)
        args = obj.get("arguments", {})
        calls.append({
            "id": str(obj.get("id", f"call_{idx}")),
            "name": str(obj["name"]),
            "arguments_json": json.dumps(args, sort_keys=True),
        })
    return json.dumps(calls)


def validate_tool_arguments(schema_json: str, arguments_json: str) -> None:
    schema = json.loads(schema_json)
    args = json.loads(arguments_json)
    if not isinstance(args, dict):
        raise ValueError("tool arguments must be a JSON object")
    for req in schema.get("required", ()):
        if req not in args:
            raise ValueError(f"missing required tool argument: {req}")
