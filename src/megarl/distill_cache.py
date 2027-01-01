# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Canonical sharded ``safetensors`` Top-K logit cache for distillation and OPD.

Stores per-token teacher/anchor target log-probabilities and compact Top-K
``(topk_ids, topk_logprobs)`` distributions in atomically written, resumable
``safetensors`` shards with a JSON manifest (canonical ``safetensors`` format
only, zero third-party ML framework dependencies).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import time
from typing import Any

import tensorplay as tp

from .logprobs import token_topk_logprobs_with_head

MANIFEST_SCHEMA_VERSION = 1


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.tmp_{os.getpid()}{path.suffix}")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _inference_context(*, amp_enabled: bool = False) -> Any:
    if not amp_enabled:
        inf_fn = getattr(tp, "inference_mode", None)
        if callable(inf_fn):
            return inf_fn()
    return tp.no_grad()


@dataclass(frozen=True, slots=True)
class TopKShardMeta:
    """Metadata for a single packed Top-K ``safetensors`` shard."""

    shard: str
    index: str
    prompt_ids: tuple[str, ...]
    top_k: int
    total_tokens: int
    bytes: int


@dataclass(frozen=True, slots=True)
class TopKCacheManifest:
    """Resumable manifest indexing all shards for one Top-K cache prefix."""

    schema_version: int
    prefix: str
    top_k: int
    temperature: float
    total_rows: int
    total_tokens: int
    shards: tuple[TopKShardMeta, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "prefix": self.prefix,
            "top_k": self.top_k,
            "temperature": self.temperature,
            "total_rows": self.total_rows,
            "total_tokens": self.total_tokens,
            "shards": [
                {
                    "shard": s.shard,
                    "index": s.index,
                    "prompt_ids": list(s.prompt_ids),
                    "top_k": s.top_k,
                    "total_tokens": s.total_tokens,
                    "bytes": s.bytes,
                }
                for s in self.shards
            ],
        }


@dataclass(frozen=True, slots=True)
class TopKShardStats:
    """Summary metrics returned by :func:`score_topk_sharded`."""

    shard_prefix: str
    resumed_rows: int
    newly_scored_rows: int
    shards_written: int
    scored_tokens: int
    elapsed_sec: float
    teacher_tps: float
    manifest_path: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_hidden_and_head(model: Any, tensors: Any) -> tuple[Any, Any, Any, float]:
    """Run ``model`` to extract ``(hidden, head_weight, head_bias, logit_scale)``.

    Supports ``megatrain.models.GenericCausalLMForTraining`` as well as compact
    models implementing ``forward_hidden(input_ids)`` with ``lm_head``.
    """
    if callable(getattr(model, "forward_hidden", None)) and not hasattr(
        model, "output_head_weight"
    ):
        inp = getattr(tensors, "input_ids", tensors)
        hidden = model.forward_hidden(inp)
    else:
        try:
            hidden = model(tensors, return_hidden=True, return_mtp=False)
        except TypeError:
            inp = getattr(tensors, "input_ids", tensors)
            hidden = model(inp)
    hw_attr = getattr(model, "output_head_weight", None)
    head_weight = hw_attr() if callable(hw_attr) else hw_attr
    if head_weight is None and getattr(model, "lm_head", None) is not None:
        head_weight = model.lm_head.weight
    if head_weight is None:
        raise ValueError("model does not expose output_head_weight or lm_head.weight")
    head_bias = getattr(getattr(model, "lm_head", None), "bias", None)
    logit_scale = float(getattr(getattr(model, "config", None), "logit_scale", 1.0))
    return (hidden, head_weight, head_bias, logit_scale)


def save_topk_shard_safetensors(
    shard_path: Path | str,
    *,
    prompt_ids: Sequence[str],
    top_k: int,
    offsets: Sequence[int],
    target_logprobs_1d: Any,
    topk_ids_2d: Any,
    topk_logprobs_2d: Any,
) -> dict[str, Any]:
    """Atomically write one packed Top-K shard in canonical ``safetensors`` + JSON index."""
    path = Path(shard_path)
    if path.suffix != ".safetensors":
        raise ValueError(f"Top-K shard path must end with .safetensors, got {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    # Keep the .safetensors suffix on the temp file so tp.save writes safetensors format.
    tmp_path = path.with_name(f".{path.stem}.tmp_{os.getpid()}{path.suffix}")
    tp.save(
        {
            "meta_shape": tp.tensor([len(prompt_ids), int(top_k)], dtype=tp.int64, device="cpu"),
            "offsets": tp.tensor([int(x) for x in offsets], dtype=tp.int64, device="cpu"),
            "target_logprobs": target_logprobs_1d.detach().to("cpu", dtype=tp.float32).contiguous(),
            "topk_ids": topk_ids_2d.detach().to("cpu", dtype=tp.int32).contiguous(),
            "topk_logprobs": topk_logprobs_2d.detach().to("cpu").contiguous(),
        },
        str(tmp_path),
    )
    os.replace(tmp_path, path)
    idx_path = path.with_suffix(".index.json")
    shard_bytes = int(path.stat().st_size)
    total_tokens = int(target_logprobs_1d.shape[0])
    _atomic_write_json(
        idx_path,
        {
            "shard": path.name,
            "prompt_ids": [str(pid) for pid in prompt_ids],
            "top_k": int(top_k),
            "total_tokens": total_tokens,
            "bytes": shard_bytes,
        },
    )
    return {
        "shard_path": str(path),
        "index_path": str(idx_path),
        "num_rows": len(prompt_ids),
        "top_k": int(top_k),
        "total_tokens": total_tokens,
        "bytes": shard_bytes,
    }


def manifest_path_for(cache_dir: Path | str, prefix: str) -> Path:
    """Return canonical manifest path ``<cache_dir>/<prefix>_manifest.json``."""
    return Path(cache_dir) / f"{prefix}_manifest.json"


def write_topk_manifest(
    cache_dir: Path | str,
    prefix: str,
    *,
    top_k: int,
    temperature: float = 1.0,
) -> Path:
    """Rebuild and atomically write ``<prefix>_manifest.json`` from shard index files."""
    root = Path(cache_dir)
    root.mkdir(parents=True, exist_ok=True)
    shards: list[TopKShardMeta] = []
    total_rows = 0
    total_tokens = 0
    for idx_path in sorted(root.glob(f"{prefix}_shard_*.index.json")):
        meta = json.loads(idx_path.read_text(encoding="utf-8"))
        st_name = str(meta["shard"])
        st_path = root / st_name
        if not st_path.is_file():
            continue
        pids = tuple(str(pid) for pid in (meta.get("prompt_ids") or ()))
        tok_cnt = int(meta.get("total_tokens", 0))
        shards.append(
            TopKShardMeta(
                shard=st_name,
                index=idx_path.name,
                prompt_ids=pids,
                top_k=int(meta.get("top_k", top_k)),
                total_tokens=tok_cnt,
                bytes=int(meta.get("bytes", st_path.stat().st_size)),
            )
        )
        total_rows += len(pids)
        total_tokens += tok_cnt

    manifest = TopKCacheManifest(
        schema_version=MANIFEST_SCHEMA_VERSION,
        prefix=str(prefix),
        top_k=int(top_k),
        temperature=float(temperature),
        total_rows=total_rows,
        total_tokens=total_tokens,
        shards=tuple(shards),
    )
    m_path = manifest_path_for(root, prefix)
    _atomic_write_json(m_path, manifest.to_dict())
    return m_path


def load_topk_manifest(cache_dir: Path | str, prefix: str) -> dict[str, Any] | None:
    """Load ``<prefix>_manifest.json`` if present."""
    m_path = manifest_path_for(cache_dir, prefix)
    if not m_path.is_file():
        return None
    return json.loads(m_path.read_text(encoding="utf-8"))


def _next_shard_index(cache_dir: Path, prefix: str) -> int:
    max_idx = -1
    marker = f"{prefix}_shard_"
    for idx_path in cache_dir.glob(f"{prefix}_shard_*.index.json"):
        stem = idx_path.name
        if stem.startswith(marker) and stem.endswith(".index.json"):
            num_str = stem[len(marker) : -len(".index.json")]
            if num_str.isdigit():
                max_idx = max(max_idx, int(num_str))
    return max_idx + 1


def load_topk_shards_by_id(
    cache_dir: Path | str,
    prefix: str,
) -> dict[str, dict[str, Any]]:
    """Load all resumable ``safetensors`` Top-K shards under ``cache_dir`` keyed by ID.

    Reads shards indexed by ``<prefix>_manifest.json`` when present and also scans
    any uncommitted ``<prefix>_shard_*.index.json`` files for crash resilience.
    """
    root = Path(cache_dir)
    by_id: dict[str, dict[str, Any]] = {}
    if not root.is_dir():
        return by_id

    shard_entries: list[tuple[Path, list[str]]] = []
    seen_shards: set[str] = set()

    manifest = load_topk_manifest(root, prefix)
    if isinstance(manifest, dict):
        for entry in manifest.get("shards") or ():
            st_name = str(entry.get("shard") or "")
            if not st_name or st_name in seen_shards:
                continue
            st_path = root / st_name
            if st_path.is_file():
                seen_shards.add(st_name)
                shard_entries.append(
                    (st_path, [str(pid) for pid in (entry.get("prompt_ids") or ())])
                )

    for idx_path in sorted(root.glob(f"{prefix}_shard_*.index.json")):
        meta = json.loads(idx_path.read_text(encoding="utf-8"))
        st_name = str(meta.get("shard") or "")
        if not st_name or st_name in seen_shards:
            continue
        st_path = root / st_name
        if st_path.is_file():
            seen_shards.add(st_name)
            shard_entries.append((st_path, [str(pid) for pid in (meta.get("prompt_ids") or ())]))

    for st_path, pids in shard_entries:
        raw = tp.load(str(st_path), map_location="cpu")
        offsets = [int(x) for x in raw["offsets"].tolist()]
        tgt = raw["target_logprobs"]
        ids = raw["topk_ids"]
        lps = raw["topk_logprobs"]
        for i, pid in enumerate(pids):
            start, end = offsets[i], offsets[i + 1]
            if end > start:
                by_id[pid] = {
                    "target_logprobs": tgt[start:end],
                    "topk_ids": ids[start:end],
                    "topk_logprobs": lps[start:end],
                }
    return by_id


def _row_id(row: Mapping[str, Any], fallback: str) -> str:
    val = row.get("prompt_id")
    if val is None or str(val) == "":
        val = row.get("id")
    return str(val) if (val is not None and str(val) != "") else fallback


def score_topk_sharded(
    model: Any,
    rollouts: Sequence[Mapping[str, Any]],
    *,
    cache_dir: Path | str,
    shard_prefix: str,
    device: str,
    top_k: int = 32,
    temperature: float = 1.0,
    micro_batch_size: int = 4,
    chunk_tokens: int = 128,
    shard_size: int = 128,
    pad_id: int = 0,
    topk_dtype: Any | None = None,
    forward_fn: Callable[[Any, Any], tuple[Any, Any, Any, float]] | None = None,
    on_batch_done: Callable[[int, int, float, int], None] | None = None,
    stats_out: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Resumable sharded Top-K log-prob scoring into canonical ``safetensors`` shards.

    Calls :func:`megarl.logprobs.token_topk_logprobs_with_head` in length-sorted
    microbatches and flushes packed shards + manifest atomically so interrupted
    scoring jobs resume cleanly without re-scoring completed prompt IDs.
    """
    from megatrain.batch import TrainBatch
    from megatrain.losses import TensorBatch

    t0 = time.perf_counter()
    root = Path(cache_dir)
    root.mkdir(parents=True, exist_ok=True)
    out_topk_dtype = topk_dtype if topk_dtype is not None else tp.bfloat16
    fwd = forward_fn or extract_hidden_and_head

    existing = load_topk_shards_by_id(root, shard_prefix)
    next_shard_id = _next_shard_index(root, shard_prefix)

    pending: list[Mapping[str, Any]] = []
    seen_pending: set[str] = set()
    for idx, r in enumerate(rollouts):
        if not r.get("keep_for_update", True):
            continue
        if len(r.get("token_ids") or ()) == 0:
            continue
        pid = _row_id(r, f"{shard_prefix}_{idx}")
        if pid in existing or pid in seen_pending:
            continue
        seen_pending.add(pid)
        pending.append(r)

    if not pending:
        m_path = write_topk_manifest(root, shard_prefix, top_k=top_k, temperature=temperature)
        summary = TopKShardStats(
            shard_prefix=shard_prefix,
            resumed_rows=len(existing),
            newly_scored_rows=0,
            shards_written=0,
            scored_tokens=0,
            elapsed_sec=round(time.perf_counter() - t0, 3),
            teacher_tps=0.0,
            manifest_path=str(m_path),
        ).to_dict()
        if stats_out is not None:
            stats_out.update(summary)
        return summary

    was_training = bool(getattr(model, "training", False))
    if callable(getattr(model, "eval", None)):
        model.eval()

    dev_s = str(device).lower()
    dev_type = "npu" if dev_s.startswith("npu") else ("cuda" if dev_s.startswith(("cuda", "dcu")) else "cpu")
    native_bf16 = dev_type in ("cuda", "npu") and getattr(model, "dtype", None) == tp.bfloat16
    amp_enabled = dev_type in ("cuda", "npu") and not native_bf16

    pending_sorted = sorted(
        pending,
        key=lambda r: len(r["prompt_token_ids"]) + len(r["token_ids"]),
    )
    mbs = max(1, int(micro_batch_size))
    s_cap = max(mbs, int(shard_size))
    scored_tokens = 0
    shards_written = 0
    batch_num = 0
    m_path = manifest_path_for(root, shard_prefix)

    try:
        with _inference_context(amp_enabled=amp_enabled):
            for shard_start in range(0, len(pending_sorted), s_cap):
                shard_rows = pending_sorted[shard_start : shard_start + s_cap]
                shard_pids: list[str] = []
                offsets = [0]
                tgt_parts: list[Any] = []
                ids_parts: list[Any] = []
                lps_parts: list[Any] = []

                for sub_start in range(0, len(shard_rows), mbs):
                    batch_num += 1
                    b_t0 = time.perf_counter()
                    sub = shard_rows[sub_start : sub_start + mbs]
                    full_seqs: list[list[int]] = []
                    p_lens: list[int] = []
                    r_lens: list[int] = []
                    for r in sub:
                        p_ids = [int(t) for t in r["prompt_token_ids"]]
                        r_ids = [int(t) for t in r["token_ids"]]
                        full_seqs.append(p_ids + r_ids)
                        p_lens.append(len(p_ids))
                        r_lens.append(len(r_ids))

                    max_len = max(len(s) for s in full_seqs)
                    in_m: list[list[int]] = []
                    am_m: list[list[int]] = []
                    lm_m: list[list[int]] = []
                    pos_m: list[list[int]] = []
                    cu = [0]
                    for seq, pl, rl in zip(full_seqs, p_lens, r_lens, strict=True):
                        pad = max_len - len(seq)
                        in_m.append(seq + [pad_id] * pad)
                        am_m.append([1] * len(seq) + [0] * pad)
                        lm_m.append([0] * pl + [1] * rl + [0] * pad)
                        pos_m.append(list(range(len(seq))) + [0] * pad)
                        cu.append(cu[-1] + len(seq))

                    tb = TensorBatch(
                        TrainBatch(
                            input_ids=in_m,
                            attention_mask=am_m,
                            loss_mask=lm_m,
                            position_ids=pos_m,
                            cu_seqlens=cu,
                            max_len=max_len,
                        ),
                        device=device,
                    )
                    with tp.amp.autocast(dev_type, dtype=tp.bfloat16, enabled=amp_enabled):
                        hidden, hw, hb, lscale = fwd(model, tb)
                        tgt_g, ids_g, lps_g = token_topk_logprobs_with_head(
                            hidden,
                            tb.input_ids,
                            hw,
                            top_k=int(top_k),
                            mask=tb.loss_mask,
                            head_bias=hb,
                            logit_scale=lscale,
                            temperature=float(temperature),
                            seq_chunk_size=int(chunk_tokens),
                            causal_shift=True,
                            topk_dtype=out_topk_dtype,
                        )
                    tgt_c = tgt_g.detach().to("cpu", dtype=tp.float32)
                    ids_c = ids_g.detach().to("cpu", dtype=tp.int32)
                    lps_c = lps_g.detach().to("cpu", dtype=out_topk_dtype)

                    for li, (r, pl, rl) in enumerate(zip(sub, p_lens, r_lens, strict=True)):
                        pid = _row_id(r, f"{shard_prefix}_{shard_start + sub_start + li}")
                        shard_pids.append(pid)
                        tgt_parts.append(tgt_c[li, pl : pl + rl].contiguous())
                        ids_parts.append(ids_c[li, pl : pl + rl].contiguous())
                        lps_parts.append(lps_c[li, pl : pl + rl].contiguous())
                        offsets.append(offsets[-1] + rl)

                    b_toks = sum(len(s) for s in full_seqs)
                    scored_tokens += b_toks
                    del tb, hidden, tgt_g, ids_g, lps_g
                    if callable(on_batch_done):
                        on_batch_done(
                            batch_num,
                            b_toks,
                            max(1e-6, time.perf_counter() - b_t0),
                            len(sub),
                        )

                shard_path = root / f"{shard_prefix}_shard_{next_shard_id:04d}.safetensors"
                save_topk_shard_safetensors(
                    shard_path,
                    prompt_ids=shard_pids,
                    top_k=int(top_k),
                    offsets=offsets,
                    target_logprobs_1d=tp.cat(tgt_parts, dim=0),
                    topk_ids_2d=tp.cat(ids_parts, dim=0),
                    topk_logprobs_2d=tp.cat(lps_parts, dim=0),
                )
                next_shard_id += 1
                shards_written += 1
                m_path = write_topk_manifest(
                    root, shard_prefix, top_k=top_k, temperature=temperature
                )
    finally:
        if was_training and callable(getattr(model, "train", None)):
            model.train(True)

    dt = max(1e-6, time.perf_counter() - t0)
    summary = TopKShardStats(
        shard_prefix=shard_prefix,
        resumed_rows=len(existing),
        newly_scored_rows=len(pending_sorted),
        shards_written=shards_written,
        scored_tokens=int(scored_tokens),
        elapsed_sec=round(dt, 3),
        teacher_tps=round(scored_tokens / dt, 2),
        manifest_path=str(m_path),
    ).to_dict()
    if stats_out is not None:
        stats_out.update(summary)
    return summary


__all__ = [
    "MANIFEST_SCHEMA_VERSION",
    "TopKCacheManifest",
    "TopKShardMeta",
    "TopKShardStats",
    "extract_hidden_and_head",
    "load_topk_manifest",
    "load_topk_shards_by_id",
    "manifest_path_for",
    "save_topk_shard_safetensors",
    "score_topk_sharded",
    "write_topk_manifest",
]
