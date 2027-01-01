# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Declarative live observability, quality filtering, and circuit-breaker engine.

Drives mid-flight intervention for distillation, OPD, identity SFT, and LoRA
merging strictly from JSON-serializable specs (zero custom Python callbacks).
Forwards every live event into :class:`megarl.observability.Telemetry`
(``tp_observability``) and writes fsynced JSONL / Markdown artifacts under
``observability/``.

Standard circuit-breaker exit codes:
    - ``42`` (:data:`EXIT_KL_OR_LOOP`): ``base_kl > max_base_kl_abort``,
      ``NaN``/``Inf`` loss or KL, or canary ``trunc_in_think > 0`` (preserves or
      saves the ``best`` checkpoint before aborting).
    - ``43`` (:data:`EXIT_CHUNK1_QUALITY`): Chunk-1 teacher gate breach
      (``raw_brand_leak_rate > max_raw_brand_leak_rate`` OR
      ``filtered_brand_leak_count > filtered_brand_leak_max`` OR
      ``pass_rate < min_pass_rate`` OR ``trunc_rate > max_trunc_rate``).
    - ``44`` (:data:`EXIT_UNDER_MIGRATING`): End-of-Epoch-1 under-migration
      (``canary_fail_count > 0`` AND ``topk_jsd_drop < min_topk_jsd_drop``).
    - ``45`` (:data:`EXIT_IDENTITY_UNCONVERGED`): Post-hoc ``identity_sft``
      unconverged (``final_loss >= fail_loss`` OR identity canary pass ``< 100%``).
    - ``46`` (:data:`EXIT_SCALING_MISMATCH`): Adapter scaling invariant mismatch
      (``verify_adapter_scaling`` or merged ``adapter_config.json`` check failed).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any

from .observability import MetricRegistry, Telemetry

EXIT_KL_OR_LOOP = 42
EXIT_CHUNK1_QUALITY = 43
EXIT_UNDER_MIGRATING = 44
EXIT_IDENTITY_UNCONVERGED = 45
EXIT_SCALING_MISMATCH = 46


class CircuitBreakerError(RuntimeError):
    """Raised when a live mid-flight observability gate triggers intervention."""

    def __init__(
        self,
        exit_code: int,
        gate: str,
        message: str,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(f"[{gate} exit={exit_code}] {message}")
        self.exit_code = int(exit_code)
        self.gate = str(gate)
        self.details = dict(details or {})


def split_think_and_reply(raw_text: str) -> tuple[str, str]:
    """Extract ``(think_text, visible_reply)`` from raw model generation."""
    s = str(raw_text or "").strip()
    if "<think>" in s and "</think>" in s:
        after_open = s.split("<think>", 1)[1]
        think_part, reply_part = after_open.split("</think>", 1)
        return think_part.strip(), reply_part.strip()
    if "</think>" in s:
        think_part, reply_part = s.split("</think>", 1)
        return think_part.replace("<think>", "").strip(), reply_part.strip()
    if "<think>" in s:
        return s.split("<think>", 1)[1].strip(), ""
    return "", s


_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_WORD_OR_CJK_RE = re.compile(r"[\w\u4e00-\u9fff]")
_MARKDOWN_EMPH_RE = re.compile(r"[*_`]+")


def detect_think_near_loop(
    think_text: str,
    *,
    min_span: int = 8,
    max_repeat: int = 5,
) -> tuple[bool, int, str]:
    """Detect degenerate near-loop repetition inside ``<think>`` even when closed.

    Combines normalized clause/line counting with non-overlapping sliding-window
    phrase counting (using ``min_span`` for CJK spans and ``max(min_span * 2, 16)``
    multi-word spans for pure Latin/ASCII prose to avoid false positives on long
    analytical reasoning).

    Returns ``(is_near_loop, max_repeat_count, sample_phrase)``.
    """
    text = str(think_text or "").strip()
    if not text:
        return False, 0, ""
    span = max(2, int(min_span))
    limit = max(1, int(max_repeat))
    ascii_span = max(span * 2, 16)
    best_count = 0
    best_sample = ""

    # 1. Clause/line-level exact repetition
    clause_counts: dict[str, int] = {}
    for raw_part in re.split(r"[\n。！？!?；;]+", text):
        part = re.sub(r"^[-*•\d.)、\s]+", "", raw_part).strip()
        part = re.sub(r"\s+", " ", part)
        if len(part) < span:
            continue
        has_cjk = bool(_CJK_RE.search(part))
        if not has_cjk and (len(part) < ascii_span or " " not in part):
            continue
        cnt = clause_counts.get(part, 0) + 1
        clause_counts[part] = cnt
        if cnt > best_count:
            best_count = cnt
            best_sample = part[:60]

    # 2. Non-overlapping phrase repetition (catches inline/unpunctuated loops)
    norm = re.sub(r"\s+", " ", text).strip()
    for cur_span, require_cjk in ((span, True), (ascii_span, False)):
        if len(norm) < cur_span * (limit + 1):
            continue
        min_word_chars = max(3, cur_span // 2)
        counts: dict[str, int] = {}
        last_end: dict[str, int] = {}
        for i in range(len(norm) - cur_span + 1):
            sub = norm[i : i + cur_span]
            if i < last_end.get(sub, 0):
                continue
            has_cjk = bool(_CJK_RE.search(sub))
            if require_cjk and not has_cjk:
                continue
            if not require_cjk and (has_cjk or " " not in sub):
                continue
            if len(_WORD_OR_CJK_RE.findall(sub)) < min_word_chars:
                continue
            cnt = counts.get(sub, 0) + 1
            counts[sub] = cnt
            last_end[sub] = i + cur_span
            if cnt > best_count:
                best_count = cnt
                best_sample = sub

    return (best_count > limit), best_count, best_sample


def _str_tuple(val: Any) -> tuple[str, ...]:
    if val is None:
        return ()
    if isinstance(val, str):
        return (val,) if val else ()
    return tuple(str(x) for x in val if x is not None and str(x) != "")


def _matches_any(
    text: str,
    *,
    substrings: Sequence[str] = (),
    regexes: Sequence[str] = (),
    case_insensitive: bool = True,
) -> str | None:
    """Return the first matching pattern string, or ``None``."""
    hay = text.lower() if case_insensitive else text
    for sub in substrings:
        needle = sub.lower() if case_insensitive else sub
        if needle and needle in hay:
            return f"substring:{sub}"
    flags = re.IGNORECASE if case_insensitive else 0
    for pat in regexes:
        if pat and re.search(pat, text, flags):
            return f"regex:{pat}"
    return None


def _select_scope_texts(raw: str, think: str, reply: str, scope: str) -> tuple[str, ...]:
    sc = str(scope or "reply").lower()
    if sc == "raw":
        return (raw,)
    if sc == "think":
        return (think,)
    if sc == "both":
        return (reply, think)
    return (reply,)


@dataclass(frozen=True)
class TextRuleSpec:
    """Declarative named text match rule for filtering or tagging."""

    name: str
    substrings: tuple[str, ...] = ()
    regexes: tuple[str, ...] = ()
    scope: str = "reply"
    case_insensitive: bool = True

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TextRuleSpec:
        return cls(
            name=str(data["name"]),
            substrings=_str_tuple(data.get("substrings")),
            regexes=_str_tuple(data.get("regexes")),
            scope=str(data.get("scope", "reply")),
            case_insensitive=bool(data.get("case_insensitive", True)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "substrings": list(self.substrings),
            "regexes": list(self.regexes),
            "scope": self.scope,
            "case_insensitive": self.case_insensitive,
        }


@dataclass(frozen=True)
class QualityFilterSpec:
    """Declarative rollout quality filter (zero custom Python predicates)."""

    drop_truncated: bool = True
    drop_unclosed_think: bool = True
    drop_empty_reply: bool = True
    min_reply_chars: int = 1
    max_reply_chars: int | None = None
    max_think_chars: int | None = None
    brand_leak_substrings: tuple[str, ...] = ()
    brand_leak_regexes: tuple[str, ...] = ()
    drop_brand_leaks: bool = True
    banned_substrings: tuple[str, ...] = ()
    banned_regexes: tuple[str, ...] = ()
    banned_scope: str = "both"
    named_rules: tuple[TextRuleSpec, ...] = ()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> QualityFilterSpec:
        if not data:
            return cls()
        return cls(
            drop_truncated=bool(data.get("drop_truncated", True)),
            drop_unclosed_think=bool(data.get("drop_unclosed_think", True)),
            drop_empty_reply=bool(data.get("drop_empty_reply", True)),
            min_reply_chars=int(data.get("min_reply_chars", 1)),
            max_reply_chars=(
                int(data["max_reply_chars"]) if data.get("max_reply_chars") is not None else None
            ),
            max_think_chars=(
                int(data["max_think_chars"]) if data.get("max_think_chars") is not None else None
            ),
            brand_leak_substrings=_str_tuple(data.get("brand_leak_substrings")),
            brand_leak_regexes=_str_tuple(data.get("brand_leak_regexes")),
            drop_brand_leaks=bool(data.get("drop_brand_leaks", True)),
            banned_substrings=_str_tuple(data.get("banned_substrings")),
            banned_regexes=_str_tuple(data.get("banned_regexes")),
            banned_scope=str(data.get("banned_scope", "both")),
            named_rules=tuple(
                TextRuleSpec.from_dict(r) for r in (data.get("named_rules") or ())
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "drop_truncated": self.drop_truncated,
            "drop_unclosed_think": self.drop_unclosed_think,
            "drop_empty_reply": self.drop_empty_reply,
            "min_reply_chars": self.min_reply_chars,
            "max_reply_chars": self.max_reply_chars,
            "max_think_chars": self.max_think_chars,
            "brand_leak_substrings": list(self.brand_leak_substrings),
            "brand_leak_regexes": list(self.brand_leak_regexes),
            "drop_brand_leaks": self.drop_brand_leaks,
            "banned_substrings": list(self.banned_substrings),
            "banned_regexes": list(self.banned_regexes),
            "banned_scope": self.banned_scope,
            "named_rules": [r.to_dict() for r in self.named_rules],
        }


@dataclass(frozen=True)
class Chunk1GateSpec:
    """Declarative thresholds for Gate-1 Chunk-1 teacher rollout admission (exit 43)."""

    enabled: bool = True
    gate_size: int = 64
    max_raw_brand_leak_rate: float = 0.10
    filtered_brand_leak_max: int = 0
    min_pass_rate: float = 0.60
    max_trunc_rate: float = 0.25

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> Chunk1GateSpec:
        if not data:
            return cls()
        return cls(
            enabled=bool(data.get("enabled", True)),
            gate_size=max(1, int(data.get("gate_size", 64))),
            max_raw_brand_leak_rate=float(data.get("max_raw_brand_leak_rate", 0.10)),
            filtered_brand_leak_max=int(data.get("filtered_brand_leak_max", 0)),
            min_pass_rate=float(data.get("min_pass_rate", 0.60)),
            max_trunc_rate=float(data.get("max_trunc_rate", 0.25)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "gate_size": self.gate_size,
            "max_raw_brand_leak_rate": self.max_raw_brand_leak_rate,
            "filtered_brand_leak_max": self.filtered_brand_leak_max,
            "min_pass_rate": self.min_pass_rate,
            "max_trunc_rate": self.max_trunc_rate,
        }


@dataclass(frozen=True)
class CanarySpec:
    """Declarative single-turn or multi-turn canary / diagnostic probe specification."""

    probe_id: str
    kind: str = "single"
    messages: tuple[dict[str, Any], ...] = ()
    system: str = ""
    user_turns: tuple[str, ...] = ()
    tools: tuple[dict[str, Any], ...] | None = None
    temperature: float = 0.2
    top_p: float = 0.95
    top_k: int = 20
    max_new_tokens: int | None = None
    forbidden_substrings: tuple[str, ...] = ()
    forbidden_regexes: tuple[str, ...] = ()
    forbidden_think_regexes: tuple[str, ...] = ()
    required_substrings: tuple[str, ...] = ()
    required_any_substrings: tuple[str, ...] = ()
    required_regexes: tuple[str, ...] = ()
    required_any_regexes: tuple[str, ...] = ()
    max_reply_chars: int | None = None
    min_reply_chars: int | None = None
    min_think_chars: int | None = None
    require_tool_call: bool | None = None
    required_tool_name: str | None = None
    require_closed_think: bool = True
    max_think_repeat_count: int | None = None
    case_insensitive: bool = True
    tags: tuple[str, ...] = ()
    turn_checks: tuple[dict[str, Any], ...] = ()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CanarySpec:
        pid = str(data.get("probe_id") or data.get("id") or data.get("case_id") or "probe")
        user_turns = _str_tuple(data.get("user_turns"))
        kind = str(data.get("kind") or ("multi_turn" if user_turns else "single"))
        raw_msgs = data.get("messages")
        if raw_msgs is not None:
            messages = tuple(dict(m) for m in raw_msgs)
        elif data.get("prompt") is not None:
            messages = ({"role": "user", "content": str(data["prompt"])},)
        else:
            messages = ()
        raw_tools = data.get("tools")
        tools = tuple(dict(t) for t in raw_tools) if raw_tools else None
        raw_tc = data.get("turn_checks") or ()
        turn_checks = tuple(dict(tc) for tc in raw_tc)
        return cls(
            probe_id=pid,
            kind=kind,
            messages=messages,
            system=str(data.get("system") or ""),
            user_turns=user_turns,
            tools=tools,
            temperature=float(data.get("temperature", 0.2)),
            top_p=float(data.get("top_p", 0.95)),
            top_k=int(data.get("top_k", 20)),
            max_new_tokens=(
                int(data["max_new_tokens"]) if data.get("max_new_tokens") is not None else None
            ),
            forbidden_substrings=_str_tuple(data.get("forbidden_substrings")),
            forbidden_regexes=_str_tuple(data.get("forbidden_regexes")),
            forbidden_think_regexes=_str_tuple(data.get("forbidden_think_regexes")),
            required_substrings=_str_tuple(data.get("required_substrings")),
            required_any_substrings=_str_tuple(data.get("required_any_substrings")),
            required_regexes=_str_tuple(data.get("required_regexes")),
            required_any_regexes=_str_tuple(data.get("required_any_regexes")),
            max_reply_chars=(
                int(data["max_reply_chars"]) if data.get("max_reply_chars") is not None else None
            ),
            min_reply_chars=(
                int(data["min_reply_chars"]) if data.get("min_reply_chars") is not None else None
            ),
            min_think_chars=(
                int(data["min_think_chars"]) if data.get("min_think_chars") is not None else None
            ),
            require_tool_call=(
                bool(data["require_tool_call"])
                if data.get("require_tool_call") is not None
                else None
            ),
            required_tool_name=(
                str(data["required_tool_name"])
                if data.get("required_tool_name") is not None
                else None
            ),
            require_closed_think=bool(data.get("require_closed_think", True)),
            max_think_repeat_count=(
                int(data["max_think_repeat_count"])
                if data.get("max_think_repeat_count") is not None
                else None
            ),
            case_insensitive=bool(data.get("case_insensitive", True)),
            tags=_str_tuple(data.get("tags")),
            turn_checks=turn_checks,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "probe_id": self.probe_id,
            "kind": self.kind,
            "messages": [dict(m) for m in self.messages],
            "system": self.system,
            "user_turns": list(self.user_turns),
            "tools": [dict(t) for t in self.tools] if self.tools is not None else None,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "max_new_tokens": self.max_new_tokens,
            "forbidden_substrings": list(self.forbidden_substrings),
            "forbidden_regexes": list(self.forbidden_regexes),
            "forbidden_think_regexes": list(self.forbidden_think_regexes),
            "required_substrings": list(self.required_substrings),
            "required_any_substrings": list(self.required_any_substrings),
            "required_regexes": list(self.required_regexes),
            "required_any_regexes": list(self.required_any_regexes),
            "max_reply_chars": self.max_reply_chars,
            "min_reply_chars": self.min_reply_chars,
            "min_think_chars": self.min_think_chars,
            "require_tool_call": self.require_tool_call,
            "required_tool_name": self.required_tool_name,
            "require_closed_think": self.require_closed_think,
            "max_think_repeat_count": self.max_think_repeat_count,
            "case_insensitive": self.case_insensitive,
            "tags": list(self.tags),
            "turn_checks": [dict(tc) for tc in self.turn_checks],
        }


@dataclass(frozen=True)
class ProbeSuiteSpec:
    """Declarative collection of canary/diagnostic probes plus global rules."""

    name: str = "default"
    probes: tuple[CanarySpec, ...] = ()
    probes_jsonl: str | None = None
    global_forbidden_substrings: tuple[str, ...] = ()
    global_forbidden_regexes: tuple[str, ...] = ()
    max_new_tokens: int = 1024
    batch_size: int = 8

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> ProbeSuiteSpec:
        if not data:
            return cls()
        return cls(
            name=str(data.get("name", "default")),
            probes=tuple(CanarySpec.from_dict(p) for p in (data.get("probes") or ())),
            probes_jsonl=(
                str(data["probes_jsonl"])
                if data.get("probes_jsonl") not in (None, "")
                else None
            ),
            global_forbidden_substrings=_str_tuple(data.get("global_forbidden_substrings")),
            global_forbidden_regexes=_str_tuple(data.get("global_forbidden_regexes")),
            max_new_tokens=max(1, int(data.get("max_new_tokens", 1024))),
            batch_size=max(1, int(data.get("batch_size", 8))),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "probes": [p.to_dict() for p in self.probes],
            "probes_jsonl": self.probes_jsonl,
            "global_forbidden_substrings": list(self.global_forbidden_substrings),
            "global_forbidden_regexes": list(self.global_forbidden_regexes),
            "max_new_tokens": self.max_new_tokens,
            "batch_size": self.batch_size,
        }

    def resolve_probes(self, base_dir: Path | None = None) -> tuple[CanarySpec, ...]:
        """Return inline probes plus any probes loaded from ``probes_jsonl``."""
        out: list[CanarySpec] = list(self.probes)
        if self.probes_jsonl:
            cand = Path(self.probes_jsonl)
            if not cand.is_absolute() and base_dir is not None and not cand.is_file():
                cand = base_dir / cand
            if not cand.is_file():
                raise FileNotFoundError(f"ProbeSuiteSpec probes_jsonl not found: {cand}")
            for line in cand.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if stripped:
                    out.append(CanarySpec.from_dict(json.loads(stripped)))
        return tuple(out)


def filter_rollouts(
    rows: Sequence[Mapping[str, Any]],
    spec: QualityFilterSpec,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Apply a declarative :class:`QualityFilterSpec` to rollout rows.

    Computes both ``raw_brand_leak_rate`` (across all raw rollouts before
    filtering) and ``filtered_brand_leak_count`` (across kept rows after
    filtering) so Gate-1 can tolerate rare raw ``<think>`` self-mentions while
    guaranteeing zero brand leaks survive into training data.
    """
    annotated: list[dict[str, Any]] = []
    trunc_count = 0
    raw_brand_leak_count = 0
    kept_count = 0
    rule_drop_counts: dict[str, int] = {}

    for row in rows:
        raw_text = str(row.get("text") or row.get("raw_output") or "")
        finish_reason = int(row.get("finish_reason", 1))
        think, reply = split_think_and_reply(raw_text)
        unclosed_think = ("<think>" in raw_text) and ("</think>" not in raw_text)
        reasons: list[str] = []

        is_trunc = (spec.drop_truncated and finish_reason != 0) or (
            spec.drop_unclosed_think and unclosed_think
        )
        if is_trunc:
            reasons.append("truncated_or_unclosed_think")
            trunc_count += 1

        raw_brand_hit = _matches_any(
            raw_text,
            substrings=spec.brand_leak_substrings,
            regexes=spec.brand_leak_regexes,
            case_insensitive=True,
        )
        if raw_brand_hit is not None:
            raw_brand_leak_count += 1
            if spec.drop_brand_leaks:
                reasons.append("brand_leak")
                rule_drop_counts["brand_leak"] = rule_drop_counts.get("brand_leak", 0) + 1

        if spec.drop_empty_reply and not reply:
            reasons.append("empty_reply")
            rule_drop_counts["empty_reply"] = rule_drop_counts.get("empty_reply", 0) + 1
        elif len(reply) < int(spec.min_reply_chars):
            reasons.append("reply_too_short")
            rule_drop_counts["reply_too_short"] = rule_drop_counts.get("reply_too_short", 0) + 1

        if spec.max_reply_chars is not None and len(reply) > int(spec.max_reply_chars):
            reasons.append("reply_too_long")
            rule_drop_counts["reply_too_long"] = rule_drop_counts.get("reply_too_long", 0) + 1

        if spec.max_think_chars is not None and len(think) > int(spec.max_think_chars):
            reasons.append("think_too_long")
            rule_drop_counts["think_too_long"] = rule_drop_counts.get("think_too_long", 0) + 1

        if spec.banned_substrings or spec.banned_regexes:
            for txt in _select_scope_texts(raw_text, think, reply, spec.banned_scope):
                if (
                    _matches_any(
                        txt,
                        substrings=spec.banned_substrings,
                        regexes=spec.banned_regexes,
                        case_insensitive=True,
                    )
                    is not None
                ):
                    reasons.append("banned_pattern")
                    rule_drop_counts["banned_pattern"] = (
                        rule_drop_counts.get("banned_pattern", 0) + 1
                    )
                    break

        for rule in spec.named_rules:
            for txt in _select_scope_texts(raw_text, think, reply, rule.scope):
                if (
                    _matches_any(
                        txt,
                        substrings=rule.substrings,
                        regexes=rule.regexes,
                        case_insensitive=rule.case_insensitive,
                    )
                    is not None
                ):
                    reasons.append(rule.name)
                    rule_drop_counts[rule.name] = rule_drop_counts.get(rule.name, 0) + 1
                    break

        keep = len(reasons) == 0
        if keep:
            kept_count += 1
        annotated.append(
            {
                **dict(row),
                "think": think,
                "reply": reply,
                "think_chars": len(think),
                "reply_chars": len(reply),
                "unclosed_think": unclosed_think,
                "raw_brand_leak": raw_brand_hit is not None,
                "keep": keep,
                "keep_for_update": keep,
                "filter_reasons": reasons,
            }
        )

    # Independently verify zero brand leaks survive among kept rows.
    filtered_brand_leak_count = 0
    if spec.brand_leak_substrings or spec.brand_leak_regexes:
        for row in annotated:
            if not row["keep"]:
                continue
            raw_text = str(row.get("text") or row.get("raw_output") or "")
            if (
                _matches_any(
                    raw_text,
                    substrings=spec.brand_leak_substrings,
                    regexes=spec.brand_leak_regexes,
                    case_insensitive=True,
                )
                is not None
            ):
                filtered_brand_leak_count += 1

    total = len(rows)
    denom = max(1, total)
    summary = {
        "total": total,
        "kept": kept_count,
        "dropped": total - kept_count,
        "pass_rate": round(kept_count / denom, 4),
        "trunc_count": trunc_count,
        "trunc_rate": round(trunc_count / denom, 4),
        "raw_brand_leak_count": raw_brand_leak_count,
        "raw_brand_leak_rate": round(raw_brand_leak_count / denom, 4),
        "filtered_brand_leak_count": filtered_brand_leak_count,
        "rule_drop_counts": rule_drop_counts,
    }
    return annotated, summary


def _effective_spec_for_turn(spec: CanarySpec, turn_index: int | None) -> CanarySpec:
    if turn_index is None or not spec.turn_checks:
        return spec
    override: dict[str, Any] | None = None
    for tc in spec.turn_checks:
        if int(tc.get("turn", -1)) == int(turn_index):
            override = tc
            break
    if override is None:
        return spec
    merged = spec.to_dict()
    for key, val in override.items():
        if key != "turn":
            merged[key] = val
    return CanarySpec.from_dict(merged)


def evaluate_canary_record(
    spec: CanarySpec,
    record: Mapping[str, Any],
    *,
    global_forbidden_substrings: Sequence[str] = (),
    global_forbidden_regexes: Sequence[str] = (),
    turn_index: int | None = None,
) -> dict[str, Any]:
    """Evaluate a single generated canary/probe record against a declarative spec."""
    eff = _effective_spec_for_turn(spec, turn_index)
    raw_out = str(record.get("raw_output") or record.get("text") or "")
    if "reply" in record and "think" in record:
        think = str(record.get("think") or "")
        reply = str(record.get("reply") or "")
    else:
        think, reply = split_think_and_reply(raw_out)
    unclosed = bool(
        record.get(
            "unclosed_think",
            ("<think>" in raw_out) and ("</think>" not in raw_out),
        )
    )
    failures: list[str] = []
    global_hit = False

    if eff.require_closed_think and unclosed:
        failures.append("trunc_in_think")

    think_near_loop = False
    think_repeat_count = 0
    think_repeat_sample = ""
    if eff.max_think_repeat_count is not None:
        think_near_loop, think_repeat_count, think_repeat_sample = detect_think_near_loop(
            think, max_repeat=int(eff.max_think_repeat_count)
        )
        if think_near_loop:
            failures.append(f"think_near_loop:{think_repeat_count}x:{think_repeat_sample[:32]}")

    # Global forbidden checks (reply)
    if global_forbidden_substrings or global_forbidden_regexes:
        hit = _matches_any(
            reply,
            substrings=global_forbidden_substrings,
            regexes=global_forbidden_regexes,
            case_insensitive=eff.case_insensitive,
        )
        if hit is not None:
            global_hit = True
            failures.append(f"global_forbidden:{hit}")

    # Probe-specific forbidden checks
    hit = _matches_any(
        reply,
        substrings=eff.forbidden_substrings,
        regexes=eff.forbidden_regexes,
        case_insensitive=eff.case_insensitive,
    )
    if hit is not None:
        failures.append(f"forbidden:{hit}")

    if eff.forbidden_think_regexes:
        thit = _matches_any(
            think,
            regexes=eff.forbidden_think_regexes,
            case_insensitive=eff.case_insensitive,
        )
        if thit is not None:
            failures.append(f"forbidden_think:{thit}")

    # Required substrings / regexes (ALL must match; regexes also match markdown-stripped reply)
    flags = re.IGNORECASE if eff.case_insensitive else 0
    plain_reply = _MARKDOWN_EMPH_RE.sub("", reply)
    hay = reply.lower() if eff.case_insensitive else reply
    for req in eff.required_substrings:
        needle = req.lower() if eff.case_insensitive else req
        if needle not in hay:
            failures.append(f"missing_required_substring:{req}")
    for pat in eff.required_regexes:
        if not (re.search(pat, reply, flags) or re.search(pat, plain_reply, flags)):
            failures.append(f"missing_required_regex:{pat}")

    # Required ANY substrings / regexes (AT LEAST ONE must match)
    if eff.required_any_substrings:
        if not any(
            (s.lower() if eff.case_insensitive else s) in hay for s in eff.required_any_substrings
        ):
            failures.append("missing_required_any_substring")
    if eff.required_any_regexes:
        if not any(
            re.search(p, reply, flags) or re.search(p, plain_reply, flags)
            for p in eff.required_any_regexes
        ):
            failures.append("missing_required_any_regex")

    # Length constraints
    if eff.max_reply_chars is not None and len(reply) > int(eff.max_reply_chars):
        failures.append(f"reply_chars>{eff.max_reply_chars}({len(reply)})")
    if eff.min_reply_chars is not None and len(reply) < int(eff.min_reply_chars):
        failures.append(f"reply_chars<{eff.min_reply_chars}({len(reply)})")
    if eff.min_think_chars is not None and len(think) < int(eff.min_think_chars):
        failures.append(f"think_chars<{eff.min_think_chars}({len(think)})")

    # Tool-call constraints
    has_tool_call = ("<tool_call>" in reply) or ("<tool_call>" in raw_out)
    if eff.require_tool_call is True and not has_tool_call:
        failures.append("missing_tool_call")
    elif eff.require_tool_call is False and has_tool_call:
        failures.append("forbidden_tool_call")
    if eff.required_tool_name:
        if eff.required_tool_name not in reply and eff.required_tool_name not in raw_out:
            failures.append(f"missing_tool_name:{eff.required_tool_name}")

    return {
        "probe_id": str(record.get("probe_id") or eff.probe_id),
        "passed": len(failures) == 0,
        "failures": failures,
        "global_forbidden_hit": global_hit,
        "think_chars": len(think),
        "reply_chars": len(reply),
        "unclosed_think": unclosed,
        "think_near_loop": think_near_loop,
        "think_repeat_count": think_repeat_count,
        "think_repeat_sample": think_repeat_sample,
        "has_tool_call": has_tool_call,
        "tags": list(eff.tags),
    }


def evaluate_probe_suite(
    suite: ProbeSuiteSpec,
    records: Sequence[Mapping[str, Any]],
    *,
    resolved_probes: Sequence[CanarySpec] | None = None,
) -> dict[str, Any]:
    """Evaluate a full canary or diagnostic probe suite and return a structured scorecard."""
    probes = list(resolved_probes) if resolved_probes is not None else list(suite.probes)
    by_id = {p.probe_id: p for p in probes}
    per_probe: list[dict[str, Any]] = []
    trunc_in_think_count = 0
    think_near_loop_count = 0
    global_forbidden_hits = 0
    tag_fail_counts: dict[str, int] = {}
    think_lens: list[int] = []

    for rec in records:
        pid = str(rec.get("probe_id") or "")
        spec = by_id.get(pid)
        turn_idx: int | None = None
        if spec is None and "_T" in pid:
            base_pid, turn_str = pid.rsplit("_T", 1)
            if base_pid in by_id and turn_str.isdigit():
                spec = by_id[base_pid]
                turn_idx = int(turn_str)
        if spec is None:
            spec = CanarySpec(probe_id=pid or "unknown")

        ev = evaluate_canary_record(
            spec,
            rec,
            global_forbidden_substrings=suite.global_forbidden_substrings,
            global_forbidden_regexes=suite.global_forbidden_regexes,
            turn_index=turn_idx,
        )
        per_probe.append(ev)
        think_lens.append(int(ev["think_chars"]))
        if ev["unclosed_think"]:
            trunc_in_think_count += 1
        if ev.get("think_near_loop"):
            think_near_loop_count += 1
        if ev["global_forbidden_hit"]:
            global_forbidden_hits += 1
        if not ev["passed"]:
            for tag in ev["tags"]:
                tag_fail_counts[tag] = tag_fail_counts.get(tag, 0) + 1

    total = len(per_probe)
    pass_count = sum(1 for r in per_probe if r["passed"])
    fail_count = total - pass_count
    denom = max(1, total)
    return {
        "suite": suite.name,
        "total": total,
        "pass_count": pass_count,
        "fail_count": fail_count,
        "pass_rate": round(pass_count / denom, 4),
        "score": round(float(pass_count), 3),
        "trunc_in_think_count": trunc_in_think_count,
        "trunc_in_think_rate": round(trunc_in_think_count / denom, 4),
        "think_near_loop_count": think_near_loop_count,
        "think_near_loop_rate": round(think_near_loop_count / denom, 4),
        "global_forbidden_hits": global_forbidden_hits,
        "avg_think_chars": round(sum(think_lens) / denom, 1) if think_lens else 0.0,
        "min_think_chars": min(think_lens) if think_lens else 0,
        "max_think_chars": max(think_lens) if think_lens else 0,
        "tag_fail_counts": tag_fail_counts,
        "per_probe": per_probe,
    }


@dataclass
class LiveObservabilityEngine:
    """Fsynced JSONL + Markdown live observability and circuit-breaker controller.

    Emits:
        - ``<obs_dir>/live_events.jsonl``
        - ``<obs_dir>/chunk1_teacher_samples.md``
        - ``<obs_dir>/live_canary_history.md``

    And forwards metrics into :class:`megarl.observability.Telemetry`
    (backed by ``tp_observability.MetricRegistry``).
    """

    obs_dir: Path
    run_id: str
    registry: MetricRegistry | None = None
    telemetry: Telemetry = field(init=False)
    events_path: Path = field(init=False)
    chunk1_md_path: Path = field(init=False)
    canary_md_path: Path = field(init=False)
    hardcase_md_path: Path = field(init=False)
    best_canary_score: float = field(default=-1.0, init=False)
    best_canary_step: int = field(default=0, init=False)
    best_saved: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        self.obs_dir = Path(self.obs_dir)
        self.obs_dir.mkdir(parents=True, exist_ok=True)
        self.events_path = self.obs_dir / "live_events.jsonl"
        self.chunk1_md_path = self.obs_dir / "chunk1_teacher_samples.md"
        self.canary_md_path = self.obs_dir / "live_canary_history.md"
        self.hardcase_md_path = self.obs_dir / "hardcase_samples.md"
        self.telemetry = Telemetry(path=None, registry=self.registry, prefix="megarl_distill")

    def emit(self, event_type: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Append an fsynced event to ``live_events.jsonl`` and forward into telemetry."""
        rec = {
            "ts": round(time.time(), 3),
            "run_id": self.run_id,
            "event": str(event_type),
            **dict(payload),
        }
        with open(self.events_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        self.telemetry.emit(str(event_type), run_id=self.run_id, **dict(payload))
        self._update_metrics(str(event_type), payload)
        return rec

    def _update_metrics(self, event_type: str, payload: Mapping[str, Any]) -> None:
        reg = self.telemetry.registry
        if reg is None:
            return
        try:
            if event_type == "train_step":
                reg.counter("distill_train_steps")
                if payload.get("loss") is not None:
                    reg.gauge("distill_loss", float(payload["loss"]))
                if payload.get("base_kl") is not None:
                    reg.gauge("distill_base_kl", float(payload["base_kl"]))
                if payload.get("topk_jsd") is not None:
                    reg.gauge("distill_topk_jsd", float(payload["topk_jsd"]))
            elif event_type == "canary":
                reg.counter("distill_canaries")
                if payload.get("pass_rate") is not None:
                    reg.gauge("distill_canary_pass_rate", float(payload["pass_rate"]))
                if payload.get("think_near_loop_count") is not None:
                    reg.gauge(
                        "distill_canary_think_near_loops",
                        float(payload["think_near_loop_count"]),
                    )
            elif event_type == "circuit_breaker":
                reg.counter(
                    "distill_circuit_breakers",
                    exit_code=str(payload.get("exit_code", "unknown")),
                )
        except Exception:
            pass

    def render_prometheus(self) -> str:
        return self.telemetry.render_prometheus()

    def write_chunk1_samples_md(
        self,
        summary: Mapping[str, Any],
        samples: Sequence[Mapping[str, Any]],
        *,
        max_samples: int = 5,
    ) -> Path:
        lines = [
            f"# Gate-1 Chunk-1 Teacher Rollout Samples (`run_id={self.run_id}`)",
            "",
            f"- **eff_tps**: `{summary.get('eff_tps', 0.0)}` | "
            f"**pass_rate**: `{float(summary.get('pass_rate', 0.0)):.2%}` | "
            f"**trunc_rate**: `{float(summary.get('trunc_rate', 0.0)):.2%}`",
            f"- **raw_brand_leak_rate**: `{float(summary.get('raw_brand_leak_rate', 0.0)):.2%}` "
            f"(`{summary.get('raw_brand_leak_count', 0)}/{summary.get('total', 0)}`) | "
            f"**filtered_brand_leak_count**: `{summary.get('filtered_brand_leak_count', 0)}`",
            f"- **total**: `{summary.get('total', 0)}` | **kept**: `{summary.get('kept', 0)}` | "
            f"**dropped**: `{summary.get('dropped', 0)}`",
            "",
        ]
        for idx, s in enumerate(samples[:max_samples], start=1):
            lines.extend(
                [
                    f"## Sample {idx}: `{s.get('prompt_id', s.get('id', idx))}` "
                    f"(`keep={s.get('keep')}`, `reasons={s.get('filter_reasons')}`)",
                    f"**User**: {s.get('user_preview', '')}",
                    "",
                    "**`<think>`**:",
                    "```text",
                    str(s.get("think") or "(empty)"),
                    "```",
                    "",
                    "**Visible Reply**:",
                    "```text",
                    str(s.get("reply") or "(empty)"),
                    "```",
                    "",
                ]
            )
        self.chunk1_md_path.write_text("\n".join(lines), encoding="utf-8")
        return self.chunk1_md_path

    def write_hardcase_samples_md(
        self,
        summary: Mapping[str, Any],
        samples: Sequence[Mapping[str, Any]],
        *,
        max_samples: int = 6,
    ) -> Path:
        lines = [
            f"# Hard-Case Best-of-N Winning Samples (`run_id={self.run_id}`)",
            "",
            f"- **prompts**: `{summary.get('total_prompts', 0)}` | "
            f"**best_of_n**: `{summary.get('best_of_n', 1)}` | "
            f"**accepted_prompts**: `{summary.get('accepted_prompts', 0)}` "
            f"(`{float(summary.get('acceptance_rate', 0.0)):.1%}`)",
            f"- **candidates_kept**: `{summary.get('candidates_kept', 0)}/{summary.get('total_candidates', 0)}` | "
            f"**no_sop_winners**: `{summary.get('no_sop_winners', 0)}/{summary.get('accepted_prompts', 0)}`",
            "",
            "## Per-Category Acceptance",
            "",
        ]
        by_cat = summary.get("by_category") or {}
        for cat, cinfo in sorted(by_cat.items()):
            lines.append(
                f"- `{cat}`: `{cinfo.get('accepted', 0)}/{cinfo.get('prompts', 0)}` "
                f"(`{float(cinfo.get('acceptance_rate', 0.0)):.1%}`, "
                f"no_sop=`{cinfo.get('no_sop_winners', 0)}`)"
            )
        lines.append("")

        # Round-robin across categories so every category is represented in the preview
        grouped: dict[str, list[Mapping[str, Any]]] = {}
        for s in samples:
            grouped.setdefault(str(s.get("category") or "hardcase"), []).append(s)
        selected: list[Mapping[str, Any]] = []
        cat_keys = sorted(grouped.keys())
        idx_per_cat = {k: 0 for k in cat_keys}
        while len(selected) < max_samples and cat_keys:
            progressed = False
            for k in cat_keys:
                i = idx_per_cat[k]
                if i < len(grouped[k]):
                    selected.append(grouped[k][i])
                    idx_per_cat[k] = i + 1
                    progressed = True
                    if len(selected) >= max_samples:
                        break
            if not progressed:
                break

        for idx, s in enumerate(selected, start=1):
            lines.extend(
                [
                    f"## Winner {idx}: `{s.get('prompt_id', idx)}` "
                    f"(`category={s.get('category')}`, `score={s.get('selection_score')}`, "
                    f"`has_sop={s.get('has_sop_think')}`, `reply_chars={s.get('reply_chars')}`)",
                    f"**User**: {s.get('user_preview', '')}",
                    "",
                    "**`<think>`**:",
                    "```text",
                    str(s.get("think") or "(empty)"),
                    "```",
                    "",
                    "**Visible Reply**:",
                    "```text",
                    str(s.get("reply") or "(empty)"),
                    "```",
                    "",
                ]
            )
        self.hardcase_md_path.write_text("\n".join(lines), encoding="utf-8")
        return self.hardcase_md_path

    def append_canary_md(
        self,
        *,
        step: int,
        epoch: int,
        scorecard: Mapping[str, Any],
        records: Sequence[Mapping[str, Any]],
        think_snippet_chars: int = 450,
    ) -> Path:
        ev_by_id = {
            str(e.get("probe_id") or ""): e for e in (scorecard.get("per_probe") or ())
        }
        lines = [
            f"## Step {step} (Epoch {epoch}) — "
            f"`pass={scorecard.get('pass_count')}/{scorecard.get('total')}` "
            f"(`pass_rate={float(scorecard.get('pass_rate', 0.0)):.1%}`, "
            f"`trunc_in_think={scorecard.get('trunc_in_think_count')}`, "
            f"`think_near_loop={scorecard.get('think_near_loop_count', 0)}`)",
            "",
        ]
        for r in records:
            pid = str(r.get("probe_id") or "unknown")
            ev = ev_by_id.get(pid, {})
            think_raw = str(r.get("think") or "")
            t_c = r.get("think_chars", len(think_raw))
            r_c = r.get("reply_chars", len(str(r.get("reply") or "")))
            status = "PASS" if ev.get("passed", True) else f"FAIL({ev.get('failures')})"
            if think_raw and len(think_raw) > think_snippet_chars:
                think_preview = think_raw[:think_snippet_chars] + "..."
            else:
                think_preview = think_raw or "(empty)"
            lines.extend(
                [
                    f"### `{pid}` [{status}] (think={t_c}c, reply={r_c}c)",
                    "**`<think>`**:",
                    "```text",
                    think_preview,
                    "```",
                    "**Reply**:",
                    "```text",
                    str(r.get("reply") or "(empty)"),
                    "```",
                    "",
                ]
            )
        with open(self.canary_md_path, "a", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        return self.canary_md_path

    # ---- Gate 1 (exit 43) ----
    def check_chunk1_gate(
        self,
        rows: Sequence[Mapping[str, Any]],
        filter_spec: QualityFilterSpec,
        gate_spec: Chunk1GateSpec,
        *,
        eff_tps: float = 0.0,
        auto_intervene: bool = True,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Filter Chunk-1 teacher samples, write Markdown/events, and enforce exit 43."""
        filtered, summary = filter_rollouts(rows, filter_spec)
        summary["eff_tps"] = round(float(eff_tps), 1)
        self.emit("gate1_chunk1", summary)
        self.write_chunk1_samples_md(summary, filtered)

        if not gate_spec.enabled or not auto_intervene:
            return filtered, summary

        breaches: list[str] = []
        if summary["raw_brand_leak_rate"] > float(gate_spec.max_raw_brand_leak_rate):
            breaches.append(
                f"raw_brand_leak_rate={summary['raw_brand_leak_rate']:.4f}"
                f">{gate_spec.max_raw_brand_leak_rate:.4f}"
            )
        if summary["filtered_brand_leak_count"] > int(gate_spec.filtered_brand_leak_max):
            breaches.append(
                f"filtered_brand_leak_count={summary['filtered_brand_leak_count']}"
                f">{gate_spec.filtered_brand_leak_max}"
            )
        if summary["pass_rate"] < float(gate_spec.min_pass_rate):
            breaches.append(
                f"pass_rate={summary['pass_rate']:.4f}<{gate_spec.min_pass_rate:.4f}"
            )
        if summary["trunc_rate"] > float(gate_spec.max_trunc_rate):
            breaches.append(
                f"trunc_rate={summary['trunc_rate']:.4f}>{gate_spec.max_trunc_rate:.4f}"
            )

        if breaches:
            payload = {"exit_code": EXIT_CHUNK1_QUALITY, "breaches": breaches, **summary}
            self.emit("circuit_breaker", payload)
            raise CircuitBreakerError(
                EXIT_CHUNK1_QUALITY,
                "GATE-1",
                f"Chunk-1 teacher quality gate breached: {', '.join(breaches)}",
                payload,
            )
        return filtered, summary

    # ---- Gate 2a step check (exit 42) ----
    def check_train_step_gate(
        self,
        *,
        stage: str,
        step: int,
        epoch: int,
        loss: float,
        base_kl: float | None,
        topk_jsd: float,
        grad_norm: float,
        lr_a: float,
        lr_b: float,
        eff_tps: float,
        vram_gb: float,
        max_base_kl_abort: float,
        auto_intervene: bool = True,
        save_best_cb: Callable[..., Any] | None = None,
    ) -> None:
        """Emit step telemetry and enforce NaN/Inf/KL explosion abort (exit 42)."""
        kl_measured = base_kl is not None
        kl_finite = (not kl_measured) or math.isfinite(float(base_kl))
        self.emit(
            "train_step",
            {
                "stage": stage,
                "step": int(step),
                "epoch": int(epoch),
                "loss": round(loss, 6) if math.isfinite(loss) else None,
                "base_kl": (
                    round(float(base_kl), 6) if (kl_measured and kl_finite) else None
                ),
                "topk_jsd": round(topk_jsd, 6) if math.isfinite(topk_jsd) else None,
                "grad_norm": round(grad_norm, 5) if math.isfinite(grad_norm) else None,
                "lr_A": lr_a,
                "lr_B": lr_b,
                "eff_tps": round(eff_tps, 1),
                "vram_gb": vram_gb,
            },
        )
        if not auto_intervene:
            return
        tripped = (
            (not math.isfinite(loss))
            or (not kl_finite)
            or (kl_measured and float(base_kl) > float(max_base_kl_abort))
        )
        if tripped:
            if not self.best_saved and callable(save_best_cb):
                save_best_cb(step=step, metrics={"reason": "pre_abort_best_fallback", "step": step})
                self.best_saved = True
            details = {
                "exit_code": EXIT_KL_OR_LOOP,
                "reason": "kl_or_nan",
                "stage": stage,
                "step": int(step),
                "loss": loss if math.isfinite(loss) else str(loss),
                "base_kl": (
                    float(base_kl)
                    if (kl_measured and kl_finite)
                    else (str(base_kl) if kl_measured else None)
                ),
                "max_base_kl_abort": float(max_base_kl_abort),
                "best_saved": self.best_saved,
                "best_step": self.best_canary_step,
            }
            self.emit("circuit_breaker", details)
            raise CircuitBreakerError(
                EXIT_KL_OR_LOOP,
                "GATE-2A",
                f"Step {step}: loss={loss} base_kl={base_kl} exceeded max_base_kl_abort={max_base_kl_abort}",
                details,
            )

    # ---- Gate 2a canary + Gate 2b under-migration (exit 42 / 44) ----
    def check_canary_gate(
        self,
        *,
        stage: str,
        step: int,
        epoch: int,
        suite: ProbeSuiteSpec,
        records: Sequence[Mapping[str, Any]],
        resolved_probes: Sequence[CanarySpec] | None = None,
        is_epoch1_end: bool = False,
        step1_topk_jsd: float | None = None,
        recent_topk_jsd: float | None = None,
        min_topk_jsd_drop: float = 0.15,
        auto_intervene: bool = True,
        save_best_cb: Callable[..., Any] | None = None,
    ) -> dict[str, Any]:
        """Evaluate live canary records, persist best checkpoint, and enforce exit 42 / 44."""
        scorecard = evaluate_probe_suite(suite, records, resolved_probes=resolved_probes)
        self.emit(
            "canary",
            {
                "stage": stage,
                "step": int(step),
                "epoch": int(epoch),
                **{k: v for k, v in scorecard.items() if k != "per_probe"},
            },
        )
        self.append_canary_md(step=step, epoch=epoch, scorecard=scorecard, records=records)

        trunc_cnt = int(scorecard["trunc_in_think_count"])
        loop_cnt = int(scorecard.get("think_near_loop_count", 0))
        if (
            trunc_cnt == 0
            and loop_cnt == 0
            and float(scorecard["score"]) > self.best_canary_score
        ):
            self.best_canary_score = float(scorecard["score"])
            self.best_canary_step = int(step)
            if callable(save_best_cb):
                save_best_cb(step=step, metrics=scorecard)
                self.best_saved = True

        if auto_intervene and (trunc_cnt > 0 or loop_cnt > 0):
            if not self.best_saved and callable(save_best_cb):
                save_best_cb(step=step, metrics={"reason": "pre_abort_best_fallback", "step": step})
                self.best_saved = True
            reason = "canary_trunc_in_think" if trunc_cnt > 0 else "canary_think_near_loop"
            details = {
                "exit_code": EXIT_KL_OR_LOOP,
                "reason": reason,
                "stage": stage,
                "step": int(step),
                "trunc_in_think_count": trunc_cnt,
                "think_near_loop_count": loop_cnt,
                "best_saved": self.best_saved,
                "best_step": self.best_canary_step,
            }
            self.emit("circuit_breaker", details)
            raise CircuitBreakerError(
                EXIT_KL_OR_LOOP,
                "GATE-2A",
                f"Canary detected trunc_in_think={trunc_cnt}, think_near_loop={loop_cnt} "
                f"at step={step} (best_step={self.best_canary_step})",
                details,
            )

        if (
            auto_intervene
            and is_epoch1_end
            and min_topk_jsd_drop is not None
            and float(min_topk_jsd_drop) > 0.0
            and step1_topk_jsd is not None
            and recent_topk_jsd is not None
            and step1_topk_jsd > 1e-6
        ):
            drop_frac = (float(step1_topk_jsd) - float(recent_topk_jsd)) / float(step1_topk_jsd)
            if int(scorecard["fail_count"]) > 0 and drop_frac < float(min_topk_jsd_drop):
                details = {
                    "exit_code": EXIT_UNDER_MIGRATING,
                    "reason": "under_migrating",
                    "stage": stage,
                    "step": int(step),
                    "canary_fail_count": int(scorecard["fail_count"]),
                    "step1_topk_jsd": round(float(step1_topk_jsd), 6),
                    "recent_topk_jsd": round(float(recent_topk_jsd), 6),
                    "topk_jsd_drop": round(drop_frac, 4),
                    "min_topk_jsd_drop": float(min_topk_jsd_drop),
                }
                self.emit("circuit_breaker", details)
                raise CircuitBreakerError(
                    EXIT_UNDER_MIGRATING,
                    "GATE-2B",
                    f"End of Epoch 1 under-migration: canary_fail_count={scorecard['fail_count']} "
                    f"& topk_jsd_drop={drop_frac:.1%} < {min_topk_jsd_drop:.1%}",
                    details,
                )

        return scorecard

    # ---- Gate 4a identity convergence (exit 45) ----
    def check_identity_convergence_gate(
        self,
        *,
        final_loss: float,
        fail_loss: float,
        canary_scorecard: Mapping[str, Any] | None = None,
        auto_intervene: bool = True,
    ) -> dict[str, Any]:
        """Enforce post-hoc ``identity_sft`` loss & 100% identity canary convergence (exit 45)."""
        pass_rate = (
            float(canary_scorecard.get("pass_rate", 1.0))
            if canary_scorecard is not None
            else 1.0
        )
        fail_count = (
            int(canary_scorecard.get("fail_count", 0))
            if canary_scorecard is not None
            else 0
        )
        summary = {
            "final_loss": round(float(final_loss), 5) if math.isfinite(final_loss) else None,
            "fail_loss": float(fail_loss),
            "identity_canary_pass_rate": pass_rate,
            "identity_canary_fail_count": fail_count,
        }
        self.emit("identity_canary", summary)
        if auto_intervene and (
            (not math.isfinite(final_loss))
            or float(final_loss) >= float(fail_loss)
            or fail_count > 0
            or pass_rate < 1.0
        ):
            details = {"exit_code": EXIT_IDENTITY_UNCONVERGED, "reason": "identity_unconverged", **summary}
            self.emit("circuit_breaker", details)
            raise CircuitBreakerError(
                EXIT_IDENTITY_UNCONVERGED,
                "GATE-4A",
                f"Identity SFT failed convergence gate: final_loss={final_loss:.4f} "
                f"(need <{fail_loss}) or canary_pass_rate={pass_rate:.1%} (need 100%)",
                details,
            )
        return summary

    # ---- Gate 4b adapter scaling invariant (exit 46) ----
    def check_adapter_scaling_gate(
        self,
        adapter_state: Any,
        adapter_dir: Path | str,
        *,
        auto_intervene: bool = True,
    ) -> float:
        """Verify runtime ``LoRAState`` scaling matches ``adapter_config.json`` (exit 46)."""
        from megatrain.lora import verify_adapter_scaling

        adir = Path(adapter_dir)
        try:
            actual = float(verify_adapter_scaling(adapter_state, adir))
        except Exception as exc:
            details = {
                "exit_code": EXIT_SCALING_MISMATCH,
                "reason": "adapter_scaling_mismatch",
                "adapter_dir": str(adir),
                "error": str(exc),
            }
            self.emit("circuit_breaker", details)
            if auto_intervene:
                raise CircuitBreakerError(
                    EXIT_SCALING_MISMATCH,
                    "GATE-4B",
                    f"Adapter scaling invariant failed for {adir}: {exc}",
                    details,
                ) from exc
            return -1.0
        return actual

    def check_merged_adapter_config(
        self,
        anchor_dir: Path | str,
        merged_dir: Path | str,
        *,
        auto_intervene: bool = True,
    ) -> dict[str, Any]:
        """Verify merged ``adapter_config.json`` preserves exact anchor scaling (exit 46)."""
        anchor_cfg = json.loads(
            (Path(anchor_dir) / "adapter_config.json").read_text(encoding="utf-8")
        )
        merged_cfg = json.loads(
            (Path(merged_dir) / "adapter_config.json").read_text(encoding="utf-8")
        )
        anchor_alpha = float(anchor_cfg["lora_alpha"])
        anchor_r = int(anchor_cfg["r"])
        anchor_rslora = bool(anchor_cfg.get("use_rslora", False))
        expected_scaling = (
            anchor_alpha / math.sqrt(float(anchor_r))
            if anchor_rslora
            else anchor_alpha / float(anchor_r)
        )
        merged_alpha = float(merged_cfg["lora_alpha"])
        merged_r = int(merged_cfg["r"])
        merged_rslora = bool(merged_cfg.get("use_rslora", False))
        merged_scaling = (
            merged_alpha / math.sqrt(float(merged_r))
            if merged_rslora
            else merged_alpha / float(merged_r)
        )
        info = {
            "anchor_alpha": anchor_alpha,
            "merged_alpha": merged_alpha,
            "anchor_r": anchor_r,
            "merged_r": merged_r,
            "anchor_use_rslora": anchor_rslora,
            "merged_use_rslora": merged_rslora,
            "expected_scaling": round(expected_scaling, 6),
            "merged_scaling": round(merged_scaling, 6),
        }
        if abs(merged_alpha - anchor_alpha) > 1e-6 or abs(merged_scaling - expected_scaling) > 1e-6:
            details = {
                "exit_code": EXIT_SCALING_MISMATCH,
                "reason": "merged_scaling_mismatch",
                **info,
            }
            self.emit("circuit_breaker", details)
            if auto_intervene:
                raise CircuitBreakerError(
                    EXIT_SCALING_MISMATCH,
                    "GATE-4B",
                    f"Merged adapter scaling mismatch: {info}",
                    details,
                )
        else:
            self.emit("ties_merge_verified", info)
        return info


__all__ = [
    "CanarySpec",
    "Chunk1GateSpec",
    "CircuitBreakerError",
    "EXIT_CHUNK1_QUALITY",
    "EXIT_IDENTITY_UNCONVERGED",
    "EXIT_KL_OR_LOOP",
    "EXIT_SCALING_MISMATCH",
    "EXIT_UNDER_MIGRATING",
    "LiveObservabilityEngine",
    "ProbeSuiteSpec",
    "QualityFilterSpec",
    "TextRuleSpec",
    "detect_think_near_loop",
    "evaluate_canary_record",
    "evaluate_probe_suite",
    "filter_rollouts",
    "split_think_and_reply",
]
