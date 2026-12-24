# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Physics-grounded world model environment & Physics-RLVR verifiable rewards for megaRL.

Bridges explicit continuous-field neural operators (``UniversalNeuralOperator``,
``PhysicsGroundedWorldModel``) with ``megaRL``'s async RL control plane:
* :class:`PhysicsFieldWorldModelBackend` implements :class:`ForkableEnvBackend`
  with instant spatial-field ``snapshot()`` / ``fork()`` for parallel GRPO /
  Flow-GRPO rollouts grounded in explicit physical fields rather than purely
  pixel/latent video dynamics.
* :class:`PhysicsInvariantSpec` and :class:`PhysicsVerifierReward` provide
  verifiable physical-law & engineering-objective rewards (**Physics-RLVR**)
  for both embodied control policies and generative engineering design loops.
"""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import tensorplay as tp

from .contracts import TrajectoryRecord
from .env import EnvResetResult, EnvStepResult
from .tools import ParsedToolCall


@dataclasses.dataclass(frozen=True, slots=True)
class PhysicsInvariantSpec:
    """Declarative physical invariants and engineering targets for Physics-RLVR."""

    channel_bounds: Mapping[int, tuple[float | None, float | None]] = dataclasses.field(
        default_factory=dict
    )
    conserved_channels: tuple[int, ...] = ()
    conservation_tol: float = 1e-2
    max_residual_norm: float | None = None
    objective_channel: int | None = None
    minimize_objective: bool = True
    objective_target: float | None = None
    objective_scale: float = 1.0
    bound_penalty_weight: float = 2.0
    conservation_penalty_weight: float = 1.0
    residual_penalty_weight: float = 1.0
    blowup_threshold: float = 1e6

    def validate(self) -> None:
        if self.conservation_tol <= 0.0 or not math.isfinite(self.conservation_tol):
            raise ValueError("conservation_tol must be finite and positive")
        if self.objective_scale <= 0.0 or not math.isfinite(self.objective_scale):
            raise ValueError("objective_scale must be finite and positive")
        if self.max_residual_norm is not None and (
            self.max_residual_norm <= 0.0 or not math.isfinite(self.max_residual_norm)
        ):
            raise ValueError("max_residual_norm must be finite and positive when set")
        if self.blowup_threshold <= 0.0 or not math.isfinite(self.blowup_threshold):
            raise ValueError("blowup_threshold must be finite and positive")
        for ch, (lo, hi) in self.channel_bounds.items():
            if ch < 0:
                raise ValueError(f"channel index must be >= 0, got {ch}")
            if lo is not None and hi is not None and lo > hi:
                raise ValueError(f"invalid channel bound [{lo}, {hi}] for channel {ch}")


@dataclasses.dataclass(frozen=True, slots=True)
class PhysicsVerificationResult:
    """Structured diagnostic output of one Physics-RLVR verification check."""

    reward: float
    passed: bool
    finite: bool
    bound_violation: float
    conservation_error: float
    residual_error: float
    objective_score: float


def verify_physics_field(
    field: tp.Tensor,
    spec: PhysicsInvariantSpec,
    *,
    initial_field: tp.Tensor | None = None,
    point_mask: tp.Tensor | None = None,
    residual: tp.Tensor | float | None = None,
) -> PhysicsVerificationResult:
    """Score a continuous physical field ``[N, C]`` or ``[1, N, C]`` against physical laws."""
    spec.validate()
    f = field.detach().float()
    if f.dim() == 3:
        f = f[0]
    if f.dim() != 2:
        raise ValueError(f"expected 2-D [N, C] or 3-D [1, N, C] field, got shape {tuple(field.shape)}")

    if point_mask is not None:
        pm = point_mask.detach().float()
        if pm.dim() == 2:
            pm = pm[0]
        valid_bool = pm > 0.5
        if valid_bool.any().item():
            f_valid = f[valid_bool]
        else:
            f_valid = f
    else:
        valid_bool = None
        f_valid = f

    is_finite = bool(tp.isfinite(f_valid).all().item())
    max_abs = float(f_valid.abs().max().item()) if is_finite and f_valid.numel() > 0 else float("inf")
    if not is_finite or max_abs > spec.blowup_threshold:
        return PhysicsVerificationResult(
            reward=-1.0,
            passed=False,
            finite=is_finite,
            bound_violation=float("inf"),
            conservation_error=float("inf"),
            residual_error=float("inf"),
            objective_score=0.0,
        )

    # 1. Channel physical bounds (e.g. non-negative density/pressure/temperature, stress ceiling)
    bound_viol = 0.0
    for ch, (lo, hi) in spec.channel_bounds.items():
        vals = f_valid[:, ch]
        if lo is not None:
            below = (float(lo) - vals).clamp(min=0.0)
            bound_viol += float(below.mean().item())
        if hi is not None:
            above = (vals - float(hi)).clamp(min=0.0)
            bound_viol += float(above.mean().item())

    # 2. Global conservation check (mass / energy / momentum integral stability)
    cons_err = 0.0
    if spec.conserved_channels and initial_field is not None:
        init_f = initial_field.detach().float()
        if init_f.dim() == 3:
            init_f = init_f[0]
        init_valid = init_f[valid_bool] if valid_bool is not None and valid_bool.any().item() else init_f
        for ch in spec.conserved_channels:
            cur_int = float(f_valid[:, ch].mean().item())
            ref_int = float(init_valid[:, ch].mean().item())
            denom = max(abs(ref_int), 1e-6)
            cons_err += abs(cur_int - ref_int) / denom
        cons_err /= len(spec.conserved_channels)

    # 3. PDE / governing-equation residual norm
    res_err = 0.0
    if residual is not None:
        if isinstance(residual, tp.Tensor):
            res_err = float(residual.detach().float().square().mean().sqrt().item())
        else:
            res_err = abs(float(residual))

    # 4. Engineering design / physical performance objective
    obj_score = 0.0
    if spec.objective_channel is not None:
        mean_val = float(f_valid[:, spec.objective_channel].mean().item())
        if spec.objective_target is not None:
            err = abs(mean_val - float(spec.objective_target)) / spec.objective_scale
            obj_score = math.exp(-err)
        else:
            signed = -mean_val if spec.minimize_objective else mean_val
            obj_score = math.tanh(signed / spec.objective_scale)

    cons_excess = max(0.0, cons_err - spec.conservation_tol)
    res_excess = (
        max(0.0, res_err - spec.max_residual_norm)
        if spec.max_residual_norm is not None
        else res_err
    )
    penalty = (
        spec.bound_penalty_weight * bound_viol
        + spec.conservation_penalty_weight * cons_excess
        + spec.residual_penalty_weight * res_excess
    )
    passed = (
        bound_viol == 0.0
        and cons_err <= spec.conservation_tol
        and (spec.max_residual_norm is None or res_err <= spec.max_residual_norm)
    )
    base = 1.0 if spec.objective_channel is None else obj_score
    reward = float(base - penalty)
    return PhysicsVerificationResult(
        reward=reward,
        passed=passed,
        finite=True,
        bound_violation=bound_viol,
        conservation_error=cons_err,
        residual_error=res_err,
        objective_score=obj_score,
    )


class PhysicsVerifierReward:
    """Physics-RLVR ``RewardFn`` scoring trajectories via a continuous-field evaluator.

    Decodes candidate design parameters or control proposals from a
    :class:`TrajectoryRecord`, runs them through ``evaluate_field`` (e.g. a
    :class:`UniversalNeuralOperator` or :class:`PhysicsFieldRuntime`), and
    verifies the resulting physical field against :class:`PhysicsInvariantSpec`.
    """

    def __init__(
        self,
        *,
        render: Callable[[Sequence[int]], str],
        evaluate_field: Callable[[str, TrajectoryRecord], Mapping[str, Any] | tp.Tensor],
        spec: PhysicsInvariantSpec,
    ) -> None:
        spec.validate()
        self.render = render
        self.evaluate_field = evaluate_field
        self.spec = spec
        self.last_result: PhysicsVerificationResult | None = None

    def score_record(self, record: TrajectoryRecord) -> PhysicsVerificationResult:
        text = self.render(record.token_ids)
        raw = self.evaluate_field(text, record)
        if isinstance(raw, tp.Tensor):
            res = verify_physics_field(raw, self.spec)
        else:
            res = verify_physics_field(
                raw["field"],
                self.spec,
                initial_field=raw.get("initial_field"),
                point_mask=raw.get("point_mask"),
                residual=raw.get("residual"),
            )
        self.last_result = res
        return res

    def __call__(self, record: TrajectoryRecord) -> float:
        return self.score_record(record).reward


class PhysicsFieldWorldModelBackend:
    """Explicit continuous-field world-model simulator implementing ``ForkableEnvBackend``.

    Wraps :class:`megainfer.contracts.physics_modules.PhysicsGroundedWorldModel`
    so imagined rollouts operate on explicit 3D mesh/point-cloud physical
    fields with instant ``snapshot()`` / ``fork()`` branching and optional
    Physics-RLVR invariant checking at every step.
    """

    def __init__(
        self,
        world_model: Any,
        *,
        initial_state_fn: Callable[[int], tuple[tp.Tensor, tp.Tensor]] | None = None,
        action_parser: Callable[[str, Sequence[ParsedToolCall]], tp.Tensor] | None = None,
        invariant_spec: PhysicsInvariantSpec | None = None,
        max_steps: int = 32,
        dt: float | None = None,
        done_threshold: float = 0.5,
    ) -> None:
        self.world_model = world_model
        self.initial_state_fn = initial_state_fn
        self.action_parser = action_parser
        self.invariant_spec = invariant_spec
        self.max_steps = int(max_steps)
        self.dt = dt
        self.done_threshold = float(done_threshold)
        self._coords: tp.Tensor | None = None
        self._field: tp.Tensor | None = None
        self._init_field: tp.Tensor | None = None
        self._step_count = 0
        self._snapshots: dict[str, tuple[tp.Tensor, tp.Tensor, tp.Tensor, int]] = {}
        self._snap_seq = 0

    def _model_device_dtype(self) -> tuple[Any, Any]:
        p = next(self.world_model.parameters())
        return p.device, p.dtype

    def _default_initial_state(self, request_id: int) -> tuple[tp.Tensor, tp.Tensor]:
        if self.initial_state_fn is not None:
            return self.initial_state_fn(request_id)
        dev, dty = self._model_device_dtype()
        op_cfg = self.world_model.config.operator
        coords = tp.zeros((1, 16, op_cfg.coord_dim), device=dev, dtype=dty)
        field = tp.zeros((1, 16, op_cfg.in_channels), device=dev, dtype=dty)
        return coords, field

    def _parse_action(
        self, action_text: str, parsed_calls: Sequence[ParsedToolCall]
    ) -> tp.Tensor:
        if self.action_parser is not None:
            return self.action_parser(action_text, parsed_calls)
        dev, dty = self._model_device_dtype()
        act_dim = int(self.world_model.config.action_dim)
        try:
            raw = json.loads(action_text)
            t = tp.tensor(raw, device=dev, dtype=dty)
            if t.dim() == 1:
                t = t.unsqueeze(0)
            return t
        except Exception:
            return tp.zeros((1, act_dim), device=dev, dtype=dty)

    def reset(
        self, prompt_ids: Sequence[int] | None = None, *, request_id: int = 0
    ) -> EnvResetResult:
        coords, field = self._default_initial_state(request_id)
        self._coords = coords.detach().clone()
        self._field = field.detach().clone()
        self._init_field = field.detach().clone()
        self._step_count = 0
        norm = float(self._field.float().norm().item())
        return EnvResetResult(
            observation=json.dumps({"physics_step": 0, "field_norm": round(norm, 5)}),
            info={
                "physics_step": 0,
                "coords_shape": list(self._coords.shape),
                "field_shape": list(self._field.shape),
            },
        )

    def step(
        self,
        action_text: str,
        *,
        parsed_calls: Sequence[ParsedToolCall] = (),
        turn: int = 0,
    ) -> EnvStepResult:
        if self._coords is None or self._field is None:
            self.reset()
        assert self._coords is not None and self._field is not None
        action = self._parse_action(action_text, parsed_calls)
        out = self.world_model.step_field(
            self._coords,
            self._field,
            action,
            dt=self.dt,
        )
        self._field = out.next_field.detach().clone()
        self._step_count += 1

        model_reward = float(out.reward[0].item()) if out.reward is not None else 0.0
        done_prob = (
            float(tp.sigmoid(out.done_logits[0]).item())
            if out.done_logits is not None
            else 0.0
        )

        ver_info: dict[str, Any] = {}
        blowup = False
        if self.invariant_spec is not None:
            ver = verify_physics_field(
                self._field, self.invariant_spec, initial_field=self._init_field
            )
            reward = ver.reward
            blowup = not ver.finite or ver.bound_violation == float("inf")
            ver_info = {
                "physics_passed": ver.passed,
                "bound_violation": ver.bound_violation,
                "conservation_error": ver.conservation_error,
            }
        else:
            reward = model_reward

        done = blowup or done_prob >= self.done_threshold
        truncated = not done and self._step_count >= self.max_steps
        field_norm = float(self._field.float().norm().item())
        obs = {
            "physics_step": self._step_count,
            "reward": round(reward, 5),
            "field_norm": round(field_norm, 5),
            **ver_info,
        }
        return EnvStepResult(
            observation=json.dumps(obs),
            reward=reward,
            done=done or truncated,
            truncated=truncated,
            info={"physics_step": self._step_count, "latency_ms": out.latency_ms, **ver_info},
        )

    def snapshot(self) -> str:
        if self._coords is None or self._field is None or self._init_field is None:
            self.reset()
        assert self._coords is not None and self._field is not None and self._init_field is not None
        self._snap_seq += 1
        sid = f"phys-snap-{self._snap_seq}"
        self._snapshots[sid] = (
            self._coords.detach().clone(),
            self._field.detach().clone(),
            self._init_field.detach().clone(),
            self._step_count,
        )
        return sid

    def fork(self, snapshot_id: str | None = None) -> PhysicsFieldWorldModelBackend:
        sid = snapshot_id if snapshot_id is not None else self.snapshot()
        if sid not in self._snapshots:
            raise KeyError(f"unknown physics world-model snapshot_id: {sid!r}")
        coords, field, init_field, step_count = self._snapshots[sid]
        child = PhysicsFieldWorldModelBackend(
            self.world_model,
            initial_state_fn=self.initial_state_fn,
            action_parser=self.action_parser,
            invariant_spec=self.invariant_spec,
            max_steps=self.max_steps,
            dt=self.dt,
            done_threshold=self.done_threshold,
        )
        child._coords = coords.detach().clone()
        child._field = field.detach().clone()
        child._init_field = init_field.detach().clone()
        child._step_count = step_count
        return child

    def close(self) -> None:
        self._snapshots.clear()
        self._coords = None
        self._field = None
        self._init_field = None


__all__ = [
    "PhysicsFieldWorldModelBackend",
    "PhysicsInvariantSpec",
    "PhysicsVerificationResult",
    "PhysicsVerifierReward",
    "verify_physics_field",
]
