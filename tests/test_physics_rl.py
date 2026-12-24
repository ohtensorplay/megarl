# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for megaRL physics-grounded world model backend and Physics-RLVR verifier."""

from __future__ import annotations

import json

import pytest
import tensorplay as tp
from megainfer.contracts import NeuralOperatorGeometry, PhysicsWorldModelGeometry
from megainfer.contracts.physics_modules import (
    PhysicsGroundedWorldModel,
    UniversalNeuralOperator,
)

from megarl import (
    PhysicsFieldWorldModelBackend,
    PhysicsInvariantSpec,
    PhysicsVerifierReward,
    TrajectoryRecord,
    verify_physics_field,
)


def test_verify_physics_field_bounds_conservation_and_objective():
    init = tp.tensor([[1.0, 2.0], [1.0, 4.0], [1.0, 6.0]])
    good = tp.tensor([[1.0, 1.5], [1.0, 3.5], [1.0, 5.5]])
    bad_bounds = tp.tensor([[-0.5, 1.5], [1.0, 3.5], [1.0, 5.5]])

    spec = PhysicsInvariantSpec(
        channel_bounds={0: (0.0, 10.0)},
        conserved_channels=(0,),
        conservation_tol=0.05,
        max_residual_norm=0.1,
        objective_channel=1,
        minimize_objective=True,
        objective_scale=5.0,
    )
    res_good = verify_physics_field(good, spec, initial_field=init, residual=0.02)
    res_bad = verify_physics_field(bad_bounds, spec, initial_field=init, residual=0.5)
    assert res_good.passed is True
    assert res_bad.passed is False
    assert res_good.reward > res_bad.reward
    assert res_bad.bound_violation > 0.0


def test_physics_verifier_reward_with_neural_operator():
    if not hasattr(tp.nn.functional, "physics_attention"):
        pytest.skip("tensorplay.nn.functional.physics_attention not in installed wheel")
    tp.manual_seed(5)
    geom = NeuralOperatorGeometry(
        coord_dim=3,
        in_channels=2,
        out_channels=2,
        hidden_dim=16,
        num_layers=1,
        num_heads=4,
        num_slices=4,
    )
    op = UniversalNeuralOperator(geom)
    coords = tp.randn((1, 12, 3))

    def eval_design(text: str, _rec: TrajectoryRecord):
        params = json.loads(text)
        feats = tp.full((1, 12, 2), float(params["alpha"]))
        with tp.inference_mode():
            pred = op(coords, feats)
        return {"field": pred, "residual": 0.01}

    reward_fn = PhysicsVerifierReward(
        render=lambda toks: json.dumps({"alpha": sum(toks) / 10.0}),
        evaluate_field=eval_design,
        spec=PhysicsInvariantSpec(
            channel_bounds={0: (-5.0, 5.0)},
            max_residual_norm=0.05,
            objective_channel=1,
            minimize_objective=True,
        ),
    )
    rec = TrajectoryRecord(
        request_id=1,
        prompt_len=2,
        token_ids=[3, 4],
        logprobs=[-0.1, -0.2],
        top_logprobs=[[], []],
        policy_versions=[0, 0],
        reward=None,
        finish_reason=0,
        payload_handle=None,
    )
    score = reward_fn(rec)
    assert isinstance(score, float)
    assert reward_fn.last_result is not None
    assert reward_fn.last_result.finite is True


def test_physics_field_world_model_backend_snapshot_and_fork():
    if not hasattr(tp.nn.functional, "physics_attention"):
        pytest.skip("tensorplay.nn.functional.physics_attention not in installed wheel")
    tp.manual_seed(9)
    wm = PhysicsGroundedWorldModel(
        PhysicsWorldModelGeometry(
            operator=NeuralOperatorGeometry(
                coord_dim=3,
                in_channels=3,
                out_channels=3,
                hidden_dim=16,
                num_layers=1,
                num_heads=4,
                num_slices=4,
            ),
            action_dim=2,
            residual_step=True,
            predict_reward=True,
            predict_done=True,
        )
    )
    backend = PhysicsFieldWorldModelBackend(
        wm,
        initial_state_fn=lambda _rid: (tp.randn((1, 10, 3)), tp.ones((1, 10, 3))),
        invariant_spec=PhysicsInvariantSpec(channel_bounds={0: (-100.0, 100.0)}),
        max_steps=8,
    )
    reset_res = backend.reset(request_id=0)
    assert reset_res.info["physics_step"] == 0

    step1 = backend.step("[0.2, -0.1]")
    assert step1.info["physics_step"] == 1
    sid = backend.snapshot()

    branch_a = backend.fork(sid)
    branch_b = backend.fork(sid)
    res_a = branch_a.step("[1.0, 0.0]")
    res_b = branch_b.step("[-1.0, 0.5]")

    assert res_a.info["physics_step"] == 2
    assert res_b.info["physics_step"] == 2
    # Different actions from the same snapshot must yield distinct physical fields.
    assert not tp.allclose(branch_a._field, branch_b._field)
    backend.close()
    branch_a.close()
    branch_b.close()
