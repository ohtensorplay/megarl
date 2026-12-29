"""Production trainer: real TensorPlay forward/backward, grad accumulation,
staleness enforcement and checkpoint/resume. No fake tensors or optimizers."""

import dataclasses
import math

import tensorplay as tp

from megarl.batching import collate, from_trajectory
from megarl.contracts import TrajectoryRecord
from megarl.controller import Controller, ControllerConfig, Prompt
from megarl.trainer import TensorPlayTrainer, TrainerConfig


class TinyPolicy(tp.nn.Module):
    def __init__(self, vocab: int = 8, hidden: int = 8) -> None:
        super().__init__()
        self.emb = tp.nn.Embedding(vocab, hidden)
        self.head = tp.nn.Linear(hidden, vocab)

    def forward(self, input_ids):
        return self.head(self.emb(input_ids))


def make_batch(n: int = 2, versions=(0, 0)):
    records = [
        TrajectoryRecord(i + 1, 2, [3, 4], [-0.2, -0.4], [], list(versions), 1.0, 0, None)
        for i in range(n)
    ]
    return collate([from_trajectory(r, [1, 2]) for r in records])


def make_trainer(**kwargs):
    tp.manual_seed(1234)
    cfg = TrainerConfig(**kwargs)
    return TensorPlayTrainer(TinyPolicy(), cfg)


def test_real_step_produces_gradients_and_updates_weights():
    trainer = make_trainer()
    before = trainer.policy.head.weight.detach().clone()
    metrics = trainer.update(make_batch(), [1.0, -1.0], dry_run=True)
    assert trainer.policy.head.weight.grad is not None
    assert any(abs(float(v)) > 0 for v in trainer.policy.head.weight.grad.flatten().tolist())
    assert math.isfinite(metrics["train/loss"])
    trainer.update(make_batch(), [1.0, -1.0])
    after = trainer.policy.head.weight.detach()
    delta = float((after - before).abs().sum())
    assert delta > 0, "optimizer step must change real parameters"
    assert trainer.step_count == 1


def test_gradient_accumulation_matches_single_batch():
    def grads(accum: int):
        trainer = make_trainer(gradient_accumulation_steps=accum)
        trainer.set_version(0)
        trainer.update(make_batch(4), [1.0, -1.0, 1.0, -1.0], dry_run=True)
        return [float(v) for v in trainer.policy.head.weight.grad.flatten().tolist()]

    single, accumulated = grads(1), grads(2)
    assert len(single) == len(accumulated)
    worst = max(abs(a - b) for a, b in zip(single, accumulated))
    assert worst < 1e-4, f"grad accumulation mismatch: {worst}"


def test_stale_tokens_are_masked_out_of_the_loss():
    trainer = make_trainer(max_offpolicy_tokens=1)
    trainer.set_version(10)  # every token from version 0 is stale
    batch = dataclasses.replace(
        make_batch(versions=(0, 0)), versions=[[10, 10, 0, 0], [10, 10, 0, 0]]
    )
    metrics = trainer.update(batch, [1.0, -1.0], dry_run=True)
    grad = trainer.policy.head.weight.grad
    worst = max(abs(float(v)) for v in grad.flatten().tolist())
    assert worst < 1e-6, f"stale tokens must not contribute gradients: {worst}"
    assert math.isclose(metrics["train/loss"], 0.0, abs_tol=1e-6)


def test_checkpoint_resume_restores_weights_version_and_rng(tmp_path):
    trainer = make_trainer()
    trainer.update(make_batch(), [1.0, -1.0])
    expected = [float(v) for v in trainer.policy.head.weight.detach().flatten().tolist()]
    path = trainer.save_checkpoint(
        tmp_path / "v1", version=7, accepted_tokens=123, reward_stats={"mean": 0.5}
    )
    assert (path / "manifest.json").exists()
    fresh = make_trainer()
    state = fresh.load_checkpoint(path)
    actual = [float(v) for v in fresh.policy.head.weight.detach().flatten().tolist()]
    assert actual == expected
    assert state["version"] == 7 and state["accepted_tokens"] == 123
    assert state["reward_stats"] == {"mean": 0.5}


def test_checkpoint_detects_corruption(tmp_path):
    trainer = make_trainer()
    path = trainer.save_checkpoint(tmp_path / "v1", version=1)
    dcp_files = sorted((path / "dcp").glob("*.mega"))
    assert dcp_files
    dcp_files[0].write_bytes(b"corrupted")
    try:
        make_trainer().load_checkpoint(path)
    except ValueError as exc:
        assert "checksum mismatch" in str(exc)
    else:
        raise AssertionError("corrupted checkpoint was accepted")


def test_custom_forward_receives_the_full_tensor_batch():
    seen = {}

    def forward(model, tensors):
        seen["batch"] = tensors
        return model(tensors.input_ids)

    trainer = TensorPlayTrainer(TinyPolicy(), TrainerConfig(), forward_fn=forward)
    metrics = trainer.update(make_batch(), [1.0, -1.0], dry_run=True)
    assert math.isfinite(metrics["train/loss"])
    batch = seen["batch"]
    # RL-only fields and the core fields are both available to the forward.
    for field in ("input_ids", "attention_mask", "loss_mask", "cu_seqlens", "versions"):
        assert hasattr(batch, field), field


def test_compile_with_custom_forward_is_rejected():
    try:
        TensorPlayTrainer(
            TinyPolicy(),
            TrainerConfig(compile_policy=True),
            forward_fn=lambda model, tensors: model(tensors.input_ids),
        )
    except ValueError as exc:
        assert "compile_policy" in str(exc)
    else:
        raise AssertionError("a compiled custom forward is not supported")


def test_controller_runs_a_real_trainer(tmp_path):
    class Rollout:
        def generate(self, request):
            for i in range(request.n):
                yield TrajectoryRecord(
                    request.request_id, 2, [3, 4 + i], [-0.2, -0.4], [],
                    [request.policy_version] * 2, None, 0, None,
                )

        def reload_weights(self, path, expected_digest=None):
            pass

    trainer = make_trainer(checkpoint_dir=str(tmp_path))
    controller = Controller(
        ControllerConfig(group_size=2, max_tokens_per_batch=64, checkpoint_every=1),
        rollout=Rollout(),
        reward_fn=lambda record: 1.0 if record.token_ids[-1] % 2 else 0.0,
        trainer=trainer,
    )
    result = controller.step([Prompt(1, [1, 2])])
    assert result is not None and result.version == 1
    assert math.isfinite(result.trainer_metrics["train/loss"])
    assert (tmp_path / "version_1" / "manifest.json").exists()


def test_micro_batch_size_bounds_forward_and_ref_batch_and_matches_full_batch():
    def _varlen_batch():
        records = [
            TrajectoryRecord(
                i + 1,
                2,
                [3, 4] + ([5] * (i % 3)),
                [-2.0, -2.0] + ([-2.0] * (i % 3)),
                [],
                [0] * (2 + (i % 3)),
                1.0 if i % 2 == 0 else -1.0,
                0,
                None,
            )
            for i in range(8)
        ]
        return collate([from_trajectory(r, [1, 2]) for r in records])

    batch = _varlen_batch()
    adv = [1.0, -1.0, 0.5, -0.5, 1.0, -1.0, 0.25, -0.25]

    class RefSwapContext:
        def __init__(self):
            self.enters = 0
            self.exits = 0
            self.active = False

        def __enter__(self):
            self.enters += 1
            self.active = True
            return self

        def __exit__(self, exc_type, exc, tb):
            self.exits += 1
            self.active = False

    def _run(mbs):
        tp.manual_seed(42)
        policy = TinyPolicy()
        # Simulate an eval phase leaving policy in eval() before RL update.
        policy.eval()
        fwd_shapes = []
        ref_shapes = []
        ref_ctx = RefSwapContext()

        def fwd(model, tensors):
            assert model.training, "policy must be in train mode during update()"
            fwd_shapes.append(tuple(int(d) for d in tensors.input_ids.shape))
            return model(tensors.input_ids)

        def ref_fwd(holder, tensors):
            assert holder.active, "context-manager ref_model must be entered"
            ref_shapes.append(tuple(int(d) for d in tensors.input_ids.shape))
            return policy(tensors.input_ids)

        cfg = TrainerConfig(
            loss_type="dr_grpo",
            micro_batch_size=mbs,
            kl_coef=0.025,
            kl_type="low_var_kl",
            entropy_coef=0.001,
            delta=3.0,
            max_completion_length=6,
        )
        trainer = TensorPlayTrainer(
            policy, cfg, forward_fn=fwd, ref_model=ref_ctx, ref_fn=ref_fwd
        )
        metrics = trainer.update(batch, adv, kl_coef=0.025, dry_run=True)
        grads = [float(v) for v in policy.head.weight.grad.flatten().tolist()]
        return metrics, grads, fwd_shapes, ref_shapes, ref_ctx

    m_full, g_full, fwd_full, ref_full, _ = _run(None)
    m_mb1, g_mb1, fwd_mb1, ref_mb1, ctx1 = _run(1)
    m_mb2, g_mb2, fwd_mb2, ref_mb2, ctx2 = _run(2)

    assert fwd_full == [(8, 6)] and ref_full == [(8, 6)]
    assert len(fwd_mb1) == 8 and all(b == 1 for b, _ in fwd_mb1)
    assert len(ref_mb1) == 8 and all(b == 1 for b, _ in ref_mb1)
    # Trimming short sequences reduces sequence length below full batch max_len=6.
    assert any(seq_l < 6 for _, seq_l in fwd_mb1)
    assert ctx1.enters == 1 and ctx1.exits == 1
    assert len(fwd_mb2) == 4 and all(b <= 2 for b, _ in fwd_mb2)
    assert len(ref_mb2) == 4 and all(b <= 2 for b, _ in ref_mb2)
    assert ctx2.enters == 1 and ctx2.exits == 1

    assert math.isclose(m_full["train/loss"], m_mb1["train/loss"], abs_tol=1e-4)
    assert math.isclose(m_full["train/loss"], m_mb2["train/loss"], abs_tol=1e-4)
    assert max(abs(a - b) for a, b in zip(g_full, g_mb1)) < 1e-4
    assert max(abs(a - b) for a, b in zip(g_full, g_mb2)) < 1e-4


def test_controller_uses_generate_batch_when_available():
    calls = []

    class BatchedRollout:
        def generate(self, request):
            raise AssertionError("generate_batch should be used for >1 prompts")

        def generate_batch(self, requests):
            calls.append([r.request_id for r in requests])
            return [
                [
                    TrajectoryRecord(
                        req.request_id,
                        len(req.prompt_token_ids),
                        [3, 4 + i],
                        [-0.2, -0.4],
                        [],
                        [req.policy_version] * 2,
                        None,
                        0,
                        None,
                    )
                    for i in range(req.n)
                ]
                for req in requests
            ]

        def reload_weights(self, path, expected_digest=None):
            pass

    trainer = make_trainer(loss_type="dr_grpo", micro_batch_size=1)
    controller = Controller(
        ControllerConfig(group_size=2, consumer_batch_size=2, max_tokens_per_batch=128),
        rollout=BatchedRollout(),
        reward_fn=lambda record: 1.0 if record.token_ids[-1] % 2 else 0.0,
        trainer=trainer,
    )
    res = controller.step([Prompt(10, [1, 2]), Prompt(20, [1, 2, 3])])
    assert res is not None and res.groups == 2
    assert calls == [[10, 20]]
    assert math.isfinite(res.trainer_metrics["train/loss"])
