# Copyright 2026 TensorPlay Authors
# SPDX-License-Identifier: Apache-2.0
"""CLI entrypoint for declarative JSON distillation, OPD, identity SFT, and DARE-TIES.

Usage::

    python -m megarl.distill --recipe path/to/recipe.json --phase teacher_rollout \\
        --base-model-path /path/to/base --teacher-model-path /path/to/teacher \\
        --output-dir /path/to/out
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
import sys

from .circuit_breaker import CircuitBreakerError
from .distill_runner import DISTILL_PHASES, DistillRecipe, run_distill_phase


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m megarl.distill",
        description="Execute a declarative JSON distillation / OPD / DARE-TIES phase.",
    )
    ap.add_argument(
        "--recipe",
        required=True,
        help="Path to declarative DistillRecipe JSON file.",
    )
    ap.add_argument(
        "--phase",
        required=True,
        choices=DISTILL_PHASES,
        help="Subprocess-isolated pipeline phase to execute.",
    )
    # Clean path overrides (override recipe.paths without editing JSON)
    ap.add_argument("--base-model-path", default=None)
    ap.add_argument("--teacher-model-path", default=None)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--scratch-dir", default=None)
    ap.add_argument("--teacher-prompts-path", default=None)
    ap.add_argument("--base-anchor-prompts-path", default=None)
    ap.add_argument("--hardcase-prompts-path", default=None)
    ap.add_argument("--opd-prompts-path", default=None)
    ap.add_argument("--identity-sft-path", default=None)
    ap.add_argument("--adapter-dir", default=None)
    ap.add_argument("--ties-opd-adapter", default=None)
    ap.add_argument("--ties-identity-adapter", default=None)

    # Clean runtime & naming overrides
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--ckpt-prefix", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--split-layer", type=int, default=None)
    ap.add_argument("--two-gpu-split", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--reasoning-effort", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--auto-intervene", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--use-accel-graph", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--dual-microbatch", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--ties-device", default=None)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    if "torch" in sys.modules:
        raise RuntimeError("external ML framework module must not be imported")
    args = build_arg_parser().parse_args(argv)
    recipe = DistillRecipe.from_json(args.recipe).with_overrides(
        base_model_path=args.base_model_path,
        teacher_model_path=args.teacher_model_path,
        output_dir=args.output_dir,
        scratch_dir=args.scratch_dir,
        teacher_prompts_path=args.teacher_prompts_path,
        base_anchor_prompts_path=args.base_anchor_prompts_path,
        hardcase_prompts_path=args.hardcase_prompts_path,
        opd_prompts_path=args.opd_prompts_path,
        identity_sft_path=args.identity_sft_path,
        adapter_dir=args.adapter_dir,
        ties_opd_adapter=args.ties_opd_adapter,
        ties_identity_adapter=args.ties_identity_adapter,
        run_id=args.run_id,
        ckpt_prefix=args.ckpt_prefix,
        device=args.device,
        split_layer=args.split_layer,
        two_gpu_split=args.two_gpu_split,
        reasoning_effort=args.reasoning_effort,
        seed=args.seed,
        auto_intervene=args.auto_intervene,
        use_accel_graph=args.use_accel_graph,
        dual_microbatch=args.dual_microbatch,
        ties_device=args.ties_device,
    )
    try:
        summary = run_distill_phase(recipe, str(args.phase))
    except CircuitBreakerError as exc:
        print(f"CIRCUIT BREAKER TRIGGERED: {exc}", file=sys.stderr, flush=True)
        return int(exc.exit_code)
    print(
        f"[MEGARL DISTILL phase={args.phase} OK] "
        f"{json.dumps(summary, ensure_ascii=False, default=str)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
