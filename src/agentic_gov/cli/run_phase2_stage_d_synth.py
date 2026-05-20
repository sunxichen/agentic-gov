"""Stage D full synthesis CLI.

Single parameterized entry for the rolling P0 → P1 → P2 → P3 synthesis plan.
Each invocation runs ONE batch of ONE phase, evaluates halt criteria against
a frozen Stage C baseline, writes per-batch artifacts, and exits with a code
that reflects the halt tier.

Usage (single batch):

    uv run python -m agentic_gov.cli.run_phase2_stage_d_synth run \\
      --phase p0_calibration \\
      --config phase2/stage_d_configs/p0_calibration.yaml \\
      --run-dir phase2/runs/stage_d_full_2026-05-19 \\
      --baseline-run-dir docs/thoughts/phase2-stage-c-gate-frozen/run_01_800_2026-05-18 \\
      --batch-index 0

Usage (final merge after all phases complete):

    uv run python -m agentic_gov.cli.run_phase2_stage_d_synth merge \\
      --run-dir phase2/runs/stage_d_full_2026-05-19 \\
      --baseline-run-dir docs/thoughts/phase2-stage-c-gate-frozen/run_01_800_2026-05-18

Exit codes:
    0 — batch completed (no fatal halt); advisory warnings may be present
    2 — fatal halt tripped and --halt-on-drift is true (default)
    3 — configuration / IO error before synthesis started
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import random
import sys
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import agentic_gov.task_types.housing_fund  # noqa: F401  (registry side-effect)
from agentic_gov.adversarial_seed_generator import build_adversarial_seed
from agentic_gov.cli.run_phase2_stage_b_pilot import _persona_for
from agentic_gov.cli.run_phase2_u13_live_smoke import _load_dotenv
from agentic_gov.constants import CONCEPT_TO_TASK_TYPE, DECISION_CONCEPT_DENSITY
from agentic_gov.contrast_pair_generator import generate_all_contrast_pairs
from agentic_gov.entity_preserving.production_rewriter import (
    NaturalizedPairBatchConfig,
    ProductionNaturalizedRewriter,
    generate_naturalized_pairs,
)
from agentic_gov.release import STREAM1_FILES, write_stream1_split
from agentic_gov.release.stage_d_halt import (
    BaselineMetrics,
    HaltDecision,
    collect_metrics_from_batch_dir,
    evaluate_halt,
    load_baseline_metrics,
    write_halt_report,
)
from agentic_gov.release.stage_d_synth_config import (
    PhaseConfig,
    StageDConfigError,
    load_phase_config,
)
from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.synthesis.batch_runner import (
    DEFAULT_JUDGE_PROMPT,
    TeacherRuntime,
    VerifierRuntime,
    load_trajectory_records,
    run_l3_gate,
    run_synthesis_batch,
    run_verifier_gate,
)
from agentic_gov.task_factory.entrypoints import build_task

logger = logging.getLogger("stage_d_synth")

EXIT_OK = 0
EXIT_FATAL_HALT = 2
EXIT_CONFIG_ERROR = 3

# Deterministic ordering of main concepts so p3_main batches can be sliced by
# --batch-index without re-shuffling. DC-31 is the truth-grounding overlay and
# is excluded from pure-main bulk fill (Stage B handles it separately).
_MAIN_CONCEPT_ORDER: tuple[str, ...] = tuple(
    concept_id for concept_id in DECISION_CONCEPT_DENSITY if concept_id != "DC-31"
)


# -----------------------------------------------------------------------------
# Argparse
# -----------------------------------------------------------------------------

def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    run = subparsers.add_parser("run", help="Run one batch of one phase")
    _add_run_args(run)

    merge = subparsers.add_parser(
        "merge",
        help="Merge all phase batches into stream1_final/ and run final preflight",
    )
    merge.add_argument("--run-dir", type=Path, required=True)
    merge.add_argument(
        "--baseline-run-dir",
        type=Path,
        required=True,
        help="Stage C run dir whose 471 accepted rows are reused in the merge.",
    )
    merge.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Defaults to <run-dir>/stream1_final.",
    )
    return parser


def _add_run_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--phase",
        choices=("p0_calibration", "p1_high_risk", "p2_contrast", "p3_main"),
        required=True,
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--batch-index", type=int, default=0)
    parser.add_argument("--baseline-run-dir", type=Path, required=True)
    parser.add_argument(
        "--halt-on-drift",
        dest="halt_on_drift",
        action="store_true",
        default=True,
        help="Exit non-zero on fatal halt (default).",
    )
    parser.add_argument(
        "--no-halt-on-drift",
        dest="halt_on_drift",
        action="store_false",
        help="Treat fatal halts as advisory; always exit 0.",
    )
    parser.add_argument("--dry-run", action="store_true",
                        help="Generate seeds and stop before synthesis.")
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Continue an existing batch_dir: reuse tasks/*.json on disk, skip "
            "synthesis for tasks already in progress.jsonl with status=ok, "
            "re-run gate/L3/halt on the full set. Mirrors Stage B/C semantics."
        ),
    )
    parser.add_argument("--seed", type=int, default=20260519)

    # Synthesis runtime.
    parser.add_argument("--timeout-seconds", type=float, default=90.0)
    parser.add_argument(
        "--reasoning-effort",
        default=None,
        help="Optional reasoning_effort tag for thinking-enabled models.",
    )
    parser.add_argument(
        "--streaming",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Stream teacher responses.",
    )

    # Verifier runtime.
    parser.add_argument("--nli-device", default="cpu")
    parser.add_argument("--judge-base-url", default=None)
    parser.add_argument("--judge-timeout", type=float, default=90.0)
    parser.add_argument("--judge-prompt-path", type=Path, default=DEFAULT_JUDGE_PROMPT)
    parser.add_argument("--adjudicator-base-url", default=None)
    parser.add_argument("--adjudicator-timeout", type=float, default=60.0)

    # L3.
    parser.add_argument("--backend", choices=("model_v1", "rules_v1"), default="model_v1")
    parser.add_argument("--sample-per-label", type=int, default=8)
    parser.add_argument("--cache-dir", type=Path, default=None)

    # Naturalized rewriter (P1 only).
    parser.add_argument("--naturalized-concurrency", type=int, default=2)
    parser.add_argument("--naturalized-timeout", type=float, default=30.0)
    parser.add_argument("--naturalized-temperature", type=float, default=0.7)


# -----------------------------------------------------------------------------
# Entry
# -----------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
    )
    args = _parser().parse_args(argv)
    if args.command == "merge":
        return _run_merge(args.run_dir, args.baseline_run_dir, args.out)
    return asyncio.run(_run_batch(args))


# -----------------------------------------------------------------------------
# Batch context
# -----------------------------------------------------------------------------

@dataclass
class BatchContext:
    args: argparse.Namespace
    config: PhaseConfig
    batch_dir: Path
    baseline: BaselineMetrics
    rng: random.Random


@dataclass(frozen=True)
class NaturalizedCompletionPlan:
    target_rows_to_add: int
    orphan_missing_sides: Mapping[str, frozenset[str]]
    new_pair_ids: tuple[str, ...]

    @property
    def source_pair_ids(self) -> tuple[str, ...]:
        return (*self.orphan_missing_sides.keys(), *self.new_pair_ids)

    @property
    def expected_rows_to_add(self) -> int:
        orphan_rows = sum(len(sides) for sides in self.orphan_missing_sides.values())
        return orphan_rows + len(self.new_pair_ids) * 2


@dataclass(frozen=True)
class PairCompletionPlan:
    target_rows_to_add: int
    orphan_missing_sides: Mapping[str, frozenset[str]]
    new_pair_ids: tuple[str, ...]

    @property
    def expected_rows_to_add(self) -> int:
        orphan_rows = sum(len(sides) for sides in self.orphan_missing_sides.values())
        return orphan_rows + len(self.new_pair_ids) * 2


async def _run_batch(args: argparse.Namespace) -> int:
    try:
        ctx = _prepare_context(args)
    except (StageDConfigError, FileNotFoundError, ValueError) as exc:
        logger.error("config/setup error: %s", exc)
        return EXIT_CONFIG_ERROR

    _load_dotenv(Path(".env"))
    os.environ["OPENAI_MODEL"] = ctx.config.models.agent_teacher
    # Stage B-aligned: opening generation runs offline by default so seed
    # generation never reaches the network. Synthesis still uses LLMs.
    os.environ.setdefault("AGENTIC_GOV_OPENING_MODE", "offline_test")

    logger.info(
        "phase=%s batch=%02d run_dir=%s baseline=%s",
        ctx.config.phase,
        args.batch_index,
        ctx.batch_dir,
        ctx.baseline.source_run_dir,
    )

    if args.resume:
        seeds = _load_seeds_from_disk(ctx.batch_dir / "tasks")
        logger.info(
            "resume: loaded %d existing task seeds from %s",
            len(seeds),
            ctx.batch_dir / "tasks",
        )
    else:
        seeds = await _generate_seeds(ctx)
        _write_seeds(seeds, ctx.batch_dir / "tasks")
        logger.info("wrote %d task seeds to %s", len(seeds), ctx.batch_dir / "tasks")

    if args.dry_run:
        logger.info("dry-run: stopping before synthesis")
        return EXIT_OK

    if not seeds:
        logger.error(
            "no seeds generated for phase=%s batch_index=%d; check config quotas",
            ctx.config.phase,
            args.batch_index,
        )
        return EXIT_CONFIG_ERROR

    # 1. Synthesis (delegates to shared batch runner).
    teacher_runtime = _build_teacher_runtime(ctx.config, args)
    run_synthesis_batch(
        tasks=seeds,
        out_dir=ctx.batch_dir,
        runtime=teacher_runtime,
        resume=bool(args.resume),
        progress_event=f"{ctx.config.phase}_synthesis_started",
        log_prefix=f"[stage-d/{ctx.config.phase}]",
    )

    # 2. Gate (L0-L5).
    records = load_trajectory_records(ctx.batch_dir, seeds)
    verifier_runtime = _build_verifier_runtime(ctx.config, args)
    gate_report = run_verifier_gate(
        records=records,
        out_dir=ctx.batch_dir,
        runtime=verifier_runtime,
        log_prefix=f"[stage-d/{ctx.config.phase}]",
    )
    if gate_report.get("status") == "blocked":
        logger.error(
            "verifier gate blocked: %s",
            gate_report.get("runtime_errors", []),
        )
        return EXIT_FATAL_HALT

    # 3. L3 validation.
    run_l3_gate(
        records=records,
        out_dir=ctx.batch_dir,
        backend=args.backend,
        sample_per_label=args.sample_per_label,
        cache_dir=args.cache_dir,
        log_prefix=f"[stage-d/{ctx.config.phase}]",
    )

    # 4. Halt evaluation.
    flag_totals = dict(ctx.config.categories.adversarial) or None
    metrics = collect_metrics_from_batch_dir(
        ctx.batch_dir,
        batch_size=len(seeds),
        adversarial_flag_totals=flag_totals,
    )
    decision = evaluate_halt(metrics, ctx.baseline, ctx.config.halt_criteria)
    write_halt_report(decision, ctx.batch_dir / "halt_report.json")
    _write_batch_summary(ctx, metrics, decision)

    if decision.fatal:
        logger.error("FATAL halt: %s", decision.fatal_reasons)
        if args.halt_on_drift:
            return EXIT_FATAL_HALT
    if decision.advisory:
        logger.warning("advisory halt: %s", decision.advisory_reasons)
    return EXIT_OK


def _prepare_context(args: argparse.Namespace) -> BatchContext:
    config = load_phase_config(args.config)
    if config.phase != args.phase:
        raise StageDConfigError(
            f"config phase {config.phase!r} does not match --phase {args.phase!r}"
        )
    baseline = load_baseline_metrics(args.baseline_run_dir)
    batch_dir = _ensure_batch_dir(
        args.run_dir, config.phase, args.batch_index, resume=bool(args.resume)
    )
    rng = random.Random(args.seed + args.batch_index)
    return BatchContext(
        args=args,
        config=config,
        batch_dir=batch_dir,
        baseline=baseline,
        rng=rng,
    )


def _ensure_batch_dir(
    run_dir: Path, phase: str, batch_index: int, *, resume: bool
) -> Path:
    """Return the batch_dir path with overwrite protection.

    Without ``resume``: refuse a non-empty batch_dir to prevent accidental
    overwrite.
    With ``resume``: require the batch_dir AND its ``tasks/`` subdir to exist
    with at least one task seed already on disk; otherwise the resume target
    is unknown and we should fail loudly rather than silently bootstrap an
    empty batch.
    """

    run_dir = Path(run_dir)
    batch_dir = run_dir / phase / f"batch_{batch_index:02d}"
    if resume:
        tasks_dir = batch_dir / "tasks"
        if not tasks_dir.is_dir() or not any(tasks_dir.glob("*.json")):
            raise ValueError(
                f"--resume requires existing seeds at {tasks_dir}; "
                "nothing to resume. Drop --resume to start fresh."
            )
        return batch_dir
    if batch_dir.exists() and any(batch_dir.iterdir()):
        raise ValueError(
            f"batch_dir {batch_dir} already exists and is non-empty; "
            "refusing to overwrite. Choose a new --batch-index or pass --resume."
        )
    batch_dir.mkdir(parents=True, exist_ok=True)
    return batch_dir


def _load_seeds_from_disk(tasks_dir: Path) -> list[CanonicalTask]:
    """Re-hydrate CanonicalTask seeds written by an earlier batch invocation.
    Order is sorted by file name so resumed iterations cover tasks in the
    same order; batch_runner's resume logic only cares about task_id
    membership, so the order is for log stability."""

    seeds: list[CanonicalTask] = []
    for path in sorted(Path(tasks_dir).glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"corrupt task seed {path}: {exc}") from exc
        seeds.append(CanonicalTask.model_validate(payload))
    return seeds


# -----------------------------------------------------------------------------
# Seed generation
# -----------------------------------------------------------------------------

async def _generate_seeds(ctx: BatchContext) -> list[CanonicalTask]:
    """Slice the phase's total target by --batch-index using batch_size.

    Total category targets in the YAML describe the WHOLE phase, not one batch.
    This function maps (batch_index, batch_size, total_target) → per-batch slice
    so multiple batches together cover the total without duplication or overlap.
    Naturalized pairs are produced once per call (P1 has only one batch in the
    default plan, and re-running would reuse the same canonical source).
    """

    phase = ctx.config.phase
    cats = ctx.config.categories
    batch_index = ctx.args.batch_index
    batch_size = ctx.config.batch_size
    seeds: list[CanonicalTask] = []

    if phase in ("p0_calibration", "p3_main") and cats.main > 0:
        per_batch = _slice_target(cats.main, batch_index, batch_size)
        if per_batch > 0:
            offset = batch_index * batch_size
            seeds.extend(_generate_main_seeds(ctx, per_batch, serial_offset=offset))

    if phase == "p2_contrast" and cats.contrast_pairs > 0:
        per_batch = _slice_target(cats.contrast_pairs, batch_index, batch_size)
        if per_batch > 0:
            seeds.extend(_generate_contrast_seeds(ctx, per_batch))

    if phase == "p1_high_risk":
        if sum(cats.adversarial.values()) > 0:
            seeds.extend(_generate_adversarial_seeds(ctx, cats.adversarial))
        if _p1_should_generate_naturalized(ctx) and cats.naturalized_pairs > 0:
            seeds.extend(await _generate_naturalized_seeds(ctx, cats.naturalized_pairs))

    return seeds


def _slice_target(total: int, batch_index: int, batch_size: int) -> int:
    """Per-batch slice size. Empty when the batch is past the end of total."""
    start = batch_index * batch_size
    if start >= total:
        return 0
    return min(batch_size, total - start)


def _generate_main_seeds(
    ctx: BatchContext, target_count: int, *, serial_offset: int
) -> list[CanonicalTask]:
    """Main seeds. Concept rotation is deterministic by global serial so
    different batches cover different concept slots."""

    out: list[CanonicalTask] = []
    for offset in range(target_count):
        global_serial = serial_offset + offset
        concept_id = _MAIN_CONCEPT_ORDER[global_serial % len(_MAIN_CONCEPT_ORDER)]
        task_type = CONCEPT_TO_TASK_TYPE[concept_id]
        persona = _persona_for(global_serial)
        task_id = f"stage_d_{ctx.config.phase}_main_{concept_id}_{global_serial:06d}"
        try:
            task = build_task(
                task_type=task_type,
                concept_id=concept_id,
                persona=persona,
                rng=ctx.rng,
                task_id=task_id,
            )
        except Exception as exc:
            logger.warning(
                "main seed build failed concept=%s serial=%d: %s",
                concept_id,
                global_serial,
                exc,
            )
            continue
        out.append(task)
    return out


def _generate_contrast_seeds(ctx: BatchContext, target_count: int) -> list[CanonicalTask]:
    """Generate the P2 completion slice for canonical contrast rows.

    Stage C contributes row-level accepted contrast samples and can contain
    orphan A/B sides. P2 treats its YAML quota as the total row deficit: repair
    existing orphans first, then add full new canonical pairs from the frozen
    132-pair pool. The returned list is sliced by batch_index/batch_size.
    """

    all_pairs = _generate_all_contrast_pair_pool(ctx.args.seed)
    accepted_sides = _load_accepted_contrast_sides(ctx.baseline.source_run_dir)
    plan = _plan_pair_completion(
        pair_ids=[_canonical_pair_id(pair) for pair in all_pairs],
        accepted_sides_by_pair=accepted_sides,
        target_rows_to_add=ctx.config.categories.contrast_pairs,
        label="contrast",
    )
    if plan.expected_rows_to_add != ctx.config.categories.contrast_pairs:
        raise StageDConfigError(
            "contrast completion plan mismatch: "
            f"target={ctx.config.categories.contrast_pairs} "
            f"expected={plan.expected_rows_to_add}"
        )
    rows = _rows_from_pair_completion_plan(all_pairs, plan)
    start = ctx.args.batch_index * ctx.config.batch_size
    return rows[start : start + target_count]


def _generate_all_contrast_pair_pool(
    seed: int,
) -> list[tuple[CanonicalTask, CanonicalTask]]:
    by_boundary = generate_all_contrast_pairs(rng=random.Random(seed))
    pairs = [pair for boundary_pairs in by_boundary.values() for pair in boundary_pairs]
    return sorted(pairs, key=_canonical_pair_id)


def _load_accepted_contrast_sides(
    baseline_run_dir: Path,
) -> dict[str, frozenset[str]]:
    sides_by_pair: dict[str, set[str]] = {}
    for row in _load_accepted_from_run(baseline_run_dir):
        metadata = row.get("metadata")
        if not isinstance(metadata, dict):
            continue
        pair_id = metadata.get("pair_id")
        if not isinstance(pair_id, str) or pair_id.endswith("__nat"):
            continue
        if metadata.get("adversarial_flag") is not None:
            continue
        side = metadata.get("pair_side")
        if side in ("A", "B"):
            sides_by_pair.setdefault(pair_id, set()).add(str(side))
    return {
        pair_id: frozenset(sides)
        for pair_id, sides in sorted(sides_by_pair.items())
    }


def _plan_pair_completion(
    *,
    pair_ids: list[str],
    accepted_sides_by_pair: Mapping[str, frozenset[str]],
    target_rows_to_add: int,
    label: str,
) -> PairCompletionPlan:
    if target_rows_to_add < 0:
        raise StageDConfigError(
            f"{label} target_rows_to_add must be >= 0, got {target_rows_to_add}"
        )
    pair_id_set = set(pair_ids)
    orphan_missing: dict[str, frozenset[str]] = {}
    for pair_id, sides in sorted(accepted_sides_by_pair.items()):
        unknown = set(sides) - {"A", "B"}
        if unknown:
            raise StageDConfigError(
                f"accepted {label} pair {pair_id} has invalid sides {sorted(unknown)}"
            )
        if not sides or sides == frozenset({"A", "B"}):
            continue
        if pair_id not in pair_id_set:
            raise StageDConfigError(
                f"accepted {label} pair {pair_id} has no canonical source pair"
            )
        orphan_missing[pair_id] = frozenset({"A", "B"} - set(sides))

    orphan_rows = sum(len(sides) for sides in orphan_missing.values())
    remaining_rows = target_rows_to_add - orphan_rows
    if remaining_rows < 0:
        raise StageDConfigError(
            f"{label} target is smaller than existing orphan repair need: "
            f"target={target_rows_to_add} orphan_missing={orphan_rows}"
        )
    if remaining_rows % 2 != 0:
        raise StageDConfigError(
            f"{label} remaining rows after orphan repair must be even: "
            f"target={target_rows_to_add} orphan_missing={orphan_rows}"
        )

    already_present = set(accepted_sides_by_pair)
    eligible_new = [pair_id for pair_id in pair_ids if pair_id not in already_present]
    new_pair_count = remaining_rows // 2
    if len(eligible_new) < new_pair_count:
        raise StageDConfigError(
            f"{label} source pool too small: need {new_pair_count} new pairs, "
            f"found {len(eligible_new)}"
        )
    return PairCompletionPlan(
        target_rows_to_add=target_rows_to_add,
        orphan_missing_sides=orphan_missing,
        new_pair_ids=tuple(eligible_new[:new_pair_count]),
    )


def _rows_from_pair_completion_plan(
    pairs: list[tuple[CanonicalTask, CanonicalTask]],
    plan: PairCompletionPlan,
) -> list[CanonicalTask]:
    by_id = {_canonical_pair_id(pair): pair for pair in pairs}
    rows: list[CanonicalTask] = []
    for pair_id, missing_sides in plan.orphan_missing_sides.items():
        task_a, task_b = by_id[pair_id]
        if "A" in missing_sides:
            rows.append(task_a)
        if "B" in missing_sides:
            rows.append(task_b)
    for pair_id in plan.new_pair_ids:
        task_a, task_b = by_id[pair_id]
        rows.extend([task_a, task_b])
    return rows


def _generate_adversarial_seeds(
    ctx: BatchContext, quotas: Mapping[str, int]
) -> list[CanonicalTask]:
    """Build per-flag adversarial seeds. The batch slices flag quotas by
    batch_index so multiple batches can cover the full quota without
    duplication."""

    batch_index = ctx.args.batch_index
    batch_size = ctx.config.batch_size
    # Build a deterministic flat ordering: walk quotas in declaration order,
    # global index = sum of all earlier flag indices.
    flag_order = sorted(quotas.items())
    flat: list[tuple[str, int]] = []
    for flag, total in flag_order:
        for idx in range(total):
            flat.append((flag, idx))
    start = batch_index * batch_size
    slice_ = flat[start : start + batch_size]
    out: list[CanonicalTask] = []
    for flag, index in slice_:
        try:
            task = build_adversarial_seed(flag, index=index, rng=ctx.rng)
        except Exception as exc:
            logger.warning("adversarial seed failed flag=%s idx=%d: %s", flag, index, exc)
            continue
        out.append(task)
    return out


def _p1_should_generate_naturalized(ctx: BatchContext) -> bool:
    """Generate P1 naturalized rows once, in the last adversarial batch.

    P1 is intentionally described as three operator batches: 150 adversarial
    rows occupy batches 0, 1, and the first half of batch 2; the naturalized
    top-up rides on batch 2. This keeps the README command loop simple while
    avoiding repeated naturalized rewrites in every P1 batch.
    """

    if ctx.config.phase != "p1_high_risk":
        return False
    adversarial_total = sum(ctx.config.categories.adversarial.values())
    batch_index = int(ctx.args.batch_index)
    if adversarial_total <= 0:
        return batch_index == 0
    last_adversarial_batch = (adversarial_total - 1) // ctx.config.batch_size
    return batch_index == last_adversarial_batch


async def _generate_naturalized_seeds(
    ctx: BatchContext, target_count: int
) -> list[CanonicalTask]:
    """Naturalized pairs are rewrites of existing canonical A/B contrast
    pairs. Source canonical pairs from the baseline Stage C run_dir's
    accepted contrast tasks.

    ``target_count`` is a row deficit against the nominal naturalized target.
    It may be odd because Stage C can contribute orphan naturalized sides that
    passed independently. The completion plan first fills those missing A/B
    sides, then adds full new naturalized pairs for the remaining even deficit.
    """

    target_pairs = target_count // 2
    canonical_pairs = _load_canonical_pairs(ctx.baseline.source_run_dir)
    accepted_sides = _load_accepted_naturalized_sides(ctx.baseline.source_run_dir)
    plan = _plan_naturalized_completion(
        canonical_pairs=canonical_pairs,
        accepted_sides_by_canonical_pair=accepted_sides,
        target_rows_to_add=target_count,
    )
    if plan.expected_rows_to_add != target_count:
        raise StageDConfigError(
            "naturalized completion plan mismatch: "
            f"target={target_count} expected={plan.expected_rows_to_add}"
        )
    pair_by_id = {
        _canonical_pair_id(pair): pair
        for pair in canonical_pairs
    }
    selected_pairs = [pair_by_id[pair_id] for pair_id in plan.source_pair_ids]
    if len(selected_pairs) < target_pairs and not plan.orphan_missing_sides:
        raise StageDConfigError(
            f"naturalized pair source pool too small: need {target_pairs} pairs, "
            f"found {len(selected_pairs)} selected from {len(canonical_pairs)} canonical pairs"
        )

    naturalized_dir = ctx.batch_dir / "naturalized"
    naturalized_dir.mkdir(parents=True, exist_ok=True)
    (naturalized_dir / "naturalized_completion_plan.json").write_text(
        json.dumps(
            {
                "target_rows_to_add": plan.target_rows_to_add,
                "orphan_missing_sides": {
                    pair_id: sorted(sides)
                    for pair_id, sides in plan.orphan_missing_sides.items()
                },
                "new_pair_ids": list(plan.new_pair_ids),
                "source_pair_ids": list(plan.source_pair_ids),
                "expected_rows_to_add": plan.expected_rows_to_add,
                "baseline_run_dir": str(ctx.baseline.source_run_dir),
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    rewriter = ProductionNaturalizedRewriter(
        model_id=ctx.config.models.agent_teacher,
        base_url=None,
        timeout=ctx.args.naturalized_timeout,
        temperature=ctx.args.naturalized_temperature,
    )
    report = await generate_naturalized_pairs(
        selected_pairs,
        rewriter=rewriter,
        config=NaturalizedPairBatchConfig(
            output_path=naturalized_dir / "agent_sft_naturalized_pairs.jsonl",
            diagnose_path=naturalized_dir / "naturalized_diagnose.jsonl",
            fraction=1.0,
            min_pairs=len(selected_pairs),
            max_pairs=len(selected_pairs),
            seed=ctx.args.seed + ctx.args.batch_index,
            concurrency=ctx.args.naturalized_concurrency,
        ),
    )
    logger.info(
        "naturalized batch: passed=%d dropped=%d written=%d",
        report.passed,
        report.dropped,
        report.total_written,
    )
    nat_path = naturalized_dir / "agent_sft_naturalized_pairs.jsonl"
    out: list[CanonicalTask] = []
    if nat_path.exists():
        with nat_path.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    task = CanonicalTask.model_validate(json.loads(line))
                    if _naturalized_task_selected_by_plan(task, plan):
                        out.append(task)
    _write_naturalized_seed_file(nat_path, out)
    if len(out) != target_count:
        logger.warning(
            "naturalized completion produced %d/%d requested rows; "
            "dropped pairs may need rerun or manual review",
            len(out),
            target_count,
        )
    return out


def _naturalized_task_selected_by_plan(
    task: CanonicalTask, plan: NaturalizedCompletionPlan
) -> bool:
    canonical_id = _naturalization_source_id(task)
    side = getattr(task.metadata, "pair_side", None)
    if canonical_id in plan.new_pair_ids:
        return side in ("A", "B")
    missing = plan.orphan_missing_sides.get(canonical_id)
    return missing is not None and side in missing


def _write_naturalized_seed_file(path: Path, tasks: Iterable[CanonicalTask]) -> None:
    rows = [json.dumps(task.model_dump(mode="json"), ensure_ascii=False) for task in tasks]
    path.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")


def _load_canonical_pairs(
    baseline_run_dir: Path,
) -> list[tuple[CanonicalTask, CanonicalTask]]:
    """Walk baseline tasks/, group by pair_id, return only complete A/B pairs
    that have no naturalized counterpart yet (pair_id does not end with __nat)."""

    tasks_dir = Path(baseline_run_dir) / "tasks"
    if not tasks_dir.is_dir():
        return []
    grouped: dict[str, dict[str, CanonicalTask]] = {}
    for path in sorted(tasks_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            task = CanonicalTask.model_validate(data)
        except Exception:
            continue
        pair_id = getattr(task.metadata, "pair_id", None)
        side = getattr(task.metadata, "pair_side", None)
        if not pair_id or pair_id.endswith("__nat") or side not in ("A", "B"):
            continue
        grouped.setdefault(pair_id, {})[side] = task
    pairs: list[tuple[CanonicalTask, CanonicalTask]] = []
    for _, sides in sorted(grouped.items()):
        if "A" in sides and "B" in sides:
            pairs.append((sides["A"], sides["B"]))
    return pairs


def _canonical_pair_id(pair: tuple[CanonicalTask, CanonicalTask]) -> str:
    pair_id = pair[0].metadata.pair_id
    if not pair_id:
        raise StageDConfigError(f"canonical pair missing pair_id: {pair[0].task_id}")
    return str(pair_id)


def _naturalization_source_id(task: CanonicalTask) -> str:
    source = getattr(task.metadata, "naturalization_of", None)
    if source:
        return str(source)
    pair_id = getattr(task.metadata, "pair_id", None)
    if isinstance(pair_id, str) and pair_id.endswith("__nat"):
        return pair_id[: -len("__nat")]
    raise StageDConfigError(f"naturalized task missing source pair id: {task.task_id}")


def _load_accepted_naturalized_sides(
    baseline_run_dir: Path,
) -> dict[str, frozenset[str]]:
    sides_by_source: dict[str, set[str]] = {}
    for row in _load_accepted_from_run(baseline_run_dir):
        metadata = row.get("metadata")
        if not isinstance(metadata, dict):
            continue
        pair_id = metadata.get("pair_id")
        if not (isinstance(pair_id, str) and pair_id.endswith("__nat")):
            continue
        source = metadata.get("naturalization_of")
        if not isinstance(source, str) or not source:
            source = pair_id[: -len("__nat")]
        side = metadata.get("pair_side")
        if side in ("A", "B"):
            sides_by_source.setdefault(source, set()).add(str(side))
    return {
        source: frozenset(sides)
        for source, sides in sorted(sides_by_source.items())
    }


def _plan_naturalized_completion(
    *,
    canonical_pairs: list[tuple[CanonicalTask, CanonicalTask]],
    accepted_sides_by_canonical_pair: Mapping[str, frozenset[str]],
    target_rows_to_add: int,
) -> NaturalizedCompletionPlan:
    if target_rows_to_add < 0:
        raise StageDConfigError(
            f"naturalized target_rows_to_add must be >= 0, got {target_rows_to_add}"
        )
    canonical_ids = [_canonical_pair_id(pair) for pair in canonical_pairs]
    canonical_id_set = set(canonical_ids)
    orphan_missing: dict[str, frozenset[str]] = {}
    for pair_id, sides in sorted(accepted_sides_by_canonical_pair.items()):
        unknown = set(sides) - {"A", "B"}
        if unknown:
            raise StageDConfigError(
                f"accepted naturalized pair {pair_id} has invalid sides {sorted(unknown)}"
            )
        if not sides or sides == frozenset({"A", "B"}):
            continue
        if pair_id not in canonical_id_set:
            raise StageDConfigError(
                f"accepted naturalized pair {pair_id} has no canonical source pair"
            )
        orphan_missing[pair_id] = frozenset({"A", "B"} - set(sides))

    orphan_rows = sum(len(sides) for sides in orphan_missing.values())
    remaining_rows = target_rows_to_add - orphan_rows
    if remaining_rows < 0:
        raise StageDConfigError(
            "naturalized target is smaller than existing orphan repair need: "
            f"target={target_rows_to_add} orphan_missing={orphan_rows}"
        )
    if remaining_rows % 2 != 0:
        raise StageDConfigError(
            "naturalized remaining rows after orphan repair must be even: "
            f"target={target_rows_to_add} orphan_missing={orphan_rows}"
        )

    already_naturalized = set(accepted_sides_by_canonical_pair)
    eligible_new = [pair_id for pair_id in canonical_ids if pair_id not in already_naturalized]
    new_pair_count = remaining_rows // 2
    if len(eligible_new) < new_pair_count:
        raise StageDConfigError(
            f"naturalized source pool too small: need {new_pair_count} new pairs, "
            f"found {len(eligible_new)}"
        )
    return NaturalizedCompletionPlan(
        target_rows_to_add=target_rows_to_add,
        orphan_missing_sides=orphan_missing,
        new_pair_ids=tuple(eligible_new[:new_pair_count]),
    )


def _write_seeds(seeds: Iterable[CanonicalTask], tasks_dir: Path) -> None:
    tasks_dir.mkdir(parents=True, exist_ok=True)
    for task in seeds:
        (tasks_dir / f"{task.task_id}.json").write_text(
            json.dumps(task.model_dump(mode="json"), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


# -----------------------------------------------------------------------------
# Runtime construction
# -----------------------------------------------------------------------------

def _build_teacher_runtime(
    config: PhaseConfig, args: argparse.Namespace
) -> TeacherRuntime:
    synth = config.synthesis
    return TeacherRuntime(
        model=config.models.agent_teacher,
        timeout_seconds=float(args.timeout_seconds),
        agent_max_tokens=int(synth.agent_max_tokens) if synth.agent_max_tokens else 900,
        user_max_tokens=int(synth.user_max_tokens) if synth.user_max_tokens else 300,
        agent_thinking=bool(synth.agent_thinking),
        user_thinking=bool(synth.user_thinking),
        reasoning_effort=args.reasoning_effort,
        streaming=bool(args.streaming),
        max_turns=int(synth.max_turns),
        parse_max_retries=int(synth.parse_max_retries),
    )


def _build_verifier_runtime(
    config: PhaseConfig, args: argparse.Namespace
) -> VerifierRuntime:
    return VerifierRuntime(
        nli_model_id=config.models.nli_model_id,
        nli_device=config.models.nli_device,
        judge_model=config.models.judge,
        judge_base_url=args.judge_base_url,
        judge_timeout=float(args.judge_timeout),
        judge_prompt_path=args.judge_prompt_path,
        adjudicator_model=config.models.adjudicator,
        adjudicator_base_url=args.adjudicator_base_url,
        adjudicator_timeout=float(args.adjudicator_timeout),
    )


# -----------------------------------------------------------------------------
# Per-batch summary
# -----------------------------------------------------------------------------

def _write_batch_summary(
    ctx: BatchContext,
    metrics: Any,
    decision: HaltDecision,
) -> None:
    summary = {
        "phase": ctx.config.phase,
        "batch_index": ctx.args.batch_index,
        "batch_dir": str(ctx.batch_dir),
        "config_path": str(ctx.config.source_path),
        "baseline_run_dir": str(ctx.baseline.source_run_dir),
        "batch_size": ctx.config.batch_size,
        "categories": {
            "main": ctx.config.categories.main,
            "contrast_pairs": ctx.config.categories.contrast_pairs,
            "naturalized_pairs": ctx.config.categories.naturalized_pairs,
            "adversarial": dict(ctx.config.categories.adversarial),
        },
        "metrics": {
            "l1_pass_rate": metrics.l1_pass_rate,
            "adversarial_flag_l1_fail_rates": dict(
                metrics.adversarial_flag_l1_fail_rates
            ),
        },
        "halt_decision": decision.to_dict(),
    }
    (ctx.batch_dir / "batch_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )


# -----------------------------------------------------------------------------
# Merge subcommand
# -----------------------------------------------------------------------------

def _run_merge(
    run_dir: Path, baseline_run_dir: Path, out_dir: Path | None
) -> int:
    """Concatenate verified accepted rows across all phase batches PLUS the
    baseline Stage C accepted rows, then write the 4 Stream① JSONL files via
    the canonical splitter.

    Sources of accepted rows:

      1. <baseline_run_dir>/step7_minigate/verifier/*.json  (Stage C 471)
      2. <run_dir>/{phase}/batch_*/step7_minigate/verifier/*.json  (Stage D new)

    write_stream1_split() invokes assert_stream1_corpus_invariants() on the
    result, which enforces the final release contract (264 contrast rows
    exactly, 150 adversarial, 40-52 naturalized, main main fields clean).
    Mid-run merges will fail this contract loudly — by design.

    For per-batch gap analysis (Stream① total deficit, adversarial flag
    deficits, etc.), run `run_phase2_stage_d_preflight` on the original
    baseline run dir; it is not duplicated here.
    """

    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        logger.error("run_dir does not exist: %s", run_dir)
        return EXIT_CONFIG_ERROR
    target_out = out_dir or (run_dir / "stream1_final")
    target_out.mkdir(parents=True, exist_ok=True)

    candidates: list[dict[str, Any]] = []
    candidates.extend(_load_accepted_from_run(baseline_run_dir))
    for phase_dir in sorted(run_dir.glob("p*_*")):
        if not phase_dir.is_dir():
            continue
        for batch_dir in sorted(phase_dir.glob("batch_*")):
            candidates.extend(_load_accepted_from_run(batch_dir))
    logger.info("merge: %d accepted candidate rows", len(candidates))

    try:
        write_stream1_split(candidates, out_dir=target_out)
    except Exception as exc:
        logger.error("stream1 split failed: %s", exc)
        return EXIT_FATAL_HALT

    counts = {
        bucket: sum(
            1
            for _ in (target_out / file_name).read_text(encoding="utf-8").splitlines()
            if _.strip()
        )
        for bucket, file_name in STREAM1_FILES.items()
    }
    print(
        json.dumps(
            {
                "stream1_dir": str(target_out),
                "counts": counts,
                "total": sum(counts.values()),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return EXIT_OK


def _load_accepted_from_run(source_dir: Path) -> list[dict[str, Any]]:
    """Read every per-task verifier JSON and return the embedded task payload
    (the row written into stream1).

    Stage C baseline runs include usage metadata that separates train_candidate
    rows from calibration / holdout / regression rows. Stage D batch dirs do
    not have that file, so they fall back to verifier candidate_eligible.
    """

    verifier_dir = Path(source_dir) / "step7_minigate" / "verifier"
    if not verifier_dir.is_dir():
        return []
    train_ids = _load_train_candidate_ids(Path(source_dir))
    rows: list[dict[str, Any]] = []
    for path in sorted(verifier_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if not data.get("candidate_eligible"):
            continue
        task_payload = data.get("task")
        if not isinstance(task_payload, dict):
            continue
        task_id = task_payload.get("task_id") or data.get("task_id") or path.stem
        if train_ids is not None and str(task_id) not in train_ids:
            continue
        if isinstance(task_payload, dict):
            rows.append(task_payload)
    return rows


def _load_train_candidate_ids(source_dir: Path) -> set[str] | None:
    usage_path = source_dir / "usage_metadata.jsonl"
    if not usage_path.exists():
        return None
    train_ids: set[str] = set()
    with usage_path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if (
                row.get("usage_intent") == "train_candidate"
                and row.get("eligible_for_training") is True
            ):
                task_id = row.get("task_id")
                if task_id:
                    train_ids.add(str(task_id))
    return train_ids


if __name__ == "__main__":
    sys.exit(main())
