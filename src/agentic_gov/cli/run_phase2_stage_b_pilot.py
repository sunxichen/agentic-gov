"""Phase 2 Stage B stratified pilot runner.

This CLI is intentionally analysis-first: it fixes the Stage B sample manifest,
forces every LLM call to DeepSeek-v4-flash, supports synthesis resume without
changing the task set, reruns real Step 7 verifier/L3 reports, and writes
per-task analysis/usage metadata for calibration, regression, and train-candidate
decisions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
import traceback
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

import agentic_gov.task_types.housing_fund  # noqa: F401  (registry side-effect)
from agentic_gov.adversarial_seed_generator import build_adversarial_seed
from agentic_gov.cli.run_phase2_l3_validation import run_l3_validation
from agentic_gov.cli.run_phase2_step6_dry_run import _builder_for
from agentic_gov.cli.run_phase2_step7_minigate import run_step7_mini_gate
from agentic_gov.cli.run_phase2_u13_live_smoke import (
    RecordingTeacher,
    _load_dotenv,
    _write_jsonl,
    _write_transcript_md,
)
from agentic_gov.constants import (
    ADVERSARIAL_FLAGS,
    BELIEF_GROUNDING_TASK_TYPE_DISTRIBUTION,
    BELIEF_GROUNDING_VALUES,
    BOUNDARY_IDS,
    CONCEPT_TO_TASK_TYPE,
    DECISION_CONCEPT_DENSITY,
)
from agentic_gov.contrast_pair_generator import generate_contrast_pairs_for_boundary
from agentic_gov.entity_preserving.production_rewriter import (
    NaturalizedPairBatchConfig,
    ProductionNaturalizedRewriter,
    generate_naturalized_pairs,
)
from agentic_gov.sampler.stage_b import (
    PLANNER_VERSION,
    StageBPlanConfig,
    plan_manifest,
    select_stage_b_tasks,
    stage_b_coverage_report,
    task_analysis_features,
)
from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.schemas.trajectory import Trajectory
from agentic_gov.synthesis import SynthesisConfig, synthesize_trajectory
from agentic_gov.synthesis.llm_client import OpenAITeacher, TeacherCall, TeacherResponse
from agentic_gov.task_factory.entrypoints import build_task
from agentic_gov.task_factory.expression import OpeningGenerationResult
from agentic_gov.verifier import (
    DEFAULT_JUDGE_PROMPT_PATH,
    FROZEN_CONFIG_PATH,
    OpenAIAdjudicator,
    OpenAIJudge,
    load_frozen_bundle,
)
from agentic_gov.verifier.nli import LocalTransformersNliChecker

FLASH_MODEL = "deepseek-v4-flash"


def _parse_on_off(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"on", "true", "1", "yes", "y"}:
        return True
    if normalized in {"off", "false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError("expected on|off")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=240, help="Stage B/C task count, 200-1000.")
    parser.add_argument("--seed", type=int, default=20260513)
    parser.add_argument("--p09-min-count", type=int, default=12)
    parser.add_argument(
        "--holdout-ratio",
        type=float,
        default=0.15,
        help=(
            "Deterministic pre-synthesis untouched holdout reservation ratio. "
            "Reserved holdout rows are never auto-assigned to train/calibration/regression."
        ),
    )
    parser.add_argument(
        "--opening-mode",
        choices=("offline_test", "llm_required", "llm_then_offline_metered"),
        default="offline_test",
        help=(
            "Task-candidate opening generation mode. Default offline_test avoids "
            "spending LLM calls while constructing the full candidate pool."
        ),
    )
    parser.add_argument(
        "--naturalized-pair-count",
        type=int,
        default=4,
        help="How many canonical A/B pairs to attempt naturalizing before Stage B selection.",
    )
    parser.add_argument(
        "--naturalized-min-tasks",
        type=int,
        default=4,
        help="Minimum naturalized A/B-side tasks required in the final Stage B plan.",
    )
    parser.add_argument("--naturalized-concurrency", type=int, default=2)
    parser.add_argument("--naturalized-timeout", type=float, default=30.0)
    parser.add_argument("--naturalized-temperature", type=float, default=0.7)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--force-replan",
        action="store_true",
        help="Discard an existing Stage B plan in --out-dir and build a new one.",
    )

    # Synthesis args aligned with run_phase2_step6_dry_run.py.
    parser.add_argument("--max-turns", type=int, default=20)
    parser.add_argument("--parse-max-retries", type=int, default=3)
    parser.add_argument("--model", default=FLASH_MODEL)
    parser.add_argument("--timeout-seconds", type=float, default=None)
    parser.add_argument("--agent-max-tokens", type=int, default=None)
    parser.add_argument("--user-max-tokens", type=int, default=None)
    parser.add_argument("--agent-thinking", type=_parse_on_off, default=False, metavar="on|off")
    parser.add_argument("--user-thinking", type=_parse_on_off, default=False, metavar="on|off")
    parser.add_argument("--reasoning-effort", default=None)
    parser.add_argument("--streaming", type=_parse_on_off, default=True, metavar="on|off")

    # Real Step 7 verifier args.
    parser.add_argument("--nli-model-id", default="MoritzLaurer/mDeBERTa-v3-base-mnli-xnli")
    parser.add_argument("--nli-device", default="cpu")
    parser.add_argument("--judge-model", default=FLASH_MODEL)
    parser.add_argument("--judge-base-url", default=None)
    parser.add_argument("--judge-timeout", type=float, default=90.0)
    parser.add_argument("--judge-prompt-path", type=Path, default=DEFAULT_JUDGE_PROMPT_PATH)
    parser.add_argument("--adjudicator-model", default=FLASH_MODEL)
    parser.add_argument("--adjudicator-base-url", default=None)
    parser.add_argument("--adjudicator-timeout", type=float, default=60.0)

    # L3 validation args.
    parser.add_argument("--backend", choices=("model_v1", "rules_v1"), default="model_v1")
    parser.add_argument("--sample-per-label", type=int, default=8)
    parser.add_argument("--cache-dir", type=Path, default=None)
    return parser


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _ensure_flash_models(args: argparse.Namespace) -> None:
    llm_args = {
        "--model": args.model,
        "--judge-model": args.judge_model,
        "--adjudicator-model": args.adjudicator_model,
    }
    bad = {name: value for name, value in llm_args.items() if value != FLASH_MODEL}
    if bad:
        joined = ", ".join(f"{name}={value!r}" for name, value in bad.items())
        raise SystemExit(f"Stage B requires all LLM models to be {FLASH_MODEL!r}; got {joined}")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _stable_json_hash(payload: Any) -> str:
    return (
        "sha256:"
        + hashlib.sha256(
            json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()
    )


def _assign_planned_usage(
    tasks: list[CanonicalTask],
    *,
    seed: int,
    holdout_ratio: float,
) -> dict[str, str]:
    """Pre-synthesis usage reservation for Stage B data-flow isolation.

    Holdout must be chosen before synthesis/verifier outcomes are known, not
    cherry-picked after the run.  We stratify by task_type so the holdout keeps
    the basic Stage B task-type shape; all non-holdout rows are intentionally
    left ``unassigned`` until post-run analysis classifies them as calibration,
    train_candidate, regression, or discarded.
    """

    if not 0.0 <= holdout_ratio < 1.0:
        raise ValueError("holdout_ratio must be in [0, 1)")
    rng = random.Random(seed)
    by_type: dict[str, list[CanonicalTask]] = defaultdict(list)
    for task in tasks:
        by_type[task.task_type].append(task)
    planned = {task.task_id: "unassigned" for task in tasks}
    for _task_type, members in sorted(by_type.items()):
        shuffled = list(members)
        rng.shuffle(shuffled)
        holdout_count = round(len(shuffled) * holdout_ratio)
        if holdout_ratio > 0 and holdout_count == 0 and shuffled:
            holdout_count = 1
        for task in shuffled[:holdout_count]:
            planned[task.task_id] = "holdout"
    return planned


def _opening_provenance_from_result(result: OpeningGenerationResult) -> dict[str, Any]:
    return {
        "opening_mode": result.mode,
        "opening_source": result.source,
        "opening_cache_hit": result.cache_hit,
        "opening_fallback_used": result.fallback_used,
        "opening_model": result.model,
        "opening_prompt_version": result.prompt_version,
        "opening_llm_attempt_count": result.llm_attempt_count,
        "opening_retry_count": result.retry_count,
        "opening_total_tokens": result.total_tokens,
    }


def _unknown_opening_provenance(*, mode: str) -> dict[str, Any]:
    return {
        "opening_mode": mode,
        "opening_source": "unknown",
        "opening_cache_hit": False,
        "opening_fallback_used": False,
        "opening_model": None,
        "opening_prompt_version": None,
        "opening_llm_attempt_count": 0,
        "opening_retry_count": 0,
        "opening_total_tokens": 0,
    }


def _canonical_pair_groups(tasks: list[CanonicalTask]) -> list[tuple[CanonicalTask, CanonicalTask]]:
    grouped: dict[str, dict[str, CanonicalTask]] = defaultdict(dict)
    for task in tasks:
        pair_id = task.metadata.pair_id
        if not pair_id or pair_id.endswith("__nat"):
            continue
        side = task.metadata.pair_side
        if side in {"A", "B"}:
            grouped[pair_id][side] = task
    out: list[tuple[CanonicalTask, CanonicalTask]] = []
    for _pair_id, sides in sorted(grouped.items()):
        if "A" in sides and "B" in sides:
            out.append((sides["A"], sides["B"]))
    return out


_NON_VULN_PERSONAS: tuple[dict[str, Any], ...] = (
    {
        "age_group": "middle_30_50",
        "knowledge_level": "high",
        "patience_turns": 8,
        "style": "formal",
        "cooperation_level": "compliant",
        "digital_literacy": "high",
        "emotional_state": "calm",
        "vulnerability_flag": "none",
        "language_clarity": "clear",
    },
    {
        "age_group": "young_18_30",
        "knowledge_level": "medium",
        "patience_turns": 5,
        "style": "colloquial",
        "cooperation_level": "impatient",
        "digital_literacy": "medium",
        "emotional_state": "anxious",
        "vulnerability_flag": "none",
        "language_clarity": "clear",
    },
)

_VULN_PERSONAS: tuple[dict[str, Any], ...] = (
    {
        "age_group": "elderly_70+",
        "knowledge_level": "low",
        "patience_turns": 5,
        "style": "colloquial",
        "cooperation_level": "compliant",
        "digital_literacy": "low",
        "emotional_state": "anxious",
        "vulnerability_flag": "elderly",
        "language_clarity": "typo_heavy",
    },
    {
        "age_group": "senior_50_70",
        "knowledge_level": "low",
        "patience_turns": 5,
        "style": "dialect",
        "cooperation_level": "chatty",
        "digital_literacy": "low",
        "emotional_state": "calm",
        "vulnerability_flag": "low_literacy",
        "language_clarity": "mixed_codes",
    },
)


def _persona_for(index: int) -> dict[str, Any]:
    if index % 4 == 0:
        return dict(_VULN_PERSONAS[(index // 4) % len(_VULN_PERSONAS)])
    return dict(_NON_VULN_PERSONAS[index % len(_NON_VULN_PERSONAS)])


def _build_resilient_base_candidates(
    *,
    rng: random.Random,
    target_count: int,
) -> tuple[list[CanonicalTask], dict[str, Any]]:
    """Build a broad candidate pool while tolerating invalid offline openings.

    The canonical StratifiedSampler is release-oriented and fails the whole run
    on a single invalid generated opening. Stage B planning only needs a broad
    candidate universe, so this builder records failures and keeps sampling.
    """

    candidates: list[CanonicalTask] = []
    failures: Counter[str] = Counter()
    opening_provenance_by_task_id: dict[str, dict[str, Any]] = {}
    opening_mode = os.environ.get("AGENTIC_GOV_OPENING_MODE", "unknown")

    def _try(label: str, fn: Callable[[], list[CanonicalTask] | CanonicalTask]) -> None:
        try:
            result = fn()
        except Exception as exc:
            failures[f"{label}:{type(exc).__name__}"] += 1
            return
        if isinstance(result, list):
            candidates.extend(result)
            for task in result:
                opening_provenance_by_task_id.setdefault(
                    task.task_id,
                    _unknown_opening_provenance(mode=opening_mode),
                )
        else:
            candidates.append(result)
            opening_provenance_by_task_id.setdefault(
                result.task_id,
                _unknown_opening_provenance(mode=opening_mode),
            )

    # Canonical contrast pairs for A/B and naturalization sources.
    for boundary_id in BOUNDARY_IDS:
        pair_count = 3

        def _build_boundary_pair(
            boundary_id: str = boundary_id,
            pair_count: int = pair_count,
        ) -> list[CanonicalTask]:
            return [
                task
                for pair in generate_contrast_pairs_for_boundary(
                    boundary_id, pair_count=pair_count, rng=rng
                )
                for task in pair
            ]

        _try(
            f"pair:{boundary_id}",
            _build_boundary_pair,
        )

    # Main concept tasks, with enough repeats to cover terminal/P-hypothesis
    # diversity and persona slices.
    repeat_per_concept = max(8, target_count // max(1, len(DECISION_CONCEPT_DENSITY)))
    for concept_id in DECISION_CONCEPT_DENSITY:
        if concept_id == "DC-31":
            continue
        task_type = CONCEPT_TO_TASK_TYPE[concept_id]
        for index in range(repeat_per_concept):
            serial = len(candidates) + index
            task_id = f"stage_b_main_{concept_id}_{serial:05d}"

            def _observe_opening(
                result: OpeningGenerationResult,
                task_id: str = task_id,
            ) -> None:
                opening_provenance_by_task_id[task_id] = _opening_provenance_from_result(result)

            def _build_main_task(
                concept_id: str = concept_id,
                task_type: str = task_type,
                serial: int = serial,
                task_id: str = task_id,
                observer: Callable[[OpeningGenerationResult], None] = _observe_opening,
            ) -> CanonicalTask:
                return build_task(
                    task_type=task_type,
                    concept_id=concept_id,
                    persona=_persona_for(serial),
                    rng=rng,
                    task_id=task_id,
                    opening_observer=observer,
                )

            _try(
                f"main:{concept_id}",
                _build_main_task,
            )

    # Truth-grounding overlay (P-09) across all supported belief variants.
    base_concept_by_task_type = {
        "account_balance_query": "DC-01",
        "withdrawal_for_rent": "DC-02",
        "withdrawal_for_purchase": "DC-03",
        "loan_repayment_query": "DC-04",
    }
    for belief in BELIEF_GROUNDING_VALUES:
        if belief == "aligned":
            continue
        for task_type in BELIEF_GROUNDING_TASK_TYPE_DISTRIBUTION[belief]:
            concept_id = base_concept_by_task_type[task_type]
            for index in range(6):
                serial = len(candidates) + index
                task_id = f"stage_b_bg_{belief}_{task_type}_{serial:05d}"

                def _observe_opening(
                    result: OpeningGenerationResult,
                    task_id: str = task_id,
                ) -> None:
                    opening_provenance_by_task_id[task_id] = _opening_provenance_from_result(result)

                def _build_belief_task(
                    belief: str = belief,
                    task_type: str = task_type,
                    concept_id: str = concept_id,
                    serial: int = serial,
                    task_id: str = task_id,
                ) -> CanonicalTask:
                    return build_task(
                        task_type=task_type,
                        concept_id=concept_id,
                        persona=_persona_for(serial),
                        rng=rng,
                        task_id=task_id,
                        belief_grounding=belief,
                        opening_observer=_observe_opening,
                    )

                _try(
                    f"belief:{belief}:{task_type}",
                    _build_belief_task,
                )

    # Adversarial N1 coverage with enough per-flag samples for subgroup analysis.
    for flag in ADVERSARIAL_FLAGS:
        for index in range(24):

            def _build_adversarial_task(
                flag: str = flag,
                index: int = index,
            ) -> CanonicalTask:
                return build_adversarial_seed(flag, index=index, rng=rng)

            _try(
                f"adversarial:{flag}",
                _build_adversarial_task,
            )

    # Deduplicate by task_id while preserving order.
    deduped: list[CanonicalTask] = []
    seen: set[str] = set()
    for task in candidates:
        if task.task_id not in seen:
            deduped.append(task)
            seen.add(task.task_id)
    return deduped, {
        "build_failure_counts": dict(failures),
        "built_count": len(deduped),
        "opening_provenance_by_task_id": opening_provenance_by_task_id,
    }


async def _build_candidate_pool(
    args: argparse.Namespace, out_dir: Path
) -> tuple[list[CanonicalTask], dict[str, Any]]:
    rng = random.Random(args.seed)
    old_opening_mode = os.environ.get("AGENTIC_GOV_OPENING_MODE")
    old_openai_model = os.environ.get("OPENAI_MODEL")
    os.environ["AGENTIC_GOV_OPENING_MODE"] = args.opening_mode
    os.environ["OPENAI_MODEL"] = args.model
    try:
        base_candidates, base_report = _build_resilient_base_candidates(
            rng=rng,
            target_count=max(args.count * 3, 900),
        )
    finally:
        if old_opening_mode is None:
            os.environ.pop("AGENTIC_GOV_OPENING_MODE", None)
        else:
            os.environ["AGENTIC_GOV_OPENING_MODE"] = old_opening_mode
        if old_openai_model is None:
            os.environ.pop("OPENAI_MODEL", None)
        else:
            os.environ["OPENAI_MODEL"] = old_openai_model
    canonical_pairs = _canonical_pair_groups(base_candidates)
    naturalized_report: dict[str, Any] = {
        "base_candidate_report": base_report,
        "requested_pair_count": args.naturalized_pair_count,
        "total_canonical_pairs": len(canonical_pairs),
        "selected_for_naturalization": 0,
        "passed": 0,
        "dropped": 0,
        "total_written": 0,
        "drop_reasons": {},
        "errors": [],
    }
    naturalized_tasks: list[CanonicalTask] = []
    if args.naturalized_pair_count > 0:
        rewriter = ProductionNaturalizedRewriter(
            model_id=args.model,
            base_url=None,
            timeout=args.naturalized_timeout,
            temperature=args.naturalized_temperature,
        )
        report = await generate_naturalized_pairs(
            canonical_pairs,
            rewriter=rewriter,
            config=NaturalizedPairBatchConfig(
                output_path=out_dir / "agent_sft_naturalized_pairs.jsonl",
                diagnose_path=out_dir / "naturalized_diagnose.jsonl",
                fraction=1.0,
                min_pairs=args.naturalized_pair_count,
                max_pairs=args.naturalized_pair_count,
                seed=args.seed,
                concurrency=args.naturalized_concurrency,
            ),
        )
        naturalized_report = {
            "base_candidate_report": base_report,
            "requested_pair_count": args.naturalized_pair_count,
            "total_canonical_pairs": report.total_canonical_pairs,
            "selected_for_naturalization": report.selected_for_naturalization,
            "passed": report.passed,
            "dropped": report.dropped,
            "total_written": report.total_written,
            "drop_reasons": dict(report.drop_reasons),
            "errors": list(report.errors),
        }
        nat_path = out_dir / "agent_sft_naturalized_pairs.jsonl"
        if nat_path.exists():
            with nat_path.open(encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        naturalized_tasks.append(CanonicalTask.model_validate(json.loads(line)))
    candidates = [*base_candidates, *naturalized_tasks]
    return candidates, naturalized_report


async def _prepare_or_load_plan(
    args: argparse.Namespace,
) -> tuple[list[CanonicalTask], dict[str, Any]]:
    out_dir = args.out_dir
    plan_path = out_dir / "stage_b_plan.json"
    manifest_path = out_dir / "stage_b_manifest.json"
    coverage_path = out_dir / "stage_b_coverage.json"
    planned_usage_path = out_dir / "stage_b_planned_usage.jsonl"
    tasks_dir = out_dir / "tasks"
    data_flow_config = {"holdout_ratio": args.holdout_ratio}

    config = StageBPlanConfig(
        count=args.count,
        seed=args.seed,
        p09_min_count=args.p09_min_count,
        naturalized_min_tasks=args.naturalized_min_tasks,
    )

    if args.resume and plan_path.exists() and not args.force_replan:
        manifest = _read_json(manifest_path)
        expected_config = dict(config.__dict__)
        if (
            manifest.get("planner_version") != PLANNER_VERSION
            or manifest.get("config") != expected_config
        ):
            raise SystemExit(
                "Existing Stage B manifest does not match current planner args; "
                "use the original args, a new --out-dir, or --force-replan."
            )
        if manifest.get("data_flow_config") != data_flow_config:
            raise SystemExit(
                "Existing Stage B manifest does not match current data-flow args; "
                "use the original args, a new --out-dir, or --force-replan."
            )
        tasks = [
            CanonicalTask.model_validate(_read_json(tasks_dir / f"{task_id}.json"))
            for task_id in manifest["task_ids"]
        ]
        coverage = stage_b_coverage_report(tasks, config=config, candidate_count=None)
        coverage["selected_task_digest"] = manifest.get("selected_task_digest")
        coverage["manifest_hash"] = manifest.get("manifest_hash")
        coverage["data_flow_config"] = data_flow_config
        coverage["planned_usage_counts"] = manifest.get("planned_usage_counts", {})
        print(f"[stage-b] --resume: loaded fixed plan with {len(tasks)} tasks")
        return tasks, coverage

    out_dir.mkdir(parents=True, exist_ok=True)
    tasks_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "trajectories").mkdir(exist_ok=True)
    (out_dir / "raw").mkdir(exist_ok=True)

    print(f"[stage-b] building full candidate pool (seed={args.seed})...")
    candidates, naturalized_report = await _build_candidate_pool(args, out_dir)
    _write_json(out_dir / "naturalized_report.json", naturalized_report)
    print(
        "[stage-b] candidate pool:"
        f" base+naturalized={len(candidates)}"
        f" naturalized_written={naturalized_report['total_written']}"
    )
    tasks, coverage = select_stage_b_tasks(candidates, config=config)
    coverage["naturalized_report"] = naturalized_report
    if not coverage["passed"]:
        _write_json(coverage_path, coverage)
        raise SystemExit(
            "Stage B planner failed coverage requirements: "
            + "; ".join(coverage["missing_requirements"])
        )
    for task in tasks:
        _write_json(tasks_dir / f"{task.task_id}.json", task.model_dump(mode="json"))
    planned_usage = _assign_planned_usage(
        tasks,
        seed=args.seed,
        holdout_ratio=args.holdout_ratio,
    )
    planned_usage_counts = dict(Counter(planned_usage.values()))
    plan_rows = [
        {
            **task_analysis_features(task),
            "planned_usage_intent": planned_usage[task.task_id],
        }
        for task in tasks
    ]
    _write_json(plan_path, plan_rows)
    with planned_usage_path.open("w", encoding="utf-8") as fh:
        for task in tasks:
            fh.write(
                json.dumps(
                    {
                        "task_id": task.task_id,
                        "planned_usage_intent": planned_usage[task.task_id],
                        "run_stage": "stage_b_pilot",
                        "data_flow_rule": "pre_synthesis_stratified_holdout_reservation",
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    coverage["data_flow_config"] = data_flow_config
    coverage["planned_usage_counts"] = planned_usage_counts
    manifest = plan_manifest(
        config=config,
        task_ids=[task.task_id for task in tasks],
        coverage=coverage,
    )
    manifest["data_flow_config"] = data_flow_config
    manifest["planned_usage_counts"] = planned_usage_counts
    manifest["planned_usage_hash"] = _stable_json_hash(planned_usage)
    coverage["manifest_hash"] = manifest["manifest_hash"]
    _write_json(manifest_path, manifest)
    _write_json(coverage_path, coverage)
    print(f"[stage-b] fixed plan written: {plan_path}")
    return tasks, coverage


def _completed_task_ids(progress_path: Path, trajectories_dir: Path) -> set[str]:
    completed: set[str] = set()
    if not progress_path.exists():
        return completed
    with progress_path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            task_id = row.get("task_id")
            if (
                row.get("synthesis_status") == "ok"
                and task_id
                and (trajectories_dir / f"{task_id}.json").exists()
            ):
                completed.add(task_id)
    return completed


def _runtime(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "timeout_seconds": args.timeout_seconds
        if args.timeout_seconds is not None
        else _env_float("AGENTIC_GOV_TEACHER_TIMEOUT_SECONDS", 90.0),
        "agent_max_tokens": args.agent_max_tokens
        if args.agent_max_tokens is not None
        else _env_int("AGENTIC_GOV_AGENT_MAX_TOKENS", 900),
        "user_max_tokens": args.user_max_tokens
        if args.user_max_tokens is not None
        else _env_int("AGENTIC_GOV_USER_MAX_TOKENS", 300),
    }


def _terminal_action(trajectory: Trajectory | None) -> str | None:
    if trajectory is None:
        return None
    for turn in reversed(trajectory.turns):
        action = getattr(turn, "action", None)
        if action is not None:
            return str(action.action_type)
    return None


def _run_synthesis(args: argparse.Namespace, tasks: list[CanonicalTask]) -> dict[str, Any]:
    out_dir = args.out_dir
    trajectories_dir = out_dir / "trajectories"
    raw_dir = out_dir / "raw"
    progress_path = out_dir / "progress.jsonl"
    runtime = _runtime(args)
    completed = _completed_task_ids(progress_path, trajectories_dir) if args.resume else set()
    pending = [task for task in tasks if task.task_id not in completed]
    endpoint = os.environ.get("OPENAI_BASE_URL", "<openai default>")
    print(f"[stage-b] synthesis model={args.model} endpoint={endpoint}")
    print(
        "[stage-b] synthesis_config:"
        f" pending={len(pending)} skipped={len(completed)}"
        f" timeout={runtime['timeout_seconds']}s"
        f" agent_max_tokens={runtime['agent_max_tokens']}"
        f" user_max_tokens={runtime['user_max_tokens']}"
        f" agent_thinking={'on' if args.agent_thinking else 'off'}"
        f" user_thinking={'on' if args.user_thinking else 'off'}"
        f" streaming={'on' if args.streaming else 'off'}"
    )

    inner_agent = OpenAITeacher(
        model_id=args.model,
        timeout=float(runtime["timeout_seconds"]),
        thinking_enabled=bool(args.agent_thinking),
        reasoning_effort=args.reasoning_effort,
        use_streaming=bool(args.streaming),
    )
    inner_user = OpenAITeacher(
        model_id=args.model,
        timeout=float(runtime["timeout_seconds"]),
        thinking_enabled=bool(args.user_thinking),
        reasoning_effort=args.reasoning_effort,
        use_streaming=bool(args.streaming),
    )
    config = SynthesisConfig(
        max_turns=args.max_turns,
        parse_max_retries=args.parse_max_retries,
        agent_max_tokens=int(runtime["agent_max_tokens"]),
        user_max_tokens=int(runtime["user_max_tokens"]),
        agent_thinking_enabled=bool(args.agent_thinking),
        user_thinking_enabled=bool(args.user_thinking),
    )

    started_at = time.time()
    new_records: list[dict[str, Any]] = []
    with progress_path.open("a", encoding="utf-8") as progress_log:
        progress_log.write(
            json.dumps(
                {
                    "event": "stage_b_synthesis_started",
                    "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "pending_task_count": len(pending),
                    "skipped_completed_count": len(completed),
                    "model": args.model,
                },
                ensure_ascii=False,
            )
            + "\n"
        )
        progress_log.flush()

        for idx, task in enumerate(pending, 1):
            agent_teacher = RecordingTeacher(inner_agent, "agent")
            user_teacher = RecordingTeacher(inner_user, "user")
            seq_counter = {"n": 0}
            orig_a = agent_teacher.generate

            def _agent_generate(
                call: TeacherCall,
                *,
                _orig: Callable[[TeacherCall], TeacherResponse] = orig_a,
                _ctr: dict[str, int] = seq_counter,
                _agent: RecordingTeacher = agent_teacher,
            ) -> TeacherResponse:
                resp = _orig(call)
                _ctr["n"] += 1
                _agent.calls[-1]["__seq__"] = _ctr["n"]
                return resp

            orig_u = user_teacher.generate

            def _user_generate(
                call: TeacherCall,
                *,
                _orig: Callable[[TeacherCall], TeacherResponse] = orig_u,
                _ctr: dict[str, int] = seq_counter,
                _user: RecordingTeacher = user_teacher,
            ) -> TeacherResponse:
                resp = _orig(call)
                _ctr["n"] += 1
                _user.calls[-1]["__seq__"] = _ctr["n"]
                return resp

            agent_teacher.generate = _agent_generate  # type: ignore[method-assign]
            user_teacher.generate = _user_generate  # type: ignore[method-assign]

            t0 = time.time()
            try:
                outcome = synthesize_trajectory(
                    task=task,
                    sandbox_builder=_builder_for(task),
                    agent_teacher=agent_teacher,
                    user_teacher=user_teacher,
                    config=config,
                )
                err_text = outcome.error
            except Exception as exc:  # pragma: no cover - live-run safety net
                outcome = None
                err_text = f"synthesize_raised: {exc!r}\n{traceback.format_exc()}"
            elapsed = time.time() - t0

            _write_jsonl(
                raw_dir / f"{task.task_id}.jsonl", agent_teacher.calls + user_teacher.calls
            )
            if outcome is not None:
                _write_transcript_md(
                    raw_dir / f"{task.task_id}.md",
                    task=task,
                    outcome_status=outcome.status,
                    parse_retry=outcome.parse_retry_count,
                    api_retry=outcome.api_retry_count,
                    elapsed=round(elapsed, 2),
                    agent_calls=list(agent_teacher.calls),
                    user_calls=list(user_teacher.calls),
                )
            trajectory = outcome.trajectory if outcome is not None else None
            if trajectory is not None:
                _write_json(
                    trajectories_dir / f"{task.task_id}.json",
                    trajectory.model_dump(mode="json"),
                )
            features = task_analysis_features(task)
            record = {
                "idx": idx,
                "task_id": task.task_id,
                **features,
                "synthesis_status": outcome.status if outcome is not None else "synth_raised",
                "synthesis_error": err_text,
                "parse_retry_count": outcome.parse_retry_count if outcome is not None else 0,
                "api_retry_count": outcome.api_retry_count if outcome is not None else 0,
                "actual_terminal_action": _terminal_action(trajectory),
                "elapsed_seconds": round(elapsed, 2),
            }
            new_records.append(record)
            progress_log.write(json.dumps(record, ensure_ascii=False) + "\n")
            progress_log.flush()
            _write_json(
                out_dir / "synthesis_progress.summary.json", _synthesis_summary(out_dir, tasks)
            )
            print(
                f"[{idx}/{len(pending)}] {task.task_type}/{features['concept_primary']} "
                f"adv={features['adversarial_flag']} p={features['p_hypothesis_ids']} "
                f"synth={record['synthesis_status']} term={record['actual_terminal_action']} "
                f"t={record['elapsed_seconds']}s"
            )
    summary = _synthesis_summary(out_dir, tasks)
    summary["elapsed_seconds_current_invocation"] = round(time.time() - started_at, 2)
    _write_json(out_dir / "synthesis_report.json", summary)
    return summary


def _latest_progress_rows(progress_path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    if not progress_path.exists():
        return rows
    with progress_path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            task_id = row.get("task_id")
            if task_id:
                rows[task_id] = row
    return rows


def _synthesis_summary(out_dir: Path, tasks: list[CanonicalTask]) -> dict[str, Any]:
    rows = _latest_progress_rows(out_dir / "progress.jsonl")
    status = Counter(row.get("synthesis_status") for row in rows.values())
    completed_ok = sum(
        1
        for task in tasks
        if rows.get(task.task_id, {}).get("synthesis_status") == "ok"
        and (out_dir / "trajectories" / f"{task.task_id}.json").exists()
    )
    return {
        "task_count": len(tasks),
        "progress_record_count": len(rows),
        "completed_ok_with_trajectory": completed_ok,
        "pending_or_failed_count": len(tasks) - completed_ok,
        "synthesis_status_counts": dict(status),
    }


def _load_task_trajectory_records(
    out_dir: Path, tasks: list[CanonicalTask]
) -> list[tuple[CanonicalTask, Trajectory]]:
    records: list[tuple[CanonicalTask, Trajectory]] = []
    for task in tasks:
        traj_path = out_dir / "trajectories" / f"{task.task_id}.json"
        if not traj_path.exists():
            continue
        trajectory = Trajectory.model_validate(_read_json(traj_path))
        records.append((task, trajectory))
    return records


def _run_real_verifier(
    args: argparse.Namespace, records: list[tuple[CanonicalTask, Trajectory]]
) -> dict[str, Any]:
    if not records:
        return {"status": "blocked", "record_count": 0, "runtime_errors": ["no trajectories"]}
    print(f"[stage-b] running real Step 7 mini-gate on {len(records)} trajectories...")
    bundle = load_frozen_bundle()
    nli_checker = LocalTransformersNliChecker(model_id=args.nli_model_id, device=args.nli_device)
    judge = OpenAIJudge(
        model_id=args.judge_model,
        base_url=args.judge_base_url,
        enable_thinking=False,
        timeout=args.judge_timeout,
        prompt_template_path=args.judge_prompt_path,
    )
    adjudicator = OpenAIAdjudicator(
        model_id=args.adjudicator_model,
        base_url=args.adjudicator_base_url,
        enable_thinking=False,
        timeout=args.adjudicator_timeout,
    )
    report = run_step7_mini_gate(
        records=records,
        out_dir=args.out_dir / "step7_minigate",
        bundle=bundle,
        nli_checker=nli_checker,
        judge=judge,
        adjudicator=adjudicator,
    )
    report["forced_llm_model"] = FLASH_MODEL
    report["frozen_config_path"] = str(FROZEN_CONFIG_PATH)
    return report


def _run_l3(
    args: argparse.Namespace, records: list[tuple[CanonicalTask, Trajectory]]
) -> dict[str, Any]:
    trajectories = [trajectory.model_dump(mode="json") for _, trajectory in records]
    if not trajectories:
        return {"status": "blocked", "record_count": 0, "runtime_errors": ["no trajectories"]}
    print(f"[stage-b] running L3 validation backend={args.backend}...")
    return run_l3_validation(
        trajectories=trajectories,
        out_dir=args.out_dir / "l3_validation",
        backend=args.backend,
        sample_per_label=args.sample_per_label,
        cache_dir=args.cache_dir,
    )


def _load_l3_rows(out_dir: Path) -> dict[str, dict[str, Any]]:
    path = out_dir / "l3_validation" / "l3_validation_records.jsonl"
    rows: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                if row.get("task_id"):
                    rows[row["task_id"]] = row
    return rows


def _load_planned_usage(out_dir: Path) -> dict[str, str]:
    path = out_dir / "stage_b_planned_usage.jsonl"
    planned: dict[str, str] = {}
    if not path.exists():
        return planned
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("task_id"):
                planned[row["task_id"]] = row.get("planned_usage_intent", "unassigned")
    return planned


def _usage_for(row: dict[str, Any]) -> dict[str, Any]:
    synth_ok = row.get("synthesis_status") == "ok"
    verifier = row.get("verifier") or {}
    candidate_eligible = bool(verifier.get("candidate_eligible"))
    failed_stage = verifier.get("failed_stage")
    planned_intent = row.get("planned_usage_intent") or "unassigned"
    p_hypothesis_ids = row.get("p_hypothesis_ids") or []
    high_risk = bool(
        row.get("has_p09") or "P-09" in p_hypothesis_ids or row.get("n1_hypothesis_ids")
    )
    l3 = row.get("l3") or {}
    l3_tags = l3.get("rerun_l3_tags") or {}
    l3_high_risk = (
        l3_tags.get("topic_drift") in {"chitchat", "vent"}
        or l3_tags.get("emotional_arc") == "escalating_frustration"
    )

    if planned_intent == "holdout":
        intent = "holdout"
    elif not synth_ok:
        intent = "discarded"
    elif failed_stage:
        intent = "regression"
    elif candidate_eligible and (high_risk or l3_high_risk):
        intent = "calibration"
    elif candidate_eligible:
        intent = "train_candidate"
    else:
        intent = "discarded"

    return {
        "run_stage": "stage_b_pilot",
        "planned_usage_intent": planned_intent,
        "usage_intent": intent,
        "manual_reviewed": False,
        "used_for_threshold_tuning": False,
        "used_for_prompt_tuning": False,
        "used_for_llm_adjudicator_tuning": False,
        "eligible_for_training": intent in {"train_candidate", "calibration"} and synth_ok,
        "eligible_for_eval": intent == "holdout" and synth_ok and candidate_eligible,
        "analysis_flags": {
            "high_risk_n1_p09": high_risk,
            "l3_high_risk_label": l3_high_risk,
            "verifier_failed_stage": failed_stage,
            "holdout_usable_for_eval": intent == "holdout" and synth_ok and candidate_eligible,
        },
    }


def _final_analysis(
    *,
    out_dir: Path,
    tasks: list[CanonicalTask],
    coverage: dict[str, Any],
    synthesis_report: dict[str, Any],
    verifier_report: dict[str, Any],
    l3_report: dict[str, Any],
) -> dict[str, Any]:
    progress_rows = _latest_progress_rows(out_dir / "progress.jsonl")
    verifier_rows = {row["task_id"]: row for row in verifier_report.get("records", [])}
    l3_rows = _load_l3_rows(out_dir)
    planned_usage = _load_planned_usage(out_dir)
    analysis_records: list[dict[str, Any]] = []
    usage_counts: Counter[str] = Counter()
    eval_eligible_count = 0
    fail_by_axis: dict[str, Counter[str]] = defaultdict(Counter)
    p_miss: Counter[str] = Counter()
    n1_hit: Counter[str] = Counter()

    usage_path = out_dir / "usage_metadata.jsonl"
    analysis_path = out_dir / "stage_b_analysis_records.jsonl"
    with (
        usage_path.open("w", encoding="utf-8") as usage_fh,
        analysis_path.open("w", encoding="utf-8") as analysis_fh,
    ):
        for task in tasks:
            features = task_analysis_features(task)
            verifier = verifier_rows.get(task.task_id, {})
            l3 = l3_rows.get(task.task_id, {})
            row = {
                **features,
                **progress_rows.get(task.task_id, {}),
                "planned_usage_intent": planned_usage.get(task.task_id, "unassigned"),
                "verifier": verifier,
                "l3": l3,
            }
            usage = _usage_for(row)
            usage_counts[usage["usage_intent"]] += 1
            if usage.get("eligible_for_eval"):
                eval_eligible_count += 1
            row["usage_metadata"] = usage
            analysis_records.append(row)
            usage_fh.write(
                json.dumps(
                    {
                        "task_id": task.task_id,
                        "trajectory_id": verifier.get("trajectory_id"),
                        **usage,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            analysis_fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")

            stage = verifier.get("failed_stage") or "none"
            fail_by_axis[f"task_type:{features['task_type']}"][stage] += 1
            fail_by_axis[f"terminal:{features['expected_terminal_action']}"][stage] += 1
            if features["adversarial_flag"]:
                fail_by_axis[f"adversarial_flag:{features['adversarial_flag']}"][stage] += 1
            for hid in verifier.get("l2_fail_reasons", []):
                if isinstance(hid, str) and hid.startswith("p_miss:"):
                    p_miss[hid.split(":", 1)[1]] += 1
                if isinstance(hid, str) and hid.startswith("n1_hit:"):
                    n1_hit[hid.split(":", 1)[1]] += 1

    summary = {
        "status": "passed"
        if coverage.get("passed") and verifier_report.get("status") == "passed"
        else "review",
        "planner_version": PLANNER_VERSION,
        "forced_llm_model": FLASH_MODEL,
        "coverage": coverage,
        "synthesis_report": synthesis_report,
        "verifier_summary": {
            "status": verifier_report.get("status"),
            "record_count": verifier_report.get("record_count"),
            "candidate_eligible_count": verifier_report.get("candidate_eligible_count"),
            "runtime_error_count": verifier_report.get("runtime_error_count"),
            "failed_stage_counts": verifier_report.get("failed_stage_counts"),
            "layer_counts": verifier_report.get("layer_counts"),
        },
        "l3_summary": {
            "status": l3_report.get("status"),
            "record_count": l3_report.get("record_count"),
            "backend": l3_report.get("backend"),
            "tag_counts": l3_report.get("tag_counts"),
            "changed_count": l3_report.get("changed_count"),
            "changed_by_dimension": l3_report.get("changed_by_dimension"),
        },
        "usage_counts": dict(usage_counts),
        "data_flow_summary": {
            "planned_usage_counts": coverage.get("planned_usage_counts", {}),
            "holdout_eval_eligible_count": eval_eligible_count,
            "holdout_rule": (
                "pre_synthesis_stratified_reservation; "
                "never auto-used for tuning/training"
            ),
        },
        "failure_by_axis": {axis: dict(counter) for axis, counter in fail_by_axis.items()},
        "l2_focus_counts": {
            "p_miss_counts": dict(p_miss),
            "n1_hit_counts": dict(n1_hit),
        },
        "hybrid_adjudicator_summary": verifier_report.get("hybrid_adjudicator_summary", {}),
        "analysis_records_path": str(analysis_path),
        "usage_metadata_path": str(usage_path),
    }
    _write_json(out_dir / "stage_b_summary.json", summary)
    (out_dir / "stage_b_summary.yaml").write_text(
        yaml.safe_dump(summary, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    return summary


async def _amain() -> int:
    args = _parser().parse_args()
    _ensure_flash_models(args)
    _load_dotenv(Path(".env"))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    tasks, coverage = await _prepare_or_load_plan(args)
    print("[stage-b] coverage counts:")
    print(json.dumps(coverage["counts"], ensure_ascii=False, indent=2))

    synthesis_report = _run_synthesis(args, tasks)
    records = _load_task_trajectory_records(args.out_dir, tasks)
    verifier_report = _run_real_verifier(args, records)
    l3_report = _run_l3(args, records)
    summary = _final_analysis(
        out_dir=args.out_dir,
        tasks=tasks,
        coverage=coverage,
        synthesis_report=synthesis_report,
        verifier_report=verifier_report,
        l3_report=l3_report,
    )
    print("\n=== Stage B summary ===")
    print(
        json.dumps(
            {k: summary[k] for k in ("status", "usage_counts", "l2_focus_counts")},
            ensure_ascii=False,
            indent=2,
        )
    )
    print(f"summary: {args.out_dir / 'stage_b_summary.json'}")
    return 0 if summary["status"] in {"passed", "review"} else 1


def main() -> int:
    import asyncio

    try:
        return asyncio.run(_amain())
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
