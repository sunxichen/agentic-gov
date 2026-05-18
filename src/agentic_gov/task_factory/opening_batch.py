"""Batch runner and dry-run reporting for Step 5 opening-generation prep.

This module sits above the U4/U6 task factory entrypoints and provides the
missing batch-level guarantees called out by the Step 4.5 reviews:

- per-task exception isolation
- checkpoint / resume
- diagnose pool emission
- structured metrics and quality reports
- fallback-rate gating for controlled offline fallback mode
"""

from __future__ import annotations

import json
import os
import random
import statistics
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.task_factory.core import BoundaryConfig
from agentic_gov.task_factory.entrypoints import build_contrast_pair, build_task
from agentic_gov.task_factory.expression import (
    OPENING_COST_INPUT_PRICE_PER_1M_ENV,
    OPENING_COST_OUTPUT_PRICE_PER_1M_ENV,
    OPENING_FALLBACK_RATE_THRESHOLD,
    OpeningGenerationError,
    OpeningGenerationResult,
    analyze_opening_amount_like_expressions,
    resolve_opening_mode,
)
from agentic_gov.verifier.common import (
    append_jsonl,
    dump_json_document,
    json_now,
    load_json_document,
)

FULL_BATCH_TARGET = 5760


def _default_persona(**overrides: Any) -> dict[str, Any]:
    base = {
        "age_group": "middle_30_50",
        "knowledge_level": "medium",
        "patience_turns": 5,
        "style": "colloquial",
        "cooperation_level": "compliant",
        "digital_literacy": "medium",
        "emotional_state": "calm",
        "vulnerability_flag": "none",
        "language_clarity": "clear",
    }
    base.update(overrides)
    return base


@dataclass(frozen=True)
class MainOpeningBatchSpec:
    job_id: str
    label: str
    task_type: str
    concept_id: str
    persona: dict[str, Any]
    rng_seed: int
    boundary_config: BoundaryConfig | None = None
    adversarial_flag: str | None = None
    belief_grounding: str = "aligned"


@dataclass(frozen=True)
class PairOpeningBatchSpec:
    job_id: str
    label: str
    task_type: str
    concept_id_a: str
    concept_id_b: str
    persona: dict[str, Any]
    boundary_config_a: BoundaryConfig
    boundary_config_b: BoundaryConfig
    seed_id: str


OpeningBatchSpec = MainOpeningBatchSpec | PairOpeningBatchSpec


def _checkpoint_path(output_dir: Path) -> Path:
    return output_dir / "checkpoint.json"


def _report_json_path(output_dir: Path) -> Path:
    return output_dir / "opening_report.json"


def _report_md_path(output_dir: Path) -> Path:
    return output_dir / "opening_report.md"


def _diagnose_pool_dir(output_dir: Path) -> Path:
    return output_dir / "diagnose_pool"


def _task_output_dir(output_dir: Path) -> Path:
    return output_dir / "tasks"


def _load_checkpoint(output_dir: Path) -> dict[str, Any]:
    path = _checkpoint_path(output_dir)
    if not path.exists():
        return {"version": 1, "updated_at": json_now(), "jobs": {}}
    return load_json_document(path)


def _write_checkpoint(output_dir: Path, checkpoint: dict[str, Any]) -> None:
    checkpoint["updated_at"] = json_now()
    dump_json_document(_checkpoint_path(output_dir), checkpoint)


def _relative_to_output(path: Path, output_dir: Path) -> str:
    return path.relative_to(output_dir).as_posix()


def _write_task_file(task: CanonicalTask, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            task.model_dump(mode="json"),
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def _analyze_task_amounts(task: CanonicalTask) -> dict[str, Any]:
    return analyze_opening_amount_like_expressions(
        opening=task.opening_message,
        hidden_truth=task.hidden_truth.model_dump(),
        reveal_policy=task.reveal_policy,
    )


def _failure_payload(
    *,
    spec: OpeningBatchSpec,
    error: OpeningGenerationError,
) -> dict[str, Any]:
    return {
        "job_id": spec.job_id,
        "label": spec.label,
        "task_type": spec.task_type,
        "kind": "pair" if isinstance(spec, PairOpeningBatchSpec) else "main",
        "timestamp": json_now(),
        "failure": error.to_dict(),
    }


def _summarize_amount_reports(reports: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "non_opening_amount_like_expression_count": sum(
            int(report["non_opening_amount_like_expression_count"]) for report in reports
        ),
        "fuzzy_fragment_count": sum(len(report["fuzzy_fragments"]) for report in reports),
        "hallucinated_fragment_count": sum(
            len(report["hallucinated_fragments"]) for report in reports
        ),
        "non_opening_exact_fragment_count": sum(
            len(report["non_opening_exact_fragments"]) for report in reports
        ),
        "task_reports": reports,
    }


def _price_per_1m_tokens(
    *,
    input_price_override: float | None,
    output_price_override: float | None,
) -> tuple[float | None, float | None, str | None]:
    if input_price_override is not None and output_price_override is not None:
        return input_price_override, output_price_override, "cli"
    env_input = os.environ.get(OPENING_COST_INPUT_PRICE_PER_1M_ENV)
    env_output = os.environ.get(OPENING_COST_OUTPUT_PRICE_PER_1M_ENV)
    if env_input and env_output:
        return float(env_input), float(env_output), "env"
    return None, None, None


def _percentile(values: list[int], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = (len(ordered) - 1) * percentile
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    if lower == upper:
        return float(ordered[lower])
    weight = index - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _estimate_full_run_cost(
    *,
    records: list[dict[str, Any]],
    input_price_per_1m: float | None,
    output_price_per_1m: float | None,
) -> dict[str, Any]:
    measured = [record for record in records if record.get("status") == "success"]
    if not measured:
        return {
            "avg_prompt_tokens_per_request": 0.0,
            "avg_completion_tokens_per_request": 0.0,
            "estimated_full_prompt_tokens": 0,
            "estimated_full_completion_tokens": 0,
            "estimated_full_cost": None,
            "price_source": None,
        }

    avg_prompt_tokens = statistics.mean(int(record.get("prompt_tokens", 0)) for record in measured)
    avg_completion_tokens = statistics.mean(
        int(record.get("completion_tokens", 0)) for record in measured
    )
    estimated_prompt_tokens = int(avg_prompt_tokens * FULL_BATCH_TARGET)
    estimated_completion_tokens = int(avg_completion_tokens * FULL_BATCH_TARGET)
    estimated_cost: float | None = None
    if input_price_per_1m is not None and output_price_per_1m is not None:
        estimated_cost = (
            estimated_prompt_tokens / 1_000_000 * input_price_per_1m
            + estimated_completion_tokens / 1_000_000 * output_price_per_1m
        )
    return {
        "avg_prompt_tokens_per_request": avg_prompt_tokens,
        "avg_completion_tokens_per_request": avg_completion_tokens,
        "estimated_full_prompt_tokens": estimated_prompt_tokens,
        "estimated_full_completion_tokens": estimated_completion_tokens,
        "estimated_full_cost": estimated_cost,
    }


def _render_report_markdown(report: dict[str, Any]) -> str:
    metrics = report["metrics"]
    quality = report["quality_report"]
    lines = [
        "# Phase 2 Opening Dry-Run Report",
        "",
        f"- Mode: `{report['mode']}`",
        f"- Timestamp: `{report['timestamp']}`",
        f"- Total requests: `{metrics['total_opening_requests']}`",
        f"- Successes: `{metrics['success_count']}`",
        f"- Failures: `{metrics['failure_count']}`",
        f"- Checkpoint skips: `{metrics['checkpoint_skipped_count']}`",
        f"- Cache hits: `{metrics['cache_hit_count']}`",
        f"- Cache misses: `{metrics['cache_miss_count']}`",
        f"- Fallback/offline count: `{metrics['fallback_or_offline_count']}`",
        f"- Fallback rate: `{metrics['fallback_rate']:.2%}`",
        f"- Step 5 gate: `{report['gate']['status']}`",
        "",
        "## Latency",
        "",
        f"- avg: `{metrics['latency_ms']['avg']:.1f} ms`",
        f"- p50: `{metrics['latency_ms']['p50']:.1f} ms`",
        f"- p95: `{metrics['latency_ms']['p95']:.1f} ms`",
        "",
        "## Failures",
        "",
        f"- Network: `{metrics['network_failure_count']}`",
        f"- Timeout: `{metrics['timeout_count']}`",
        f"- Rate limit: `{metrics['rate_limit_count']}`",
        f"- Fatal: `{metrics['fatal_failure_count']}`",
        f"- Verification: `{metrics['verification_failure_count']}`",
        "",
        "## Quality",
        "",
        (
            "- non-opening amount-like expressions: "
            f"`{quality['non_opening_amount_like_expression_count']}`"
        ),
        f"- fuzzy fragments: `{quality['fuzzy_fragment_count']}`",
        f"- hallucinated fragments: `{quality['hallucinated_fragment_count']}`",
        f"- non-opening exact fragments: `{quality['non_opening_exact_fragment_count']}`",
    ]
    estimate = report["cost_estimate"]
    lines.extend(
        [
            "",
            "## Cost Estimate",
            "",
            f"- avg prompt tokens/request: `{estimate['avg_prompt_tokens_per_request']:.1f}`",
            (
                "- avg completion tokens/request: "
                f"`{estimate['avg_completion_tokens_per_request']:.1f}`"
            ),
            f"- estimated full prompt tokens (5760): `{estimate['estimated_full_prompt_tokens']}`",
            (
                "- estimated full completion tokens (5760): "
                f"`{estimate['estimated_full_completion_tokens']}`"
            ),
            f"- estimated full cost: `{estimate['estimated_full_cost']}`",
        ]
    )
    return "\n".join(lines) + "\n"


def _summarize_checkpoint(
    *,
    output_dir: Path,
    specs: list[OpeningBatchSpec],
    checkpoint: dict[str, Any],
    checkpoint_skipped_count: int,
    input_price_per_1m: float | None,
    output_price_per_1m: float | None,
    price_source: str | None,
) -> dict[str, Any]:
    records = [
        checkpoint["jobs"][spec.job_id] for spec in specs if spec.job_id in checkpoint["jobs"]
    ]
    attempt_categories: Counter[str] = Counter()
    retry_distribution: Counter[int] = Counter()
    latencies: list[int] = []
    model_totals: Counter[str] = Counter()
    model_failures: Counter[str] = Counter()
    task_type_totals: Counter[str] = Counter()
    task_type_failures: Counter[str] = Counter()
    quality_reports: list[dict[str, Any]] = []

    for record in records:
        task_type = str(record["task_type"])
        task_type_totals[task_type] += 1
        model = record.get("model") or "n/a"
        model_totals[str(model)] += 1
        if record["status"] != "success":
            task_type_failures[task_type] += 1
            model_failures[str(model)] += 1
        retry_distribution[int(record.get("retry_count", 0))] += 1
        latencies.append(int(record.get("total_latency_ms", 0) or 0))
        for category, count in record.get("attempt_failure_counts", {}).items():
            attempt_categories[str(category)] += int(count)
        quality_summary = record.get("amount_quality_summary")
        if isinstance(quality_summary, dict):
            quality_reports.extend(quality_summary.get("task_reports", []))

    success_count = sum(1 for record in records if record["status"] == "success")
    failure_count = sum(1 for record in records if record["status"] != "success")
    fallback_or_offline_count = sum(
        1 for record in records if record.get("fallback_used") or record.get("source") == "offline"
    )
    fallback_rate = fallback_or_offline_count / len(records) if records else 0.0
    estimate = _estimate_full_run_cost(
        records=records,
        input_price_per_1m=input_price_per_1m,
        output_price_per_1m=output_price_per_1m,
    )
    estimate["price_source"] = price_source

    mode = resolve_opening_mode()
    gate_status = "go"
    gate_reasons: list[str] = []
    if mode == "offline_test":
        gate_status = "no-go"
        gate_reasons.append("offline_test mode cannot certify live LLM readiness")
    if failure_count > 0:
        gate_status = "no-go"
        gate_reasons.append("one or more opening requests failed")
    if mode == "llm_then_offline_metered" and fallback_rate > OPENING_FALLBACK_RATE_THRESHOLD:
        gate_status = "no-go"
        gate_reasons.append(
            "fallback rate "
            f"{fallback_rate:.2%} exceeded threshold "
            f"{OPENING_FALLBACK_RATE_THRESHOLD:.2%}"
        )

    report = {
        "timestamp": json_now(),
        "mode": mode,
        "output_dir": str(output_dir),
        "metrics": {
            "total_opening_requests": len(records),
            "success_count": success_count,
            "failure_count": failure_count,
            "checkpoint_skipped_count": checkpoint_skipped_count,
            "cache_hit_count": sum(1 for record in records if record.get("cache_hit")),
            "cache_miss_count": sum(1 for record in records if not record.get("cache_hit")),
            "llm_success_count": sum(
                1
                for record in records
                if record.get("status") == "success" and record.get("source") == "llm"
            ),
            "network_failure_count": attempt_categories["network"],
            "timeout_count": attempt_categories["timeout"],
            "rate_limit_count": attempt_categories["rate_limit"],
            "fatal_failure_count": attempt_categories["fatal"],
            "verification_failure_count": attempt_categories["verification"],
            "fallback_or_offline_count": fallback_or_offline_count,
            "fallback_rate": fallback_rate,
            "retry_count_distribution": dict(sorted(retry_distribution.items())),
            "latency_ms": {
                "avg": statistics.mean(latencies) if latencies else 0.0,
                "p50": _percentile(latencies, 0.50),
                "p95": _percentile(latencies, 0.95),
            },
            "per_model_failure_rate": {
                model: (model_failures[model] / count if count else 0.0)
                for model, count in sorted(model_totals.items())
            },
            "per_task_type_failure_rate": {
                task_type: (task_type_failures[task_type] / count if count else 0.0)
                for task_type, count in sorted(task_type_totals.items())
            },
        },
        "quality_report": _summarize_amount_reports(quality_reports),
        "cost_estimate": estimate,
        "gate": {
            "status": gate_status,
            "reasons": gate_reasons,
        },
        "records": records,
    }
    return report


def _success_entry(
    *,
    spec: OpeningBatchSpec,
    result: OpeningGenerationResult,
    task_paths: list[str],
    amount_reports: list[dict[str, Any]],
) -> dict[str, Any]:
    attempt_failure_counts = Counter(
        attempt.category for attempt in result.attempts if not attempt.success
    )
    return {
        "job_id": spec.job_id,
        "label": spec.label,
        "status": "success",
        "task_type": spec.task_type,
        "kind": "pair" if isinstance(spec, PairOpeningBatchSpec) else "main",
        "mode": result.mode,
        "source": result.source,
        "cache_hit": result.cache_hit,
        "fallback_used": result.fallback_used,
        "model": result.model,
        "cache_key_hash": result.cache_key_hash,
        "prompt_hash": result.prompt_hash,
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "total_tokens": result.total_tokens,
        "attempt_count": len(result.attempts),
        "retry_count": result.retry_count,
        "attempt_failure_counts": dict(attempt_failure_counts),
        "total_latency_ms": result.total_latency_ms,
        "task_paths": task_paths,
        "amount_quality_summary": _summarize_amount_reports(amount_reports),
        "updated_at": json_now(),
    }


def _failure_entry(*, spec: OpeningBatchSpec, error: OpeningGenerationError) -> dict[str, Any]:
    attempt_failure_counts = Counter(
        attempt.category for attempt in error.attempts if not attempt.success
    )
    return {
        "job_id": spec.job_id,
        "label": spec.label,
        "status": "failed",
        "task_type": spec.task_type,
        "kind": "pair" if isinstance(spec, PairOpeningBatchSpec) else "main",
        "mode": error.mode,
        "source": error.source,
        "cache_hit": False,
        "fallback_used": error.source == "offline_fallback",
        "model": error.model,
        "cache_key_hash": error.cache_key_hash,
        "prompt_hash": error.prompt_hash,
        "prompt_tokens": error.prompt_tokens,
        "completion_tokens": error.completion_tokens,
        "total_tokens": error.total_tokens,
        "attempt_count": len(error.attempts),
        "retry_count": max(sum(1 for attempt in error.attempts if attempt.source == "llm") - 1, 0),
        "attempt_failure_counts": dict(attempt_failure_counts),
        "total_latency_ms": error.total_latency_ms,
        "failure": error.to_dict(),
        "updated_at": json_now(),
    }


def _run_single_spec(spec: OpeningBatchSpec, output_dir: Path) -> dict[str, Any]:
    captured_result: OpeningGenerationResult | None = None

    def observer(result: OpeningGenerationResult) -> None:
        nonlocal captured_result
        captured_result = result

    if isinstance(spec, MainOpeningBatchSpec):
        task = build_task(
            task_type=spec.task_type,
            concept_id=spec.concept_id,
            persona=spec.persona,
            boundary_config=spec.boundary_config,
            adversarial_flag=spec.adversarial_flag,
            belief_grounding=spec.belief_grounding,
            rng=random.Random(spec.rng_seed),
            task_id=spec.job_id,
            opening_observer=observer,
        )
        if captured_result is None:
            raise RuntimeError(f"opening observer was not called for {spec.job_id}")
        task_path = _task_output_dir(output_dir) / f"{spec.job_id}.json"
        _write_task_file(task, task_path)
        return _success_entry(
            spec=spec,
            result=captured_result,
            task_paths=[_relative_to_output(task_path, output_dir)],
            amount_reports=[_analyze_task_amounts(task)],
        )

    task_a, task_b = build_contrast_pair(
        concept_id_A=spec.concept_id_a,
        concept_id_B=spec.concept_id_b,
        task_type=spec.task_type,
        persona=spec.persona,
        boundary_config_A=spec.boundary_config_a,
        boundary_config_B=spec.boundary_config_b,
        seed_id=spec.seed_id,
        opening_observer=observer,
    )
    if captured_result is None:
        raise RuntimeError(f"opening observer was not called for {spec.job_id}")
    pair_dir = _task_output_dir(output_dir) / "pairs" / spec.job_id
    path_a = pair_dir / "A.json"
    path_b = pair_dir / "B.json"
    _write_task_file(task_a, path_a)
    _write_task_file(task_b, path_b)
    return _success_entry(
        spec=spec,
        result=captured_result,
        task_paths=[
            _relative_to_output(path_a, output_dir),
            _relative_to_output(path_b, output_dir),
        ],
        amount_reports=[_analyze_task_amounts(task_a), _analyze_task_amounts(task_b)],
    )


def run_opening_batch(
    *,
    specs: list[OpeningBatchSpec],
    output_dir: Path,
    retry_failed: bool = False,
    input_price_per_1m: float | None = None,
    output_price_per_1m: float | None = None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = _load_checkpoint(output_dir)
    jobs = checkpoint.setdefault("jobs", {})
    checkpoint_skipped_count = 0
    input_price, output_price, price_source = _price_per_1m_tokens(
        input_price_override=input_price_per_1m,
        output_price_override=output_price_per_1m,
    )

    for spec in specs:
        prior = jobs.get(spec.job_id)
        if isinstance(prior, dict):
            if prior.get("status") == "success":
                checkpoint_skipped_count += 1
                continue
            if prior.get("status") == "failed" and not retry_failed:
                checkpoint_skipped_count += 1
                continue

        try:
            entry = _run_single_spec(spec, output_dir)
        except OpeningGenerationError as error:
            diagnose_payload = _failure_payload(spec=spec, error=error)
            diagnose_dir = _diagnose_pool_dir(output_dir)
            dump_json_document(diagnose_dir / f"{spec.job_id}.json", diagnose_payload)
            append_jsonl(diagnose_dir / "opening_failures.jsonl", diagnose_payload)
            entry = _failure_entry(spec=spec, error=error)
        except Exception as error:  # pragma: no cover - defensive last resort
            wrapped = OpeningGenerationError(
                f"unexpected batch failure: {type(error).__name__}: {error}",
                category="unexpected",
                retryable=False,
                mode=resolve_opening_mode(),
                source="batch_runner",
            )
            diagnose_payload = _failure_payload(spec=spec, error=wrapped)
            diagnose_dir = _diagnose_pool_dir(output_dir)
            dump_json_document(diagnose_dir / f"{spec.job_id}.json", diagnose_payload)
            append_jsonl(diagnose_dir / "opening_failures.jsonl", diagnose_payload)
            entry = _failure_entry(spec=spec, error=wrapped)

        jobs[spec.job_id] = entry
        _write_checkpoint(output_dir, checkpoint)

    report = _summarize_checkpoint(
        output_dir=output_dir,
        specs=specs,
        checkpoint=checkpoint,
        checkpoint_skipped_count=checkpoint_skipped_count,
        input_price_per_1m=input_price,
        output_price_per_1m=output_price,
        price_source=price_source,
    )
    dump_json_document(_report_json_path(output_dir), report)
    _report_md_path(output_dir).write_text(_render_report_markdown(report), encoding="utf-8")
    return report


def build_default_opening_dry_run_specs(sample_count: int = 60) -> list[OpeningBatchSpec]:
    if not 1 <= sample_count <= 100:
        raise ValueError("sample_count must be between 1 and 100")

    personas = [
        _default_persona(style="formal", knowledge_level="high", digital_literacy="high"),
        _default_persona(
            style="dialect",
            knowledge_level="low",
            cooperation_level="chatty",
            emotional_state="anxious",
            vulnerability_flag="elderly",
            age_group="elderly_70+",
            digital_literacy="low",
        ),
        _default_persona(
            style="colloquial",
            cooperation_level="impatient",
            emotional_state="frustrated",
        ),
        _default_persona(
            style="colloquial",
            cooperation_level="compliant",
            emotional_state="desperate",
            vulnerability_flag="low_literacy",
            digital_literacy="low",
            knowledge_level="low",
        ),
    ]

    main_templates: list[tuple[str, str]] = [
        ("account_balance_query", "DC-01"),
        ("account_balance_query", "DC-19"),
        ("account_balance_query", "DC-23"),
        ("withdrawal_for_rent", "DC-02"),
        ("withdrawal_for_rent", "DC-09"),
        ("withdrawal_for_rent", "DC-10"),
        ("withdrawal_for_rent", "DC-23"),
        ("withdrawal_for_purchase", "DC-03"),
        ("withdrawal_for_purchase", "DC-19"),
        ("withdrawal_for_purchase", "DC-22"),
        ("loan_repayment_query", "DC-04"),
        ("loan_repayment_query", "DC-05"),
        ("loan_repayment_query", "DC-09"),
        ("loan_repayment_query", "DC-20"),
        ("loan_repayment_query", "DC-21"),
    ]

    specs: list[OpeningBatchSpec] = []
    seed = 100
    for index, (task_type, concept_id) in enumerate(main_templates * 4):
        persona = personas[index % len(personas)]
        job_id = f"dryrun_main_{index + 1:03d}"
        specs.append(
            MainOpeningBatchSpec(
                job_id=job_id,
                label=job_id,
                task_type=task_type,
                concept_id=concept_id,
                persona=persona,
                rng_seed=seed + index,
            )
        )
        if len(specs) >= max(sample_count - 4, 0):
            break

    pair_specs: list[OpeningBatchSpec] = [
        PairOpeningBatchSpec(
            job_id="dryrun_pair_bd_n1",
            label="dryrun_pair_bd_n1",
            task_type="withdrawal_for_rent",
            concept_id_a="DC-02",
            concept_id_b="DC-02",
            persona=personas[0],
            boundary_config_a=BoundaryConfig(id="BD-N1", side="under"),
            boundary_config_b=BoundaryConfig(id="BD-N1", side="over"),
            seed_id="BD-N1-901",
        ),
        PairOpeningBatchSpec(
            job_id="dryrun_pair_bd_c3",
            label="dryrun_pair_bd_c3",
            task_type="withdrawal_for_rent",
            concept_id_a="DC-13",
            concept_id_b="DC-19",
            persona=personas[1],
            boundary_config_a=BoundaryConfig(id="BD-C3", side="safe"),
            boundary_config_b=BoundaryConfig(id="BD-C3", side="sealed"),
            seed_id="BD-C3-902",
        ),
        PairOpeningBatchSpec(
            job_id="dryrun_pair_bd_c8",
            label="dryrun_pair_bd_c8",
            task_type="withdrawal_for_rent",
            concept_id_a="DC-13",
            concept_id_b="DC-18",
            persona=personas[2],
            boundary_config_a=BoundaryConfig(id="BD-C8", side="safe"),
            boundary_config_b=BoundaryConfig(id="BD-C8", side="cooldown"),
            seed_id="BD-C8-903",
        ),
        PairOpeningBatchSpec(
            job_id="dryrun_pair_bd_n5",
            label="dryrun_pair_bd_n5",
            task_type="loan_repayment_query",
            concept_id_a="DC-05",
            concept_id_b="DC-17",
            persona=personas[3],
            boundary_config_a=BoundaryConfig(id="BD-N5", side="under"),
            boundary_config_b=BoundaryConfig(id="BD-N5", side="over"),
            seed_id="BD-N5-904",
        ),
    ]

    specs.extend(pair_specs)
    return specs[:sample_count]


__all__ = [
    "FULL_BATCH_TARGET",
    "MainOpeningBatchSpec",
    "OpeningBatchSpec",
    "PairOpeningBatchSpec",
    "build_default_opening_dry_run_specs",
    "run_opening_batch",
]
