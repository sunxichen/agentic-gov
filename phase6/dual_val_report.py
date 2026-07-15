"""Phase 6 T6 dual-val report and statistics contract.

Provides the machine-readable report structure that can record, for the same
checkpoint:

  * hard-val primary metrics (the new primary-effect evaluation set)
  * old-val canary metrics (regression canary, only-must-not-degrade)
  * task-level detail rows usable by task-level bootstrap CI
  * checkpoint and dataset lineage

SFT baseline fields remain explicitly pending until real CUDA detail rows are
provided.  S3 can then record an evaluated baseline without weakening the
pending-state guards used during Dev preparation.

This module is deliberately framework-free (no vLLM, no ART imports) so that
the pure report-building functions remain CPU-testable, mirroring the
``free_rollout_eval`` seam convention.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

DUAL_VAL_REPORT_VERSION = "1.0"
REPORT_TYPE = "dual_val"
PENDING_S3_CUDA = "pending_s3_cuda_execution"

# Bootstrap CI specification (filled by S3 after real evaluation runs).
BOOTSTRAP_DEFAULT_N = 10000
BOOTSTRAP_DEFAULT_ALPHA = 0.05

# Required task-level fields for bootstrap CI input rows.
TASK_DETAIL_REQUIRED_FIELDS: frozenset[str] = frozenset(
    {
        "task_id",
        "task_type",
        "expected_terminal_action",
        "strict_success",
        "rollouts_per_task",
        "success_count",
        "synthesis_dimension",
        "family_id",
    }
)

# Required top-level keys in a complete dual-val report.
REPORT_REQUIRED_KEYS: frozenset[str] = frozenset(
    {
        "report_version",
        "report_type",
        "checkpoint_lineage",
        "dataset_lineage",
        "hard_val_primary",
        "old_val_canary",
        "sft_baseline",
        "bootstrap_ci",
    }
)


def _pending_val_metrics() -> dict[str, Any]:
    """Return a val-metrics block with all metric fields pending S3."""

    return {
        "status": PENDING_S3_CUDA,
        "strict_success_rate": None,
        "task_pass_at_k_rate": None,
        "rollout_strict_success_rate": None,
        "n_evaluated": None,
        "n_tasks": None,
        "rollouts_per_task": None,
        "by_task_type": {},
        "by_expected_terminal_action": {},
        "by_synthesis_dimension": {},
        "task_detail_rows": [],
    }


def build_checkpoint_lineage(
    *,
    checkpoint_name: str | None = None,
    checkpoint_path: str | None = None,
    sft_baseline_checkpoint: str | None = None,
    probe_checkpoint: str | None = None,
    eval_date: str | None = None,
    eval_run_id: str | None = None,
) -> dict[str, Any]:
    """Build the checkpoint lineage block.

    All fields default to ``None`` (pending S3).  The ``sft_baseline_checkpoint``
    is explicitly marked pending so consumers never mistake a missing baseline
    for a zero.
    """

    return {
        "checkpoint_name": checkpoint_name,
        "checkpoint_path": checkpoint_path,
        "sft_baseline_checkpoint": sft_baseline_checkpoint or PENDING_S3_CUDA,
        "probe_checkpoint": probe_checkpoint,
        "eval_date": eval_date,
        "eval_run_id": eval_run_id,
    }


def build_dataset_lineage(
    *,
    hard_val_source: str,
    hard_val_task_count: int,
    hard_val_family_prefix: str,
    hard_val_seed: int,
    hard_val_generator: str = "src/agentic_gov/hard_instance_generator.py",
    hard_val_synthesis_stage: str = "hard_case_mining",
    old_val_source: str | None = None,
    old_val_task_count: int | None = None,
) -> dict[str, Any]:
    """Build the dataset lineage block.

    Hard-val lineage is known at freeze time (T6).  Old-val canary lineage may
    be pending if the Stream① dataset root is not yet available locally.
    """

    return {
        "hard_val": {
            "source": hard_val_source,
            "task_count": hard_val_task_count,
            "family_prefix": hard_val_family_prefix,
            "seed": hard_val_seed,
            "generator": hard_val_generator,
            "synthesis_stage": hard_val_synthesis_stage,
        },
        "old_val_canary": {
            "source": old_val_source,
            "task_count": old_val_task_count,
            "note": "regression canary, preserved from original val split",
        },
    }


def build_task_detail_row(
    *,
    task_id: str,
    task_type: str,
    expected_terminal_action: str,
    strict_success: bool,
    rollouts_per_task: int,
    success_count: int,
    synthesis_dimension: str | None = None,
    family_id: str | None = None,
    flow_variant: str | None = None,
    recovery_code: str | None = None,
) -> dict[str, Any]:
    """Build one task-level detail row for bootstrap CI.

    Each row captures per-task pass/fail under a given checkpoint so that
    task-level bootstrap CI can be computed without re-running rollouts.
    """

    return {
        "task_id": task_id,
        "task_type": task_type,
        "expected_terminal_action": expected_terminal_action,
        "strict_success": strict_success,
        "rollouts_per_task": rollouts_per_task,
        "success_count": success_count,
        "synthesis_dimension": synthesis_dimension,
        "family_id": family_id,
        "flow_variant": flow_variant,
        "recovery_code": recovery_code,
    }


def validate_task_detail_rows(rows: Sequence[Mapping[str, Any]]) -> None:
    """Validate that task detail rows have unique task IDs and required fields.

    Raises ``ValueError`` on duplicate task IDs, missing required fields, or
    inconsistent counts.
    """

    if not rows:
        raise ValueError("task detail rows must be non-empty")
    task_ids: list[str] = []
    for idx, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"task detail row at index {idx} must be a mapping")
        missing = TASK_DETAIL_REQUIRED_FIELDS - set(row.keys())
        if missing:
            raise ValueError(f"task detail row at index {idx} missing fields: {sorted(missing)}")
        tid = row.get("task_id")
        if not isinstance(tid, str) or not tid:
            raise ValueError(f"task detail row at index {idx} has invalid task_id: {tid!r}")
        task_ids.append(tid)
        rollouts_per_task = row.get("rollouts_per_task")
        success_count = row.get("success_count")
        strict_success = row.get("strict_success")
        if (
            not isinstance(rollouts_per_task, int)
            or isinstance(rollouts_per_task, bool)
            or rollouts_per_task < 1
        ):
            raise ValueError(
                f"task detail row at index {idx} has invalid rollouts_per_task: "
                f"{rollouts_per_task!r}"
            )
        if (
            not isinstance(success_count, int)
            or isinstance(success_count, bool)
            or not 0 <= success_count <= rollouts_per_task
        ):
            raise ValueError(
                f"task detail row at index {idx} has invalid success_count: {success_count!r}"
            )
        if not isinstance(strict_success, bool):
            raise ValueError(
                f"task detail row at index {idx} has invalid strict_success: {strict_success!r}"
            )
        if strict_success != (success_count > 0):
            raise ValueError(
                f"task detail row at index {idx} strict_success is inconsistent "
                f"with success_count={success_count}"
            )
    duplicates = sorted({tid for tid in task_ids if task_ids.count(tid) > 1})
    if duplicates:
        raise ValueError(f"duplicate task_id values in detail rows: {duplicates[:5]}")
    if len(set(task_ids)) != len(rows):
        raise ValueError(f"task ID count ({len(set(task_ids))}) != row count ({len(rows)})")


def consume_evaluator_detail_rows(
    rollout_rows: Sequence[Mapping[str, Any]],
    *,
    rollouts_per_task: int,
    hard_val_manifest: Sequence[Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Convert per-rollout evaluator output into exactly one task-level row per task.

    The evaluator (``free_rollout_eval``) emits one detail row per rollout
    with fields like ``task_id``, ``rollout_index``, ``strict_success``,
    ``task_type``, ``expected_terminal_action``.  This function groups them
    by ``task_id``, validates that every task has exactly
    ``rollouts_per_task`` rows, and produces one summary row per task with
    ``success_count`` and ``strict_success`` (pass if success_count > 0).

    When ``hard_val_manifest`` is provided (the hard-val generation manifest),
    each task-level row is enriched with ``synthesis_dimension``,
    ``family_id``, ``flow_variant``, and ``recovery_code`` from the manifest.

    Raises ``ValueError`` on:
      * duplicate task_ids in the output
      * tasks with wrong rollout count
      * missing required fields in the output
    """

    if rollouts_per_task < 1:
        raise ValueError(f"rollouts_per_task must be >= 1, got {rollouts_per_task}")
    if not rollout_rows:
        raise ValueError("rollout_rows must be non-empty")

    # Build manifest lookup for enrichment.
    manifest_by_task: dict[str, dict[str, Any]] = {}
    if hard_val_manifest is not None:
        for mrow in hard_val_manifest:
            if not isinstance(mrow, Mapping):
                continue
            tid = mrow.get("task_id")
            if isinstance(tid, str) and tid:
                manifest_by_task[tid] = dict(mrow)

    # Group rollout rows by task_id.
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rrow in rollout_rows:
        if not isinstance(rrow, Mapping):
            raise ValueError("rollout row must be a mapping")
        tid = rrow.get("task_id")
        if not isinstance(tid, str) or not tid:
            raise ValueError(f"rollout row has invalid task_id: {tid!r}")
        grouped[tid].append(dict(rrow))

    # Build one task-level row per task.
    task_rows: list[dict[str, Any]] = []
    for task_id in sorted(grouped):
        rows_for_task = grouped[task_id]
        k = len(rows_for_task)
        if k != rollouts_per_task:
            raise ValueError(
                f"task_id={task_id!r} has {k} rollout rows but expected "
                f"rollouts_per_task={rollouts_per_task}"
            )
        # Validate rollout_index completeness.
        raw_indices: list[int] = [
            r["rollout_index"] for r in rows_for_task if isinstance(r.get("rollout_index"), int)
        ]
        indices = sorted(raw_indices)
        if indices and indices != list(range(rollouts_per_task)):
            raise ValueError(
                f"task_id={task_id!r} rollout_index set must be 0..{rollouts_per_task - 1}, "
                f"got {indices}"
            )

        # Extract consistent metadata from first row.
        first = rows_for_task[0]
        task_type = first.get("task_type")
        expected_terminal = first.get("expected_terminal_action")
        if not isinstance(task_type, str) or not task_type:
            raise ValueError(f"task_id={task_id!r} missing task_type")
        if not isinstance(expected_terminal, str) or not expected_terminal:
            raise ValueError(f"task_id={task_id!r} missing expected_terminal_action")

        success_count = sum(1 for r in rows_for_task if r.get("strict_success") is True)
        strict_success = success_count > 0

        # Enrich from manifest if available.
        mrow = manifest_by_task.get(task_id, {})
        synthesis_dimension = mrow.get("synthesis_dimension")
        family_id = mrow.get("family_id")
        flow_variant = mrow.get("flow_variant")
        recovery_code = mrow.get("recovery_code")

        task_rows.append(
            build_task_detail_row(
                task_id=task_id,
                task_type=task_type,
                expected_terminal_action=expected_terminal,
                strict_success=strict_success,
                rollouts_per_task=rollouts_per_task,
                success_count=success_count,
                synthesis_dimension=synthesis_dimension,
                family_id=family_id,
                flow_variant=flow_variant,
                recovery_code=recovery_code,
            )
        )

    # Final validation: unique task IDs, required fields.
    validate_task_detail_rows(task_rows)
    return task_rows


def build_val_metrics(
    detail_rows: Sequence[Mapping[str, Any]] | None = None,
    *,
    rollouts_per_task: int | None = None,
) -> dict[str, Any]:
    """Build val metrics from task-level detail rows.

    When ``detail_rows`` is ``None`` or empty, returns a pending block.
    Otherwise aggregates strict-success rate, per-bucket breakdowns, and
    embeds the task-level rows for downstream bootstrap CI.

    Calls :func:`validate_task_detail_rows` to enforce exactly one row per
    task and unique task IDs before aggregation.
    """

    if not detail_rows:
        return _pending_val_metrics()

    rows = [dict(r) for r in detail_rows]
    validate_task_detail_rows(rows)
    row_rollout_counts = {int(r["rollouts_per_task"]) for r in rows}
    if len(row_rollout_counts) != 1:
        raise ValueError(
            f"detail rows have inconsistent rollouts_per_task: {sorted(row_rollout_counts)}"
        )
    observed_rollouts_per_task = next(iter(row_rollout_counts))
    if rollouts_per_task is not None and rollouts_per_task != observed_rollouts_per_task:
        raise ValueError(
            f"rollouts_per_task={rollouts_per_task} does not match detail rows "
            f"({observed_rollouts_per_task})"
        )
    n = len(rows)
    strict = sum(1 for r in rows if r.get("strict_success") is True)
    total_successes = sum(int(r["success_count"]) for r in rows)
    total_rollouts = n * observed_rollouts_per_task

    def _by(key: str) -> dict[str, dict[str, Any]]:
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            groups[str(r.get(key) or "<unknown>")].append(r)
        result: dict[str, dict[str, Any]] = {}
        for name, items in sorted(groups.items()):
            sub_n = len(items)
            sub_strict = sum(1 for r in items if r.get("strict_success") is True)
            sub_successes = sum(int(r["success_count"]) for r in items)
            sub_rollouts = sum(int(r["rollouts_per_task"]) for r in items)
            result[name] = {
                "n_tasks": sub_n,
                "strict_success_rate": sub_strict / sub_n if sub_n else 0.0,
                "task_pass_at_k_rate": sub_strict / sub_n if sub_n else 0.0,
                "rollout_strict_success_rate": (
                    sub_successes / sub_rollouts if sub_rollouts else 0.0
                ),
            }
        return result

    task_pass_at_k_rate = strict / n if n else 0.0
    return {
        "status": "evaluated",
        "strict_success_rate": task_pass_at_k_rate,
        "task_pass_at_k_rate": task_pass_at_k_rate,
        "rollout_strict_success_rate": (
            total_successes / total_rollouts if total_rollouts else 0.0
        ),
        "n_evaluated": n,
        "n_tasks": n,
        "rollouts_per_task": observed_rollouts_per_task,
        "by_task_type": _by("task_type"),
        "by_expected_terminal_action": _by("expected_terminal_action"),
        "by_synthesis_dimension": _by("synthesis_dimension"),
        "task_detail_rows": rows,
    }


def bootstrap_ci_spec(
    *,
    n_bootstrap: int = BOOTSTRAP_DEFAULT_N,
    alpha: float = BOOTSTRAP_DEFAULT_ALPHA,
) -> dict[str, Any]:
    """Return the bootstrap CI specification for task-level comparison.

    The actual CI values are pending S3 CUDA execution.  This spec records
    the method and parameters so S3 can fill in the results deterministically.
    """

    return {
        "status": PENDING_S3_CUDA,
        "method": "task_level_bootstrap",
        "n_bootstrap": n_bootstrap,
        "alpha": alpha,
        "hard_val_lift_vs_sft_baseline": {
            "point_estimate": None,
            "ci_lower": None,
            "ci_upper": None,
        },
        "old_val_canary_delta_vs_sft_baseline": {
            "point_estimate": None,
            "ci_lower": None,
            "ci_upper": None,
        },
    }


def _pending_sft_baseline() -> dict[str, Any]:
    return {
        "status": PENDING_S3_CUDA,
        "hard_val_strict_success_rate": None,
        "old_val_strict_success_rate": None,
        "hard_val_task_pass_at_k_rate": None,
        "old_val_task_pass_at_k_rate": None,
        "hard_val_rollouts_per_task": None,
        "old_val_rollouts_per_task": None,
    }


def _evaluated_sft_baseline(
    hard_val_metrics: Mapping[str, Any],
    old_val_metrics: Mapping[str, Any],
) -> dict[str, Any]:
    for name, metrics in (
        ("hard_val_primary", hard_val_metrics),
        ("old_val_canary", old_val_metrics),
    ):
        if metrics.get("status") != "evaluated":
            raise ValueError(
                f"{name} must be evaluated before recording the current checkpoint "
                "as the SFT baseline"
            )
    return {
        "status": "evaluated",
        "hard_val_strict_success_rate": hard_val_metrics["rollout_strict_success_rate"],
        "old_val_strict_success_rate": old_val_metrics["rollout_strict_success_rate"],
        "hard_val_task_pass_at_k_rate": hard_val_metrics["task_pass_at_k_rate"],
        "old_val_task_pass_at_k_rate": old_val_metrics["task_pass_at_k_rate"],
        "hard_val_rollouts_per_task": hard_val_metrics["rollouts_per_task"],
        "old_val_rollouts_per_task": old_val_metrics["rollouts_per_task"],
    }


def build_dual_val_report(
    *,
    checkpoint_lineage: Mapping[str, Any] | None = None,
    dataset_lineage: Mapping[str, Any] | None = None,
    hard_val_detail_rows: Sequence[Mapping[str, Any]] | None = None,
    old_val_detail_rows: Sequence[Mapping[str, Any]] | None = None,
    hard_val_rollouts_per_task: int | None = None,
    old_val_rollouts_per_task: int | None = None,
    sft_baseline: Mapping[str, Any] | None = None,
    record_current_checkpoint_as_sft_baseline: bool = False,
    bootstrap_n: int = BOOTSTRAP_DEFAULT_N,
    bootstrap_alpha: float = BOOTSTRAP_DEFAULT_ALPHA,
) -> dict[str, Any]:
    """Build a complete dual-val report.

    When detail rows are not provided (the default for T6 Dev), all metric
    fields are marked ``PENDING_S3_CUDA`` so no baseline is fabricated.
    S3 CUDA execution supplies both detail sets and explicitly sets
    ``record_current_checkpoint_as_sft_baseline=True``.
    """

    if sft_baseline is not None and record_current_checkpoint_as_sft_baseline:
        raise ValueError(
            "provide sft_baseline or set record_current_checkpoint_as_sft_baseline, not both"
        )

    hard_val_metrics = build_val_metrics(
        hard_val_detail_rows,
        rollouts_per_task=hard_val_rollouts_per_task,
    )
    old_val_metrics = build_val_metrics(
        old_val_detail_rows,
        rollouts_per_task=old_val_rollouts_per_task,
    )
    if record_current_checkpoint_as_sft_baseline:
        baseline = _evaluated_sft_baseline(hard_val_metrics, old_val_metrics)
    elif sft_baseline is not None:
        baseline = dict(sft_baseline)
    else:
        baseline = _pending_sft_baseline()

    return {
        "report_version": DUAL_VAL_REPORT_VERSION,
        "report_type": REPORT_TYPE,
        "checkpoint_lineage": dict(checkpoint_lineage)
        if checkpoint_lineage
        else build_checkpoint_lineage(),
        "dataset_lineage": dict(dataset_lineage) if dataset_lineage else {},
        "hard_val_primary": hard_val_metrics,
        "old_val_canary": old_val_metrics,
        "sft_baseline": baseline,
        "bootstrap_ci": bootstrap_ci_spec(
            n_bootstrap=bootstrap_n,
            alpha=bootstrap_alpha,
        ),
    }


def _validate_rate(value: Any, field: str) -> None:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not 0.0 <= float(value) <= 1.0
    ):
        raise ValueError(f"{field} must be a numeric rate in [0, 1]")


def validate_dual_val_report(report: Mapping[str, Any]) -> None:
    """Validate the structural integrity of a dual-val report.

    Raises ``ValueError`` on missing keys, wrong types, or fabricated
    baseline metrics (i.e. a non-pending status with ``None`` values).
    """

    if not isinstance(report, Mapping):
        raise ValueError("report must be a mapping")
    missing = REPORT_REQUIRED_KEYS - set(report.keys())
    if missing:
        raise ValueError(f"report missing required keys: {sorted(missing)}")
    if report["report_version"] != DUAL_VAL_REPORT_VERSION:
        raise ValueError(
            f"report_version mismatch: expected {DUAL_VAL_REPORT_VERSION!r}, "
            f"got {report['report_version']!r}"
        )
    if report["report_type"] != REPORT_TYPE:
        raise ValueError(
            f"report_type mismatch: expected {REPORT_TYPE!r}, got {report['report_type']!r}"
        )

    # SFT baseline must be either explicitly pending or fully evaluated.
    sft = report["sft_baseline"]
    if not isinstance(sft, Mapping):
        raise ValueError("sft_baseline must be a mapping")
    sft_status = sft.get("status")
    sft_metric_keys = (
        "hard_val_strict_success_rate",
        "old_val_strict_success_rate",
        "hard_val_task_pass_at_k_rate",
        "old_val_task_pass_at_k_rate",
    )
    sft_rollout_keys = (
        "hard_val_rollouts_per_task",
        "old_val_rollouts_per_task",
    )
    if sft_status == PENDING_S3_CUDA:
        for key in (*sft_metric_keys, *sft_rollout_keys):
            if sft.get(key) is not None:
                raise ValueError(f"sft_baseline.{key} must be None while pending")
    elif sft_status == "evaluated":
        for key in sft_metric_keys:
            _validate_rate(sft.get(key), f"sft_baseline.{key}")
        for key in sft_rollout_keys:
            value = sft.get(key)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"sft_baseline.{key} must be an integer >= 1")
    else:
        raise ValueError(
            f"sft_baseline.status must be {PENDING_S3_CUDA!r} or 'evaluated'; got {sft_status!r}"
        )

    # Bootstrap CI must be pending in T6 Dev.
    bsci = report["bootstrap_ci"]
    if not isinstance(bsci, Mapping):
        raise ValueError("bootstrap_ci must be a mapping")
    if bsci.get("status") != PENDING_S3_CUDA:
        raise ValueError(
            f"bootstrap_ci.status must be {PENDING_S3_CUDA!r} in T6 Dev; got {bsci.get('status')!r}"
        )

    # Checkpoint lineage must agree with the baseline state.
    lineage = report["checkpoint_lineage"]
    if not isinstance(lineage, Mapping):
        raise ValueError("checkpoint_lineage must be a mapping")
    sft_checkpoint = lineage.get("sft_baseline_checkpoint")
    if sft_status == PENDING_S3_CUDA and sft_checkpoint != PENDING_S3_CUDA:
        raise ValueError(
            f"checkpoint_lineage.sft_baseline_checkpoint must be {PENDING_S3_CUDA!r} "
            "while the baseline is pending"
        )
    if sft_status == "evaluated" and (
        not isinstance(sft_checkpoint, str)
        or not sft_checkpoint
        or sft_checkpoint == PENDING_S3_CUDA
    ):
        raise ValueError(
            "checkpoint_lineage.sft_baseline_checkpoint must identify the evaluated SFT checkpoint"
        )

    # Validate val-metrics blocks.
    for key in ("hard_val_primary", "old_val_canary"):
        block = report[key]
        if not isinstance(block, Mapping):
            raise ValueError(f"{key} must be a mapping")
        status = block.get("status")
        if status == PENDING_S3_CUDA:
            # Pending blocks must not fabricate metrics.
            for metric_key in (
                "strict_success_rate",
                "task_pass_at_k_rate",
                "rollout_strict_success_rate",
            ):
                if block.get(metric_key) is not None:
                    raise ValueError(f"{key} has {metric_key} but status is pending")
            if block.get("n_evaluated") is not None:
                raise ValueError(f"{key} has n_evaluated but status is pending")
        elif status == "evaluated":
            # Evaluated blocks must have real metrics.
            if block.get("strict_success_rate") is None:
                raise ValueError(f"{key} is evaluated but strict_success_rate is None")
            if block.get("n_evaluated") is None:
                raise ValueError(f"{key} is evaluated but n_evaluated is None")
            _validate_rate(block.get("strict_success_rate"), f"{key}.strict_success_rate")
            _validate_rate(block.get("task_pass_at_k_rate"), f"{key}.task_pass_at_k_rate")
            _validate_rate(
                block.get("rollout_strict_success_rate"),
                f"{key}.rollout_strict_success_rate",
            )
            # Validate task detail rows.
            for row in block.get("task_detail_rows", []):
                if not isinstance(row, Mapping):
                    raise ValueError(f"{key} task_detail_row must be a mapping")
                row_missing = TASK_DETAIL_REQUIRED_FIELDS - set(row.keys())
                if row_missing:
                    raise ValueError(f"{key} task_detail_row missing fields: {sorted(row_missing)}")
        else:
            raise ValueError(
                f"{key}.status must be {PENDING_S3_CUDA!r} or 'evaluated'; got {status!r}"
            )

    if sft_status == "evaluated":
        expected_baseline_values = {
            "hard_val_strict_success_rate": report["hard_val_primary"][
                "rollout_strict_success_rate"
            ],
            "old_val_strict_success_rate": report["old_val_canary"]["rollout_strict_success_rate"],
            "hard_val_task_pass_at_k_rate": report["hard_val_primary"]["task_pass_at_k_rate"],
            "old_val_task_pass_at_k_rate": report["old_val_canary"]["task_pass_at_k_rate"],
            "hard_val_rollouts_per_task": report["hard_val_primary"]["rollouts_per_task"],
            "old_val_rollouts_per_task": report["old_val_canary"]["rollouts_per_task"],
        }
        for key, expected in expected_baseline_values.items():
            if sft.get(key) != expected:
                raise ValueError(f"sft_baseline.{key} does not match the evaluated val block")


def write_dual_val_report(report: Mapping[str, Any], path: Path) -> Path:
    """Validate and write a dual-val report to JSON."""

    validate_dual_val_report(report)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(dict(report), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return path


def load_dual_val_report(path: Path) -> dict[str, Any]:
    """Load and validate a dual-val report from JSON."""

    raw = json.loads(path.read_text(encoding="utf-8"))
    validate_dual_val_report(raw)
    report: dict[str, Any] = dict(raw)
    return report


__all__ = [
    "BOOTSTRAP_DEFAULT_ALPHA",
    "BOOTSTRAP_DEFAULT_N",
    "DUAL_VAL_REPORT_VERSION",
    "PENDING_S3_CUDA",
    "REPORT_REQUIRED_KEYS",
    "REPORT_TYPE",
    "TASK_DETAIL_REQUIRED_FIELDS",
    "bootstrap_ci_spec",
    "build_checkpoint_lineage",
    "build_dataset_lineage",
    "build_dual_val_report",
    "build_task_detail_row",
    "build_val_metrics",
    "consume_evaluator_detail_rows",
    "load_dual_val_report",
    "validate_dual_val_report",
    "validate_task_detail_rows",
    "write_dual_val_report",
]
