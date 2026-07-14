"""Phase 6 T6 dual-val report and statistics contract.

Provides the machine-readable report structure that can record, for the same
checkpoint:

  * hard-val primary metrics (the new primary-effect evaluation set)
  * old-val canary metrics (regression canary, only-must-not-degrade)
  * task-level detail rows usable by task-level bootstrap CI
  * checkpoint and dataset lineage

SFT baseline fields are explicitly marked ``PENDING_S3_CUDA`` so that no
baseline metrics are fabricated.  The actual SFT hard-val and old-val baseline
evaluation belongs to S3 CUDA execution.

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


def build_val_metrics(
    detail_rows: Sequence[Mapping[str, Any]] | None = None,
    *,
    rollouts_per_task: int | None = None,
) -> dict[str, Any]:
    """Build val metrics from task-level detail rows.

    When ``detail_rows`` is ``None`` or empty, returns a pending block.
    Otherwise aggregates strict-success rate, per-bucket breakdowns, and
    embeds the task-level rows for downstream bootstrap CI.
    """

    if not detail_rows:
        return _pending_val_metrics()

    rows = [dict(r) for r in detail_rows]
    n = len(rows)
    strict = sum(1 for r in rows if r.get("strict_success") is True)

    def _by(key: str) -> dict[str, dict[str, Any]]:
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            groups[str(r.get(key) or "<unknown>")].append(r)
        result: dict[str, dict[str, Any]] = {}
        for name, items in sorted(groups.items()):
            sub_n = len(items)
            sub_strict = sum(1 for r in items if r.get("strict_success") is True)
            result[name] = {
                "n_tasks": sub_n,
                "strict_success_rate": sub_strict / sub_n if sub_n else 0.0,
            }
        return result

    return {
        "status": "evaluated",
        "strict_success_rate": strict / n if n else 0.0,
        "n_evaluated": n,
        "n_tasks": n,
        "rollouts_per_task": rollouts_per_task,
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


def build_dual_val_report(
    *,
    checkpoint_lineage: Mapping[str, Any] | None = None,
    dataset_lineage: Mapping[str, Any] | None = None,
    hard_val_detail_rows: Sequence[Mapping[str, Any]] | None = None,
    old_val_detail_rows: Sequence[Mapping[str, Any]] | None = None,
    hard_val_rollouts_per_task: int | None = None,
    old_val_rollouts_per_task: int | None = None,
    bootstrap_n: int = BOOTSTRAP_DEFAULT_N,
    bootstrap_alpha: float = BOOTSTRAP_DEFAULT_ALPHA,
) -> dict[str, Any]:
    """Build a complete dual-val report.

    When detail rows are not provided (the default for T6 Dev), all metric
    fields are marked ``PENDING_S3_CUDA`` so no baseline is fabricated.
    S3 CUDA execution fills in the detail rows and re-builds the report.
    """

    return {
        "report_version": DUAL_VAL_REPORT_VERSION,
        "report_type": REPORT_TYPE,
        "checkpoint_lineage": dict(checkpoint_lineage)
        if checkpoint_lineage
        else build_checkpoint_lineage(),
        "dataset_lineage": dict(dataset_lineage) if dataset_lineage else {},
        "hard_val_primary": build_val_metrics(
            hard_val_detail_rows,
            rollouts_per_task=hard_val_rollouts_per_task,
        ),
        "old_val_canary": build_val_metrics(
            old_val_detail_rows,
            rollouts_per_task=old_val_rollouts_per_task,
        ),
        "sft_baseline": {
            "status": PENDING_S3_CUDA,
            "hard_val_strict_success_rate": None,
            "old_val_strict_success_rate": None,
        },
        "bootstrap_ci": bootstrap_ci_spec(
            n_bootstrap=bootstrap_n,
            alpha=bootstrap_alpha,
        ),
    }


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
            f"report_type mismatch: expected {REPORT_TYPE!r}, "
            f"got {report['report_type']!r}"
        )

    # SFT baseline must be explicitly pending, not invented.
    sft = report["sft_baseline"]
    if not isinstance(sft, Mapping):
        raise ValueError("sft_baseline must be a mapping")
    if sft.get("status") != PENDING_S3_CUDA:
        raise ValueError(
            f"sft_baseline.status must be {PENDING_S3_CUDA!r} in T6 Dev; "
            f"got {sft.get('status')!r}"
        )
    if sft.get("hard_val_strict_success_rate") is not None:
        raise ValueError("sft_baseline.hard_val_strict_success_rate must be None in T6 Dev")
    if sft.get("old_val_strict_success_rate") is not None:
        raise ValueError("sft_baseline.old_val_strict_success_rate must be None in T6 Dev")

    # Bootstrap CI must be pending in T6 Dev.
    bsci = report["bootstrap_ci"]
    if not isinstance(bsci, Mapping):
        raise ValueError("bootstrap_ci must be a mapping")
    if bsci.get("status") != PENDING_S3_CUDA:
        raise ValueError(
            f"bootstrap_ci.status must be {PENDING_S3_CUDA!r} in T6 Dev; "
            f"got {bsci.get('status')!r}"
        )

    # Checkpoint lineage must carry the pending marker.
    lineage = report["checkpoint_lineage"]
    if not isinstance(lineage, Mapping):
        raise ValueError("checkpoint_lineage must be a mapping")
    if lineage.get("sft_baseline_checkpoint") != PENDING_S3_CUDA:
        raise ValueError(
            "checkpoint_lineage.sft_baseline_checkpoint must be "
            f"{PENDING_S3_CUDA!r} in T6 Dev"
        )

    # Validate val-metrics blocks.
    for key in ("hard_val_primary", "old_val_canary"):
        block = report[key]
        if not isinstance(block, Mapping):
            raise ValueError(f"{key} must be a mapping")
        status = block.get("status")
        if status == PENDING_S3_CUDA:
            # Pending blocks must not fabricate metrics.
            if block.get("strict_success_rate") is not None:
                raise ValueError(f"{key} has strict_success_rate but status is pending")
            if block.get("n_evaluated") is not None:
                raise ValueError(f"{key} has n_evaluated but status is pending")
        elif status == "evaluated":
            # Evaluated blocks must have real metrics.
            if block.get("strict_success_rate") is None:
                raise ValueError(f"{key} is evaluated but strict_success_rate is None")
            if block.get("n_evaluated") is None:
                raise ValueError(f"{key} is evaluated but n_evaluated is None")
            # Validate task detail rows.
            for row in block.get("task_detail_rows", []):
                if not isinstance(row, Mapping):
                    raise ValueError(f"{key} task_detail_row must be a mapping")
                row_missing = TASK_DETAIL_REQUIRED_FIELDS - set(row.keys())
                if row_missing:
                    raise ValueError(
                        f"{key} task_detail_row missing fields: {sorted(row_missing)}"
                    )
        else:
            raise ValueError(
                f"{key}.status must be {PENDING_S3_CUDA!r} or 'evaluated'; got {status!r}"
            )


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
    "load_dual_val_report",
    "validate_dual_val_report",
    "write_dual_val_report",
]
