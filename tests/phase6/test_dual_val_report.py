"""Phase 6 T6 dual-val report contract tests.

Tests the report/statistics contract that records hard-val primary metrics,
old-val canary metrics, task-level bootstrap CI rows, and checkpoint/dataset
lineage.  SFT baseline fields must be explicitly pending, not invented.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from phase6.dual_val_report import (
    BOOTSTRAP_DEFAULT_ALPHA,
    BOOTSTRAP_DEFAULT_N,
    DUAL_VAL_REPORT_VERSION,
    PENDING_S3_CUDA,
    REPORT_TYPE,
    TASK_DETAIL_REQUIRED_FIELDS,
    bootstrap_ci_spec,
    build_checkpoint_lineage,
    build_dataset_lineage,
    build_dual_val_report,
    build_task_detail_row,
    build_val_metrics,
    load_dual_val_report,
    validate_dual_val_report,
    write_dual_val_report,
)


def test_pending_report_marks_sft_baselines_explicitly() -> None:
    """A T6 Dev report (no detail rows) must mark all baselines pending."""

    report = build_dual_val_report()
    validate_dual_val_report(report)
    assert report["sft_baseline"]["status"] == PENDING_S3_CUDA
    assert report["sft_baseline"]["hard_val_strict_success_rate"] is None
    assert report["sft_baseline"]["old_val_strict_success_rate"] is None
    assert report["bootstrap_ci"]["status"] == PENDING_S3_CUDA
    assert report["hard_val_primary"]["status"] == PENDING_S3_CUDA
    assert report["old_val_canary"]["status"] == PENDING_S3_CUDA
    assert report["checkpoint_lineage"]["sft_baseline_checkpoint"] == PENDING_S3_CUDA


def test_report_version_and_type() -> None:
    report = build_dual_val_report()
    assert report["report_version"] == DUAL_VAL_REPORT_VERSION
    assert report["report_type"] == REPORT_TYPE


def test_checkpoint_lineage_defaults_to_pending() -> None:
    lineage = build_checkpoint_lineage()
    assert lineage["sft_baseline_checkpoint"] == PENDING_S3_CUDA
    assert lineage["checkpoint_name"] is None
    assert lineage["eval_date"] is None


def test_dataset_lineage_records_hard_val_freeze() -> None:
    lineage = build_dataset_lineage(
        hard_val_source="phase6/data/hard_val_v1/hard_val_tasks_v1.jsonl",
        hard_val_task_count=180,
        hard_val_family_prefix="fam_hard_val_v1_",
        hard_val_seed=20260711,
    )
    assert lineage["hard_val"]["task_count"] == 180
    assert lineage["hard_val"]["family_prefix"] == "fam_hard_val_v1_"
    assert lineage["hard_val"]["seed"] == 20260711
    assert "canary" in lineage["old_val_canary"]["note"]


def test_val_metrics_pending_when_no_rows() -> None:
    metrics = build_val_metrics(None)
    assert metrics["status"] == PENDING_S3_CUDA
    assert metrics["strict_success_rate"] is None
    assert metrics["task_detail_rows"] == []


def test_val_metrics_aggregates_detail_rows() -> None:
    rows = [
        build_task_detail_row(
            task_id="t1",
            task_type="loan_repayment_query",
            expected_terminal_action="Escalate",
            strict_success=True,
            rollouts_per_task=8,
            success_count=5,
            synthesis_dimension="bank_not_linked",
            family_id="fam_hard_val_v1_abc",
        ),
        build_task_detail_row(
            task_id="t2",
            task_type="withdrawal_for_rent",
            expected_terminal_action="Finish",
            strict_success=False,
            rollouts_per_task=8,
            success_count=3,
            synthesis_dimension="policy_limit_boundary",
            family_id="fam_hard_val_v1_def",
        ),
    ]
    metrics = build_val_metrics(rows, rollouts_per_task=8)
    assert metrics["status"] == "evaluated"
    assert metrics["strict_success_rate"] == 0.5
    assert metrics["n_evaluated"] == 2
    assert metrics["rollouts_per_task"] == 8
    assert "loan_repayment_query" in metrics["by_task_type"]
    assert "Escalate" in metrics["by_expected_terminal_action"]
    assert "bank_not_linked" in metrics["by_synthesis_dimension"]
    assert len(metrics["task_detail_rows"]) == 2


def test_task_detail_row_has_required_fields() -> None:
    row = build_task_detail_row(
        task_id="t1",
        task_type="loan_repayment_query",
        expected_terminal_action="Escalate",
        strict_success=True,
        rollouts_per_task=8,
        success_count=5,
        synthesis_dimension="bank_not_linked",
        family_id="fam_hard_val_v1_abc",
    )
    missing = TASK_DETAIL_REQUIRED_FIELDS - set(row.keys())
    assert not missing


def test_bootstrap_ci_spec_is_pending() -> None:
    spec = bootstrap_ci_spec()
    assert spec["status"] == PENDING_S3_CUDA
    assert spec["method"] == "task_level_bootstrap"
    assert spec["n_bootstrap"] == BOOTSTRAP_DEFAULT_N
    assert spec["alpha"] == BOOTSTRAP_DEFAULT_ALPHA
    assert spec["hard_val_lift_vs_sft_baseline"]["point_estimate"] is None


def test_validate_rejects_fabricated_sft_baseline() -> None:
    """A report with a non-pending SFT baseline must be rejected."""

    report = build_dual_val_report()
    report["sft_baseline"]["status"] = "evaluated"
    report["sft_baseline"]["hard_val_strict_success_rate"] = 0.42
    with pytest.raises(ValueError, match=r"sft_baseline\.status"):
        validate_dual_val_report(report)


def test_validate_rejects_non_pending_sft_checkpoint() -> None:
    """The checkpoint lineage must carry the pending marker in T6 Dev."""

    report = build_dual_val_report()
    report["checkpoint_lineage"]["sft_baseline_checkpoint"] = "some-checkpoint"
    with pytest.raises(ValueError, match=r"sft_baseline_checkpoint"):
        validate_dual_val_report(report)


def test_validate_rejects_pending_block_with_metrics() -> None:
    """A pending block must not fabricate metric values."""

    report = build_dual_val_report()
    report["hard_val_primary"]["strict_success_rate"] = 0.9
    with pytest.raises(ValueError, match=r"strict_success_rate"):
        validate_dual_val_report(report)


def test_validate_rejects_evaluated_block_without_metrics() -> None:
    """An evaluated block must carry real metrics."""

    report = build_dual_val_report()
    report["hard_val_primary"]["status"] = "evaluated"
    with pytest.raises(ValueError, match=r"strict_success_rate is None"):
        validate_dual_val_report(report)


def test_validate_rejects_missing_required_keys() -> None:
    report = build_dual_val_report()
    del report["sft_baseline"]
    with pytest.raises(ValueError, match=r"missing required keys"):
        validate_dual_val_report(report)


def test_write_and_load_round_trip(tmp_path: Path) -> None:
    """Write → load → validate round-trip preserves the report."""

    report = build_dual_val_report(
        dataset_lineage=build_dataset_lineage(
            hard_val_source="phase6/data/hard_val_v1/hard_val_tasks_v1.jsonl",
            hard_val_task_count=180,
            hard_val_family_prefix="fam_hard_val_v1_",
            hard_val_seed=20260711,
        ),
    )
    path = tmp_path / "dual_val_report.json"
    write_dual_val_report(report, path)
    loaded = load_dual_val_report(path)
    assert loaded["report_version"] == DUAL_VAL_REPORT_VERSION
    assert loaded["sft_baseline"]["status"] == PENDING_S3_CUDA


def test_evaluated_report_with_detail_rows_round_trip(tmp_path: Path) -> None:
    """A report with evaluated detail rows validates and round-trips."""

    rows = [
        build_task_detail_row(
            task_id="t1",
            task_type="loan_repayment_query",
            expected_terminal_action="Escalate",
            strict_success=True,
            rollouts_per_task=8,
            success_count=5,
            synthesis_dimension="bank_not_linked",
            family_id="fam_hard_val_v1_abc",
        ),
        build_task_detail_row(
            task_id="t2",
            task_type="withdrawal_for_rent",
            expected_terminal_action="Finish",
            strict_success=False,
            rollouts_per_task=8,
            success_count=2,
            synthesis_dimension="policy_limit_boundary",
            family_id="fam_hard_val_v1_def",
        ),
    ]
    report = build_dual_val_report(
        hard_val_detail_rows=rows,
        hard_val_rollouts_per_task=8,
    )
    # SFT baseline still pending (T6 Dev does not fabricate baselines).
    validate_dual_val_report(report)
    path = tmp_path / "dual_val_report_evaluated.json"
    write_dual_val_report(report, path)
    loaded = load_dual_val_report(path)
    assert loaded["hard_val_primary"]["status"] == "evaluated"
    assert loaded["hard_val_primary"]["strict_success_rate"] == 0.5
    assert loaded["sft_baseline"]["status"] == PENDING_S3_CUDA


def test_no_absolute_paths_in_written_report(tmp_path: Path) -> None:
    """Written reports must not contain local absolute paths."""

    report = build_dual_val_report(
        dataset_lineage=build_dataset_lineage(
            hard_val_source="phase6/data/hard_val_v1/hard_val_tasks_v1.jsonl",
            hard_val_task_count=180,
            hard_val_family_prefix="fam_hard_val_v1_",
            hard_val_seed=20260711,
        ),
    )
    path = tmp_path / "dual_val_report.json"
    write_dual_val_report(report, path)
    content = path.read_text(encoding="utf-8")
    assert "/Users/" not in content
    assert "/home/" not in content
    # Ensure the JSON is valid.
    json.loads(content)
