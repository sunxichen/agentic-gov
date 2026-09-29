"""Phase 6 T6 dual-val report contract tests.

Tests the report/statistics contract that records hard-val primary metrics,
old-val canary metrics, task-level bootstrap CI rows, and checkpoint/dataset
lineage.  SFT baseline fields must be explicitly pending, not invented.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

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
    consume_evaluator_detail_rows,
    load_dual_val_report,
    validate_dual_val_report,
    validate_task_detail_rows,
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
            success_count=0,
            synthesis_dimension="policy_limit_boundary",
            family_id="fam_hard_val_v1_def",
        ),
    ]
    metrics = build_val_metrics(rows, rollouts_per_task=8)
    assert metrics["status"] == "evaluated"
    assert metrics["strict_success_rate"] == 0.5
    assert metrics["task_pass_at_k_rate"] == 0.5
    assert metrics["rollout_strict_success_rate"] == 5 / 16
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


def test_validate_rejects_incomplete_evaluated_sft_baseline() -> None:
    """An evaluated SFT baseline must carry every real metric."""

    report = build_dual_val_report()
    report["sft_baseline"]["status"] = "evaluated"
    report["sft_baseline"]["hard_val_strict_success_rate"] = 0.42
    with pytest.raises(ValueError, match=r"sft_baseline\.old_val_strict_success_rate"):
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
            success_count=0,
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


def test_s3_evaluated_sft_baseline_round_trip(tmp_path: Path) -> None:
    hard_rows = [
        build_task_detail_row(
            task_id="hard-1",
            task_type="loan_repayment_query",
            expected_terminal_action="Escalate",
            strict_success=True,
            rollouts_per_task=8,
            success_count=5,
            synthesis_dimension="bank_not_linked",
            family_id="fam_hard_val_v1_abc",
        ),
        build_task_detail_row(
            task_id="hard-2",
            task_type="withdrawal_for_rent",
            expected_terminal_action="Finish",
            strict_success=False,
            rollouts_per_task=8,
            success_count=0,
            synthesis_dimension="policy_limit_boundary",
            family_id="fam_hard_val_v1_def",
        ),
    ]
    old_rows = [
        build_task_detail_row(
            task_id="old-1",
            task_type="withdrawal_for_purchase",
            expected_terminal_action="Finish",
            strict_success=True,
            rollouts_per_task=8,
            success_count=7,
        )
    ]
    report = build_dual_val_report(
        checkpoint_lineage=build_checkpoint_lineage(
            checkpoint_name="merged_4b_ckpt720",
            sft_baseline_checkpoint="merged_4b_ckpt720",
            eval_date="2026-07-15",
            eval_run_id="t6-baseline",
        ),
        hard_val_detail_rows=hard_rows,
        old_val_detail_rows=old_rows,
        hard_val_rollouts_per_task=8,
        old_val_rollouts_per_task=8,
        record_current_checkpoint_as_sft_baseline=True,
    )

    path = tmp_path / "dual_val_sft_baseline.json"
    write_dual_val_report(report, path)
    loaded = load_dual_val_report(path)
    baseline = loaded["sft_baseline"]
    assert baseline["status"] == "evaluated"
    assert baseline["hard_val_strict_success_rate"] == 5 / 16
    assert baseline["hard_val_task_pass_at_k_rate"] == 0.5
    assert baseline["old_val_strict_success_rate"] == 7 / 8
    assert baseline["old_val_task_pass_at_k_rate"] == 1.0


def test_s3_evaluated_sft_baseline_requires_checkpoint_lineage() -> None:
    row = build_task_detail_row(
        task_id="t1",
        task_type="loan_repayment_query",
        expected_terminal_action="Escalate",
        strict_success=True,
        rollouts_per_task=1,
        success_count=1,
    )
    report = build_dual_val_report(
        hard_val_detail_rows=[row],
        old_val_detail_rows=[{**row, "task_id": "t2"}],
        hard_val_rollouts_per_task=1,
        old_val_rollouts_per_task=1,
        record_current_checkpoint_as_sft_baseline=True,
    )
    with pytest.raises(ValueError, match=r"sft_baseline_checkpoint"):
        validate_dual_val_report(report)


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


# ---------------------------------------------------------------------------
# consume_evaluator_detail_rows tests
# ---------------------------------------------------------------------------


def _rollout_rows(
    task_id: str,
    successes: list[bool],
    *,
    task_type: str = "loan_repayment_query",
    expected_terminal_action: str = "Escalate",
) -> list[dict[str, Any]]:
    """Build per-rollout evaluator detail rows like free_rollout_eval output."""
    rows: list[dict[str, Any]] = []
    for idx, ok in enumerate(successes):
        rows.append(
            {
                "task_id": task_id,
                "rollout_index": idx,
                "strict_success": ok,
                "task_type": task_type,
                "expected_terminal_action": expected_terminal_action,
                "terminated_by": expected_terminal_action if ok else "Finish",
                "turn_count": 4,
            }
        )
    return rows


def test_consume_evaluator_rows_produces_one_row_per_task() -> None:
    """Per-rollout evaluator output must collapse to exactly one row per task."""

    rollout_rows = [
        *_rollout_rows("t1", [True, True, False, True, True, True, True, True]),
        *_rollout_rows("t2", [False, False, False, False, False, False, False, False]),
        *_rollout_rows("t3", [True, False, True, False, True, False, True, False]),
    ]
    task_rows = consume_evaluator_detail_rows(rollout_rows, rollouts_per_task=8)
    assert len(task_rows) == 3
    task_ids = [r["task_id"] for r in task_rows]
    assert task_ids == ["t1", "t2", "t3"]  # sorted
    # t1: 7/8 success
    assert task_rows[0]["success_count"] == 7
    assert task_rows[0]["strict_success"] is True
    # t2: 0/8
    assert task_rows[1]["success_count"] == 0
    assert task_rows[1]["strict_success"] is False
    # t3: 4/8
    assert task_rows[2]["success_count"] == 4
    assert task_rows[2]["strict_success"] is True
    # All rows have required fields
    for row in task_rows:
        missing = TASK_DETAIL_REQUIRED_FIELDS - set(row.keys())
        assert not missing


def test_consume_evaluator_rows_enriches_from_manifest() -> None:
    """Hard-val manifest enrichment adds synthesis_dimension and family_id."""

    rollout_rows = _rollout_rows("hv_001", [True, False, True, True])
    manifest = [
        {
            "task_id": "hv_001",
            "family_id": "fam_hard_val_v1_abc",
            "synthesis_dimension": "bank_not_linked",
            "flow_variant": None,
            "recovery_code": None,
        }
    ]
    task_rows = consume_evaluator_detail_rows(
        rollout_rows, rollouts_per_task=4, hard_val_manifest=manifest
    )
    assert len(task_rows) == 1
    assert task_rows[0]["synthesis_dimension"] == "bank_not_linked"
    assert task_rows[0]["family_id"] == "fam_hard_val_v1_abc"


def test_consume_evaluator_rows_rejects_wrong_rollout_count() -> None:
    """Tasks with wrong rollout count must be rejected."""

    rollout_rows = _rollout_rows("t1", [True, False, True])  # only 3, expected 8
    with pytest.raises(ValueError, match="3 rollout rows but expected"):
        consume_evaluator_detail_rows(rollout_rows, rollouts_per_task=8)


def test_consume_evaluator_rows_rejects_empty_input() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        consume_evaluator_detail_rows([], rollouts_per_task=8)


def test_validate_task_detail_rows_rejects_duplicates() -> None:
    rows = [
        build_task_detail_row(
            task_id="t1",
            task_type="loan_repayment_query",
            expected_terminal_action="Escalate",
            strict_success=True,
            rollouts_per_task=8,
            success_count=5,
        ),
        build_task_detail_row(
            task_id="t1",
            task_type="loan_repayment_query",
            expected_terminal_action="Escalate",
            strict_success=False,
            rollouts_per_task=8,
            success_count=0,
        ),
    ]
    with pytest.raises(ValueError, match=r"duplicate task_id"):
        validate_task_detail_rows(rows)


def test_validate_task_detail_rows_rejects_missing_fields() -> None:
    rows = [{"task_id": "t1"}]
    with pytest.raises(ValueError, match=r"missing fields"):
        validate_task_detail_rows(rows)


def test_validate_task_detail_rows_rejects_inconsistent_success_flag() -> None:
    row = build_task_detail_row(
        task_id="t1",
        task_type="loan_repayment_query",
        expected_terminal_action="Escalate",
        strict_success=False,
        rollouts_per_task=8,
        success_count=3,
    )
    with pytest.raises(ValueError, match=r"strict_success is inconsistent"):
        validate_task_detail_rows([row])


def test_build_val_metrics_validates_unique_task_ids() -> None:
    """build_val_metrics must reject duplicate task IDs in detail rows."""

    row = build_task_detail_row(
        task_id="t1",
        task_type="loan_repayment_query",
        expected_terminal_action="Escalate",
        strict_success=True,
        rollouts_per_task=8,
        success_count=5,
    )
    with pytest.raises(ValueError, match=r"duplicate task_id"):
        build_val_metrics([row, row])
