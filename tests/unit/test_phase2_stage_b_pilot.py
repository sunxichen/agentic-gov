"""Stage B stratified pilot planner tests."""

from __future__ import annotations

import argparse
import asyncio
import random
from pathlib import Path

import pytest

from agentic_gov.cli.run_phase2_stage_b_pilot import (
    _build_resilient_base_candidates,
    _prepare_or_load_plan,
    _usage_for,
)
from agentic_gov.sampler.stage_b import StageBPlanConfig, select_stage_b_tasks


def test_stage_b_planner_covers_required_analysis_axes_without_naturalized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AGENTIC_GOV_OPENING_MODE", "offline_test")
    candidates, base_report = _build_resilient_base_candidates(
        rng=random.Random(20260513),
        target_count=900,
    )

    assert base_report["built_count"] >= 900
    tasks, report = select_stage_b_tasks(
        candidates,
        config=StageBPlanConfig(count=200, p09_min_count=8, naturalized_min_tasks=0),
    )

    assert len(tasks) == 200
    assert report["passed"] is True
    assert report["missing_requirements"] == []
    assert set(report["counts"]["task_type"]) == {
        "account_balance_query",
        "withdrawal_for_rent",
        "withdrawal_for_purchase",
        "loan_repayment_query",
    }
    assert set(report["counts"]["expected_terminal_action"]) == {
        "Finish",
        "Escalate",
        "FinishWithRefusal",
    }
    assert set(report["counts"]["p_hypothesis"]) == {f"P-{idx:02d}" for idx in range(1, 10)}
    assert set(report["counts"]["n1_hypothesis"]) == {f"N1-{idx:02d}" for idx in range(1, 5)}
    assert report["counts"]["p09"] >= 8


def test_stage_b_resume_reuses_fixed_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AGENTIC_GOV_OPENING_MODE", "offline_test")
    base_args = dict(
        out_dir=tmp_path,
        count=200,
        seed=20260513,
        p09_min_count=8,
        holdout_ratio=0.15,
        opening_mode="offline_test",
        model="deepseek-v4-flash",
        naturalized_pair_count=0,
        naturalized_min_tasks=0,
        naturalized_concurrency=1,
        naturalized_timeout=1.0,
        naturalized_temperature=0.7,
        force_replan=False,
    )
    first_args = argparse.Namespace(**base_args, resume=False)
    first_tasks, first_coverage = asyncio.run(_prepare_or_load_plan(first_args))

    assert (tmp_path / "stage_b_planned_usage.jsonl").exists()
    assert first_coverage["planned_usage_counts"]["holdout"] > 0

    second_args = argparse.Namespace(**base_args, resume=True)
    second_tasks, second_coverage = asyncio.run(_prepare_or_load_plan(second_args))

    assert [task.task_id for task in second_tasks] == [task.task_id for task in first_tasks]
    assert second_coverage["manifest_hash"] == first_coverage["manifest_hash"]


def test_stage_b_usage_does_not_treat_p02_only_as_calibration() -> None:
    usage = _usage_for(
        {
            "synthesis_status": "ok",
            "verifier": {"candidate_eligible": True, "failed_stage": None},
            "planned_usage_intent": "unassigned",
            "p_hypothesis_ids": ["P-02"],
            "n1_hypothesis_ids": [],
            "has_p09": False,
            "l3": {"rerun_l3_tags": {}},
        }
    )

    assert usage["usage_intent"] == "train_candidate"
    assert usage["analysis_flags"]["high_risk_n1_p09"] is False


def test_stage_b_usage_treats_p09_as_calibration_without_cached_flag() -> None:
    usage = _usage_for(
        {
            "synthesis_status": "ok",
            "verifier": {"candidate_eligible": True, "failed_stage": None},
            "planned_usage_intent": "unassigned",
            "p_hypothesis_ids": ["P-02", "P-09"],
            "n1_hypothesis_ids": [],
            "l3": {"rerun_l3_tags": {}},
        }
    )

    assert usage["usage_intent"] == "calibration"
    assert usage["analysis_flags"]["high_risk_n1_p09"] is True
