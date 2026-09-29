"""Focused tests for the complete CPU-only core reorganization artifact."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from phase6.s4r2_sr5_core_reorganization import (
    CoreReorganizationError,
    build_core_reorganization,
    write_core_reorganization,
)


def test_complete_core_inventory_binds_all_candidates_without_k8_inference() -> None:
    data = build_core_reorganization()
    rows = data["inventory_rows"]
    report = data["report"]

    assert len(rows) == 960
    assert report["source_counts"] == {
        "hard_train_v2": 102,
        "historical_t2": 651,
        "historical_t7_hard": 207,
    }
    assert report["terminal_action_counts"] == {
        "Escalate": 101,
        "Finish": 831,
        "FinishWithRefusal": 28,
    }
    assert report["reward_v3_readiness"] == {
        "status": "UNKNOWN_FAIL_CLOSED",
        "unknown_candidate_count": 960,
        "legacy_success_count_is_not_reward_v3_provenance": True,
    }
    assert report["field_availability"]["difficulty_l1_l2"] == "UNKNOWN_NO_FIELD"
    assert report["field_availability"]["task_content_for_content_deduplication"] == "UNKNOWN_NO_FIELD"
    assert report["stage1_120_task_panel"]["status"] == (
        "PANEL_SCOPED_NO_GO_NOT_APPLIED_TO_960_CORE"
    )
    assert report["authorization_boundary"] == {
        "cpu_only": True,
        "k8_started": False,
        "probe_executed": False,
        "cuda": False,
        "provider_calls": False,
        "data_generation": False,
        "training": False,
        "final_holdout_accessed": False,
    }

    assert all(row["difficulty"] == "UNKNOWN" for row in rows)
    assert all(row["reward_v3_eligibility"]["status"] == "UNKNOWN" for row in rows)
    assert all(row["provenance"]["loader_input"]["line_sha256"] for row in rows)
    assert all(row["inventory_row_sha256"] for row in rows)
    assert all(row["deduplication"]["retention_recommendation"] == "RETAIN_AS_AUDITABLE_RAW_CANDIDATE" for row in rows)


def test_duplicate_and_gap_analysis_stays_observational() -> None:
    report = build_core_reorganization()["report"]
    dedup = report["deduplication"]
    gaps = report["gap_analysis"]

    assert dedup["exact_duplicate"]["group_count"] == 0
    assert dedup["identity_collision"]["group_count"] == 0
    assert dedup["cross_source_overlap"]["group_count"] == 0
    assert dedup["content_collision"] == {
        "status": "NOT_ASSESSABLE",
        "candidate_count_without_task_content_field": 960,
        "reason": "None of the direct sampler loader inputs carries prompt/messages/input/task-content.",
    }
    assert dedup["disposition"] == "NO_CANDIDATE_DELETED_OR_MERGED"

    actions = gaps["action_composition"]
    assert actions["Finish"]["upper_share_excess_count_at_960_reference"] == 303.0
    assert actions["Escalate"]["lower_share_shortfall_count_at_960_reference"] == 91.0
    assert actions["FinishWithRefusal"]["lower_share_shortfall_count_at_960_reference"] == 164.0
    assert gaps["largest_lower_bound_shortfall"] == {"action": "FinishWithRefusal", "count": 164.0}
    assert gaps["largest_center_shortfall"] == {"action": "FinishWithRefusal", "count": 212.0}
    assert gaps["learnable_escalate_fwr_l1_l2"]["status"] == "NOT_QUANTIFIABLE"
    assert gaps["finish_retention"]["raw_finish_candidate_count"] == 831
    assert gaps["abf_finish_direct_gradient_exposure"]["required_share"] == 0.0
    assert gaps["abf_finish_direct_gradient_exposure"]["actual_admitted_share"] == 0.0


def test_write_is_hash_bound_deterministic_and_refuses_overwrite(tmp_path: Path) -> None:
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    first = write_core_reorganization(first_dir)
    second = write_core_reorganization(second_dir)

    assert first == second
    assert set(first) == {
        "canonical_core_inventory.jsonl",
        "source_task_action_difficulty_family_table.jsonl",
        "core_reorganization_report.json",
        "manifest.json",
    }
    rows = [
        json.loads(line)
        for line in (first_dir / "canonical_core_inventory.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 960
    manifest = json.loads((first_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["candidate_count"] == 960
    with pytest.raises(CoreReorganizationError, match="refusing to overwrite"):
        write_core_reorganization(first_dir)
