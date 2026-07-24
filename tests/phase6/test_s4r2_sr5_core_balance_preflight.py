"""Focused CPU-only checks for core-balance feasibility evidence."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from phase6.s4r2_sr5_core_balance_preflight import (
    CoreBalancePreflightError,
    PRE_K8_STATUS,
    build_core_balance_preflight,
    write_core_balance_preflight,
)


def test_existing_only_feasibility_and_all_escalate_fwr_math() -> None:
    data = build_core_balance_preflight()
    report = data["report"]
    feasibility = report["existing_only_feasibility"]

    assert report["available_existing_candidates_excluding_abf_finish"] == {
        "Finish": 831,
        "Escalate": 101,
        "FinishWithRefusal": 28,
    }
    assert feasibility["maximal_range_compliant"]["total"] == 140
    assert feasibility["maximal_range_compliant"]["action_vector"] == {
        "Finish": 70,
        "Escalate": 42,
        "FinishWithRefusal": 28,
    }
    assert feasibility["maximal_exact_center"] == {
        **feasibility["maximal_exact_center"],
        "action_vector": {"Finish": 56, "Escalate": 28, "FinishWithRefusal": 28},
        "total": 112,
        "shares": {"Finish": 0.5, "Escalate": 0.25, "FinishWithRefusal": 0.25},
        "selected_count": 112,
        "unselected_audit_queue_count": 848,
    }
    retain_all = report["retain_all_existing_escalate_and_fwr_math"]
    assert retain_all["range_lower_minimum"] == {
        "total": 337,
        "Finish": 168,
        "Escalate": 101,
        "FinishWithRefusal": 68,
        "minimum_new_finish_with_refusal": 40,
        "minimum_new_finish": 0,
        "minimum_new_escalate": 0,
    }
    assert retain_all["exact_center"] == {
        "total": 404,
        "Finish": 202,
        "Escalate": 101,
        "FinishWithRefusal": 101,
        "minimum_new_finish_with_refusal": 73,
        "minimum_new_finish": 0,
        "minimum_new_escalate": 0,
    }


def test_skeletons_are_pre_k8_non_admission_and_audited() -> None:
    data = build_core_balance_preflight()
    report = data["report"]

    assert len(data["range_skeleton"]) == 140
    assert Counter(row["expected_terminal_action"] for row in data["range_skeleton"]) == {
        "Finish": 70,
        "Escalate": 42,
        "FinishWithRefusal": 28,
    }
    assert len(data["range_unselected"]) == 820
    assert len(data["center_skeleton"]) == 112
    assert len(data["center_unselected"]) == 848
    assert all(row["status"] == PRE_K8_STATUS for row in data["range_skeleton"])
    assert all(row["reward_v3_eligibility"] == "UNKNOWN" for row in data["center_skeleton"])
    assert all("ADMISSION" not in row["admission_boundary"].replace("NOT_ADMISSION", "") for row in data["range_skeleton"])
    assert all(
        row["unselected_reason"] == "NOT_SELECTED_DETERMINISTIC_COVERAGE_ORDER_WITHIN_ACTION_CAPACITY"
        for row in data["range_unselected"]
    )
    assert report["inherited_guards"] == {
        "reward_v3": "960_UNKNOWN_FAIL_CLOSED",
        "abf_account_balance_query_finish_direct_gradient_required_share": 0.0,
        "stage1_120_task_panel": "PANEL_SCOPED_NO_GO_NOT_APPLIED_TO_960_CORE",
        "explicit_l1_l2_available": 0,
        "no_10_step_packet": True,
    }
    assert report["existing_only_feasibility"]["maximal_range_compliant"]["coverage"][
        "source_task_type_action_zero_cell_count"
    ] == 11


def test_provider_preflight_is_unapproved_and_bounded() -> None:
    report = build_core_balance_preflight()["report"]
    preflight = report["provider_generation_preflight"]

    assert preflight["status"] == "AUTHORIZATION_REQUIRED_NO_PROVIDER_CALLS_NO_DATA_GENERATION"
    assert preflight["mathematical_minimum_supplements"]["range_lower"]["new_by_action"] == {
        "Finish": 0,
        "Escalate": 0,
        "FinishWithRefusal": 40,
    }
    assert preflight["mathematical_minimum_supplements"]["exact_center"]["new_by_action"] == {
        "Finish": 0,
        "Escalate": 0,
        "FinishWithRefusal": 73,
    }
    assert preflight["recommended_generation_redundancy"] == (
        "NOT_SET_REQUIRES_OWNER_DECISION_NO_BUDGET_OR_CALL_COUNT_PROPOSED"
    )
    catalog = preflight["bounded_cell_priorities"]
    assert len(catalog["FinishWithRefusal"]) == 24
    assert len(catalog["Escalate"]) == 24
    assert all(row["observed_existing_count"] == 0 for row in catalog["FinishWithRefusal"])
    assert all("NO_PER_FAMILY_QUOTA" in row["request_boundary"] for row in catalog["Escalate"])
    assert report["authorization_boundary"]["provider_calls"] is False
    assert report["authorization_boundary"]["final_holdout_accessed"] is False


def test_write_is_deterministic_and_refuses_overwrite(tmp_path: Path) -> None:
    first_dir = tmp_path / "one"
    second_dir = tmp_path / "two"
    first = write_core_balance_preflight(first_dir)
    second = write_core_balance_preflight(second_dir)

    assert first == second
    assert set(first) == {
        "maximal_range_existing_only_skeleton.jsonl",
        "maximal_range_unselected_audit_queue.jsonl",
        "maximal_exact_center_existing_only_skeleton.jsonl",
        "maximal_exact_center_unselected_audit_queue.jsonl",
        "core_balance_preflight_report.json",
        "owner_decision_packet.json",
        "manifest.json",
    }
    range_rows = [
        json.loads(line)
        for line in (first_dir / "maximal_range_existing_only_skeleton.jsonl").read_text().splitlines()
    ]
    assert len(range_rows) == 140
    with pytest.raises(CoreBalancePreflightError, match="refusing to overwrite"):
        write_core_balance_preflight(first_dir)
