"""Focused CPU-only checks for supplemental acceptance and offline alternatives."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from phase6.s4r2_sr5_supplemental_acceptance_preflight import (
    CORE_TIER,
    PRE_K8_STATUS,
    SUPPLEMENTAL_TIER,
    SupplementalAcceptancePreflightError,
    build_supplemental_acceptance_preflight,
    write_supplemental_acceptance_preflight,
)


def test_acceptance_receipt_prepared_tiers_and_skeletons() -> None:
    data = build_supplemental_acceptance_preflight()
    receipt = data["acceptance_receipt"]
    prepared = data["prepared_inventory"]

    assert receipt["decision_recorded_by"] == "orchestrator"
    assert receipt["owner_signature"] == "NOT_PRESENT_NOT_FORGED"
    assert set(receipt["bound_compatibility_inputs"]) == {
        "compatibility_manifest_sha256",
        "compatibility_report_sha256",
        "supplemental_inventory_sha256",
    }
    assert len(prepared) == 976
    assert Counter(row["prepared_tier"] for row in prepared) == {
        CORE_TIER: 960,
        SUPPLEMENTAL_TIER: 16,
    }
    assert Counter(row["expected_terminal_action"] for row in prepared) == {
        "Finish": 831,
        "Escalate": 101,
        "FinishWithRefusal": 44,
    }
    assert all(row["status"] == PRE_K8_STATUS for row in prepared)
    assert all(row["reward_v3_k8_eligibility"] == "UNKNOWN" for row in prepared)
    assert all("success_count" not in json.dumps(row, sort_keys=True) for row in prepared)

    assert Counter(row["expected_terminal_action"] for row in data["range_skeleton"]) == {
        "Finish": 110,
        "Escalate": 66,
        "FinishWithRefusal": 44,
    }
    assert len(data["range_skeleton"]) == 220
    assert len(data["range_unselected"]) == 756
    assert Counter(row["expected_terminal_action"] for row in data["center_skeleton"]) == {
        "Finish": 88,
        "Escalate": 44,
        "FinishWithRefusal": 44,
    }
    assert len(data["center_skeleton"]) == 176
    assert len(data["center_unselected"]) == 800
    assert all(
        not (row["task_type"] == "account_balance_query" and row["expected_terminal_action"] == "Finish")
        for row in data["range_skeleton"] + data["center_skeleton"]
    )


def test_exact_offline_freezes_and_owner_packet() -> None:
    data = build_supplemental_acceptance_preflight()
    freezes = data["freezes"]
    expected = {
        "A_fwr_only_minimum_range": ({"Finish": 0, "Escalate": 0, "FinishWithRefusal": 24}, 72),
        "B_fwr_only_exact_center": ({"Finish": 0, "Escalate": 0, "FinishWithRefusal": 57}, 171),
        "C_mixed_rare_action_pilot": ({"Finish": 0, "Escalate": 16, "FinishWithRefusal": 34}, 150),
    }
    for name, (new_vector, ceiling) in expected.items():
        freeze = freezes[name]
        assert freeze["new_action_vector"] == new_vector
        assert freeze["provider"]["model"] == "deepseek-v4-flash"
        assert freeze["provider"]["accepted_task_budget"] == sum(new_vector.values())
        assert freeze["provider"]["max_attempts_per_request"] == 3
        assert freeze["provider"]["absolute_live_attempt_ceiling"] == ceiling
        assert freeze["provider"]["live_execution_implemented_here"] is False
        assert freeze["provider"]["live_provider_authorization"] == "LIVE_PROVIDER_AUTHORIZATION_REQUIRED"
        assert all(request["cell"]["expected_terminal_action"] != "Finish" for request in freeze["requests"])
        assert all("success_count" not in json.dumps(request, sort_keys=True) for request in freeze["requests"])
        report = data["offline_reports"][name]
        assert report["provider_calls"] == 0
        assert report["generated_task_bundle_written"] is False
        assert report["offline_task_factory_construction_count"] == sum(new_vector.values())

    mixed = freezes["C_mixed_rare_action_pilot"]
    assert mixed["resulting_action_vector"] == {
        "Finish": 195,
        "Escalate": 117,
        "FinishWithRefusal": 78,
    }
    assert mixed["resulting_total"] == 390
    assert Counter(
        request["structural_level"]
        for request in mixed["requests"]
        if request["cell"]["expected_terminal_action"] == "Escalate"
    ) == {"L1": 8, "L2": 8}
    packet = data["decision_packet"]
    assert all(option["authorization"] == "LIVE_PROVIDER_AUTHORIZATION_REQUIRED" for option in packet["options"].values())
    assert packet["options"]["C_mixed_rare_action_pilot"]["Escalate_structural_L1_L2_coverage"] == {
        "L1": 8,
        "L2": 8,
    }


def test_temp_directory_rebuild_is_deterministic_and_additive(tmp_path: Path) -> None:
    first_dir = tmp_path / "one"
    second_dir = tmp_path / "two"
    first = write_supplemental_acceptance_preflight(first_dir)
    second = write_supplemental_acceptance_preflight(second_dir)

    assert first == second
    assert set(first) == {
        "acceptance_receipt.json",
        "prepared_inventory.jsonl",
        "accepted_now_maximal_range_skeleton.jsonl",
        "accepted_now_maximal_range_unselected_audit_queue.jsonl",
        "accepted_now_exact_center_skeleton.jsonl",
        "accepted_now_exact_center_unselected_audit_queue.jsonl",
        "request_freeze_A_fwr_only_minimum_range.json",
        "request_freeze_B_fwr_only_exact_center.json",
        "request_freeze_C_mixed_rare_action_pilot.json",
        "offline_preflight_A_fwr_only_minimum_range.json",
        "offline_preflight_B_fwr_only_exact_center.json",
        "offline_preflight_C_mixed_rare_action_pilot.json",
        "owner_provider_decision_packet.json",
        "integration_report.json",
        "manifest.json",
    }
    prepared = [
        json.loads(line)
        for line in (first_dir / "prepared_inventory.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(prepared) == 976
    assert not (first_dir / "tasks.jsonl").exists()
    with pytest.raises(SupplementalAcceptancePreflightError, match="refusing to overwrite"):
        write_supplemental_acceptance_preflight(first_dir)
