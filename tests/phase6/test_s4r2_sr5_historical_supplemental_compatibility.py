"""Focused CPU-only checks for historical paid supplemental compatibility."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from phase6.s4r2_sr5_historical_supplemental_compatibility import (
    CONDITIONAL_STATUS,
    HistoricalSupplementalCompatibilityError,
    build_historical_supplemental_compatibility,
    write_historical_supplemental_compatibility,
)


def test_authenticates_persisted_supplement_without_rejudging_it() -> None:
    data = build_historical_supplemental_compatibility()
    rows = data["supplemental_inventory"]
    report = data["report"]

    assert len(rows) == 16
    assert report["supplemental_count"] == 16
    assert report["supplemental_action_level_counts"] == {
        "action": {"FinishWithRefusal": 16},
        "structural_level": {"L1": 8, "L2": 8},
    }
    authenticity = report["historical_supplemental_authenticity"]
    assert len(authenticity["historical_hash_ledger"]) == 11
    assert authenticity["bundle_validation"] == {
        "admitted": False,
        "candidate_only": True,
        "comparison_count": 32,
        "owner_accepted": False,
        "packet_eligible": False,
        "probed": False,
        "request_count": 16,
        "schema_version": 1,
        "status": "VALID_PERSISTED_PURCHASE_FWR_REDESIGN_BUNDLE_CANDIDATE_ONLY_NOT_ADMITTED",
        "task_count": 16,
        "training_authorized": False,
    }
    assert authenticity["ladder"]["level_counts"] == {"L1": 8, "L2": 8}
    assert all(row["status"] == CONDITIONAL_STATUS for row in rows)
    assert all(row["reward_v3_k8_eligibility"]["status"] == "UNKNOWN" for row in rows)
    assert all(row["empirical_difficulty_status"] == "NOT_MEASURED_NO_K8" for row in rows)


def test_exact_collisions_are_zero_with_cross_schema_unknown_preserved() -> None:
    report = build_historical_supplemental_compatibility()["report"]

    for target in report["collision_checks"].values():
        assert target["task_id_collision_count"] == 0
        assert target["family_collision_count"] == 0
        assert target["canonical_full_payload_exact_collision_count"] == 0
        assert target["canonical_task_input_exact_collision_count"] == 0
        assert target["canonical_task_input_cross_schema_unknown_target_count"] > 0
        assert target["cross_schema_status"] == (
            "UNKNOWN_FOR_STREAM1_SHAREGPT_VS_HARD_SCENARIO_NO_FUZZY_COMPARISON"
        )


def test_conditional_reuse_arithmetic_reduces_fwr_need_only() -> None:
    data = build_historical_supplemental_compatibility()
    report = data["report"]
    conditional = report["conditional_reuse_arithmetic"]

    assert conditional["conditional_core_plus_16_available"] == {
        "Finish": 831,
        "Escalate": 101,
        "FinishWithRefusal": 44,
    }
    assert conditional["conditional_maximal_range_pre_k8_skeleton"] == {
        "total": 220,
        "actions": {"Finish": 110, "Escalate": 66, "FinishWithRefusal": 44},
        "shares": {"Finish": 0.5, "Escalate": 0.3, "FinishWithRefusal": 0.2},
    }
    assert conditional["conditional_maximal_exact_center_pre_k8_skeleton"] == {
        "total": 176,
        "actions": {"Finish": 88, "Escalate": 44, "FinishWithRefusal": 44},
        "shares": {"Finish": 0.5, "Escalate": 0.25, "FinishWithRefusal": 0.25},
    }
    retain = conditional["retain_all_101_core_escalate"]
    assert retain["range_lower"]["core_only_minimum_new_fwr"] == 40
    assert retain["range_lower"]["conditional_reuse_minimum_new_fwr"] == 24
    assert retain["exact_center"]["core_only_minimum_new_fwr"] == 73
    assert retain["exact_center"]["conditional_reuse_minimum_new_fwr"] == 57
    assert report["compatibility_boundary"]["supplemental_merged_into_core"] is False
    assert report["compatibility_boundary"]["does_not_improve"] == (
        "Escalate explicit L1/L2 remains 0 in the canonical core"
    )
    assert report["authorization_boundary"]["third_review_started"] is False


def test_write_is_deterministic_and_refuses_overwrite(tmp_path: Path) -> None:
    first_dir = tmp_path / "one"
    second_dir = tmp_path / "two"
    first = write_historical_supplemental_compatibility(first_dir)
    second = write_historical_supplemental_compatibility(second_dir)

    assert first == second
    assert set(first) == {
        "historical_supplemental_inventory.jsonl",
        "historical_supplemental_compatibility_report.json",
        "owner_decision_addendum.json",
        "manifest.json",
    }
    rows = [
        json.loads(line)
        for line in (first_dir / "historical_supplemental_inventory.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 16
    with pytest.raises(HistoricalSupplementalCompatibilityError, match="refusing to overwrite"):
        write_historical_supplemental_compatibility(first_dir)
