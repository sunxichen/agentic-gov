"""Focused checks for the CPU-only Reward-v3 core inventory."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from phase6.s4r2_sr5_core_inventory import (
    CoreInventoryError,
    build_core_inventory,
    write_core_inventory,
)


def test_core_inventory_reports_raw_actions_but_no_inferred_v3_eligibility() -> None:
    inventory = build_core_inventory()

    assert inventory["status"] == "CPU_ONLY_CORE_INVENTORY_PENDING_REWARD_V3_K8"
    assert set(inventory["sources"]) == {
        "hard_train_v2",
        "historical_t2",
        "historical_t7_hard",
    }
    assert "classification_k16_overlay/direct_rl_manifest.jsonl" in inventory["inputs"]
    for source in inventory["sources"].values():
        assert source["raw_action_counts"]
        assert source["core_candidate_raw_action_counts"]
        assert source["reward_v3_2_to_6_eligibility"]["status"] == "UNKNOWN"
        assert source["reward_v3_2_to_6_eligibility"]["unknown_candidate_count"] == source[
            "core_candidate_count"
        ]

    readiness = inventory["reward_v3_readiness"]
    assert readiness["status"] == "UNKNOWN_FAIL_CLOSED"
    assert readiness["unknown_count"] == readiness["candidate_core_count"]
    assert readiness["gradient_eligible_2_to_6_count"] == 0
    assert readiness["legacy_success_count_is_not_reward_v3_provenance"] is True
    assert inventory["authorization_boundary"] == {
        "cuda": False,
        "provider_calls": False,
        "probe_executed": False,
        "training": False,
        "final_holdout_accessed": False,
    }


def test_core_inventory_writes_new_evidence_and_refuses_overwrite(tmp_path: Path) -> None:
    destination = tmp_path / "core-inventory"
    hashes = write_core_inventory(destination)
    artifact = destination / "core_inventory.json"

    assert set(hashes) == {"core_inventory.json"}
    assert json.loads(artifact.read_text())["reward_v3_readiness"]["status"] == "UNKNOWN_FAIL_CLOSED"
    with pytest.raises(CoreInventoryError, match="refusing to overwrite"):
        write_core_inventory(destination)
