"""Tests for the checkpoint-bound prospective ABF canary retention gate."""

from __future__ import annotations

import copy
import inspect
import json
from pathlib import Path
from typing import Any

import pytest
from phase6.s4r2_final_eval_contract import TRAINING_EXPOSURE_AMENDMENT
from phase6.s4r2_sr4_canary_retention_gate import (
    AMENDMENT_ID,
    AcceptedCheckpoint,
    EvaluatedCheckpointResult,
    FrozenCanaryPanel,
    RetentionGateError,
    before_sr8_eligibility,
    checkpoint_eligibility,
    evaluate_checkpoint_result,
    freeze_abf_canary_panel,
    horizon_boundaries,
    is_horizon_boundary,
    load_abf_canary_clusters,
    load_checkpoint_result,
    write_retention_evidence,
)
from phase6.s4r2_sr4_sampler_v3 import build_preflight


def _valid_artifact(*, horizon: int = 50) -> dict[str, Any]:
    panel = freeze_abf_canary_panel()
    clusters = []
    for task_id, family_id in panel.identities:
        outcomes = [{"completed": True, "success": True, "hard_violation": False} for _ in range(8)]
        clusters.append(
            {
                "task_id": task_id,
                "family_id": family_id,
                "k": 8,
                "success_count": 8,
                "hard_violation_count": 0,
                "pass_rate": 1.0,
                "outcomes": outcomes,
            }
        )
    return {
        "schema_version": 1,
        "amendment_id": AMENDMENT_ID,
        "checkpoint_id": "manual-checkpoint-50",
        "checkpoint_sha256": "a" * 64,
        "total_horizon_steps": horizon,
        "panel_manifest_sha256": panel.manifest_sha256,
        "runtime_identifiers": copy.deepcopy(dict(panel.runtime_identifiers)),
        "cluster_results": clusters,
    }


def _set_success_count(cluster: dict[str, Any], value: int) -> None:
    outcomes = cluster["outcomes"]
    for index, outcome in enumerate(outcomes):
        outcome["success"] = index < value
    cluster["success_count"] = value
    cluster["pass_rate"] = value / 8


def test_frozen_panel_is_ledger_anchored_and_has_ordered_18_k8_identities() -> None:
    panel = freeze_abf_canary_panel()
    clusters = load_abf_canary_clusters()
    assert panel.manifest_path.endswith("classification_k16_overlay/canary_manifest.jsonl")
    assert len(panel.clusters) == 18
    assert len(panel.identities) == 18
    assert len(set(panel.identities)) == 18
    assert all(cluster.k == 8 for cluster in panel.clusters)
    assert clusters == list(panel.clusters)


def test_forged_custom_manifest_cannot_replace_ledger_anchored_panel(tmp_path: Path) -> None:
    forged = tmp_path / "canary_manifest.jsonl"
    forged.write_text("{}\n", encoding="utf-8")
    with pytest.raises(RetentionGateError, match="ledger-anchored"):
        freeze_abf_canary_panel(canary_manifest=forged)


def test_checkpoint_result_loader_loads_only_json_object(tmp_path: Path) -> None:
    artifact = _valid_artifact()
    path = tmp_path / "checkpoint-result.json"
    path.write_text(json.dumps(artifact), encoding="utf-8")
    assert load_checkpoint_result(path) == artifact
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(RetentionGateError, match="must be an object"):
        load_checkpoint_result(path)


@pytest.mark.parametrize("field,value", [("checkpoint_sha256", ""), ("checkpoint_sha256", "bad")])
def test_missing_or_wrong_checkpoint_hash_fails_closed(field: str, value: str) -> None:
    artifact = _valid_artifact()
    artifact[field] = value
    result = evaluate_checkpoint_result(artifact)
    assert result.gate_passed is False
    assert result.gates["checkpoint_identifier_and_hash_valid"] is False


def test_panel_hash_mismatch_and_horizon_mismatch_cannot_authorize_checkpoint() -> None:
    artifact = _valid_artifact(horizon=100)
    artifact["panel_manifest_sha256"] = "b" * 64
    result = evaluate_checkpoint_result(artifact)
    assert result.gate_passed is False
    assert result.gates["frozen_panel_manifest_hash_matches"] is False

    artifact_at_100 = _valid_artifact(horizon=100)
    decision = checkpoint_eligibility(
        total_steps=50,
        checkpoint_sha256=artifact_at_100["checkpoint_sha256"],
        checkpoint_artifact=artifact_at_100,
        last_accepted_checkpoint=None,
    )
    assert decision["checkpoint_eligible"] is False
    assert decision["checkpoint_result_horizon_matches"] is False


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "unknown"])
def test_missing_duplicate_or_unknown_task_family_identity_fails(mutation: str) -> None:
    artifact = _valid_artifact()
    results = artifact["cluster_results"]
    if mutation == "missing":
        results.pop()
    elif mutation == "duplicate":
        results[-1]["task_id"] = results[0]["task_id"]
        results[-1]["family_id"] = results[0]["family_id"]
    else:
        results[-1]["task_id"] = "unknown-task"
    result = evaluate_checkpoint_result(artifact)
    assert result.gate_passed is False
    assert result.gates["exact_frozen_18_task_family_identities"] is False


def test_per_cluster_k_must_be_eight_even_when_total_would_be_144() -> None:
    artifact = _valid_artifact()
    artifact["cluster_results"][0]["k"] = 7
    artifact["cluster_results"][1]["k"] = 9
    result = evaluate_checkpoint_result(artifact)
    assert result.gate_passed is False
    assert result.gates["every_cluster_k_is_8"] is False


@pytest.mark.parametrize("count", [-1, 9])
def test_success_count_must_be_bounded_and_consistent(count: int) -> None:
    artifact = _valid_artifact()
    artifact["cluster_results"][0]["success_count"] = count
    result = evaluate_checkpoint_result(artifact)
    assert result.gate_passed is False
    assert result.gates["success_counts_are_bounded_and_consistent"] is False


def test_missing_pass_rate_incomplete_outcomes_and_hard_violation_fail_independently() -> None:
    missing_pass_rate = _valid_artifact()
    del missing_pass_rate["cluster_results"][0]["pass_rate"]
    result = evaluate_checkpoint_result(missing_pass_rate)
    assert result.gate_passed is False
    assert "pass_rate is required" in result.validation_errors[0]

    incomplete = _valid_artifact()
    incomplete["cluster_results"][0]["outcomes"].pop()
    result = evaluate_checkpoint_result(incomplete)
    assert result.gate_passed is False
    assert result.gates["all_144_outcomes_completed"] is False

    hard_violation = _valid_artifact()
    hard_violation["cluster_results"][0]["outcomes"][0]["hard_violation"] = True
    hard_violation["cluster_results"][0]["hard_violation_count"] = 1
    result = evaluate_checkpoint_result(hard_violation)
    assert result.gate_passed is False
    assert result.gates["zero_actual_target_cell_hard_violations"] is False
    assert result.gates["every_task_success_count_ge_7_of_8"] is True


def test_aggregate_tolerance_allows_two_7_of_8_clusters_but_not_three() -> None:
    artifact = _valid_artifact()
    for cluster in artifact["cluster_results"][:2]:
        _set_success_count(cluster, 7)
    passing = evaluate_checkpoint_result(artifact)
    assert passing.gate_passed is True
    assert passing.gates["aggregate_tolerance_at_most_two_7_of_8_clusters"] is True

    _set_success_count(artifact["cluster_results"][2], 7)
    failing = evaluate_checkpoint_result(artifact)
    assert failing.gate_passed is False
    assert failing.gates["aggregate_tolerance_at_most_two_7_of_8_clusters"] is False


def test_plain_or_constructed_evaluation_cannot_make_checkpoint_eligible() -> None:
    previous = AcceptedCheckpoint(checkpoint_sha256="c" * 64, total_horizon_steps=50)
    blocked = checkpoint_eligibility(
        total_steps=100,
        checkpoint_sha256="a" * 64,
        checkpoint_artifact={"gate_passed": True},
        last_accepted_checkpoint=previous,
    )
    assert blocked["checkpoint_eligible"] is False
    assert blocked["checkpoint_result_evaluated"] is True
    assert blocked["checkpoint_result_status"] == "FAIL_CLOSED"
    assert blocked["last_accepted_checkpoint_preserved"] == {
        "checkpoint_sha256": "c" * 64,
        "total_horizon_steps": 50,
    }

    forged = EvaluatedCheckpointResult(
        checkpoint_id="forged",
        checkpoint_sha256="a" * 64,
        total_horizon_steps=50,
        panel_manifest_sha256=freeze_abf_canary_panel().manifest_sha256,
        status="PASS",
        gate_passed=True,
        gates={"forged": True},
        validation_errors=(),
    )
    forged_decision = checkpoint_eligibility(
        total_steps=50,
        checkpoint_sha256="a" * 64,
        checkpoint_artifact=forged,
        last_accepted_checkpoint=previous,
    )
    assert forged_decision["checkpoint_eligible"] is False
    assert forged_decision["checkpoint_result_status"] == "FAIL_CLOSED"


def test_forged_panel_matching_artifact_cannot_participate_in_authorization() -> None:
    assert "panel" not in inspect.signature(checkpoint_eligibility).parameters
    assert "panel" not in inspect.signature(before_sr8_eligibility).parameters

    artifact = _valid_artifact()
    frozen = freeze_abf_canary_panel()
    forged = FrozenCanaryPanel(
        manifest_path="forged/canary_manifest.jsonl",
        manifest_sha256="b" * 64,
        lineage={},
        runtime_identifiers=frozen.runtime_identifiers,
        clusters=frozen.clusters,
    )
    artifact["panel_manifest_sha256"] = forged.manifest_sha256
    assert evaluate_checkpoint_result(artifact, panel=forged).gate_passed is True

    decision = checkpoint_eligibility(
        total_steps=50,
        checkpoint_sha256=artifact["checkpoint_sha256"],
        checkpoint_artifact=artifact,
        last_accepted_checkpoint=None,
    )
    sr8_decision = before_sr8_eligibility(
        total_steps=50,
        checkpoint_sha256=artifact["checkpoint_sha256"],
        checkpoint_artifact=artifact,
        last_accepted_checkpoint=None,
    )
    assert decision["checkpoint_eligible"] is False
    assert decision["checkpoint_result_status"] == "FAIL_CLOSED"
    assert sr8_decision["checkpoint_eligible"] is False
    assert sr8_decision["checkpoint_result_status"] == "FAIL_CLOSED"


def test_matching_raw_checkpoint_artifact_is_eligible_at_boundary_and_before_sr8() -> None:
    artifact = _valid_artifact()
    result = evaluate_checkpoint_result(artifact)
    decision = before_sr8_eligibility(
        total_steps=50,
        checkpoint_sha256=result.checkpoint_sha256,
        checkpoint_artifact=artifact,
        last_accepted_checkpoint=None,
    )
    assert result.gate_passed is True
    assert decision["checkpoint_eligible"] is True
    assert decision["eligibility_context"] == "before_sr8_manual_check"
    assert decision["last_accepted_checkpoint_preserved"] == {
        "checkpoint_sha256": "a" * 64,
        "total_horizon_steps": 50,
    }


def test_horizon_boundaries_are_unbounded_power_of_two_multiples_of_50() -> None:
    assert horizon_boundaries()[-1] == 6400  # displayed examples, not an authoritative maximum
    assert is_horizon_boundary(50)
    assert is_horizon_boundary(12_800)
    assert is_horizon_boundary(50 * 2**20)
    assert not is_horizon_boundary(75)
    assert not is_horizon_boundary(6401)
    assert not is_horizon_boundary(0)
    assert not is_horizon_boundary(True)


def test_generated_baseline_evidence_is_deterministic_and_pending_not_run(tmp_path: Path) -> None:
    first = write_retention_evidence(tmp_path / "one")
    second = write_retention_evidence(tmp_path / "two")
    assert first == second
    report = json.loads((tmp_path / "one" / "canary_retention_gate_report.json").read_text())
    assert report["status"] == "PENDING"
    assert report["checkpoint_evaluation"]["status"] == "PENDING_NOT_RUN"
    assert report["checkpoint_evaluation"]["baseline_manifest_is_not_a_retention_result"] is True
    assert "retention_gate" not in report


def test_exposure_amendment_stays_zero_training_and_two_to_ten_percent_final_eval() -> None:
    preflight = build_preflight()
    exposure = preflight["replays"]["50"]["report"][
        "preflight_selection_exposure_amendment"
    ]
    assert exposure["required_selected_share"] == 0.00
    assert exposure["abf_finish_selected_exposure_share"] == 0.00
    assert exposure["gate"] is True
    assert TRAINING_EXPOSURE_AMENDMENT["final_eval_representation"] == {
        "low": 0.02,
        "high": 0.10,
        "status": "unchanged in TARGET_CELLS",
        "note": "SR8/final-eval ABF x Finish representation remains 2%-10%.",
    }
