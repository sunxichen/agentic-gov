"""CPU-only checks for frozen K8 unique-candidate training readiness."""
from __future__ import annotations

from pathlib import Path

from phase6.sr5_final_reward_v3_k8_cpu_training_preflight import (
    CENTER64,
    RANGE80,
    build_cpu_training_readiness_preflight,
    validate_cpu_training_readiness_preflight,
    write_cpu_training_readiness_preflight,
)


def test_builds_maximum_range_and_exact_center_without_training() -> None:
    payload = build_cpu_training_readiness_preflight()
    report = payload["report"]

    assert report["maximum_range_proof"]["maximum"] == 80
    assert report["maximum_range_proof"]["feasible_vector"] == RANGE80
    assert report["exact_center_maximum_proof"]["maximum"] == 64
    assert report["exact_center_maximum_proof"]["feasible_vector"] == CENTER64
    assert report["range80"]["actions"] == RANGE80
    assert report["center64"]["actions"] == CENTER64
    assert len(payload["range_rows"]) == 80
    assert len(payload["center_rows"]) == 64
    assert len(payload["queue"]) == 95
    assert report["validation"]["monitoring_inclusion"] == 0
    assert report["validation"]["non_gradient_inclusion"] == 0
    assert report["validation"]["unknown_inclusion"] == 0
    assert report["validation"]["abf_account_balance_query_x_finish_direct_gradient_exposure"] == 0.0
    assert report["authorization_boundary"]["training"] is False
    assert report["authorization_boundary"]["cuda"] is False


def test_records_are_unique_complete_bound_and_unweighted() -> None:
    payload = build_cpu_training_readiness_preflight()
    for rows in (payload["range_rows"], payload["center_rows"]):
        assert len({row["prepared_candidate_id"] for row in rows}) == len(rows)
        assert all(row["k8"]["valid_unique_episode_count"] == 8 for row in rows)
        assert all(2 <= row["k8"]["r_complete_one_count"] <= 6 for row in rows)
        assert all(row["weight"] == "FORBIDDEN_NO_WEIGHTING" and row["multiplicity"] == 1 for row in rows)
        assert all(row["full_payload_identity"]["sha256"] for row in rows)
        assert all(row["native_provenance_row_sha256"] for row in rows)
        assert all(row["source_skeleton_status"] == "PRE_K8_PENDING_BALANCED_CANDIDATE_SKELETON_NOT_ADMISSION_OR_GRADIENT_ELIGIBILITY" for row in rows)
        assert all(row["source_admission_boundary"] == "NOT_ADMISSION_NOT_GRADIENT_ELIGIBLE_NOT_TRAINING_PACKET" for row in rows)
        assert all(row["reward_v3_identity"]["binding_id"] == "sr5-final-prepared-pool-k8-v3-r1" for row in rows)


def test_write_and_validation_are_deterministic(tmp_path: Path) -> None:
    first = write_cpu_training_readiness_preflight(tmp_path / "data", tmp_path / "evidence")
    assert first == validate_cpu_training_readiness_preflight(tmp_path / "data", tmp_path / "evidence")
    second = write_cpu_training_readiness_preflight(tmp_path / "data2", tmp_path / "evidence2")
    assert first == second
    assert (tmp_path / "data/range80_unique_candidate_skeleton.jsonl").read_bytes() == (
        tmp_path / "data2/range80_unique_candidate_skeleton.jsonl"
    ).read_bytes()
