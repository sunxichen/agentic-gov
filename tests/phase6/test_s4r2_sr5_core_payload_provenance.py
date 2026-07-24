"""Focused CPU-only checks for core payload provenance recovery."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from phase6.s4r2_sr5_core_payload_provenance import (
    CorePayloadProvenanceError,
    build_payload_provenance_recovery,
    write_payload_provenance_recovery,
)


def test_recovers_all_non_final_payloads_and_explicit_difficulty_only() -> None:
    data = build_payload_provenance_recovery()
    rows = data["inventory_rows"]
    report = data["report"]

    assert len(rows) == 960
    recovery = report["payload_recovery"]
    assert {
        source: (value["candidate_count"], value["found_count"], value["not_found_count"])
        for source, value in recovery.items()
    } == {
        "hard_train_v2": (102, 102, 0),
        "historical_t2": (651, 651, 0),
        "historical_t7_hard": (207, 207, 0),
    }
    assert recovery["hard_train_v2"]["payload_paths"][0]["path"] == (
        "phase6/data/hard_train_v2/hard_tasks_v2.jsonl"
    )
    assert recovery["historical_t7_hard"]["payload_paths"][0]["path"] == (
        "phase6/data/hard_instances_v1/hard_tasks_v1.jsonl"
    )
    assert len(recovery["historical_t2"]["payload_paths"]) == 4
    assert all(item["file_sha256"] for value in recovery.values() for item in value["payload_paths"])
    assert report["difficulty_recovery"] == {
        "explicit_candidate_count": 309,
        "unknown_candidate_count": 651,
        "explicit_field_value_counts": {"hard": 309},
        "explicit_l1_l2_candidate_count": 0,
        "escalate_fwr_explicit_l1_l2_available": 0,
        "escalate_fwr_evidence_gap": (
            "No recovered row exposes an explicit L1/L2 field; explicit difficulty='hard' is retained as-is and is not mapped to L1/L2."
        ),
    }
    assert all(row["payload_recovery"]["status"] == "RECOVERED" for row in rows)
    assert all(row["payload_recovery"]["canonical_task_input_sha256"] for row in rows)
    assert sum(row["explicit_difficulty"]["status"] == "EXPLICIT" for row in rows) == 309
    assert all(row["reward_v3_eligibility"]["status"] == "UNKNOWN" for row in rows)


def test_duplicate_layers_and_dense_zero_matrices_are_observational() -> None:
    data = build_payload_provenance_recovery()
    report = data["report"]

    duplicates = report["deduplication"]
    for key in ("raw_line_duplicate", "canonical_json_duplicate", "canonical_task_input_duplicate", "task_id_collision"):
        assert duplicates[key]["group_count"] == 0
        assert duplicates[key]["candidate_count_in_groups"] == 0
    assert duplicates["cross_source_overlap"]["task_id"]["group_count"] == 0
    assert duplicates["cross_source_overlap"]["canonical_task_input"]["group_count"] == 0
    assert duplicates["disposition"] == "NO_CANDIDATE_DELETED_MERGED_OR_RELABELED"

    dense = data["dense_matrix"]
    assert len(dense) == 72  # 3 sources x 4 task types x 3 actions x {UNKNOWN, hard}
    assert any(row["zero_status"] == "ZERO_STRUCTURAL_CELL" for row in dense)
    family_zero = data["family_action_zero_matrix"]
    assert len(family_zero) == len(data["observed_family_counts"]) * 3
    assert report["structural_zero_cells"]["largest_structural_zero_action"] == "FinishWithRefusal"
    assert report["inherited_guards"] == {
        "abf_account_balance_query_finish_direct_gradient_required_share": 0.0,
        "reward_v3": "UNKNOWN_960_FAIL_CLOSED",
        "stage1_120_task_panel": "PANEL_SCOPED_NO_GO_NOT_APPLIED_TO_960_CORE",
    }
    assert report["authorization_boundary"]["final_holdout_accessed"] is False
    assert report["authorization_boundary"]["final_eval_data_accessed"] is False


def test_write_is_deterministic_and_never_overwrites(tmp_path: Path) -> None:
    first_dir = tmp_path / "one"
    second_dir = tmp_path / "two"
    first = write_payload_provenance_recovery(first_dir)
    second = write_payload_provenance_recovery(second_dir)

    assert first == second
    assert set(first) == {
        "recovered_task_provenance_inventory.jsonl",
        "dense_source_task_action_difficulty_matrix.jsonl",
        "observed_family_counts.jsonl",
        "family_action_zero_matrix.jsonl",
        "provenance_recovery_report.json",
        "manifest.json",
    }
    rows = [
        json.loads(line)
        for line in (first_dir / "recovered_task_provenance_inventory.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 960
    with pytest.raises(CorePayloadProvenanceError, match="refusing to overwrite"):
        write_payload_provenance_recovery(first_dir)
