"""CPU gates for C15 re-K8 curriculum freeze (158×8)."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from phase6.sr6_c15_rek8_analyze import (
    HOLD,
    MONITORING,
    P1_PROMOTION,
    REGRESSION,
    RETAIN,
    SATURATED,
    UNKNOWN,
    _panel_label,
    build_transition_report,
)
from phase6.sr6_c15_rek8_freeze import (
    AUTHORIZED_GENERATED_COUNT,
    AUTHORIZED_GENERATED_SOURCE,
    CANDIDATE_COUNT,
    EPISODE_COUNT,
    EXPECTED_PROMOTION_ACTIONS,
    EXPECTED_RETENTION_ACTIONS,
    EXPECTED_UNION_ACTIONS,
    PANEL_PROMOTION,
    PANEL_RETENTION,
    WORKER_EPISODES,
    build_freeze_artifacts,
    deterministic_two_worker_partition,
    load_c15_freeze_contract,
    write_freeze,
)


def test_build_freeze_exact_panel_composition() -> None:
    payload = build_freeze_artifacts()
    skeleton = payload["skeleton"]
    schedule = payload["schedule"]
    assert len(skeleton) == CANDIDATE_COUNT
    assert len(schedule) == EPISODE_COUNT
    roles = Counter(row["panel_role"] for row in skeleton)
    assert roles[PANEL_PROMOTION] == 78
    assert roles[PANEL_RETENTION] == 80
    assert dict(Counter(row["expected_terminal_action"] for row in skeleton)) == EXPECTED_UNION_ACTIONS
    promo = [row for row in skeleton if row["panel_role"] == PANEL_PROMOTION]
    ret = [row for row in skeleton if row["panel_role"] == PANEL_RETENTION]
    assert dict(Counter(row["expected_terminal_action"] for row in promo)) == EXPECTED_PROMOTION_ACTIONS
    assert dict(Counter(row["expected_terminal_action"] for row in ret)) == EXPECTED_RETENTION_ACTIONS
    generated = sum(1 for row in promo if row["source"] == AUTHORIZED_GENERATED_SOURCE)
    assert generated == AUTHORIZED_GENERATED_COUNT
    assert not any(
        row["task_type"] == "account_balance_query" and row["expected_terminal_action"] == "Finish"
        for row in skeleton
    )
    promo_ids = {row["prepared_candidate_id"] for row in promo}
    ret_ids = {row["prepared_candidate_id"] for row in ret}
    assert not (promo_ids & ret_ids)
    assert all(row["sft_k8"]["classification"] == "NON_GRADIENT" for row in promo)
    assert all(
        row["sft_k8"]["classification"] == "GRADIENT_CANDIDATE_ONLY_NOT_ADMISSION_NOT_TRAINING"
        for row in ret
    )
    assert payload["freeze"]["sampling"]["claim"] == "C15_INDEPENDENT_K8_ROUTING_SAMPLE"


def test_write_and_load_partition(tmp_path: Path) -> None:
    data = tmp_path / "data"
    evidence = tmp_path / "evidence"
    hashes = write_freeze(data, evidence)
    assert "data/c15_rek8_execution_freeze.json" in hashes
    contract = load_c15_freeze_contract(
        data / "c15_rek8_execution_freeze.json",
        data / "c15_rek8_candidate_skeleton.jsonl",
        data / "c15_rek8_episode_schedule.jsonl",
    )
    assert len(contract.skeleton) == 158
    assert len(contract.schedule) == 1264
    partition = deterministic_two_worker_partition(contract)
    assert len(partition["0"]) == WORKER_EPISODES
    assert len(partition["1"]) == WORKER_EPISODES
    assert set(partition["0"]).isdisjoint(partition["1"])
    assert set(partition["0"]) | set(partition["1"]) == {
        str(row["episode_id"]) for row in contract.schedule
    }


@pytest.mark.parametrize(
    ("role", "complete", "score", "expected"),
    [
        (PANEL_PROMOTION, True, 0, HOLD),
        (PANEL_PROMOTION, True, 1, HOLD),
        (PANEL_PROMOTION, True, 2, P1_PROMOTION),
        (PANEL_PROMOTION, True, 6, P1_PROMOTION),
        (PANEL_PROMOTION, True, 7, MONITORING),
        (PANEL_PROMOTION, True, 8, MONITORING),
        (PANEL_PROMOTION, False, None, UNKNOWN),
        (PANEL_RETENTION, True, 0, REGRESSION),
        (PANEL_RETENTION, True, 1, REGRESSION),
        (PANEL_RETENTION, True, 4, RETAIN),
        (PANEL_RETENTION, True, 7, SATURATED),
        (PANEL_RETENTION, False, None, UNKNOWN),
    ],
)
def test_panel_classification_labels(role: str, complete: bool, score: int | None, expected: str) -> None:
    assert _panel_label(role, complete, score) == expected


def test_transition_report_generated_focus() -> None:
    classification = {
        "freeze_sha256": "a" * 64,
        "classification_counts": {P1_PROMOTION: 1, HOLD: 1},
        "candidates": [
            {
                "prepared_candidate_id": "live:a",
                "source": AUTHORIZED_GENERATED_SOURCE,
                "panel_role": PANEL_PROMOTION,
                "sft_k8": {"classification": "NON_GRADIENT", "r_complete_one_count": 0},
                "c15_classification": P1_PROMOTION,
                "r_complete_one_count": 3,
            },
            {
                "prepared_candidate_id": "core:b",
                "source": "historical_t7_hard",
                "panel_role": PANEL_PROMOTION,
                "sft_k8": {"classification": "NON_GRADIENT", "r_complete_one_count": 1},
                "c15_classification": HOLD,
                "r_complete_one_count": 0,
            },
        ],
    }
    report = build_transition_report(classification)
    assert report["causal_claim"] == "FORBIDDEN_NOT_SEED_PAIRED_NOT_REPLAY_EQUIVALENT"
    assert report["authorized_generated_hard"]["total_in_panel"] == 1
    assert report["authorized_generated_hard"]["promoted_to_P1_2_to_6"] == 1
