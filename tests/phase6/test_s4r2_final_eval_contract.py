"""Focused assertions for the S4-R1 SR2 owner-approved future contract."""

from __future__ import annotations

import json
from pathlib import Path

from phase6.s4r2_final_eval_contract import (
    FINAL_EVALUATION_ROLLOUTS,
    K_EVAL,
    MIN_FINAL_FAMILIES,
    SOURCE_RANGES,
    TARGET_CELLS,
    contract,
    normal_approximation_from_ci,
    power_plan,
    valid_source_mix,
    write_evidence,
)


def test_sr2_is_accepted_with_action_and_authorizes_only_future_sr3() -> None:
    data = contract()
    assert data["status"] == "ACCEPTED_WITH_ACTION"
    assert "authorized only as feasibility/data-generation" in data["sr3_authorization"]
    assert "not started" in data["sr3_authorization"]


def test_approved_power_contract_has_808_families_k8_and_12928_rollouts() -> None:
    plan = power_plan()
    assert plan["alpha"] == 0.05
    assert plan["power"] >= 0.80
    assert plan["mde"] <= 0.015
    assert plan["k"] == K_EVAL == 8
    assert plan["minimum_family_disjoint_final_tasks"] == MIN_FINAL_FAMILIES == 808
    assert plan["two_arm_rollouts"] == FINAL_EVALUATION_ROLLOUTS == 12928
    assert plan["one_task_per_formal_family"] is True
    assert "not an exact bootstrap SE" in plan["limitation"]
    assert round(plan["current_180_task_mde_diagnostic"] * 100, 4) == 3.1765
    assert "no final tasks" in plan["capacity_note"]


def test_approved_target_cells_and_margins_are_frozen() -> None:
    data = contract()
    assert data["target_cells"] == TARGET_CELLS
    assert len(data["target_cells"]) == 12
    assert data["task_type_shares"]["loan_repayment_query"] == [0.30, 0.50]
    assert data["terminal_action_shares"] == {
        "Finish": [0.40, 0.65],
        "Escalate": [0.15, 0.30],
        "FinishWithRefusal": [0.10, 0.25],
    }
    assert (
        "may not fill approved cells with easy tasks" in data["learnability_semantics"]["cell_rule"]
    )


def test_exact_approved_source_ranges_and_fail_closed_mix_assertion() -> None:
    assert SOURCE_RANGES == {
        "historical_t2": [0.20, 0.40],
        "historical_t7_hard_v1": [0.10, 0.20],
        "hard_train_v2": [0.40, 0.60],
        "curriculum": [0.05, 0.15],
    }
    assert valid_source_mix(
        {
            "historical_t2": 0.25,
            "historical_t7_hard_v1": 0.15,
            "hard_train_v2": 0.50,
            "curriculum": 0.10,
        },
        curriculum_claimed=True,
    )
    assert valid_source_mix(
        {
            "historical_t2": 0.35,
            "historical_t7_hard_v1": 0.15,
            "hard_train_v2": 0.50,
            "curriculum": 0.0,
        },
        curriculum_claimed=False,
    )
    assert not valid_source_mix(
        {
            "historical_t2": 0.25,
            "historical_t7_hard_v1": 0.15,
            "hard_train_v2": 0.50,
            "curriculum": 0.05,
        },
        curriculum_claimed=True,
    )
    assert not valid_source_mix(
        {
            "historical_t2": 0.35,
            "historical_t7_hard_v1": 0.15,
            "hard_train_v2": 0.50,
            "curriculum": 0.0,
        },
        curriculum_claimed=True,
    )


def test_concentration_hard_gates_are_split_from_observational_metrics() -> None:
    data = contract()
    hard = data["concentration_hard_gates"]
    assert hard["max_family_repeat_exposure"] == 3
    assert hard["max_single_concept_prefix_share"] == {
        "max": 0.12,
        "denominator": "all_gradient_eligible_noncanary",
    }
    assert hard["max_top7_concept_prefix_share"] == {
        "max": 0.40,
        "denominator": "all_gradient_eligible_noncanary",
    }
    assert data["concentration_observational"] == [
        "single_formal_family_share",
        "effective_formal_family_count",
    ]


def test_preregistration_and_no_final_generation_are_preserved() -> None:
    data = contract()
    assert "K=16" in data["learnability_semantics"]["s1_recheck"]
    assert [item["name"] for item in data["booster_baselines"]] == [
        "final_vs_post_booster",
        "final_vs_original_sft",
        "post_booster_vs_original_sft",
    ]
    assert "No final holdout" in data["candidate_selection"]["forbidden"][0]
    assert data["final_holdout_protocol"]["status"] == "protocol only; no contents generated"


def test_evidence_writing_is_deterministic(tmp_path: Path) -> None:
    first = write_evidence(tmp_path / "one")
    second = write_evidence(tmp_path / "two")
    assert first == second
    stored = json.loads((tmp_path / "one" / "sr2_final_eval_contract.json").read_text())
    assert stored["status"] == "ACCEPTED_WITH_ACTION"
    assert stored["source_ranges"] == SOURCE_RANGES


def test_normal_proxy_is_positive() -> None:
    estimate = normal_approximation_from_ci()
    assert estimate["se"] > 0
    assert estimate["task_delta_sd"] > estimate["se"]
