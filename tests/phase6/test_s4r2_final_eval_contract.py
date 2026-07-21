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


def test_doubling_contract_requires_checkpoint_retention_at_boundaries_and_before_sr8() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    scale_contract = json.loads(
        (
            repo_root / "phase6/artifacts/s4r_scale_protocol_evidence/"
            "prospective_doubling_scale_contract.json"
        ).read_text()
    )
    retention = scale_contract["checkpoint_retention_gate"]
    assert scale_contract["evidence_refs"]["sr4_amendment_retention_gate"] == (
        "phase6/artifacts/s4r2_sr4_amendment_evidence/canary_retention_gate_report.json"
    )
    assert "H=50*2^n" in retention["boundary_rule"]
    assert "artifact must be evaluated" in retention["boundary_rule"]
    assert "eligibility must PASS" in retention["boundary_rule"]
    assert "preserves the last accepted checkpoint" in retention["failure_rule"]
    assert "no rerouting" in retention["failure_rule"]
    assert "Before SR8" in retention["before_sr8_rule"]
    assert "evaluate and checkpoint eligibility must PASS" in retention["before_sr8_rule"]


def test_training_exposure_amendment_separates_training_from_final_eval() -> None:
    from phase6.s4r2_final_eval_contract import (
        TRAINING_EXPOSURE_AMENDMENT,
        abf_finish_cell,
        training_exposure_exceptions,
        training_required_cells,
    )

    data = contract()
    assert data["training_exposure_amendment"] == TRAINING_EXPOSURE_AMENDMENT
    amendment = TRAINING_EXPOSURE_AMENDMENT
    assert amendment["amendment_id"] == "SR2-AMENDMENT-ABF-CANARY-ONLY-20260721"
    assert amendment["status"] == "OWNER_APPROVED_PROSPECTIVE"
    assert amendment["cell"] == {"task_type": "account_balance_query", "action": "Finish"}
    # Final-eval representation is unchanged at 2%-10%.
    assert amendment["final_eval_representation"]["low"] == 0.02
    assert amendment["final_eval_representation"]["high"] == 0.10
    assert amendment["final_eval_representation"]["status"] == "unchanged in TARGET_CELLS"
    # Training exposure must equal exactly 0.00, not merely a lower bound of zero.
    assert amendment["training_exposure"]["gradient_eligible_noncanary_share"] == 0.00
    assert "exactly 0.00" in amendment["training_exposure"]["requirement"]
    assert amendment["training_exposure"]["retention"] == "canary-monitor-only"
    # Canary rows remain non-gradient and excluded from every training denominator.
    canary = amendment["canary_rows"]
    assert canary == {
        "count": 18,
        "formal_families": 18,
        "k": 8,
        "rollouts": 144,
        "gradient": False,
        "excluded_from": [
            "backend.train",
            "dynamic/drop-gate numerators",
            "AP/AF denominators",
            "source-share denominators",
            "concentration denominators",
        ],
    }
    # Claim boundaries: retention-under-zero-exposure permitted; causal/mastery claims prohibited.
    assert "retention under zero direct gradient exposure" in amendment["permitted_claims"]
    assert "zero exposure caused efficacy improvement" in amendment["prohibited_claims"]
    assert "KL alone prevented forgetting" in amendment["prohibited_claims"]
    assert "144/144 proves broad mastery" in amendment["prohibited_claims"]
    # abf_finish_cell + training_required_cells + exceptions are consistent.
    assert abf_finish_cell() == ("account_balance_query", "Finish")
    assert len(training_required_cells()) == 11
    assert training_exposure_exceptions() == [amendment]
    # TARGET_CELLS still contains the ABF x Finish cell at 2%-10% (final-eval).
    abf_in_target = [
        cell
        for cell in TARGET_CELLS
        if cell["task_type"] == "account_balance_query" and cell["action"] == "Finish"
    ]
    assert len(abf_in_target) == 1
    assert abf_in_target[0]["low"] == 0.02
    assert abf_in_target[0]["high"] == 0.10
    # The training-required set excludes exactly the ABF x Finish cell.
    assert abf_finish_cell() not in {
        (cell["task_type"], cell["action"]) for cell in training_required_cells()
    }
