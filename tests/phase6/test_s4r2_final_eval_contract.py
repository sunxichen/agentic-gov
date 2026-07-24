"""Focused assertions for the S4-R1 SR2 owner-approved future contract."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TypedDict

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


class CleanupInventoryEntry(TypedDict):
    path: str
    bytes: int
    sha256: str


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


def test_owner_authorized_rejected_draft_cleanup_is_auditable_and_complete() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    evidence_path = (
        repo_root / "phase6/artifacts/s4r2_sr4_amendment_evidence/"
        "rejected_abf_delta1_cleanup_record.json"
    )
    record = json.loads(evidence_path.read_text())
    expected_roots = [
        "phase6/artifacts/s4r2_sr3_abf_delta1_dev_evidence",
        "phase6/data/s4r2_sr3_abf_delta1",
        "phase6/s4r2_sr3_abf_delta1.py",
        "tests/phase6/test_s4r2_sr3_abf_delta1.py",
    ]
    assert record["status"] == "OWNER_AUTHORIZED_DELETED"
    assert record["baseline"]["head_short"] == "721c9e4"
    assert record["deletion_reason"] == {
        "draft_status": "independent review REJECT",
        "not_accepted_or_executed": True,
        "superseded_by": "owner-approved canary-only ABF amendment",
        "superseding_commit": "721c9e4",
    }
    assert record["deleted_roots"] == expected_roots
    inventory = record["observed_before_deletion_inventory"]
    inventory_paths = [item["path"] for item in inventory]
    assert len(inventory) == 6
    assert inventory_paths == sorted(inventory_paths)
    assert len(set(inventory_paths)) == len(inventory_paths)
    assert all(
        any(path == root or path.startswith(f"{root}/") for root in expected_roots)
        for path in inventory_paths
    )
    assert all(
        item["bytes"] > 0 and bool(re.fullmatch(r"[0-9a-f]{64}", item["sha256"]))
        for item in inventory
    )
    assert record["observed_before_deletion_totals"] == {
        "file_count": len(inventory),
        "bytes": sum(item["bytes"] for item in inventory),
    }

    cache_cleanup = record["compiled_cache_cleanup"]
    expected_cache_inventory: list[CleanupInventoryEntry] = [
        {
            "path": "phase6/__pycache__/s4r2_sr3_abf_delta1.cpython-312.pyc",
            "bytes": 16389,
            "sha256": "f9d8067eea145293e49902ef12391861addfec6d40b1c6827855937426e17ea1",
        },
        {
            "path": "phase6/__pycache__/s4r2_sr3_abf_delta1.cpython-313.pyc",
            "bytes": 16591,
            "sha256": "29f66ea9d218c88eb1ecc7260100a06ca9c8f001b5b4216e88321d2857a55a8e",
        },
        {
            "path": "tests/phase6/__pycache__/test_s4r2_sr3_abf_delta1.cpython-312-pytest-9.0.3.pyc",
            "bytes": 16251,
            "sha256": "68885393c58aee04729dbf3b4346ba75f76c7c46528a3361a47fa49a5015c624",
        },
        {
            "path": "tests/phase6/__pycache__/test_s4r2_sr3_abf_delta1.cpython-313-pytest-9.0.2.pyc",
            "bytes": 16853,
            "sha256": "6bfb21a9a2b6cca5ebaecfb5a9c7995f641bc8ce4f2a320675fcbf9d43f92a7e",
        },
    ]
    assert cache_cleanup["status"] == "OWNER_AUTHORIZED_DELETED"
    assert cache_cleanup["exact_authorized_paths"] == [
        item["path"] for item in expected_cache_inventory
    ]
    assert cache_cleanup["observed_before_deletion_inventory"] == expected_cache_inventory
    assert cache_cleanup["observed_before_deletion_totals"] == {
        "file_count": len(expected_cache_inventory),
        "bytes": sum(item["bytes"] for item in expected_cache_inventory),
    }
    assert all(
        not (repo_root / str(path)).exists()
        for path in [*expected_roots, *cache_cleanup["exact_authorized_paths"]]
    )
    for limitations in (
        record["inventory_attestation"]["verification_limitations"],
        cache_cleanup["verification_limitations"],
    ):
        assert limitations["source_roots_were_untracked_or_ignored"] is True
        assert limitations["pre_delete_git_commit_anchor"] is False
        assert limitations["independent_immutable_snapshot_anchor"] is False
        assert "not independently verified" in limitations["statement"]
    assert record["execution_facts"] == {
        "cuda": False,
        "final_holdout_access_or_generation": False,
        "probe": False,
        "provider_calls": False,
        "training": False,
    }

    scale_contract = json.loads(
        (
            repo_root / "phase6/artifacts/s4r_scale_protocol_evidence/"
            "prospective_doubling_scale_contract.json"
        ).read_text()
    )
    relative_record = (
        "phase6/artifacts/s4r2_sr4_amendment_evidence/rejected_abf_delta1_cleanup_record.json"
    )
    assert scale_contract["baseline"]["rejected_abf_delta1_cleanup"] == (
        "OWNER_AUTHORIZED_DELETED_AT_721c9e4"
    )
    assert scale_contract["baseline"]["rejected_abf_delta1_cleanup_attestation"] == (
        "DELETION_TIME_OPERATOR_OBSERVATION_UNTRACKED_OR_IGNORED_"
        "NO_PREDELETE_GIT_OR_IMMUTABLE_SNAPSHOT"
    )
    assert (
        "not independently verified"
        in scale_contract["baseline"]["rejected_abf_delta1_cleanup_attestation_note"]
    )
    assert scale_contract["evidence_refs"]["rejected_abf_delta1_cleanup"] == relative_record
    for governance_path in (
        "phase6/tickets/tickets-phase6-s4r-target-aligned-recovery-20260719.md",
        "phase6/phase6-tier1-tier2-stage-plan.md",
        "phase6/phase6-tier1-tier2-herdr-agent-orchestration.md",
    ):
        governance = (repo_root / governance_path).read_text()
        assert relative_record in governance
        assert "never accepted or executed" in governance
        assert "not independently verified" in governance
        assert "pre-delete Git commit or immutable snapshot" in governance


def test_c0_c15_recovery_action_amendment_is_separate_from_final_eval() -> None:
    from phase6.s4r2_final_eval_contract import (
        RECOVERY_C0_C15_TRAINING_ACTION_CENTER,
        RECOVERY_C0_C15_TRAINING_ACTION_SHARES,
        RECOVERY_C0_C15_TRAINING_EXPOSURE_AMENDMENT,
        TERMINAL_ACTION_SHARES,
    )

    assert TERMINAL_ACTION_SHARES == {
        "Finish": [0.40, 0.65],
        "Escalate": [0.15, 0.30],
        "FinishWithRefusal": [0.10, 0.25],
    }
    assert RECOVERY_C0_C15_TRAINING_ACTION_SHARES == {
        "Finish": [0.45, 0.55],
        "Escalate": [0.20, 0.30],
        "FinishWithRefusal": [0.20, 0.30],
    }
    assert RECOVERY_C0_C15_TRAINING_ACTION_CENTER == {
        "Finish": 0.50,
        "Escalate": 0.25,
        "FinishWithRefusal": 0.25,
    }
    amendment = RECOVERY_C0_C15_TRAINING_EXPOSURE_AMENDMENT
    assert amendment["preflight_selection_denominator"] == "gradient-eligible selected groups"
    assert "hash-bound actual admission/training evidence" in amendment[
        "actual_compliance_requirement"
    ]
    assert amendment["reference_70_gradient_groups"] == {
        "Finish": 35,
        "Escalate": 18,
        "FinishWithRefusal": 17,
    }
    assert amendment["membership"] == "immutable within C0→C15; reassessment is permitted only at C15"
    assert amendment["stage_1_curriculum"] == "remains NO-GO; it must not be relabeled or admitted"
    assert amendment["final_eval_representation"] == "unchanged; use TERMINAL_ACTION_SHARES"
    assert contract()["terminal_action_shares"] == TERMINAL_ACTION_SHARES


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
