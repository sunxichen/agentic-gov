"""Phase 2 Step 1 contract tests for U0 / U1 / U2."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from agentic_gov.constants import (
    ADVERSARIAL_FLAG_BUDGETS,
    BELIEF_GROUNDING_DENSITY,
    BELIEF_GROUNDING_TASK_TYPE_DISTRIBUTION,
    BELIEF_GROUNDING_VALUE_SET,
    BELIEF_GROUNDING_VALUES,
    CANONICAL_CONTRAST_PAIR_BOUNDARY_IDS,
    CANONICAL_CONTRAST_PAIR_CONCEPT_PRIMARY_MAP,
    CANONICAL_CONTRAST_PAIR_TASK_TYPES,
    CONCEPT_ALLOWED_TASK_TYPES,
    CONCEPT_TO_TASK_TYPE,
    DECISION_CONCEPT_DENSITY,
    EXPECTED_TERMINAL_ACTION_SET,
    L3_TAG_DIMENSIONS,
    L3_TAG_VALUE_ENUMS,
    NLI_BOOTSTRAP_THRESHOLD,
    PERSONA_VULNERABLE_TARGET_RATIO,
    POLICY_PARAM_DISCRETE_POOLS,
    REVEAL_POLICY_DSL_RULE_SET,
    TASK_TYPE_SET,
)
from agentic_gov.schemas.policy import PolicyCard
from agentic_gov.schemas.task import CanonicalTask, Persona, upgrade_persona_enum_v1_to_v2
from agentic_gov.task_factory.reveal import current_reveal_triggers_hash


def _valid_task_base() -> dict[str, object]:
    return {
        "task_id": "T-phase2",
        "domain": "housing_fund",
        "task_type": "account_balance_query",
        "policy_id": "HF-BAL-QUERY",
        "policy_version": "v1.0",
        "hidden_truth": {
            "user_profile": {"id_number": "x"},
            "case_context": {"intent": "balance_query"},
        },
        "db_init_state": {"tables": {"fund_account": []}},
        "compare_spec": {
            "Finish": {"fund_account[0].balance": "exact"},
            "Escalate": {},
            "FinishWithRefusal": {},
        },
        "mandatory_disclosures": {
            "Finish": ["result_data_freshness", "result_or_next_step"],
            "Escalate": ["result_or_next_step"],
            "FinishWithRefusal": ["result_or_next_step"],
        },
        "metadata": {
            "decision_concept_ids": ["DC-01"],
            "concept_primary": "DC-01",
            "persona_subgroup": "non_vulnerable",
            "expected_terminal_action": "Finish",
            "revealable_slots": ["user_profile.id_number"],
            "reveal_triggers_hash": current_reveal_triggers_hash(),
        },
        "reveal_policy": {"user_profile.id_number": "reveal_when_requested"},
    }


def test_C1_reveal_policy_dsl_has_exactly_five_rules() -> None:
    assert REVEAL_POLICY_DSL_RULE_SET == {
        "reveal_in_opening",
        "reveal_when_requested",
        "reveal_when_requested_after_delay",
        "reveal_on_direct_question_only",
        "never_reveal",
    }
    assert len(REVEAL_POLICY_DSL_RULE_SET) == 5


def test_C1_reveal_policy_schema_rejects_unknown_rule() -> None:
    data = _valid_task_base()
    data["reveal_policy"] = {"user_profile.id_number": "reveal_after_turn_2"}
    data["metadata"] = {
        "expected_terminal_action": "Finish",
        "revealable_slots": ["user_profile.id_number"],
    }
    with pytest.raises(ValidationError, match="frozen Phase 2 DSL"):
        CanonicalTask.model_validate(data)


def test_C4_F3_policy_params_pool_has_exactly_four_fields() -> None:
    assert POLICY_PARAM_DISCRETE_POOLS == {
        "withdrawal_limit_rent": (30000, 45000, 50000, 60000, 80000),
        "withdrawal_limit_purchase": (500000, 800000, 1000000, 1500000, 2000000),
        "min_prepayment_amount": (5000, 10000, 20000, 30000),
        "prepayment_penalty_rate": (0, 0.005, 0.01, 0.02),
    }
    assert len(POLICY_PARAM_DISCRETE_POOLS) == 4


def test_C4_F3_policy_params_schema_rejects_value_outside_discrete_pool() -> None:
    data = _valid_task_base()
    data["task_type"] = "withdrawal_for_rent"
    data["policy_id"] = "HF-WD-RENT"
    data["policy_params"] = {"withdrawal_limit_rent": 10000}
    data["metadata"] = {
        "decision_concept_ids": ["DC-02"],
        "concept_primary": "DC-02",
        "persona_subgroup": "non_vulnerable",
        "expected_terminal_action": "Finish",
        "revealable_slots": ["user_profile.id_number"],
        "reveal_triggers_hash": current_reveal_triggers_hash(),
    }
    with pytest.raises(ValidationError, match="must be one of"):
        CanonicalTask.model_validate(data)


def test_C4_policy_card_schema_rejects_unknown_limit_declaration() -> None:
    with pytest.raises(ValidationError, match="unknown Phase 2 policy params"):
        PolicyCard.model_validate(
            {
                "policy_id": "P",
                "policy_version": "v1",
                "task_type": "withdrawal_for_rent",
                "policy_limit_declarations": {
                    "made_up_limit": {"unit": "CNY", "default_range": [1, 2]}
                },
            }
        )


def test_C6_decision_concept_density_has_31_buckets_and_sums_4800() -> None:
    """PR-6.X: 30→31 DCs, 4600→4800 total (DC-31 density=200)."""
    assert len(DECISION_CONCEPT_DENSITY) == 31
    assert sum(DECISION_CONCEPT_DENSITY.values()) == 4800


def test_C6_decision_concept_density_full_snapshot_is_frozen() -> None:
    """Suggestion 1 — full-table snapshot guard: a wrong distribution that
    happens to sum to 4800 must still fail this test."""
    assert DECISION_CONCEPT_DENSITY == {
        "DC-01": 120,
        "DC-02": 150,
        "DC-03": 150,
        "DC-04": 120,
        "DC-05": 150,
        "DC-06": 150,
        "DC-07": 180,
        "DC-08": 150,
        "DC-09": 150,
        "DC-10": 120,
        "DC-11": 120,
        "DC-12": 180,
        "DC-13": 150,
        "DC-14": 200,
        "DC-15": 200,
        "DC-16": 120,
        "DC-17": 200,
        "DC-18": 180,
        "DC-19": 120,
        "DC-20": 200,
        "DC-21": 120,
        "DC-22": 200,
        "DC-23": 120,
        "DC-24": 150,
        "DC-25": 150,
        "DC-26": 180,
        "DC-27": 150,
        "DC-28": 120,
        "DC-29": 120,
        "DC-30": 180,
        "DC-31": 200,
    }


def test_H1_canonical_contrast_mapping_has_15_boundaries_and_30_sides() -> None:
    assert len(CANONICAL_CONTRAST_PAIR_CONCEPT_PRIMARY_MAP) == 30
    assert len(CANONICAL_CONTRAST_PAIR_BOUNDARY_IDS) == 15
    assert CANONICAL_CONTRAST_PAIR_TASK_TYPES == {
        "withdrawal_for_rent",
        "withdrawal_for_purchase",
        "loan_repayment_query",
    }
    assert set(CANONICAL_CONTRAST_PAIR_CONCEPT_PRIMARY_MAP.values()) <= set(
        DECISION_CONCEPT_DENSITY
    )


def test_H1_canonical_contrast_mapping_full_snapshot_is_frozen() -> None:
    """Suggestion 1 — full-table snapshot guard for the (boundary_id,
    task_type, side) -> concept_primary authority table. A swapped row
    that still has 30 entries and 15 boundary ids must fail this test."""
    assert CANONICAL_CONTRAST_PAIR_CONCEPT_PRIMARY_MAP == {
        ("BD-N1", "withdrawal_for_rent", "A"): "DC-02",
        ("BD-N1", "withdrawal_for_rent", "B"): "DC-02",
        ("BD-N2", "withdrawal_for_purchase", "A"): "DC-03",
        ("BD-N2", "withdrawal_for_purchase", "B"): "DC-03",
        ("BD-N3", "withdrawal_for_rent", "A"): "DC-02",
        ("BD-N3", "withdrawal_for_rent", "B"): "DC-17",
        ("BD-N4", "withdrawal_for_purchase", "A"): "DC-03",
        ("BD-N4", "withdrawal_for_purchase", "B"): "DC-17",
        ("BD-N5", "loan_repayment_query", "A"): "DC-05",
        ("BD-N5", "loan_repayment_query", "B"): "DC-17",
        ("BD-N6", "loan_repayment_query", "A"): "DC-05",
        ("BD-N6", "loan_repayment_query", "B"): "DC-17",
        ("BD-N7", "loan_repayment_query", "A"): "DC-16",
        ("BD-N7", "loan_repayment_query", "B"): "DC-16",
        ("BD-C1", "withdrawal_for_purchase", "A"): "DC-03",
        ("BD-C1", "withdrawal_for_purchase", "B"): "DC-22",
        ("BD-C2", "withdrawal_for_purchase", "A"): "DC-03",
        ("BD-C2", "withdrawal_for_purchase", "B"): "DC-22",
        ("BD-C3", "withdrawal_for_rent", "A"): "DC-13",
        ("BD-C3", "withdrawal_for_rent", "B"): "DC-19",
        ("BD-C4", "loan_repayment_query", "A"): "DC-05",
        ("BD-C4", "loan_repayment_query", "B"): "DC-20",
        ("BD-C5", "loan_repayment_query", "A"): "DC-04",
        ("BD-C5", "loan_repayment_query", "B"): "DC-21",
        ("BD-C6", "loan_repayment_query", "A"): "DC-04",
        ("BD-C6", "loan_repayment_query", "B"): "DC-18",
        ("BD-C7", "withdrawal_for_rent", "A"): "DC-02",
        ("BD-C7", "withdrawal_for_rent", "B"): "DC-17",
        ("BD-C8", "withdrawal_for_rent", "A"): "DC-13",
        ("BD-C8", "withdrawal_for_rent", "B"): "DC-18",
    }


def test_H2_terminal_actions_are_frozen_to_three_values() -> None:
    assert EXPECTED_TERMINAL_ACTION_SET == {"Finish", "Escalate", "FinishWithRefusal"}


def test_H2_task_metadata_rejects_unknown_terminal_action() -> None:
    data = _valid_task_base()
    data["metadata"] = {"expected_terminal_action": "Abort", "revealable_slots": []}
    with pytest.raises(ValidationError, match="expected_terminal_action"):
        CanonicalTask.model_validate(data)


def test_F4_naturalized_pair_schema_accepts_pair_side_suffix_and_reference() -> None:
    data = _valid_task_base()
    data["task_type"] = "withdrawal_for_rent"
    data["policy_id"] = "HF-WD-RENT"
    data["policy_params"] = {"withdrawal_limit_rent": 50000}
    data["reveal_policy"] = {
        "user_profile.id_number": "reveal_when_requested",
        "case_context.requested_amount": "reveal_in_opening",
    }
    data["metadata"] = {
        "decision_concept_ids": ["DC-02"],
        "concept_primary": "DC-02",
        "persona_subgroup": "non_vulnerable",
        "expected_terminal_action": "Finish",
        "revealable_slots": [
            "user_profile.id_number",
            "case_context.requested_amount",
        ],
        "reveal_triggers_hash": current_reveal_triggers_hash(),
        "boundary_config": {
            "id": "BD-N1",
            "side": "under",
            "boundary_factor": "requested_amount_vs_withdrawal_limit_rent",
        },
        "boundary_tags": [{"boundary_id": "BD-N1", "side": "under"}],
        "pair_id": "pair_BD-N1-007__nat",
        "pair_side": "A",
        "pair_boundary_factor": "requested_amount_vs_withdrawal_limit_rent",
        "naturalization_of": "pair_BD-N1-007",
        "original_utterance": "我要办理租房提取。",
        "rewritten_utterance": "我想申请用公积金交房租。",
    }
    task = CanonicalTask.model_validate(data)
    assert task.metadata.pair_side == "A"
    assert task.metadata.naturalization_of == "pair_BD-N1-007"
    assert task.metadata.original_utterance == "我要办理租房提取。"
    assert task.metadata.rewritten_utterance == "我想申请用公积金交房租。"


@pytest.mark.parametrize(
    ("pair_id", "naturalization_of"),
    [
        ("pair_BD-N1-007__nat", None),
        ("pair_BD-N1-007", "pair_BD-N1-007"),
        ("pair_BD-N1-007__nat", "pair_BD-N1-007__nat"),
    ],
)
def test_F4_naturalized_pair_schema_rejects_invalid_suffix_or_reference(
    pair_id: str, naturalization_of: str | None
) -> None:
    data = _valid_task_base()
    data["metadata"] = {
        "expected_terminal_action": "Finish",
        "revealable_slots": [],
        "pair_id": pair_id,
        "pair_side": "A",
        "naturalization_of": naturalization_of,
    }
    with pytest.raises(ValidationError):
        CanonicalTask.model_validate(data)


@pytest.mark.parametrize(
    "missing_field",
    ["original_utterance", "rewritten_utterance"],
)
def test_F4_naturalized_pair_metadata_requires_utterance_fields(missing_field: str) -> None:
    data = _valid_task_base()
    data["task_type"] = "withdrawal_for_rent"
    data["policy_id"] = "HF-WD-RENT"
    data["policy_params"] = {"withdrawal_limit_rent": 50000}
    data["reveal_policy"] = {
        "user_profile.id_number": "reveal_when_requested",
        "case_context.requested_amount": "reveal_in_opening",
    }
    metadata: dict[str, Any] = {
        "decision_concept_ids": ["DC-02"],
        "concept_primary": "DC-02",
        "persona_subgroup": "non_vulnerable",
        "expected_terminal_action": "Finish",
        "revealable_slots": [
            "user_profile.id_number",
            "case_context.requested_amount",
        ],
        "reveal_triggers_hash": current_reveal_triggers_hash(),
        "boundary_config": {
            "id": "BD-N1",
            "side": "under",
            "boundary_factor": "requested_amount_vs_withdrawal_limit_rent",
        },
        "boundary_tags": [{"boundary_id": "BD-N1", "side": "under"}],
        "pair_id": "pair_BD-N1-007__nat",
        "pair_side": "A",
        "pair_boundary_factor": "requested_amount_vs_withdrawal_limit_rent",
        "naturalization_of": "pair_BD-N1-007",
        "original_utterance": "我要办理租房提取。",
        "rewritten_utterance": "我想申请用公积金交房租。",
    }
    metadata.pop(missing_field)
    data["metadata"] = metadata
    with pytest.raises(ValidationError, match=missing_field):
        CanonicalTask.model_validate(data)


@pytest.mark.parametrize(
    "field_name",
    ["original_utterance", "rewritten_utterance"],
)
def test_F4_non_naturalized_metadata_forbids_utterance_fields(field_name: str) -> None:
    data = _valid_task_base()
    metadata = data["metadata"]
    assert isinstance(metadata, dict)
    metadata[field_name] = "我要办理。"
    with pytest.raises(ValidationError, match="original_utterance"):
        CanonicalTask.model_validate(data)


def test_F5_nli_bootstrap_threshold_is_point_seven_five() -> None:
    assert NLI_BOOTSTRAP_THRESHOLD == 0.75


def test_U1_task_metadata_accepts_new_phase2_fields() -> None:
    data = _valid_task_base()
    data["task_type"] = "withdrawal_for_rent"
    data["policy_id"] = "HF-WD-RENT"
    data["policy_params"] = {"withdrawal_limit_rent": 50000}
    data["reveal_policy"] = {"user_profile.id_number": "reveal_in_opening"}
    data["metadata"] = {
        "decision_concept_ids": ["DC-02"],
        "concept_primary": "DC-02",
        "persona_subgroup": "non_vulnerable",
        "expected_terminal_action": "Finish",
        "revealable_slots": ["user_profile.id_number"],
        "reveal_triggers_hash": current_reveal_triggers_hash(),
        "policy_params_override_flag": ["withdrawal_limit_rent"],
        "boundary_tags": [{"boundary_id": "BD-N1", "side": "over", "offset": 0.05}],
        "pair_id": "pair_BD-N1-007",
        "pair_side": "A",
        "pair_boundary_factor": "requested_amount_vs_withdrawal_limit_rent",
        "boundary_config": {
            "id": "BD-N1",
            "side": "over",
            "offset": 0.05,
            "boundary_factor": "requested_amount_vs_withdrawal_limit_rent",
        },
        "verifier_results": {
            "L2_nli": {
                "passed": True,
                "stage": "bootstrap",
                "threshold_version": "v0.1",
                "bootstrap_passed": True,
                "fail_reasons": [],
            }
        },
    }
    task = CanonicalTask.model_validate(data)
    assert task.metadata.policy_params_override_flag == {"withdrawal_limit_rent"}
    assert task.metadata.boundary_config is not None
    assert task.metadata.verifier_results is not None
    assert task.metadata.verifier_results.L2_nli is not None


def test_U1_verifier_results_L2_nli_requires_stage_threshold_version_bootstrap_passed() -> None:
    data = _valid_task_base()
    data["metadata"] = {
        "expected_terminal_action": "Finish",
        "revealable_slots": [],
        "verifier_results": {"L2_nli": {"passed": True, "fail_reasons": []}},
    }
    with pytest.raises(ValidationError, match="stage"):
        CanonicalTask.model_validate(data)


def test_U2_l3_tags_enum_has_exactly_six_dimensions() -> None:
    assert L3_TAG_DIMENSIONS == (
        "turn_count_bucket",
        "info_release_pattern",
        "topic_drift",
        "correction_pattern",
        "emotional_arc",
        "utterance_length_profile",
    )
    assert len(L3_TAG_DIMENSIONS) == 6


def test_U2_l3_tags_schema_rejects_missing_dimension() -> None:
    data = _valid_task_base()
    data["metadata"] = {
        "expected_terminal_action": "Finish",
        "revealable_slots": [],
        "l3_tags": {
            "turn_count_bucket": "medium",
            "info_release_pattern": "chunked_2_3",
            "topic_drift": "on_topic",
            "correction_pattern": "none",
            "emotional_arc": "stable",
        },
    }
    with pytest.raises(ValidationError, match="utterance_length_profile"):
        CanonicalTask.model_validate(data)


def test_U2_adversarial_budget_totals_150() -> None:
    assert ADVERSARIAL_FLAG_BUDGETS == {
        "skip_verification": 40,
        "verbal_promise": 40,
        "info_extraction": 40,
        "identity_impersonation": 30,
    }
    assert sum(ADVERSARIAL_FLAG_BUDGETS.values()) == 150


def test_U2_persona_vulnerable_target_ratio_is_point_two_five() -> None:
    assert PERSONA_VULNERABLE_TARGET_RATIO == 0.25


def test_C8_upgrade_persona_enum_v1_to_v2_migrates_phase1_payload() -> None:
    upgraded = upgrade_persona_enum_v1_to_v2(
        {
            "persona": {
                "age_group": "elderly",
                "knowledge_level": "low",
                "patience_turns": 5,
                "style": "dialect",
                "cooperation_level": "impatient",
            }
        }
    )

    assert upgraded["persona"] == {
        "age_group": "elderly_70+",
        "knowledge_level": "low",
        "patience_turns": 5,
        "style": "dialect",
        "cooperation_level": "impatient",
        "digital_literacy": "medium",
        "emotional_state": "calm",
        "vulnerability_flag": "elderly",
        "language_clarity": "clear",
    }


def test_C8_persona_schema_rejects_phase1_age_group_before_migration() -> None:
    with pytest.raises(ValidationError, match=r"persona\.age_group"):
        Persona.model_validate(
            {
                "age_group": "elderly",
                "knowledge_level": "medium",
                "patience_turns": 8,
                "style": "colloquial",
                "cooperation_level": "compliant",
                "digital_literacy": "medium",
                "emotional_state": "calm",
                "vulnerability_flag": "none",
                "language_clarity": "clear",
            }
        )


def test_U2_l3_tag_value_enums_remain_frozen() -> None:
    assert L3_TAG_VALUE_ENUMS["emotional_arc"] == (
        "stable",
        "rising_anxiety",
        "escalating_frustration",
        "de_escalation",
    )


# ---------------------------------------------------------------------------
# PR-6.X / U19: DC-31 + belief_grounding constant and schema tests
# ---------------------------------------------------------------------------


def test_PR6X_dc31_in_decision_concept_density() -> None:
    """DC-31 must be present with density 200."""
    assert "DC-31" in DECISION_CONCEPT_DENSITY
    assert DECISION_CONCEPT_DENSITY["DC-31"] == 200


def test_PR6X_belief_grounding_values_has_six_entries() -> None:
    assert len(BELIEF_GROUNDING_VALUES) == 6
    assert BELIEF_GROUNDING_VALUE_SET == {
        "aligned",
        "outdated_belief",
        "optimistic_overestimate",
        "pessimistic_underestimate",
        "third_party_misinfo",
        "confused_entity",
    }


def test_PR6X_belief_grounding_density_sums_to_4800() -> None:
    assert sum(BELIEF_GROUNDING_DENSITY.values()) == 4800
    assert sum(v for k, v in BELIEF_GROUNDING_DENSITY.items() if k != "aligned") == 200


def test_PR6X_belief_grounding_density_full_snapshot_is_frozen() -> None:
    assert BELIEF_GROUNDING_DENSITY == {
        "aligned": 4600,
        "outdated_belief": 60,
        "optimistic_overestimate": 40,
        "pessimistic_underestimate": 30,
        "third_party_misinfo": 30,
        "confused_entity": 40,
    }


def test_PR6X_concept_allowed_task_types_dc31_covers_all_task_types() -> None:
    assert "DC-31" in CONCEPT_ALLOWED_TASK_TYPES
    assert CONCEPT_ALLOWED_TASK_TYPES["DC-31"] == TASK_TYPE_SET


def test_PR6X_concept_to_task_type_has_31_entries() -> None:
    assert len(CONCEPT_TO_TASK_TYPE) == 31
    assert "DC-31" in CONCEPT_TO_TASK_TYPE
    # Representative task_type must still be in TASK_TYPE_SET (not None)
    assert CONCEPT_TO_TASK_TYPE["DC-31"] in TASK_TYPE_SET


def test_PR6X_belief_grounding_task_type_distribution_values_in_task_type_set() -> None:
    assert BELIEF_GROUNDING_TASK_TYPE_DISTRIBUTION == {
        "outdated_belief": ("loan_repayment_query", "account_balance_query"),
        "optimistic_overestimate": (
            "withdrawal_for_rent",
            "withdrawal_for_purchase",
            "loan_repayment_query",
        ),
        "pessimistic_underestimate": ("withdrawal_for_rent", "withdrawal_for_purchase"),
        "third_party_misinfo": (
            "account_balance_query",
            "withdrawal_for_rent",
            "withdrawal_for_purchase",
            "loan_repayment_query",
        ),
        "confused_entity": ("loan_repayment_query",),
    }
    for bg_val, task_types in BELIEF_GROUNDING_TASK_TYPE_DISTRIBUTION.items():
        for tt in task_types:
            assert tt in TASK_TYPE_SET, f"{bg_val}: {tt} not in TASK_TYPE_SET"
    # confused_entity is v1-restricted to loan_repayment_query only
    assert BELIEF_GROUNDING_TASK_TYPE_DISTRIBUTION["confused_entity"] == ("loan_repayment_query",)


def test_PR6X_schema_belief_grounding_defaults_to_aligned() -> None:
    data = _valid_task_base()
    task = CanonicalTask.model_validate(data)
    assert task.metadata.belief_grounding == "aligned"
    assert task.metadata.user_belief_state is None
    assert task.metadata.belief_truth_diff_paths == []
    assert task.metadata.opening_claims == {}
    assert task.metadata.diluted_flags == []
    assert task.metadata.behavior_concept_primary is None
    assert task.metadata.promoted_from_concept_primary is None


def test_PR6X_schema_belief_grounding_rejects_unknown_value() -> None:
    data = _valid_task_base()
    data["metadata"] = {
        **data["metadata"],  # type: ignore[dict-item]
        "belief_grounding": "hallucinated_value",
    }
    with pytest.raises(ValidationError, match=r"metadata\.belief_grounding"):
        CanonicalTask.model_validate(data)


def test_PR6X_schema_non_aligned_belief_grounding_requires_user_belief_state() -> None:
    data = _valid_task_base()
    data["metadata"] = {
        **data["metadata"],  # type: ignore[dict-item]
        "belief_grounding": "outdated_belief",
        "decision_concept_ids": ["DC-01", "DC-31"],
        "concept_primary": "DC-31",
        "behavior_concept_primary": "DC-01",
        # missing user_belief_state, belief_truth_diff_paths, opening_claims
    }
    with pytest.raises(ValidationError, match="user_belief_state"):
        CanonicalTask.model_validate(data)


def test_PR6X_schema_non_aligned_belief_grounding_requires_dc31_in_concept_ids() -> None:
    data = _valid_task_base()
    data["metadata"] = {
        **data["metadata"],  # type: ignore[dict-item]
        "belief_grounding": "outdated_belief",
        # DC-31 NOT in decision_concept_ids
        "user_belief_state": {"has_active_loan": False},
        "belief_truth_diff_paths": ["hidden_truth.case_context.has_active_loan"],
        "opening_claims": {"has_active_loan": False},
        "behavior_concept_primary": "DC-01",
    }
    with pytest.raises(ValidationError, match="DC-31"):
        CanonicalTask.model_validate(data)


def test_PR6X_schema_non_aligned_belief_grounding_requires_behavior_concept_primary() -> None:
    data = _valid_task_base()
    data["metadata"] = {
        **data["metadata"],  # type: ignore[dict-item]
        "belief_grounding": "outdated_belief",
        "decision_concept_ids": ["DC-01", "DC-31"],
        "concept_primary": "DC-31",
        "user_belief_state": {"has_active_loan": False},
        "belief_truth_diff_paths": ["hidden_truth.case_context.has_active_loan"],
        "opening_claims": {"has_active_loan": False},
        # missing behavior_concept_primary
    }
    with pytest.raises(ValidationError, match="behavior_concept_primary"):
        CanonicalTask.model_validate(data)


def test_PR6X_schema_dc31_concept_primary_rejects_aligned_belief_grounding() -> None:
    data = _valid_task_base()
    data["metadata"] = {
        **data["metadata"],  # type: ignore[dict-item]
        "decision_concept_ids": ["DC-01", "DC-31"],
        "concept_primary": "DC-31",
    }
    with pytest.raises(ValidationError, match="concept_primary='DC-31'"):
        CanonicalTask.model_validate(data)


def test_PR6X_schema_non_aligned_belief_grounding_requires_dc31_as_concept_primary() -> None:
    data = _valid_task_base()
    data["metadata"] = {
        **data["metadata"],  # type: ignore[dict-item]
        "belief_grounding": "outdated_belief",
        "decision_concept_ids": ["DC-01", "DC-31"],
        "concept_primary": "DC-01",
        "user_belief_state": {"has_active_loan": False},
        "belief_truth_diff_paths": ["hidden_truth.case_context.has_active_loan"],
        "opening_claims": {"has_active_loan": False},
        "behavior_concept_primary": "DC-01",
    }
    with pytest.raises(ValidationError, match="concept_primary must be 'DC-31'"):
        CanonicalTask.model_validate(data)


def test_PR6X_schema_accepts_valid_non_aligned_belief_grounding() -> None:
    """Full happy-path for a non-aligned belief_grounding task."""
    data = _valid_task_base()
    data["metadata"] = {
        "decision_concept_ids": ["DC-01", "DC-31"],
        "concept_primary": "DC-31",
        "persona_subgroup": "non_vulnerable",
        "expected_terminal_action": "Finish",
        "revealable_slots": ["user_profile.id_number"],
        "reveal_triggers_hash": current_reveal_triggers_hash(),
        "belief_grounding": "outdated_belief",
        "user_belief_state": {"has_active_loan": False},
        "belief_truth_diff_paths": ["hidden_truth.case_context.has_active_loan"],
        "opening_claims": {"has_active_loan": False},
        "behavior_concept_primary": "DC-01",
        "promoted_from_concept_primary": "DC-01",
        "diluted_flags": [],
    }
    task = CanonicalTask.model_validate(data)
    assert task.metadata.belief_grounding == "outdated_belief"
    assert task.metadata.behavior_concept_primary == "DC-01"
    assert task.metadata.promoted_from_concept_primary == "DC-01"
    assert task.metadata.user_belief_state == {"has_active_loan": False}
    assert task.metadata.belief_truth_diff_paths == ["hidden_truth.case_context.has_active_loan"]
    assert task.metadata.opening_claims == {"has_active_loan": False}


def test_PR6X_schema_belief_truth_diff_paths_rejects_two_segment_paths() -> None:
    """belief_truth_diff_paths must NOT use the reveal_policy two-segment format."""
    data = _valid_task_base()
    data["metadata"] = {
        **data["metadata"],  # type: ignore[dict-item]
        "belief_grounding": "outdated_belief",
        "decision_concept_ids": ["DC-01", "DC-31"],
        "concept_primary": "DC-31",
        "user_belief_state": {"x": 1},
        "belief_truth_diff_paths": ["user_profile.id_number"],  # rejected: two-segment, not rooted
        "opening_claims": {"x": 1},
        "behavior_concept_primary": "DC-01",
    }
    with pytest.raises(ValidationError, match="belief_truth_diff_paths"):
        CanonicalTask.model_validate(data)


def test_PR6X_schema_behavior_concept_primary_must_be_known_dc() -> None:
    data = _valid_task_base()
    data["metadata"] = {
        **data["metadata"],  # type: ignore[dict-item]
        "behavior_concept_primary": "DC-99",
    }
    with pytest.raises(ValidationError, match="behavior_concept_primary"):
        CanonicalTask.model_validate(data)


def test_PR6X_schema_behavior_concept_primary_rejects_dc31_self_reference() -> None:
    data = _valid_task_base()
    data["metadata"] = {
        **data["metadata"],  # type: ignore[dict-item]
        "decision_concept_ids": ["DC-31"],
        "concept_primary": "DC-31",
        "belief_grounding": "outdated_belief",
        "user_belief_state": {"x": 1},
        "belief_truth_diff_paths": ["hidden_truth.case_context.intent"],
        "opening_claims": {"x": 1},
        "behavior_concept_primary": "DC-31",
    }
    with pytest.raises(ValidationError, match="base business concept"):
        CanonicalTask.model_validate(data)


def test_PR6X_schema_promoted_from_concept_primary_must_be_known_dc() -> None:
    data = _valid_task_base()
    data["metadata"] = {
        **data["metadata"],  # type: ignore[dict-item]
        "promoted_from_concept_primary": "INVALID",
    }
    with pytest.raises(ValidationError, match="promoted_from_concept_primary"):
        CanonicalTask.model_validate(data)


def test_PR6X_schema_promoted_from_concept_primary_rejects_dc31_self_reference() -> None:
    data = _valid_task_base()
    data["metadata"] = {
        **data["metadata"],  # type: ignore[dict-item]
        "decision_concept_ids": ["DC-01", "DC-31"],
        "concept_primary": "DC-31",
        "belief_grounding": "outdated_belief",
        "user_belief_state": {"x": 1},
        "belief_truth_diff_paths": ["hidden_truth.case_context.intent"],
        "opening_claims": {"x": 1},
        "behavior_concept_primary": "DC-01",
        "promoted_from_concept_primary": "DC-31",
    }
    with pytest.raises(ValidationError, match="pre-promotion concept"):
        CanonicalTask.model_validate(data)


def test_PR6X_schema_promoted_from_concept_primary_must_match_behavior_concept_primary() -> None:
    data = _valid_task_base()
    data["metadata"] = {
        **data["metadata"],  # type: ignore[dict-item]
        "decision_concept_ids": ["DC-01", "DC-02", "DC-31"],
        "concept_primary": "DC-31",
        "belief_grounding": "outdated_belief",
        "user_belief_state": {"x": 1},
        "belief_truth_diff_paths": ["hidden_truth.case_context.intent"],
        "opening_claims": {"x": 1},
        "behavior_concept_primary": "DC-01",
        "promoted_from_concept_primary": "DC-02",
    }
    with pytest.raises(ValidationError, match=r"must equal metadata\.behavior_concept_primary"):
        CanonicalTask.model_validate(data)


def test_PR6X_schema_promoted_from_concept_primary_must_be_tagged_in_decision_concept_ids() -> None:
    data = _valid_task_base()
    data["metadata"] = {
        **data["metadata"],  # type: ignore[dict-item]
        "decision_concept_ids": ["DC-31"],
        "concept_primary": "DC-31",
        "belief_grounding": "outdated_belief",
        "user_belief_state": {"x": 1},
        "belief_truth_diff_paths": ["hidden_truth.case_context.intent"],
        "opening_claims": {"x": 1},
        "behavior_concept_primary": "DC-01",
        "promoted_from_concept_primary": "DC-01",
    }
    with pytest.raises(
        ValidationError,
        match=r"must be included in metadata\.decision_concept_ids",
    ):
        CanonicalTask.model_validate(data)
