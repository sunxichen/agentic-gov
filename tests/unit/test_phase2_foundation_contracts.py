"""Phase 2 Step 1 contract tests for U0 / U1 / U2."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from agentic_gov.constants import (
    ADVERSARIAL_FLAG_BUDGETS,
    CANONICAL_CONTRAST_PAIR_BOUNDARY_IDS,
    CANONICAL_CONTRAST_PAIR_CONCEPT_PRIMARY_MAP,
    CANONICAL_CONTRAST_PAIR_TASK_TYPES,
    DECISION_CONCEPT_DENSITY,
    EXPECTED_TERMINAL_ACTION_SET,
    L3_TAG_DIMENSIONS,
    L3_TAG_VALUE_ENUMS,
    NLI_BOOTSTRAP_THRESHOLD,
    PERSONA_VULNERABLE_TARGET_RATIO,
    POLICY_PARAM_DISCRETE_POOLS,
    REVEAL_POLICY_DSL_RULE_SET,
)
from agentic_gov.schemas.policy import PolicyCard
from agentic_gov.schemas.task import CanonicalTask, Persona, upgrade_persona_enum_v1_to_v2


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
    data["policy_params"] = {"withdrawal_limit_rent": 10000}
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


def test_C6_decision_concept_density_has_30_buckets_and_sums_4600() -> None:
    assert len(DECISION_CONCEPT_DENSITY) == 30
    assert sum(DECISION_CONCEPT_DENSITY.values()) == 4600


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


def test_H2_terminal_actions_are_frozen_to_three_values() -> None:
    assert EXPECTED_TERMINAL_ACTION_SET == {"Finish", "Escalate", "FinishWithRefusal"}


def test_H2_task_metadata_rejects_unknown_terminal_action() -> None:
    data = _valid_task_base()
    data["metadata"] = {"expected_terminal_action": "Abort", "revealable_slots": []}
    with pytest.raises(ValidationError, match="expected_terminal_action"):
        CanonicalTask.model_validate(data)


def test_F4_naturalized_pair_schema_accepts_pair_side_suffix_and_reference() -> None:
    data = _valid_task_base()
    data["metadata"] = {
        "expected_terminal_action": "Finish",
        "revealable_slots": [],
        "pair_id": "pair_BD-N1-007__nat",
        "pair_side": "A",
        "naturalization_of": "pair_BD-N1-007",
    }
    task = CanonicalTask.model_validate(data)
    assert task.metadata.pair_side == "A"
    assert task.metadata.naturalization_of == "pair_BD-N1-007"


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


def test_F5_nli_bootstrap_threshold_is_point_seven_five() -> None:
    assert NLI_BOOTSTRAP_THRESHOLD == 0.75


def test_U1_task_metadata_accepts_new_phase2_fields() -> None:
    data = _valid_task_base()
    data["reveal_policy"] = {"user_profile.id_number": "reveal_in_opening"}
    data["metadata"] = {
        "expected_terminal_action": "Finish",
        "revealable_slots": ["user_profile.id_number"],
        "policy_params_override_flag": ["withdrawal_limit_rent"],
        "boundary_tags": [{"boundary_id": "BD-N1", "side": "over", "offset": 0.05}],
        "pair_id": "pair_BD-N1-007",
        "pair_side": "A",
        "boundary_config": {"id": "BD-N1", "side": "over", "offset": 0.05},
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
