"""Phase 2 U4 reveal-policy and opening generation contract tests."""

from __future__ import annotations

import hashlib

import pytest

from agentic_gov.constants import REVEAL_POLICY_DSL_RULE_SET
from agentic_gov.task_factory.reveal import (
    REVEAL_TRIGGERS_PATH,
    current_reveal_triggers_hash,
    derive_reveal_policy,
    facts_to_reveal,
    generate_opening_message,
    verify_opening_entities,
)


def _hidden_truth() -> dict[str, dict[str, object]]:
    return {
        "user_profile": {
            "id_number": "ID_001",
            "fund_balance": 50000,
            "account_status": "active",
            "recent_withdrawal_within_cooldown": True,
        },
        "case_context": {
            "requested_amount": 20000,
            "prepayment_type": "partial",
            "intent": "loan_prepayment",
        },
    }


def test_C1_derive_reveal_policy_only_emits_frozen_dsl_rules() -> None:
    reveal_policy, revealable_slots = derive_reveal_policy(
        task_type="loan_repayment_query",
        hidden_truth=_hidden_truth(),
        ambiguity_profile={
            "omit_slots": ["user_profile.id_number"],
            "late_reveal_fields": ["user_profile.id_number"],
        },
        policy_card={"required_slots": ["id_number", "requested_amount"]},
        case_context_schema={"revealable_branch_fields": ["prepayment_type"]},
        concept_id="DC-09",
    )

    assert set(reveal_policy.values()) <= REVEAL_POLICY_DSL_RULE_SET
    assert set(revealable_slots) == set(reveal_policy)


def test_C2_traversal_scope_uses_two_segment_paths_and_matching_sets() -> None:
    reveal_policy, revealable_slots = derive_reveal_policy(
        task_type="loan_repayment_query",
        hidden_truth=_hidden_truth(),
        ambiguity_profile={"omit_slots": [], "late_reveal_fields": []},
        policy_card={"required_slots": ["id_number", "requested_amount"]},
        case_context_schema={"revealable_branch_fields": ["prepayment_type"]},
        concept_id="DC-01",
    )

    assert set(reveal_policy) == {
        "user_profile.id_number",
        "case_context.requested_amount",
        "case_context.prepayment_type",
        "user_profile.fund_balance",
        "user_profile.account_status",
    }
    assert set(revealable_slots) == set(reveal_policy)
    assert all(len(path.split(".")) == 2 for path in revealable_slots)


def test_F1_reveal_triggers_hash_reads_authoritative_yaml_for_metadata() -> None:
    expected = "sha256:" + hashlib.sha256(REVEAL_TRIGGERS_PATH.read_bytes()).hexdigest()

    assert REVEAL_TRIGGERS_PATH.name == "phase2-reveal-triggers.yaml"
    assert REVEAL_TRIGGERS_PATH.parent.name == "research-proposal"
    assert current_reveal_triggers_hash() == expected


def test_M6_verify_opening_entities_requires_two_segment_fact_keys_and_hidden_truth() -> None:
    hidden_truth = _hidden_truth()
    reveal_policy = {
        "user_profile.id_number": "reveal_in_opening",
        "case_context.requested_amount": "reveal_in_opening",
        "case_context.prepayment_type": "reveal_on_direct_question_only",
    }
    opening_facts = facts_to_reveal(hidden_truth, reveal_policy)

    assert set(opening_facts) == {"user_profile.id_number", "case_context.requested_amount"}
    assert verify_opening_entities(
        opening="我身份证号是 ID_001，想取两万。",  # noqa: RUF001
        hidden_truth=hidden_truth,
        facts_to_reveal=opening_facts,
        ambiguity_profile={"omit_slots": ["case_context.prepayment_type"]},
    ).valid

    with pytest.raises(ValueError, match="two-segment"):
        verify_opening_entities(
            opening="ID_001",
            hidden_truth=hidden_truth,
            facts_to_reveal={"id_number": "ID_001"},
            ambiguity_profile={},
        )


def test_M6_generate_opening_message_preserves_reveal_in_opening_facts() -> None:
    hidden_truth = _hidden_truth()
    reveal_policy = {
        "user_profile.id_number": "reveal_in_opening",
        "case_context.requested_amount": "reveal_in_opening",
        "user_profile.fund_balance": "reveal_on_direct_question_only",
    }

    opening = generate_opening_message(
        task_type="withdrawal_for_rent",
        hidden_truth=hidden_truth,
        persona={},
        ambiguity_profile={"omit_slots": ["user_profile.fund_balance"]},
        reveal_policy=reveal_policy,
    )

    assert "ID_001" in opening
    assert "20000" in opening
    assert "想取 20000" in opening
    assert "50000" not in opening


def test_opening_rendering_consumes_loan_field_examples() -> None:
    hidden_truth = _hidden_truth()
    hidden_truth["case_context"]["prepayment_amount"] = 100000
    hidden_truth["case_context"]["prepayment_type"] = "partial"
    reveal_policy = {
        "case_context.prepayment_amount": "reveal_in_opening",
        "case_context.prepayment_type": "reveal_in_opening",
    }

    opening = generate_opening_message(
        task_type="loan_repayment_query",
        hidden_truth=hidden_truth,
        persona={},
        ambiguity_profile={"omit_slots": []},
        reveal_policy=reveal_policy,
    )

    assert "想还 10 万" in opening
    assert "部分还款" in opening
    assert "prepayment_amount" not in opening
    assert "partial" not in opening


def test_BD_C8_recent_withdrawal_within_cooldown_never_enters_reveal_policy() -> None:
    reveal_policy, revealable_slots = derive_reveal_policy(
        task_type="withdrawal_for_rent",
        hidden_truth=_hidden_truth(),
        ambiguity_profile={"omit_slots": [], "late_reveal_fields": []},
        policy_card={"required_slots": ["id_number"]},
        case_context_schema={"revealable_branch_fields": []},
        concept_id="DC-01",
    )

    assert "user_profile.recent_withdrawal_within_cooldown" not in reveal_policy
    assert "user_profile.recent_withdrawal_within_cooldown" not in revealable_slots
