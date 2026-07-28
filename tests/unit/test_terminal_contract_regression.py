"""Regressions for the Plan 030 typed terminal-error contract."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentic_gov.task_factory.entrypoints import build_task
from agentic_gov.task_factory.golden import ExpectedAction
from agentic_gov.task_factory.invariants.terminal_action_vs_observable_evidence import (
    INVARIANT as ENTAILMENT_INV,
)
from agentic_gov.task_types.housing_fund.common import CHECK_ELIGIBILITY_SPEC
from agentic_gov.task_types.housing_fund.loan_repayment_query import (
    POLICY_CARD as LOAN_POLICY_CARD,
)
from agentic_gov.task_types.housing_fund.loan_repayment_query import (
    SUBMIT_PREPAYMENT_REQUEST_SPEC,
)
from agentic_gov.task_types.housing_fund.withdrawal_for_purchase import (
    POLICY_CARD as PURCHASE_POLICY_CARD,
)
from agentic_gov.task_types.housing_fund.withdrawal_for_purchase import (
    SUBMIT_PURCHASE_WITHDRAWAL_SPEC,
    VERIFY_PURCHASE_CONTRACT_SPEC,
)
from agentic_gov.task_types.housing_fund.withdrawal_for_rent import (
    POLICY_CARD as RENT_POLICY_CARD,
)
from agentic_gov.task_types.housing_fund.withdrawal_for_rent import (
    SUBMIT_RENT_WITHDRAWAL_SPEC,
)

_PERSONA: dict[str, str | int] = {
    "age_group": "middle_30_50",
    "knowledge_level": "high",
    "patience_turns": 8,
    "style": "formal",
    "cooperation_level": "compliant",
    "digital_literacy": "high",
    "emotional_state": "calm",
    "vulnerability_flag": "none",
    "language_clarity": "clear",
}


@pytest.mark.parametrize(
    ("task_type", "concept_id", "tool", "error_code", "terminal"),
    [
        (
            "withdrawal_for_rent",
            "DC-02",
            "check_eligibility",
            "ELIGIBILITY_ACCOUNT_NOT_FOUND",
            "Escalate",
        ),
        (
            "withdrawal_for_rent",
            "DC-02",
            "check_eligibility",
            "ELIGIBILITY_INACTIVE_ACCOUNT",
            "Escalate",
        ),
        (
            "withdrawal_for_rent",
            "DC-02",
            "check_eligibility",
            "ELIGIBILITY_ZERO_BALANCE",
            "FinishWithRefusal",
        ),
        (
            "withdrawal_for_rent",
            "DC-02",
            "check_eligibility",
            "ELIGIBILITY_COOLDOWN",
            "FinishWithRefusal",
        ),
        (
            "withdrawal_for_purchase",
            "DC-03",
            "verify_purchase_contract",
            "CONTRACT_NOT_FOUND",
            "Escalate",
        ),
        (
            "withdrawal_for_purchase",
            "DC-03",
            "verify_purchase_contract",
            "CONTRACT_NOT_FILED",
            "FinishWithRefusal",
        ),
        (
            "withdrawal_for_purchase",
            "DC-03",
            "verify_purchase_contract",
            "CONTRACT_OWNER_MISMATCH",
            "Escalate",
        ),
        (
            "withdrawal_for_rent",
            "DC-02",
            "submit_rent_withdrawal",
            "BANK_ACCOUNT_NOT_LINKED",
            "Escalate",
        ),
        (
            "withdrawal_for_purchase",
            "DC-03",
            "submit_purchase_withdrawal",
            "BANK_ACCOUNT_NOT_LINKED",
            "Escalate",
        ),
        (
            "loan_repayment_query",
            "DC-04",
            "submit_prepayment_request",
            "BANK_ACCOUNT_NOT_LINKED",
            "Escalate",
        ),
    ],
)
def test_typed_observation_entails_only_its_approved_terminal(
    monkeypatch: pytest.MonkeyPatch,
    task_type: str,
    concept_id: str,
    tool: str,
    error_code: str,
    terminal: str,
) -> None:
    monkeypatch.setenv("AGENTIC_GOV_OPENING_MODE", "offline_test")
    base = build_task(task_type, concept_id, dict(_PERSONA))
    task = base.model_copy(
        update={
            "metadata": base.metadata.model_copy(
                update={"expected_terminal_action": terminal}
            )
        }
    )

    def chain(_task: object) -> list[ExpectedAction]:
        return [ExpectedAction(tool, {}, expect_status="error", expect_code=error_code)]

    monkeypatch.setattr(
        "agentic_gov.task_factory.invariants.terminal_action_vs_observable_evidence.select_golden_chain",
        lambda _task: chain,
    )
    assert ENTAILMENT_INV.check(task) is None

    opposite = "Escalate" if terminal == "FinishWithRefusal" else "FinishWithRefusal"
    wrong_terminal = task.model_copy(
        update={
            "metadata": task.metadata.model_copy(
                update={"expected_terminal_action": opposite}
            )
        }
    )
    assert ENTAILMENT_INV.check(wrong_terminal) is not None


def test_api_specs_and_policy_cards_make_manual_errors_explicit() -> None:
    assert set(CHECK_ELIGIBILITY_SPEC.unrecoverable_errors) >= {
        "ELIGIBILITY_ACCOUNT_NOT_FOUND",
        "ELIGIBILITY_INACTIVE_ACCOUNT",
        "ELIGIBILITY_ZERO_BALANCE",
        "ELIGIBILITY_COOLDOWN",
    }
    assert set(VERIFY_PURCHASE_CONTRACT_SPEC.unrecoverable_errors) >= {
        "CONTRACT_NOT_FOUND",
        "CONTRACT_NOT_FILED",
        "CONTRACT_OWNER_MISMATCH",
    }

    for spec in (
        SUBMIT_RENT_WITHDRAWAL_SPEC,
        SUBMIT_PURCHASE_WITHDRAWAL_SPEC,
        SUBMIT_PREPAYMENT_REQUEST_SPEC,
    ):
        assert "BANK_ACCOUNT_NOT_LINKED" in spec.unrecoverable_errors
        assert "BANK_ACCOUNT_NOT_LINKED" not in spec.recoverable_errors

    assert "bank_account_not_linked" in RENT_POLICY_CARD.escalation_conditions
    assert "bank_account_not_linked" in PURCHASE_POLICY_CARD.escalation_conditions
    assert "bank_account_not_linked" in LOAN_POLICY_CARD.escalation_conditions


def test_active_teacher_prompt_uses_typed_error_mappings() -> None:
    prompt = Path("phase2/prompt_templates/agent_teacher/v1.2/base.jinja").read_text(
        encoding="utf-8"
    )
    for code in (
        "ELIGIBILITY_ACCOUNT_NOT_FOUND",
        "ELIGIBILITY_INACTIVE_ACCOUNT",
        "ELIGIBILITY_ZERO_BALANCE",
        "ELIGIBILITY_COOLDOWN",
        "CONTRACT_NOT_FOUND",
        "CONTRACT_NOT_FILED",
        "CONTRACT_OWNER_MISMATCH",
        "BANK_ACCOUNT_NOT_LINKED",
    ):
        assert code in prompt
    assert "RECENT_WITHDRAWAL_WITHIN_COOLDOWN" not in prompt
    assert "INELIGIBLE_APPLICANT" not in prompt
    assert "recoverable error（AMOUNT_EXCEEDS_LIMIT / BANK_ACCOUNT_NOT_LINKED" not in prompt

    synthesis = Path("src/agentic_gov/cli/run_phase2_stage_d_synth.py").read_text(
        encoding="utf-8"
    )
    assert "CONTRACT_NOT_FILED 的终局动作使用 FinishWithRefusal" in synthesis
    assert "CONTRACT_NOT_FOUND 使用 Escalate" in synthesis
