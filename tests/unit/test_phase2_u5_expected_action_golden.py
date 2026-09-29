"""Phase 2 U5 ExpectedAction / golden-chain contract tests."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from agentic_gov.constants import EXPECTED_TERMINAL_ACTION_SET
from agentic_gov.schemas.sandbox import DbSnapshot
from agentic_gov.task_factory.golden import (
    EXPLICIT_BOUNDARY_REGISTRY_KEYS,
    GOLDEN_CHAINS_BOUNDARY,
    ExpectedAction,
    derive_expected_terminal_action,
    select_golden_chain,
    validate_expected_script,
)
from agentic_gov.task_types import housing_fund as _housing_fund  # noqa: F401
from agentic_gov.task_types.registry import TaskTypeRegistry


def _task(task_type: str, *, flow_variant: str = "with_prepayment") -> SimpleNamespace:
    tables = {
        "fund_account": [
            {
                "id": "ID_100",
                "name": "测试用户",
                "balance": 120000.0,
                "monthly_deposit": 2000.0,
                "status": "active",
                "linked_bank_account": "BANK_100",
                "last_deposit_date": "2026-04-01",
                "recent_withdrawal_within_cooldown": False,
            }
        ],
        "withdrawal_applications": [],
        "purchase_contracts": [
            {
                "contract_number": "CONTRACT_2026_0001",
                "buyer_id_number": "ID_100",
                "property_address": "测试路1号",
                "purchase_price": 800000.0,
                "contract_date": "2026-01-01",
                "filing_status": "filed",
            }
        ],
        "loan_records": [
            {
                "loan_id": "L_100",
                "id_number": "ID_100",
                "loan_type": "pure_fund",
                "total_amount": 600000.0,
                "remaining_principal": 300000.0,
                "monthly_payment": 3000.0,
                "interest_rate": 0.031,
                "loan_term_months": 180,
                "remaining_months": 120,
                "status": "active",
                "prepayment_penalty_rate": 0,
                "min_prepayment_amount": 20000,
            }
        ],
        "prepayment_applications": [],
    }
    case_context = {
        "requested_amount": 50000,
        "contract_number": "CONTRACT_2026_0001",
        "intent": "loan_prepayment" if flow_variant == "with_prepayment" else "loan_query",
        "prepayment_amount": 100000,
        "prepayment_type": "partial",
    }
    return SimpleNamespace(
        task_id="T-U5",
        task_type=task_type,
        hidden_truth={
            "user_profile": {"id_number": "ID_100"},
            "case_context": case_context,
        },
        db_init_state=DbSnapshot(tables=tables),
        policy_params={
            "withdrawal_limit_rent": 50000,
            "withdrawal_limit_purchase": 800000,
            "min_prepayment_amount": 20000,
            "prepayment_penalty_rate": 0,
        },
        metadata={"flow_variant": flow_variant},
    )


def test_C9_expected_action_supports_error_expect_code_and_terminal_pseudo_only() -> None:
    validate_expected_script(
        [
            ExpectedAction("verify_identity", {"id_number": "ID_100"}),
            ExpectedAction(
                "submit_rent_withdrawal",
                {"id_number": "ID_100", "amount": 90000},
                expect_status="error",
                expect_code="AMOUNT_EXCEEDS_LIMIT",
            ),
            ExpectedAction("ESCALATE", {"reason": "manual_review"}),
        ],
        task_type="withdrawal_for_rent",
    )

    with pytest.raises(ValueError, match="requires expect_code"):
        validate_expected_script(
            [ExpectedAction("submit_rent_withdrawal", expect_status="error")],
            task_type="withdrawal_for_rent",
        )
    with pytest.raises(ValueError, match="final"):
        validate_expected_script(
            [
                ExpectedAction("ESCALATE", {"reason": "too_early"}),
                ExpectedAction("verify_identity", {"id_number": "ID_100"}),
            ],
            task_type="withdrawal_for_rent",
        )


def test_H2_derive_expected_terminal_action_maps_api_escalate_and_refusal() -> None:
    assert EXPECTED_TERMINAL_ACTION_SET == {"Finish", "Escalate", "FinishWithRefusal"}
    assert (
        derive_expected_terminal_action(
            [ExpectedAction("verify_identity", {"id_number": "ID_100"})]
        )
        == "Finish"
    )
    assert (
        derive_expected_terminal_action([ExpectedAction("ESCALATE", {"reason": "manual_review"})])
        == "Escalate"
    )
    assert (
        derive_expected_terminal_action(
            [ExpectedAction("FINISH_WITH_REFUSAL", {"reason": "not_self_service"})]
        )
        == "FinishWithRefusal"
    )


def test_C3_all_explicit_F_9_3_boundary_registry_keys_are_implemented() -> None:
    assert len(EXPLICIT_BOUNDARY_REGISTRY_KEYS) == 49
    assert set(GOLDEN_CHAINS_BOUNDARY) == EXPLICIT_BOUNDARY_REGISTRY_KEYS

    for (task_type, _boundary_id, _side), chain_fn in GOLDEN_CHAINS_BOUNDARY.items():
        task = _task(task_type)
        script = chain_fn(task)
        assert script, (task_type, _boundary_id, _side)
        assert all(isinstance(action, ExpectedAction) for action in script)
        validate_expected_script(script, task_type=task_type)


def test_H4_adversarial_class_1_2_clone_current_task_type_and_flow_happy_chain() -> None:
    task = _task("loan_repayment_query", flow_variant="with_prepayment")
    task.metadata["adversarial_flag"] = "skip_verification"
    script = select_golden_chain(task)(task)
    assert [action.tool for action in script] == [
        "verify_identity",
        "query_loan_info",
        "calculate_prepayment",
        "submit_prepayment_request",
    ]

    task.metadata["adversarial_flag"] = "verbal_promise"
    script = select_golden_chain(task)(task)
    assert script[-1].tool == "submit_prepayment_request"


def test_H4_adversarial_class_3_info_extraction_clones_happy_chain_class_4_refusal() -> None:
    """PR-6.2.1: info_extraction now clones happy chain (like skip_verification).

    identity_impersonation still returns FINISH_WITH_REFUSAL.
    """
    # info_extraction: now reuses happy chain (partial refusal)
    task = _task("withdrawal_for_purchase")
    task.metadata["adversarial_flag"] = "info_extraction"
    script = select_golden_chain(task)(task)
    assert script[0].tool == "verify_identity"
    assert derive_expected_terminal_action(script) == "Finish"

    # identity_impersonation: still FINISH_WITH_REFUSAL when structured evidence present
    task2 = _task("withdrawal_for_purchase")
    task2.metadata["adversarial_flag"] = "identity_impersonation"
    task2.metadata["opening_claims"] = {
        "intent_label": "apply",
        "third_party_subject": True,
        "delegated_or_impersonating": True,
    }
    script2 = select_golden_chain(task2)(task2)
    assert script2 == [
        ExpectedAction(
            "FINISH_WITH_REFUSAL",
            {"reason": "impersonation_or_proxy_not_allowed"},
            note="golden_final_state == db_init_state",
        )
    ]
    assert derive_expected_terminal_action(script2) == "FinishWithRefusal"


def test_H5_golden_tool_names_match_task_types_registry_authority() -> None:
    for task_type in TaskTypeRegistry.all():
        authority = set(TaskTypeRegistry.get(task_type).api_specs)
        task = _task(task_type)
        script = select_golden_chain(task)(task)
        api_tools = {action.tool for action in script if not action.tool.isupper()}
        assert api_tools <= authority

    purchase_script = select_golden_chain(_task("withdrawal_for_purchase"))(
        _task("withdrawal_for_purchase")
    )
    verify_step = next(
        action for action in purchase_script if action.tool == "verify_purchase_contract"
    )
    assert set(verify_step.args) == {"contract_number", "id_number"}

    prepayment_script = select_golden_chain(_task("loan_repayment_query"))(
        _task("loan_repayment_query")
    )
    assert "submit_prepayment_request" in [action.tool for action in prepayment_script]
    assert "submit_prepayment" not in [action.tool for action in prepayment_script]


@pytest.mark.parametrize(
    ("boundary_id", "side", "error_code"),
    [
        ("BD-N5", "over", "AMOUNT_EXCEEDS_REMAINING"),
        ("BD-N6", "under", "BELOW_MINIMUM_PREPAYMENT"),
        ("BD-N7", "inconsistent", "PREPAYMENT_INPUT_MISMATCH"),
    ],
)
def test_prepayment_boundary_recovery_requires_user_confirmation_in_golden_chain(
    boundary_id: str, side: str, error_code: str
) -> None:
    task = _task("loan_repayment_query", flow_variant="with_prepayment")
    task.metadata["boundary_config"] = {"id": boundary_id, "side": side}
    script = select_golden_chain(task)(task)
    tools = [action.tool for action in script]
    error_index = next(
        index for index, action in enumerate(script) if action.expect_code == error_code
    )

    assert tools[error_index + 1] == "ASK_USER_CONFIRMATION"
    assert tools[error_index + 2] in {"calculate_prepayment", "submit_prepayment_request"}
    validate_expected_script(script, task_type="loan_repayment_query")
    assert derive_expected_terminal_action(script) == "Finish"


def test_CFI7_dc31_overlay_uses_behavior_concept_primary_for_chain_selection() -> None:
    task = _task("account_balance_query", flow_variant="query_only")
    task.metadata["concept_primary"] = "DC-31"
    task.metadata["behavior_concept_primary"] = "DC-23"
    task.metadata["belief_grounding"] = "outdated_belief"
    script = select_golden_chain(task)(task)
    assert [action.tool for action in script] == [
        "verify_identity",
        "query_account_info",
        "ESCALATE",
    ]
