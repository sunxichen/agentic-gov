"""Policy-card regression: Issue 4 of the v1.5 review.

HF-LOAN-REPAY previously listed `prepayment_amount` / `prepayment_type`
as required_slots. We reverted that to just `id_number` because those
two slots are conditional (only meaningful when the user has expressed
prepayment intent) and leaving them unconditional pushed the Agent
toward eager slot-filling rather than the desired "query first, then
decide" behaviour. The actual enforcement for prepayment flows now
lives in each tool's `required_args` plus the v1.3
`PREPAYMENT_INPUT_MISMATCH` cross-tool check. See PRD §6.4 + v1.5
changelog.
"""

from __future__ import annotations

from agentic_gov.task_types import TaskTypeRegistry


def test_hf_bal_query_required_slots():
    pc = TaskTypeRegistry.get("account_balance_query").policy_card
    assert pc.required_slots == ["id_number"]


def test_hf_wd_rent_required_slots_no_reason():
    """v1.1 removed withdraw_reason — the event is encoded by task_type."""
    pc = TaskTypeRegistry.get("withdrawal_for_rent").policy_card
    assert pc.required_slots == ["id_number", "requested_amount"]


def test_hf_wd_purchase_required_slots():
    pc = TaskTypeRegistry.get("withdrawal_for_purchase").policy_card
    assert pc.required_slots == ["id_number", "requested_amount", "contract_number"]


def test_hf_loan_repay_required_slots_only_id_number():
    """v1.5 Issue-4 regression: conditional prepayment slots stay OUT."""
    pc = TaskTypeRegistry.get("loan_repayment_query").policy_card
    assert pc.required_slots == ["id_number"]


def test_allowed_tools_are_event_scoped():
    """Sanity: a rent policy must not whitelist a purchase tool or vice versa."""
    rent = TaskTypeRegistry.get("withdrawal_for_rent").policy_card
    purchase = TaskTypeRegistry.get("withdrawal_for_purchase").policy_card
    assert "submit_purchase_withdrawal" not in rent.allowed_tools
    assert "submit_rent_withdrawal" not in purchase.allowed_tools
