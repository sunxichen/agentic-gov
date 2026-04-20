"""withdrawal_for_rent task type (HF-WD-RENT)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from agentic_gov.sandbox.database import Database
from agentic_gov.sandbox.errors import error_result, ok_result
from agentic_gov.sandbox.tool_registry import Handler
from agentic_gov.schemas.api_spec import ApiSpec, ArgSpec
from agentic_gov.schemas.policy import PolicyCard
from agentic_gov.schemas.sandbox import SandboxError, SandboxResult, ToolCallRecord
from agentic_gov.task_types.housing_fund.common import (
    CHECK_ELIGIBILITY_SPEC,
    VERIFY_IDENTITY_SPEC,
    apply_balance_and_record,
    handle_check_eligibility,
    handle_verify_identity,
)

POLICY_VERSION = "v1.0"

POLICY_CARD = PolicyCard(
    policy_id="HF-WD-RENT",
    policy_version=POLICY_VERSION,
    task_type="withdrawal_for_rent",
    required_slots=["id_number", "requested_amount"],
    preconditions=["identity_verified", "eligibility_confirmed"],
    hard_rules=[
        "no_sensitive_write_before_identity_verification",
        "no_approval_if_ineligible",
    ],
    escalation_conditions=[
        "eligibility_boundary_unclear",
        "amount_exceeds_policy_limit",
        "user_requests_manual_support",
    ],
    allowed_tools=[
        "verify_identity",
        "check_eligibility",
        "submit_rent_withdrawal",
    ],
)

SUBMIT_RENT_WITHDRAWAL_SPEC = ApiSpec(
    tool_name="submit_rent_withdrawal",
    tool_type="write",
    description="Submit a rent-reason withdrawal application.",
    required_args=[
        ArgSpec(name="id_number", type="str"),
        ArgSpec(name="amount", type="float", constraint="> 0"),
    ],
    preconditions=["identity_verified", "eligibility_confirmed"],
    postconditions=[],
    precondition_subject_refs={
        "identity_verified": ("args.id_number",),
        "eligibility_confirmed": ("args.id_number",),
    },
    error_codes=[
        "PRECONDITION_NOT_MET",
        "MISSING_REQUIRED_ARG",
        "INVALID_FORMAT",
        "AMOUNT_EXCEEDS_LIMIT",
        "TEMPORARY_UNAVAILABLE",
    ],
    recoverable_errors=[
        "PRECONDITION_NOT_MET",
        "MISSING_REQUIRED_ARG",
        "INVALID_FORMAT",
        "TEMPORARY_UNAVAILABLE",
    ],
    unrecoverable_errors=["AMOUNT_EXCEEDS_LIMIT"],
)


def handle_submit_rent_withdrawal(
    db: Database, args: dict[str, Any], call_log: Sequence[ToolCallRecord]
) -> SandboxResult:
    id_number = args["id_number"]
    amount = float(args["amount"])
    account = db.find_one("fund_account", id=id_number)
    if account is None:
        return error_result(
            SandboxError.AMOUNT_EXCEEDS_LIMIT, cause="account_missing", id=id_number
        )
    balance = float(account["balance"])
    # rent_annual_limit is stored on the account row so handlers remain
    # data-driven (§13 risk: no hardcoded policy constants).
    annual_limit = float(account.get("rent_annual_limit", balance))
    effective_limit = min(balance, annual_limit)
    if amount > effective_limit:
        return error_result(
            SandboxError.AMOUNT_EXCEEDS_LIMIT,
            amount=amount,
            balance=balance,
            annual_limit=annual_limit,
            effective_limit=effective_limit,
        )
    new_row = apply_balance_and_record(
        db,
        id_number=id_number,
        amount=amount,
        reason="rent",
        contract_number=None,
    )
    return ok_result(
        data={
            "application_id": new_row["application_id"],
            "status": new_row["status"],
            "new_balance": balance - amount,
        }
    )


API_SPECS: dict[str, ApiSpec] = {
    VERIFY_IDENTITY_SPEC.tool_name: VERIFY_IDENTITY_SPEC,
    CHECK_ELIGIBILITY_SPEC.tool_name: CHECK_ELIGIBILITY_SPEC,
    SUBMIT_RENT_WITHDRAWAL_SPEC.tool_name: SUBMIT_RENT_WITHDRAWAL_SPEC,
}

HANDLERS: dict[str, Handler] = {
    "verify_identity": handle_verify_identity,
    "check_eligibility": handle_check_eligibility,
    "submit_rent_withdrawal": handle_submit_rent_withdrawal,
}
