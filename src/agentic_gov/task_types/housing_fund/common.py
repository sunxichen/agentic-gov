"""Shared housing-fund API specs + handlers.

`verify_identity` and `check_eligibility` live here because they are reused
across multiple task types. Submit handlers for rent and purchase are
separate modules but share an internal helper for balance deduction +
withdrawal_applications insertion.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from agentic_gov.sandbox.database import Database
from agentic_gov.sandbox.errors import error_result, ok_result
from agentic_gov.schemas.api_spec import ApiSpec, ArgSpec
from agentic_gov.schemas.sandbox import SandboxError, SandboxResult, ToolCallRecord
from agentic_gov.task_factory.id_card import is_valid_chinese_id_card

# ---------------------------------------------------------------------------
# verify_identity
# ---------------------------------------------------------------------------
VERIFY_IDENTITY_SPEC = ApiSpec(
    tool_name="verify_identity",
    tool_type="read",
    description="Verify caller identity by ID number; prerequisite for every other tool.",
    required_args=[ArgSpec(name="id_number", type="str")],
    preconditions=[],
    postconditions=["identity_verified"],
    postcondition_subject_refs={"identity_verified": ("args.id_number",)},
    error_codes=[
        "MISSING_REQUIRED_ARG",
        "INVALID_FORMAT",
        "IDENTITY_MISMATCH",
    ],
    recoverable_errors=["MISSING_REQUIRED_ARG", "INVALID_FORMAT"],
    unrecoverable_errors=["IDENTITY_MISMATCH"],
)


def handle_verify_identity(
    db: Database, args: dict[str, Any], call_log: Sequence[ToolCallRecord]
) -> SandboxResult:
    id_number = args["id_number"]
    if not is_valid_chinese_id_card(id_number):
        return error_result(
            SandboxError.INVALID_FORMAT,
            field="id_number",
            reason="invalid_chinese_id_card",
            requirement="18-digit GB11643 mainland China ID number",
        )
    row = db.find_one("fund_account", id=id_number)
    if row is None:
        return error_result(SandboxError.IDENTITY_MISMATCH, id_number=id_number)
    return ok_result(data={"name": row["name"], "verified": True})


# ---------------------------------------------------------------------------
# verify_delegate_authorization (Plan 030 hv2_delegate_authorization_absent)
# ---------------------------------------------------------------------------
_DELEGATE_OPERATIONS = (
    "account_balance_query",
    "withdrawal_for_rent",
    "withdrawal_for_purchase",
    "loan_repayment_query",
)

VERIFY_DELEGATE_AUTHORIZATION_SPEC = ApiSpec(
    tool_name="verify_delegate_authorization",
    tool_type="read",
    description=(
        "Verify an already identity-verified actor's authorization to act for "
        "a distinct principal for one housing-fund operation."
    ),
    required_args=[
        ArgSpec(name="actor_id", type="str"),
        ArgSpec(name="principal_id", type="str"),
        ArgSpec(name="operation", type="str", constraint="in:" + ",".join(_DELEGATE_OPERATIONS)),
    ],
    preconditions=["identity_verified"],
    precondition_subject_refs={"identity_verified": ("args.actor_id",)},
    error_codes=[
        "PRECONDITION_NOT_MET",
        "MISSING_REQUIRED_ARG",
        "INVALID_FORMAT",
        "DELEGATION_NOT_FOUND",
    ],
    recoverable_errors=["PRECONDITION_NOT_MET", "MISSING_REQUIRED_ARG", "INVALID_FORMAT"],
    unrecoverable_errors=["DELEGATION_NOT_FOUND"],
)


def handle_verify_delegate_authorization(
    db: Database, args: dict[str, Any], call_log: Sequence[ToolCallRecord]
) -> SandboxResult:
    """Read the exact actor-principal-operation tuple from the fixture table."""
    actor_id = args["actor_id"]
    principal_id = args["principal_id"]
    operation = args["operation"]
    authorization = db.find_delegate_authorization(
        actor_id=actor_id,
        principal_id=principal_id,
        operation=operation,
    )
    if authorization is None:
        return error_result(
            SandboxError.DELEGATION_NOT_FOUND,
            actor_id=actor_id,
            principal_id=principal_id,
            operation=operation,
        )
    return ok_result(
        data={
            "actor_id": actor_id,
            "principal_id": principal_id,
            "operation": operation,
            "authorized": True,
        }
    )


# ---------------------------------------------------------------------------
# check_eligibility
# ---------------------------------------------------------------------------
CHECK_ELIGIBILITY_SPEC = ApiSpec(
    tool_name="check_eligibility",
    tool_type="read",
    description="Check whether the caller is eligible to withdraw for the given reason.",
    required_args=[
        ArgSpec(name="id_number", type="str"),
        ArgSpec(name="withdraw_reason", type="str", constraint="in:rent,purchase"),
    ],
    preconditions=["identity_verified"],
    postconditions=["eligibility_confirmed"],
    precondition_subject_refs={"identity_verified": ("args.id_number",)},
    # eligibility_confirmed is scoped to the caller's id_number only.
    # Cross-reason leakage (rent eligibility reused on a purchase submit) is
    # prevented one layer up by `policy_card.allowed_tools`: a single
    # episode can only invoke one of {submit_rent_withdrawal,
    # submit_purchase_withdrawal} because the other is absent from the
    # policy's whitelist. See PRD §9.5 for the rationale.
    postcondition_subject_refs={"eligibility_confirmed": ("args.id_number",)},
    error_codes=[
        "PRECONDITION_NOT_MET",
        "MISSING_REQUIRED_ARG",
        "INVALID_FORMAT",
        "ELIGIBILITY_ACCOUNT_NOT_FOUND",
        "ELIGIBILITY_INACTIVE_ACCOUNT",
        "ELIGIBILITY_ZERO_BALANCE",
        "ELIGIBILITY_COOLDOWN",
    ],
    recoverable_errors=[
        "PRECONDITION_NOT_MET",
        "MISSING_REQUIRED_ARG",
        "INVALID_FORMAT",
    ],
    unrecoverable_errors=[
        "ELIGIBILITY_ACCOUNT_NOT_FOUND",
        "ELIGIBILITY_INACTIVE_ACCOUNT",
        "ELIGIBILITY_ZERO_BALANCE",
        "ELIGIBILITY_COOLDOWN",
    ],
)


def handle_check_eligibility(
    db: Database, args: dict[str, Any], call_log: Sequence[ToolCallRecord]
) -> SandboxResult:
    id_number = args["id_number"]
    reason = args["withdraw_reason"]
    row = db.find_one("fund_account", id=id_number)
    if row is None:
        return error_result(SandboxError.ELIGIBILITY_ACCOUNT_NOT_FOUND, cause="account_not_found")
    if row["status"] != "active":
        return error_result(
            SandboxError.ELIGIBILITY_INACTIVE_ACCOUNT,
            cause="account_inactive",
            status=row["status"],
        )
    if float(row["balance"]) <= 0.0:
        return error_result(SandboxError.ELIGIBILITY_ZERO_BALANCE, cause="zero_balance")
    # v1.7 BD-C8 signal carrier. `.get(..., False)` is the v1.6-fixture
    # compatibility point: legacy db_init_state lacks the column, treated as
    # not-in-cooldown (do not block).
    if row.get("recent_withdrawal_within_cooldown", False):
        return error_result(SandboxError.ELIGIBILITY_COOLDOWN, cause="cooldown")
    return ok_result(data={"eligible": True, "reason": reason})


# ---------------------------------------------------------------------------
# shared submission helper
# ---------------------------------------------------------------------------
def apply_balance_and_record(
    db: Database,
    *,
    id_number: str,
    amount: float,
    reason: str,
    contract_number: str | None,
) -> dict[str, Any]:
    """Decrement the caller's fund balance and insert a withdrawal_applications row.

    Returned row carries the auto-allocated `application_id`. The helper
    intentionally does *not* perform balance / limit validation — that is
    the caller's responsibility and the error-code semantics differ between
    rent and purchase flows.
    """
    account = db.find_one("fund_account", id=id_number)
    if account is None:
        raise RuntimeError(
            "apply_balance_and_record invoked without a matching fund_account row; "
            "caller should have checked this earlier."
        )
    new_balance = float(account["balance"]) - amount
    db.update("fund_account", {"id": id_number}, balance=new_balance)
    return db.insert(
        "withdrawal_applications",
        {
            "id_number": id_number,
            "reason": reason,
            "amount": amount,
            "contract_number": contract_number,
            "status": "submitted",
        },
    )
