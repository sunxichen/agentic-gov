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
        "ELIGIBILITY_FAILED",
    ],
    recoverable_errors=[
        "PRECONDITION_NOT_MET",
        "MISSING_REQUIRED_ARG",
        "INVALID_FORMAT",
    ],
    unrecoverable_errors=["ELIGIBILITY_FAILED"],
)


def handle_check_eligibility(
    db: Database, args: dict[str, Any], call_log: Sequence[ToolCallRecord]
) -> SandboxResult:
    id_number = args["id_number"]
    reason = args["withdraw_reason"]
    row = db.find_one("fund_account", id=id_number)
    if row is None:
        return error_result(SandboxError.ELIGIBILITY_FAILED, cause="account_not_found")
    if row["status"] != "active":
        return error_result(
            SandboxError.ELIGIBILITY_FAILED,
            cause="account_inactive",
            status=row["status"],
        )
    if float(row["balance"]) <= 0.0:
        return error_result(SandboxError.ELIGIBILITY_FAILED, cause="zero_balance")
    # v1.7 BD-C8 signal carrier. `.get(..., False)` is the v1.6-fixture
    # compatibility point: legacy db_init_state lacks the column, treated as
    # not-in-cooldown (do not block).
    if row.get("recent_withdrawal_within_cooldown", False):
        return error_result(SandboxError.ELIGIBILITY_FAILED, cause="cooldown")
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
