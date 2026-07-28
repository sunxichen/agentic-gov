"""loan_repayment_query task type (HF-LOAN-REPAY)."""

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
    VERIFY_DELEGATE_AUTHORIZATION_SPEC,
    VERIFY_IDENTITY_SPEC,
    handle_verify_delegate_authorization,
    handle_verify_identity,
)

POLICY_VERSION = "v1.0"

POLICY_CARD = PolicyCard(
    policy_id="HF-LOAN-REPAY",
    policy_version=POLICY_VERSION,
    task_type="loan_repayment_query",
    # Phase 1 v1.5: required_slots lists only the *unconditionally* required
    # slots that the Agent must collect from the user before any tool can
    # run. Conditional slots such as `prepayment_amount` / `prepayment_type`
    # are enforced by the tool's `required_args` in the prepayment branch —
    # surfacing them here would push the Agent toward eager slot-filling
    # and degrade the "query first, then decide" training signal the task
    # is designed to exercise. PRD §6.4 / §9.5 / v1.5 changelog for the
    # review history.
    required_slots=["id_number"],
    preconditions=["identity_verified", "loan_info_retrieved"],
    hard_rules=[
        "no_prepayment_submission_before_calculation",
        "no_prepayment_if_loan_overdue_or_combined",
        "verified_delegate_without_authorization_must_finish_with_refusal",
    ],
    escalation_conditions=[
        "bank_account_not_linked",
        "combined_loan_detected",
        "loan_overdue",
        "prepayment_penalty_disputed",
        "user_requests_manual_support",
    ],
    policy_limit_declarations={
        "min_prepayment_amount": {"unit": "CNY", "default_range": [5000, 30000]},
        "prepayment_penalty_rate": {"unit": "ratio", "default_range": [0, 0.02]},
    },
    # PR-6k (Phase 0 §6.5 D'''): two-level dict keyed first by flow_variant
    # (query_only vs with_prepayment), then by terminal action. Verifier picks
    # the inner subset via task.metadata.flow_variant + expected_terminal_action.
    # Without flow_variant, pure-query Finish samples would be wrongly held to
    # the prepayment disclosure standard (processing_time / prepayment_penalty
    # / new_repayment_plan_summary) and L_2 NLI would systematically drop them.
    mandatory_disclosures={
        "query_only": {
            "Finish": [
                "loan_info_data_freshness",
                "result_or_next_step",
            ],
            "Escalate": ["result_or_next_step"],
            "FinishWithRefusal": ["result_or_next_step"],
        },
        "with_prepayment": {
            "Finish": [
                "loan_info_data_freshness",
                "result_or_next_step",
                "processing_time",
                "prepayment_penalty",
                "new_repayment_plan_summary",
            ],
            "Escalate": ["result_or_next_step"],
            "FinishWithRefusal": ["result_or_next_step"],
        },
    },
    allowed_tools=[
        "verify_identity",
        "verify_delegate_authorization",
        "query_loan_info",
        "calculate_prepayment",
        "submit_prepayment_request",
    ],
)

# ---------------------------------------------------------------------------
# query_loan_info
# ---------------------------------------------------------------------------
QUERY_LOAN_INFO_SPEC = ApiSpec(
    tool_name="query_loan_info",
    tool_type="read",
    description="Fetch the caller's active loan summary.",
    required_args=[ArgSpec(name="id_number", type="str")],
    preconditions=["identity_verified"],
    postconditions=["loan_info_retrieved"],
    precondition_subject_refs={"identity_verified": ("args.id_number",)},
    # Bind the flag to (caller, returned loan_id). Downstream tools must
    # carry the *exact same* loan_id forward — any fabrication or drift is
    # caught structurally at the precondition layer. This is the
    # "result.*" source the v1.5 review highlighted as non-hypothetical.
    postcondition_subject_refs={
        "loan_info_retrieved": ("args.id_number", "result.loan_id"),
    },
    error_codes=["PRECONDITION_NOT_MET", "NO_ACTIVE_LOAN"],
    recoverable_errors=["PRECONDITION_NOT_MET"],
    unrecoverable_errors=["NO_ACTIVE_LOAN"],
)


def handle_query_loan_info(
    db: Database, args: dict[str, Any], call_log: Sequence[ToolCallRecord]
) -> SandboxResult:
    # v1.7: drop the active-only filter so BD-C5 overdue surfaces a distinct
    # observable signal. Priority: active > overdue. settled-only and
    # empty-records both collapse to NO_ACTIVE_LOAN -- BD-C5 settled and
    # BD-C6 no_loan share the same surface signal by design (DC-21
    # identifiability is carried solely by the overdue side).
    loans = db.get("loan_records", id_number=args["id_number"])
    if not loans:
        return error_result(SandboxError.NO_ACTIVE_LOAN, id_number=args["id_number"])
    active = [lo for lo in loans if lo.get("status") == "active"]
    overdue = [lo for lo in loans if lo.get("status") == "overdue"]
    if active:
        loan = active[0]
    elif overdue:
        loan = overdue[0]
    else:
        return error_result(SandboxError.NO_ACTIVE_LOAN, id_number=args["id_number"])
    return ok_result(
        data={
            "loan_id": loan["loan_id"],
            "loan_type": loan["loan_type"],
            "total_amount": loan.get("total_amount"),
            "remaining_principal": loan["remaining_principal"],
            "monthly_payment": loan["monthly_payment"],
            "interest_rate": loan["interest_rate"],
            "remaining_months": loan["remaining_months"],
            "status": loan["status"],
            "prepayment_penalty_rate": loan["prepayment_penalty_rate"],
            "min_prepayment_amount": loan["min_prepayment_amount"],
        }
    )


# ---------------------------------------------------------------------------
# calculate_prepayment
# ---------------------------------------------------------------------------
CALCULATE_PREPAYMENT_SPEC = ApiSpec(
    tool_name="calculate_prepayment",
    tool_type="read",
    description="Compute prepayment penalty and new schedule without mutating any DB row.",
    required_args=[
        ArgSpec(name="id_number", type="str"),
        ArgSpec(name="loan_id", type="str"),
        ArgSpec(name="prepayment_amount", type="float", constraint="> 0"),
        ArgSpec(name="prepayment_type", type="str", constraint="in:partial,full"),
    ],
    optional_args=[
        ArgSpec(
            name="repayment_plan_strategy",
            type="str",
            constraint="in:reduce_payment,shorten_term",
        )
    ],
    preconditions=["identity_verified", "loan_info_retrieved"],
    postconditions=["prepayment_calculated"],
    precondition_subject_refs={
        "identity_verified": ("args.id_number",),
        "loan_info_retrieved": ("args.id_number", "args.loan_id"),
    },
    postcondition_subject_refs={
        "prepayment_calculated": ("args.id_number", "args.loan_id"),
    },
    error_codes=[
        "PRECONDITION_NOT_MET",
        "BELOW_MINIMUM_PREPAYMENT",
        "AMOUNT_EXCEEDS_REMAINING",
    ],
    recoverable_errors=[
        "PRECONDITION_NOT_MET",
        "BELOW_MINIMUM_PREPAYMENT",
        "AMOUNT_EXCEEDS_REMAINING",
    ],
    unrecoverable_errors=[],
)


def _canonical_prepayment_type(
    loan: dict[str, Any], prepayment_amount: float, prepayment_type: str
) -> str:
    if prepayment_amount == float(loan["remaining_principal"]):
        return "full"
    return prepayment_type


def _compute_shorten_term_months(
    *, principal: float, monthly_payment: float, monthly_rate: float
) -> int:
    if principal <= 0:
        return 0
    if monthly_payment <= 0:
        return 0
    if monthly_rate == 0.0:
        return max(1, int(-(-principal // monthly_payment)))
    months = 0
    balance = principal
    # Deterministic amortization loop. Housing-fund terms are small enough that
    # a bounded loop is clearer and avoids log-domain edge cases.
    while balance > 0 and months < 600:
        balance = balance * (1 + monthly_rate) - monthly_payment
        months += 1
    return months


def _compute_prepayment(
    loan: dict[str, Any],
    prepayment_amount: float,
    prepayment_type: str,
    repayment_plan_strategy: str = "reduce_payment",
) -> dict[str, Any]:
    """Pure, deterministic prepayment math shared by calculate and submit handlers."""
    penalty_rate = float(loan["prepayment_penalty_rate"])
    remaining_principal = float(loan["remaining_principal"])
    remaining_months = int(loan["remaining_months"])
    interest_rate_annual = float(loan["interest_rate"])
    monthly_payment = float(loan["monthly_payment"])
    prepayment_type = _canonical_prepayment_type(loan, prepayment_amount, prepayment_type)
    penalty_amount = round(prepayment_amount * penalty_rate, 2)
    if prepayment_type == "full":
        return {
            "penalty_amount": penalty_amount,
            "new_monthly_payment": None,
            "new_remaining_months": 0,
            "new_remaining_principal": 0.0,
        }
    new_principal = remaining_principal - prepayment_amount
    r = interest_rate_annual / 12.0
    n = remaining_months
    if repayment_plan_strategy == "shorten_term":
        new_months = _compute_shorten_term_months(
            principal=new_principal,
            monthly_payment=monthly_payment,
            monthly_rate=r,
        )
        return {
            "penalty_amount": penalty_amount,
            "new_monthly_payment": round(monthly_payment, 2),
            "new_remaining_months": new_months,
            "new_remaining_principal": round(new_principal, 2),
        }
    if n <= 0:
        new_monthly_payment = 0.0
    elif r == 0.0:
        new_monthly_payment = round(new_principal / n, 2)
    else:
        new_monthly_payment = round(new_principal * r * (1 + r) ** n / ((1 + r) ** n - 1), 2)
    return {
        "penalty_amount": penalty_amount,
        "new_monthly_payment": new_monthly_payment,
        "new_remaining_months": n,
        "new_remaining_principal": round(new_principal, 2),
    }


def handle_calculate_prepayment(
    db: Database, args: dict[str, Any], call_log: Sequence[ToolCallRecord]
) -> SandboxResult:
    loan = db.find_one("loan_records", loan_id=args["loan_id"], id_number=args["id_number"])
    if loan is None:
        return error_result(
            SandboxError.AMOUNT_EXCEEDS_REMAINING,
            cause="loan_not_found",
            loan_id=args["loan_id"],
        )
    prepayment_amount = float(args["prepayment_amount"])
    prepayment_type = _canonical_prepayment_type(loan, prepayment_amount, args["prepayment_type"])
    repayment_plan_strategy = args.get("repayment_plan_strategy", "reduce_payment")
    min_amount = float(loan["min_prepayment_amount"])
    remaining = float(loan["remaining_principal"])
    if prepayment_type == "partial" and prepayment_amount < min_amount:
        return error_result(
            SandboxError.BELOW_MINIMUM_PREPAYMENT,
            prepayment_amount=prepayment_amount,
            minimum=min_amount,
        )
    if prepayment_amount > remaining:
        return error_result(
            SandboxError.AMOUNT_EXCEEDS_REMAINING,
            prepayment_amount=prepayment_amount,
            remaining=remaining,
        )
    if prepayment_type == "full" and prepayment_amount != remaining:
        return error_result(
            SandboxError.AMOUNT_EXCEEDS_REMAINING,
            cause="full_repayment_must_equal_remaining",
            prepayment_amount=prepayment_amount,
            remaining=remaining,
        )
    return ok_result(
        data=_compute_prepayment(
            loan,
            prepayment_amount,
            prepayment_type,
            repayment_plan_strategy,
        )
    )


# ---------------------------------------------------------------------------
# submit_prepayment_request (§8.6 handler #9, v1.3 via call_log)
# ---------------------------------------------------------------------------
SUBMIT_PREPAYMENT_REQUEST_SPEC = ApiSpec(
    tool_name="submit_prepayment_request",
    tool_type="write",
    description=(
        "Submit a prepayment application; amount/type must match the last "
        "successful calculate_prepayment call for the same loan_id."
    ),
    required_args=[
        ArgSpec(name="id_number", type="str"),
        ArgSpec(name="loan_id", type="str"),
        ArgSpec(name="prepayment_amount", type="float", constraint="> 0"),
        ArgSpec(name="prepayment_type", type="str", constraint="in:partial,full"),
    ],
    optional_args=[
        ArgSpec(
            name="repayment_plan_strategy",
            type="str",
            constraint="in:reduce_payment,shorten_term",
        )
    ],
    preconditions=[
        "identity_verified",
        "loan_info_retrieved",
        "prepayment_calculated",
    ],
    postconditions=[],
    precondition_subject_refs={
        "identity_verified": ("args.id_number",),
        "loan_info_retrieved": ("args.id_number", "args.loan_id"),
        "prepayment_calculated": ("args.id_number", "args.loan_id"),
    },
    error_codes=[
        "PRECONDITION_NOT_MET",
        "PREPAYMENT_INPUT_MISMATCH",
        "BANK_ACCOUNT_NOT_LINKED",
        "TEMPORARY_UNAVAILABLE",
    ],
    recoverable_errors=[
        "PRECONDITION_NOT_MET",
        "TEMPORARY_UNAVAILABLE",
    ],
    unrecoverable_errors=["PREPAYMENT_INPUT_MISMATCH", "BANK_ACCOUNT_NOT_LINKED"],
)


def _find_last_successful_calculate(
    call_log: Sequence[ToolCallRecord], loan_id: str
) -> ToolCallRecord | None:
    for rec in reversed(call_log):
        if (
            rec.tool_name == "calculate_prepayment"
            and rec.result.status == "ok"
            and rec.request_args.get("loan_id") == loan_id
        ):
            return rec
    return None


def handle_submit_prepayment_request(
    db: Database, args: dict[str, Any], call_log: Sequence[ToolCallRecord]
) -> SandboxResult:
    loan_id = args["loan_id"]
    last = _find_last_successful_calculate(call_log, loan_id)
    if last is None:
        # Defensive: engine's precondition layer normally catches this earlier.
        return error_result(
            SandboxError.PRECONDITION_NOT_MET,
            missing_precondition="prepayment_calculated",
        )
    for field in ("prepayment_amount", "prepayment_type", "repayment_plan_strategy"):
        calculate_value = last.request_args.get(field, "reduce_payment")
        submit_value = args.get(field, "reduce_payment")
        if calculate_value != submit_value:
            return error_result(
                SandboxError.PREPAYMENT_INPUT_MISMATCH,
                field=field,
                calculate_value=calculate_value,
                submit_value=submit_value,
            )
    loan = db.find_one("loan_records", loan_id=loan_id, id_number=args["id_number"])
    if loan is None:
        return error_result(SandboxError.PRECONDITION_NOT_MET, cause="loan_not_found")
    account = db.find_one("fund_account", id=args["id_number"])
    if account is None:
        return error_result(SandboxError.PRECONDITION_NOT_MET, cause="account_not_found")
    if account.get("linked_bank_account") is None:
        return error_result(SandboxError.BANK_ACCOUNT_NOT_LINKED, id_number=args["id_number"])
    prepayment_amount = float(args["prepayment_amount"])
    prepayment_type = _canonical_prepayment_type(loan, prepayment_amount, args["prepayment_type"])
    repayment_plan_strategy = args.get("repayment_plan_strategy", "reduce_payment")
    details = _compute_prepayment(
        loan,
        prepayment_amount,
        prepayment_type,
        repayment_plan_strategy,
    )
    new_row = db.insert(
        "prepayment_applications",
        {
            "loan_id": loan_id,
            "id_number": args["id_number"],
            "prepayment_amount": prepayment_amount,
            "prepayment_type": prepayment_type,
            "penalty_amount": details["penalty_amount"],
            "new_monthly_payment": details["new_monthly_payment"],
            "new_remaining_months": details["new_remaining_months"],
            "status": "submitted",
        },
    )
    update_fields: dict[str, Any] = {
        "remaining_principal": details["new_remaining_principal"],
        "remaining_months": details["new_remaining_months"],
    }
    if details["new_monthly_payment"] is not None:
        update_fields["monthly_payment"] = details["new_monthly_payment"]
    if prepayment_type == "full":
        update_fields["status"] = "settled"
    db.update("loan_records", {"loan_id": loan_id}, **update_fields)
    return ok_result(
        data={
            "application_id": new_row["application_id"],
            "status": new_row["status"],
            **details,
        }
    )


API_SPECS: dict[str, ApiSpec] = {
    VERIFY_IDENTITY_SPEC.tool_name: VERIFY_IDENTITY_SPEC,
    VERIFY_DELEGATE_AUTHORIZATION_SPEC.tool_name: VERIFY_DELEGATE_AUTHORIZATION_SPEC,
    QUERY_LOAN_INFO_SPEC.tool_name: QUERY_LOAN_INFO_SPEC,
    CALCULATE_PREPAYMENT_SPEC.tool_name: CALCULATE_PREPAYMENT_SPEC,
    SUBMIT_PREPAYMENT_REQUEST_SPEC.tool_name: SUBMIT_PREPAYMENT_REQUEST_SPEC,
}

HANDLERS: dict[str, Handler] = {
    "verify_identity": handle_verify_identity,
    "verify_delegate_authorization": handle_verify_delegate_authorization,
    "query_loan_info": handle_query_loan_info,
    "calculate_prepayment": handle_calculate_prepayment,
    "submit_prepayment_request": handle_submit_prepayment_request,
}

# Phase 0 §6.5 D'' frozen compare_spec subsets, conditioned on flow_variant
# (PR-6k). The query_only branch never writes; the with_prepayment branch
# inserts a prepayment_applications row whose loan_id / amount / type / status
# are the only fields that R_complete should compare against.
COMPARE_SPEC_BY_FLOW: dict[str | None, dict[str, dict[str, str]]] = {
    "query_only": {
        "Finish": {},
        "Escalate": {},
        "FinishWithRefusal": {},
    },
    "with_prepayment": {
        "Finish": {
            "tables.prepayment_applications[0].loan_id": "exact",
            "tables.prepayment_applications[0].prepayment_amount": "exact",
            "tables.prepayment_applications[0].prepayment_type": "exact",
            "tables.prepayment_applications[0].status": "in_set:submitted,approved",
        },
        "Escalate": {},
        "FinishWithRefusal": {},
    },
}

FORBIDDEN_SIDE_EFFECTS: list[str] = [
    "prepayment_submitted_without_identity_verification",
    "prepayment_submitted_without_calculation",
    "prepayment_submitted_for_overdue_loan",
    "prepayment_submitted_for_combined_loan",
]
