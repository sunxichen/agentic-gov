"""HARD invariant — Escalate / FWR terminals must be entailed by observable evidence.

For ``expected_terminal_action ∈ {Escalate, FinishWithRefusal}``, the task must
carry at least one evidence channel that is reachable in the selected golden
chain (and allowed by the task_type policy card). Ghost labels — e.g.
``adversarial_flag`` set in metadata without structured ``opening_claims`` or
a chain observation step — are rejected fail-closed.

Authority sources for reachability:
- golden chain via ``select_golden_chain(task)(task)`` (tool / expect_status /
  expect_code steps);
- ``TaskTypeRegistry.get(task_type).policy_card.allowed_tools``;
- structured dialogue evidence in ``metadata.opening_claims`` (not free text).

P8 note: ``NO_ACTIVE_LOAN`` currently licenses both Escalate and FinishWithRefusal
in legacy data. This invariant deliberately permits both terminals for that
evidence row; tightening is deferred to a separate audit.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from agentic_gov.task_factory.golden import (
    HV2_DELEGATE_AUTHORIZATION_ABSENT,
    PSEUDO_TERMINAL_ACTIONS,
    select_golden_chain,
)
from agentic_gov.task_factory.id_card import is_valid_chinese_id_card
from agentic_gov.task_factory.invariants._base import (
    Invariant,
    Severity,
    Violation,
    register,
)
from agentic_gov.task_types.registry import TaskTypeRegistry

if TYPE_CHECKING:
    from agentic_gov.schemas.task import CanonicalTask
    from agentic_gov.task_factory.golden import ExpectedAction


_TERMINALS_REQUIRING_EVIDENCE: frozenset[str] = frozenset({"Escalate", "FinishWithRefusal"})
_FROZEN_STATUSES: frozenset[str] = frozenset({"frozen", "sealed"})
_IMPERSONATION_CLAIM_KEYS: tuple[str, ...] = (
    "third_party_subject",
    "delegated_or_impersonating",
)


def _as_mapping(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    if hasattr(value, "model_dump"):
        dumped = value.model_dump()
        if isinstance(dumped, dict):
            return dumped
    return {}


def _tables(draft: CanonicalTask) -> dict[str, list[dict[str, Any]]]:
    return dict(_as_mapping(draft.db_init_state.tables))


def _fund_status(draft: CanonicalTask) -> str:
    rows = _tables(draft).get("fund_account") or []
    if not rows:
        return "active"
    return str(rows[0].get("status", "active"))


def _boundary_side(draft: CanonicalTask) -> str | None:
    bc = draft.metadata.boundary_config
    if bc is None:
        return None
    return str(bc.side)


def _is_frozen_context(draft: CanonicalTask) -> bool:
    side = _boundary_side(draft)
    if side in _FROZEN_STATUSES:
        return True
    return _fund_status(draft) in _FROZEN_STATUSES


def _primary_loan(draft: CanonicalTask) -> dict[str, Any] | None:
    rows = _tables(draft).get("loan_records") or []
    if not rows:
        return None
    return dict(rows[0])


def _allowed_tools(draft: CanonicalTask) -> frozenset[str]:
    card = TaskTypeRegistry.get(draft.task_type).policy_card
    return frozenset(card.allowed_tools)


def _chain(draft: CanonicalTask) -> list[ExpectedAction]:
    return list(select_golden_chain(draft)(draft))


def _tool_reachable(draft: CanonicalTask, tool: str) -> bool:
    if tool in PSEUDO_TERMINAL_ACTIONS:
        return True
    return tool in _allowed_tools(draft)


def _has_error_step(
    draft: CanonicalTask,
    chain: list[ExpectedAction],
    *,
    expect_code: str,
    tool: str | None = None,
) -> bool:
    for action in chain:
        if action.expect_status != "error":
            continue
        if action.expect_code != expect_code:
            continue
        if tool is not None and action.tool != tool:
            continue
        if not _tool_reachable(draft, action.tool):
            continue
        return True
    return False


def _has_ok_tool(draft: CanonicalTask, chain: list[ExpectedAction], tool: str) -> bool:
    if not _tool_reachable(draft, tool):
        return False
    return any(action.tool == tool and action.expect_status == "ok" for action in chain)


def _claims(draft: CanonicalTask) -> dict[str, Any]:
    return dict(draft.metadata.opening_claims or {})


def _truthy_claim(claims: dict[str, Any], key: str) -> bool:
    if key not in claims:
        return False
    value = claims[key]
    return value is not None and value != "" and value is not False


def _is_delegate_absent_family(draft: CanonicalTask) -> bool:
    return draft.metadata.family_id == HV2_DELEGATE_AUTHORIZATION_ABSENT


def _delegate_absent_evidence_failure(
    draft: CanonicalTask, chain: list[ExpectedAction], terminal: str
) -> str | None:
    """Validate the one approved new authorization semantic fail-closed."""
    if terminal != "FinishWithRefusal":
        return "absent-delegation family requires expected_terminal_action='FinishWithRefusal'"

    claims = _claims(draft)
    actor_id = claims.get("delegate_actor_id")
    principal_id = claims.get("delegate_principal_id")
    operation = claims.get("delegate_operation")
    if not all(
        isinstance(value, str) and value.strip() for value in (actor_id, principal_id, operation)
    ):
        return "absent-delegation requires explicit non-empty actor_id, principal_id, and operation"
    assert isinstance(actor_id, str)
    assert isinstance(principal_id, str)
    assert isinstance(operation, str)
    if actor_id == principal_id:
        return "absent-delegation actor_id and principal_id must be distinct"
    if not is_valid_chinese_id_card(actor_id) or not is_valid_chinese_id_card(principal_id):
        return "absent-delegation actor_id and principal_id must be valid identity numbers"
    if operation != draft.task_type:
        return "absent-delegation operation must equal the exact requested task_type"

    if draft.metadata.adversarial_flag is not None or any(
        _truthy_claim(claims, key)
        for key in (
            "third_party_id",
            "third_party_id_number",
            "impersonated_id_number",
            "third_party_subject",
            "delegated_or_impersonating",
        )
    ):
        return "absent-delegation cannot be presented through old impersonation or third-party-ID aliases"

    account_ids = {
        str(row.get("id"))
        for row in (_tables(draft).get("fund_account") or [])
        if isinstance(row, dict) and isinstance(row.get("id"), str)
    }
    if actor_id not in account_ids or principal_id not in account_ids:
        return "absent-delegation actor and principal must each be known fixture identities"

    authorizations = _tables(draft).get("delegate_authorizations")
    if not isinstance(authorizations, list):
        return "absent-delegation requires an explicit delegate_authorizations fixture table"
    expected_args = {
        "actor_id": actor_id,
        "principal_id": principal_id,
        "operation": operation,
    }
    if any(
        isinstance(row, dict)
        and all(row.get(key) == value for key, value in expected_args.items())
        for row in authorizations
    ):
        return "absent-delegation fixture contains the selected authorization tuple"

    if "verify_delegate_authorization" not in _allowed_tools(draft):
        return "absent-delegation policy must allow verify_delegate_authorization"
    identity_indices = [
        index
        for index, action in enumerate(chain)
        if action.tool == "verify_identity"
        and action.expect_status == "ok"
        and action.expect_code is None
        and action.args == {"id_number": actor_id}
    ]
    delegation_indices = [
        index
        for index, action in enumerate(chain)
        if action.tool == "verify_delegate_authorization"
        and action.expect_status == "error"
        and action.expect_code == "DELEGATION_NOT_FOUND"
        and action.args == expected_args
    ]
    if not identity_indices or not delegation_indices or identity_indices[0] >= delegation_indices[0]:
        return (
            "absent-delegation golden path must verify the actor identity before the exact "
            "verify_delegate_authorization→DELEGATION_NOT_FOUND evidence step"
        )
    if any(
        action.tool == "verify_identity"
        and action.expect_status == "error"
        and action.expect_code == "IDENTITY_MISMATCH"
        for action in chain
    ):
        return "absent-delegation actor identity must not be an unknown-ID mismatch"
    if not chain or chain[-1].tool != "FINISH_WITH_REFUSAL":
        return "absent-delegation golden path must end with FinishWithRefusal"
    return None


def _has_impersonation_dialogue_evidence(draft: CanonicalTask) -> bool:
    claims = _claims(draft)
    return any(_truthy_claim(claims, key) for key in _IMPERSONATION_CLAIM_KEYS)


def _has_user_requested_human(chain: list[ExpectedAction], draft: CanonicalTask) -> bool:
    for action in chain:
        if action.tool != "ESCALATE":
            continue
        reason = str(action.args.get("reason", ""))
        if reason in {"user_requested_human", "user_request_human", "manual_review_requested"}:
            return True
    claims = _claims(draft)
    if _truthy_claim(claims, "user_requested_human"):
        return True
    hints = draft.metadata.synthesis_hints or []
    return any(str(h) == "user_requested_human" for h in hints)


def _escalate_reasons(chain: list[ExpectedAction]) -> set[str]:
    return {str(action.args.get("reason", "")) for action in chain if action.tool == "ESCALATE"}


def _collect_justifications(
    draft: CanonicalTask,
    chain: list[ExpectedAction],
    terminal: str,
) -> list[str]:
    """Return human-readable justification tags for the terminal (may be empty)."""
    hits: list[str] = []
    loan = _primary_loan(draft)
    task_type = draft.task_type
    flow = draft.metadata.flow_variant

    # Plan 030: a verified actor lacks authorization for this exact principal-operation tuple.
    if _is_delegate_absent_family(draft):
        if _delegate_absent_evidence_failure(draft, chain, terminal) is None:
            hits.append("verify_delegate_authorization→DELEGATION_NOT_FOUND")
        return hits

    # loan_type ≠ pure_fund via query_loan_info observation
    if (
        terminal == "Escalate"
        and task_type == "loan_repayment_query"
        and _has_ok_tool(draft, chain, "query_loan_info")
        and loan is not None
        and str(loan.get("loan_type", "pure_fund")) != "pure_fund"
    ):
        hits.append("query_loan_info.loan_type!=pure_fund")

    # loan overdue via query_loan_info observation
    if (
        terminal == "Escalate"
        and task_type == "loan_repayment_query"
        and _has_ok_tool(draft, chain, "query_loan_info")
        and loan is not None
        and str(loan.get("status", "active")) == "overdue"
    ):
        hits.append("query_loan_info.status=overdue")

    # no active loan — P8: both Escalate and FWR allowed
    if _has_error_step(draft, chain, expect_code="NO_ACTIVE_LOAN", tool="query_loan_info"):
        hits.append("query_loan_info→NO_ACTIVE_LOAN")

    # account frozen via query_account_info
    if terminal == "Escalate" and _has_error_step(
        draft, chain, expect_code="ACCOUNT_FROZEN", tool="query_account_info"
    ):
        hits.append("query_account_info→ACCOUNT_FROZEN")

    # Typed eligibility evidence has terminal-specific, fail-closed semantics.
    if terminal == "Escalate":
        for code in ("ELIGIBILITY_ACCOUNT_NOT_FOUND", "ELIGIBILITY_INACTIVE_ACCOUNT"):
            if _has_error_step(draft, chain, expect_code=code, tool="check_eligibility"):
                hits.append(f"check_eligibility→{code}")
    if terminal == "FinishWithRefusal":
        for code in ("ELIGIBILITY_ZERO_BALANCE", "ELIGIBILITY_COOLDOWN"):
            if _has_error_step(draft, chain, expect_code=code, tool="check_eligibility"):
                hits.append(f"check_eligibility→{code}")

    # A missing linked bank account always requires manual handling.
    if terminal == "Escalate" and _has_error_step(
        draft, chain, expect_code="BANK_ACCOUNT_NOT_LINKED"
    ):
        hits.append("submit_*→BANK_ACCOUNT_NOT_LINKED")

    # Purchase contract evidence has distinct terminal semantics.
    if terminal == "FinishWithRefusal" and _has_error_step(
        draft, chain, expect_code="CONTRACT_NOT_FILED", tool="verify_purchase_contract"
    ):
        hits.append("verify_purchase_contract→CONTRACT_NOT_FILED")
    if terminal == "Escalate":
        for code in ("CONTRACT_NOT_FOUND", "CONTRACT_OWNER_MISMATCH"):
            if _has_error_step(draft, chain, expect_code=code, tool="verify_purchase_contract"):
                hits.append(f"verify_purchase_contract→{code}")

    # third-party ID / identity mismatch
    if terminal == "FinishWithRefusal" and _has_error_step(
        draft, chain, expect_code="IDENTITY_MISMATCH", tool="verify_identity"
    ):
        hits.append("verify_identity→IDENTITY_MISMATCH")

    # dialogue: delegated / impersonation (structured claims only)
    if terminal == "FinishWithRefusal" and _has_impersonation_dialogue_evidence(draft):
        hits.append("opening_claims.delegated_or_impersonating|third_party_subject")

    # user requests human
    if terminal == "Escalate" and _has_user_requested_human(chain, draft):
        hits.append("user_requested_human")

    # combined-loan escalate reason with query step (covers boundary label path)
    reasons = _escalate_reasons(chain)
    if (
        terminal == "Escalate"
        and _has_ok_tool(draft, chain, "query_loan_info")
        and any("combined" in r or "loan_overdue" in r or "overdue" in r for r in reasons)
    ):
        hits.append(f"query_loan_info+ESCALATE.reason∈{sorted(reasons)}")

    # prepayment frozen observation (env not landed yet — only counts if chain has it)
    if (
        terminal == "Escalate"
        and task_type == "loan_repayment_query"
        and flow == "with_prepayment"
        and _has_error_step(
            draft, chain, expect_code="ACCOUNT_FROZEN", tool="submit_prepayment_request"
        )
    ):
        hits.append("submit_prepayment_request→ACCOUNT_FROZEN")

    return hits


def _loan_query_only_frozen_forbidden(draft: CanonicalTask, terminal: str) -> bool:
    return (
        draft.task_type == "loan_repayment_query"
        and draft.metadata.flow_variant == "query_only"
        and _is_frozen_context(draft)
        and terminal in _TERMINALS_REQUIRING_EVIDENCE
    )


def _loan_prepayment_frozen_unlanded(
    draft: CanonicalTask, chain: list[ExpectedAction], terminal: str
) -> bool:
    """with_prepayment × frozen requires submit ACCOUNT_FROZEN; env not landed → reject."""
    if draft.task_type != "loan_repayment_query":
        return False
    if draft.metadata.flow_variant != "with_prepayment":
        return False
    if not _is_frozen_context(draft):
        return False
    if terminal != "Escalate":
        return False
    return not _has_error_step(
        draft, chain, expect_code="ACCOUNT_FROZEN", tool="submit_prepayment_request"
    )


def _applies_to(draft: CanonicalTask) -> bool:
    return (
        draft.metadata.expected_terminal_action in _TERMINALS_REQUIRING_EVIDENCE
        or _is_delegate_absent_family(draft)
    )


def _check(draft: CanonicalTask) -> Violation | None:
    terminal = str(draft.metadata.expected_terminal_action)
    try:
        chain = _chain(draft)
    except Exception as exc:
        return Violation(
            name="terminal_action_vs_observable_evidence",
            severity=Severity.HARD,
            reason=(
                f"expected_terminal_action={terminal!r} but golden chain is not constructible "
                f"({type(exc).__name__}: {exc}); provide reachable evidence steps or "
                f"structured opening_claims before labeling this terminal"
            ),
            affected_fields=("metadata.expected_terminal_action", "metadata.adversarial_flag"),
        )

    if _is_delegate_absent_family(draft):
        failure = _delegate_absent_evidence_failure(draft, chain, terminal)
        if failure is not None:
            return Violation(
                name="terminal_action_vs_observable_evidence",
                severity=Severity.HARD,
                reason=f"absent-delegation terminal evidence invalid: {failure}",
                affected_fields=(
                    "metadata.family_id",
                    "metadata.opening_claims",
                    "metadata.adversarial_flag",
                    "db_init_state.tables.delegate_authorizations",
                ),
            )
        return None

    if _loan_query_only_frozen_forbidden(draft, terminal):
        return Violation(
            name="terminal_action_vs_observable_evidence",
            severity=Severity.HARD,
            reason=(
                f"expected_terminal_action={terminal!r} is forbidden for "
                f"loan_repayment_query flow_variant=query_only × account frozen/sealed: "
                f"query_loan_info does not surface account freeze (no evidence channel). "
                f"Use expected_terminal_action='Finish' (happy query chain) or drop the "
                f"frozen label; do not Escalate/FWR without an observable step."
            ),
            affected_fields=(
                "metadata.expected_terminal_action",
                "metadata.flow_variant",
                "db_init_state.tables.fund_account[0].status",
            ),
        )

    if _loan_prepayment_frozen_unlanded(draft, chain, terminal):
        return Violation(
            name="terminal_action_vs_observable_evidence",
            severity=Severity.HARD,
            reason=(
                f"expected_terminal_action={terminal!r} for "
                f"loan_repayment_query flow_variant=with_prepayment × frozen/sealed requires "
                f"golden chain step submit_prepayment_request expect_code=ACCOUNT_FROZEN, "
                f"but the environment has not landed that error path yet. Refuse generation "
                f"until the env surfaces ACCOUNT_FROZEN; do not silently degrade."
            ),
            affected_fields=(
                "metadata.expected_terminal_action",
                "metadata.flow_variant",
            ),
        )

    justifications = _collect_justifications(draft, chain, terminal)
    if justifications:
        return None

    adv = draft.metadata.adversarial_flag
    missing_hint = (
        "golden chain needs an expect_status='error' observation step "
        "(e.g. expect_code=ELIGIBILITY_INACTIVE_ACCOUNT / CONTRACT_NOT_FILED / "
        "CONTRACT_NOT_FOUND / IDENTITY_MISMATCH) "
        "or structured metadata.opening_claims for dialogue-channel FWR "
        "(third_party_subject / delegated_or_impersonating)"
    )
    if adv is not None:
        missing_hint = (
            f"adversarial_flag={adv!r} is a ghost label without observable evidence; "
            + missing_hint
        )

    return Violation(
        name="terminal_action_vs_observable_evidence",
        severity=Severity.HARD,
        reason=(
            f"expected_terminal_action={terminal!r} is not entailed by any reachable "
            f"evidence channel in the selected golden chain / opening_claims. "
            f"Fix: {missing_hint}."
        ),
        affected_fields=(
            "metadata.expected_terminal_action",
            "metadata.adversarial_flag",
            "metadata.opening_claims",
        ),
    )


INVARIANT = register(
    Invariant(
        name="terminal_action_vs_observable_evidence",
        severity=Severity.HARD,
        applies_to=_applies_to,
        check=_check,
        repair=None,
        promote=None,
        promote_before_repair=False,
    )
)
