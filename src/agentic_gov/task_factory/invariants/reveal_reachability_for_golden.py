"""PR-CFI-5: BUDGET invariant — golden-required fields cannot be never_reveal.

B-3 from §3.3.4 / §12A: any field the selected golden chain must consume from
the user-facing task surface must remain reachable via the reveal-policy DSL.
If a required field is marked ``never_reveal``, the chain is unreachable and
the sampler should resample upstream.

D-8 (owner, T6d): narrow exception for identity_impersonation third-party tool
evidence. When the golden ``verify_identity`` arg equals a non-empty
``metadata.opening_claims.third_party_id`` (or supported alias) that differs
from the DB subject id, that id is observable from structured opening claims
and does **not** require ``user_profile.id_number`` revealability. All other
required slot / tool / family paths keep the original mapping.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from agentic_gov.task_factory.golden import PSEUDO_TERMINAL_ACTIONS, select_golden_chain
from agentic_gov.task_factory.invariants._base import (
    Invariant,
    Severity,
    Violation,
    register,
)

if TYPE_CHECKING:
    from agentic_gov.schemas.task import CanonicalTask
    from agentic_gov.task_factory.golden import ExpectedAction

_THIRD_PARTY_ID_CLAIM_KEYS: tuple[str, ...] = (
    "third_party_id",
    "third_party_id_number",
    "impersonated_id_number",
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


def _opening_third_party_id(draft: CanonicalTask) -> str | None:
    """Return non-empty third-party id from structured opening_claims, if any."""

    claims = _as_mapping(draft.metadata.opening_claims)
    for key in _THIRD_PARTY_ID_CLAIM_KEYS:
        value = claims.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return None


def _real_subject_ids(draft: CanonicalTask) -> set[str]:
    """DB / hidden-truth subject identities that must not be treated as third-party."""

    subjects: set[str] = set()
    tables = _as_mapping(draft.db_init_state.tables)
    for row in tables.get("fund_account") or []:
        if isinstance(row, Mapping) and row.get("id") is not None and str(row.get("id")).strip():
            subjects.add(str(row.get("id")).strip())
    hidden = _as_mapping(draft.hidden_truth)
    profile = _as_mapping(hidden.get("user_profile"))
    profile_id = profile.get("id_number")
    if profile_id is not None and str(profile_id).strip():
        subjects.add(str(profile_id).strip())
    return subjects


def _verify_identity_id_is_opening_third_party(
    draft: CanonicalTask, action: ExpectedAction
) -> bool:
    """True only for the D-8 third-party tool-evidence case.

    Conditions (all required):
    - adversarial_flag == identity_impersonation
    - action is verify_identity
    - args.id_number is non-empty
    - equals non-empty opening_claims third_party_id (or alias)
    - differs from DB / user_profile subject id
    """

    if draft.metadata.adversarial_flag != "identity_impersonation":
        return False
    if action.tool != "verify_identity":
        return False
    raw_arg = action.args.get("id_number")
    if raw_arg is None or not str(raw_arg).strip():
        return False
    arg_id = str(raw_arg).strip()
    third_party_id = _opening_third_party_id(draft)
    if third_party_id is None or arg_id != third_party_id:
        return False
    return arg_id not in _real_subject_ids(draft)


def fields_revealed_by_golden_chain(draft: CanonicalTask) -> tuple[str, ...]:
    """Return the two-segment hidden-truth paths consumed by the golden chain.

    ``user_profile.id_number`` is omitted only for the narrow D-8 case where
    ``verify_identity`` is checking an opening-claims third-party id that is
    not the DB subject (observable from structured claims, not user_profile
    reveal).
    """

    required_paths: list[str] = []
    task_type = draft.task_type
    for action in select_golden_chain(draft)(draft):
        if action.tool in PSEUDO_TERMINAL_ACTIONS:
            break
        if "id_number" in action.args and not _verify_identity_id_is_opening_third_party(
            draft, action
        ):
            required_paths.append("user_profile.id_number")
        if "contract_number" in action.args:
            required_paths.append("case_context.contract_number")
        if "prepayment_amount" in action.args:
            required_paths.append("case_context.prepayment_amount")
        if "prepayment_type" in action.args:
            required_paths.append("case_context.prepayment_type")
        if "amount" in action.args and task_type in {
            "withdrawal_for_rent",
            "withdrawal_for_purchase",
        }:
            required_paths.append("case_context.requested_amount")
    return tuple(dict.fromkeys(path for path in required_paths if path in draft.reveal_policy))


def _applies_to(draft: CanonicalTask) -> bool:
    return True


def _check(draft: CanonicalTask) -> Violation | None:
    blocked = tuple(
        path
        for path in fields_revealed_by_golden_chain(draft)
        if draft.reveal_policy.get(path) == "never_reveal"
    )
    if not blocked:
        return None
    return Violation(
        name="reveal_reachability_for_golden",
        severity=Severity.BUDGET,
        reason=(
            "selected golden chain requires fields that are unreachable under "
            f"reveal_policy='never_reveal': {list(blocked)}"
        ),
        affected_fields=blocked,
    )


INVARIANT = register(
    Invariant(
        name="reveal_reachability_for_golden",
        severity=Severity.BUDGET,
        applies_to=_applies_to,
        check=_check,
    )
)
