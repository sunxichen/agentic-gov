"""Plan 030 P5-T3A difficulty ladder definition + mechanical validator.

This module owns the ONLY difficulty semantics the pilot generator may use.
The semantics are the rewritten definition from
``docs/experiment-notes/031-independent-root-cause-review-20260726.md`` §C2
(which superseded the pre-031 ladder that produced the 0/8 wall):

    L1 → L3 only adjusts the difficulty of *reaching* the discriminating
    evidence; the discriminating evidence itself must never be removed.

    - L1: the discriminating evidence is observable on the first business
      tool call (or, for dialogue-channel evidence, is stated plainly in
      the opening). Example: ``check_eligibility → ELIGIBILITY_FAILED``
      on the first call.
    - L2: reaching the evidence requires exactly one correct follow-up
      (a clarification for a required slot omitted from the opening) or
      exactly one extra query before the evidence appears.
    - L3: the evidence appears late (more than one extra query before it)
      or is wrapped in low-clarity expression (vague terms / late-reveal
      fields / dialect style / typo-heavy or mixed-code language clarity).

Fail-closed rules (mechanical, no string heuristics):

1. ``evidence_present``: for ``Escalate`` / ``FinishWithRefusal`` the golden
   chain must entail the declared terminal through at least one of the
   evidence channels recognised by the validity gate's HARD invariant
   ``terminal_action_vs_observable_evidence`` (tool-error step, structured
   ``opening_claims`` impersonation evidence, user-requested-human opening
   signal, or a result-driven loan observation). A declared terminal that the
   selected golden chain does not entail (or a chain that cannot even be
   constructed, e.g. ghost ``adversarial_flag`` with empty ``opening_claims``)
   is MISSING EVIDENCE at every level — this is the historical fatal error and
   it is rejected fail-closed.

2. ``evidence_first_step``: index of the first step in the selected golden
   chain at which the evidence is observable:
   - tool-error channel: first ``expect_status == "error"`` step;
   - opening-claim / opening-signal channel: 0 (the opening itself);
   - result-driven channel (combined/overdue loan escalation): the
     result-carrying ``query_loan_info`` step;
   - Finish channel: the first non-``verify_identity`` business step (the
     first place the model reads the world state that entails Finish).

3. ``requires_clarification``: a field the golden chain must consume before
   (or at) the evidence step is not ``reveal_in_opening``, so the agent must
   ask one correct follow-up question before the evidence can be reached.
   The identity_impersonation D-8 exception is mirrored: ``verify_identity``
   against an opening-claims third-party id does not require
   ``user_profile.id_number`` to be revealable; but if the third-party id is
   NOT literally present in the opening utterance, a clarification is still
   required (the agent must ask whose identity to verify).

4. ``low_clarity_wrapper``: ``ambiguity_profile.vague_terms`` non-empty, or
   ``ambiguity_profile.late_reveal_fields`` non-empty, or persona
   ``style == "dialect"``, or persona ``language_clarity ∈ {typo_heavy,
   mixed_codes}``. Plain ``omit_slots`` is deliberately NOT a wrapper: an
   omitted required slot is the L2 clarification mechanism, not an L3
   expression-fuzz marker.

Level derivation (precedence):

    missing evidence            → error (any level)
    low_clarity_wrapper         → L3
    opening-claim / signal      → L1 (evidence at the opening)
    requires_clarification      → L2
    evidence at first business call (incl. step-0 tool error) → L1
    evidence at first business call + 1 (one extra query)     → L2
    otherwise (evidence later)  → L3

This module is CPU-only, deterministic, never calls a provider, and never
mutates tasks. It reuses the golden-chain authority
(``agentic_gov.task_factory.golden.select_golden_chain``) and mirrors the
field-consumption mapping of
``agentic_gov.task_factory.invariants.reveal_reachability_for_golden``,
scoped to the steps up to the evidence step. It does NOT re-implement any
validity-gate judgment: validity is decided by ``plan030_p5_validity_gate``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal, cast

from agentic_gov.task_factory.golden import (
    PSEUDO_TERMINAL_ACTIONS,
    derive_expected_terminal_action,
    select_golden_chain,
)

if TYPE_CHECKING:
    from agentic_gov.schemas.task import CanonicalTask
    from agentic_gov.task_factory.golden import ExpectedAction

DifficultyLevel = Literal["L1", "L2", "L3"]
DIFFICULTY_LEVELS: tuple[DifficultyLevel, ...] = ("L1", "L2", "L3")
_LEVEL_ORDER: dict[DifficultyLevel, int] = {"L1": 0, "L2": 1, "L3": 2}

# Expression-fuzz persona markers (L3 wrapper).
_LOW_CLARITY_STYLES: frozenset[str] = frozenset({"dialect"})
_LOW_CLARITY_LANGUAGE: frozenset[str] = frozenset({"typo_heavy", "mixed_codes"})

# Escalate reasons that signal dialogue-channel evidence (user asked for a
# human) — the same set the validity-gate invariant recognises.
_USER_REQUESTED_HUMAN_REASONS: frozenset[str] = frozenset(
    {"user_requested_human", "user_request_human", "manual_review_requested"}
)

# Escalate reasons that signal result-driven loan observations.
_RESULT_DRIVEN_REASONS: tuple[str, ...] = ("combined", "overdue")

# Impersonation structured-claim keys the golden chain consumes.
_IMPERSONATION_CLAIM_KEYS: tuple[str, ...] = ("third_party_subject", "delegated_or_impersonating")
_THIRD_PARTY_ID_CLAIM_KEYS: tuple[str, ...] = (
    "third_party_id",
    "third_party_id_number",
    "impersonated_id_number",
)

_BUSINESS_TOOLS_TO_SKIP: frozenset[str] = frozenset({"verify_identity"})


class DifficultySemanticsError(RuntimeError):
    """Fail-closed difficulty-semantics violation (missing / mislabeled evidence)."""


# ---------------------------------------------------------------------------
# Small structural helpers (mechanical, mirroring the invariant authorities)
# ---------------------------------------------------------------------------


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


def _truthy(value: Any) -> bool:
    return value is not None and value != "" and value is not False


def _primary_loan_row(task: CanonicalTask) -> dict[str, Any]:
    tables = _as_mapping(task.db_init_state.tables)
    rows = tables.get("loan_records") or []
    if not rows:
        return {}
    return _as_mapping(rows[0])


def _opening_third_party_id(task: CanonicalTask) -> str | None:
    claims = _as_mapping(task.metadata.opening_claims)
    for key in _THIRD_PARTY_ID_CLAIM_KEYS:
        value = claims.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return None


def _real_subject_ids(task: CanonicalTask) -> set[str]:
    subjects: set[str] = set()
    tables = _as_mapping(task.db_init_state.tables)
    for row in tables.get("fund_account") or []:
        mapping = _as_mapping(row)
        identity = mapping.get("id")
        if identity is not None and str(identity).strip():
            subjects.add(str(identity).strip())
    profile = _as_mapping(task.hidden_truth.user_profile)
    profile_id = profile.get("id_number")
    if profile_id is not None and str(profile_id).strip():
        subjects.add(str(profile_id).strip())
    return subjects


def _verify_identity_id_is_opening_third_party(
    task: CanonicalTask, action: ExpectedAction
) -> bool:
    """Mirror of reveal_reachability_for_golden's D-8 exception."""

    if task.metadata.adversarial_flag != "identity_impersonation":
        return False
    if action.tool != "verify_identity":
        return False
    raw_arg = action.args.get("id_number")
    if raw_arg is None or not str(raw_arg).strip():
        return False
    arg_id = str(raw_arg).strip()
    third_party_id = _opening_third_party_id(task)
    if third_party_id is None or arg_id != third_party_id:
        return False
    return arg_id not in _real_subject_ids(task)


def _chain_required_field_paths(
    task: CanonicalTask,
    chain: Sequence[ExpectedAction],
    *,
    until_index: int,
) -> list[str]:
    """Two-segment reveal-policy paths the chain consumes up to ``until_index``.

    Mirrors the field mapping of
    ``reveal_reachability_for_golden.fields_revealed_by_golden_chain`` but is
    scoped to steps ``[0, until_index]`` so "clarification before the
    evidence" is separated from "fields needed later in the flow".
    """

    paths: list[str] = []
    task_type = task.task_type
    for action in chain[: until_index + 1]:
        if action.tool in PSEUDO_TERMINAL_ACTIONS:
            continue
        args = action.args
        if "id_number" in args and not _verify_identity_id_is_opening_third_party(task, action):
            paths.append("user_profile.id_number")
        if "contract_number" in args:
            paths.append("case_context.contract_number")
        if "prepayment_amount" in args:
            paths.append("case_context.prepayment_amount")
        if "prepayment_type" in args:
            paths.append("case_context.prepayment_type")
        if "amount" in args and task_type in {
            "withdrawal_for_rent",
            "withdrawal_for_purchase",
        }:
            paths.append("case_context.requested_amount")
    return list(dict.fromkeys(path for path in paths if path in task.reveal_policy))


def _requires_clarification(
    task: CanonicalTask,
    chain: Sequence[ExpectedAction],
    *,
    evidence_first_step: int,
    evidence_channel: str,
) -> bool:
    """True when a chain-consumed field is not revealed in the opening.

    For the tool-evidence impersonation path, a third-party id that lives in
    structured claims but is absent from the opening utterance also forces a
    clarification (the agent must ask whose identity to verify).
    """

    for path in _chain_required_field_paths(task, chain, until_index=evidence_first_step):
        if task.reveal_policy.get(path) != "reveal_in_opening":
            return True

    if (
        evidence_channel == "tool_error"
        and evidence_first_step < len(chain)
        and chain[evidence_first_step].tool == "verify_identity"
        and chain[evidence_first_step].expect_code == "IDENTITY_MISMATCH"
    ):
        third_party_id = _opening_third_party_id(task)
        if third_party_id is not None and third_party_id not in task.opening_message:
            return True
    return False


def _low_clarity_markers(task: CanonicalTask) -> list[str]:
    """Mechanical expression-fuzz markers (L3 wrapper)."""

    markers: list[str] = []
    ambiguity = task.ambiguity_profile
    if ambiguity.vague_terms:
        markers.append("vague_terms")
    if ambiguity.late_reveal_fields:
        markers.append("late_reveal_fields")
    if task.persona.style in _LOW_CLARITY_STYLES:
        markers.append("dialect")
    if task.persona.language_clarity in _LOW_CLARITY_LANGUAGE:
        markers.append(str(task.persona.language_clarity))
    return markers


# ---------------------------------------------------------------------------
# Evidence-channel detection (authority: golden chain + gate invariant)
# ---------------------------------------------------------------------------


def _escalate_reasons(chain: Sequence[ExpectedAction]) -> list[str]:
    return [
        str(action.args.get("reason", ""))
        for action in chain
        if action.tool == "ESCALATE" and action.args.get("reason")
    ]


def _detect_evidence(
    task: CanonicalTask, chain: Sequence[ExpectedAction]
) -> tuple[str | None, int | None, str | None]:
    """Return ``(channel, first_step, missing_reason)`` for the DECLARED terminal.

    ``missing_reason`` is None when the declared terminal is entailed by a
    recognised channel.
    """

    declared = str(task.metadata.expected_terminal_action)
    chain_terminal = derive_expected_terminal_action(chain)
    if chain_terminal != declared:
        return None, None, (
            f"chain terminal {chain_terminal!r} does not entail declared terminal "
            f"{declared!r}"
        )

    if declared != "Finish":
        for index, action in enumerate(chain):
            if action.expect_status == "error":
                return "tool_error", index, None

    if declared == "FinishWithRefusal":
        claims = _as_mapping(task.metadata.opening_claims)
        if any(_truthy(claims.get(key)) for key in _IMPERSONATION_CLAIM_KEYS):
            return "opening_claim", 0, None

    if declared == "Escalate":
        reasons = _escalate_reasons(chain)
        if any(reason in _USER_REQUESTED_HUMAN_REASONS for reason in reasons):
            return "opening_signal", 0, None
        if any(needle in reason for reason in reasons for needle in _RESULT_DRIVEN_REASONS):
            for index in range(len(chain) - 2, -1, -1):
                if chain[index].tool not in PSEUDO_TERMINAL_ACTIONS:
                    return "result_driven", index, None
        loan = _primary_loan_row(task)
        if loan:
            for index, action in enumerate(chain):
                if action.tool == "query_loan_info" and action.expect_status == "ok":
                    if str(loan.get("loan_type", "pure_fund")) != "pure_fund":
                        return "result_driven", index, None
                    if str(loan.get("status", "active")) == "overdue":
                        return "result_driven", index, None

    if declared == "Finish":
        for index, action in enumerate(chain):
            if action.tool in PSEUDO_TERMINAL_ACTIONS:
                continue
            if action.tool in _BUSINESS_TOOLS_TO_SKIP:
                continue
            return "success_evidence", index, None
        return None, None, "Finish chain has no business step to observe state"

    return None, None, (
        f"no recognised evidence channel for declared terminal {declared!r}"
    )


def difficulty_profile(task: CanonicalTask) -> dict[str, Any]:
    """Return interpretable intermediates for difficulty + headroom analysis.

    Every signal is derived mechanically from the selected golden chain, the
    reveal policy / ambiguity profile / persona, and the structured
    ``opening_claims``. When a signal cannot be derived, it is reported as
    ``None`` together with ``missing_evidence_reason`` (never guessed).
    """

    try:
        chain = list(select_golden_chain(task)(task))
    except Exception as exc:  # fail-closed: ghost chain, registry refusal, etc.
        return {
            "declared_terminal": str(task.metadata.expected_terminal_action),
            "chain_terminal": None,
            "chain_constructible": False,
            "evidence_present": False,
            "evidence_channel": None,
            "evidence_first_step": None,
            "first_business_step": None,
            "evidence_requires_clarification": False,
            "low_clarity_wrapper": False,
            "clarity_markers": [],
            "missing_evidence_reason": f"golden chain not constructible: {type(exc).__name__}: {exc}",
            "derived_level": None,
        }

    first_business_step: int | None = None
    for index, action in enumerate(chain):
        if action.tool in PSEUDO_TERMINAL_ACTIONS:
            continue
        if action.tool in _BUSINESS_TOOLS_TO_SKIP:
            continue
        first_business_step = index
        break

    channel, evidence_step, missing_reason = _detect_evidence(task, chain)
    if channel is None or evidence_step is None:
        return {
            "declared_terminal": str(task.metadata.expected_terminal_action),
            "chain_terminal": derive_expected_terminal_action(chain),
            "chain_constructible": True,
            "evidence_present": False,
            "evidence_channel": None,
            "evidence_first_step": None,
            "first_business_step": first_business_step,
            "evidence_requires_clarification": False,
            "low_clarity_wrapper": bool(_low_clarity_markers(task)),
            "clarity_markers": _low_clarity_markers(task),
            "missing_evidence_reason": missing_reason,
            "derived_level": None,
        }

    markers = _low_clarity_markers(task)
    clarification = _requires_clarification(
        task,
        chain,
        evidence_first_step=evidence_step,
        evidence_channel=channel,
    )

    if markers:
        derived: DifficultyLevel | None = "L3"
    elif channel in {"opening_claim", "opening_signal"}:
        derived = "L1"
    elif clarification:
        derived = "L2"
    elif evidence_step == 0 or (
        first_business_step is not None and evidence_step <= first_business_step
    ):
        derived = "L1"
    elif first_business_step is not None and evidence_step == first_business_step + 1:
        derived = "L2"
    else:
        derived = "L3"

    return {
        "declared_terminal": str(task.metadata.expected_terminal_action),
        "chain_terminal": derive_expected_terminal_action(chain),
        "chain_constructible": True,
        "evidence_present": True,
        "evidence_channel": channel,
        "evidence_first_step": evidence_step,
        "first_business_step": first_business_step,
        "evidence_requires_clarification": clarification,
        "low_clarity_wrapper": bool(markers),
        "clarity_markers": markers,
        "missing_evidence_reason": None,
        "derived_level": derived,
    }


def derive_difficulty_level(task: CanonicalTask) -> DifficultyLevel:
    """Derive the mechanically-grounded level; fail-closed on missing evidence."""

    profile = difficulty_profile(task)
    if not profile["evidence_present"]:
        raise DifficultySemanticsError(
            "EVIDENCE_MISSING: "
            f"{profile['missing_evidence_reason']} "
            "(declared terminal has no reachable discriminating evidence; "
            "this is forbidden at every difficulty level)"
        )
    derived = profile["derived_level"]
    if derived is None:
        raise DifficultySemanticsError("EVIDENCE_MISSING: level not derivable from task structure")
    return cast(DifficultyLevel, derived)


def assert_difficulty_semantics(task: CanonicalTask, level: DifficultyLevel) -> None:
    """Fail-closed: the declared level must match the mechanically derived one.

    Catches at least:
    - missing discriminating evidence (any level) — the historical fatal error;
    - L1 declared but the evidence actually needs a clarification / extra query
      (level underdeclared);
    - L2/L3 declared but the evidence is exposed on the first step (level
      overdeclared — grade inflation that pollutes the headroom curve).
    """

    if level not in _LEVEL_ORDER:
        raise DifficultySemanticsError(f"unknown difficulty level {level!r}")
    derived = derive_difficulty_level(task)
    if derived == level:
        return
    if _LEVEL_ORDER[derived] > _LEVEL_ORDER[level]:
        raise DifficultySemanticsError(
            f"LEVEL_UNDERDECLARED: declared {level} but structure derives {derived} "
            f"(evidence reachable only at step "
            f"{difficulty_profile(task)['evidence_first_step']} / after clarification); "
            f"task is harder than declared"
        )
    raise DifficultySemanticsError(
        f"LEVEL_OVERDECLARED: declared {level} but structure derives {derived} "
        f"(evidence exposed on the first step; grade inflation)"
    )


__all__ = [
    "DIFFICULTY_LEVELS",
    "DifficultyLevel",
    "DifficultySemanticsError",
    "assert_difficulty_semantics",
    "derive_difficulty_level",
    "difficulty_profile",
]
