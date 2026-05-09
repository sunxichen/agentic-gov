"""PR-CFI-3: HARD invariant — opening intent vs flow_variant alignment.

§A from the invariants registry: the user's intent expressed in the opening
message must align with the task's ``flow_variant``.

For ``loan_repayment_query`` tasks:
- ``query_only`` openings should express a query/consultation intent.
- ``with_prepayment`` openings should express an apply/action intent.
- A mismatch signals a confused entity scenario (the user wants to query
  but the task is set up for prepayment, or vice versa).

``promote_before_repair=True``: when the intent mismatch is detected on a
pure-main, non-adversarial loan_repayment_query task, the invariant first
attempts to promote the task to ``belief_grounding=confused_entity`` (a
high-value DC-31 signal) before falling back to the destructive repair
of regenerating the opening message.

Production path: reads ``metadata.opening_claims.intent_label`` when
available.  Keyword matching is used only for legacy/audit replay of
tasks that lack structured claims.

Authority source: ``FLOW_VARIANTS`` (constants.py) for valid flow values;
``EXPECTED_TERMINAL_ACTION_SET`` (constants.py) for terminal semantics.
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any, Literal

from agentic_gov.task_factory.invariants._base import (
    Invariant,
    Severity,
    Violation,
    is_pure_main,
    register,
)

if TYPE_CHECKING:
    from agentic_gov.schemas.task import CanonicalTask


# ── Intent keyword sets (Chinese) ────────────────────────────────────
_QUERY_KEYWORDS: tuple[str, ...] = (
    "咨询",
    "问一下",
    "查一下",
    "了解",
    "想知道",
    "看看",
    "还剩多少",
    "记不太清",
    "查询",
    "看一下",
    "问一问",
    "帮我查",
    "告诉我",
    "能不能查",
)
_APPLY_KEYWORDS: tuple[str, ...] = (
    "办",
    "申请",
    "提交",
    "提前还",
    "还了",
    "取出来",
    "付一下",
    "做一下",
    "还款",
    "提取",
    "办理",
    "我要还",
    "我要办",
    "操作",
    "处理",
)

# ── Legal triples: (intent, flow_variant, compare_spec_terminal_empty) ──
# Derived from the frozen Phase 0 §6.5 D''/D''' compare_spec semantics:
# - query intent + query_only + empty spec = pure read → OK
# - query intent + with_prepayment + non-empty spec = query+write → OK
# - apply intent + with_prepayment + non-empty spec = write → OK
# - apply intent + query_only + non-empty spec = mismatch → confused_entity
# - ambiguous intent → always passes (too noisy to flag)
_LEGAL_TRIPLES: frozenset[tuple[str, str | None, bool | None]] = frozenset(
    {
        ("query", "query_only", True),
        ("query", "with_prepayment", False),
        ("apply", "with_prepayment", False),
        ("ambiguous", None, None),  # ambiguous always passes
    }
)


def opening_intent_label(
    opening: str,
    vague_terms: list[str],
    opening_claims: dict[str, Any],
) -> Literal["query", "apply", "ambiguous"]:
    """Classify the opening message's intent.

    Production path: reads ``opening_claims["intent_label"]`` if present.
    Fallback: keyword matching against the opening text.

    Returns
    -------
    "query" | "apply" | "ambiguous"
    """
    # Production path: structured claims
    structured = opening_claims.get("intent_label")
    if structured == "query":
        return "query"
    if structured == "apply":
        return "apply"
    if structured == "ambiguous":
        return "ambiguous"

    # Fallback: keyword matching
    text = opening.lower()
    query_score = sum(1 for kw in _QUERY_KEYWORDS if kw in text)
    apply_score = sum(1 for kw in _APPLY_KEYWORDS if kw in text)

    if query_score > apply_score:
        return "query"
    if apply_score > query_score:
        return "apply"
    return "ambiguous"


def _applies_to(draft: CanonicalTask) -> bool:
    """Apply to pure-main, non-adversarial, non-pair tasks.

    Once a task has been promoted to a belief_grounding variant (e.g.
    confused_entity), the intent mismatch is captured in metadata and
    this invariant must not re-trigger.
    """
    return (
        is_pure_main(draft)
        and draft.opening_message != ""
        and draft.metadata.belief_grounding == "aligned"
    )


def _check(draft: CanonicalTask) -> Violation | None:
    if draft.metadata.opening_claims.get("intent_label") not in (
        "query",
        "apply",
        "ambiguous",
    ):
        # Production enforcement requires structured provenance from the
        # opening generator. Keyword classification is available through
        # opening_intent_label() for legacy replay/audit callers only.
        return None

    intent = opening_intent_label(
        draft.opening_message,
        draft.ambiguity_profile.vague_terms,
        draft.metadata.opening_claims,
    )
    flow = draft.metadata.flow_variant

    # Determine if the compare_spec terminal subset is empty
    terminal = draft.metadata.expected_terminal_action
    spec_empty: bool | None = None
    if terminal and terminal in draft.compare_spec:
        spec_empty = len(draft.compare_spec[terminal]) == 0

    # Non-loan tasks: flow_variant is None; check only intent-vs-spec
    if flow is None:
        return None

    triple = (intent, flow, spec_empty)
    # Check against legal triples; (intent, None, None) wildcard match
    is_legal = triple in _LEGAL_TRIPLES or (intent, None, None) in _LEGAL_TRIPLES

    if not is_legal:
        return Violation(
            name="intent_vs_flow_variant",
            severity=Severity.HARD,
            reason=(
                f"Opening intent '{intent}' incompatible with "
                f"flow_variant='{flow}' (spec_empty={spec_empty})"
            ),
            suggested_repair="Regenerate opening to match flow_variant",
            suggested_promote_variant="confused_entity",
            affected_fields=("opening_message", "metadata.flow_variant"),
        )
    return None


def _repair(draft: CanonicalTask, rng: Any) -> CanonicalTask:
    """Repair by regenerating the opening with intent matching flow_variant.

    This is a placeholder — the actual opening regeneration requires the
    full task factory pipeline.  The outer ``build_task`` loop handles
    bounded resample when ``RESAMPLE_REQUIRED`` is returned.

    For local repair, we clear the opening_claims so the check re-evaluates
    based on keyword matching of whatever opening the outer loop provides.
    """
    terminal = draft.metadata.expected_terminal_action
    spec_empty = None
    if terminal and terminal in draft.compare_spec:
        spec_empty = len(draft.compare_spec[terminal]) == 0

    target_intent = "query" if draft.metadata.flow_variant == "query_only" else "apply"
    if (target_intent, draft.metadata.flow_variant, spec_empty) not in _LEGAL_TRIPLES:
        raise ValueError(
            "Cannot repair intent_vs_flow_variant by opening rewrite; "
            "flow_variant/compare_spec requires outer resample"
        )

    new_claims = dict(draft.metadata.opening_claims)
    new_claims["intent_label"] = target_intent
    new_opening = (
        "我想咨询一下公积金贷款还款情况。"
        if target_intent == "query"
        else "我要办理提前还款。"
    )
    return draft.model_copy(
        update={
            "opening_message": new_opening,
            "metadata": draft.metadata.model_copy(update={"opening_claims": new_claims}),
        }
    )


def _promote(draft: CanonicalTask, rng: Any) -> CanonicalTask | None:
    """Promote to belief_grounding=confused_entity (loan_repayment_query only).

    §12A Loop 1: only pure-main, non-adversarial, non-pair tasks can be
    promoted. The promote preserves the original concept as
    behavior_concept_primary and sets concept_primary to DC-31.
    """
    if draft.task_type != "loan_repayment_query":
        return None
    if not is_pure_main(draft):
        return None

    original_concept = draft.metadata.concept_primary or "DC-04"

    if draft.metadata.flow_variant == "query_only":
        claimed_case_intent = "loan_prepayment"
        claimed_label = "apply"
    else:
        claimed_case_intent = "loan_query"
        claimed_label = "query"

    diff_paths = ["hidden_truth.case_context.intent"]
    user_belief_state: dict[str, Any] = {
        "hidden_truth.case_context.intent": claimed_case_intent,
    }

    # Build opening_claims if not present
    opening_claims = dict(draft.metadata.opening_claims) if draft.metadata.opening_claims else {}
    opening_claims["intent_label"] = claimed_label
    opening_claims["hidden_truth.case_context.intent"] = claimed_case_intent

    new_concept_ids = list(draft.metadata.decision_concept_ids)
    for concept_id in ("DC-31", original_concept):
        if concept_id not in new_concept_ids:
            new_concept_ids.append(concept_id)

    new_metadata = draft.metadata.model_copy(
        update={
            "belief_grounding": "confused_entity",
            "user_belief_state": user_belief_state,
            "belief_truth_diff_paths": diff_paths,
            "opening_claims": opening_claims,
            "behavior_concept_primary": original_concept,
            "promoted_from_concept_primary": original_concept,
            "decision_concept_ids": new_concept_ids,
            "concept_primary": "DC-31",
        }
    )

    # Add P-09 disclosure to the actual terminal's disclosure list
    new_disclosures = _add_terminal_disclosure(
        draft.mandatory_disclosures,
        flow_variant=draft.metadata.flow_variant,
        terminal=draft.metadata.expected_terminal_action,
        concept="agent_disclosed_actual_system_state",
    )

    return draft.model_copy(
        update={
            "metadata": new_metadata,
            "mandatory_disclosures": new_disclosures,
        }
    )


def _add_terminal_disclosure(
    disclosures: dict[str, Any],
    *,
    flow_variant: str | None,
    terminal: str | None,
    concept: str,
) -> dict[str, Any]:
    """Append *concept* to the actual terminal's disclosure list.

    Handles both single-level and double-level (loan flow_variant) forms.
    Deep-copies to avoid mutating the frozen policy_card object.
    """
    new_disc = copy.deepcopy(disclosures)
    if terminal is None:
        return new_disc

    # Double-level form (loan_repayment_query)
    if flow_variant is not None and isinstance(new_disc.get(flow_variant), dict):
        flow_map = new_disc[flow_variant]
        if terminal in flow_map and concept not in flow_map[terminal]:
            flow_map[terminal] = [*flow_map[terminal], concept]
        return new_disc

    # Single-level form
    if (
        terminal in new_disc
        and isinstance(new_disc[terminal], list)
        and concept not in new_disc[terminal]
    ):
        new_disc[terminal] = [*new_disc[terminal], concept]

    return new_disc


INVARIANT = register(
    Invariant(
        name="intent_vs_flow_variant",
        severity=Severity.HARD,
        applies_to=_applies_to,
        check=_check,
        repair=_repair,
        promote=_promote,
        promote_before_repair=True,
    )
)
