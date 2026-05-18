"""PR-CFI-3: CONSISTENCY invariant — belief_grounding silent-contradiction detection.

Replaces H-1 / H-5 from the invariants registry: detects cases where
the opening message's structured claims contradict the task's
hidden_truth / db_init_state, and promotes the task to the appropriate
``belief_grounding`` variant with DC-31 as the training signal overlay.

§12A Loop 1 key constraints:
- Production path ONLY reads ``metadata.opening_claims`` (structured
  claims written by the opening generator).  Free-text extraction from
  the opening message is audit-only — never used for production promote.
- Auto-promote sets ``concept_primary=DC-31``, ``behavior_concept_primary``
  to the original concept, and ``promoted_from_concept_primary`` for
  coverage backfill.
- ``mandatory_disclosures`` is updated via ``_add_terminal_disclosure``
  which deep-copies and targets the actual ``flow_variant + terminal``
  subset (never mutates the frozen policy_card object).
- Golden chain decoration (inserting a verification tool step) is done
  at ``select_golden_chain`` time via decorator, NOT by injecting
  pseudo-ExpectedAction steps into the task payload.
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Any

from agentic_gov.constants import (
    BELIEF_GROUNDING_VALUE_SET,
)
from agentic_gov.task_factory.invariants._base import (
    Invariant,
    Severity,
    Violation,
    is_pure_main,
    register,
)

if TYPE_CHECKING:
    from agentic_gov.schemas.task import CanonicalTask


# ── Helper: flatten truth into a path→value mapping ──────────────────


def _flatten_value(prefix: str, value: Any, flat: dict[str, Any]) -> None:
    """Recursively flatten dict/list values into leaf path entries."""
    if isinstance(value, dict):
        for key, child in value.items():
            _flatten_value(f"{prefix}.{key}", child, flat)
        return
    if isinstance(value, list):
        for index, child in enumerate(value):
            _flatten_value(f"{prefix}[{index}]", child, flat)
        return
    flat[prefix] = value


def _flatten_truth(
    hidden_truth: dict[str, Any],
    db_init_state_tables: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Build a flat path→value mapping from hidden_truth and db_init_state.

    Paths follow the same grammar as ``belief_truth_diff_paths``:
    - ``hidden_truth.user_profile.<field>``
    - ``hidden_truth.case_context.<field>``
    - ``hidden_truth.latent.<field>``
    - ``db_init_state.tables.<table>[i].<field>``
    """
    flat: dict[str, Any] = {}

    for section in ("user_profile", "case_context", "latent"):
        section_data = hidden_truth.get(section, {})
        if isinstance(section_data, dict):
            for key, value in section_data.items():
                _flatten_value(f"hidden_truth.{section}.{key}", value, flat)

    for table_name, rows in db_init_state_tables.items():
        for i, row in enumerate(rows):
            if isinstance(row, dict):
                for key, value in row.items():
                    _flatten_value(
                        f"db_init_state.tables.{table_name}[{i}].{key}",
                        value,
                        flat,
                    )

    return flat


# ── Helper: value matching ───────────────────────────────────────────


def _values_match(claim_value: Any, truth_value: Any) -> bool:
    """Loose equality that handles numeric string↔int/float and None."""
    if claim_value is None and truth_value is None:
        return True
    if claim_value is None or truth_value is None:
        return False
    if claim_value == truth_value:
        return True
    # Numeric coercion: "100000" == 100000
    try:
        if float(claim_value) == float(truth_value):
            return True
    except (ValueError, TypeError):
        pass
    # Boolean coercion: "true" == True
    if (
        isinstance(claim_value, str)
        and isinstance(truth_value, bool)
        and claim_value.lower() in ("true", "false")
    ):
        return claim_value.lower() == str(truth_value).lower()
    return False


# ── Helper: infer belief variant from diff ───────────────────────────


def _infer_belief_variant(
    diff: list[tuple[str, Any, Any]],
    opening_claims: dict[str, Any],
    task_type: str,
) -> str:
    """Infer the most appropriate belief_grounding sub-value.

    Priority:
    1. third_party_misinfo — if opening_claims.source indicates a third party
    2. confused_entity — if loan_repayment_query intent mismatch (v1 only)
    3. optimistic_overestimate — user claims higher than truth (numeric)
    4. pessimistic_underestimate — user claims lower than truth (numeric)
    5. outdated_belief — default for boolean/state mismatches
    """
    # Third-party misinfo check
    source = opening_claims.get("source")
    if source in ("mother", "neighbor", "colleague", "family", "friend"):
        return "third_party_misinfo"

    # Check for intent confusion (v1: only loan_repayment_query)
    for path, _claim_v, _truth_v in diff:
        if path == "hidden_truth.case_context.intent" and task_type == "loan_repayment_query":
            return "confused_entity"

    # Numeric direction analysis — skip booleans (False < True in Python
    # would incorrectly classify boolean mismatches as numeric).
    for _path, claim_v, truth_v in diff:
        if isinstance(claim_v, bool) or isinstance(truth_v, bool):
            continue
        try:
            claim_num = float(claim_v)
            truth_num = float(truth_v)
            if claim_num > truth_num:
                return "optimistic_overestimate"
            if claim_num < truth_num:
                return "pessimistic_underestimate"
        except (ValueError, TypeError):
            continue

    # Default
    return "outdated_belief"


# ── Helper: build user_belief_state from diff ────────────────────────


def _build_user_belief_state(
    diff: list[tuple[str, Any, Any]],
) -> dict[str, Any]:
    """Build the user_belief_state dict from the detected differences."""
    return {path: claim_v for path, claim_v, _ in diff}


# ── Helper: add terminal disclosure (same as intent_vs_flow_variant) ─


def _add_terminal_disclosure(
    disclosures: dict[str, Any],
    *,
    flow_variant: str | None,
    terminal: str | None,
    concept: str,
) -> dict[str, Any]:
    """Append *concept* to the actual terminal's disclosure list."""
    new_disc = copy.deepcopy(disclosures)
    if terminal is None:
        return new_disc

    if flow_variant is not None and isinstance(new_disc.get(flow_variant), dict):
        flow_map = new_disc[flow_variant]
        if terminal in flow_map and concept not in flow_map[terminal]:
            flow_map[terminal] = [*flow_map[terminal], concept]
        return new_disc

    if (
        terminal in new_disc
        and isinstance(new_disc[terminal], list)
        and concept not in new_disc[terminal]
    ):
        new_disc[terminal] = [*new_disc[terminal], concept]

    return new_disc


# ── Invariant check / promote ────────────────────────────────────────


def _applies_to(draft: CanonicalTask) -> bool:
    """Pure-main, non-adversarial, non-pair tasks with belief_grounding='aligned'."""
    return is_pure_main(draft) and draft.metadata.belief_grounding == "aligned"


def _check(draft: CanonicalTask) -> Violation | None:
    claims = draft.metadata.opening_claims
    if not claims:
        return None  # No structured claims → cannot detect contradiction

    truth = _flatten_truth(
        draft.hidden_truth.model_dump(),
        draft.db_init_state.tables,
    )

    diff: list[tuple[str, Any, Any]] = []
    for path, claim_v in claims.items():
        if path == "intent_label" or path == "source":
            continue  # Metadata keys, not factual claims
        if path in truth and not _values_match(claim_v, truth[path]):
            diff.append((path, claim_v, truth[path]))

    if not diff:
        return None

    inferred = _infer_belief_variant(diff, claims, draft.task_type)
    return Violation(
        name="belief_grounding_consistency",
        severity=Severity.CONSISTENCY,
        reason=(
            f"Silent contradiction detected at paths: "
            f"{[d[0] for d in diff]}; inferred variant: {inferred}"
        ),
        suggested_promote_variant=inferred,
        affected_fields=tuple(d[0] for d in diff),
    )


def _promote(draft: CanonicalTask, rng: Any) -> CanonicalTask | None:
    """Promote to the appropriate belief_grounding variant with DC-31 overlay.

    §12A Loop 1:
    - Sets concept_primary=DC-31, behavior_concept_primary=original concept.
    - Writes promoted_from_concept_primary for coverage backfill.
    - Adds P-09 disclosure to the actual terminal's mandatory_disclosures.
    - Golden chain decoration is deferred to select_golden_chain() decorator.
    """
    claims = draft.metadata.opening_claims
    truth = _flatten_truth(
        draft.hidden_truth.model_dump(),
        draft.db_init_state.tables,
    )

    diff: list[tuple[str, Any, Any]] = []
    for path, claim_v in claims.items():
        if path in ("intent_label", "source"):
            continue
        if path in truth and not _values_match(claim_v, truth[path]):
            diff.append((path, claim_v, truth[path]))

    if not diff:
        return None  # No contradiction found during promote — check changed

    variant = _infer_belief_variant(diff, claims, draft.task_type)
    if variant not in BELIEF_GROUNDING_VALUE_SET or variant == "aligned":
        variant = "outdated_belief"  # safe fallback

    original_concept = draft.metadata.concept_primary or "DC-04"
    user_belief_state = _build_user_belief_state(diff)
    diff_paths = [d[0] for d in diff]

    new_concept_ids = list(draft.metadata.decision_concept_ids)
    for concept_id in ("DC-31", original_concept):
        if concept_id not in new_concept_ids:
            new_concept_ids.append(concept_id)

    new_metadata = draft.metadata.model_copy(
        update={
            "belief_grounding": variant,
            "user_belief_state": user_belief_state,
            "belief_truth_diff_paths": diff_paths,
            "opening_claims": claims,
            "behavior_concept_primary": original_concept,
            "promoted_from_concept_primary": original_concept,
            "decision_concept_ids": new_concept_ids,
            "concept_primary": "DC-31",
        }
    )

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


INVARIANT = register(
    Invariant(
        name="belief_grounding_consistency",
        severity=Severity.CONSISTENCY,
        applies_to=_applies_to,
        check=_check,
        repair=None,
        promote=_promote,
        promote_before_repair=True,
    )
)
