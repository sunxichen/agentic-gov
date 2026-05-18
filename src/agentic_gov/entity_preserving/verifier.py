"""Phase 2 U12 entity_preserving_check (§5.3 of contrast-set-spec).

Two-step contract:

1. Extract entities (eight categories) from both utterances.
2. Per category: counts must match, then per-element :func:`semantic_equal`
   must hold.

Any failure short-circuits to ``(False, reason)``. The reason string is
machine-parseable: ``<category>:<detail>``. A pair-naturalization caller
should drop the naturalized version (NOT the canonical) on failure.
"""

from __future__ import annotations

from typing import Final

from agentic_gov.entity_preserving.extractor import (
    REASON_CATEGORY_MAP,
    extract_entities,
    normalize_date,
)
from agentic_gov.verifier.rpcr import normalize_amount

ENTITY_CATEGORIES: Final[tuple[str, ...]] = (
    "id_number",
    "amount",
    "policy_limit_value",
    "contract_number",
    "loan_id",
    "date",
    "reason_category",
    "bank_account",
)


def semantic_equal(category: str, original: str, rewritten: str) -> bool:
    """Per-category semantic equivalence judge.

    Amount and policy_limit_value share the F2 contract: the inputs are
    pure fragments emitted by ``extract_amounts``; fuzzy modifiers (多 /
    左右 / 大概 / 差不多 / 上下) raise ValueError → treated as not equal.
    """

    if original is None or rewritten is None:
        return False

    if category in {"amount", "policy_limit_value"}:
        try:
            o_value = normalize_amount(original)
        except ValueError:
            return False
        try:
            r_value = normalize_amount(rewritten)
        except ValueError:
            return False
        return o_value == r_value

    if category == "date":
        try:
            return normalize_date(original) == normalize_date(rewritten)
        except ValueError:
            return False

    if category == "reason_category":
        # Inputs already arrive as frozen categories from extract_reason_category.
        o_cat: str | None = (
            original
            if original in REASON_CATEGORY_MAP.values()
            else REASON_CATEGORY_MAP.get(original)
        )
        r_cat: str | None = (
            rewritten
            if rewritten in REASON_CATEGORY_MAP.values()
            else REASON_CATEGORY_MAP.get(rewritten)
        )
        if o_cat is None or r_cat is None:
            return False
        return o_cat == r_cat

    # ID, contract, loan, bank_account → strict string equality (no
    # whitespace tolerance because these are sandbox-issued tokens).
    return original == rewritten


def entity_preserving_check(
    original_utterance: str,
    rewritten_utterance: str,
) -> tuple[bool, str]:
    """Return ``(is_valid, reason_if_invalid)``.

    The function never raises on caller input — fuzzy amounts collapse to
    ``(False, "amount: ValueError ...")`` per F2 contract. Reason strings
    are formatted as ``"<category>:<diagnostic>"`` for machine parsing.
    """

    if original_utterance is None or rewritten_utterance is None:
        return (False, "input:utterance must be a non-None string")

    original_entities = extract_entities(original_utterance)
    rewritten_entities = extract_entities(rewritten_utterance)

    for category in ENTITY_CATEGORIES:
        orig_vals = list(original_entities.get(category, []))
        new_vals = list(rewritten_entities.get(category, []))

        if len(orig_vals) != len(new_vals):
            return (
                False,
                f"{category}:count mismatch (orig={len(orig_vals)}, new={len(new_vals)})",
            )

        for o, n in zip(orig_vals, new_vals, strict=True):
            if not semantic_equal(category, o, n):
                return (
                    False,
                    f"{category}:not equivalent ('{o}' vs '{n}')",
                )

    return (True, "")


__all__ = [
    "ENTITY_CATEGORIES",
    "entity_preserving_check",
    "semantic_equal",
]
