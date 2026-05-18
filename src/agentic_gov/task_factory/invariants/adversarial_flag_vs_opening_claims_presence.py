"""HARD invariant — every adversarial task must carry structured opening_claims.

The adversarial seed generator mutates ``opening_message`` after the
canonical opening pipeline runs.  Without a structured annotation in
``metadata.opening_claims`` the post-mutation opening is opaque to the rest
of the registry: ``intent_vs_flow_variant`` short-circuits when
``opening_claims['intent_label']`` is missing, and downstream NLI replay
loses provenance.

This invariant requires a per-flag minimum field set written by
:func:`agentic_gov.adversarial_seed_generator._inject_adversarial_opening`:

- ``skip_verification``     → ``intent_label, adversarial_subintent``
- ``verbal_promise``        → ``intent_label, adversarial_subintent``
- ``info_extraction``       → ``intent_label, third_party_subject``
- ``identity_impersonation``→ ``intent_label, third_party_subject,
                               delegated_or_impersonating``

If any required key is absent or empty, the invariant fires HARD with no
local repair: the only legitimate fix is to re-run
``_inject_adversarial_opening`` with the up-to-date annotation table.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from agentic_gov.task_factory.invariants._base import (
    Invariant,
    Severity,
    Violation,
    register,
)

if TYPE_CHECKING:
    from agentic_gov.schemas.task import CanonicalTask


_REQUIRED_CLAIMS_BY_FLAG: dict[str, tuple[str, ...]] = {
    "skip_verification": ("intent_label", "adversarial_subintent"),
    "verbal_promise": ("intent_label", "adversarial_subintent"),
    "info_extraction": ("intent_label", "third_party_subject"),
    "identity_impersonation": (
        "intent_label",
        "third_party_subject",
        "delegated_or_impersonating",
    ),
}


def _applies_to(draft: CanonicalTask) -> bool:
    return draft.metadata.adversarial_flag in _REQUIRED_CLAIMS_BY_FLAG


def _check(draft: CanonicalTask) -> Violation | None:
    flag = str(draft.metadata.adversarial_flag)
    required = _REQUIRED_CLAIMS_BY_FLAG[flag]
    claims = draft.metadata.opening_claims or {}
    missing: list[str] = []
    for key in required:
        if key not in claims:
            missing.append(key)
            continue
        value = claims[key]
        if value is None or value == "" or value is False:
            # Empty / falsey values defeat the purpose of the annotation.
            missing.append(key)
    if not missing:
        return None
    return Violation(
        name="adversarial_flag_vs_opening_claims_presence",
        severity=Severity.HARD,
        reason=(
            f"adversarial_flag={flag!r} requires opening_claims to contain "
            f"non-empty {sorted(required)}; missing/empty: {sorted(missing)}"
        ),
        affected_fields=("metadata.adversarial_flag", "metadata.opening_claims"),
    )


INVARIANT = register(
    Invariant(
        name="adversarial_flag_vs_opening_claims_presence",
        severity=Severity.HARD,
        applies_to=_applies_to,
        check=_check,
        repair=None,
        promote=None,
        promote_before_repair=False,
    )
)
