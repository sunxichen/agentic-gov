"""PR-CFI-4: SOFT invariant — typo_heavy clarity × strict-key tasks.

S-3 from §3.3.3: tasks that require an exact identifier (national ID,
contract number, loan number) become unrealistic when paired with a
``language_clarity='typo_heavy'`` persona.  Tag with ``diluted_flags``
and cap at 10% of valid drafts.

Authority: strict-key requirement is derived from the task's
``compare_spec`` and ``revealable_slots`` — fields named ``id_number``,
``contract_no`` / ``contract_number`` or ``loan_no`` / ``loan_number``
are treated as strict identifier inputs.  This rule reads from the
authority schemas (no markdown enumeration).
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


_STRICT_KEY_FIELD_SUFFIXES: frozenset[str] = frozenset(
    {
        "id_number",
        "contract_no",
        "contract_number",
        "loan_no",
        "loan_number",
    }
)


def _applies_to(draft: CanonicalTask) -> bool:
    return draft.persona.language_clarity == "typo_heavy"


def _check(draft: CanonicalTask) -> Violation | None:
    matched = sorted(
        path
        for path in draft.reveal_policy
        if path.split(".")[-1] in _STRICT_KEY_FIELD_SUFFIXES
    )
    if not matched:
        return None
    return Violation(
        name="clarity_vs_strict_keys",
        severity=Severity.SOFT,
        reason=(
            "language_clarity='typo_heavy' is incompatible with strict identifier "
            f"slots: {matched}"
        ),
        affected_fields=tuple(matched),
    )


INVARIANT = register(
    Invariant(
        name="clarity_vs_strict_keys",
        severity=Severity.SOFT,
        applies_to=_applies_to,
        check=_check,
        affects_distribution_quota=False,
        quota_max_pct=0.10,
    )
)
