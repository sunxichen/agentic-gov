"""PR-CFI-4: SOFT invariant — chatty cooperation × late-reveal/never-reveal policy.

S-2 from §3.3.3: ``cooperation_level='chatty'`` users provide information
liberally; pairing them with reveal policies that delay or refuse disclosure
(``reveal_when_requested_after_delay`` / ``never_reveal``) creates an
inconsistent persona signal.  Tag with ``diluted_flags`` and cap at 15% of
valid drafts.  Does NOT count against §5.3 / D2 — quota_owner is None.

Authority: ``REVEAL_POLICY_DSL_RULES`` (constants.py).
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


_DELAYED_REVEAL_RULES: frozenset[str] = frozenset(
    {"reveal_when_requested_after_delay", "never_reveal"}
)


def _applies_to(draft: CanonicalTask) -> bool:
    return draft.persona.cooperation_level == "chatty"


def _check(draft: CanonicalTask) -> Violation | None:
    matching = sorted(
        path for path, rule in draft.reveal_policy.items() if rule in _DELAYED_REVEAL_RULES
    )
    if not matching:
        return None
    return Violation(
        name="chatty_vs_late_reveal",
        severity=Severity.SOFT,
        reason=(
            "cooperation_level='chatty' is incompatible with "
            f"delayed/never-reveal policy on fields: {matching}"
        ),
        affected_fields=tuple(matching),
    )


INVARIANT = register(
    Invariant(
        name="chatty_vs_late_reveal",
        severity=Severity.SOFT,
        applies_to=_applies_to,
        check=_check,
        affects_distribution_quota=False,
        quota_max_pct=0.15,
    )
)
