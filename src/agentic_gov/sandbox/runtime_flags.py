"""Runtime flags ledger used by the engine to enforce preconditions.

Phase 1 v1.5 introduces **scoped flags**: a flag may optionally be bound to
a subject tuple (e.g. `("id_number_value",)` or
`("id_number_value", "contract_number_value")`). This lets specs express
"the caller verified *this* identity" rather than "*some* identity was
verified at some point", which is what plugged the Issue 1 / Issue 2 holes
identified in the v1.4 code review.

Design invariants kept from v1.3:

- Flags are monotonic within an episode: once set, a (flag, subject) pair
  never goes back to unset. For scoped flags this means the subject *set*
  for a given flag name only grows; previous subjects are never evicted
  when the Agent verifies additional subjects (e.g. identity_verified(A)
  followed by identity_verified(B) leaves both A and B usable).
- A single flag name is either global or scoped, never both. The mismatch
  raises `FlagScopeMismatch` so misconfigured ApiSpecs fail loudly at
  first use instead of silently corrupting state.
"""

from __future__ import annotations

from typing import Any

Subject = tuple[Any, ...]


class FlagScopeMismatch(RuntimeError):
    """Raised when the same flag name is used both globally and with a subject.

    This is a programming / spec bug rather than a data error; letting it
    propagate gives us a crash at first divergence instead of silent drift.
    """


class RuntimeFlags:
    """Episode-scoped monotonic flag ledger with optional subject binding.

    `global_flags`  holds flag names that are bound to no subject.
    `scoped_flags`  maps flag_name -> set of subject tuples that have been
                    set within this episode.

    The two sets are disjoint *by flag name*. `has`, `set`, and `all()`
    enforce that via `FlagScopeMismatch`.
    """

    def __init__(self) -> None:
        self._global: set[str] = set()
        self._scoped: dict[str, set[Subject]] = {}

    # ------------------------------------------------------------------ api
    def has(self, name: str, subject: Subject | None = None) -> bool:
        """Return True iff (name, subject) has been set within this episode."""
        self._check_scope_match(name, subject)
        if subject is None:
            return name in self._global
        return subject in self._scoped.get(name, set())

    def set(self, name: str, subject: Subject | None = None) -> bool:
        """Record (name, subject). Returns True iff the ledger actually changed."""
        self._check_scope_match(name, subject)
        if subject is None:
            if name in self._global:
                return False
            self._global.add(name)
            return True
        bucket = self._scoped.setdefault(name, set())
        if subject in bucket:
            return False
        bucket.add(subject)
        return True

    def all(self) -> dict[str, Any]:
        """Return a debug-friendly view of the current ledger.

        Global flags are reported as ``{name: True}``; scoped flags are
        reported as ``{name: [subject, ...]}`` with subjects coerced to
        lists so the output round-trips through JSON in tests/logs.
        """
        snapshot: dict[str, Any] = {name: True for name in self._global}
        for name, subjects in self._scoped.items():
            snapshot[name] = sorted([list(s) for s in subjects])
        return snapshot

    # -------------------------------------------------------------- helpers
    def _check_scope_match(self, name: str, subject: Subject | None) -> None:
        if subject is None and name in self._scoped:
            raise FlagScopeMismatch(
                f"flag {name!r} was previously set with a subject "
                "but is now being accessed as a global flag"
            )
        if subject is not None and name in self._global:
            raise FlagScopeMismatch(
                f"flag {name!r} was previously set globally "
                "but is now being accessed as a scoped flag"
            )
