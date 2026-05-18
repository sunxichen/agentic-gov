"""PR-CFI-3: HARD invariant — compare_spec field closure.

H-4 from the invariants registry: every field path referenced in
``compare_spec`` must be resolvable against the task's ``db_init_state``.

The ``_COMPARE_KEY_PATTERN`` schema validator already rejects whole-table
and whole-row forms at the syntactic level. This invariant adds the
semantic check: the table name and row index in each path must actually
exist in the task's ``db_init_state.tables``.

Uses the same path-resolution logic as the verifier funnel's
``_resolve_compare_path`` (imported here as a standalone helper).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from agentic_gov.task_factory.invariants._base import (
    Invariant,
    Severity,
    Violation,
    register,
)

if TYPE_CHECKING:
    from agentic_gov.schemas.task import CanonicalTask

# Same regex as verifier/funnel.py _COMPARE_PATH_PART_RE.
_PATH_PART_RE = re.compile(r"^(?P<key>[A-Za-z_][A-Za-z0-9_]*)(?:\[(?P<index>\d+)\])?$")


def _resolve_path(snapshot_tables: dict[str, Any], path: str) -> bool:
    """Return True if *path* resolves to a leaf in *snapshot_tables*.

    Mirrors ``_resolve_compare_path`` from the verifier funnel but returns
    only the boolean (found / not-found) and operates on the raw tables dict.

    Write-intent exemption: when a table exists in db_init_state but is
    initially empty (e.g. withdrawal_applications, prepayment_applications),
    the agent will create rows during synthesis so index [N] is valid by
    design.  We accept paths into empty tables rather than false-positive on
    every write-intent task.  We still reject paths that name a non-existent
    table (catches typos) or an out-of-bounds index in a *non-empty* table
    (catches wrong index assumptions when seed data exists).
    """
    parts = path.split(".")
    if not parts:
        return False

    # Strip optional 'tables.' prefix.
    current: Any = snapshot_tables
    if parts[0] == "tables":
        parts = parts[1:]
    if not parts:
        return False

    consumed_parts = 0
    for part in parts:
        match = _PATH_PART_RE.fullmatch(part)
        if match is None:
            return False
        consumed_parts += 1
        key = match.group("key")
        if not isinstance(current, Mapping) or key not in current:
            return False
        current = current[key]
        index = match.group("index")
        if index is not None:
            if not isinstance(current, list):
                return False
            # Write-intent exemption: if the table starts empty, any index is
            # structurally valid (rows will be created by agent actions).
            if len(current) == 0:
                return True
            idx = int(index)
            if idx >= len(current):
                return False
            current = current[idx]

    # Reject whole-table / whole-row / whole-object references. compare_spec
    # must point at a concrete leaf field in the DbSnapshot.
    return consumed_parts >= 2 and not isinstance(current, Mapping | list)


def _applies_to(draft: CanonicalTask) -> bool:
    """Apply to all tasks with a non-empty compare_spec."""
    return bool(draft.compare_spec)


def _check(draft: CanonicalTask) -> Violation | None:
    tables = draft.db_init_state.tables
    unresolved: list[str] = []

    for terminal, field_map in draft.compare_spec.items():
        for field_path in field_map:
            if not _resolve_path(tables, field_path):
                unresolved.append(f"{terminal}/{field_path}")

    if not unresolved:
        return None

    return Violation(
        name="compare_spec_field_closure",
        severity=Severity.HARD,
        reason=(
            f"compare_spec references paths not resolvable in db_init_state: {sorted(unresolved)}"
        ),
        affected_fields=tuple(sorted(unresolved)),
    )


INVARIANT = register(
    Invariant(
        name="compare_spec_field_closure",
        severity=Severity.HARD,
        applies_to=_applies_to,
        check=_check,
        repair=None,
        promote=None,
        promote_before_repair=False,
    )
)
