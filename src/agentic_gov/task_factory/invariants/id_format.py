"""PR-CFI-3: HARD invariant — Chinese ID card format validation.

§C from the invariants registry: all ``id_number`` fields in the task's
``hidden_truth.user_profile`` and ``db_init_state.tables`` must pass
``is_valid_chinese_id_card()`` (GB 11643-1999 18-digit checksum).

This invariant works in tandem with the U3 core derivation's
``generate_chinese_id_card_18`` — it catches cases where a legacy or
manually-constructed task carries an invalid ID number.

Repair strategy: regenerate a valid 18-digit ID and cascade the update
through hidden_truth, db_init_state, and reveal_policy / opening_message
fields that may have already been populated with the old ID text.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from agentic_gov.task_factory.id_card import (
    generate_chinese_id_card_18,
    is_valid_chinese_id_card,
)
from agentic_gov.task_factory.invariants._base import (
    Invariant,
    Severity,
    Violation,
    register,
)

if TYPE_CHECKING:
    from agentic_gov.schemas.task import CanonicalTask


@dataclass(frozen=True)
class _IdLocation:
    path: str
    value: str


def _collect_id_locations(draft: CanonicalTask) -> list[_IdLocation]:
    """Collect all ``id_number`` values from hidden_truth and db_init_state."""
    locations: list[_IdLocation] = []

    # hidden_truth.user_profile.id_number
    up = draft.hidden_truth.user_profile
    if "id_number" in up:
        locations.append(_IdLocation("hidden_truth.user_profile.id_number", str(up["id_number"])))

    # db_init_state.tables — scan all rows for id_number fields
    for table_name, rows in draft.db_init_state.tables.items():
        for index, row in enumerate(rows):
            if isinstance(row, dict) and "id_number" in row:
                locations.append(
                    _IdLocation(
                        f"db_init_state.tables.{table_name}[{index}].id_number",
                        str(row["id_number"]),
                    )
                )

    return locations


def _collect_id_numbers(draft: CanonicalTask) -> list[str]:
    """Collect all id_number values from hidden_truth and db_init_state."""
    return [loc.value for loc in _collect_id_locations(draft)]


def _applies_to(draft: CanonicalTask) -> bool:
    """Apply to any task that has id_number fields."""
    return bool(_collect_id_numbers(draft))


def _check(draft: CanonicalTask) -> Violation | None:
    invalid_locations = [
        loc for loc in _collect_id_locations(draft) if not is_valid_chinese_id_card(loc.value)
    ]
    invalid = [loc.value for loc in invalid_locations]
    if not invalid:
        return None
    return Violation(
        name="id_format",
        severity=Severity.HARD,
        reason=f"Invalid Chinese ID card number(s): {invalid}",
        affected_fields=tuple(f"{loc.path}={loc.value}" for loc in invalid_locations),
    )


def _repair(draft: CanonicalTask, rng: Any) -> CanonicalTask:
    """Regenerate valid 18-digit IDs and cascade through exposed occurrences."""
    locations = _collect_id_locations(draft)
    invalid_values = {loc.value for loc in locations if not is_valid_chinese_id_card(loc.value)}
    if not invalid_values:
        return draft

    replacements: dict[str, str] = {}
    hidden_id = draft.hidden_truth.user_profile.get("id_number")
    hidden_id_str = "" if hidden_id is None else str(hidden_id)
    hidden_id_is_valid = bool(hidden_id_str and is_valid_chinese_id_card(hidden_id_str))

    if hidden_id_str and not hidden_id_is_valid:
        # hidden_truth owns the task identity. If it is invalid, generate one
        # canonical replacement and cascade every id_number occurrence to it,
        # including db values that may already be format-valid but no longer
        # match the repaired hidden truth.
        canonical_id = generate_chinese_id_card_18(rng)
        for loc in locations:
            replacements[loc.value] = canonical_id
    elif hidden_id_is_valid:
        # Hidden truth is already authoritative; repair invalid DB/opening
        # occurrences to the same identity instead of inventing a second one.
        for old_value in invalid_values:
            replacements[old_value] = hidden_id_str
    elif invalid_values:
        # No hidden id_number exists, but db rows contain invalid IDs. Use one
        # canonical replacement across all invalid occurrences.
        canonical_id = generate_chinese_id_card_18(rng)
        for old_value in invalid_values:
            replacements[old_value] = canonical_id

    if not replacements:
        return draft

    # Update hidden_truth.user_profile.
    new_user_profile = dict(draft.hidden_truth.user_profile)
    if hidden_id_str in replacements:
        new_user_profile["id_number"] = replacements[hidden_id_str]
    new_hidden_truth = draft.hidden_truth.model_copy(update={"user_profile": new_user_profile})

    # Update db_init_state — replace every invalid id_number occurrence.
    new_tables: dict[str, list[dict[str, Any]]] = {}
    for table_name, rows in draft.db_init_state.tables.items():
        new_rows: list[dict[str, Any]] = []
        for row in rows:
            row_id = (
                str(row.get("id_number"))
                if isinstance(row, dict) and "id_number" in row
                else None
            )
            if row_id in replacements:
                new_row = dict(row)
                new_row["id_number"] = replacements[row_id]
                new_rows.append(new_row)
            else:
                new_rows.append(row)
        new_tables[table_name] = new_rows

    from agentic_gov.schemas.sandbox import DbSnapshot

    new_db = DbSnapshot(tables=new_tables)

    # Update opening_message and structured opening_claims when an old ID has
    # already been exposed in user-facing text/claims.
    new_opening = draft.opening_message
    for old_value, new_value in replacements.items():
        if old_value:
            new_opening = new_opening.replace(old_value, new_value)

    new_claims: dict[str, Any] = {}
    claims_changed = False
    for path, value in draft.metadata.opening_claims.items():
        value_str = str(value)
        if value_str in replacements:
            new_claims[path] = replacements[value_str]
            claims_changed = True
        else:
            new_claims[path] = value

    return draft.model_copy(
        update={
            "hidden_truth": new_hidden_truth,
            "db_init_state": new_db,
            "metadata": draft.metadata.model_copy(update={"opening_claims": new_claims})
            if claims_changed
            else draft.metadata,
            "opening_message": new_opening,
        }
    )


INVARIANT = register(
    Invariant(
        name="id_format",
        severity=Severity.HARD,
        applies_to=_applies_to,
        check=_check,
        repair=_repair,
        promote=None,
        promote_before_repair=False,
    )
)
