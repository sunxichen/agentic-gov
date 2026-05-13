"""PR-CFI-9: HARD invariant — persona.age_group ↔ id_number birth-year.

The visible 18-digit Chinese ID embeds a birth year (chars 6..10). Phase 1's
task factory previously sampled the birth year uniformly from 1950-2005
without consulting ``persona.age_group``, so an "elderly_70+" persona could
ship with an ID whose birth year placed them in their twenties — exactly the
kind of cross-field data-realism gap flagged by the Stage A audit.

This invariant catches that drift and repairs it by regenerating a valid
18-digit ID inside the age group's birth-year window, then cascading the
replacement across ``hidden_truth.user_profile``, ``db_init_state`` rows that
reference ``id_number``, the rendered ``opening_message``, and structured
``metadata.opening_claims`` entries — same cascading contract as the
``id_format`` invariant.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from agentic_gov.task_factory.id_card import (
    DATASET_REFERENCE_YEAR,
    birth_year_from_id,
    birth_year_range_for_age_group,
    generate_chinese_id_card_18_for_age_group,
)
from agentic_gov.task_factory.invariants._base import (
    Invariant,
    Severity,
    Violation,
    register,
)

if TYPE_CHECKING:
    from agentic_gov.schemas.task import CanonicalTask


def _hidden_id(draft: CanonicalTask) -> str | None:
    value = draft.hidden_truth.user_profile.get("id_number")
    return None if value is None else str(value)


def _applies_to(draft: CanonicalTask) -> bool:
    return bool(_hidden_id(draft))


def _check(draft: CanonicalTask) -> Violation | None:
    hidden = _hidden_id(draft)
    if hidden is None:
        return None
    birth_year = birth_year_from_id(hidden)
    if birth_year is None:
        # ``id_format`` invariant owns this signal — defer to it.
        return None
    age_group = draft.persona.age_group
    year_lo, year_hi = birth_year_range_for_age_group(age_group)
    if year_lo <= birth_year <= year_hi:
        return None
    implied_age = DATASET_REFERENCE_YEAR - birth_year
    return Violation(
        name="persona_age_group_vs_id_birth_year",
        severity=Severity.HARD,
        reason=(
            f"persona.age_group={age_group} (expected birth year in "
            f"[{year_lo}, {year_hi}]) but hidden_truth.user_profile.id_number "
            f"encodes birth year {birth_year} (implied age "
            f"{implied_age} at reference year {DATASET_REFERENCE_YEAR})"
        ),
        affected_fields=(
            "persona.age_group",
            "hidden_truth.user_profile.id_number",
        ),
    )


def _repair(draft: CanonicalTask, rng: Any) -> CanonicalTask:
    hidden = _hidden_id(draft)
    if hidden is None:
        return draft
    birth_year = birth_year_from_id(hidden)
    age_group = draft.persona.age_group
    year_lo, year_hi = birth_year_range_for_age_group(age_group)
    if birth_year is not None and year_lo <= birth_year <= year_hi:
        return draft

    new_id = generate_chinese_id_card_18_for_age_group(rng, age_group)
    if new_id == hidden:
        return draft

    # Update hidden_truth.user_profile.
    new_user_profile = dict(draft.hidden_truth.user_profile)
    new_user_profile["id_number"] = new_id
    new_hidden_truth = draft.hidden_truth.model_copy(
        update={"user_profile": new_user_profile}
    )

    # Cascade through db_init_state — replace ONLY rows that referenced the
    # old hidden ID (other IDs belong to e.g. BD-C2 buyer_id_number mismatches
    # and must keep their own identity).
    new_tables: dict[str, list[dict[str, Any]]] = {}
    for table_name, rows in draft.db_init_state.tables.items():
        new_rows: list[dict[str, Any]] = []
        for row in rows:
            if isinstance(row, dict) and str(row.get("id_number", "")) == hidden:
                new_row = dict(row)
                new_row["id_number"] = new_id
                new_rows.append(new_row)
            else:
                new_rows.append(row)
        new_tables[table_name] = new_rows

    from agentic_gov.schemas.sandbox import DbSnapshot

    new_db = DbSnapshot(tables=new_tables)

    # Cascade through opening_message + structured opening_claims.
    new_opening = draft.opening_message.replace(hidden, new_id)
    new_claims: dict[str, Any] = {}
    claims_changed = False
    for path, value in draft.metadata.opening_claims.items():
        if str(value) == hidden:
            new_claims[path] = new_id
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
        name="persona_age_group_vs_id_birth_year",
        severity=Severity.HARD,
        applies_to=_applies_to,
        check=_check,
        repair=_repair,
        promote=None,
        promote_before_repair=False,
    )
)
