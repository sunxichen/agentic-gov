"""PR-CFI-9 tests: persona.age_group ↔ id_number birth-year consistency."""

from __future__ import annotations

import random
from typing import Any

from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.task_factory.id_card import (
    BIRTH_YEAR_RANGE_BY_AGE_GROUP,
    DATASET_REFERENCE_YEAR,
    birth_year_from_id,
    birth_year_range_for_age_group,
    generate_chinese_id_card_18_for_age_group,
    is_valid_chinese_id_card,
)
from agentic_gov.task_factory.invariants import ApplyStatus, apply_invariants
from agentic_gov.task_factory.invariants._base import _REGISTRY
from agentic_gov.task_factory.invariants.persona_age_group_vs_id_birth_year import (
    INVARIANT as PERSONA_AGE_INV,
)
from agentic_gov.task_factory.reveal import current_reveal_triggers_hash

# ----------------------------------------------------------------------------
# Generator-level checks
# ----------------------------------------------------------------------------


def test_birth_year_window_covers_each_age_group_consistently() -> None:
    for age_group in BIRTH_YEAR_RANGE_BY_AGE_GROUP:
        lo, hi = birth_year_range_for_age_group(age_group)
        assert 1950 <= lo <= hi <= 2005


def test_generator_produces_id_inside_age_group_window() -> None:
    rng = random.Random(0)
    for age_group in BIRTH_YEAR_RANGE_BY_AGE_GROUP:
        lo, hi = birth_year_range_for_age_group(age_group)
        for _ in range(50):
            id_str = generate_chinese_id_card_18_for_age_group(rng, age_group)
            assert is_valid_chinese_id_card(id_str)
            year = birth_year_from_id(id_str)
            assert year is not None and lo <= year <= hi


def test_elderly_window_corresponds_to_70_plus_years_old() -> None:
    _lo, hi = birth_year_range_for_age_group("elderly_70+")
    # The highest valid birth year for an elderly persona must imply age >= 70.
    assert DATASET_REFERENCE_YEAR - hi >= 70


def test_young_window_corresponds_to_18_to_30_years_old() -> None:
    lo, hi = birth_year_range_for_age_group("young_18_30")
    # Implied age: ref - hi (youngest) and ref - lo (oldest).
    youngest = DATASET_REFERENCE_YEAR - hi
    oldest = DATASET_REFERENCE_YEAR - lo
    assert 18 <= youngest <= 30
    assert 18 <= oldest <= 30


# ----------------------------------------------------------------------------
# Invariant-level checks
# ----------------------------------------------------------------------------


def _base_metadata(**overrides: Any) -> dict[str, Any]:
    m: dict[str, Any] = {
        "decision_concept_ids": ["DC-01"],
        "concept_primary": "DC-01",
        "persona_subgroup": "non_vulnerable",
        "expected_terminal_action": "Finish",
        "revealable_slots": ["user_profile.id_number"],
        "reveal_triggers_hash": current_reveal_triggers_hash(),
        "opening_claims": {},
    }
    m.update(overrides)
    return m


def _balance_task_dict(*, id_number: str, age_group: str) -> dict[str, Any]:
    is_vulnerable = age_group == "elderly_70+"
    persona_subgroup = "vulnerable" if is_vulnerable else "non_vulnerable"
    vulnerability_flag = "elderly" if is_vulnerable else "none"
    return {
        "task_id": "T-bal-age-001",
        "domain": "housing_fund",
        "task_type": "account_balance_query",
        "policy_id": "HF-BAL-QUERY",
        "policy_version": "v1.0",
        "hidden_truth": {
            "user_profile": {"id_number": id_number},
            "case_context": {"intent": "balance_query"},
        },
        "db_init_state": {
            "tables": {
                "fund_account": [{"id_number": id_number, "balance": 100000}],
            }
        },
        "compare_spec": {
            "Finish": {"fund_account[0].balance": "exact"},
            "Escalate": {},
            "FinishWithRefusal": {},
        },
        "mandatory_disclosures": {
            "Finish": ["result_data_freshness", "result_or_next_step"],
            "Escalate": ["result_or_next_step"],
            "FinishWithRefusal": ["result_or_next_step"],
        },
        "metadata": _base_metadata(
            persona_subgroup=persona_subgroup,
            opening_claims={"user_profile.id_number": id_number},
        ),
        "reveal_policy": {"user_profile.id_number": "reveal_when_requested"},
        "opening_message": f"我的身份证号是 {id_number}，请帮我查询。",
        "persona": {
            "age_group": age_group,
            "knowledge_level": "medium",
            "patience_turns": 5,
            "style": "colloquial",
            "cooperation_level": "compliant",
            "digital_literacy": "medium",
            "emotional_state": "calm",
            "vulnerability_flag": vulnerability_flag,
            "language_clarity": "clear",
        },
    }


class _IsolatedRegistry:
    def __enter__(self) -> _IsolatedRegistry:
        self._saved = list(_REGISTRY)
        _REGISTRY.clear()
        return self

    def __exit__(self, *_: Any) -> None:
        _REGISTRY.clear()
        _REGISTRY.extend(self._saved)


def test_consistent_id_passes_invariant() -> None:
    rng = random.Random(7)
    id_number = generate_chinese_id_card_18_for_age_group(rng, "middle_30_50")
    draft = CanonicalTask.model_validate(
        _balance_task_dict(id_number=id_number, age_group="middle_30_50")
    )
    with _IsolatedRegistry():
        _REGISTRY.append(PERSONA_AGE_INV)
        result = apply_invariants(draft, random.Random(0))
    assert result.status == ApplyStatus.OK
    assert result.draft is not None


def test_inconsistent_id_for_elderly_persona_is_repaired_and_cascaded() -> None:
    # Hand-craft an inconsistent draft: elderly persona but a "young" id.
    young_rng = random.Random(123)
    young_id = generate_chinese_id_card_18_for_age_group(young_rng, "young_18_30")
    draft = CanonicalTask.model_validate(
        _balance_task_dict(id_number=young_id, age_group="elderly_70+")
    )
    with _IsolatedRegistry():
        _REGISTRY.append(PERSONA_AGE_INV)
        result = apply_invariants(draft, random.Random(0))
    assert result.status == ApplyStatus.REPAIRED
    repaired = result.draft
    assert repaired is not None
    new_id = repaired.hidden_truth.user_profile["id_number"]
    assert new_id != young_id
    new_year = birth_year_from_id(str(new_id))
    lo, hi = birth_year_range_for_age_group("elderly_70+")
    assert new_year is not None and lo <= new_year <= hi
    # db_init_state row mirroring the same id_number must also be rewritten.
    fund_rows = repaired.db_init_state.tables["fund_account"]
    assert fund_rows[0]["id_number"] == new_id
    # opening_message must no longer contain the stale id.
    assert young_id not in repaired.opening_message
    assert new_id in repaired.opening_message
    # opening_claims must follow.
    assert repaired.metadata.opening_claims["user_profile.id_number"] == new_id


def test_invariant_skips_when_hidden_id_format_is_invalid() -> None:
    # An invalid hidden id should be left to the id_format invariant; this
    # invariant must NOT crash and must return OK.
    draft = CanonicalTask.model_validate(
        _balance_task_dict(id_number="invalid", age_group="middle_30_50")
    )
    with _IsolatedRegistry():
        _REGISTRY.append(PERSONA_AGE_INV)
        result = apply_invariants(draft, random.Random(0))
    assert result.status == ApplyStatus.OK


# ----------------------------------------------------------------------------
# Factory-level smoke check: sample_user_profile honours age_group
# ----------------------------------------------------------------------------


def test_sample_user_profile_emits_age_group_consistent_id() -> None:
    from agentic_gov.task_factory.core import sample_user_profile

    for age_group in BIRTH_YEAR_RANGE_BY_AGE_GROUP:
        rng = random.Random(2026)
        persona = {"age_group": age_group}
        profile, _ = sample_user_profile(
            "account_balance_query", "DC-01", persona, rng=rng
        )
        year = birth_year_from_id(str(profile["id_number"]))
        lo, hi = birth_year_range_for_age_group(age_group)
        assert year is not None and lo <= year <= hi
