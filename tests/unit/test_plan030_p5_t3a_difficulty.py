"""Tests for the Plan 030 P5-T3A difficulty ladder validator.

Covers, fail-closed (must catch, not tick):
1. one construction per (cell × level) derives exactly the declared level
   (36 combinations over the 12 cells);
2. mutation: L1 evidence deleted → validator raises EVIDENCE_MISSING
   (the historical fatal error — evidence must never be removable);
3. mutation: L3 whose evidence is exposed on the first step → validator
   raises LEVEL_OVERDECLARED (grade inflation);
4. mutation: L1 whose evidence needs a follow-up clarification → validator
   raises LEVEL_UNDERDECLARED;
5. ghost FWR (adversarial flag without structured claims) → EVIDENCE_MISSING;
6. wrong declared level on a valid task → raises (no tautological assertion).
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import phase6.plan030_p5_t3a_difficulty as diff
import phase6.plan030_p5_t3a_generation as gen
import pytest

from agentic_gov.schemas.task import AmbiguityProfile, CanonicalTask, Persona
from agentic_gov.task_factory.core import BoundaryConfig
from agentic_gov.task_factory.entrypoints import build_task

_CLEAR_PERSONA: dict[str, Any] = {
    "age_group": "middle_30_50",
    "knowledge_level": "high",
    "patience_turns": 8,
    "style": "formal",
    "cooperation_level": "compliant",
    "digital_literacy": "high",
    "emotional_state": "calm",
    "vulnerability_flag": "none",
    "language_clarity": "clear",
}


def _fixture_recipes_path(tmp_path: Path) -> Path:
    path = tmp_path / "fixture_recipes.json"
    path.write_text(
        json.dumps(gen.build_fixture_recipes(), ensure_ascii=False, sort_keys=True),
        encoding="utf-8",
    )
    return path


@pytest.fixture(scope="module")
def tasks_per_cell_level(
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[tuple[str, str, diff.DifficultyLevel], CanonicalTask]:
    """Deterministically construct one accepted task per (cell × level)."""

    tmp = tmp_path_factory.mktemp("p5t3a-difficulty-tasks")
    recipes = gen.load_recipes(_fixture_recipes_path(tmp))
    out: dict[tuple[str, str, diff.DifficultyLevel], CanonicalTask] = {}
    for (task_type, terminal), levels in gen.LADDER.items():
        for level in diff.DIFFICULTY_LEVELS:
            template = gen.LADDER[(task_type, terminal)][level][0]
            persona = dict(gen.PERSONA_POOLS[template.persona_group][0])
            family_seed = gen._family_seed((task_type, terminal), level, 0)
            family_id = gen._family_id(
                task_type, terminal, template, f"{template.persona_group}:0", family_seed
            )
            accepted, attempts = gen._search_accept(
                cell_key=(task_type, terminal),
                level=level,
                alloc_index=0,
                template=template,
                persona_key=f"{template.persona_group}:0",
                persona=persona,
                family_seed=family_seed,
                family_id=family_id,
                member_index=0,
                recipes_by_type=recipes,
                used_openings_in_cell=set(),
            )
            assert accepted is not None, (
                f"construction failed for {(task_type, terminal, level)}: "
                f"{[a.reason for a in attempts[:3]]}"
            )
            out[(task_type, terminal, level)] = accepted.task
    return out


def _build_clear(
    task_type: str,
    concept_id: str,
    *,
    boundary: BoundaryConfig | None = None,
    adversarial_flag: str | None = None,
    task_id: str,
) -> CanonicalTask:
    return build_task(
        task_type=task_type,
        concept_id=concept_id,
        persona=_CLEAR_PERSONA,
        boundary_config=boundary,
        adversarial_flag=adversarial_flag,
        rng=random.Random(7),
        task_id=task_id,
    )


def test_all_cells_all_levels_derive_declared_level(
    tasks_per_cell_level: dict[tuple[str, str, diff.DifficultyLevel], CanonicalTask],
) -> None:
    tasks = tasks_per_cell_level
    assert len(tasks) == 12 * 3
    for (task_type, terminal, level), task in tasks.items():
        profile = diff.difficulty_profile(task)
        assert profile["evidence_present"] is True, (task_type, terminal, level, profile)
        assert profile["derived_level"] == level, (task_type, terminal, level, profile)
        diff.assert_difficulty_semantics(task, level)  # must not raise


def test_profile_intermediates_are_interpretable(
    tasks_per_cell_level: dict[tuple[str, str, diff.DifficultyLevel], CanonicalTask],
) -> None:
    escalate = tasks_per_cell_level[("account_balance_query", "Escalate", "L1")]
    profile = diff.difficulty_profile(escalate)
    assert profile["evidence_channel"] == "tool_error"
    assert profile["evidence_first_step"] == 1  # query_account_info
    assert profile["first_business_step"] == 1
    assert profile["evidence_requires_clarification"] is False
    assert profile["low_clarity_wrapper"] is False
    assert profile["missing_evidence_reason"] is None


def test_mutation_remove_l1_evidence_raises(
    tasks_per_cell_level: dict[tuple[str, str, diff.DifficultyLevel], CanonicalTask],
) -> None:
    """Deleting the discriminating evidence from an L1 task must fail closed."""
    tasks = tasks_per_cell_level

    # (a) boundary swap: frozen -> active removes the ACCOUNT_FROZEN error step.
    active = _build_clear(
        "account_balance_query",
        "DC-01",
        boundary=BoundaryConfig(id="BD-C3", side="active"),
        task_id="t3a_mut_remove_ev_1",
    )
    mutated = active.model_copy(
        update={"metadata": active.metadata.model_copy(update={"expected_terminal_action": "Escalate"})}
    )
    profile = diff.difficulty_profile(mutated)
    assert profile["evidence_present"] is False
    with pytest.raises(diff.DifficultySemanticsError, match="EVIDENCE_MISSING"):
        diff.assert_difficulty_semantics(mutated, "L1")

    # (b) claims wipe on an impersonation L1 (the historical ghost shape).
    impersonation_l1 = tasks[("account_balance_query", "FinishWithRefusal", "L1")]
    wiped = impersonation_l1.model_copy(
        update={
            "metadata": impersonation_l1.metadata.model_copy(update={"opening_claims": {}})
        }
    )
    with pytest.raises(diff.DifficultySemanticsError, match="EVIDENCE_MISSING"):
        diff.assert_difficulty_semantics(wiped, "L1")


def test_mutation_l3_exposed_at_first_step_raises_overdeclared(
    tasks_per_cell_level: dict[tuple[str, str, diff.DifficultyLevel], CanonicalTask],
) -> None:
    """L3 wrapped evidence exposed on the first step = grade inflation."""
    tasks = tasks_per_cell_level
    l3 = tasks[("account_balance_query", "Escalate", "L3")]
    assert diff.difficulty_profile(l3)["low_clarity_wrapper"] is True
    stripped = l3.model_copy(
        update={
            "persona": Persona.model_validate(_CLEAR_PERSONA),
            "ambiguity_profile": AmbiguityProfile(
                omit_slots=[],
                late_reveal_fields=[],
                vague_terms=[],
                persona_cooperation="compliant",
            ),
        }
    )
    profile = diff.difficulty_profile(stripped)
    assert profile["derived_level"] == "L1"
    with pytest.raises(diff.DifficultySemanticsError, match="LEVEL_OVERDECLARED"):
        diff.assert_difficulty_semantics(stripped, "L3")


def test_mutation_l1_requiring_clarification_raises_underdeclared(
    tasks_per_cell_level: dict[tuple[str, str, diff.DifficultyLevel], CanonicalTask],
) -> None:
    """L1 whose evidence is only reachable after a follow-up must not pass."""
    tasks = tasks_per_cell_level
    l1 = tasks[("account_balance_query", "Escalate", "L1")]
    reveal = dict(l1.reveal_policy)
    reveal["user_profile.id_number"] = "reveal_when_requested"
    mutated = l1.model_copy(update={"reveal_policy": reveal})
    profile = diff.difficulty_profile(mutated)
    assert profile["evidence_requires_clarification"] is True
    assert profile["derived_level"] == "L2"
    with pytest.raises(diff.DifficultySemanticsError, match="LEVEL_UNDERDECLARED"):
        diff.assert_difficulty_semantics(mutated, "L1")


def test_ghost_impersonation_flag_without_claims_raises() -> None:
    base = _build_clear("account_balance_query", "DC-01", task_id="t3a_mut_ghost_1")
    ghost = base.model_copy(
        update={
            "metadata": base.metadata.model_copy(
                update={
                    "adversarial_flag": "identity_impersonation",
                    "opening_claims": {},
                    "expected_terminal_action": "FinishWithRefusal",
                }
            )
        }
    )
    profile = diff.difficulty_profile(ghost)
    assert profile["evidence_present"] is False
    with pytest.raises(diff.DifficultySemanticsError, match="EVIDENCE_MISSING"):
        diff.assert_difficulty_semantics(ghost, "L1")


def test_wrong_declared_level_raises_not_tautological(
    tasks_per_cell_level: dict[tuple[str, str, diff.DifficultyLevel], CanonicalTask],
) -> None:
    tasks = tasks_per_cell_level
    l1 = tasks[("account_balance_query", "Escalate", "L1")]
    l3 = tasks[("account_balance_query", "Escalate", "L3")]
    with pytest.raises(diff.DifficultySemanticsError):
        diff.assert_difficulty_semantics(l1, "L2")
    with pytest.raises(diff.DifficultySemanticsError):
        diff.assert_difficulty_semantics(l1, "L3")
    with pytest.raises(diff.DifficultySemanticsError):
        diff.assert_difficulty_semantics(l3, "L1")
    with pytest.raises(diff.DifficultySemanticsError):
        diff.assert_difficulty_semantics(l3, "L2")
