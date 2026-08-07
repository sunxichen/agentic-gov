"""Tests for the Plan 030 P5-T3A pilot generator (offline dry-run).

Covers (fail-closed, must catch):
1. all 12 cells produced with correct L1/L2/L3 per-level quota;
2. zero provider calls: ledger empty + all opening sources offline;
3. validity gate closure + diversity gate pass on a full reduced run;
4. diversity gate: each of the three rules has a violation case that raises;
5. an invalid task in the pool → generation refuses and nothing is published;
6. missing recipes file → fail-closed error (FWR never silently skipped);
7. llm_required opening mode without owner receipt → refused;
8. verify: byte flip in an artifact makes verify fail;
9. locked default constants (quota 15/5, 180 total, family floor 8, share 25%).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import phase6.plan030_p5_t3a_generation as gen
import phase6.plan030_p5_validity_gate as gate
import pytest
from phase6.plan030_p5_t3a_generation import (
    DiversityRow,
    T3AGenerationError,
    check_diversity,
)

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


def _run_small(tmp_path: Path) -> tuple[Path, Path, Path]:
    recipes = _fixture_recipes_path(tmp_path)
    data_dir = tmp_path / "data"
    evidence_dir = tmp_path / "evidence"
    gen.run_pilot_dryrun(
        recipes_path=recipes,
        data_dir=data_dir,
        evidence_dir=evidence_dir,
        per_cell_per_level=1,
    )
    return recipes, data_dir, evidence_dir


def _membership(data_dir: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in (data_dir / "membership.jsonl").read_text().splitlines()
        if line.strip()
    ]


def test_default_constants_are_locked() -> None:
    assert gen.TARGETS_PER_CELL == 15
    assert gen.TARGETS_PER_CELL_PER_LEVEL == 5
    assert gen.TOTAL_TARGETS == 180
    assert gen.CELL_COUNT == 12
    assert gen.MIN_DISTINCT_FAMILIES_PER_CELL == 8
    assert gen.MAX_TEMPLATE_SHARE == 0.25
    assert gen.MAX_ATTEMPTS_PER_TARGET == 3
    assert gen.OPERATIONAL_PROVIDER_CEILING == 540
    assert gen.OPERATIONAL_PROVIDER_CEILING == gen.TOTAL_TARGETS * gen.MAX_ATTEMPTS_PER_TARGET


def test_full_scale_template_usage_stays_below_share_cap() -> None:
    usage = gen._ladder_template_usage(gen.TARGETS_PER_CELL_PER_LEVEL)
    worst = max(usage.values())
    assert worst / gen.TOTAL_TARGETS <= gen.MAX_TEMPLATE_SHARE


def test_all_cells_produced_with_level_quota_and_zero_provider_calls(tmp_path: Path) -> None:
    _recipes, data_dir, evidence_dir = _run_small(tmp_path)
    rows = _membership(data_dir)
    assert len(rows) == 36
    cells = {row["cell"] for row in rows}
    assert len(cells) == 12
    from collections import Counter

    per_cell_level = Counter((row["cell"], row["difficulty_level"]) for row in rows)
    assert all(count == 1 for count in per_cell_level.values())

    # zero provider calls: ledger empty + every opening source offline
    assert (evidence_dir / "provider_call_ledger.jsonl").read_bytes() == b""
    sources = [
        json.loads(line)
        for line in (evidence_dir / "opening_sources.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert len(sources) == 36
    assert {row["source"] for row in sources} == {"offline"}
    assert {row["mode"] for row in sources} == {"offline_test"}
    assert sum(row["llm_attempt_count"] for row in sources) == 0

    # every task row carries the non-scientific / gradient guards
    tasks = [
        json.loads(line)
        for line in (data_dir / "tasks.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert len(tasks) == 36
    assert all(row["may_enter_gradient"] is False for row in tasks)
    assert all(row["provenance"]["non_scientific_dryrun"] is True for row in tasks)
    assert all(row["difficulty_level"] in {"L1", "L2", "L3"} for row in tasks)

    # FWR rows consume recipes
    fwr = [row for row in rows if row["cell"].endswith("FinishWithRefusal")]
    assert len(fwr) == 12
    assert all(row["recipe_id"] for row in fwr)
    assert all(row["trigger_family"] for row in fwr)


def test_verify_byte_flip_fails(tmp_path: Path) -> None:
    recipes, data_dir, evidence_dir = _run_small(tmp_path)
    gen.verify_dryrun(recipes_path=recipes, data_dir=data_dir, evidence_dir=evidence_dir)
    tasks_path = data_dir / "tasks.jsonl"
    original = tasks_path.read_bytes()
    flipped = original[:10] + bytes([original[10] ^ 0x01]) + original[11:]
    tasks_path.write_bytes(flipped)
    with pytest.raises(T3AGenerationError, match="verify failed"):
        gen.verify_dryrun(recipes_path=recipes, data_dir=data_dir, evidence_dir=evidence_dir)


def test_missing_recipes_fails_closed(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.json"
    with pytest.raises(T3AGenerationError, match="preflight failed"):
        gen.run_pilot_dryrun(
            recipes_path=missing,
            data_dir=tmp_path / "data",
            evidence_dir=tmp_path / "evidence",
            per_cell_per_level=1,
        )
    assert not (tmp_path / "data").exists()
    assert not (tmp_path / "evidence").exists()


def test_llm_opening_mode_without_receipt_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    recipes = _fixture_recipes_path(tmp_path)
    monkeypatch.setenv("AGENTIC_GOV_OPENING_MODE", "llm_required")
    with pytest.raises(T3AGenerationError, match="receipt"):
        gen.guard_opening_mode(None)
    with pytest.raises(T3AGenerationError, match="receipt"):
        gen.run_pilot_dryrun(
            recipes_path=recipes,
            data_dir=tmp_path / "data",
            evidence_dir=tmp_path / "evidence",
            per_cell_per_level=1,
        )
    with pytest.raises(T3AGenerationError, match="receipt"):
        gen.require_owner_receipt(tmp_path / "no_such_receipt.json")


def test_invalid_task_in_pool_refuses_and_nothing_lands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recipes = _fixture_recipes_path(tmp_path)
    data_dir = tmp_path / "data"
    evidence_dir = tmp_path / "evidence"

    # Every accepted candidate is judged INVALID by the gate, so the very
    # first target burns its construction budget and the run refuses.
    from phase6.plan030_p5_validity_gate import ValidityVerdict

    def fake_evaluate(task: Any) -> ValidityVerdict:
        return ValidityVerdict(
            task_id=str(task.task_id),
            task_type=str(task.task_type),
            terminal=str(task.metadata.expected_terminal_action),
            valid=False,
            reason="TEST_POISON_INVALID",
            channel="validation",
            detail="deliberate test poison",
        )

    monkeypatch.setattr(gate, "evaluate_task", fake_evaluate)
    with pytest.raises(T3AGenerationError):
        gen.run_pilot_dryrun(
            recipes_path=recipes,
            data_dir=data_dir,
            evidence_dir=evidence_dir,
            per_cell_per_level=1,
        )
    assert not data_dir.exists()
    assert not evidence_dir.exists()


def test_assert_pool_valid_rejects_mixed_pool_with_invalid() -> None:
    """A pool containing one invalid task fails the closure gate (gate reused)."""
    import random

    valid = build_task(
        task_type="account_balance_query",
        concept_id="DC-01",
        persona=_CLEAR_PERSONA,
        rng=random.Random(3),
        task_id="pool_mix_valid",
    )
    ghost = valid.model_copy(
        update={
            "metadata": valid.metadata.model_copy(
                update={
                    "adversarial_flag": "identity_impersonation",
                    "opening_claims": {},
                    "expected_terminal_action": "FinishWithRefusal",
                }
            )
        }
    )
    report = gate.evaluate_pool([valid, ghost])
    with pytest.raises(Exception, match="invalid"):
        gate.assert_pool_valid(report)


def _row(
    task_id: str,
    cell: tuple[str, str],
    family_id: str,
    template_key: tuple[Any, ...],
    opening: str,
    level: str = "L1",
) -> DiversityRow:
    return DiversityRow(
        task_id=task_id,
        cell_key=cell,
        difficulty_level=level,  # type: ignore[arg-type]
        family_id=family_id,
        template_key=template_key,
        opening_message=opening,
    )


def test_diversity_template_share_violation_raises() -> None:
    rows = [
        _row(
            f"t{i:03d}",
            ("withdrawal_for_rent", "Finish"),
            f"fam_{i % 10}",
            ("withdrawal_for_rent", "DC-02", None, None, None),  # one template dominates
            f"opening-{i}",
        )
        for i in range(60)  # 60/180 = 33% > 25%
    ]
    with pytest.raises(T3AGenerationError, match="template share"):
        check_diversity(rows, total_targets=180)


def test_diversity_family_floor_violation_raises() -> None:
    rows = [
        _row(
            f"t{i:03d}",
            ("account_balance_query", "Escalate"),
            "fam_single",  # one family for 15 tasks
            (f"tpl-{i % 3}",),
            f"opening-{i}",
        )
        for i in range(15)
    ]
    with pytest.raises(T3AGenerationError, match="distinct families"):
        check_diversity(rows, total_targets=180)


def test_diversity_duplicate_opening_within_cell_raises() -> None:
    rows = [
        _row(
            f"t{i:03d}",
            ("account_balance_query", "Escalate"),
            f"fam_{i}",
            (f"tpl-{i}",),
            "完全相同的开场话术",
        )
        for i in range(15)
    ]
    with pytest.raises(T3AGenerationError, match="identical opening"):
        check_diversity(rows, total_targets=180)


def test_diversity_passes_for_generated_small_pool(tmp_path: Path) -> None:
    _, _data_dir, evidence_dir = _run_small(tmp_path)
    report = json.loads((evidence_dir / "diversity_report.json").read_text())
    assert report["status"] == "PASS"
    assert report["duplicate_openings_within_cell"] == 0
    assert report["duplicate_task_ids"] == 0


def test_gate_evaluates_generated_pool_valid(tmp_path: Path) -> None:
    _, data_dir, _ = _run_small(tmp_path)
    tasks = [
        json.loads(line)["task"]
        for line in (data_dir / "tasks.jsonl").read_text().splitlines()
        if line.strip()
    ]
    from agentic_gov.schemas.task import CanonicalTask

    pool_report = gate.evaluate_pool([CanonicalTask.model_validate(t) for t in tasks])
    gate.assert_pool_valid(pool_report)
    assert pool_report.summary()["verdict_counts"]["valid"] == 36


def test_pilot_families_are_marked_never_holdout(tmp_path: Path) -> None:
    _, _, evidence_dir = _run_small(tmp_path)
    payload = json.loads((evidence_dir / "pilot_families.json").read_text())
    assert payload["permanently_excluded_from_holdout"] is True
    families = payload["families"]
    assert len(families) >= 12
    assert all(entry["permanently_excluded_from_holdout"] is True for entry in families.values())
    assert all(len(entry["task_ids"]) >= 1 for entry in families.values())
    # same family <=> same level (difficulty is a family function)
    for family_id, entry in families.items():
        assert "difficulty_level" in entry


def test_build_with_bank_not_linked_is_not_a_ladder_trigger() -> None:
    """Addendum A4: bank_not_linked must not be a primary Escalate trigger."""
    for (task_type, terminal), levels in gen.LADDER.items():
        for level, templates in levels.items():
            for template in templates:
                if terminal == "Escalate":
                    assert template.boundary_id != "BD-C7", (task_type, level, template.template_id)


def test_fixture_recipes_carry_training_supply_fields() -> None:
    recipes = gen.build_fixture_recipes()
    for task_type, rows in recipes["recipes"].items():
        for row in rows:
            assert "trigger_family" in row
            assert isinstance(row["training_rows_base_plus_booster"], int)
            assert row["training_rows_base_plus_booster"] >= 0
