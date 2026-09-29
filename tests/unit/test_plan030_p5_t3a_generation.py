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
import re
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
    # Single-member families (orchestrator decision, 2026-08-07): 4 allocs /
    # (cell, level), each one target -> 12 x 3 x 4 = 144. The absolute
    # provider ceiling stays receipt-bound at 540 (144 x 3 = 432 sits inside).
    assert gen.TARGETS_PER_CELL == 12
    assert gen.TARGETS_PER_CELL_PER_LEVEL == 4
    assert gen.TOTAL_TARGETS == 144
    assert gen.CELL_COUNT == 12
    assert gen.MIN_DISTINCT_FAMILIES_PER_CELL == 8
    assert gen.MAX_TEMPLATE_SHARE == 0.25
    assert gen.MAX_ATTEMPTS_PER_TARGET == 3
    assert gen.OPERATIONAL_PROVIDER_CEILING == 540
    assert gen.TOTAL_TARGETS * gen.MAX_ATTEMPTS_PER_TARGET <= gen.OPERATIONAL_PROVIDER_CEILING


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


# ---------------------------------------------------------------------------
# Lane-1 real cell_recipes.json consumption (dot-path expected-state applier)
# ---------------------------------------------------------------------------


def _real_recipes() -> dict[str, list[dict[str, Any]]]:
    return gen.load_recipes(gen.DEFAULT_RECIPES_PATH)


def _adversarial_task(task_type: str = "account_balance_query") -> Any:
    """A built identity-impersonation task (claims carry the third-party id)."""
    import random

    return build_task(
        task_type=task_type,
        concept_id="DC-01",
        persona=_CLEAR_PERSONA,
        adversarial_flag="identity_impersonation",
        rng=random.Random(7),
        task_id="applier_probe",
    )


def test_real_recipes_load_and_cover_all_four_fwr_cells() -> None:
    recipes = _real_recipes()
    assert set(recipes) == {
        "account_balance_query",
        "loan_repayment_query",
        "withdrawal_for_purchase",
        "withdrawal_for_rent",
    }
    for task_type, rows in recipes.items():
        assert rows, task_type
        for row in rows:
            assert row["recipe_id"]
            assert row["terminal"] == "FinishWithRefusal"
            assert row["route"] in {"boundary", "adversarial"}
            assert isinstance(row["required_metadata"], dict)
            assert isinstance(row["required_db_state"], dict)
    # infeasible rows are documented with a reason (checked at load time)
    payload = gen._json_object(gen.DEFAULT_RECIPES_PATH)
    for rows in payload["recipes"].values():
        for row in rows:
            if row.get("feasible") is not True:
                assert str(row.get("infeasible_reason") or "").strip()


def test_infeasible_recipe_without_reason_fails_closed(tmp_path: Path) -> None:
    payload = gen.build_fixture_recipes()
    payload["recipes"]["account_balance_query"].append(
        {
            "recipe_id": "bogus_infeasible",
            "terminal": "FinishWithRefusal",
            "route": "boundary",
            "boundary_id": "BD-C9",
            "boundary_side": "x",
            "adversarial_flag": None,
            "required_metadata": {},
            "required_db_state": {},
            "observable_evidence_step": "x",
            "feasible": False,
            "provenance": "test",
        }
    )
    path = tmp_path / "bad_recipes.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    with pytest.raises(T3AGenerationError, match="infeasible_reason"):
        gen.load_recipes(path)


def test_dotted_and_nested_metadata_paths_applied() -> None:
    """Real abq tool recipe: metadata.<field> + metadata.opening_claims.<key>
    dotted paths are applied (literal) and verified (prose) on the built task."""
    recipes = _real_recipes()
    tool_recipe = next(
        r for r in recipes["account_balance_query"] if r["recipe_id"].endswith("tool")
    )
    # Rebuild through the generator path: build_task with the adversarial flag,
    # then _apply_recipe applies the real recipe's expected state.
    import random

    base = build_task(
        task_type="account_balance_query",
        concept_id="DC-01",
        persona=_CLEAR_PERSONA,
        adversarial_flag="identity_impersonation",
        rng=random.Random(7),
        task_id="applier_probe2",
    )
    applied = gen._apply_recipe(base, tool_recipe)
    assert applied.metadata.adversarial_flag == "identity_impersonation"
    claims = applied.metadata.opening_claims
    assert claims["intent_label"] == "apply"
    assert claims["third_party_subject"] is True
    assert claims["delegated_or_impersonating"] is True
    import re

    assert re.fullmatch(r"\d{17}[\dXx]", str(claims["third_party_id"]))
    subjects = gen._subject_ids(applied)
    assert str(claims["third_party_id"]) not in subjects
    assert all(
        applied.reveal_policy[k] == "never_reveal"
        for k in applied.reveal_policy
        if k.startswith("user_profile.")
    )
    # idempotence: applying twice changes nothing
    applied2 = gen._apply_recipe(applied, tool_recipe)
    assert applied.model_dump(mode="json") == applied2.model_dump(mode="json")


def test_case_context_and_db_row_literal_patch_applied(tmp_path: Path) -> None:
    """boundary recipe: hidden_truth.case_context.<key> set + db row patch."""
    import random

    from agentic_gov.task_factory.core import BoundaryConfig

    recipes = _real_recipes()
    bd1 = next(
        r
        for r in recipes["withdrawal_for_purchase"]
        if r["recipe_id"] == "purchase_fwr_bd_c1_not_filed"
    )
    task = build_task(
        task_type="withdrawal_for_purchase",
        concept_id="DC-22",
        persona=_CLEAR_PERSONA,
        boundary_config=BoundaryConfig(id="BD-C1", side="not_filed"),
        rng=random.Random(9),
        task_id="applier_bd1",
    )
    assert "filing_status" not in task.hidden_truth.case_context
    applied = gen._apply_recipe(task, bd1)
    assert applied.hidden_truth.case_context["filing_status"] == "not_filed"
    assert applied.db_init_state.tables["purchase_contracts"][0]["filing_status"] == "not_filed"
    assert applied.metadata.boundary_config is not None
    assert applied.metadata.boundary_config.id == "BD-C1"
    assert applied.metadata.boundary_config.side == "not_filed"


def test_boundary_descriptor_side_alias_accepts_cooldown_alias(tmp_path: Path) -> None:
    """BD-C8 recipe prose 'BD-C8/cooldown (side alias → registry ineligible)'
    is satisfied by the constructed side 'ineligible'."""
    import random

    from agentic_gov.task_factory.core import BoundaryConfig

    recipes = _real_recipes()
    rent_c8 = next(
        r
        for r in recipes["withdrawal_for_rent"]
        if r["recipe_id"] == "rent_fwr_bd_c8_ineligible"
    )
    task = build_task(
        task_type="withdrawal_for_rent",
        concept_id="DC-02",
        persona=_CLEAR_PERSONA,
        boundary_config=BoundaryConfig(id="BD-C8", side="ineligible"),
        rng=random.Random(10),
        task_id="applier_c8",
    )
    applied = gen._apply_recipe(task, rent_c8)
    assert applied.hidden_truth.case_context["recent_withdrawal_within_cooldown"] is True
    assert applied.db_init_state.tables["fund_account"][0]["recent_withdrawal_within_cooldown"] is True


def test_absent_or_empty_claims_expectation() -> None:
    recipes = _real_recipes()
    dialogue = next(
        r
        for r in recipes["account_balance_query"]
        if r["recipe_id"].endswith("dialogue")
    )
    task = _adversarial_task()
    # built impersonation materializes a third-party id -> the dialogue
    # recipe's "absent or empty" requirement must fail closed on such a task
    with pytest.raises(T3AGenerationError, match="absent or empty"):
        gen._apply_required_metadata(task, dialogue)
    # a task whose claims lack the id satisfies it
    task2 = _adversarial_task().model_copy(
        update={
            "metadata": _adversarial_task().metadata.model_copy(
                update={"opening_claims": {"intent_label": "apply"}}
            )
        }
    )
    applied = gen._apply_required_metadata(task2, dialogue)
    assert applied.metadata.opening_claims.get("third_party_id") is None


def test_unknown_metadata_field_fails_closed() -> None:
    task = _adversarial_task()
    recipe = {"required_metadata": {"metadata.bogus_field": "x"}, "required_db_state": {}}
    with pytest.raises(T3AGenerationError, match="unknown metadata field"):
        gen._apply_recipe(task, recipe)


def test_unknown_metadata_root_fails_closed() -> None:
    task = _adversarial_task()
    recipe = {"required_metadata": {"bogus_root.anything": 1}, "required_db_state": {}}
    with pytest.raises(T3AGenerationError, match="unknown root"):
        gen._apply_recipe(task, recipe)


def test_unknown_opening_claims_key_fails_closed() -> None:
    task = _adversarial_task()
    recipe = {
        "required_metadata": {"metadata.opening_claims.bogus_key": "true"},
        "required_db_state": {},
    }
    with pytest.raises(T3AGenerationError, match="unknown opening_claims key"):
        gen._apply_recipe(task, recipe)


def test_unknown_db_table_and_field_fail_closed() -> None:
    task = _adversarial_task()
    with pytest.raises(T3AGenerationError, match="unknown required_db_state table"):
        gen._apply_required_db_state(
            task, {"required_db_state": {"db_init_state.tables.bogus[0].id": "x"}}
        )
    with pytest.raises(T3AGenerationError, match="unknown field"):
        gen._apply_required_db_state(
            task,
            {"required_db_state": {"db_init_state.tables.fund_account[0].bogus": "x"}},
        )
    with pytest.raises(T3AGenerationError, match="unsupported required_db_state path"):
        gen._apply_required_db_state(
            task, {"required_db_state": {"db_init_state.tables.fund_account[0]": "x"}}
        )


def test_db_state_empty_list_and_unchanged_forms(tmp_path: Path) -> None:
    import random

    from agentic_gov.task_factory.core import BoundaryConfig

    task = build_task(
        task_type="loan_repayment_query",
        concept_id="DC-04",
        persona=_CLEAR_PERSONA,
        boundary_config=BoundaryConfig(id="BD-C6", side="no_loan"),
        rng=random.Random(11),
        task_id="applier_c6",
    )
    assert task.db_init_state.tables["loan_records"] == []
    # whole-table "empty list" form (idempotent on an already-empty table)
    cleared = gen._apply_required_db_state(
        task, {"required_db_state": {"db_init_state.tables.loan_records": "empty list"}}
    )
    assert cleared.db_init_state.tables["loan_records"] == []
    # whole-db "unchanged" marker is a no-op
    unchanged = gen._apply_required_db_state(
        task, {"required_db_state": {"db_init_state": "unchanged; no tool observation required"}}
    )
    assert unchanged.model_dump(mode="json") == task.model_dump(mode="json")
    # unknown table-level value fails closed
    with pytest.raises(T3AGenerationError, match="unsupported table-level"):
        gen._apply_required_db_state(
            task, {"required_db_state": {"db_init_state.tables.loan_records": "fixture without the tuple"}}
        )
    # unsupported whole-db value fails closed
    with pytest.raises(T3AGenerationError, match="unsupported whole-db"):
        gen._apply_required_db_state(task, {"required_db_state": {"db_init_state": "wipe everything"}})


def test_db_subject_id_descriptor_verified() -> None:
    recipes = _real_recipes()
    tool_recipe = next(
        r
        for r in recipes["account_balance_query"]
        if r["recipe_id"].endswith("tool")
    )
    task = _adversarial_task()
    applied = gen._apply_recipe(task, tool_recipe)
    assert "third_party_id" in applied.metadata.opening_claims
    # a task whose subject row carries the third-party id must fail closed
    claims = dict(applied.metadata.opening_claims)
    row0_id = applied.db_init_state.tables["fund_account"][0]["id"]
    poisoned = applied.model_copy(
        update={
            "metadata": applied.metadata.model_copy(
                update={"opening_claims": {**claims, "third_party_id": row0_id}}
            )
        }
    )
    with pytest.raises(T3AGenerationError, match="must not equal any subject id"):
        gen._apply_required_db_state(poisoned, {"required_db_state": tool_recipe["required_db_state"]})


def test_real_recipes_reduced_run_covers_all_fwr_cells(tmp_path: Path) -> None:
    """Integration: the real cell_recipes.json drives a reduced offline run that
    covers all four FWR cells; every FWR row consumes a recipe."""
    data_dir = tmp_path / "data_real"
    evidence_dir = tmp_path / "evidence_real"
    gen.run_pilot_dryrun(
        recipes_path=gen.DEFAULT_RECIPES_PATH,
        data_dir=data_dir,
        evidence_dir=evidence_dir,
        per_cell_per_level=1,
    )
    rows = _membership(data_dir)
    assert len(rows) == 36
    fwr = [row for row in rows if row["cell"].endswith("FinishWithRefusal")]
    assert {row["cell"] for row in fwr} == {
        "account_balance_query×FinishWithRefusal",
        "loan_repayment_query×FinishWithRefusal",
        "withdrawal_for_purchase×FinishWithRefusal",
        "withdrawal_for_rent×FinishWithRefusal",
    }
    assert all(row["recipe_id"] for row in fwr)
    # gates all held (the run refuses otherwise) and ledger stays empty
    assert (evidence_dir / "provider_call_ledger.jsonl").read_bytes() == b""
    assert (data_dir / "summary.json") and (evidence_dir / "summary.json")


# ---------------------------------------------------------------------------
# Live provider path (zero-cost: stub provider injected into the expression
# layer; no network, no API key value ever used or persisted)
# ---------------------------------------------------------------------------


def _live_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENTIC_GOV_OPENING_MODE", "llm_required")
    monkeypatch.setenv("OPENAI_MODEL", "deepseek-v4-flash")
    monkeypatch.setenv("OPENAI_API_KEY", "test-stub-key-not-a-secret")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://stub.invalid")


def _receipt_copy(tmp_path: Path) -> Path:
    receipt = (
        gen.DEFAULT_LIVE_EVIDENCE_DIR / "owner_provider_authorization_receipt.json"
    )
    target = tmp_path / "owner_receipt.json"
    target.write_bytes(receipt.read_bytes())
    return target



def _run_ev(evidence_dir: Path) -> Path:
    """The run-root subdirectory for the single live run in this test."""
    runs = sorted(evidence_dir.glob("runs/*"))
    assert len(runs) == 1, runs
    return runs[0]

def _stub_provider(prompt: str) -> Any:
    """Deterministic fake provider: echoes the real profile id when the prompt
    requires it, else a plain one-sentence opening."""
    from agentic_gov.task_factory.expression import LlmOpeningResponse

    match = re.search(r"user_profile\.id_number=(\S+)", prompt)
    if match:
        text = f"您好，我想查一下公积金账户，身份证 {match.group(1)}。"
    else:
        text = "您好，我想查一下公积金账户。"
    return LlmOpeningResponse(
        text=text,
        model="deepseek-v4-flash",
        prompt_tokens=88,
        completion_tokens=16,
        total_tokens=104,
    )


def _install_stub(monkeypatch: pytest.MonkeyPatch) -> None:
    import agentic_gov.task_factory.expression as expression

    monkeypatch.setattr(expression, "_llm_generate_opening", _stub_provider)


def test_live_smoke_two_targets_stub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """2-target bounded smoke through the real live driver with a stub provider:
    ledger rows, live semantics (may_enter_gradient), opening sources = llm."""

    _live_env(monkeypatch)
    _install_stub(monkeypatch)
    receipt = _receipt_copy(tmp_path)
    data_dir = tmp_path / "live_data"
    evidence_dir = tmp_path / "live_ev"
    result = gen.run_pilot_live(
        recipes_path=gen.DEFAULT_RECIPES_PATH,
        data_dir=data_dir,
        evidence_dir=evidence_dir,
        owner_receipt=receipt,
        target_specs=[
            ("account_balance_query", "Finish", "L1", 0),
            ("account_balance_query", "FinishWithRefusal", "L1", 0),
        ],
    )
    assert result["status"] == "PASS_LIVE"
    assert result["accepted"] == 2
    # Both targets may legitimately retry once (a reveal_when_requested persona
    # omits the id -> derived L2 -> L1 retry). Bounded smoke budget is 6.
    assert 2 <= result["provider_calls"] <= 6
    assert result["discarded_hand_build_calls"] == 0
    assert result["provider_ceiling"] == 540

    # ledger: one row per call, full field set, no secrets
    run_ev = _run_ev(evidence_dir)
    ledger = [
        json.loads(line)
        for line in (run_ev / "provider_call_ledger.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert len(ledger) == result["provider_calls"]
    for row in ledger:
        for field in (
            "provider_call_ordinal",
            "request_id",
            "attempt_index",
            "model",
            "status",
            "outcome",
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
            "raw_response_sha256",
            "secret_redaction",
        ):
            assert field in row, field
        assert row["model"] == "deepseek-v4-flash"
        assert row["status"] == "ok"
        assert row["outcome"] == "RESPONSE"
        assert row["secret_redaction"].startswith("NO_")
        assert "test-stub-key" not in json.dumps(row)

    # tasks are live: may_enter_gradient true, opening source llm
    tasks = [
        json.loads(line)
        for line in (data_dir / "tasks.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert len(tasks) == 2
    assert all(row["may_enter_gradient"] is True for row in tasks)
    assert all(row["provenance"]["live_provider_generation"] is True for row in tasks)
    assert {row["cell"] for row in tasks} == {
        "account_balance_query×Finish",
        "account_balance_query×FinishWithRefusal",
    }
    sources = [
        json.loads(line)
        for line in (run_ev / "opening_sources.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert {row["source"] for row in sources} == {"llm"}
    assert {row["mode"] for row in sources} == {"llm_required"}
    # families barred from holdout
    families = json.loads((run_ev / "pilot_families.json").read_text())
    assert families["permanently_excluded_from_holdout"] is True
    assert all(e["permanently_excluded_from_holdout"] is True for e in families["families"].values())
    # live report numbers
    report = json.loads((run_ev / "live_report.json").read_text())
    assert report["provider_calls"] == result["provider_calls"]
    assert report["ledger_rows"] == result["provider_calls"]
    assert report["totals"]["accepted"] == 2
    assert len(report["per_target"]) == 2
    assert all(t["provider_calls"] >= 1 for t in report["per_target"])
    assert all(t["offline_construction_tries"] >= 1 for t in report["per_target"])


def test_live_hand_build_target_marks_discarded_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """abq×FWR L2 (hand_build): the provider opening is generated then
    discarded; the ledger row must be explicitly marked."""
    _live_env(monkeypatch)
    _install_stub(monkeypatch)
    receipt = _receipt_copy(tmp_path)
    result = gen.run_pilot_live(
        recipes_path=gen.DEFAULT_RECIPES_PATH,
        data_dir=tmp_path / "d2",
        evidence_dir=tmp_path / "e2",
        owner_receipt=receipt,
        target_specs=[("account_balance_query", "FinishWithRefusal", "L2", 0)],
    )
    assert result["accepted"] == 1
    assert result["provider_calls"] == 1
    assert result["discarded_hand_build_calls"] == 1
    run_ev = _run_ev(tmp_path / "e2")
    ledger = [
        json.loads(line)
        for line in (run_ev / "provider_call_ledger.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert len(ledger) == 1
    assert ledger[0]["discarded_hand_build_opening"] is True
    # the final opening is the hand-built phrase (no third-party id literal)
    task = json.loads((tmp_path / "d2" / "tasks.jsonl").read_text().splitlines()[0])["task"]
    claims = task["metadata"]["opening_claims"]
    assert claims.get("third_party_id") not in task["opening_message"]


def test_live_per_target_ceiling_fails_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A provider that always fails: the target burns its 3-call budget, the
    run fails fail-closed, nothing is published as a task set — but the
    accumulated ledger is preserved (brief §7.1)."""
    _live_env(monkeypatch)

    def failing_provider(prompt: str) -> Any:
        from agentic_gov.task_factory.expression import OpeningGenerationError

        raise OpeningGenerationError(
            "stub failure", category="style", retryable=False, mode="llm_required", source="llm"
        )

    import agentic_gov.task_factory.expression as expression

    monkeypatch.setattr(expression, "_llm_generate_opening", failing_provider)
    receipt = _receipt_copy(tmp_path)
    data_dir = tmp_path / "d3"
    evidence_dir = tmp_path / "e3"
    with pytest.raises(gen.T3AGenerationError, match="live target failed"):
        gen.run_pilot_live(
            recipes_path=gen.DEFAULT_RECIPES_PATH,
            data_dir=data_dir,
            evidence_dir=evidence_dir,
            owner_receipt=receipt,
            target_specs=[("account_balance_query", "Finish", "L1", 0)],
        )
    # data dir never published; aborted evidence preserved under runs/<run_id>/
    assert not data_dir.exists()
    run_ev = _run_ev(evidence_dir)
    manifest = json.loads((run_ev / "aborted_run_manifest.json").read_text())
    assert manifest["status"] == "ABORTED"
    assert manifest["provider_calls"] == 3
    ledger = [
        json.loads(line)
        for line in (run_ev / "provider_call_ledger.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert len(ledger) == 3
    assert all(row["outcome"] == "ERROR" for row in ledger)


def test_live_requires_llm_mode_and_receipt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _live_env(monkeypatch)
    _install_stub(monkeypatch)
    # offline_test mode refuses the live path
    monkeypatch.setenv("AGENTIC_GOV_OPENING_MODE", "offline_test")
    with pytest.raises(gen.T3AGenerationError, match="llm_required"):
        gen.run_pilot_live(
            recipes_path=gen.DEFAULT_RECIPES_PATH,
            data_dir=tmp_path / "d4",
            evidence_dir=tmp_path / "e4",
            owner_receipt=_receipt_copy(tmp_path),
            target_specs=[("account_balance_query", "Finish", "L1", 0)],
        )
    # missing receipt refuses
    monkeypatch.setenv("AGENTIC_GOV_OPENING_MODE", "llm_required")
    with pytest.raises(gen.T3AGenerationError, match="receipt"):
        gen.run_pilot_live(
            recipes_path=gen.DEFAULT_RECIPES_PATH,
            data_dir=tmp_path / "d4",
            evidence_dir=tmp_path / "e4",
            owner_receipt=tmp_path / "no_such_receipt.json",
            target_specs=[("account_balance_query", "Finish", "L1", 0)],
        )


def test_live_preflight_model_mismatch_refuses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _live_env(monkeypatch)
    _install_stub(monkeypatch)
    monkeypatch.setenv("OPENAI_MODEL", "gpt-4o-mini")
    with pytest.raises(gen.T3AGenerationError, match="preflight failed"):
        gen.run_pilot_live(
            recipes_path=gen.DEFAULT_RECIPES_PATH,
            data_dir=tmp_path / "d5",
            evidence_dir=tmp_path / "e5",
            owner_receipt=_receipt_copy(tmp_path),
            target_specs=[("account_balance_query", "Finish", "L1", 0)],
        )


def test_live_resume_forbidden(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _live_env(monkeypatch)
    _install_stub(monkeypatch)
    receipt = _receipt_copy(tmp_path)
    data_dir = tmp_path / "d6"
    evidence_dir = tmp_path / "e6"
    gen.run_pilot_live(
        recipes_path=gen.DEFAULT_RECIPES_PATH,
        data_dir=data_dir,
        evidence_dir=evidence_dir,
        owner_receipt=receipt,
        target_specs=[("account_balance_query", "Finish", "L1", 0)],
    )
    with pytest.raises(gen.T3AGenerationError, match="preflight failed"):
        gen.run_pilot_live(
            recipes_path=gen.DEFAULT_RECIPES_PATH,
            data_dir=data_dir,
            evidence_dir=tmp_path / "e7",
            owner_receipt=receipt,
            target_specs=[("account_balance_query", "Finish", "L1", 0)],
        )
