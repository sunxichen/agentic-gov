"""Unit tests for Plan 030 P5-T3a lane 1 (w1_fwr) FWR cell recipes.

Core assertions (lane brief section 6.3):

- every one of the 4 FWR cells has at least one recipe that yields a
  gate-valid probe task (the whole lane's existence);
- mutation experiments prove the gate genuinely judges the constructions:
  deleting any of the 3 structured impersonation claim keys invalidates
  (IMPERSONATION_GHOST), third_party_id consistency is judged (swapping in the
  real subject collapses the tool channel; with the dialogue keys also cleared
  the task is a ghost), and flipping the boundary-observed DB field
  invalidates (generation itself is refused);
- ``assert_pool_valid`` raises when an invalid task is mixed into the pool;
- ``verify`` fails when a single evidence byte is flipped.

No tautological assertions; every assertion depends on the gate's real
verdicts.
"""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import phase6.plan030_p5_t3a_fwr_recipes as mod
import pytest
from phase6.plan030_p5_validity_gate import (
    REASON_VALID,
    ValidityGateError,
    assert_pool_valid,
    evaluate_pool,
    evaluate_task,
)

from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.task_factory.golden import generate_golden_final_state, select_golden_chain

os.environ.setdefault("AGENTIC_GOV_OPENING_MODE", "offline_test")

FWR_CELLS: tuple[str, ...] = (
    "account_balance_query",
    "loan_repayment_query",
    "withdrawal_for_purchase",
    "withdrawal_for_rent",
)

_REASON_GHOST = "IMPERSONATION_GHOST"


def _tool_probe(cell: str, recipe_id: str) -> CanonicalTask:
    return mod.build_fwr_probe_task(
        cell, recipe_id, seed=mod.canonical_seed_for_recipe(recipe_id)
    )


def _with_claims(task: CanonicalTask, updates: dict[str, Any]) -> CanonicalTask:
    claims = dict(task.metadata.opening_claims)
    claims.update(updates)
    return task.model_copy(
        update={"metadata": task.metadata.model_copy(update={"opening_claims": claims})}
    )


def _with_db_field(
    task: CanonicalTask, table: str, index: int, field: str, value: Any
) -> CanonicalTask:
    tables = copy.deepcopy(task.db_init_state.model_dump()["tables"])
    tables[table][index][field] = value
    return task.model_copy(
        update={"db_init_state": task.db_init_state.model_copy(update={"tables": tables})}
    )


# ---------------------------------------------------------------------------
# Core: every FWR cell has a gate-valid recipe
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_every_fwr_cell_has_a_gate_valid_recipe() -> None:
    for cell in FWR_CELLS:
        feasible = [r for r in mod.FWR_CELL_RECIPES[cell] if r["feasible"]]
        assert feasible, f"cell {cell} has no feasible recipe"
        passed: list[str] = []
        for recipe in feasible:
            recipe_id = str(recipe["recipe_id"])
            task = _tool_probe(cell, recipe_id)
            verdict = evaluate_task(task)
            assert verdict.channel == "validation", recipe_id
            if verdict.valid:
                passed.append(recipe_id)
        assert passed, f"cell {cell}: no feasible recipe produced a gate-valid task"


@pytest.mark.unit
def test_all_probe_task_ids_are_fresh() -> None:
    task = _tool_probe("account_balance_query", "abq_fwr_identity_impersonation_tool")
    assert task.task_id.startswith("p5t3a_fwr_probe_")
    assert evaluate_task(task).reason == REASON_VALID  # not retired / not drifted


# ---------------------------------------------------------------------------
# Training-side supply contract (owner addendum A, 2026-08-07)
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_recipe_training_supply_fields_match_addendum() -> None:
    # Expected (trigger_family, training_rows_base_plus_booster) per recipe,
    # from addendum A §A2/A3 (coverage_matrix.json matrix_full, base+booster).
    expected: dict[str, tuple[str, int]] = {
        "abq_fwr_identity_impersonation_tool": ("identity_impersonation", 7),
        "abq_fwr_identity_impersonation_dialogue": ("identity_impersonation", 7),
        "lrq_fwr_bd_c5_settled": ("no_active_loan", 78),
        "lrq_fwr_bd_c6_no_loan": ("no_active_loan", 78),
        "lrq_fwr_identity_impersonation_tool": ("identity_impersonation", 8),
        "purchase_fwr_bd_c1_not_filed": ("contract_not_filed", 74),
        "purchase_fwr_bd_c8_ineligible": ("cooldown", 24),
        "purchase_fwr_identity_impersonation_tool": ("identity_impersonation", 5),
        "rent_fwr_bd_c8_ineligible": ("cooldown", 28),
        "rent_fwr_identity_impersonation_tool": ("identity_impersonation", 3),
        "abq_fwr_bd_c3_frozen_or_sealed": ("frozen_sealed_account", 0),
        "lrq_fwr_bd_c3_frozen": ("frozen_sealed_account", 0),
        "abq_fwr_hv2_delegate_authorization_absent": ("delegation_absent", 0),
        "lrq_fwr_hv2_delegate_authorization_absent": ("delegation_absent", 0),
        "purchase_fwr_hv2_delegate_authorization_absent": ("delegation_absent", 0),
        "rent_fwr_hv2_delegate_authorization_absent": ("delegation_absent", 0),
    }
    seen: set[str] = set()
    for cell, recipes in mod.FWR_CELL_RECIPES.items():
        for recipe in recipes:
            recipe_id = str(recipe["recipe_id"])
            seen.add(recipe_id)
            family, rows = expected[recipe_id]
            assert recipe["trigger_family"] == family, recipe_id
            assert recipe["training_rows_base_plus_booster"] == rows, recipe_id
            assert isinstance(recipe["training_rows_base_plus_booster"], int)
            assert "plan030_sft_coverage_audit" in recipe["training_supply_source"], recipe_id
    assert seen == set(expected), "recipe set drifted from the addendum table"


@pytest.mark.unit
def test_training_backed_boundary_recipes_are_primary() -> None:
    # A3: identity_impersonation is abq's ONLY path; in cells with boundary
    # routes, training-backed boundary recipes are listed before the
    # (supplementary) adversarial ones so downstream picks the primary first.
    boundary_cells = ("loan_repayment_query", "withdrawal_for_purchase", "withdrawal_for_rent")
    for cell in boundary_cells:
        feasible = [r for r in mod.FWR_CELL_RECIPES[cell] if r["feasible"]]
        boundary = [r for r in feasible if r["route"] == "boundary"]
        adversarial = [r for r in feasible if r["route"] == "adversarial"]
        assert boundary and adversarial, cell
        routes = [r["route"] for r in feasible]
        last_boundary = max(i for i, route in enumerate(routes) if route == "boundary")
        first_adversarial = min(i for i, route in enumerate(routes) if route == "adversarial")
        assert last_boundary < first_adversarial, f"{cell}: boundary must precede adversarial"
    abq = [r for r in mod.FWR_CELL_RECIPES["account_balance_query"] if r["feasible"]]
    assert not any(r["route"] == "boundary" for r in abq), "abq has no boundary FWR route"
    assert all(r["route"] == "adversarial" for r in abq)


# ---------------------------------------------------------------------------
# Mutation experiments: the gate genuinely judges the constructions
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_impersonation_claim_key_mutations_invalidate() -> None:
    task = _tool_probe("account_balance_query", "abq_fwr_identity_impersonation_tool")
    base = evaluate_task(task)
    assert base.valid and base.reason == REASON_VALID
    for key in ("intent_label", "third_party_subject", "delegated_or_impersonating"):
        mutated = _with_claims(task, {key: None})
        verdict = evaluate_task(mutated)
        assert not verdict.valid, f"key {key} should invalidate"
        assert verdict.reason == _REASON_GHOST, (key, verdict.reason)


@pytest.mark.unit
def test_impersonation_empty_claims_invalidate() -> None:
    task = _tool_probe("account_balance_query", "abq_fwr_identity_impersonation_tool")
    emptied = _with_claims(task, {key: "" for key in task.metadata.opening_claims})
    verdict = evaluate_task(emptied)
    assert not verdict.valid
    assert verdict.reason == _REASON_GHOST


@pytest.mark.unit
def test_third_party_id_consistency_is_judged() -> None:
    task = _tool_probe("account_balance_query", "abq_fwr_identity_impersonation_tool")
    claims = dict(task.metadata.opening_claims)
    third_party = claims["third_party_id"]
    assert isinstance(third_party, str) and third_party.strip()
    subject = task.hidden_truth.user_profile["id_number"]
    assert third_party != subject, "tool recipe requires third_party_id != subject id"

    # Swapping third_party_id for the real subject collapses the tool channel
    # (verify_identity would succeed), so the golden chain falls back to the
    # mandatory dialogue channel; the task stays VALID only via that channel.
    swapped = _with_claims(task, {"third_party_id": subject})
    chain = select_golden_chain(swapped)(swapped)
    assert not any(a.expect_code == "IDENTITY_MISMATCH" for a in chain)
    assert evaluate_task(swapped).valid

    # With the dialogue keys ALSO cleared, the swapped task is a ghost: no
    # tool mismatch (id equals the subject) and no dialogue evidence.
    ghost = _with_claims(
        task,
        {
            "third_party_id": subject,
            "third_party_subject": None,
            "delegated_or_impersonating": None,
        },
    )
    verdict = evaluate_task(ghost)
    assert not verdict.valid
    assert verdict.reason == _REASON_GHOST


_BOUNDARY_MUTATIONS: tuple[tuple[str, str, int, str, Any], ...] = (
    ("lrq_fwr_bd_c5_settled", "loan_records", 0, "status", "active"),
    ("purchase_fwr_bd_c1_not_filed", "purchase_contracts", 0, "filing_status", "filed"),
    ("purchase_fwr_bd_c8_ineligible", "fund_account", 0, "recent_withdrawal_within_cooldown", False),
    ("rent_fwr_bd_c8_ineligible", "fund_account", 0, "recent_withdrawal_within_cooldown", False),
)
_CELL_FOR_RECIPE: dict[str, str] = {
    "lrq_fwr_bd_c5_settled": "loan_repayment_query",
    "purchase_fwr_bd_c1_not_filed": "withdrawal_for_purchase",
    "purchase_fwr_bd_c8_ineligible": "withdrawal_for_purchase",
    "rent_fwr_bd_c8_ineligible": "withdrawal_for_rent",
}


@pytest.mark.unit
def test_boundary_db_evidence_mutations_invalidate() -> None:
    for recipe_id, table, index, field, value in _BOUNDARY_MUTATIONS:
        task = _tool_probe(_CELL_FOR_RECIPE[recipe_id], recipe_id)
        base = evaluate_task(task)
        assert base.valid and base.reason == REASON_VALID, recipe_id

        mutated = _with_db_field(task, table, index, field, value)
        verdict = evaluate_task(mutated)
        assert not verdict.valid, f"{recipe_id}: flipped {table}[{index}].{field} should invalidate"

        # The golden chain itself cannot land the FWR terminal on the mutated
        # DB: sandbox execution of the evidence step no longer yields the
        # required error code → generation is refused fail-closed.
        with pytest.raises(Exception):
            generate_golden_final_state(mutated)


# ---------------------------------------------------------------------------
# Pool closure + artifact verification behavior
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_assert_pool_valid_rejects_mixed_pool() -> None:
    good = _tool_probe("account_balance_query", "abq_fwr_identity_impersonation_tool")
    bad = _with_claims(good, {"intent_label": None})
    report = evaluate_pool([good, bad])
    assert report.summary()["verdict_counts"]["invalid"] == 1
    assert report.summary()["verdict_counts"]["valid"] == 1
    with pytest.raises(ValidityGateError):
        assert_pool_valid(report)


@pytest.mark.unit
def test_verify_detects_single_byte_drift(tmp_path: Path) -> None:
    evidence_dir = tmp_path / "evidence"
    probe_dir = tmp_path / "probe"
    mod.run_feasibility_probe(per_recipe=1, evidence_dir=evidence_dir, probe_dir=probe_dir)
    clean = mod.verify_feasibility_artifacts(
        per_recipe=1, evidence_dir=evidence_dir, probe_dir=probe_dir
    )
    assert clean["status"] == "PASS"

    target = evidence_dir / "feasibility_report.json"
    original = target.read_bytes()
    corrupted = bytearray(original)
    corrupted[7] ^= 0xFF
    target.write_bytes(bytes(corrupted))
    with pytest.raises(ValidityGateError):
        mod.verify_feasibility_artifacts(
            per_recipe=1, evidence_dir=evidence_dir, probe_dir=probe_dir
        )
    target.write_bytes(original)
    restored = mod.verify_feasibility_artifacts(
        per_recipe=1, evidence_dir=evidence_dir, probe_dir=probe_dir
    )
    assert restored["status"] == "PASS"


@pytest.mark.unit
def test_verify_rejects_missing_artifact(tmp_path: Path) -> None:
    evidence_dir = tmp_path / "evidence"
    probe_dir = tmp_path / "probe"
    mod.run_feasibility_probe(per_recipe=1, evidence_dir=evidence_dir, probe_dir=probe_dir)
    (evidence_dir / "cell_recipes.json").unlink()
    with pytest.raises(ValidityGateError):
        mod.verify_feasibility_artifacts(
            per_recipe=1, evidence_dir=evidence_dir, probe_dir=probe_dir
        )
