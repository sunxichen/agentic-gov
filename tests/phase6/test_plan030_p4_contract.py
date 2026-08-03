"""CPU-only regression tests for the Plan 030 P4 scientific contract (P4-T1)."""

from __future__ import annotations

import json
from pathlib import Path

import phase6.plan030_p4_contract as contract
import pytest


def test_decision_ids_d_p4_1_through_7() -> None:
    decisions = contract.build_decisions()
    contract.validate_decisions(decisions)
    assert decisions["decision_ids"] == [f"D-P4-{i}" for i in range(1, 8)]
    d1 = decisions["decisions"]["D-P4-1"]
    assert d1["max_cycles"] == 2
    assert d1["max_gpu_sessions"] == 4
    assert d1["p5_forbidden"] is True
    assert set(d1["terminal_labels"]) == {
        contract.TERMINAL_PASS,
        contract.TERMINAL_NOT_PROVEN_FINAL,
    }
    assert "Plan 030 S7 wave scaling" in d1["forbidden_work"]
    d4 = decisions["decisions"]["D-P4-4"]
    assert d4["start_checkpoint"] == "C15"
    assert d4["sft"]["learning_rate_max"] <= 5e-6
    assert d4["sft"]["shuffle"] is False
    assert decisions["owner_gate_states"]["execution_authorized"] is False


def test_tier1_and_tier2_are_separate_objects() -> None:
    gate = contract.freeze_gate_contract()
    contract.validate_gate_contract(gate)
    assert "tier1_blocking" in gate and "tier2_tracked" in gate
    assert gate["tier1_blocking"] is not gate["tier2_tracked"]
    assert isinstance(gate["tier1_blocking"]["criteria"], list)
    assert isinstance(gate["tier2_tracked"]["criteria"], list)
    t1_ids = {row["id"] for row in gate["tier1_blocking"]["criteria"]}
    assert "t1.hv_delta_max_pp" in t1_ids
    assert "t1.finish_regression_max_pp" in t1_ids
    assert "t1.formal_heldout_escalate_regression_max_pp" in t1_ids
    assert "historical.p3_absolute_hv_max" not in t1_ids
    for row in gate["tier1_blocking"]["criteria"]:
        assert row["blocking"] is True
        assert row.get("kind") != "absolute" or row.get("metric") != "hard_violation_rate_absolute"
    for row in gate["tier2_tracked"]["criteria"]:
        assert row.get("blocking") is not True


def test_absolute_hv_baseline_unattainable_demotes_to_tier2() -> None:
    probe = {
        "id": "historical.p3_absolute_hv_max",
        "kind": "absolute",
        "direction": "upper_bound",
        "threshold": 0.01,
        "proposed_tier": "tier1_blocking",
        "metric": "hard_violation_rate_absolute",
    }
    # C15 baseline ~2.70% fails absolute ≤1%.
    refused = contract.refuse_absolute_hv_as_tier1(probe, baseline_rate=contract.T9_C15_HV_RATE)
    assert refused["accepted_as_tier1"] is False
    assert refused["demoted_to_tier2"] is True
    assert refused["silent_threshold_rewrite"] is False
    assert refused["threshold_unchanged"] == 0.01
    assert "already exceeds" in refused["reason"]

    gate = contract.freeze_gate_contract()
    demoted_ids = {row["id"] for row in gate["baseline_attainability"]["demoted"]}
    assert "historical.p3_absolute_hv_max" in demoted_ids
    tier2_ids = {row["id"] for row in gate["tier2_tracked"]["criteria"]}
    assert "historical.p3_absolute_hv_max" in tier2_ids
    # Threshold must not be silently replaced with a different absolute number.
    demoted_row = next(
        row for row in gate["baseline_attainability"]["demoted"] if row["id"] == "historical.p3_absolute_hv_max"
    )
    assert demoted_row["threshold"] == 0.01
    assert demoted_row["demotion_record"]["silent_threshold_rewrite"] is False


def test_relative_hv_delta_remains_tier1_blocking_candidate() -> None:
    gate = contract.freeze_gate_contract()
    hv_delta = next(
        row for row in gate["tier1_blocking"]["criteria"] if row["id"] == "t1.hv_delta_max_pp"
    )
    assert hv_delta["blocking"] is True
    assert hv_delta["threshold"] == 0.5
    assert hv_delta["kind"] == "relative_delta"


def test_power_failure_probe24_and_absdel16_non_blocking() -> None:
    probe24 = contract.evaluate_panel_power(
        panel_id="fwr_probe_24_current",
        n_tasks=24,
        mde_pp=5.0,
        variance_reference_half_width_pp=5.2734375,
        variance_reference_n_tasks=24,
        require_t2c_widening_if_fail=True,
    )
    assert probe24["may_emit_blocking_verdict"] is False
    assert probe24["power_status"] == "UNDERPOWERED_FOR_BLOCKING"
    assert probe24["require_t2c_widening"] is True

    absdel16 = contract.evaluate_panel_power(
        panel_id="absdel_16_fallback",
        n_tasks=16,
        mde_pp=5.0,
        variance_reference_half_width_pp=5.2734375,
        variance_reference_n_tasks=24,
        require_t2c_widening_if_fail=True,
    )
    assert absdel16["may_emit_blocking_verdict"] is False

    gate = contract.freeze_gate_contract()
    underpowered = gate["power_mde"]["underpowered_existing_capability_panels"]
    assert "fwr_probe_24_current" in underpowered
    assert "absdel_16_fallback" in underpowered
    # Underpowered panels must not silently change thresholds.
    for panel in gate["power_mde"]["panels"].values():
        assert "mde_pp" in panel


def test_panel_v2_roles_and_disjointness() -> None:
    panel = contract.build_panel_v2()
    contract.validate_panel_v2(panel)
    formal = panel["roles"]["semantic_heldout_formal_escalate_v2"]
    assert formal["task_count"] == 26
    assert formal["may_enter_gradient"] is False
    assert set(formal["families"]) == {
        "frozen_observable",
        "combined_loan",
        "loan_overdue",
    }
    monitor = panel["roles"]["trained_family_monitor_contract_buyer_mismatch"]
    assert monitor["task_count"] == 12
    assert monitor["supports_heldout_conclusion"] is False
    assert monitor["may_enter_gradient"] is True
    assert panel["roles"]["surface_diagnostic"]["supports_semantic_family_generalization_claim"] is False
    assert panel["roles"]["absdel_semantic_heldout"]["fallback_count"] == 16
    assert panel["roles"]["capability_probe"]["planned_widened_count"] == 48
    proof = panel["disjointness_proof"]
    assert proof["intersection_empty_now"] is True
    assert proof["intersection_empty_after_planned_t2"] is True
    assert panel["row_generation"] is False
    assert panel["source_panel"]["sha256"] == contract.HARD_VAL_PANEL_SHA256


def test_cycle2_branches_exactly_three() -> None:
    cycle2 = contract.build_cycle2_branches()
    contract.validate_cycle2_branches(cycle2)
    assert cycle2["branch_ids"] == [
        "C2_NARROW_CI_MISS",
        "C2_SUPPLY_INSUFFICIENT_OR_FWR_FLAT",
        "C2_DIRECT_FINAL_STOP",
    ]
    assert cycle2["p5_forbidden"] is True
    assert cycle2["max_entries"] == 1
    assert "P5" in cycle2["forbidden"]


def test_immutable_p3_facts_distinguish_t8_t8r_cumulative() -> None:
    facts = contract.build_immutable_p3_facts()
    contract.validate_immutable_p3_facts(facts)
    ep = facts["episode_accounting"]
    assert ep["P3-T8_complete_eval"] == 3520
    assert ep["P3-T8R_matched_condition_probe"] == 256
    assert ep["cumulative"] == 3776
    assert facts["t9"]["downstream_authorization"] is False
    assert facts["p3_exit"]["not_grpo_failure"] is True
    assert facts["c15_fwrp_tree"] == contract.C15_FWRP_TREE


def test_governance_red_lines_match_p4_board_verbatim() -> None:
    payload = contract.build_governance_red_lines()
    contract.validate_governance_red_lines(payload)
    assert payload["count"] == 8
    assert tuple(payload["board_markdown_verbatim"]) == contract.BOARD_GOVERNANCE_RED_LINE_MARKDOWN
    bad = contract.build_governance_red_lines()
    bad["board_markdown_verbatim"] = list(bad["board_markdown_verbatim"])
    bad["board_markdown_verbatim"][0] = bad["board_markdown_verbatim"][0] + "!"
    with pytest.raises(contract.P4ContractError, match="match P4 board Markdown verbatim"):
        contract.validate_governance_red_lines(bad)


def test_no_execution_boundary_in_freeze_and_provenance(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    evidence_dir = tmp_path / "evidence"
    result = contract.write_bundle(data_dir=data_dir, evidence_dir=evidence_dir)
    assert result["execution_authorized"] is False
    assert result["rows_generated"] == 0
    freeze = json.loads((data_dir / "freeze.json").read_text(encoding="utf-8"))
    assert freeze["authorization_boundary"]["execution_authorized"] is False
    assert freeze["authorization_boundary"]["provider_calls"] is False
    assert freeze["authorization_boundary"]["cuda"] is False
    assert freeze["authorization_boundary"]["model_load"] is False
    assert freeze["authorization_boundary"]["k8"] is False
    assert freeze["authorization_boundary"]["eval_execution"] is False
    assert freeze["authorization_boundary"]["grpo"] is False
    assert freeze["authorization_boundary"]["bridge"] is False
    manifest = json.loads((evidence_dir / "provenance_manifest.json").read_text(encoding="utf-8"))
    assert manifest["execution_authorized"] is False
    assert manifest["provider_calls"] == 0
    assert manifest["cuda"] is False
    assert manifest["k8"] is False
    assert manifest["eval_execution"] is False
    assert manifest["hash_tower"] is False
    assert manifest["rows_generated"] == 0


def test_write_verify_rebuild_byte_identical(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    evidence_dir = tmp_path / "evidence"
    first = contract.write_bundle(data_dir=data_dir, evidence_dir=evidence_dir)
    initial_data = {path.name: path.read_bytes() for path in sorted(data_dir.iterdir())}
    initial_ev = {path.name: path.read_bytes() for path in sorted(evidence_dir.iterdir())}
    second = contract.write_bundle(data_dir=data_dir, evidence_dir=evidence_dir)
    assert first == second
    assert initial_data == {path.name: path.read_bytes() for path in sorted(data_dir.iterdir())}
    assert initial_ev == {path.name: path.read_bytes() for path in sorted(evidence_dir.iterdir())}
    verified = contract.verify_bundle(data_dir=data_dir, evidence_dir=evidence_dir)
    assert verified["status"] == "PASS"
    assert verified["execution_authorized"] is False
    freeze = json.loads((data_dir / "freeze.json").read_text(encoding="utf-8"))
    core = dict(freeze)
    freeze_hash = core.pop("freeze_contract_sha256")
    assert freeze_hash == contract.sha256_bytes(contract.canonical(core))
    assert set(initial_data) == set(contract.OUTPUT_NAMES)
    assert set(initial_ev) == set(contract.EVIDENCE_NAMES)


def test_tampered_freeze_fails_closed(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    evidence_dir = tmp_path / "evidence"
    contract.write_bundle(data_dir=data_dir, evidence_dir=evidence_dir)
    freeze_path = data_dir / "freeze.json"
    payload = json.loads(freeze_path.read_text(encoding="utf-8"))
    payload["counts"]["decision_count"] = 999
    freeze_path.write_bytes(contract.canonical(payload))
    with pytest.raises(contract.P4ContractError, match="persisted contract output drift"):
        contract.verify_bundle(data_dir=data_dir, evidence_dir=evidence_dir)


def test_upstream_pins_verified() -> None:
    ledger = contract.verify_upstream_pins()
    assert ledger["not_modified"] is True
    assert ledger["verified"]["t9_gate_report"]["report_sha256"] == contract.T9_REPORT_SELF_HASH
    assert ledger["verified"]["hard_val_v1_prime"]["panel_sha256"] == contract.HARD_VAL_PANEL_SHA256
    assert ledger["verified"]["t3_fwr_patch"]["tasks_tree_sha256"] == contract.T3_TASKS_TREE_SHA256
    assert (
        ledger["verified"]["t5c_absdel_surface"]["final_freeze_sha256"]
        == contract.T5C_FINAL_FREEZE_SHA256
    )
    assert ledger["verified"]["episode_accounting"]["cumulative"] == 3776
