"""CPU-only regression tests for Plan 030 P4-T2C eval panel widening contract."""

from __future__ import annotations

import json
from pathlib import Path

import phase6.plan030_p4_t2c_eval_widening as t2c
import pytest


def test_existing_reference_integrity() -> None:
    existing = t2c.build_existing_panel_references()
    t2c.validate_existing_panel_references(existing)
    probe = existing["fwr_capability_probe_24"]
    assert probe["task_count"] == 24
    assert len(probe["task_ids"]) == 24
    assert probe["membership"]["sha256"] == t2c.PROBE24_MEMBERSHIP_SHA256
    assert probe["membership"]["path"].endswith("admitted_fwr_24.jsonl")
    assert probe["rows_fabricated_in_t2c"] is False
    assert probe["may_enter_gradient"] is False
    assert set(probe["families"]) == {
        "contract_not_filed",
        "cooldown",
        "no_active_loan",
    }

    absdel = existing["absdel_semantic_heldout_16"]
    assert absdel["task_count"] == 16
    assert absdel["accepted_task_freeze"]["final_freeze_sha256"] == t2c.T5C_FINAL_FREEZE_SHA256
    assert absdel["semantic_family_id"] == t2c.ABSDEL_FAMILY
    assert absdel["rows_fabricated_in_t2c"] is False
    assert absdel["may_enter_gradient"] is False

    formal = existing["formal_heldout_escalate_v2_26"]
    assert formal["task_count"] == 26
    assert formal["modified_by_t2c"] is False
    assert formal["widened_by_t2c"] is False


def test_planned_vs_generated_distinction() -> None:
    planned = t2c.build_planned_additions()
    t2c.validate_planned_additions(planned)
    assert planned["status"] == "PLANNED_NOT_GENERATED_NOT_FROZEN"
    assert planned["rows_generated"] == 0
    assert planned["rows_fabricated"] is False
    assert planned["target_panels_claimed_to_exist"] is False
    assert planned["templates_forbidden"] is True
    for key in ("probe_planned_new_24", "absdel_planned_new_16"):
        block = planned[key]
        assert block["generated"] is False
        assert block["frozen"] is False
        assert block["materialized_rows"] == []
        assert block["materialized_task_ids"] == []
    assert planned["probe_planned_new_24"]["planned_count"] == 24
    assert planned["absdel_planned_new_16"]["planned_count"] == 16


def test_disjointness_contract_intent() -> None:
    proof = t2c.build_disjointness_proof()
    t2c.validate_disjointness_proof(proof)
    mech = proof["mechanical_family_intersections"]
    assert mech["absdel_disjoint_from_gradient_now"] is True
    assert mech["absdel_disjoint_from_planned_t2"] is True
    assert mech["formal_heldout_disjoint_from_gradient_now"] is True
    assert mech["formal_heldout_disjoint_from_planned_t2"] is True
    assert proof["planned_new_rows_materialized"] is False
    assert proof["training_membership_modified"] is False
    assert proof["bridge_modified"] is False
    assert proof["runtime_modified"] is False
    # Existing probe is trained-family capability (family overlap with gradient expected).
    assert set(proof["existing_panels"]["probe_24_families"]) == set(t2c.EXISTING_PROBE_FAMILIES)
    assert proof["existing_panels"]["probe_24_eval_only"] is True
    # Planned additions require surface/task disjointness against gradient + T2 intent.
    probe_constraints = proof["planned_additions_constraints"]["probe_new_24"]
    assert probe_constraints["materialized"] is False
    assert probe_constraints["may_enter_gradient"] is False
    assert "every current P3 gradient task_id and training surface instance" in (
        probe_constraints["must_be_disjoint_from"]
    )


def test_provider_no_row_boundary() -> None:
    gate = t2c.build_provider_gate()
    t2c.validate_provider_gate(gate)
    assert gate["status"] == t2c.STATUS_BLOCKED
    assert gate["provider_calls"] == 0
    assert gate["rows_generated"] == 0
    assert gate["k8_executed"] is False
    assert gate["eval_executed"] is False
    assert gate["generation_authorized"] is False
    assert gate["refuse_closed"] is True
    with pytest.raises(t2c.T2CEvalError, match="BLOCKED_PENDING_OWNER_GENERATION_APPROVAL"):
        t2c.refuse_generation_without_owner_receipt()


def test_no_k8_no_eval_in_schedule_and_freeze(tmp_path: Path) -> None:
    schedule = t2c.build_schedule_schema()
    t2c.validate_schedule_schema(schedule)
    assert schedule["k8_executed"] is False
    assert schedule["eval_executed"] is False
    assert schedule["episode_rows_materialized"] is False
    assert schedule["probe_48_target"]["target_task_count"] == 48
    assert schedule["probe_48_target"]["target_episode_count"] == 384
    assert schedule["probe_48_target"]["materialized_schedule_path"] is None
    assert schedule["absdel_32_target"]["target_task_count"] == 32
    assert schedule["absdel_32_target"]["target_episode_count"] == 256
    assert schedule["absdel_32_target"]["materialized_schedule_path"] is None

    data_dir = tmp_path / "data"
    evidence_dir = tmp_path / "evidence"
    result = t2c.write_bundle(data_dir=data_dir, evidence_dir=evidence_dir)
    assert result["k8_executed"] is False
    assert result["eval_executed"] is False
    freeze = json.loads((data_dir / "freeze.json").read_text(encoding="utf-8"))
    assert freeze["authorization_boundary"]["k8"] is False
    assert freeze["authorization_boundary"]["eval_execution"] is False
    assert freeze["authorization_boundary"]["provider_calls"] is False
    assert freeze["panels_claimed_to_exist"]["probe_48"] is False
    assert freeze["panels_claimed_to_exist"]["absdel_32"] is False
    assert freeze["panels_claimed_to_exist"]["probe_24_existing"] is True
    assert freeze["panels_claimed_to_exist"]["absdel_16_existing"] is True


def test_formal_heldout_and_t1_mde_unchanged() -> None:
    existing = t2c.build_existing_panel_references()
    planned = t2c.build_planned_additions()
    schedule = t2c.build_schedule_schema()
    disjointness = t2c.build_disjointness_proof()
    provider_gate = t2c.build_provider_gate()
    widening = t2c.build_widening_contract(
        existing=existing,
        planned=planned,
        schedule=schedule,
        disjointness=disjointness,
        provider_gate=provider_gate,
    )
    t2c.validate_widening_contract(widening)
    assert widening["objective"]["formal_heldout_escalate_v2"]["task_count"] == 26
    assert widening["objective"]["formal_heldout_escalate_v2"]["modified"] is False
    power = widening["t1_power_mde_inheritance"]
    assert power["silent_threshold_rewrite"] is False
    assert power["preregistered_mde_pp"]["fwr_probe"] == 5.0
    assert power["preregistered_mde_pp"]["absdel_fwr"] == 5.0
    assert power["preregistered_mde_pp"]["formal_heldout_escalate_v2"] == 2.0
    assert power["panels"]["fwr_probe_24_current"]["may_emit_blocking_verdict"] is False
    assert power["panels"]["absdel_16_fallback"]["may_emit_blocking_verdict"] is False
    assert power["panels"]["fwr_probe_48_if_t2c"]["panel_rows_exist"] is False
    assert power["panels"]["absdel_32_if_t2c"]["panel_rows_exist"] is False
    assert power["panels"]["formal_heldout_escalate_v2_26"]["modified_by_t2c"] is False


def test_upstream_pins_verified() -> None:
    ledger = t2c.verify_upstream_pins()
    assert ledger["not_modified"] is True
    assert ledger["verified"]["probe_24_membership"]["sha256"] == t2c.PROBE24_MEMBERSHIP_SHA256
    assert (
        ledger["verified"]["t5c_absdel_16"]["final_freeze_sha256"] == t2c.T5C_FINAL_FREEZE_SHA256
    )
    assert ledger["verified"]["formal_heldout_escalate_v2"]["task_count"] == 26
    assert ledger["verified"]["formal_heldout_escalate_v2"]["modified_by_t2c"] is False
    assert ledger["verified"]["t3_fwr_patch"]["tasks_tree_sha256"] == t2c.T3_TASKS_TREE_SHA256


def test_write_verify_rebuild_byte_identical(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    evidence_dir = tmp_path / "evidence"
    first = t2c.write_bundle(data_dir=data_dir, evidence_dir=evidence_dir)
    initial_data = {path.name: path.read_bytes() for path in sorted(data_dir.iterdir())}
    initial_ev = {path.name: path.read_bytes() for path in sorted(evidence_dir.iterdir())}
    second = t2c.write_bundle(data_dir=data_dir, evidence_dir=evidence_dir)
    assert first == second
    assert initial_data == {path.name: path.read_bytes() for path in sorted(data_dir.iterdir())}
    assert initial_ev == {path.name: path.read_bytes() for path in sorted(evidence_dir.iterdir())}
    verified = t2c.verify_bundle(data_dir=data_dir, evidence_dir=evidence_dir)
    assert verified["status"] == "PASS"
    assert verified["task_status"] == t2c.STATUS_BLOCKED
    assert verified["rows_generated"] == 0
    assert verified["provider_calls"] == 0
    assert verified["k8_executed"] is False
    assert verified["eval_executed"] is False
    freeze = json.loads((data_dir / "freeze.json").read_text(encoding="utf-8"))
    core = dict(freeze)
    freeze_hash = core.pop("freeze_contract_sha256")
    assert freeze_hash == t2c.sha256_bytes(t2c.canonical(core))
    assert set(initial_data) == set(t2c.OUTPUT_NAMES)
    assert set(initial_ev) == set(t2c.EVIDENCE_NAMES)
    manifest = json.loads((evidence_dir / "provenance_manifest.json").read_text(encoding="utf-8"))
    assert manifest["hash_tower"] is False
    assert manifest["provider_calls"] == 0
    assert manifest["rows_generated"] == 0
    without = dict(manifest)
    claimed = without.pop("provenance_content_sha256")
    assert claimed == t2c.sha256_bytes(t2c.canonical(without))


def test_tampered_freeze_fails_closed(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    evidence_dir = tmp_path / "evidence"
    t2c.write_bundle(data_dir=data_dir, evidence_dir=evidence_dir)
    freeze_path = data_dir / "freeze.json"
    payload = json.loads(freeze_path.read_text(encoding="utf-8"))
    payload["counts"]["probe_target"] = 999
    freeze_path.write_bytes(t2c.canonical(payload))
    with pytest.raises(t2c.T2CEvalError, match="persisted contract output drift"):
        t2c.verify_bundle(data_dir=data_dir, evidence_dir=evidence_dir)


def test_scientific_input_drift_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(t2c, "PROBE24_MEMBERSHIP_SHA256", "0" * 64)
    with pytest.raises(t2c.T2CEvalError, match="probe-24 membership digest drift"):
        t2c.verify_upstream_pins()


def test_cli_refuse_generation_exit_code() -> None:
    code = t2c.main(["refuse-generation"])
    assert code == 2
