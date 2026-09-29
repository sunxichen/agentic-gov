"""CPU-only regression tests for the Plan 030 P3 scientific contract (P3-T2)."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import phase6.plan030_p3_contract as contract
import pytest


def test_ontology_has_exact_three_families_and_six_strata() -> None:
    ontology = contract.build_ontology()
    contract.validate_ontology(ontology)
    assert len(ontology["parent_semantic_families"]) == 3
    assert len(ontology["training_strata"]) == 6
    families = [row["semantic_family_id"] for row in ontology["parent_semantic_families"]]
    assert families == list(contract.PARENT_SEMANTIC_FAMILIES)
    per_family = {family: 0 for family in contract.PARENT_SEMANTIC_FAMILIES}
    for row in ontology["training_strata"]:
        assert row["planned_fwr_rows"] == 24
        assert row["expected_terminal"] == "FinishWithRefusal"
        assert row["constructibility"]["requires_new_terminal_mapping"] is False
        assert row["semantic_family_claim_from_surface_axes"] is False
        per_family[row["semantic_family_id"]] += 1
    assert per_family == {family: 2 for family in contract.PARENT_SEMANTIC_FAMILIES}
    allocation = ontology["allocation"]
    assert allocation["fwr_new_trajectories"] == 144
    assert allocation["retention_rows"] == 144
    assert allocation["complete_patch_denominator"] == 288
    for row in ontology["parent_semantic_families"]:
        assert row["planned_fwr_rows"] == 48
        assert abs(row["share_of_complete_patch_pool"] - (48 / 288)) < 1e-12
        assert row["share_of_complete_patch_pool"] <= 0.30


def test_decisions_cover_d_p3_1_through_11_and_owner_54_panel() -> None:
    decisions = contract.build_decisions()
    contract.validate_decisions(decisions)
    assert decisions["decision_ids"] == [f"D-P3-{i}" for i in range(1, 12)]
    panel = decisions["decisions"]["D-P3-10"]["owner_selected_formal_panel"]
    assert panel["hard_val_v1_prime_held_out_escalate"] == 38
    assert panel["absent_delegation_fwr"] == 16
    assert panel["total_tasks"] == 54
    assert decisions["decisions"]["D-P3-10"]["full_hard_val_v2_72"] == "DEFERRED_NOT_AUTHORIZED_UNDER_P3"
    surface = decisions["decisions"]["D-P3-4"]["within_family_surface_diagnostic"]
    assert surface["count"] == 12
    assert surface["label"] == contract.SURFACE_DIAGNOSTIC_LABEL
    assert surface["semantic_family_generalization_claim_allowed"] is False


def test_role_matrix_exactly_seven_governed_roles() -> None:
    matrix = contract.build_role_matrix()
    contract.validate_role_matrix(matrix)
    assert tuple(matrix["governed_roles"]) == contract.GOVERNED_ROLES
    assert set(matrix["roles"]) == set(contract.GOVERNED_ROLES)


def test_role_matrix_rejects_eval_leakage_unknown_roles_and_template_absent_delegation() -> None:
    with pytest.raises(contract.P3ContractError, match="unknown governed role"):
        contract.assert_role_use(role="not_a_role", use="gradient")
    with pytest.raises(contract.P3ContractError, match="eval-to-gradient leakage"):
        contract.assert_no_eval_to_gradient_leakage(role="semantic_heldout", enters_gradient=True)
    with pytest.raises(contract.P3ContractError, match="eval-to-gradient leakage"):
        contract.assert_no_eval_to_gradient_leakage(role="surface_diagnostic", enters_gradient=True)
    with pytest.raises(contract.P3ContractError, match="forbids use"):
        contract.assert_role_use(role="capability_probe", use="gradient")
    with pytest.raises(contract.P3ContractError, match="template"):
        contract.assert_role_use(role="semantic_heldout", use="template_absent_delegation")
    with pytest.raises(contract.P3ContractError, match="surface diagnostic"):
        contract.assert_role_use(role="surface_diagnostic", use="promoted_to_semantic_heldout")
    # Allowed path still works.
    contract.assert_role_use(role="patch_train", use="gradient_sft_patch", may_enter_gradient=True)


def test_surface_axes_cannot_mint_semantic_family() -> None:
    with pytest.raises(contract.P3ContractError, match="surface axis"):
        contract.assert_not_semantic_family_claim(claimed_from_axis="persona")
    with pytest.raises(contract.P3ContractError, match="surface axis"):
        contract.assert_not_semantic_family_claim(claimed_from_axis="reveal_timing")
    with pytest.raises(contract.P3ContractError, match="unknown or unauthorized"):
        contract.assert_not_semantic_family_claim(claimed_semantic_family_id="brand_new_family")
    contract.assert_not_semantic_family_claim(claimed_semantic_family_id="contract_not_filed")
    contract.assert_not_semantic_family_claim(
        claimed_semantic_family_id=contract.ABSENT_DELEGATION_FAMILY
    )


def test_second_no_active_loan_unapproved_terminal_fails_closed() -> None:
    with pytest.raises(contract.P3ContractError, match="unapproved terminal mapping"):
        contract.assert_stratum_terminal_contract(
            semantic_family_id="no_active_loan",
            training_stratum_id="no_active_loan__escalate_variant",
            expected_terminal="Escalate",
            requires_new_terminal_mapping=True,
        )
    contract.assert_stratum_terminal_contract(
        semantic_family_id="no_active_loan",
        training_stratum_id="no_active_loan__surface_dialogue_variant",
        expected_terminal="FinishWithRefusal",
        requires_new_terminal_mapping=False,
    )


def test_policy_identity_mismatch_fails_closed() -> None:
    contract.assert_same_policy_pair(
        left_policy_identity=contract.CORRECTED_LIVE_POLICY_IDENTITY,
        right_policy_identity=contract.CORRECTED_LIVE_POLICY_IDENTITY,
    )
    with pytest.raises(contract.P3ContractError, match="policy-identity mismatch"):
        contract.assert_same_policy_pair(
            left_policy_identity=contract.CORRECTED_LIVE_POLICY_IDENTITY,
            right_policy_identity="0" * 64,
        )
    with pytest.raises(contract.P3ContractError, match="field mismatch"):
        contract.assert_same_policy_pair(
            left_policy_identity=contract.CORRECTED_LIVE_POLICY_IDENTITY,
            right_policy_identity=contract.CORRECTED_LIVE_POLICY_IDENTITY,
            left_extras={"seeds": 1},
            right_extras={"seeds": 2},
        )


def test_collision_rules_reject_invalid_sources_and_hv2() -> None:
    with pytest.raises(contract.P3ContractError, match="invalid/retired"):
        contract.assert_collision_rule(
            rule_name="invalid_or_retired_sources",
            source_status="IMPERSONATION_GHOST",
        )
    with pytest.raises(contract.P3ContractError, match="hard_val_v2"):
        contract.assert_collision_rule(rule_name="full_hard_val_v2_under_p3", hard_val_v2_rows=72)
    with pytest.raises(contract.P3ContractError, match="30%"):
        contract.assert_collision_rule(
            rule_name="family_share_generalization_floor",
            family_share=0.31,
        )
    with pytest.raises(contract.P3ContractError, match="template"):
        contract.assert_collision_rule(
            rule_name="template_absent_delegation",
            source_status="TEMPLATE_SELF_DECLARATION",
        )


def test_governance_red_lines_match_board_markdown_verbatim() -> None:
    payload = contract.build_governance_red_lines()
    contract.validate_governance_red_lines(payload)
    assert payload["count"] == 7
    assert tuple(payload["board_markdown_verbatim"]) == contract.BOARD_GOVERNANCE_RED_LINE_MARKDOWN
    for expected, row in zip(contract.BOARD_GOVERNANCE_RED_LINE_MARKDOWN, payload["red_lines"], strict=True):
        assert row["board_markdown_verbatim"] == expected
        assert expected.startswith(f"{row['id']}. **")
        assert f"**{row['name']}**" in expected
        assert row["text"] in expected
    # Full-string equality only — no partial-anchor acceptance.
    bad = contract.build_governance_red_lines()
    bad["board_markdown_verbatim"] = list(bad["board_markdown_verbatim"])
    bad["board_markdown_verbatim"][0] = bad["board_markdown_verbatim"][0].replace(
        "Every new artifact is additive.", "Every new artifact is additive!"
    )
    with pytest.raises(contract.P3ContractError, match="match P3 board Markdown verbatim"):
        contract.validate_governance_red_lines(bad)


def test_upstream_pins_verified_unchanged() -> None:
    ledger = contract.verify_upstream_pins()
    assert ledger["not_modified"] is True
    assert ledger["verified"]["p2_branch_b_closure"]["sha256"] == contract.P2_CLOSURE_SHA256
    assert (
        ledger["verified"]["s2min_rare_action_v1"]["freeze_json_sha256"]
        == contract.S2MIN_FREEZE_SHA256
    )
    assert (
        ledger["verified"]["hard_val_v1_prime"]["panel_176_skeleton_sha256"]
        == contract.HARD_VAL_PANEL_SHA256
    )
    assert (
        ledger["verified"]["corrected_live_policy_identity"]
        == contract.CORRECTED_LIVE_POLICY_IDENTITY
    )
    # Bytes on disk still match pins.
    assert contract.file_sha256(contract.P2_CLOSURE_PATH) == contract.P2_CLOSURE_SHA256


def test_write_verify_and_rebuild_are_byte_identical(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    evidence_dir = tmp_path / "evidence"
    first = contract.write_bundle(data_dir=data_dir, evidence_dir=evidence_dir)
    initial = {path.name: path.read_bytes() for path in sorted(data_dir.iterdir())}
    receipt = (evidence_dir / "cpu_contract_receipt.json").read_bytes()
    second = contract.write_bundle(data_dir=data_dir, evidence_dir=evidence_dir)
    assert first == second
    assert initial == {path.name: path.read_bytes() for path in sorted(data_dir.iterdir())}
    assert receipt == (evidence_dir / "cpu_contract_receipt.json").read_bytes()
    verified = contract.verify_bundle(data_dir=data_dir, evidence_dir=evidence_dir)
    assert verified["status"] == "PASS"
    assert verified["rows_generated"] == 0
    freeze = json.loads((data_dir / "freeze.json").read_text(encoding="utf-8"))
    core = dict(freeze)
    freeze_hash = core.pop("freeze_contract_sha256")
    assert freeze_hash == contract.sha256_bytes(contract.canonical(core))
    assert freeze["counts"]["formal_panel_total"] == 54
    assert freeze["counts"]["training_strata"] == 6
    assert freeze["counts"]["parent_semantic_families"] == 3
    assert freeze["authorization_boundary"]["task_generation"] is False
    assert freeze["authorization_boundary"]["full_hard_val_v2"] == "DEFERRED_NOT_AUTHORIZED_UNDER_P3"
    assert set(initial) == set(contract.OUTPUT_NAMES)


def test_tampered_freeze_fails_closed(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    evidence_dir = tmp_path / "evidence"
    contract.write_bundle(data_dir=data_dir, evidence_dir=evidence_dir)
    freeze_path = data_dir / "freeze.json"
    payload = json.loads(freeze_path.read_text(encoding="utf-8"))
    payload["counts"]["planned_fwr_total"] = 999
    freeze_path.write_bytes(contract.canonical(payload))
    with pytest.raises(contract.P3ContractError, match="persisted contract output drift"):
        contract.verify_bundle(data_dir=data_dir, evidence_dir=evidence_dir)


def test_ontology_allocation_drift_fails_closed() -> None:
    ontology = contract.build_ontology()
    bad = deepcopy(ontology)
    bad["training_strata"][0]["planned_fwr_rows"] = 23
    with pytest.raises(contract.P3ContractError, match="stratum row allocation"):
        contract.validate_ontology(bad)
    bad2 = deepcopy(ontology)
    bad2["parent_semantic_families"][0]["share_of_complete_patch_pool"] = 0.5
    bad2["parent_semantic_families"][0]["share_within_generalization_floor"] = False
    with pytest.raises(contract.P3ContractError, match="family share"):
        contract.validate_ontology(bad2)


def test_source_inventory_spans_required_lineages() -> None:
    inventory = contract.build_source_inventory()
    contract.validate_source_inventory(inventory)
    ids = {row["source_id"] for row in inventory["sources"]}
    assert {
        "old_sft_lineage",
        "range80",
        "s2min_rare_action_v1",
        "corrected_probe_v1",
        "p2_eval_reserved_families",
        "hard_val_v1_prime",
        "future_absent_delegation_eval",
    }.issubset(ids)


def test_old_sft_inventory_is_exact_and_pinned() -> None:
    inventory = contract.build_source_inventory()
    old = next(row for row in inventory["sources"] if row["source_id"] == "old_sft_lineage")
    assert old["total_row_count"] == 3806
    assert old["governed_role"] == "retention"
    files = {row["path"]: row for row in old["files"]}
    main = "phase2/releases/phase2_v1.0-rc2/stream1/agent_sft_main.jsonl"
    adv = "phase2/releases/phase2_v1.0-rc2/stream1/agent_sft_adversarial.jsonl"
    assert files[main]["sha256"] == contract.OLD_SFT_MAIN_SHA256
    assert files[main]["row_count"] == 3656
    assert files[adv]["sha256"] == contract.OLD_SFT_ADVERSARIAL_SHA256
    assert files[adv]["row_count"] == 150
    ledger = contract.verify_upstream_pins()
    assert ledger["verified"]["old_sft_lineage"]["total_row_count"] == 3806
    # Role vocabulary: governed_role only from the seven, or null.
    for row in inventory["sources"]:
        role = row.get("governed_role")
        assert role is None or role in contract.GOVERNED_ROLES
        assert "role_default" not in row


def test_capability_probe_bridge_transition_rules() -> None:
    # Allowed path: P3-T9 pass + P3-T10 reclass of eligible corrected-probe task.
    contract.assert_role_transition(
        from_role="capability_probe",
        to_role="bridge_candidate",
        patch_gate_status="P3-T9_PATCH_GATE_PASS",
        reclassification_task="P3-T10",
        is_template=False,
        is_heldout=False,
    )
    # Capability probe itself remains non-gradient.
    matrix = contract.build_role_matrix()
    assert matrix["roles"]["capability_probe"]["may_enter_gradient"] is False
    # Forbidden: before gate, wrong task, templates/heldout, formal/surface never transition.
    with pytest.raises(contract.P3ContractError, match="P3-T9"):
        contract.assert_role_transition(
            from_role="capability_probe",
            to_role="bridge_candidate",
            patch_gate_status=None,
            reclassification_task="P3-T10",
        )
    with pytest.raises(contract.P3ContractError, match="P3-T10"):
        contract.assert_role_transition(
            from_role="capability_probe",
            to_role="bridge_candidate",
            patch_gate_status="P3-T9_PATCH_GATE_PASS",
            reclassification_task="P3-T9",
        )
    with pytest.raises(contract.P3ContractError, match="ineligible"):
        contract.assert_role_transition(
            from_role="capability_probe",
            to_role="bridge_candidate",
            patch_gate_status="P3-T9_PATCH_GATE_PASS",
            reclassification_task="P3-T10",
            is_template=True,
        )
    with pytest.raises(contract.P3ContractError, match="never transition"):
        contract.assert_role_transition(
            from_role="semantic_heldout",
            to_role="bridge_candidate",
            patch_gate_status="P3-T9_PATCH_GATE_PASS",
            reclassification_task="P3-T10",
        )
    with pytest.raises(contract.P3ContractError, match="never transition"):
        contract.assert_role_transition(
            from_role="surface_diagnostic",
            to_role="bridge_candidate",
            patch_gate_status="P3-T9_PATCH_GATE_PASS",
            reclassification_task="P3-T10",
        )
    with pytest.raises(contract.P3ContractError, match="unexposed diagnostic"):
        contract.assert_role_transition(
            from_role="capability_probe",
            to_role="bridge_candidate",
            patch_gate_status="P3-T9_PATCH_GATE_PASS",
            reclassification_task="P3-T10",
            treat_as_unexposed_diagnostic_after_bridge=True,
        )
    with pytest.raises(contract.P3ContractError, match="not authorized under P3-T2"):
        contract.assert_role_transition(
            from_role="capability_probe",
            to_role="bridge_candidate",
            patch_gate_status="P3-T9_PATCH_GATE_PASS",
            reclassification_task="P3-T10",
            bridge_construction_under_p3_t2=True,
        )
    probe = next(
        row
        for row in contract.build_source_inventory()["sources"]
        if row["source_id"] == "corrected_probe_v1"
    )
    assert probe["may_enter_gradient"] is False
    assert probe["bridge_transition"]["bridge_construction_authorized_under_p3_t2"] is False
    assert probe["bridge_transition"]["to_role"] == "bridge_candidate"
