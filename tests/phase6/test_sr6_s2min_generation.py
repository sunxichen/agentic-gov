"""Tests for plan030 T6 / T6d / D-9 S2-min rare-action offline generation."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest
from phase6.sr6_s2min_generation import (
    DEFAULT_DATA_DIR,
    DEFAULT_EVIDENCE_DIR,
    EXPECTED_ESCALATE,
    EXPECTED_FWR,
    EXPECTED_TOTAL_ACCEPTED,
    OLD_IMPERSONATION_TEMPLATES,
    SEED,
    _canonical,
    _file_sha,
    _sha,
    assert_identity_mismatch_fwr_chain,
    assert_no_active_loan_fwr_chain,
    bank_not_linked_ratio_table,
    blocked_families_report,
    build_slot_specs,
    diagnose_third_party_identity_mismatch,
    generate_tasks,
    pending_no_active_loan_spec,
    reproduce_task_bytes,
    split_proof,
    tree_sha256,
    write_bundle,
)

from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.task_factory.entrypoints import validate_task_instance


def test_slot_specs_t6b_default_is_76() -> None:
    slots = build_slot_specs(include_no_active_loan=True)
    assert len(slots) == EXPECTED_TOTAL_ACCEPTED == 76
    assert all(s.split_reservation == "train" for s in slots)
    counts = {
        f: sum(1 for s in slots if s.trigger_family == f) for f in {s.trigger_family for s in slots}
    }
    assert counts["third_party_id"] == 16
    assert counts["no_active_loan"] == 8
    assert counts["user_requests_manual"] == 8
    fwr = sum(1 for s in slots if s.expected_terminal == "FinishWithRefusal")
    esc = sum(1 for s in slots if s.expected_terminal == "Escalate")
    assert fwr == EXPECTED_FWR == 40
    assert esc == EXPECTED_ESCALATE == 36


def test_pending_no_active_loan_enabled_post_t3b() -> None:
    spec = pending_no_active_loan_spec()
    assert spec["quota"] == 8
    assert spec["cli_default"] is True
    assert "ENABLED" in spec["status"]


def test_blocked_authenticity_replaced() -> None:
    blocked = blocked_families_report()
    assert (
        blocked["contract_authenticity_disputed"]["replacement"]["final_user_requests_manual_quota"]
        == 8
    )


def test_d_t6_2_constructible_after_d8() -> None:
    diagnosis = diagnose_third_party_identity_mismatch()
    assert diagnosis["constructible_under_current_factory"] is True
    assert diagnosis.get("t6c_golden_tool_path_observed") is True


def test_generate_tasks_offline_accepts_full_quota() -> None:
    accepted, rejects, stats = generate_tasks(include_no_active_loan=True)
    assert len(accepted) == 76
    assert stats["old_template_hits_total"] == 0
    terminals = Counter(r["expected_terminal_action"] for r in accepted)
    assert terminals["FinishWithRefusal"] == 40
    assert terminals["Escalate"] == 36
    assert all(r["split_reservation"] == "train" for r in accepted)
    for family, unique_n in stats["surface_variant_unique_openings_by_family"].items():
        assert unique_n >= 4, family
    for row in accepted:
        for template in OLD_IMPERSONATION_TEMPLATES:
            assert template not in row["opening_message"]
        assert row["task_sha256"] == _sha(_canonical(row["task"]))
        task = CanonicalTask.model_validate(row["task"])
        assert task.split == "train"
        validate_task_instance(task)
        if row["trigger_family"] == "third_party_id":
            assert_identity_mismatch_fwr_chain(task)
        if row["trigger_family"] == "no_active_loan":
            assert_no_active_loan_fwr_chain(task)
    for row in rejects:
        assert "reason_class" in row


def test_d9_split_proof_train_only() -> None:
    accepted, _, _ = generate_tasks(include_no_active_loan=True)
    proof = split_proof(accepted)
    assert proof["train"] == 76
    assert proof["eval_reserved"] == 0
    assert proof["eval_trigger_families"] == []
    assert proof["intersection"] == []
    assert proof["future_hard_val_v2_requires_new_trigger_families"] is True
    assert proof["ok"] is True
    assert proof["owner_decision"] == "D-9"
    # No unique-family_id disjoint claim keys.
    assert "train_family_ids" not in proof
    assert "eval_reserved_family_ids" not in proof


def test_bank_not_linked_ratio_d9_formula() -> None:
    accepted, _, _ = generate_tasks(include_no_active_loan=True)
    ratio = bank_not_linked_ratio_table(accepted)
    assert ratio["after"]["new_train_rows_added"] == 76
    assert ratio["after"]["new_eval_reserved_rows"] == 0
    assert ratio["after"]["trainable_pool_size"] == 175 + 76
    assert ratio["after"]["bank_not_linked_count"] == 52
    expected = round(52 / (175 + 76), 6)
    assert ratio["after"]["bank_not_linked_ratio"] == expected
    assert ratio["after"]["bank_not_linked_ratio"] < ratio["before"]["bank_not_linked_ratio"]
    assert ratio["guardrail"]["satisfied"] is True
    assert ratio["after"]["new_bank_not_linked_rows_added"] == 0


def test_byte_identical_reproducibility() -> None:
    first = reproduce_task_bytes(include_no_active_loan=True)
    second = reproduce_task_bytes(include_no_active_loan=True)
    assert [task_id for task_id, _ in first] == [task_id for task_id, _ in second]
    assert [payload for _, payload in first] == [payload for _, payload in second]
    assert len(first) == 76


def test_write_bundle_freeze_and_evidence(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    evidence_dir = tmp_path / "evidence"
    summary = write_bundle(
        data_dir=data_dir,
        evidence_dir=evidence_dir,
        include_no_active_loan=True,
    )
    assert summary["accepted_count"] == 76
    assert (data_dir / "generation_manifest.json").is_file()
    assert (data_dir / "freeze.json").is_file()
    assert (data_dir / "split_proof.json").is_file()
    assert not (data_dir / "family_disjoint_proof.json").is_file()
    assert (data_dir / "data_dir_tree.sha256").is_file()
    task_files = list((data_dir / "tasks").glob("*.json"))
    assert len(task_files) == 76

    freeze = json.loads((data_dir / "freeze.json").read_text(encoding="utf-8"))
    assert freeze["seed"] == SEED
    assert freeze["zero_gpu"] is True
    assert freeze["accepted_count"] == 76
    assert len(freeze["task_sha256_ledger"]) == 76
    for task_path in task_files:
        assert _file_sha(task_path) == freeze["task_sha256_ledger"][task_path.stem]
        task = json.loads(task_path.read_text(encoding="utf-8"))
        assert task["split"] == "train"

    proof = json.loads((data_dir / "split_proof.json").read_text(encoding="utf-8"))
    assert proof == {
        **proof,
        "train": 76,
        "eval_reserved": 0,
        "eval_trigger_families": [],
        "intersection": [],
        "future_hard_val_v2_requires_new_trigger_families": True,
        "ok": True,
    }

    ratio = json.loads((evidence_dir / "bank_not_linked_ratio.json").read_text(encoding="utf-8"))
    assert ratio["after"]["trainable_pool_size"] == 251
    assert ratio["after"]["bank_not_linked_ratio"] == round(52 / 251, 6)

    old_scan = json.loads((evidence_dir / "old_template_scan.json").read_text(encoding="utf-8"))
    assert old_scan["hits_total"] == 0
    assertions = json.loads((evidence_dir / "assertions.json").read_text(encoding="utf-8"))
    assert assertions["third_party_identity_mismatch_chain_asserted"] is True
    assert assertions["no_active_loan_chain_asserted"] is True
    assert assertions["split_proof_train"] == 76
    assert assertions["split_proof_eval_reserved"] == 0
    assert assertions["future_hard_val_v2_requires_new_trigger_families"] is True
    assert assertions["owner_decision"] == "D-9"
    assert len(tree_sha256(data_dir)) == 64
    assert not (evidence_dir / "family_disjoint_proof.json").is_file()


@pytest.mark.parametrize("template", OLD_IMPERSONATION_TEMPLATES)
def test_old_templates_constant_nonempty(template: str) -> None:
    assert template.strip()


def test_default_paths_are_new_dirs() -> None:
    assert "sr6_s2min_rare_action_v1" in str(DEFAULT_DATA_DIR)
    assert "plan030_s2min_generation_evidence" in str(DEFAULT_EVIDENCE_DIR)
