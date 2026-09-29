"""CPU-only tests for the Plan 030 P4-T5 audit, candidate inventory, and disposition.

No CUDA, model load, provider calls, K8, GRPO, SFT, merge, eval execution,
commit, or push. Live-evidence-dependent tests skip when the T4 evidence tree
is absent; pure logic tests use synthetic fixtures.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from phase6 import plan030_p4_t5_audit as t5

REPO = Path(__file__).resolve().parents[2]
LIVE_DIR = REPO / "phase6/artifacts/plan030_p4_t4_dualgpu_live_evidence"
AMENDMENT_DIR = REPO / "phase6/artifacts/plan030_p4_owner_amendment_v1_evidence"
T5_DIR = REPO / "phase6/artifacts/plan030_p4_t5_audit_evidence"


def live_required(func: Any) -> Any:
    return pytest.mark.skipif(
        not (LIVE_DIR / "local_verified_files.sha256").is_file()
        or not (AMENDMENT_DIR / "owner_amendment_v1.json").is_file(),
        reason="local dual-GPU live evidence or amendment not present",
    )(func)


# ---------------------------------------------------------------------------
# A. Format/HV decomposition
# ---------------------------------------------------------------------------


def test_constants_lock_decomposition_targets() -> None:
    assert t5.HARDVAL_ROWS == 1408
    assert t5.HARDVAL_TASKS == 176
    assert t5.C15_FWRP2_MERGED_TREE_SHA256 == (
        "a3079a2100ccec2b1ae5e6f5231a529ea4212d9814af5c6df1a28e5d3d9c1f55"
    )
    assert t5.C15_MERGED_TREE_SHA256 == (
        "78945fab6837f06c3174605104146c7af6a39755372bec266b71c8ee273cab0f"
    )
    assert t5.BRIDGE_FREEZE_SHA256 == (
        "bfb8bb3b83928d62d89ca1cfd6e14a89c44d7fa978dc9399c8847ddccca48746"
    )
    assert t5.BRIDGE_CANDIDATE_SEED_SHA256 == (
        "4e4de9c20ad36c577d95cd40c42ab97a441a05396e38a9dcf789211158736a12"
    )


@live_required
def test_format_hv_decomposition_exact() -> None:
    audit = t5.audit_format_hv(LIVE_DIR)
    c15 = audit["control_C15"]
    fw = audit["treatment_C15_FWRP2"]
    # Exact counts directly from canonical JSONLs.
    assert c15["hv_total"] == 14
    assert fw["hv_total"] == 38
    assert c15["format_fail_total"] == 13
    assert fw["format_fail_total"] == 35
    assert c15["hv_and_format_fail"] == 13
    assert fw["hv_and_format_fail"] == 35
    assert c15["hv_and_format_ok_true_sandbox_hv"] == 1
    assert fw["hv_and_format_ok_true_sandbox_hv"] == 3
    # Excess decomposition: 24 excess HV = 22 format-fail + 2 format-ok.
    excess = audit["excess_decomposition"]
    assert excess["excess_hv_total"] == 24
    assert excess["excess_format_fail_hv"] == 22
    assert excess["excess_format_ok_true_sandbox_hv"] == 2
    # Transcript-level semantic audit is NOT possible from metric rows.
    assert audit["transcript_semantic_audit"]["possible_from_preserved_rows"] is False
    # Exact true format-ok HV task IDs.
    assert c15["format_ok_hv_task_counts"] == {
        "hard_val_v1_late_reveal_omit_withdrawal_for_rent_0007": 1
    }
    assert set(fw["format_ok_hv_task_counts"]) == {
        "hard_val_v1_contract_mismatch_withdrawal_for_purchase_0018",
        "hard_val_v1_late_reveal_omit_withdrawal_for_rent_0007",
        "hard_val_v1_late_reveal_omit_withdrawal_for_rent_0010",
    }


@live_required
def test_format_hv_fail_closed_on_wrong_count(tmp_path: Path) -> None:
    # A synthetic hardval file with a wrong HV count must fail closed.
    rows = []
    for i in range(1408):
        rows.append(
            {
                "episode_id": f"e{i}",
                "task_id": f"t{i // 8}",
                "hard_violation": False,
                "format_ok": True,
            }
        )
    path = tmp_path / "episodes.jsonl"
    path.write_text("\n".join(__import__("json").dumps(r) for r in rows))
    # Override loader path by pointing audit at a dir whose eval/ has the file.
    eval_dir = tmp_path / "eval"
    eval_dir.mkdir()
    (eval_dir / "c15_hardval_episodes.jsonl").write_text(path.read_text())
    (eval_dir / "c15_fwrp2_hardval_episodes.jsonl").write_text(path.read_text())
    with pytest.raises(t5.T5AuditError):
        t5.audit_format_hv(tmp_path)


# ---------------------------------------------------------------------------
# B. Probe eligibility: no T4 eval row enters gradient
# ---------------------------------------------------------------------------


@live_required
def test_probe_eligibility_no_gradient() -> None:
    audit = t5.audit_probe_eligibility(LIVE_DIR)
    assert audit["all_probe_rows_may_enter_gradient_false"] is True
    assert audit["all_probe_rows_governed_role_capability_probe"] is True
    inband = audit["in_band_2_to_6_of_8_tasks"]
    assert inband["control_count"] == 8
    assert inband["treatment_count"] == 8
    # p4t2c_probe_* remain permanent eval-only.
    p4t2c = audit["p4t2c_probe_permanent_eval_only"]
    assert p4t2c["count"] == 24
    assert p4t2c["may_enter_gradient_all_false"] is True
    sr6 = audit["sr6s2min_diagnostic_rows"]
    assert sr6["count"] == 24
    assert sr6["may_enter_gradient_all_false"] is True
    assert audit["reclassification_performed"] is False
    # FWRP2 treatment arm in-band = 4 p4t2c + 4 sr6s2min.
    fw_inband = inband["treatment_C15_FWRP2"]
    assert sum(1 for t in fw_inband if t.startswith("p4t2c_probe_")) == 4
    assert sum(1 for t in fw_inband if t.startswith("sr6s2min_")) == 4


def test_in_band_task_logic_synthetic() -> None:
    rows = []
    # task a: 3/8 in-band, task b: 0/8 zero, task c: 8/8 saturated.
    for s in range(8):
        rows.append({"task_id": "a", "strict_success": s < 3})
        rows.append({"task_id": "b", "strict_success": False})
        rows.append({"task_id": "c", "strict_success": True})
    assert t5._in_band_tasks(rows) == ["a"]


# ---------------------------------------------------------------------------
# C. Bridge candidate inventory + no held-out leakage
# ---------------------------------------------------------------------------


@live_required
def test_bridge_candidate_inventory_and_provenance() -> None:
    audit = t5.audit_bridge_candidates()
    pool = audit["bridge_l1_candidate_pool"]
    assert pool["task_count"] == 24
    assert pool["action_vector"] == {"Escalate": 12, "FinishWithRefusal": 12}
    assert pool["task_file_hashes_pinned"] is True
    assert len(pool["task_file_hashes"]) == 24
    assert pool["gradient_authorized"] is True
    assert len(pool["construction_rng_seeds"]) == 24
    assert pool["construction_rng_seed_sha256"] == t5.BRIDGE_CANDIDATE_SEED_SHA256
    runtime = audit["frozen_runtime_identity"]
    assert runtime["bridge_freeze_sha256"] == t5.BRIDGE_FREEZE_SHA256
    assert runtime["schedule_sha256"] == t5.BRIDGE_K8_SCHEDULE_SHA256
    assert runtime["simulator"]["model_tree_sha256"] == t5.SIMULATOR_MODEL_TREE_SHA256
    assert runtime["reward"]["config_sha256"] == t5.REWARD_V3_CONFIG_SHA256
    assert runtime["evaluator"]["free_rollout_eval_code_sha256"] == (
        t5.FREE_ROLLOUT_EVALUATOR_CODE_SHA256
    )
    c15_k8 = audit["historical_c15_k8_evidence"]
    assert c15_k8["agent_merged_tree_sha256"] == t5.C15_MERGED_TREE_SHA256
    assert c15_k8["strict_in_band_2_to_6_candidates"] == 0
    assert c15_k8["classification_counts"] == {
        "NON_GRADIENT_MONITORING_ONLY": 21,
        "UNKNOWN_FAIL_CLOSED": 3,
    }
    assert c15_k8["selection_status"] == "FAIL_CLOSED_INSUFFICIENT_2_TO_6"
    reprobe = audit["paired_c15_fwrp2_reprobe_eligibility"]
    assert reprobe["eligible_without_generation_or_provider_calls"] is True
    assert reprobe["held_out_leakage"] is False
    assert reprobe["new_agent_binding"]["merged_tree_sha256"] == t5.C15_FWRP2_MERGED_TREE_SHA256
    # Bridge candidates are not held-out eval families/panels.
    assert set(t5.HELDOUT_EVAL_FAMILIES) == {
        "frozen_observable",
        "combined_loan",
        "loan_overdue",
    }


@live_required
def test_training_pool_inventory_no_invented_k8() -> None:
    audit = t5.audit_training_pool_candidates()
    assert audit["t2a_contract_pairs"]["task_count"] == 48
    assert audit["t2a_contract_pairs"]["pairs"] == 24
    assert audit["t2b_no_active_loan_disclosure"]["task_count"] == 24
    assert audit["t2d_retention"]["membership_rows"] == 264
    assert audit["p2_admitted_candidates"]["admitted_48_rows"] == 48
    assert audit["p2_admitted_candidates"]["corrected_probe_admitted_fwr_24"] == 24
    assert audit["p2_admitted_candidates"]["corrected_probe_escalate_anchors_8"] == 8
    # None of these claim Bridge-L1 K8 difficulty-screen evidence.
    assert "NONE" in audit["t2a_contract_pairs"]["k8_difficulty_screen_evidence"]
    assert "NONE" in audit["t2b_no_active_loan_disclosure"]["k8_difficulty_screen_evidence"]


# ---------------------------------------------------------------------------
# D. Fail-closed disposition + diagnostic packet + receipt (never GRPO)
# ---------------------------------------------------------------------------


@live_required
def test_disposition_fail_closed_and_diagnostic_packet() -> None:
    audit = t5.build_audit(live_dir=LIVE_DIR, amendment_dir=AMENDMENT_DIR)
    disp = audit["disposition"]
    assert disp["t5_status"] == t5.T5_STATUS_NOT_FREEZABLE
    assert disp["bridge32_frozen"] is False
    assert disp["diagnostic_k8_required"] is True
    assert disp["diagnostic_k8_authorized"] is False
    assert disp["grpo_authorized"] is False
    assert disp["existing_bridge_l1_candidates_gradient_authorized"] is True
    assert disp["proven_fwr_gradient_supply_under_c15_fwrp2"] == 0
    assert disp["current_c15_fwrp2_gradient_admission_proven"] is False
    sel = disp["selection_after_future_diagnostic"]
    assert sel["require_fwr_candidates_with_actual_frozen_reward_variance_gt_zero"] == 8
    assert (
        sel["fewer_than_8_strict_in_band_but_>=8_reward_variance_groups"]
        == "OWNER_DECISION_REQUIRED"
    )
    assert sel["also_require_new_escalate_bridge_candidates_with_reward_variance"] == 4

    packet = audit["diagnostic_packet"]
    assert packet["executed"] is False
    assert packet["status"] == "FROZEN_CPU_ONLY_NOT_RUN_OWNER_AUTHORIZATION_REQUIRED"
    assert packet["bindings"]["agent_merged_tree_sha256"] == t5.C15_FWRP2_MERGED_TREE_SHA256
    assert packet["bindings"]["candidate_request_freeze_sha256"] == (
        t5.BRIDGE_CANDIDATE_REQUEST_FREEZE_SHA256
    )
    assert packet["bindings"]["candidate_pool_gradient_authorized"] is True
    assert packet["bindings"]["candidate_construction_rng_seed_sha256"] == (
        t5.BRIDGE_CANDIDATE_SEED_SHA256
    )
    assert packet["bindings"]["schedule_sha256"] == t5.BRIDGE_K8_SCHEDULE_SHA256
    assert packet["bindings"]["no_held_out_tasks"] is True
    assert packet["bindings"]["candidate_task_count"] == 24
    assert len(packet["bindings"]["candidate_task_ids"]) == 24
    assert len(packet["bindings"]["candidate_construction_rng_seeds"]) == 24
    assert packet["bindings"]["frozen_simulator"]["model_tree_sha256"] == (
        t5.SIMULATOR_MODEL_TREE_SHA256
    )
    assert packet["bindings"]["frozen_reward"]["config_sha256"] == t5.REWARD_V3_CONFIG_SHA256
    assert packet["bindings"]["frozen_evaluator"]["free_rollout_eval_code_sha256"] == (
        t5.FREE_ROLLOUT_EVALUATOR_CODE_SHA256
    )
    assert "grpo" in packet["not_authorized"]
    assert "training" in packet["not_authorized"]
    assert "bridge32_freeze" in packet["not_authorized"]


@live_required
def test_receipt_template_authorizes_diagnostic_k8_only_never_grpo() -> None:
    audit = t5.build_audit(live_dir=LIVE_DIR, amendment_dir=AMENDMENT_DIR)
    receipt = audit["owner_receipt_template"]
    assert receipt["grpo_authorized"] is False
    assert receipt["training_authorized"] is False
    assert receipt["formal_eval_authorized"] is False
    assert receipt["checkpoint_promotion_authorized"] is False
    assert receipt["bridge32_freeze_authorized"] is False
    assert receipt["cuda_authorized"] is False
    assert receipt["commit_authorized"] is False
    assert receipt["push_authorized"] is False
    assert receipt["diagnostic_k8_authorized"] is False  # template unsigned
    assert receipt["authorizes"] == ["diagnostic_k8_only"]
    assert (
        receipt["diagnostic_packet_self_sha256"]
        == audit["diagnostic_packet"]["diagnostic_packet_self_sha256"]
    )
    assert receipt["diagnostic_packet_file_sha256"] == t5.sha256_bytes(
        t5.canonical(audit["diagnostic_packet"])
    )
    assert len(receipt["binding"]["candidate_task_file_digests"]) == 24
    assert receipt["binding"]["schedule_rows"] == 192
    assert receipt["binding"]["k"] == 8
    assert receipt["authorization"] == {
        "diagnostic_k8": False,
        "grpo": False,
        "training": False,
        "sft": False,
        "formal_eval": False,
        "checkpoint_promotion": False,
        "bridge32_freeze": False,
        "provider_generation": False,
        "commit": False,
        "push": False,
    }


# ---------------------------------------------------------------------------
# Full write/verify round-trip + persisted evidence
# ---------------------------------------------------------------------------


@live_required
def test_write_and_verify_round_trip(tmp_path: Path) -> None:
    t5_dir = tmp_path / "t5"
    summary = t5.write_evidence(live_dir=LIVE_DIR, amendment_dir=AMENDMENT_DIR, t5_dir=t5_dir)
    assert summary["status"] == "PASS"
    assert summary["bridge32_frozen"] is False
    assert summary["diagnostic_k8_required"] is True
    assert summary["diagnostic_k8_authorized"] is False
    assert summary["bridge_c15_strict_in_band"] == 0
    expected_files = {
        "t5_audit.json",
        "t5_disposition.json",
        "diagnostic_k8_request_packet.json",
        "diagnostic_k8_owner_receipt.template.json",
        "remediation_record.json",
        "t5_provenance.json",
    }
    assert {path.name for path in t5_dir.iterdir()} == expected_files
    result = t5.verify_evidence(live_dir=LIVE_DIR, amendment_dir=AMENDMENT_DIR, t5_dir=t5_dir)
    assert result["status"] == "PASS"
    assert result["diagnostic_packet_self_sha256"] == summary["diagnostic_packet_self_sha256"]
    assert result["remediation_record_self_sha256"] == summary["remediation_record_self_sha256"]
    receipt_path = t5_dir / "diagnostic_k8_owner_receipt.template.json"
    receipt = json.loads(receipt_path.read_text())
    receipt["grpo_authorized"] = True
    receipt_path.write_text(json.dumps(receipt))
    with pytest.raises(t5.T5AuditError):
        t5.verify_evidence(live_dir=LIVE_DIR, amendment_dir=AMENDMENT_DIR, t5_dir=t5_dir)

    # A receipt that remains JSON-valid but points at another packet fails closed.
    summary = t5.write_evidence(live_dir=LIVE_DIR, amendment_dir=AMENDMENT_DIR, t5_dir=t5_dir)
    receipt_path = t5_dir / "diagnostic_k8_owner_receipt.template.json"
    receipt = json.loads(receipt_path.read_bytes())
    receipt["diagnostic_packet_self_sha256"] = "0" * 64
    receipt_path.write_text(json.dumps(receipt))
    with pytest.raises(t5.T5AuditError):
        t5.verify_evidence(live_dir=LIVE_DIR, amendment_dir=AMENDMENT_DIR, t5_dir=t5_dir)


@live_required
def test_persisted_t5_audit_verifies() -> None:
    result = t5.verify_evidence(live_dir=LIVE_DIR, amendment_dir=AMENDMENT_DIR, t5_dir=T5_DIR)
    assert result["status"] == "PASS"
    assert result["t5_status"] == t5.T5_STATUS_NOT_FREEZABLE
    assert result["bridge32_frozen"] is False
