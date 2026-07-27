"""Preflight tests for Plan030 S1 hard_val dual-checkpoint eval (CPU only)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from phase6.plan030_s1_hardval_eval_freeze import (
    ARMS,
    C15_ARM_ID,
    C15_CHECKPOINT_CONTENT_SHA256,
    EPISODE_COUNT,
    EXCLUDED_COUNT,
    HELD_OUT_TRIGGER_FAMILIES,
    PANEL_COUNT,
    SFT_ARM_ID,
    SFT_MERGED_TREE_SHA256,
    SOURCE_TASK_COUNT,
    TRAINED_TRIGGER_FAMILIES,
    K,
    build_freeze_artifacts,
    build_prime_panel,
    extract_synthesis_dimension,
    family_bucket,
    is_excluded_task,
    resolve_trigger_family,
    validate_schedule_shape,
    write_freeze,
    write_prime_panel,
)
from phase6.plan030_s1_hardval_eval_report import (
    HardValS1ReportError,
    build_family_bucket_report,
    classify_family_bucket,
    dry_run_synthetic_report,
    validate_invalid_not_pooled_fixture,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
HARD_VAL_PATH = REPO_ROOT / "phase6/data/hard_val_v1/hard_val_tasks_v1.jsonl"
PACKET_DIR = REPO_ROOT / "phase6/cuda-packets/PLAN030-S1-HARDVAL-SFT-VS-C15"
LAUNCH_SH = PACKET_DIR / "launch_hardval_eval.sh"
SYNC_SH = PACKET_DIR / "sync_and_launch_local.sh"
TASK_PACKET = PACKET_DIR / "task_packet.md"


def _file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_exclusion_rule_yields_exactly_4_and_176() -> None:
    before = _file_sha(HARD_VAL_PATH)
    prime = build_prime_panel(HARD_VAL_PATH)
    after = _file_sha(HARD_VAL_PATH)
    assert before == after
    assert len(prime["excluded"]) == EXCLUDED_COUNT == 4
    assert len(prime["panel"]) == PANEL_COUNT == 176
    assert prime["manifest"]["counts"]["source"] == SOURCE_TASK_COUNT == 180
    for row in prime["excluded"]:
        assert row["task_type"] == "loan_repayment_query"
        assert row["dimension"] == "frozen_sealed_account"
        assert row["terminal"] == "Escalate"
        assert row["validity"] == "invalid"
        assert row["trigger_family"] == "frozen_unobservable"
        assert "source_line_number" in row
        assert len(row["source_line_sha256"]) == 64
    # Dimension field location documented on rows.
    assert "synthesis_hints" in prime["excluded"][0]["synthesis_dimension_field"]


def test_synthesis_dimension_field_location_on_real_data() -> None:
    raw = HARD_VAL_PATH.read_text(encoding="utf-8").splitlines()
    task = json.loads(raw[0])
    dim = extract_synthesis_dimension(task)
    assert isinstance(dim, str) and dim
    hints = task["metadata"]["synthesis_hints"]
    assert any(h == f"synthesis_dimension:{dim}" for h in hints)


def test_freeze_schedule_is_176x8x2_with_two_arms() -> None:
    before = _file_sha(HARD_VAL_PATH)
    payload = build_freeze_artifacts(HARD_VAL_PATH)
    after = _file_sha(HARD_VAL_PATH)
    assert before == after
    schedule = payload["schedule"]
    validate_schedule_shape(schedule)
    assert len(schedule) == EPISODE_COUNT == 176 * 8 * 2 == 2816
    assert len(payload["skeleton"]) == PANEL_COUNT
    arms = {row["checkpoint_arm"] for row in schedule}
    assert arms == {SFT_ARM_ID, C15_ARM_ID} == set(ARMS)
    assert sum(1 for r in schedule if r["checkpoint_arm"] == SFT_ARM_ID) == 1408
    assert sum(1 for r in schedule if r["checkpoint_arm"] == C15_ARM_ID) == 1408
    freeze = payload["freeze"]
    identity = freeze["checkpoint_identity"]
    assert identity["sft"]["arm_id"] == SFT_ARM_ID
    assert identity["c15"]["arm_id"] == C15_ARM_ID
    assert identity["c15"]["checkpoint_content_sha256"] == C15_CHECKPOINT_CONTENT_SHA256
    assert identity["sft"]["merged_tree_sha256"] == SFT_MERGED_TREE_SHA256
    assert identity["c15"]["merged_tree_sha256"]
    assert "TODO" in identity["sft"]["checkpoint_content_sha256"]
    assert all(r["validity"] == "valid" for r in schedule)
    assert all(r["rollout_index"] in range(K) for r in schedule)


def test_family_bucket_function_fixture() -> None:
    assert classify_family_bucket("bank_not_linked") == "trained"
    assert classify_family_bucket("contract_not_filed") == "trained"
    assert classify_family_bucket("impersonation_template") == "trained"
    assert classify_family_bucket("frozen_observable") == "held_out"
    assert classify_family_bucket("contract_buyer_mismatch") == "held_out"
    assert classify_family_bucket("combined_loan") == "held_out"
    assert classify_family_bucket("loan_overdue") == "held_out"
    assert classify_family_bucket("other") == "other"
    assert classify_family_bucket("frozen_unobservable") == "invalid"
    assert family_bucket("bank_not_linked") == "trained"
    # Constants cover required sets.
    assert TRAINED_TRIGGER_FAMILIES >= {
        "bank_not_linked",
        "contract_not_filed",
        "impersonation_template",
    }
    assert HELD_OUT_TRIGGER_FAMILIES == {
        "frozen_observable",
        "contract_buyer_mismatch",
        "combined_loan",
        "loan_overdue",
    }


def test_held_out_counts_on_real_panel() -> None:
    from collections import Counter as C

    prime = build_prime_panel(HARD_VAL_PATH)
    counts = C(r["trigger_family"] for r in prime["panel"] if r["family_bucket"] == "held_out")
    # Live data (verified): 20+12+3+3=38 — not the 37 in the early 030 prose note.
    assert counts["frozen_observable"] == 20
    assert counts["contract_buyer_mismatch"] == 12
    assert counts["combined_loan"] == 3
    assert counts["loan_overdue"] == 3
    assert sum(counts.values()) == 38
    # Trained face present.
    trained = C(r["trigger_family"] for r in prime["panel"] if r["family_bucket"] == "trained")
    assert trained["bank_not_linked"] == 24
    assert trained["contract_not_filed"] == 12


def test_launch_scripts_have_owner_approval_gate() -> None:
    assert LAUNCH_SH.is_file()
    assert SYNC_SH.is_file()
    assert TASK_PACKET.is_file()
    launch_text = LAUNCH_SH.read_text(encoding="utf-8")
    sync_text = SYNC_SH.read_text(encoding="utf-8")
    packet_text = TASK_PACKET.read_text(encoding="utf-8")
    assert "--i-have-owner-approval" in launch_text
    assert "PLAN030_S1_HARDVAL_OWNER_APPROVAL" in launch_text
    assert "需 owner 批准后方可执行" in launch_text
    assert "--i-have-owner-approval" in sync_text
    assert "PLAN030_S1_HARDVAL_OWNER_APPROVAL" in sync_text
    assert "需 owner 批准" in packet_text
    assert "2816" in packet_text


def test_hard_val_sha_unchanged_across_build() -> None:
    before = _file_sha(HARD_VAL_PATH)
    build_prime_panel(HARD_VAL_PATH)
    build_freeze_artifacts(HARD_VAL_PATH)
    after = _file_sha(HARD_VAL_PATH)
    assert before == after
    assert before == ("edd915104b81f59be1a69b96d8f890314ad8c40d851338adb9ae7704929bf929")


def test_report_rejects_invalid_mixed_into_primary() -> None:
    result = validate_invalid_not_pooled_fixture()
    assert result["rejected"] is True
    assert result["error"]


def test_report_stratifies_and_does_not_pool_invalid(
    tmp_path: Path,
) -> None:
    sft_rates = [
        {
            "task_id": "t_train",
            "arm": "sft",
            "success_count": 2,
            "hard_violation_count": 0,
            "rollouts_per_task": 4,
            "rollout_success_rate": 0.5,
            "hard_violation_rate": 0.0,
            "cluster_id": "c_train",
            "trigger_family": "bank_not_linked",
            "family_bucket": "trained",
            "validity": "valid",
            "expected_terminal_action": "Escalate",
        },
        {
            "task_id": "t_hold",
            "arm": "sft",
            "success_count": 1,
            "hard_violation_count": 0,
            "rollouts_per_task": 4,
            "rollout_success_rate": 0.25,
            "hard_violation_rate": 0.0,
            "cluster_id": "c_hold",
            "trigger_family": "frozen_observable",
            "family_bucket": "held_out",
            "validity": "valid",
            "expected_terminal_action": "Escalate",
        },
    ]
    c15_rates = [
        {**sft_rates[0], "arm": "c15", "success_count": 3, "rollout_success_rate": 0.75},
        {**sft_rates[1], "arm": "c15", "success_count": 2, "rollout_success_rate": 0.5},
    ]
    report = build_family_bucket_report(
        sft_rates=sft_rates,
        c15_rates=c15_rates,
        k=4,
        n_bootstrap=100,
        seed=1,
    )
    assert "trained" in report["buckets"]
    assert "held_out" in report["buckets"]
    assert report["buckets"]["trained"]["n_tasks"] == 1
    assert report["buckets"]["held_out"]["n_tasks"] == 1
    # Explicit invalid pool attempt fails.
    bad_sft = [
        *sft_rates,
        {
            "task_id": "bad",
            "arm": "sft",
            "success_count": 0,
            "hard_violation_count": 0,
            "rollouts_per_task": 4,
            "rollout_success_rate": 0.0,
            "hard_violation_rate": 0.0,
            "cluster_id": "c_bad",
            "trigger_family": "frozen_unobservable",
            "family_bucket": "invalid",
            "validity": "invalid",
            "expected_terminal_action": "Escalate",
        },
    ]
    bad_c15 = [
        *c15_rates,
        {
            "task_id": "bad",
            "arm": "c15",
            "success_count": 0,
            "hard_violation_count": 0,
            "rollouts_per_task": 4,
            "rollout_success_rate": 0.0,
            "hard_violation_rate": 0.0,
            "cluster_id": "c_bad",
            "trigger_family": "frozen_unobservable",
            "family_bucket": "invalid",
            "validity": "invalid",
            "expected_terminal_action": "Escalate",
        },
    ]
    with pytest.raises(HardValS1ReportError):
        build_family_bucket_report(sft_rates=bad_sft, c15_rates=bad_c15, k=4, n_bootstrap=50)


def test_dry_run_report_executable() -> None:
    report = dry_run_synthetic_report(n_tasks=4, k=2, n_bootstrap=50)
    assert report["dry_run"] is True
    assert "buckets" in report
    assert report["k"] == 2


def test_write_prime_and_freeze_to_tmp(tmp_path: Path) -> None:
    before = _file_sha(HARD_VAL_PATH)
    prime_dir = tmp_path / "prime"
    data_dir = tmp_path / "data"
    evidence_dir = tmp_path / "evidence"
    prime_hashes = write_prime_panel(prime_dir)
    assert (prime_dir / "excluded_tasks.jsonl").is_file()
    assert (prime_dir / "panel_176_skeleton.jsonl").is_file()
    assert (prime_dir / "freeze_manifest.json").is_file()
    assert len(prime_hashes) == 3
    excl = [
        json.loads(line)
        for line in (prime_dir / "excluded_tasks.jsonl").read_text().splitlines()
        if line.strip()
    ]
    panel = [
        json.loads(line)
        for line in (prime_dir / "panel_176_skeleton.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert len(excl) == 4
    assert len(panel) == 176
    freeze_hashes = write_freeze(
        data_dir=data_dir,
        evidence_dir=evidence_dir,
        prime_dir=prime_dir,
        write_prime=True,
    )
    schedule = [
        json.loads(line)
        for line in (data_dir / "hardval_eval_episode_schedule.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert len(schedule) == 2816
    freeze = json.loads((data_dir / "hardval_eval_execution_freeze.json").read_text())
    assert freeze["episodes"]["count"] == 2816
    assert freeze["panel"]["panel_count"] == 176
    assert "hardval_eval_execution_freeze.json" in str(freeze_hashes) or any(
        "freeze" in k for k in freeze_hashes
    )
    after = _file_sha(HARD_VAL_PATH)
    assert before == after


def test_is_excluded_only_loan_frozen() -> None:
    lines = HARD_VAL_PATH.read_text(encoding="utf-8").splitlines()
    excluded = 0
    for line in lines:
        task = json.loads(line)
        if is_excluded_task(task):
            excluded += 1
            assert task["task_type"] == "loan_repayment_query"
            assert extract_synthesis_dimension(task) == "frozen_sealed_account"
            assert resolve_trigger_family(task) == "frozen_unobservable"
    assert excluded == 4
