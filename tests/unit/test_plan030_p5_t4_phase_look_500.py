"""CPU unit tests for the P5-T4 W21 step-500 look additions (brief §4.3).

Minimal additive suite: the 0500 arm pin is exported and lives in
``DUAL_CANDIDATE_ARMS``; ``resolve_dual_panel`` defaults to the steering-96
panel at look_step 500 (same as 400) while 200/300 stay ``full``; preflight at
look_step=500 reports the 96/48+48/384+384 partition and binds the unsigned
E5 look receipt DRAFT (``look_step500``); the DRAFT is not executable; the
500 launcher dry-run prints 96 / 1536 / STEERING_96.  Existing 400 / look_dual /
look_96 suites are untouched.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

import pytest
from phase6.plan030_p5_t4_contract import AGENT_PATH, REPO_ROOT
from phase6.plan030_p5_t4_look_dual import (
    PANEL_FULL,
    PANEL_STEERING_96,
    main,
    preflight,
    resolve_dual_panel,
    validate_dual_agent_path,
)
from phase6.plan030_p5_t4_phase_look import (
    ARM_BASELINE,
    ARM_CANDIDATE_200,
    ARM_CANDIDATE_300,
    ARM_CANDIDATE_400,
    ARM_CANDIDATE_500,
    CANDIDATE_CHECKPOINT_ID_400,
    CANDIDATE_CHECKPOINT_ID_500,
    DUAL_CANDIDATE_ARMS,
    LOOK_STEP_200,
    LOOK_STEP_300,
    LOOK_STEP_400,
    LOOK_STEP_500,
    P5T4PhaseLookError,
)

DRAFT_RECEIPT = (
    REPO_ROOT
    / "phase6/artifacts/plan030_p5_t4_packet_evidence/owner_phase_e5_look_step500_receipt.STEERING96.DRAFT.json"
)
LAUNCHER_500 = REPO_ROOT / "phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_phase_look_500.sh"

ENV_OWNER_APPROVAL = "PLAN030_P5_T4_OWNER_APPROVAL"
ENV_LAUNCH_APPROVAL = "PLAN030_P5_T4_LAUNCH_APPROVAL"


def _dense_dir(tmp_path: Path) -> Path:
    dense = tmp_path / "merged_4b_0500"
    dense.mkdir(parents=True, exist_ok=True)
    return dense


# ---------------------------------------------------------------------------
# 1. resolve_dual_panel: 400/500 default 96; 200/300 stay full (regression)
# ---------------------------------------------------------------------------


def test_resolve_dual_panel_step500_defaults_96() -> None:
    assert resolve_dual_panel(LOOK_STEP_500, None) == PANEL_STEERING_96
    assert resolve_dual_panel(LOOK_STEP_400, None) == PANEL_STEERING_96
    # explicit panel wins regardless of step
    assert resolve_dual_panel(LOOK_STEP_500, PANEL_FULL) == PANEL_FULL
    assert resolve_dual_panel(LOOK_STEP_500, PANEL_STEERING_96) == PANEL_STEERING_96


def test_resolve_dual_panel_step200_300_regression_full() -> None:
    assert resolve_dual_panel(LOOK_STEP_200, None) == PANEL_FULL
    assert resolve_dual_panel(LOOK_STEP_300, None) == PANEL_FULL


# ---------------------------------------------------------------------------
# 2. 0500 pins exported and accepted as a dual candidate arm
# ---------------------------------------------------------------------------


def test_step500_pins_exported_and_in_dual_arms() -> None:
    assert LOOK_STEP_500 == 500
    assert ARM_CANDIDATE_500 == "0500"
    assert CANDIDATE_CHECKPOINT_ID_500 == "0500"
    assert ARM_CANDIDATE_500 in DUAL_CANDIDATE_ARMS
    # 200/300/400 pins and arms untouched
    assert LOOK_STEP_200 == 200 and ARM_CANDIDATE_200 in DUAL_CANDIDATE_ARMS
    assert LOOK_STEP_300 == 300 and ARM_CANDIDATE_300 in DUAL_CANDIDATE_ARMS
    assert LOOK_STEP_400 == 400 and ARM_CANDIDATE_400 in DUAL_CANDIDATE_ARMS
    assert CANDIDATE_CHECKPOINT_ID_400 == "0400"


def test_dual_preflight_step500_partition_96_48_48(tmp_path: Path) -> None:
    """look_step=500 preflight reports the steering-96 partition (96 tasks,
    48+48 shards, 384+384 episodes) and binds look_step500."""
    dense = _dense_dir(tmp_path)
    report = preflight(
        receipt_path=DRAFT_RECEIPT,
        arm=ARM_CANDIDATE_500,
        agent_path=str(dense),
        shard=0,
        look_step=LOOK_STEP_500,
    )
    assert report["status"] == "PASS"
    assert report["panel"] == "96"
    assert report["look_step"] == 500
    assert report["receipt"]["look_step500"] is True
    assert report["shard"] == 0
    p = report["partition"]
    assert p["total_tasks"] == 96
    assert p["total_episodes"] == 96 * 8 == 768
    assert p["shard0"]["tasks"] == 48 and p["shard0"]["episodes"] == 384
    assert p["shard1"]["tasks"] == 48 and p["shard1"]["episodes"] == 384
    topos = report["topology"]
    assert topos["panel"] == "96"
    assert topos["label"] == "STRATIFIED_96_STEERING_CHECK"
    assert [pr["episodes"] for pr in topos["processes"]] == [384, 384]


def test_preflight_look_flag_look_step500(tmp_path: Path) -> None:
    """look_step==500 routes the receipt verify to look_flag 'look_step500'
    (fail-closed L2 on the E5 draft receipt)."""
    report = preflight(
        receipt_path=DRAFT_RECEIPT,
        look_step=LOOK_STEP_500,
    )
    assert report["status"] == "PASS"
    assert report["receipt"]["check"] == "p5_t4_look_step500_receipt_boundary"
    assert report["receipt"]["look_step500"] is True


def test_dual_arm_choice_accepts_0500(tmp_path: Path) -> None:
    """``--look-step 500 --arm 0500`` is accepted by the dual CLI preflight
    and binds the E5 look receipt DRAFT."""
    dense = _dense_dir(tmp_path)
    rc = main(
        [
            "preflight",
            "--look-step",
            "500",
            "--arm",
            "0500",
            "--shard",
            "0",
            "--agent-path",
            str(dense),
            "--receipt",
            str(DRAFT_RECEIPT),
        ]
    )
    assert rc == 0


# ---------------------------------------------------------------------------
# 3. 0500 agent-path gate (no silent fallback to ckpt720)
# ---------------------------------------------------------------------------


def test_0500_agent_path_required_and_never_ckpt720(tmp_path: Path) -> None:
    with pytest.raises(P5T4PhaseLookError):
        validate_dual_agent_path(ARM_CANDIDATE_500, None)
    with pytest.raises(P5T4PhaseLookError, match="REFUSES_SILENT_FALLBACK_TO_CKPT720"):
        validate_dual_agent_path(ARM_CANDIDATE_500, AGENT_PATH)
    resolved = validate_dual_agent_path(
        ARM_CANDIDATE_500, str(tmp_path / "merged_4b_0500"), require_exists=False
    )
    assert resolved != AGENT_PATH
    assert validate_dual_agent_path(ARM_BASELINE, None) == AGENT_PATH


def test_0500_unknown_arm_message_lists_0500() -> None:
    with pytest.raises(P5T4PhaseLookError, match="ckpt720\\|0200\\|0300\\|0400\\|0500"):
        validate_dual_agent_path("9999", "/tmp/x")


# ---------------------------------------------------------------------------
# 4. launcher: syntax, usage text, dry-run 96/1536/STEERING_96
# ---------------------------------------------------------------------------


def _run_bash(args: list[str], env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", *args],
        capture_output=True,
        text=True,
        env=dict(env) if env is not None else None,
        timeout=180,
    )


def test_launcher500_bash_n_syntax() -> None:
    result = _run_bash(["-n", str(LAUNCHER_500)])
    assert result.returncode == 0, result.stderr


def test_launcher500_usage_text_500_not_400() -> None:
    result = _run_bash([str(LAUNCHER_500), "--help"])
    assert result.returncode == 0
    assert "Usage: launch_p5_t4_phase_look_500.sh" in result.stdout
    assert "--arm ckpt720|0500" in result.stdout
    assert "launch_p5_t4_phase_look_400" not in result.stdout


def test_launcher500_text_guards() -> None:
    text = LAUNCHER_500.read_text(encoding="utf-8")
    assert "PHASE_LOOK_500_READY" in text
    assert "look_step500" in text
    assert "--look-step 500" in text
    assert "0500" in text
    assert 'LOOK_OUT_DIR="${LOOK_OUT_DIR:-/root/autodl-tmp/agentic-gov-runs/p5-t4/look-step500}"' in text
    assert 'TMPDIR="${TMPDIR:-/tmp/p5t4look500}"' in text
    assert "train_from_dense_merge" in text
    assert "promote_0400_to_t5" in text
    assert "promote_0500_to_t5" in text
    assert "PLAN030_P5_T4_LOOK_DUAL_LIVE_ENGINES" in text
    assert "look_step400 must be true" not in text
    assert "requires training=false" not in text


def test_launcher500_dry_run_prints_steering_96(tmp_path: Path) -> None:
    dense = _dense_dir(tmp_path)
    receipt_sha = hashlib.sha256(DRAFT_RECEIPT.read_bytes()).hexdigest()
    env = {
        **os.environ,
        ENV_OWNER_APPROVAL: "1",
        ENV_LAUNCH_APPROVAL: "1",
        "OWNER_RECEIPT": str(DRAFT_RECEIPT),
        "OWNER_RECEIPT_SHA256": receipt_sha,
    }
    result = _run_bash(
        [
            str(LAUNCHER_500),
            "--i-have-owner-approval",
            "--dry-run",
            "--arm",
            "0500",
            "--shard",
            "0",
            "--agent-path",
            str(dense),
        ],
        env=env,
    )
    assert result.returncode == 0, result.stderr + result.stdout
    out = result.stdout
    assert "PHASE_LOOK_500_READY" in out
    assert "look_step=500" in out
    assert "dev_tasks=96" in out
    assert "768+768=1536" in out
    assert "label=STRATIFIED_96_STEERING_CHECK" in out
    assert "STEERING96" in out.upper()
    assert "fresh_both_arms=1 baseline_reuse=0" in out
    assert "48_tasks+384_episodes" in out
    assert "0 CUDA" in out


def test_launcher500_execute_fails_closed_without_gates(tmp_path: Path) -> None:
    dense = _dense_dir(tmp_path)
    receipt_sha = hashlib.sha256(DRAFT_RECEIPT.read_bytes()).hexdigest()
    env = {
        **os.environ,
        ENV_OWNER_APPROVAL: "1",
        ENV_LAUNCH_APPROVAL: "1",
        "OWNER_RECEIPT": str(DRAFT_RECEIPT),
        "OWNER_RECEIPT_SHA256": receipt_sha,
    }
    result = _run_bash(
        [
            str(LAUNCHER_500),
            "--i-have-owner-approval",
            "--execute",
            "--arm",
            "0500",
            "--shard",
            "0",
            "--agent-path",
            str(dense),
        ],
        env=env,
    )
    assert result.returncode == 2
    assert "NOT_AUTHORIZED" in result.stderr + result.stdout


# ---------------------------------------------------------------------------
# 5. DRAFT receipt shape guards (unsigned, no caps, no fabricated hashes)
# ---------------------------------------------------------------------------


def test_draft_receipt_unsigned_no_caps_no_fabricated_hashes() -> None:
    doc = json.loads(DRAFT_RECEIPT.read_text(encoding="utf-8"))
    assert doc["execution_authorized"] is False
    assert doc["owner_signature"] == "NOT_PRESENT_NOT_FORGED"
    assert doc["status"] == "DRAFT_NOT_SIGNED_EXECUTION_NOT_AUTHORIZED"
    assert doc["document_type"].endswith("_DRAFT") and "STEERING96" in doc["document_type"]
    assert doc["phase"] == "E5_LOOK_500"
    assert doc["label"] == "STRATIFIED_96_STEERING_CHECK"
    assert doc["not_full_dev_look"] is True and doc["steering_96"] is True
    b = doc["authorization_boundaries"]
    assert b["look_step500"] is True and b["training"] is False
    assert b["steering_96"] is True
    assert b["t5_holdout"] is False and b["holdout_access"] is False
    assert b["train_from_dense_merge"] is False
    assert b["promote_0400_to_t5"] is False and b["promote_0500_to_t5"] is False
    assert b["phase_E5_and_beyond"] is False and b["steps_501_plus"] is False
    assert b["r3_r4_at_400"] is True and b["r3_r4_at_500"] is False
    assert b["r3_r4_executed_by_this_receipt"] is False
    assert b["write_r3_r4_jra_clean_true_without_jra_reattest"] is False
    assert b["full_trajectory_persist_fail_closed"] is True
    assert doc["implementation_base_commit"] == "766a1baafe8d80c0bfb7cdc122f580eb001267d3"
    assert doc["identities"]["e4_train_receipt_sha256"] == "d7838798af86b4a5dfed48de8ec1c2821851a586db5598a5fbc946311551f56b"
    assert doc["identities"]["e4_look_step400_steering96_receipt_sha256"] == "e97155ac222ae481b7920c50d9d5a44b8d3dfbee0ed343482942a50cefa116a0"
    # 0500 hashes are placeholders, not fabricated trees
    assert doc["identities"]["dense_0500_tree_sha256"] == "TO_BE_MEASURED_AFTER_E5_TRAIN"
    assert doc["identities"]["source_adapter_0500_tree_sha256"] == "TO_BE_MEASURED_AFTER_E5_TRAIN"
    look = doc["look"]
    assert look["look_step"] == 500 and look["look_episodes"] == 1536
    assert look["episodes_per_arm"] == 768
    assert look["n_tasks"] == 96 and look["k"] == 8
    assert look["shards"] == "48_tasks+384_episodes_per_card"
    assert look["fresh_both_arms"] is True and look["baseline_reuse"] is False
    assert look["off_peak_preferred"] is True
    assert look["panel"]["task_id_list_sha256"] == "d05071cc79325c3b571c370833be62d21d07c0bb7545d36ef4b3580676d7a220"
    assert look["panel"]["manifest_file_sha256"] == "c48f287a3627360f6de65e7128c61c51b35e2bca954537ff93e2987d752f0083"
    assert look["panel"]["manifest_self_sha256"] == "ad68d81101e8c8bffb9950c0f78403bd033eff1b21cea830514c91ed7510981d"
    # no caps: all null
    budget = doc["budget"]
    assert budget["hardcoded_look_hours"] is None
    assert budget["deepseek_adjudicator_ceiling_live_calls"] is None
    assert budget["deepseek_adjudicator_ceiling_rmb"] is None
    assert budget["owner_decision"] == "NO_HOUR_CAP_NO_DEEPSEEK_CAP"
    na = doc["not_authorized"]
    for item in (
        "launch_or_power_on_under_this_draft",
        "t5_final_holdout",
        "holdout_access",
        "train_steps_501_plus",
        "treat_96_steering_look_as_full_300_r2_selector_or_pass_verify",
        "treat_0500_as_t5_candidate",
        "reuse_400_baseline_for_step500_look",
        "write_r3_r4_jra_clean_true_without_jra_reattest",
        "auto_execute_r3_r4_at_500",
        "launch_void_4800_receipt_2ded3dbc",
        "commit_or_push",
    ):
        assert item in na
