"""CPU unit tests for the P5-T4 W15 step-400 look additions (brief §4.5).

Minimal additive suite: the 0400 arm pin is exported and lives in
``DUAL_CANDIDATE_ARMS``; the dual preflight accepts ``look_step=400`` against
the unsigned E4 look receipt DRAFT (binding ``look_step400``); a 300-shaped
receipt must be rejected at look-step 400 (fail-closed) while still passing at
look-step 300 (300 look behavior unchanged); ``validate_dual_agent_path``
enforces the same non-empty / non-ckpt720 agent path for 0400 as for
0200/0300.  The existing step-200 dual suite is not touched.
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
    main,
    preflight,
    validate_dual_agent_path,
)
from phase6.plan030_p5_t4_phase_look import (
    ARM_BASELINE,
    ARM_CANDIDATE_200,
    ARM_CANDIDATE_300,
    ARM_CANDIDATE_400,
    CANDIDATE_CHECKPOINT_ID_200,
    CANDIDATE_CHECKPOINT_ID_300,
    CANDIDATE_CHECKPOINT_ID_400,
    DUAL_CANDIDATE_ARMS,
    LOOK_STEP_200,
    LOOK_STEP_300,
    LOOK_STEP_400,
    P5T4PhaseLookError,
)

DRAFT_RECEIPT = (
    REPO_ROOT
    / "phase6/artifacts/plan030_p5_t4_packet_evidence/owner_phase_e4_look_step400_receipt.DRAFT.json"
)
LAUNCHER_400 = REPO_ROOT / "phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_phase_look_400.sh"

ENV_OWNER_APPROVAL = "PLAN030_P5_T4_OWNER_APPROVAL"
ENV_LAUNCH_APPROVAL = "PLAN030_P5_T4_LAUNCH_APPROVAL"


def _receipt300(**overrides: object) -> dict[str, object]:
    """E3-shaped look receipt: authorizes look_step300 only (no look_step400)."""
    boundaries: dict[str, object] = {
        "look_step300": True,
        "t5_holdout": False,
        "holdout_access": False,
        "train_from_dense_merge": False,
    }
    boundaries.update(overrides)
    return {
        "schema_version": 1,
        "document_type": "ORCHESTRATOR_RECORDED_OWNER_P5_T4_PHASE_E3_LOOK_STEP300_RECEIPT",
        "decision_recorded_by": "orchestrator",
        "status": "AUTHORIZED_P5_T4_PHASE_E3_LOOK_STEP300_ONLY",
        "authorization_boundaries": boundaries,
    }


def _dense_dir(tmp_path: Path) -> Path:
    dense = tmp_path / "merged_4b_0400"
    dense.mkdir(parents=True, exist_ok=True)
    return dense


# ---------------------------------------------------------------------------
# 1. 0400 pins exported and accepted as a dual candidate arm
# ---------------------------------------------------------------------------


def test_step400_pins_exported_and_in_dual_arms() -> None:
    assert LOOK_STEP_400 == 400
    assert ARM_CANDIDATE_400 == "0400"
    assert CANDIDATE_CHECKPOINT_ID_400 == "0400"
    assert ARM_CANDIDATE_400 in DUAL_CANDIDATE_ARMS
    # 200/300 pins and arms are untouched
    assert LOOK_STEP_200 == 200
    assert ARM_CANDIDATE_200 in DUAL_CANDIDATE_ARMS
    assert CANDIDATE_CHECKPOINT_ID_200 == "0200"
    assert LOOK_STEP_300 == 300
    assert ARM_CANDIDATE_300 in DUAL_CANDIDATE_ARMS
    assert CANDIDATE_CHECKPOINT_ID_300 == "0300"


def test_dual_arm_choice_accepts_0400(tmp_path: Path) -> None:
    """``--look-step 400 --arm 0400`` is accepted by the dual CLI preflight and
    binds the E4 look receipt DRAFT (brief §0.5: 0400 accepted by dual)."""
    dense = _dense_dir(tmp_path)
    rc = main(
        [
            "preflight",
            "--look-step",
            "400",
            "--arm",
            "0400",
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
# 2. Dual preflight at look_step=400 binds look_step400 (fail-closed L2)
# ---------------------------------------------------------------------------


def test_dual_preflight_step400_binds_look_step400(tmp_path: Path) -> None:
    dense = _dense_dir(tmp_path)
    report = preflight(
        receipt_path=DRAFT_RECEIPT,
        arm=ARM_CANDIDATE_400,
        agent_path=str(dense),
        shard=0,
        look_step=LOOK_STEP_400,
    )
    assert report["status"] == "PASS"
    assert report["topology"]["mode"] == "t3b_style_dual_worker"
    assert report["receipt"]["look_step400"] is True
    assert report["shard"] == 0


def test_dual_preflight_step400_rejects_300_receipt(tmp_path: Path) -> None:
    """A 300 look receipt (look_step300=true, no look_step400) must fail at
    look-step 400 — the same receipt still passes at look-step 300."""
    receipt_path = tmp_path / "receipt300.json"
    receipt_path.write_text(json.dumps(_receipt300()), encoding="utf-8")
    with pytest.raises(P5T4PhaseLookError, match="look_step400"):
        preflight(receipt_path=receipt_path, look_step=LOOK_STEP_400)
    # 300 look behavior unchanged: the same receipt passes at look-step 300
    report = preflight(receipt_path=receipt_path, look_step=LOOK_STEP_300)
    assert report["status"] == "PASS"
    assert report["receipt"]["look_step300"] is True


# ---------------------------------------------------------------------------
# 3. 0400 agent-path gate (no silent fallback to ckpt720)
# ---------------------------------------------------------------------------


def test_0400_agent_path_required_and_never_ckpt720(tmp_path: Path) -> None:
    # 0400 with no agent path is rejected
    with pytest.raises(P5T4PhaseLookError):
        validate_dual_agent_path(ARM_CANDIDATE_400, None)
    with pytest.raises(P5T4PhaseLookError):
        validate_dual_agent_path(ARM_CANDIDATE_400, "   ")
    # 0400 with the ckpt720 baseline path is rejected (no silent fallback)
    with pytest.raises(P5T4PhaseLookError, match="REFUSES_SILENT_FALLBACK_TO_CKPT720"):
        validate_dual_agent_path(ARM_CANDIDATE_400, AGENT_PATH)
    # a real non-ckpt720 path resolves (require_exists=False for CPU evidence)
    resolved = validate_dual_agent_path(
        ARM_CANDIDATE_400, str(tmp_path / "merged_4b_0400"), require_exists=False
    )
    assert resolved != AGENT_PATH
    # baseline arm still serves only the frozen baseline path
    assert validate_dual_agent_path(ARM_BASELINE, None) == AGENT_PATH


def test_0400_unknown_arm_message_lists_0400() -> None:
    with pytest.raises(P5T4PhaseLookError, match="ckpt720\\|0200\\|0300\\|0400"):
        validate_dual_agent_path("9999", "/tmp/x")


# ---------------------------------------------------------------------------
# 4. 400 launcher: syntax, usage text (no 200/300 copy residue), dry run
# ---------------------------------------------------------------------------


def _run_bash(args: list[str], env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", *args],
        capture_output=True,
        text=True,
        env=dict(env) if env is not None else None,
        timeout=180,
    )


def test_launcher400_bash_n_syntax() -> None:
    result = _run_bash(["-n", str(LAUNCHER_400)])
    assert result.returncode == 0, result.stderr


def test_launcher400_usage_text_400_not_200() -> None:
    result = _run_bash([str(LAUNCHER_400), "--help"])
    assert result.returncode == 0
    assert "Usage: launch_p5_t4_phase_look_400.sh" in result.stdout
    assert "--arm ckpt720|0400" in result.stdout
    # the 300 launcher had copy residue saying look_200; 400 must not repeat it
    assert "look_200" not in result.stdout
    assert "launch_p5_t4_phase_look_200" not in result.stdout


def test_launcher400_text_guards() -> None:
    text = LAUNCHER_400.read_text(encoding="utf-8")
    assert "PHASE_LOOK_400_READY" in text
    assert "look_step400" in text
    assert "--look-step 400" in text
    assert "0400" in text
    assert 'LOOK_OUT_DIR="${LOOK_OUT_DIR:-/root/autodl-tmp/agentic-gov-runs/p5-t4/look-step400}"' in text
    assert 'TMPDIR="${TMPDIR:-/tmp/p5t4look400}"' in text
    assert "train_from_dense_merge" in text
    assert "promote_0300_to_t5" in text
    assert "promote_0400_to_t5" in text
    assert "PLAN030_P5_T4_LOOK_DUAL_LIVE_ENGINES" in text
    # must not demand the step-300 flag or training=false
    assert "look_step300 must be true" not in text
    assert "requires training=false" not in text


def test_launcher400_dry_run_ready(tmp_path: Path) -> None:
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
            str(LAUNCHER_400),
            "--i-have-owner-approval",
            "--dry-run",
            "--arm",
            "0400",
            "--shard",
            "0",
            "--agent-path",
            str(dense),
        ],
        env=env,
    )
    assert result.returncode == 0, result.stderr + result.stdout
    assert "PHASE_LOOK_400_READY" in result.stdout
    assert "dual_worker" in result.stdout
    assert "0 CUDA" in result.stdout


def test_launcher400_execute_fails_closed_without_gates(tmp_path: Path) -> None:
    receipt_sha = hashlib.sha256(DRAFT_RECEIPT.read_bytes()).hexdigest()
    env = {
        **os.environ,
        ENV_OWNER_APPROVAL: "1",
        ENV_LAUNCH_APPROVAL: "1",
        "OWNER_RECEIPT": str(DRAFT_RECEIPT),
        "OWNER_RECEIPT_SHA256": receipt_sha,
    }
    # L3: no execute gate -> NOT_AUTHORIZED exit 2 (never launches)
    result = _run_bash(
        [
            str(LAUNCHER_400),
            "--i-have-owner-approval",
            "--execute",
            "--arm",
            "0400",
            "--shard",
            "0",
            "--agent-path",
            str(tmp_path / "dense"),
        ],
        env=env,
    )
    assert result.returncode == 2
    assert "NOT_AUTHORIZED" in result.stderr + result.stdout


def test_launcher400_l2_rejects_step300_only_receipt(tmp_path: Path) -> None:
    # a 300-shaped receipt (look_step300=true, no look_step400) must fail the
    # 400 launcher L2 boundary
    receipt = tmp_path / "receipt300.json"
    receipt.write_text(json.dumps(_receipt300()), encoding="utf-8")
    receipt_sha = hashlib.sha256(receipt.read_bytes()).hexdigest()
    env = {
        **os.environ,
        ENV_OWNER_APPROVAL: "1",
        ENV_LAUNCH_APPROVAL: "1",
        "OWNER_RECEIPT": str(receipt),
        "OWNER_RECEIPT_SHA256": receipt_sha,
    }
    result = _run_bash(
        [str(LAUNCHER_400), "--i-have-owner-approval", "--dry-run"],
        env=env,
    )
    assert result.returncode == 2
    assert "NOT_AUTHORIZED" in result.stderr + result.stdout


# ---------------------------------------------------------------------------
# 5. DRAFT receipt shape guards (unsigned, no caps, no invented hashes)
# ---------------------------------------------------------------------------


def test_draft_receipt_unsigned_no_caps_no_fabricated_hashes() -> None:
    doc = json.loads(DRAFT_RECEIPT.read_text(encoding="utf-8"))
    assert doc["execution_authorized"] is False
    assert doc["owner_signature"] == "NOT_PRESENT_NOT_FORGED"
    assert doc["status"] == "DRAFT_NOT_SIGNED_EXECUTION_NOT_AUTHORIZED"
    assert doc["document_type"].endswith("_DRAFT")
    assert doc["phase"] == "E4_LOOK_400"
    boundaries = doc["authorization_boundaries"]
    assert boundaries["look_step400"] is True
    assert boundaries["training"] is False
    assert boundaries["r3_r4_at_400"] is True  # obligation note only
    assert boundaries["r3_r4_executed_by_this_receipt"] is False
    assert boundaries["write_r3_r4_jra_clean_true_without_jra_reattest"] is False
    assert doc["e4_train_receipt_sha256"] == "PENDING_E4_SIGNED_RECEIPT"
    # no look-hour / DeepSeek-call / RMB caps: all null
    budget = doc["budget"]
    assert budget["hardcoded_look_hours"] is None
    assert budget["deepseek_adjudicator_ceiling_live_calls"] is None
    assert budget["deepseek_adjudicator_ceiling_rmb"] is None
    assert budget["owner_decision"] == "NO_HOUR_CAP_NO_DEEPSEEK_CAP"
    # 0400 hashes are placeholders, not fabricated trees
    assert doc["identities"]["source_adapter_0400_tree_sha256"] == "TO_BE_MEASURED_AFTER_E4_TRAIN"
    assert doc["identities"]["dense_0400_tree_sha256"] == "TO_BE_MEASURED_AFTER_E4_TRAIN"


# ---------------------------------------------------------------------------
# 6. W17 steering-96 additive tests (brief §5)
# ---------------------------------------------------------------------------

STEERING96_DRAFT_RECEIPT = (
    REPO_ROOT
    / "phase6/artifacts/plan030_p5_t4_packet_evidence/owner_phase_e4_look_step400_receipt.STEERING96.DRAFT.json"
)


def test_w17_look400_preflight_partition_96_48_48(tmp_path: Path) -> None:
    """look_step=400 preflight reports the steering-96 partition (96 tasks,
    48+48 shards, 384+384 episodes)."""
    report = preflight(receipt_path=STEERING96_DRAFT_RECEIPT, look_step=LOOK_STEP_400)
    assert report["status"] == "PASS"
    assert report["panel"] == "96"
    assert report["look_step"] == 400
    p = report["partition"]
    assert p["total_tasks"] == 96
    assert p["total_episodes"] == 96 * 8 == 768
    assert p["shard0"]["tasks"] == 48 and p["shard0"]["episodes"] == 384
    assert p["shard1"]["tasks"] == 48 and p["shard1"]["episodes"] == 384
    topos = report["topology"]
    assert topos["panel"] == "96"
    assert topos["label"] == "STRATIFIED_96_STEERING_CHECK"
    assert [pr["episodes"] for pr in topos["processes"]] == [384, 384]


def test_w17_look200_preflight_still_full_300_150_150() -> None:
    """Regression: look_step=200 preflight stays the full 300 / 150+150 path."""
    report = preflight(look_step=LOOK_STEP_200)
    assert report["status"] == "PASS"
    assert report["panel"] == "full"
    assert report["look_step"] == 200
    p = report["partition"]
    assert p["total_tasks"] == 300
    assert p["total_episodes"] == 2400
    assert p["shard0"]["tasks"] == 150 and p["shard0"]["episodes"] == 1200
    assert p["shard1"]["tasks"] == 150 and p["shard1"]["episodes"] == 1200
    assert [pr["episodes"] for pr in report["topology"]["processes"]] == [1200, 1200]


def test_w17_steering96_draft_execution_not_authorized() -> None:
    """The new STEERING96 DRAFT receipt is unsigned and not executable."""
    doc = json.loads(STEERING96_DRAFT_RECEIPT.read_text(encoding="utf-8"))
    assert doc["execution_authorized"] is False
    assert doc["owner_signature"] == "NOT_PRESENT_NOT_FORGED"
    assert doc["status"] == "DRAFT_NOT_SIGNED_EXECUTION_NOT_AUTHORIZED"
    assert "STEERING96" in doc["document_type"] and doc["document_type"].endswith("_DRAFT")
    assert doc["label"] == "STRATIFIED_96_STEERING_CHECK"
    assert doc["not_full_dev_look"] is True
    assert doc["supersedes_receipt_sha256"] == "2ded3dbc5c5104ee58112822c15bf86cb83e480510139ba1ed264d366a59327d"
    assert doc["look"]["look_episodes"] == 1536
    assert doc["look"]["episodes_per_arm"] == 768
    assert doc["look"]["n_tasks"] == 96 and doc["look"]["k"] == 8
    assert doc["look"]["fresh_both_arms"] is True
    assert doc["look"]["baseline_reuse"] is False
    assert doc["look"]["off_peak_preferred"] is True
    assert doc["look"]["panel"]["task_id_list_sha256"] == "d05071cc79325c3b571c370833be62d21d07c0bb7545d36ef4b3580676d7a220"
    assert doc["look"]["panel"]["manifest_file_sha256"] == "c48f287a3627360f6de65e7128c61c51b35e2bca954537ff93e2987d752f0083"
    assert doc["look"]["panel"]["manifest_self_sha256"] == "ad68d81101e8c8bffb9950c0f78403bd033eff1b21cea830514c91ed7510981d"
    b = doc["authorization_boundaries"]
    assert b["look_step400"] is True and b["training"] is False
    assert b["steering_96"] is True
    assert b["t5_holdout"] is False and b["holdout_access"] is False
    assert b["steps_401_plus"] is False and b["phase_E4_and_beyond"] is False
    assert b["r3_r4_at_400"] is True and b["r3_r4_executed_by_this_receipt"] is False
    assert doc["look"]["r3_r4"]["r3_r4_extract"] == "export_collect_schedule"
    assert doc["look"]["r3_r4"]["r3_r4_slots"] == 192
    assert doc["identities"]["dense_0400_tree_sha256"] == "TO_BE_MEASURED_AFTER_MERGE_AT_POWER_ON"
    assert doc["identities"]["source_adapter_0400_tree_sha256"] == "TO_BE_MEASURED_AFTER_MERGE_AT_POWER_ON"
    assert all(x is None for x in (doc["budget"]["hardcoded_look_hours"], doc["budget"]["deepseek_adjudicator_ceiling_live_calls"], doc["budget"]["deepseek_adjudicator_ceiling_rmb"]))
    na = doc["not_authorized"]
    for item in (
        "launch_or_power_on_under_this_draft",
        "reuse_step300_ckpt720_baseline_instead_of_rerunning",
        "t5_final_holdout",
        "holdout_access",
        "write_r3_r4_jra_clean_true_without_jra_reattest",
        "treat_96_steering_look_as_full_300_r2_or_selector",
        "commit_or_push",
    ):
        assert item in na


def test_w17_launcher400_dry_run_prints_steering_96(tmp_path: Path) -> None:
    """steering-96 launcher dry-run prints 96 tasks / 1536 episodes / STEERING_96."""
    dense = _dense_dir(tmp_path)
    receipt_sha = hashlib.sha256(STEERING96_DRAFT_RECEIPT.read_bytes()).hexdigest()
    env = {
        **os.environ,
        ENV_OWNER_APPROVAL: "1",
        ENV_LAUNCH_APPROVAL: "1",
        "OWNER_RECEIPT": str(STEERING96_DRAFT_RECEIPT),
        "OWNER_RECEIPT_SHA256": receipt_sha,
    }
    result = _run_bash(
        [
            str(LAUNCHER_400),
            "--i-have-owner-approval",
            "--dry-run",
            "--arm",
            "0400",
            "--shard",
            "0",
            "--agent-path",
            str(dense),
        ],
        env=env,
    )
    assert result.returncode == 0, result.stderr + result.stdout
    out = result.stdout
    assert "PHASE_LOOK_400_READY" in out
    assert "dev_tasks=96" in out
    assert "768+768=1536" in out
    assert "label=STRATIFIED_96_STEERING_CHECK" in out
    assert "STEERING96" in out.upper()  # steering-96 amendment marker from L2
    assert "fresh_both_arms=1 baseline_reuse=0" in out
    assert "48_tasks+384_episodes" in out
