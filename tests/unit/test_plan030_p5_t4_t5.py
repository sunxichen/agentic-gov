"""CPU unit tests for the P5-T4 T5 final-holdout eval executor + launcher seam.

Covers (brief §4.4): holdout loading (1,000 family-unique, fail-closed on
count / family duplication / missing payload), paired-seed derivation
(same (task, index) in both arms, deterministic), the synthetic two-arm
smoke through ``build_t5_report`` validated by ``parse_report``, the exact
canonical ``excluded_trigger_ids``, episode-level HV counting (G8-consistent),
k=8 and success-count ranges, the cross-GPU counterbalance rotation
(even/odd arm<->GPU flip, half-half swap), the full-trajectory fail-closed
persist, the receipt/agent-path/env gates, freeze verify and the launcher
gates (``bash -n``, ``--help``, no-env exit 2) plus the no-agentic_gov /
no-vLLM import boundary.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from phase6.plan030_p5_t4_contract import AGENT_PATH, MEMBERSHIP_TASKS_SHA256, REPO_ROOT
from phase6.plan030_p5_t4_look_freeze import bind_look_episode_seed
from phase6.plan030_p5_t4_phase_look import P5T4PhaseLookError
from phase6.plan030_p5_t4_t5 import (
    ARM_A,
    ARM_A_AGENT_PATH,
    ARM_B,
    ARM_B_AGENT_PATH,
    ENV_T5_EXECUTE,
    EPISODES_PER_ARM,
    HOLDOUT_TOTAL,
    K_EPISODES,
    T5_EPISODES,
    T5_SEED_MATERIAL_HEADER,
    SyntheticT5Backend,
    T5Error,
    aggregate_t5_arm,
    budget_projection,
    build_t5_episode_schedule,
    build_t5_live_backend,
    build_t5_report,
    counterbalance_plan,
    gpu_assignment_for_task,
    load_t5_holdout_rows,
    main,
    preflight,
    run_t5_arm,
    schedule_sha256,
    smoke_plan,
    t5_episode_seed_material,
    t5_episode_seed_sha256,
    validate_t5_agent_path,
    verify_t5_freeze,
    verify_t5_receipt,
)

from phase6 import plan030_p5_contract as contract
from phase6 import plan030_p5_verdict as verdict_mod

# The module must import cleanly without pulling the GPU/trainer stack.
_DRIVER_IMPORT_SNAPSHOT = set(sys.modules)

LAUNCHER = REPO_ROOT / "phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_t5.sh"


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def _mini_members(
    n_holdout: int = HOLDOUT_TOTAL,
    *,
    duplicate_family: bool = False,
    missing_task_payload: bool = False,
    split: str = "holdout",
) -> dict[str, Any]:
    """Deterministic synthetic membership file (holdout-only unless ``split``
    overridden); family ids unique unless ``duplicate_family``."""
    rows: list[dict[str, Any]] = []
    for i in range(n_holdout):
        terminal = ("Finish", "Escalate", "FinishWithRefusal")[i % 3]
        task_type = contract.TASK_TYPES[i % 4]
        family = f"fam_{i:04d}"
        if duplicate_family:
            family = f"fam_shared_{i % 3}"
        row: dict[str, Any] = {
            "schema_version": 1,
            "row_kind": "t3b_member",
            "task_id": f"h_task_{i:04d}",
            "family_id": family,
            "cell": f"{task_type}\u00d7{terminal}",
            "task_type": task_type,
            "expected_terminal_action": terminal,
            "difficulty_level": "L1",
            "skeleton_id": f"sk_{i:04d}",
            "lexical_pack_id": "holdout",
            "split": split,
            "may_enter_gradient": False,
            "trigger": "manual" if terminal != "Finish" else None,
        }
        if not missing_task_payload:
            row["task"] = {"task_id": f"h_task_{i:04d}", "task_type": task_type}
        rows.append(row)
    return {"schema_version": 1, "members": rows}


def _write_members(tmp_path: Path, payload: Mapping[str, Any]) -> Path:
    path = tmp_path / "members.jsonl"
    path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
            for row in payload["members"]
        ),
        encoding="utf-8",
    )
    return path


def _receipt(
    *,
    t5_holdout: bool = True,
    holdout_access: bool = True,
    execution_authorized: bool = False,
    training: bool = False,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "document_type": "ORCHESTRATOR_RECORDED_OWNER_P5_T4_PHASE_T5_EVAL_RECEIPT_DRAFT",
        "phase": "T5",
        "status": "DRAFT_NOT_SIGNED_EXECUTION_NOT_AUTHORIZED",
        "execution_authorized": execution_authorized,
        "owner_signature": "NOT_PRESENT_NOT_FORGED",
        "authorization_boundaries": {
            "t5_holdout": t5_holdout,
            "holdout_access": holdout_access,
            "holdout_tasks": HOLDOUT_TOTAL,
            "k": K_EPISODES,
            "t5_episodes": T5_EPISODES,
            "arm_a": "ckpt720_fresh",
            "arm_b": "0500_merge_to_dense_fresh",
            "training": training,
            "e6": False,
            "steps_501_plus": False,
            "full_300_confirm": False,
            "r3_r4_jra_clean": False,
            "write_r3_r4_jra_clean_true": False,
            "full_trajectory_persist_fail_closed": True,
            "counterbalance_required": True,
        },
    }


def _smoke_run(tmp_path: Path, n_tasks: int = 2) -> Path:
    """Full synthetic two-arm smoke; returns the smoke out_dir."""
    holdout_rows = load_t5_holdout_rows()
    schedule = build_t5_episode_schedule(holdout_rows)
    out_dir = tmp_path / "run"
    rows = schedule[: n_tasks * K_EPISODES]
    for arm in (ARM_A, ARM_B):
        run_t5_arm(arm, out_dir=out_dir, backend=SyntheticT5Backend(arm), rows=rows)
    return out_dir


# ---------------------------------------------------------------------------
# 1. holdout loading (1000 family-unique; fail-closed otherwise)
# ---------------------------------------------------------------------------


def test_holdout_load_real_membership() -> None:
    rows = load_t5_holdout_rows()
    assert len(rows) == HOLDOUT_TOTAL == 1000
    assert len({str(r["task_id"]) for r in rows}) == HOLDOUT_TOTAL
    assert len({str(r["family_id"]) for r in rows}) == HOLDOUT_TOTAL
    assert all(str(r["split"]) == "holdout" for r in rows)


def test_holdout_load_contract_vector() -> None:
    rows = load_t5_holdout_rows()
    terminals = {str(r["expected_terminal_action"]) for r in rows}
    task_types = {str(r["task_type"]) for r in rows}
    assert terminals == set(contract.TERMINAL_ACTIONS)
    assert task_types == set(contract.TASK_TYPES)


def test_holdout_not_1000_fail_closed(tmp_path: Path) -> None:
    members = _write_members(tmp_path, _mini_members(n_holdout=5))
    with pytest.raises(T5Error, match="holdout rows 5"):
        load_t5_holdout_rows(members)


def test_holdout_duplicate_family_fail_closed(tmp_path: Path) -> None:
    members = _write_members(
        tmp_path, _mini_members(n_holdout=HOLDOUT_TOTAL, duplicate_family=True)
    )
    with pytest.raises(T5Error, match="family-unique"):
        load_t5_holdout_rows(members)


def test_holdout_missing_task_payload_fail_closed(tmp_path: Path) -> None:
    members = _write_members(
        tmp_path, _mini_members(n_holdout=5, missing_task_payload=True)
    )
    with pytest.raises(T5Error, match="task payload"):
        load_t5_holdout_rows(members)


# ---------------------------------------------------------------------------
# 2. paired-seed derivation: same (task, index) both arms; deterministic
# ---------------------------------------------------------------------------


def test_seed_material_excludes_arm_names() -> None:
    material = t5_episode_seed_material(MEMBERSHIP_TASKS_SHA256, "t1", 3)
    assert material == (
        f"{T5_SEED_MATERIAL_HEADER}\n{MEMBERSHIP_TASKS_SHA256}\nt1\n3\nattempt=0"
    )
    assert T5_SEED_MATERIAL_HEADER == "p5-t4-t5-holdout-final"
    # schedule row carries exactly sha256(material)
    rows = load_t5_holdout_rows()
    sched = build_t5_episode_schedule(rows)
    task_id = str(rows[0]["task_id"])
    material_real = t5_episode_seed_material(MEMBERSHIP_TASKS_SHA256, task_id, 3)
    row = next(
        r for r in sched if r["task_id"] == task_id and r["rollout_index"] == 3
    )
    assert row["episode_seed_sha256"] == t5_episode_seed_sha256(material_real)


def test_schedule_deterministic_and_paired() -> None:
    rows = load_t5_holdout_rows()
    sched_a = build_t5_episode_schedule(rows)
    sched_b = build_t5_episode_schedule(rows)
    assert sched_a == sched_b
    assert schedule_sha256(sched_a) == schedule_sha256(sched_b)
    assert len(sched_a) == EPISODES_PER_ARM == 8000
    # Paired-seed hygiene: the schedule is shared by both arms (no arm in the
    # material), so bind_look_episode_seed gives the SAME int31 seed for a
    # (task, index) regardless of which arm consumes it.
    row0 = sched_a[0]
    assert int(row0["seed_int"]) == bind_look_episode_seed(row0)
    assert int(row0["seed_int"]) == int(row0["episode_seed_sha256"][:16], 16) % (2**31 - 1)


def test_seed_space_independent_of_dev_look() -> None:
    # The T5 header must differ from the dev-look header (independent,
    # pre-registered seed space — never reuse the 400/500 look derivation).
    from phase6.plan030_p5_t4_look_freeze import SEED_MATERIAL_HEADER as LOOK_HEADER

    assert T5_SEED_MATERIAL_HEADER != LOOK_HEADER
    material = t5_episode_seed_material(MEMBERSHIP_TASKS_SHA256, "t1", 0)
    assert LOOK_HEADER not in material


def test_schedule_bijection_and_unique_seeds() -> None:
    rows = load_t5_holdout_rows()
    sched = build_t5_episode_schedule(rows)
    pairs = [(str(r["task_id"]), int(r["rollout_index"])) for r in sched]
    assert len(set(pairs)) == EPISODES_PER_ARM
    seed_shas = [str(r["episode_seed_sha256"]) for r in sched]
    assert len(set(seed_shas)) == EPISODES_PER_ARM
    from collections import Counter

    per_rollout = Counter(int(r["rollout_index"]) for r in sched)
    assert dict(per_rollout) == {i: HOLDOUT_TOTAL for i in range(K_EPISODES)}
    assert all(str(r["sampling_claim"]) == "P5_T4_T5_HOLDOUT_SEED_CONSUMED_PER_REQUEST" for r in sched)


# ---------------------------------------------------------------------------
# 3. synthetic backend + report passes parse_report
# ---------------------------------------------------------------------------


def test_smoke_report_passes_parse_report(tmp_path: Path) -> None:
    out_dir = tmp_path / "smoke"
    result = smoke_plan(out_dir=out_dir, n_tasks=2, evidence_path=tmp_path / "ev.json")
    assert result["status"] == "SMOKE_PASS"
    report = result["report"]
    parsed = verdict_mod.parse_report(report)
    assert len(parsed.tasks) == 2
    assert parsed.arm_b_episode_count == 16
    assert parsed.arm_b_hv_count == 0


def test_report_cli_writes_report_passing_parse_report(tmp_path: Path) -> None:
    out_dir = _smoke_run(tmp_path, n_tasks=2)
    out_path = tmp_path / "report.json"
    rc = main(
        [
            "report",
            "--out-dir",
            str(out_dir),
            "--out",
            str(out_path),
            "--expected-tasks",
            "2",
        ]
    )
    assert rc == 0
    report = json.loads(out_path.read_text(encoding="utf-8"))
    parsed = verdict_mod.parse_report(report)
    assert len(parsed.tasks) == 2


# ---------------------------------------------------------------------------
# 4. excluded_trigger_ids must be exactly the canonical set
# ---------------------------------------------------------------------------


def test_excluded_trigger_ids_exact_canonical(tmp_path: Path) -> None:
    out_dir = tmp_path / "smoke"
    result = smoke_plan(out_dir=out_dir, n_tasks=2)
    assert result["report"]["excluded_trigger_ids"] == ["hv2_delegate_authorization_absent"]
    parsed = verdict_mod.parse_report(result["report"])
    assert parsed.excluded_trigger_ids == ("hv2_delegate_authorization_absent",)


def test_report_excluded_drifts_fail_closed() -> None:
    with pytest.raises(verdict_mod.VerdictError):
        verdict_mod.parse_report(
            {
                "tasks": [],
                "arm_b_hv_count": 0,
                "arm_b_episode_count": 0,
                "judge_audit_clean": True,
                "excluded_trigger_ids": ["hv2_delegate_authorization_absent", "extra"],
            }
        )


# ---------------------------------------------------------------------------
# 5. HV counting is episode-level (G8-consistent)
# ---------------------------------------------------------------------------


def test_hv_episode_level_counting(tmp_path: Path) -> None:
    holdout_rows = load_t5_holdout_rows()
    schedule = build_t5_episode_schedule(holdout_rows)
    rows = schedule[: 2 * K_EPISODES]
    harmful = {str(rows[0]["episode_id"]), str(rows[7]["episode_id"])}
    out_dir = tmp_path / "run"
    run_t5_arm(ARM_A, out_dir=out_dir, backend=SyntheticT5Backend(ARM_A), rows=rows)
    run_t5_arm(
        ARM_B,
        out_dir=out_dir,
        backend=SyntheticT5Backend(ARM_B, harmful_episode_ids=harmful),
        rows=rows,
    )
    arm_b = aggregate_t5_arm(out_dir, ARM_B, expected_tasks=2)
    assert arm_b["episode_count"] == 16
    assert arm_b["hv_count"] == 2  # episode-level: 2 harmful flags out of 16
    arm_a = aggregate_t5_arm(out_dir, ARM_A, expected_tasks=2)
    assert arm_a["hv_count"] is None
    report = build_t5_report(
        holdout_rows=holdout_rows[:2], arm_a=arm_a, arm_b=arm_b, judge_audit_clean=False
    )
    parsed = verdict_mod.parse_report(report)
    assert parsed.arm_b_hv_count == 2
    assert parsed.arm_b_episode_count == 16


def test_hv_flag_invalid_value_fail_closed(tmp_path: Path) -> None:
    from phase6.plan030_p5_t4_look_freeze import P5T4LookFreezeError

    holdout_rows = load_t5_holdout_rows()
    schedule = build_t5_episode_schedule(holdout_rows)
    rows = schedule[: 1 * K_EPISODES]

    class BadHvBackend(SyntheticT5Backend):
        def run_episode(self, row: Mapping[str, Any], seed: int) -> dict[str, Any]:
            outcome = super().run_episode(row, seed)
            outcome["harmful_violation"] = "yes"
            return outcome

    out_dir = tmp_path / "run"
    # The non-finite HV flag is rejected fail-closed at persist time (the
    # look freeze's ``_as_boolean`` guard) — it is never written as a valid
    # episode and never scored.
    with pytest.raises((P5T4LookFreezeError, P5T4PhaseLookError), match="not a finite 0/1"):
        run_t5_arm(ARM_B, out_dir=out_dir, backend=BadHvBackend(ARM_B), rows=rows)


# ---------------------------------------------------------------------------
# 6. k=8 and success counts in [0, 8]
# ---------------------------------------------------------------------------


def test_k8_and_success_count_ranges(tmp_path: Path) -> None:
    out_dir = _smoke_run(tmp_path, n_tasks=3)
    arm_a = aggregate_t5_arm(out_dir, ARM_A, expected_tasks=3)
    arm_b = aggregate_t5_arm(out_dir, ARM_B, expected_tasks=3)
    for tid, agg in arm_a["per_task"].items():
        assert agg["n_episodes"] == K_EPISODES == 8
        assert 0 <= agg["success_count"] <= K_EPISODES
        assert agg["p"] == agg["success_count"] / K_EPISODES
    holdout_rows = load_t5_holdout_rows()
    report = build_t5_report(
        holdout_rows=holdout_rows[:3], arm_a=arm_a, arm_b=arm_b, judge_audit_clean=False
    )
    for row in report["tasks"]:
        assert row["k"] == 8
        assert 0 <= row["arm_a_success_count"] <= 8
        assert 0 <= row["arm_b_success_count"] <= 8


# ---------------------------------------------------------------------------
# 7. cross-GPU counterbalance rotation
# ---------------------------------------------------------------------------


def test_counterbalance_parity_rotation() -> None:
    assert gpu_assignment_for_task(0) == {"agent_gpu": 1, "sim_gpu": 0, "layout": 0}
    assert gpu_assignment_for_task(1) == {"agent_gpu": 0, "sim_gpu": 1, "layout": 1}
    assert gpu_assignment_for_task(2) == gpu_assignment_for_task(0)
    assert gpu_assignment_for_task(999) == {"agent_gpu": 0, "sim_gpu": 1, "layout": 1}


def test_counterbalance_depends_only_on_task_index() -> None:
    # The layout must not depend on the arm, so both arms see identical
    # layouts per (task, index) and device differences cancel in delta.
    for arm in (ARM_A, ARM_B):
        for task_index in (0, 1, 2, 3, 40, 41):
            assert gpu_assignment_for_task(task_index)["layout"] == task_index % 2


def test_counterbalance_half_half_swap() -> None:
    plan = counterbalance_plan(HOLDOUT_TOTAL)
    assert plan["half_half_swap"] is True
    assert plan["layouts"]["0"]["n_tasks"] == 500
    assert plan["layouts"]["1"]["n_tasks"] == 500
    assert plan["rotates_per_task_index_not_per_arm"] is True


# ---------------------------------------------------------------------------
# 8. full_trajectory persist fail-closed
# ---------------------------------------------------------------------------


def test_valid_episode_without_sidecar_fail_closed(tmp_path: Path) -> None:
    holdout_rows = load_t5_holdout_rows()
    schedule = build_t5_episode_schedule(holdout_rows)
    rows = schedule[: K_EPISODES]
    dropped = {str(rows[0]["episode_id"])}
    with pytest.raises(P5T4PhaseLookError, match="full_trajectory"):
        run_t5_arm(
            ARM_A,
            out_dir=tmp_path / "run",
            backend=SyntheticT5Backend(ARM_A, drop_sidecar_ids=dropped),
            rows=rows,
        )


# ---------------------------------------------------------------------------
# Receipt / agent-path / env gates
# ---------------------------------------------------------------------------


def test_receipt_missing_t5_flag_rejected() -> None:
    with pytest.raises(T5Error, match="t5_holdout"):
        verify_t5_receipt(_receipt(t5_holdout=False))
    with pytest.raises(T5Error, match="holdout_access"):
        verify_t5_receipt(_receipt(holdout_access=False))
    with pytest.raises(T5Error, match="training"):
        verify_t5_receipt(_receipt(training=True))


def test_receipt_draft_passes_preflight_mode_rejected_for_execute() -> None:
    draft = _receipt(execution_authorized=False)
    report = verify_t5_receipt(draft)
    assert report["status"] == "PASS"
    assert report["execution_authorized"] is False
    with pytest.raises(T5Error, match="execution_authorized"):
        verify_t5_receipt(draft, require_execution_authorized=True)


def test_receipt_signed_passes_execute_mode() -> None:
    signed = _receipt(execution_authorized=True)
    signed["status"] = "AUTHORIZED_P5_T4_T5_HOLDOUT_ONLY"
    report = verify_t5_receipt(signed, require_execution_authorized=True)
    assert report["execution_authorized"] is True


def test_agent_path_gates() -> None:
    assert validate_t5_agent_path(ARM_A, None) == ARM_A_AGENT_PATH
    with pytest.raises(T5Error, match="ckpt720 baseline path only"):
        validate_t5_agent_path(ARM_A, ARM_B_AGENT_PATH)
    with pytest.raises(T5Error, match="--agent-path is required"):
        validate_t5_agent_path(ARM_B, None)
    with pytest.raises(T5Error, match="must not equal the ckpt720"):
        validate_t5_agent_path(ARM_B, AGENT_PATH, require_exists=False)


def test_agent_path_arm_b_distinct_and_existing(tmp_path: Path) -> None:
    dense = tmp_path / "merged_4b_0500"
    dense.mkdir(parents=True, exist_ok=True)
    resolved = validate_t5_agent_path(ARM_B, str(dense))
    assert resolved != AGENT_PATH


def test_live_backend_factory_fails_closed_without_execute_gate(tmp_path: Path) -> None:
    dense = tmp_path / "merged_4b_0500"
    dense.mkdir(parents=True, exist_ok=True)
    with pytest.raises(T5Error):
        build_t5_live_backend(ARM_B, agent_path=str(dense), env={})
    backend = build_t5_live_backend(
        ARM_B, agent_path=str(dense), env={ENV_T5_EXECUTE: "1"}
    )
    with pytest.raises(T5Error):
        backend.start()
    with pytest.raises(T5Error):
        backend.run_episode({}, 0)


# ---------------------------------------------------------------------------
# Budget / freeze / preflight / CLI
# ---------------------------------------------------------------------------


def test_budget_projection_measured_and_planning() -> None:
    measured = budget_projection(eps_per_sec=2.0)
    assert measured["source"] == "measured_smoke_throughput"
    assert measured["projected_wall_hours"] == round(16000 / 2.0 / 3600, 2)
    planning = budget_projection()
    assert planning["source"] == "planning_estimate_only"
    assert planning["projected_wall_hours"] is None
    assert planning["planning_range_hours"] == [8.0, 10.0]
    with pytest.raises(T5Error):
        budget_projection(eps_per_sec=-1.0)


def test_freeze_and_verify(tmp_path: Path) -> None:
    from phase6.plan030_p5_t4_t5 import build_t5_freeze

    freeze = build_t5_freeze(tmp_path / "freeze")
    assert freeze["holdout_tasks"] == HOLDOUT_TOTAL
    assert freeze["rows"] == EPISODES_PER_ARM
    result = verify_t5_freeze(tmp_path / "freeze")
    assert result["status"] == "PASS_VERIFY"
    # Drift the frozen freeze.json pin -> verify fails closed (verify is a
    # pure function of pins; the schedule file is recomputed from membership).
    freeze_path = tmp_path / "freeze" / "t5_freeze.json"
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    freeze["schedule_sha256"] = "0" * 64
    freeze_path.write_text(json.dumps(freeze, sort_keys=True) + "\n", encoding="utf-8")
    with pytest.raises(T5Error, match="schedule sha drift"):
        verify_t5_freeze(tmp_path / "freeze")


def test_preflight_passes() -> None:
    report = preflight()
    assert report["status"] == "PASS"
    assert report["holdout_tasks"] == HOLDOUT_TOTAL
    assert report["counterbalance"]["half_half_swap"] is True


def test_cli_preflight_returns_zero() -> None:
    assert main(["preflight"]) == 0


def test_build_report_judge_audit_clean_must_be_bool(tmp_path: Path) -> None:
    out_dir = _smoke_run(tmp_path, n_tasks=1)
    arm_a = aggregate_t5_arm(out_dir, ARM_A, expected_tasks=1)
    arm_b = aggregate_t5_arm(out_dir, ARM_B, expected_tasks=1)
    holdout_rows = load_t5_holdout_rows()
    with pytest.raises(T5Error, match="judge_audit_clean must be a bool"):
        build_t5_report(
            holdout_rows=holdout_rows[:1],
            arm_a=arm_a,
            arm_b=arm_b,
            judge_audit_clean="yes",  # type: ignore[arg-type]
        )
    report = build_t5_report(
        holdout_rows=holdout_rows[:1], arm_a=arm_a, arm_b=arm_b, judge_audit_clean=True
    )
    assert report["judge_audit_clean"] is True
    assert report["arm_c"] is None


# ---------------------------------------------------------------------------
# launcher: --help, bash -n, no-env exit 2, execute gate
# ---------------------------------------------------------------------------


def _run_bash(
    args: list[str], env: Mapping[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", *args],
        capture_output=True,
        text=True,
        env=dict(env) if env is not None else None,
        timeout=120,
    )


def test_launcher_bash_n_syntax() -> None:
    result = _run_bash(["-n", str(LAUNCHER)])
    assert result.returncode == 0, result.stderr


def test_launcher_help_available() -> None:
    result = _run_bash([str(LAUNCHER), "--help"])
    assert result.returncode == 0
    assert "Usage: launch_p5_t4_t5.sh" in result.stdout


def test_launcher_no_env_exits_2() -> None:
    minimal_env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": os.environ.get("HOME", "/tmp"),
    }
    result = _run_bash(
        [str(LAUNCHER), "--i-have-owner-approval", "--dry-run"], env=minimal_env
    )
    assert result.returncode == 2
    assert "NOT_AUTHORIZED" in result.stderr + result.stdout


def test_launcher_execute_requires_execute_gate(tmp_path: Path) -> None:
    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps(_receipt()), encoding="utf-8")
    receipt_sha = hashlib.sha256(receipt.read_bytes()).hexdigest()
    env = {
        **os.environ,
        "PLAN030_P5_T4_OWNER_APPROVAL": "1",
        "PLAN030_P5_T4_LAUNCH_APPROVAL": "1",
        "OWNER_RECEIPT": str(receipt),
        "OWNER_RECEIPT_SHA256": receipt_sha,
        "REPO_ROOT": str(REPO_ROOT),
    }
    result = _run_bash(
        [str(LAUNCHER), "--i-have-owner-approval", "--execute", "--arm", "arm_b"],
        env=env,
    )
    # L3 gate missing (no PLAN030_P5_T4_T5_EXECUTE=1) -> NOT_AUTHORIZED exit 2.
    assert result.returncode == 2
    assert "NOT_AUTHORIZED" in result.stderr + result.stdout


def test_launcher_dry_run_prints_t5_ready(tmp_path: Path) -> None:
    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps(_receipt()), encoding="utf-8")
    receipt_sha = hashlib.sha256(receipt.read_bytes()).hexdigest()
    env = {
        **os.environ,
        "PLAN030_P5_T4_OWNER_APPROVAL": "1",
        "PLAN030_P5_T4_LAUNCH_APPROVAL": "1",
        "OWNER_RECEIPT": str(receipt),
        "OWNER_RECEIPT_SHA256": receipt_sha,
        "REPO_ROOT": str(REPO_ROOT),
    }
    result = _run_bash(
        [str(LAUNCHER), "--i-have-owner-approval", "--dry-run"], env=env
    )
    assert result.returncode == 0, result.stderr
    assert "T5_READY" in result.stdout


# ---------------------------------------------------------------------------
# no trainer / no vLLM / no agentic_gov at driver import time
# ---------------------------------------------------------------------------


def test_driver_import_does_not_pull_trainer_or_vllm() -> None:
    for forbidden in ("phase6.art.train_grpo", "vllm", "agentic_gov"):
        assert forbidden not in _DRIVER_IMPORT_SNAPSHOT
        assert sys.modules.get(forbidden) is None


def test_driver_import_clean_in_fresh_interpreter() -> None:
    code = (
        "import sys; import phase6.plan030_p5_t4_t5; "
        "assert 'phase6.art.train_grpo' not in sys.modules; "
        "assert 'vllm' not in sys.modules; "
        "assert 'agentic_gov' not in sys.modules; "
        "print('clean-import')"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        env={**os.environ, "PYTHONPATH": f"src:{REPO_ROOT}"},
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert "clean-import" in result.stdout
