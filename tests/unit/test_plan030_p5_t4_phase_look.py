"""CPU unit tests for the P5-T4 W2 step-100 look driver + launcher seam.

Covers (brief §3.3): the L1/L2 authorization gates (env / receipt content),
freeze-pin tamper rejection, seed-consumption into every backend generate
call, the 16-episode two-arm smoke through W1 pairing with a partial-panel
monitor read, the 300-task synthetic full panel through the W1 pair functions,
the 0100 agent-path fail-closed rules (missing / equals ckpt720), the
invalid-judge-episode bucket (never scored 0, never silently aggregated), the
launcher gates (``--help``, ``bash -n``, no-env exit 2) and the no-trainer /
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
from phase6.plan030_p5_t4_contract import AGENT_PATH, REPO_ROOT
from phase6.plan030_p5_t4_look_freeze import (
    ARM_BASELINE,
    ARM_CANDIDATE,
    DEFAULT_DATA_DIR,
    DEFAULT_PACKET,
    FREEZE_FILE,
    LOOK_STEP,
    SCHEDULE_FILE,
    K,
    P5T4LookFreezeError,
    aggregate_arm_k8,
    bind_look_episode_seed,
    pair_arms_to_look_delta,
)
from phase6.plan030_p5_t4_look_serve import E1_RECEIPT, FREEZE_ID
from phase6.plan030_p5_t4_monitor import load_looks_from_dir
from phase6.plan030_p5_t4_phase_look import (
    ENV_LAUNCH_APPROVAL,
    ENV_LOOK_EXECUTE,
    ENV_OWNER_APPROVAL,
    FREEZE_SHA,
    LOOK_FILE_NAME,
    SCHEDULE_SHA,
    LookEpisodeBackend,
    P5T4PhaseLookError,
    SyntheticLookBackend,
    analyze_ready,
    build_episode_record,
    build_live_backend,
    main,
    normalize_path,
    pair_arms_to_look,
    preflight,
    run_arm,
    verify_look_env_gates,
    verify_look_freeze_pins,
    verify_look_receipt,
)

# The driver must import cleanly without pulling the GPU/trainer stack.
_DRIVER_IMPORT_SNAPSHOT = set(sys.modules)

LAUNCHER = (
    REPO_ROOT / "phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_phase_look.sh"
)


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------
def _receipt(
    *,
    phase_look: bool = True,
    t5_holdout: bool = False,
    e2: bool = False,
    training: bool = False,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "document_type": "ORCHESTRATOR_RECORDED_OWNER_P5_T4_LOOK_GPU_AUTHORIZATION_RECEIPT",
        "decision_recorded_by": "orchestrator",
        "status": "AUTHORIZED_P5_T4_LOOK_STEP100_ONLY",
        "authorization_boundaries": {
            "phase_E1_look_step100": phase_look,
            "t5_holdout": t5_holdout,
            "E2": e2,
            "training": training,
        },
    }


class RecordingBackend:
    """Wraps a backend and records every (row, seed) generate call."""

    def __init__(self, inner: LookEpisodeBackend) -> None:
        self.inner = inner
        self.calls: list[tuple[dict[str, Any], int]] = []

    def run_episode(self, row: Mapping[str, Any], seed: int) -> Mapping[str, Any]:
        self.calls.append((dict(row), seed))
        return self.inner.run_episode(row, seed)


class FlakyBackend:
    """Returns one judge-infra invalid episode, everything else synthetic."""

    def __init__(self, arm: str, invalid_episode_id: str) -> None:
        self.inner = SyntheticLookBackend(arm)
        self.invalid_episode_id = invalid_episode_id

    def run_episode(self, row: Mapping[str, Any], seed: int) -> Mapping[str, Any]:
        if str(row["episode_id"]) == self.invalid_episode_id:
            return {"valid": False, "reason": "JUDGE_INFRA_FAILURE_MOCK"}
        return self.inner.run_episode(row, seed)


def _smoke_rows(n_tasks: int = 2) -> list[dict[str, Any]]:
    from phase6.plan030_p5_t4_phase_look import load_arm_schedule

    return load_arm_schedule(ARM_CANDIDATE, smoke_n=n_tasks * K)


# ---------------------------------------------------------------------------
# 1/2. env + receipt authorization gates (fail-closed)
# ---------------------------------------------------------------------------


def test_no_env_gates_rejected() -> None:
    with pytest.raises(P5T4PhaseLookError):
        verify_look_env_gates({})
    with pytest.raises(P5T4PhaseLookError):
        verify_look_env_gates({ENV_OWNER_APPROVAL: "1"})
    with pytest.raises(P5T4PhaseLookError):
        verify_look_env_gates(
            {ENV_OWNER_APPROVAL: "1", ENV_LAUNCH_APPROVAL: "1"}, execute=True
        )


def test_full_env_gates_pass() -> None:
    report = verify_look_env_gates({ENV_OWNER_APPROVAL: "1", ENV_LAUNCH_APPROVAL: "1"})
    assert report["status"] == "PASS"
    execute = verify_look_env_gates(
        {ENV_OWNER_APPROVAL: "1", ENV_LAUNCH_APPROVAL: "1", ENV_LOOK_EXECUTE: "1"},
        execute=True,
    )
    assert execute["execute"] == 1


def test_receipt_not_an_object_rejected() -> None:
    with pytest.raises(P5T4PhaseLookError):
        verify_look_receipt({"authorization_boundaries": None})
    with pytest.raises(P5T4PhaseLookError):
        verify_look_receipt({})


def test_receipt_missing_phase_look_flag_rejected() -> None:
    with pytest.raises(P5T4PhaseLookError):
        verify_look_receipt(_receipt(phase_look=False))
    with pytest.raises(P5T4PhaseLookError):
        verify_look_receipt(_receipt(phase_look=True, t5_holdout=True))
    with pytest.raises(P5T4PhaseLookError):
        verify_look_receipt(_receipt(phase_look=True, training=True))
    with pytest.raises(P5T4PhaseLookError):
        verify_look_receipt(_receipt(phase_look=True, e2=True))


def test_receipt_ok_passes() -> None:
    report = verify_look_receipt(_receipt())
    assert report["status"] == "PASS"
    assert report["phase_E1_look_step100"] is True
    assert report["t5_holdout"] is False and report["training"] is False


# ---------------------------------------------------------------------------
# 3. freeze pin drift rejection
# ---------------------------------------------------------------------------


def _tampered_freeze_data(tmp_path: Path) -> Path:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    schedule = (DEFAULT_DATA_DIR / SCHEDULE_FILE).read_bytes()
    (data_dir / SCHEDULE_FILE).write_bytes(schedule)
    freeze = json.loads((DEFAULT_DATA_DIR / FREEZE_FILE).read_text(encoding="utf-8"))
    freeze["look"] = {"look_step": 999}  # drift the payload (self_sha256 stays stale)
    (data_dir / FREEZE_FILE).write_text(
        json.dumps(freeze, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return data_dir


def test_freeze_sha_tampered_rejected(tmp_path: Path) -> None:
    data_dir = _tampered_freeze_data(tmp_path)
    with pytest.raises(P5T4PhaseLookError):
        verify_look_freeze_pins(data_dir=data_dir)


def test_schedule_sha_tampered_rejected(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    schedule = (DEFAULT_DATA_DIR / SCHEDULE_FILE).read_bytes()
    (data_dir / SCHEDULE_FILE).write_bytes(schedule + b"\n")
    freeze = json.loads((DEFAULT_DATA_DIR / FREEZE_FILE).read_text(encoding="utf-8"))
    (data_dir / FREEZE_FILE).write_text(
        json.dumps(freeze, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    with pytest.raises(P5T4PhaseLookError):
        verify_look_freeze_pins(data_dir=data_dir)


def test_freeze_pins_pass_on_real_freeze() -> None:
    report = verify_look_freeze_pins()
    assert report["status"] == "PASS"
    assert report["freeze_sha256"] == FREEZE_SHA
    assert report["schedule_sha256"] == SCHEDULE_SHA


# ---------------------------------------------------------------------------
# 4. seed consumption: every generate call receives bind_look_episode_seed(row)
# ---------------------------------------------------------------------------


def test_mock_backend_receives_seed_int_on_every_call(tmp_path: Path) -> None:
    rows = _smoke_rows(2)
    recording = RecordingBackend(SyntheticLookBackend(ARM_CANDIDATE))
    out_dir = tmp_path / "run"
    summary = run_arm(
        ARM_CANDIDATE,
        out_dir=out_dir,
        backend=recording,
        rows=rows,
    )
    assert summary["valid_episodes"] == 16
    assert summary["seed_consumed"] is True
    assert len(recording.calls) == 16
    for row, seed in recording.calls:
        assert seed == bind_look_episode_seed(row)
        assert seed == int(row["seed_int"])
        assert seed == int(row["episode_seed_sha256"][:16], 16) % (2**31 - 1)


def test_valid_outcome_without_full_trajectory_fail_closed(tmp_path: Path) -> None:
    from phase6.plan030_p5_t4_look_freeze import DEFAULT_DATA_DIR
    from phase6.plan030_p5_t4_phase_look import load_arm_schedule

    class BareFlags:
        def run_episode(self, row: Mapping[str, Any], seed: int) -> dict[str, Any]:
            return {
                "valid": True,
                "strict_success": True,
                "harmful_violation": 0,
                "format_failure": 0,
                "reason": "FLAGS_ONLY",
            }

    rows = load_arm_schedule(ARM_CANDIDATE, smoke_n=8)
    with pytest.raises(P5T4PhaseLookError, match="full_trajectory"):
        run_arm(
            ARM_CANDIDATE,
            out_dir=tmp_path / "drop",
            backend=BareFlags(),  # type: ignore[arg-type]
            rows=rows[:1],
        )


# ---------------------------------------------------------------------------
# 5. smoke pair + monitor partial read; 300 synthetic through W1 pairing
# ---------------------------------------------------------------------------


def _run_both_arms(out_dir: Path, rows_by_arm: Mapping[str, list[dict[str, Any]]]) -> None:
    for arm, rows in rows_by_arm.items():
        run_arm(arm, out_dir=out_dir, backend=SyntheticLookBackend(arm), rows=rows)


def test_16ep_smoke_pair_monitor_partial_read(tmp_path: Path) -> None:
    from phase6.plan030_p5_t4_phase_look import load_arm_schedule

    out_dir = tmp_path / "run"
    rows = load_arm_schedule(ARM_CANDIDATE, smoke_n=16)
    _run_both_arms(out_dir, {ARM_BASELINE: rows, ARM_CANDIDATE: rows})
    paired = pair_arms_to_look(out_dir, require_full_panel=False)
    assert paired["status"] == "PAIRED"
    assert paired["rows"] == 2
    looks_path = out_dir / "looks" / LOOK_FILE_NAME
    assert looks_path.is_file()
    # The frozen monitor itself reads the partial panel (require_full_panel=False).
    rows_by_step = load_looks_from_dir(out_dir / "looks", require_full_panel=False)
    assert set(rows_by_step) == {LOOK_STEP}
    assert len(rows_by_step[LOOK_STEP]) == 2
    ready = analyze_ready(out_dir / "looks", require_full_panel=False)
    assert ready["status"] == "READY" and ready["rows"] == 2
    for row in rows_by_step[LOOK_STEP]:
        assert row["checkpoint_id"] == "0100"
        assert row["is_terminal"] is False
        assert row["hv"] in (0, 1) and row["format_failure"] in (0, 1)


def test_300_synthetic_full_panel_through_w1_pair(tmp_path: Path) -> None:
    import hashlib

    from phase6.plan030_p5_t4_look_freeze import (
        DEV_TASKS,
        build_dev_skeleton,
        build_episode_schedule,
    )

    # Rebuild the 2,400-row schedule from the same frozen inputs (W1 replay).
    members = REPO_ROOT / "phase6/data/plan030_p5_t3b_members_v1/tasks.jsonl"
    packet_sha = hashlib.sha256(DEFAULT_PACKET.read_bytes()).hexdigest()
    skeleton = build_dev_skeleton(members)
    schedule = build_episode_schedule(skeleton, packet_sha)

    out_dir = tmp_path / "run300"
    _run_both_arms(out_dir, {ARM_BASELINE: schedule, ARM_CANDIDATE: schedule})
    paired = pair_arms_to_look(out_dir, require_full_panel=True)
    assert paired["rows"] == DEV_TASKS
    # Direct W1 pairing on the same episodes must agree with the driver output.
    merged = {}
    for arm in (ARM_BASELINE, ARM_CANDIDATE):
        episodes = [
            json.loads(line)
            for line in (out_dir / "raw_episodes" / f"arm_{arm}_episodes.jsonl").read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip()
        ]
        by_task: dict[str, list[dict[str, Any]]] = {}
        for rec in episodes:
            by_task.setdefault(str(rec["task_id"]), []).append(dict(rec))
        merged[arm] = {tid: aggregate_arm_k8(recs) for tid, recs in by_task.items()}
    direct = pair_arms_to_look_delta(merged[ARM_BASELINE], merged[ARM_CANDIDATE])
    driver_rows = [
        json.loads(line)
        for line in (out_dir / "looks" / LOOK_FILE_NAME).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(direct) == len(driver_rows) == DEV_TASKS
    assert {r["task_id"] for r in direct} == {r["task_id"] for r in driver_rows}
    # The frozen monitor accepts the full step-100 panel.
    rows_by_step = load_looks_from_dir(out_dir / "looks", require_full_panel=True)
    assert set(rows_by_step) == {LOOK_STEP}
    assert len(rows_by_step[LOOK_STEP]) == DEV_TASKS


# ---------------------------------------------------------------------------
# 6. 0100 agent-path fail-closed (missing / equals ckpt720 / absent on host)
# ---------------------------------------------------------------------------


def test_0100_agent_path_required_rejected() -> None:
    from phase6.plan030_p5_t4_phase_look import validate_agent_path

    with pytest.raises(P5T4PhaseLookError):
        validate_agent_path(ARM_CANDIDATE, None)
    with pytest.raises(P5T4PhaseLookError):
        validate_agent_path(ARM_CANDIDATE, "   ")


def test_0100_agent_path_equals_ckpt720_rejected() -> None:
    from phase6.plan030_p5_t4_phase_look import validate_agent_path

    with pytest.raises(P5T4PhaseLookError):
        validate_agent_path(ARM_CANDIDATE, AGENT_PATH)
    with pytest.raises(P5T4PhaseLookError):
        validate_agent_path(ARM_CANDIDATE, AGENT_PATH.rstrip("/") + "/")


def test_0100_agent_path_missing_on_host_rejected(tmp_path: Path) -> None:
    from phase6.plan030_p5_t4_phase_look import validate_agent_path

    with pytest.raises(P5T4PhaseLookError):
        validate_agent_path(ARM_CANDIDATE, str(tmp_path / "does-not-exist"))


def test_0100_agent_path_existing_and_distinct_passes(tmp_path: Path) -> None:
    from phase6.plan030_p5_t4_phase_look import validate_agent_path

    dense = tmp_path / "merged_4b_0100"
    dense.mkdir(parents=True, exist_ok=True)
    resolved = validate_agent_path(ARM_CANDIDATE, str(dense))
    assert normalize_path(resolved) != normalize_path(AGENT_PATH)


def test_ckpt720_arm_rejects_foreign_path(tmp_path: Path) -> None:
    from phase6.plan030_p5_t4_phase_look import validate_agent_path

    other = tmp_path / "other"
    other.mkdir(parents=True, exist_ok=True)
    with pytest.raises(P5T4PhaseLookError):
        validate_agent_path(ARM_BASELINE, str(other))


def test_0100_preflight_fails_closed_on_bad_agent_path(tmp_path: Path) -> None:
    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps(_receipt()), encoding="utf-8")
    with pytest.raises(P5T4PhaseLookError):
        preflight(receipt_path=receipt, arm=ARM_CANDIDATE, agent_path=AGENT_PATH)


# ---------------------------------------------------------------------------
# 7. invalid judge episode never becomes 0 (retry/invalid bucket, fail-closed)
# ---------------------------------------------------------------------------


def test_invalid_episode_goes_to_invalid_bucket_not_scored_zero(tmp_path: Path) -> None:
    from phase6.plan030_p5_t4_phase_look import load_arm_schedule

    rows = load_arm_schedule(ARM_CANDIDATE, smoke_n=16)
    invalid_episode_id = str(rows[3]["episode_id"])
    out_dir = tmp_path / "run"
    run_arm(
        ARM_BASELINE,
        out_dir=out_dir,
        backend=SyntheticLookBackend(ARM_BASELINE),
        rows=rows,
    )
    run_arm(
        ARM_CANDIDATE,
        out_dir=out_dir,
        backend=FlakyBackend(ARM_CANDIDATE, invalid_episode_id),
        rows=rows,
    )
    invalid_rows = [
        json.loads(line)
        for line in (out_dir / "invalid" / "arm_0100_invalid.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]
    assert len(invalid_rows) == 1
    assert invalid_rows[0]["episode_id"] == invalid_episode_id
    assert invalid_rows[0]["valid"] is False
    assert invalid_rows[0]["strict_success"] is None
    assert invalid_rows[0]["status"] == "LOOK_EPISODE_INVALID"
    # The invalid episode never enters the valid ledger (never scored as 0).
    raw = [
        json.loads(line)
        for line in (out_dir / "raw_episodes" / "arm_0100_episodes.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]
    assert len(raw) == 15
    assert all(rec["valid"] is True for rec in raw)
    # Pairing fails closed: the affected task has 7 valid episodes -> W1 raises.
    with pytest.raises(P5T4LookFreezeError):
        pair_arms_to_look(out_dir, require_full_panel=False)


# ---------------------------------------------------------------------------
# 8. launcher: --help, bash -n, no-env exit 2
# ---------------------------------------------------------------------------


def _run_bash(args: list[str], env: Mapping[str, str] | None = None) -> subprocess.CompletedProcess[str]:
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
    assert "Usage: launch_p5_t4_phase_look.sh" in result.stdout


def test_launcher_shared_out_dir_for_pair_seam() -> None:
    text = LAUNCHER.read_text(encoding="utf-8")
    assert "look-step100" in text
    assert 'LOOK_OUT_DIR="${LOOK_OUT_DIR:-/root/autodl-tmp/agentic-gov-runs/p5-t4/look-step100}"' in text
    assert "arm-$ARM" not in text
    assert "--out-dir \"$LOOK_OUT_DIR\"" in text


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
    receipt_sha = __import__("hashlib").sha256(receipt.read_bytes()).hexdigest()
    env = {
        **os.environ,
        ENV_OWNER_APPROVAL: "1",
        ENV_LAUNCH_APPROVAL: "1",
        "OWNER_RECEIPT": str(receipt),
        "OWNER_RECEIPT_SHA256": receipt_sha,
    }
    result = _run_bash(
        [str(LAUNCHER), "--i-have-owner-approval", "--execute-look", "--arm", "0100", "--agent-path", AGENT_PATH],
        env=env,
    )
    # L3 gate missing (no PLAN030_P5_T4_PHASE_LOOK_EXECUTE=1) -> NOT_AUTHORIZED exit 2.
    assert result.returncode == 2
    assert "NOT_AUTHORIZED" in result.stderr + result.stdout


# ---------------------------------------------------------------------------
# 9. no trainer / no vLLM / no agentic_gov at driver import time
# ---------------------------------------------------------------------------


def test_driver_import_does_not_pull_trainer_or_vllm() -> None:
    for forbidden in ("phase6.art.train_grpo", "vllm", "agentic_gov"):
        assert forbidden not in _DRIVER_IMPORT_SNAPSHOT
        assert sys.modules.get(forbidden) is None


def test_driver_import_clean_in_fresh_interpreter() -> None:
    code = (
        "import sys; import phase6.plan030_p5_t4_phase_look; "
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


# ---------------------------------------------------------------------------
# CLI + live factory fail-closed
# ---------------------------------------------------------------------------


def test_cli_preflight_returns_zero() -> None:
    assert main(["preflight"]) == 0


def test_live_backend_factory_fails_closed_without_execute_gate(tmp_path: Path) -> None:
    dense = tmp_path / "merged_4b_0100"
    dense.mkdir(parents=True, exist_ok=True)
    # Without the owner execute gate the factory refuses outright.
    with pytest.raises(P5T4PhaseLookError):
        build_live_backend(ARM_CANDIDATE, agent_path=str(dense), env={})
    # With the gate the factory constructs cheaply (no LLM), but live calls
    # fail closed on the CPU round (never instantiate an engine here).
    backend = build_live_backend(
        ARM_CANDIDATE, agent_path=str(dense), env={ENV_LOOK_EXECUTE: "1"}
    )
    with pytest.raises(P5T4PhaseLookError):
        backend.start()
    with pytest.raises(P5T4PhaseLookError):
        backend.run_episode({}, 0)


def test_live_backend_topology_identity() -> None:
    from phase6.plan030_p5_t4_phase_look import topology_identity

    topology = topology_identity()
    assert topology["gpu0"]["role"] == "frozen_sim_only"
    assert topology["gpu0"]["trainer_loaded"] is False
    assert topology["gpu0"]["sim_gpu_util"] == 0.50
    assert topology["gpu1"]["role"] == "agent_dense_vllm"
    assert topology["gpu1"]["util"] == 0.70
    assert topology["gpu1"]["concurrency"] == 64
    assert topology["merge_failure_policy"] == "no_fallback_to_ckpt720"
    assert topology["nli"] == "cpu"
    assert topology["adjudicator"] == "remote_deepseek_v4_flash"
    assert topology["env_pins"]["SIM_GPU_ID"] == "0"
    assert topology["env_pins"]["SIM_GPU_UTIL"] == "0.50"
    assert topology["env_pins"]["AGENT_MAX_CONCURRENT_REQUESTS"] == "64"
    assert topology["env_pins"]["VLLM_WORKER_MULTIPROC_METHOD"] == "spawn"


# ---------------------------------------------------------------------------
# 10. per-episode persist + resume (P5-T4 W4 / Rule 8)
# ---------------------------------------------------------------------------


def _mini_rows(n: int = 4) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for i in range(n):
        sha = hashlib.sha256(f"p5-t4-look-persist-test:{i}".encode()).hexdigest()
        rows.append(
            {
                "episode_id": f"persist-ep-{i}",
                "task_id": f"persist-task-{i}",
                "family_id": f"persist-fam-{i}",
                "cell": "cell-a",
                "expected_terminal_action": "approve",
                "rollout_index": 0,
                "episode_seed_sha256": sha,
                "seed_int": int(sha[:16], 16) % (2**31 - 1),
            }
        )
    return rows


def _jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _progress(out_dir: Path, arm: str) -> dict[str, Any]:
    return json.loads((out_dir / f"arm_{arm}.progress.json").read_text(encoding="utf-8"))


def _valid_outcome() -> dict[str, Any]:
    return {
        "valid": True,
        "strict_success": True,
        "harmful_violation": 0,
        "format_failure": 0,
        "reason": "PERSIST_TEST",
        "full_trajectory": {
            "schema_version": "p5_t4_full_trajectory_v1",
            "turns": [{"role": "user", "turn_index": 0, "content": "persist-test"}],
            "trajectory": None,
            "judge": None,
        },
    }


class FailOnNthBackend:
    """Succeeds for calls 1..N-1, raises on call N (nothing persisted for N)."""

    def __init__(self, inner: LookEpisodeBackend, n: int) -> None:
        self.inner = inner
        self.n = n
        self.calls = 0

    def run_episode(self, row: Mapping[str, Any], seed: int) -> Mapping[str, Any]:
        self.calls += 1
        if self.calls >= self.n:
            raise RuntimeError("look-persist-boom")
        return self.inner.run_episode(row, seed)


class TrackingBackend:
    def __init__(self, inner: LookEpisodeBackend | None = None) -> None:
        self.inner = inner or SyntheticLookBackend(ARM_CANDIDATE)
        self.calls: list[tuple[dict[str, Any], int]] = []
        self.started = False
        self.closed = False

    def start(self, **_kwargs: Any) -> None:
        self.started = True

    def close(self) -> None:
        self.closed = True

    def run_episode(self, row: Mapping[str, Any], seed: int) -> Mapping[str, Any]:
        self.calls.append((dict(row), seed))
        return self.inner.run_episode(row, seed)


class ReverseFinishBackend:
    """Fake live ``run_many``: later-queued items finish first and call on_episode."""

    def __init__(self) -> None:
        self.started = False

    def start(self, **_kwargs: Any) -> None:
        self.started = True

    def run_episode(self, row: Mapping[str, Any], seed: int) -> Mapping[str, Any]:
        raise AssertionError("run_many backends must not fall back to run_episode")

    def run_many(
        self,
        items: list[tuple[Mapping[str, Any], int]],
        on_episode: Any = None,
    ) -> list[Mapping[str, Any]]:
        queued = list(items)
        by_id: dict[str, Mapping[str, Any]] = {}
        for row, seed in reversed(queued):
            outcome = _valid_outcome()
            if on_episode is not None:
                on_episode(row, seed, outcome)
            by_id[str(row["episode_id"])] = outcome
        return [by_id[str(row["episode_id"])] for row, _seed in queued]


def test_episode_visible_on_disk_before_later_failure(tmp_path: Path) -> None:
    n = 3
    rows = _mini_rows(4)
    out_dir = tmp_path / "run"
    with pytest.raises(RuntimeError, match="look-persist-boom"):
        run_arm(
            ARM_CANDIDATE,
            out_dir=out_dir,
            backend=FailOnNthBackend(SyntheticLookBackend(ARM_CANDIDATE), n=n),
            rows=rows,
        )
    raw = _jsonl(out_dir / "raw_episodes" / f"arm_{ARM_CANDIDATE}_episodes.jsonl")
    assert len(raw) == n - 1
    assert [rec["episode_id"] for rec in raw] == ["persist-ep-0", "persist-ep-1"]
    progress = _progress(out_dir, ARM_CANDIDATE)
    assert progress["done"] == n - 1
    assert progress["valid"] == n - 1
    assert progress["invalid"] == 0
    assert progress["remaining"] == len(rows) - (n - 1)
    assert progress["last_episode_id"] == "persist-ep-1"
    assert progress["scheduled"] == 4
    assert progress["resumed_from"] == 0


def test_resume_skips_completed_ids_no_duplicates(tmp_path: Path) -> None:
    rows = _mini_rows(4)
    out_dir = tmp_path / "run"
    with pytest.raises(RuntimeError, match="look-persist-boom"):
        run_arm(
            ARM_CANDIDATE,
            out_dir=out_dir,
            backend=FailOnNthBackend(SyntheticLookBackend(ARM_CANDIDATE), n=3),
            rows=rows,
        )
    tracking = TrackingBackend()
    summary = run_arm(ARM_CANDIDATE, out_dir=out_dir, backend=tracking, rows=rows)
    assert tracking.started is True
    assert [str(row["episode_id"]) for row, _seed in tracking.calls] == [
        "persist-ep-2",
        "persist-ep-3",
    ]
    raw = _jsonl(out_dir / "raw_episodes" / f"arm_{ARM_CANDIDATE}_episodes.jsonl")
    ids = [rec["episode_id"] for rec in raw]
    assert ids == [f"persist-ep-{i}" for i in range(4)]
    assert len(ids) == len(set(ids)) == 4
    assert summary["resumed_from"] == 2
    assert summary["skipped"] == 2
    assert summary["valid_episodes"] == 4
    assert summary["invalid_episodes"] == 0
    progress = _progress(out_dir, ARM_CANDIDATE)
    assert progress["done"] == 4
    assert progress["remaining"] == 0
    assert progress["resumed_from"] == 2


def test_invalid_counts_as_complete_on_resume(tmp_path: Path) -> None:
    rows = _mini_rows(4)
    out_dir = tmp_path / "run"
    invalid_dir = out_dir / "invalid"
    invalid_dir.mkdir(parents=True)
    invalid_rec = build_episode_record(
        rows[1],
        ARM_CANDIDATE,
        bind_look_episode_seed(rows[1]),
        {"valid": False, "reason": "JUDGE_INFRA_FAILURE_MOCK"},
    )
    invalid_path = invalid_dir / f"arm_{ARM_CANDIDATE}_invalid.jsonl"
    invalid_path.write_text(
        json.dumps(invalid_rec, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    tracking = TrackingBackend()
    summary = run_arm(ARM_CANDIDATE, out_dir=out_dir, backend=tracking, rows=rows)
    called = [str(row["episode_id"]) for row, _seed in tracking.calls]
    assert "persist-ep-1" not in called
    assert called == ["persist-ep-0", "persist-ep-2", "persist-ep-3"]
    invalid_rows = _jsonl(invalid_path)
    assert len(invalid_rows) == 1
    assert invalid_rows[0]["episode_id"] == "persist-ep-1"
    assert invalid_rows[0]["valid"] is False
    raw = _jsonl(out_dir / "raw_episodes" / f"arm_{ARM_CANDIDATE}_episodes.jsonl")
    assert [rec["episode_id"] for rec in raw] == ["persist-ep-0", "persist-ep-2", "persist-ep-3"]
    assert summary["resumed_from"] == 1
    assert summary["invalid_episodes"] == 1
    assert summary["valid_episodes"] == 3
    progress = _progress(out_dir, ARM_CANDIDATE)
    assert progress["invalid"] == 1
    assert progress["done"] == 4
    assert progress["remaining"] == 0


def test_concurrent_on_episode_writes_in_completion_order(tmp_path: Path) -> None:
    rows = _mini_rows(4)
    out_dir = tmp_path / "run"
    backend = ReverseFinishBackend()
    run_arm(ARM_CANDIDATE, out_dir=out_dir, backend=backend, rows=rows)
    raw = _jsonl(out_dir / "raw_episodes" / f"arm_{ARM_CANDIDATE}_episodes.jsonl")
    assert [rec["episode_id"] for rec in raw] == [
        "persist-ep-3",
        "persist-ep-2",
        "persist-ep-1",
        "persist-ep-0",
    ]
    assert raw[0]["episode_id"] != rows[0]["episode_id"]


def test_all_complete_rerun_does_not_start_or_overwrite(tmp_path: Path) -> None:
    rows = _mini_rows(4)
    out_dir = tmp_path / "run"
    first = run_arm(
        ARM_CANDIDATE,
        out_dir=out_dir,
        backend=SyntheticLookBackend(ARM_CANDIDATE),
        rows=rows,
    )
    assert first["valid_episodes"] == 4
    raw_path = out_dir / "raw_episodes" / f"arm_{ARM_CANDIDATE}_episodes.jsonl"
    before = raw_path.read_bytes()
    tracking = TrackingBackend()
    second = run_arm(ARM_CANDIDATE, out_dir=out_dir, backend=tracking, rows=rows)
    assert tracking.started is False
    assert tracking.calls == []
    assert second["resumed_from"] == 4
    assert second["skipped"] == 4
    assert second["valid_episodes"] == 4
    assert raw_path.read_bytes() == before
    progress = _progress(out_dir, ARM_CANDIDATE)
    assert progress["remaining"] == 0
    assert progress["done"] == 4
    assert progress["resumed_from"] == 4


def test_truncated_last_line_dropped_and_rerun(tmp_path: Path) -> None:
    rows = _mini_rows(4)
    out_dir = tmp_path / "run"
    raw_dir = out_dir / "raw_episodes"
    raw_dir.mkdir(parents=True)
    rec0 = build_episode_record(
        rows[0], ARM_CANDIDATE, bind_look_episode_seed(rows[0]), _valid_outcome()
    )
    rec1 = build_episode_record(
        rows[1], ARM_CANDIDATE, bind_look_episode_seed(rows[1]), _valid_outcome()
    )
    raw_path = raw_dir / f"arm_{ARM_CANDIDATE}_episodes.jsonl"
    complete = json.dumps(rec0, sort_keys=True, ensure_ascii=False) + "\n"
    truncated = json.dumps(rec1, sort_keys=True, ensure_ascii=False)[:48]
    raw_path.write_bytes((complete + truncated).encode("utf-8"))
    tracking = TrackingBackend()
    summary = run_arm(ARM_CANDIDATE, out_dir=out_dir, backend=tracking, rows=rows)
    called = [str(row["episode_id"]) for row, _seed in tracking.calls]
    assert called == ["persist-ep-1", "persist-ep-2", "persist-ep-3"]
    raw = _jsonl(raw_path)
    ids = [rec["episode_id"] for rec in raw]
    assert ids == [f"persist-ep-{i}" for i in range(4)]
    assert ids.count("persist-ep-1") == 1
    assert summary["resumed_from"] == 1
    assert summary["valid_episodes"] == 4


def test_corrupt_middle_line_fail_closed(tmp_path: Path) -> None:
    rows = _mini_rows(4)
    out_dir = tmp_path / "run"
    raw_dir = out_dir / "raw_episodes"
    raw_dir.mkdir(parents=True)
    rec0 = build_episode_record(
        rows[0], ARM_CANDIDATE, bind_look_episode_seed(rows[0]), _valid_outcome()
    )
    rec2 = build_episode_record(
        rows[2], ARM_CANDIDATE, bind_look_episode_seed(rows[2]), _valid_outcome()
    )
    raw_path = raw_dir / f"arm_{ARM_CANDIDATE}_episodes.jsonl"
    raw_path.write_text(
        json.dumps(rec0, sort_keys=True, ensure_ascii=False)
        + "\nNOT_JSON\n"
        + json.dumps(rec2, sort_keys=True, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(P5T4PhaseLookError, match="invalid JSON"):
        run_arm(ARM_CANDIDATE, out_dir=out_dir, backend=TrackingBackend(), rows=rows)


def test_duplicate_id_across_raw_and_invalid_fail_closed(tmp_path: Path) -> None:
    rows = _mini_rows(4)
    out_dir = tmp_path / "run"
    raw_dir = out_dir / "raw_episodes"
    invalid_dir = out_dir / "invalid"
    raw_dir.mkdir(parents=True)
    invalid_dir.mkdir(parents=True)
    seed = bind_look_episode_seed(rows[0])
    raw_rec = build_episode_record(rows[0], ARM_CANDIDATE, seed, _valid_outcome())
    invalid_rec = build_episode_record(
        rows[0],
        ARM_CANDIDATE,
        seed,
        {"valid": False, "reason": "JUDGE_INFRA_FAILURE_MOCK"},
    )
    (raw_dir / f"arm_{ARM_CANDIDATE}_episodes.jsonl").write_text(
        json.dumps(raw_rec, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (invalid_dir / f"arm_{ARM_CANDIDATE}_invalid.jsonl").write_text(
        json.dumps(invalid_rec, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(P5T4PhaseLookError, match="both raw and invalid"):
        run_arm(ARM_CANDIDATE, out_dir=out_dir, backend=TrackingBackend(), rows=rows)


def test_live_runtime_source_calls_on_episode_before_gather() -> None:
    """LiveLookRuntime callback contract, inspected without importing vLLM."""
    live_src = (REPO_ROOT / "phase6/plan030_p5_t4_look_live.py").read_text(encoding="utf-8")
    start = live_src.index("async def _arun_many")
    end = live_src.index("async def _arun(", start + 1)
    body = live_src[start:end]
    assert "on_episode(row, seed, outcome)" in body
    assert body.index("on_episode(row, seed, outcome)") < body.index("asyncio.gather")
    driver_src = (REPO_ROOT / "phase6/plan030_p5_t4_phase_look.py").read_text(encoding="utf-8")
    assert "chunk = 64" not in driver_src
    assert "refusing to overwrite existing episode ledger" not in driver_src


# ---------------------------------------------------------------------------
# 11. atomic_hash_bound lineage wiring (W5): verified receipt -> true,
# bad lineage -> raise with no partial write, no lineage -> false, step 200
# ---------------------------------------------------------------------------


ADAPTER_SHA = "419908fe93f02c750a708f1486b362d3d135141a64cf361f9eac0cb9e010dbce"
BASE_SHA = "259e038adfd4cf0044e0285813421f84e0589370fe2c3ee7e435daf5cb09da14"
DENSE_SHA = "1190ed48bbdb0e4b9d1f9297f660c38d7cd21fe9d51c638b901a36d0e032cb09"


def _lineage_receipt(
    *,
    atomic_hash_bound: bool = True,
    adapter_tree_sha256: str | None = ADAPTER_SHA,
    base_tree_sha256: str | None = BASE_SHA,
    dense_tree_sha256: str | None = DENSE_SHA,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "receipt_id": "plan030_p5_t4_look_serve_lineage_v1",
        "task_id": "P5-T4",
        "purpose": "0100 ART adapter → dense merge derivative lineage",
        "source_adapter_path": (
            "/root/autodl-tmp/agentic-gov-runs/p5-t4/2e3d16996f38-20260812T161331Z/"
            ".art/agentic-gov-phase6-grpo/models/agent-grpo-p5t4e1-"
            "2e3d16996f38-20260812T161331Z/checkpoints/0100"
        ),
        "source_adapter_tree_sha256": adapter_tree_sha256,
        "base_ckpt720_path": (
            "/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720"
        ),
        "base_tree_sha256": base_tree_sha256,
        "dense_out_path": (
            "/root/autodl-tmp/checkpoints/agent_p5t4e1_merged/"
            "2e3d16996f38-20260812T161331Z_ckpt0100_merged_dense"
        ),
        "dense_tree_sha256": dense_tree_sha256,
        "freeze_id": FREEZE_ID,  # serve-module pin
        "e1_receipt": E1_RECEIPT,  # serve-module pin
        "atomic_hash_bound": atomic_hash_bound,
        "fallback_to_ckpt720": False,
        "derivative_only": True,
        "not_a_trained_checkpoint": True,
        "enable_lora_serving_default": False,
        "merge_api": "fake_merge_dense (CPU lineage smoke)",
        "measured_at_utc": "2026-08-13T11:01:31Z",
    }


def _looks(out_dir: Path, name: str = LOOK_FILE_NAME) -> list[dict[str, Any]]:
    path = out_dir / "looks" / name
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _pair_smoke_run(tmp_path: Path) -> Path:
    from phase6.plan030_p5_t4_phase_look import load_arm_schedule

    out_dir = tmp_path / "run"
    rows = load_arm_schedule(ARM_CANDIDATE, smoke_n=16)
    _run_both_arms(out_dir, {ARM_BASELINE: rows, ARM_CANDIDATE: rows})
    return out_dir


def test_pair_verified_lineage_stamps_all_rows_true(tmp_path: Path) -> None:
    out_dir = _pair_smoke_run(tmp_path)
    paired = pair_arms_to_look(
        out_dir, require_full_panel=False, lineage_receipt=_lineage_receipt()
    )
    assert paired["status"] == "PAIRED"
    assert paired["lineage_verified"] is True
    assert paired["atomic_hash_bound"] is True
    rows = _looks(out_dir)
    assert rows and all(r["atomic_hash_bound"] is True for r in rows)


def test_pair_lineage_receipt_path_stamps_true(tmp_path: Path) -> None:
    out_dir = _pair_smoke_run(tmp_path)
    receipt_path = tmp_path / "0100_lineage.json"
    receipt_path.write_text(json.dumps(_lineage_receipt()), encoding="utf-8")
    paired = pair_arms_to_look(
        out_dir, require_full_panel=False, lineage_receipt_path=receipt_path
    )
    assert paired["atomic_hash_bound"] is True
    assert all(r["atomic_hash_bound"] is True for r in _looks(out_dir))


def test_pair_bad_lineage_raises_and_writes_no_look(tmp_path: Path) -> None:
    out_dir = _pair_smoke_run(tmp_path)
    # unmeasured adapter hash while claiming atomic_hash_bound=true -> verify
    # fails closed -> pair must raise and never write a half-stamped look
    bad = _lineage_receipt(adapter_tree_sha256=None)
    with pytest.raises(P5T4PhaseLookError):
        pair_arms_to_look(out_dir, require_full_panel=False, lineage_receipt=bad)
    assert _looks(out_dir) == []
    # wrong freeze_id also fails the verify gate
    bad_freeze = _lineage_receipt()
    bad_freeze["freeze_id"] = "p5-t4-e1-step100-devlook-v2"
    with pytest.raises(P5T4PhaseLookError):
        pair_arms_to_look(out_dir, require_full_panel=False, lineage_receipt=bad_freeze)
    assert _looks(out_dir) == []
    # non-64-hex hash is rejected too
    bad_sha = _lineage_receipt(adapter_tree_sha256="abc")
    with pytest.raises(P5T4PhaseLookError):
        pair_arms_to_look(out_dir, require_full_panel=False, lineage_receipt=bad_sha)
    assert _looks(out_dir) == []


def test_pair_without_lineage_stays_false(tmp_path: Path) -> None:
    out_dir = _pair_smoke_run(tmp_path)
    paired = pair_arms_to_look(out_dir, require_full_panel=False)
    assert paired["lineage_verified"] is False
    assert paired["atomic_hash_bound"] is False
    rows = _looks(out_dir)
    assert rows and all(r["atomic_hash_bound"] is False for r in rows)


def test_pair_verified_but_unbound_receipt_stays_false(tmp_path: Path) -> None:
    """Brief §3.1: atomic_hash_bound not true -> rows must stay false.

    Only a verify *failure* raises (provided-lineage-does-not-verify = config
    error); a verified receipt that is simply not hash-bound yet leaves the
    rows fail-closed false and still reports PAIRED with explicit flags.
    """
    out_dir = _pair_smoke_run(tmp_path)
    unbound = _lineage_receipt(
        atomic_hash_bound=False,
        adapter_tree_sha256=None,
        base_tree_sha256=None,
        dense_tree_sha256=None,
    )
    paired = pair_arms_to_look(out_dir, require_full_panel=False, lineage_receipt=unbound)
    assert paired["lineage_verified"] is True
    assert paired["atomic_hash_bound"] is False
    rows = _looks(out_dir)
    assert rows and all(r["atomic_hash_bound"] is False for r in rows)


def test_pair_look_step_200_filename_rows_and_stamp(tmp_path: Path) -> None:
    out_dir = _pair_smoke_run(tmp_path)
    paired = pair_arms_to_look(
        out_dir,
        require_full_panel=False,
        lineage_receipt=_lineage_receipt(),
        look_step=200,
    )
    assert paired["look_step"] == 200
    assert str(paired["path"]).endswith("look_step200.jsonl")
    rows = _looks(out_dir, "look_step200.jsonl")
    assert rows and all(r["look_step"] == 200 for r in rows)
    assert all(r["atomic_hash_bound"] is True for r in rows)
    assert _looks(out_dir) == []  # step-100 file untouched / not created


def test_cli_pair_with_lineage_receipt_stamps_true(tmp_path: Path) -> None:
    out_dir = _pair_smoke_run(tmp_path)
    receipt_path = tmp_path / "0100_lineage.json"
    receipt_path.write_text(json.dumps(_lineage_receipt()), encoding="utf-8")
    rc = main(
        [
            "pair",
            "--out-dir",
            str(out_dir),
            "--allow-partial",
            "--lineage-receipt",
            str(receipt_path),
        ]
    )
    assert rc == 0
    assert all(r["atomic_hash_bound"] is True for r in _looks(out_dir))


def test_cli_pair_bad_lineage_exits_fail_closed(tmp_path: Path) -> None:
    out_dir = _pair_smoke_run(tmp_path)
    bad_path = tmp_path / "bad_lineage.json"
    bad_path.write_text(
        json.dumps(_lineage_receipt(adapter_tree_sha256=None)), encoding="utf-8"
    )
    rc = main(
        [
            "pair",
            "--out-dir",
            str(out_dir),
            "--allow-partial",
            "--lineage-receipt",
            str(bad_path),
        ]
    )
    assert rc == 2
    assert _looks(out_dir) == []
