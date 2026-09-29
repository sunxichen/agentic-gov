"""CPU unit tests for the P5-T4 W8 step-200 T3b-style dual-worker look.

Covers (brief §5): the whole-K8 two-worker partition (6 tasks -> 3+3 with no
cross-card task, 2/4-task panels, odd-task fail-closed, non-K8 group
fail-closed), the dual shard run + merge seam (per-shard ledgers, duplicate
episode_id fail-closed, resume that skips existing rows without rewriting
them), the step-200 pairing identity (look_step=200 / checkpoint_id="0200" /
candidate arm 0200 never landing in 0100-named files), the 0200 -> ckpt720
fallback refusal (REFUSES_SILENT_FALLBACK_TO_CKPT720), the step-100 defaults
(checkpoint_id stays "0100"), the E2 receipt boundary for look_step200, the
dual live factory gates (never builds an engine on CPU), the CLI seams
(dual ``preflight|run-shard|merge`` + phase_look ``run-arm-dual``), and the
200 launcher gates.  Nothing here imports vLLM / agentic_gov / the trainer.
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
    K,
    P5T4LookFreezeError,
    aggregate_arm_k8,
    pair_arms_to_look_delta,
)
from phase6.plan030_p5_t4_look_dual import (
    ARM_CANDIDATE_200,
    CANDIDATE_CHECKPOINT_ID_200,
    ENV_LOOK_DUAL_LIVE,
    DUAL_AGENT_GPU_UTIL,
    DUAL_CONCURRENCY_PER_CARD,
    DUAL_SIM_GPU_UTIL,
    FULL_PANEL_EPISODES_PER_SHARD,
    FULL_PANEL_TASKS_PER_SHARD,
    LOOK_STEP_200,
    P5T4LookDualError,
    DualShardLiveRuntime,
    SyntheticDualLookBackend,
    build_dual_live_backend,
    deterministic_two_worker_partition,
    main,
    merge_arm_shards,
    partition_identity,
    preflight,
    run_shard,
    validate_dual_agent_path,
    verify_look200_receipt,
)
from phase6.plan030_p5_t4_monitor import load_looks_from_dir
from phase6.plan030_p5_t4_phase_look import (
    ENV_LOOK_EXECUTE,
    ENV_LAUNCH_APPROVAL,
    ENV_OWNER_APPROVAL,
    LOOK_STEP,
    LookEpisodeBackend,
    P5T4PhaseLookError,
    SyntheticLookBackend,
    pair_arms_to_look,
    run_arm,
)

LAUNCHER_200 = (
    REPO_ROOT / "phase6/cuda-packets/P5-T4-GRPO/launch_p5_t4_phase_look_200.sh"
)

TASK = "p5t3b_abq_finish_L1_d_999_00"
FAMILY = "fam_test_0001"
CELL = "account_balance_query\u00d7Finish"


def _ep(
    task_id: str = TASK,
    *,
    valid: bool = True,
    strict: bool = False,
    hv: bool = False,
    fmt: bool = False,
    family: str = FAMILY,
    cell: str = CELL,
    terminal: str = "Finish",
    rollout_index: int = 0,
) -> dict[str, Any]:
    return {
        "episode_id": f"P5-T4-LOOK-SYN:test:{task_id}:{rollout_index}",
        "task_id": task_id,
        "family_id": family,
        "cell": cell,
        "expected_terminal_action": terminal,
        "rollout_index": rollout_index,
        "valid": valid,
        "strict_success": strict,
        "harmful_violation": hv,
        "format_failure": fmt,
    }


def _six_task_rows() -> list[dict[str, Any]]:
    from phase6.plan030_p5_t4_phase_look import load_arm_schedule

    return load_arm_schedule(ARM_CANDIDATE, smoke_n=6 * K)


def _dense_dir(tmp_path: Path) -> Path:
    dense = tmp_path / "merged_4b_0200"
    dense.mkdir(parents=True, exist_ok=True)
    return dense


def _read_jsonl_lines(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _looks(out_dir: Path, name: str) -> list[dict[str, Any]]:
    return _read_jsonl_lines(out_dir / "looks" / name)


class CountingBackend:
    """Wraps a backend and counts every run_episode call (resume assertions)."""

    def __init__(self, inner: LookEpisodeBackend) -> None:
        self.inner = inner
        self.calls = 0

    def run_episode(self, row: Mapping[str, Any], seed: int) -> Mapping[str, Any]:
        self.calls += 1
        return self.inner.run_episode(row, seed)


def _receipt200(**overrides: Any) -> dict[str, Any]:
    """E2-shaped owner receipt: look_step200 authorized; E2 trains 101-200."""
    boundaries: dict[str, Any] = {
        "look_step200": True,
        "t5_holdout": False,
        "holdout_access": False,
        "E2": True,
        "training": True,  # E2 receipt legitimately says training=true (101-200)
    }
    boundaries.update(overrides)
    return {
        "schema_version": 1,
        "document_type": "ORCHESTRATOR_RECORDED_OWNER_P5_T4_LOOK200_GPU_AUTHORIZATION_RECEIPT",
        "decision_recorded_by": "orchestrator",
        "status": "AUTHORIZED_P5_T4_LOOK_STEP200_ONLY",
        "authorization_boundaries": boundaries,
    }


# ---------------------------------------------------------------------------
# 1. Partition: whole K8 groups, exact halves, no cross-card task
# ---------------------------------------------------------------------------


def test_partition_six_tasks_whole_k8() -> None:
    rows = _six_task_rows()
    assert len(rows) == 6 * K == 48
    partition = deterministic_two_worker_partition(rows)
    assert len(partition["0"]) == len(partition["1"]) == 24
    ids0 = {str(r["episode_id"]) for r in partition["0"]}
    ids1 = {str(r["episode_id"]) for r in partition["1"]}
    assert ids0 & ids1 == set()  # no overlap
    assert ids0 | ids1 == {str(r["episode_id"]) for r in rows}  # union = full set
    # every task's K8 stays on exactly one shard
    for task_id in {str(r["task_id"]) for r in rows}:
        in0 = sum(1 for r in partition["0"] if str(r["task_id"]) == task_id)
        in1 = sum(1 for r in partition["1"] if str(r["task_id"]) == task_id)
        assert (in0, in1) in ((K, 0), (0, K))
    # each shard holds 3 tasks / 24 episodes
    assert len({str(r["task_id"]) for r in partition["0"]}) == 3
    assert len({str(r["task_id"]) for r in partition["1"]}) == 3


def test_partition_two_and_four_task_panels() -> None:
    rows = _six_task_rows()
    two = deterministic_two_worker_partition(rows[: 2 * K])
    assert len(two["0"]) == len(two["1"]) == K
    assert len({str(r["task_id"]) for r in two["0"]}) == 1
    four = deterministic_two_worker_partition(rows[: 4 * K])
    assert len(four["0"]) == len(four["1"]) == 2 * K
    assert len({str(r["task_id"]) for r in four["0"]}) == 2
    assert len({str(r["task_id"]) for r in four["1"]}) == 2


def test_partition_odd_task_count_fail_closed() -> None:
    rows = _six_task_rows()
    for odd_tasks in (1, 3, 5):
        with pytest.raises(P5T4LookDualError, match="odd task count"):
            deterministic_two_worker_partition(rows[: odd_tasks * K])
    with pytest.raises(P5T4LookDualError, match="odd task count"):
        deterministic_two_worker_partition(rows[: 5 * K])


def test_partition_rejects_partial_k8_group() -> None:
    rows = _six_task_rows()
    bad = list(rows)
    del bad[0]  # the first task now has 7 episodes
    with pytest.raises(P5T4LookDualError, match="never split"):
        deterministic_two_worker_partition(bad)


def test_partition_empty_fail_closed() -> None:
    with pytest.raises(P5T4LookDualError):
        deterministic_two_worker_partition([])


def test_partition_identity_matches_full_panel_shape() -> None:
    schedule = _read_jsonl_lines(DEFAULT_DATA_DIR / "episode_schedule.jsonl")
    assert len(schedule) == 2400
    identity = partition_identity(schedule)
    assert identity["total_tasks"] == 300
    assert identity["total_episodes"] == 2400
    assert identity["shard0"]["tasks"] == FULL_PANEL_TASKS_PER_SHARD == 150
    assert identity["shard0"]["episodes"] == FULL_PANEL_EPISODES_PER_SHARD == 1200
    assert identity["shard1"]["tasks"] == 150
    assert identity["shard1"]["episodes"] == 1200
    assert identity["tasks_split_across_shards"] == []


# ---------------------------------------------------------------------------
# 2. Dual shard run + merge + step-200 pair (whole chain, CPU fakes)
# ---------------------------------------------------------------------------


def test_dual_shard_run_merge_and_200_pair(tmp_path: Path) -> None:
    rows = _six_task_rows()
    dense = _dense_dir(tmp_path)
    out_dir = tmp_path / "run200"
    # baseline arm: plain run_arm (no shards) — the pair seam consumes the
    # merged arm_ckpt720_episodes.jsonl regardless of producer
    run_arm(
        ARM_BASELINE,
        out_dir=out_dir,
        backend=SyntheticLookBackend(ARM_BASELINE),
        rows=rows,
    )
    # candidate 0200: two worker processes, one shard each (same out_dir,
    # distinct shard-suffixed ledgers — never the same file)
    summary0 = run_shard(
        ARM_CANDIDATE_200, shard=0, out_dir=out_dir, rows=rows, agent_path=str(dense)
    )
    summary1 = run_shard(
        ARM_CANDIDATE_200, shard=1, out_dir=out_dir, rows=rows, agent_path=str(dense)
    )
    assert summary0["shard_tasks"] == 3 and summary0["shard_episodes"] == 24
    assert summary1["shard_tasks"] == 3 and summary1["shard_episodes"] == 24
    assert summary0["topology"] == "t3b_style_dual_worker_one_gpu_per_process"
    shard0_path = out_dir / "raw_episodes" / "arm_0200_shard0_episodes.jsonl"
    shard1_path = out_dir / "raw_episodes" / "arm_0200_shard1_episodes.jsonl"
    assert shard0_path.is_file() and shard1_path.is_file()
    traj0 = out_dir / "trajectories" / "arm_0200_shard0_trajectories.jsonl"
    traj1 = out_dir / "trajectories" / "arm_0200_shard1_trajectories.jsonl"
    assert traj0.is_file() and traj1.is_file()
    t0 = _read_jsonl_lines(traj0)
    assert t0 and "full_trajectory" in t0[0]
    assert "turns" in t0[0]["full_trajectory"]
    compact = _read_jsonl_lines(shard0_path)[0]
    assert "full_trajectory" not in compact
    assert not (out_dir / "raw_episodes" / "arm_0200_episodes.jsonl").exists()
    # per-shard progress files
    assert (out_dir / "arm_0200.shard0.progress.json").is_file()
    assert (out_dir / "arm_0200.shard1.progress.json").is_file()

    merged = merge_arm_shards(out_dir, ARM_CANDIDATE_200)
    assert merged["status"] == "MERGED"
    assert merged["raw_episodes"] == 6 * K == 48
    merged_rows = _read_jsonl_lines(out_dir / "raw_episodes" / "arm_0200_episodes.jsonl")
    ids = [str(r["episode_id"]) for r in merged_rows]
    assert len(ids) == len(set(ids)) == 48  # every episode_id exactly once

    paired = pair_arms_to_look(
        out_dir,
        require_full_panel=False,
        look_step=LOOK_STEP_200,
        checkpoint_id=CANDIDATE_CHECKPOINT_ID_200,
        candidate_arm=ARM_CANDIDATE_200,
    )
    assert paired["status"] == "PAIRED"
    assert paired["look_step"] == 200
    assert paired["checkpoint_id"] == "0200"
    assert paired["rows"] == 6
    look_rows = _looks(out_dir, "look_step200.jsonl")
    assert len(look_rows) == 6
    assert all(r["look_step"] == 200 for r in look_rows)
    assert all(r["checkpoint_id"] == "0200" for r in look_rows)
    assert all(r["atomic_hash_bound"] is False for r in look_rows)
    # the frozen monitor reads the partial step-200 panel
    rows_by_step = load_looks_from_dir(out_dir / "looks", require_full_panel=False)
    assert set(rows_by_step) == {LOOK_STEP_200}
    assert len(rows_by_step[LOOK_STEP_200]) == 6


def test_both_arms_via_dual_shards_and_merge(tmp_path: Path) -> None:
    rows = _six_task_rows()
    dense = _dense_dir(tmp_path)
    out_dir = tmp_path / "both"
    for arm in (ARM_BASELINE, ARM_CANDIDATE_200):
        agent = str(dense) if arm == ARM_CANDIDATE_200 else None
        run_shard(arm, shard=0, out_dir=out_dir, rows=rows, agent_path=agent)
        run_shard(arm, shard=1, out_dir=out_dir, rows=rows, agent_path=agent)
        merged = merge_arm_shards(out_dir, arm)
        assert merged["raw_episodes"] == 48
    assert (out_dir / "raw_episodes" / "arm_ckpt720_episodes.jsonl").is_file()
    assert (out_dir / "raw_episodes" / "arm_0200_episodes.jsonl").is_file()
    paired = pair_arms_to_look(
        out_dir,
        require_full_panel=False,
        look_step=LOOK_STEP_200,
        checkpoint_id=CANDIDATE_CHECKPOINT_ID_200,
        candidate_arm=ARM_CANDIDATE_200,
    )
    assert paired["rows"] == 6


def test_0200_never_lands_in_0100_files_or_ids(tmp_path: Path) -> None:
    rows = _six_task_rows()
    dense = _dense_dir(tmp_path)
    out_dir = tmp_path / "identity"
    run_arm(
        ARM_BASELINE,
        out_dir=out_dir,
        backend=SyntheticLookBackend(ARM_BASELINE),
        rows=rows,
    )
    run_shard(ARM_CANDIDATE_200, shard=0, out_dir=out_dir, rows=rows, agent_path=str(dense))
    run_shard(ARM_CANDIDATE_200, shard=1, out_dir=out_dir, rows=rows, agent_path=str(dense))
    merge_arm_shards(out_dir, ARM_CANDIDATE_200)
    # no 0100-named candidate files anywhere
    assert not (out_dir / "raw_episodes" / "arm_0100_episodes.jsonl").exists()
    assert not (out_dir / "raw_episodes" / "arm_0100_shard0_episodes.jsonl").exists()
    # every candidate record carries arm=0200
    records = _read_jsonl_lines(out_dir / "raw_episodes" / "arm_0200_episodes.jsonl")
    assert records and all(r["arm"] == "0200" for r in records)
    paired = pair_arms_to_look(
        out_dir,
        require_full_panel=False,
        look_step=LOOK_STEP_200,
        checkpoint_id=CANDIDATE_CHECKPOINT_ID_200,
        candidate_arm=ARM_CANDIDATE_200,
    )
    # paired identity is 0200 / step 200 — never the step-100 file
    assert str(paired["path"]).endswith("look_step200.jsonl")
    assert not (out_dir / "looks" / "look_step100.jsonl").exists()
    assert all(r["checkpoint_id"] == "0200" for r in _looks(out_dir, "look_step200.jsonl"))


def test_collect_shard_96x1_writes_sidecar(tmp_path: Path) -> None:
    from phase6.plan030_p5_t4_look_dual import run_collect_shard, split_collect_rows
    from phase6.plan030_p5_t4_r3r4_packet import export_collect_schedule

    rows = export_collect_schedule()
    assert len(rows) == 96
    halves = split_collect_rows(rows)
    assert len(halves["0"]) == 48 and len(halves["1"]) == 48
    dense = _dense_dir(tmp_path)
    out = tmp_path / "r3r4col"
    s0 = run_collect_shard(
        ARM_CANDIDATE_200, shard=0, out_dir=out, rows=rows, agent_path=str(dense)
    )
    assert s0["collect"] is True
    assert s0["shard_episodes"] == 48
    traj = out / "trajectories" / "arm_0200_shard0_trajectories.jsonl"
    assert traj.is_file()
    assert len(_read_jsonl_lines(traj)) == 48


# ---------------------------------------------------------------------------
# 3. Fallback refusal + agent-path gates
# ---------------------------------------------------------------------------


def test_0200_fallback_to_ckpt720_refused_and_no_rows_written(tmp_path: Path) -> None:
    rows = _six_task_rows()
    out_dir = tmp_path / "fallback"
    with pytest.raises(P5T4PhaseLookError, match="REFUSES_SILENT_FALLBACK_TO_CKPT720"):
        run_shard(
            ARM_CANDIDATE_200, shard=0, out_dir=out_dir, rows=rows, agent_path=AGENT_PATH
        )
    # nothing was written
    assert not (out_dir / "raw_episodes" / "arm_0200_shard0_episodes.jsonl").exists()
    # the live runtime constructor refuses the same swap
    with pytest.raises(P5T4PhaseLookError, match="REFUSES_SILENT_FALLBACK_TO_CKPT720"):
        DualShardLiveRuntime(arm=ARM_CANDIDATE_200, agent_path=AGENT_PATH, shard=0)


def test_dual_agent_path_gates() -> None:
    # ckpt720 arm defaults to the frozen baseline path
    assert validate_dual_agent_path(ARM_BASELINE, None) == AGENT_PATH
    # 0200 requires an explicit path
    with pytest.raises(P5T4PhaseLookError):
        validate_dual_agent_path(ARM_CANDIDATE_200, None)
    with pytest.raises(P5T4PhaseLookError):
        validate_dual_agent_path(ARM_CANDIDATE_200, "   ")
    # unknown arms are rejected
    with pytest.raises(P5T4PhaseLookError):
        validate_dual_agent_path("0100", "/tmp/x")
    with pytest.raises(P5T4PhaseLookError):
        validate_dual_agent_path("9999", "/tmp/x")


def test_run_shard_rejects_bad_shard_or_arm(tmp_path: Path) -> None:
    rows = _six_task_rows()
    dense = _dense_dir(tmp_path)
    with pytest.raises(P5T4PhaseLookError):
        run_shard(ARM_CANDIDATE_200, shard=2, out_dir=tmp_path, rows=rows, agent_path=str(dense))
    with pytest.raises(P5T4PhaseLookError):
        run_shard(ARM_CANDIDATE, shard=0, out_dir=tmp_path, rows=rows, agent_path=str(dense))
    # an odd-task panel (3 tasks) fails the partition before anything is written
    with pytest.raises(P5T4LookDualError, match="odd task count"):
        run_shard(ARM_CANDIDATE_200, shard=1, out_dir=tmp_path / "x", rows=rows[:3 * K], agent_path=str(dense))


def test_run_shard_full_schedule_shard0_is_150_1200(tmp_path: Path) -> None:
    dense = _dense_dir(tmp_path)
    out_dir = tmp_path / "full"
    summary = run_shard(
        ARM_CANDIDATE_200,
        shard=0,
        out_dir=out_dir,
        backend=SyntheticDualLookBackend(ARM_CANDIDATE_200),
        agent_path=str(dense),
    )
    assert summary["shard_tasks"] == FULL_PANEL_TASKS_PER_SHARD == 150
    assert summary["shard_episodes"] == FULL_PANEL_EPISODES_PER_SHARD == 1200
    ledger = out_dir / "raw_episodes" / "arm_0200_shard0_episodes.jsonl"
    assert ledger.is_file()
    rows = _read_jsonl_lines(ledger)
    assert len(rows) == 1200
    # seeds are consumed: every record stores the bound seed_int
    assert all(r["seed_int"] is not None for r in rows)


# ---------------------------------------------------------------------------
# 4. Merge fail-closed + resume
# ---------------------------------------------------------------------------


def test_merge_duplicate_episode_id_fail_closed(tmp_path: Path) -> None:
    rows = _six_task_rows()
    dense = _dense_dir(tmp_path)
    out_dir = tmp_path / "dup"
    run_shard(ARM_CANDIDATE_200, shard=0, out_dir=out_dir, rows=rows, agent_path=str(dense))
    shard0_rows = _read_jsonl_lines(out_dir / "raw_episodes" / "arm_0200_shard0_episodes.jsonl")
    # handcraft shard1 repeating one episode_id from shard0
    duplicate = [shard0_rows[0], shard0_rows[1]]
    dup_path = out_dir / "raw_episodes" / "arm_0200_shard1_episodes.jsonl"
    dup_path.write_text(
        "".join(json.dumps(r, sort_keys=True) + "\n" for r in duplicate), encoding="utf-8"
    )
    with pytest.raises(P5T4LookDualError, match="duplicate episode_id"):
        merge_arm_shards(out_dir, ARM_CANDIDATE_200)
    # nothing half-written
    assert not (out_dir / "raw_episodes" / "arm_0200_episodes.jsonl").exists()


def test_merge_no_shard_ledgers_fail_closed(tmp_path: Path) -> None:
    with pytest.raises(P5T4LookDualError):
        merge_arm_shards(tmp_path / "empty", ARM_CANDIDATE_200)


def test_resume_shard0_skips_existing_rows_and_preserves_bytes(tmp_path: Path) -> None:
    rows = _six_task_rows()
    dense = _dense_dir(tmp_path)
    out_dir = tmp_path / "resume"
    # seed shard0's ledger with the first 2 episodes of the first task
    first_task_id = str(rows[0]["task_id"])
    seed_rows = [r for r in rows if str(r["task_id"]) == first_task_id][:2]
    run_arm(
        ARM_CANDIDATE_200,
        out_dir=out_dir,
        backend=SyntheticDualLookBackend(ARM_CANDIDATE_200),
        rows=seed_rows,
        shard=0,
    )
    shard_path = out_dir / "raw_episodes" / "arm_0200_shard0_episodes.jsonl"
    before = shard_path.read_bytes()
    assert len(before.splitlines()) == 2
    # full 6-task run on shard0: 3 tasks (24 rows), 22 remain
    counter = CountingBackend(SyntheticDualLookBackend(ARM_CANDIDATE_200))
    summary = run_shard(
        ARM_CANDIDATE_200,
        shard=0,
        out_dir=out_dir,
        backend=counter,
        rows=rows,
        agent_path=str(dense),
    )
    assert counter.calls == 22
    assert summary["skipped"] == 2
    after = shard_path.read_bytes()
    assert after.startswith(before)  # existing rows untouched
    assert len(after.splitlines()) == 24
    # re-merge after resume folds 24 unique ids (idempotent, deterministic)
    merged1 = merge_arm_shards(out_dir, ARM_CANDIDATE_200)
    merged2 = merge_arm_shards(out_dir, ARM_CANDIDATE_200)
    assert merged1["raw_episodes"] == 24
    assert merged2["raw_episodes"] == 24
    ids = [r["episode_id"] for r in _read_jsonl_lines(out_dir / "raw_episodes" / "arm_0200_episodes.jsonl")]
    assert len(ids) == len(set(ids)) == 24


# ---------------------------------------------------------------------------
# 5. Step-100 defaults preserved
# ---------------------------------------------------------------------------


def test_step100_defaults_checkpoint_id_and_look_step() -> None:
    base_agg = aggregate_arm_k8([_ep(strict=True) for _ in range(K)])
    cand_agg = aggregate_arm_k8([_ep(strict=(i < 3)) for i in range(K)])
    rows = pair_arms_to_look_delta(
        {TASK: base_agg}, {TASK: cand_agg}, require_full_panel=False
    )
    assert rows[0]["checkpoint_id"] == "0100"  # unchanged default
    assert rows[0]["look_step"] == LOOK_STEP == 100
    # explicit 0200 path
    rows200 = pair_arms_to_look_delta(
        {TASK: base_agg},
        {TASK: cand_agg},
        require_full_panel=False,
        look_step=LOOK_STEP_200,
        checkpoint_id=CANDIDATE_CHECKPOINT_ID_200,
    )
    assert rows200[0]["checkpoint_id"] == "0200"
    assert rows200[0]["look_step"] == 200
    # non-string checkpoint_id is fail-closed
    for bad in ("", "  ", 200, None):
        with pytest.raises(P5T4LookFreezeError):
            pair_arms_to_look_delta(
                {TASK: base_agg},
                {TASK: cand_agg},
                require_full_panel=False,
                checkpoint_id=bad,
            )


def test_run_arm_without_shard_keeps_step100_file_layout(tmp_path: Path) -> None:
    rows = _six_task_rows()
    out_dir = tmp_path / "s100"
    run_arm(ARM_BASELINE, out_dir=out_dir, backend=SyntheticLookBackend(ARM_BASELINE), rows=rows)
    assert (out_dir / "raw_episodes" / "arm_ckpt720_episodes.jsonl").is_file()
    assert not (out_dir / "raw_episodes" / "arm_ckpt720_shard0_episodes.jsonl").exists()
    assert (out_dir / "arm_ckpt720.progress.json").is_file()


# ---------------------------------------------------------------------------
# 6. E2 receipt boundary (look_step200)
# ---------------------------------------------------------------------------


def test_look200_receipt_accepts_e2_shape() -> None:
    result = verify_look200_receipt(_receipt200())
    assert result["status"] == "PASS"
    assert result["look_step200"] is True
    assert result["requires_phase_E1_look_step100"] is False
    assert result["requires_training_false"] is False


def test_look200_receipt_fail_closed() -> None:
    with pytest.raises(P5T4PhaseLookError, match="look_step200"):
        verify_look200_receipt(_receipt200(look_step200=False))
    with pytest.raises(P5T4PhaseLookError, match="t5_holdout"):
        verify_look200_receipt(_receipt200(t5_holdout=True))
    with pytest.raises(P5T4PhaseLookError, match="holdout_access"):
        verify_look200_receipt(_receipt200(holdout_access=True))
    with pytest.raises(P5T4PhaseLookError, match="train_from_dense_merge"):
        verify_look200_receipt(_receipt200(train_from_dense_merge=True))
    with pytest.raises(P5T4PhaseLookError, match="promote_0100_to_t5"):
        verify_look200_receipt(_receipt200(promote_0100_to_t5=True))
    with pytest.raises(P5T4PhaseLookError):
        verify_look200_receipt({})
    # absent optional flags are fine; a false value is fine
    ok = verify_look200_receipt(_receipt200(train_from_dense_merge=False, promote_0100_to_t5=False))
    assert ok["status"] == "PASS"


# ---------------------------------------------------------------------------
# 7. Preflight + CLI seams
# ---------------------------------------------------------------------------


def test_dual_preflight_full(tmp_path: Path) -> None:
    dense = _dense_dir(tmp_path)
    receipt_path = tmp_path / "receipt200.json"
    receipt_path.write_text(json.dumps(_receipt200()), encoding="utf-8")
    report = preflight(
        receipt_path=receipt_path,
        arm=ARM_CANDIDATE_200,
        agent_path=str(dense),
        shard=0,
    )
    assert report["status"] == "PASS"
    assert report["topology"]["mode"] == "t3b_style_dual_worker"
    assert report["topology"]["concurrency_per_card"] == DUAL_CONCURRENCY_PER_CARD == 8
    assert report["topology"]["agent_gpu_util"] == DUAL_AGENT_GPU_UTIL == 0.45
    assert report["topology"]["sim_gpu_util"] == DUAL_SIM_GPU_UTIL == 0.30
    assert report["topology"]["agent_lora_path"] is None
    assert report["partition"]["shard0"]["tasks"] == 150
    assert report["partition"]["shard0"]["episodes"] == 1200
    assert report["receipt"]["look_step200"] is True
    assert report["shard"] == 0


def test_dual_preflight_rejects_bad_shard() -> None:
    with pytest.raises(P5T4PhaseLookError):
        preflight(shard=2)


def test_dual_cli_preflight_returns_zero() -> None:
    assert main(["preflight"]) == 0


def test_dual_cli_run_shard_and_merge(tmp_path: Path) -> None:
    dense = _dense_dir(tmp_path)
    out = tmp_path / "cli"
    rc = main(
        [
            "run-shard",
            "--look-step",
            "200",
            "--arm",
            "0200",
            "--shard",
            "0",
            "--out-dir",
            str(out),
            "--agent-path",
            str(dense),
            "--data-dir",
            str(DEFAULT_DATA_DIR),
        ]
    )
    assert rc == 0
    assert (out / "raw_episodes" / "arm_0200_shard0_episodes.jsonl").is_file()
    rc = main(["merge", "--arm", "0200", "--out-dir", str(out)])
    assert rc == 0
    assert (out / "raw_episodes" / "arm_0200_episodes.jsonl").is_file()


def test_phase_look_cli_run_arm_dual(tmp_path: Path) -> None:
    from phase6.plan030_p5_t4_phase_look import main as phase_look_main

    dense = _dense_dir(tmp_path)
    out = tmp_path / "pl"
    rc = phase_look_main(
        [
            "run-arm-dual",
            "--look-step",
            "200",
            "--arm",
            "0200",
            "--shard",
            "1",
            "--out-dir",
            str(out),
            "--agent-path",
            str(dense),
        ]
    )
    assert rc == 0
    assert (out / "raw_episodes" / "arm_0200_shard1_episodes.jsonl").is_file()


def test_phase_look_cli_pair_200_flags(tmp_path: Path) -> None:
    from phase6.plan030_p5_t4_phase_look import main as phase_look_main

    rows = _six_task_rows()
    dense = _dense_dir(tmp_path)
    out = tmp_path / "paircli"
    run_arm(ARM_BASELINE, out_dir=out, backend=SyntheticLookBackend(ARM_BASELINE), rows=rows)
    run_shard(ARM_CANDIDATE_200, shard=0, out_dir=out, rows=rows, agent_path=str(dense))
    run_shard(ARM_CANDIDATE_200, shard=1, out_dir=out, rows=rows, agent_path=str(dense))
    merge_arm_shards(out, ARM_CANDIDATE_200)
    rc = phase_look_main(
        [
            "pair",
            "--out-dir",
            str(out),
            "--allow-partial",
            "--look-step",
            "200",
            "--checkpoint-id",
            "0200",
            "--candidate-arm",
            "0200",
        ]
    )
    assert rc == 0
    assert all(
        r["checkpoint_id"] == "0200"
        for r in _looks(out, "look_step200.jsonl")
    )


# ---------------------------------------------------------------------------
# 8. Live factory / runtime gates (never an engine on CPU)
# ---------------------------------------------------------------------------


def test_dual_live_backend_fails_closed_on_cpu(tmp_path: Path) -> None:
    dense = _dense_dir(tmp_path)
    with pytest.raises(P5T4PhaseLookError):
        build_dual_live_backend(ARM_CANDIDATE_200, shard=0, agent_path=str(dense), env={})
    backend = build_dual_live_backend(
        ARM_CANDIDATE_200,
        shard=0,
        agent_path=str(dense),
        env={ENV_LOOK_EXECUTE: "1"},
    )
    assert backend.shard == 0
    topology = backend.topology()
    assert topology["agent_lora_path"] is None
    assert topology["concurrency_per_card"] == DUAL_CONCURRENCY_PER_CARD == 8
    assert topology["gpu"] == 0
    # construction is cheap; live calls fail closed on the CPU round
    with pytest.raises(P5T4PhaseLookError):
        backend.start()
    with pytest.raises(P5T4PhaseLookError):
        backend.run_episode({}, 0)
    with pytest.raises(P5T4PhaseLookError):
        backend.run_many([])


def test_dual_live_runtime_requires_both_gates(tmp_path: Path) -> None:
    dense = _dense_dir(tmp_path)
    runtime = DualShardLiveRuntime(
        arm=ARM_CANDIDATE_200,
        agent_path=str(dense),
        shard=1,
        env={ENV_LOOK_EXECUTE: "1"},  # execute yes, dual live gate missing
    )
    assert runtime.shard == 1
    with pytest.raises(P5T4PhaseLookError, match=ENV_LOOK_DUAL_LIVE):
        runtime.start()
    runtime2 = DualShardLiveRuntime(
        arm=ARM_CANDIDATE_200,
        agent_path=str(dense),
        shard=1,
        env={ENV_LOOK_DUAL_LIVE: "1"},  # dual gate yes, execute missing
    )
    with pytest.raises(P5T4PhaseLookError, match=ENV_LOOK_EXECUTE):
        runtime2.start()


# ---------------------------------------------------------------------------
# 9. Import boundary: no vLLM / agentic_gov / trainer at module import
# ---------------------------------------------------------------------------


def test_dual_module_import_clean_in_fresh_interpreter() -> None:
    code = (
        "import sys; import phase6.plan030_p5_t4_look_dual; "
        "assert 'phase6.art.train_grpo' not in sys.modules; "
        "assert 'vllm' not in sys.modules; "
        "assert 'agentic_gov' not in sys.modules; "
        "assert 'phase6.plan030_p3_seeded_runtime' not in sys.modules; "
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
# 10. 200 launcher gates
# ---------------------------------------------------------------------------


def _run_bash(args: list[str], env: Mapping[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", *args],
        capture_output=True,
        text=True,
        env=dict(env) if env is not None else None,
        timeout=180,
    )


def test_launcher200_bash_n_syntax() -> None:
    result = _run_bash(["-n", str(LAUNCHER_200)])
    assert result.returncode == 0, result.stderr


def test_launcher200_help_available() -> None:
    result = _run_bash([str(LAUNCHER_200), "--help"])
    assert result.returncode == 0
    assert "Usage: launch_p5_t4_phase_look_200.sh" in result.stdout


def test_launcher200_text_guards() -> None:
    text = LAUNCHER_200.read_text(encoding="utf-8")
    assert "look-step200" in text
    assert "look_step200" in text
    assert "0200" in text
    assert 'LOOK_OUT_DIR="${LOOK_OUT_DIR:-/root/autodl-tmp/agentic-gov-runs/p5-t4/look-step200}"' in text
    assert "train_from_dense_merge" in text
    assert "promote_0100_to_t5" in text
    assert "PLAN030_P5_T4_LOOK_DUAL_LIVE_ENGINES" in text
    assert "dual_worker" in text
    # the 200 launcher must NOT demand the step-100 receipt flag and must NOT
    # require training=false (E2 receipt says training=true for 101-200)
    assert "phase_E1_look_step100" not in text
    assert "requires training=false" not in text


def test_launcher200_no_env_exits_2() -> None:
    minimal_env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": os.environ.get("HOME", "/tmp"),
    }
    result = _run_bash([str(LAUNCHER_200), "--i-have-owner-approval", "--dry-run"], env=minimal_env)
    assert result.returncode == 2
    assert "NOT_AUTHORIZED" in result.stderr + result.stdout


def test_launcher200_dry_run_ready(tmp_path: Path) -> None:
    dense = _dense_dir(tmp_path)
    receipt = tmp_path / "receipt200.json"
    receipt.write_text(json.dumps(_receipt200()), encoding="utf-8")
    receipt_sha = hashlib.sha256(receipt.read_bytes()).hexdigest()
    env = {
        **os.environ,
        ENV_OWNER_APPROVAL: "1",
        ENV_LAUNCH_APPROVAL: "1",
        "OWNER_RECEIPT": str(receipt),
        "OWNER_RECEIPT_SHA256": receipt_sha,
    }
    result = _run_bash(
        [
            str(LAUNCHER_200),
            "--i-have-owner-approval",
            "--dry-run",
            "--arm",
            "0200",
            "--shard",
            "0",
            "--agent-path",
            str(dense),
        ],
        env=env,
    )
    assert result.returncode == 0, result.stderr + result.stdout
    assert "PHASE_LOOK_200_READY" in result.stdout
    assert "dual_worker" in result.stdout
    assert "0 CUDA" in result.stdout


def test_launcher200_execute_fails_closed_without_gates_and_shard(tmp_path: Path) -> None:
    receipt = tmp_path / "receipt200.json"
    receipt.write_text(json.dumps(_receipt200()), encoding="utf-8")
    receipt_sha = hashlib.sha256(receipt.read_bytes()).hexdigest()
    env = {
        **os.environ,
        ENV_OWNER_APPROVAL: "1",
        ENV_LAUNCH_APPROVAL: "1",
        "OWNER_RECEIPT": str(receipt),
        "OWNER_RECEIPT_SHA256": receipt_sha,
    }
    # L3: no execute gate -> NOT_AUTHORIZED exit 2
    result = _run_bash(
        [
            str(LAUNCHER_200),
            "--i-have-owner-approval",
            "--execute",
            "--arm",
            "0200",
            "--shard",
            "0",
            "--agent-path",
            str(tmp_path / "dense"),
        ],
        env=env,
    )
    assert result.returncode == 2
    assert "NOT_AUTHORIZED" in result.stderr + result.stdout


def test_launcher200_l2_rejects_step100_only_receipt(tmp_path: Path) -> None:
    # a step-100-shaped receipt (phase_E1_look_step100=true, no look_step200)
    # must NOT pass the 200 L2 boundary
    step100_receipt = {
        "schema_version": 1,
        "document_type": "ORCHESTRATOR_RECORDED_OWNER_P5_T4_LOOK_GPU_AUTHORIZATION_RECEIPT",
        "decision_recorded_by": "orchestrator",
        "status": "AUTHORIZED_P5_T4_LOOK_STEP100_ONLY",
        "authorization_boundaries": {
            "phase_E1_look_step100": True,
            "t5_holdout": False,
            "E2": False,
            "training": False,
        },
    }
    receipt = tmp_path / "receipt100.json"
    receipt.write_text(json.dumps(step100_receipt), encoding="utf-8")
    receipt_sha = hashlib.sha256(receipt.read_bytes()).hexdigest()
    env = {
        **os.environ,
        ENV_OWNER_APPROVAL: "1",
        ENV_LAUNCH_APPROVAL: "1",
        "OWNER_RECEIPT": str(receipt),
        "OWNER_RECEIPT_SHA256": receipt_sha,
    }
    result = _run_bash(
        [str(LAUNCHER_200), "--i-have-owner-approval", "--dry-run"],
        env=env,
    )
    assert result.returncode == 2
    assert "NOT_AUTHORIZED" in result.stderr + result.stdout
