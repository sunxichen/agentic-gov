"""CPU-only unit tests for the P5-T4 train driver (schedule consumer, step commit, resume)."""

from __future__ import annotations

import json
from itertools import pairwise
from pathlib import Path
from typing import Any

import phase6.plan030_p5_t4_contract as contract
import phase6.plan030_p5_t4_packet as packet
import phase6.plan030_p5_t4_schedule as schedule
import phase6.plan030_p5_t4_train_driver as driver
import pytest

REPO = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# LR absolute step
# ---------------------------------------------------------------------------


def test_lr_for_step_endpoints_and_monotone() -> None:
    assert driver.lr_for_step(1) == pytest.approx(contract.LR_START)
    assert driver.lr_for_step(500) == pytest.approx(contract.LR_END)
    values = [driver.lr_for_step(s) for s in range(1, contract.BASE_STEPS + 1)]
    assert all(contract.LR_END <= v <= contract.LR_START for v in values)
    assert all(a > b for a, b in pairwise(values))
    # midpoint is strictly inside the interval
    assert contract.LR_END < driver.lr_for_step(250) < contract.LR_START


def test_lr_for_step_rejects_out_of_range() -> None:
    for bad in (0, 501, -3, 1.5, "500", True):
        with pytest.raises(driver.P5T4TrainDriverError):
            driver.lr_for_step(bad)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Schedule consumer
# ---------------------------------------------------------------------------


def test_groups_for_step_returns_frozen_8_slot_rows() -> None:
    rows = driver.groups_for_step(1)
    assert len(rows) == contract.GROUPS_PER_STEP == 8
    roles = {str(r["role"]) for r in rows}
    assert roles == {"rare_action_core", "finish_anchor", "breadth_bridge"}
    assert sum(1 for r in rows if r["role"] == "rare_action_core") == 4
    assert sum(1 for r in rows if r["role"] == "finish_anchor") == 2
    assert sum(1 for r in rows if r["role"] == "breadth_bridge") == 2
    assert {r["expected_terminal_action"] for r in rows} == {
        "Escalate",
        "Finish",
        "FinishWithRefusal",
    }
    assert len({r["task_type"] for r in rows}) == 4
    assert len({r["task_id"] for r in rows}) == 8
    assert sorted(int(r["slot"]) for r in rows) == [0, 1, 2, 3, 4, 5, 6, 7]
    assert all(r["step"] == 1 for r in rows)


def test_groups_for_step_500_and_step_boundaries() -> None:
    rows500 = driver.groups_for_step(500)
    assert len(rows500) == 8
    assert all(r["step"] == 500 for r in rows500)
    for bad in (0, 501):
        with pytest.raises(driver.P5T4TrainDriverError):
            driver.groups_for_step(bad)


def test_schedule_consumer_detects_sha_drift(tmp_path: Path) -> None:
    out = tmp_path / "sched"
    ev = tmp_path / "ev"
    sched = schedule.build_schedule(steps=8, seed_root=3)
    schedule.write_schedule(sched, out_dir=out, evidence_dir=ev)
    assert len(driver.groups_for_step(1, schedule_dir=out)) == 8
    jsonl = out / "schedule_groups.jsonl"
    lines = jsonl.read_text(encoding="utf-8").splitlines()
    assert '"slot": 0' in lines[0]
    lines[0] = lines[0].replace('"slot": 0', '"slot": 9', 1)
    jsonl.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(driver.P5T4TrainDriverError, match="sha mismatch"):
        driver.groups_for_step(1, schedule_dir=out)


def test_iter_schedule_groups_yields_frozen_rows() -> None:
    yielded = list(driver.iter_schedule_groups(2))
    assert len(yielded) == 8
    assert all(r["step"] == 2 for r in yielded)


# ---------------------------------------------------------------------------
# Gradient isolation
# ---------------------------------------------------------------------------


def test_gradient_admission_accepts_schedule_train_ids() -> None:
    rows = driver.groups_for_step(1)
    result = driver.admit_gradient_task_ids([str(r["task_id"]) for r in rows])
    assert result["status"] == "ADMITTED_TRAIN_GRADIENT"
    assert result["admitted_count"] == 8


def test_gradient_admission_rejects_dev_holdout_unknown(tmp_path: Path) -> None:
    tasks = tmp_path / "tasks.jsonl"
    rows = [
        {"task_id": "t_train_1", "split": "train", "may_enter_gradient": True},
        {"task_id": "t_train_2", "split": "train", "may_enter_gradient": True},
        {"task_id": "t_dev_1", "split": "dev", "may_enter_gradient": True},
        {"task_id": "t_holdout_1", "split": "holdout", "may_enter_gradient": False},
    ]
    tasks.write_text(
        "\n".join(json.dumps(r, sort_keys=True) for r in rows) + "\n",
        encoding="utf-8",
    )
    sha = contract.file_sha256(tasks)

    ok = driver.admit_gradient_task_ids(
        ["t_train_1", "t_train_2"], tasks_path=tasks, expected_sha=sha
    )
    assert ok["status"] == "ADMITTED_TRAIN_GRADIENT"

    with pytest.raises(driver.P5T4TrainDriverError, match=r"dev=\['t_dev_1'\]"):
        driver.admit_gradient_task_ids(
            ["t_dev_1"], tasks_path=tasks, expected_sha=sha
        )
    with pytest.raises(driver.P5T4TrainDriverError, match=r"holdout=\['t_holdout_1'\]"):
        driver.admit_gradient_task_ids(
            ["t_holdout_1"], tasks_path=tasks, expected_sha=sha
        )
    with pytest.raises(driver.P5T4TrainDriverError, match=r"unknown=\['nope'\]"):
        driver.admit_gradient_task_ids(["nope"], tasks_path=tasks, expected_sha=sha)


def test_full_schedule_isolation_proof_zero_dev_holdout() -> None:
    proof = driver.schedule_gradient_isolation_proof()
    assert proof["status"] == "PASS_GRADIENT_ISOLATION"
    assert proof["total_groups"] == 4000
    # The schedule is a curriculum, not a uniform epoch: it may reference a
    # subset of the 1800 train tasks, but every referenced id is a train member.
    assert 0 < proof["unique_task_ids"] <= contract.TRAIN_COUNT
    assert proof["dev_or_holdout_ids_in_schedule"] == 0


# ---------------------------------------------------------------------------
# Step commit protocol
# ---------------------------------------------------------------------------


def _commit_one(run_root: Path, step: int, attempt_ids: list[str]) -> dict[str, Any]:
    begin = driver.begin_step(run_root, step=step, attempt_ids=attempt_ids)
    commit = driver.commit_step(
        run_root,
        step=step,
        begin_record=begin,
        kept_group_slots=[0, 1, 2, 3, 4, 5, 6],
        within_group_variances=[0.5] * 8,
        optimizer_summary={"status": "success", "grad_norm": 1.0},
        checkpoint={
            "label": f"ckpt_{step:03d}",
            "path": f"/root/autodl-tmp/checkpoints/p5-t4/ckpt_{step:03d}",
            "tree_sha256": "a" * 64,
        },
        step_metrics={"loss": 0.01, "kl_policy_ref": 0.0001},
    )
    return commit


def test_begin_commit_roundtrip_and_last_fully_audited(tmp_path: Path) -> None:
    root = tmp_path / "run"
    _commit_one(root, 1, [f"s1-a{i}" for i in range(8)])
    assert driver.last_fully_audited_step(root) == 1
    ledger = root / driver.LEDGER_DIRNAME
    assert driver._count_lines(ledger / driver.EXPOSURE_LEDGER_FILENAME) == 1
    assert not list(ledger.glob(".*.tmp"))
    _commit_one(root, 2, [f"s2-a{i}" for i in range(8)])
    assert driver.last_fully_audited_step(root) == 2
    record = json.loads((ledger / driver.STEP_COMMIT_FILENAME).read_text(encoding="utf-8"))
    assert record["step"] == 2
    assert len(record["exposure_ledger_sha256"]) == 64
    assert driver._count_lines(ledger / driver.EXPOSURE_LEDGER_FILENAME) == 2


def test_begin_refuses_rebegin(tmp_path: Path) -> None:
    root = tmp_path / "run"
    _commit_one(root, 1, [f"a{i}" for i in range(8)])
    with pytest.raises(driver.P5T4TrainDriverError, match="already begun"):
        driver.begin_step(root, step=1, attempt_ids=[f"b{i}" for i in range(8)])


def test_commit_requires_begin_optimizer_and_checkpoint_hash(tmp_path: Path) -> None:
    root = tmp_path / "run"
    begin = driver.begin_step(root, step=1, attempt_ids=[f"a{i}" for i in range(8)])
    ledger = root / driver.LEDGER_DIRNAME

    with pytest.raises(driver.P5T4TrainDriverError, match="no begin marker"):
        driver.commit_step(
            tmp_path / "other",
            step=1,
            begin_record=begin,
            kept_group_slots=[0],
            within_group_variances=[0.1] * 8,
            optimizer_summary={"status": "success"},
            checkpoint={"label": "x", "tree_sha256": "a" * 64},
            step_metrics={},
        )
    with pytest.raises(driver.P5T4TrainDriverError, match=r"optimizer_summary\.status"):
        driver.commit_step(
            root,
            step=1,
            begin_record=begin,
            kept_group_slots=[0],
            within_group_variances=[0.1] * 8,
            optimizer_summary={"status": "pending"},
            checkpoint={"label": "x", "tree_sha256": "a" * 64},
            step_metrics={},
        )
    with pytest.raises(driver.P5T4TrainDriverError, match="checkpoint hash binding"):
        driver.commit_step(
            root,
            step=1,
            begin_record=begin,
            kept_group_slots=[0],
            within_group_variances=[0.1] * 8,
            optimizer_summary={"status": "success"},
            checkpoint={"label": "x", "tree_sha256": "not-a-hash"},
            step_metrics={},
        )
    assert not (ledger / driver.STEP_COMMIT_FILENAME).is_file()
    assert not list(ledger.glob(".*.tmp"))


def test_ambiguous_optimizer_state_refuses_auto_resume(tmp_path: Path) -> None:
    root = tmp_path / "run"
    _commit_one(root, 1, [f"a{i}" for i in range(8)])
    # Step 2 begun but never committed -> ambiguous (optimizer may have claimed success).
    driver.begin_step(root, step=2, attempt_ids=[f"b{i}" for i in range(8)])
    assert driver.last_fully_audited_step(root) == 1
    assert driver.ambiguous_uncommitted_steps(root) == [2]
    with pytest.raises(driver.P5T4TrainDriverError, match="ambiguous optimizer state"):
        driver.resume_preflight(run_root=root)


def test_noncontiguous_commit_refused(tmp_path: Path) -> None:
    root = tmp_path / "run"
    _commit_one(root, 1, [f"a{i}" for i in range(8)])
    with pytest.raises(driver.P5T4TrainDriverError, match="non-contiguous"):
        _commit_one(root, 3, [f"c{i}" for i in range(8)])


# ---------------------------------------------------------------------------
# Resume preflight
# ---------------------------------------------------------------------------


def test_resume_preflight_empty_run_root_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(driver.P5T4TrainDriverError, match="empty run root"):
        driver.resume_preflight(run_root=tmp_path / "does_not_exist")


def test_resume_preflight_weights_only_refused(tmp_path: Path) -> None:
    root = tmp_path / "run"
    (root / "checkpoint").mkdir(parents=True)
    (root / "checkpoint" / "model.bin").write_text("fake weights", encoding="utf-8")
    with pytest.raises(driver.P5T4TrainDriverError, match="weights-only resume"):
        driver.resume_preflight(run_root=root)


def test_resume_preflight_broken_commit_chain_fails_closed(tmp_path: Path) -> None:
    root = tmp_path / "run"
    _commit_one(root, 1, [f"a{i}" for i in range(8)])
    ledger = root / driver.LEDGER_DIRNAME
    # Forge an out-of-sequence append: step 3 with no step-2 commit.
    forged = {
        "schema_version": driver.SCHEMA_VERSION,
        "event": "step_commit",
        "step": 3,
        "task_ids": [],
        "attempt_ids": [],
    }
    with (ledger / driver.EXPOSURE_LEDGER_FILENAME).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(forged, sort_keys=True) + "\n")
    with pytest.raises(driver.P5T4TrainDriverError, match="RESUME_PREFLIGHT_REFUSED"):
        driver.resume_preflight(run_root=root)


def test_resume_preflight_pass_with_binding_and_contiguous_chain(tmp_path: Path) -> None:
    root = tmp_path / "run"
    for step in (1, 2, 3):
        _commit_one(root, step, [f"s{step}-a{i}" for i in range(8)])
    binding = {
        "receipt_sha256": packet.verify_packet()["self_sha256"],
        "run_root": str(root.resolve()),
    }
    (root / driver.RUN_ROOT_BINDING_FILENAME).write_text(
        json.dumps(binding, sort_keys=True) + "\n", encoding="utf-8"
    )
    report = driver.resume_preflight(run_root=root)
    assert report["status"] == "RESUME_PREFLIGHT_PASS"
    assert report["last_fully_audited_step"] == 3
    assert report["next_step"] == 4
    assert report["lr_next_step"] == pytest.approx(driver.lr_for_step(4))
    assert report["execution_authorized"] is False


def test_resume_preflight_refuses_missing_binding(tmp_path: Path) -> None:
    root = tmp_path / "run"
    _commit_one(root, 1, [f"a{i}" for i in range(8)])
    with pytest.raises(driver.P5T4TrainDriverError, match=r"run_root_binding\.json missing"):
        driver.resume_preflight(run_root=root)


# ---------------------------------------------------------------------------
# Dry-plan + consumer reports
# ---------------------------------------------------------------------------


def test_dry_plan_step_1_and_500_roles_and_lr() -> None:
    for step in (1, 500):
        plan = driver.dry_plan_step(step)
        assert plan["status"] == "DRY_PLAN_STEP_OK"
        assert plan["role_counts"] == {
            "rare_action_core": 4,
            "finish_anchor": 2,
            "breadth_bridge": 2,
        }
        assert len(plan["groups"]) == 8
        assert plan["lr"] == pytest.approx(driver.lr_for_step(step))
        assert plan["execution_authorized"] is False


def test_verify_schedule_consumer_against_frozen_artifacts() -> None:
    report = driver.verify_schedule_consumer()
    assert report["status"] == "PASS_VERIFY_SCHEDULE"
    assert report["packet_self_sha256"] == packet.verify_packet()["self_sha256"]
    assert report["steps"] == 500
    assert report["total_groups"] == 4000
    assert report["adjudicator_on"] is True
    assert report["gradient_isolation"]["dev_or_holdout_ids_in_schedule"] == 0
    assert report["execution_authorized"] is False
