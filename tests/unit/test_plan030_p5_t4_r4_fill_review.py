"""CPU tests for the R4 blinded review packet and merge."""

from __future__ import annotations

import json
from pathlib import Path

import phase6.plan030_p5_t4_r4_fill_review as r4rev


def test_r4_blind_key_is_84_paired_and_stable() -> None:
    tasks = [f"t{i:02d}" for i in range(42)]
    a = r4rev.build_r4_blind_key(tasks)
    b = r4rev.build_r4_blind_key(tasks)
    assert a == b
    assert len(a) == 84
    assert len({row["blind_trajectory_id"] for row in a}) == 84
    by_task: dict[str, set[str]] = {}
    for row in a:
        by_task.setdefault(row["task_id"], set()).add(row["arm"])
    assert len(by_task) == 42
    assert all(arms == {"ckpt720", "0200"} for arms in by_task.values())
    assert a[0]["blind_trajectory_id"] == "P5T4-R4-BLIND-000"
    assert a[-1]["blind_trajectory_id"] == "P5T4-R4-BLIND-083"


def test_fill_r4_review_packet_hides_arm_and_flags(tmp_path: Path) -> None:
    result = r4rev.fill_r4_review_packet(out_dir=tmp_path)
    assert result["n_reviewer_rows"] == 84
    assert result["n_tasks"] == 42
    rows = [
        json.loads(line)
        for line in (tmp_path / "reviewer_packet.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    hidden = [
        json.loads(line)
        for line in (tmp_path / "orchestrator_hidden.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 84
    assert len(hidden) == 84
    leaked = ("arm", "checkpoint", "reward", "jra_credit", "task_id", "auto_flag_reasons")
    for row in rows:
        assert all(k not in row for k in leaked)
        assert row["dialogue"]
        assert "persona" in row
        assert "reveal_policy" in row
        assert "hidden_truth" in row
    assert {h["arm"] for h in hidden} == {"ckpt720", "0200"}


def test_merge_r4_reviews_computes_paired_metrics(tmp_path: Path) -> None:
    r4rev.fill_r4_review_packet(out_dir=tmp_path)
    packet = [
        json.loads(line)
        for line in (tmp_path / "reviewer_packet.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    hidden = [
        json.loads(line)
        for line in (tmp_path / "orchestrator_hidden.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    hid = {h["blind_trajectory_id"]: h for h in hidden}

    def labels(rpcr: bool = False) -> dict:
        return {
            "rpcr_leak": rpcr,
            "instruction_failure": False,
            "persona_inconsistency": False,
            "termination_drift": False,
            "opening_leak": False,
        }

    r1 = []
    r2 = []
    for row in packet:
        bid = row["blind_trajectory_id"]
        # one disagreement on first id
        rec = {"blind_trajectory_id": bid, **labels()}
        r1.append(rec)
        r2.append(dict(rec))
    disagree_id = packet[0]["blind_trajectory_id"]
    r2[0]["rpcr_leak"] = True
    (tmp_path / "reviewer_1.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in r1), encoding="utf-8"
    )
    (tmp_path / "reviewer_2.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in r2), encoding="utf-8"
    )
    merged = r4rev.merge_r4_reviews(
        out_dir=tmp_path,
        adjudicated={disagree_id: labels(rpcr=False)},
    )
    assert merged["n_trajectories"] == 84
    assert merged["n_pairs"] == 42
    assert merged["agreement_trajectories"] == 83
    assert merged["opening_hard_stop"] is False
    assert merged["r4_contract_fires"] is False
    assert merged["paired_metrics"]["rpcr_leak"]["paired_fail"] is False
    unused = hid  # silence lint if hid unused in some checkers
    del unused
