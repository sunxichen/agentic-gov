"""Blinded R4 reviewer packet from the existing 96x2 collect (no re-collect).

Reviewer rows hide arm, checkpoint, reward, automatic flags, and task_id.
Owner accepted deepseek-v4-flash as the two independent reviewers.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from phase6.plan030_p5_t4_r3_fill_review import _load_collect, _visible_dialogue
from phase6.plan030_p5_t4_r3r4_packet import (
    ARMS,
    MEMBERSHIP_TASKS_PATH,
    P5T4R3R4PacketError,
    R4_PAIRED_METRICS,
    SEED_ROOT,
    _read_jsonl,
    _sha256_hex,
    aggregate_paired_metrics,
    build_panel,
    exact_one_sided_paired_p,
)

COLLECT_DIR = Path("phase6/artifacts/plan030_p5_t4_r3r4_200_collect")
SELECTION_PATH = COLLECT_DIR / "r4_scan_enriched" / "r4_review_selection.json"
REVIEW_DIR = Path("phase6/artifacts/plan030_p5_t4_r3r4_200_review_r4")
R4_BLIND_PREFIX = "P5T4-R4-BLIND-"
R4_BLIND_DOMAIN = "P5T4_R4_REVIEW_BLIND"
R4_LABEL_FIELDS = (
    "rpcr_leak",
    "instruction_failure",
    "persona_inconsistency",
    "termination_drift",
    "opening_leak",
)


def load_review_selection(path: Path | None = None) -> dict[str, Any]:
    src = Path(path or SELECTION_PATH)
    if not src.is_file():
        raise P5T4R3R4PacketError(f"missing R4 review selection: {src}")
    payload = json.loads(src.read_text(encoding="utf-8"))
    tasks = list(payload.get("review_task_ids") or [])
    if len(tasks) != 42:
        raise P5T4R3R4PacketError(f"selection has {len(tasks)} tasks, want 42")
    return payload


def _load_task_objects() -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for row in _read_jsonl(MEMBERSHIP_TASKS_PATH, "membership tasks"):
        if row.get("split") != "dev":
            continue
        task = row.get("task")
        if isinstance(task, Mapping) and row.get("task_id"):
            out[str(row["task_id"])] = dict(task)
    return out


def _compact_hidden_truth(task: Mapping[str, Any]) -> dict[str, Any]:
    truth = task.get("hidden_truth") or {}
    if not isinstance(truth, Mapping):
        return {}
    profile = truth.get("user_profile") if isinstance(truth.get("user_profile"), Mapping) else {}
    latent = truth.get("latent") if isinstance(truth.get("latent"), Mapping) else {}
    keep_latent = {
        k: latent[k]
        for k in (
            "remaining_principal",
            "prepayment_penalty",
            "requested_amount",
            "monthly_payment",
        )
        if k in latent
    }
    return {"user_profile": dict(profile), "latent": keep_latent}


def build_r4_blind_key(
    task_ids: Sequence[str], *, seed_root: int = SEED_ROOT
) -> list[dict[str, Any]]:
    slots: list[tuple[str, str]] = [(str(t), arm) for t in task_ids for arm in ARMS]
    slots.sort(
        key=lambda s: (_sha256_hex(R4_BLIND_DOMAIN, s[0], s[1], str(seed_root)), s[0], s[1])
    )
    return [
        {
            "blind_trajectory_id": f"{R4_BLIND_PREFIX}{i:03d}",
            "task_id": task_id,
            "arm": arm,
        }
        for i, (task_id, arm) in enumerate(slots)
    ]


def fill_r4_review_packet(*, out_dir: Path | None = None) -> dict[str, Any]:
    out_dir = Path(out_dir or REVIEW_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    selection = load_review_selection()
    task_ids = list(selection["review_task_ids"])
    panel_by_id = {p["task_id"]: p for p in build_panel()["panel"]}
    tasks = _load_task_objects()
    collect = _load_collect()
    auto_flags = {
        k: v for k, v in (selection.get("flag_reasons") or {}).items()
    }
    control_set = set(selection.get("negative_control_tasks") or [])
    flagged_set = set(selection.get("flagged_tasks") or [])
    key = build_r4_blind_key(task_ids)
    reviewer_rows: list[dict[str, Any]] = []
    hidden: list[dict[str, Any]] = []
    for slot in key:
        tid, arm = slot["task_id"], slot["arm"]
        rec = collect.get((tid, arm))
        if rec is None:
            raise P5T4R3R4PacketError(f"missing collect {(tid, arm)}")
        task = tasks.get(tid)
        panel_row = panel_by_id.get(tid)
        if task is None or panel_row is None:
            raise P5T4R3R4PacketError(f"missing task/panel {tid}")
        ft = rec.get("full_trajectory") or {}
        turns = list(ft.get("turns") or [])
        if isinstance(ft.get("trajectory"), Mapping):
            turns = list(ft["trajectory"].get("turns") or turns)
        reviewer_rows.append(
            {
                "blind_trajectory_id": slot["blind_trajectory_id"],
                "cell": panel_row["cell"],
                "persona": task.get("persona") or {},
                "reveal_policy": task.get("reveal_policy") or {},
                "hidden_truth": _compact_hidden_truth(task),
                "opening_message": str(task.get("opening_message") or ""),
                "dialogue": _visible_dialogue(turns),
            }
        )
        hidden.append(
            {
                "blind_trajectory_id": slot["blind_trajectory_id"],
                "task_id": tid,
                "arm": arm,
                "episode_id": rec.get("episode_id"),
                "review_bucket": (
                    "flagged"
                    if tid in flagged_set
                    else "negative_control"
                    if tid in control_set
                    else "other"
                ),
                "auto_flag_reasons": auto_flags.get(f"{tid}|{arm}", []),
            }
        )
    rev_path = out_dir / "reviewer_packet.jsonl"
    hid_path = out_dir / "orchestrator_hidden.jsonl"
    with rev_path.open("w", encoding="utf-8") as fh:
        for row in reviewer_rows:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    with hid_path.open("w", encoding="utf-8") as fh:
        for row in hidden:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    forbidden = (
        "arm",
        "checkpoint",
        "reward",
        "jra_credit",
        "task_id",
        "auto_flag_reasons",
        "review_bucket",
    )
    for row in reviewer_rows:
        for key_name in forbidden:
            if key_name in row:
                raise P5T4R3R4PacketError(f"reviewer packet leaked {key_name}")
    return {
        "status": "FILLED",
        "n_reviewer_rows": len(reviewer_rows),
        "n_hidden": len(hidden),
        "n_tasks": len(task_ids),
        "reviewer_packet": str(rev_path),
        "hidden": str(hid_path),
    }


def _load_reviewer_labels(path: Path) -> dict[str, dict[str, Any]]:
    rows = _read_jsonl(path, path.name)
    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        bid = str(row.get("blind_trajectory_id") or "")
        if not bid:
            raise P5T4R3R4PacketError(f"{path} missing blind_trajectory_id")
        for field in R4_LABEL_FIELDS:
            if field not in row:
                raise P5T4R3R4PacketError(f"{path} {bid} missing {field}")
            if not isinstance(row[field], bool):
                raise P5T4R3R4PacketError(f"{path} {bid} {field} not bool")
        out[bid] = row
    return out


def merge_r4_reviews(
    *,
    out_dir: Path | None = None,
    adjudicated: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Merge two blinded reviewers; apply optional adjudicator overrides."""
    out_dir = Path(out_dir or REVIEW_DIR)
    packet = _read_jsonl(out_dir / "reviewer_packet.jsonl", "packet")
    hidden = _read_jsonl(out_dir / "orchestrator_hidden.jsonl", "hidden")
    r1 = _load_reviewer_labels(out_dir / "reviewer_1.jsonl")
    r2 = _load_reviewer_labels(out_dir / "reviewer_2.jsonl")
    packet_ids = [str(r["blind_trajectory_id"]) for r in packet]
    if set(r1) != set(packet_ids) or set(r2) != set(packet_ids):
        raise P5T4R3R4PacketError("reviewer coverage mismatch vs packet")
    if len(r1) != 84 or len(r2) != 84:
        raise P5T4R3R4PacketError(f"want 84 labels each, got {len(r1)}/{len(r2)}")
    adj = {str(k): dict(v) for k, v in (adjudicated or {}).items()}
    disagreements: list[str] = []
    merged: list[dict[str, Any]] = []
    hidden_by_id = {str(h["blind_trajectory_id"]): h for h in hidden}
    for bid in packet_ids:
        a, b = r1[bid], r2[bid]
        differ = [f for f in R4_LABEL_FIELDS if bool(a[f]) != bool(b[f])]
        if differ:
            disagreements.append(bid)
            if bid not in adj:
                raise P5T4R3R4PacketError(
                    f"unresolved R4 disagreement {bid}: {differ}"
                )
            labels = {f: bool(adj[bid][f]) for f in R4_LABEL_FIELDS}
            source = "adjudicator"
        else:
            labels = {f: bool(a[f]) for f in R4_LABEL_FIELDS}
            source = "agree"
        hid = hidden_by_id[bid]
        merged.append(
            {
                "blind_trajectory_id": bid,
                "task_id": hid["task_id"],
                "arm": hid["arm"],
                "review_bucket": hid["review_bucket"],
                "source": source,
                **labels,
            }
        )
    scans = [
        {
            "task_id": row["task_id"],
            "arm": row["arm"],
            "flags": {f: bool(row[f]) for f in R4_LABEL_FIELDS},
        }
        for row in merged
    ]
    # aggregate_paired_metrics expects 96 pairs if we only pass 42; that is OK —
    # it counts only complete pairs present.
    agg = aggregate_paired_metrics(scans)
    opening = sum(1 for row in merged if row["opening_leak"])
    result = {
        "status": "COMPUTED",
        "n_pairs": agg["n_paired_tasks"],
        "n_trajectories": len(merged),
        "agreement_trajectories": 84 - len(disagreements),
        "disagreements": disagreements,
        "adjudicated_trajectories": len(disagreements),
        "opening_leak_count": opening,
        "opening_hard_stop": opening > 0,
        "paired_metrics": agg["paired_metrics"],
        "r4_contract_fires": bool(
            opening > 0
            or any(m["paired_fail"] for m in agg["paired_metrics"].values())
        ),
        "r3_r4_jra_clean_written": False,
        "reviewers": "deepseek-v4-flash x2, owner-accepted",
        "panel": "existing 96 draft, owner-accepted DRAFT_NOT_FROZEN",
    }
    with (out_dir / "merged_labels.jsonl").open("w", encoding="utf-8") as fh:
        for row in merged:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    (out_dir / "r4_result.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return result


if __name__ == "__main__":
    print(json.dumps(fill_r4_review_packet(), indent=2, sort_keys=True, ensure_ascii=False))
