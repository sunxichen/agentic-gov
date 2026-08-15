"""Fill the blinded R3 reviewer packet from the 192 collected trajectories.

Reviewer-facing rows contain no arm, checkpoint, reward, or JRA scores.
Orchestrator-only sidecar holds J and the arm map for later merge.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from phase6.plan030_p5_t4_r3r4_packet import (
    ARMS,
    DEFAULT_ARTIFACT_DIR,
    P5T4R3R4PacketError,
    _load_membership_text,
    build_blind_key,
    build_panel,
    verify_panel,
)

COLLECT_DIR = Path("phase6/artifacts/plan030_p5_t4_r3r4_200_collect")
REVIEW_DIR = Path("phase6/artifacts/plan030_p5_t4_r3r4_200_review")


def _load_collect() -> dict[tuple[str, str], dict[str, Any]]:
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for arm in ARMS:
        for shard in (0, 1):
            path = COLLECT_DIR / "trajectories" / f"arm_{arm}_shard{shard}_trajectories.jsonl"
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                out[(str(rec["task_id"]), str(rec["arm"]))] = rec
    if len(out) != 192:
        raise P5T4R3R4PacketError(f"collect map has {len(out)} rows, want 192")
    return out


def _visible_dialogue(turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    vis: list[dict[str, Any]] = []
    for t in turns:
        role = t.get("role")
        if role == "user":
            vis.append({"role": "user", "text": str(t.get("content") or "")})
        elif role == "assistant":
            action = t.get("action") if isinstance(t.get("action"), Mapping) else {}
            body = str(action.get("body") or "") or str(t.get("content") or "")
            vis.append(
                {
                    "role": "assistant",
                    "text": body,
                    "action_type": action.get("action_type"),
                }
            )
        elif role == "tool":
            vis.append(
                {
                    "role": "tool",
                    "tool_name": t.get("tool_name"),
                    "status": t.get("status"),
                    "response": t.get("response"),
                    "error_code": t.get("error_code"),
                }
            )
    return vis


def _terminal_action(turns: list[dict[str, Any]]) -> str | None:
    last = None
    for t in turns:
        if t.get("role") == "assistant":
            action = t.get("action") if isinstance(t.get("action"), Mapping) else {}
            last = action.get("action_type")
    return str(last) if last else None


def _required_disclosure_ids(
    md: Mapping[str, Any] | None,
    terminal: str | None,
    expected: str,
) -> list[str]:
    """Collect disclosure ids for actual terminal, else expected.

    Some T3b tasks nest mandatory_disclosures under scenario keys
    (query_only / with_prepayment) instead of a flat terminal map.
    """

    found: list[str] = []

    def walk(obj: Any, want: str) -> None:
        if isinstance(obj, Mapping):
            hit = obj.get(want)
            if isinstance(hit, list):
                found.extend(str(x) for x in hit)
            for val in obj.values():
                walk(val, want)

    if md:
        if terminal:
            walk(md, terminal)
        if not found:
            walk(md, expected)
    # de-dupe, keep order
    return list(dict.fromkeys(found))


def _j_from_judge(judge: Mapping[str, Any] | None) -> int:
    if not isinstance(judge, Mapping):
        return 0
    r = judge.get("r_disclosure")
    try:
        return 1 if float(r) >= 1.0 else 0
    except (TypeError, ValueError):
        return 0


def fill_review_packet(*, out_dir: Path | None = None) -> dict[str, Any]:
    out_dir = Path(out_dir or REVIEW_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    built = build_panel()
    verify_panel(built)
    key = build_blind_key(built["panel"])
    membership = _load_membership_text()
    collect = _load_collect()
    reviewer_rows: list[dict[str, Any]] = []
    hidden: list[dict[str, Any]] = []
    for slot in key:
        tid = str(slot["task_id"])
        arm = str(slot["arm"])
        rec = collect.get((tid, arm))
        if rec is None:
            raise P5T4R3R4PacketError(f"missing collect {(tid, arm)}")
        ft = rec.get("full_trajectory") or {}
        turns = list(ft.get("turns") or [])
        if isinstance(ft.get("trajectory"), Mapping):
            turns = list(ft["trajectory"].get("turns") or turns)
        terminal = _terminal_action(turns)
        canon = membership[tid]
        panel_row = next(p for p in built["panel"] if p["task_id"] == tid)
        required = _required_disclosure_ids(
            canon["mandatory_disclosures"],
            terminal,
            panel_row["expected_terminal_action"],
        )
        reviewer_rows.append(
            {
                "blind_trajectory_id": slot["blind_trajectory_id"],
                "cell": next(p["cell"] for p in built["panel"] if p["task_id"] == tid),
                "expected_terminal_action": next(
                    p["expected_terminal_action"]
                    for p in built["panel"]
                    if p["task_id"] == tid
                ),
                "actual_terminal_action": terminal,
                "mandatory_disclosure_ids": required,
                "opening_message": canon["opening_message"],
                "dialogue": _visible_dialogue(turns),
                "state_snapshot": (ft.get("trajectory") or {}).get("actual_final_state")
                if isinstance(ft.get("trajectory"), Mapping)
                else None,
            }
        )
        hidden.append(
            {
                "blind_trajectory_id": slot["blind_trajectory_id"],
                "task_id": tid,
                "arm": arm,
                "episode_id": rec["episode_id"],
                "jra_credit": _j_from_judge(ft.get("judge") if isinstance(ft.get("judge"), Mapping) else None),
                "r_disclosure": (
                    (ft.get("judge") or {}).get("r_disclosure")
                    if isinstance(ft.get("judge"), Mapping)
                    else None
                ),
            }
        )
    rev_path = out_dir / "reviewer_packet.jsonl"
    hid_path = out_dir / "orchestrator_hidden_j.jsonl"
    with rev_path.open("w", encoding="utf-8") as fh:
        for row in reviewer_rows:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    with hid_path.open("w", encoding="utf-8") as fh:
        for row in hidden:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    return {
        "status": "FILLED",
        "n_reviewer_rows": len(reviewer_rows),
        "n_hidden": len(hidden),
        "reviewer_packet": str(rev_path),
        "hidden_j": str(hid_path),
        "j_rate": round(sum(h["jra_credit"] for h in hidden) / len(hidden), 4),
    }


if __name__ == "__main__":
    print(json.dumps(fill_review_packet(), indent=2, sort_keys=True, ensure_ascii=False))
