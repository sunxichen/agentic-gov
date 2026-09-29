"""P5_T3B_W11_PURFIX closure: replace the 70 pur×Esc L1 membership rows.

Reads the D-bulk membership ``tasks.jsonl``, rebuilds the 70 pur×Esc L1
train/dev/holdout tasks from the new (frozen) census plans + the W11 live
realizations, and replaces exactly those 70 rows in place. Every other row
is preserved byte-for-byte. Fail-closed: any count/shape mismatch aborts
without writing.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO, REPO / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import phase6.plan030_p5_t3b_live as live  # noqa: E402

CELL = "withdrawal_for_purchase×Escalate"
MEMBERS_PATH = REPO / "phase6/data/plan030_p5_t3b_members_v1/tasks.jsonl"
PLANS_PATH = REPO / "phase6/data/plan030_p5_t3b_opening_design_v1/plans.jsonl"
RUNS = REPO / "phase6/artifacts/plan030_p5_t3b_live_d_evidence/runs"
STAGES = ("stage_w11_purfix", "stage_w11_purfix_topup", "stage_w11_purfix_topup3")

# Top-level key order used by the D-bulk membership writer (observed from the
# committed tasks.jsonl rows).
_MEMBER_KEYS = (
    "schema_version",
    "row_kind",
    "task_id",
    "cell",
    "task_type",
    "expected_terminal_action",
    "difficulty_level",
    "family_id",
    "skeleton_id",
    "lexical_pack_id",
    "split",
    "may_enter_gradient",
    "task",
    "trigger",
)


def _load_accepted() -> dict[str, dict]:
    accepted: dict[str, dict] = {}
    for stage in STAGES:
        path = RUNS / stage / "accepted.jsonl"
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            # reserves never enter membership; a main's latest accepted row wins
            if row.get("split") not in ("train", "dev", "holdout"):
                continue
            accepted[row["plan_id"]] = row
    return accepted


def _plan_id_of_task_id(task_id: str) -> str:
    parts = task_id.split("_")
    # p5t3b_pur_esc_L1_t_000_00 -> plan_pur_esc_L1_t_000
    assert parts[0] == "p5t3b", task_id
    return "plan_" + "_".join(parts[1:-1])


def _replacement(plan_id: str, accepted: dict[str, dict], plan_rows: dict[str, object]) -> dict:
    accepted_row = accepted[plan_id]
    prow = plan_rows[plan_id]
    if prow.plan.trigger != "frozen":
        raise SystemExit(f"FAIL_CLOSED: {plan_id} trigger {prow.plan.trigger} != frozen")
    base, _persona, third_party_id, _real_user = live._rebuild_base(prow)
    task = live._apply_realization(
        base,
        plan=prow.plan,
        opening_text=accepted_row["opening_text"],
        third_party_id=third_party_id,
    )
    new_row = {
        "schema_version": 1,
        "row_kind": "t3b_member",
        "task_id": prow.task_id,
        "cell": prow.plan.cell_key,
        "task_type": prow.plan.task_type,
        "expected_terminal_action": prow.plan.terminal,
        "difficulty_level": prow.plan.level,
        "family_id": prow.plan.family_id,
        "skeleton_id": prow.plan.skeleton_id,
        "lexical_pack_id": prow.plan.lexical_pack_id,
        "split": prow.plan.split,
        "may_enter_gradient": prow.plan.split != "holdout",
        "task": task.model_dump(mode="json"),
        "trigger": prow.plan.trigger,
    }
    if list(new_row) != list(_MEMBER_KEYS):
        raise SystemExit(f"FAIL_CLOSED: member key order drift for {plan_id}")
    return new_row


def main() -> int:
    lines = MEMBERS_PATH.read_text(encoding="utf-8").splitlines()
    old_rows = [json.loads(line) for line in lines]
    if len(old_rows) != 3100:
        raise SystemExit(f"FAIL_CLOSED: members rows {len(old_rows)} != 3100")

    old_pur_l1 = [
        (index, row)
        for index, row in enumerate(old_rows)
        if row.get("cell") == CELL
        and row.get("difficulty_level") == "L1"
        and row.get("split") in ("train", "dev", "holdout")
    ]
    if len(old_pur_l1) != 70:
        raise SystemExit(f"FAIL_CLOSED: old pur×Esc L1 membership rows {len(old_pur_l1)} != 70")
    old_counts = Counter(row["split"] for _, row in old_pur_l1)
    if old_counts != Counter({"train": 45, "dev": 8, "holdout": 17}):
        raise SystemExit(f"FAIL_CLOSED: old pur×Esc L1 split mix {old_counts}")

    accepted = _load_accepted()
    plan_rows = {row.plan.plan_id: row for row in live.load_plan_rows(PLANS_PATH)}

    replacements: dict[str, dict] = {}  # old task_id -> new row
    mapping: list[tuple[str, str]] = []
    for _index, old_row in old_pur_l1:
        old_tid = old_row["task_id"]
        plan_id = _plan_id_of_task_id(old_tid)
        if plan_id not in accepted:
            raise SystemExit(f"FAIL_CLOSED: no accepted realization for {plan_id} (from {old_tid})")
        new_row = _replacement(plan_id, accepted, plan_rows)
        replacements[old_tid] = new_row
        mapping.append((old_tid, new_row["task_id"]))

    if len(replacements) != 70:
        raise SystemExit(f"FAIL_CLOSED: rebuilt {len(replacements)} != 70")
    new_counts = Counter(row["split"] for row in replacements.values())
    if new_counts != Counter({"train": 45, "dev": 8, "holdout": 17}):
        raise SystemExit(f"FAIL_CLOSED: new pur×Esc L1 split mix {new_counts}")

    out_lines = list(lines)
    for index, old_row in old_pur_l1:
        out_lines[index] = json.dumps(replacements[old_row["task_id"]], ensure_ascii=False)

    # byte-identity check: only the 70 pur×Esc L1 line positions may differ
    changed_positions = [
        i for i, (before, after) in enumerate(zip(lines, out_lines, strict=True)) if before != after
    ]
    expected_positions = sorted(i for i, _ in old_pur_l1)
    if changed_positions != expected_positions:
        raise SystemExit(
            f"FAIL_CLOSED: {len(changed_positions)} changed lines != 70 pur×Esc L1 positions"
        )

    out_rows = [json.loads(line) for line in out_lines]
    if len(out_rows) != 3100:
        raise SystemExit("FAIL_CLOSED: post-write row count != 3100")
    pur_l1_new = [
        row
        for row in out_rows
        if row.get("cell") == CELL and row.get("difficulty_level") == "L1"
    ]
    trigger_mix = Counter(row["trigger"] for row in pur_l1_new)
    if trigger_mix != Counter({"frozen": 70}):
        raise SystemExit(f"FAIL_CLOSED: pur×Esc L1 triggers {trigger_mix}")

    MEMBERS_PATH.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    print(f"CLOSURE_WRITTEN replaced=70 total={len(out_rows)} "
          f"pur_esc_L1_trigger_mix={dict(trigger_mix)}")
    print("old->new task_id mapping:")
    for old_tid, new_tid in sorted(mapping):
        marker = "" if old_tid == new_tid else f"  ({old_tid} -> {new_tid})"
        print(f"  {new_tid}{marker}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
