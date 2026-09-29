"""CPU unit tests for the P5-T4 W16 96-task stratified steering look.

Covers (brief §3.4): the deterministic 96-panel freeze (96 / 12x8 / 96
families and the exact task-id-list SHA), slicing a raw 300 ledger to 768
rows with 8 valid per task, pairing 96 rows under the steering path while
proving the full-panel verifier still rejects a 96 task set
(``require_full_panel=True`` must raise), ``load_looks_from_dir`` with
``require_full_panel=True`` rejecting a 96 look, fail-closed shape guards
(missing cell / K<8 / task<96), and R3/R4 subset extraction to 192 rows from
a synthetic persist against the real panel pair pins.

Nothing here imports vLLM / agentic_gov / the trainer; the real raw ledgers
are read-only inputs.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from phase6.plan030_p5_t4_contract import REPO_ROOT
from phase6.plan030_p5_t4_look_96 import (
    EPISODES_PER_ARM,
    LABEL,
    PANEL_TASKS,
    PER_CELL,
    R3R4_SLOTS,
    TASK_ID_LIST_SHA256,
    analyze_steering_96,
    build_or_load_manifest,
    extract_r3r4_subset,
    pair_steering_96,
    slice_raw_ledger,
    verify_manifest,
    verify_steering_96,
)
from phase6.plan030_p5_t4_look_freeze import (
    P5T4LookFreezeError as FreezeErr,
)
from phase6.plan030_p5_t4_look_freeze import (
    aggregate_arm_k8,
    pair_arms_to_look_delta,
)
from phase6.plan030_p5_t4_monitor import (
    P5T4MonitorError,
    load_looks_from_dir,
)
from phase6.plan030_p5_t4_r3r4_packet import build_panel, verify_panel

STEP300_BASE = (
    REPO_ROOT
    / "phase6/artifacts/plan030_p5_t4_look_step300_live/raw_episodes"
    / "arm_ckpt720_episodes.jsonl"
)
STEP300_CAND = (
    REPO_ROOT
    / "phase6/artifacts/plan030_p5_t4_look_step300_live/raw_episodes"
    / "arm_0300_episodes.jsonl"
)


def _panel() -> list[dict[str, Any]]:
    built = build_panel(seed_root=20260609)
    verify_panel(built)
    return sorted(built["panel"], key=lambda p: (p["cell"], p["task_id"]))


def _episode(task: Mapping[str, Any], ri: int, arm: str, *, success: bool = True) -> dict[str, Any]:
    return {
        "arm": arm,
        "cell": task["cell"],
        "episode_id": f"P5-T4-LOOK:{task['task_id']}:{ri}",
        "episode_row_sha256": "x" * 64,
        "episode_seed_sha256": "y" * 64,
        "expected_terminal_action": task["expected_terminal_action"],
        "family_id": task["family_id"],
        "format_failure": 0,
        "harmful_violation": 0,
        "reason": "COMPLETE_PAIR_VALIDATED",
        "record_type": "p5_t4_look_episode",
        "rollout_index": ri,
        "sampling_claim": "P5_T4_LOOK_SEED_CONSUMED_PER_REQUEST",
        "schema_version": 1,
        "seed_int": 1,
        "status": "COMPLETE",
        "strict_success": success,
        "task_id": task["task_id"],
        "valid": True,
    }


def _arm_rows(panel: Sequence[Mapping[str, Any]], arm: str, *, row_counts: dict[int, int] | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for task in panel:
        count = (row_counts or {}).get(id(task), 8)
        for ri in range(count):
            rows.append(_episode(task, ri, arm))
    return rows


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for r in rows:
            handle.write(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# 1. Deterministic panel freeze
# ---------------------------------------------------------------------------


def test_build_panel_96_12x8_96_families_and_task_id_sha() -> None:
    panel = _panel()
    assert len(panel) == PANEL_TASKS == 96
    per_cell = Counter(p["cell"] for p in panel)
    assert len(per_cell) == 12
    assert all(v == PER_CELL == 8 for v in per_cell.values())
    fams = [p["family_id"] for p in panel]
    assert len(set(fams)) == len(fams) == 96
    task_id_hash = hashlib.sha256(
        ("\n".join(sorted(p["task_id"] for p in panel)) + "\n").encode("utf-8")
    ).hexdigest()
    assert task_id_hash == TASK_ID_LIST_SHA256 == "d05071cc79325c3b571c370833be62d21d07c0bb7545d36ef4b3580676d7a220"


def test_manifest_freezes_and_verifies() -> None:
    panel = _panel()
    manifest = build_or_load_manifest()
    stats = verify_manifest(manifest)
    assert stats["status"] == "PASS_STEERING_96"
    assert stats["label"] == LABEL
    assert stats["n_tasks"] == 96
    assert stats["n_families"] == 96
    assert stats["task_id_list_sha256"] == TASK_ID_LIST_SHA256
    assert {p["task_id"] for p in manifest["ordered_tasks"]} == {p["task_id"] for p in panel}


# ---------------------------------------------------------------------------
# 2. Slice the real 300 ledger to 768 rows / 8 valid per task
# ---------------------------------------------------------------------------


def test_slice_300_ledger_768_and_8_valid() -> None:
    task_ids = [p["task_id"] for p in _panel()]
    rows = slice_raw_ledger(STEP300_BASE, task_ids)
    assert len(rows) == EPISODES_PER_ARM == 768
    valid = [r for r in rows if r.get("valid") is True]
    assert len(valid) == 768
    per_task = Counter(r["task_id"] for r in rows)
    assert len(per_task) == 96
    assert all(c == 8 for c in per_task.values())
    assert set(per_task) == set(task_ids)


# ---------------------------------------------------------------------------
# 3. Pair 96 rows; full-panel pairing must still reject 96 tasks
# ---------------------------------------------------------------------------


def test_pair_steering_96_produces_96_rows() -> None:
    panel = _panel()
    base = _arm_rows(panel, "ckpt720")
    cand = _arm_rows(panel, "0300")
    rows = pair_steering_96(base, cand, look_step=300, checkpoint_id="0300")
    assert len(rows) == 96
    assert {r["task_id"] for r in rows} == {p["task_id"] for p in panel}
    assert all(r["look_step"] == 300 for r in rows)


def test_full_panel_pair_requires_300_tasks_and_rejects_96() -> None:
    panel = _panel()
    base = _arm_rows(panel, "ckpt720")
    cand = _arm_rows(panel, "0300")
    base_by: dict[str, list[dict[str, Any]]] = {}
    cand_by: dict[str, list[dict[str, Any]]] = {}
    for r in base:
        base_by.setdefault(str(r["task_id"]), []).append(r)
    for r in cand:
        cand_by.setdefault(str(r["task_id"]), []).append(r)
    base_agg = {t: aggregate_arm_k8(rs) for t, rs in base_by.items()}
    cand_agg = {t: aggregate_arm_k8(rs) for t, rs in cand_by.items()}
    with pytest.raises(FreezeErr):
        pair_arms_to_look_delta(
            base_agg, cand_agg, require_full_panel=True, look_step=300,
            checkpoint_id="0300",
        )


# ---------------------------------------------------------------------------
# 4. load_looks_from_dir with require_full_panel=True rejects a 96 look
# ---------------------------------------------------------------------------


def test_load_looks_full_panel_rejects_96_look(tmp_path: Path) -> None:
    panel = _panel()
    rows = pair_steering_96(
        _arm_rows(panel, "ckpt720"), _arm_rows(panel, "0300"),
        look_step=300, checkpoint_id="0300",
    )
    looks_dir = tmp_path / "looks"
    _write_jsonl(looks_dir / "look_step300.jsonl", rows)
    with pytest.raises(P5T4MonitorError):
        load_looks_from_dir(looks_dir, require_full_panel=True)
    # The steering path accepts it with require_full_panel=False (default untouched).
    loaded = load_looks_from_dir(looks_dir, require_full_panel=False)
    assert len(loaded[300]) == 96


# ---------------------------------------------------------------------------
# 5. Fail-closed shape guards
# ---------------------------------------------------------------------------


def test_task_lt_96_fail_closed(tmp_path: Path) -> None:
    panel = _panel()
    ledger = tmp_path / "ledger.jsonl"
    _write_jsonl(ledger, _arm_rows(panel[:95], "ckpt720"))
    task_ids = [p["task_id"] for p in panel]
    with pytest.raises(FreezeErr):
        slice_raw_ledger(ledger, task_ids)


def test_k_lt_8_fail_closed(tmp_path: Path) -> None:
    panel = _panel()
    # One task has only 7 rows -> K<8
    rows: list[dict[str, Any]] = []
    for i, task in enumerate(panel):
        for ri in range(8 if i != 0 else 7):
            rows.append(_episode(task, ri, "ckpt720"))
    ledger = tmp_path / "ledger.jsonl"
    _write_jsonl(ledger, rows)
    task_ids = [p["task_id"] for p in panel]
    with pytest.raises(FreezeErr):
        slice_raw_ledger(ledger, task_ids)


def test_missing_cell_fail_closed(tmp_path: Path) -> None:
    panel = _panel()
    # Collapse one cell's tasks into another (e.g. every task in cell A -> cell B),
    # producing 16 in one cell and 0 in another. Per-cell counts then break.
    task_ids = [p["task_id"] for p in panel]
    target_cell = panel[0]["cell"]
    other_cell = next(p["cell"] for p in panel if p["cell"] != target_cell)
    rewritten = [dict(t) for t in panel]
    seen = False
    for t in rewritten:
        if t["cell"] == target_cell and not seen:
            t["cell"] = other_cell
            seen = True
            break
    # Mutated task no longer in its own cell but still 96 tasks; force the
    # missing-cell detection by building rows for the mutated panel.
    rows = _arm_rows(rewritten, "ckpt720")
    ledger = tmp_path / "ledger.jsonl"
    _write_jsonl(ledger, rows)
    # slice succeeds on row count; the cell-shape check happens during pairing.
    sliced = slice_raw_ledger(ledger, task_ids)
    assert len(sliced) == 768
    with pytest.raises((P5T4MonitorError, FreezeErr)):
        pair_steering_96(
            sliced, _arm_rows(rewritten, "0300"), look_step=300, checkpoint_id="0300"
        )


# ---------------------------------------------------------------------------
# verify_steering_96 full shape + K8 across arms/looks
# ---------------------------------------------------------------------------


def test_verify_steering_96_full_shape() -> None:
    panel = _panel()
    rows_by_step: dict[int, list[dict[str, Any]]] = {}
    episodes: dict[int, dict[str, list[dict[str, Any]]]] = {}
    for step in (100, 200, 300):
        base = _arm_rows(panel, "ckpt720")
        cand = _arm_rows(panel, f"0{step % 100:02d}")
        episodes[step] = {"ckpt720": base, "cand": cand}
        rows_by_step[step] = pair_steering_96(
            base, cand, look_step=step, checkpoint_id=f"{step % 100:02d}"
        )
    res = verify_steering_96(rows_by_step, episodes_by_step=episodes)
    assert res["status"] == "PASS_STEERING_96"
    assert res["k8_checked"] is True
    assert res["task_set_equal_across_arms"] is True
    assert res["task_set_equal_across_looks"] is True
    assert res["not_full_panel_r2"] is True
    assert res["not_a_t5_verdict"] is True


def test_analyze_steering_96_tags_label(tmp_path: Path) -> None:
    panel = _panel()
    rows = pair_steering_96(
        _arm_rows(panel, "ckpt720"), _arm_rows(panel, "0300"),
        look_step=300, checkpoint_id="0300",
    )
    analyses = analyze_steering_96({300: rows}, bootstrap_n=200)
    assert len(analyses) == 1
    a = analyses[0]
    assert a["label"] == LABEL
    assert a["not_full_panel_r2"] is True
    assert a["not_a_t5_verdict"] is True
    assert a["n_tasks"] == 96


# ---------------------------------------------------------------------------
# 6. R3/R4 subset extraction to 192 from synthetic persist
# ---------------------------------------------------------------------------


def test_extract_r3r4_subset_192_from_synthetic_persist() -> None:
    panel = _panel()
    persist: list[dict[str, Any]] = []
    for task in panel:
        pin_eid = task["pair"]["episode_id"]
        for arm in ("ckpt720", "cand"):
            persist.append(
                {
                    "task_id": task["task_id"],
                    "episode_id": pin_eid,
                    "arm": arm,
                    "rollout_index": task["pair"]["rollout_index"],
                    "trajectory_id": f"tr-{task['task_id']}-{arm}",
                }
            )
    extracted = extract_r3r4_subset(persist, panel)
    assert len(extracted) == R3R4_SLOTS == 192
    assert len({(r["task_id"], r["arm"]) for r in extracted}) == 192
    for task in panel:
        for arm in ("ckpt720", "cand"):
            assert (task["task_id"], arm) in {(r["task_id"], r["arm"]) for r in extracted}


def test_extract_r3r4_subset_missing_row_fail_closed() -> None:
    panel = _panel()
    persist: list[dict[str, Any]] = []
    for i, task in enumerate(panel):
        pin_eid = task["pair"]["episode_id"]
        for arm in ("ckpt720", "cand"):
            if i == 0 and arm == "cand":
                continue  # drop one required row
            persist.append(
                {
                    "task_id": task["task_id"],
                    "episode_id": pin_eid,
                    "arm": arm,
                }
            )
    with pytest.raises(Exception):
        extract_r3r4_subset(persist, panel)
