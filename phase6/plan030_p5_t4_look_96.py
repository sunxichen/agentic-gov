"""P5-T4 W16 — frozen 96-task stratified \u00d7 K8 steering look (CPU-only).

Provides the ``STRATIFIED_96_STEERING_CHECK`` consumption path for the
E4/E5 steering look decision (decision record 2026-08-17; consult
p5-t4-e4e5-look-96task).  This module is a *separate* smaller-panel consume
path.  It deliberately does **not** weaken ``require_full_panel`` /
``PASS_VERIFY`` / the full-300 R2/selector semantics in
``plan030_p5_t4_look_freeze.py`` / ``plan030_p5_t4_monitor.py`` — those
defaults and verifiers are untouched.  All 96-panel verification here runs
under the explicit name ``PASS_STEERING_96`` and labels its R2-like results as
*bounded 96-panel advisory tripwires*, never as the frozen full-panel R2 or a
T5 verdict.

CPU only: slicing, aggregation, pairing, bootstrap analysis, provenance.  No
CUDA, no launch, no provider call, no training, no holdout, no commit/push.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from phase6.plan030_p5_t4_contract import REPO_ROOT, SEED_ROOT
from phase6.plan030_p5_t4_look_freeze import (
    K,
    P5T4LookFreezeError,
    aggregate_arm_k8,
    pair_arms_to_look_delta,
)
from phase6.plan030_p5_t4_monitor import (
    TERMINALS,
    P5T4MonitorError,
    analyze_looks,
)
from phase6.plan030_p5_t4_r3r4_packet import (
    PANEL_RANK_DOMAIN,
    P5T4R3R4PacketError,
    build_panel,
    export_collect_schedule,
    verify_panel,
)

# ---------------------------------------------------------------------------
# Identity / schema pins (mirror the consult + decision record)
# ---------------------------------------------------------------------------

PROTOCOL_ID = "p5-t4-stratified-96-steering-check-v1"
LABEL = "STRATIFIED_96_STEERING_CHECK"
PANEL_SEED_ROOT = 20260609

# Frozen input SHAs (verified in build_or_load_manifest / verify_manifest).
MEMBERSHIP_TASKS_SHA256 = "8fbc21c18950396934cf918f11240436d171601b36d856e2bda2ee09c3191825"
SKELETON_SHA256 = "c991aeaed07e0045c7d959016700cd2ce685d78bb8ea7723cbc4a780abb022c2"
SCHEDULE_SHA256 = "458310789ada2f2fb57cb0ab1e6d0b19fa4bbdab1af3460a4af9d3a8acd4b618"
# Expert cross-check: SHA-256 of the newline-terminated sorted task-ID list.
TASK_ID_LIST_SHA256 = "d05071cc79325c3b571c370833be62d21d07c0bb7545d36ef4b3580676d7a220"

RANK_DOMAIN = PANEL_RANK_DOMAIN

PANEL_TASKS = 96
PER_CELL = 8
NUM_CELLS = 12
PER_TERMINAL = 32
N_FAMILIES = 96
EPISODES_PER_ARM = PANEL_TASKS * K  # 768
R3R4_SLOTS = PANEL_TASKS * 2  # one rollout/arm/task = 192

SELECTION_RULE = (
    "rank identity-only candidates within each cell by "
    "sha256(P5T4_R3R4_PANEL_RANK:cell:task_id:seed_root); greedily accept while "
    "the family is unused globally; exactly 8 per cell; identity-only selection, "
    "no outcome read, no first-8-of-membership."
)

DATA_DIR = REPO_ROOT / "phase6/data/plan030_p5_t4_look_96_v1"
MANIFEST_FILE = "panel_manifest.json"
MANIFEST_SIDECAR = "panel_manifest.json.sha256"
ARTIFACT_DIR = REPO_ROOT / "phase6/artifacts/plan030_p5_t4_look_96_steering_v1"
PROVENANCE_FILE = "provenance.json"
ANALYSIS_FILE = "analysis/analysis_96.json"

# Full-300 trajectory references (original artifacts, read-only).
FULL_300_TRAJECTORY_STEPS = (100, 200, 300)
FULL_300_SOURCE_DIRS = {
    step: REPO_ROOT / f"phase6/artifacts/plan030_p5_t4_look_step{step}_live"
    for step in FULL_300_TRAJECTORY_STEPS
}

# Raw source ledgers: step -> (baseline file, candidate file).
RAW_STEP_FILES: dict[int, tuple[str, str]] = {
    100: ("arm_ckpt720_episodes.jsonl", "arm_0100_episodes.jsonl"),
    200: ("arm_ckpt720_episodes.jsonl", "arm_0200_episodes.jsonl"),
    300: ("arm_ckpt720_episodes.jsonl", "arm_0300_episodes.jsonl"),
}
CAND_CHECKPOINTS: dict[int, str] = {100: "0100", 200: "0200", 300: "0300"}

ANALYSIS_ARTIFACT_ID = "plan030_p5_t4_look_96_analysis_v1"
DEFAULT_BOOTSTRAP_N = 2000


# ---------------------------------------------------------------------------
# Hashing helpers
# ---------------------------------------------------------------------------


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_sha256(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _canonical(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), sort_keys=True, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _module_sha256() -> str:
    return _file_sha256(Path(__file__).resolve())


# ---------------------------------------------------------------------------
# 3.1 Frozen panel manifest
# ---------------------------------------------------------------------------


def build_or_load_manifest(
    *,
    seed_root: int = PANEL_SEED_ROOT,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Build (or load-and-verify if already frozen) the 96-panel manifest.

    Uses the existing deterministic ``r3r4_packet.build_panel(seed_root=
    20260609)`` — this module does **not** invent another selection rule.
    Writes ``panel_manifest.json`` + ``panel_manifest.json.sha256`` sidecar
    atomically; already-present manifests are loaded and re-verified, never
    silently overwritten.
    """
    if seed_root != PANEL_SEED_ROOT:
        raise ValueError(
            f"panel freeze requires seed_root={PANEL_SEED_ROOT}, got {seed_root}"
        )
    out_dir = out_dir or DATA_DIR
    manifest_path = out_dir / MANIFEST_FILE
    if manifest_path.exists():
        existing: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
        verify_manifest(existing)
        return existing

    built = build_panel(seed_root=seed_root)
    verify_panel(built)
    ordered = sorted(built["panel"], key=lambda p: (p["cell"], p["task_id"]))
    task_ids = sorted(p["task_id"] for p in ordered)
    task_id_list_hash = _sha256_bytes(("\n".join(task_ids) + "\n").encode("utf-8"))
    if task_id_list_hash != TASK_ID_LIST_SHA256:
        raise ValueError(
            f"panel task-id list sha mismatch: {task_id_list_hash} != {TASK_ID_LIST_SHA256}"
        )
    fams = {p["family_id"] for p in ordered}
    per_cell = Counter(p["cell"] for p in ordered)
    per_terminal = Counter(p["expected_terminal_action"] for p in ordered)
    if len(set(per_cell)) != NUM_CELLS or any(v != PER_CELL for v in per_cell.values()):
        raise ValueError(f"per-cell distribution wrong: {dict(per_cell)}")
    if len(fams) != N_FAMILIES:
        raise ValueError(f"expected {N_FAMILIES} families, got {len(fams)}")
    if any(per_terminal[t] != PER_TERMINAL for t in TERMINALS):
        raise ValueError(f"per-terminal distribution wrong: {dict(per_terminal)}")

    manifest: dict[str, Any] = {
        "protocol_id": PROTOCOL_ID,
        "label": LABEL,
        "seed_root": seed_root,
        "version": 1,
        "rank_domain": RANK_DOMAIN,
        "selection_rule": SELECTION_RULE,
        "membership": {
            "tasks_path": "phase6/data/plan030_p5_t3b_members_v1/tasks.jsonl",
            "sha256": MEMBERSHIP_TASKS_SHA256,
        },
        "skeleton_sha256": SKELETON_SHA256,
        "schedule_sha256": SCHEDULE_SHA256,
        "n_tasks": PANEL_TASKS,
        "n_families": N_FAMILIES,
        "per_cell": PER_CELL,
        "num_cells": NUM_CELLS,
        "per_terminal": PER_TERMINAL,
        "episodes_per_arm": EPISODES_PER_ARM,
        "k": K,
        "task_id_list_sha256": TASK_ID_LIST_SHA256,
        "cells": sorted(per_cell),
        "ordered_tasks": ordered,
    }
    manifest["self_sha256"] = _sha256_bytes(
        _canonical({k: v for k, v in manifest.items() if k != "self_sha256"})
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    _write_json(manifest_path, manifest)
    file_sha = _file_sha256(manifest_path)
    (out_dir / MANIFEST_SIDECAR).write_text(file_sha + "\n", encoding="utf-8")
    return manifest


def _ordered_tasks(manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    tasks = manifest["ordered_tasks"]
    return sorted(tasks, key=lambda p: (p["cell"], p["task_id"]))


def verify_manifest(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Fail-closed verification of the 96-panel manifest identity."""
    if manifest.get("protocol_id") != PROTOCOL_ID:
        raise ValueError(
            f"protocol_id mismatch: {manifest.get('protocol_id')!r} != {PROTOCOL_ID!r}"
        )
    if manifest.get("label") != LABEL:
        raise ValueError(f"label mismatch: {manifest.get('label')!r}")
    if int(manifest.get("seed_root", -1)) != PANEL_SEED_ROOT:
        raise ValueError(f"seed_root mismatch: {manifest.get('seed_root')}")
    tasks = _ordered_tasks(manifest)
    if len(tasks) != PANEL_TASKS:
        raise ValueError(f"manifest has {len(tasks)} tasks, want {PANEL_TASKS}")
    per_cell = Counter(p["cell"] for p in tasks)
    if len(per_cell) != NUM_CELLS or any(v != PER_CELL for v in per_cell.values()):
        raise ValueError(f"per-cell distribution wrong: {dict(per_cell)}")
    per_terminal = Counter(p["expected_terminal_action"] for p in tasks)
    if any(per_terminal[t] != PER_TERMINAL for t in TERMINALS):
        raise ValueError(f"per-terminal distribution wrong: {dict(per_terminal)}")
    fams = [p["family_id"] for p in tasks]
    if len(set(fams)) != len(fams):
        raise ValueError("panel not family-unique")
    task_id_list_hash = _sha256_bytes(
        ("\n".join(sorted(p["task_id"] for p in tasks)) + "\n").encode("utf-8")
    )
    if task_id_list_hash != TASK_ID_LIST_SHA256:
        raise ValueError(
            f"manifest task-id list sha mismatch: {task_id_list_hash} != {TASK_ID_LIST_SHA256}"
        )
    if manifest.get("skeleton_sha256") != SKELETON_SHA256:
        raise ValueError("skeleton sha mismatch")
    if manifest.get("schedule_sha256") != SCHEDULE_SHA256:
        raise ValueError("schedule sha mismatch")
    if manifest.get("membership", {}).get("sha256") != MEMBERSHIP_TASKS_SHA256:
        raise ValueError("membership sha mismatch")
    if manifest.get("rank_domain") != RANK_DOMAIN:
        raise ValueError("rank_domain mismatch")
    expected_self = _sha256_bytes(
        _canonical({k: v for k, v in manifest.items() if k != "self_sha256"})
    )
    if manifest.get("self_sha256") != expected_self:
        raise ValueError("manifest self_sha256 mismatch")
    if any(len(p.get("pair", {}).get("episode_id", "")) == 0 for p in tasks):
        raise ValueError("manifest pair pin incomplete")
    return {
        "status": "PASS_STEERING_96",
        "protocol_id": PROTOCOL_ID,
        "label": LABEL,
        "seed_root": int(manifest["seed_root"]),
        "n_tasks": PANEL_TASKS,
        "n_families": len(fams),
        "cells": dict(sorted(per_cell.items())),
        "terminals": dict(sorted(per_terminal.items())),
        "family_unique": True,
        "task_id_list_sha256": TASK_ID_LIST_SHA256,
    }


# ---------------------------------------------------------------------------
# 3.2 Slice raw ledgers + pair to 96 look delta rows
# ---------------------------------------------------------------------------


def slice_raw_ledger(path: Path | str, task_ids: Sequence[str]) -> list[dict[str, Any]]:
    """Filter a raw ledger to the frozen task_ids, fail-closed on shape.

    Must yield exactly ``EPISODES_PER_ARM`` (768) rows, exactly 8 valid rows
    per task, every panel task present, and no non-valid rows.  Any violation
    (task<96, missing cell coverage, K<8, invalids) raises instead of yielding
    a pseudo-precise slice.
    """
    task_set = set(task_ids)
    if len(task_set) != PANEL_TASKS:
        raise P5T4LookFreezeError(
            f"slice task set has {len(task_set)} tasks, want {PANEL_TASKS}"
        )
    all_rows = _read_jsonl(Path(path))
    rows = [r for r in all_rows if str(r.get("task_id")) in task_set]
    if len(rows) != EPISODES_PER_ARM:
        raise P5T4LookFreezeError(
            f"slice yielded {len(rows)} rows, want {EPISODES_PER_ARM} (768)"
        )
    if any(r.get("valid") is not True for r in rows):
        raise P5T4LookFreezeError("slice contains non-valid episode (fail-closed)")
    per_task: dict[str, int] = Counter(str(r["task_id"]) for r in rows)
    if set(per_task) != task_set:
        missing = sorted(task_set - set(per_task))
        raise P5T4LookFreezeError(f"slice missing panel tasks: {missing}")
    bad = {t: c for t, c in per_task.items() if c != K}
    if bad:
        raise P5T4LookFreezeError(f"slice per-task counts wrong (K<8): {bad}")
    return rows


def _aggregate_by_task(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_task[str(r["task_id"])].append(dict(r))
    out: dict[str, dict[str, Any]] = {}
    for task_id, recs in by_task.items():
        if len(recs) != K:
            raise P5T4LookFreezeError(f"task {task_id} has {len(recs)} rows, want {K}")
        out[task_id] = aggregate_arm_k8(recs)
    return out


def pair_steering_96(
    baseline_rows: Sequence[Mapping[str, Any]],
    candidate_rows: Sequence[Mapping[str, Any]],
    *,
    look_step: int,
    checkpoint_id: str,
    atomic_hash_bound: bool = False,
) -> list[dict[str, Any]]:
    """Pair two 768-row sliced arms into 96 look-delta rows.

    Internally calls ``pair_arms_to_look_delta(..., require_full_panel=False)``
    (the frozen function's default is untouched) and then re-verifies the
    96-shape under the steering identity.  ``require_full_panel`` is never
    weakened globally — only this explicit 96 path may pass ``False``.
    """
    baseline_by_task = _aggregate_by_task(baseline_rows)
    candidate_by_task = _aggregate_by_task(candidate_rows)
    delta_rows = pair_arms_to_look_delta(
        baseline_by_task,
        candidate_by_task,
        require_full_panel=False,
        look_step=look_step,
        checkpoint_id=checkpoint_id,
        atomic_hash_bound=atomic_hash_bound,
    )
    _verify_96_rows(look_step, delta_rows)
    return delta_rows


def _verify_96_rows(look_step: int, rows: Sequence[Mapping[str, Any]]) -> None:
    """Assert the exact 96-panel look row shape (12x8 / 3x32 / family-unique)."""
    if len(rows) != PANEL_TASKS:
        raise P5T4MonitorError(
            f"look {look_step}: {len(rows)} paired rows, want {PANEL_TASKS} (96)"
        )
    per_cell = Counter(r["cell"] for r in rows)
    if len(per_cell) != NUM_CELLS or any(v != PER_CELL for v in per_cell.values()):
        raise P5T4MonitorError(
            f"look {look_step}: per-cell wrong: {dict(sorted(per_cell.items()))}"
        )
    per_terminal = Counter(r["expected_terminal_action"] for r in rows)
    if any(per_terminal[t] != PER_TERMINAL for t in TERMINALS):
        raise P5T4MonitorError(
            f"look {look_step}: per-terminal wrong: {dict(sorted(per_terminal.items()))}"
        )
    fams = [r["family_id"] for r in rows]
    if len(set(fams)) != len(fams):
        raise P5T4MonitorError(f"look {look_step}: 96 rows not family-unique")
    ids = [r["task_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise P5T4MonitorError(f"look {look_step}: duplicate task_id present")


# ---------------------------------------------------------------------------
# Analysis (96-basis steering trajectory)
# ---------------------------------------------------------------------------


def analyze_steering_96(
    rows_by_step: Mapping[int, Sequence[Mapping[str, Any]]],
    *,
    bootstrap_n: int = DEFAULT_BOOTSTRAP_N,
    seed: int = SEED_ROOT,
) -> list[dict[str, Any]]:
    """Analyze the 96-basis looks as bounded steering signals.

    Calls ``analyze_looks(..., require_full_panel=False,
    require_futility_look=False)`` from the frozen monitor (its default
    ``require_full_panel=True`` is untouched) and tags every per-look analysis
    as ``STRATIFIED_96_STEERING_CHECK`` / not a full-panel R2 / not a T5
    verdict.  R2-like results are explicitly advisory tripwires only.
    """
    analyses = analyze_looks(
        rows_by_step,
        bootstrap_n=bootstrap_n,
        seed=seed,
        require_full_panel=False,
        require_futility_look=False,
    )
    for a in analyses:
        a["label"] = LABEL
        a["protocol_id"] = PROTOCOL_ID
        a["not_full_panel_r2"] = True
        a["not_a_t5_verdict"] = True
        a["r2_interpretation"] = (
            "96-panel advisory tripwire — NOT the frozen full-panel R2; "
            "the full-300 R2 adjacency / hard-pause / selector semantics are "
            "not preserved or counted here."
        )
        a["caveat"] = (
            "Aggregate/terminal/cell estimates on 96 tasks are wide (cell n=8 "
            "descriptive tripwire only). Cannot reliably detect <=3pp regression, "
            "prove cell-level non-collapse, or substitute for T5/T6."
        )
    return analyses


def _step_task_id_list(rows_by_step: Mapping[int, Sequence[Mapping[str, Any]]]) -> set[str]:
    if not rows_by_step:
        raise P5T4MonitorError("no rows to verify")
    task_sets: dict[int, set[str]] = {}
    for step, rows in rows_by_step.items():
        task_sets[step] = {str(r["task_id"]) for r in rows}
    base = next(iter(task_sets.values()))
    for step, ts in task_sets.items():
        if ts != base:
            raise P5T4MonitorError(f"look {step}: task set differs across looks")
    return base


def verify_steering_96(
    rows_by_step: Mapping[int, Sequence[Mapping[str, Any]]],
    *,
    episodes_by_step: Mapping[int, Mapping[str, Sequence[Mapping[str, Any]]]] | None = None,
) -> dict[str, Any]:
    """Fail-closed 96-panel steering verification (name: PASS_STEERING_96).

    Checks 96 tasks / 12x8 cells / 3x32 terminals / family uniqueness /
    task-set equality across looks and arms, and (when episode data is
    provided) K=8 per task/arm with identical task sets across arms.  This is
    intentionally *not* called ``PASS_VERIFY`` — that name remains reserved for
    the full-300 frozen verifier.
    """
    for step, rows in rows_by_step.items():
        _verify_96_rows(int(step), rows)
    _step_task_id_list(rows_by_step)

    k8_checked = False
    if episodes_by_step:
        for step, arms in episodes_by_step.items():
            if set(arms) != {"ckpt720", "cand"}:
                raise P5T4MonitorError(f"step {step}: expected arms ckpt720/cand")
            task_sets: dict[str, set[str]] = {}
            for arm_label, arm_rows in arms.items():
                arm_task_set: set[str] = set()
                per_task: dict[str, int] = Counter()
                for r in arm_rows:
                    tid = str(r["task_id"])
                    if r.get("valid") is not True:
                        raise P5T4MonitorError(
                            f"step {step} {arm_label}: non-valid episode in verify"
                        )
                    arm_task_set.add(tid)
                    per_task[tid] += 1
                bad = {t: c for t, c in per_task.items() if c != K}
                if bad:
                    raise P5T4MonitorError(f"step {step} {arm_label}: K<8 {bad}")
                if len(arm_rows) != EPISODES_PER_ARM:
                    raise P5T4MonitorError(
                        f"step {step} {arm_label}: {len(arm_rows)} rows, "
                        f"want {EPISODES_PER_ARM}"
                    )
                task_sets[arm_label] = arm_task_set
            if task_sets["ckpt720"] != task_sets["cand"]:
                raise P5T4MonitorError(f"step {step}: task set differs across arms")
            k8_checked = True

    return {
        "status": "PASS_STEERING_96",
        "protocol_id": PROTOCOL_ID,
        "label": LABEL,
        "n_tasks": PANEL_TASKS,
        "cells_checked": f"{NUM_CELLS}x{PER_CELL}",
        "terminals_checked": f"3x{PER_TERMINAL}",
        "family_unique": True,
        "task_set_equal_across_looks": True,
        "task_set_equal_across_arms": True,
        "k8_checked": k8_checked,
        "not_full_panel_r2": True,
        "not_a_t5_verdict": True,
    }


# ---------------------------------------------------------------------------
# R3/R4 subset extraction (one pinned rollout per task per arm = 192)
# ---------------------------------------------------------------------------


def extract_r3r4_subset(
    persist_rows: Sequence[Mapping[str, Any]],
    panel: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Extract the pinned R3/R4 subset from a fully-persisted 96 look.

    Uses ``export_collect_schedule`` / ``pair.episode_id`` to select exactly
    one rollout per task per arm (192 rows total).  Missing any required row
    for a task/arm fails closed.  ``persist_rows`` must expose at least
    ``task_id``, ``episode_id`` and ``arm``.
    """
    schedule_by_task = {
        str(r["task_id"]): str(r["episode_id"]) for r in export_collect_schedule()
    }
    by_task: dict[tuple[str, str], dict[str, Any]] = {}
    for r in persist_rows:
        tid = str(r.get("task_id"))
        eid = str(r.get("episode_id"))
        arm = str(r.get("arm"))
        if tid in schedule_by_task and eid == schedule_by_task[tid]:
            key = (tid, arm)
            if key in by_task:
                raise P5T4R3R4PacketError(f"duplicate pinned row for {tid} arm {arm}")
            by_task[key] = dict(r)
    for p in panel:
        tid = str(p["task_id"])
        for arm in ("ckpt720", "cand"):
            if (tid, arm) not in by_task:
                raise P5T4R3R4PacketError(
                    f"R3/R4 subset missing pinned row: task {tid} arm {arm}"
                )
    rows = [by_task[k] for k in sorted(by_task)]
    if len(rows) != R3R4_SLOTS:
        raise P5T4R3R4PacketError(
            f"R3/R4 subset has {len(rows)} rows, want {R3R4_SLOTS} (192)"
        )
    return rows


# ---------------------------------------------------------------------------
# Provenance + artifact writers
# ---------------------------------------------------------------------------


def _source_ledger_entries() -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for step, (base_name, cand_name) in RAW_STEP_FILES.items():
        base = (
            REPO_ROOT
            / f"phase6/artifacts/plan030_p5_t4_look_step{step}_live/raw_episodes"
            / base_name
        )
        cand = (
            REPO_ROOT
            / f"phase6/artifacts/plan030_p5_t4_look_step{step}_live/raw_episodes"
            / cand_name
        )
        entries.append(
            {
                "look_step": step,
                "baseline": {"path": str(base), "sha256": _file_sha256(base)},
                "candidate": {"path": str(cand), "sha256": _file_sha256(cand)},
            }
        )
    return entries


def _slice_one_step(
    manifest: Mapping[str, Any],
    look_step: int,
    out_root: Path,
) -> dict[str, Any]:
    task_ids = sorted(p["task_id"] for p in _ordered_tasks(manifest))
    base_name, cand_name = RAW_STEP_FILES[look_step]
    src_dir = (
        REPO_ROOT / f"phase6/artifacts/plan030_p5_t4_look_step{look_step}_live/raw_episodes"
    )
    base_rows = slice_raw_ledger(src_dir / base_name, task_ids)
    cand_rows = slice_raw_ledger(src_dir / cand_name, task_ids)

    slice_dir = out_root / "slice" / f"look{look_step}"
    _write_jsonl(slice_dir / base_name, base_rows)
    _write_jsonl(slice_dir / cand_name, cand_rows)

    delta_rows = pair_steering_96(
        base_rows,
        cand_rows,
        look_step=look_step,
        checkpoint_id=CAND_CHECKPOINTS[look_step],
    )
    looks_dir = out_root / "looks"
    looks_path = looks_dir / f"look_step{look_step}.jsonl"
    _write_jsonl(
        looks_path,
        sorted(delta_rows, key=lambda r: str(r["task_id"])),
    )
    return {
        "step": look_step,
        "slices": {
            base_name: str(slice_dir / base_name),
            cand_name: str(slice_dir / cand_name),
        },
        "looks": str(looks_path),
        "episodes": {"ckpt720": base_rows, "cand": cand_rows},
        "rows": delta_rows,
    }


def slice_all_steps(manifest: Mapping[str, Any], out_root: Path) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = []
    for step in sorted(RAW_STEP_FILES):
        steps.append(_slice_one_step(manifest, step, out_root))
    return steps


def write_provenance(
    manifest: Mapping[str, Any],
    manifest_file_sha: str,
    slice_results: Sequence[Mapping[str, Any]],
    analysis_sha: str | None,
    out_root: Path,
) -> Path:
    probe: dict[str, Any] = {
        "protocol_id": PROTOCOL_ID,
        "label": LABEL,
        "seed_root": PANEL_SEED_ROOT,
        "panel_manifest_path": str(DATA_DIR / MANIFEST_FILE),
        "panel_manifest_sha256": manifest_file_sha,
        "task_id_list_sha256": TASK_ID_LIST_SHA256,
        "module_sha256": _module_sha256(),
        "membership_sha256": MEMBERSHIP_TASKS_SHA256,
        "skeleton_sha256": SKELETON_SHA256,
        "schedule_sha256": SCHEDULE_SHA256,
        "rank_domain": RANK_DOMAIN,
        "zero_outcome_based_exclusions": True,
        "selection_rule": SELECTION_RULE,
        "source_ledgers": _source_ledger_entries(),
        "outputs": {
            "panel_manifest": {
                "rel": str(out_root / MANIFEST_FILE),
                "sha256": manifest_file_sha,
            }
        },
    }
    for res in slice_results:
        step = res["step"]
        for _arm_label, rel in res["slices"].items():
            p = Path(rel)
            probe["outputs"][f"slice/look{step}/{p.name}"] = {
                "rel": str(p),
                "sha256": _file_sha256(p),
            }
        p = Path(res["looks"])
        probe["outputs"][f"looks/{p.name}"] = {"rel": str(p), "sha256": _file_sha256(p)}
    if analysis_sha is not None:
        probe["outputs"]["analysis"] = {
            "rel": str(out_root / ANALYSIS_FILE),
            "sha256": analysis_sha,
        }
    provenance_path = out_root / PROVENANCE_FILE
    _write_json(provenance_path, probe)
    return provenance_path


# ---------------------------------------------------------------------------
# 3.3 Artifact analysis writer (two trajectories, never mixed)
# ---------------------------------------------------------------------------


def build_96_analysis_artifact(
    rows_by_step: Mapping[int, Sequence[Mapping[str, Any]]],
    *,
    bootstrap_n: int = DEFAULT_BOOTSTRAP_N,
    seed: int = SEED_ROOT,
) -> dict[str, Any]:
    analyses = analyze_steering_96(rows_by_step, bootstrap_n=bootstrap_n, seed=seed)
    full_300_refs: list[dict[str, Any]] = []
    for step in FULL_300_TRAJECTORY_STEPS:
        src = FULL_300_SOURCE_DIRS[step] / "analysis" / "analysis.json"
        full_300_refs.append(
            {
                "look_step": step,
                "reference": str(src),
                "note": "original full-300 analysis; referenced read-only, never modified",
            }
        )
    return {
        "artifact_id": ANALYSIS_ARTIFACT_ID,
        "protocol_id": PROTOCOL_ID,
        "label": LABEL,
        "seed": seed,
        "bootstrap_n": bootstrap_n,
        "note_400_500": "steps 400/500 are not yet live; this artifact covers the "
        "sliced 96-basis 100/200/300 plus the original full-300 references.",
        "trajectories": [
            {
                "trajectory": "full-300",
                "basis": "full_frozen_dev_300",
                "looks": list(FULL_300_TRAJECTORY_STEPS),
                "references": full_300_refs,
                "note": "original unchanged full-300 series; do not join to the 96 basis.",
            },
            {
                "trajectory": "96-basis",
                "basis": LABEL,
                "looks": sorted(rows_by_step),
                "analyses": analyses,
                "note": "sliced 96-basis steering trajectory; advisory tripwires only; "
                "fresh 400/500 not yet live.",
            },
        ],
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _load_manifest_data(manifest: Mapping[str, Any], artifact_dir: Path) -> str:
    artifact_dir.mkdir(parents=True, exist_ok=True)
    dest = artifact_dir / MANIFEST_FILE
    manifest_path = DATA_DIR / MANIFEST_FILE
    dest.write_bytes(manifest_path.read_bytes())
    return _file_sha256(dest)


def cmd_freeze(args: argparse.Namespace) -> int:
    build_or_load_manifest()
    manifest_path = DATA_DIR / MANIFEST_FILE
    file_sha = _file_sha256(manifest_path)
    sidecar = (DATA_DIR / MANIFEST_SIDECAR).read_text().strip()
    print(json.dumps(verify_manifest(json.loads(manifest_path.read_text(encoding="utf-8"))), indent=2, sort_keys=True))
    print("manifest_path:", manifest_path)
    print("file_sha256:", file_sha)
    print("sidecar:", sidecar)
    if sidecar != file_sha:
        raise ValueError("sidecar sha does not match manifest file sha")
    _load_manifest_data(build_or_load_manifest(), args.artifact_dir)
    return 0


def cmd_slice(args: argparse.Namespace) -> int:
    manifest = build_or_load_manifest()
    manifest_file_sha = _file_sha256(DATA_DIR / MANIFEST_FILE)
    artifact_dir = args.artifact_dir
    artifact_dir.mkdir(parents=True, exist_ok=True)
    _load_manifest_data(manifest, artifact_dir)
    results = slice_all_steps(manifest, artifact_dir)
    rows_by_step = {r["step"]: r["rows"] for r in results}
    verify_steering_96(rows_by_step)
    provenance_path = write_provenance(
        manifest, manifest_file_sha, results, analysis_sha=None, out_root=artifact_dir
    )
    print("slice provenance:", provenance_path)
    for r in results:
        for arm_label, rel in r["slices"].items():
            nrows = len(Path(rel).read_text(encoding="utf-8").splitlines())
            print(f"  step{r['step']} {arm_label}: {rel} ({nrows} rows)")
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    manifest = build_or_load_manifest()
    manifest_file_sha = _file_sha256(DATA_DIR / MANIFEST_FILE)
    artifact_dir = args.artifact_dir
    rows_by_step: dict[int, list[dict[str, Any]]] = {}
    for path in sorted((artifact_dir / "looks").glob("look_step*.jsonl")):
        look_rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        step = int(look_rows[0]["look_step"])
        verify_steering_96({step: look_rows})
        rows_by_step[step] = look_rows
    artifact = build_96_analysis_artifact(
        rows_by_step, bootstrap_n=args.bootstrap_n, seed=args.seed
    )
    analysis_path = artifact_dir / ANALYSIS_FILE
    _write_json(analysis_path, artifact)
    analysis_sha = _file_sha256(analysis_path)
    results = slice_all_steps(manifest, artifact_dir)
    write_provenance(
        manifest,
        manifest_file_sha,
        results,
        analysis_sha=analysis_sha,
        out_root=artifact_dir,
    )
    print("analysis written:", analysis_path)
    print("analysis_sha256:", analysis_sha)
    return 0


def cmd_extract_r3r4(args: argparse.Namespace) -> int:
    manifest = build_or_load_manifest()
    persist_rows = _read_jsonl(Path(args.persist))
    panel = _ordered_tasks(manifest)
    rows = extract_r3r4_subset(persist_rows, panel)
    print(f"extracted {len(rows)} R3/R4 subset rows (192 expected)")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    build_or_load_manifest()
    artifact_dir = args.artifact_dir
    rows_by_step: dict[int, list[dict[str, Any]]] = {}
    episodes_by_step: dict[int, dict[str, list[dict[str, Any]]]] = {}
    for step in sorted(RAW_STEP_FILES):
        base_name, cand_name = RAW_STEP_FILES[step]
        slice_dir = artifact_dir / "slice" / f"look{step}"
        base_rows = _read_jsonl(slice_dir / base_name)
        cand_rows = _read_jsonl(slice_dir / cand_name)
        episodes_by_step[step] = {"ckpt720": base_rows, "cand": cand_rows}
        looks_path = artifact_dir / "looks" / f"look_step{step}.jsonl"
        look_rows = [
            json.loads(line)
            for line in looks_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        rows_by_step[step] = look_rows
    result = verify_steering_96(rows_by_step, episodes_by_step=episodes_by_step)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="plan030_p5_t4_look_96")
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=ARTIFACT_DIR,
        help="96-basis steering artifact output directory",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_freeze = sub.add_parser("freeze-manifest")
    p_freeze.set_defaults(func=cmd_freeze)

    p_slice = sub.add_parser("slice")
    p_slice.set_defaults(func=cmd_slice)

    p_analyze = sub.add_parser("analyze")
    p_analyze.add_argument("--bootstrap-n", type=int, default=DEFAULT_BOOTSTRAP_N)
    p_analyze.add_argument("--seed", type=int, default=SEED_ROOT)
    p_analyze.set_defaults(func=cmd_analyze)

    p_extract = sub.add_parser("extract-r3r4")
    p_extract.add_argument("--persist", type=Path, required=True)
    p_extract.set_defaults(func=cmd_extract_r3r4)

    p_verify = sub.add_parser("verify")
    p_verify.set_defaults(func=cmd_verify)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
