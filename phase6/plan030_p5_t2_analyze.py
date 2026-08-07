"""P5-T2 difficulty-calibration probe result analyzer (CPU-only).

Consumes the executor's merged per-episode results
(``episode_results.jsonl`` - the input contract is documented in
``EPISODE_RESULT_CONTRACT`` below and emitted by
``plan030_p5_t2_executor.emit_episode_results``) plus the T2 freeze, and
produces:

- ``classification_report.json`` - the sr6 c15rek8 classification-report
  shape (candidates one per task), so that ``plan030_p5_t2_headroom`` and
  ``plan030_p5_precision`` can consume it directly.  T2 candidates ADD
  ``difficulty_level`` and ``family_id`` (headroom's difficulty-stratified
  analysis needs them) and ``cell``; no existing field is removed.
- ``per_cell_report.json`` - 12 cells x 3 difficulties success-count
  distributions (the direct headroom input).
- ``summary.json`` - self-hash, bindings, zero-call declaration.

Fail-closed rules: every task must have exactly K=8 episode result rows
(missing rows raise); ``strict_success`` must be an int 0/1 on valid rows;
``r_complete``/``r_terminal``/``r_state`` must be finite in [0,1];
``strict_success == 1`` must imply ``r_complete == 1.0``.  Tasks with valid
episode count < K are classified UNKNOWN/INCOMPLETE_K8 (their count is null),
which makes headroom's loader refuse them (fail-closed downstream), matching
the sr6 K8 ``UNKNOWN_FAIL_CLOSED`` convention.

Scope declaration: no GPU, no model load, no provider calls, no rollout.
Pure CPU computation over committed or synthetic inputs.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from phase6.plan030_p5_t2_freeze import (
    AGENT_IDENTITY,
    AGENT_LABEL,
    DEFAULT_EVIDENCE_DIR,
    EPISODE_COUNT,
    FREEZE_FILE,
    PANEL_ROLE,
    SAMPLING_CLAIM_FULL,
    SCHEDULE_FILE,
    SKELETON_FILE,
    K,
    load_t2_freeze_contract,
)
from phase6.plan030_p5_t2_headroom import (
    BAND_DEAD_POOL,
    BAND_LEARNABLE,
    BAND_ONE_OF_EIGHT,
    BAND_SATURATED,
    classify_count,
)
from phase6.sr5_final_reward_v3_k8_runtime import (
    EXPECTED_BINDING_ID,
    EXPECTED_CONFIG_SHA256,
    _canonical,
    _sha,
)

ANALYSIS_TYPE = "P5_T2_DIFFICULTY_PROBE_CLASSIFICATION"
UNKNOWN = "UNKNOWN"
INCOMPLETE_REASON = "INCOMPLETE_K8"
EXACT_REASON = "EXACT_COMPLETE_K8"
BAND_ORDER = (BAND_DEAD_POOL, BAND_ONE_OF_EIGHT, BAND_LEARNABLE, BAND_SATURATED)

__all__ = [
    "AGENT_IDENTITY",
    "AGENT_LABEL",
    "ANALYSIS_TYPE",
    "DEFAULT_EVIDENCE_DIR",
    "EPISODE_COUNT",
    "EPISODE_RESULT_CONTRACT",
    "EXACT_REASON",
    "FREEZE_FILE",
    "INCOMPLETE_REASON",
    "PANEL_ROLE",
    "SAMPLING_CLAIM_FULL",
    "SCHEDULE_FILE",
    "SKELETON_FILE",
    "UNKNOWN",
    "K",
    "T2AnalyzeError",
    "analyze_t2_episodes",
    "cli",
]

# The exact analyzer input contract (also the executor's merge output):
#   episode_results.jsonl, one canonical JSON object per line:
#   {
#     "schema_version": 1,
#     "record_type": "p5_t2_episode_result",
#     "episode_id": "P5-T2:<task_id>:<rollout_index>",
#     "task_id": str, "rollout_index": int,
#     "episode_row_sha256": str, "episode_seed": int,
#     "expected_terminal_action": "Finish|Escalate|FinishWithRefusal",
#     "status": "COMPLETE" | "INFRA_FAILURE",
#     "valid": bool,                      # False for infra/rejected episodes
#     "strict_success": int 0|1 | None,   # required 0/1 when valid is True
#     "r_complete": float | None, "r_terminal": float | None, "r_state": float | None,
#     "pair_seed": int | None, "reason": str,
#     "freeze_sha256": str, "schedule_sha256": str,
#     "binding_id": str, "config_sha256": str,
#     "result_row_sha256": str
#   }
EPISODE_RESULT_CONTRACT = {
    "required_fields": [
        "episode_id",
        "task_id",
        "rollout_index",
        "expected_terminal_action",
        "status",
        "valid",
        "reason",
        "freeze_sha256",
        "schedule_sha256",
        "binding_id",
        "config_sha256",
    ],
    "valid_statuses": ["COMPLETE", "INFRA_FAILURE"],
    "strict_success_domain": "int 0|1 required when valid=True",
    "k_rows_per_task": K,
    "note": (
        "emitted by plan030_p5_t2_executor.merge_pairs/emit_episode_results; "
        "any other producer must match this shape byte-for-byte at the JSON level"
    ),
}


class T2AnalyzeError(RuntimeError):
    """Analyzer invariant failure (fail closed)."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise T2AnalyzeError(message)


def _read_canonical_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for number, line in enumerate(path.read_bytes().splitlines(keepends=True), 1):
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise T2AnalyzeError(f"invalid episode result row {number}: {path}") from exc
        if not isinstance(value, dict):
            raise T2AnalyzeError(f"non-object episode result row {number}: {path}")
        if _canonical(value) != line:
            raise T2AnalyzeError(f"noncanonical episode result row {number}: {path}")
        rows.append(value)
    return rows


def _norm_count(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise T2AnalyzeError(f"{label} must be an integer (got {value!r})")
    assert isinstance(value, int)
    return value


def _norm_float01(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise T2AnalyzeError(f"{label} must be a number (got {value!r})")
    number = float(value)
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise T2AnalyzeError(f"{label} must be finite and in [0, 1] (got {number!r})")
    return number


def _write_json(path: Path, value: Mapping[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _canonical(dict(value))
    path.write_bytes(payload)
    return _sha(payload)


def _write_summary_json(path: Path, value: Mapping[str, Any]) -> str:
    payload = _canonical(dict(value)).rstrip(b"\n")
    path.write_bytes(payload)
    return _sha(payload)


def analyze_t2_episodes(
    *,
    episodes_jsonl: Path,
    freeze_dir: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Analyze merged episode results into classification + per-cell reports."""
    freeze_dir = Path(freeze_dir)
    out_dir = Path(out_dir)
    contract = load_t2_freeze_contract(
        freeze_dir / FREEZE_FILE,
        freeze_dir / SKELETON_FILE,
        freeze_dir / SCHEDULE_FILE,
    )
    rows = _read_canonical_jsonl(Path(episodes_jsonl))
    _require(len(rows) == EPISODE_COUNT, f"episode results must be exactly {EPISODE_COUNT} rows")
    for index, row in enumerate(rows):
        missing = [
            field for field in EPISODE_RESULT_CONTRACT["required_fields"] if field not in row
        ]
        _require(not missing, f"episode result row {index} missing fields: {missing}")
        _require(
            row.get("record_type") == "p5_t2_episode_result",
            f"episode result row {index}: wrong record_type",
        )
        _require(
            row.get("status") in EPISODE_RESULT_CONTRACT["valid_statuses"],
            f"episode result row {index}: unknown status {row.get('status')!r}",
        )
        _require(
            row.get("valid") is True or row.get("valid") is False,
            f"episode result row {index}: valid must be bool",
        )
        _require(
            str(row.get("episode_id")) in contract.schedule_by_id,
            f"episode result row {index}: episode not in frozen schedule",
        )
    by_episode: dict[str, dict[str, Any]] = {}
    for row in rows:
        episode_id = str(row["episode_id"])
        _require(episode_id not in by_episode, f"duplicate episode result: {episode_id}")
        by_episode[episode_id] = row
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for _episode_id, row in sorted(by_episode.items()):
        by_task[str(row["task_id"])].append(row)
    _require(
        set(by_task) == {str(row["task_id"]) for row in contract.skeleton},
        "episode results task set drifts from freeze skeleton",
    )
    for task_id, task_rows in sorted(by_task.items()):
        _require(
            len(task_rows) == K,
            f"task {task_id} has {len(task_rows)} episode rows, expected {K}",
        )

    skeleton_by_id = {str(row["task_id"]): row for row in contract.skeleton}
    candidates: list[dict[str, Any]] = []
    per_cell: dict[str, dict[str, Any]] = {}
    for task_id in sorted(skeleton_by_id):
        skeleton = skeleton_by_id[task_id]
        task_rows = sorted(by_task[task_id], key=lambda item: int(item["rollout_index"]))
        valid_rows: list[dict[str, Any]] = []
        for row in task_rows:
            if row["valid"] is True:
                strict = _norm_count(row.get("strict_success"), f"{task_id} strict_success")
                _require(
                    strict in (0, 1),
                    f"{task_id}: strict_success must be 0 or 1 (got {strict!r})",
                )
                r_complete = _norm_float01(row.get("r_complete"), f"{task_id} r_complete")
                _norm_float01(row.get("r_terminal"), f"{task_id} r_terminal")
                _norm_float01(row.get("r_state"), f"{task_id} r_state")
                if strict == 1:
                    _require(
                        r_complete == 1.0,
                        f"{task_id}: strict_success=1 requires r_complete == 1.0",
                    )
                valid_rows.append(row)
        valid_count = len(valid_rows)
        complete = valid_count == K
        success_count = sum(int(row["strict_success"]) for row in valid_rows) if complete else None
        reason = EXACT_REASON if complete else INCOMPLETE_REASON
        band = (
            classify_count(success_count, K)
            if complete and isinstance(success_count, int)
            else UNKNOWN
        )
        candidate: dict[str, Any] = {
            "schema_version": 1,
            "prepared_candidate_id": task_id,
            "task_id": task_id,
            "task_type": skeleton["task_type"],
            "expected_terminal_action": skeleton["expected_terminal_action"],
            "cell": skeleton["cell"],
            "difficulty_level": skeleton["difficulty_level"],
            "family_id": skeleton["family_id"],
            "panel_role": PANEL_ROLE,
            "k": K,
            "valid_unique_episode_count": valid_count,
            "r_complete_one_count": success_count,
            "classification": band,
            "reason": reason,
            "sft_k8": {
                "k": K,
                "valid_unique_episode_count": valid_count,
                "r_complete_one_count": success_count,
                "classification": band,
                "reason": reason,
                "arm_label": f"pre-RL SFT ckpt720 (single arm, {AGENT_IDENTITY})",
            },
            "admission": "NOT_AUTHORIZED",
            "training": "NOT_AUTHORIZED",
            "c30": "NOT_AUTHORIZED",
        }
        candidates.append(candidate)
        cell = str(skeleton["cell"])
        difficulty = str(skeleton["difficulty_level"])
        per_cell.setdefault(cell, {"per_difficulty": defaultdict(list)})
        per_cell[cell]["per_difficulty"][difficulty].append(
            {
                "task_id": task_id,
                "count": success_count if complete else None,
                "complete": complete,
            }
        )

    counts = Counter(str(row["classification"]) for row in candidates)
    classification_counts = {band: counts.get(band, 0) for band in (*BAND_ORDER, UNKNOWN)}
    classification_report: dict[str, Any] = {
        "schema_version": 1,
        "analysis_type": ANALYSIS_TYPE,
        "freeze_sha256": contract.freeze_sha256,
        "schedule_sha256": contract.schedule_sha256,
        "binding_id": contract.binding_id,
        "config_sha256": contract.config_sha256,
        "agent_identity": AGENT_IDENTITY,
        "arm": AGENT_LABEL,
        "candidate_count": len(candidates),
        "episode_count_seen": len(rows),
        "pair_count_seen": len(rows),
        "global_invalid_pair": False,
        "classification_counts": classification_counts,
        "difficulty_counts": dict(Counter(row["difficulty_level"] for row in candidates)),
        "cell_counts": dict(Counter(row["cell"] for row in candidates)),
        "candidates": sorted(candidates, key=lambda item: str(item["task_id"])),
        "authorization_boundary": {
            "admission": False,
            "training": False,
            "c30": False,
            "automatic_admission": False,
            "final_holdout_accessed": False,
            "final_eval_accessed": False,
            "provider_calls": 0,
            "model_load": False,
            "k8_executed": False,
        },
        "sampling_claim": SAMPLING_CLAIM_FULL,
    }
    per_cell_report = _build_per_cell_report(per_cell)
    classification_sha = _write_json(out_dir / "classification_report.json", classification_report)
    per_cell_sha = _write_json(out_dir / "per_cell_report.json", per_cell_report)
    summary = {
        "schema_version": 1,
        "analysis_type": ANALYSIS_TYPE,
        "status": "P5_T2_ANALYSIS_COMPLETE_NOT_EXECUTED",
        "freeze_sha256": contract.freeze_sha256,
        "schedule_sha256": contract.schedule_sha256,
        "binding_id": EXPECTED_BINDING_ID,
        "config_sha256": EXPECTED_CONFIG_SHA256,
        "agent_identity": AGENT_IDENTITY,
        "candidate_count": len(candidates),
        "episode_count": len(rows),
        "classification_counts": classification_counts,
        "output_sha256": {
            "classification_report.json": classification_sha,
            "per_cell_report.json": per_cell_sha,
        },
        "provider_calls": 0,
        "cuda": False,
        "model_load": False,
        "k8_executed": False,
        "training": False,
        "formal_eval": False,
        "note": (
            "single-level self-hash; payload contains no timestamps, no absolute "
            "paths, and no live worktree digests (Rule 7)"
        ),
    }
    summary_without = {key: value for key, value in summary.items() if key != "self_sha256"}
    summary["self_sha256"] = _sha(_canonical(summary_without).rstrip(b"\n"))
    _write_summary_json(out_dir / "summary.json", summary)
    return {
        "status": "PASS",
        "classification_report": classification_report,
        "per_cell_report": per_cell_report,
        "summary": summary,
    }


def _build_per_cell_report(per_cell: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    report: dict[str, Any] = {}
    for cell in sorted(per_cell):
        entries = per_cell[cell]
        per_difficulty: dict[str, Any] = {}
        cell_tasks: list[tuple[str, str, int | None]] = []
        for difficulty in ("L1", "L2", "L3"):
            rows = entries["per_difficulty"].get(difficulty, [])
            per_difficulty[difficulty] = _distribution(rows)
            for row in rows:
                cell_tasks.append((str(row["task_id"]), difficulty, row.get("count")))
        task_type, terminal = cell.split("×")
        report[cell] = {
            "task_type": task_type,
            "terminal": terminal,
            "n_tasks": len(cell_tasks),
            "per_difficulty": per_difficulty,
            "overall": _distribution(
                [{"task_id": task_id, "count": count} for task_id, _diff, count in cell_tasks]
            ),
        }
    return {
        "schema_version": 1,
        "analysis_type": "P5_T2_PER_CELL_DIFFICULTY_DISTRIBUTION",
        "cells": report,
        "k": K,
        "band_definitions": {
            BAND_DEAD_POOL: "count == 0 (dead pool)",
            BAND_ONE_OF_EIGHT: "count == 1",
            BAND_LEARNABLE: "2 <= count <= 6 (learnable band)",
            BAND_SATURATED: "7 <= count <= 8 (saturated)",
            UNKNOWN: "incomplete K8 (count null)",
        },
    }


def _distribution(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    counts: list[int] = []
    incomplete = 0
    for row in rows:
        count = row.get("count")
        if isinstance(count, int) and count is not None:
            counts.append(count)
        else:
            incomplete += 1
    present = Counter(classify_count(count, K) for count in counts)
    return {
        "n_tasks": len(rows),
        "complete_k8": len(counts),
        "incomplete_k8": incomplete,
        "success_counts": {str(c): counts.count(c) for c in range(K + 1)},
        "band_counts": {
            band: present.get(band, 0) for band in (*BAND_ORDER, UNKNOWN) if band != UNKNOWN
        }
        | ({"UNKNOWN": incomplete} if incomplete else {}),
    }


def cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=Path, required=True, help="merged episode_results.jsonl")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_EVIDENCE_DIR, help="freeze dir")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        result = analyze_t2_episodes(
            episodes_jsonl=args.episodes, freeze_dir=args.data_dir, out_dir=args.out_dir
        )
    except T2AnalyzeError as exc:
        print(f"P5_T2_ANALYZE_FAIL_CLOSED: {exc}")
        return 2
    print(json.dumps({"status": result["status"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
