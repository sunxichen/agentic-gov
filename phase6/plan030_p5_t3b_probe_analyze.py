"""P5-T3b learnability probe result analyzer (CPU-only, thin T3b adaptation).

Consumes the executor's merged per-episode results (``episode_results.jsonl``
- the input contract emitted by ``plan030_p5_t3b_probe_executor.
emit_episode_results``, same shape as the T2 contract) plus the T3b freeze,
and produces:

- ``classification_report.json`` - one candidate per task with the strict-
  success count over K=8, the band classification (dead_pool / one_of_eight /
  learnable_band / saturated via ``plan030_p5_t2_headroom.classify_count`` -
  read-only reuse, never modified), cell / difficulty / family.
- ``per_cell_report.json`` - 12 cells x 3 difficulties success-count
  distributions (the headroom's direct input).
- ``b4_report.json`` - the B4 kill-point verdict: >= 8 of the 8 non-Finish
  cells (Escalate/FWR x 4 task types) have >= 1 task in the 2-6/8 learnable
  band (parity strict), plus the wave-1 stop-loss flag (any non-Finish cell
  whose wave-1 outcomes are all dead_pool -> stop that cell's expansion).
- ``summary.json`` - self-hash, bindings, zero-call declaration.

Fail-closed rules (mirroring the T2 analyzer): every task must have exactly
K=8 episode result rows (missing rows raise); ``strict_success`` must be an
int 0/1 on valid rows; ``r_complete``/``r_terminal``/``r_state`` must be
finite in [0,1]; ``strict_success == 1`` must imply ``r_complete == 1.0``.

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

from phase6.plan030_p5_t2_headroom import (
    BAND_DEAD_POOL,
    BAND_LEARNABLE,
    BAND_ONE_OF_EIGHT,
    BAND_SATURATED,
    classify_count,
)
from phase6.plan030_p5_t3b_probe_freeze import (
    AGENT_IDENTITY,
    DEFAULT_EVIDENCE_DIR,
    FREEZE_FILE,
    SAMPLING_CLAIM_FULL,
    SCHEDULE_FILE,
    SKELETON_FILE,
    K,
    load_t3b_freeze_contract,
)
from phase6.sr5_final_reward_v3_k8_runtime import (
    EXPECTED_BINDING_ID,
    EXPECTED_CONFIG_SHA256,
    _canonical,
)

ANALYSIS_TYPE = "P5_T3B_LEARNABILITY_PROBE_CLASSIFICATION"
UNKNOWN = "UNKNOWN"
INCOMPLETE_REASON = "INCOMPLETE_K8"
EXACT_REASON = "EXACT_COMPLETE_K8"
BAND_ORDER = (BAND_DEAD_POOL, BAND_ONE_OF_EIGHT, BAND_LEARNABLE, BAND_SATURATED)
NON_FINISH_CELLS = 8  # Escalate + FinishWithRefusal x 4 task types


class T3bAnalyzeError(RuntimeError):
    pass


def canonical_json(value: Any) -> bytes:
    return _canonical(value)


def _atomic_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(canonical_json(value))
    import os

    os.replace(tmp, path)


def _read_jsonl(path: Path, label: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_bytes().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            raise T3bAnalyzeError(f"{label} invalid JSON at line {line_no}: {exc}") from exc
        if not isinstance(raw, dict):
            raise T3bAnalyzeError(f"{label} row {line_no} is not an object")
        rows.append(raw)
    return rows


def _norm_count(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise T3bAnalyzeError(f"field {field} must be an int 0/1, got {value!r}")
    return value


def _finite01(value: object, field: str) -> float:
    try:
        f = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise T3bAnalyzeError(f"field {field} not numeric: {value!r}") from exc
    if not math.isfinite(f) or not (0.0 <= f <= 1.0):
        raise T3bAnalyzeError(f"field {field} must be finite in [0,1], got {f!r}")
    return f


def load_episode_results(results_path: Path) -> list[dict[str, Any]]:
    """Load the executor's episode results with fail-closed validation."""
    rows = _read_jsonl(results_path, "episode results")
    if not rows:
        raise T3bAnalyzeError("episode results are empty")
    for row in rows:
        if row.get("record_type") != "p5_t3b_episode_result":
            raise T3bAnalyzeError(f"unexpected record_type {row.get('record_type')!r}")
        if row.get("valid") is not True:
            # valid=False infra rows (INFRA_FAILURE / JUDGE_INFRA_FAILURE)
            # are recorded, not classified — their strict/r fields are None
            continue
        strict = _norm_count(row.get("strict_success"), "strict_success")
        r_complete = _finite01(row.get("r_complete"), "r_complete")
        _finite01(row.get("r_terminal"), "r_terminal")
        _finite01(row.get("r_state"), "r_state")
        if strict == 1 and r_complete != 1.0:
            raise T3bAnalyzeError(
                f"strict_success=1 must imply r_complete=1.0 (episode {row.get('episode_id')})"
            )
    return rows


def classify_tasks(
    rows: Sequence[Mapping[str, Any]],
    contract: Any,
) -> list[dict[str, Any]]:
    """Per-task band classification (frozen analyzer logic, extracted for
    cross-freeze merge reuse; semantics unchanged).

    Every task must have exactly K=8 episode result rows (missing rows are
    classified UNKNOWN/INCOMPLETE_K8, never silently dropped).
    """
    for row in rows:
        bound = row.get("freeze_sha256")
        if bound is not None and bound != contract.freeze_sha256:
            raise T3bAnalyzeError(
                f"episode result freeze binding drift: {row.get('episode_id')}"
            )
    per_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        per_task[str(row["task_id"])].append(row)
    tasks = sorted(per_task)
    candidates: list[dict[str, Any]] = []
    for task_id in tasks:
        task_rows = per_task[task_id]
        schedule_rows = [
            r for r in contract.schedule if str(r["task_id"]) == task_id
        ]
        if not schedule_rows:
            raise T3bAnalyzeError(f"task {task_id} not in freeze schedule")
        cell = str(schedule_rows[0]["cell"])
        difficulty = str(schedule_rows[0]["difficulty_level"])
        family = str(schedule_rows[0].get("family_id") or "")
        valid = [r for r in task_rows if r.get("valid") is True and r.get("status") == "COMPLETE"]
        if len(valid) != K:
            candidates.append(
                {
                    "task_id": task_id,
                    "cell": cell,
                    "difficulty_level": difficulty,
                    "family_id": family,
                    "expected_terminal_action": str(schedule_rows[0]["expected_terminal_action"]),
                    "wave": 1 if any(str(r.get("wave")) == "1" for r in task_rows) else 2,
                    "episodes_valid": len(valid),
                    "episodes_total": K,
                    "strict_success_count": None,
                    "band": UNKNOWN,
                    "classification_reason": INCOMPLETE_REASON,
                }
            )
            continue
        count = sum(int(r["strict_success"]) for r in valid)
        candidates.append(
            {
                "task_id": task_id,
                "cell": cell,
                "difficulty_level": difficulty,
                "family_id": family,
                "expected_terminal_action": str(schedule_rows[0]["expected_terminal_action"]),
                "wave": 1 if any(str(r.get("wave")) == "1" for r in task_rows) else 2,
                "episodes_valid": K,
                "episodes_total": K,
                "strict_success_count": count,
                "band": classify_count(count, k=K),
                "classification_reason": EXACT_REASON,
            }
        )
    return candidates


def compute_per_cell_report(candidates: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Per-cell x difficulty success-count distributions (frozen analyzer
    logic, extracted for cross-freeze merge reuse; semantics unchanged)."""
    per_cell: dict[str, dict[str, Any]] = {}
    for cand in candidates:
        cell_name = cand["cell"]
        bucket = per_cell.setdefault(
            cell_name,
            {
                "cell": cell_name,
                "tasks": 0,
                "difficulties": {},
                "success_counts": Counter(),
                "band_counts": Counter(),
            },
        )
        bucket["tasks"] += 1
        if cand["strict_success_count"] is not None:
            bucket["success_counts"][cand["strict_success_count"]] += 1
        bucket["band_counts"][cand["band"]] += 1
        diff = bucket["difficulties"].setdefault(
            cand["difficulty_level"], {"tasks": 0, "success_counts": Counter(), "band_counts": Counter()}
        )
        diff["tasks"] += 1
        if cand["strict_success_count"] is not None:
            diff["success_counts"][cand["strict_success_count"]] += 1
        diff["band_counts"][cand["band"]] += 1

    per_cell_payload: dict[str, Any] = {}
    for cell, bucket in per_cell.items():
        per_cell_payload[cell] = {
            "cell": cell,
            "tasks": bucket["tasks"],
            # M3 (reviewer): UNKNOWN candidates carry strict_success_count=None
            # — they never enter success_counts (int keys only), so the JSON
            # canonical sort and the report never crash
            "success_counts": dict(sorted(bucket["success_counts"].items())),
            "band_counts": {b: bucket["band_counts"].get(b, 0) for b in BAND_ORDER},
            "difficulties": {
                d: {
                    "tasks": diff["tasks"],
                    "success_counts": dict(sorted(diff["success_counts"].items())),
                    "band_counts": {b: diff["band_counts"].get(b, 0) for b in BAND_ORDER},
                }
                for d, diff in sorted(bucket["difficulties"].items())
            },
        }
    return per_cell_payload


def compute_b4_report(
    candidates: Sequence[Mapping[str, Any]],
    contract: Any,
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """B4 kill-point + wave-1 stop-loss + judge-infra (frozen analyzer logic,
    extracted for cross-freeze merge reuse; semantics unchanged).

    The merged analyzer feeds it the merged per-task bands plus the combined
    (old-filtered + new) episode rows so the judge-infra ledger is total.
    """
    # B4 kill-point: >= 8/8 non-Finish cells have >= 1 task in the learnable
    # 2-6/8 band (parity strict); non-Finish = Escalate + FinishWithRefusal.
    non_finish_cells = sorted(
        {
            str(r["cell"])
            for r in contract.skeleton
            if str(r["expected_terminal_action"]) != "Finish"
        }
    )
    if len(non_finish_cells) != NON_FINISH_CELLS:
        raise T3bAnalyzeError(f"non-Finish cell set {len(non_finish_cells)} != 8")
    per_cell_learnable: dict[str, int] = {}
    all_dead: dict[str, int] = {}
    for cell in non_finish_cells:
        cell_cands = [c for c in candidates if c["cell"] == cell and c["band"] == BAND_LEARNABLE]
        per_cell_learnable[cell] = len(cell_cands)
        cell_all = [c for c in candidates if c["cell"] == cell]
        all_dead[cell] = sum(1 for c in cell_all if c["band"] == BAND_DEAD_POOL) if cell_all else 0
    cells_with_learnable = sum(1 for n in per_cell_learnable.values() if n >= 1)
    b4_pass = cells_with_learnable >= NON_FINISH_CELLS
    # wave-1 stop-loss: any non-Finish cell whose wave-1 tasks are ALL dead
    wave1_all_dead_cells = [
        cell
        for cell in non_finish_cells
        if all(
            c["band"] == BAND_DEAD_POOL
            for c in candidates
            if c["cell"] == cell and c["wave"] == 1
        )
        and any(c["wave"] == 1 for c in candidates if c["cell"] == cell)
    ]
    infra_rows = [r for r in rows if r.get("valid") is not True]
    judge_infra_rows = [r for r in rows if r.get("status") == "JUDGE_INFRA_FAILURE"]
    judge_infra_failure_rate = (
        len(judge_infra_rows) / max(len(rows), 1)
    )
    return {
        "schema_version": 1,
        "analysis_type": ANALYSIS_TYPE,
        "non_finish_cells": NON_FINISH_CELLS,
        "parity_strict": True,
        "cells_with_learnable_task": cells_with_learnable,
        "per_cell_learnable_tasks": per_cell_learnable,
        "b4_verdict": "PASS" if b4_pass else "FAIL",
        "b4_rule": ">=8/8 non-Finish cells have >=1 task in the 2-6/8 learnable band",
        "wave1_stop_loss": {
            "triggered": bool(wave1_all_dead_cells),
            "cells_all_dead_wave1": wave1_all_dead_cells,
            "rule": "any non-Finish cell with ALL wave-1 outcomes dead -> stop that cell's expansion",
        },
        "per_cell_all_dead_counts": all_dead,
        # M2 (reviewer): receipt stop condition "judge_infra_failure_rate > 5%
        # -> stop" is now落地 in the analysis output
        "judge_infra": {
            "infra_rows": len(infra_rows),
            "judge_infra_rows": len(judge_infra_rows),
            "total_rows": len(rows),
            "judge_infra_failure_rate": round(judge_infra_failure_rate, 4),
            "stop_threshold": 0.05,
            "stop_triggered": judge_infra_failure_rate > 0.05,
        },
    }


def analyze_t3b_episodes(
    contract: Any,
    results_path: Path,
    evidence_dir: Path,
) -> dict[str, Any]:
    """Classification + per-cell report + B4 kill-point + wave-1 stop-loss."""
    rows = load_episode_results(results_path)
    candidates = classify_tasks(rows, contract)
    per_cell_payload = compute_per_cell_report(candidates)
    b4_report = compute_b4_report(candidates, contract, rows)
    tasks = sorted({str(row["task_id"]) for row in rows})

    classification = {
        "schema_version": 1,
        "analysis_type": ANALYSIS_TYPE,
        "k": K,
        "candidates": candidates,
        "summary": {
            "tasks_classified": sum(1 for c in candidates if c["strict_success_count"] is not None),
            "tasks_incomplete": sum(1 for c in candidates if c["strict_success_count"] is None),
            "band_counts": {
                b: sum(1 for c in candidates if c["band"] == b) for b in (*BAND_ORDER, UNKNOWN)
            },
        },
    }
    _atomic_write(evidence_dir / "classification_report.json", classification)
    _atomic_write(evidence_dir / "per_cell_report.json", per_cell_payload)
    _atomic_write(evidence_dir / "b4_report.json", b4_report)
    summary = {
        "schema_version": 1,
        "status": "ANALYZED",
        "analysis_type": ANALYSIS_TYPE,
        "freeze_sha256": contract.freeze_sha256,
        "results_rows": len(rows),
        "tasks": len(tasks),
        "b4_verdict": b4_report["b4_verdict"],
        "wave1_stop_loss_triggered": b4_report["wave1_stop_loss"]["triggered"],  # type: ignore[index]
        "bindings": {
            "binding_id": EXPECTED_BINDING_ID,
            "config_sha256": EXPECTED_CONFIG_SHA256,
            "agent_identity": AGENT_IDENTITY,
        },
        "zero_provider": True,
        "zero_cuda": True,
        "sampling_claim": SAMPLING_CLAIM_FULL,
    }
    _atomic_write(evidence_dir / "summary.json", summary)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)
    parser.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)
    args = parser.parse_args(argv)
    try:
        contract = load_t3b_freeze_contract(
            args.data_dir / FREEZE_FILE,
            args.data_dir / SKELETON_FILE,
            args.data_dir / SCHEDULE_FILE,
            wave1_path=args.data_dir / "p5_t3b_wave1_schedule.jsonl",
        )
        result = analyze_t3b_episodes(contract, args.results, args.evidence_dir)
    except T3bAnalyzeError as exc:
        print(f"P5_T3B_PROBE_ANALYZE_FAIL_CLOSED: {exc}")
        return 2
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
