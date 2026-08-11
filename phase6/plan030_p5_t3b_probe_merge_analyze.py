"""P5-T3b cross-freeze merge analyzer (CPU-only, F3=B owner-approved 2026-08-11).

The pur×Esc L1 trigger fix (a3f6c8e) replaced 70 pur×Esc L1 membership rows
(48 content-changed + 22 new-id); the old wave-1 probe evidence was executed
against the pre-fix membership / r1 freeze, and the new GPU campaign runs
against the r2 freeze.  F3=B: analyze each wave with its own freeze contract
and merge the per-task bands into one full-1,800-task analysis.

Inputs (CLI):

- ``--old-data-dir`` — r1 freeze dir (``.../freeze/``): freeze + skeleton +
  schedule + wave-1 schedule.
- ``--old-results`` — wave-1 episode results executed against the r1 freeze
  (e.g. ``/tmp/wave1_evidence/episode_results_v2.jsonl``).  Stale pur×Esc L1
  rows are excluded before analysis (see below).
- ``--new-data-dir`` — r2 freeze dir (``.../freeze_v2/``).
- ``--new-results`` — r2-run episode results (wave-1 pur×Esc L1 re-run +
  wave-2).  A missing file fails closed; an EMPTY file means "no new data
  yet" (the regression test uses this to prove the old-only equivalence).
- ``--evidence-dir`` — output dir.

Stale-row exclusion (fail-closed, intent of "task_id in old schedule but not
in the new membership"): an old result row is excluded iff its task is NOT
byte-identical between the old freeze skeleton and the new freeze skeleton —
i.e. (a) task_id absent from the new skeleton (id replaced) or (b) the task
content hash (skeleton_row_sha256) differs (content re-generated, e.g. the 6
pur×Esc L1 wave-1 tasks that kept their ids but changed manual→frozen).  The
summary records the excluded row/task counts and their reason; nothing is
silently skipped (every kept row's task is byte-identical in both skeletons).

Merge: per-task bands from ``probe_analyze.analyze_t3b_episodes`` for each
source (the frozen analyzer verdict — zero判据 changes), merged by task_id
(old first).  A task_id present in BOTH sources fails closed (the exclusion
is expected to make the sources disjoint; an overlap is a data-assembly bug).
The B4 kill-point, wave-1 stop-loss and per-cell distributions are recomputed
from the MERGED per-task bands via the extracted analyzer functions
(``compute_b4_report`` / ``compute_per_cell_report`` — same code the frozen
analyzer runs, so the merged verdict is exactly what the analyzer would
produce on the combined data).

Regression equivalence (key): with ``--new-data-dir`` pointing at the SAME
r1 freeze (zero drift) and an empty ``--new-results`` file, the merged output
must be byte-identical to the frozen analyzer's r1 wave-1 output
(``analysis_wave1/b4_report.json``, the orchestrator-verified baseline).

Scope declaration: no GPU, no model load, no provider calls, no rollout.
Pure CPU computation over committed + host-provided evidence.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from phase6.plan030_p5_t3b_probe_analyze import (
    T3bAnalyzeError,
    analyze_t3b_episodes,
    canonical_json,
    compute_b4_report,
    compute_per_cell_report,
    load_episode_results,
)
from phase6.plan030_p5_t3b_probe_freeze import (
    FREEZE_FILE,
    SCHEDULE_FILE,
    SKELETON_FILE,
    WAVE1_SCHEDULE_FILE,
    load_t3b_freeze_contract,
)
from phase6.sr5_final_reward_v3_k8_runtime import (
    EXPECTED_BINDING_ID,
    EXPECTED_CONFIG_SHA256,
    _atomic_write,
)

MERGE_ANALYSIS_TYPE = "P5_T3B_LEARNABILITY_PROBE_CLASSIFICATION_MERGED"
CLASSIFICATION_MERGED_FILE = "classification_merged.jsonl"
B4_MERGED_FILE = "b4_report_merged.json"
PER_CELL_MERGED_FILE = "per_cell_merged.json"
SUMMARY_FILE = "summary.json"
OLD_FILTERED_RESULTS = "episode_results_filtered.jsonl"


class T3bMergeError(RuntimeError):
    pass


def _read_jsonl(path: Path, label: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_bytes().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            raise T3bMergeError(f"{label} invalid JSON at line {line_no}: {exc}") from exc
        if not isinstance(raw, dict):
            raise T3bMergeError(f"{label} row {line_no} is not an object")
        rows.append(raw)
    return rows


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = b"".join(canonical_json(dict(row)) for row in rows)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(payload)
    import os

    os.replace(tmp, path)


def _load_contract(data_dir: Path) -> Any:
    return load_t3b_freeze_contract(
        data_dir / FREEZE_FILE,
        data_dir / SKELETON_FILE,
        data_dir / SCHEDULE_FILE,
        wave1_path=data_dir / WAVE1_SCHEDULE_FILE,
    )


def _task_content_sha(skeleton: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    """task_id -> skeleton_row_sha256 (the task content hash bound by the freeze)."""
    out: dict[str, str] = {}
    for row in skeleton:
        task_id = str(row.get("task_id"))
        sha = str(row.get("skeleton_row_sha256") or "")
        if not task_id or not sha:
            raise T3bMergeError("freeze skeleton row lacks task_id/skeleton_row_sha256")
        if task_id in out and out[task_id] != sha:
            raise T3bMergeError(f"freeze skeleton has conflicting content sha for {task_id}")
        out[task_id] = sha
    return out


def filter_stale_old_rows(
    old_rows: Sequence[Mapping[str, Any]],
    old_contract: Any,
    new_contract: Any,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Drop old result rows whose task is not byte-identical in the new freeze.

    Returns (kept_rows, stats) where stats records row/task counts for
    ``id_removed`` and ``content_changed`` (the two stale reasons).  Fail
    closed: an old row whose task is not in the OLD freeze at all raises.
    """
    old_content = _task_content_sha(old_contract.skeleton)
    new_content = _task_content_sha(new_contract.skeleton)
    kept: list[dict[str, Any]] = []
    id_removed_tasks: set[str] = set()
    content_changed_tasks: set[str] = set()
    for row in old_rows:
        task_id = str(row.get("task_id"))
        if task_id not in old_content:
            raise T3bMergeError(
                f"old result row task {task_id} not in the old freeze skeleton "
                f"(data-assembly integrity failure)"
            )
        if task_id not in new_content:
            id_removed_tasks.add(task_id)
            continue
        if old_content[task_id] != new_content[task_id]:
            content_changed_tasks.add(task_id)
            continue
        kept.append(dict(row))
    id_removed_rows = sum(1 for r in old_rows if str(r.get("task_id")) in id_removed_tasks)
    content_changed_rows = sum(1 for r in old_rows if str(r.get("task_id")) in content_changed_tasks)
    stats = {
        "old_rows_total": len(old_rows),
        "old_rows_kept": len(kept),
        "old_rows_excluded": id_removed_rows + content_changed_rows,
        "old_tasks_excluded": len(id_removed_tasks) + len(content_changed_tasks),
        "id_removed": {"tasks": sorted(id_removed_tasks), "rows": id_removed_rows},
        "content_changed": {"tasks": sorted(content_changed_tasks), "rows": content_changed_rows},
    }
    return kept, stats


def merge_candidates(
    old_candidates: Sequence[Mapping[str, Any]],
    new_candidates: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Merge per-task bands by task_id (old first; overlap fails closed)."""
    merged: dict[str, dict[str, Any]] = {}
    for cand in old_candidates:
        task_id = str(cand["task_id"])
        if task_id in merged:
            raise T3bMergeError(f"duplicate old candidate for task {task_id}")
        merged[task_id] = dict(cand)
    for cand in new_candidates:
        task_id = str(cand["task_id"])
        if task_id in merged:
            raise T3bMergeError(
                f"task {task_id} present in BOTH old and new results "
                f"(stale-row exclusion failed to make the sources disjoint)"
            )
        merged[task_id] = dict(cand)
    return [merged[task_id] for task_id in sorted(merged)]


def run_merge_analysis(
    old_data_dir: Path,
    old_results_path: Path,
    new_data_dir: Path,
    new_results_path: Path | None,
    evidence_dir: Path,
) -> dict[str, Any]:
    old_contract = _load_contract(old_data_dir)
    new_contract = _load_contract(new_data_dir)
    evidence_dir.mkdir(parents=True, exist_ok=True)
    old_source = evidence_dir / "old_source"
    new_source = evidence_dir / "new_source"

    old_raw = _read_jsonl(old_results_path, "old episode results")
    if not old_raw:
        raise T3bMergeError("old episode results are empty")
    # validate row shape + freeze binding BEFORE filtering (fail-closed)
    load_episode_results(old_results_path)
    old_filtered, stale_stats = filter_stale_old_rows(old_raw, old_contract, new_contract)
    filtered_path = old_source / OLD_FILTERED_RESULTS
    _write_jsonl(filtered_path, old_filtered)

    old_summary = analyze_t3b_episodes(old_contract, filtered_path, old_source)
    old_classification = json.loads(
        (old_source / "classification_report.json").read_bytes()
    )
    old_candidates = list(old_classification["candidates"])

    new_rows: list[dict[str, Any]] = []
    new_candidates: list[dict[str, Any]] = []
    new_summary: dict[str, Any] | None = None
    if new_results_path is not None:
        if not new_results_path.is_file():
            raise T3bMergeError(f"new results file missing: {new_results_path}")
        if new_results_path.stat().st_size == 0:
            new_rows = []
        else:
            new_rows = load_episode_results(new_results_path)
            new_summary = analyze_t3b_episodes(new_contract, new_results_path, new_source)
            new_classification = json.loads(
                (new_source / "classification_report.json").read_bytes()
            )
            new_candidates = list(new_classification["candidates"])

    merged = merge_candidates(old_candidates, new_candidates)

    # coverage gate: when new data exists the merged analysis must cover the
    # full new-freeze skeleton (a partial merge would yield a misleading
    # verdict — fail closed, never a silent partial B4)
    new_skeleton_ids = {str(row["task_id"]) for row in new_contract.skeleton}
    merged_ids = {str(cand["task_id"]) for cand in merged}
    if new_rows and merged_ids != new_skeleton_ids:
        missing = sorted(new_skeleton_ids - merged_ids)
        extra = sorted(merged_ids - new_skeleton_ids)
        raise T3bMergeError(
            f"merged coverage {len(merged_ids)} != new-freeze skeleton "
            f"{len(new_skeleton_ids)} (missing {len(missing)}, extra {len(extra)})"
        )

    combined_rows = old_filtered + new_rows
    b4_merged = compute_b4_report(merged, new_contract, combined_rows)
    per_cell_merged = compute_per_cell_report(merged)

    _atomic_write(evidence_dir / B4_MERGED_FILE, b4_merged)
    _atomic_write(evidence_dir / PER_CELL_MERGED_FILE, per_cell_merged)
    _write_jsonl(evidence_dir / CLASSIFICATION_MERGED_FILE, merged)

    summary = {
        "schema_version": 1,
        "status": "MERGED",
        "analysis_type": MERGE_ANALYSIS_TYPE,
        "old_freeze": {
            "freeze_id": str(json.loads((old_data_dir / FREEZE_FILE).read_bytes()).get("freeze_id")),
            "freeze_sha256": old_contract.freeze_sha256,
            "data_dir": str(old_data_dir),
        },
        "new_freeze": {
            "freeze_id": str(json.loads((new_data_dir / FREEZE_FILE).read_bytes()).get("freeze_id")),
            "freeze_sha256": new_contract.freeze_sha256,
            "data_dir": str(new_data_dir),
        },
        "rows": {
            "old_total": stale_stats["old_rows_total"],
            "old_excluded": stale_stats["old_rows_excluded"],
            "old_kept": stale_stats["old_rows_kept"],
            "new": len(new_rows),
            "combined": len(combined_rows),
        },
        "excluded_tasks": {
            "total": stale_stats["old_tasks_excluded"],
            "id_removed": len(stale_stats["id_removed"]["tasks"]),
            "content_changed": len(stale_stats["content_changed"]["tasks"]),
        },
        "excluded_task_ids": {
            "id_removed": stale_stats["id_removed"]["tasks"],
            "content_changed": stale_stats["content_changed"]["tasks"],
        },
        "merged_tasks": len(merged),
        "b4_verdict": b4_merged["b4_verdict"],
        "wave1_stop_loss_triggered": b4_merged["wave1_stop_loss"]["triggered"],
        "bindings": {
            "binding_id": EXPECTED_BINDING_ID,
            "config_sha256": EXPECTED_CONFIG_SHA256,
        },
        "old_source_summary": old_summary,
        "new_source_summary": new_summary,
        "zero_provider": True,
        "zero_cuda": True,
    }
    _atomic_write(evidence_dir / SUMMARY_FILE, summary)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-data-dir", type=Path, required=True)
    parser.add_argument("--old-results", type=Path, required=True)
    parser.add_argument("--new-data-dir", type=Path, required=True)
    parser.add_argument("--new-results", type=Path, default=None)
    parser.add_argument("--evidence-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = run_merge_analysis(
            args.old_data_dir,
            args.old_results,
            args.new_data_dir,
            args.new_results,
            args.evidence_dir,
        )
    except (T3bMergeError, T3bAnalyzeError) as exc:
        print(f"P5_T3B_PROBE_MERGE_ANALYZE_FAIL_CLOSED: {exc}")
        return 2
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
