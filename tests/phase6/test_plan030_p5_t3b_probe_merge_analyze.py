"""P5-T3b cross-freeze merge analyzer CPU-side regression tests (W12, F3=B).

Covers:
- the KEY regression: with zero skeleton drift between old and new data dirs
  (new = empty results), the merged B4 report is byte-identical to the frozen
  analyzer's wave-1 output — the orchestrator-verified
  ``analysis_wave1/b4_report.json`` (local copy ``/tmp/wave1_evidence``) and
  to the analyzer recomputed on the same input;
- the stale-row exclusion: freeze_v2 vs r1 removes exactly the 80 pur×Esc L1
  rows (10 tasks: 4 id-replaced + 6 content-changed) — the "2,800 有效行"
  old side the orchestrator authorized;
- fail-closed: an overlapping task_id in both sources raises; a missing new
  results file raises.

0 provider / 0 CUDA: pure CPU computation over committed + host evidence.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

import phase6.plan030_p5_t3b_probe_analyze as analyze  # noqa: E402
import phase6.plan030_p5_t3b_probe_freeze as freeze  # noqa: E402
import phase6.plan030_p5_t3b_probe_merge_analyze as merge_analyze  # noqa: E402

R1 = (
    REPO_ROOT
    / "phase6/artifacts/plan030_p5_t3b_learnability_probe_evidence"
    / "freeze"
)
V2 = (
    REPO_ROOT
    / "phase6/artifacts/plan030_p5_t3b_learnability_probe_evidence"
    / "freeze_v2"
)
WAVE1_RESULTS = Path("/tmp/wave1_evidence/episode_results_v2.jsonl")
BASELINE_B4 = Path("/tmp/wave1_evidence/b4_report.json")


def _empty_results(tmp_path: Path) -> Path:
    path = tmp_path / "empty.jsonl"
    path.write_bytes(b"")
    return path


def test_merge_old_only_reproduces_frozen_analyzer(tmp_path: Path) -> None:
    """KEY regression: old = r1 freeze + full wave-1 (2,880 rows), new = empty,
    new-data-dir = r1 (zero skeleton drift -> 0 rows excluded).  The merged B4
    must be byte-identical to the frozen analyzer's wave-1 output."""
    if not WAVE1_RESULTS.is_file():
        pytest.skip("host wave-1 evidence not present on this machine")
    out = tmp_path / "out"
    summary = merge_analyze.run_merge_analysis(
        R1, WAVE1_RESULTS, R1, _empty_results(tmp_path), out
    )
    assert summary["rows"]["old_excluded"] == 0
    assert summary["rows"]["old_kept"] == 2880
    assert summary["merged_tasks"] == 360
    b4_merged = json.loads((out / merge_analyze.B4_MERGED_FILE).read_bytes())
    # the merge tool itself ran the frozen analyzer on the same input
    old_source_b4 = json.loads(
        (out / "old_source" / "b4_report.json").read_bytes()
    )
    assert b4_merged == old_source_b4
    # orchestrator-verified historical baseline (analysis_wave1/b4_report.json)
    if BASELINE_B4.is_file():
        assert b4_merged == json.loads(BASELINE_B4.read_bytes())
    # per-cell merged equals the frozen analyzer's per-cell on the same input
    per_cell_merged = json.loads((out / merge_analyze.PER_CELL_MERGED_FILE).read_bytes())
    old_source_pc = json.loads((out / "old_source" / "per_cell_report.json").read_bytes())
    assert per_cell_merged == old_source_pc


def test_exclusion_removes_only_stale_pur_esc_l1(tmp_path: Path) -> None:
    """The freeze_v2 drift exclusion removes exactly the 80 stale pur×Esc L1
    rows (10 tasks: 4 id-replaced + 6 content-changed manual->frozen); every
    other wave-1 row is byte-identical in both skeletons and is kept."""
    if not WAVE1_RESULTS.is_file():
        pytest.skip("host wave-1 evidence not present on this machine")
    out = tmp_path / "out"
    summary = merge_analyze.run_merge_analysis(
        R1, WAVE1_RESULTS, V2, _empty_results(tmp_path), out
    )
    assert summary["rows"]["old_excluded"] == 80
    assert summary["rows"]["old_kept"] == 2800
    assert summary["excluded_tasks"]["total"] == 10
    assert summary["excluded_tasks"]["id_removed"] == 4
    assert summary["excluded_tasks"]["content_changed"] == 6
    all_excluded = (
        summary["excluded_task_ids"]["id_removed"]
        + summary["excluded_task_ids"]["content_changed"]
    )
    assert len(all_excluded) == 10
    for task_id in all_excluded:
        assert task_id.startswith("p5t3b_pur_esc_L1_")
    # old kept rows must all be pur×Esc-L1-free and cover 350 wave-1 tasks
    kept = [
        json.loads(line)
        for line in (out / "old_source" / merge_analyze.OLD_FILTERED_RESULTS)
        .read_bytes()
        .splitlines()
    ]
    assert len({r["task_id"] for r in kept}) == 350
    assert not any(
        r["cell"] == "withdrawal_for_purchase×Escalate" and r["difficulty_level"] == "L1"
        for r in kept
    )


def test_merge_conflict_fail_closed(tmp_path: Path) -> None:
    """A task_id present in BOTH old and new results must fail closed — the
    stale-row exclusion is expected to make the sources disjoint."""
    if not WAVE1_RESULTS.is_file():
        pytest.skip("host wave-1 evidence not present on this machine")
    contract = freeze.load_t3b_freeze_contract(
        V2 / freeze.FREEZE_FILE,
        V2 / freeze.SKELETON_FILE,
        V2 / freeze.SCHEDULE_FILE,
        wave1_path=V2 / freeze.WAVE1_SCHEDULE_FILE,
    )
    # pick a non-pur×Esc-L1 wave-1 task that lives in BOTH the old results and
    # the new freeze (its content is byte-identical -> never excluded)
    kept_task = None
    for row in contract.schedule:
        if row["cell"] != "withdrawal_for_purchase×Escalate" and str(row.get("wave")) == "1":
            kept_task = row
            break
    assert kept_task is not None
    conflicting = [
        {
            "schema_version": 1,
            "record_type": "p5_t3b_episode_result",
            "episode_id": kept_task["episode_id"],
            "task_id": kept_task["task_id"],
            "cell": kept_task["cell"],
            "difficulty_level": kept_task["difficulty_level"],
            "wave": 1,
            "rollout_index": kept_task["rollout_index"],
            "expected_terminal_action": kept_task["expected_terminal_action"],
            "status": "COMPLETE",
            "valid": True,
            "strict_success": 0,
            "r_complete": 0.0,
            "r_terminal": 0.5,
            "r_state": 0.5,
            "reason": "COMPLETE_PAIR_VALIDATED",
            "freeze_sha256": contract.freeze_sha256,
            "schedule_sha256": contract.schedule_sha256,
        }
    ]
    new_results = tmp_path / "new.jsonl"
    new_results.write_bytes(
        b"".join(analyze.canonical_json(r) for r in conflicting)
    )
    with pytest.raises(merge_analyze.T3bMergeError, match="BOTH old and new"):
        merge_analyze.run_merge_analysis(R1, WAVE1_RESULTS, V2, new_results, tmp_path / "out")


def test_missing_new_results_fail_closed(tmp_path: Path) -> None:
    """A --new-results path that does not exist fails closed (never treated as
    an empty merge silently)."""
    if not WAVE1_RESULTS.is_file():
        pytest.skip("host wave-1 evidence not present on this machine")
    with pytest.raises(merge_analyze.T3bMergeError, match="missing"):
        merge_analyze.run_merge_analysis(
            R1,
            WAVE1_RESULTS,
            V2,
            tmp_path / "does_not_exist.jsonl",
            tmp_path / "out",
        )
