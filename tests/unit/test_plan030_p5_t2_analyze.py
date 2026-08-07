"""CPU unit tests for the P5-T2 result analyzer (synthetic episode inputs)."""
from __future__ import annotations

import json
from pathlib import Path

import phase6.plan030_p5_t2_headroom as headroom
import pytest
from phase6.plan030_p5_t2_analyze import (
    EPISODE_COUNT,
    T2AnalyzeError,
    analyze_t2_episodes,
)
from phase6.plan030_p5_t2_freeze import (
    DEFAULT_MANIFEST,
    DEFAULT_PACKET,
    FREEZE_FILE,
    SCHEDULE_FILE,
    SKELETON_FILE,
    load_t2_freeze_contract,
    write_t2_freeze,
)
from phase6.sr5_final_reward_v3_k8_runtime import _canonical, _sha


@pytest.fixture(scope="module")
def freeze_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    data = tmp_path_factory.mktemp("t2_freeze") / "evidence"
    write_t2_freeze(manifest_path=DEFAULT_MANIFEST, packet_path=DEFAULT_PACKET, out_dir=data)
    return data


def _result_row(
    schedule_row: dict[str, object], strict: int, r_complete: float
) -> dict[str, object]:
    row: dict[str, object] = {
        "schema_version": 1,
        "record_type": "p5_t2_episode_result",
        "episode_id": schedule_row["episode_id"],
        "task_id": schedule_row["task_id"],
        "rollout_index": schedule_row["rollout_index"],
        "episode_row_sha256": schedule_row.get("episode_row_sha256"),
        "episode_seed": schedule_row.get("episode_seed"),
        "expected_terminal_action": schedule_row["expected_terminal_action"],
        "status": "COMPLETE",
        "valid": True,
        "strict_success": strict,
        "r_complete": r_complete,
        "r_terminal": 1.0 if strict else 0.0,
        "r_state": r_complete,
        "pair_seed": 0,
        "reason": "COMPLETE_PAIR_VALIDATED",
        "freeze_sha256": "0" * 64,
        "schedule_sha256": "0" * 64,
        "binding_id": "sr5-final-prepared-pool-k8-v3-r1",
        "config_sha256": "5482babb477eec3a03f5a97884bb1c49fed555a42bc195269ece0bfc9669aba9",
    }
    row["result_row_sha256"] = _sha(_canonical(row))
    return row


def _infra_row(schedule_row: dict[str, object], reason: str) -> dict[str, object]:
    row: dict[str, object] = {
        "schema_version": 1,
        "record_type": "p5_t2_episode_result",
        "episode_id": schedule_row["episode_id"],
        "task_id": schedule_row["task_id"],
        "rollout_index": schedule_row["rollout_index"],
        "episode_row_sha256": schedule_row.get("episode_row_sha256"),
        "episode_seed": schedule_row.get("episode_seed"),
        "expected_terminal_action": schedule_row["expected_terminal_action"],
        "status": "INFRA_FAILURE",
        "valid": False,
        "strict_success": None,
        "r_complete": None,
        "r_terminal": None,
        "r_state": None,
        "reason": reason,
        "freeze_sha256": "0" * 64,
        "schedule_sha256": "0" * 64,
        "binding_id": "sr5-final-prepared-pool-k8-v3-r1",
        "config_sha256": "5482babb477eec3a03f5a97884bb1c49fed555a42bc195269ece0bfc9669aba9",
    }
    row["result_row_sha256"] = _sha(_canonical(row))
    return row


def _write_results(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_bytes(b"".join(_canonical(row) for row in rows))


def _synthetic_episodes(
    freeze_dir: Path,
    *,
    pattern: str = "all_success",
    drop: str | None = None,
    bad_strict: str | None = None,
    bad_complete: str | None = None,
    foreign_task: str | None = None,
    infra_task: str | None = None,
) -> list[dict[str, object]]:
    contract = load_t2_freeze_contract(
        freeze_dir / FREEZE_FILE, freeze_dir / SKELETON_FILE, freeze_dir / SCHEDULE_FILE
    )
    rows: list[dict[str, object]] = []
    by_task: dict[str, list[dict[str, object]]] = {}
    task_target: dict[str, int] = {}
    for schedule_row in contract.schedule:
        task_id = str(schedule_row["task_id"])
        strict: int
        if pattern == "all_success":
            strict = 1
        elif pattern == "all_fail":
            strict = 0
        elif pattern == "patterned":
            if task_id not in task_target:
                task_target[task_id] = len(by_task) % 9
            strict = 1 if int(schedule_row["rollout_index"]) < task_target[task_id] else 0
        else:
            raise AssertionError(f"unknown pattern {pattern}")
        if bad_complete == task_id:
            row = _result_row(schedule_row, strict, 0.5)
        else:
            row = _result_row(schedule_row, strict, 1.0 if strict else 0.0)
        if bad_strict == task_id:
            row = dict(row)
            row["strict_success"] = 2
            row["result_row_sha256"] = _sha(_canonical(row))
        if foreign_task is not None and str(row["task_id"]) == foreign_task:
            row = dict(row)
            row["task_id"] = "NOT_IN_FREEZE"
            row["result_row_sha256"] = _sha(_canonical(row))
        if (
            infra_task is not None
            and str(row["task_id"]) == infra_task
            and int(str(row["rollout_index"])) == 7
        ):
            row = _infra_row(schedule_row, "REJECTED:test")
        by_task.setdefault(task_id, []).append(row)
        rows.append(row)
    if drop is not None:
        rows = [row for row in rows if str(row["episode_id"]) != drop]
    return rows


def test_all_success_classification(freeze_dir: Path, tmp_path: Path) -> None:
    rows = _synthetic_episodes(freeze_dir, pattern="all_success")
    results_path = tmp_path / "episode_results.jsonl"
    _write_results(results_path, rows)
    out = tmp_path / "analysis"
    result = analyze_t2_episodes(
        episodes_jsonl=results_path, freeze_dir=freeze_dir, out_dir=out
    )
    report = result["classification_report"]
    assert report["candidate_count"] == 144
    assert report["classification_counts"]["saturated"] == 144
    assert report["classification_counts"]["dead_pool"] == 0
    assert all(row["r_complete_one_count"] == 8 for row in report["candidates"])
    assert all(row["reason"] == "EXACT_COMPLETE_K8" for row in report["candidates"])
    assert (out / "classification_report.json").is_file()
    assert (out / "per_cell_report.json").is_file()
    assert (out / "summary.json").is_file()


def test_all_fail_classification(freeze_dir: Path, tmp_path: Path) -> None:
    rows = _synthetic_episodes(freeze_dir, pattern="all_fail")
    results_path = tmp_path / "episode_results.jsonl"
    _write_results(results_path, rows)
    out = tmp_path / "analysis"
    report = analyze_t2_episodes(
        episodes_jsonl=results_path, freeze_dir=freeze_dir, out_dir=out
    )["classification_report"]
    assert report["classification_counts"]["dead_pool"] == 144
    assert all(row["r_complete_one_count"] == 0 for row in report["candidates"])


def test_patterned_mixed_counts(freeze_dir: Path, tmp_path: Path) -> None:
    rows = _synthetic_episodes(freeze_dir, pattern="patterned")
    results_path = tmp_path / "episode_results.jsonl"
    _write_results(results_path, rows)
    out = tmp_path / "analysis"
    report = analyze_t2_episodes(
        episodes_jsonl=results_path, freeze_dir=freeze_dir, out_dir=out
    )["classification_report"]
    counts = {str(row["r_complete_one_count"]) for row in report["candidates"]}
    assert counts == {str(value) for value in range(9)}
    # Task ordinals 0 / 4 / 8 in frozen schedule order -> counts 0 / 4 / 8.
    contract = load_t2_freeze_contract(
        freeze_dir / FREEZE_FILE, freeze_dir / SKELETON_FILE, freeze_dir / SCHEDULE_FILE
    )
    ordered = [str(row["task_id"]) for row in contract.skeleton]
    assert len(ordered) == 144
    by_task = {str(row["task_id"]): row for row in report["candidates"]}
    assert by_task[ordered[0]]["r_complete_one_count"] == 0
    assert by_task[ordered[0]]["classification"] == "dead_pool"
    assert by_task[ordered[4]]["r_complete_one_count"] == 4
    assert by_task[ordered[4]]["classification"] == "learnable_band"
    assert by_task[ordered[8]]["r_complete_one_count"] == 8
    assert by_task[ordered[8]]["classification"] == "saturated"


def test_missing_episode_raises(freeze_dir: Path, tmp_path: Path) -> None:
    rows = _synthetic_episodes(
        freeze_dir, pattern="all_success", drop="P5-T2:p5t3a_abq_esc_L1_0_0_00:0"
    )
    results_path = tmp_path / "episode_results.jsonl"
    _write_results(results_path, rows)
    with pytest.raises(T2AnalyzeError, match="episode results must be exactly 1152 rows"):
        analyze_t2_episodes(
            episodes_jsonl=results_path, freeze_dir=freeze_dir, out_dir=tmp_path / "analysis"
        )


def test_task_with_seven_rows_raises(freeze_dir: Path, tmp_path: Path) -> None:
    rows = _synthetic_episodes(freeze_dir, pattern="all_fail")
    # Re-bind the first episode's task_id to a different frozen task: task A
    # now has 7 rows, task B has 9; all episode_ids stay unique and valid.
    removed = dict(rows[0])
    removed["task_id"] = "p5t3a_abq_esc_L1_1_0_00"
    removed["result_row_sha256"] = _sha(_canonical(removed))
    rows[0] = removed
    results_path = tmp_path / "episode_results.jsonl"
    _write_results(results_path, rows)
    assert len(rows) == EPISODE_COUNT
    with pytest.raises(T2AnalyzeError, match="has 7 episode rows, expected 8"):
        analyze_t2_episodes(
            episodes_jsonl=results_path, freeze_dir=freeze_dir, out_dir=tmp_path / "analysis"
        )


def test_non_01_strict_success_raises(freeze_dir: Path, tmp_path: Path) -> None:
    rows = _synthetic_episodes(
        freeze_dir, pattern="all_success", bad_strict="p5t3a_abq_esc_L1_0_0_00"
    )
    results_path = tmp_path / "episode_results.jsonl"
    _write_results(results_path, rows)
    with pytest.raises(T2AnalyzeError, match="strict_success must be 0 or 1"):
        analyze_t2_episodes(
            episodes_jsonl=results_path, freeze_dir=freeze_dir, out_dir=tmp_path / "analysis"
        )


def test_foreign_task_id_raises(freeze_dir: Path, tmp_path: Path) -> None:
    rows = _synthetic_episodes(
        freeze_dir, pattern="all_success", foreign_task="p5t3a_abq_esc_L1_0_0_00"
    )
    results_path = tmp_path / "episode_results.jsonl"
    _write_results(results_path, rows)
    with pytest.raises(T2AnalyzeError, match="task set drifts from freeze skeleton"):
        analyze_t2_episodes(
            episodes_jsonl=results_path, freeze_dir=freeze_dir, out_dir=tmp_path / "analysis"
        )


def test_strict_success_requires_complete(freeze_dir: Path, tmp_path: Path) -> None:
    rows = _synthetic_episodes(
        freeze_dir, pattern="all_success", bad_complete="p5t3a_abq_esc_L1_0_0_00"
    )
    results_path = tmp_path / "episode_results.jsonl"
    _write_results(results_path, rows)
    with pytest.raises(T2AnalyzeError, match=r"strict_success=1 requires r_complete == 1.0"):
        analyze_t2_episodes(
            episodes_jsonl=results_path, freeze_dir=freeze_dir, out_dir=tmp_path / "analysis"
        )


def test_infra_failure_marks_unknown(freeze_dir: Path, tmp_path: Path) -> None:
    rows = _synthetic_episodes(
        freeze_dir, pattern="all_success", infra_task="p5t3a_abq_esc_L1_0_0_00"
    )
    results_path = tmp_path / "episode_results.jsonl"
    _write_results(results_path, rows)
    out = tmp_path / "analysis"
    report = analyze_t2_episodes(
        episodes_jsonl=results_path, freeze_dir=freeze_dir, out_dir=out
    )["classification_report"]
    by_task = {str(row["task_id"]): row for row in report["candidates"]}
    assert by_task["p5t3a_abq_esc_L1_0_0_00"]["classification"] == "UNKNOWN"
    assert by_task["p5t3a_abq_esc_L1_0_0_00"]["r_complete_one_count"] is None
    assert by_task["p5t3a_abq_esc_L1_0_0_00"]["valid_unique_episode_count"] == 7
    assert by_task["p5t3a_abq_esc_L1_0_0_00"]["reason"] == "INCOMPLETE_K8"
    # Downstream fail-closed: headroom refuses an incomplete report.
    with pytest.raises(headroom.HeadroomError):
        headroom.load_probe_results(out / "classification_report.json")


def test_headroom_consumes_classification_report(freeze_dir: Path, tmp_path: Path) -> None:
    rows = _synthetic_episodes(freeze_dir, pattern="patterned")
    results_path = tmp_path / "episode_results.jsonl"
    _write_results(results_path, rows)
    out = tmp_path / "analysis"
    analyze_t2_episodes(episodes_jsonl=results_path, freeze_dir=freeze_dir, out_dir=out)
    loaded = headroom.load_probe_results(out / "classification_report.json")
    assert loaded["n_tasks"] == 144
    assert loaded["k"] == 8
    first = loaded["rows"][0]
    assert first["task_id"] == "p5t3a_abq_esc_L1_0_0_00"
    assert first["difficulty_level"] == "L1"
    assert first["family_id"] is not None
    analysis = headroom.analyze_headroom(loaded)
    assert len(analysis["per_cell"]) == 12
    assert analysis["kill_point"]["non_finish_cell_count"] == 8


def test_per_cell_report_difficulty_distribution(freeze_dir: Path, tmp_path: Path) -> None:
    rows = _synthetic_episodes(freeze_dir, pattern="patterned")
    results_path = tmp_path / "episode_results.jsonl"
    _write_results(results_path, rows)
    out = tmp_path / "analysis"
    per_cell = analyze_t2_episodes(
        episodes_jsonl=results_path, freeze_dir=freeze_dir, out_dir=out
    )["per_cell_report"]
    cells = per_cell["cells"]
    assert len(cells) == 12
    cell = cells["account_balance_query×Escalate"]
    assert cell["n_tasks"] == 12
    for difficulty in ("L1", "L2", "L3"):
        assert cell["per_difficulty"][difficulty]["n_tasks"] == 4
    assert cell["overall"]["n_tasks"] == 12
    assert cell["overall"]["complete_k8"] == 12


def test_summary_self_hash_and_binding(freeze_dir: Path, tmp_path: Path) -> None:
    rows = _synthetic_episodes(freeze_dir, pattern="all_success")
    results_path = tmp_path / "episode_results.jsonl"
    _write_results(results_path, rows)
    out = tmp_path / "analysis"
    result = analyze_t2_episodes(
        episodes_jsonl=results_path, freeze_dir=freeze_dir, out_dir=out
    )
    summary = json.loads((out / "summary.json").read_bytes())
    without = {key: value for key, value in summary.items() if key != "self_sha256"}
    assert summary["self_sha256"] == _sha(_canonical(without).rstrip(b"\n"))
    assert summary["binding_id"] == "sr5-final-prepared-pool-k8-v3-r1"
    assert summary["config_sha256"] == "5482babb477eec3a03f5a97884bb1c49fed555a42bc195269ece0bfc9669aba9"
    assert summary["provider_calls"] == 0
    assert summary["k8_executed"] is False
    assert summary["classification_counts"]["saturated"] == 144
    assert result["summary"]["self_sha256"] == summary["self_sha256"]
