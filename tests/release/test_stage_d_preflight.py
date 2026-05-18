from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from agentic_gov.release import ReleaseContractError
from agentic_gov.release.preflight import build_stage_d_preflight_report


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )


def _usage(task_id: str, usage_intent: str, *, train: bool, eval_: bool = False) -> dict[str, Any]:
    return {
        "task_id": task_id,
        "trajectory_id": f"traj_{task_id}",
        "run_stage": "stage_c_gate_frozen",
        "planned_usage_intent": "unassigned",
        "usage_intent": usage_intent,
        "manual_reviewed": False,
        "used_for_threshold_tuning": False,
        "used_for_prompt_tuning": False,
        "used_for_llm_adjudicator_tuning": False,
        "eligible_for_training": train,
        "eligible_for_eval": eval_,
        "analysis_flags": {"verifier_failed_stage": None},
    }


def _verifier_results(*, l2_stage: str = "frozen") -> dict[str, Any]:
    base = {
        "passed": True,
        "fail_reasons": [],
        "fail_reason_codes": [],
        "status": "passed",
    }
    return {
        "L0_format": dict(base),
        "L1_sandbox": dict(base),
        "L2_nli": {**base, "stage": l2_stage, "threshold_version": "frozen_v1"},
        "L4_rpcr": dict(base),
        "L5_judge": dict(base),
    }


def _task(task_id: str, *, l2_stage: str = "frozen", **metadata: Any) -> dict[str, Any]:
    md = {
        "concept_primary": "DC-01",
        "belief_grounding": "aligned",
        "adversarial_flag": None,
        "pair_id": None,
        "pair_side": None,
        "naturalization_of": None,
        "verifier_results": _verifier_results(l2_stage=l2_stage),
    }
    md.update(metadata)
    return {
        "task_id": task_id,
        "task_type": "account_balance_query",
        "metadata": md,
    }


def _materialize_run(run_dir: Path, *, train_l2_stage: str = "frozen") -> None:
    _write_jsonl(
        run_dir / "usage_metadata.jsonl",
        [
            _usage("train_001", "train_candidate", train=True),
            _usage("cal_001", "calibration", train=True),
            _usage("holdout_001", "holdout", train=False, eval_=True),
            _usage("reg_001", "regression", train=False),
        ],
    )
    _write_json(
        run_dir / "step7_minigate" / "verifier" / "train_001.json",
        {"task": _task("train_001", l2_stage=train_l2_stage)},
    )
    _write_json(
        run_dir / "step7_minigate" / "verifier" / "cal_001.json",
        {"task": _task("cal_001")},
    )
    _write_json(
        run_dir / "step7_minigate" / "verifier" / "holdout_001.json",
        {"task": _task("holdout_001")},
    )
    _write_json(
        run_dir / "step7_minigate" / "verifier" / "reg_001.json",
        {"task": _task("reg_001")},
    )


def test_stage_d_preflight_writes_partial_stream1_preview_without_calibration(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "run"
    out_dir = tmp_path / "preflight"
    _materialize_run(run_dir)

    report = build_stage_d_preflight_report(run_dir=run_dir, out_dir=out_dir)

    assert report["status"] == "passed"
    assert report["ready_for_stage_d_full_synthesis"] is True
    assert report["current_counts"]["clean_train_candidate_rows"] == 1
    assert report["isolation_checks"]["calibration_rows_excluded_from_train_preview"] == 1
    main_preview = out_dir / "stream1_preview" / "agent_sft_main.jsonl"
    rows = [json.loads(line) for line in main_preview.read_text(encoding="utf-8").splitlines()]
    assert [row["task_id"] for row in rows] == ["train_001"]
    assert (out_dir / "stage_d_preflight_report.yaml").exists()


def test_stage_d_preflight_blocks_bootstrap_l2_training_candidate(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    _materialize_run(run_dir, train_l2_stage="bootstrap")

    report = build_stage_d_preflight_report(run_dir=run_dir, write_artifacts=False)

    assert report["status"] == "blocked"
    assert report["ready_for_stage_d_full_synthesis"] is False
    assert any("bootstrap" in issue for issue in report["blocking_issues"])


def test_stage_d_preflight_rejects_duplicate_usage_rows(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    _write_jsonl(
        run_dir / "usage_metadata.jsonl",
        [
            _usage("dup", "train_candidate", train=True),
            _usage("dup", "train_candidate", train=True),
        ],
    )

    with pytest.raises(ReleaseContractError, match="duplicate task_id"):
        build_stage_d_preflight_report(run_dir=run_dir, write_artifacts=False)
