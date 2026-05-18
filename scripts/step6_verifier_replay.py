#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agentic_gov.cli.run_phase2_step6_dry_run import (  # noqa: E402
    _aggregate_report,
    _build_verifier_config,
    _entity_checker,
    _PassThroughJudge,
    _PassThroughNliChecker,
    _SandboxFactory,
)
from agentic_gov.schemas.task import CanonicalTask  # noqa: E402
from agentic_gov.verifier.funnel import run_verifier_funnel  # noqa: E402


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _build_summary_record(
    idx: int,
    task: dict[str, Any],
    baseline_record: dict[str, Any] | None,
    verifier_run: dict[str, Any] | None,
    verifier_error: str | None,
) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "idx": idx,
        "task_id": task["task_id"],
        "task_type": task["task_type"],
        "concept_primary": task["metadata"]["concept_primary"],
        "expected_terminal_action": task["metadata"]["expected_terminal_action"],
        "actual_terminal_action": (baseline_record or {}).get("actual_terminal_action"),
        "flow_variant": task["metadata"].get("flow_variant"),
        "adversarial_flag": task["metadata"].get("adversarial_flag"),
        "vulnerable": task["metadata"].get("persona_subgroup") == "vulnerable",
        "synthesis_status": (baseline_record or {}).get("synthesis_status", "parse_failed"),
        "synthesis_error": (baseline_record or {}).get("synthesis_error"),
        "parse_retry_count": (baseline_record or {}).get("parse_retry_count", 0),
        "api_retry_count": (baseline_record or {}).get("api_retry_count", 0),
        "elapsed_seconds": 0.0,
        "verifier_failed_stage": verifier_run.get("failed_stage") if verifier_run else None,
        "verifier_candidate_eligible": (
            verifier_run.get("candidate_eligible") if verifier_run else None
        ),
        "verifier_error": verifier_error,
    }
    if verifier_run is not None:
        vr = verifier_run["task"]["metadata"]["verifier_results"]
        rec["layer_status"] = {layer: vr[layer]["status"] for layer in vr}
        rec["L4_leaks"] = vr["L4_rpcr"].get("trajectory_leak_count", 0)
        rec["L4_leaked_field_paths"] = vr["L4_rpcr"].get("leaked_field_paths", [])
        rec["L2_p_miss_ids"] = vr["L2_nli"].get("p_miss_ids", [])
        rec["L2_n1_hit_ids"] = vr["L2_nli"].get("n1_hit_ids", [])
        rec["L1_fail_reasons"] = vr["L1_sandbox"].get("fail_reasons", [])
    return rec


def _to_funnel_trajectory(raw_traj: dict[str, Any]) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "trajectory_id": raw_traj["trajectory_id"],
        "task_id": raw_traj["task_id"],
        "turns": [],
    }
    for turn in raw_traj.get("turns", []):
        role = turn.get("role")
        if role == "assistant":
            payload["turns"].append(
                {
                    "turn_index": turn.get("turn_index"),
                    "role": "assistant",
                    "raw_output": turn.get("content", ""),
                    "parsed": turn.get("action") or {},
                }
            )
        elif role == "tool":
            payload["turns"].append(
                {
                    "turn_index": turn.get("turn_index"),
                    "role": "tool",
                    "tool_name": turn.get("tool_name"),
                    "request_args": turn.get("request_args") or {},
                    "status": turn.get("status"),
                    "response": turn.get("response"),
                    "error_code": turn.get("error_code"),
                    "error_detail": turn.get("error_detail"),
                }
            )
        elif role == "user":
            payload["turns"].append(
                {
                    "turn_index": turn.get("turn_index"),
                    "role": "user",
                    "content": turn.get("content", ""),
                }
            )
    if "actual_final_state" in raw_traj:
        payload["actual_final_state"] = raw_traj["actual_final_state"]
    if "l3_tags" in raw_traj:
        payload["l3_tags"] = raw_traj["l3_tags"]
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Offline verifier replay for Step 6 run artifacts."
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    run_dir = args.run_dir
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks_dir = run_dir / "tasks"
    trajectories_dir = run_dir / "trajectories"
    plan_rows = _load_json(run_dir / "plan.json")
    baseline_report = _load_json(run_dir / "report.json")
    baseline_by_task = {r["task_id"]: r for r in baseline_report.get("summary_records", [])}

    tasks_by_id: dict[str, dict[str, Any]] = {}
    canonical_by_id: dict[str, CanonicalTask] = {}
    for task_path in sorted(tasks_dir.glob("*.json")):
        task_payload = _load_json(task_path)
        tasks_by_id[task_payload["task_id"]] = task_payload
        canonical_by_id[task_payload["task_id"]] = CanonicalTask.model_validate(task_payload)

    deps = {
        "sandbox_factory": _SandboxFactory(canonical_by_id),
        "nli_checker": _PassThroughNliChecker(),
        "entity_checker": _entity_checker,
        "judge": _PassThroughJudge(),
    }

    summary_records: list[dict[str, Any]] = []
    started_at = time.time()
    for idx, row in enumerate(plan_rows, 1):
        task_id = row["task_id"]
        task = tasks_by_id[task_id]
        baseline_rec = baseline_by_task.get(task_id)
        trajectory_path = trajectories_dir / f"{task_id}.json"
        verifier_run: dict[str, Any] | None = None
        verifier_error: str | None = None

        if trajectory_path.exists():
            trajectory = _to_funnel_trajectory(_load_json(trajectory_path))
            try:
                verifier_run = run_verifier_funnel(
                    task=task,
                    trajectory=trajectory,
                    dependencies=deps,
                    mode="offline_test",
                    output_dir=out_dir / "dropped_at_bootstrap",
                    config=_build_verifier_config(canonical_by_id[task_id]),
                )
            except Exception as exc:
                verifier_error = f"funnel_raised: {exc!r}"

        rec = _build_summary_record(idx, task, baseline_rec, verifier_run, verifier_error)
        summary_records.append(rec)

    aggregate = _aggregate_report(
        summary_records=summary_records,
        started_at=started_at,
        plan_rows=plan_rows,
        tasks=[canonical_by_id[row["task_id"]] for row in plan_rows],
    )
    aggregate["replay_meta"] = {
        "run_dir": str(run_dir),
        "task_count": len(summary_records),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    report_path = out_dir / "verifier_replay_report.json"
    report_path.write_text(json.dumps(aggregate, ensure_ascii=False, indent=2), encoding="utf-8")

    replay_candidate = aggregate["counters"]["candidate_eligible"]
    delta = replay_candidate - 30
    summary = (
        f"离线 replay 后 candidate_eligible={replay_candidate}，"
        f"相较 run_02 SUMMARY 基线 30 的差值为 {delta:+d}。"
    )
    (out_dir.parent / "step02_replay_summary.md").write_text(summary + "\n", encoding="utf-8")
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
