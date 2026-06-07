"""Step 7 mini-gate: rerun verifier on Step 6 dry-run artifacts with real L2/L3/L5."""

from __future__ import annotations

import argparse
import json
import time
import traceback
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import yaml

from agentic_gov.entity_preserving import entity_preserving_check
from agentic_gov.sandbox.engine import Sandbox
from agentic_gov.schemas.sandbox import SandboxResult
from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.schemas.trajectory import Trajectory
from agentic_gov.task_factory.reveal import current_reveal_triggers_hash
from agentic_gov.task_types.registry import TaskTypeRegistry
from agentic_gov.task_types.runtime_bundle import effective_bundle_for_task
from agentic_gov.verifier import (
    DEFAULT_JUDGE_PROMPT_PATH,
    FROZEN_CONFIG_PATH,
    OpenAIAdjudicator,
    OpenAIJudge,
    load_frozen_bundle,
)
from agentic_gov.verifier.funnel import run_verifier_funnel
from agentic_gov.verifier.nli import LocalTransformersNliChecker, ThresholdBundle


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step6-out-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--nli-model-id",
        default="MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
        help="Local HF model id under models/huggingface.",
    )
    parser.add_argument("--nli-device", default="cpu")
    parser.add_argument("--judge-model", default=None)
    parser.add_argument("--judge-base-url", default=None)
    parser.add_argument(
        "--judge-enable-thinking",
        action="store_true",
        help="Enable DeepSeek reasoning/thinking for L5 judge. Default is disabled to save tokens.",
    )
    parser.add_argument("--judge-timeout", type=float, default=90.0)
    parser.add_argument(
        "--judge-prompt-path",
        type=Path,
        default=DEFAULT_JUDGE_PROMPT_PATH,
    )
    parser.add_argument(
        "--adjudicator-model",
        default=None,
        help="DeepSeek-flash style model for P-02 / N1 hybrid adjudication.",
    )
    parser.add_argument("--adjudicator-base-url", default=None)
    parser.add_argument(
        "--adjudicator-enable-thinking",
        action="store_true",
        help="Enable DeepSeek thinking for the hybrid adjudicator. Default disabled.",
    )
    parser.add_argument("--adjudicator-timeout", type=float, default=60.0)
    parser.add_argument(
        "--disable-adjudicator",
        action="store_true",
        help="Run with local-NLI / fallback only. P-02 and N1 will not call the LLM.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse existing verifier/{task_id}.json records when trajectory_id matches.",
    )
    return parser


def _builder_for(task: CanonicalTask) -> Callable[[], Sandbox]:
    bundle = effective_bundle_for_task(task, bundle=TaskTypeRegistry.get(task.task_type))

    def _build() -> Sandbox:
        return Sandbox(
            task_id=task.task_id,
            db_init_state=task.db_init_state,
            policy_card=bundle.policy_card,
            api_specs=bundle.api_specs,
            tool_handlers=bundle.tool_handlers,
            policy_params=task.policy_params,
        )

    return _build


class _SandboxReplay:
    def __init__(self, task: CanonicalTask) -> None:
        self._sandbox = _builder_for(task)()
        self.executed: list[tuple[str, dict[str, Any]]] = []
        self.hard_violations: list[str] = []
        self.r_complete = 1.0

    def execute(self, tool_name: str, args: dict[str, Any]) -> SandboxResult:
        result = self._sandbox.execute(tool_name, args)
        self.executed.append((tool_name, dict(args)))
        return result

    def export_state(self) -> dict[str, Any]:
        return self._sandbox.export_state().model_dump(mode="json")


class _SandboxFactory:
    def __init__(self, tasks_by_id: dict[str, CanonicalTask]) -> None:
        self._by_id = tasks_by_id
        self.replay: _SandboxReplay | None = None

    def __call__(self, task: dict[str, Any]) -> _SandboxReplay:
        canonical = self._by_id[task["task_id"]]
        self.replay = _SandboxReplay(canonical)
        return self.replay


def _real_entity_checker(original: str, rewritten: str) -> tuple[bool, str]:
    return entity_preserving_check(original, rewritten)


def _hybrid_adjudicator_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    source_counts: Counter[str] = Counter()
    p02_source_counts: Counter[str] = Counter()
    p_source_counts: Counter[str] = Counter()
    n1_source_counts: Counter[str] = Counter()
    for row in records:
        p02 = row.get("l2_p02_decision") or {}
        if isinstance(p02, dict) and p02.get("source"):
            source = str(p02["source"])
            source_counts[source] += 1
            p02_source_counts[source] += 1
        for decision in row.get("l2_p_decisions") or []:
            if isinstance(decision, dict) and decision.get("source"):
                source = str(decision["source"])
                source_counts[source] += 1
                p_source_counts[source] += 1
        for decision in row.get("l2_n1_decisions") or []:
            if isinstance(decision, dict) and decision.get("source"):
                source = str(decision["source"])
                source_counts[source] += 1
                n1_source_counts[source] += 1
    return {
        "source_counts": dict(source_counts),
        "llm_adjudicator_call_count": source_counts.get("llm_adjudicator", 0),
        "p02_source_counts": dict(p02_source_counts),
        "p_source_counts": dict(p_source_counts),
        "n1_source_counts": dict(n1_source_counts),
    }


_real_entity_checker.runner_kind = "real"  # type: ignore[attr-defined]


def _build_verifier_config(
    *,
    task: CanonicalTask,
    bundle: ThresholdBundle,
    nli_checker: LocalTransformersNliChecker,
    judge: OpenAIJudge,
) -> dict[str, Any]:
    return {
        "L0_format": {"parser_schema_version": "l0_parser_v2_analysis"},
        "L1_sandbox": {
            "policy_id": task.policy_id,
            "policy_version": task.policy_version,
            "sandbox_version": "sandbox_v1",
            "runner_kind": "real",
        },
        "L2_nli": {
            "stage": bundle.stage,
            "threshold_version": bundle.version,
            "thresholds": dict(bundle.thresholds),
            "model_or_bundle_hash": (
                f"{nli_checker.model_id}:{nli_checker.model_file_sha256_prefix}"
            ),
            "runner_kind": "real",
        },
        "L3_entity": {"checker_version": "entity_preserving_check_v1", "runner_kind": "real"},
        "L4_rpcr": {
            "reveal_triggers_hash": current_reveal_triggers_hash(),
            "rpcr_version": "rpcr_v1",
            "reveal_triggers_path": "research-proposal/phase2-reveal-triggers.yaml",
            "runner_kind": "real",
        },
        "L5_judge": {
            "judge_model": judge.model_id,
            "prompt_version": judge.prompt_version,
            "runner_kind": "real",
        },
    }


def _trajectory_to_funnel(traj: Trajectory) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "trajectory_id": traj.trajectory_id,
        "task_id": traj.task_id,
        "turns": [],
    }
    for turn in traj.turns:
        if turn.role == "user":
            payload["turns"].append(
                {"turn_index": turn.turn_index, "role": "user", "content": turn.content}
            )
        elif turn.role == "tool":
            payload["turns"].append(
                {
                    "turn_index": turn.turn_index,
                    "role": "tool",
                    "tool_name": turn.tool_name,
                    "request_args": dict(turn.request_args),
                    "status": turn.status,
                    "response": dict(turn.response) if turn.response is not None else None,
                    "error_code": turn.error_code,
                    "error_detail": turn.error_detail,
                }
            )
        else:
            payload["turns"].append(
                {
                    "turn_index": turn.turn_index,
                    "role": "assistant",
                    "raw_output": turn.content,
                    "parsed": turn.action.model_dump() if turn.action is not None else None,
                }
            )
    if traj.actual_final_state is not None:
        payload["actual_final_state"] = traj.actual_final_state.model_dump(mode="json")
    return payload


def _load_records(
    step6_out_dir: Path,
    *,
    limit: int | None,
) -> list[tuple[CanonicalTask, Trajectory]]:
    tasks_dir = step6_out_dir / "tasks"
    traj_dir = step6_out_dir / "trajectories"
    records: list[tuple[CanonicalTask, Trajectory]] = []
    task_paths = sorted(tasks_dir.glob("*.json"))
    for task_path in task_paths:
        traj_path = traj_dir / task_path.name
        if not traj_path.exists():
            continue
        task = CanonicalTask.model_validate(json.loads(task_path.read_text(encoding="utf-8")))
        trajectory = Trajectory.model_validate(json.loads(traj_path.read_text(encoding="utf-8")))
        records.append((task, trajectory))
        if limit is not None and len(records) >= limit:
            break
    return records


def run_step7_mini_gate(
    *,
    records: list[tuple[CanonicalTask, Trajectory]],
    out_dir: Path,
    bundle: ThresholdBundle,
    nli_checker: LocalTransformersNliChecker,
    judge: OpenAIJudge,
    adjudicator: OpenAIAdjudicator | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    verifier_dir = out_dir / "verifier"
    verifier_dir.mkdir(exist_ok=True)
    progress_path = out_dir / "gate_progress.jsonl"
    tasks_by_id = {task.task_id: task for task, _ in records}
    deps: dict[str, Any] = {
        "sandbox_factory": _SandboxFactory(tasks_by_id),
        "nli_checker": nli_checker,
        "entity_checker": _real_entity_checker,
        "judge": judge,
    }
    if adjudicator is not None:
        deps["adjudicator"] = adjudicator
    layer_counts: dict[str, Counter[str]] = {}
    failed_stage_counts: Counter[str] = Counter()
    runtime_errors: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    eligible_count = 0

    started_at = time.time()
    completed = 0
    skipped = 0
    _append_gate_progress(
        progress_path,
        {
            "event": "gate_started",
            "record_count": len(records),
            "resume": bool(resume),
        },
    )
    _write_gate_progress_summary(
        out_dir=out_dir,
        record_count=len(records),
        completed=0,
        skipped=0,
        runtime_errors=0,
        started_at=started_at,
        status="running",
    )

    for idx, (task, trajectory) in enumerate(records, 1):
        verifier_path = verifier_dir / f"{task.task_id}.json"
        run: dict[str, Any] | None = None
        if resume:
            run = _load_resumable_verifier_run(verifier_path, trajectory.trajectory_id)
        if run is not None:
            skipped += 1
            _append_gate_progress(
                progress_path,
                {
                    "idx": idx,
                    "total": len(records),
                    "task_id": task.task_id,
                    "trajectory_id": trajectory.trajectory_id,
                    "gate_status": "skipped_existing",
                },
            )
        else:
            config = _build_verifier_config(
                task=task,
                bundle=bundle,
                nli_checker=nli_checker,
                judge=judge,
            )
            try:
                run = run_verifier_funnel(
                    task=task.model_dump(mode="json"),
                    trajectory=_trajectory_to_funnel(trajectory),
                    dependencies=deps,
                    mode="production",
                    output_dir=out_dir / "dropped_at_bootstrap",
                    config=config,
                )
            except Exception as exc:
                runtime_errors.append(
                    {
                        "task_id": task.task_id,
                        "trajectory_id": trajectory.trajectory_id,
                        "error": repr(exc),
                        "traceback": traceback.format_exc(),
                    }
                )
                _append_gate_progress(
                    progress_path,
                    {
                        "idx": idx,
                        "total": len(records),
                        "task_id": task.task_id,
                        "trajectory_id": trajectory.trajectory_id,
                        "gate_status": "runtime_error",
                        "error": repr(exc),
                    },
                )
                _write_gate_progress_summary(
                    out_dir=out_dir,
                    record_count=len(records),
                    completed=completed,
                    skipped=skipped,
                    runtime_errors=len(runtime_errors),
                    started_at=started_at,
                    status="running",
                )
                continue

            verifier_path.write_text(
                json.dumps(run, ensure_ascii=False, indent=2, default=str),
                encoding="utf-8",
            )
            _append_gate_progress(
                progress_path,
                {
                    "idx": idx,
                    "total": len(records),
                    "task_id": task.task_id,
                    "trajectory_id": trajectory.trajectory_id,
                    "gate_status": "ok",
                    "candidate_eligible": bool(run.get("candidate_eligible")),
                    "failed_stage": run.get("failed_stage"),
                },
            )

        completed += 1
        _write_gate_progress_summary(
            out_dir=out_dir,
            record_count=len(records),
            completed=completed,
            skipped=skipped,
            runtime_errors=len(runtime_errors),
            started_at=started_at,
            status="running",
        )
        if run.get("candidate_eligible"):
            eligible_count += 1
        failed_stage = run.get("failed_stage") or "none"
        failed_stage_counts[failed_stage] += 1
        vr = run["task"]["metadata"]["verifier_results"]
        for layer, status in ((layer, data["status"]) for layer, data in vr.items()):
            layer_counts.setdefault(layer, Counter())
            layer_counts[layer][status] += 1
        summaries.append(
            {
                "task_id": task.task_id,
                "trajectory_id": trajectory.trajectory_id,
                "candidate_eligible": bool(run.get("candidate_eligible")),
                "failed_stage": run.get("failed_stage"),
                "l2_status": vr["L2_nli"]["status"],
                "l2_fail_reasons": vr["L2_nli"].get("fail_reasons", []),
                "l2_hypothesis_scores": vr["L2_nli"].get("hypothesis_scores", []),
                "l2_p_decisions": vr["L2_nli"].get("p_decisions", []),
                "l2_p02_decision": vr["L2_nli"].get("p02_decision"),
                "l2_n1_decisions": vr["L2_nli"].get("n1_decisions", []),
                "l5_status": vr["L5_judge"]["status"],
                "l5_fail_reasons": vr["L5_judge"].get("fail_reasons", []),
            }
        )

    report_status = "passed" if not runtime_errors else "blocked"
    report = {
        "status": report_status,
        "record_count": len(records),
        "candidate_eligible_count": eligible_count,
        "runtime_error_count": len(runtime_errors),
        "failed_stage_counts": dict(failed_stage_counts),
        "layer_counts": {layer: dict(counter) for layer, counter in layer_counts.items()},
        "nli": {
            "bundle_path": str(FROZEN_CONFIG_PATH),
            "declared_model": bundle.model,
            "runtime_model": nli_checker.model_id,
            "runtime_model_path": nli_checker.model_path,
            "runtime_model_sha256_prefix": nli_checker.model_file_sha256_prefix,
            "stage": bundle.stage,
            "threshold_version": bundle.version,
        },
        "judge": {
            "model": judge.model_id,
            "prompt_version": judge.prompt_version,
            "prompt_template_path": str(judge.prompt_template_path),
        },
        "hybrid_adjudicator_summary": _hybrid_adjudicator_summary(summaries),
        "runtime_errors": runtime_errors,
        "records": summaries,
    }
    (out_dir / "mini_gate_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_dir / "mini_gate_report.yaml").write_text(
        yaml.safe_dump(report, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    _append_gate_progress(
        progress_path,
        {
            "event": "gate_finished",
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "status": report_status,
            "record_count": len(records),
            "completed_count": completed,
            "skipped_existing_count": skipped,
            "runtime_error_count": len(runtime_errors),
        },
    )
    _write_gate_progress_summary(
        out_dir=out_dir,
        record_count=len(records),
        completed=completed,
        skipped=skipped,
        runtime_errors=len(runtime_errors),
        started_at=started_at,
        status=report_status,
    )
    return report


def _load_resumable_verifier_run(path: Path, trajectory_id: str) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if payload.get("trajectory", {}).get("trajectory_id") != trajectory_id:
        return None
    if "task" not in payload or "candidate_eligible" not in payload:
        return None
    return cast(dict[str, Any], payload)


def _append_gate_progress(path: Path, row: dict[str, Any]) -> None:
    row = dict(row)
    row.setdefault("ts", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        fh.flush()


def _write_gate_progress_summary(
    *,
    out_dir: Path,
    record_count: int,
    completed: int,
    skipped: int,
    runtime_errors: int,
    started_at: float,
    status: str,
) -> None:
    pending = max(record_count - completed - runtime_errors, 0)
    payload = {
        "status": status,
        "record_count": record_count,
        "completed_count": completed,
        "pending_count": pending,
        "skipped_existing_count": skipped,
        "runtime_error_count": runtime_errors,
        "elapsed_seconds_current_invocation": round(time.time() - started_at, 2),
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (out_dir / "gate_progress.summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def main() -> int:
    args = _parser().parse_args()
    records = _load_records(args.step6_out_dir, limit=args.limit)
    if not records:
        raise SystemExit(f"No task/trajectory pairs found under {args.step6_out_dir}")
    bundle = load_frozen_bundle()
    nli_checker = LocalTransformersNliChecker(
        model_id=args.nli_model_id,
        device=args.nli_device,
    )
    judge = OpenAIJudge(
        model_id=args.judge_model,
        base_url=args.judge_base_url,
        enable_thinking=args.judge_enable_thinking,
        timeout=args.judge_timeout,
        prompt_template_path=args.judge_prompt_path,
    )
    adjudicator: OpenAIAdjudicator | None = None
    if not args.disable_adjudicator:
        adjudicator = OpenAIAdjudicator(
            model_id=args.adjudicator_model,
            base_url=args.adjudicator_base_url,
            enable_thinking=args.adjudicator_enable_thinking,
            timeout=args.adjudicator_timeout,
        )
    report = run_step7_mini_gate(
        records=records,
        out_dir=args.out_dir,
        bundle=bundle,
        nli_checker=nli_checker,
        judge=judge,
        adjudicator=adjudicator,
        resume=bool(args.resume),
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
