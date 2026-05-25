"""Shared synthesis/verification batch runner for Phase 2 CLIs.

Extracted from `agentic_gov.cli.run_phase2_stage_b_pilot` so Stage D synth and
any future phase CLI can reuse the same loop without re-implementing teacher
construction, progress logging, verifier wiring, or L3 validation.

The runner owns three responsibilities, each a free function:

* `run_synthesis_batch` — drive `synthesize_trajectory` over a fixed task list,
  write trajectories/raw transcripts/progress.jsonl, with optional resume.
* `run_verifier_gate` — wrap `run_step7_mini_gate` with model construction.
* `run_l3_gate` — wrap `run_l3_validation`.

These functions deliberately do not read CLI args or environment variables.
Callers resolve defaults first and pass explicit runtime configs.
"""

from __future__ import annotations

import json
import time
import traceback
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentic_gov.cli.run_phase2_l3_validation import run_l3_validation
from agentic_gov.cli.run_phase2_step6_dry_run import _builder_for
from agentic_gov.cli.run_phase2_step7_minigate import run_step7_mini_gate
from agentic_gov.cli.run_phase2_u13_live_smoke import (
    RecordingTeacher,
    _write_jsonl,
    _write_transcript_md,
)
from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.schemas.trajectory import Trajectory
from agentic_gov.synthesis import SynthesisConfig, synthesize_trajectory
from agentic_gov.synthesis.llm_client import OpenAITeacher, TeacherCall, TeacherResponse
from agentic_gov.verifier import (
    DEFAULT_JUDGE_PROMPT_PATH,
    FROZEN_CONFIG_PATH,
    OpenAIAdjudicator,
    OpenAIJudge,
    load_frozen_bundle,
)
from agentic_gov.verifier.nli import LocalTransformersNliChecker

# -----------------------------------------------------------------------------
# Runtime configs — resolved by the caller (no env reads here).
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class TeacherRuntime:
    """Resolved per-batch teacher / synthesis runtime."""

    model: str
    timeout_seconds: float
    agent_max_tokens: int
    user_max_tokens: int
    agent_thinking: bool
    user_thinking: bool
    reasoning_effort: str | None
    streaming: bool
    max_turns: int
    parse_max_retries: int


@dataclass(frozen=True)
class VerifierRuntime:
    """Resolved per-batch verifier runtime (mini-gate + L3)."""

    nli_model_id: str
    nli_device: str
    judge_model: str
    judge_base_url: str | None
    judge_timeout: float
    judge_prompt_path: Path
    adjudicator_model: str
    adjudicator_base_url: str | None
    adjudicator_timeout: float


# -----------------------------------------------------------------------------
# Synthesis loop
# -----------------------------------------------------------------------------

def run_synthesis_batch(
    *,
    tasks: list[CanonicalTask],
    out_dir: Path,
    runtime: TeacherRuntime,
    resume: bool = False,
    progress_event: str = "synthesis_started",
    task_features_fn: Callable[[CanonicalTask], dict[str, Any]] | None = None,
    log_prefix: str = "[synth]",
) -> dict[str, Any]:
    """Synthesize trajectories for every task.

    Writes:
      out_dir/trajectories/{task_id}.json
      out_dir/raw/{task_id}.jsonl, out_dir/raw/{task_id}.md
      out_dir/progress.jsonl (appended)
      out_dir/synthesis_progress.summary.json
      out_dir/synthesis_report.json

    `resume=True` skips tasks whose progress.jsonl row says ok and whose
    trajectory file exists. `task_features_fn` lets the caller annotate
    each progress row with phase-specific fields (concept_primary, etc.);
    when None, only the minimal status fields are recorded.
    """

    out_dir.mkdir(parents=True, exist_ok=True)
    trajectories_dir = out_dir / "trajectories"
    raw_dir = out_dir / "raw"
    progress_path = out_dir / "progress.jsonl"
    trajectories_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    completed = (
        _completed_task_ids(progress_path, trajectories_dir) if resume else set()
    )
    pending = [task for task in tasks if task.task_id not in completed]

    print(
        f"{log_prefix} synthesis_config:"
        f" pending={len(pending)} skipped={len(completed)}"
        f" timeout={runtime.timeout_seconds}s"
        f" agent_max_tokens={runtime.agent_max_tokens}"
        f" user_max_tokens={runtime.user_max_tokens}"
        f" agent_thinking={'on' if runtime.agent_thinking else 'off'}"
        f" user_thinking={'on' if runtime.user_thinking else 'off'}"
        f" streaming={'on' if runtime.streaming else 'off'}"
    )

    inner_agent = OpenAITeacher(
        model_id=runtime.model,
        timeout=float(runtime.timeout_seconds),
        thinking_enabled=bool(runtime.agent_thinking),
        reasoning_effort=runtime.reasoning_effort,
        use_streaming=bool(runtime.streaming),
    )
    inner_user = OpenAITeacher(
        model_id=runtime.model,
        timeout=float(runtime.timeout_seconds),
        thinking_enabled=bool(runtime.user_thinking),
        reasoning_effort=runtime.reasoning_effort,
        use_streaming=bool(runtime.streaming),
    )
    synth_config = SynthesisConfig(
        max_turns=runtime.max_turns,
        parse_max_retries=runtime.parse_max_retries,
        agent_max_tokens=int(runtime.agent_max_tokens),
        user_max_tokens=int(runtime.user_max_tokens),
        agent_thinking_enabled=bool(runtime.agent_thinking),
        user_thinking_enabled=bool(runtime.user_thinking),
    )

    started_at = time.time()
    with progress_path.open("a", encoding="utf-8") as progress_log:
        progress_log.write(
            json.dumps(
                {
                    "event": progress_event,
                    "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "pending_task_count": len(pending),
                    "skipped_completed_count": len(completed),
                    "model": runtime.model,
                },
                ensure_ascii=False,
            )
            + "\n"
        )
        progress_log.flush()

        for idx, task in enumerate(pending, 1):
            record = _synthesize_one(
                task=task,
                inner_agent=inner_agent,
                inner_user=inner_user,
                synth_config=synth_config,
                trajectories_dir=trajectories_dir,
                raw_dir=raw_dir,
                idx=idx,
                task_features_fn=task_features_fn,
            )
            progress_log.write(json.dumps(record, ensure_ascii=False) + "\n")
            progress_log.flush()
            _write_json(
                out_dir / "synthesis_progress.summary.json",
                _synthesis_summary(out_dir, tasks),
            )
            print(
                f"{log_prefix} [{idx}/{len(pending)}] task={task.task_id} "
                f"synth={record['synthesis_status']} "
                f"term={record['actual_terminal_action']} "
                f"t={record['elapsed_seconds']}s"
            )

    summary = _synthesis_summary(out_dir, tasks)
    summary["elapsed_seconds_current_invocation"] = round(time.time() - started_at, 2)
    _write_json(out_dir / "synthesis_report.json", summary)
    return summary


def _synthesize_one(
    *,
    task: CanonicalTask,
    inner_agent: OpenAITeacher,
    inner_user: OpenAITeacher,
    synth_config: SynthesisConfig,
    trajectories_dir: Path,
    raw_dir: Path,
    idx: int,
    task_features_fn: Callable[[CanonicalTask], dict[str, Any]] | None,
) -> dict[str, Any]:
    agent_teacher = RecordingTeacher(inner_agent, "agent")
    user_teacher = RecordingTeacher(inner_user, "user")
    seq_counter = {"n": 0}
    orig_a = agent_teacher.generate

    def _agent_generate(
        call: TeacherCall,
        *,
        _orig: Callable[[TeacherCall], TeacherResponse] = orig_a,
        _ctr: dict[str, int] = seq_counter,
        _agent: RecordingTeacher = agent_teacher,
    ) -> TeacherResponse:
        resp = _orig(call)
        _ctr["n"] += 1
        _agent.calls[-1]["__seq__"] = _ctr["n"]
        return resp

    orig_u = user_teacher.generate

    def _user_generate(
        call: TeacherCall,
        *,
        _orig: Callable[[TeacherCall], TeacherResponse] = orig_u,
        _ctr: dict[str, int] = seq_counter,
        _user: RecordingTeacher = user_teacher,
    ) -> TeacherResponse:
        resp = _orig(call)
        _ctr["n"] += 1
        _user.calls[-1]["__seq__"] = _ctr["n"]
        return resp

    agent_teacher.generate = _agent_generate  # type: ignore[method-assign]
    user_teacher.generate = _user_generate  # type: ignore[method-assign]

    t0 = time.time()
    try:
        outcome = synthesize_trajectory(
            task=task,
            sandbox_builder=_builder_for(task),
            agent_teacher=agent_teacher,
            user_teacher=user_teacher,
            config=synth_config,
        )
        err_text = outcome.error
    except Exception as exc:  # pragma: no cover - live-run safety net
        outcome = None
        err_text = f"synthesize_raised: {exc!r}\n{traceback.format_exc()}"
    elapsed = time.time() - t0

    _write_jsonl(
        raw_dir / f"{task.task_id}.jsonl",
        agent_teacher.calls + user_teacher.calls,
    )
    if outcome is not None:
        _write_transcript_md(
            raw_dir / f"{task.task_id}.md",
            task=task,
            outcome_status=outcome.status,
            parse_retry=outcome.parse_retry_count,
            api_retry=outcome.api_retry_count,
            elapsed=round(elapsed, 2),
            agent_calls=list(agent_teacher.calls),
            user_calls=list(user_teacher.calls),
        )
    trajectory = outcome.trajectory if outcome is not None else None
    if trajectory is not None:
        _write_json(
            trajectories_dir / f"{task.task_id}.json",
            trajectory.model_dump(mode="json"),
        )
    features = task_features_fn(task) if task_features_fn is not None else {}
    return {
        "idx": idx,
        "task_id": task.task_id,
        **features,
        "synthesis_status": outcome.status if outcome is not None else "synth_raised",
        "synthesis_error": err_text,
        "parse_retry_count": outcome.parse_retry_count if outcome is not None else 0,
        "api_retry_count": outcome.api_retry_count if outcome is not None else 0,
        "actual_terminal_action": _terminal_action(trajectory),
        "elapsed_seconds": round(elapsed, 2),
    }


def _completed_task_ids(progress_path: Path, trajectories_dir: Path) -> set[str]:
    completed: set[str] = set()
    if not progress_path.exists():
        return completed
    with progress_path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            task_id = row.get("task_id")
            if (
                row.get("synthesis_status") == "ok"
                and task_id
                and (trajectories_dir / f"{task_id}.json").exists()
            ):
                completed.add(task_id)
    return completed


def _terminal_action(trajectory: Trajectory | None) -> str | None:
    if trajectory is None:
        return None
    for turn in reversed(trajectory.turns):
        action = getattr(turn, "action", None)
        if action is not None:
            return str(action.action_type)
    return None


def _latest_progress_rows(progress_path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    if not progress_path.exists():
        return rows
    with progress_path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            task_id = row.get("task_id")
            if task_id:
                rows[task_id] = row
    return rows


def _synthesis_summary(out_dir: Path, tasks: list[CanonicalTask]) -> dict[str, Any]:
    rows = _latest_progress_rows(out_dir / "progress.jsonl")
    status = Counter(row.get("synthesis_status") for row in rows.values())
    completed_ok = sum(
        1
        for task in tasks
        if rows.get(task.task_id, {}).get("synthesis_status") == "ok"
        and (out_dir / "trajectories" / f"{task.task_id}.json").exists()
    )
    return {
        "task_count": len(tasks),
        "progress_record_count": len(rows),
        "completed_ok_with_trajectory": completed_ok,
        "pending_or_failed_count": len(tasks) - completed_ok,
        "synthesis_status_counts": dict(status),
    }


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


# -----------------------------------------------------------------------------
# Trajectory loader
# -----------------------------------------------------------------------------

def load_trajectory_records(
    out_dir: Path, tasks: list[CanonicalTask]
) -> list[tuple[CanonicalTask, Trajectory]]:
    """Pair every task with its persisted Trajectory under out_dir/trajectories.
    Tasks without a trajectory file are silently skipped — same shape as
    Stage B pilot's `_load_task_trajectory_records`."""
    records: list[tuple[CanonicalTask, Trajectory]] = []
    for task in tasks:
        traj_path = out_dir / "trajectories" / f"{task.task_id}.json"
        if not traj_path.exists():
            continue
        trajectory = Trajectory.model_validate(
            json.loads(traj_path.read_text(encoding="utf-8"))
        )
        records.append((task, trajectory))
    return records


# -----------------------------------------------------------------------------
# Verifier / L3 gates
# -----------------------------------------------------------------------------

def run_verifier_gate(
    *,
    records: list[tuple[CanonicalTask, Trajectory]],
    out_dir: Path,
    runtime: VerifierRuntime,
    resume: bool = False,
    log_prefix: str = "[gate]",
) -> dict[str, Any]:
    """Run the L0-L5 mini-gate using the frozen NLI bundle.

    Writes:
      out_dir/step7_minigate/verifier/{task_id}.json
      out_dir/step7_minigate/mini_gate_report.json + .yaml
    """

    if not records:
        return {
            "status": "blocked",
            "record_count": 0,
            "runtime_errors": ["no trajectories"],
        }
    print(f"{log_prefix} running real Step 7 mini-gate on {len(records)} trajectories...")
    bundle = load_frozen_bundle()
    nli_checker = LocalTransformersNliChecker(
        model_id=runtime.nli_model_id, device=runtime.nli_device
    )
    judge = OpenAIJudge(
        model_id=runtime.judge_model,
        base_url=runtime.judge_base_url,
        enable_thinking=False,
        timeout=runtime.judge_timeout,
        prompt_template_path=runtime.judge_prompt_path,
    )
    adjudicator = OpenAIAdjudicator(
        model_id=runtime.adjudicator_model,
        base_url=runtime.adjudicator_base_url,
        enable_thinking=False,
        timeout=runtime.adjudicator_timeout,
    )
    report = run_step7_mini_gate(
        records=records,
        out_dir=out_dir / "step7_minigate",
        bundle=bundle,
        nli_checker=nli_checker,
        judge=judge,
        adjudicator=adjudicator,
        resume=resume,
    )
    report["frozen_config_path"] = str(FROZEN_CONFIG_PATH)
    return report


def run_l3_gate(
    *,
    records: list[tuple[CanonicalTask, Trajectory]],
    out_dir: Path,
    backend: str = "model_v1",
    sample_per_label: int = 8,
    cache_dir: Path | None = None,
    log_prefix: str = "[l3]",
) -> dict[str, Any]:
    """Run the L3 entity / topic tagger validation pass.

    Writes:
      out_dir/l3_validation/l3_validation_records.jsonl + reports
    """

    trajectories = [trajectory.model_dump(mode="json") for _, trajectory in records]
    if not trajectories:
        return {
            "status": "blocked",
            "record_count": 0,
            "runtime_errors": ["no trajectories"],
        }
    print(f"{log_prefix} running L3 validation backend={backend}...")
    return run_l3_validation(
        trajectories=trajectories,
        out_dir=out_dir / "l3_validation",
        backend=backend,
        sample_per_label=sample_per_label,
        cache_dir=cache_dir,
    )


# Default judge prompt path is re-exported so callers don't import from
# `agentic_gov.verifier` directly when they just need the constant.
DEFAULT_JUDGE_PROMPT = DEFAULT_JUDGE_PROMPT_PATH


__all__ = [
    "DEFAULT_JUDGE_PROMPT",
    "TeacherRuntime",
    "VerifierRuntime",
    "load_trajectory_records",
    "run_l3_gate",
    "run_synthesis_batch",
    "run_verifier_gate",
]
