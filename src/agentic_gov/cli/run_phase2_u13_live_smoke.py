"""U13 live smoke: synthesize a handful of trajectories against the real
teacher endpoint and report parse / completion stats + raw teacher outputs.

Goal: verify three things stub tests cannot —
  1. real teacher output parses as <analysis>/<action>;
  2. no fatal SDK / auth errors at the configured endpoint;
  3. trajectories complete (Finish/Escalate) or fall through MAX_TURNS
     without explosion.

Outputs (under ``--out-dir``, default ``docs/thoughts/phase2-u13-live-smoke/``):
  - ``report.json``      aggregate counters + per-task summary
  - ``raw/<task_id>.jsonl`` one line per teacher API call (role, prompt
                            head, full raw response, parse outcome)
  - ``raw/<task_id>.md``  human-readable transcript of the trajectory

This is NOT the Step-6 50–100 condition dry-run; it is a 5-10 condition
infrastructure smoke and reports raw counters only.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import agentic_gov.task_types.housing_fund  # noqa: F401  (registry side-effect)
from agentic_gov.sandbox.engine import Sandbox
from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.synthesis import (
    SynthesisConfig,
    synthesize_trajectory,
)
from agentic_gov.synthesis.errors import ParseError
from agentic_gov.synthesis.llm_client import (
    AbstractTeacher,
    OpenAITeacher,
    TeacherCall,
    TeacherResponse,
)
from agentic_gov.synthesis.orchestrator import SandboxBuildResult
from agentic_gov.synthesis.parser import parse_analysis_action
from agentic_gov.task_factory.entrypoints import build_task
from agentic_gov.task_types.registry import TaskTypeRegistry
from agentic_gov.task_types.runtime_bundle import effective_bundle_for_task

_BASE_PERSONA = {
    "age_group": "middle_30_50",
    "knowledge_level": "high",
    "patience_turns": 8,
    "style": "formal",
    "cooperation_level": "compliant",
    "digital_literacy": "high",
    "emotional_state": "calm",
    "vulnerability_flag": "none",
    "language_clarity": "clear",
}

# Reviewer W4: every (task_type, concept_id) here must satisfy
# CONCEPT_TO_TASK_TYPE so build_task / U6 doesn't reject the combination
# before we even reach the teacher. Cross-checked against constants.py.
_DEFAULT_MIX = [
    ("account_balance_query", "DC-01"),
    ("account_balance_query", "DC-29"),
    ("withdrawal_for_rent", "DC-02"),
    ("withdrawal_for_rent", "DC-13"),
    ("withdrawal_for_purchase", "DC-03"),
    ("withdrawal_for_purchase", "DC-22"),
    ("loan_repayment_query", "DC-05"),
    ("loan_repayment_query", "DC-18"),
]

_ANALYSIS_TAG_RE = re.compile(r"<analysis>", re.IGNORECASE)
_ACTION_TAG_RE = re.compile(r"<action\b", re.IGNORECASE)
_TOOL_CALL_HINT_RE = re.compile(r"<tool_call|<\|tool_call|<function|<call>", re.IGNORECASE)


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _builder_for(task: CanonicalTask) -> Callable[[], SandboxBuildResult]:
    bundle = effective_bundle_for_task(task, bundle=TaskTypeRegistry.get(task.task_type))

    def _build() -> SandboxBuildResult:
        sandbox = Sandbox(
            task_id=task.task_id,
            db_init_state=task.db_init_state,
            policy_card=bundle.policy_card,
            api_specs=bundle.api_specs,
            tool_handlers=bundle.tool_handlers,
            policy_params=task.policy_params,
        )
        return SandboxBuildResult(
            sandbox=sandbox,
            api_specs=bundle.api_specs,
            policy_card=bundle.policy_card,
        )

    return _build


def _diagnose_raw(text: str) -> dict[str, Any]:
    """Heuristic markers to spot V3.x-style internal-tag collisions."""

    return {
        "len_chars": len(text),
        "analysis_tag_count": len(_ANALYSIS_TAG_RE.findall(text)),
        "action_tag_count": len(_ACTION_TAG_RE.findall(text)),
        "has_native_tool_call_token": bool(_TOOL_CALL_HINT_RE.search(text)),
        "starts_with_analysis": text.lstrip().lower().startswith("<analysis>"),
    }


class RecordingTeacher:
    """Wrap a teacher to capture every prompt / response for forensic dump.

    We record AFTER `inner.generate` returns (so failed-parse responses
    are captured too — parse runs in the synthesizer, not here).
    """

    def __init__(self, inner: AbstractTeacher, role_label: str) -> None:
        self._inner = inner
        self.model_id = inner.model_id
        self._role_label = role_label
        self.calls: list[dict[str, Any]] = []

    def reset(self) -> None:
        self.calls = []

    def generate(self, call: TeacherCall) -> TeacherResponse:
        t0 = time.time()
        try:
            response = self._inner.generate(call)
        except Exception as exc:
            self.calls.append(
                {
                    "role": self._role_label,
                    "elapsed_seconds": round(time.time() - t0, 2),
                    "ok": False,
                    "error": repr(exc),
                    "error_category": getattr(exc, "category", None),
                    "error_metadata": getattr(exc, "metadata", None),
                    "prompt_head": call.prompt[:300],
                    "prompt_tail": call.prompt[-300:] if len(call.prompt) > 600 else "",
                    "prompt_chars": len(call.prompt),
                }
            )
            raise
        diag = _diagnose_raw(response.text)
        # Also try parsing here so we record per-call parse status. The
        # synthesizer will re-parse and may discard on failure.
        parse_status = "ok"
        parse_error: str | None = None
        if self._role_label == "agent":
            try:
                parse_analysis_action(response.text)
            except ParseError as exc:
                parse_status = "parse_error"
                parse_error = str(exc)
        else:
            parse_status = "n/a"
        self.calls.append(
            {
                "role": self._role_label,
                "elapsed_seconds": round(time.time() - t0, 2),
                "ok": True,
                "model": response.model,
                "prompt_chars": len(call.prompt),
                "prompt_head": call.prompt[:400],
                "prompt_tail": call.prompt[-400:] if len(call.prompt) > 800 else "",
                "raw_response": response.text,
                "finish_reason": response.metadata.get("finish_reason"),
                "reasoning_content": response.metadata.get("reasoning_content"),
                "diag": diag,
                "parse_status": parse_status,
                "parse_error": parse_error,
                "completion_tokens": response.completion_tokens,
                "prompt_tokens": response.prompt_tokens,
                "total_tokens": response.total_tokens,
                "prompt_cache_hit_tokens": response.metadata.get(
                    "prompt_cache_hit_tokens", 0
                ),
                "prompt_cache_miss_tokens": response.metadata.get(
                    "prompt_cache_miss_tokens", 0
                ),
            }
        )
        return response


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _write_transcript_md(
    path: Path,
    *,
    task: CanonicalTask,
    outcome_status: str,
    parse_retry: int,
    api_retry: int,
    elapsed: float,
    agent_calls: list[dict[str, Any]],
    user_calls: list[dict[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    lines.append(f"# {task.task_id}")
    lines.append("")
    lines.append(f"- task_type: `{task.task_type}`")
    lines.append(f"- concept_primary: `{task.metadata.concept_primary}`")
    lines.append(f"- expected_terminal_action: `{task.metadata.expected_terminal_action}`")
    lines.append(f"- status: **{outcome_status}**")
    lines.append(f"- parse_retry_count: {parse_retry}")
    lines.append(f"- api_retry_count: {api_retry}")
    lines.append(f"- elapsed_seconds: {elapsed}")
    lines.append("")
    lines.append("## Opening")
    lines.append("")
    lines.append("```")
    lines.append(task.opening_message)
    lines.append("```")
    lines.append("")
    # Interleave agent / user calls in the order they happened.
    merged = sorted(
        [(c, "agent") for c in agent_calls] + [(c, "user") for c in user_calls],
        key=lambda x: x[0].get("__seq__", 0),
    )
    for i, (call, role) in enumerate(merged, 1):
        lines.append(f"## Turn {i} — {role}")
        lines.append("")
        if not call.get("ok"):
            lines.append(f"**API call failed**: `{call.get('error')}`")
            lines.append("")
            continue
        diag = call.get("diag", {})
        lines.append(
            f"- parse_status: `{call.get('parse_status')}`  "
            f"analysis_tags={diag.get('analysis_tag_count')} "
            f"action_tags={diag.get('action_tag_count')} "
            f"native_tool_call_token={diag.get('has_native_tool_call_token')} "
            f"len={diag.get('len_chars')}"
        )
        if call.get("finish_reason"):
            lines.append(
                f"- finish_reason: `{call.get('finish_reason')}`"
                f" reasoning_chars={len(call.get('reasoning_content') or '')}"
            )
        if call.get("parse_error"):
            lines.append(f"- parse_error: `{call['parse_error']}`")
        lines.append("")
        lines.append("```")
        lines.append(call["raw_response"])
        lines.append("```")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", "--count", type=int, default=8)
    parser.add_argument("--max-turns", type=int, default=20)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("docs/thoughts/phase2-u13-live-smoke"),
    )
    args = parser.parse_args()

    _load_dotenv(Path(".env"))

    if not os.environ.get("OPENAI_API_KEY"):
        print("ERROR: OPENAI_API_KEY missing", file=sys.stderr)
        return 2

    rng = random.Random(args.seed)
    mix = list(_DEFAULT_MIX)
    rng.shuffle(mix)
    selection = mix[: args.count]

    inner_agent = OpenAITeacher()
    inner_user = OpenAITeacher()
    agent_teacher = RecordingTeacher(inner_agent, "agent")
    user_teacher = RecordingTeacher(inner_user, "user")
    config = SynthesisConfig(max_turns=args.max_turns)

    print(f"model: {agent_teacher.model_id}")
    print(f"endpoint: {os.environ.get('OPENAI_BASE_URL', '<openai default>')}")
    print(f"running {len(selection)} trajectories...")
    print(f"out_dir: {args.out_dir}")

    raw_dir = args.out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    started_at = time.time()
    for idx, (task_type, concept_id) in enumerate(selection, 1):
        try:
            task = build_task(
                task_type=task_type,
                concept_id=concept_id,
                persona=dict(_BASE_PERSONA),
                rng=random.Random(args.seed + idx),
            )
        except Exception as exc:
            print(f"[{idx}] build_task failed: {exc!r}")
            results.append(
                {
                    "idx": idx,
                    "task_type": task_type,
                    "concept_id": concept_id,
                    "stage": "build_task",
                    "status": "build_failed",
                    "error": repr(exc),
                }
            )
            continue

        agent_teacher.reset()
        user_teacher.reset()
        seq_counter = {"n": 0}

        # Stamp sequence numbers as calls happen so the markdown can
        # interleave the two roles in chronological order.
        original_generate_agent = agent_teacher.generate

        # Bind loop-local references via default args so the closure
        # captures the current iteration's objects, not the last
        # iteration's (ruff B023).
        def _agent_generate(
            call: TeacherCall,
            *,
            _orig: Callable[[TeacherCall], TeacherResponse] = original_generate_agent,
            _ctr: dict[str, int] = seq_counter,
            _agent: RecordingTeacher = agent_teacher,
        ) -> TeacherResponse:
            resp = _orig(call)
            _ctr["n"] += 1
            _agent.calls[-1]["__seq__"] = _ctr["n"]
            return resp

        original_generate_user = user_teacher.generate

        def _user_generate(
            call: TeacherCall,
            *,
            _orig: Callable[[TeacherCall], TeacherResponse] = original_generate_user,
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
        outcome = synthesize_trajectory(
            task=task,
            sandbox_builder=_builder_for(task),
            agent_teacher=agent_teacher,
            user_teacher=user_teacher,
            config=config,
        )
        elapsed = time.time() - t0

        agent_teacher.generate = original_generate_agent  # type: ignore[method-assign]
        user_teacher.generate = original_generate_user  # type: ignore[method-assign]

        # Per-task forensic dumps
        per_task_jsonl = raw_dir / f"{task.task_id}.jsonl"
        _write_jsonl(per_task_jsonl, agent_teacher.calls + user_teacher.calls)
        per_task_md = raw_dir / f"{task.task_id}.md"
        _write_transcript_md(
            per_task_md,
            task=task,
            outcome_status=outcome.status,
            parse_retry=outcome.parse_retry_count,
            api_retry=outcome.api_retry_count,
            elapsed=round(elapsed, 2),
            agent_calls=list(agent_teacher.calls),
            user_calls=list(user_teacher.calls),
        )

        agent_parse_errors = sum(
            1 for c in agent_teacher.calls if c.get("parse_status") == "parse_error"
        )
        agent_multi_analysis = sum(
            1
            for c in agent_teacher.calls
            if c.get("ok") and c.get("diag", {}).get("analysis_tag_count", 0) > 1
        )
        agent_native_tool = sum(
            1
            for c in agent_teacher.calls
            if c.get("ok") and c.get("diag", {}).get("has_native_tool_call_token")
        )

        rec = {
            "idx": idx,
            "task_id": task.task_id,
            "task_type": task_type,
            "concept_id": concept_id,
            "status": outcome.status,
            "parse_retry_count": outcome.parse_retry_count,
            "api_retry_count": outcome.api_retry_count,
            "elapsed_seconds": round(elapsed, 2),
            "error": outcome.error,
            "agent_calls_total": len(agent_teacher.calls),
            "agent_calls_with_parse_error": agent_parse_errors,
            "agent_calls_with_multi_analysis": agent_multi_analysis,
            "agent_calls_with_native_tool_token": agent_native_tool,
            "raw_jsonl": str(per_task_jsonl),
            "transcript_md": str(per_task_md),
        }
        if outcome.trajectory is not None:
            rec["turn_count"] = len(outcome.trajectory.turns)
            terminal = None
            for turn in reversed(outcome.trajectory.turns):
                action = getattr(turn, "action", None)
                if action is not None:
                    terminal = action.action_type
                    break
            rec["terminal_action"] = terminal
        results.append(rec)
        print(
            f"[{idx}] {task_type}/{concept_id} task_id={task.task_id} "
            f"status={outcome.status} turns={rec.get('turn_count')} "
            f"terminal={rec.get('terminal_action')} parse_retry={outcome.parse_retry_count} "
            f"agent_calls={len(agent_teacher.calls)} parse_errors={agent_parse_errors} "
            f"multi_analysis={agent_multi_analysis} native_tool={agent_native_tool} "
            f"t={rec['elapsed_seconds']}s"
        )

    total_elapsed = time.time() - started_at

    # Aggregate
    by_status: dict[str, int] = {}
    for rec in results:
        status = str(rec["status"])
        by_status[status] = by_status.get(status, 0) + 1
    parse_failures = sum(rec.get("parse_retry_count", 0) > 0 for rec in results)
    avg_turns = sum(rec.get("turn_count", 0) for rec in results) / max(len(results), 1)

    summary = {
        "model": agent_teacher.model_id,
        "endpoint": os.environ.get("OPENAI_BASE_URL", "<openai default>"),
        "n": len(results),
        "total_elapsed_seconds": round(total_elapsed, 2),
        "by_status": by_status,
        "tasks_with_parse_retries": parse_failures,
        "avg_turn_count": round(avg_turns, 2),
        "raw_dir": str(raw_dir),
        "results": results,
    }

    report_path = args.out_dir / "report.json"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("\n=== summary ===")
    print(json.dumps(summary["by_status"], ensure_ascii=False))
    print(f"avg_turn_count={summary['avg_turn_count']}")
    print(f"tasks_with_parse_retries={parse_failures}/{len(results)}")
    print(f"report: {report_path}")
    print(f"raw transcripts: {raw_dir}/<task_id>.{{jsonl,md}}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
