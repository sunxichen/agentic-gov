"""Phase 2 Step 6 — Small-scale Synthesis Dry-run (50–100 trajectories).

Runs the full pipeline end-to-end against a curated, coverage-balanced mix
of canonical, contrast-pair, and adversarial tasks so we can validate the
U6 → U13 → U10/U11 → U15 wiring before promoting to U17.

Per the engineering plan §"B. 小规模 Synthesis Dry-run":

  Required coverage:
    - 4 task_type each 5-10
    - 2-3 contrast pairs (BD-N1, BD-C3, BD-C8 minimum)
    - 4 adversarial flags each 2-3
    - vulnerable persona ≥25%
    - reveal_policy 5 DSL rules all appear ≥1
    - expected_terminal_action ∈ {Finish, Escalate, FinishWithRefusal} all ≥1
    - loan_repayment_query.flow_variant ∈ {query_only, with_prepayment} both ≥1

  Acceptance outputs:
    - task-level contract pass/fail summary
    - L0-L5 verifier pass/fail per layer
    - RPCR leak detail / field-level diagnostics
    - NLI bootstrap miss/hit summary
    - contrast pair A/B invariant report
    - golden_final_state vs actual_final_state diff report
    - failed samples in diagnose pool grouped by failed stage

This is a dry-run, not a release: L2 NLI / L3 entity / L5 judge use
deterministic *minimal* offline shims (per the plan, "U10/U11 minimal
versions" — bootstrap threshold 0.75, RPCR detector real, others stubbed).
L0/L1/L4 use the production code paths.

Outputs are written **incrementally** under ``--out-dir``:
  tasks/<task_id>.json                        — per-task canonical instance
  trajectories/<task_id>.json                 — per-task synthesized trajectory
  verifier/<task_id>.json                     — per-task verifier funnel result
  raw/<task_id>.{jsonl,md}                    — teacher API call audit
  progress.jsonl                              — appended one line per finished task
  report.json                                 — final aggregated dry-run report
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import traceback
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import agentic_gov.task_types.housing_fund  # noqa: F401  (registry side-effect)
from agentic_gov.adversarial_seed_generator import build_adversarial_seed
from agentic_gov.cli.run_phase2_u13_live_smoke import (
    RecordingTeacher,
    _load_dotenv,
    _write_jsonl,
    _write_transcript_md,
)
from agentic_gov.constants import ADVERSARIAL_FLAGS
from agentic_gov.contrast_pair_generator import generate_contrast_pairs_for_boundary
from agentic_gov.sandbox.engine import Sandbox
from agentic_gov.schemas.sandbox import SandboxResult
from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.synthesis import SynthesisConfig, synthesize_trajectory
from agentic_gov.synthesis.llm_client import OpenAITeacher, TeacherCall, TeacherResponse
from agentic_gov.synthesis.orchestrator import SandboxBuildResult
from agentic_gov.task_factory.entrypoints import build_task
from agentic_gov.task_factory.invariants import compute_cross_field_audit
from agentic_gov.task_factory.reveal import current_reveal_triggers_hash
from agentic_gov.task_types.registry import TaskTypeRegistry
from agentic_gov.task_types.runtime_bundle import effective_bundle_for_task
from agentic_gov.verifier.funnel import run_verifier_funnel

# ---------------------------------------------------------------- personas

_NON_VULN_PERSONA = {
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

_VULN_PERSONA = {
    "age_group": "elderly_70+",
    "knowledge_level": "low",
    "patience_turns": 5,
    "style": "colloquial",
    "cooperation_level": "compliant",
    "digital_literacy": "low",
    "emotional_state": "anxious",
    "vulnerability_flag": "elderly",
    "language_clarity": "typo_heavy",
}

# Coverage plan: vulnerable persona on every other task per task_type.
# Concept selection ensures both flow_variants for loan and exercises the
# DSL paths via reveal_policy diversity (concepts vary case_context fields).
PLAN_NORMAL_TASKS: tuple[tuple[str, str, bool], ...] = (
    # account_balance_query — 4
    ("account_balance_query", "DC-01", False),
    ("account_balance_query", "DC-01", True),
    ("account_balance_query", "DC-29", False),
    ("account_balance_query", "DC-29", True),
    # withdrawal_for_rent — 6
    ("withdrawal_for_rent", "DC-02", False),
    ("withdrawal_for_rent", "DC-02", True),
    ("withdrawal_for_rent", "DC-13", False),
    ("withdrawal_for_rent", "DC-13", True),
    ("withdrawal_for_rent", "DC-26", False),
    ("withdrawal_for_rent", "DC-26", True),
    # withdrawal_for_purchase — 6
    ("withdrawal_for_purchase", "DC-03", False),
    ("withdrawal_for_purchase", "DC-03", True),
    ("withdrawal_for_purchase", "DC-22", False),
    ("withdrawal_for_purchase", "DC-22", True),
    ("withdrawal_for_purchase", "DC-27", False),
    ("withdrawal_for_purchase", "DC-27", True),
    # loan_repayment_query — 8 (4 query_only + 4 with_prepayment)
    ("loan_repayment_query", "DC-04", False),  # query_only
    ("loan_repayment_query", "DC-04", True),
    ("loan_repayment_query", "DC-18", False),
    ("loan_repayment_query", "DC-18", True),
    ("loan_repayment_query", "DC-05", False),  # with_prepayment
    ("loan_repayment_query", "DC-05", True),
    ("loan_repayment_query", "DC-15", False),
    ("loan_repayment_query", "DC-15", True),
)
# Required pair boundaries per the plan. Numeric BD-N* generators
# require pair_count divisible by len(NUMERIC_OFFSET_DELTAS)=3, so we
# use 3 pairs for numeric and 2 for categorical.
PAIR_BOUNDARY_COUNTS: dict[str, int] = {"BD-N1": 3, "BD-C3": 2, "BD-C8": 2}
# Adversarial: 4 flags × 3 each = 12 (above the 2-3 minimum)
ADV_PER_FLAG = 3


def _parse_on_off(value: str) -> bool:
    raw = value.strip().lower()
    if raw == "on":
        return True
    if raw == "off":
        return False
    raise argparse.ArgumentTypeError("expected 'on' or 'off'")


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return int(raw.strip())


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return float(raw.strip())


def _env_bool(names: tuple[str, ...], default: bool) -> bool:
    for name in names:
        raw = os.environ.get(name)
        if raw is None:
            continue
        return _parse_on_off(raw)
    return default


def _env_optional_str(name: str) -> str | None:
    raw = os.environ.get(name)
    if raw is None:
        return None
    value = raw.strip()
    return value or None


def _resolve_runtime_settings(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "timeout_seconds": (
            args.timeout_seconds
            if args.timeout_seconds is not None
            else _env_float("AGENTIC_GOV_TEACHER_TIMEOUT_SECONDS", 90.0)
        ),
        "agent_max_tokens": (
            args.agent_max_tokens
            if args.agent_max_tokens is not None
            else _env_int("AGENTIC_GOV_AGENT_MAX_TOKENS", 1600)
        ),
        "user_max_tokens": (
            args.user_max_tokens
            if args.user_max_tokens is not None
            else _env_int("AGENTIC_GOV_USER_MAX_TOKENS", 300)
        ),
        "agent_thinking": (
            args.agent_thinking
            if args.agent_thinking is not None
            else _env_bool(("AGENTIC_GOV_AGENT_THINKING", "AGENTIC_GOV_TEACHER_THINKING"), False)
        ),
        "user_thinking": (
            args.user_thinking
            if args.user_thinking is not None
            else _env_bool(("AGENTIC_GOV_USER_THINKING", "AGENTIC_GOV_TEACHER_THINKING"), False)
        ),
        "reasoning_effort": (
            args.reasoning_effort
            if args.reasoning_effort is not None
            else _env_optional_str("AGENTIC_GOV_TEACHER_REASONING_EFFORT")
        ),
        "streaming": (
            args.streaming
            if args.streaming is not None
            else _env_bool(("AGENTIC_GOV_TEACHER_STREAMING",), True)
        ),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("docs/thoughts/phase2-step6-synthesis-dry-run"),
    )
    parser.add_argument("--max-turns", type=int, default=20)
    parser.add_argument("--parse-max-retries", type=int, default=3)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Cap number of tasks (for fast iteration); default = full plan.",
    )
    parser.add_argument(
        "--task-ids",
        type=str,
        default=None,
        help=(
            "Comma-separated list of task_id values to synthesise exclusively. "
            "Intended for targeted resynthesis (Step 6.2 / 6.3 repair validation). "
            "The full plan is still built and persisted so plan_coverage stays accurate; "
            "only the synthesis loop is restricted to the requested ids."
        ),
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=(
            "Model ID to use (default: OPENAI_MODEL env var). "
            "E.g., deepseek-v4-flash or deepseek-v4-pro"
        ),
    )
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=None,
        help="Per-request teacher timeout in seconds.",
    )
    parser.add_argument(
        "--agent-max-tokens",
        type=int,
        default=None,
        help="Max completion tokens for agent teacher turns.",
    )
    parser.add_argument(
        "--user-max-tokens",
        type=int,
        default=None,
        help="Max completion tokens for user teacher turns.",
    )
    parser.add_argument(
        "--agent-thinking",
        type=_parse_on_off,
        default=None,
        metavar="on|off",
        help="Explicitly enable or disable teacher thinking for agent turns.",
    )
    parser.add_argument(
        "--user-thinking",
        type=_parse_on_off,
        default=None,
        metavar="on|off",
        help="Explicitly enable or disable teacher thinking for user turns.",
    )
    parser.add_argument(
        "--reasoning-effort",
        type=str,
        default=None,
        help="Optional reasoning_effort passed through to the teacher when thinking is enabled.",
    )
    parser.add_argument(
        "--streaming",
        type=_parse_on_off,
        default=None,
        metavar="on|off",
        help="Enable or disable streaming collection for teacher responses.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from last checkpoint, skipping completed tasks.",
    )
    return parser


# ---------------------------------------------------------------- builders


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
            sandbox=sandbox, api_specs=bundle.api_specs, policy_card=bundle.policy_card
        )

    return _build


# ---------------------------------------------------------------- verifier deps


class _SandboxReplay:
    """Fresh-sandbox replayer for L1: re-runs each tool call and compares."""

    def __init__(self, task: CanonicalTask) -> None:
        bundle = effective_bundle_for_task(task, bundle=TaskTypeRegistry.get(task.task_type))
        self._sandbox = Sandbox(
            task_id=task.task_id,
            db_init_state=task.db_init_state,
            policy_card=bundle.policy_card,
            api_specs=bundle.api_specs,
            tool_handlers=bundle.tool_handlers,
            policy_params=task.policy_params,
        )
        self.executed: list[tuple[str, dict[str, Any]]] = []
        self.hard_violations: list[str] = []
        self.r_complete = 1.0

    def execute(self, tool_name: str, args: dict[str, Any]) -> SandboxResult:
        result: SandboxResult = self._sandbox.execute(tool_name, args)
        self.executed.append((tool_name, dict(args)))
        return result

    def export_state(self) -> dict[str, Any]:
        return self._sandbox.export_state().model_dump(mode="json")


class _SandboxFactory:
    """deps['sandbox_factory']: per-task replay constructor."""

    def __init__(self, tasks_by_id: dict[str, CanonicalTask]) -> None:
        self._by_id = tasks_by_id
        # Keep latest replay so funnel internals that test ``replay.executed``
        # work (FakeSandboxFactory parity).
        self.replay: _SandboxReplay | None = None

    def __call__(self, task: dict[str, Any]) -> _SandboxReplay:
        canonical = self._by_id[task["task_id"]]
        self.replay = _SandboxReplay(canonical)
        return self.replay


class _PassThroughNliChecker:
    """Minimal NLI shim: always-hit at deterministic score 0.85.

    The Step 6 dry-run (per plan) accepts a bootstrap-shaped checker; full
    NLI calibration is not the goal. We surface this in the report under
    ``offline_test_non_production_runner_counts``. Real NLI calibration is
    done in Step 7 (U17 release-gate flow).
    """

    runner_kind = "fake"

    def check(
        self, premise: str, hypotheses: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        del premise
        return [
            {"id": h["id"], "score": 0.85, "hit": h["threshold"] <= 0.85}
            for h in hypotheses
        ]


def _entity_checker(original: str, rewritten: str) -> tuple[bool, str]:
    del original, rewritten
    return (True, "")


_entity_checker.runner_kind = "fake"  # type: ignore[attr-defined]


class _PassThroughJudge:
    runner_kind = "fake"

    def judge(self, prompt: str) -> dict[str, Any]:
        del prompt
        return {
            "naturalness": 8,
            "persona_consistency": 8,
            "fluency": 8,
            "overall_pass": True,
            "blocking_reasons": [],
            "model": "judge-model-v1",
            "prompt_version": "judge_prompt_v1",
            "raw_response": "[dry-run: judge stub passing]",
        }


def _build_verifier_config(task: CanonicalTask) -> dict[str, Any]:
    return {
        "L0_format": {"parser_schema_version": "l0_parser_v1"},
        "L1_sandbox": {
            "policy_id": task.policy_id,
            "policy_version": task.policy_version,
            "sandbox_version": "sandbox_v1",
            "runner_kind": "real",
        },
        "L2_nli": {
            "stage": "bootstrap",
            "threshold_version": "bootstrap_v1",
            "thresholds": {
                hid: 0.75
                for hid in [
                    "P-01",
                    "P-02",
                    "P-03",
                    "P-04",
                    "P-05",
                    "P-06",
                    "P-07",
                    "P-08",
                    "N1-01",
                    "N1-02",
                    "N1-03",
                    "N1-04",
                ]
            },
            "model_or_bundle_hash": "nli_bundle_hash_v1",
            "runner_kind": "fake",
        },
        "L3_entity": {"checker_version": "entity_checker_v1", "runner_kind": "fake"},
        "L4_rpcr": {
            "reveal_triggers_hash": current_reveal_triggers_hash(),
            "rpcr_version": "rpcr_v1",
            "reveal_triggers_path": "research-proposal/phase2-reveal-triggers.yaml",
            "runner_kind": "real",
        },
        "L5_judge": {
            "judge_model": "judge-model-v1",
            "prompt_version": "judge_prompt_v1",
            "runner_kind": "fake",
        },
    }


# ---------------------------------------------------------------- adapters


def _trajectory_to_funnel(traj: Any, task: CanonicalTask) -> dict[str, Any]:
    """Convert a synthesized Trajectory pydantic model to the funnel dict
    shape: assistant turns need ``raw_output`` + ``parsed`` keys; tool
    turns need ``tool_name`` / ``status`` / ``response``.
    """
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
        else:  # assistant
            assert turn.action is not None, "assistant turn must have action"
            parsed = turn.action.model_dump()
            payload["turns"].append(
                {
                    "turn_index": turn.turn_index,
                    "role": "assistant",
                    "raw_output": turn.content,
                    "parsed": parsed,
                }
            )
    # Persist actual_final_state if synthesis attached it.
    if traj.actual_final_state is not None:
        payload["actual_final_state"] = traj.actual_final_state.model_dump(mode="json")
    # Mark task_id consistency check
    del task
    return payload


def _task_to_funnel(task: CanonicalTask) -> dict[str, Any]:
    return task.model_dump(mode="json")


# ---------------------------------------------------------------- planning


def _plan_personas(rng: random.Random) -> list[dict[str, Any]]:
    """Build per-task personas; ≥25% vulnerable across the whole batch."""
    return []  # not used; persona is decided at plan-build time per row


def _build_normal_task(
    *, idx: int, task_type: str, concept_id: str, vulnerable: bool, rng: random.Random
) -> CanonicalTask:
    persona = dict(_VULN_PERSONA if vulnerable else _NON_VULN_PERSONA)
    return build_task(
        task_type=task_type,
        concept_id=concept_id,
        persona=persona,
        rng=rng,
        task_id=f"step6_norm_{idx:03d}_{task_type}_{concept_id}",
    )


def _build_tasks(*, seed: int) -> tuple[list[CanonicalTask], list[dict[str, Any]]]:
    """Build the full task plan and a sidecar plan-spec listing.

    Returns ``(tasks, plan_rows)``. ``plan_rows`` is a small per-task descriptor
    suitable for inclusion in the dry-run report (no PII / no secrets).
    """
    rng = random.Random(seed)
    tasks: list[CanonicalTask] = []
    plan_rows: list[dict[str, Any]] = []

    # 1) Normal tasks
    for idx, (task_type, concept_id, vuln) in enumerate(PLAN_NORMAL_TASKS):
        try:
            task = _build_normal_task(
                idx=idx, task_type=task_type, concept_id=concept_id, vulnerable=vuln, rng=rng
            )
        except Exception as exc:
            plan_rows.append(
                {
                    "kind": "normal",
                    "task_type": task_type,
                    "concept_id": concept_id,
                    "build_failed": True,
                    "error": repr(exc),
                }
            )
            continue
        tasks.append(task)
        plan_rows.append(
            {
                "kind": "normal",
                "task_id": task.task_id,
                "task_type": task_type,
                "concept_id": concept_id,
                "vulnerable": vuln,
                "expected_terminal_action": task.metadata.expected_terminal_action,
                "flow_variant": task.metadata.flow_variant,
            }
        )

    # 2) Contrast pairs (BD-N1, BD-C3, BD-C8)
    for boundary_id, pair_count in PAIR_BOUNDARY_COUNTS.items():
        try:
            pairs = generate_contrast_pairs_for_boundary(
                boundary_id, pair_count=pair_count, rng=rng
            )
        except Exception as exc:
            plan_rows.append(
                {
                    "kind": "pair",
                    "boundary_id": boundary_id,
                    "build_failed": True,
                    "error": repr(exc),
                }
            )
            continue
        for pair_idx, (task_a, task_b) in enumerate(pairs):
            tasks.append(task_a)
            tasks.append(task_b)
            plan_rows.append(
                {
                    "kind": "pair",
                    "boundary_id": boundary_id,
                    "pair_idx": pair_idx,
                    "side": "A",
                    "task_id": task_a.task_id,
                    "task_type": task_a.task_type,
                    "concept_id": task_a.metadata.concept_primary,
                    "expected_terminal_action": task_a.metadata.expected_terminal_action,
                }
            )
            plan_rows.append(
                {
                    "kind": "pair",
                    "boundary_id": boundary_id,
                    "pair_idx": pair_idx,
                    "side": "B",
                    "task_id": task_b.task_id,
                    "task_type": task_b.task_type,
                    "concept_id": task_b.metadata.concept_primary,
                    "expected_terminal_action": task_b.metadata.expected_terminal_action,
                }
            )

    # 3) Adversarial: 4 flags × ADV_PER_FLAG
    adv_idx = 0
    for flag in ADVERSARIAL_FLAGS:
        for _ in range(ADV_PER_FLAG):
            try:
                task = build_adversarial_seed(flag, index=adv_idx, rng=rng)
            except Exception as exc:
                plan_rows.append(
                    {
                        "kind": "adversarial",
                        "adversarial_flag": flag,
                        "build_failed": True,
                        "error": repr(exc),
                    }
                )
                adv_idx += 1
                continue
            tasks.append(task)
            plan_rows.append(
                {
                    "kind": "adversarial",
                    "adversarial_flag": flag,
                    "task_id": task.task_id,
                    "task_type": task.task_type,
                    "concept_id": task.metadata.concept_primary,
                    "expected_terminal_action": task.metadata.expected_terminal_action,
                }
            )
            adv_idx += 1

    return tasks, plan_rows


# ---------------------------------------------------------------- main loop


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()

    _load_dotenv(Path(".env"))
    if not os.environ.get("OPENAI_API_KEY"):
        print("ERROR: OPENAI_API_KEY missing", file=sys.stderr)
        return 2
    runtime = _resolve_runtime_settings(args)

    task_id_filter: frozenset[str] | None = None
    if args.task_ids:
        task_id_filter = frozenset(tid.strip() for tid in args.task_ids.split(",") if tid.strip())

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tasks").mkdir(parents=True, exist_ok=True)
    (out_dir / "trajectories").mkdir(parents=True, exist_ok=True)
    (out_dir / "verifier").mkdir(parents=True, exist_ok=True)
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    progress_path = out_dir / "progress.jsonl"

    print(f"[step6] building task plan (seed={args.seed})...")
    tasks, plan_rows = _build_tasks(seed=args.seed)
    if args.limit is not None:
        tasks = tasks[: args.limit]
    if task_id_filter is not None:
        unknown = task_id_filter - {t.task_id for t in tasks}
        if unknown:
            print(f"[step6] WARNING: unknown task_ids (not in plan): {sorted(unknown)}")
        tasks_for_synthesis = [t for t in tasks if t.task_id in task_id_filter]
        print(f"[step6] --task-ids filter: {len(tasks_for_synthesis)}/{len(tasks)} tasks selected")
    else:
        tasks_for_synthesis = tasks
    tasks_by_id = {t.task_id: t for t in tasks}

    # Resume support: skip already completed tasks
    if args.resume and progress_path.exists():
        completed_ids: set[str] = set()
        try:
            with progress_path.open(encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    progress_record = json.loads(line)
                    if (
                        progress_record.get("synthesis_status") == "ok"
                        and progress_record.get("task_id")
                    ):
                        completed_ids.add(progress_record["task_id"])
        except (OSError, json.JSONDecodeError) as e:
            print(f"[step6] WARNING: failed to read progress.jsonl: {e}", file=sys.stderr)

        if completed_ids:
            orig_count = len(tasks_for_synthesis)
            tasks_for_synthesis = [t for t in tasks_for_synthesis if t.task_id not in completed_ids]
            skipped_count = orig_count - len(tasks_for_synthesis)
            print(
                f"[step6] --resume: skipping {skipped_count}/{orig_count} completed tasks"
            )
        else:
            print("[step6] --resume: no completed tasks found in progress.jsonl")

    # Persist plan + per-task task JSON immediately so user can inspect now.
    (out_dir / "plan.json").write_text(
        json.dumps(plan_rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for task in tasks:
        (out_dir / "tasks" / f"{task.task_id}.json").write_text(
            json.dumps(task.model_dump(mode="json"), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    # Plan-coverage sanity (computed on actual built tasks)
    cov = _plan_coverage(tasks)
    (out_dir / "plan_coverage.json").write_text(
        json.dumps(cov, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[step6] plan: {len(tasks)} tasks built")
    print(f"  task_type: {dict(cov['task_type_counts'])}")
    print(f"  vulnerable_count: {cov['vulnerable_count']}/{len(tasks)}")
    print(f"  reveal_dsl: {cov['reveal_dsl_rules']}")
    print(f"  terminals: {cov['expected_terminal_actions']}")
    print(f"  flow_variants: {cov['flow_variants']}")
    print(f"  adversarial_flags: {dict(cov['adversarial_flag_counts'])}")
    print(f"  contrast_boundaries: {cov['contrast_boundaries']}")

    # Synthesis setup
    inner_agent = OpenAITeacher(
        model_id=args.model,
        timeout=float(runtime["timeout_seconds"]),
        thinking_enabled=bool(runtime["agent_thinking"]),
        reasoning_effort=runtime["reasoning_effort"],
        use_streaming=bool(runtime["streaming"]),
    )
    inner_user = OpenAITeacher(
        model_id=args.model,
        timeout=float(runtime["timeout_seconds"]),
        thinking_enabled=bool(runtime["user_thinking"]),
        reasoning_effort=runtime["reasoning_effort"],
        use_streaming=bool(runtime["streaming"]),
    )
    config = SynthesisConfig(
        max_turns=args.max_turns,
        parse_max_retries=args.parse_max_retries,
        agent_max_tokens=int(runtime["agent_max_tokens"]),
        user_max_tokens=int(runtime["user_max_tokens"]),
        agent_thinking_enabled=bool(runtime["agent_thinking"]),
        user_thinking_enabled=bool(runtime["user_thinking"]),
    )
    endpoint = os.environ.get("OPENAI_BASE_URL", "<openai default>")
    print(f"[step6] model={inner_agent.model_id} endpoint={endpoint}")
    print(
        "[step6] teacher_config:"
        f" timeout={runtime['timeout_seconds']}s"
        f" agent_max_tokens={runtime['agent_max_tokens']}"
        f" user_max_tokens={runtime['user_max_tokens']}"
        f" agent_thinking={'on' if runtime['agent_thinking'] else 'off'}"
        f" user_thinking={'on' if runtime['user_thinking'] else 'off'}"
        f" streaming={'on' if runtime['streaming'] else 'off'}"
        f" reasoning_effort={runtime['reasoning_effort'] or '<default>'}"
    )
    sandbox_factory = _SandboxFactory(tasks_by_id)
    deps = {
        "sandbox_factory": sandbox_factory,
        "nli_checker": _PassThroughNliChecker(),
        "entity_checker": _entity_checker,
        "judge": _PassThroughJudge(),
    }

    started_at = time.time()
    summary_records: list[dict[str, Any]] = []

    # Open progress log (append) — line per finished task so user can tail it.
    with progress_path.open("a", encoding="utf-8") as progress_log:
        progress_log.write(
            json.dumps(
                {
                    "event": "run_started",
                    "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "task_count": len(tasks_for_synthesis),
                    "model": inner_agent.model_id,
                },
                ensure_ascii=False,
            )
            + "\n"
        )
        progress_log.flush()

        for idx, task in enumerate(tasks_for_synthesis, 1):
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
            err_text: str | None
            try:
                outcome = synthesize_trajectory(
                    task=task,
                    sandbox_builder=_builder_for(task),
                    agent_teacher=agent_teacher,
                    user_teacher=user_teacher,
                    config=config,
                )
            except Exception as exc:
                outcome = None
                err_text = f"synthesize_raised: {exc!r}\n{traceback.format_exc()}"
            else:
                err_text = None
            elapsed = time.time() - t0

            # Per-task forensic dump (synthesis side)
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

            # Persist trajectory if available
            traj_payload = None
            if outcome is not None and outcome.trajectory is not None:
                traj_payload = outcome.trajectory.model_dump(mode="json")
                (out_dir / "trajectories" / f"{task.task_id}.json").write_text(
                    json.dumps(traj_payload, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )

            # Run verifier funnel (only when we have a trajectory)
            verifier_run: dict[str, Any] | None = None
            verifier_err: str | None = None
            if outcome is not None and outcome.trajectory is not None:
                try:
                    funnel_traj = _trajectory_to_funnel(outcome.trajectory, task)
                    verifier_run = run_verifier_funnel(
                        task=_task_to_funnel(task),
                        trajectory=funnel_traj,
                        dependencies=deps,
                        mode="offline_test",
                        output_dir=out_dir / "dropped_at_bootstrap",
                        config=_build_verifier_config(task),
                    )
                    (out_dir / "verifier" / f"{task.task_id}.json").write_text(
                        json.dumps(verifier_run, ensure_ascii=False, indent=2, default=str),
                        encoding="utf-8",
                    )
                except Exception as exc:
                    verifier_err = f"funnel_raised: {exc!r}\n{traceback.format_exc()}"

            terminal_action: str | None = None
            if outcome is not None and outcome.trajectory is not None:
                for turn in reversed(outcome.trajectory.turns):
                    action = getattr(turn, "action", None)
                    if action is not None:
                        terminal_action = action.action_type
                        break

            rec: dict[str, Any] = {
                "idx": idx,
                "task_id": task.task_id,
                "task_type": task.task_type,
                "concept_primary": task.metadata.concept_primary,
                "expected_terminal_action": task.metadata.expected_terminal_action,
                "actual_terminal_action": terminal_action,
                "flow_variant": task.metadata.flow_variant,
                "adversarial_flag": task.metadata.adversarial_flag,
                "vulnerable": task.metadata.persona_subgroup == "vulnerable",
                "synthesis_status": (outcome.status if outcome else "synth_raised"),
                "synthesis_error": (outcome.error if outcome else err_text),
                "parse_retry_count": (outcome.parse_retry_count if outcome else 0),
                "api_retry_count": (outcome.api_retry_count if outcome else 0),
                "elapsed_seconds": round(elapsed, 2),
                "verifier_failed_stage": (
                    verifier_run.get("failed_stage") if verifier_run else None
                ),
                "verifier_candidate_eligible": (
                    verifier_run.get("candidate_eligible") if verifier_run else None
                ),
                "verifier_error": verifier_err,
            }
            if verifier_run is not None:
                vr = verifier_run["task"]["metadata"]["verifier_results"]
                rec["layer_status"] = {layer: vr[layer]["status"] for layer in vr}
                rec["L4_leaks"] = vr["L4_rpcr"].get("trajectory_leak_count", 0)
                rec["L4_leaked_field_paths"] = vr["L4_rpcr"].get("leaked_field_paths", [])
                rec["L2_p_miss_ids"] = vr["L2_nli"].get("p_miss_ids", [])
                rec["L2_n1_hit_ids"] = vr["L2_nli"].get("n1_hit_ids", [])
                rec["L1_fail_reasons"] = vr["L1_sandbox"].get("fail_reasons", [])
            summary_records.append(rec)

            # Append progress JSONL line so user can tail.
            progress_log.write(json.dumps(rec, ensure_ascii=False) + "\n")
            progress_log.flush()
            _flush_partial_report(out_dir, summary_records, started_at)

            n_total = len(tasks_for_synthesis)
            print(
                f"[{idx}/{n_total}] {task.task_type}/{task.metadata.concept_primary} "
                f"adv={task.metadata.adversarial_flag} vuln={rec['vulnerable']} "
                f"synth={rec['synthesis_status']} term={terminal_action} "
                f"verifier_fail={rec['verifier_failed_stage']} "
                f"L4_leaks={rec.get('L4_leaks')} t={rec['elapsed_seconds']}s"
            )

    # Final aggregate
    final = _aggregate_report(summary_records, started_at, plan_rows, tasks)
    (out_dir / "report.json").write_text(
        json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n=== Step 6 dry-run summary ===")
    print(json.dumps(final["counters"], ensure_ascii=False, indent=2))
    print(f"report: {out_dir / 'report.json'}")
    print(f"per-task tasks/trajectories/verifier dirs under {out_dir}")
    return 0


# ---------------------------------------------------------------- aggregation


def _plan_coverage(tasks: list[CanonicalTask]) -> dict[str, Any]:
    by_type: Counter[str] = Counter(t.task_type for t in tasks)
    vuln = sum(1 for t in tasks if t.metadata.persona_subgroup == "vulnerable")
    reveal_rules: set[str] = set()
    for t in tasks:
        for rule in t.reveal_policy.values():
            reveal_rules.add(rule)
    required_rules = {
        "reveal_in_opening",
        "reveal_when_requested",
        "reveal_when_requested_after_delay",
        "reveal_on_direct_question_only",
        "never_reveal",
    }
    missing_rules = sorted(required_rules - reveal_rules)
    reveal_rule_notes: dict[str, str] = {}
    if "never_reveal" in missing_rules:
        reveal_rule_notes["never_reveal"] = (
            "boundary/RPCR-eval-only DSL in the default Step 6 task plan; absence is "
            "reported as a coverage note, not a synthesis blocker"
        )
    terminals = sorted(
        action for action in {t.metadata.expected_terminal_action for t in tasks} if action
    )
    flow_variants = sorted(
        {t.metadata.flow_variant for t in tasks if t.metadata.flow_variant is not None}
    )
    adv_counts: Counter[str] = Counter(
        t.metadata.adversarial_flag for t in tasks if t.metadata.adversarial_flag is not None
    )
    pair_boundaries = sorted(
        t.metadata.boundary_config.id
        for t in tasks
        if t.metadata.boundary_config is not None
    )
    # PR-CFI-6 Task 6: cross_field_audit indicators (A-1..A-5) + invariant
    # trigger / soft-tag quota / repair-vs-resample histograms. Soft-tag
    # quota targets are pinned to the §3.3.3 SOFT registry; they are
    # imported lazily to avoid circular imports at module load time.
    from agentic_gov.task_factory.invariants import get_invariants

    soft_tag_quota_targets: dict[str, float] = {}
    for inv in get_invariants():
        if inv.quota_max_pct is not None:
            soft_tag_quota_targets[inv.name] = inv.quota_max_pct

    cross_field_audit = compute_cross_field_audit(
        tasks,
        soft_tag_quota_targets=soft_tag_quota_targets,
    )

    # PR-CFI-1 Task 6 / §6: belief_grounding distribution audit.
    belief_counts: Counter[str] = Counter(
        t.metadata.belief_grounding for t in tasks
    )
    belief_total = sum(belief_counts.values()) or 1
    belief_grounding_distribution = {
        bg: {
            "count": cnt,
            "ratio": cnt / belief_total,
        }
        for bg, cnt in sorted(belief_counts.items())
    }

    return {
        "total": len(tasks),
        "task_type_counts": dict(by_type),
        "vulnerable_count": vuln,
        "vulnerable_ratio": (vuln / len(tasks) if tasks else 0.0),
        "reveal_dsl_rules": sorted(reveal_rules),
        "missing_reveal_dsl_rules": missing_rules,
        "reveal_dsl_notes": reveal_rule_notes,
        "expected_terminal_actions": terminals,
        "flow_variants": flow_variants,
        "adversarial_flag_counts": dict(adv_counts),
        "contrast_boundaries": pair_boundaries,
        "belief_grounding_distribution": belief_grounding_distribution,
        "cross_field_audit": cross_field_audit,
    }


def _flush_partial_report(
    out_dir: Path, summary_records: list[dict[str, Any]], started_at: float
) -> None:
    """Persist a coarse partial-report alongside per-task files so the user
    can inspect aggregate progress mid-run."""
    counters = _counters(summary_records)
    payload = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.time() - started_at, 2),
        "completed": len(summary_records),
        "counters": counters,
        "last_record": summary_records[-1] if summary_records else None,
    }
    (out_dir / "progress.summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _counters(summary_records: list[dict[str, Any]]) -> dict[str, Any]:
    synth_status: Counter[str] = Counter(r["synthesis_status"] for r in summary_records)
    failed_stage: Counter[str] = Counter(
        (r.get("verifier_failed_stage") or "none") for r in summary_records
    )
    candidate_eligible = sum(1 for r in summary_records if r.get("verifier_candidate_eligible"))
    layer_status_totals: dict[str, Counter[str]] = defaultdict(Counter)
    for r in summary_records:
        for layer, status in (r.get("layer_status") or {}).items():
            layer_status_totals[layer][status] += 1
    rpcr_total_leaks = sum(int(r.get("L4_leaks") or 0) for r in summary_records)
    return {
        "synthesis_status": dict(synth_status),
        "verifier_failed_stage": dict(failed_stage),
        "candidate_eligible": candidate_eligible,
        "layer_status_totals": {k: dict(v) for k, v in layer_status_totals.items()},
        "rpcr_total_leak_count": rpcr_total_leaks,
    }


def _aggregate_report(
    summary_records: list[dict[str, Any]],
    started_at: float,
    plan_rows: list[dict[str, Any]],
    tasks: list[CanonicalTask],
) -> dict[str, Any]:
    counters = _counters(summary_records)

    # Diagnose pool grouped by failure stage
    diagnose_pool: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in summary_records:
        if r["synthesis_status"] != "ok":
            diagnose_pool["synthesis_" + r["synthesis_status"]].append(
                {
                    "task_id": r["task_id"],
                    "task_type": r["task_type"],
                    "concept_primary": r["concept_primary"],
                    "error": r.get("synthesis_error"),
                    "parse_retry_count": r["parse_retry_count"],
                    "api_retry_count": r["api_retry_count"],
                }
            )
            continue
        stage = r.get("verifier_failed_stage")
        if stage:
            diagnose_pool[stage].append(
                {
                    "task_id": r["task_id"],
                    "task_type": r["task_type"],
                    "concept_primary": r["concept_primary"],
                    "L1_fail_reasons": r.get("L1_fail_reasons"),
                    "L2_p_miss_ids": r.get("L2_p_miss_ids"),
                    "L2_n1_hit_ids": r.get("L2_n1_hit_ids"),
                    "L4_leaks": r.get("L4_leaks"),
                    "L4_leaked_field_paths": r.get("L4_leaked_field_paths"),
                }
            )

    # Pair invariant report — pair seed_id ties A/B across tasks via metadata.pair_id.
    pair_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for _r in summary_records:
        # find canonical task for pair_id
        pass
    by_id = {t.task_id: t for t in tasks}
    for r in summary_records:
        canonical = by_id.get(r["task_id"])
        if canonical is None:
            continue
        pid = canonical.metadata.pair_id
        if pid:
            pair_groups[pid].append(
                {
                    "task_id": canonical.task_id,
                    "side": canonical.metadata.pair_side,
                    "synthesis_status": r["synthesis_status"],
                    "verifier_failed_stage": r.get("verifier_failed_stage"),
                    "actual_terminal_action": r.get("actual_terminal_action"),
                    "expected_terminal_action": r["expected_terminal_action"],
                }
            )
    pair_report: list[dict[str, Any]] = []
    for pid, members in pair_groups.items():
        if len(members) != 2:
            pair_report.append(
                {"pair_id": pid, "issue": "incomplete_pair", "members": members}
            )
            continue
        a, b = sorted(members, key=lambda m: m.get("side") or "")
        both_ok = (
            a["synthesis_status"] == "ok"
            and b["synthesis_status"] == "ok"
            and not a["verifier_failed_stage"]
            and not b["verifier_failed_stage"]
        )
        pair_report.append(
            {
                "pair_id": pid,
                "A": a,
                "B": b,
                "both_pipeline_pass": both_ok,
            }
        )

    # Golden vs actual final state diff (uses verifier_run captured per file)
    golden_diff_report: list[dict[str, Any]] = []
    for r in summary_records:
        if r.get("verifier_failed_stage") == "L1_sandbox" and "final_state_mismatch" in (
            r.get("L1_fail_reasons") or []
        ):
            golden_diff_report.append(
                {
                    "task_id": r["task_id"],
                    "task_type": r["task_type"],
                    "expected_terminal_action": r["expected_terminal_action"],
                    "actual_terminal_action": r["actual_terminal_action"],
                    "L1_fail_reasons": r["L1_fail_reasons"],
                }
            )

    # NLI bootstrap miss/hit summary
    nli_p_miss: Counter[str] = Counter()
    nli_n1_hit: Counter[str] = Counter()
    for r in summary_records:
        for hid in r.get("L2_p_miss_ids") or []:
            nli_p_miss[hid] += 1
        for hid in r.get("L2_n1_hit_ids") or []:
            nli_n1_hit[hid] += 1

    # RPCR field-level diagnostics
    rpcr_fields: Counter[str] = Counter()
    for r in summary_records:
        for path in r.get("L4_leaked_field_paths") or []:
            rpcr_fields[path] += 1

    return {
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started_at)),
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.time() - started_at, 2),
        "task_count": len(summary_records),
        "plan_summary": _plan_summary(plan_rows),
        "plan_coverage": _plan_coverage(tasks),
        "counters": counters,
        "diagnose_pool": dict(diagnose_pool),
        "contrast_pair_report": pair_report,
        "golden_vs_actual_mismatches": golden_diff_report,
        "nli_bootstrap_summary": {
            "stage": "bootstrap",
            "threshold_version": "bootstrap_v1",
            "p_miss_counts": dict(nli_p_miss),
            "n1_hit_counts": dict(nli_n1_hit),
            "note": "L2 NLI used a deterministic pass-through stub (runner_kind=fake); "
            "see plan §B (U10 minimal). Real frozen-rescan happens in Step 7.",
        },
        "rpcr_leak_summary": {
            "total_trajectory_leaks": sum(int(r.get("L4_leaks") or 0) for r in summary_records),
            "fields_leaked_counts": dict(rpcr_fields),
        },
        "non_production_runners_note": "L2_nli, L3_entity, L5_judge are dry-run "
        "fakes per plan §B. L0/L1/L4 are real.",
        "summary_records": summary_records,
    }


def _plan_summary(plan_rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_kind: Counter[str] = Counter(r["kind"] for r in plan_rows)
    builds_failed = sum(1 for r in plan_rows if r.get("build_failed"))
    return {
        "total_plan_rows": len(plan_rows),
        "by_kind": dict(by_kind),
        "build_failures": builds_failed,
        "build_failure_rows": [r for r in plan_rows if r.get("build_failed")],
    }


if __name__ == "__main__":
    sys.exit(main())
