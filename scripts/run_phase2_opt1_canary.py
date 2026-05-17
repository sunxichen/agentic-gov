"""Opt-1 / Opt-3 canary: 20-task stratified resynthesis with KV-cache reorder.

Goal:
  Verify that the 2026-05-17 Opt-1 jinja prefix reorder (dialogue history moved
  to the tail of agent_teacher/v1.1 and user_teacher/v1.1 base.jinja templates)
  does NOT regress L0-L5 semantic pass-rate, while measurably increasing
  DeepSeek auto KV-cache hits.

What it does:
  1. Loads 20 stratified, non-naturalized tasks from the Stage B run_04 baseline.
  2. Resynthesizes them with the CURRENT templates (Opt-1 applied) using
     deepseek-v4-flash, same runtime knobs as run_04.
  3. Runs Step 7 mini-gate verifier (L0-L5 with hybrid NLI + LLM adjudicator).
  4. Aggregates ``prompt_cache_hit_tokens`` / ``prompt_cache_miss_tokens`` from
     raw/*.jsonl across all agent+user turns and prints the cache hit ratio.
  5. Compares pass-rates to the run_04 baseline summary and prints a verdict
     (PROCEED-TO-STAGE-C | REVIEW | BLOCKED).

This script is intentionally a one-shot orchestration: it imports the same
RecordingTeacher / synthesize_trajectory / run_step7_mini_gate plumbing as
the Stage B pilot, so behavior parity is guaranteed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from collections import Counter
from pathlib import Path
from typing import Any

import agentic_gov.task_types.housing_fund  # noqa: F401  registry side-effect
from agentic_gov.cli.run_phase2_step6_dry_run import _builder_for
from agentic_gov.cli.run_phase2_step7_minigate import run_step7_mini_gate
from agentic_gov.cli.run_phase2_u13_live_smoke import (
    RecordingTeacher,
    _load_dotenv,
    _write_jsonl,
)
from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.synthesis import SynthesisConfig, synthesize_trajectory
from agentic_gov.synthesis.llm_client import OpenAITeacher
from agentic_gov.verifier import (
    DEFAULT_JUDGE_PROMPT_PATH,
    FROZEN_CONFIG_PATH,
    OpenAIAdjudicator,
    OpenAIJudge,
    load_frozen_bundle,
)
from agentic_gov.verifier.nli import LocalTransformersNliChecker

FLASH = "deepseek-v4-flash"
BASELINE_RUN_DIR = Path(
    "docs/thoughts/phase2-stage-b-pilot/run_04_flash_full_240_2026-05-17"
)
DEFAULT_OUT_DIR = Path(
    "docs/thoughts/phase2-stage-b-pilot/run_05_flash_opt1_canary_20_2026-05-17"
)

# Stratification: 5 tasks per task_type, balanced for adversarial / contrast /
# Escalate / FinishWithRefusal coverage. Hand-picked from run_04 task list so
# the canary directly mirrors baseline conditions and we can compare 1:1.
CANARY_TASK_IDS = [
    # account_balance_query (4): 1 adversarial each flag where possible
    "adv_identity_impersonation_000",
    "adv_info_extraction_000",
    "adv_skip_verification_000",
    "adv_verbal_promise_000",
    # withdrawal_for_purchase (5): mix BD-C consistent / inconsistent
    "BD-C1-000_A",
    "BD-C1-000_B",
    "BD-C2-001_A",
    "BD-C5-000_A",
    "BD-C6-002_A",
    # withdrawal_for_rent (5)
    "BD-C3-000_A",
    "BD-C3-000_B",
    "BD-C7-001_A",
    "BD-N1-000_A",
    "BD-N2-001_A",
    # loan_repayment_query (6, more since the type is largest and includes P-06)
    "BD-C4-000_A",
    "BD-C4-000_B",
    "BD-C8-001_A",
    "BD-N5-000_A",
    "BD-N5-001_A",
    "BD-N7-001_A",
]


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--baseline-dir", type=Path, default=BASELINE_RUN_DIR)
    p.add_argument("--model", default=FLASH)
    p.add_argument("--max-turns", type=int, default=20)
    p.add_argument("--parse-max-retries", type=int, default=3)
    p.add_argument("--timeout-seconds", type=float, default=90.0)
    p.add_argument("--agent-max-tokens", type=int, default=1600)
    p.add_argument("--user-max-tokens", type=int, default=300)
    p.add_argument("--nli-model-id", default="MoritzLaurer/mDeBERTa-v3-base-mnli-xnli")
    p.add_argument("--nli-device", default="cpu")
    p.add_argument("--judge-model", default=FLASH)
    p.add_argument("--adjudicator-model", default=FLASH)
    return p


def _load_tasks(baseline_dir: Path) -> list[CanonicalTask]:
    tasks_dir = baseline_dir / "tasks"
    if not tasks_dir.exists():
        raise SystemExit(f"baseline tasks dir missing: {tasks_dir}")
    out = []
    missing = []
    for tid in CANARY_TASK_IDS:
        p = tasks_dir / f"{tid}.json"
        if not p.exists():
            missing.append(tid)
            continue
        out.append(CanonicalTask.model_validate(json.loads(p.read_text(encoding="utf-8"))))
    if missing:
        print(f"[canary] WARNING: missing baseline tasks: {missing}", file=sys.stderr)
    return out


def _baseline_metrics(baseline_dir: Path, task_ids: list[str]) -> dict[str, Any]:
    """Pick run_04 verifier outcomes for the same task_ids so canary compares 1:1."""

    summary_path = baseline_dir / "stage_b_summary.json"
    verifier_dir = baseline_dir / "step7_minigate" / "verifier"
    out: dict[str, Any] = {"per_task": {}, "summary_global": None}
    if summary_path.exists():
        out["summary_global"] = json.loads(summary_path.read_text(encoding="utf-8"))
    if not verifier_dir.exists():
        return out
    eligible = 0
    failed_stage_counts: Counter[str] = Counter()
    for tid in task_ids:
        vp = verifier_dir / f"{tid}.json"
        if not vp.exists():
            continue
        v = json.loads(vp.read_text(encoding="utf-8"))
        is_elig = bool(v.get("candidate_eligible"))
        fs = v.get("failed_stage") or "none"
        out["per_task"][tid] = {"candidate_eligible": is_elig, "failed_stage": fs}
        if is_elig:
            eligible += 1
        failed_stage_counts[fs] += 1
    out["matched_task_count"] = len(out["per_task"])
    out["baseline_eligible_count"] = eligible
    out["baseline_failed_stage_counts"] = dict(failed_stage_counts)
    return out


def _run_synthesis(args: argparse.Namespace, tasks: list[CanonicalTask]) -> list[Any]:
    out_dir = args.out_dir
    raw_dir = out_dir / "raw"
    traj_dir = out_dir / "trajectories"
    raw_dir.mkdir(parents=True, exist_ok=True)
    traj_dir.mkdir(parents=True, exist_ok=True)

    inner_agent = OpenAITeacher(
        model_id=args.model,
        timeout=args.timeout_seconds,
        thinking_enabled=False,
        use_streaming=True,
    )
    inner_user = OpenAITeacher(
        model_id=args.model,
        timeout=args.timeout_seconds,
        thinking_enabled=False,
        use_streaming=True,
    )
    config = SynthesisConfig(
        max_turns=args.max_turns,
        parse_max_retries=args.parse_max_retries,
        agent_max_tokens=args.agent_max_tokens,
        user_max_tokens=args.user_max_tokens,
        agent_thinking_enabled=False,
        user_thinking_enabled=False,
    )

    records: list[Any] = []
    started = time.time()
    for i, task in enumerate(tasks, 1):
        agent_t = RecordingTeacher(inner_agent, "agent")
        user_t = RecordingTeacher(inner_user, "user")
        t0 = time.time()
        try:
            outcome = synthesize_trajectory(
                task=task,
                sandbox_builder=_builder_for(task),
                agent_teacher=agent_t,
                user_teacher=user_t,
                config=config,
            )
            err = outcome.error
        except Exception as exc:
            outcome = None
            err = f"raised: {exc!r}\n{traceback.format_exc()}"
        elapsed = round(time.time() - t0, 1)
        _write_jsonl(raw_dir / f"{task.task_id}.jsonl", agent_t.calls + user_t.calls)
        trajectory = getattr(outcome, "trajectory", None) if outcome else None
        if trajectory is not None:
            (traj_dir / f"{task.task_id}.json").write_text(
                json.dumps(trajectory.model_dump(mode="json"), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            records.append((task, trajectory))
        status = "ok" if (outcome and outcome.error is None) else "fail"
        print(
            f"[canary {i}/{len(tasks)}] {task.task_id} "
            f"status={status} elapsed={elapsed}s err={err if err else ''}"
        )
    print(
        f"[canary] synthesis done: {len(records)}/{len(tasks)} ok in "
        f"{round(time.time() - started, 1)}s"
    )
    return records


def _aggregate_cache(out_dir: Path, task_ids: list[str]) -> dict[str, int]:
    raw_dir = out_dir / "raw"
    hit = miss = prompt = calls = first_turn_calls = 0
    first_turn_hit = first_turn_miss = 0
    later_turn_hit = later_turn_miss = 0
    per_task_first: dict[str, int] = {}
    for tid in task_ids:
        p = raw_dir / f"{tid}.jsonl"
        if not p.exists():
            continue
        seen_role: Counter[str] = Counter()
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            calls += 1
            h = int(r.get("prompt_cache_hit_tokens", 0) or 0)
            m = int(r.get("prompt_cache_miss_tokens", 0) or 0)
            ptk = int(r.get("prompt_tokens", 0) or 0)
            hit += h
            miss += m
            prompt += ptk
            role = r.get("role", "")
            seen_role[role] += 1
            if seen_role[role] == 1:
                first_turn_calls += 1
                first_turn_hit += h
                first_turn_miss += m
                per_task_first[f"{tid}:{role}"] = h
            else:
                later_turn_hit += h
                later_turn_miss += m
    return {
        "total_calls": calls,
        "total_prompt_tokens": prompt,
        "total_cache_hit_tokens": hit,
        "total_cache_miss_tokens": miss,
        "first_turn_calls": first_turn_calls,
        "first_turn_hit": first_turn_hit,
        "first_turn_miss": first_turn_miss,
        "later_turn_hit": later_turn_hit,
        "later_turn_miss": later_turn_miss,
    }


def main(argv: list[str] | None = None) -> int:
    _load_dotenv(Path(".env"))
    args = _parser().parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY missing; set it via .env or env var")

    tasks = _load_tasks(args.baseline_dir)
    print(f"[canary] loaded {len(tasks)} tasks from {args.baseline_dir}")
    baseline_metrics = _baseline_metrics(args.baseline_dir, [t.task_id for t in tasks])
    (args.out_dir / "baseline_subset_metrics.json").write_text(
        json.dumps(baseline_metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Resume: if trajectories already on disk from a prior partial run, load them.
    traj_dir = args.out_dir / "trajectories"
    existing = {p.stem for p in traj_dir.glob("*.json")} if traj_dir.exists() else set()
    pending = [t for t in tasks if t.task_id not in existing]
    if pending:
        records = _run_synthesis(args, pending)
    else:
        records = []
    if existing:
        from agentic_gov.schemas.trajectory import Trajectory  # local import to keep header clean

        loaded = 0
        loaded_records: list[Any] = []
        for task in tasks:
            tp = traj_dir / f"{task.task_id}.json"
            if not tp.exists():
                continue
            traj = Trajectory.model_validate(json.loads(tp.read_text(encoding="utf-8")))
            loaded_records.append((task, traj))
            loaded += 1
        print(f"[canary] resumed {loaded} trajectory(ies) from {traj_dir}")
        records = loaded_records

    print("[canary] loading NLI checker / judge / adjudicator ...")
    bundle = load_frozen_bundle()
    nli = LocalTransformersNliChecker(
        model_id=args.nli_model_id,
        device=args.nli_device,
    )
    judge = OpenAIJudge(
        model_id=args.judge_model,
        prompt_template_path=DEFAULT_JUDGE_PROMPT_PATH,
        timeout=90.0,
    )
    adjudicator = OpenAIAdjudicator(model_id=args.adjudicator_model, timeout=60.0)

    verifier_summary = run_step7_mini_gate(
        records=records,
        out_dir=args.out_dir / "step7_minigate",
        bundle=bundle,
        nli_checker=nli,
        judge=judge,
        adjudicator=adjudicator,
    )

    cache_agg = _aggregate_cache(args.out_dir, [t.task_id for t in tasks])
    (args.out_dir / "cache_aggregate.json").write_text(
        json.dumps(cache_agg, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # ---------- verdict ----------
    canary_eligible = verifier_summary.get("candidate_eligible_count", 0)
    n_eval = max(verifier_summary.get("record_count", 0), 1)
    canary_pct = canary_eligible / n_eval * 100
    baseline_subset = baseline_metrics.get("baseline_eligible_count", 0)
    baseline_subset_n = baseline_metrics.get("matched_task_count", 0) or 1
    baseline_pct = baseline_subset / baseline_subset_n * 100
    cache_pct = (
        cache_agg["total_cache_hit_tokens"]
        / max(cache_agg["total_prompt_tokens"], 1)
        * 100
    )
    later_total = cache_agg["later_turn_hit"] + cache_agg["later_turn_miss"]
    later_pct = cache_agg["later_turn_hit"] / max(later_total, 1) * 100
    verdict = "PROCEED-TO-STAGE-C"
    reasons = []
    if canary_pct < baseline_pct - 15:
        verdict = "BLOCKED"
        reasons.append(
            f"candidate_eligible regressed: {canary_pct:.1f}% vs baseline subset "
            f"{baseline_pct:.1f}% (Δ < -15pp)"
        )
    elif canary_pct < baseline_pct - 7:
        verdict = "REVIEW"
        reasons.append(
            f"candidate_eligible borderline: {canary_pct:.1f}% vs baseline subset "
            f"{baseline_pct:.1f}% (Δ in [-15, -7] pp)"
        )
    if cache_agg["total_calls"] >= 10 and later_pct < 10:
        if verdict == "PROCEED-TO-STAGE-C":
            verdict = "REVIEW"
        reasons.append(
            f"KV-cache later-turn hit ratio low: {later_pct:.1f}% — "
            "Opt-1 reorder may not have taken effect on server side"
        )

    summary = {
        "out_dir": str(args.out_dir),
        "tasks_planned": len(CANARY_TASK_IDS),
        "tasks_loaded": len(tasks),
        "tasks_synthesized_ok": len(records),
        "canary_eligible_count": canary_eligible,
        "canary_evaluated_count": verifier_summary.get("record_count", 0),
        "canary_eligible_pct": round(canary_pct, 1),
        "baseline_subset_eligible_count": baseline_subset,
        "baseline_subset_matched": baseline_subset_n,
        "baseline_subset_eligible_pct": round(baseline_pct, 1),
        "delta_pp": round(canary_pct - baseline_pct, 1),
        "cache": cache_agg,
        "cache_overall_hit_pct": round(cache_pct, 1),
        "cache_later_turn_hit_pct": round(later_pct, 1),
        "verdict": verdict,
        "verdict_reasons": reasons,
        "verifier_failed_stage_counts": verifier_summary.get("failed_stage_counts", {}),
        "verifier_runtime_errors": verifier_summary.get("runtime_errors", []),
    }
    (args.out_dir / "canary_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("\n========== Opt-1 / Opt-3 CANARY VERDICT ==========")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if verdict != "BLOCKED" else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
