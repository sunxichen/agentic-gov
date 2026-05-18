"""Naturalized-pair canary: verify PR-NAT-1 fix lands at the verifier layer.

Context (2026-05-18):
  run_04_flash_full_240 had 7/8 ``__nat`` tasks fail L3_entity with
  ``malformed_or_identity_naturalized``. Root cause was that
  ``_make_naturalized_task`` did not persist ``original_utterance`` /
  ``rewritten_utterance`` into task metadata, so L3_entity saw ``None``
  and rejected unconditionally. The fix adds the two fields to
  ``TaskMetadata`` and writes them at task-build time.

What this canary does (8 tasks, ~1 RMB, ~5-10 min):
  1. Loads canonical (non-``__nat``) pair tasks from the run_04 baseline.
  2. Naturalizes 4 pairs via ``ProductionNaturalizedRewriter`` (real flash LLM).
  3. Asserts every produced ``__nat`` task has BOTH ``original_utterance``
     and ``rewritten_utterance`` non-empty and distinct (the wiring fix).
  4. Synthesizes a trajectory per task with deepseek-v4-flash.
  5. Runs the Step 7 mini-gate verifier on each trajectory.
  6. Reports L3_entity pass/fail and exits non-zero if any ``__nat`` task
     fails L3_entity with ``malformed_or_identity_naturalized`` (which would
     mean the fix did not actually land).

Usage:
  uv run python scripts/run_phase2_natpair_canary.py \\
      --out-dir docs/thoughts/phase2-stage-b-pilot/run_06_natpair_canary_2026-05-18

  Requires OPENAI_API_KEY (loaded from .env if present).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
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
from agentic_gov.entity_preserving import (
    NaturalizedPairBatchConfig,
    ProductionNaturalizedRewriter,
    generate_naturalized_pairs,
)
from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.synthesis import SynthesisConfig, synthesize_trajectory
from agentic_gov.synthesis.llm_client import OpenAITeacher
from agentic_gov.verifier import (
    DEFAULT_JUDGE_PROMPT_PATH,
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
    "docs/thoughts/phase2-stage-b-pilot/run_06_natpair_canary_2026-05-18"
)


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--baseline-dir", type=Path, default=BASELINE_RUN_DIR)
    p.add_argument(
        "--pair-count",
        type=int,
        default=4,
        help="Number of canonical pairs to naturalize (each yields 2 __nat tasks).",
    )
    p.add_argument("--seed", type=int, default=20260518)
    p.add_argument("--model", default=FLASH)
    p.add_argument("--max-turns", type=int, default=20)
    p.add_argument("--parse-max-retries", type=int, default=3)
    p.add_argument("--timeout-seconds", type=float, default=90.0)
    p.add_argument("--agent-max-tokens", type=int, default=1600)
    p.add_argument("--user-max-tokens", type=int, default=300)
    p.add_argument("--naturalized-timeout", type=float, default=30.0)
    p.add_argument("--naturalized-temperature", type=float, default=0.7)
    p.add_argument("--naturalized-concurrency", type=int, default=2)
    p.add_argument("--nli-model-id", default="MoritzLaurer/mDeBERTa-v3-base-mnli-xnli")
    p.add_argument("--nli-device", default="cpu")
    p.add_argument("--judge-model", default=FLASH)
    p.add_argument("--adjudicator-model", default=FLASH)
    return p


def _load_canonical_pairs(
    baseline_dir: Path,
) -> list[tuple[CanonicalTask, CanonicalTask]]:
    tasks_dir = baseline_dir / "tasks"
    if not tasks_dir.exists():
        raise SystemExit(f"baseline tasks dir missing: {tasks_dir}")
    grouped: dict[str, dict[str, CanonicalTask]] = {}
    for p in sorted(tasks_dir.glob("*.json")):
        if "__nat" in p.stem:
            continue
        task = CanonicalTask.model_validate(json.loads(p.read_text(encoding="utf-8")))
        pair_id = task.metadata.pair_id
        side = task.metadata.pair_side
        if not pair_id or pair_id.endswith("__nat") or side not in {"A", "B"}:
            continue
        grouped.setdefault(pair_id, {})[side] = task
    out: list[tuple[CanonicalTask, CanonicalTask]] = []
    for _pair_id, sides in sorted(grouped.items()):
        if "A" in sides and "B" in sides:
            out.append((sides["A"], sides["B"]))
    return out


def _assert_natpair_metadata_persisted(nat_tasks: list[CanonicalTask]) -> list[str]:
    """Return list of error messages if any task is missing the new fields."""

    errors: list[str] = []
    for t in nat_tasks:
        md = t.metadata
        if md.original_utterance is None or not md.original_utterance.strip():
            errors.append(f"{t.task_id}: original_utterance missing/empty")
        if md.rewritten_utterance is None or not md.rewritten_utterance.strip():
            errors.append(f"{t.task_id}: rewritten_utterance missing/empty")
        if (
            md.original_utterance
            and md.rewritten_utterance
            and md.original_utterance.strip() == md.rewritten_utterance.strip()
        ):
            errors.append(f"{t.task_id}: rewritten_utterance equals original_utterance")
    return errors


async def _produce_naturalized_tasks(
    args: argparse.Namespace,
    canonical_pairs: list[tuple[CanonicalTask, CanonicalTask]],
) -> list[CanonicalTask]:
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    rewriter = ProductionNaturalizedRewriter(
        model_id=args.model,
        base_url=None,
        timeout=args.naturalized_timeout,
        temperature=args.naturalized_temperature,
    )
    config = NaturalizedPairBatchConfig(
        output_path=out_dir / "agent_sft_naturalized_pairs.jsonl",
        diagnose_path=out_dir / "naturalized_diagnose.jsonl",
        fraction=1.0,
        min_pairs=args.pair_count,
        max_pairs=args.pair_count,
        seed=args.seed,
        concurrency=args.naturalized_concurrency,
    )
    report = await generate_naturalized_pairs(
        canonical_pairs, rewriter=rewriter, config=config
    )
    (out_dir / "naturalized_report.json").write_text(
        json.dumps(
            {
                "requested_pair_count": args.pair_count,
                "total_canonical_pairs": report.total_canonical_pairs,
                "selected_for_naturalization": report.selected_for_naturalization,
                "passed": report.passed,
                "dropped": report.dropped,
                "total_written": report.total_written,
                "drop_reasons": dict(report.drop_reasons),
                "errors": list(report.errors),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    nat_path = out_dir / "agent_sft_naturalized_pairs.jsonl"
    naturalized: list[CanonicalTask] = []
    if nat_path.exists():
        with nat_path.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    naturalized.append(CanonicalTask.model_validate(json.loads(line)))
    return naturalized


def _run_synthesis(
    args: argparse.Namespace, tasks: list[CanonicalTask]
) -> list[tuple[CanonicalTask, Any]]:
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

    records: list[tuple[CanonicalTask, Any]] = []
    started = time.time()
    for i, task in enumerate(tasks, 1):
        agent_t = RecordingTeacher(inner_agent, "agent")
        user_t = RecordingTeacher(inner_user, "user")
        t0 = time.time()
        outcome = None
        err: str | None = None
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
        status = "ok" if (outcome and err is None) else "fail"
        print(
            f"[natpair-canary {i}/{len(tasks)}] {task.task_id} "
            f"status={status} elapsed={elapsed}s err={err if err else ''}"
        )
    print(
        f"[natpair-canary] synthesis done: {len(records)}/{len(tasks)} ok in "
        f"{round(time.time() - started, 1)}s"
    )
    return records


def _l3_audit(verifier_dir: Path, task_ids: list[str]) -> dict[str, Any]:
    rows: dict[str, dict[str, Any]] = {}
    l3_pass = 0
    l3_fail = 0
    l3_other = 0
    fail_reasons: Counter[str] = Counter()
    for tid in task_ids:
        vp = verifier_dir / f"{tid}.json"
        if not vp.exists():
            rows[tid] = {"status": "missing"}
            continue
        v = json.loads(vp.read_text(encoding="utf-8"))
        counts = v.get("report", {}).get("layer_counts", {}).get("L3_entity", {})
        passed = int(counts.get("passed", 0))
        failed = int(counts.get("failed", 0))
        if passed and not failed:
            l3_pass += 1
            row_status = "passed"
        elif failed:
            l3_fail += 1
            row_status = "failed"
        else:
            l3_other += 1
            row_status = "other"
        reasons = []
        for entry in v.get("diagnose_pool", {}).get("L3_entity", []) or []:
            for r in entry.get("fail_reasons", []) or []:
                fail_reasons[r] += 1
                reasons.append(r)
        rows[tid] = {
            "status": row_status,
            "failed_stage": v.get("failed_stage"),
            "candidate_eligible": bool(v.get("candidate_eligible")),
            "l3_fail_reasons": reasons,
        }
    return {
        "l3_pass_count": l3_pass,
        "l3_fail_count": l3_fail,
        "l3_other_count": l3_other,
        "l3_fail_reason_counts": dict(fail_reasons),
        "per_task": rows,
    }


async def _amain(args: argparse.Namespace) -> int:
    _load_dotenv(Path(".env"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY missing; set it via .env or env var")

    canonical_pairs = _load_canonical_pairs(args.baseline_dir)
    print(
        f"[natpair-canary] loaded {len(canonical_pairs)} canonical pairs "
        f"from {args.baseline_dir}"
    )
    if len(canonical_pairs) < args.pair_count:
        raise SystemExit(
            f"need >= {args.pair_count} canonical pairs; baseline has {len(canonical_pairs)}"
        )
    # Deterministic shuffle so the same seed always picks the same pairs.
    rng = random.Random(args.seed)
    rng.shuffle(canonical_pairs)
    canonical_pairs = canonical_pairs[: args.pair_count]

    print(f"[natpair-canary] naturalizing {len(canonical_pairs)} pairs ...")
    naturalized = await _produce_naturalized_tasks(args, canonical_pairs)
    print(f"[natpair-canary] produced {len(naturalized)} naturalized tasks")
    if not naturalized:
        raise SystemExit("no naturalized tasks produced; see naturalized_report.json")

    metadata_errors = _assert_natpair_metadata_persisted(naturalized)
    metadata_status = "passed" if not metadata_errors else "failed"
    (args.out_dir / "metadata_audit.json").write_text(
        json.dumps(
            {"status": metadata_status, "errors": metadata_errors},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[natpair-canary] metadata persistence audit: {metadata_status}")
    if metadata_errors:
        for msg in metadata_errors:
            print(f"  - {msg}")

    records = _run_synthesis(args, naturalized)
    if not records:
        raise SystemExit("no trajectories synthesized; aborting before verifier")

    print("[natpair-canary] loading NLI checker / judge / adjudicator ...")
    bundle = load_frozen_bundle()
    nli = LocalTransformersNliChecker(model_id=args.nli_model_id, device=args.nli_device)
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

    audit = _l3_audit(
        args.out_dir / "step7_minigate" / "verifier",
        [t.task_id for t, _ in records],
    )

    verdict = "PASS"
    reasons: list[str] = []
    if metadata_errors:
        verdict = "FAIL"
        reasons.append(f"metadata persistence audit failed: {len(metadata_errors)} task(s)")
    if audit["l3_fail_count"] > 0:
        verdict = "FAIL"
        reasons.append(
            f"L3_entity failed on {audit['l3_fail_count']}/{len(records)} task(s); "
            f"reasons={audit['l3_fail_reason_counts']}"
        )
    if audit["l3_other_count"] > 0 and audit["l3_pass_count"] == 0:
        verdict = "FAIL"
        reasons.append("no L3_entity passes recorded; check verifier wiring")

    summary = {
        "out_dir": str(args.out_dir),
        "baseline_dir": str(args.baseline_dir),
        "pair_count_requested": args.pair_count,
        "naturalized_task_count": len(naturalized),
        "synthesized_count": len(records),
        "metadata_audit_status": metadata_status,
        "metadata_audit_errors": metadata_errors,
        "l3_audit": audit,
        "verifier_failed_stage_counts": verifier_summary.get("failed_stage_counts", {}),
        "verifier_runtime_errors": verifier_summary.get("runtime_errors", []),
        "verdict": verdict,
        "verdict_reasons": reasons,
    }
    (args.out_dir / "natpair_canary_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("\n========== NATPAIR CANARY VERDICT ==========")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if verdict == "PASS" else 1


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    return asyncio.run(_amain(args))


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
