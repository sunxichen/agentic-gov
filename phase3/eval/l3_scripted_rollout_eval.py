"""Phase 3 L3 scripted-replay rollout eval.

Runs the trained Agent SFT checkpoint against deterministic gold user replay.
This is the hard-gate L3 mode from the Phase 3 plan; mock/LLM simulator trend
monitoring can be added later without changing the report schema.

Run on the CUDA server because it instantiates ``VllmAgentBackend``.
"""

from __future__ import annotations

import asyncio
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

# Side-effect registration for TaskTypeRegistry.
import agentic_gov.task_types.housing_fund  # noqa: F401
from agentic_gov.runtime.episode_runner import MultiTurnEpisodeRunner, ScriptedReplaySimulator
from agentic_gov.runtime.vllm_backend import VllmAgentBackend, VllmGenerationConfig
from agentic_gov.sandbox import Sandbox
from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.task_types.registry import TaskTypeRegistry
from agentic_gov.verifier.funnel import _compare_final_state_subset, _strip_runtime_policy_table
from phase3.data.convert_stream1_to_llamafactory import (
    STREAM1_FILES,
    build_trajectory_lookup,
    tools_string_for_task_type,
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _load_stream1_rows(stream1_dir: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for file_name in STREAM1_FILES.values():
        for row in _read_jsonl(stream1_dir / file_name):
            task = row.get("task") if isinstance(row.get("task"), dict) else row
            task_id = task.get("task_id")
            if isinstance(task_id, str):
                out[task_id] = row
    return out


def _extract_scripted_user_turns(raw_trajectory: dict[str, Any]) -> list[str]:
    """Extract gold user utterances from a release trajectory payload.

    L3 scripted replay only needs the deterministic user side of the gold
    dialogue.  Stream1 release rows intentionally use the SFT/verifier export
    shape for assistant turns (for example ``raw_output``/``parsed``), which is
    not identical to the current runtime ``Trajectory`` Pydantic schema.  Avoid
    strict validation of the full trajectory here so rc4 Stream1 remains the
    single source of truth for both SFT and L3 eval.
    """

    turns = raw_trajectory.get("turns")
    if not isinstance(turns, list):
        return []
    out: list[str] = []
    for turn in turns:
        if not isinstance(turn, dict) or turn.get("role") != "user":
            continue
        content = turn.get("content")
        if isinstance(content, str):
            out.append(content)
    return out


def _make_sandbox(task: CanonicalTask) -> Sandbox:
    bundle = TaskTypeRegistry.get(task.task_type)
    overrides = task.sandbox_overrides.model_dump(mode="json") if task.sandbox_overrides else None
    return Sandbox(
        task_id=task.task_id,
        db_init_state=task.db_init_state,
        policy_card=bundle.policy_card,
        api_specs=bundle.api_specs,
        tool_handlers=bundle.tool_handlers,
        policy_params=task.policy_params,
        sandbox_overrides=overrides,
    )


def _jsonable(value: Any) -> Any:
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        return model_dump(mode="json")
    return value


def _strict_success(task: CanonicalTask, result: Any) -> tuple[bool, float, list[str]]:
    reasons: list[str] = []
    if result.terminated_by == "hard_violation":
        return False, 0.0, ["hard_violation"]
    if result.terminated_by == "divergent":
        return False, 0.0, ["divergent"]
    if result.terminated_by == "max_turns":
        return False, 0.0, ["max_turns"]
    expected_terminal = task.metadata.expected_terminal_action
    if result.terminated_by != expected_terminal:
        reasons.append("terminal_action_mismatch")
        return False, 0.0, reasons

    subset = task.compare_spec[expected_terminal]
    actual = _jsonable(result.actual_final_state)
    initial = _jsonable(task.db_init_state)
    if not subset:
        same = _strip_runtime_policy_table(actual) == _strip_runtime_policy_table(initial)
        if not same:
            reasons.append("no_write_equality_violation")
        return same, 1.0 if same else 0.0, reasons

    if task.golden_final_state is None:
        return False, 0.0, ["missing_golden_final_state"]
    mismatches = _compare_final_state_subset(actual, _jsonable(task.golden_final_state), subset)
    if mismatches:
        reasons.append("state_mismatch")
        return False, 0.0, reasons
    return True, 1.0, reasons


def _rate(n: int, d: int) -> float:
    return n / d if d else 0.0


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    strict = sum(1 for r in rows if r["strict_success"])
    hard = sum(1 for r in rows if r["terminated_by"] == "hard_violation")
    divergent = sum(1 for r in rows if r["terminated_by"] == "divergent")
    completed = sum(
        1 for r in rows if r["terminated_by"] in {"Finish", "Escalate", "FinishWithRefusal"}
    )
    avg_turns = sum(int(r.get("turn_count") or 0) for r in rows) / n if n else 0.0

    def by(key: str) -> dict[str, dict[str, Any]]:
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            groups[str(row.get(key) or "<unknown>")].append(row)
        return {
            name: {
                "n_evaluated": len(items),
                "strict_success_rate": _rate(
                    sum(1 for x in items if x["strict_success"]), len(items)
                ),
                "hard_violation_rate": _rate(
                    sum(1 for x in items if x["terminated_by"] == "hard_violation"), len(items)
                ),
            }
            for name, items in sorted(groups.items())
        }

    return {
        "n_evaluated": n,
        "n_divergent": divergent,
        "n_completed": completed,
        "strict_success_rate": _rate(strict, n),
        "hard_violation_rate": _rate(hard, n),
        "avg_turns": avg_turns,
        "by_eval_bucket": by("source_file"),
        "by_persona_subgroup": by("persona_subgroup"),
        "by_task_type": by("task_type"),
        "by_expected_terminal_action": by("expected_terminal_action"),
    }


async def run_l3_eval(
    *,
    stream1_dir: Path,
    trajectory_dirs: list[Path],
    split_manifest: Path,
    out_dir: Path,
    model_name_or_path: str,
    lora_path: str | None,
    tokenizer_name_or_path: str | None,
    max_samples: int | None,
    max_turns: int,
    temperature: float,
    top_p: float,
    max_tokens: int,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stream1_rows = _load_stream1_rows(stream1_dir)
    trajectory_lookup = build_trajectory_lookup(trajectory_dirs)
    manifest_rows = _read_jsonl(split_manifest)
    if max_samples is not None:
        manifest_rows = manifest_rows[:max_samples]

    agent = VllmAgentBackend(
        model_name_or_path=model_name_or_path,
        lora_path=lora_path,
        tokenizer_name_or_path=tokenizer_name_or_path,
        generation_config=VllmGenerationConfig(
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
        ),
        llm_kwargs={
            "enforce_eager": True,
            "max_model_len": 8192,
            "gpu_memory_utilization": 0.85,
        },
    )

    detail_rows: list[dict[str, Any]] = []
    for meta in manifest_rows:
        task_id = str(meta.get("task_id") or "")
        stream1_row = stream1_rows.get(task_id)
        task_payload = None
        embedded_trajectory = None
        if stream1_row is not None:
            task_payload = (
                stream1_row.get("task")
                if isinstance(stream1_row.get("task"), dict)
                else stream1_row
            )
            embedded_trajectory = stream1_row.get("trajectory")
        traj_path = trajectory_lookup.get(task_id)
        if task_payload is None or (embedded_trajectory is None and traj_path is None):
            detail_rows.append(
                {
                    "sample_id": meta.get("sample_id"),
                    "task_id": task_id,
                    "strict_success": False,
                    "terminated_by": "hard_violation",
                    "fail_reasons": ["missing_task_or_trajectory"],
                    **{
                        k: meta.get(k)
                        for k in (
                            "source_file",
                            "persona_subgroup",
                            "task_type",
                            "expected_terminal_action",
                        )
                    },
                }
            )
            continue
        task = CanonicalTask.model_validate(task_payload)
        if isinstance(embedded_trajectory, dict):
            raw_trajectory = embedded_trajectory
        else:
            assert traj_path is not None
            raw_trajectory = json.loads(traj_path.read_text(encoding="utf-8"))
        user_turns = _extract_scripted_user_turns(raw_trajectory)
        if not user_turns:
            detail_rows.append(
                {
                    "sample_id": meta.get("sample_id"),
                    "task_id": task_id,
                    "strict_success": False,
                    "terminated_by": "hard_violation",
                    "fail_reasons": ["missing_scripted_user_turns"],
                    **{
                        k: meta.get(k)
                        for k in (
                            "source_file",
                            "persona_subgroup",
                            "task_type",
                            "expected_terminal_action",
                        )
                    },
                }
            )
            continue
        sandbox = _make_sandbox(task)
        simulator = ScriptedReplaySimulator(user_turns)
        tools = json.loads(tools_string_for_task_type(task.task_type))
        runner = MultiTurnEpisodeRunner(
            agent=agent,
            sandbox=sandbox,
            simulator=simulator,
            tools=tools,
            max_turns=max_turns,
        )
        result = await runner.run(task)
        ok, r_complete, reasons = _strict_success(task, result)
        detail_rows.append(
            {
                "sample_id": meta.get("sample_id"),
                "task_id": task_id,
                "strict_success": ok,
                "r_complete": r_complete,
                "terminated_by": result.terminated_by,
                "turn_count": len(result.trajectory.turns),
                "fail_reasons": reasons,
                **{
                    k: meta.get(k)
                    for k in (
                        "source_file",
                        "persona_subgroup",
                        "task_type",
                        "expected_terminal_action",
                    )
                },
            }
        )

    with (out_dir / "l3_scripted_detail.jsonl").open("w", encoding="utf-8") as fh:
        for row in detail_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = {
        "scripted_replay": _summarize(detail_rows),
        "mock_llm_simulator": None,
        "run_config": {
            "stream1_dir": str(stream1_dir),
            "split_manifest": str(split_manifest),
            "model_name_or_path": model_name_or_path,
            "lora_path": lora_path,
            "max_samples": max_samples,
            "max_turns": max_turns,
        },
    }
    (out_dir / "l3_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def _cli() -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Phase 3 L3 scripted-replay rollout eval with vLLM."
    )
    parser.add_argument("--stream1-dir", required=True)
    parser.add_argument(
        "--trajectory-dir",
        action="append",
        default=[],
        help="Optional legacy trajectory lookup dirs; rc4 stream1 rows embed trajectories.",
    )
    parser.add_argument("--manifest", required=True, help="eval_holdout manifest JSONL")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--lora-path")
    parser.add_argument("--tokenizer")
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--max-turns", type=int, default=15)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=1024)
    args = parser.parse_args()

    report = asyncio.run(
        run_l3_eval(
            stream1_dir=Path(args.stream1_dir),
            trajectory_dirs=[Path(p) for p in args.trajectory_dir],
            split_manifest=Path(args.manifest),
            out_dir=Path(args.out_dir),
            model_name_or_path=args.model,
            lora_path=args.lora_path,
            tokenizer_name_or_path=args.tokenizer,
            max_samples=args.max_samples,
            max_turns=args.max_turns,
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
        )
    )
    print(json.dumps(report["scripted_replay"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
