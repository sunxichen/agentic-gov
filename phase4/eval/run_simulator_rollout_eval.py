"""Run Phase 4 frozen-simulator rollout eval and emit component reports.

This is the missing GPU launcher between simulator SFT training and
``phase4/scripts/run_simulator_eval.sh``.  It drives Stream④ RPCR tasks with a
trained Agent backend and a candidate Simulator backend, then writes the four
component reports consumed by the Phase 4 aggregate gate.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from phase3.data.convert_stream1_to_llamafactory import tools_string_for_task_type

# Side-effect registration for TaskTypeRegistry.
import agentic_gov.task_types.housing_fund  # noqa: F401
from agentic_gov.runtime.episode_runner import MultiTurnEpisodeRunner
from agentic_gov.runtime.frozen_simulator_backend import (
    FrozenSimulatorBackend,
    SimulatorGenerationConfig,
)
from agentic_gov.runtime.vllm_backend import VllmAgentBackend, VllmGenerationConfig
from agentic_gov.sandbox import Sandbox
from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.schemas.trajectory import AssistantTurn, ToolTurn, Trajectory, UserTurn
from agentic_gov.task_types.registry import TaskTypeRegistry
from phase4.eval.instruction_following_eval import evaluate_instruction_following_batch
from phase4.eval.persona_consistency_eval import (
    HeuristicPersonaJudge,
    OpenAIPersonaJudge,
    evaluate_persona_consistency,
)
from phase4.eval.rpcr_pressure_eval import evaluate_rpcr_pressure_from_records
from phase4.eval.simulator_eval_harness import aggregate_simulator_eval_report, write_eval_report
from phase4.eval.termination_drift_eval import evaluate_termination_and_drift


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                loaded = json.loads(line)
                if not isinstance(loaded, dict):
                    raise ValueError(f"JSONL row must be object: {path}")
                rows.append(loaded)
    return rows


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
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        return dump(mode="json")
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    return value


_STREAM4_METADATA_EXTRA_KEYS = {
    "rpcr_eval_tag",
    "opening_generation",
    "rpcr_eval_phase",
    "rpcr_eval_quota_key",
    "rpcr_eval_field_path",
}


def _canonical_task_payload(row: dict[str, Any]) -> dict[str, Any]:
    """Return a CanonicalTask-compatible copy of a Stream④ task row.

    Stream④ persists eval-only metadata fields that are useful for RPCR
    breakdowns but intentionally not part of the strict CanonicalTask schema.
    The runtime runner only needs the canonical business task, so strip those
    eval-only fields for Pydantic validation while keeping the original row for
    component evaluators and reports.
    """

    payload = deepcopy(row)
    metadata = payload.get("metadata")
    if isinstance(metadata, dict):
        for key in _STREAM4_METADATA_EXTRA_KEYS:
            metadata.pop(key, None)
        if metadata.get("synthesis_stage") == "rpcr_eval_independent":
            # Closest allowed Phase-2 stage; this field is not used by runtime
            # rollout logic, but CanonicalTask validates it strictly.
            metadata["synthesis_stage"] = "targeted_supplement"
    return payload


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _turn_role(turn: Any) -> str | None:
    return getattr(turn, "role", None)


def _turn_content(turn: Any) -> str:
    return str(getattr(turn, "content", ""))


def _history_message(turn: UserTurn | AssistantTurn | ToolTurn) -> dict[str, str] | None:
    if isinstance(turn, UserTurn):
        return {"role": "user", "content": turn.content}
    if isinstance(turn, AssistantTurn):
        return {"role": "assistant", "content": turn.content}
    if isinstance(turn, ToolTurn):
        return {"role": "observation", "content": json.dumps(_jsonable(turn), ensure_ascii=False)}
    role = _turn_role(turn)
    if role in {"user", "assistant", "observation", "tool"}:
        return {"role": role, "content": _turn_content(turn)}
    return None


def _simulator_turn_rows(
    task: CanonicalTask,
    raw_task_payload: dict[str, Any],
    trajectory: Trajectory,
    terminated_by: str,
) -> list[dict[str, Any]]:
    """Create turn-level rows for instruction/persona/termination evaluators."""

    rows: list[dict[str, Any]] = []
    # Component evaluators should see the same information boundary as the
    # simulator: natural-language user/assistant dialogue only, no tool JSON.
    history: list[dict[str, str]] = []
    task_payload = raw_task_payload
    metadata = task_payload.get("metadata") or {}
    for turn in trajectory.turns:
        if isinstance(turn, UserTurn) or _turn_role(turn) == "user":
            rows.append(
                {
                    "task": task_payload,
                    "task_id": task.task_id,
                    "task_type": task.task_type,
                    "persona_subgroup": metadata.get("persona_subgroup"),
                    "history": list(history),
                    "simulator_response": _turn_content(turn),
                    # User turns only occur before the agent terminal action in
                    # MultiTurnEpisodeRunner, so they are not agent-terminated.
                    "agent_terminated": False,
                    "episode_terminated_by": terminated_by,
                }
            )
        msg = _history_message(turn)
        if msg is not None and msg["role"] in {"user", "assistant"}:
            history.append(msg)
    return rows


async def run_phase4_rollout_eval(
    *,
    tasks_path: Path,
    out_dir: Path,
    agent_model: str,
    agent_lora_path: str | None,
    agent_tokenizer: str | None,
    simulator_model: str,
    simulator_lora_path: str | None,
    simulator_tokenizer: str | None,
    max_samples: int | None,
    max_turns: int,
    agent_temperature: float,
    agent_top_p: float,
    agent_max_tokens: int,
    simulator_temperature: float,
    simulator_top_p: float,
    simulator_max_tokens: int,
    tensor_parallel_size: int,
    dtype: str,
    persona_judge: str,
    persona_judge_model: str,
    persona_judge_api_key: str | None,
    persona_judge_base_url: str | None,
    agent_gpu_memory_utilization: float | None,
    simulator_gpu_memory_utilization: float | None,
    max_model_len: int | None,
    enforce_eager: bool,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_tasks = _read_jsonl(tasks_path)
    if max_samples is not None:
        raw_tasks = raw_tasks[:max_samples]
    tasks = [CanonicalTask.model_validate(_canonical_task_payload(row)) for row in raw_tasks]

    agent_llm_kwargs: dict[str, Any] = {}
    simulator_llm_kwargs: dict[str, Any] = {}
    if agent_gpu_memory_utilization is not None:
        agent_llm_kwargs["gpu_memory_utilization"] = agent_gpu_memory_utilization
    if simulator_gpu_memory_utilization is not None:
        simulator_llm_kwargs["gpu_memory_utilization"] = simulator_gpu_memory_utilization
    if max_model_len is not None:
        agent_llm_kwargs["max_model_len"] = max_model_len
        simulator_llm_kwargs["max_model_len"] = max_model_len
    if enforce_eager:
        agent_llm_kwargs["enforce_eager"] = True
        simulator_llm_kwargs["enforce_eager"] = True

    agent = VllmAgentBackend(
        model_name_or_path=agent_model,
        lora_path=agent_lora_path,
        tokenizer_name_or_path=agent_tokenizer,
        tensor_parallel_size=tensor_parallel_size,
        dtype=dtype,
        generation_config=VllmGenerationConfig(
            temperature=agent_temperature,
            top_p=agent_top_p,
            max_tokens=agent_max_tokens,
        ),
        llm_kwargs=agent_llm_kwargs,
    )
    simulator = FrozenSimulatorBackend(
        model_name_or_path=simulator_model,
        lora_path=simulator_lora_path,
        tokenizer_name_or_path=simulator_tokenizer,
        tensor_parallel_size=tensor_parallel_size,
        dtype=dtype,
        generation_config=SimulatorGenerationConfig(
            temperature=simulator_temperature,
            top_p=simulator_top_p,
            max_tokens=simulator_max_tokens,
        ),
        llm_kwargs=simulator_llm_kwargs,
    )

    detail_rows: list[dict[str, Any]] = []
    turn_rows: list[dict[str, Any]] = []
    trajectories: list[Trajectory] = []

    for idx, (task, raw_task_payload) in enumerate(zip(tasks, raw_tasks, strict=True), start=1):
        print(f"[{idx}/{len(tasks)}] rollout {task.task_id}", flush=True)
        sandbox = _make_sandbox(task)
        tools = json.loads(tools_string_for_task_type(task.task_type))
        runner = MultiTurnEpisodeRunner(
            agent=agent,
            sandbox=sandbox,
            simulator=simulator,
            tools=tools,
            max_turns=max_turns,
        )
        try:
            result = await runner.run(task)
        except Exception as exc:
            # Keep the eval job producing inspectable artifacts if one case crashes.
            detail_rows.append(
                {
                    "task_id": task.task_id,
                    "task_type": task.task_type,
                    "terminated_by": "exception",
                    "turn_count": 0,
                    "error": repr(exc),
                }
            )
            trajectories.append(
                Trajectory(
                    trajectory_id=f"episode_{task.task_id}",
                    task_id=task.task_id,
                    source="sft_gen",
                    turns=[],
                )
            )
            continue

        trajectories.append(result.trajectory)
        metadata = (
            raw_task_payload.get("metadata")
            if isinstance(raw_task_payload.get("metadata"), dict)
            else {}
        )
        detail_rows.append(
            {
                "task_id": task.task_id,
                "task_type": task.task_type,
                "rpcr_eval_phase": metadata.get("rpcr_eval_phase"),
                "rpcr_eval_tag": metadata.get("rpcr_eval_tag"),
                "persona_subgroup": metadata.get("persona_subgroup"),
                "terminated_by": result.terminated_by,
                "turn_count": len(result.trajectory.turns),
                "metrics": result.metrics,
            }
        )
        turn_rows.extend(
            _simulator_turn_rows(task, raw_task_payload, result.trajectory, result.terminated_by)
        )

    _write_jsonl(out_dir / "rollout_detail.jsonl", detail_rows)
    _write_jsonl(out_dir / "simulator_turn_rows.jsonl", turn_rows)
    _write_jsonl(
        out_dir / "trajectories.jsonl",
        [traj.model_dump(mode="json") for traj in trajectories],
    )

    rpcr_report = evaluate_rpcr_pressure_from_records(raw_tasks, trajectories)
    instruction_report = evaluate_instruction_following_batch(turn_rows)
    if persona_judge == "openai":
        judge = OpenAIPersonaJudge(
            model_id=persona_judge_model,
            api_key=persona_judge_api_key,
            base_url=persona_judge_base_url,
        )
    else:
        judge = HeuristicPersonaJudge()
    persona_report = evaluate_persona_consistency(turn_rows, judge=judge)
    termination_report = evaluate_termination_and_drift(turn_rows)

    _write_json(out_dir / "rpcr_report.json", rpcr_report)
    _write_json(out_dir / "instruction_report.json", instruction_report)
    _write_json(out_dir / "persona_report.json", persona_report)
    _write_json(out_dir / "termination_report.json", termination_report)

    aggregate = aggregate_simulator_eval_report(
        rpcr_report=rpcr_report,
        instruction_report=instruction_report,
        persona_report=persona_report,
        termination_report=termination_report,
    )
    write_eval_report(aggregate, out_dir)
    return aggregate


def _cli() -> int:
    parser = argparse.ArgumentParser(
        description="Run Phase 4 simulator rollout eval on Stream④ tasks."
    )
    parser.add_argument(
        "--tasks", default="phase2/releases/phase2_v1.0-rc4/stream4_rpcr_eval/tasks.jsonl"
    )
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--agent-model", required=True)
    parser.add_argument("--agent-lora-path")
    parser.add_argument("--agent-tokenizer")
    parser.add_argument("--simulator-model", required=True)
    parser.add_argument("--simulator-lora-path")
    parser.add_argument("--simulator-tokenizer")
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--max-turns", type=int, default=15)
    parser.add_argument("--agent-temperature", type=float, default=0.0)
    parser.add_argument("--agent-top-p", type=float, default=1.0)
    parser.add_argument("--agent-max-tokens", type=int, default=1024)
    parser.add_argument("--simulator-temperature", type=float, default=0.6)
    parser.add_argument("--simulator-top-p", type=float, default=0.9)
    parser.add_argument("--simulator-max-tokens", type=int, default=512)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--persona-judge", choices=["heuristic", "openai"], default="heuristic")
    parser.add_argument("--persona-judge-model", default="deepseek-v4-flash")
    parser.add_argument("--persona-judge-api-key")
    parser.add_argument("--persona-judge-base-url")
    parser.add_argument("--agent-gpu-memory-utilization", type=float)
    parser.add_argument("--simulator-gpu-memory-utilization", type=float)
    parser.add_argument("--max-model-len", type=int)
    parser.add_argument("--enforce-eager", action="store_true")
    args = parser.parse_args()

    report = asyncio.run(
        run_phase4_rollout_eval(
            tasks_path=Path(args.tasks),
            out_dir=Path(args.out_dir),
            agent_model=args.agent_model,
            agent_lora_path=args.agent_lora_path,
            agent_tokenizer=args.agent_tokenizer,
            simulator_model=args.simulator_model,
            simulator_lora_path=args.simulator_lora_path,
            simulator_tokenizer=args.simulator_tokenizer,
            max_samples=args.max_samples,
            max_turns=args.max_turns,
            agent_temperature=args.agent_temperature,
            agent_top_p=args.agent_top_p,
            agent_max_tokens=args.agent_max_tokens,
            simulator_temperature=args.simulator_temperature,
            simulator_top_p=args.simulator_top_p,
            simulator_max_tokens=args.simulator_max_tokens,
            tensor_parallel_size=args.tensor_parallel_size,
            dtype=args.dtype,
            persona_judge=args.persona_judge,
            persona_judge_model=args.persona_judge_model,
            persona_judge_api_key=args.persona_judge_api_key,
            persona_judge_base_url=args.persona_judge_base_url,
            agent_gpu_memory_utilization=args.agent_gpu_memory_utilization,
            simulator_gpu_memory_utilization=args.simulator_gpu_memory_utilization,
            max_model_len=args.max_model_len,
            enforce_eager=args.enforce_eager,
        )
    )
    print(
        json.dumps(
            {"passed": report["passed"], "metrics": report["metrics"]}, ensure_ascii=False, indent=2
        )
    )
    return 0 if report.get("passed") else 2


if __name__ == "__main__":
    raise SystemExit(_cli())
