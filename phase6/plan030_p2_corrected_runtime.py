"""Owner-gated corrected P2 execution seam and complete EpisodeResult adapter.

No backend imports occur at module import time.  `execute_owner_gated` runs CPU
receipt/preflight checks first, then opens the P1 lazy C15/frozen-simulator
runtime only through an injected or delayed factory.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Mapping
from contextlib import suppress
from copy import deepcopy
from pathlib import Path
from typing import Any, cast

from phase6 import plan030_p2_corrected_probe as generic
from phase6.plan030_p2_corrected_membership import canonical
from phase6.plan030_p2_corrected_receipt import (
    build_execution_freeze,
    build_execution_membership,
    cpu_preflight,
)


class CorrectedRuntimeError(RuntimeError):
    """Runtime output is incomplete or violates the corrected packet contract."""


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise CorrectedRuntimeError(message)


def _dump(value: Any) -> Any:
    model_dump = getattr(value, "model_dump", None)
    return model_dump(mode="json") if callable(model_dump) else value


def _json_value(value: Any, label: str) -> Any:
    value = _dump(value)
    try:
        generic._normalise_json(value, label=label)
    except generic.CorrectedProbeError as exc:
        raise CorrectedRuntimeError(str(exc)) from exc
    return value


def _identity(value: Any, label: str) -> dict[str, str]:
    raw = _json_value(value, label)
    if isinstance(raw, dict) and set(raw) == {"id", "sha256"}:
        identity = generic._identity(raw, label=label)
        return {"id": str(identity["id"]), "sha256": str(identity["sha256"])}
    # State snapshots are structured outputs, not caller-provided summaries.
    payload = canonical(raw)
    return {"id": label, "sha256": hashlib.sha256(payload).hexdigest()}


def _structured_trajectory(
    result: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any] | None]:
    trajectory = getattr(result, "trajectory", None)
    turns = getattr(trajectory, "turns", None)
    _require(isinstance(turns, list) and bool(turns), "EpisodeResult lacks complete trajectory")
    assert isinstance(turns, list)
    output: list[dict[str, Any]] = []
    tools: list[dict[str, Any]] = []
    final_action: dict[str, Any] | None = None
    for index, turn in enumerate(turns):
        role = getattr(turn, "role", None)
        _require(role in {"user", "assistant", "tool"}, "trajectory role is unknown")
        item: dict[str, Any] = {
            "sequence_index": index,
            "role": role,
            "turn_index": getattr(turn, "turn_index", index),
        }
        if role == "user":
            item["content"] = getattr(turn, "content", None)
            _require(isinstance(item["content"], str), "user turn content is absent")
        elif role == "assistant":
            item["content"] = getattr(turn, "content", None)
            action = _dump(getattr(turn, "action", None))
            _require(
                isinstance(item["content"], str),
                "assistant output content is absent",
            )
            item["analysis"] = getattr(turn, "analysis", None)
            item["action"] = action
            final_action = action
        else:
            error = getattr(turn, "error_code", None)
            code = getattr(error, "value", error)
            item.update(
                {
                    "tool_name": getattr(turn, "tool_name", None),
                    "request_args": getattr(turn, "request_args", None),
                    "status": getattr(turn, "status", None),
                    "response": getattr(turn, "response", None),
                    "error_code": code,
                    "error_detail": getattr(turn, "error_detail", None),
                }
            )
            _require(
                isinstance(item["tool_name"], str)
                and isinstance(item["request_args"], dict)
                and item["status"] in {"ok", "error"},
                "tool turn is incomplete",
            )
            tools.append(dict(item))
        _json_value(item, "trajectory turn")
        output.append(item)
    return output, tools, final_action


def _reward_v3(result: Any) -> tuple[dict[str, Any], bool, dict[str, bool | None]]:
    """Retain only actual Reward-v3 fields; absent diagnostics fail closed."""
    breakdown_obj = getattr(result, "reward_breakdown", None)
    _require(breakdown_obj is not None, "EpisodeResult has no official Reward-v3 breakdown")
    breakdown = _dump(breakdown_obj)
    _require(isinstance(breakdown, dict), "Reward-v3 breakdown cannot model_dump")
    required = {
        "reward_version",
        "r_total",
        "success_strict",
        "r_complete",
        "r_disclosure",
        "r_escalate",
        "p_turns",
        "p_failed_calls",
        "hard_violation",
        "complete",
        "disclosure",
        "escalate",
        "efficiency",
        "hard_violation_detail",
        "diagnostics",
    }
    _require(required <= set(breakdown), "official Reward-v3 breakdown is incomplete")
    strict = breakdown["success_strict"]
    diagnostics = breakdown["diagnostics"]
    disclosure = breakdown["disclosure"]
    hard_detail = breakdown["hard_violation_detail"]
    _require(
        isinstance(strict, bool)
        and isinstance(diagnostics, dict)
        and {"r_state", "r_terminal"} <= set(diagnostics)
        and all(
            isinstance(diagnostics[name], (int, float))
            and not isinstance(diagnostics[name], bool)
            and math.isfinite(float(diagnostics[name]))
            for name in ("r_state", "r_terminal")
        ),
        "official Reward-v3 diagnostics are incomplete",
    )
    _require(
        isinstance(disclosure, dict)
        and isinstance(disclosure.get("concepts"), list)
        and isinstance(breakdown["r_disclosure"], (int, float))
        and not isinstance(breakdown["r_disclosure"], bool)
        and math.isfinite(float(breakdown["r_disclosure"])),
        "official Reward-v3 disclosure concepts are absent",
    )
    _require(
        isinstance(hard_detail, dict)
        and isinstance(hard_detail.get("format_failure"), bool)
        and isinstance(breakdown["hard_violation"], bool),
        "official Reward-v3 hard-violation facts are absent",
    )
    components = {
        name: breakdown[name]
        for name in (
            "r_total",
            "r_complete",
            "r_disclosure",
            "r_escalate",
            "p_turns",
            "p_failed_calls",
            "complete",
            "disclosure",
            "escalate",
            "efficiency",
            "hard_violation_detail",
        )
    }
    concepts = disclosure["concepts"]
    _require(
        all(
            isinstance(item, dict)
            and item.get("category") in {"P", "N1"}
            and isinstance(item.get("hit"), bool)
            for item in concepts
        ),
        "official disclosure concept is malformed",
    )
    mandatory_failed = any(item["category"] == "P" and not item["hit"] for item in concepts)
    categories: dict[str, bool | None] = {
        "state": float(diagnostics["r_state"]) != 1.0,
        "terminal": float(diagnostics["r_terminal"]) != 1.0,
        "disclosure": float(breakdown["r_disclosure"]) != 1.0,
        "mandatory_disclosure": mandatory_failed,
        "format": hard_detail["format_failure"],
        "hard_violation": breakdown["hard_violation"],
        "unreliable_evidence": False,
    }
    return (
        {
            "version": "Reward-v3",
            "breakdown": breakdown,
            "components": components,
            "diagnostics": diagnostics,
        },
        strict,
        categories,
    )


def episode_result_to_runtime_evidence(result: Any) -> dict[str, Any]:
    """Losslessly adapt a real EpisodeResult; summary-only substitutes fail closed."""
    trajectory, tools, action = _structured_trajectory(result)
    terminated_by = getattr(result, "terminated_by", None)
    _require(
        isinstance(terminated_by, str) and bool(terminated_by), "EpisodeResult terminated_by absent"
    )
    assert isinstance(terminated_by, str)
    if action is None:
        _require(
            terminated_by in {"max_turns", "hard_violation", "divergent"},
            "terminal action absent without official nonterminal identity",
        )
        action = {"action_type": "NONTERMINAL", "official_terminated_by": terminated_by}
    reward, strict, categories = _reward_v3(result)
    final_state = getattr(result, "actual_final_state", None)
    _require(final_state is not None, "EpisodeResult actual final state absent")
    return {
        "trajectory": trajectory,
        "terminated_by": terminated_by,
        "final_structured_action": action,
        "actual_final_state_identity": _identity(final_state, "actual_final_state"),
        "reward_v3": reward,
        "tool_evidence": tools,
        "summary_outcome": {"strict_success": strict, "failure_categories": categories},
    }


def attach_exact_generation_audit(evidence: dict[str, Any], result: Any) -> dict[str, Any]:
    """Retain only records emitted at the VllmAgentBackend generation seam."""
    audit = getattr(result, "metrics", {}).get("c15_generation_audit")
    _require(isinstance(audit, list) and bool(audit), "exact C15 generation audit is absent")
    assert isinstance(audit, list)
    assistants = [turn for turn in evidence["trajectory"] if turn["role"] == "assistant"]
    metrics = getattr(result, "metrics", {})
    _require(isinstance(metrics, dict), "EpisodeResult metrics are malformed")
    failure = str(metrics.get("failure_class", ""))
    raw_missing_turn = failure == "format_failure"
    _require(
        len(audit) == len(assistants) + int(raw_missing_turn),
        "generation audit count mismatches trajectory",
    )
    for item in audit:
        _require(
            isinstance(item, dict)
            and set(item)
            == {
                "messages",
                "tools",
                "rendered_prompt",
                "rendered_prompt_utf8_sha256",
                "raw_model_output",
            }
            and isinstance(item["rendered_prompt"], str)
            and isinstance(item["raw_model_output"], str)
            and item["rendered_prompt_utf8_sha256"]
            == hashlib.sha256(item["rendered_prompt"].encode("utf-8")).hexdigest(),
            "generation audit is malformed",
        )
    for turn, item in zip(assistants, audit[: len(assistants)], strict=True):
        _require(
            turn["content"] == item["raw_model_output"],
            "audited raw output differs from trajectory",
        )
    if raw_missing_turn:
        _require(
            metrics.get("raw_output") == audit[-1]["raw_model_output"],
            "missing trajectory generation does not equal official raw output",
        )
    evidence["trajectory"][0]["c15_generation_audit"] = audit
    return evidence


def p1_lazy_runtime_factory() -> tuple[
    Callable[[], Any], Callable[[Mapping[str, Any]], Any], Callable[[], Any]
]:
    """Return P1's C15/frozen-simulator factory lazily, after external gates.

    Importing this function is safe on CPU hosts; importing the P1 factory and
    constructing its vLLM runtime happens only in `open_runtime`.
    """
    import asyncio
    import importlib
    import threading

    from phase6.plan030_p2_corrected_identity import collect_policy_identity

    task_paths = {
        item["task_id"]: item["source_path"] for item in collect_policy_identity()["selected_tasks"]
    }
    tasks = {
        task_id: json.loads((Path(__file__).resolve().parents[1] / path).read_bytes())
        for task_id, path in task_paths.items()
    }
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    holder: dict[str, Any] = {}

    def open_runtime() -> None:
        p1 = importlib.import_module("phase6.plan030_s1_hardval_eval_executor")
        vllm_module: Any = importlib.import_module("agentic_gov.runtime.vllm_backend")
        simulator_module: Any = importlib.import_module(
            "agentic_gov.runtime.frozen_simulator_backend"
        )
        trajectory_module: Any = importlib.import_module("agentic_gov.schemas.trajectory")
        original_agent: Any = vllm_module.VllmAgentBackend
        original_simulator: Any = simulator_module.FrozenSimulatorBackend
        audit: list[dict[str, Any]] = []
        backends: list[Any] = []

        class AuditedVllmAgentBackend(original_agent):  # type: ignore[misc]
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, **kwargs)
                backends.append(self)

            async def generate(
                self, messages: list[dict[str, str]], tools: list[dict[str, Any]]
            ) -> Any:
                # This is the sole render call: do not re-render post hoc.
                prompt = self.render_prompt(messages, tools)
                raw = (await asyncio.to_thread(self.generate_batch, [prompt]))[0]
                audit.append(
                    {
                        "messages": deepcopy(messages),
                        "tools": deepcopy(tools),
                        "rendered_prompt": prompt,
                        "rendered_prompt_utf8_sha256": hashlib.sha256(
                            prompt.encode("utf-8")
                        ).hexdigest(),
                        "raw_model_output": raw,
                    }
                )
                return trajectory_module.AssistantTurn(turn_index=len(messages), content=raw)

        class TrackedFrozenSimulatorBackend(original_simulator):  # type: ignore[misc]
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, **kwargs)
                backends.append(self)

        vllm_module.VllmAgentBackend = AuditedVllmAgentBackend
        simulator_module.FrozenSimulatorBackend = TrackedFrozenSimulatorBackend
        try:
            factory = getattr(p1, "_real_executor_factory", None)
            _require(callable(factory), "P1 lazy runtime factory is unavailable")
            factory = cast(Any, factory)
            holder["runner"], holder["closer"] = asyncio.run_coroutine_threadsafe(
                factory(tasks, agent_path=Path(str(p1.C15_PATH)), episode_concurrency=1), loop
            ).result()
        finally:
            vllm_module.VllmAgentBackend = original_agent
            simulator_module.FrozenSimulatorBackend = original_simulator
        holder["audit"] = audit
        holder["backends"] = backends
        holder["cursor"] = 0

    def run_episode(episode: Mapping[str, Any]) -> Any:
        runner = holder.get("runner")
        _require(callable(runner), "P1 runtime was not opened")
        start = int(holder.get("cursor", 0))
        result = asyncio.run_coroutine_threadsafe(cast(Any, runner)(episode), loop).result()
        audit = holder["audit"]
        result.metrics["c15_generation_audit"] = audit[start:]
        holder["cursor"] = len(audit)
        return result

    def close_runtime() -> None:
        try:
            closer = holder.get("closer")
            if callable(closer):
                asyncio.run_coroutine_threadsafe(cast(Any, closer)(), loop).result()
            for backend in reversed(holder.get("backends", [])):
                close = getattr(backend, "close", None)
                if callable(close):
                    close()
                    continue
                for value in (
                    getattr(backend, "llm", None),
                    getattr(getattr(backend, "llm", None), "llm_engine", None),
                    getattr(getattr(backend, "llm", None), "engine", None),
                ):
                    shutdown = getattr(value, "shutdown", None)
                    if callable(shutdown):
                        with suppress(Exception):
                            shutdown()
        finally:
            holder.clear()
            loop.call_soon_threadsafe(loop.stop)
            thread.join()

    return open_runtime, run_episode, close_runtime


def execute_owner_gated(
    *,
    receipt_path: Path,
    receipt_sha256: str,
    run_root: Path,
    runtime_factory: Callable[
        [], tuple[Callable[[], Any], Callable[[Mapping[str, Any]], Any], Callable[[], Any]]
    ] = p1_lazy_runtime_factory,
    git_runner: Callable[[list[str]], Any] | None = None,
    gpu_runner: Callable[[list[str]], Any] | None = None,
) -> list[dict[str, Any]]:
    """Run exactly 256 receipt-bound episodes after all independent gates pass."""
    kwargs: dict[str, Any] = {}
    if git_runner is not None:
        kwargs["git_runner"] = git_runner
    if gpu_runner is not None:
        kwargs["gpu_runner"] = gpu_runner
    preflight = cpu_preflight(
        receipt_path=receipt_path,
        receipt_sha256=receipt_sha256,
        expected_run_root=run_root,
        **kwargs,
    )
    receipt = preflight["receipt"]
    _require(isinstance(receipt, Mapping), "preflight receipt is malformed")
    run_root.mkdir(parents=True, mode=0o700)
    _require(run_root.is_dir() and not run_root.is_symlink(), "run root is unsafe")
    evidence_directory = run_root / "evidence"
    membership = build_execution_membership()
    freeze = build_execution_freeze()
    episodes = generic.validate_owner_approved_membership(membership, exact_episode_count=256)
    run_identity = {
        "schedule_or_freeze_sha256": freeze["freeze_sha256"],
        "membership_sha256": membership["membership_sha256"],
        "implementation_commit": receipt["implementation_commit"],
        "owner_compute_approval_sha256": receipt_sha256,
        "model_identity": {
            "id": "C15_tree_plus_tokenizer",
            "sha256": hashlib.sha256(canonical(dict(receipt["c15_identity"]))).hexdigest(),
        },
        "simulator_identity": {
            "id": "frozen_simulator_base_plus_lora",
            "sha256": hashlib.sha256(canonical(dict(receipt["simulator_identity"]))).hexdigest(),
        },
        "policy_identity_hash": freeze["policy_identity_hash"],
    }
    loaded = generic.load_resume_records(
        evidence_directory, membership_episodes=episodes, run_identity=run_identity
    )
    pending = [episode for episode in episodes if episode["episode_id"] not in loaded]
    if not pending:
        return [loaded[str(episode["episode_id"])] for episode in episodes]
    loader, runner, closer = runtime_factory()
    try:
        loader()
        for episode in pending:
            result = runner(episode)
            runtime_evidence = attach_exact_generation_audit(
                episode_result_to_runtime_evidence(result), result
            )
            record = generic.build_evidence_record(
                membership_episode=episode,
                run_identity=run_identity,
                runtime_evidence=runtime_evidence,
            )
            generic.persist_evidence_record(evidence_directory, record)
            loaded[str(episode["episode_id"])] = record
    finally:
        closer()
        # The P1 closer is best-effort in-process. The launcher verifies zero
        # compute processes only after this interpreter exits.
    _require(len(loaded) == 256, "runtime retained incomplete corrected evidence")
    return [loaded[str(episode["episode_id"])] for episode in episodes]
