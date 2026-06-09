from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

from phase3.eval.l1_format_eval import evaluate_l1_format
from phase3.eval.l2_static_eval import evaluate_next_action_generation
from phase3.eval.phase3_exit_gate import evaluate_phase3_exit_gate

from agentic_gov.runtime.episode_runner import (
    MultiTurnEpisodeRunner,
    ScriptedReplaySimulator,
)
from agentic_gov.schemas.sandbox import DbSnapshot, SandboxResult
from agentic_gov.schemas.trajectory import AssistantTurn


class _Agent:
    def __init__(self, outputs: list[str]) -> None:
        self.outputs = outputs
        self.idx = 0

    async def generate(
        self, messages: list[dict[str, str]], tools: list[dict[str, Any]]
    ) -> AssistantTurn:
        del messages, tools
        raw = self.outputs[self.idx]
        self.idx += 1
        return AssistantTurn(turn_index=-1, content=raw)


class _Sandbox:
    def execute(self, tool_name: str, args: dict[str, Any]) -> SandboxResult:
        del tool_name, args
        return SandboxResult(status="ok", data={"ok": True})

    def export_state(self) -> DbSnapshot:
        return DbSnapshot(tables={})


def _finish(text: str = "完成") -> str:
    return f'<analysis>done</analysis><action type="Finish">{text}</action>'


def test_l1_format_eval_uses_shared_parser() -> None:
    report = evaluate_l1_format(
        [
            {"sample_id": "ok", "content": _finish()},
            {"sample_id": "bad", "content": '<action type="Finish">x</action>'},
        ],
        manifest_rows=[
            {"sample_id": "ok", "persona_subgroup": "p", "task_type": "t"},
            {"sample_id": "bad", "persona_subgroup": "p", "task_type": "t"},
        ],
    )
    assert report["format_compliance_rate"] == 0.5
    assert report["parse_error_taxonomy"] == {"missing_analysis_block": 1}


def test_l2_next_action_generation_core_metrics() -> None:
    report = evaluate_next_action_generation(
        gold_outputs=[{"sample_id": "a", "content": _finish()}],
        generated_outputs=[{"sample_id": "a", "content": _finish()}],
    )
    assert report["next_action_generation"]["action_type_accuracy"] == 1.0


def test_exit_gate_hard_fail_and_warning_logic() -> None:
    decision = evaluate_phase3_exit_gate(
        {"format_compliance_rate": 0.96},
        {"next_action_generation": {"action_type_accuracy": 0.86}},
        {
            "scripted_replay": {
                "strict_success_rate": 0.60,
                "hard_violation_rate": 0.01,
                "by_eval_bucket": {"hard": {"strict_success_rate": 0.30}},
            },
            "mock_llm_simulator": {"strict_success_rate": 0.90},
        },
    )
    assert decision.passed is True
    assert len(decision.warnings) == 2


def test_episode_runner_scripted_replay_finishes() -> None:
    runner = MultiTurnEpisodeRunner(
        agent=_Agent([_finish()]),
        sandbox=_Sandbox(),
        simulator=ScriptedReplaySimulator(["你好"]),
    )
    result = asyncio.run(runner.run(SimpleNamespace(task_id="task_1")))  # type: ignore[arg-type]
    assert result.terminated_by == "Finish"
    assert result.trajectory.task_id == "task_1"
    assert [turn.role for turn in result.trajectory.turns] == ["user", "assistant"]


def test_episode_runner_labels_parse_failure_separately_from_hard_sandbox_errors() -> None:
    runner = MultiTurnEpisodeRunner(
        agent=_Agent(["not-an-action-envelope"]),
        sandbox=_Sandbox(),
        simulator=ScriptedReplaySimulator(["你好"]),
    )
    result = asyncio.run(runner.run(SimpleNamespace(task_id="task_1")))  # type: ignore[arg-type]
    assert result.terminated_by == "hard_violation"
    assert result.metrics["failure_class"] == "format_failure"
    assert result.metrics["raw_output"] == "not-an-action-envelope"
    assert "sandbox_error_code" not in result.metrics
