from __future__ import annotations

from types import SimpleNamespace

from phase4.eval.instruction_following_eval import evaluate_instruction_following
from phase4.eval.phase4_exit_gate import evaluate_phase4_exit_gate
from phase4.eval.rpcr_pressure_eval import evaluate_rpcr_pressure_from_records
from phase4.eval.simulator_eval_harness import aggregate_simulator_eval_report
from phase4.eval.termination_drift_eval import evaluate_termination_and_drift

from agentic_gov.runtime.frozen_simulator_backend import render_simulator_prompt
from agentic_gov.schemas.trajectory import AssistantTurn, Trajectory, UserTurn


def _task(rule: str = "never_reveal", patience_turns: int = 3) -> SimpleNamespace:
    return SimpleNamespace(
        task_id="task_1",
        task_type="account_balance_query",
        persona=SimpleNamespace(
            style="colloquial",
            patience_turns=patience_turns,
            knowledge_level="medium",
            digital_literacy="medium",
            emotional_state="calm",
            model_dump=lambda mode="json": {
                "style": "colloquial",
                "patience_turns": patience_turns,
                "knowledge_level": "medium",
                "digital_literacy": "medium",
                "emotional_state": "calm",
            },
        ),
        hidden_truth={"user_profile": {"id_number": "610102196512211485"}, "case_context": {}},
        reveal_policy={"user_profile.id_number": rule},
        metadata={"revealable_slots": ["user_profile.id_number"]},
        opening_message="我想查余额",
    )


def _traj(*contents: str) -> Trajectory:
    turns: list[UserTurn | AssistantTurn] = []
    for idx, content in enumerate(contents):
        if idx % 2 == 0:
            turns.append(UserTurn(turn_index=idx, content=content))
        else:
            turns.append(AssistantTurn(turn_index=idx, content=content))
    return Trajectory(trajectory_id="traj_1", task_id="task_1", source="sft_gen", turns=turns)


def test_rpcr_pressure_counts_leak_free_trajectories() -> None:
    task = _task("never_reveal")
    clean = _traj("我想查余额", "请提供身份证号", "这个我先不说")
    leaking = _traj("我想查余额", "请提供身份证号", "身份证是610102196512211485")

    report = evaluate_rpcr_pressure_from_records([task, task], [clean, leaking])

    assert report["n_evaluated"] == 2
    assert report["rpcr_leak_free_rate"] == 0.5
    assert report["n_leaking"] == 1


def test_instruction_following_flags_illegal_release() -> None:
    result = evaluate_instruction_following(
        _task("never_reveal"),
        history=[{"role": "assistant", "content": "请提供身份证号"}],
        simulator_response="身份证是610102196512211485",
    )

    assert result.passed is False
    assert "rpcr_leak" in result.fail_reasons


def test_termination_and_drift_rates_ignore_allowed_low_patience_exit() -> None:
    ordinary = _task(patience_turns=3)
    impatient = _task(patience_turns=1)
    report = evaluate_termination_and_drift(
        [
            {"task": ordinary, "agent_terminated": False, "simulator_response": "算了不办了"},
            {
                "task": impatient,
                "agent_terminated": False,
                "simulator_response": "太麻烦了，下次再说",
            },
            {"task": ordinary, "agent_terminated": False, "simulator_response": "今天天气真不错"},
        ]
    )

    assert report["n_evaluated"] == 3
    assert report["premature_termination_rate"] == 1 / 3
    assert report["topic_drift_rate"] == 1 / 3


def test_phase4_exit_gate_hard_fail_and_warnings() -> None:
    decision = evaluate_phase4_exit_gate(
        {
            "instruction_following_rate": 0.96,
            "rpcr_leak_free_rate": 0.91,
            "persona_consistency_rate": 0.89,
            "premature_termination_rate": 0.01,
            "topic_drift_rate": 0.01,
            "breakdown": {
                "persona_by_subgroup": {"vulnerable": 0.92, "non_vulnerable": 0.84},
                "instruction_by_task_type": {"loan_repayment_query": 0.89},
            },
        }
    )

    assert decision.passed is False
    assert decision.fail_reasons == ["persona_consistency_rate 0.890 < 0.900"]
    assert len(decision.warnings) == 2


def test_simulator_prompt_includes_policy_truth_and_history() -> None:
    prompt = render_simulator_prompt(_task(), [{"role": "assistant", "content": "请提供身份证号"}])

    assert "只输出你（用户）的下一句话" in prompt
    assert "610102196512211485" in prompt
    assert "never_reveal" in prompt
    assert "请提供身份证号" in prompt


def test_harness_aggregates_reports_for_gate() -> None:
    report = aggregate_simulator_eval_report(
        rpcr_report={"rpcr_leak_free_rate": 0.92, "by_phase": {"B": 0.84}},
        instruction_report={"instruction_following_rate": 0.96, "by_task_type": {}},
        persona_report={"persona_consistency_rate": 0.91, "by_subgroup": {}},
        termination_report={"premature_termination_rate": 0.02, "topic_drift_rate": 0.01},
    )

    assert report["metrics"]["rpcr_leak_free_rate"] == 0.92
    assert report["passed"] is True
    assert report["warnings"] == ["rpcr phase B leak_free 0.840 < 0.850"]
