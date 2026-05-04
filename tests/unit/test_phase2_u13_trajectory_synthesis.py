"""Phase 2 U13 trajectory synthesis: parser + renderer + orchestrator tests.

Contracts under test:
  C1   — User prompt enumerates the 5 reveal-DSL rules + loads same
         triggers RPCR consumes.
  C4   — Agent prompt renders task-local ``policy_params``.
  M-1  — Agent prompt's adversarial branch reads
         ``task.metadata.adversarial_flag``.
  L0   — assistant emission must parse to <think>/<action>; failure
         triggers per-task retry then drop.
  Sandbox policy match — task vs bundle policy_id/version disagreement
         raises PolicyMismatchError.
  MAX_TURNS — overrun marks trajectory ``status='overlong'`` (not dropped).
  Checkpoint dedup — already-recorded task_ids are skipped on resume.
"""

from __future__ import annotations

import asyncio
import json
import random
from pathlib import Path

import pytest

import agentic_gov.task_types.housing_fund  # noqa: F401  (registry side-effect)
from agentic_gov.sandbox.engine import Sandbox
from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.schemas.trajectory import AssistantTurn, Turn
from agentic_gov.synthesis import (
    ParseError,
    PolicyMismatchError,
    StubTeacher,
    SynthesisConfig,
    parse_think_action,
    render_agent_prompt,
    render_user_prompt,
    synthesize_batch,
    synthesize_trajectory,
)
from agentic_gov.synthesis.orchestrator import SandboxBuildResult
from agentic_gov.task_factory.entrypoints import build_task
from agentic_gov.task_types.registry import TaskTypeRegistry

_BASE_PERSONA: dict[str, str | int] = {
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


def _make_task(
    task_type: str = "account_balance_query",
    concept_id: str = "DC-01",
    seed: int = 42,
) -> CanonicalTask:
    return build_task(
        task_type=task_type,
        concept_id=concept_id,
        persona=dict(_BASE_PERSONA),
        rng=random.Random(seed),
    )


def _make_builder(task: CanonicalTask):
    bundle = TaskTypeRegistry.get(task.task_type)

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


# ---------------------------------------------------------------------------
# L0 parser
# ---------------------------------------------------------------------------
def test_L0_parser_finish() -> None:
    raw = "<think>done</think>\n<action type=\"Finish\">业务办理完毕</action>"
    think, action = parse_think_action(raw)
    assert think == "done"
    assert action.action_type == "Finish"
    assert action.body == "业务办理完毕"
    assert action.tool_name is None
    assert action.tool_args is None


def test_L0_parser_call_api_with_args_body() -> None:
    """Reviewer B1: Call_API args live in <args> body, not as attribute."""
    raw = (
        '<think>need identity</think>\n'
        '<action type="Call_API" tool="verify_identity">\n'
        '<args>\n'
        '{"id_number": "ID_001"}\n'
        '</args>\n'
        '<message>\n'
        '正在为您验证身份，请稍候。\n'
        '</message>\n'
        '</action>'
    )
    _, action = parse_think_action(raw)
    assert action.action_type == "Call_API"
    assert action.tool_name == "verify_identity"
    assert action.tool_args == {"id_number": "ID_001"}
    assert action.body == "正在为您验证身份，请稍候。"


def test_L0_parser_call_api_args_only_no_message() -> None:
    raw = (
        '<think>quick</think>'
        '<action type="Call_API" tool="get_balance"><args>{"id":"x"}</args></action>'
    )
    _, action = parse_think_action(raw)
    assert action.tool_args == {"id": "x"}
    assert action.body == ""


def test_L0_parser_call_api_rejects_args_attribute() -> None:
    """Reviewer B1 P0: args= attribute is rejected (must use body)."""
    raw = (
        '<think>x</think>'
        '<action type="Call_API" tool="verify_identity" args="{\\"k\\":1}">x</action>'
    )
    with pytest.raises(ParseError):
        parse_think_action(raw)


def test_L0_parser_strict_attrs_reject_unparseable_fragment() -> None:
    """Reviewer B1 P0: unparseable attr fragment must NOT silently degrade.

    A single-quoted JSON args="..." attribute used to leave ``tool_args={}``
    because the loose ``finditer`` ignored the failing fragment. The new
    strict parser refuses any unconsumed text in the attr region.
    """

    raw = (
        '<think>x</think>'
        "<action type=\"Call_API\" tool=\"verify_identity\" args='{\"id\":1}'>"
        "<args>{\"id\":1}</args>"
        "</action>"
    )
    with pytest.raises(ParseError):
        parse_think_action(raw)


def test_L0_parser_call_api_requires_args_body() -> None:
    raw = '<think>x</think><action type="Call_API" tool="get_balance">no args</action>'
    with pytest.raises(ParseError):
        parse_think_action(raw)


def test_L0_parser_call_api_args_must_be_object() -> None:
    raw = '<think>x</think><action type="Call_API" tool="t"><args>[1,2]</args></action>'
    with pytest.raises(ParseError):
        parse_think_action(raw)


def test_L0_parser_finish_with_refusal_terminal() -> None:
    """H-2: FinishWithRefusal is a first-class terminal action."""
    raw = (
        '<think>policy bars this</think>'
        '<action type="FinishWithRefusal">很抱歉，按规定本次申请无法办理：……</action>'
    )
    _, action = parse_think_action(raw)
    assert action.action_type == "FinishWithRefusal"
    assert action.tool_name is None
    assert action.tool_args is None


def test_L0_parser_non_call_api_rejects_args_block() -> None:
    raw = (
        '<think>x</think>'
        '<action type="Finish"><args>{"k":1}</args>done</action>'
    )
    with pytest.raises(ParseError):
        parse_think_action(raw)


def test_L0_parser_ask_user_rejects_tool_attr() -> None:
    raw = '<think>x</think><action type="Ask_User" tool="x">问</action>'
    with pytest.raises(ParseError):
        parse_think_action(raw)


def test_L0_parser_call_api_requires_tool_attr() -> None:
    raw = '<think>x</think><action type="Call_API">x</action>'
    with pytest.raises(ParseError):
        parse_think_action(raw)


def test_L0_parser_rejects_missing_think() -> None:
    raw = '<action type="Finish">x</action>'
    with pytest.raises(ParseError):
        parse_think_action(raw)


def test_L0_parser_rejects_unknown_action_type() -> None:
    raw = '<think>x</think><action type="Reboot">x</action>'
    with pytest.raises(ParseError):
        parse_think_action(raw)


def test_L0_parser_rejects_multiple_action_blocks() -> None:
    raw = (
        '<think>x</think>'
        '<action type="Ask_User">a</action>'
        '<action type="Finish">b</action>'
    )
    with pytest.raises(ParseError):
        parse_think_action(raw)


def test_L0_parser_rejects_empty_string() -> None:
    with pytest.raises(ParseError):
        parse_think_action("")


# ---------------------------------------------------------------------------
# Renderer contracts (C1 / C4 / M-1)
# ---------------------------------------------------------------------------
def test_C4_agent_prompt_renders_policy_params() -> None:
    task = _make_task("withdrawal_for_rent", "DC-02")
    bundle = TaskTypeRegistry.get(task.task_type)
    prompt = render_agent_prompt(task=task, api_specs=bundle.api_specs, turns=[])
    assert "withdrawal_limit_rent" in prompt
    # value must also appear (renderer iterates name + value)
    val = task.policy_params["withdrawal_limit_rent"]
    assert str(val) in prompt


def test_M1_agent_prompt_branches_on_metadata_adversarial_flag() -> None:
    task = _make_task("account_balance_query", "DC-01")
    bundle = TaskTypeRegistry.get(task.task_type)
    base = render_agent_prompt(task=task, api_specs=bundle.api_specs, turns=[])
    assert "adversarial_flag=" not in base

    # Mutate metadata.adversarial_flag and re-render — branch must fire.
    task_adv = task.model_copy(deep=True)
    task_adv.metadata.adversarial_flag = "boundary_probe"
    adv_prompt = render_agent_prompt(
        task=task_adv, api_specs=bundle.api_specs, turns=[]
    )
    assert "adversarial_flag=boundary_probe" in adv_prompt


def test_C1_user_prompt_enumerates_5_dsl_rules_and_loads_triggers() -> None:
    task = _make_task("withdrawal_for_rent", "DC-02")
    prompt = render_user_prompt(task=task, turns=[])
    for rule in (
        "reveal_in_opening",
        "reveal_when_requested",
        "reveal_when_requested_after_delay",
        "reveal_on_direct_question_only",
        "never_reveal",
    ):
        assert rule in prompt
    # Trigger dictionary must be embedded (id_number is a frozen field).
    assert "id_number" in prompt
    assert "direct synonyms" in prompt


def test_user_prompt_excludes_latent_segment() -> None:
    task = _make_task("withdrawal_for_rent", "DC-02")
    # Inject a latent breadcrumb that must NOT leak into the user prompt.
    task = task.model_copy(deep=True)
    task.hidden_truth.latent["__leak_marker__"] = "SHOULD_NOT_APPEAR"
    prompt = render_user_prompt(task=task, turns=[])
    assert "SHOULD_NOT_APPEAR" not in prompt
    assert "__leak_marker__" not in prompt


def test_user_prompt_strips_internal_think_args_and_tool_turns() -> None:
    """Reviewer 2026-05-04 finding 1: User Teacher MUST only see the
    assistant's user-visible utterance — never the internal ``<think>``
    block, the ``<args>`` JSON, or raw tool observations.
    """

    from agentic_gov.schemas.sandbox import SandboxError
    from agentic_gov.schemas.trajectory import (
        AssistantAction,
        AssistantTurn,
        ToolTurn,
        UserTurn,
    )

    task = _make_task("withdrawal_for_rent", "DC-02")

    secret_think = "INTERNAL_REASONING_DO_NOT_LEAK"
    secret_id = "ID_LEAK_MARKER_88"
    secret_response_field = "RESPONSE_LEAK_MARKER_42"
    user_visible_message = "正在为您验证身份，请稍候。"

    raw_assistant = (
        f"<think>{secret_think}</think>"
        '<action type="Call_API" tool="verify_identity">'
        f'<args>{{"id_number": "{secret_id}"}}</args>'
        f"<message>{user_visible_message}</message>"
        "</action>"
    )

    turns: list[Turn] = [
        UserTurn(turn_index=0, content="您好我想咨询。"),
        AssistantTurn(
            turn_index=1,
            content=raw_assistant,
            think=secret_think,
            action=AssistantAction(
                action_type="Call_API",
                body=user_visible_message,
                tool_name="verify_identity",
                tool_args={"id_number": secret_id},
            ),
        ),
        ToolTurn(
            turn_index=2,
            tool_name="verify_identity",
            request_args={"id_number": secret_id},
            status="error",
            response={"detail_field": secret_response_field},
            error_code=SandboxError.IDENTITY_MISMATCH,
            error_detail={"reason_field": secret_response_field},
        ),
    ]

    prompt = render_user_prompt(task=task, turns=turns)

    # User-visible message is exposed.
    assert user_visible_message in prompt
    # Internal think / args / tool response leak markers are filtered out.
    assert secret_think not in prompt
    assert secret_id not in prompt
    assert secret_response_field not in prompt
    # The tool turn role tag must not appear in the user-visible history.
    assert "[tool]" not in prompt


# ---------------------------------------------------------------------------
# Orchestrator: sandbox policy match
# ---------------------------------------------------------------------------
def test_sandbox_policy_match_raises_on_mismatch() -> None:
    task = _make_task()
    builder = _make_builder(task)
    # Mutate task.policy_version to provoke mismatch.
    bad = task.model_copy(deep=True)
    bad.__dict__["policy_version"] = "2099-99-vX"

    with pytest.raises(PolicyMismatchError):
        synthesize_trajectory(
            task=bad,
            sandbox_builder=builder,
            agent_teacher=StubTeacher(["<think>x</think><action type=\"Finish\">d</action>"]),
            user_teacher=StubTeacher([]),
        )


# ---------------------------------------------------------------------------
# Orchestrator: happy path (Ask_User → Finish)
# ---------------------------------------------------------------------------
def test_synthesize_trajectory_happy_path_finish() -> None:
    task = _make_task()
    agent = StubTeacher(
        [
            '<think>need more info</think><action type="Ask_User">请问您的身份证号？</action>',
            '<think>ok finish</think><action type="Finish">已为您查询完毕。</action>',
        ]
    )
    user = StubTeacher(["我的身份证号是 ID_001"])

    outcome = synthesize_trajectory(
        task=task,
        sandbox_builder=_make_builder(task),
        agent_teacher=agent,
        user_teacher=user,
    )
    assert outcome.status == "ok"
    assert outcome.trajectory is not None
    traj = outcome.trajectory
    assert traj.task_id == task.task_id
    assert traj.actual_final_state is not None
    assert traj.synthesis_metadata is not None
    assert traj.synthesis_metadata.teacher_agent_prompt_version == "v1.0"
    assert traj.synthesis_metadata.teacher_user_prompt_version == "v1.0"
    assert traj.synthesis_metadata.status == "ok"
    # turns: opening user, agent ask, user reply, agent finish
    assert [t.role for t in traj.turns] == ["user", "assistant", "user", "assistant"]


# ---------------------------------------------------------------------------
# Orchestrator: parse error → retries up to budget then drops
# ---------------------------------------------------------------------------
def test_parse_error_drops_after_retries() -> None:
    task = _make_task()
    # Always emit malformed output so every attempt fails L0.
    bad_outputs = ["NOT VALID THINK ACTION FORMAT"] * 10
    agent = StubTeacher(bad_outputs)
    user = StubTeacher([])

    outcome = synthesize_trajectory(
        task=task,
        sandbox_builder=_make_builder(task),
        agent_teacher=agent,
        user_teacher=user,
        config=SynthesisConfig(parse_max_retries=2),
    )
    assert outcome.status == "parse_failed"
    assert outcome.trajectory is None
    assert outcome.parse_retry_count == 3  # 1 initial + 2 retries
    assert outcome.error and "parse_error" in outcome.error


# ---------------------------------------------------------------------------
# Orchestrator: MAX_TURNS overrun → status='overlong', trajectory still produced
# ---------------------------------------------------------------------------
def test_max_turns_overlong_marks_status_overlong() -> None:
    task = _make_task()
    # Always Ask_User so the loop never terminates.
    ask = '<think>more</think><action type="Ask_User">还有别的吗？</action>'
    agent = StubTeacher([ask] * 10)
    user = StubTeacher(["嗯"] * 10)

    outcome = synthesize_trajectory(
        task=task,
        sandbox_builder=_make_builder(task),
        agent_teacher=agent,
        user_teacher=user,
        config=SynthesisConfig(max_turns=3),
    )
    assert outcome.status == "overlong"
    assert outcome.trajectory is not None
    assert outcome.trajectory.synthesis_metadata is not None
    assert outcome.trajectory.synthesis_metadata.status == "overlong"


# ---------------------------------------------------------------------------
# Orchestrator: API client error → status='api_failed'
# ---------------------------------------------------------------------------
def test_orchestrator_terminates_on_finish_with_refusal() -> None:
    task = _make_task()
    refusal = (
        '<think>policy bars</think>'
        '<action type="FinishWithRefusal">按规定本次诉求无法办理。</action>'
    )
    outcome = synthesize_trajectory(
        task=task,
        sandbox_builder=_make_builder(task),
        agent_teacher=StubTeacher([refusal]),
        user_teacher=StubTeacher([]),
    )
    assert outcome.status == "ok"
    assert outcome.trajectory is not None
    last = outcome.trajectory.turns[-1]
    assert isinstance(last, AssistantTurn)
    assert last.action is not None
    assert last.action.action_type == "FinishWithRefusal"


def test_empty_response_treated_as_transient_not_parse_error() -> None:
    """Reviewer B2: empty teacher content must NOT consume parse_max_retries."""
    from agentic_gov.synthesis.errors import TeacherClientError

    task = _make_task()

    class _AlwaysEmpty:
        model_id = "stub-empty"

        def generate(self, call):
            raise TeacherClientError(
                "teacher returned empty content (HTTP success, body empty)",
                retryable=True,
                category="empty_response",
            )

    outcome = synthesize_trajectory(
        task=task,
        sandbox_builder=_make_builder(task),
        agent_teacher=_AlwaysEmpty(),
        user_teacher=StubTeacher([]),
        config=SynthesisConfig(api_max_retries=2, parse_max_retries=2),
    )
    # Should fall through API retry budget → api_failed, NOT parse_failed.
    assert outcome.status == "api_failed"
    # parse_max_retries budget should be untouched (no parse attempt happened).
    assert outcome.parse_retry_count == 0


def test_api_client_error_marks_status_api_failed() -> None:
    task = _make_task()

    class _AlwaysTimeout:
        model_id = "stub-timeout"

        def generate(self, call):
            raise TimeoutError("upstream timeout")

    outcome = synthesize_trajectory(
        task=task,
        sandbox_builder=_make_builder(task),
        agent_teacher=_AlwaysTimeout(),
        user_teacher=StubTeacher([]),
        config=SynthesisConfig(api_max_retries=2),
    )
    assert outcome.status == "api_failed"
    assert outcome.trajectory is None


# ---------------------------------------------------------------------------
# Batch orchestrator: checkpoint dedup
# ---------------------------------------------------------------------------
def test_synthesize_batch_checkpoint_dedup(tmp_path: Path) -> None:
    task_a = _make_task("account_balance_query", "DC-01", seed=1)
    task_b = _make_task("account_balance_query", "DC-01", seed=2)
    # Distinct task_ids required for the dedup logic to be meaningful.
    assert task_a.task_id != task_b.task_id

    finish = '<think>x</think><action type="Finish">完成</action>'

    def _builder_for(task: CanonicalTask):
        return _make_builder(task)()

    cp = tmp_path / "cp.jsonl"

    # First pass: process both tasks, both should succeed.
    outs_1 = asyncio.run(
        synthesize_batch(
            tasks=[task_a, task_b],
            sandbox_builder=_builder_for,
            agent_teacher=StubTeacher([finish, finish]),
            user_teacher=StubTeacher([]),
            checkpoint_path=cp,
            config=SynthesisConfig(concurrency=1),
        )
    )
    assert {o.task_id for o in outs_1} == {task_a.task_id, task_b.task_id}
    assert all(o.status == "ok" for o in outs_1)
    # checkpoint records both
    lines = cp.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    parsed = [json.loads(line) for line in lines]
    assert {rec["task_id"] for rec in parsed} == {task_a.task_id, task_b.task_id}

    # Second pass: re-submit both. Because both task_ids are in the
    # checkpoint, the orchestrator must not call the teacher again.
    empty_agent = StubTeacher([])  # would raise on use
    outs_2 = asyncio.run(
        synthesize_batch(
            tasks=[task_a, task_b],
            sandbox_builder=_builder_for,
            agent_teacher=empty_agent,
            user_teacher=StubTeacher([]),
            checkpoint_path=cp,
            config=SynthesisConfig(concurrency=1),
        )
    )
    assert outs_2 == []
