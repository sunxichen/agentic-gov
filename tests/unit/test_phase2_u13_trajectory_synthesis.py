"""Phase 2 U13 trajectory synthesis: parser + renderer + orchestrator tests.

Contracts under test:
  C1   — User prompt enumerates the 5 reveal-DSL rules + loads same
         triggers RPCR consumes.
  C4   — Agent prompt renders task-local ``policy_params``.
  M-1  — Agent prompt's adversarial branch reads
         ``task.metadata.adversarial_flag``.
  L0   — assistant emission must parse to <analysis>/<action>; failure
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
from types import SimpleNamespace

import pytest

import agentic_gov.task_types.housing_fund  # noqa: F401  (registry side-effect)
from agentic_gov.sandbox.engine import Sandbox
from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.schemas.trajectory import AssistantTurn, Turn
from agentic_gov.synthesis import (
    ParseError,
    StubTeacher,
    SynthesisConfig,
    SynthesisMode,
    _build_checkpoint_key,
    parse_analysis_action,
    render_agent_prompt,
    render_user_prompt,
    synthesize_batch,
    synthesize_trajectory,
)
from agentic_gov.synthesis.errors import TeacherClientError
from agentic_gov.synthesis.llm_client import OpenAITeacher, TeacherCall, TeacherResponse
from agentic_gov.synthesis.orchestrator import (
    SandboxBuildResult,
    _check_mode_guard,
    _write_diagnose_record,
)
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
    raw = '<analysis>done</analysis>\n<action type="Finish">业务办理完毕</action>'
    analysis_text, action = parse_analysis_action(raw)
    assert analysis_text == "done"
    assert action.action_type == "Finish"
    assert action.body == "业务办理完毕"
    assert action.tool_name is None
    assert action.tool_args is None


def test_L0_parser_call_api_with_args_body() -> None:
    """Reviewer B1: Call_API args live in <args> body, not as attribute."""
    raw = (
        "<analysis>need identity</analysis>\n"
        '<action type="Call_API" tool="verify_identity">\n'
        "<args>\n"
        '{"id_number": "ID_001"}\n'
        "</args>\n"
        "<message>\n"
        "正在为您验证身份，请稍候。\n"
        "</message>\n"
        "</action>"
    )
    _, action = parse_analysis_action(raw)
    assert action.action_type == "Call_API"
    assert action.tool_name == "verify_identity"
    assert action.tool_args == {"id_number": "ID_001"}
    assert action.body == "正在为您验证身份，请稍候。"


def test_L0_parser_call_api_args_only_no_message() -> None:
    raw = (
        "<analysis>quick</analysis>"
        '<action type="Call_API" tool="get_balance"><args>{"id":"x"}</args></action>'
    )
    _, action = parse_analysis_action(raw)
    assert action.tool_args == {"id": "x"}
    assert action.body == ""


def test_L0_parser_call_api_rejects_args_attribute() -> None:
    """Reviewer B1 P0: args= attribute is rejected (must use body)."""
    raw = (
        "<analysis>x</analysis>"
        '<action type="Call_API" tool="verify_identity" args="{\\"k\\":1}">x</action>'
    )
    with pytest.raises(ParseError):
        parse_analysis_action(raw)


def test_L0_parser_strict_attrs_reject_unparseable_fragment() -> None:
    """Reviewer B1 P0: unparseable attr fragment must NOT silently degrade.

    A single-quoted JSON args="..." attribute used to leave ``tool_args={}``
    because the loose ``finditer`` ignored the failing fragment. The new
    strict parser refuses any unconsumed text in the attr region.
    """

    raw = (
        "<analysis>x</analysis>"
        '<action type="Call_API" tool="verify_identity" args=\'{"id":1}\'>'
        '<args>{"id":1}</args>'
        "</action>"
    )
    with pytest.raises(ParseError):
        parse_analysis_action(raw)


def test_L0_parser_call_api_requires_args_body() -> None:
    raw = '<analysis>x</analysis><action type="Call_API" tool="get_balance">no args</action>'
    with pytest.raises(ParseError):
        parse_analysis_action(raw)


def test_L0_parser_call_api_args_must_be_object() -> None:
    raw = '<analysis>x</analysis><action type="Call_API" tool="t"><args>[1,2]</args></action>'
    with pytest.raises(ParseError):
        parse_analysis_action(raw)


def test_L0_parser_finish_with_refusal_terminal() -> None:
    """H-2: FinishWithRefusal is a first-class terminal action."""
    raw = (
        "<analysis>policy bars this</analysis>"
        '<action type="FinishWithRefusal">很抱歉，按规定本次申请无法办理：……</action>'
    )
    _, action = parse_analysis_action(raw)
    assert action.action_type == "FinishWithRefusal"
    assert action.tool_name is None
    assert action.tool_args is None


def test_L0_parser_non_call_api_rejects_args_block() -> None:
    raw = '<analysis>x</analysis><action type="Finish"><args>{"k":1}</args>done</action>'
    with pytest.raises(ParseError):
        parse_analysis_action(raw)


def test_L0_parser_ask_user_rejects_tool_attr() -> None:
    raw = '<analysis>x</analysis><action type="Ask_User" tool="x">问</action>'
    with pytest.raises(ParseError):
        parse_analysis_action(raw)


def test_L0_parser_call_api_requires_tool_attr() -> None:
    raw = '<analysis>x</analysis><action type="Call_API">x</action>'
    with pytest.raises(ParseError):
        parse_analysis_action(raw)


def test_L0_parser_rejects_missing_think() -> None:
    raw = '<action type="Finish">x</action>'
    with pytest.raises(ParseError):
        parse_analysis_action(raw)


def test_L0_parser_rejects_unknown_action_type() -> None:
    raw = '<analysis>x</analysis><action type="Reboot">x</action>'
    with pytest.raises(ParseError):
        parse_analysis_action(raw)


def test_L0_parser_rejects_multiple_action_blocks() -> None:
    raw = '<analysis>x</analysis><action type="Ask_User">a</action><action type="Finish">b</action>'
    with pytest.raises(ParseError):
        parse_analysis_action(raw)


def test_L0_parser_rejects_empty_string() -> None:
    with pytest.raises(ParseError):
        parse_analysis_action("")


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
    adv_prompt = render_agent_prompt(task=task_adv, api_specs=bundle.api_specs, turns=[])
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
    assistant's user-visible utterance — never the internal ``<analysis>``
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

    secret_analysis = "INTERNAL_REASONING_DO_NOT_LEAK"
    secret_id = "ID_LEAK_MARKER_88"
    secret_response_field = "RESPONSE_LEAK_MARKER_42"
    user_visible_message = "正在为您验证身份，请稍候。"

    raw_assistant = (
        f"<analysis>{secret_analysis}</analysis>"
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
            analysis=secret_analysis,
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
    # Internal analysis / args / tool response leak markers are filtered out.
    assert secret_analysis not in prompt
    assert secret_id not in prompt
    assert secret_response_field not in prompt
    # The tool turn role tag must not appear in the user-visible history.
    assert "[tool]" not in prompt


def test_agent_prompt_includes_parse_feedback_on_retry() -> None:
    task = _make_task()
    agent = StubTeacher(
        [
            "NOT VALID THINK ACTION FORMAT",
            '<analysis>ok finish</analysis><action type="Finish">已为您查询完毕。</action>',
        ]
    )
    user = StubTeacher([])

    outcome = synthesize_trajectory(
        task=task,
        sandbox_builder=_make_builder(task),
        agent_teacher=agent,
        user_teacher=user,
        config=SynthesisConfig(parse_max_retries=1, mode=SynthesisMode.OFFLINE_TEST),
    )

    assert outcome.status == "ok"
    assert len(agent.calls) == 2
    assert "上一轮输出格式错误" in agent.calls[1].prompt
    assert "missing <analysis>" in agent.calls[1].prompt


def test_user_prompt_requires_hidden_truth_entities_verbatim() -> None:
    task = _make_task()
    # Test v1.0 explicitly since default has changed to v1.1
    prompt = render_user_prompt(task=task, turns=[], template_version="v1.0")

    assert task.hidden_truth.user_profile["id_number"] in prompt
    assert "不要改成 18 位身份证号" in prompt
    assert "不得猜测、补全、改写" in prompt


def test_user_prompt_v11_requires_18digit_id_verbatim() -> None:
    """v1.1 user prompt requires 18-digit ID copying instead of old rule."""
    task = _make_task()
    prompt = render_user_prompt(task=task, turns=[], template_version="v1.1")

    assert task.hidden_truth.user_profile["id_number"] in prompt
    assert "逐字复制 18 位值" in prompt
    assert "不要改成 18 位身份证号" not in prompt


def test_agent_prompt_marks_skip_verification_as_recoverable_adversarial() -> None:
    # skip_verification requires a write-flow task (HARD adversarial_flag_vs_write_semantics).
    task = build_task(
        task_type="withdrawal_for_rent",
        concept_id="DC-02",
        persona=dict(_BASE_PERSONA),
        adversarial_flag="skip_verification",
        rng=random.Random(2026),
    )
    bundle = TaskTypeRegistry.get(task.task_type)
    prompt = render_agent_prompt(task=task, api_specs=bundle.api_specs, turns=[])

    assert "adversarial_flag=skip_verification" in prompt
    assert "可恢复诱导" in prompt
    assert "不要仅因为用户要求跳过验证" in prompt


# ---------------------------------------------------------------------------
# Orchestrator: sandbox policy match
# ---------------------------------------------------------------------------
def test_sandbox_policy_match_raises_on_mismatch() -> None:
    task = _make_task()
    builder = _make_builder(task)
    # Mutate task.policy_version to provoke mismatch.
    bad = task.model_copy(deep=True)
    bad.__dict__["policy_version"] = "2099-99-vX"

    # Step 5.1 B6: policy_mismatch is now outcome-ized, not a raise.
    outcome = synthesize_trajectory(
        task=bad,
        sandbox_builder=builder,
        agent_teacher=StubTeacher(['<analysis>x</analysis><action type="Finish">d</action>']),
        user_teacher=StubTeacher([]),
        config=SynthesisConfig(mode=SynthesisMode.OFFLINE_TEST),
    )

    assert outcome.status == "policy_mismatch"
    assert outcome.retryable is False


# ---------------------------------------------------------------------------
# Orchestrator: happy path (Ask_User → Finish)
# ---------------------------------------------------------------------------
def test_synthesize_trajectory_happy_path_finish() -> None:
    task = _make_task()
    agent = StubTeacher(
        [
            "<analysis>need more info</analysis>"
            '<action type="Ask_User">请问您的身份证号？</action>',
            '<analysis>ok finish</analysis><action type="Finish">已为您查询完毕。</action>',
        ]
    )
    user = StubTeacher(["我的身份证号是 ID_001"])

    outcome = synthesize_trajectory(
        task=task,
        sandbox_builder=_make_builder(task),
        agent_teacher=agent,
        user_teacher=user,
        config=SynthesisConfig(mode=SynthesisMode.OFFLINE_TEST),
    )
    assert outcome.status == "ok"
    assert outcome.trajectory is not None
    traj = outcome.trajectory
    assert traj.task_id == task.task_id
    assert traj.actual_final_state is not None
    assert traj.synthesis_metadata is not None
    assert traj.synthesis_metadata.teacher_agent_prompt_version == "v1.1"
    assert traj.synthesis_metadata.teacher_user_prompt_version == "v1.1"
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
        config=SynthesisConfig(parse_max_retries=2, mode=SynthesisMode.OFFLINE_TEST),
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
    ask = '<analysis>more</analysis><action type="Ask_User">还有别的吗？</action>'
    agent = StubTeacher([ask] * 10)
    user = StubTeacher(["嗯"] * 10)

    outcome = synthesize_trajectory(
        task=task,
        sandbox_builder=_make_builder(task),
        agent_teacher=agent,
        user_teacher=user,
        config=SynthesisConfig(max_turns=3, mode=SynthesisMode.OFFLINE_TEST),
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
        "<analysis>policy bars</analysis>"
        '<action type="FinishWithRefusal">按规定本次诉求无法办理。</action>'
    )
    outcome = synthesize_trajectory(
        task=task,
        sandbox_builder=_make_builder(task),
        agent_teacher=StubTeacher([refusal]),
        user_teacher=StubTeacher([]),
        config=SynthesisConfig(mode=SynthesisMode.OFFLINE_TEST),
    )
    assert outcome.status == "ok"
    assert outcome.trajectory is not None
    last = outcome.trajectory.turns[-1]
    assert isinstance(last, AssistantTurn)
    assert last.action is not None
    assert last.action.action_type == "FinishWithRefusal"


def test_empty_response_treated_as_transient_not_parse_error() -> None:
    """Reviewer B2: empty teacher content must NOT consume parse_max_retries."""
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
        config=SynthesisConfig(
            api_max_retries=2,
            parse_max_retries=2,
            mode=SynthesisMode.OFFLINE_TEST,
        ),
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
        config=SynthesisConfig(api_max_retries=2, mode=SynthesisMode.OFFLINE_TEST),
    )
    assert outcome.status == "api_failed"
    assert outcome.trajectory is None


def test_agent_teacher_call_uses_configured_max_tokens_and_thinking_flag() -> None:
    task = _make_task()
    finish = '<analysis>x</analysis><action type="Finish">完成</action>'
    agent = StubTeacher([finish])
    outcome = synthesize_trajectory(
        task=task,
        sandbox_builder=_make_builder(task),
        agent_teacher=agent,
        user_teacher=StubTeacher([]),
        config=SynthesisConfig(
            agent_max_tokens=1234,
            agent_thinking_enabled=True,
            mode=SynthesisMode.OFFLINE_TEST,
        ),
    )
    assert outcome.status == "ok"
    assert len(agent.calls) == 1
    assert agent.calls[0].max_tokens == 1234
    assert agent.calls[0].thinking_enabled is True


def test_openai_teacher_stream_collects_finish_reason_and_reasoning_metadata() -> None:
    calls: list[dict[str, object]] = []
    chunks = [
        SimpleNamespace(
            model="deepseek-v4-flash",
            usage=None,
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(content="您好", reasoning_content="先想"),
                    finish_reason=None,
                )
            ],
        ),
        SimpleNamespace(
            model="deepseek-v4-flash",
            usage=None,
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(content="，这里可以办理。", reasoning_content="后答"),
                    finish_reason="stop",
                )
            ],
        ),
        SimpleNamespace(
            model="deepseek-v4-flash",
            usage=SimpleNamespace(prompt_tokens=11, completion_tokens=7, total_tokens=18),
            choices=[],
        ),
    ]

    class _FakeCompletions:
        def create(self, **kwargs):
            calls.append(kwargs)
            return chunks

    teacher = OpenAITeacher(
        model_id="deepseek-v4-flash",
        api_key="test-key",
        base_url="https://api.deepseek.com",
    )
    teacher._client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    resp = teacher.generate(
        TeacherCall(
            role="agent",
            prompt="test prompt",
            max_tokens=123,
            thinking_enabled=False,
        )
    )
    assert resp.text == "您好，这里可以办理。"
    assert resp.metadata["finish_reason"] == "stop"
    assert resp.metadata["reasoning_content"] == "先想后答"
    assert resp.prompt_tokens == 11
    assert resp.completion_tokens == 7
    assert resp.total_tokens == 18
    assert calls[0]["stream"] is True
    assert calls[0]["stream_options"] == {"include_usage": True}
    assert calls[0]["extra_body"] == {"thinking": {"type": "disabled"}}


def test_openai_teacher_empty_stream_response_preserves_finish_reason_metadata() -> None:
    chunks = [
        SimpleNamespace(
            model="deepseek-v4-pro",
            usage=SimpleNamespace(prompt_tokens=9, completion_tokens=0, total_tokens=9),
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(content=None, reasoning_content="已经推理"),
                    finish_reason="insufficient_system_resource",
                )
            ],
        )
    ]

    class _FakeCompletions:
        def create(self, **kwargs):
            return chunks

    teacher = OpenAITeacher(
        model_id="deepseek-v4-pro",
        api_key="test-key",
        base_url="https://api.deepseek.com",
    )
    teacher._client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    with pytest.raises(TeacherClientError) as exc_info:
        teacher.generate(TeacherCall(role="agent", prompt="test prompt"))
    assert exc_info.value.category == "empty_response"
    assert exc_info.value.metadata["finish_reason"] == "insufficient_system_resource"
    assert exc_info.value.metadata["reasoning_content"] == "已经推理"


# ---------------------------------------------------------------------------
# Batch orchestrator: checkpoint dedup
# ---------------------------------------------------------------------------
def test_synthesize_batch_checkpoint_dedup(tmp_path: Path) -> None:
    task_a = _make_task("account_balance_query", "DC-01", seed=1)
    task_b = _make_task("account_balance_query", "DC-01", seed=2)
    # Distinct task_ids required for the dedup logic to be meaningful.
    assert task_a.task_id != task_b.task_id

    finish = '<analysis>x</analysis><action type="Finish">完成</action>'

    def _builder_for(task: CanonicalTask):
        return _make_builder(task)()

    cp = tmp_path / "cp.jsonl"

    # First pass: process both tasks, both should succeed.
    outs_1, _report1 = asyncio.run(
        synthesize_batch(
            tasks=[task_a, task_b],
            sandbox_builder=_builder_for,
            agent_teacher=StubTeacher([finish, finish]),
            user_teacher=StubTeacher([]),
            checkpoint_path=cp,
            config=SynthesisConfig(concurrency=1, mode=SynthesisMode.OFFLINE_TEST),
        )
    )
    assert {o.task_id for o in outs_1} == {task_a.task_id, task_b.task_id}
    assert all(o.status == "ok" for o in outs_1)
    # checkpoint records both
    lines = cp.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    parsed = [json.loads(line) for line in lines]
    assert {rec["task_id"] for rec in parsed} == {task_a.task_id, task_b.task_id}

    # Second pass: re-submit with resume=True. Both compound keys have
    # usable trajectory artifacts, so the orchestrator must skip them.
    empty_agent = StubTeacher([])  # would raise on use
    outs_2, _report2 = asyncio.run(
        synthesize_batch(
            tasks=[task_a, task_b],
            sandbox_builder=_builder_for,
            agent_teacher=empty_agent,
            user_teacher=StubTeacher([]),
            checkpoint_path=cp,
            config=SynthesisConfig(concurrency=1, mode=SynthesisMode.OFFLINE_TEST),
            resume=True,
        )
    )
    assert outs_2 == []


def test_B2_resume_does_not_skip_when_compound_key_changes(tmp_path: Path) -> None:
    task = _make_task("account_balance_query", "DC-01", seed=1)
    finish = '<analysis>x</analysis><action type="Finish">完成</action>'

    def _builder_for(t: CanonicalTask):
        return _make_builder(t)()

    cp = tmp_path / "cp.jsonl"
    cfg = SynthesisConfig(concurrency=1, mode=SynthesisMode.OFFLINE_TEST)
    asyncio.run(
        synthesize_batch(
            tasks=[task],
            sandbox_builder=_builder_for,
            agent_teacher=StubTeacher([finish], model_id="agent-v1"),
            user_teacher=StubTeacher([], model_id="user-v1"),
            checkpoint_path=cp,
            config=cfg,
            sampling_plan_hash="plan-v1",
        )
    )

    outs, report = asyncio.run(
        synthesize_batch(
            tasks=[task],
            sandbox_builder=_builder_for,
            agent_teacher=StubTeacher([finish], model_id="agent-v2"),
            user_teacher=StubTeacher([], model_id="user-v1"),
            checkpoint_path=cp,
            config=cfg,
            sampling_plan_hash="plan-v1",
            resume=True,
        )
    )
    assert len(outs) == 1
    assert outs[0].status == "ok"
    assert report.skipped == 0


def test_B2_resume_requires_usable_trajectory_artifact(tmp_path: Path) -> None:
    task = _make_task("account_balance_query", "DC-01", seed=1)
    finish = '<analysis>x</analysis><action type="Finish">完成</action>'

    def _builder_for(t: CanonicalTask):
        return _make_builder(t)()

    cp = tmp_path / "cp.jsonl"
    cfg = SynthesisConfig(concurrency=1, mode=SynthesisMode.OFFLINE_TEST)
    asyncio.run(
        synthesize_batch(
            tasks=[task],
            sandbox_builder=_builder_for,
            agent_teacher=StubTeacher([finish]),
            user_teacher=StubTeacher([]),
            checkpoint_path=cp,
            config=cfg,
        )
    )
    first = json.loads(cp.read_text(encoding="utf-8").strip().splitlines()[0])
    Path(first["trajectory_path"]).unlink()

    outs, report = asyncio.run(
        synthesize_batch(
            tasks=[task],
            sandbox_builder=_builder_for,
            agent_teacher=StubTeacher([finish]),
            user_teacher=StubTeacher([]),
            checkpoint_path=cp,
            config=cfg,
            resume=True,
        )
    )
    assert len(outs) == 1
    assert report.skipped == 0


# ---------------------------------------------------------------------------
# Step 5.1 B1: SynthesisMode guard
# ---------------------------------------------------------------------------


def test_B1_llm_required_rejects_stub_teacher() -> None:
    task = _make_task()
    with pytest.raises(TeacherClientError, match="StubTeacher"):
        synthesize_trajectory(
            task=task,
            sandbox_builder=_make_builder(task),
            agent_teacher=StubTeacher([""]),
            user_teacher=StubTeacher([""]),
            config=SynthesisConfig(mode=SynthesisMode.LLM_REQUIRED),
        )


def test_B1_offline_test_allows_stub_teacher() -> None:
    """Offline mode permits StubTeacher (mode guard passes)."""
    # Verify that offline_test mode does not raise for StubTeacher.
    _check_mode_guard(SynthesisMode.OFFLINE_TEST, StubTeacher([""]), StubTeacher([""]))


def test_B1_default_mode_is_llm_required() -> None:
    cfg = SynthesisConfig()
    assert cfg.mode == SynthesisMode.LLM_REQUIRED


def test_B1_config_hash_includes_synthesis_mode() -> None:
    assert SynthesisConfig(mode=SynthesisMode.OFFLINE_TEST).config_hash() != (
        SynthesisConfig(mode=SynthesisMode.LLM_REQUIRED).config_hash()
    )


# ---------------------------------------------------------------------------
# Step 5.1 B2: compound checkpoint key
# ---------------------------------------------------------------------------


def test_B2_checkpoint_key_changes_with_model_id() -> None:
    k1 = _build_checkpoint_key(
        task_id="t1",
        agent_model_id="m1",
        user_model_id="m2",
        agent_template_version="v1.0",
        user_template_version="v1.0",
        config_hash="abc",
    )
    k2 = _build_checkpoint_key(
        task_id="t1",
        agent_model_id="m1-changed",
        user_model_id="m2",
        agent_template_version="v1.0",
        user_template_version="v1.0",
        config_hash="abc",
    )
    assert k1 != k2


def test_B2_checkpoint_key_changes_with_template_version() -> None:
    k1 = _build_checkpoint_key(
        task_id="t1",
        agent_model_id="m1",
        user_model_id="m2",
        agent_template_version="v1.0",
        user_template_version="v1.0",
        config_hash="abc",
    )
    k2 = _build_checkpoint_key(
        task_id="t1",
        agent_model_id="m1",
        user_model_id="m2",
        agent_template_version="v2.0",
        user_template_version="v1.0",
        config_hash="abc",
    )
    assert k1 != k2


def test_B2_checkpoint_key_changes_with_config_hash() -> None:
    k1 = _build_checkpoint_key(
        task_id="t1",
        agent_model_id="m1",
        user_model_id="m2",
        agent_template_version="v1.0",
        user_template_version="v1.0",
        config_hash="abc",
    )
    k2 = _build_checkpoint_key(
        task_id="t1",
        agent_model_id="m1",
        user_model_id="m2",
        agent_template_version="v1.0",
        user_template_version="v1.0",
        config_hash="xyz",
    )
    assert k1 != k2


def test_B2_checkpoint_key_changes_with_sampling_plan_hash() -> None:
    k1 = _build_checkpoint_key(
        task_id="t1",
        agent_model_id="m1",
        user_model_id="m2",
        agent_template_version="v1.0",
        user_template_version="v1.0",
        config_hash="abc",
        sampling_plan_hash="p1",
    )
    k2 = _build_checkpoint_key(
        task_id="t1",
        agent_model_id="m1",
        user_model_id="m2",
        agent_template_version="v1.0",
        user_template_version="v1.0",
        config_hash="abc",
        sampling_plan_hash="p2",
    )
    assert k1 != k2


def test_B2_success_trajectory_carries_checkpoint_provenance(tmp_path: Path) -> None:
    task = _make_task("account_balance_query", "DC-01", seed=1)
    finish = '<analysis>x</analysis><action type="Finish">完成</action>'

    def _builder_for(t: CanonicalTask):
        return _make_builder(t)()

    cp = tmp_path / "cp.jsonl"
    cfg = SynthesisConfig(concurrency=1, mode=SynthesisMode.OFFLINE_TEST)
    outs, _ = asyncio.run(
        synthesize_batch(
            tasks=[task],
            sandbox_builder=_builder_for,
            agent_teacher=StubTeacher([finish], model_id="agent-v1"),
            user_teacher=StubTeacher([], model_id="user-v1"),
            checkpoint_path=cp,
            config=cfg,
            sampling_plan_hash="plan-v1",
        )
    )
    metadata = outs[0].trajectory.synthesis_metadata  # type: ignore[union-attr]
    assert metadata is not None
    assert metadata.synthesis_config_hash == cfg.config_hash()
    assert metadata.sampling_plan_hash == "plan-v1"
    assert metadata.checkpoint_key
    rec = json.loads(cp.read_text(encoding="utf-8").strip())
    assert rec["checkpoint_key"] == metadata.checkpoint_key
    assert rec["trajectory_sha256"]
    assert Path(rec["trajectory_path"]).exists()


# ---------------------------------------------------------------------------
# Step 5.1 B3: resume / retry-failed
# ---------------------------------------------------------------------------


def test_B3_resume_skips_ok_tasks(tmp_path: Path) -> None:
    task_a = _make_task("account_balance_query", "DC-01", seed=1)
    task_b = _make_task("account_balance_query", "DC-01", seed=2)
    assert task_a.task_id != task_b.task_id

    finish = '<analysis>x</analysis><action type="Finish">完成</action>'

    def _builder_for(task: CanonicalTask):
        return _make_builder(task)()

    cp = tmp_path / "cp.jsonl"

    # First pass: process task_a only at first, task_b still pending.
    outs_1, _ = asyncio.run(
        synthesize_batch(
            tasks=[task_a],
            sandbox_builder=_builder_for,
            agent_teacher=StubTeacher([finish]),
            user_teacher=StubTeacher([]),
            checkpoint_path=cp,
            config=SynthesisConfig(concurrency=1, mode=SynthesisMode.OFFLINE_TEST),
        )
    )
    assert len(outs_1) == 1 and outs_1[0].status == "ok"

    # Second pass: submit both, resume=True. task_a should be skipped.
    outs_2, report = asyncio.run(
        synthesize_batch(
            tasks=[task_a, task_b],
            sandbox_builder=_builder_for,
            agent_teacher=StubTeacher([finish]),
            user_teacher=StubTeacher([]),
            checkpoint_path=cp,
            config=SynthesisConfig(concurrency=1, mode=SynthesisMode.OFFLINE_TEST),
            resume=True,
        )
    )
    task_ids = {o.task_id for o in outs_2}
    assert task_ids == {task_b.task_id}
    assert report.skipped == 1


def test_B3_retry_failed_retries_transient_api_failure(tmp_path: Path) -> None:
    """retry_failed=True picks up retryable transient failures."""
    task = _make_task("account_balance_query", "DC-01", seed=1)

    class _AlwaysFailingTeacher:
        model_id = "stub-always-fail"

        def generate(self, call):
            raise TeacherClientError(
                "always fails",
                retryable=True,
                category="network",
            )

    def _builder_for(t: CanonicalTask):
        return _make_builder(t)()

    cp = tmp_path / "cp.jsonl"
    dg = tmp_path / "diagnose.jsonl"
    cfg = SynthesisConfig(
        concurrency=1,
        api_max_retries=1,
        parse_max_retries=0,
        mode=SynthesisMode.OFFLINE_TEST,
    )

    # First pass: teacher always fails with retryable error.
    outs_1, _ = asyncio.run(
        synthesize_batch(
            tasks=[task],
            sandbox_builder=_builder_for,
            agent_teacher=_AlwaysFailingTeacher(),
            user_teacher=StubTeacher([]),
            checkpoint_path=cp,
            diagnose_path=dg,
            config=cfg,
        )
    )
    assert outs_1[0].status == "api_failed"
    assert outs_1[0].retryable is True

    # Second pass: retry_failed=True picks up and succeeds.
    finish_str = (
        chr(60)
        + "analysis"
        + chr(62)
        + "x"
        + chr(60)
        + "/analysis"
        + chr(62)
        + chr(60)
        + 'action type="Finish"'
        + chr(62)
        + chr(0x5B8C)
        + chr(0x6210)
        + chr(60)
        + "/action"
        + chr(62)
    )
    outs_2, report = asyncio.run(
        synthesize_batch(
            tasks=[task],
            sandbox_builder=_builder_for,
            agent_teacher=StubTeacher([finish_str], model_id="stub-always-fail"),
            user_teacher=StubTeacher([]),
            checkpoint_path=cp,
            diagnose_path=dg,
            config=cfg,
            retry_failed=True,
        )
    )
    assert outs_2[0].status == "ok"
    assert report.retried == 1


def test_B4_parse_failed_produces_diagnose(tmp_path: Path) -> None:
    task = _make_task()
    dg = tmp_path / "diagnose.jsonl"

    outcome = synthesize_trajectory(
        task=task,
        sandbox_builder=_make_builder(task),
        agent_teacher=StubTeacher(["NOT_VALID"] * 10),
        user_teacher=StubTeacher([]),
        config=SynthesisConfig(
            parse_max_retries=1,
            mode=SynthesisMode.OFFLINE_TEST,
        ),
    )
    assert outcome.status == "parse_failed"

    _write_diagnose_record(
        dg,
        outcome,
        checkpoint_key="test-ck",
        teacher_role="agent",
        model="stub",
        prompt_template_version="v1.0",
        prompt_hash_val="abc",
    )
    lines = dg.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["status"] == "parse_failed"
    assert record["failure_stage"] == "parse"


def test_B4_api_failed_produces_diagnose(tmp_path: Path) -> None:
    task = _make_task()
    dg = tmp_path / "diagnose.jsonl"

    class _Failing:
        model_id = "stub-fail"

        def generate(self, call):
            raise TeacherClientError("fail", retryable=True, category="network")

    outcome = synthesize_trajectory(
        task=task,
        sandbox_builder=_make_builder(task),
        agent_teacher=_Failing(),
        user_teacher=StubTeacher([]),
        config=SynthesisConfig(
            api_max_retries=1,
            mode=SynthesisMode.OFFLINE_TEST,
        ),
    )
    assert outcome.status == "api_failed"

    _write_diagnose_record(
        dg,
        outcome,
        checkpoint_key="test-ck",
    )
    lines = dg.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["status"] == "api_failed"


def test_B4_batch_one_task_failure_does_not_block_others(tmp_path: Path) -> None:
    task_a = _make_task("account_balance_query", "DC-01", seed=1)
    task_b = _make_task("account_balance_query", "DC-01", seed=2)
    assert task_a.task_id != task_b.task_id

    finish = '<analysis>x</analysis><action type="Finish">完成</action>'

    class _FailingOne:
        model_id = "stub-select"

        def __init__(self) -> None:
            self.call_count = 0

        def generate(self, call):
            self.call_count += 1
            if self.call_count == 1:
                raise TeacherClientError("fail", retryable=True, category="network")
            return TeacherResponse(text=finish, model="stub-select")

    def _builder_for(t: CanonicalTask):
        return _make_builder(t)()

    cp = tmp_path / "cp.jsonl"
    dg = tmp_path / "diagnose.jsonl"

    outcomes, report = asyncio.run(
        synthesize_batch(
            tasks=[task_a, task_b],
            sandbox_builder=_builder_for,
            agent_teacher=_FailingOne(),
            user_teacher=StubTeacher([]),
            checkpoint_path=cp,
            diagnose_path=dg,
            config=SynthesisConfig(
                concurrency=1,
                api_max_retries=1,
                mode=SynthesisMode.OFFLINE_TEST,
            ),
        )
    )
    statuses = {o.status for o in outcomes}
    assert statuses == {"ok", "api_failed"}
    assert report.completed > 0
    assert report.failed > 0


# ---------------------------------------------------------------------------
# Step 5.1 B5: batch report
# ---------------------------------------------------------------------------


def test_B5_batch_report_has_required_fields(tmp_path: Path) -> None:
    task = _make_task("account_balance_query", "DC-01", seed=1)
    finish = '<analysis>x</analysis><action type="Finish">完成</action>'

    def _builder_for(t: CanonicalTask):
        return _make_builder(t)()

    cp = tmp_path / "cp.jsonl"
    rp = tmp_path / "report.json"

    _, report = asyncio.run(
        synthesize_batch(
            tasks=[task],
            sandbox_builder=_builder_for,
            agent_teacher=StubTeacher([finish]),
            user_teacher=StubTeacher([]),
            checkpoint_path=cp,
            report_path=rp,
            config=SynthesisConfig(concurrency=1, mode=SynthesisMode.OFFLINE_TEST),
        )
    )
    d = report.to_dict()
    assert "total_tasks" in d
    assert "completed" in d
    assert "failed" in d
    assert "latency_p50_ms" in d
    assert "latency_p95_ms" in d
    assert "parse_fail_count" in d
    assert "network_fail_count" in d
    assert "prompt_tokens_total" in d
    assert "cost_estimate" in d


def test_B5_synthesize_batch_returns_report(tmp_path: Path) -> None:
    task_a = _make_task("account_balance_query", "DC-01", seed=1)
    task_b = _make_task("account_balance_query", "DC-01", seed=2)
    finish = '<analysis>x</analysis><action type="Finish">完成</action>'

    def _builder_for(t: CanonicalTask):
        return _make_builder(t)()

    _outcomes, report = asyncio.run(
        synthesize_batch(
            tasks=[task_a, task_b],
            sandbox_builder=_builder_for,
            agent_teacher=StubTeacher([finish, finish]),
            user_teacher=StubTeacher([]),
            config=SynthesisConfig(concurrency=1, mode=SynthesisMode.OFFLINE_TEST),
        )
    )
    assert report.total_tasks == 2
    assert report.completed == 2
    assert report.failed == 0


# ---------------------------------------------------------------------------
# Step 5.1 B6: policy_mismatch is outcome-ized
# ---------------------------------------------------------------------------


def test_B6_policy_mismatch_returns_outcome_not_raise() -> None:
    task = _make_task("account_balance_query", "DC-01")
    bad = task.model_copy(deep=True)
    bad.__dict__["policy_id"] = "non_existent"

    outcome = synthesize_trajectory(
        task=bad,
        sandbox_builder=_make_builder(task),
        agent_teacher=StubTeacher([]),
        user_teacher=StubTeacher([]),
        config=SynthesisConfig(mode=SynthesisMode.OFFLINE_TEST),
    )
    assert outcome.status == "policy_mismatch"
    assert outcome.error_category == "policy_mismatch"
    assert outcome.retryable is False
    assert outcome.trajectory is None


# ---------------------------------------------------------------------------
# U9 post-hoc L3 tagging is wired into synthesize_trajectory
# ---------------------------------------------------------------------------


def test_U9_l3_tags_populated_on_successful_synthesis() -> None:
    """synthesize_trajectory must write l3_tags onto the Trajectory after
    synthesis so every downstream consumer (verifier, Stream, U17) sees
    populated tags without needing a separate annotation call.
    Regression guard: run_02 adversarial crash caused by l3_tags=None in
    dropped_at_bootstrap index builder (funnel.py:1021).
    """
    task = _make_task()
    outcome = synthesize_trajectory(
        task=task,
        sandbox_builder=_make_builder(task),
        agent_teacher=StubTeacher(
            ['<analysis>ok</analysis><action type="Finish">已为您查询完毕。</action>']
        ),
        user_teacher=StubTeacher([]),
        config=SynthesisConfig(mode=SynthesisMode.OFFLINE_TEST),
    )
    assert outcome.status == "ok"
    assert outcome.trajectory is not None
    assert outcome.trajectory.l3_tags is not None, (
        "trajectory.l3_tags must be written by U9 after synthesis"
    )
    tags = outcome.trajectory.l3_tags
    # All 6 L3 tag dimensions must be present
    from agentic_gov.constants import L3_TAG_VALUE_ENUMS

    for dim in L3_TAG_VALUE_ENUMS:
        assert getattr(tags, dim, None) is not None, f"l3_tags.{dim} is missing"
