"""PR-6.2.5: Current-turn repair + semantic guard tests.

Validation contract assertions:
  VAL-625-001: Action-only envelope repair — single <action> without
               analysis gets repaired.
  VAL-625-002: Current-turn retry — parse failure retries same turn
               without rebuilding sandbox.
  VAL-625-003: Duplicate write guard — second identical submit_* does
               NOT execute sandbox.
  VAL-625-004: Post-submit guard — after successful submit, Ask_User
               for identity triggers semantic retry.
  VAL-625-005: semantic_failed status exists in SynthesisOutcome.
  VAL-625-006: semantic_failed mapped in _write_diagnose_record()
               failure stage.
  VAL-625-007: semantic_failed counted in BatchReport.
  VAL-625-008: SynthesisMetadata has all new typed fields.
  VAL-625-009: Full cascade fallback: repair fails → turn retries
               exhaust → full-task retry.
  VAL-625-010: SynthesisMetadata.status Literal includes semantic_failed.
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any

import agentic_gov.task_types.housing_fund  # noqa: F401  (registry side-effect)
from agentic_gov.sandbox.engine import Sandbox
from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.schemas.trajectory import SynthesisMetadata
from agentic_gov.synthesis import (
    StubTeacher,
    SynthesisConfig,
    SynthesisMode,
    is_action_only,
    synthesize_trajectory,
)
from agentic_gov.synthesis.orchestrator import (
    _WRITE_TOOLS,
    BatchReport,
    SandboxBuildResult,
    SynthesisOutcome,
    _build_batch_report,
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


def _make_builder(task: CanonicalTask) -> Callable[[], SandboxBuildResult]:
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


def _api_call(
    tool: str,
    args: dict[str, Any],
    *,
    analysis: str = "x",
) -> str:
    """Build a well-formed <analysis>/<action> Call_API string for tests."""
    args_json = json.dumps(args, ensure_ascii=False)
    return (
        f"<analysis>{analysis}</analysis>"
        f'<action type="Call_API" tool="{tool}">'
        f"<args>{args_json}</args></action>"
    )


def _api_action_only(tool: str, args: dict[str, Any]) -> str:
    """Build an action-only Call_API string (missing <analysis>)."""
    args_json = json.dumps(args, ensure_ascii=False)
    return f'<action type="Call_API" tool="{tool}"><args>{args_json}</args></action>'


# ---------------------------------------------------------------------------
# is_action_only parser function
# ---------------------------------------------------------------------------


class TestIsActionOnly:
    """Tests for the ``is_action_only()`` parser helper."""

    def test_action_only_call_api(self) -> None:
        raw = (
            '<action type="Call_API" tool="verify_identity">'
            '<args>{"id_number":"110101199001011234"}</args></action>'
        )
        ok, action = is_action_only(raw)
        assert ok is True
        assert action is not None
        assert action.action_type == "Call_API"
        assert action.tool_name == "verify_identity"
        assert action.tool_args == {"id_number": "110101199001011234"}

    def test_action_only_finish(self) -> None:
        raw = '<action type="Finish">业务办理完毕</action>'
        ok, action = is_action_only(raw)
        assert ok is True
        assert action is not None
        assert action.action_type == "Finish"

    def test_not_action_only_has_analysis(self) -> None:
        raw = '<analysis>x</analysis><action type="Finish">done</action>'
        ok, action = is_action_only(raw)
        assert ok is False
        assert action is None

    def test_not_action_only_stray_text(self) -> None:
        raw = 'some stray text<action type="Finish">done</action>'
        ok, _action = is_action_only(raw)
        assert ok is False

    def test_not_action_only_multiple_actions(self) -> None:
        raw = '<action type="Ask_User">q1</action><action type="Finish">done</action>'
        ok, _action = is_action_only(raw)
        assert ok is False

    def test_not_action_only_empty(self) -> None:
        ok, _action = is_action_only("")
        assert ok is False

    def test_not_action_only_malformed_action(self) -> None:
        raw = '<action type="BadType">x</action>'
        ok, _action = is_action_only(raw)
        assert ok is False

    def test_action_only_call_api_with_message(self) -> None:
        raw = (
            '<action type="Call_API" tool="verify_identity">'
            '<args>{"id_number":"110101199001011234"}</args>'
            "<message>正在验证身份</message>"
            "</action>"
        )
        ok, action = is_action_only(raw)
        assert ok is True
        assert action is not None
        assert action.body == "正在验证身份"


# ---------------------------------------------------------------------------
# VAL-625-001: Action-only envelope repair
# ---------------------------------------------------------------------------


class TestActionOnlyEnvelopeRepair:
    """VAL-625-001: single <action> without <analysis> gets repaired."""

    def test_action_only_call_api_repaired(self) -> None:
        """Action-only Call_API gets repaired and continues same sandbox.

        The orchestrator should:
        1. Detect the action-only envelope.
        2. Call repair LLM (agent teacher) for <analysis>.
        3. Accept repaired output if action matches.
        4. Continue without rebuilding sandbox.
        5. parse_retry_count == 0 (no full-task retry).
        """
        task = _make_task("account_balance_query", "DC-01")
        id_num = task.hidden_truth.user_profile["id_number"]
        # Agent: action-only first, then repair response, then finish
        agent = StubTeacher(
            [
                # Call 1: action-only (triggers repair)
                _api_action_only("query_account_info", {"id_number": id_num}),
                # Call 2: repair LLM returns full envelope with same action
                _api_call("query_account_info", {"id_number": id_num}, analysis="查询余额"),
                # Call 3: finish after tool result
                '<analysis>done</analysis><action type="Finish">已为您查询完毕。</action>',
            ]
        )
        user = StubTeacher([])

        outcome = synthesize_trajectory(
            task=task,
            sandbox_builder=_make_builder(task),
            agent_teacher=agent,
            user_teacher=user,
            config=SynthesisConfig(
                parse_max_retries=0,
                turn_parse_max_retries=2,
                mode=SynthesisMode.OFFLINE_TEST,
            ),
        )

        assert outcome.status == "ok", f"expected ok, got {outcome.status}: {outcome.error}"
        assert outcome.parse_retry_count == 0, (
            "action-only repair should not consume full-task retries"
        )
        assert outcome.trajectory is not None
        meta = outcome.trajectory.synthesis_metadata
        assert meta is not None
        assert meta.turn_repair_attempt_count >= 1
        assert meta.turn_repair_success_count >= 1

    def test_action_only_finish_repaired(self) -> None:
        """Action-only Finish gets repaired — single LLM call for repair."""
        task = _make_task()
        agent = StubTeacher(
            [
                '<action type="Finish">业务办理完毕</action>',
                '<analysis>任务完成</analysis><action type="Finish">业务办理完毕</action>',
            ]
        )
        user = StubTeacher([])

        outcome = synthesize_trajectory(
            task=task,
            sandbox_builder=_make_builder(task),
            agent_teacher=agent,
            user_teacher=user,
            config=SynthesisConfig(
                parse_max_retries=0,
                turn_parse_max_retries=2,
                mode=SynthesisMode.OFFLINE_TEST,
            ),
        )

        assert outcome.status == "ok"
        assert outcome.parse_retry_count == 0
        assert outcome.trajectory is not None
        traj = outcome.trajectory
        assert traj.synthesis_metadata is not None
        assert traj.synthesis_metadata.turn_repair_success_count >= 1


# ---------------------------------------------------------------------------
# VAL-625-002: Current-turn retry — parse failure retries same turn
# ---------------------------------------------------------------------------


class TestCurrentTurnRetry:
    """VAL-625-002: non-action-only parse failure retries same turn
    without rebuilding sandbox.
    """

    def test_malformed_then_valid_same_sandbox(self) -> None:
        """Malformed output → current-turn retry → valid → same sandbox."""
        task = _make_task()
        # Track sandbox builder calls
        builder_calls = 0
        orig_builder = _make_builder(task)

        def counting_builder() -> SandboxBuildResult:
            nonlocal builder_calls
            builder_calls += 1
            return orig_builder()

        agent = StubTeacher(
            [
                "NOT VALID AT ALL",  # malformed, not action-only
                '<analysis>ok</analysis><action type="Finish">完成</action>',  # valid on retry
            ]
        )
        user = StubTeacher([])

        outcome = synthesize_trajectory(
            task=task,
            sandbox_builder=counting_builder,
            agent_teacher=agent,
            user_teacher=user,
            config=SynthesisConfig(
                parse_max_retries=0,
                turn_parse_max_retries=2,
                mode=SynthesisMode.OFFLINE_TEST,
            ),
        )

        assert outcome.status == "ok"
        assert builder_calls == 1, "sandbox should NOT be rebuilt for current-turn retry"
        assert outcome.trajectory is not None
        assert outcome.trajectory.synthesis_metadata is not None
        assert outcome.trajectory.synthesis_metadata.turn_retry_count >= 1

    def test_turn_retry_with_existing_tool_turns_preserved(self) -> None:
        """Current-turn retry keeps previously successful tool observations."""
        task = _make_task()
        id_num = task.hidden_truth.user_profile["id_number"]
        agent = StubTeacher(
            [
                # First turn: valid Call_API
                _api_call("query_account_info", {"id_number": id_num}, analysis="verify"),
                # Second turn: malformed (not action-only, has stray text)
                'some text<action type="Finish">done</action>more text',
                # Third turn (retry): valid
                '<analysis>done</analysis><action type="Finish">完成</action>',
            ]
        )
        user = StubTeacher([])

        outcome = synthesize_trajectory(
            task=task,
            sandbox_builder=_make_builder(task),
            agent_teacher=agent,
            user_teacher=user,
            config=SynthesisConfig(
                parse_max_retries=0,
                turn_parse_max_retries=2,
                mode=SynthesisMode.OFFLINE_TEST,
            ),
        )

        assert outcome.status == "ok"
        assert outcome.trajectory is not None
        # Should have: user, assistant (Call_API), tool, assistant (retry Finish)
        roles = [t.role for t in outcome.trajectory.turns]
        assert "tool" in roles, "tool turn from first successful Call_API should be preserved"


# ---------------------------------------------------------------------------
# VAL-625-003: Duplicate write guard
# ---------------------------------------------------------------------------


class TestDuplicateWriteGuard:
    """VAL-625-003: second identical submit_* does NOT execute sandbox."""

    def test_duplicate_submit_blocked(self) -> None:
        """Second identical submit_rent_withdrawal does NOT reach sandbox.execute()."""
        task = _make_task("withdrawal_for_rent", "DC-02")
        id_num = task.hidden_truth.user_profile["id_number"]

        submit_args = {
            "id_number": id_num,
            "amount": 5000,
        }

        agent = StubTeacher(
            [
                # Turn 1: verify_identity
                _api_call("verify_identity", {"id_number": id_num}, analysis="验证身份"),
                # Turn 2: check_eligibility (precondition for submit)
                _api_call(
                    "check_eligibility",
                    {"id_number": id_num, "withdraw_reason": "rent"},
                    analysis="检查资格",
                ),
                # Turn 3: Submit (after preconditions met)
                _api_call("submit_rent_withdrawal", submit_args, analysis="提交"),
                # Turn 4: Duplicate submit (blocked by guard, triggers semantic retry)
                _api_call("submit_rent_withdrawal", submit_args, analysis="再提交一次"),
                # Turn 5: Finish after semantic feedback
                '<analysis>已完成</analysis><action type="Finish">申请已提交</action>',
            ]
        )
        user = StubTeacher([])

        # Spy on sandbox.execute to count calls for submit_rent_withdrawal
        bundle = TaskTypeRegistry.get(task.task_type)
        sandbox = Sandbox(
            task_id=task.task_id,
            db_init_state=task.db_init_state,
            policy_card=bundle.policy_card,
            api_specs=bundle.api_specs,
            tool_handlers=bundle.tool_handlers,
            policy_params=task.policy_params,
        )
        original_execute = sandbox.execute
        execute_log: list[tuple[str, dict[str, Any]]] = []

        def spying_execute(tool_name: str, args: dict[str, Any]) -> Any:
            execute_log.append((tool_name, args))
            return original_execute(tool_name, args)

        sandbox.execute = spying_execute  # type: ignore[method-assign]

        def builder_with_spy():
            return SandboxBuildResult(
                sandbox=sandbox,
                api_specs=bundle.api_specs,
                policy_card=bundle.policy_card,
            )

        outcome = synthesize_trajectory(
            task=task,
            sandbox_builder=builder_with_spy,
            agent_teacher=agent,
            user_teacher=user,
            config=SynthesisConfig(
                parse_max_retries=0,
                turn_parse_max_retries=2,
                semantic_max_retries=2,
                mode=SynthesisMode.OFFLINE_TEST,
            ),
        )

        assert outcome.status == "ok", f"expected ok, got {outcome.status}: {outcome.error}"
        # Count how many times submit_rent_withdrawal was actually executed
        submit_calls = [name for name, _ in execute_log if name == "submit_rent_withdrawal"]
        assert len(submit_calls) == 1, (
            f"submit_rent_withdrawal should be executed exactly once, got {len(submit_calls)}"
        )
        assert outcome.trajectory is not None
        assert outcome.trajectory.synthesis_metadata is not None
        assert outcome.trajectory.synthesis_metadata.semantic_retry_count >= 1


# ---------------------------------------------------------------------------
# VAL-625-004: Post-submit guard
# ---------------------------------------------------------------------------


class TestPostSubmitGuard:
    """VAL-625-004: after successful submit, Ask_User for identity
    triggers semantic retry.
    """

    def test_post_submit_ask_identity_triggers_semantic_retry(self) -> None:
        """After successful submit, Ask_User for identity does NOT call user teacher."""
        task = _make_task("withdrawal_for_rent", "DC-02")
        id_num = task.hidden_truth.user_profile["id_number"]

        submit_args = {
            "id_number": id_num,
            "amount": 5000,
        }

        agent = StubTeacher(
            [
                # Turn 1: verify identity
                _api_call("verify_identity", {"id_number": id_num}, analysis="验证身份"),
                # Turn 2: check_eligibility
                _api_call(
                    "check_eligibility",
                    {"id_number": id_num, "withdraw_reason": "rent"},
                    analysis="检查资格",
                ),
                # Turn 3: submit
                _api_call("submit_rent_withdrawal", submit_args, analysis="提交"),
                # Turn 4: Ask for identity (post-submit regression — triggers guard)
                (
                    '<analysis>再确认</analysis><action type="Ask_User">'
                    "请问您的身份证号是多少？</action>"
                ),
                # Turn 5: Finish after semantic feedback
                '<analysis>已完成</analysis><action type="Finish">申请已提交</action>',
            ]
        )
        user = StubTeacher([])

        outcome = synthesize_trajectory(
            task=task,
            sandbox_builder=_make_builder(task),
            agent_teacher=agent,
            user_teacher=user,
            config=SynthesisConfig(
                parse_max_retries=0,
                turn_parse_max_retries=2,
                semantic_max_retries=2,
                mode=SynthesisMode.OFFLINE_TEST,
            ),
        )

        assert outcome.status == "ok", f"expected ok, got {outcome.status}: {outcome.error}"
        # User teacher should NOT have been called for the post-submit Ask_User
        assert len(user.calls) == 0, (
            "user teacher should NOT be called when post-submit Ask_User for identity is blocked"
        )
        assert outcome.trajectory is not None
        assert outcome.trajectory.synthesis_metadata is not None
        assert outcome.trajectory.synthesis_metadata.semantic_retry_count >= 1


# ---------------------------------------------------------------------------
# VAL-625-005: semantic_failed status in SynthesisOutcome
# ---------------------------------------------------------------------------


class TestSemanticFailedStatus:
    """VAL-625-005: semantic_failed status exists in SynthesisOutcome."""

    def test_semantic_failed_outcome_returned(self) -> None:
        """When semantic retry budget is exhausted, outcome is semantic_failed."""
        task = _make_task("withdrawal_for_rent", "DC-02")
        id_num = task.hidden_truth.user_profile["id_number"]

        submit_args = {
            "id_number": id_num,
            "amount": 5000,
        }

        # Agent keeps duplicating submit — exhausts semantic budget.
        agent = StubTeacher(
            [
                # verify + check_eligibility + submit
                _api_call("verify_identity", {"id_number": id_num}, analysis="验证"),
                _api_call(
                    "check_eligibility",
                    {"id_number": id_num, "withdraw_reason": "rent"},
                    analysis="检查资格",
                ),
                _api_call("submit_rent_withdrawal", submit_args, analysis="提交"),
                # Duplicate submit (1st semantic retry)
                _api_call("submit_rent_withdrawal", submit_args, analysis="再提交"),
                # Duplicate submit (2nd — exhausts budget with semantic_max_retries=1)
                _api_call("submit_rent_withdrawal", submit_args, analysis="又提交"),
            ]
        )
        user = StubTeacher([])

        outcome = synthesize_trajectory(
            task=task,
            sandbox_builder=_make_builder(task),
            agent_teacher=agent,
            user_teacher=user,
            config=SynthesisConfig(
                parse_max_retries=0,
                turn_parse_max_retries=2,
                semantic_max_retries=1,
                mode=SynthesisMode.OFFLINE_TEST,
            ),
        )

        assert outcome.status == "semantic_failed"
        assert outcome.trajectory is None
        assert outcome.error_category == "semantic_failed"


# ---------------------------------------------------------------------------
# VAL-625-006: semantic_failed in _write_diagnose_record
# ---------------------------------------------------------------------------


class TestSemanticFailedDiagnose:
    """VAL-625-006: semantic_failed mapped in _write_diagnose_record()."""

    def test_diagnose_failure_stage_semantic(self, tmp_path: Path) -> None:
        """Diagnose record for semantic_failed has failure_stage='semantic'."""
        dg = tmp_path / "diagnose.jsonl"
        outcome = SynthesisOutcome(
            task_id="test-001",
            status="semantic_failed",
            error="semantic guard: retry budget exhausted",
            error_category="semantic_failed",
        )

        _write_diagnose_record(dg, outcome, checkpoint_key="ck-1")

        lines = dg.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 1
        record = json.loads(lines[0])
        assert record["failure_stage"] == "semantic"
        assert record["status"] == "semantic_failed"


# ---------------------------------------------------------------------------
# VAL-625-007: semantic_failed counted in BatchReport
# ---------------------------------------------------------------------------


class TestSemanticFailedBatchReport:
    """VAL-625-007: semantic_failed counted in BatchReport."""

    def test_semantic_fail_count_in_batch_report(self) -> None:
        """BatchReport.semantic_fail_count counts semantic_failed outcomes."""
        outcomes = [
            SynthesisOutcome(task_id="t1", status="ok"),
            SynthesisOutcome(task_id="t2", status="semantic_failed"),
            SynthesisOutcome(task_id="t3", status="semantic_failed"),
            SynthesisOutcome(task_id="t4", status="parse_failed"),
        ]
        report = _build_batch_report(
            outcomes,
            audit_log=[],
            total_tasks=4,
            skipped_count=0,
            retried_count=0,
        )
        assert report.semantic_fail_count == 2
        assert report.parse_fail_count == 1

    def test_semantic_fail_count_in_to_dict(self) -> None:
        """semantic_fail_count appears in BatchReport.to_dict()."""
        report = BatchReport(total_tasks=10, semantic_fail_count=3)
        d = report.to_dict()
        assert "semantic_fail_count" in d
        assert d["semantic_fail_count"] == 3


# ---------------------------------------------------------------------------
# VAL-625-008: SynthesisMetadata has all new typed fields
# ---------------------------------------------------------------------------


class TestSynthesisMetadataNewFields:
    """VAL-625-008: SynthesisMetadata includes all new typed fields."""

    def test_all_new_fields_exist(self) -> None:
        """SynthesisMetadata.model_fields contains all six new fields."""
        expected_fields = {
            "turn_repair_attempt_count",
            "turn_repair_success_count",
            "turn_retry_count",
            "semantic_retry_count",
            "full_task_retry_count",
        }
        actual_fields = set(SynthesisMetadata.model_fields.keys())
        for f in expected_fields:
            assert f in actual_fields, f"SynthesisMetadata missing field: {f}"

    def test_new_fields_default_to_zero(self) -> None:
        """New fields default to 0."""
        meta = SynthesisMetadata(
            teacher_agent_model="m1",
            teacher_user_model="m2",
            teacher_agent_prompt_version="v1",
            teacher_user_prompt_version="v1",
            synthesis_timestamp="2026-01-01T00:00:00Z",
        )
        assert meta.turn_repair_attempt_count == 0
        assert meta.turn_repair_success_count == 0
        assert meta.turn_retry_count == 0
        assert meta.semantic_retry_count == 0
        assert meta.full_task_retry_count == 0


# ---------------------------------------------------------------------------
# VAL-625-009: Full cascade fallback
# ---------------------------------------------------------------------------


class TestCascadeFallback:
    """VAL-625-009: action-only repair fails → turn retries exhaust
    → full-task retry with fresh sandbox.
    """

    def test_cascade_fallback_rebuilds_sandbox(self) -> None:
        """When all turn-level retries fail, sandbox is rebuilt for full-task retry."""
        task = _make_task()
        builder_calls = 0
        orig_builder = _make_builder(task)

        def counting_builder() -> SandboxBuildResult:
            nonlocal builder_calls
            builder_calls += 1
            return orig_builder()

        # Agent always emits malformed output that is NOT action-only,
        # so action-only repair won't help. Turn retries will exhaust,
        # then full-task retry will rebuild sandbox.
        agent = StubTeacher(
            [
                "NOT VALID AT ALL",  # attempt 1, turn retry 1
                "STILL NOT VALID",  # attempt 1, turn retry 2
                "ALSO BAD",  # attempt 1, turn retry 3 (exhausted if max=2)
                (
                    '<analysis>ok</analysis><action type="Finish">完成</action>'
                ),  # attempt 2 (full retry)
            ]
        )
        user = StubTeacher([])

        outcome = synthesize_trajectory(
            task=task,
            sandbox_builder=counting_builder,
            agent_teacher=agent,
            user_teacher=user,
            config=SynthesisConfig(
                parse_max_retries=1,
                turn_parse_max_retries=2,
                mode=SynthesisMode.OFFLINE_TEST,
            ),
        )

        assert outcome.status == "ok", f"expected ok, got {outcome.status}: {outcome.error}"
        assert builder_calls >= 2, (
            "sandbox should be rebuilt at least twice "
            f"(once per full-task attempt), got {builder_calls}"
        )
        assert outcome.parse_retry_count >= 1
        assert outcome.trajectory is not None
        assert outcome.trajectory.synthesis_metadata is not None
        assert outcome.trajectory.synthesis_metadata.full_task_retry_count >= 1


# ---------------------------------------------------------------------------
# VAL-625-010: SynthesisMetadata.status Literal includes semantic_failed
# ---------------------------------------------------------------------------


class TestSynthesisMetadataStatusLiteral:
    """VAL-625-010: SynthesisMetadata.status Literal includes semantic_failed."""

    def test_status_literal_includes_semantic_failed(self) -> None:
        """SynthesisMetadata.status field accepts 'semantic_failed'."""
        meta = SynthesisMetadata(
            teacher_agent_model="m1",
            teacher_user_model="m2",
            teacher_agent_prompt_version="v1",
            teacher_user_prompt_version="v1",
            synthesis_timestamp="2026-01-01T00:00:00Z",
            status="semantic_failed",
        )
        assert meta.status == "semantic_failed"

    def test_status_literal_still_accepts_ok(self) -> None:
        """SynthesisMetadata.status still accepts 'ok'."""
        meta = SynthesisMetadata(
            teacher_agent_model="m1",
            teacher_user_model="m2",
            teacher_agent_prompt_version="v1",
            teacher_user_prompt_version="v1",
            synthesis_timestamp="2026-01-01T00:00:00Z",
            status="ok",
        )
        assert meta.status == "ok"


# ---------------------------------------------------------------------------
# Regression: existing tests should still pass
# ---------------------------------------------------------------------------


class TestRegressionGuard:
    """Ensure PR-6.2.5 changes don't break existing orchestrator behavior."""

    def test_parse_error_drops_after_retries_still_works(self) -> None:
        """Original parse_failed flow still works."""
        task = _make_task()
        bad_outputs = ["NOT VALID THINK ACTION FORMAT"] * 20
        agent = StubTeacher(bad_outputs)
        user = StubTeacher([])

        outcome = synthesize_trajectory(
            task=task,
            sandbox_builder=_make_builder(task),
            agent_teacher=agent,
            user_teacher=user,
            config=SynthesisConfig(
                parse_max_retries=2,
                turn_parse_max_retries=2,
                mode=SynthesisMode.OFFLINE_TEST,
            ),
        )
        assert outcome.status == "parse_failed"
        assert outcome.trajectory is None

    def test_happy_path_finish_still_works(self) -> None:
        """Original happy path still works."""
        task = _make_task()
        agent = StubTeacher(
            [
                (
                    "<analysis>need more info</analysis>"
                    '<action type="Ask_User">请问您的身份证号？</action>'
                ),
                ('<analysis>ok finish</analysis><action type="Finish">已为您查询完毕。</action>'),
            ]
        )
        user = StubTeacher(["我的身份证号是 110101199001011234"])

        outcome = synthesize_trajectory(
            task=task,
            sandbox_builder=_make_builder(task),
            agent_teacher=agent,
            user_teacher=user,
            config=SynthesisConfig(mode=SynthesisMode.OFFLINE_TEST),
        )
        assert outcome.status == "ok"
        assert outcome.trajectory is not None

    def test_write_tools_constant(self) -> None:
        """_WRITE_TOOLS contains the expected submit_* tools."""
        assert "submit_rent_withdrawal" in _WRITE_TOOLS
        assert "submit_purchase_withdrawal" in _WRITE_TOOLS
        assert "submit_prepayment_request" in _WRITE_TOOLS
