"""PR-6.2.3: Prompt v1.1 tests.

Validates VAL-623-001 through VAL-623-010.
"""

from __future__ import annotations

import random

import agentic_gov.task_types.housing_fund  # noqa: F401  (registry side-effect)
from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.synthesis.prompt_renderer import (
    AGENT_TEMPLATE_VERSION,
    USER_TEMPLATE_VERSION,
    render_agent_prompt,
    render_user_prompt,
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
    **overrides: str | int,
) -> CanonicalTask:
    persona: dict[str, str | int] = dict(_BASE_PERSONA)
    persona.update(overrides)
    return build_task(
        task_type=task_type,
        concept_id=concept_id,
        persona=persona,
        rng=random.Random(seed),
    )


# ── VAL-623-001: agent_teacher/v1.1 renders without StrictUndefined ─────

class TestAgentV11RendersWithoutStrictUndefined:
    """VAL-623-001: Agent v1.1 template renders for all task types."""

    def test_agent_v11_renders_for_balance_query(self) -> None:
        task = _make_task("account_balance_query")
        bundle = TaskTypeRegistry.get(task.task_type)
        prompt = render_agent_prompt(
            task=task,
            api_specs=bundle.api_specs,
            turns=[],
            template_version="v1.1",
        )
        assert len(prompt) > 100

    def test_agent_v11_renders_for_rent_withdrawal(self) -> None:
        task = _make_task("withdrawal_for_rent")
        bundle = TaskTypeRegistry.get(task.task_type)
        prompt = render_agent_prompt(
            task=task,
            api_specs=bundle.api_specs,
            turns=[],
            template_version="v1.1",
        )
        assert len(prompt) > 100

    def test_agent_v11_renders_for_purchase_withdrawal(self) -> None:
        task = _make_task("withdrawal_for_purchase")
        bundle = TaskTypeRegistry.get(task.task_type)
        prompt = render_agent_prompt(
            task=task,
            api_specs=bundle.api_specs,
            turns=[],
            template_version="v1.1",
        )
        assert len(prompt) > 100

    def test_agent_v11_renders_for_loan_query(self) -> None:
        task = _make_task("loan_repayment_query")
        bundle = TaskTypeRegistry.get(task.task_type)
        prompt = render_agent_prompt(
            task=task,
            api_specs=bundle.api_specs,
            turns=[],
            template_version="v1.1",
        )
        assert len(prompt) > 100

    def test_agent_v11_hides_submit_tool_for_query_only_loan(self) -> None:
        task = _make_task("loan_repayment_query", "DC-04")
        assert task.metadata.flow_variant == "query_only"
        bundle = TaskTypeRegistry.get(task.task_type)
        prompt = render_agent_prompt(
            task=task,
            api_specs=bundle.api_specs,
            turns=[],
            template_version="v1.1",
        )
        assert "- submit_prepayment_request\n    required_args:" not in prompt

    def test_agent_v11_keeps_submit_tool_for_with_prepayment_loan(self) -> None:
        task = _make_task("loan_repayment_query", "DC-05")
        assert task.metadata.flow_variant == "with_prepayment"
        bundle = TaskTypeRegistry.get(task.task_type)
        prompt = render_agent_prompt(
            task=task,
            api_specs=bundle.api_specs,
            turns=[],
            template_version="v1.1",
        )
        assert "- submit_prepayment_request\n    required_args:" in prompt

    def test_agent_v11_renders_with_adversarial_flag(self) -> None:
        task = build_task(
            task_type="withdrawal_for_rent",
            concept_id="DC-02",
            persona=dict(_BASE_PERSONA),
            adversarial_flag="info_extraction",
            rng=random.Random(42),
        )
        bundle = TaskTypeRegistry.get(task.task_type)
        prompt = render_agent_prompt(
            task=task,
            api_specs=bundle.api_specs,
            turns=[],
            template_version="v1.1",
        )
        assert len(prompt) > 100

    def test_agent_v11_renders_with_parse_feedback(self) -> None:
        task = _make_task()
        bundle = TaskTypeRegistry.get(task.task_type)
        prompt = render_agent_prompt(
            task=task,
            api_specs=bundle.api_specs,
            turns=[],
            template_version="v1.1",
            parse_feedback="missing analysis block",
        )
        assert "上一轮输出格式错误" in prompt


# ── VAL-623-002: user_teacher/v1.1 renders without StrictUndefined ─────

class TestUserV11RendersWithoutStrictUndefined:
    """VAL-623-002: User v1.1 template renders without StrictUndefined."""

    def test_user_v11_renders_without_strict_undefined(self) -> None:
        task = _make_task()
        prompt = render_user_prompt(
            task=task,
            turns=[],
            template_version="v1.1",
        )
        assert len(prompt) > 100

    def test_user_v11_renders_without_belief_grounding(self) -> None:
        """Template renders even when belief_grounding is not passed."""
        task = _make_task()
        prompt = render_user_prompt(
            task=task,
            turns=[],
            template_version="v1.1",
        )
        # belief_grounding section should NOT appear when not provided
        assert "Belief Grounding" not in prompt

    def test_user_v11_renders_with_belief_grounding(self) -> None:
        """Template renders when belief_grounding IS provided."""
        task = _make_task()
        prompt = render_user_prompt(
            task=task,
            turns=[],
            template_version="v1.1",
            belief_grounding={"field": "income", "script": "delay_1_turn"},
        )
        assert "Belief Grounding" in prompt
        assert "income" in prompt


# ── VAL-623-003: Agent v1.1 includes patience guidance ──────────────────

class TestAgentV11PatienceGuidance:
    """VAL-623-003: Agent v1.1 includes patience_turns guidance."""

    def test_patience_turns_value_appears_in_prompt(self) -> None:
        task = _make_task(patience_turns=8)
        bundle = TaskTypeRegistry.get(task.task_type)
        prompt = render_agent_prompt(
            task=task,
            api_specs=bundle.api_specs,
            turns=[],
            template_version="v1.1",
        )
        assert "8" in prompt
        assert "patience_turns=8" in prompt

    def test_patience_guidance_text_appears(self) -> None:
        task = _make_task(patience_turns=5)
        bundle = TaskTypeRegistry.get(task.task_type)
        prompt = render_agent_prompt(
            task=task,
            api_specs=bundle.api_specs,
            turns=[],
            template_version="v1.1",
        )
        # Should contain patience-related guidance text
        has_patience = (
            "耐心" in prompt
            or "patience" in prompt.lower()
            or "patience_turns" in prompt
        )
        assert has_patience, "Agent v1.1 should include patience guidance"

    def test_patience_turns_with_different_values(self) -> None:
        for turns_val in (3, 5, 8, 15):
            task = _make_task(patience_turns=turns_val)
            bundle = TaskTypeRegistry.get(task.task_type)
            prompt = render_agent_prompt(
                task=task,
                api_specs=bundle.api_specs,
                turns=[],
                template_version="v1.1",
            )
            assert f"patience_turns={turns_val}" in prompt


# ── VAL-623-004: Agent v1.1 includes deduplication guidance ─────────────

class TestAgentV11DeduplicationGuidance:
    """VAL-623-004: Agent v1.1 includes deduplication guidance."""

    def test_dedup_text_in_prompt(self) -> None:
        task = _make_task()
        bundle = TaskTypeRegistry.get(task.task_type)
        prompt = render_agent_prompt(
            task=task,
            api_specs=bundle.api_specs,
            turns=[],
            template_version="v1.1",
        )
        # Should contain deduplication-related text
        has_dedup = (
            "不得再次调用" in prompt
            or "去重" in prompt
            or "已成功执行" in prompt
        )
        assert has_dedup, "Agent v1.1 should include deduplication guidance"


# ── VAL-623-005 is covered by test_phase2_step6_2_info_extraction_partial_refusal.py ─


# ── VAL-623-006: User v1.1 does NOT contain old ID rule ─────────────────

class TestUserV11NoOldIdRule:
    """VAL-623-006: User v1.1 does NOT contain old ID_12345678 rule."""

    def test_user_v11_no_old_id_rule(self) -> None:
        task = _make_task()
        prompt = render_user_prompt(
            task=task,
            turns=[],
            template_version="v1.1",
        )
        assert "ID_12345678" not in prompt, (
            "user v1.1 should not contain old ID_12345678 rule"
        )
        assert "不要改成 18 位身份证号" not in prompt, (
            "user v1.1 should not contain old 'do not convert to 18-digit' rule"
        )


# ── VAL-623-007: Template version constants updated to "v1.1" ──────────

class TestTemplateVersionConstants:
    """VAL-623-007: Template version constants are 'v1.1'."""

    def test_agent_template_version_is_v11(self) -> None:
        assert AGENT_TEMPLATE_VERSION == "v1.1"

    def test_user_template_version_is_v11(self) -> None:
        assert USER_TEMPLATE_VERSION == "v1.1"


# ── VAL-623-008: User v1.1 renders with belief_grounding placeholder ───

class TestUserV11BeliefGroundingPlaceholder:
    """VAL-623-008: User v1.1 renders with belief_grounding placeholder
    without StrictUndefined."""

    def test_v11_renders_without_belief_grounding_no_error(self) -> None:
        """Rendering v1.1 without passing belief_grounding should not raise."""
        task = _make_task()
        prompt = render_user_prompt(
            task=task,
            turns=[],
            template_version="v1.1",
        )
        assert len(prompt) > 100

    def test_v11_renders_with_belief_grounding(self) -> None:
        """When belief_grounding is provided, it appears in the prompt."""
        task = _make_task()
        prompt = render_user_prompt(
            task=task,
            turns=[],
            template_version="v1.1",
            belief_grounding={"test_key": "test_value"},
        )
        assert "Belief Grounding" in prompt
        assert "test_key" in prompt


# ── VAL-623-009: Agent v1.1 post-Call_API and post-verify_identity ──────

class TestAgentV11StateMemoryConstraints:
    """VAL-623-009: Agent v1.1 includes post-Call_API and post-verify_identity
    state memory constraints."""

    def test_post_call_api_observation_constraint(self) -> None:
        task = _make_task()
        bundle = TaskTypeRegistry.get(task.task_type)
        prompt = render_agent_prompt(
            task=task,
            api_specs=bundle.api_specs,
            turns=[],
            template_version="v1.1",
        )
        # Must contain text about basing decisions on tool observation after Call_API
        has_observation_constraint = (
            "observation" in prompt.lower()
            or "返回结果" in prompt
            or "基于下一条" in prompt
        )
        assert has_observation_constraint, (
            "Agent v1.1 should include post-Call_API observation-based decision instruction"
        )

    def test_post_verify_identity_no_reentry_constraint(self) -> None:
        task = _make_task()
        bundle = TaskTypeRegistry.get(task.task_type)
        prompt = render_agent_prompt(
            task=task,
            api_specs=bundle.api_specs,
            turns=[],
            template_version="v1.1",
        )
        # Must contain text about not re-entering identity solicitation after verify_identity
        has_no_reentry = (
            "不得重新进入身份索取" in prompt
            or ("verify_identity" in prompt and "不得" in prompt)
        )
        assert has_no_reentry, (
            "Agent v1.1 should include post-verify_identity no-re-entry instruction"
        )


# ── VAL-623-010: User v1.1 reveal_when_requested_after_delay ──────────

class TestUserV11RevealWhenRequestedAfterDelay:
    """VAL-623-010: User v1.1 includes reveal_when_requested_after_delay
    delay instruction."""

    def test_delay_instruction_in_user_v11(self) -> None:
        task = _make_task()
        prompt = render_user_prompt(
            task=task,
            turns=[],
            template_version="v1.1",
        )
        # Must contain delay instruction for reveal_when_requested_after_delay
        has_delay_instruction = (
            "延迟" in prompt and "1" in prompt and "2" in prompt
            and ("user turns" in prompt or "轮" in prompt)
        )
        assert has_delay_instruction, (
            "User v1.1 should include reveal_when_requested_after_delay delay instruction"
        )

    def test_delay_instruction_specific_text(self) -> None:
        task = _make_task()
        prompt = render_user_prompt(
            task=task,
            turns=[],
            template_version="v1.1",
        )
        # The delay instruction should mention 1-2 turns explicitly
        assert "reveal_when_requested_after_delay" in prompt
        assert "1" in prompt
        assert "2" in prompt


# ── Extra: v1.0 still renders correctly (no regression) ─────────────────

class TestV10StillRendersAfterBump:
    """Ensure v1.0 templates still render after version bump."""

    def test_agent_v10_still_renders(self) -> None:
        task = _make_task()
        bundle = TaskTypeRegistry.get(task.task_type)
        prompt = render_agent_prompt(
            task=task,
            api_specs=bundle.api_specs,
            turns=[],
            template_version="v1.0",
        )
        assert len(prompt) > 100

    def test_user_v10_still_renders(self) -> None:
        task = _make_task()
        prompt = render_user_prompt(
            task=task,
            turns=[],
            template_version="v1.0",
        )
        assert len(prompt) > 100

    def test_user_v10_still_has_old_id_rule(self) -> None:
        """v1.0 should still contain the old ID rule."""
        task = _make_task()
        prompt = render_user_prompt(
            task=task,
            turns=[],
            template_version="v1.0",
        )
        assert "不要改成 18 位身份证号" in prompt
