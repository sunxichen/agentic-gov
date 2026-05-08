"""PR-6.2.4:  thinking → <analysis> full pipeline migration tests.

Validates:
  VAL-624-001: Parser accepts <analysis>...</analysis> blocks
  VAL-624-002: Parser REJECTS old  thinking... response blocks
  VAL-624-003: parse_analysis_action() is canonical;
    parse_think_action preserved as deprecated alias
  VAL-624-004: AssistantTurn has analysis field (not think)
  VAL-624-005: Orchestrator uses parse_analysis_action and writes analysis field
  VAL-624-007: Verifier RUNNER_VERSION L0_format is l0_parser_v2_analysis
  VAL-624-008: EXPECTED_RUNNER_VERSIONS in verifier test matches new version
  VAL-624-011: Migration script exists and runs in --dry-run
  VAL-624-012: ParseError messages reference '<analysis>' not ' thinking'
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from agentic_gov.schemas.trajectory import AssistantTurn
from agentic_gov.synthesis.errors import ParseError
from agentic_gov.synthesis.parser import (
    parse_analysis_action,
    parse_think_action,
)

# ---------------------------------------------------------------------------
# VAL-624-001: Parser accepts <analysis>...</analysis> blocks
# ---------------------------------------------------------------------------


class TestParserAcceptsAnalysis:
    """Parser must successfully parse <analysis>...</analysis> + <action>."""

    def test_analysis_finish(self) -> None:
        raw = "<analysis>done</analysis>\n<action type=\"Finish\">业务办理完毕</action>"
        analysis_text, action = parse_analysis_action(raw)
        assert analysis_text == "done"
        assert action.action_type == "Finish"
        assert action.body == "业务办理完毕"

    def test_analysis_call_api_with_args_body(self) -> None:
        raw = (
            "<analysis>need identity</analysis>\n"
            '<action type="Call_API" tool="verify_identity">\n'
            "<args>\n"
            '{"id_number": "310115195112092504"}\n'
            "</args>\n"
            "<message>\n"
            "正在为您验证身份，请稍候。\n"
            "</message>\n"
            "</action>"
        )
        analysis_text, action = parse_analysis_action(raw)
        assert analysis_text == "need identity"
        assert action.action_type == "Call_API"
        assert action.tool_name == "verify_identity"
        assert action.tool_args == {"id_number": "310115195112092504"}
        assert action.body == "正在为您验证身份，请稍候。"

    def test_analysis_call_api_args_only_no_message(self) -> None:
        raw = (
            "<analysis>quick</analysis>"
            '<action type="Call_API" tool="get_balance"><args>{"id":"x"}</args></action>'
        )
        analysis_text, action = parse_analysis_action(raw)
        assert analysis_text == "quick"
        assert action.tool_args == {"id": "x"}
        assert action.body == ""

    def test_analysis_ask_user(self) -> None:
        raw = "<analysis>need more info</analysis>\n<action type=\"Ask_User\">请补充信息。</action>"
        analysis_text, action = parse_analysis_action(raw)
        assert analysis_text == "need more info"
        assert action.action_type == "Ask_User"
        assert action.body == "请补充信息。"

    def test_analysis_finish_with_refusal(self) -> None:
        raw = (
            "<analysis>policy bars this</analysis>"
            '<action type="FinishWithRefusal">很抱歉，按规定本次申请无法办理：……</action>'
        )
        analysis_text, action = parse_analysis_action(raw)
        assert analysis_text == "policy bars this"
        assert action.action_type == "FinishWithRefusal"

    def test_analysis_escalate(self) -> None:
        raw = "<analysis>need human</analysis>\n<action type=\"Escalate\">需要人工介入</action>"
        analysis_text, action = parse_analysis_action(raw)
        assert analysis_text == "need human"
        assert action.action_type == "Escalate"

    def test_analysis_multiline_reasoning(self) -> None:
        raw = (
            "<analysis>\n"
            "用户已提供身份证号。\n"
            "先调用 verify_identity 核验身份。\n"
            "然后查询余额。\n"
            "</analysis>\n"
            '<action type="Call_API" tool="verify_identity">'
            '<args>{"id_number": "310115195112092504"}</args>'
            "<message>正在验证身份</message>"
            "</action>"
        )
        analysis_text, action = parse_analysis_action(raw)
        assert "用户已提供身份证号" in analysis_text
        assert action.tool_name == "verify_identity"


# ---------------------------------------------------------------------------
# VAL-624-002: Parser REJECTS old  thinking... response blocks
# ---------------------------------------------------------------------------


class TestParserRejectsOldFormat:
    """Parser must reject old  thinking... response envelope."""

    def test_rejects_old_thinking_format(self) -> None:
        """Old  thinking... response envelope (halle...halle) is rejected."""
        raw = "halle用户要查余额halle\n<action type=\"Finish\">余额是 100 元</action>"
        with pytest.raises(ParseError) as exc_info:
            parse_analysis_action(raw)
        # Must raise ParseError — old format not accepted
        assert "analysis" in str(exc_info.value).lower() or "missing" in str(exc_info.value).lower()

    def test_rejects_pure_old_thinking_no_action(self) -> None:
        raw = "halle推理中halle"
        with pytest.raises(ParseError):
            parse_analysis_action(raw)

    def test_rejects_old_format_with_action(self) -> None:
        """Even if the old format includes a valid <action>, it must fail."""
        raw = 'halle推理halle\n<action type="Finish">done</action>'
        with pytest.raises(ParseError):
            parse_analysis_action(raw)


# ---------------------------------------------------------------------------
# VAL-624-003: parse_analysis_action() is canonical; parse_think_action
#              preserved as deprecated alias
# ---------------------------------------------------------------------------


class TestParseAnalysisActionCanonical:
    """parse_analysis_action is the canonical name; parse_think_action is alias."""

    def test_alias_is_same_callable(self) -> None:
        assert parse_analysis_action is parse_think_action

    def test_both_names_parse_analysis_format(self) -> None:
        raw = "<analysis>done</analysis>\n<action type=\"Finish\">ok</action>"
        result_a = parse_analysis_action(raw)
        result_b = parse_think_action(raw)
        assert result_a == result_b


# ---------------------------------------------------------------------------
# VAL-624-004: AssistantTurn has analysis field (not think)
# ---------------------------------------------------------------------------


class TestAssistantTurnAnalysisField:
    """AssistantTurn must have 'analysis' field, not 'think'."""

    def test_has_analysis_field(self) -> None:
        assert "analysis" in AssistantTurn.model_fields

    def test_does_not_have_think_field(self) -> None:
        assert "think" not in AssistantTurn.model_fields

    def test_analysis_field_is_optional_str(self) -> None:
        field_info = AssistantTurn.model_fields["analysis"]
        # Should be str | None
        assert field_info.is_required() is False

    def test_construct_with_analysis(self) -> None:
        turn = AssistantTurn(
            turn_index=1,
            role="assistant",
            content="<analysis>test</analysis><action type='Finish'>done</action>",
            analysis="test",
        )
        assert turn.analysis == "test"

    def test_construct_without_analysis(self) -> None:
        turn = AssistantTurn(
            turn_index=1,
            role="assistant",
            content="hello",
        )
        assert turn.analysis is None

    def test_think_field_rejected_by_forbid(self) -> None:
        """With extra='forbid', passing 'think' must raise."""
        with pytest.raises(Exception):
            AssistantTurn(
                turn_index=1,
                role="assistant",
                content="hello",
                think="test",  # type: ignore[call-arg]
            )


# ---------------------------------------------------------------------------
# VAL-624-005: Orchestrator uses parse_analysis_action and writes analysis field
# ---------------------------------------------------------------------------


class TestOrchestratorUsesAnalysis:
    """Orchestrator must import parse_analysis_action and write analysis field."""

    def test_orchestrator_imports_parse_analysis_action(self) -> None:
        from agentic_gov.synthesis import orchestrator

        assert hasattr(orchestrator, "parse_analysis_action") or "parse_analysis_action" in dir(
            orchestrator
        )

    def test_orchestrator_no_think_field_write(self) -> None:
        """Orchestrator source should not write think= field."""
        import inspect

        from agentic_gov.synthesis import orchestrator

        source = inspect.getsource(orchestrator)
        # Should not have 'think=' as a keyword argument to AssistantTurn
        assert "think=" not in source

    def test_orchestrator_system_prompt_uses_analysis(self) -> None:
        """System prompt should reference <analysis>/<action>, not  thinking/<action>."""
        from agentic_gov.synthesis.orchestrator import SynthesisConfig

        cfg = SynthesisConfig()
        assert "<analysis>" in cfg.agent_system_prompt or "analysis" in cfg.agent_system_prompt
        assert " thinking" not in cfg.agent_system_prompt


# ---------------------------------------------------------------------------
# VAL-624-007: Verifier RUNNER_VERSION L0_format is l0_parser_v2_analysis
# ---------------------------------------------------------------------------


class TestVerifierRunnerVersion:
    """RUNNER_VERSION['L0_format'] must be l0_parser_v2_analysis."""

    def test_l0_format_version(self) -> None:
        from agentic_gov.verifier.funnel import RUNNER_VERSION

        assert RUNNER_VERSION["L0_format"] == "l0_parser_v2_analysis"


# ---------------------------------------------------------------------------
# VAL-624-008: EXPECTED_RUNNER_VERSIONS in verifier test matches
# ---------------------------------------------------------------------------


class TestVerifierExpectedVersions:
    """EXPECTED_RUNNER_VERSIONS in test file must match RUNNER_VERSION."""

    def test_expected_l0_format_matches(self) -> None:
        # Import the test module's constant directly
        test_module_path = Path(__file__).parent / "test_phase2_u15_verifier_funnel.py"
        source = test_module_path.read_text(encoding="utf-8")
        assert "l0_parser_v2_analysis" in source


# ---------------------------------------------------------------------------
# VAL-624-012: ParseError messages reference '<analysis>' not ' thinking'
# ---------------------------------------------------------------------------


class TestParseErrorMessages:
    """ParseError messages must reference '<analysis>', not ' thinking'."""

    def test_missing_analysis_block_message(self) -> None:
        raw = '<action type="Finish">x</action>'
        with pytest.raises(ParseError) as exc_info:
            parse_analysis_action(raw)
        msg = str(exc_info.value)
        assert "<analysis>" in msg
        assert " thinking" not in msg

    def test_multiple_analysis_blocks_message(self) -> None:
        raw = (
            "<analysis>a</analysis>"
            "<analysis>b</analysis>"
            "<action type=\"Finish\">x</action>"
        )
        with pytest.raises(ParseError) as exc_info:
            parse_analysis_action(raw)
        msg = str(exc_info.value)
        assert "<analysis>" in msg

    def test_stray_text_message_references_analysis(self) -> None:
        raw = (
            "preamble"
            "<analysis>x</analysis>"
            "<action type=\"Finish\">x</action>"
        )
        with pytest.raises(ParseError) as exc_info:
            parse_analysis_action(raw)
        msg = str(exc_info.value)
        assert "<analysis>" in msg


# ---------------------------------------------------------------------------
# VAL-624-011: Migration script exists and runs in --dry-run
# ---------------------------------------------------------------------------


class TestMigrationScript:
    """scripts/migrate_think_to_analysis.py must exist and support --dry-run."""

    def test_script_exists(self) -> None:
        script_path = (
            Path(__file__).resolve().parents[2]
            / "scripts" / "migrate_think_to_analysis.py"
        )
        assert script_path.exists(), f"Migration script not found at {script_path}"

    def test_script_dry_run(self) -> None:
        script_path = (
            Path(__file__).resolve().parents[2]
            / "scripts" / "migrate_think_to_analysis.py"
        )
        result = subprocess.run(
            [sys.executable, str(script_path), "--dry-run"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert result.returncode == 0, f"Script failed: {result.stderr}"


# ---------------------------------------------------------------------------
# Cross-check: verifier _map_l0_error uses analysis references
# ---------------------------------------------------------------------------


class TestVerifierL0ErrorMapping:
    """Verifier _map_l0_error must reference analysis, not think."""

    def test_map_l0_error_references_analysis(self) -> None:
        from agentic_gov.verifier.funnel import _map_l0_error

        exc = ParseError("multiple <analysis> blocks emitted")
        code = _map_l0_error(exc)
        assert code == "multiple_analysis_blocks"

    def test_map_l0_error_stray_text(self) -> None:
        exc = ParseError("stray text outside the single <analysis>/<action> envelope")
        from agentic_gov.verifier.funnel import _map_l0_error

        code = _map_l0_error(exc)
        assert code == "stray_text_outside_analysis_action"
