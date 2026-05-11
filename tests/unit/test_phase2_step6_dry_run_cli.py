from __future__ import annotations

from agentic_gov.cli.run_phase2_step6_dry_run import (
    _resolve_runtime_settings,
    build_arg_parser,
)


def test_step6_dry_run_cli_exposes_teacher_runtime_knobs() -> None:
    parser = build_arg_parser()
    args = parser.parse_args(
        [
            "--timeout-seconds",
            "75",
            "--agent-max-tokens",
            "1800",
            "--user-max-tokens",
            "240",
            "--agent-thinking",
            "on",
            "--user-thinking",
            "off",
            "--reasoning-effort",
            "high",
            "--streaming",
            "off",
        ]
    )
    resolved = _resolve_runtime_settings(args)
    assert resolved["timeout_seconds"] == 75.0
    assert resolved["agent_max_tokens"] == 1800
    assert resolved["user_max_tokens"] == 240
    assert resolved["agent_thinking"] is True
    assert resolved["user_thinking"] is False
    assert resolved["reasoning_effort"] == "high"
    assert resolved["streaming"] is False


def test_step6_dry_run_cli_teacher_runtime_knob_defaults() -> None:
    parser = build_arg_parser()
    resolved = _resolve_runtime_settings(parser.parse_args([]))
    assert resolved["timeout_seconds"] == 90.0
    assert resolved["agent_max_tokens"] == 1600
    assert resolved["user_max_tokens"] == 300
    assert resolved["agent_thinking"] is False
    assert resolved["user_thinking"] is False
    assert resolved["reasoning_effort"] is None
    assert resolved["streaming"] is True


def test_step6_dry_run_cli_teacher_runtime_knobs_can_come_from_env(
    monkeypatch,
) -> None:
    monkeypatch.setenv("AGENTIC_GOV_TEACHER_TIMEOUT_SECONDS", "75")
    monkeypatch.setenv("AGENTIC_GOV_AGENT_MAX_TOKENS", "1800")
    monkeypatch.setenv("AGENTIC_GOV_USER_MAX_TOKENS", "240")
    monkeypatch.setenv("AGENTIC_GOV_AGENT_THINKING", "on")
    monkeypatch.setenv("AGENTIC_GOV_USER_THINKING", "off")
    monkeypatch.setenv("AGENTIC_GOV_TEACHER_REASONING_EFFORT", "high")
    monkeypatch.setenv("AGENTIC_GOV_TEACHER_STREAMING", "off")
    parser = build_arg_parser()
    resolved = _resolve_runtime_settings(parser.parse_args([]))
    assert resolved["timeout_seconds"] == 75.0
    assert resolved["agent_max_tokens"] == 1800
    assert resolved["user_max_tokens"] == 240
    assert resolved["agent_thinking"] is True
    assert resolved["user_thinking"] is False
    assert resolved["reasoning_effort"] == "high"
    assert resolved["streaming"] is False
