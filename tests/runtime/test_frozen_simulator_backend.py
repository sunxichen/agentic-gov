from __future__ import annotations

from types import SimpleNamespace

from agentic_gov.runtime.frozen_simulator_backend import _normalize_history, render_simulator_prompt


def _task() -> SimpleNamespace:
    return SimpleNamespace(
        persona={"style": "colloquial"},
        hidden_truth={"user_profile": {"id_number": "610102196512211485"}},
        reveal_policy={"user_profile.id_number": "never_reveal"},
        opening_message="我想查余额",
    )


def test_normalize_history_filters_non_dialogue_roles_and_merges_consecutive_turns() -> None:
    history = [
        {"role": "system", "content": "system prompt should not be visible"},
        {"role": "assistant", "content": "我先帮您查询。"},
        {"role": "tool", "content": '{"balance": 29454}'},
        {"role": "observation", "content": '{"status": "success"}'},
        {"role": "assistant", "content": "查到了，您的余额是29454元。"},
        {"role": "user", "content": "好的。"},
        {"role": "tool", "content": "another hidden result"},
        {"role": "user", "content": "还需要什么材料？"},
    ]

    assert _normalize_history(history) == [
        {"role": "assistant", "content": "我先帮您查询。\n查到了，您的余额是29454元。"},
        {"role": "user", "content": "好的。\n还需要什么材料？"},
    ]


def test_render_simulator_prompt_filters_tool_observation_content() -> None:
    prompt = render_simulator_prompt(
        _task(),
        [
            {"role": "assistant", "content": "我先帮您查询。"},
            {"role": "observation", "content": '{"balance": 29454, "status": "success"}'},
            {"role": "tool", "content": "raw tool result should be hidden"},
            {"role": "assistant", "content": "查到了，您的余额是29454元。"},
        ],
    )

    assert "我先帮您查询。\n查到了，您的余额是29454元。" in prompt
    assert "raw tool result should be hidden" not in prompt
    assert '"balance": 29454' not in prompt
    assert "<tool>" not in prompt
