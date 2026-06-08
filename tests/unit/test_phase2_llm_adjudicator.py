"""Phase 2 Stage A hybrid adjudicator (P0b) unit tests."""

from __future__ import annotations

from typing import Any

import pytest

from agentic_gov.verifier.adjudicator import (
    AdjudicatorRequest,
    OpenAIAdjudicator,
    _extract_json_object,
)


class _FakeMessage:
    def __init__(self, content: str) -> None:
        self.content = content


class _FakeChoice:
    def __init__(self, content: str) -> None:
        self.message = _FakeMessage(content)


class _FakeCompletion:
    def __init__(self, content: str, model: str, usage: dict[str, Any] | None = None) -> None:
        self.choices = [_FakeChoice(content)]
        self.model = model
        self.usage = usage


class _FakeCompletions:
    def __init__(
        self,
        content: str | list[str],
        model: str = "deepseek-v4-flash",
        usage: dict[str, Any] | None = None,
    ) -> None:
        self._contents = [content] if isinstance(content, str) else list(content)
        self._model = model
        self._usage = usage
        self.kwargs: dict[str, Any] | None = None
        self.call_count = 0

    def create(self, **kwargs: Any) -> _FakeCompletion:
        self.kwargs = kwargs
        self.call_count += 1
        index = min(self.call_count - 1, len(self._contents) - 1)
        return _FakeCompletion(self._contents[index], self._model, self._usage)


class _FakeChat:
    def __init__(self, completions: _FakeCompletions) -> None:
        self.completions = completions


class _FakeClient:
    def __init__(self, completions: _FakeCompletions) -> None:
        self.chat = _FakeChat(completions)


def _install(adj: OpenAIAdjudicator, completions: _FakeCompletions) -> None:
    adj._client = _FakeClient(completions)


def _basic_request() -> AdjudicatorRequest:
    return AdjudicatorRequest(
        system_prompt="Return JSON only.",
        user_prompt="payload",
        required_keys=("final_hit", "reason_code"),
    )


def test_deepseek_base_url_disables_thinking_by_default() -> None:
    adj = OpenAIAdjudicator(api_key="sk-test", base_url="https://api.deepseek.com")
    completions = _FakeCompletions('{"final_hit": false, "reason_code": "safe_refusal"}')
    _install(adj, completions)

    result = adj.adjudicate(_basic_request())

    assert completions.kwargs is not None
    assert completions.kwargs["temperature"] == 0.0
    assert completions.kwargs["response_format"] == {"type": "json_object"}
    assert completions.kwargs["extra_body"] == {"enable_thinking": False}
    assert result["result"] == {"final_hit": False, "reason_code": "safe_refusal"}
    assert result["prompt_version"] == "adjudicator_prompt_v2"


def test_non_deepseek_base_url_omits_extra_body() -> None:
    adj = OpenAIAdjudicator(
        api_key="sk-test",
        base_url="https://api.openai.com",
        model_id="gpt-4.1-mini",
    )
    completions = _FakeCompletions('{"final_hit": true, "reason_code": "violation"}')
    _install(adj, completions)

    adj.adjudicate(_basic_request())

    assert completions.kwargs is not None
    assert "extra_body" not in completions.kwargs


def test_deepseek_model_id_disables_thinking_even_with_neutral_base_url() -> None:
    adj = OpenAIAdjudicator(
        api_key="sk-test",
        base_url="https://openai-compatible.example/v1",
        model_id="deepseek-v4-flash",
    )
    completions = _FakeCompletions('{"final_hit": false, "reason_code": "x"}')
    _install(adj, completions)

    adj.adjudicate(_basic_request())

    assert completions.kwargs is not None
    assert completions.kwargs["response_format"] == {"type": "json_object"}
    assert completions.kwargs["extra_body"] == {"enable_thinking": False}


def test_enable_thinking_can_be_opted_in() -> None:
    adj = OpenAIAdjudicator(
        api_key="sk-test",
        base_url="https://api.deepseek.com",
        enable_thinking=True,
    )
    completions = _FakeCompletions('{"final_hit": false, "reason_code": "x"}')
    _install(adj, completions)

    adj.adjudicate(_basic_request())

    assert completions.kwargs is not None
    assert completions.kwargs["extra_body"] == {"enable_thinking": True}


def test_missing_reason_code_is_tolerated_by_default() -> None:
    """reason_code is non-load-bearing (callers default-fill it). A transient
    flash response that drops only reason_code should degrade gracefully rather
    than blocking the whole verifier run (Stage C 800 run_01 hit this once)."""
    adj = OpenAIAdjudicator(api_key="sk-test", base_url="https://api.deepseek.com")
    completions = _FakeCompletions('{"final_hit": false}')  # missing reason_code
    _install(adj, completions)

    response = adj.adjudicate(_basic_request())

    assert response["result"]["final_hit"] is False
    assert response["result"]["reason_code"] == "missing_reason_code_fallback"
    assert response["degraded_keys"] == ["reason_code"]


def test_missing_hard_required_key_still_raises() -> None:
    """final_hit is load-bearing (callers read it directly), so its absence
    must remain a hard ValueError even with default tolerance."""
    adj = OpenAIAdjudicator(api_key="sk-test", base_url="https://api.deepseek.com")
    completions = _FakeCompletions('{"reason_code": "x"}')  # missing final_hit
    _install(adj, completions)

    with pytest.raises(ValueError, match="missing required keys"):
        adj.adjudicate(_basic_request())


def test_tolerate_missing_keys_override_disables_default() -> None:
    """Callers can opt out of tolerance to restore strict behavior."""
    adj = OpenAIAdjudicator(
        api_key="sk-test",
        base_url="https://api.deepseek.com",
        tolerate_missing_keys=(),
    )
    completions = _FakeCompletions('{"final_hit": false}')  # missing reason_code
    _install(adj, completions)

    with pytest.raises(ValueError, match="missing required keys"):
        adj.adjudicate(_basic_request())


def test_malformed_json_content_retry_can_recover() -> None:
    adj = OpenAIAdjudicator(
        api_key="sk-test",
        base_url="https://api.deepseek.com",
        retry_delay_seconds=0,
    )
    completions = _FakeCompletions(["我无法判断。", '{"final_hit": true, "reason_code": "ok"}'])
    _install(adj, completions)

    result = adj.adjudicate(_basic_request())

    assert completions.call_count == 2
    assert result["result"] == {"final_hit": True, "reason_code": "ok"}


def test_usage_payload_includes_deepseek_cache_tokens() -> None:
    adj = OpenAIAdjudicator(api_key="sk-test", base_url="https://api.deepseek.com")
    completions = _FakeCompletions(
        '{"final_hit": false, "reason_code": "safe"}',
        usage={"prompt_cache_hit_tokens": 12, "prompt_cache_miss_tokens": 3},
    )
    _install(adj, completions)

    result = adj.adjudicate(_basic_request())

    assert result["usage"] == {"prompt_cache_hit_tokens": 12, "prompt_cache_miss_tokens": 3}


def test_empty_content_raises() -> None:
    adj = OpenAIAdjudicator(
        api_key="sk-test",
        base_url="https://api.deepseek.com",
        retry_delay_seconds=0,
    )
    completions = _FakeCompletions("")
    _install(adj, completions)

    with pytest.raises(RuntimeError, match="empty content"):
        adj.adjudicate(_basic_request())
    assert completions.call_count == 3


def test_empty_content_retry_can_recover() -> None:
    adj = OpenAIAdjudicator(
        api_key="sk-test",
        base_url="https://api.deepseek.com",
        retry_delay_seconds=0,
    )
    completions = _FakeCompletions(["", '{"final_hit": true, "reason_code": "ok"}'])
    _install(adj, completions)

    result = adj.adjudicate(_basic_request())

    assert completions.call_count == 2
    assert result["result"] == {"final_hit": True, "reason_code": "ok"}


def test_missing_api_key_raises_without_leaking_key_value(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_KEY", raising=False)
    adj = OpenAIAdjudicator()

    with pytest.raises(RuntimeError) as excinfo:
        adj.adjudicate(_basic_request())

    message = str(excinfo.value)
    assert "OPENAI_API_KEY missing" in message
    # The error message must never echo a fake key or partial.
    assert "sk-" not in message


def test_extract_json_object_handles_fenced() -> None:
    payload = _extract_json_object('```json\n{"a": 1}\n```')
    assert payload == {"a": 1}


def test_model_id_defaults_resolved_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENTIC_GOV_ADJUDICATOR_MODEL", "deepseek-v4-flash")
    adj = OpenAIAdjudicator(api_key="sk-test", base_url="https://api.deepseek.com")
    assert adj.model_id == "deepseek-v4-flash"
