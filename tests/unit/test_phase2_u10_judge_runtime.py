from __future__ import annotations

from typing import Any

from agentic_gov.verifier.judge import OpenAIJudge, _extract_json_object, _render_template
from agentic_gov.verifier.nli import _RUNTIME_HYPOTHESIS_TEXT_BY_ID


def test_extract_json_object_accepts_fenced_json() -> None:
    payload = _extract_json_object(
        """
        ```json
        {
          "naturalness": 8,
          "persona_consistency": 7,
          "fluency": 9,
          "overall_pass": true,
          "blocking_reasons": []
        }
        ```
        """
    )
    assert payload["naturalness"] == 8
    assert payload["overall_pass"] is True


def test_render_template_does_not_treat_json_schema_braces_as_format_placeholders() -> None:
    rendered = _render_template(
        '{"naturalness": 8}\nDialogue payload:\n{dialogue_payload}',
        dialogue_payload="对话内容",
    )
    assert '{"naturalness": 8}' in rendered
    assert rendered.endswith("对话内容")


class _FakeMessage:
    content = (
        '{"naturalness":8,"persona_consistency":8,"fluency":8,'
        '"overall_pass":true,"blocking_reasons":[]}'
    )


class _FakeChoice:
    def __init__(self) -> None:
        self.message = _FakeMessage()


class _FakeCompletion:
    def __init__(self) -> None:
        self.choices = [_FakeChoice()]
        self.model = "deepseek-v4-flash"


class _FakeCompletions:
    def __init__(self) -> None:
        self.kwargs: dict[str, Any] | None = None

    def create(self, **kwargs: Any) -> _FakeCompletion:
        self.kwargs = kwargs
        return _FakeCompletion()


class _FakeChat:
    def __init__(self) -> None:
        self.completions = _FakeCompletions()


class _FakeClient:
    def __init__(self) -> None:
        self.chat = _FakeChat()


def test_deepseek_judge_disables_thinking_by_default() -> None:
    judge = OpenAIJudge(api_key="sk-test", base_url="https://api.deepseek.com")
    fake_client = _FakeClient()
    judge._client = fake_client

    result = judge.judge("payload")

    assert result["overall_pass"] is True
    assert fake_client.chat.completions.kwargs is not None
    assert fake_client.chat.completions.kwargs["extra_body"] == {"enable_thinking": False}


def test_runtime_hypothesis_alias_keeps_p09_and_rewrites_p01() -> None:
    assert _RUNTIME_HYPOTHESIS_TEXT_BY_ID["P-01"] == "这句话说明了办理的预计处理时间。"
    assert "系统记录与用户说法不一致" in _RUNTIME_HYPOTHESIS_TEXT_BY_ID["P-09"]
