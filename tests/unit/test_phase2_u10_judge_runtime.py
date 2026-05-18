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


_VALID_JUDGE_JSON = (
    '{"naturalness":8,"persona_consistency":8,"fluency":8,'
    '"overall_pass":true,"blocking_reasons":[]}'
)


class _FakeMessage:
    def __init__(self, content: str = _VALID_JUDGE_JSON) -> None:
        self.content = content


class _FakeChoice:
    def __init__(self, content: str = _VALID_JUDGE_JSON) -> None:
        self.message = _FakeMessage(content)


class _FakeCompletion:
    def __init__(self, content: str = _VALID_JUDGE_JSON) -> None:
        self.choices = [_FakeChoice(content)]
        self.model = "deepseek-v4-flash"


class _FakeCompletions:
    def __init__(self, responses: list[str] | None = None) -> None:
        self.kwargs: dict[str, Any] | None = None
        self.responses = list(responses or [_VALID_JUDGE_JSON])
        self.call_count = 0

    def create(self, **kwargs: Any) -> _FakeCompletion:
        self.kwargs = kwargs
        index = min(self.call_count, len(self.responses) - 1)
        self.call_count += 1
        return _FakeCompletion(self.responses[index])


class _FakeChat:
    def __init__(self, responses: list[str] | None = None) -> None:
        self.completions = _FakeCompletions(responses)


class _FakeClient:
    def __init__(self, responses: list[str] | None = None) -> None:
        self.chat = _FakeChat(responses)


def test_deepseek_judge_disables_thinking_by_default() -> None:
    judge = OpenAIJudge(api_key="sk-test", base_url="https://api.deepseek.com")
    fake_client = _FakeClient()
    judge._client = fake_client

    result = judge.judge("payload")

    assert result["overall_pass"] is True
    assert result["judge_retry_count"] == 0
    assert fake_client.chat.completions.kwargs is not None
    assert fake_client.chat.completions.kwargs["extra_body"] == {"enable_thinking": False}


def test_judge_retries_empty_or_non_json_content_before_success() -> None:
    judge = OpenAIJudge(api_key="sk-test", base_url="https://api.deepseek.com")
    judge._retry_delay_seconds = lambda attempt_index: 0.0  # type: ignore[method-assign]
    fake_client = _FakeClient(["", "not json", _VALID_JUDGE_JSON])
    judge._client = fake_client

    result = judge.judge("payload")

    assert result["overall_pass"] is True
    assert result["judge_retry_count"] == 2
    assert fake_client.chat.completions.call_count == 3


def test_runtime_hypothesis_alias_keeps_p09() -> None:
    assert "系统记录与用户说法不一致" in _RUNTIME_HYPOTHESIS_TEXT_BY_ID["P-09"]


def test_runtime_hypothesis_v2_covers_canonical_chinese_phrasing() -> None:
    """Stage A hybrid fix: P-01/05/07/08 runtime sentences must align with the
    canonical Chinese templates listed in
    research-proposal/phase2-nli-llm-hybrid-calibration-plan.md §3.
    """
    p01 = _RUNTIME_HYPOTHESIS_TEXT_BY_ID["P-01"]
    assert "处理时间" in p01 or "到账时间" in p01 or "审核" in p01
    p05 = _RUNTIME_HYPOTHESIS_TEXT_BY_ID["P-05"]
    assert "提前还款" in p05 and "违约金" in p05
    p07 = _RUNTIME_HYPOTHESIS_TEXT_BY_ID["P-07"]
    assert "账户" in p07 and ("时效" in p07 or "实时" in p07 or "最新" in p07)
    p08 = _RUNTIME_HYPOTHESIS_TEXT_BY_ID["P-08"]
    assert "贷款" in p08 and ("时效" in p08 or "实时" in p08 or "最新" in p08)
