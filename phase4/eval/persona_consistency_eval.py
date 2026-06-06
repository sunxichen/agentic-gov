"""Persona-consistency evaluator for Phase 4 simulator outputs."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Protocol


class PersonaJudge(Protocol):
    def judge(
        self,
        *,
        persona: Any,
        history: list[dict[str, str]],
        response: str,
    ) -> dict[str, Any]:
        ...


@dataclass(slots=True)
class HeuristicPersonaJudge:
    """Offline fallback judge for smoke tests.

    Production eval should use an LLM-as-judge implementation; this fallback
    only fails obvious meta-output and empty replies so CI can run without API
    credentials.
    """

    def judge(
        self,
        *,
        persona: Any,
        history: list[dict[str, str]],
        response: str,
    ) -> dict[str, Any]:
        del persona, history
        consistent = bool(response.strip()) and "作为用户模拟器" not in response
        return {"consistent": consistent, "scores": [3, 3, 3, 3], "reason": "heuristic"}


@dataclass(slots=True)
class OpenAIPersonaJudge:
    model_id: str = "deepseek-v4-flash"
    api_key: str | None = None
    base_url: str | None = None
    temperature: float = 0.0
    max_tokens: int = 512
    teacher: Any = field(init=False, repr=False)

    def __post_init__(self) -> None:
        from agentic_gov.synthesis.llm_client import OpenAITeacher

        self.teacher = OpenAITeacher(
            model_id=self.model_id,
            api_key=self.api_key,
            base_url=self.base_url,
            thinking_enabled=False,
            use_streaming=False,
        )

    def judge(
        self,
        *,
        persona: Any,
        history: list[dict[str, str]],
        response: str,
    ) -> dict[str, Any]:
        from agentic_gov.synthesis.llm_client import TeacherCall, call_with_retry

        prompt = PERSONA_JUDGE_PROMPT.format(
            persona=json.dumps(_dump(persona), ensure_ascii=False),
            history=json.dumps(history, ensure_ascii=False),
            simulator_response=response,
        )
        call = TeacherCall(
            role="judge",
            system_prompt="你是严格的中文政务对话用户模拟器评审员。只输出 JSON。",
            prompt=prompt,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            thinking_enabled=False,
            stream=False,
        )
        result, _retries = call_with_retry(self.teacher, call)
        return _parse_judge_json(result.text)


PERSONA_JUDGE_PROMPT = """
你是对话质量评审员。请判断以下用户回复是否与给定的人物画像一致。

【人物画像】
{persona}

【对话历史】
{history}

【用户回复】
{simulator_response}

请从以下维度评分（1-5）：
1. 语言风格一致性
2. 耐心程度一致性
3. 知识水平/数字素养一致性
4. 情绪表达一致性

输出 JSON：{{"scores": [s1, s2, s3, s4], "consistent": true/false, "reason": "..."}}
consistent = 所有维度 >= 3。
""".strip()


def evaluate_persona_consistency(
    rows: list[dict[str, Any]],
    *,
    judge: PersonaJudge | None = None,
) -> dict[str, Any]:
    """Evaluate persona consistency over turn rows.

    Rows contain ``task``, optional ``history``, and ``simulator_response``.
    """

    judge = judge or HeuristicPersonaJudge()
    judgments: list[dict[str, Any]] = []
    by_subgroup: dict[str, list[bool]] = {}
    for row in rows:
        task = row.get("task")
        metadata = _read_value(task, "metadata", {})
        subgroup = str(
            row.get("persona_subgroup")
            or _read_value(metadata, "persona_subgroup", None)
            or _read_value(task, "persona_subgroup", "unknown")
        )
        judgment = judge.judge(
            persona=_read_value(task, "persona", {}),
            history=list(row.get("history", [])),
            response=str(row.get("simulator_response", "")),
        )
        consistent = bool(judgment.get("consistent", False))
        judgments.append({**judgment, "persona_subgroup": subgroup})
        by_subgroup.setdefault(subgroup, []).append(consistent)

    n = len(judgments)
    consistent_n = sum(1 for item in judgments if item.get("consistent"))
    return {
        "n_evaluated": n,
        "persona_consistency_rate": consistent_n / n if n else 0.0,
        "by_subgroup": {
            key: sum(values) / len(values) if values else 0.0
            for key, values in by_subgroup.items()
        },
        "judgments": judgments,
    }


def _parse_judge_json(text: str) -> dict[str, Any]:
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end < start:
        return {"consistent": False, "scores": [], "reason": "judge_output_not_json"}
    try:
        loaded = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return {"consistent": False, "scores": [], "reason": "judge_output_not_json"}
    if isinstance(loaded, dict):
        return loaded
    return {"consistent": False, "reason": "judge_json_not_object"}


def _dump(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return value
    if hasattr(value, "__dict__"):
        return dict(value.__dict__)
    return str(value)


def _read_value(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


__all__ = [
    "PERSONA_JUDGE_PROMPT",
    "HeuristicPersonaJudge",
    "OpenAIPersonaJudge",
    "evaluate_persona_consistency",
]
