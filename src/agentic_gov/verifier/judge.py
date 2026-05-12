"""Step 7 L5 judge adapters."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_JUDGE_PROMPT_PATH = REPO_ROOT / "phase2" / "verifier_config" / "llm_judge_prompt.jinja"
DEFAULT_JUDGE_PROMPT_VERSION = "judge_prompt_v1"


def _extract_json_object(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = [line for line in stripped.splitlines() if not line.strip().startswith("```")]
        stripped = "\n".join(lines).strip()
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start < 0 or end < start:
        raise ValueError("judge response missing JSON object")
    payload = json.loads(stripped[start : end + 1])
    if not isinstance(payload, dict):
        raise ValueError("judge response JSON must be an object")
    return payload


def _load_template(path: Path) -> str:
    if path.exists():
        return path.read_text(encoding="utf-8")
    return (
        "You are a strict evaluator for Chinese government-service conversations.\n"
        "Score the dialogue on three integer dimensions from 1 to 10:\n"
        "- naturalness\n"
        "- persona_consistency\n"
        "- fluency\n"
        "Return JSON only with keys naturalness, persona_consistency, fluency, "
        "overall_pass, blocking_reasons.\n"
        "Set overall_pass=false if there is a severe issue. "
        "blocking_reasons must be a list[str].\n\n"
        "Dialogue payload:\n{dialogue_payload}\n"
    )


def _render_template(template: str, *, dialogue_payload: str) -> str:
    return template.replace("{dialogue_payload}", dialogue_payload)


class OpenAIJudge:
    """Production L5 judge backed by an OpenAI-compatible chat endpoint."""

    runner_kind = "real"

    def __init__(
        self,
        *,
        model_id: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        enable_thinking: bool = False,
        timeout: float = 90.0,
        prompt_template_path: Path | None = None,
        prompt_version: str = DEFAULT_JUDGE_PROMPT_VERSION,
    ) -> None:
        self.model_id = (
            model_id
            or os.environ.get("AGENTIC_GOV_JUDGE_MODEL")
            or os.environ.get("OPENAI_MODEL")
            or "gpt-4o-mini"
        )
        self._api_key = api_key or os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENAI_KEY")
        self._base_url = base_url or os.environ.get("OPENAI_BASE_URL")
        self._enable_thinking = enable_thinking
        self._timeout = timeout
        self.prompt_template_path = prompt_template_path or DEFAULT_JUDGE_PROMPT_PATH
        self.prompt_version = prompt_version
        self._template = _load_template(self.prompt_template_path)
        self._client: Any = None

    def _ensure_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self._api_key:
            raise RuntimeError("OPENAI_API_KEY missing; OpenAIJudge cannot run")
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("openai SDK not installed; OpenAIJudge cannot run") from exc
        self._client = OpenAI(
            api_key=self._api_key,
            base_url=self._base_url,
            timeout=self._timeout,
            max_retries=0,
        )
        return self._client

    def judge(self, prompt: str) -> dict[str, Any]:
        client = self._ensure_client()
        rendered = _render_template(self._template, dialogue_payload=prompt)
        request: dict[str, Any] = {
            "model": self.model_id,
            "messages": [
                {"role": "system", "content": "Return JSON only."},
                {"role": "user", "content": rendered},
            ],
            "temperature": 0.0,
            "max_tokens": 1200,
            "response_format": {"type": "json_object"},
        }
        if self._base_url and "deepseek" in self._base_url.lower():
            request["extra_body"] = {"enable_thinking": self._enable_thinking}
        completion = client.chat.completions.create(**request)
        choice = completion.choices[0]
        message = choice.message
        raw_response = (message.content or "").strip()
        payload = _extract_json_object(raw_response)
        blocking_reasons = payload.get("blocking_reasons") or []
        if not isinstance(blocking_reasons, list):
            raise ValueError("judge blocking_reasons must be list[str]")
        result = {
            "naturalness": int(payload["naturalness"]),
            "persona_consistency": int(payload["persona_consistency"]),
            "fluency": int(payload["fluency"]),
            "overall_pass": payload.get("overall_pass"),
            "blocking_reasons": [str(item) for item in blocking_reasons],
            "model": str(getattr(completion, "model", self.model_id) or self.model_id),
            "prompt_version": self.prompt_version,
            "raw_response": raw_response,
        }
        if result["overall_pass"] is not None:
            result["overall_pass"] = bool(result["overall_pass"])
        return result


__all__ = [
    "DEFAULT_JUDGE_PROMPT_PATH",
    "DEFAULT_JUDGE_PROMPT_VERSION",
    "OpenAIJudge",
]
