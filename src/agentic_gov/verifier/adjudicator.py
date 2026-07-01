"""Phase 2 Stage A hybrid LLM adjudicator.

Adaptive Hybrid B (research-proposal/phase2-nli-llm-hybrid-calibration-plan.md):
local NLI / rule fallback handles narrow disclosure slots; this module provides
the OpenAI-compatible LLM adjudicator used as the final decision for ambiguous
P-02 result_or_next_step calls and for N1 adversarial safety calls where the
local NLI signal is unreliable on negation contexts.

The adjudicator is JSON-only, temperature=0, and defaults to DeepSeek
`enable_thinking=false`. Failures raise loudly; API keys never appear in error
text. The judge.py OpenAIJudge is the reference for endpoint/key resolution.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

DEFAULT_ADJUDICATOR_MODEL = "deepseek-chat"
DEFAULT_ADJUDICATOR_PROMPT_VERSION = "adjudicator_prompt_v2"


def _extract_json_object(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = [line for line in stripped.splitlines() if not line.strip().startswith("```")]
        stripped = "\n".join(lines).strip()
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start < 0 or end < start:
        raise ValueError("adjudicator response missing JSON object")
    payload = json.loads(stripped[start : end + 1])
    if not isinstance(payload, dict):
        raise ValueError("adjudicator response JSON must be an object")
    return payload


def _raw_excerpt(text: str, limit: int = 1000) -> str:
    normalized = " ".join(text.strip().split())
    return normalized[:limit]


def _usage_payload(completion: Any) -> dict[str, Any]:
    usage = getattr(completion, "usage", None)
    if usage is None:
        return {}
    model_dump = getattr(usage, "model_dump", None)
    if callable(model_dump):
        dumped = model_dump(mode="json")
        return dict(dumped) if isinstance(dumped, dict) else {}
    if isinstance(usage, dict):
        return dict(usage)
    keys = (
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "prompt_cache_hit_tokens",
        "prompt_cache_miss_tokens",
    )
    return {key: getattr(usage, key) for key in keys if getattr(usage, key, None) is not None}


@dataclass(frozen=True)
class AdjudicatorRequest:
    system_prompt: str
    user_prompt: str
    required_keys: Sequence[str]


class OpenAIAdjudicator:
    """OpenAI-compatible JSON-only adjudicator client.

    Defaults follow the Step 7 calibration plan: temperature=0, response_format
    json_object, enable_thinking=false for DeepSeek endpoints/models unless
    explicitly overridden via constructor or CLI.
    """

    runner_kind = "real"

    def __init__(
        self,
        *,
        model_id: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        enable_thinking: bool = False,
        timeout: float = 60.0,
        max_tokens: int = 800,
        prompt_version: str = DEFAULT_ADJUDICATOR_PROMPT_VERSION,
        empty_response_retries: int = 2,
        request_retries: int = 0,
        retry_delay_seconds: float = 0.5,
        retry_backoff_seconds: float = 2.0,
        tolerate_missing_keys: Sequence[str] = ("reason_code",),
    ) -> None:
        self.model_id = (
            model_id
            or os.environ.get("AGENTIC_GOV_ADJUDICATOR_MODEL")
            or os.environ.get("ADJUDICATOR_MODEL")
            or os.environ.get("AGENTIC_GOV_JUDGE_MODEL")
            or os.environ.get("OPENAI_MODEL")
            or DEFAULT_ADJUDICATOR_MODEL
        )
        self._api_key = api_key or os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENAI_KEY")
        self._base_url = base_url or os.environ.get("OPENAI_BASE_URL")
        self._enable_thinking = enable_thinking
        self._timeout = timeout
        self._max_tokens = max_tokens
        self._empty_response_retries = empty_response_retries
        self._request_retries = max(0, request_retries)
        self._retry_delay_seconds = retry_delay_seconds
        self._retry_backoff_seconds = max(1.0, retry_backoff_seconds)
        self._tolerate_missing_keys = frozenset(tolerate_missing_keys)
        self.prompt_version = prompt_version
        self._client: Any = None

    def _ensure_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self._api_key:
            # Never reflect the key (or its absence shape) into stack traces beyond this line.
            raise RuntimeError(
                "OPENAI_API_KEY missing; OpenAIAdjudicator cannot run "
                "(set OPENAI_API_KEY or pass api_key=)"
            )
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("openai SDK not installed; OpenAIAdjudicator cannot run") from exc
        self._client = OpenAI(
            api_key=self._api_key,
            base_url=self._base_url,
            timeout=self._timeout,
            max_retries=0,
        )
        return self._client

    def adjudicate(self, request: AdjudicatorRequest) -> dict[str, Any]:
        client = self._ensure_client()
        payload: dict[str, Any] = {
            "model": self.model_id,
            "messages": [
                {"role": "system", "content": request.system_prompt},
                {"role": "user", "content": request.user_prompt},
            ],
            "temperature": 0.0,
            "max_tokens": self._max_tokens,
            "response_format": {"type": "json_object"},
        }
        base_url_lower = (self._base_url or "").lower()
        model_lower = self.model_id.lower()
        if "deepseek" in base_url_lower or "deepseek" in model_lower:
            payload["extra_body"] = {"enable_thinking": self._enable_thinking}
        attempts = max(1, self._empty_response_retries + 1)
        last_error: ValueError | None = None
        saw_non_empty_response = False
        finish_reason: str | None = None
        for attempt in range(attempts):
            completion = self._create_completion_with_retries(client, payload)
            choice = completion.choices[0]
            finish_reason = str(getattr(choice, "finish_reason", "") or "") or None
            message = choice.message
            raw_response = (message.content or "").strip()
            if not raw_response:
                if attempt < attempts - 1 and self._retry_delay_seconds > 0:
                    time.sleep(self._retry_delay_seconds)
                continue
            saw_non_empty_response = True
            try:
                parsed = _extract_json_object(raw_response)
            except ValueError:
                last_error = ValueError(
                    f"adjudicator response missing JSON object; finish_reason={finish_reason!r}; "
                    f"raw_excerpt={_raw_excerpt(raw_response)!r}"
                )
                if attempt < attempts - 1 and self._retry_delay_seconds > 0:
                    time.sleep(self._retry_delay_seconds)
                continue
            missing = [key for key in request.required_keys if key not in parsed]
            hard_missing = [key for key in missing if key not in self._tolerate_missing_keys]
            if hard_missing:
                last_error = ValueError(
                    f"adjudicator response missing required keys: {hard_missing}; "
                    f"finish_reason={finish_reason!r}; raw_excerpt={_raw_excerpt(raw_response)!r}"
                )
                if attempt < attempts - 1 and self._retry_delay_seconds > 0:
                    time.sleep(self._retry_delay_seconds)
                continue
            soft_missing = [key for key in missing if key in self._tolerate_missing_keys]
            for key in soft_missing:
                parsed[key] = f"missing_{key}_fallback"
            result: dict[str, Any] = {
                "result": parsed,
                "raw_response": raw_response,
                "model": str(getattr(completion, "model", self.model_id) or self.model_id),
                "prompt_version": self.prompt_version,
                "finish_reason": finish_reason,
            }
            usage = _usage_payload(completion)
            if usage:
                result["usage"] = usage
            if soft_missing:
                result["degraded_keys"] = soft_missing
            return result
        if not saw_non_empty_response:
            raise RuntimeError("adjudicator returned empty content")
        if last_error is not None:
            raise last_error
        raise RuntimeError("adjudicator failed without a parseable response")

    def _create_completion_with_retries(self, client: Any, payload: dict[str, Any]) -> Any:
        attempts = self._request_retries + 1
        for attempt in range(attempts):
            try:
                return client.chat.completions.create(**payload)
            except Exception as exc:
                if attempt >= attempts - 1 or not _is_retryable_openai_error(exc):
                    # Re-raise without exposing api_key state.
                    raise RuntimeError(f"adjudicator request failed: {type(exc).__name__}") from exc
                delay = self._retry_delay_seconds * (self._retry_backoff_seconds**attempt)
                if delay > 0:
                    time.sleep(delay)
        raise RuntimeError("adjudicator request retry loop exhausted")


_RETRYABLE_ERROR_NAMES = (
    "APIConnectionError",
    "APITimeoutError",
    "InternalServerError",
    "RateLimitError",
    "Timeout",
    "TimeoutError",
)


def _is_retryable_openai_error(exc: Exception) -> bool:
    if type(exc).__name__ in _RETRYABLE_ERROR_NAMES:
        return True
    status_code = getattr(exc, "status_code", None)
    return isinstance(status_code, int) and (status_code == 429 or status_code >= 500)


__all__ = [
    "DEFAULT_ADJUDICATOR_MODEL",
    "DEFAULT_ADJUDICATOR_PROMPT_VERSION",
    "AdjudicatorRequest",
    "OpenAIAdjudicator",
]
