"""Teacher LLM client wrapper for U13 trajectory synthesis.

Two layers:

1. :class:`AbstractTeacher` defines the call surface a synthesizer needs
   (one-shot ``generate(prompt) -> TeacherResponse``). Tests and offline
   batch runs pass in :class:`StubTeacher` (deterministic scripted
   responses); production runs pass in :class:`OpenAITeacher`.

2. :func:`call_with_retry` wraps any teacher with the same retry / backoff
   policy U4 (opening generator) uses: timeout, ``max_retries=3``
   exponential backoff with jitter, fail-fast for auth / 4xx errors
   (E §5.5).

Concurrency: the production path is sync-blocking inside; the orchestrator
runs them through ``asyncio.to_thread`` for fan-out (E §5.4).
"""

from __future__ import annotations

import os
import random
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

from agentic_gov.synthesis.errors import TeacherClientError

# Mirrors task_factory.expression knobs so both U4 (opening) and U13
# (trajectory synthesis) share fallback behavior.
DEFAULT_TIMEOUT_SECONDS = 90.0
DEFAULT_BACKOFF_BASE_SECONDS = 0.5
DEFAULT_BACKOFF_CAP_SECONDS = 4.0
DEFAULT_MAX_API_RETRIES = 3
DEFAULT_THINKING_ENABLED = False


@dataclass(frozen=True)
class TeacherCall:
    """One teacher request (system + user messages, plus knobs)."""

    role: str  # "agent" or "user" — for logging / metrics only
    prompt: str
    system_prompt: str = ""
    temperature: float = 0.4
    max_tokens: int = 800
    thinking_enabled: bool | None = None
    reasoning_effort: str | None = None
    stream: bool = True


@dataclass
class TeacherResponse:
    text: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


class AbstractTeacher(Protocol):
    """Pluggable teacher interface."""

    model_id: str

    def generate(self, call: TeacherCall) -> TeacherResponse:  # pragma: no cover
        ...


# ---------------------------------------------------------------- helpers


def _is_fatal_llm_error(exc: Exception) -> bool:
    """Auth / 4xx errors are non-retriable."""

    name = type(exc).__name__
    if name in {
        "AuthenticationError",
        "PermissionDeniedError",
        "BadRequestError",
        "NotFoundError",
        "UnprocessableEntityError",
    }:
        return True
    status = getattr(exc, "status_code", None) or getattr(exc, "http_status", None)
    return isinstance(status, int) and status in {400, 401, 403, 404, 422}


def _classify(exc: Exception) -> str:
    name = type(exc).__name__
    if name in {"APITimeoutError", "Timeout"}:
        return "timeout"
    if name == "RateLimitError" or getattr(exc, "status_code", None) == 429:
        return "rate_limit"
    if name in {"APIConnectionError", "ConnectionError"}:
        return "network"
    if _is_fatal_llm_error(exc):
        return "fatal"
    return "transient"


def _retry_after_seconds(exc: Exception) -> float | None:
    headers = getattr(exc, "headers", None)
    response = getattr(exc, "response", None)
    if headers is None and response is not None:
        headers = getattr(response, "headers", None)
    if isinstance(headers, Mapping):
        raw = headers.get("retry-after") or headers.get("Retry-After")
        if isinstance(raw, str):
            try:
                return max(float(raw.strip()), 0.0)
            except ValueError:
                return None
    return None


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    value = raw.strip().lower()
    if value in {"1", "true", "yes", "on", "enabled"}:
        return True
    if value in {"0", "false", "no", "off", "disabled"}:
        return False
    return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    value = raw.strip()
    if not value:
        return default
    try:
        return float(value)
    except ValueError:
        return default


def _extract_cache_tokens(usage: Any) -> tuple[int, int]:
    """Pull DeepSeek-style ``prompt_cache_hit_tokens`` / ``prompt_cache_miss_tokens``.

    DeepSeek returns these on the ``usage`` object directly. OpenAI uses
    ``prompt_tokens_details.cached_tokens`` instead; we fall back to that
    so this helper also works with non-DeepSeek providers when available.
    Returns ``(hit, miss)``. When neither field is present, both are ``0``.
    """

    if usage is None:
        return 0, 0
    hit = getattr(usage, "prompt_cache_hit_tokens", None)
    miss = getattr(usage, "prompt_cache_miss_tokens", None)
    if hit is None:
        details = getattr(usage, "prompt_tokens_details", None)
        if details is not None:
            cached = getattr(details, "cached_tokens", None)
            if cached is not None:
                hit = int(cached)
                prompt = int(getattr(usage, "prompt_tokens", 0) or 0)
                miss = max(prompt - hit, 0)
    try:
        return int(hit or 0), int(miss or 0)
    except (TypeError, ValueError):
        return 0, 0


def _retry_delay(attempt_index: int, exc: Exception, rng: random.Random) -> float:
    delay = min(
        DEFAULT_BACKOFF_CAP_SECONDS,
        DEFAULT_BACKOFF_BASE_SECONDS * (2 ** max(attempt_index - 1, 0)),
    )
    retry_after = _retry_after_seconds(exc)
    if retry_after is not None:
        delay = max(delay, min(retry_after, DEFAULT_BACKOFF_CAP_SECONDS))
    return float(delay + rng.uniform(0.0, delay * 0.25))


def call_with_retry(
    teacher: AbstractTeacher,
    call: TeacherCall,
    *,
    max_retries: int = DEFAULT_MAX_API_RETRIES,
    rng: random.Random | None = None,
    sleep_fn: Any = time.sleep,
) -> tuple[TeacherResponse, int]:
    """Call ``teacher.generate(call)`` with exponential backoff.

    Returns ``(response, retry_count)`` so the caller can record telemetry.
    Raises :class:`TeacherClientError` on fatal or budget-exhausted failure.
    """

    rng = rng or random.Random()
    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            return teacher.generate(call), attempt - 1
        except TeacherClientError as exc:
            # Honor the retryable flag the inner layer set (e.g. empty
            # response is retryable; missing API key is fatal).
            if not exc.retryable:
                raise TeacherClientError(
                    str(exc),
                    retryable=False,
                    category=exc.category,
                    retry_count=attempt - 1,
                    metadata=exc.metadata,
                ) from exc
            last_exc = exc
            if attempt < max_retries:
                sleep_fn(_retry_delay(attempt, exc, rng))
                continue
        except Exception as exc:
            category = _classify(exc)
            if category == "fatal":
                raise TeacherClientError(
                    f"fatal teacher error ({type(exc).__name__}): {exc}",
                    retryable=False,
                    category=category,
                    retry_count=attempt - 1,
                ) from exc
            last_exc = exc
            if attempt < max_retries:
                sleep_fn(_retry_delay(attempt, exc, rng))
                continue
    if isinstance(last_exc, TeacherClientError):
        raise TeacherClientError(
            f"teacher call failed after {max_retries} attempts: {last_exc}",
            retryable=True,
            category=last_exc.category,
            retry_count=max(max_retries - 1, 0),
            metadata=last_exc.metadata,
        ) from last_exc
    raise TeacherClientError(
        f"teacher call failed after {max_retries} attempts: {last_exc!r}",
        retryable=True,
        category=_classify(last_exc) if last_exc else "transient",
        retry_count=max(max_retries - 1, 0),
    )


# ---------------------------------------------------------------- impls


class StubTeacher:
    """Deterministic scripted teacher for tests / offline orchestration smokes."""

    def __init__(
        self,
        scripted_outputs: list[str],
        *,
        model_id: str = "stub-teacher-v1",
    ) -> None:
        self._scripted = list(scripted_outputs)
        self._cursor = 0
        self.model_id = model_id
        self.calls: list[TeacherCall] = []

    def generate(self, call: TeacherCall) -> TeacherResponse:
        self.calls.append(call)
        if self._cursor >= len(self._scripted):
            raise RuntimeError(
                f"StubTeacher exhausted at call #{self._cursor + 1}; "
                f"only {len(self._scripted)} outputs scripted"
            )
        text = self._scripted[self._cursor]
        self._cursor += 1
        return TeacherResponse(text=text, model=self.model_id)


class OpenAITeacher:
    """Production teacher backed by an OpenAI-compatible chat endpoint."""

    def __init__(
        self,
        *,
        model_id: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        thinking_enabled: bool = DEFAULT_THINKING_ENABLED,
        reasoning_effort: str | None = None,
        use_streaming: bool = True,
    ) -> None:
        self.model_id = (
            model_id
            or os.environ.get("AGENTIC_GOV_TEACHER_MODEL")
            or os.environ.get("OPENAI_MODEL")
            or "gpt-4o-mini"
        )
        self._api_key = api_key or os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENAI_KEY")
        self._base_url = base_url or os.environ.get("OPENAI_BASE_URL")
        self._timeout = _env_float("AGENTIC_GOV_TEACHER_TIMEOUT_SECONDS", timeout)
        self._thinking_enabled = _env_bool(
            "AGENTIC_GOV_TEACHER_THINKING",
            thinking_enabled,
        )
        self._reasoning_effort = os.environ.get("AGENTIC_GOV_TEACHER_REASONING_EFFORT") or (
            reasoning_effort or None
        )
        self._use_streaming = _env_bool("AGENTIC_GOV_TEACHER_STREAMING", use_streaming)
        self._client: Any = None

    def _ensure_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self._api_key:
            raise TeacherClientError(
                "OPENAI_API_KEY missing; OpenAITeacher cannot run.",
                retryable=False,
                category="fatal",
            )
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise TeacherClientError(
                "openai SDK not installed",
                retryable=False,
                category="fatal",
            ) from exc
        self._client = OpenAI(
            api_key=self._api_key,
            base_url=self._base_url,
            timeout=self._timeout,
            max_retries=0,
        )
        return self._client

    def _is_deepseek(self) -> bool:
        base = (self._base_url or "").lower()
        model = self.model_id.lower()
        return "deepseek" in base or model.startswith("deepseek-")

    def _request_kwargs(self, call: TeacherCall) -> dict[str, Any]:
        thinking_enabled = (
            self._thinking_enabled if call.thinking_enabled is None else call.thinking_enabled
        )
        reasoning_effort = call.reasoning_effort or self._reasoning_effort
        kwargs: dict[str, Any] = {
            "model": self.model_id,
            "temperature": call.temperature,
            "max_tokens": call.max_tokens,
        }
        if self._is_deepseek():
            kwargs["extra_body"] = {
                "thinking": {
                    "type": "enabled" if thinking_enabled else "disabled",
                }
            }
            if thinking_enabled and reasoning_effort:
                kwargs["reasoning_effort"] = reasoning_effort
        return kwargs

    def _response_from_completion(self, completion: Any) -> TeacherResponse:
        choice = completion.choices[0]
        message = choice.message
        text = (message.content or "").strip()
        reasoning_content = (getattr(message, "reasoning_content", None) or "").strip()
        finish_reason = getattr(choice, "finish_reason", None)
        if not text:
            raise TeacherClientError(
                "teacher returned empty content "
                f"(HTTP success, body empty, finish_reason={finish_reason!r})",
                retryable=True,
                category="empty_response",
                metadata={
                    "finish_reason": finish_reason,
                    "reasoning_content": reasoning_content,
                },
            )
        usage = getattr(completion, "usage", None)
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        total_tokens = int(getattr(usage, "total_tokens", 0) or (prompt_tokens + completion_tokens))
        cache_hit, cache_miss = _extract_cache_tokens(usage)
        return TeacherResponse(
            text=text,
            model=str(getattr(completion, "model", self.model_id) or self.model_id),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            metadata={
                "finish_reason": finish_reason,
                "reasoning_content": reasoning_content,
                "prompt_cache_hit_tokens": cache_hit,
                "prompt_cache_miss_tokens": cache_miss,
            },
        )

    def _response_from_stream(self, stream: Any) -> TeacherResponse:
        text_parts: list[str] = []
        reasoning_parts: list[str] = []
        usage: Any = None
        finish_reason: str | None = None
        model = self.model_id
        for chunk in stream:
            if getattr(chunk, "model", None):
                model = str(chunk.model)
            if getattr(chunk, "usage", None) is not None:
                usage = chunk.usage
            choices = list(getattr(chunk, "choices", None) or [])
            if not choices:
                continue
            choice = choices[0]
            delta = getattr(choice, "delta", None)
            if delta is not None:
                reasoning_piece = getattr(delta, "reasoning_content", None)
                if reasoning_piece:
                    reasoning_parts.append(str(reasoning_piece))
                content_piece = getattr(delta, "content", None)
                if content_piece:
                    text_parts.append(str(content_piece))
            finish_reason = getattr(choice, "finish_reason", None) or finish_reason
        text = "".join(text_parts).strip()
        reasoning_content = "".join(reasoning_parts).strip()
        if not text:
            raise TeacherClientError(
                "teacher returned empty content "
                f"(stream completed, body empty, finish_reason={finish_reason!r})",
                retryable=True,
                category="empty_response",
                metadata={
                    "finish_reason": finish_reason,
                    "reasoning_content": reasoning_content,
                },
            )
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        total_tokens = int(getattr(usage, "total_tokens", 0) or (prompt_tokens + completion_tokens))
        cache_hit, cache_miss = _extract_cache_tokens(usage)
        return TeacherResponse(
            text=text,
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            metadata={
                "finish_reason": finish_reason,
                "reasoning_content": reasoning_content,
                "prompt_cache_hit_tokens": cache_hit,
                "prompt_cache_miss_tokens": cache_miss,
            },
        )

    def generate(self, call: TeacherCall) -> TeacherResponse:
        client = self._ensure_client()
        messages: list[dict[str, str]] = []
        if call.system_prompt:
            messages.append({"role": "system", "content": call.system_prompt})
        messages.append({"role": "user", "content": call.prompt})
        kwargs = self._request_kwargs(call)
        if self._use_streaming and call.stream:
            stream = client.chat.completions.create(
                messages=messages,
                stream=True,
                stream_options={"include_usage": True},
                **kwargs,
            )
            return self._response_from_stream(stream)
        completion = client.chat.completions.create(
            messages=messages,
            **kwargs,
        )
        return self._response_from_completion(completion)
