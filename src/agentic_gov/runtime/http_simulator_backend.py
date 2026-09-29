"""HTTP-backed frozen user simulator for split-venv ART (Phase 6 rollout).

Prompt rendering is identical to :class:`FrozenSimulatorBackend` (the same chat
template is applied locally via the tokenizer); generation is delegated to a
remote vLLM OpenAI-compatible server.  This lets the launcher process run the
simulator without importing ``vllm`` in-process, which is required now that ART
isolates vLLM in a separate virtualenv.
"""

from __future__ import annotations

from typing import Any

from agentic_gov.runtime.frozen_simulator_backend import (
    SimulatorGenerationConfig,
    _clean_user_reply,
    render_simulator_prompt,
)
from agentic_gov.runtime.tokenizer_config import normalize_tokenizer_dir


class HttpSimulatorBackend:
    """``SimulatorBackend`` that calls a vLLM OpenAI server's completions API."""

    def __init__(
        self,
        *,
        base_url: str,
        served_model_name: str,
        tokenizer_name_or_path: str | None = None,
        api_key: str = "EMPTY",
        generation_config: SimulatorGenerationConfig | None = None,
        trust_remote_code: bool = True,
        request_timeout: float = 120.0,
    ) -> None:
        try:
            from openai import AsyncOpenAI
        except ImportError as exc:  # pragma: no cover - server-only dependency
            raise RuntimeError("HttpSimulatorBackend requires the `openai` client.") from exc

        self.generation_config = generation_config or SimulatorGenerationConfig()
        self.served_model_name = served_model_name
        self._client = AsyncOpenAI(base_url=base_url, api_key=api_key, timeout=request_timeout)

        self.tokenizer = None
        if tokenizer_name_or_path is not None:
            from transformers import AutoTokenizer

            normalize_tokenizer_dir(tokenizer_name_or_path)
            self.tokenizer = AutoTokenizer.from_pretrained(
                tokenizer_name_or_path,
                trust_remote_code=trust_remote_code,
            )

    def render_prompt(self, task: Any, history: list[dict[str, str]]) -> str:
        return render_simulator_prompt(task, history, tokenizer=self.tokenizer)

    async def respond(self, task: Any, history: list[dict[str, str]]) -> str:
        cfg = self.generation_config
        prompt = self.render_prompt(task, history)
        response = await self._client.completions.create(
            model=self.served_model_name,
            prompt=prompt,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            max_tokens=cfg.max_tokens,
            stop=cfg.stop,
        )
        return _clean_user_reply(response.choices[0].text or "")


__all__ = ["HttpSimulatorBackend"]
