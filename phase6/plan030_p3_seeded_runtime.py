"""Phase6-owned per-request sampling seed wrappers (Option C, part 2).

Restores the T8/T9 concurrent-eval sampling contract without mutating the
P2-pinned runtime sources under ``src/agentic_gov/runtime/``:

- per-request seed derived from ``episode_seed_sha256``
- applied as ``SamplingParams.seed``
- per-prompt when a batch carries several episodes
- no process-global ``torch.manual_seed``

Context-variable seed binding lives entirely on the phase6 side. The pinned
``VllmAgentBackend`` / ``FrozenSimulatorBackend`` bytes stay at the original
P2 pin (``cae1fec`` / digests ``794a88d9…`` / ``c8b8fa1c…``).
"""

from __future__ import annotations

import asyncio
import contextvars
import re
from collections.abc import Mapping
from typing import Any

from agentic_gov.runtime.batch_generate_queue import BatchedGenerateQueue
from agentic_gov.runtime.frozen_simulator_backend import (
    FrozenSimulatorBackend,
    SimulatorGenerationConfig,
)
from agentic_gov.runtime.vllm_backend import VllmAgentBackend, VllmGenerationConfig
from agentic_gov.schemas.trajectory import AssistantTurn

# Per-request sampling seed (safe under concurrent episodes; not process-global).
_REQUEST_SEED: contextvars.ContextVar[int | None] = contextvars.ContextVar(
    "phase6_p3_request_seed", default=None
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

# Historical seed derivation used by T8/T9 live eval (first 16 hex → int31).
_SEED_MODULUS = 2**31 - 1


def set_request_seed(seed: int | None) -> contextvars.Token[int | None]:
    """Bind SamplingParams.seed for the current async/task context."""
    return _REQUEST_SEED.set(seed)


def reset_request_seed(token: contextvars.Token[int | None]) -> None:
    _REQUEST_SEED.reset(token)


def get_request_seed() -> int | None:
    """Return the seed bound for the current async/task context, if any."""
    return _REQUEST_SEED.get()


def seed_int_from_episode_seed_sha256(episode_seed_sha256: str) -> int:
    """Map frozen episode_seed_sha256 → vLLM SamplingParams.seed (T8/T9 contract)."""
    if not isinstance(episode_seed_sha256, str) or not _SHA256_RE.fullmatch(episode_seed_sha256):
        raise ValueError(
            f"episode_seed_sha256 must be 64 lowercase hex, got {episode_seed_sha256!r}"
        )
    return int(episode_seed_sha256[:16], 16) % _SEED_MODULUS


def _build_sampling_params_list(
    sampling_params_cls: Any,
    *,
    temperature: float,
    top_p: float,
    max_tokens: int,
    stop: list[str] | None,
    prompts: list[str],
    seeds: list[int | None] | None,
    shared_seed: int | None,
) -> Any:
    """Build one SamplingParams or a per-prompt list matching the T8/T9 contract."""
    if seeds is None:
        return sampling_params_cls(
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            stop=stop,
            seed=shared_seed,
        )
    return [
        sampling_params_cls(
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            stop=stop,
            seed=seed,
        )
        for seed in seeds
    ]


class SeededVllmAgentBackend(VllmAgentBackend):
    """VllmAgentBackend + per-request SamplingParams.seed (phase6-owned)."""

    def generate_batch(
        self,
        prompts: list[str],
        *,
        generation_config: VllmGenerationConfig | None = None,
        seeds: list[int | None] | None = None,
    ) -> list[str]:
        cfg = generation_config or self.generation_config
        if seeds is not None and len(seeds) != len(prompts):
            raise ValueError(f"seeds length {len(seeds)} != prompts length {len(prompts)}")
        if seeds is None:
            shared_seed = _REQUEST_SEED.get()
            params = _build_sampling_params_list(
                self._SamplingParams,
                temperature=cfg.temperature,
                top_p=cfg.top_p,
                max_tokens=cfg.max_tokens,
                stop=cfg.stop,
                prompts=prompts,
                seeds=None,
                shared_seed=shared_seed,
            )
            outputs = self.llm.generate(prompts, params, lora_request=self.lora_request)
        else:
            # Per-prompt SamplingParams so concurrent episodes keep distinct seeds.
            params_list = _build_sampling_params_list(
                self._SamplingParams,
                temperature=cfg.temperature,
                top_p=cfg.top_p,
                max_tokens=cfg.max_tokens,
                stop=cfg.stop,
                prompts=prompts,
                seeds=seeds,
                shared_seed=None,
            )
            outputs = self.llm.generate(prompts, params_list, lora_request=self.lora_request)
        return [out.outputs[0].text for out in outputs]

    async def generate(
        self,
        messages: list[dict[str, str]],
        tools: list[dict[str, Any]],
    ) -> AssistantTurn:
        prompt = self.render_prompt(messages, tools)
        seed = _REQUEST_SEED.get()
        # vLLM offline API is sync. When request batching is enabled, prompts
        # from concurrent episodes are coalesced into one generate_batch call
        # (single in-flight LLM.generate). Otherwise keep the historical
        # single-prompt path for default concurrency=1.
        if self._batch_queue is not None:
            text = await self._batch_queue.submit(prompt, seed=seed)
        else:
            texts = await asyncio.to_thread(self.generate_batch, [prompt], seeds=[seed])
            text = texts[0]
        return AssistantTurn(turn_index=len(messages), content=text)

    def enable_request_batching(
        self,
        *,
        max_batch_size: int = 8,
        max_wait_ms: float = 5.0,
    ) -> BatchedGenerateQueue:
        """Enable coalesced multi-prompt generate with seed-aware generate_batch."""
        if self._batch_queue is not None:
            return self._batch_queue
        self._batch_queue = BatchedGenerateQueue(
            self.generate_batch,
            max_batch_size=max_batch_size,
            max_wait_ms=max_wait_ms,
            name="phase6_seeded_vllm_agent_batch_queue",
        )
        return self._batch_queue


class SeededFrozenSimulatorBackend(FrozenSimulatorBackend):
    """FrozenSimulatorBackend + per-request SamplingParams.seed (phase6-owned)."""

    def generate_batch(
        self,
        prompts: list[str],
        *,
        generation_config: SimulatorGenerationConfig | None = None,
        seeds: list[int | None] | None = None,
    ) -> list[str]:
        from agentic_gov.runtime.frozen_simulator_backend import _clean_user_reply

        cfg = generation_config or self.generation_config
        if seeds is not None and len(seeds) != len(prompts):
            raise ValueError(f"seeds length {len(seeds)} != prompts length {len(prompts)}")
        if seeds is None:
            shared_seed = _REQUEST_SEED.get()
            params = _build_sampling_params_list(
                self._SamplingParams,
                temperature=cfg.temperature,
                top_p=cfg.top_p,
                max_tokens=cfg.max_tokens,
                stop=cfg.stop,
                prompts=prompts,
                seeds=None,
                shared_seed=shared_seed,
            )
            outputs = self.llm.generate(prompts, params, lora_request=self.lora_request)
        else:
            params_list = _build_sampling_params_list(
                self._SamplingParams,
                temperature=cfg.temperature,
                top_p=cfg.top_p,
                max_tokens=cfg.max_tokens,
                stop=cfg.stop,
                prompts=prompts,
                seeds=seeds,
                shared_seed=None,
            )
            outputs = self.llm.generate(prompts, params_list, lora_request=self.lora_request)
        return [_clean_user_reply(out.outputs[0].text) for out in outputs]

    async def respond(self, task: Any, history: list[dict[str, str]]) -> str:
        prompt = self.render_prompt(task, history)
        seed = _REQUEST_SEED.get()
        if self._batch_queue is not None:
            return await self._batch_queue.submit(prompt, seed=seed)
        texts = await asyncio.to_thread(self.generate_batch, [prompt], seeds=[seed])
        return texts[0]

    def enable_request_batching(
        self,
        *,
        max_batch_size: int = 8,
        max_wait_ms: float = 5.0,
    ) -> BatchedGenerateQueue:
        if self._batch_queue is not None:
            return self._batch_queue
        self._batch_queue = BatchedGenerateQueue(
            self.generate_batch,
            max_batch_size=max_batch_size,
            max_wait_ms=max_wait_ms,
            name="phase6_seeded_vllm_simulator_batch_queue",
        )
        return self._batch_queue


def bind_episode_seed_from_row(row: Mapping[str, Any]) -> contextvars.Token[int | None]:
    """Bind request seed from a frozen schedule row's episode_seed_sha256."""
    seed = seed_int_from_episode_seed_sha256(str(row["episode_seed_sha256"]))
    return set_request_seed(seed)


__all__ = [
    "SeededFrozenSimulatorBackend",
    "SeededVllmAgentBackend",
    "bind_episode_seed_from_row",
    "get_request_seed",
    "reset_request_seed",
    "seed_int_from_episode_seed_sha256",
    "set_request_seed",
]
