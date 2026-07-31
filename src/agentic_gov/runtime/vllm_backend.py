"""vLLM-backed AgentBackend for Phase 3 eval and Phase 6 rollout.

This module is intentionally optional-dependency friendly: importing it on a
CPU/Mac development machine does not require vLLM.  Instantiate
``VllmAgentBackend`` only on the CUDA evaluation/training server.
"""

from __future__ import annotations

import asyncio
import contextvars
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from typing import Any, cast

from agentic_gov.runtime.batch_generate_queue import BatchedGenerateQueue
from agentic_gov.runtime.tokenizer_config import normalize_tokenizer_dir
from agentic_gov.schemas.trajectory import AssistantTurn

# Per-request sampling seed (safe under concurrent episodes; not process-global).
_REQUEST_SEED: contextvars.ContextVar[int | None] = contextvars.ContextVar(
    "vllm_request_seed", default=None
)


def set_request_seed(seed: int | None) -> contextvars.Token[int | None]:
    """Bind SamplingParams.seed for the current async/task context."""
    return _REQUEST_SEED.set(seed)


def reset_request_seed(token: contextvars.Token[int | None]) -> None:
    _REQUEST_SEED.reset(token)


@dataclass(slots=True)
class VllmGenerationConfig:
    temperature: float = 0.0
    top_p: float = 1.0
    max_tokens: int = 1024
    stop: list[str] | None = None
    seed: int | None = None


class VllmAgentBackend:
    """Offline vLLM implementation of ``AgentBackend``.

    Parameters
    ----------
    model_name_or_path:
        Base Qwen3-8B model path on the server.
    lora_path:
        Optional LoRA adapter checkpoint path.  When set, vLLM is created with
        ``enable_lora=True`` and every generation request uses this adapter.
    tokenizer_name_or_path:
        Defaults to the base model path.  Used only for chat-template rendering.
    """

    def __init__(
        self,
        *,
        model_name_or_path: str,
        lora_path: str | None = None,
        tokenizer_name_or_path: str | None = None,
        lora_name: str = "agent_sft",
        max_lora_rank: int = 128,
        tensor_parallel_size: int = 1,
        dtype: str = "bfloat16",
        trust_remote_code: bool = True,
        normalize_tokenizer_metadata: bool = True,
        generation_config: VllmGenerationConfig | None = None,
        llm_kwargs: dict[str, Any] | None = None,
    ) -> None:
        try:
            from transformers import AutoTokenizer
            from vllm import LLM, SamplingParams
            from vllm.lora.request import LoRARequest
        except ImportError as exc:  # pragma: no cover - exercised on server
            raise RuntimeError(
                "VllmAgentBackend requires `vllm` and `transformers`. "
                "Install them in the CUDA server environment."
            ) from exc

        self._SamplingParams = SamplingParams
        self._LoRARequest = LoRARequest
        self.generation_config = generation_config or VllmGenerationConfig()
        self.lora_request = LoRARequest(lora_name, 1, lora_path) if lora_path is not None else None
        tokenizer_path = tokenizer_name_or_path or model_name_or_path
        if normalize_tokenizer_metadata:
            normalize_tokenizer_dir(tokenizer_path)
        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_path,
            trust_remote_code=trust_remote_code,
        )
        kwargs = dict(llm_kwargs or {})
        kwargs.setdefault("model", model_name_or_path)
        kwargs.setdefault("trust_remote_code", trust_remote_code)
        kwargs.setdefault("tensor_parallel_size", tensor_parallel_size)
        kwargs.setdefault("dtype", dtype)
        if lora_path is not None:
            kwargs.setdefault("enable_lora", True)
            kwargs.setdefault("max_lora_rank", max_lora_rank)
        self.llm = LLM(**kwargs)
        # Optional single-engine micro-batch queue.  Disabled by default so
        # concurrency=1 paths keep the historical single-prompt generate call.
        self._batch_queue: BatchedGenerateQueue | None = None

    def enable_request_batching(
        self,
        *,
        max_batch_size: int = 8,
        max_wait_ms: float = 5.0,
    ) -> BatchedGenerateQueue:
        """Enable coalesced multi-prompt ``LLM.generate`` via a single worker.

        Concurrent ``generate`` callers share one offline generate call at a
        time; prompts that arrive within ``max_wait_ms`` are packed into one
        ``generate_batch(prompts)`` invocation.
        """

        if self._batch_queue is not None:
            return self._batch_queue
        self._batch_queue = BatchedGenerateQueue(
            self.generate_batch,
            max_batch_size=max_batch_size,
            max_wait_ms=max_wait_ms,
            name="vllm_agent_batch_queue",
        )
        return self._batch_queue

    def render_prompt(self, messages: list[dict[str, str]], tools: list[dict[str, Any]]) -> str:
        template_tools = cast(list[dict[Any, Any] | Callable[..., Any]] | None, tools or None)
        # The episode runner emits tool results with the LlamaFactory ShareGPT
        # ``observation`` role.  Qwen / merged_lf chat templates only render the
        # native ``tool`` role into <tool_response>...; an unknown ``observation``
        # role does NOT raise -- the template silently drops that segment, so the
        # model never sees tool outputs and spins until max_turns.  Therefore map
        # observation -> tool FIRST, and only fall back to the raw messages.
        candidates = [_observation_as_tool(messages), messages]
        for candidate in candidates:
            try:
                return str(
                    self.tokenizer.apply_chat_template(
                        candidate,
                        tokenize=False,
                        add_generation_prompt=True,
                        tools=template_tools,
                    )
                )
            except TypeError:
                # Some tokenizer templates do not accept tools=; retry without it
                # after injecting the schema as text.
                try:
                    return str(
                        self.tokenizer.apply_chat_template(
                            _inject_tools_as_system(candidate, tools),
                            tokenize=False,
                            add_generation_prompt=True,
                        )
                    )
                except Exception:
                    continue
            except Exception:
                continue
        return _render_fallback_prompt(messages, tools)

    def generate_batch(
        self,
        prompts: list[str],
        *,
        generation_config: VllmGenerationConfig | None = None,
        seeds: list[int | None] | None = None,
    ) -> list[str]:
        cfg = generation_config or self.generation_config
        if seeds is not None and len(seeds) != len(prompts):
            raise ValueError(
                f"seeds length {len(seeds)} != prompts length {len(prompts)}"
            )
        if seeds is None:
            seed = cfg.seed if cfg.seed is not None else _REQUEST_SEED.get()
            params = self._SamplingParams(
                temperature=cfg.temperature,
                top_p=cfg.top_p,
                max_tokens=cfg.max_tokens,
                stop=cfg.stop,
                seed=seed,
            )
            outputs = self.llm.generate(prompts, params, lora_request=self.lora_request)
        else:
            # Per-prompt SamplingParams so concurrent episodes keep distinct seeds.
            params_list = [
                self._SamplingParams(
                    temperature=cfg.temperature,
                    top_p=cfg.top_p,
                    max_tokens=cfg.max_tokens,
                    stop=cfg.stop,
                    seed=seed if seed is not None else cfg.seed,
                )
                for seed in seeds
            ]
            outputs = self.llm.generate(
                prompts, params_list, lora_request=self.lora_request
            )
        return [out.outputs[0].text for out in outputs]

    async def generate(
        self,
        messages: list[dict[str, str]],
        tools: list[dict[str, Any]],
    ) -> AssistantTurn:
        prompt = self.render_prompt(messages, tools)
        seed = _REQUEST_SEED.get()
        # vLLM offline API is sync.  When request batching is enabled, prompts
        # from concurrent episodes are coalesced into one generate_batch call
        # (single in-flight LLM.generate).  Otherwise keep the historical
        # single-prompt path for default concurrency=1.
        if self._batch_queue is not None:
            text = await self._batch_queue.submit(prompt, seed=seed)
        else:
            texts = await asyncio.to_thread(
                self.generate_batch, [prompt], seeds=[seed]
            )
            text = texts[0]
        return AssistantTurn(turn_index=len(messages), content=text)

    async def aclose_batch_queue(self) -> None:
        if self._batch_queue is not None:
            await self._batch_queue.stop()
            self._batch_queue = None

    def close(self) -> None:
        """Best-effort shutdown for vLLM worker processes after eval."""

        # Prefer ``aclose_batch_queue`` from async callers.  Sync close only
        # drops the reference; the worker exits when the process ends.
        self._batch_queue = None
        for obj in (
            self.llm,
            getattr(self.llm, "llm_engine", None),
            getattr(self.llm, "engine", None),
        ):
            shutdown = getattr(obj, "shutdown", None)
            if callable(shutdown):
                with suppress(Exception):
                    shutdown()
        with suppress(Exception):
            import torch.distributed as dist

            if dist.is_available() and dist.is_initialized():
                dist.destroy_process_group()


def _observation_as_tool(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    """Map LlamaFactory ShareGPT ``observation`` role to HF/Qwen ``tool`` role."""

    return [
        {**msg, "role": "tool"} if msg.get("role") == "observation" else dict(msg)
        for msg in messages
    ]


def _inject_tools_as_system(
    messages: list[dict[str, str]],
    tools: list[dict[str, Any]],
) -> list[dict[str, str]]:
    if not tools:
        return messages
    import json

    system = {
        "role": "system",
        "content": "可用工具(JSON Schema):\n" + json.dumps(tools, ensure_ascii=False),
    }
    if messages and messages[0].get("role") == "system":
        first = dict(messages[0])
        first["content"] = f"{system['content']}\n\n{first.get('content', '')}"
        return [first, *messages[1:]]
    return [system, *messages]


def _render_fallback_prompt(messages: list[dict[str, str]], tools: list[dict[str, Any]]) -> str:
    """Last-resort deterministic prompt renderer for server eval robustness.

    This is not the preferred path (the chat template should normally render),
    but it prevents eval jobs from crashing on templates that reject LF's
    ``observation`` role.  The XML action contract remains visible verbatim.
    """

    import json

    chunks: list[str] = []
    if tools:
        chunks.append("<tools>\n" + json.dumps(tools, ensure_ascii=False) + "\n</tools>")
    role_name = {
        "system": "system",
        "user": "user",
        "assistant": "assistant",
        "observation": "tool_observation",
        "tool": "tool_observation",
    }
    for msg in messages:
        role = role_name.get(msg.get("role", ""), str(msg.get("role", "unknown")))
        chunks.append(f"<{role}>\n{msg.get('content', '')}\n</{role}>")
    chunks.append("<assistant>\n")
    return "\n".join(chunks)


__all__ = [
    "VllmAgentBackend",
    "VllmGenerationConfig",
    "reset_request_seed",
    "set_request_seed",
]
