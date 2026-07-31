"""Frozen vLLM-backed user simulator for Phase 4 eval and Phase 6 rollout."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from typing import Any

from agentic_gov.runtime.batch_generate_queue import BatchedGenerateQueue
from agentic_gov.runtime.tokenizer_config import normalize_tokenizer_dir


@dataclass(slots=True)
class SimulatorGenerationConfig:
    temperature: float = 0.6
    top_p: float = 0.9
    max_tokens: int = 512
    stop: list[str] | None = None


class FrozenSimulatorBackend:
    """vLLM implementation of ``SimulatorBackend`` for a frozen Qwen3-4B SFT checkpoint."""

    def __init__(
        self,
        *,
        model_name_or_path: str,
        lora_path: str | None = None,
        tokenizer_name_or_path: str | None = None,
        lora_name: str = "simulator_sft",
        max_lora_rank: int = 64,
        tensor_parallel_size: int = 1,
        dtype: str = "bfloat16",
        trust_remote_code: bool = True,
        normalize_tokenizer_metadata: bool = True,
        generation_config: SimulatorGenerationConfig | None = None,
        llm_kwargs: dict[str, Any] | None = None,
    ) -> None:
        try:
            from transformers import AutoTokenizer
            from vllm import LLM, SamplingParams
            from vllm.lora.request import LoRARequest
        except ImportError as exc:  # pragma: no cover - server-only dependency
            raise RuntimeError(
                "FrozenSimulatorBackend requires `vllm` and `transformers` in the CUDA env."
            ) from exc

        self._SamplingParams = SamplingParams
        self._LoRARequest = LoRARequest
        self.generation_config = generation_config or SimulatorGenerationConfig()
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
        self._batch_queue: BatchedGenerateQueue | None = None

    def enable_request_batching(
        self,
        *,
        max_batch_size: int = 8,
        max_wait_ms: float = 5.0,
    ) -> BatchedGenerateQueue:
        """Enable coalesced multi-prompt generate via a single offline call."""

        if self._batch_queue is not None:
            return self._batch_queue
        self._batch_queue = BatchedGenerateQueue(
            self.generate_batch,
            max_batch_size=max_batch_size,
            max_wait_ms=max_wait_ms,
            name="vllm_simulator_batch_queue",
        )
        return self._batch_queue

    def render_prompt(self, task: Any, history: list[dict[str, str]]) -> str:
        return render_simulator_prompt(task, history, tokenizer=getattr(self, "tokenizer", None))

    def generate_batch(
        self,
        prompts: list[str],
        *,
        generation_config: SimulatorGenerationConfig | None = None,
        seeds: list[int | None] | None = None,
    ) -> list[str]:
        from agentic_gov.runtime.vllm_backend import _REQUEST_SEED

        cfg = generation_config or self.generation_config
        if seeds is not None and len(seeds) != len(prompts):
            raise ValueError(
                f"seeds length {len(seeds)} != prompts length {len(prompts)}"
            )
        if seeds is None:
            seed = _REQUEST_SEED.get()
            params = self._SamplingParams(
                temperature=cfg.temperature,
                top_p=cfg.top_p,
                max_tokens=cfg.max_tokens,
                stop=cfg.stop,
                seed=seed,
            )
            outputs = self.llm.generate(prompts, params, lora_request=self.lora_request)
        else:
            params_list = [
                self._SamplingParams(
                    temperature=cfg.temperature,
                    top_p=cfg.top_p,
                    max_tokens=cfg.max_tokens,
                    stop=cfg.stop,
                    seed=seed,
                )
                for seed in seeds
            ]
            outputs = self.llm.generate(
                prompts, params_list, lora_request=self.lora_request
            )
        return [_clean_user_reply(out.outputs[0].text) for out in outputs]

    async def respond(self, task: Any, history: list[dict[str, str]]) -> str:
        from agentic_gov.runtime.vllm_backend import _REQUEST_SEED

        prompt = self.render_prompt(task, history)
        seed = _REQUEST_SEED.get()
        if self._batch_queue is not None:
            return await self._batch_queue.submit(prompt, seed=seed)
        texts = await asyncio.to_thread(self.generate_batch, [prompt], seeds=[seed])
        return texts[0]

    async def aclose_batch_queue(self) -> None:
        if self._batch_queue is not None:
            await self._batch_queue.stop()
            self._batch_queue = None


def render_simulator_prompt(
    task: Any,
    history: list[dict[str, str]],
    *,
    tokenizer: Any | None = None,
) -> str:
    """Render frozen simulator prompt.

    This function is dependency-free and unit-testable; ``FrozenSimulatorBackend``
    delegates to it before calling vLLM.
    """

    system = _system_prompt(task)
    messages = [{"role": "system", "content": system}, *_normalize_history(history)]
    if tokenizer is not None:
        try:
            return str(
                tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
        except Exception:
            pass
    return _fallback_render(messages)


def _system_prompt(task: Any) -> str:
    persona = _dump(_read_value(task, "persona", {}))
    hidden_truth = _dump(_read_value(task, "hidden_truth", {}))
    reveal_policy = _dump(_read_value(task, "reveal_policy", {}))
    opening_message = _read_value(task, "opening_message", "")
    return (
        "你是政务服务对话中的办事群众。你的身份和背景信息如下：\n\n"
        "【人物画像】\n"
        f"{json.dumps(persona, ensure_ascii=False, indent=2)}\n\n"
        "【你掌握的真实信息】\n"
        f"{json.dumps(hidden_truth, ensure_ascii=False, indent=2)}\n\n"
        "【信息释放规则】\n"
        f"{json.dumps(reveal_policy, ensure_ascii=False, indent=2)}\n\n"
        "【开场意图】\n"
        f"{opening_message}\n\n"
        "【行为约束】\n"
        "1. 只输出你（用户）的下一句话\n"
        "2. 按信息释放规则控制什么时候告诉对方什么信息\n"
        "3. 保持人物画像的说话风格和耐心程度\n"
        "4. 不要解释你的行为，不要输出元信息\n"
        "5. 如果对方没问到某信息，不要主动透露\n"
    )


def _normalize_history(history: list[dict[str, str]]) -> list[dict[str, str]]:
    """Keep only dialogue turns visible to the simulator and merge same-role runs."""

    normalized: list[dict[str, str]] = []
    for msg in history:
        role = msg.get("role", "")
        if role not in {"user", "assistant"}:
            continue
        content = msg.get("content", "")
        if normalized and normalized[-1]["role"] == role:
            normalized[-1] = {
                "role": role,
                "content": normalized[-1]["content"] + "\n" + content,
            }
        else:
            normalized.append({"role": role, "content": content})
    return normalized


def _fallback_render(messages: list[dict[str, str]]) -> str:
    chunks: list[str] = []
    for msg in messages:
        role = msg.get("role", "unknown")
        chunks.append(f"<{role}>\n{msg.get('content', '')}\n</{role}>")
    chunks.append("<user>\n")
    return "\n".join(chunks)


def _clean_user_reply(text: str) -> str:
    stripped = text.strip()
    # Some chat templates may include a role marker in generated text.
    for prefix in ("<user>", "用户：", "用户:"):
        if stripped.startswith(prefix):
            stripped = stripped[len(prefix) :].strip()
    if stripped.endswith("</user>"):
        stripped = stripped[: -len("</user>")].strip()
    return stripped


def _dump(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return value
    if hasattr(value, "__dict__"):
        return {
            key: item
            for key, item in vars(value).items()
            if not key.startswith("_") and not callable(item)
        }
    return value


def _read_value(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


__all__ = ["FrozenSimulatorBackend", "SimulatorGenerationConfig", "render_simulator_prompt"]
