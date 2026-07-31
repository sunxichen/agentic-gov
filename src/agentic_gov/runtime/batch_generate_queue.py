"""Single-engine micro-batch queue for offline vLLM generate.

Concurrent episode runners submit individual prompts.  A single worker
coalesces pending prompts into one ``generate_fn(prompts)`` call so the
underlying offline ``LLM.generate`` is never invoked concurrently on the
same engine, while still achieving true multi-prompt batches.
"""

from __future__ import annotations

import asyncio
import inspect
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

# generate_fn(prompts) or generate_fn(prompts, seeds=...) -> texts
GenerateFn = Callable[..., list[str]]


def generate_fn_accepts_seeds(generate_fn: GenerateFn) -> bool:
    """True when generate_fn can take a ``seeds=`` keyword argument."""
    try:
        signature = inspect.signature(generate_fn)
    except (TypeError, ValueError):
        return False
    parameters = signature.parameters
    if "seeds" in parameters:
        return True
    return any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
    )


def invoke_generate_fn(
    generate_fn: GenerateFn,
    prompts: list[str],
    seeds: list[int | None],
) -> list[str]:
    """Call generate_fn with seeds only when supported.

    Fail closed if any seed is non-None but the callee cannot accept ``seeds=`` —
    never silently drop a seed binding.
    """
    accepts_seeds = generate_fn_accepts_seeds(generate_fn)
    has_bound_seed = any(seed is not None for seed in seeds)
    if has_bound_seed and not accepts_seeds:
        raise TypeError(
            "generate_fn does not accept seeds= but one or more non-None seeds were "
            "submitted; refuse to drop seed bindings"
        )
    if accepts_seeds:
        return generate_fn(prompts, seeds=seeds)
    return generate_fn(prompts)


@dataclass(slots=True)
class BatchQueueStats:
    """Observability counters for batch coalescing."""

    n_submits: int = 0
    n_batches: int = 0
    n_items: int = 0
    max_batch_size: int = 0
    batch_sizes: list[int] = field(default_factory=list)

    def record_batch(self, size: int) -> None:
        self.n_batches += 1
        self.n_items += size
        self.max_batch_size = max(self.max_batch_size, size)
        # Cap history to keep reports small under long runs.
        if len(self.batch_sizes) < 256:
            self.batch_sizes.append(size)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_submits": self.n_submits,
            "n_batches": self.n_batches,
            "n_items": self.n_items,
            "max_batch_size": self.max_batch_size,
            "mean_batch_size": (self.n_items / self.n_batches) if self.n_batches else 0.0,
        }


class BatchedGenerateQueue:
    """Async request coalescer with a single in-flight generate call."""

    def __init__(
        self,
        generate_fn: GenerateFn,
        *,
        max_batch_size: int = 8,
        max_wait_ms: float = 5.0,
        name: str = "batch_queue",
    ) -> None:
        if max_batch_size < 1:
            raise ValueError(f"max_batch_size must be >= 1, got {max_batch_size}")
        if max_wait_ms < 0:
            raise ValueError(f"max_wait_ms must be >= 0, got {max_wait_ms}")
        self._generate_fn = generate_fn
        self._max_batch_size = max_batch_size
        self._max_wait_s = max_wait_ms / 1000.0
        self._name = name
        self._queue: asyncio.Queue[tuple[str, int | None, asyncio.Future[str]] | None] = (
            asyncio.Queue()
        )
        self._worker: asyncio.Task[None] | None = None
        self._closed = False
        self.stats = BatchQueueStats()
        # Serialize generate_fn even if a caller somehow double-starts workers.
        self._generate_lock = asyncio.Lock()

    @property
    def max_batch_size(self) -> int:
        return self._max_batch_size

    async def start(self) -> None:
        if self._worker is not None and not self._worker.done():
            return
        self._closed = False
        self._worker = asyncio.create_task(self._run_worker(), name=f"{self._name}_worker")

    async def stop(self) -> None:
        self._closed = True
        if self._worker is None:
            return
        await self._queue.put(None)
        try:
            await self._worker
        finally:
            self._worker = None

    async def submit(self, prompt: str, *, seed: int | None = None) -> str:
        if self._closed:
            raise RuntimeError(f"{self._name} is closed")
        if self._worker is None or self._worker.done():
            await self.start()
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[str] = loop.create_future()
        self.stats.n_submits += 1
        await self._queue.put((prompt, seed, fut))
        return await fut

    async def _run_worker(self) -> None:
        while True:
            first = await self._queue.get()
            if first is None:
                # Drain any trailing None markers; exit when queue empty of work.
                return
            batch: list[tuple[str, int | None, asyncio.Future[str]]] = [first]
            deadline = time.monotonic() + self._max_wait_s
            while len(batch) < self._max_batch_size:
                timeout = deadline - time.monotonic()
                if timeout <= 0:
                    # Non-blocking drain of anything already queued.
                    while len(batch) < self._max_batch_size:
                        try:
                            item = self._queue.get_nowait()
                        except asyncio.QueueEmpty:
                            break
                        if item is None:
                            # Re-queue stop so outer loop exits after this batch.
                            await self._queue.put(None)
                            break
                        batch.append(item)
                    break
                try:
                    item = await asyncio.wait_for(self._queue.get(), timeout=timeout)
                except TimeoutError:
                    break
                if item is None:
                    await self._queue.put(None)
                    break
                batch.append(item)

            prompts = [prompt for prompt, _seed, _fut in batch]
            seeds = [seed for _prompt, seed, _fut in batch]
            try:
                async with self._generate_lock:
                    texts = await asyncio.to_thread(
                        invoke_generate_fn, self._generate_fn, prompts, seeds
                    )
                if len(texts) != len(prompts):
                    raise RuntimeError(
                        f"{self._name}: generate_fn returned {len(texts)} texts "
                        f"for {len(prompts)} prompts"
                    )
                self.stats.record_batch(len(prompts))
                for (_prompt, _seed, fut), text in zip(batch, texts, strict=True):
                    if not fut.done():
                        fut.set_result(text)
            except Exception as exc:
                for _prompt, _seed, fut in batch:
                    if not fut.done():
                        fut.set_exception(exc)


__all__ = [
    "BatchQueueStats",
    "BatchedGenerateQueue",
    "GenerateFn",
    "generate_fn_accepts_seeds",
    "invoke_generate_fn",
]
