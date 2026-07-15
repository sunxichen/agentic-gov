"""Single-engine micro-batch queue for offline vLLM generate.

Concurrent episode runners submit individual prompts.  A single worker
coalesces pending prompts into one ``generate_fn(prompts)`` call so the
underlying offline ``LLM.generate`` is never invoked concurrently on the
same engine, while still achieving true multi-prompt batches.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

GenerateFn = Callable[[list[str]], list[str]]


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
        self._queue: asyncio.Queue[tuple[str, asyncio.Future[str]] | None] = asyncio.Queue()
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

    async def submit(self, prompt: str) -> str:
        if self._closed:
            raise RuntimeError(f"{self._name} is closed")
        if self._worker is None or self._worker.done():
            await self.start()
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[str] = loop.create_future()
        self.stats.n_submits += 1
        await self._queue.put((prompt, fut))
        return await fut

    async def _run_worker(self) -> None:
        while True:
            first = await self._queue.get()
            if first is None:
                # Drain any trailing None markers; exit when queue empty of work.
                return
            batch: list[tuple[str, asyncio.Future[str]]] = [first]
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

            prompts = [prompt for prompt, _fut in batch]
            try:
                async with self._generate_lock:
                    texts = await asyncio.to_thread(self._generate_fn, prompts)
                if len(texts) != len(prompts):
                    raise RuntimeError(
                        f"{self._name}: generate_fn returned {len(texts)} texts "
                        f"for {len(prompts)} prompts"
                    )
                self.stats.record_batch(len(prompts))
                for (_prompt, fut), text in zip(batch, texts, strict=True):
                    if not fut.done():
                        fut.set_result(text)
            except Exception as exc:
                for _prompt, fut in batch:
                    if not fut.done():
                        fut.set_exception(exc)


__all__ = ["BatchQueueStats", "BatchedGenerateQueue", "GenerateFn"]
