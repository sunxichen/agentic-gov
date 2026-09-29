"""Concurrency limiter adapters for reward adjudication.

``ADJUDICATOR_MAX_CONCURRENCY`` is intentionally applied at the live
adjudicator boundary, not around the whole reward computation.  This keeps local
NLI/deterministic reward work from queueing behind slow LLM judge calls.
"""

from __future__ import annotations

import threading
from typing import Any

from agentic_gov.verifier.adjudicator import AdjudicatorRequest
from agentic_gov.verifier.hybrid import AdjudicatorClient


class LimitedAdjudicator:
    """Thread-safe sync adapter limiting concurrent inner ``adjudicate`` calls."""

    def __init__(self, inner: AdjudicatorClient, max_concurrency: int) -> None:
        if max_concurrency <= 0:
            raise ValueError(f"max_concurrency must be positive, got {max_concurrency}")
        self.inner = inner
        self.max_concurrency = max_concurrency
        self._semaphore = threading.BoundedSemaphore(max_concurrency)

    def adjudicate(self, request: AdjudicatorRequest) -> dict[str, Any]:
        with self._semaphore:
            return dict(self.inner.adjudicate(request))


__all__ = ["LimitedAdjudicator"]
