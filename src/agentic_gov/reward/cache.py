"""Adjudicator cache keyed by request hash.

The wrapper preserves the Phase 2 adjudicator API while making the cache safe
for Phase 6 async rollout reward calls that run in worker threads.
"""

from __future__ import annotations

import atexit
import copy
import hashlib
import json
import threading
from pathlib import Path
from typing import Any

from agentic_gov.verifier.adjudicator import AdjudicatorRequest
from agentic_gov.verifier.hybrid import AdjudicatorClient


def adjudicator_request_hash(request: AdjudicatorRequest) -> str:
    payload = {
        "system_prompt": request.system_prompt,
        "user_prompt": request.user_prompt,
        "required_keys": list(request.required_keys),
    }
    return (
        "sha256:"
        + hashlib.sha256(
            json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()
    )


class CachedAdjudicator:
    """Thread-safe memoizing adapter for any Phase 2-compatible adjudicator.

    ``rollout_spec`` moves reward computation into ``asyncio.to_thread``.  That
    means multiple trajectories can share one adjudicator wrapper concurrently.
    Guard both the in-memory dict and on-disk flushes so cache files cannot be
    corrupted by racing whole-file writes.
    """

    def __init__(
        self,
        inner: AdjudicatorClient,
        cache_path: Path | None = None,
        *,
        flush_every: int = 1,
    ) -> None:
        self.inner = inner
        self.cache_path = cache_path
        self.flush_every = max(0, flush_every)
        self._cache: dict[str, dict[str, Any]] = {}
        self._dirty_writes = 0
        self._requests_total = 0
        self._cache_hits = 0
        self._cache_misses = 0
        self._live_calls = 0
        self._failures = 0
        self._local_fallback_after_error = 0
        self._lock = threading.RLock()
        if cache_path is not None and cache_path.exists():
            raw = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self._cache = {str(key): dict(value) for key, value in raw.items()}
        if cache_path is not None and self.flush_every != 1:
            atexit.register(self.flush)

    def adjudicate(self, request: AdjudicatorRequest) -> dict[str, Any]:
        key = adjudicator_request_hash(request)
        with self._lock:
            self._requests_total += 1
            cached = self._cache.get(key)
            if cached is not None:
                self._cache_hits += 1
                return copy.deepcopy(cached)
            self._cache_misses += 1

        # Do the external LLM call outside the lock so other cache hits are not
        # blocked behind a slow network request.  A duplicate concurrent miss is
        # acceptable; the last identical key write wins.
        try:
            response = dict(self.inner.adjudicate(request))
        except Exception:
            with self._lock:
                self._failures += 1
                self._local_fallback_after_error += 1
            raise

        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                return copy.deepcopy(cached)
            self._live_calls += 1
            self._cache[key] = copy.deepcopy(response)
            self._dirty_writes += 1
            if self.cache_path is not None and (
                self.flush_every == 1
                or (self.flush_every > 1 and self._dirty_writes >= self.flush_every)
            ):
                self._flush_locked()
            return copy.deepcopy(response)

    def flush(self) -> None:
        """Persist pending cache entries with an atomic replace."""

        with self._lock:
            self._flush_locked()

    def stats(self) -> dict[str, Any]:
        """Return run-local cache and provider-usage telemetry."""

        with self._lock:
            usage_totals: dict[str, int] = {}
            by_hypothesis: dict[str, int] = {}
            by_result_shape: dict[str, int] = {}
            failures = self._failures
            local_fallback_after_error = self._local_fallback_after_error
            for response in self._cache.values():
                usage = response.get("usage")
                if isinstance(usage, dict):
                    for key, value in usage.items():
                        if isinstance(value, int):
                            usage_totals[key] = usage_totals.get(key, 0) + value
                result = response.get("result")
                if isinstance(result, dict):
                    hyp = result.get("hypothesis_id") or result.get("slot_id")
                    if isinstance(hyp, str) and hyp:
                        by_hypothesis[hyp] = by_hypothesis.get(hyp, 0) + 1
                    if "final_hit" in result and not (
                        result.get("hypothesis_id") or result.get("slot_id")
                    ):
                        by_result_shape["p02_like"] = by_result_shape.get("p02_like", 0) + 1
                    if result.get("local_fallback_after_error"):
                        local_fallback_after_error += 1
                if response.get("error") or response.get("failure"):
                    failures += 1
            return {
                "requests_total": self._requests_total,
                "cache_entries": len(self._cache),
                "cache_hits": self._cache_hits,
                "cache_misses": self._cache_misses,
                "live_calls": self._live_calls,
                "usage": usage_totals,
                "by_hypothesis": by_hypothesis,
                "by_result_shape": by_result_shape,
                "failures": failures,
                "local_fallback_after_error": local_fallback_after_error,
                "cache_path": str(self.cache_path) if self.cache_path is not None else None,
            }

    def _flush_locked(self) -> None:
        if self.cache_path is None or self._dirty_writes == 0:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.cache_path.with_name(f"{self.cache_path.name}.tmp")
        tmp_path.write_text(
            json.dumps(self._cache, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        tmp_path.replace(self.cache_path)
        self._dirty_writes = 0
