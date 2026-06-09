"""Adjudicator cache keyed by request hash.

The wrapper is intentionally tiny: it preserves the Phase 2 adjudicator API and
only memoizes JSON-serializable responses.  A disk path may be supplied for RL
rollout reuse; tests can use the in-memory default.
"""

from __future__ import annotations

import hashlib
import json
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
    """Memoizing adapter for any Phase 2-compatible adjudicator."""

    def __init__(self, inner: AdjudicatorClient, cache_path: Path | None = None) -> None:
        self.inner = inner
        self.cache_path = cache_path
        self._cache: dict[str, dict[str, Any]] = {}
        if cache_path is not None and cache_path.exists():
            raw = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self._cache = {str(key): dict(value) for key, value in raw.items()}

    def adjudicate(self, request: AdjudicatorRequest) -> dict[str, Any]:
        key = adjudicator_request_hash(request)
        if key in self._cache:
            return self._cache[key]
        response = self.inner.adjudicate(request)
        self._cache[key] = response
        if self.cache_path is not None:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(
                json.dumps(self._cache, ensure_ascii=False, indent=2, sort_keys=True),
                encoding="utf-8",
            )
        return response
