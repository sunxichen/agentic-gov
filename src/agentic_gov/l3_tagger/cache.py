"""U9 two-layer cache (memory LRU + on-disk shard) with privacy guard.

Decision 2026-05-02 (Q4):

* Cache key MUST include normalized_text_hash + model_id + model_file_sha256[:16]
  + backend_version + alignment_version + threshold_version. The key never
  contains raw text.
* On-disk values store ONLY hash, probs/logits, labels, versions, timestamp.
  Raw text is excluded by default. Setting ``AGENTIC_GOV_U9_CACHE_DEBUG_RAW=1``
  is required to allow callers to attach raw text — used for debugging only.
* Env knobs:
    AGENTIC_GOV_U9_CACHE      = memory_only | disk | off   (default: disk)
    AGENTIC_GOV_U9_CACHE_DIR  = override on-disk shard dir
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import unicodedata
from collections import OrderedDict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

_DEFAULT_CACHE_DIR = Path(".cache") / "u9_l3_tagger"
_MEM_CAPACITY_DEFAULT = 4096


def normalize_text(text: str) -> str:
    """Stable canonical form used for hashing — no raw text leaves this module."""
    return unicodedata.normalize("NFKC", text).strip()


def hash_text(text: str) -> str:
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def derive_key(
    *,
    text: str,
    model_id: str,
    model_file_sha256_prefix: str,
    backend_version: str,
    alignment_version: str,
    threshold_version: str,
    extra: Iterable[tuple[str, str]] = (),
) -> str:
    """Derive deterministic cache key. Raw text never enters the key directly."""
    parts = [
        ("text_sha256", hash_text(text)),
        ("model_id", model_id),
        ("model_file_sha256", model_file_sha256_prefix),
        ("backend_version", backend_version),
        ("alignment_version", alignment_version),
        ("threshold_version", threshold_version),
        *list(extra),
    ]
    payload = "|".join(f"{k}={v}" for k, v in parts)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class _LRU:
    def __init__(self, capacity: int = _MEM_CAPACITY_DEFAULT) -> None:
        self._capacity = capacity
        self._data: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            value = self._data.get(key)
            if value is None:
                return None
            self._data.move_to_end(key)
            return dict(value)

    def put(self, key: str, value: dict[str, Any]) -> None:
        with self._lock:
            if key in self._data:
                self._data.move_to_end(key)
            self._data[key] = dict(value)
            while len(self._data) > self._capacity:
                self._data.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()

    def __len__(self) -> int:
        return len(self._data)


class TaggerCache:
    """Two-layer cache (memory + optional on-disk shard)."""

    def __init__(
        self,
        *,
        mode: str | None = None,
        disk_dir: Path | None = None,
        debug_allow_raw: bool | None = None,
    ) -> None:
        self.mode = (mode or os.environ.get("AGENTIC_GOV_U9_CACHE", "disk")).lower()
        if self.mode not in {"memory_only", "disk", "off"}:
            raise ValueError(f"unknown AGENTIC_GOV_U9_CACHE mode: {self.mode!r}")
        env_dir = os.environ.get("AGENTIC_GOV_U9_CACHE_DIR")
        self.disk_dir = (
            disk_dir if disk_dir is not None else (Path(env_dir) if env_dir else _DEFAULT_CACHE_DIR)
        )
        if debug_allow_raw is None:
            debug_allow_raw = os.environ.get("AGENTIC_GOV_U9_CACHE_DEBUG_RAW") == "1"
        self.debug_allow_raw = bool(debug_allow_raw)
        self._mem = _LRU()
        self.hits = 0
        self.misses = 0
        if self.mode == "disk":
            self.disk_dir.mkdir(parents=True, exist_ok=True)

    def _shard_path(self, namespace: str, key: str) -> Path:
        return self.disk_dir / namespace / f"{key[:2]}" / f"{key}.json"

    def get(self, namespace: str, key: str) -> dict[str, Any] | None:
        if self.mode == "off":
            self.misses += 1
            return None
        full = f"{namespace}:{key}"
        cached = self._mem.get(full)
        if cached is not None:
            self.hits += 1
            return cached
        if self.mode == "disk":
            path = self._shard_path(namespace, key)
            if path.exists():
                try:
                    raw = json.loads(path.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    self.misses += 1
                    return None
                if not isinstance(raw, dict):
                    self.misses += 1
                    return None
                payload: dict[str, Any] = raw
                self._mem.put(full, payload)
                self.hits += 1
                return payload
        self.misses += 1
        return None

    def put(self, namespace: str, key: str, value: dict[str, Any]) -> None:
        if self.mode == "off":
            return
        sanitized = self._strip_raw_text(value)
        sanitized.setdefault("cached_at", time.time())
        full = f"{namespace}:{key}"
        self._mem.put(full, sanitized)
        if self.mode == "disk":
            path = self._shard_path(namespace, key)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(sanitized, ensure_ascii=False), encoding="utf-8")

    def _strip_raw_text(self, value: dict[str, Any]) -> dict[str, Any]:
        if self.debug_allow_raw:
            return dict(value)
        cleaned: dict[str, Any] = {}
        for k, v in value.items():
            if k in {"text", "raw_text", "content"}:
                continue
            cleaned[k] = v
        return cleaned

    def stats(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "memory_entries": len(self._mem),
            "hits": self.hits,
            "misses": self.misses,
        }

    def clear(self) -> None:
        """Purge memory + hit/miss counters AND on-disk shards.

        Reviewer 2026-05-03 B2: previously clear() only reset memory and
        counters, leaving JSON shards on disk. That made the sanity script's
        "cold batch" appear ~30x faster than reality because cached entries
        still satisfied lookups. Now disk shards are removed when mode=disk.
        """
        import contextlib
        import shutil

        self._mem.clear()
        self.hits = 0
        self.misses = 0
        if self.mode == "disk" and self.disk_dir.exists():
            for child in list(self.disk_dir.iterdir()):
                if child.is_dir():
                    shutil.rmtree(child, ignore_errors=True)
                else:
                    with contextlib.suppress(OSError):
                        child.unlink()
