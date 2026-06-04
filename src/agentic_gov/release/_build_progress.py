"""Per-item resume cache + progress log for Stream③/④/⑤ release builders.

Mirrors the Stage D ``progress.jsonl`` pattern: every long-running, per-item
production step writes one append-only progress row, and the item's payload is
cached on disk so a later ``--resume`` invocation can skip work that already
finished successfully.

Layout under ``work_dir`` (typically ``<stream_out_dir>/.build``)::

    progress.jsonl       append-only events, one JSON per line
    items/<sha256>.json  one file per cached item, schema:
                         {"key": <str>, "payload": <any>, "meta": <obj>}

The helper is intentionally tiny: callers decide the cache key, the payload
shape, and the event metadata. There is no schema enforcement so the same
helper can hold an LLM judge response, a built task row, or a Stream⑤ row.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any


class BuildProgress:
    """Append-only progress log + per-item payload cache."""

    def __init__(self, work_dir: Path | str, *, resume: bool) -> None:
        self._work_dir = Path(work_dir)
        self._items_dir = self._work_dir / "items"
        self._progress_path = self._work_dir / "progress.jsonl"
        self._resume = bool(resume)
        self._work_dir.mkdir(parents=True, exist_ok=True)
        self._items_dir.mkdir(parents=True, exist_ok=True)
        # Reuse counters survive across restarts only conceptually; what matters
        # is which cache entries already exist on disk.
        self._reused = 0
        self._produced = 0

    @property
    def work_dir(self) -> Path:
        return self._work_dir

    @property
    def progress_path(self) -> Path:
        return self._progress_path

    def start(self, event: str, **meta: Any) -> None:
        """Write a stream-start event with caller-supplied metadata."""
        record = {
            "event": event,
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "resume": self._resume,
            **meta,
        }
        self._append(record)

    def get(self, key: str) -> dict[str, Any] | None:
        """Return the cached payload for ``key`` or ``None`` if absent.

        Always returns ``None`` when resume is disabled even if a stale cache
        file is present; in that case the caller should overwrite via ``put``.
        """
        if not self._resume:
            return None
        path = self._item_path(key)
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None
        if not isinstance(data, dict) or data.get("key") != key:
            return None
        payload = data.get("payload")
        if payload is None:
            return None
        self._reused += 1
        return payload if isinstance(payload, dict) else {"value": payload}

    def get_value(self, key: str) -> Any:
        """Like ``get`` but returns the raw payload (any JSON type) or None."""
        if not self._resume:
            return None
        path = self._item_path(key)
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None
        if not isinstance(data, dict) or data.get("key") != key:
            return None
        if "payload" not in data:
            return None
        self._reused += 1
        return data["payload"]

    def put(self, key: str, payload: Any, **meta: Any) -> None:
        """Persist ``payload`` for ``key`` and append a progress row."""
        path = self._item_path(key)
        tmp = path.with_suffix(path.suffix + ".tmp")
        body = {"key": key, "payload": payload, "meta": meta}
        tmp.write_text(json.dumps(body, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
        self._produced += 1
        record = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "key": key,
            "status": meta.get("status", "ok"),
            **{k: v for k, v in meta.items() if k != "status"},
        }
        self._append(record)

    def fail(self, key: str, error: BaseException | str, **meta: Any) -> None:
        """Append a failed item row without caching a payload."""
        record = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "key": key,
            "status": "failed",
            "error_type": type(error).__name__ if isinstance(error, BaseException) else "error",
            "error": str(error),
            **meta,
        }
        self._append(record)

    def note(self, **meta: Any) -> None:
        """Append a free-form progress row (e.g., a summary or error)."""
        record = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            **meta,
        }
        self._append(record)

    def counters(self) -> dict[str, int]:
        return {"reused": self._reused, "produced": self._produced}

    # ------------------------------------------------------------------
    def _append(self, record: dict[str, Any]) -> None:
        with self._progress_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _item_path(self, key: str) -> Path:
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        return self._items_dir / f"{digest}.json"
