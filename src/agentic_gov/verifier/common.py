"""Shared helpers for Phase 2 verifier modules."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def read_value(source: Any, key: str, default: Any = None) -> Any:
    """Read ``key`` from a mapping-like or object-like value."""

    if isinstance(source, Mapping):
        return source.get(key, default)
    return getattr(source, key, default)


def read_mapping(source: Any, key: str) -> Mapping[str, Any]:
    value = read_value(source, key, {})
    return value if isinstance(value, Mapping) else {}


def read_sequence(source: Any, key: str) -> Sequence[Any]:
    value = read_value(source, key, [])
    return value if isinstance(value, Sequence) and not isinstance(value, str) else []


def trajectory_turns(trajectory: Any) -> list[Any]:
    turns = read_value(trajectory, "turns", [])
    if not isinstance(turns, Sequence) or isinstance(turns, str):
        return []
    return list(turns)


def turn_role(turn: Any) -> str | None:
    role = read_value(turn, "role")
    return role if isinstance(role, str) else None


def turn_text(turn: Any) -> str:
    for key in ("content", "raw_output"):
        value = read_value(turn, key)
        if isinstance(value, str):
            return value
    parsed = read_value(turn, "parsed")
    if isinstance(parsed, Mapping):
        for key in ("content", "text"):
            value = parsed.get(key)
            if isinstance(value, str):
                return value
    return ""


def assistant_messages(trajectory: Any) -> list[str]:
    messages: list[str] = []
    for turn in trajectory_turns(trajectory):
        if turn_role(turn) != "assistant":
            continue
        text = turn_text(turn).strip()
        if text:
            messages.append(text)
    return messages


def json_now() -> str:
    return datetime.now(tz=UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def load_json_document(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a single JSON object")
    return payload


def dump_json_document(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def append_jsonl(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")


def iter_json_files(directory: Path) -> Iterable[Path]:
    if not directory.exists():
        return ()
    return sorted(path for path in directory.glob("*.json") if path.is_file())
