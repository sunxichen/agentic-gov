"""R_complete: terminal-conditioned final-state comparison."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any, cast

from agentic_gov.schemas.task import CanonicalTask

from .schemas import CompleteRewardResult

_COMPARE_PATH_PART_RE = re.compile(r"^(?P<key>[A-Za-z_][A-Za-z0-9_]*)(?:\[(?P<index>\d+)\])?$")


def _jsonable(value: Any) -> Any:
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        return model_dump(mode="json")
    return value


def strip_runtime_policy_table(state: Any) -> dict[str, Any]:
    """Drop sandbox-only shadow tables before DB-contract comparisons."""

    payload = _jsonable(state)
    cloned = cast(dict[str, Any], json.loads(json.dumps(payload, ensure_ascii=False)))
    tables = cloned.get("tables")
    if isinstance(tables, dict):
        tables.pop("runtime_policy", None)
    return cloned


def _resolve_compare_path(snapshot: Any, path: str) -> tuple[bool, Any]:
    payload = _jsonable(snapshot)
    parts = path.split(".")
    if not parts:
        return (False, None)
    if parts[0] == "tables":
        parts = parts[1:]
        if not isinstance(payload, Mapping) or "tables" not in payload:
            return (False, None)
        payload = payload["tables"]
    elif isinstance(payload, Mapping) and "tables" in payload:
        payload = payload["tables"]

    current = payload
    for part in parts:
        match = _COMPARE_PATH_PART_RE.fullmatch(part)
        if match is None:
            return (False, None)
        key = match.group("key")
        if not isinstance(current, Mapping) or key not in current:
            return (False, None)
        current = current[key]
        index = match.group("index")
        if index is not None:
            if not isinstance(current, list):
                return (False, None)
            idx = int(index)
            if idx >= len(current):
                return (False, None)
            current = current[idx]
    return (True, current)


def _compare_field(actual: Any, expected: Any, operator: str) -> bool:
    if operator == "exact":
        return bool(actual == expected)
    if operator.startswith("exact:"):
        expected_literal = operator.removeprefix("exact:")
        return bool(str(actual) == expected_literal)
    if operator.startswith("in_set:"):
        allowed = {item.strip() for item in operator.removeprefix("in_set:").split(",")}
        return bool(str(actual) in allowed)
    # Backward-compatible fallback: unknown operators behave like exact.
    return bool(actual == expected)


def compare_final_state_subset(
    actual_state: Any, golden_state: Any, subset: Mapping[str, str]
) -> list[str]:
    """Return sorted compare_spec paths whose actual value does not match golden."""

    mismatches: list[str] = []
    for path, operator in subset.items():
        actual_found, actual_value = _resolve_compare_path(actual_state, path)
        expected_found, expected_value = _resolve_compare_path(golden_state, path)
        if not actual_found or not expected_found:
            mismatches.append(path)
            continue
        if not _compare_field(actual_value, expected_value, operator):
            mismatches.append(path)
    return sorted(mismatches)


def compute_r_complete(task: CanonicalTask, actual_final_state: Any) -> CompleteRewardResult:
    """Compute terminal-conditioned R_complete for one finished episode.

    Empty compare_spec subsets mean no-write equality against db_init_state.
    Non-empty subsets compare only the declared field paths against
    golden_final_state.  `runtime_policy` is stripped in both cases because it
    is a sandbox-only shadow table, not part of the task DB contract.
    """

    terminal = task.metadata.expected_terminal_action
    if terminal is None:
        return CompleteRewardResult(score=0.0, fail_reason_codes=["missing_expected_terminal"])
    subset = dict(task.compare_spec.get(terminal, {}))
    actual_stripped = strip_runtime_policy_table(actual_final_state)
    init_stripped = strip_runtime_policy_table(task.db_init_state)

    if not subset:
        if actual_stripped != init_stripped:
            return CompleteRewardResult(
                score=0.0,
                terminal=terminal,
                compare_spec=subset,
                fail_reason_codes=["no_write_equality_violation"],
            )
        return CompleteRewardResult(score=1.0, terminal=terminal, compare_spec=subset)

    if task.golden_final_state is None:
        return CompleteRewardResult(
            score=0.0,
            terminal=terminal,
            compare_spec=subset,
            mismatch_field_paths=sorted(subset),
            fail_reason_codes=["missing_golden_final_state"],
        )
    golden_stripped = strip_runtime_policy_table(task.golden_final_state)
    mismatches = compare_final_state_subset(actual_stripped, golden_stripped, subset)
    if mismatches:
        return CompleteRewardResult(
            score=0.0,
            terminal=terminal,
            compare_spec=subset,
            mismatch_field_paths=mismatches,
            fail_reason_codes=["final_state_mismatch"],
        )
    return CompleteRewardResult(score=1.0, terminal=terminal, compare_spec=subset)
