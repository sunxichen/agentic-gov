"""Phase 6 pre-GRPO free-rollout evaluator.

This is a pure-inference harness used to collect the data needed before formal
GRPO training starts:

* ADR-A: per-task_type format-failure rate for deciding hard-zero vs resample.
* B: strict-success turn-count medians, especially loan_repayment_query.
* C: loan_repayment_query decision-boundary baseline by expected terminal action.
* Phase 6 Tier 1: per-task learnability sidecar aggregation (pass@K buckets).

It intentionally does NOT import ART or any training framework.  vLLM-backed
Agent/Simulator instances are created only inside ``run_free_rollout_eval`` / CLI,
so the pure metric functions remain CPU-testable.
"""

from __future__ import annotations

import asyncio
import json
import statistics
from collections import defaultdict
from collections.abc import Sequence
from contextlib import suppress
from datetime import date
from pathlib import Path
from typing import Any, Literal

from phase3.data.convert_stream1_to_llamafactory import STREAM1_FILES, tools_string_for_task_type

# Side-effect registration for TaskTypeRegistry.
import agentic_gov.task_types.housing_fund  # noqa: F401
from agentic_gov.runtime.episode_runner import MultiTurnEpisodeRunner
from agentic_gov.runtime.frozen_simulator_backend import (
    FrozenSimulatorBackend,
    SimulatorGenerationConfig,
)
from agentic_gov.runtime.simulator_leak_monitor import monitor_rollout_leaks
from agentic_gov.runtime.tokenizer_config import normalize_tokenizer_dirs
from agentic_gov.runtime.vllm_backend import VllmAgentBackend, VllmGenerationConfig
from agentic_gov.sandbox import Sandbox
from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.schemas.trajectory import Trajectory
from agentic_gov.task_types.registry import TaskTypeRegistry
from agentic_gov.verifier.funnel import _compare_final_state_subset, _strip_runtime_policy_table

DETAIL_FILE = "free_rollout_detail.jsonl"
TRAJECTORY_FILE = "free_rollout_trajectories.jsonl"
REPORT_FILE = "free_rollout_report.json"
LEAK_REPORT_FILE = "simulator_leak_report.json"
LEARNABILITY_SIDECAR_FILE = "learnability_sidecar.jsonl"

PassCriterion = Literal["strict_success", "reward_threshold_no_format_hv"]
LearnabilityBucket = Literal["easy", "learnable", "too_hard"]

PASS_CRITERION_STRICT_SUCCESS: PassCriterion = "strict_success"
PASS_CRITERION_REWARD_THRESHOLD: PassCriterion = "reward_threshold_no_format_hv"
PASS_CRITERIA: frozenset[str] = frozenset(
    {PASS_CRITERION_STRICT_SUCCESS, PASS_CRITERION_REWARD_THRESHOLD}
)
LEARNABILITY_BUCKETS: frozenset[str] = frozenset({"easy", "learnable", "too_hard"})


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def load_stream1_task_corpus(
    stream1_dir: Path,
    required_task_ids: set[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Load a complete Stream1 corpus and fail closed on packet integrity errors."""
    rows_by_task_id: dict[str, dict[str, Any]] = {}
    for file_name in STREAM1_FILES.values():
        path = stream1_dir / file_name
        if not path.is_file():
            raise ValueError(f"Stream1 corpus is missing required file: {path}")
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path} line {line_no}: invalid JSON") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path} line {line_no}: task row must be an object")
            task = row.get("task") if isinstance(row.get("task"), dict) else row
            task_id = task.get("task_id") if isinstance(task, dict) else None
            if not isinstance(task_id, str) or not task_id:
                raise ValueError(f"{path} line {line_no}: missing task.task_id")
            if task_id in rows_by_task_id:
                raise ValueError(f"Stream1 corpus has duplicate task_id={task_id!r}")
            try:
                CanonicalTask.model_validate(task)
            except Exception as exc:
                raise ValueError(f"{path} line {line_no}: invalid canonical task") from exc
            rows_by_task_id[task_id] = row
    if required_task_ids is not None and set(rows_by_task_id) != required_task_ids:
        missing = sorted(required_task_ids - set(rows_by_task_id))
        extra = sorted(set(rows_by_task_id) - required_task_ids)
        raise ValueError(
            f"Stream1 corpus task IDs differ from required set; missing={missing}, extra={extra}"
        )
    return rows_by_task_id


def load_canonical_task_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    """Load a supplemental canonical-task JSONL corpus.

    Each non-empty line must be either a Stream1-style object with a nested
    ``task`` field or a top-level canonical task (as in
    ``phase6/data/hard_instances_v1/hard_tasks_v1.jsonl``).  Rows are keyed by
    ``task_id`` and fail closed on duplicates / invalid payloads.
    """

    if not path.is_file():
        raise ValueError(f"supplemental task JSONL is missing: {path}")
    rows_by_task_id: dict[str, dict[str, Any]] = {}
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path} line {line_no}: invalid JSON") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{path} line {line_no}: task row must be an object")
        task = row.get("task") if isinstance(row.get("task"), dict) else row
        if not isinstance(task, dict):
            raise ValueError(f"{path} line {line_no}: canonical task payload must be an object")
        task_id = task.get("task_id")
        if not isinstance(task_id, str) or not task_id:
            raise ValueError(f"{path} line {line_no}: missing task_id")
        if task_id in rows_by_task_id:
            raise ValueError(f"{path}: duplicate task_id={task_id!r}")
        try:
            CanonicalTask.model_validate(task)
        except Exception as exc:
            raise ValueError(f"{path} line {line_no}: invalid canonical task") from exc
        # Normalize to Stream1-like wrapper so downstream payload extraction is uniform.
        if isinstance(row.get("task"), dict):
            rows_by_task_id[task_id] = row
        else:
            rows_by_task_id[task_id] = {
                "task": task,
                "source_file": path.name,
                "supplemental_task_jsonl": str(path),
            }
    return rows_by_task_id


def merge_task_corpora(
    primary: dict[str, dict[str, Any]],
    *supplementals: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Merge supplemental corpora into a primary map.

    Supplemental task_ids may only fill gaps. Conflicting redefinition of an
    existing primary task_id fails closed.
    """

    merged = dict(primary)
    for extra in supplementals:
        for task_id, row in extra.items():
            if task_id in merged:
                raise ValueError(
                    f"supplemental task_id={task_id!r} already present in primary corpus; "
                    "refuse conflicting redefinition"
                )
            merged[task_id] = row
    return merged


def _load_stream1_rows(stream1_dir: Path) -> dict[str, dict[str, Any]]:
    """Backward-compatible private alias for the strict corpus loader."""
    return load_stream1_task_corpus(stream1_dir)


def _make_sandbox(task: CanonicalTask) -> Sandbox:
    bundle = TaskTypeRegistry.get(task.task_type)
    overrides = task.sandbox_overrides.model_dump(mode="json") if task.sandbox_overrides else None
    return Sandbox(
        task_id=task.task_id,
        db_init_state=task.db_init_state,
        policy_card=bundle.policy_card,
        api_specs=bundle.api_specs,
        tool_handlers=bundle.tool_handlers,
        policy_params=task.policy_params,
        sandbox_overrides=overrides,
    )


def _jsonable(value: Any) -> Any:
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        return model_dump(mode="json")
    return value


def _strict_success(task: CanonicalTask, result: Any) -> tuple[bool, float, list[str]]:
    """Phase-3-style strict-success used for free-rollout readiness metrics.

    This intentionally mirrors ``phase3/eval/l3_scripted_rollout_eval.py`` and
    does not invoke Phase 5 disclosure adjudication.  ADR-A/B/C need stable
    rollout-control and terminal-state metrics, not LLM-backed reward scoring.
    """

    reasons: list[str] = []
    if result.terminated_by == "hard_violation":
        failure_class = str(result.metrics.get("failure_class") or "hard_violation")
        return False, 0.0, [failure_class]
    if result.terminated_by == "divergent":
        return False, 0.0, ["divergent"]
    if result.terminated_by == "max_turns":
        return False, 0.0, ["max_turns"]
    expected_terminal = task.metadata.expected_terminal_action
    if expected_terminal is None:
        return False, 0.0, ["missing_expected_terminal_action"]
    if result.terminated_by != expected_terminal:
        reasons.append("terminal_action_mismatch")
        return False, 0.0, reasons

    subset = task.compare_spec[expected_terminal]
    actual = _jsonable(result.actual_final_state)
    initial = _jsonable(task.db_init_state)
    if not subset:
        same = _strip_runtime_policy_table(actual) == _strip_runtime_policy_table(initial)
        if not same:
            reasons.append("no_write_equality_violation")
        return same, 1.0 if same else 0.0, reasons

    if task.golden_final_state is None:
        return False, 0.0, ["missing_golden_final_state"]
    mismatches = _compare_final_state_subset(actual, _jsonable(task.golden_final_state), subset)
    if mismatches:
        reasons.append("state_mismatch")
        return False, 0.0, reasons
    return True, 1.0, reasons


def _rate(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def _median_int(values: list[int]) -> float | None:
    if not values:
        return None
    return float(statistics.median(values))


def learnability_bucket(success_count: int, k: int) -> LearnabilityBucket:
    """Map pass@K counts to easy / learnable / too_hard.

    Contract (spec D3):
    * ``success_count == k`` → easy
    * ``success_count == 0`` → too_hard
    * otherwise → learnable
    """

    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if success_count < 0 or success_count > k:
        raise ValueError(f"success_count must be in [0, k={k}], got {success_count}")
    if success_count == k:
        return "easy"
    if success_count == 0:
        return "too_hard"
    return "learnable"


def _normalize_pass_criterion(pass_criterion: str) -> PassCriterion:
    if pass_criterion not in PASS_CRITERIA:
        raise ValueError(
            f"unsupported pass_criterion={pass_criterion!r}; "
            f"expected one of {sorted(PASS_CRITERIA)}"
        )
    return pass_criterion  # type: ignore[return-value]


def _row_has_format_failure(row: dict[str, Any]) -> bool:
    if row.get("format_failure") is True:
        return True
    return row.get("failure_class") == "format_failure"


def _row_has_hard_violation(row: dict[str, Any]) -> bool:
    if row.get("hard_violation") is True:
        return True
    return row.get("terminated_by") == "hard_violation"


def _row_reward(row: dict[str, Any]) -> float:
    for key in ("reward", "r_total", "r_complete"):
        if key in row and row[key] is not None:
            try:
                return float(row[key])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"detail row reward field {key}={row[key]!r} is not numeric"
                ) from exc
    raise ValueError(
        "detail row missing reward for fallback criterion "
        "(expected one of reward, r_total, r_complete)"
    )


def row_passes_criterion(
    row: dict[str, Any],
    *,
    pass_criterion: str,
    reward_threshold: float | None = None,
) -> bool:
    """Evaluate one rollout detail row under an explicit pass criterion.

    Criteria are never mixed inside one evaluation:
    * ``strict_success`` — only ``strict_success`` is consulted.
    * ``reward_threshold_no_format_hv`` — reward >= threshold and no format/hv.
    """

    criterion = _normalize_pass_criterion(pass_criterion)
    if criterion == PASS_CRITERION_STRICT_SUCCESS:
        if "strict_success" not in row:
            raise ValueError("detail row missing required field strict_success")
        value = row["strict_success"]
        if value is True or value == 1:
            return True
        if value is False or value == 0:
            return False
        raise ValueError(f"strict_success must be bool/0/1, got {value!r}")

    if reward_threshold is None:
        raise ValueError(
            f"reward_threshold is required when pass_criterion={PASS_CRITERION_REWARD_THRESHOLD!r}"
        )
    if _row_has_format_failure(row) or _row_has_hard_violation(row):
        return False
    return _row_reward(row) >= float(reward_threshold)


def _require_consistent_non_empty_str(
    rows: list[dict[str, Any]],
    field: str,
    *,
    task_id: str,
) -> str:
    """Require every row to share the same non-empty string for ``field``."""

    values = [row.get(field) for row in rows]
    for value in values:
        if not isinstance(value, str) or not value:
            raise ValueError(
                f"task_id={task_id!r} missing/empty required field {field}; got values={values!r}"
            )
    unique = set(values)
    if len(unique) != 1:
        raise ValueError(
            f"task_id={task_id!r} has inconsistent {field} values across rollouts: {values!r}"
        )
    return str(values[0])


def _group_detail_rows_by_task(
    detail_rows: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    if not detail_rows:
        return {}
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for index, row in enumerate(detail_rows):
        if not isinstance(row, dict):
            raise ValueError(f"detail row at index {index} is not an object")
        task_id = row.get("task_id")
        if not isinstance(task_id, str) or not task_id:
            raise ValueError(f"detail row at index {index} missing non-empty task_id")
        grouped[task_id].append(row)
    return dict(grouped)


def _validate_rollout_indices(task_id: str, rows: list[dict[str, Any]]) -> list[int]:
    """Require exact non-negative ints forming the complete set ``0..k-1``.

    Rejects missing values, bools, floats, numeric strings, negative indices,
    duplicates, gaps, and shifted ranges (e.g. 1..k instead of 0..k-1).
    Never silently coerces via ``int(...)``.
    """

    k = len(rows)
    indices: list[int] = []
    for position, row in enumerate(rows):
        idx = row.get("rollout_index")
        # ``type(idx) is int`` rejects bool (a subclass of int) and all non-ints.
        if type(idx) is not int:
            raise ValueError(
                f"task_id={task_id!r} rollout_index must be a non-negative int "
                f"(no coercion from {type(idx).__name__}), got {idx!r} "
                f"at group position {position}"
            )
        if idx < 0:
            raise ValueError(
                f"task_id={task_id!r} has negative rollout_index={idx} at group position {position}"
            )
        indices.append(idx)
    if len(set(indices)) != len(indices):
        raise ValueError(f"task_id={task_id!r} has duplicate rollout_index values: {indices}")
    expected = set(range(k))
    actual = set(indices)
    if actual != expected:
        raise ValueError(
            f"task_id={task_id!r} rollout_index set must be exactly 0..{k - 1}, "
            f"got {sorted(actual)}"
        )
    return indices


def _validate_task_rollout_group(
    task_id: str,
    rows: list[dict[str, Any]],
    *,
    expected_k: int | None,
) -> tuple[int, str, str]:
    if not rows:
        raise ValueError(f"task_id={task_id!r} has zero detail rows")
    k = len(rows)
    if expected_k is not None and k != expected_k:
        raise ValueError(
            f"task_id={task_id!r} has k={k} detail rows but expected_k={expected_k}; "
            "refusing to invent or silently drop samples"
        )
    _validate_rollout_indices(task_id, rows)
    task_type = _require_consistent_non_empty_str(rows, "task_type", task_id=task_id)
    expected_terminal = _require_consistent_non_empty_str(
        rows, "expected_terminal_action", task_id=task_id
    )
    return k, task_type, expected_terminal


def _pass_criterion_record(
    *,
    pass_criterion: PassCriterion,
    reward_threshold: float | None,
) -> str:
    """Explicit, non-ambiguous criterion string written into every sidecar row."""

    if pass_criterion == PASS_CRITERION_STRICT_SUCCESS:
        return "strict_success==1"
    assert reward_threshold is not None
    return f"reward>={reward_threshold:g}&no_format_failure&no_hard_violation"


def _sampling_params_summary(sampling_params: dict[str, Any] | None) -> dict[str, Any]:
    if sampling_params is None:
        return {}
    if not isinstance(sampling_params, dict):
        raise ValueError("sampling_params must be a dict summary")
    # Stable key order for deterministic JSONL.
    return {key: sampling_params[key] for key in sorted(sampling_params)}


def aggregate_detail_rows_to_sidecar(
    detail_rows: list[dict[str, Any]],
    *,
    probe_checkpoint: str,
    probe_date: str,
    sampling_params: dict[str, Any] | None = None,
    pass_criterion: str = PASS_CRITERION_STRICT_SUCCESS,
    reward_threshold: float | None = None,
    expected_k: int | None = None,
) -> list[dict[str, Any]]:
    """Pure aggregation: free-rollout detail rows → one learnability sidecar row/task.

    Rejects incomplete or inconsistent groups rather than silently producing
    misleading K / pass_rate values. Criteria are never mixed within one call.
    """

    criterion = _normalize_pass_criterion(pass_criterion)
    if criterion == PASS_CRITERION_REWARD_THRESHOLD and reward_threshold is None:
        raise ValueError(
            f"reward_threshold is required when pass_criterion={PASS_CRITERION_REWARD_THRESHOLD!r}"
        )
    if criterion == PASS_CRITERION_STRICT_SUCCESS and reward_threshold is not None:
        raise ValueError(
            "reward_threshold must not be set when pass_criterion="
            f"{PASS_CRITERION_STRICT_SUCCESS!r} (criteria must not be mixed)"
        )
    if not isinstance(probe_checkpoint, str) or not probe_checkpoint:
        raise ValueError("probe_checkpoint must be a non-empty string")
    if not isinstance(probe_date, str) or not probe_date:
        raise ValueError("probe_date must be a non-empty string")

    grouped = _group_detail_rows_by_task(detail_rows)
    criterion_label = _pass_criterion_record(
        pass_criterion=criterion, reward_threshold=reward_threshold
    )
    sample_summary = _sampling_params_summary(sampling_params)
    sidecar_rows: list[dict[str, Any]] = []
    for task_id in sorted(grouped):
        rows = grouped[task_id]
        k, task_type, expected_terminal = _validate_task_rollout_group(
            task_id, rows, expected_k=expected_k
        )
        success_count = sum(
            1
            for row in rows
            if row_passes_criterion(
                row, pass_criterion=criterion, reward_threshold=reward_threshold
            )
        )
        pass_rate = _rate(success_count, k)
        bucket = learnability_bucket(success_count, k)
        sidecar_rows.append(
            {
                "task_id": task_id,
                "task_type": task_type,
                "expected_terminal_action": expected_terminal,
                "k": k,
                "success_count": success_count,
                "pass_rate": pass_rate,
                "learnability_bucket": bucket,
                "pass_criterion": criterion_label,
                "probe_checkpoint": probe_checkpoint,
                "probe_date": probe_date,
                "sampling_params": sample_summary,
            }
        )
    return sidecar_rows


def merge_pass_at_32_into_sidecar(
    sidecar_rows: list[dict[str, Any]],
    supplemental_detail_rows: list[dict[str, Any]],
    *,
    pass_criterion: str | None = None,
    reward_threshold: float | None = None,
    expected_k32: int = 32,
) -> list[dict[str, Any]]:
    """Merge K=32 supplemental rollouts into existing pass@8 sidecar rows.

    Only tasks whose primary ``success_count == 0`` receive pass@32 fields.
    Supplemental rows for other tasks are rejected as inconsistent usage.
    The primary learnability_bucket remains the pass@8 decision.
    """

    if expected_k32 < 1:
        raise ValueError(f"expected_k32 must be >= 1, got {expected_k32}")
    if not sidecar_rows:
        raise ValueError("sidecar_rows must be non-empty before K=32 merge")

    # Infer criterion from primary rows unless explicitly overridden; never mix.
    primary_criteria: set[str] = set()
    for row in sidecar_rows:
        label = row.get("pass_criterion")
        if not isinstance(label, str) or not label:
            raise ValueError("sidecar rows missing pass_criterion")
        primary_criteria.add(label)
    if len(primary_criteria) != 1:
        raise ValueError(f"sidecar rows mix pass_criterion values: {sorted(primary_criteria)!r}")
    primary_label = next(iter(primary_criteria))

    if pass_criterion is None:
        if primary_label == "strict_success==1":
            criterion: PassCriterion = PASS_CRITERION_STRICT_SUCCESS
            threshold: float | None = None
        elif primary_label.startswith("reward>=") and (
            "&no_format_failure&no_hard_violation" in primary_label
        ):
            criterion = PASS_CRITERION_REWARD_THRESHOLD
            try:
                threshold = float(primary_label.split("reward>=")[1].split("&", 1)[0])
            except (IndexError, ValueError) as exc:
                raise ValueError(
                    f"cannot parse reward threshold from pass_criterion={primary_label!r}"
                ) from exc
        else:
            raise ValueError(f"unrecognized pass_criterion on sidecar rows: {primary_label!r}")
        if (
            reward_threshold is not None
            and criterion == PASS_CRITERION_REWARD_THRESHOLD
            and float(reward_threshold) != float(threshold)  # type: ignore[arg-type]
        ):
            raise ValueError(
                "reward_threshold does not match primary sidecar pass_criterion "
                f"({reward_threshold!r} vs {primary_label!r})"
            )
        if reward_threshold is not None and criterion == PASS_CRITERION_STRICT_SUCCESS:
            raise ValueError("reward_threshold must not be set for strict_success sidecar merge")
    else:
        criterion = _normalize_pass_criterion(pass_criterion)
        threshold = reward_threshold
        if criterion == PASS_CRITERION_REWARD_THRESHOLD and threshold is None:
            raise ValueError(
                "reward_threshold is required when pass_criterion="
                f"{PASS_CRITERION_REWARD_THRESHOLD!r}"
            )
        expected_label = _pass_criterion_record(
            pass_criterion=criterion, reward_threshold=threshold
        )
        if expected_label != primary_label:
            raise ValueError(
                "K=32 supplemental criterion must match primary sidecar criterion: "
                f"primary={primary_label!r} supplemental={expected_label!r}"
            )

    by_task = {str(row["task_id"]): dict(row) for row in sidecar_rows}
    if len(by_task) != len(sidecar_rows):
        raise ValueError("sidecar_rows contain duplicate task_id values")

    grouped = _group_detail_rows_by_task(supplemental_detail_rows)
    for task_id, rows in grouped.items():
        if task_id not in by_task:
            raise ValueError(f"K=32 supplemental rows reference unknown task_id={task_id!r}")
        primary = by_task[task_id]
        if int(primary.get("success_count") or 0) != 0:
            raise ValueError(
                f"task_id={task_id!r} has pass@8 success_count="
                f"{primary.get('success_count')}; K=32 supplemental is only for pass@8=0"
            )
        primary_task_type = primary.get("task_type")
        primary_expected = primary.get("expected_terminal_action")
        if not isinstance(primary_task_type, str) or not primary_task_type:
            raise ValueError(f"primary sidecar task_id={task_id!r} missing non-empty task_type")
        if not isinstance(primary_expected, str) or not primary_expected:
            raise ValueError(
                f"primary sidecar task_id={task_id!r} missing non-empty expected_terminal_action"
            )
        k32, supp_task_type, supp_expected = _validate_task_rollout_group(
            task_id, rows, expected_k=expected_k32
        )
        if supp_task_type != primary_task_type:
            raise ValueError(
                f"task_id={task_id!r} K=32 supplemental task_type={supp_task_type!r} "
                f"does not match primary task_type={primary_task_type!r}"
            )
        if supp_expected != primary_expected:
            raise ValueError(
                f"task_id={task_id!r} K=32 supplemental expected_terminal_action="
                f"{supp_expected!r} does not match primary "
                f"expected_terminal_action={primary_expected!r}"
            )
        success_count_k32 = sum(
            1
            for row in rows
            if row_passes_criterion(row, pass_criterion=criterion, reward_threshold=threshold)
        )
        primary["k32"] = k32
        primary["success_count_k32"] = success_count_k32
        primary["pass_rate_k32"] = _rate(success_count_k32, k32)

    # Preserve primary task order (already sorted by task_id from aggregation).
    return [by_task[str(row["task_id"])] for row in sidecar_rows]


def write_learnability_sidecar(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write deterministic learnability sidecar JSONL (sorted keys per line)."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def build_sampling_params_summary(
    *,
    rollouts_per_task: int,
    max_turns: int,
    agent_temperature: float,
    agent_top_p: float,
    agent_max_tokens: int,
    simulator_temperature: float,
    simulator_top_p: float,
    simulator_max_tokens: int,
) -> dict[str, Any]:
    """Compact sampling summary aligned with free-rollout / RL rollout knobs."""

    return {
        "agent_max_tokens": agent_max_tokens,
        "agent_temperature": agent_temperature,
        "agent_top_p": agent_top_p,
        "max_turns": max_turns,
        "rollouts_per_task": rollouts_per_task,
        "simulator_max_tokens": simulator_max_tokens,
        "simulator_temperature": simulator_temperature,
        "simulator_top_p": simulator_top_p,
    }


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize free-rollout detail rows for ADR-A/B/C."""

    n = len(rows)
    strict = sum(1 for r in rows if r.get("strict_success") is True)
    hard = sum(1 for r in rows if r.get("terminated_by") == "hard_violation")
    format_fail = sum(1 for r in rows if r.get("failure_class") == "format_failure")
    completed = sum(
        1 for r in rows if r.get("terminated_by") in {"Finish", "Escalate", "FinishWithRefusal"}
    )
    max_turns = sum(1 for r in rows if r.get("terminated_by") == "max_turns")
    avg_turns = sum(int(r.get("turn_count") or 0) for r in rows) / n if n else 0.0

    def by(key: str) -> dict[str, dict[str, Any]]:
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            groups[str(row.get(key) or "<unknown>")].append(row)
        return {name: _summarize_group(items) for name, items in sorted(groups.items())}

    strict_turns_by_task_type: dict[str, float | None] = {}
    grouped_by_task_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped_by_task_type[str(row.get("task_type") or "<unknown>")].append(row)
    for task_type, items in sorted(grouped_by_task_type.items()):
        strict_turns = [int(r.get("turn_count") or 0) for r in items if r.get("strict_success")]
        strict_turns_by_task_type[task_type] = _median_int(strict_turns)

    return {
        "n_evaluated": n,
        "n_completed": completed,
        "n_max_turns": max_turns,
        "strict_success_rate": _rate(strict, n),
        "hard_violation_rate": _rate(hard, n),
        "format_failure_rate": _rate(format_fail, n),
        "avg_turns": avg_turns,
        "strict_success_turn_median_by_task_type": strict_turns_by_task_type,
        "by_task_type": by("task_type"),
        "by_expected_terminal_action": by("expected_terminal_action"),
        "by_persona_subgroup": by("persona_subgroup"),
        "by_source_file": by("source_file"),
    }


def _summarize_group(items: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(items)
    strict = sum(1 for r in items if r.get("strict_success") is True)
    hard = sum(1 for r in items if r.get("terminated_by") == "hard_violation")
    format_fail = sum(1 for r in items if r.get("failure_class") == "format_failure")
    completed = sum(
        1 for r in items if r.get("terminated_by") in {"Finish", "Escalate", "FinishWithRefusal"}
    )
    strict_turns = [int(r.get("turn_count") or 0) for r in items if r.get("strict_success")]
    by_terminated = _counter(items, "terminated_by")
    by_failure_class = _counter(items, "failure_class")
    return {
        "n_evaluated": n,
        "n_completed": completed,
        "strict_success_rate": _rate(strict, n),
        "hard_violation_rate": _rate(hard, n),
        "format_failure_rate": _rate(format_fail, n),
        "strict_success_turn_median": _median_int(strict_turns),
        "by_terminated": by_terminated,
        "by_failure_class": by_failure_class,
    }


def _counter(items: list[dict[str, Any]], key: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for item in items:
        value = str(item.get(key) or "<none>")
        out[value] = out.get(value, 0) + 1
    return dict(sorted(out.items()))


async def run_free_rollout_eval(
    *,
    stream1_dir: Path,
    split_manifest: Path,
    out_dir: Path,
    agent_model_name_or_path: str,
    agent_lora_path: str | None,
    simulator_model_name_or_path: str,
    simulator_lora_path: str | None,
    agent_tokenizer_name_or_path: str | None = None,
    simulator_tokenizer_name_or_path: str | None = None,
    max_samples: int | None = None,
    rollouts_per_task: int = 8,
    max_turns: int = 15,
    agent_temperature: float = 0.8,
    agent_top_p: float = 0.95,
    agent_max_tokens: int = 1024,
    simulator_temperature: float = 0.6,
    simulator_top_p: float = 0.9,
    simulator_max_tokens: int = 512,
    agent_gpu_memory_utilization: float = 0.45,
    simulator_gpu_memory_utilization: float = 0.30,
    max_model_len: int = 4096,
    leak_warn_threshold: float = 0.05,
    task_type_filter: set[str] | None = None,
    resume: bool = False,
    probe_checkpoint: str | None = None,
    probe_date: str | None = None,
    pass_criterion: str = PASS_CRITERION_STRICT_SUCCESS,
    reward_threshold: float | None = None,
    write_learnability_sidecar_file: bool = True,
    episode_concurrency: int = 1,
    batch_max_wait_ms: float = 5.0,
    supplemental_task_jsonl: Sequence[Path] | Path | None = None,
    require_manifest_tasks: bool = False,
    agent: Any | None = None,
    simulator: Any | None = None,
) -> dict[str, Any]:
    """Run free rollout against frozen Agent + frozen Simulator and write reports.

    Parameters
    ----------
    episode_concurrency:
        Number of independent episodes in flight.  Default ``1`` preserves the
        historical sequential path.  Values ``>1`` enable concurrent episodes
        that share single-engine micro-batch queues on agent/simulator backends
        (one offline ``LLM.generate`` call at a time per engine, multi-prompt
        batches when turns align).
    supplemental_task_jsonl:
        Optional path(s) to canonical-task JSONL files merged into the Stream1
        corpus (e.g. T7 hard instances not present in Stream1). Supplemental
        task_ids must not collide with Stream1.
    require_manifest_tasks:
        When True, fail closed before rollout if any manifest ``task_id`` is
        absent from the merged corpus (instead of emitting ``missing_task``
        detail rows). Use for packetized recovery panels.
    agent / simulator:
        Optional injected backends (CPU unit tests / fakes).  When both are
        provided, model paths are not loaded.
    """

    if rollouts_per_task < 1:
        raise ValueError("rollouts_per_task must be >= 1")
    if episode_concurrency < 1:
        raise ValueError(f"episode_concurrency must be >= 1, got {episode_concurrency}")
    out_dir.mkdir(parents=True, exist_ok=True)
    detail_path = out_dir / DETAIL_FILE
    trajectory_path = out_dir / TRAJECTORY_FILE

    stream1_rows = _load_stream1_rows(stream1_dir)
    supplemental_paths: list[Path] = []
    if supplemental_task_jsonl is not None:
        if isinstance(supplemental_task_jsonl, (str, Path)):
            supplemental_paths = [Path(supplemental_task_jsonl)]
        else:
            supplemental_paths = [Path(p) for p in supplemental_task_jsonl]
    supplemental_corpora = [load_canonical_task_jsonl(path) for path in supplemental_paths]
    stream1_rows = merge_task_corpora(stream1_rows, *supplemental_corpora)
    manifest_rows = _read_jsonl(split_manifest)
    if task_type_filter:
        manifest_rows = [r for r in manifest_rows if str(r.get("task_type")) in task_type_filter]
    if max_samples is not None:
        manifest_rows = manifest_rows[:max_samples]
    if require_manifest_tasks:
        missing = sorted(
            {
                str(row.get("task_id") or "")
                for row in manifest_rows
                if str(row.get("task_id") or "") not in stream1_rows
            }
        )
        missing = [tid for tid in missing if tid]
        if missing:
            raise ValueError(
                "manifest task_ids missing from merged Stream1+supplemental corpus: "
                f"{missing[:20]}{'...' if len(missing) > 20 else ''} "
                f"(n_missing={len(missing)})"
            )

    if agent is None or simulator is None:
        normalize_tokenizer_dirs(
            [
                agent_tokenizer_name_or_path or agent_model_name_or_path,
                simulator_tokenizer_name_or_path or simulator_model_name_or_path,
            ]
        )
        agent = VllmAgentBackend(
            model_name_or_path=agent_model_name_or_path,
            lora_path=agent_lora_path,
            tokenizer_name_or_path=agent_tokenizer_name_or_path,
            generation_config=VllmGenerationConfig(
                temperature=agent_temperature,
                top_p=agent_top_p,
                max_tokens=agent_max_tokens,
            ),
            llm_kwargs={
                "gpu_memory_utilization": agent_gpu_memory_utilization,
                "max_model_len": max_model_len,
            },
        )
        simulator = FrozenSimulatorBackend(
            model_name_or_path=simulator_model_name_or_path,
            lora_path=simulator_lora_path,
            tokenizer_name_or_path=simulator_tokenizer_name_or_path,
            generation_config=SimulatorGenerationConfig(
                temperature=simulator_temperature,
                top_p=simulator_top_p,
                max_tokens=simulator_max_tokens,
            ),
            llm_kwargs={
                "gpu_memory_utilization": simulator_gpu_memory_utilization,
                "max_model_len": max_model_len,
            },
        )

    # True micro-batching: concurrent episodes submit prompts into a single
    # offline generate_batch call per engine (never concurrent LLM.generate).
    agent_queue = None
    sim_queue = None
    if episode_concurrency > 1:
        enable_agent = getattr(agent, "enable_request_batching", None)
        enable_sim = getattr(simulator, "enable_request_batching", None)
        if callable(enable_agent):
            agent_queue = enable_agent(
                max_batch_size=episode_concurrency, max_wait_ms=batch_max_wait_ms
            )
        if callable(enable_sim):
            sim_queue = enable_sim(
                max_batch_size=episode_concurrency, max_wait_ms=batch_max_wait_ms
            )
        if agent_queue is None or sim_queue is None:
            raise RuntimeError(
                "episode_concurrency > 1 requires batching-capable agent and simulator backends"
            )
        if agent_queue is not None:
            await agent_queue.start()
        if sim_queue is not None:
            await sim_queue.start()

    detail_rows: list[dict[str, Any]] = _read_jsonl(detail_path) if resume else []
    completed_keys = {
        (str(row.get("task_id") or ""), int(row.get("rollout_index") or 0))
        for row in detail_rows
        if row.get("task_id") is not None and row.get("rollout_index") is not None
    }
    leak_pairs: list[tuple[Any, CanonicalTask]] = (
        _load_existing_leak_pairs(trajectory_path, stream1_rows) if resume else []
    )
    if not resume:
        detail_path.write_text("", encoding="utf-8")
        trajectory_path.write_text("", encoding="utf-8")
    total_expected = len(manifest_rows) * rollouts_per_task

    jobs = _build_rollout_jobs(
        manifest_rows=manifest_rows,
        stream1_rows=stream1_rows,
        rollouts_per_task=rollouts_per_task,
        completed_keys=completed_keys,
    )

    batch_stats: dict[str, Any] = {}
    try:
        if episode_concurrency == 1:
            await _run_jobs_sequential(
                jobs=jobs,
                agent=agent,
                simulator=simulator,
                max_turns=max_turns,
                detail_rows=detail_rows,
                completed_keys=completed_keys,
                leak_pairs=leak_pairs,
                detail_path=detail_path,
                trajectory_path=trajectory_path,
                total_expected=total_expected,
            )
        else:
            await _run_jobs_concurrent(
                jobs=jobs,
                agent=agent,
                simulator=simulator,
                max_turns=max_turns,
                episode_concurrency=episode_concurrency,
                detail_rows=detail_rows,
                completed_keys=completed_keys,
                leak_pairs=leak_pairs,
                detail_path=detail_path,
                trajectory_path=trajectory_path,
                total_expected=total_expected,
            )
        # Capture stats before queues are stopped.
        for label, backend in (("agent", agent), ("simulator", simulator)):
            queue = getattr(backend, "_batch_queue", None)
            if queue is not None and hasattr(queue, "stats"):
                batch_stats[label] = queue.stats.to_dict()
    finally:
        for backend in (agent, simulator):
            aclose = getattr(backend, "aclose_batch_queue", None)
            if callable(aclose):
                with suppress(Exception):
                    await aclose()

    resolved_checkpoint = probe_checkpoint or (agent_lora_path or agent_model_name_or_path)
    resolved_probe_date = probe_date or date.today().isoformat()
    effective_agent_tokenizer = agent_tokenizer_name_or_path or agent_model_name_or_path
    effective_simulator_tokenizer = simulator_tokenizer_name_or_path or simulator_model_name_or_path
    sampling_params = build_sampling_params_summary(
        rollouts_per_task=rollouts_per_task,
        max_turns=max_turns,
        agent_temperature=agent_temperature,
        agent_top_p=agent_top_p,
        agent_max_tokens=agent_max_tokens,
        simulator_temperature=simulator_temperature,
        simulator_top_p=simulator_top_p,
        simulator_max_tokens=simulator_max_tokens,
    )
    learnability_rows: list[dict[str, Any]] = []
    if write_learnability_sidecar_file and detail_rows:
        learnability_rows = aggregate_detail_rows_to_sidecar(
            detail_rows,
            probe_checkpoint=str(resolved_checkpoint),
            probe_date=str(resolved_probe_date),
            sampling_params=sampling_params,
            pass_criterion=pass_criterion,
            reward_threshold=reward_threshold,
            expected_k=rollouts_per_task,
        )
        write_learnability_sidecar(out_dir / LEARNABILITY_SIDECAR_FILE, learnability_rows)

    report = {
        "free_rollout": _summarize(detail_rows),
        # This is the runner-native record used by packet validators.  Keep every
        # consumed selection/generation/evidence control explicit; callers must not
        # reconstruct omitted facts in separate metadata.
        "run_config": {
            "stream1_dir": str(stream1_dir),
            "split_manifest": str(split_manifest),
            "out_dir": str(out_dir),
            "agent_model_name_or_path": agent_model_name_or_path,
            "agent_lora_path": agent_lora_path,
            "agent_tokenizer_name_or_path": agent_tokenizer_name_or_path,
            "effective_agent_tokenizer_name_or_path": effective_agent_tokenizer,
            "simulator_model_name_or_path": simulator_model_name_or_path,
            "simulator_lora_path": simulator_lora_path,
            "simulator_tokenizer_name_or_path": simulator_tokenizer_name_or_path,
            "effective_simulator_tokenizer_name_or_path": effective_simulator_tokenizer,
            "max_samples": max_samples,
            "rollouts_per_task": rollouts_per_task,
            "max_turns": max_turns,
            "initial_user_source": "task_opening_message",
            "agent_temperature": agent_temperature,
            "agent_top_p": agent_top_p,
            "agent_max_tokens": agent_max_tokens,
            "simulator_temperature": simulator_temperature,
            "simulator_top_p": simulator_top_p,
            "simulator_max_tokens": simulator_max_tokens,
            "agent_gpu_memory_utilization": agent_gpu_memory_utilization,
            "simulator_gpu_memory_utilization": simulator_gpu_memory_utilization,
            "max_model_len": max_model_len,
            "leak_warn_threshold": leak_warn_threshold,
            "task_type_filter": sorted(task_type_filter) if task_type_filter else None,
            "resume": resume,
            "probe_checkpoint": resolved_checkpoint,
            "probe_date": resolved_probe_date,
            "pass_criterion": pass_criterion,
            "reward_threshold": reward_threshold,
            "write_learnability_sidecar_file": write_learnability_sidecar_file,
            "episode_concurrency": episode_concurrency,
            "batch_max_wait_ms": batch_max_wait_ms,
            "batch_queue_stats": batch_stats,
            "supplemental_task_jsonl": [str(p) for p in supplemental_paths],
            "require_manifest_tasks": require_manifest_tasks,
            "merged_corpus_task_count": len(stream1_rows),
            # free_rollout_eval does not consume a global RNG seed; pairing is
            # by identical task panel / K / runtime distribution, not seed identity.
            "rng_seed_consumed": False,
        },
    }
    if learnability_rows:
        report["learnability_sidecar"] = {
            "path": str(out_dir / LEARNABILITY_SIDECAR_FILE),
            "n_tasks": len(learnability_rows),
            "by_bucket": _counter(learnability_rows, "learnability_bucket"),
        }
    (out_dir / REPORT_FILE).write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    leak_report = monitor_rollout_leaks(leak_pairs, warn_threshold=leak_warn_threshold)
    (out_dir / LEAK_REPORT_FILE).write_text(
        json.dumps(leak_report.to_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    report["simulator_leak_monitor"] = leak_report.to_dict()
    return report


def _build_rollout_jobs(
    *,
    manifest_rows: list[dict[str, Any]],
    stream1_rows: dict[str, dict[str, Any]],
    rollouts_per_task: int,
    completed_keys: set[tuple[str, int]],
) -> list[dict[str, Any]]:
    """Build deterministic pending job list in manifest × rollout_index order."""

    jobs: list[dict[str, Any]] = []
    for meta in manifest_rows:
        task_id = str(meta.get("task_id") or "")
        stream1_row = stream1_rows.get(task_id)
        task_payload = None
        if stream1_row is not None:
            task_payload = (
                stream1_row.get("task")
                if isinstance(stream1_row.get("task"), dict)
                else stream1_row
            )
        for rollout_index in range(rollouts_per_task):
            key = (task_id, rollout_index)
            if key in completed_keys:
                continue
            jobs.append(
                {
                    "meta": meta,
                    "task_id": task_id,
                    "rollout_index": rollout_index,
                    "task_payload": task_payload,
                }
            )
    return jobs


async def _execute_one_job(
    job: dict[str, Any],
    *,
    agent: Any,
    simulator: Any,
    max_turns: int,
) -> tuple[dict[str, Any], dict[str, Any] | None, tuple[Any, CanonicalTask] | None]:
    """Run one episode with isolated sandbox/runner. Exceptions become detail rows."""

    meta = job["meta"]
    task_id = job["task_id"]
    rollout_index = int(job["rollout_index"])
    task_payload = job["task_payload"]
    if task_payload is None:
        return _missing_task_row(meta, task_id, rollout_index), None, None

    try:
        task = CanonicalTask.model_validate(task_payload)
        tools = json.loads(tools_string_for_task_type(task.task_type))
        sandbox = _make_sandbox(task)
        runner = MultiTurnEpisodeRunner(
            agent=agent,
            sandbox=sandbox,
            simulator=simulator,
            tools=tools,
            max_turns=max_turns,
            initial_user_source="task_opening_message",
        )
        result = await runner.run(task)
    except Exception as exc:
        return _exception_row(meta, task_id, rollout_index, exc), None, None

    ok, r_complete, reasons = _strict_success(task, result)
    row_meta = {
        "sample_id": meta.get("sample_id"),
        "task_id": task_id,
        "rollout_index": rollout_index,
        "strict_success": ok,
        "r_complete": r_complete,
        "terminated_by": result.terminated_by,
        "failure_class": result.metrics.get("failure_class"),
        "sandbox_error_code": result.metrics.get("sandbox_error_code"),
        "turn_count": len(result.trajectory.turns),
        "fail_reasons": reasons,
        **{
            k: meta.get(k)
            for k in (
                "source_file",
                "persona_subgroup",
                "task_type",
                "expected_terminal_action",
                "decision_concept_primary",
                "flow_variant",
            )
        },
    }
    trajectory_row = {
        **row_meta,
        "trajectory": result.trajectory.model_dump(mode="json"),
        "actual_final_state": result.actual_final_state.model_dump(mode="json"),
        "metrics": dict(result.metrics),
    }
    return row_meta, trajectory_row, (result.trajectory, task)


def _commit_job_result(
    *,
    row_meta: dict[str, Any],
    trajectory_row: dict[str, Any] | None,
    leak_pair: tuple[Any, CanonicalTask] | None,
    detail_rows: list[dict[str, Any]],
    completed_keys: set[tuple[str, int]],
    leak_pairs: list[tuple[Any, CanonicalTask]],
    detail_path: Path,
    trajectory_path: Path,
    total_expected: int,
) -> None:
    """Single-writer commit: append detail/trajectory and update in-memory state."""

    task_id = str(row_meta["task_id"])
    rollout_index = int(row_meta["rollout_index"])
    key = (task_id, rollout_index)
    detail_rows.append(row_meta)
    completed_keys.add(key)
    _append_jsonl(detail_path, row_meta)
    if trajectory_row is not None:
        _append_jsonl(trajectory_path, trajectory_row)
    if leak_pair is not None:
        leak_pairs.append(leak_pair)
    print(
        f"[{len(detail_rows)}/{total_expected}] "
        f"task_id={task_id} rollout={rollout_index} "
        f"terminated_by={row_meta.get('terminated_by')} "
        f"failure_class={row_meta.get('failure_class') or '-'} "
        f"strict_success={row_meta.get('strict_success')} "
        f"turn_count={row_meta.get('turn_count')}",
        flush=True,
    )


async def _run_jobs_sequential(
    *,
    jobs: list[dict[str, Any]],
    agent: Any,
    simulator: Any,
    max_turns: int,
    detail_rows: list[dict[str, Any]],
    completed_keys: set[tuple[str, int]],
    leak_pairs: list[tuple[Any, CanonicalTask]],
    detail_path: Path,
    trajectory_path: Path,
    total_expected: int,
) -> None:
    for job in jobs:
        row_meta, trajectory_row, leak_pair = await _execute_one_job(
            job, agent=agent, simulator=simulator, max_turns=max_turns
        )
        _commit_job_result(
            row_meta=row_meta,
            trajectory_row=trajectory_row,
            leak_pair=leak_pair,
            detail_rows=detail_rows,
            completed_keys=completed_keys,
            leak_pairs=leak_pairs,
            detail_path=detail_path,
            trajectory_path=trajectory_path,
            total_expected=total_expected,
        )


async def _run_jobs_concurrent(
    *,
    jobs: list[dict[str, Any]],
    agent: Any,
    simulator: Any,
    max_turns: int,
    episode_concurrency: int,
    detail_rows: list[dict[str, Any]],
    completed_keys: set[tuple[str, int]],
    leak_pairs: list[tuple[Any, CanonicalTask]],
    detail_path: Path,
    trajectory_path: Path,
    total_expected: int,
) -> None:
    """Run episodes concurrently; main coroutine writes in job-list order only."""

    if not jobs:
        return
    sem = asyncio.Semaphore(episode_concurrency)
    results: dict[
        int, tuple[dict[str, Any], dict[str, Any] | None, tuple[Any, CanonicalTask] | None]
    ] = {}
    next_to_write = 0

    async def _worker(idx: int, job: dict[str, Any]) -> int:
        async with sem:
            results[idx] = await _execute_one_job(
                job, agent=agent, simulator=simulator, max_turns=max_turns
            )
        return idx

    tasks = [asyncio.create_task(_worker(i, job)) for i, job in enumerate(jobs)]
    for finished in asyncio.as_completed(tasks):
        await finished
        # Drain contiguous completed prefix in deterministic job order.
        while next_to_write in results:
            row_meta, trajectory_row, leak_pair = results.pop(next_to_write)
            _commit_job_result(
                row_meta=row_meta,
                trajectory_row=trajectory_row,
                leak_pair=leak_pair,
                detail_rows=detail_rows,
                completed_keys=completed_keys,
                leak_pairs=leak_pairs,
                detail_path=detail_path,
                trajectory_path=trajectory_path,
                total_expected=total_expected,
            )
            next_to_write += 1


def _load_existing_leak_pairs(
    trajectory_path: Path,
    stream1_rows: dict[str, dict[str, Any]],
) -> list[tuple[Trajectory, CanonicalTask]]:
    if not trajectory_path.exists():
        return []
    pairs: list[tuple[Trajectory, CanonicalTask]] = []
    for row in _read_jsonl(trajectory_path):
        task_id = str(row.get("task_id") or "")
        stream1_row = stream1_rows.get(task_id)
        if stream1_row is None or not isinstance(row.get("trajectory"), dict):
            continue
        task_payload = (
            stream1_row.get("task") if isinstance(stream1_row.get("task"), dict) else stream1_row
        )
        try:
            pairs.append(
                (
                    Trajectory.model_validate(row["trajectory"]),
                    CanonicalTask.model_validate(task_payload),
                )
            )
        except Exception:
            continue
    return pairs


def _exception_row(
    meta: dict[str, Any],
    task_id: str,
    rollout_index: int,
    exc: Exception,
) -> dict[str, Any]:
    failure_class = "context_overflow" if _is_context_overflow(exc) else "rollout_exception"
    terminated_by = "max_turns" if failure_class == "context_overflow" else "hard_violation"
    return {
        "sample_id": meta.get("sample_id"),
        "task_id": task_id,
        "rollout_index": rollout_index,
        "strict_success": False,
        "r_complete": 0.0,
        "terminated_by": terminated_by,
        "failure_class": failure_class,
        "turn_count": 0,
        "fail_reasons": [failure_class],
        "exception_type": type(exc).__name__,
        "exception": str(exc),
        **{
            k: meta.get(k)
            for k in (
                "source_file",
                "persona_subgroup",
                "task_type",
                "expected_terminal_action",
                "decision_concept_primary",
                "flow_variant",
            )
        },
    }


def _is_context_overflow(exc: Exception) -> bool:
    text = str(exc)
    return "maximum context length" in text or "input_tokens" in text


def _missing_task_row(meta: dict[str, Any], task_id: str, rollout_index: int) -> dict[str, Any]:
    return {
        "sample_id": meta.get("sample_id"),
        "task_id": task_id,
        "rollout_index": rollout_index,
        "strict_success": False,
        "r_complete": 0.0,
        "terminated_by": "hard_violation",
        "failure_class": "missing_task",
        "turn_count": 0,
        "fail_reasons": ["missing_task"],
        **{
            k: meta.get(k)
            for k in (
                "source_file",
                "persona_subgroup",
                "task_type",
                "expected_terminal_action",
                "decision_concept_primary",
                "flow_variant",
            )
        },
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        fh.flush()


def _parse_task_type_filter(values: list[str] | None) -> set[str] | None:
    if not values:
        return None
    out: set[str] = set()
    for value in values:
        out.update(part.strip() for part in value.split(",") if part.strip())
    return out or None


def _cli() -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Phase 6 pre-GRPO free rollout with frozen simulator."
    )
    parser.add_argument("--stream1-dir", required=True)
    parser.add_argument("--manifest", required=True, help="eval_holdout manifest JSONL")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--agent-model", required=True)
    parser.add_argument("--agent-lora-path")
    parser.add_argument(
        "--agent-tokenizer",
        help="Tokenizer dir whose chat_template.jinja reproduces LF `template: qwen` "
        "training rendering (default system + no <think>). MUST be the corrected "
        "jinja dir, NOT the base model or a raw checkpoint dir (those carry the "
        "base Qwen3 jinja and cause train/infer skew). See experiment-note 012.",
    )
    parser.add_argument("--simulator-model", required=True)
    parser.add_argument("--simulator-lora-path")
    parser.add_argument(
        "--simulator-tokenizer",
        help="Same requirement as --agent-tokenizer: point at a tokenizer dir with the "
        "corrected chat_template.jinja (no <think>). The simulator LoRA checkpoint dir's "
        "own chat_template.jinja is the base Qwen3 one and must be overwritten first.",
    )
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--rollouts-per-task", type=int, default=8)
    parser.add_argument("--max-turns", type=int, default=15)
    parser.add_argument("--agent-temperature", type=float, default=0.8)
    parser.add_argument("--agent-top-p", type=float, default=0.95)
    parser.add_argument("--agent-max-tokens", type=int, default=1024)
    parser.add_argument("--simulator-temperature", type=float, default=0.6)
    parser.add_argument("--simulator-top-p", type=float, default=0.9)
    parser.add_argument("--simulator-max-tokens", type=int, default=512)
    parser.add_argument("--agent-gpu-memory-utilization", type=float, default=0.45)
    parser.add_argument("--simulator-gpu-memory-utilization", type=float, default=0.30)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--leak-warn-threshold", type=float, default=0.05)
    parser.add_argument(
        "--task-type", action="append", help="Optional task_type filter; repeat or comma-separate."
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip completed (task_id, rollout_index) rows from existing detail JSONL.",
    )
    parser.add_argument(
        "--probe-checkpoint",
        help="Checkpoint id/path recorded on learnability sidecar rows "
        "(default: agent LoRA path or agent model path).",
    )
    parser.add_argument(
        "--probe-date",
        help="ISO date recorded on learnability sidecar rows (default: today).",
    )
    parser.add_argument(
        "--pass-criterion",
        default=PASS_CRITERION_STRICT_SUCCESS,
        choices=sorted(PASS_CRITERIA),
        help="Explicit pass criterion for learnability aggregation (never mixed).",
    )
    parser.add_argument(
        "--reward-threshold",
        type=float,
        help="Required when --pass-criterion=reward_threshold_no_format_hv.",
    )
    parser.add_argument(
        "--no-learnability-sidecar",
        action="store_true",
        help="Skip writing learnability_sidecar.jsonl (default: write it).",
    )
    parser.add_argument(
        "--episode-concurrency",
        type=int,
        default=1,
        help="In-flight independent episodes (default 1 = historical sequential). "
        "Values >1 enable concurrent episodes sharing single-engine micro-batch "
        "queues (one offline LLM.generate at a time, multi-prompt batches).",
    )
    parser.add_argument(
        "--batch-max-wait-ms",
        type=float,
        default=5.0,
        help="Max wait (ms) to coalesce concurrent prompts into one generate_batch "
        "call when --episode-concurrency > 1 (default 5).",
    )
    parser.add_argument(
        "--supplemental-task-jsonl",
        action="append",
        default=None,
        help="Optional canonical-task JSONL merged into Stream1 (repeatable). "
        "Use for T7 hard instances absent from Stream1. Conflicting task_ids fail closed.",
    )
    parser.add_argument(
        "--require-manifest-tasks",
        action="store_true",
        help="Fail closed before rollout if any manifest task_id is missing from "
        "the merged Stream1+supplemental corpus.",
    )
    args = parser.parse_args()

    report = asyncio.run(
        run_free_rollout_eval(
            stream1_dir=Path(args.stream1_dir),
            split_manifest=Path(args.manifest),
            out_dir=Path(args.out_dir),
            agent_model_name_or_path=args.agent_model,
            agent_lora_path=args.agent_lora_path,
            agent_tokenizer_name_or_path=args.agent_tokenizer,
            simulator_model_name_or_path=args.simulator_model,
            simulator_lora_path=args.simulator_lora_path,
            simulator_tokenizer_name_or_path=args.simulator_tokenizer,
            max_samples=args.max_samples,
            rollouts_per_task=args.rollouts_per_task,
            max_turns=args.max_turns,
            agent_temperature=args.agent_temperature,
            agent_top_p=args.agent_top_p,
            agent_max_tokens=args.agent_max_tokens,
            simulator_temperature=args.simulator_temperature,
            simulator_top_p=args.simulator_top_p,
            simulator_max_tokens=args.simulator_max_tokens,
            agent_gpu_memory_utilization=args.agent_gpu_memory_utilization,
            simulator_gpu_memory_utilization=args.simulator_gpu_memory_utilization,
            max_model_len=args.max_model_len,
            leak_warn_threshold=args.leak_warn_threshold,
            task_type_filter=_parse_task_type_filter(args.task_type),
            resume=args.resume,
            probe_checkpoint=args.probe_checkpoint,
            probe_date=args.probe_date,
            pass_criterion=args.pass_criterion,
            reward_threshold=args.reward_threshold,
            write_learnability_sidecar_file=not args.no_learnability_sidecar,
            episode_concurrency=args.episode_concurrency,
            batch_max_wait_ms=args.batch_max_wait_ms,
            supplemental_task_jsonl=(
                [Path(p) for p in args.supplemental_task_jsonl]
                if args.supplemental_task_jsonl
                else None
            ),
            require_manifest_tasks=bool(args.require_manifest_tasks),
        )
    )
    print(json.dumps(report["free_rollout"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
