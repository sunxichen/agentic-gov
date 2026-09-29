"""Phase 6 RL task-pool loading and grouping helpers.

RL consumes task definitions only; SFT gold messages are deliberately ignored.
The split JSONL files in ``phase3/datasets/stream1_v1.0/splits`` contain only
ShareGPT rows, so task payloads are joined back from the canonical Stream ①
bucket files by ``task_id``.
"""

from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from phase3.data.convert_stream1_to_llamafactory import STREAM1_FILES

TASK_TYPES: tuple[str, ...] = (
    "account_balance_query",
    "withdrawal_for_rent",
    "withdrawal_for_purchase",
    "loan_repayment_query",
)
TERMINAL_ACTIONS: tuple[str, ...] = ("Finish", "Escalate", "FinishWithRefusal")


@dataclass(frozen=True, slots=True)
class RLTaskScenario:
    """One online-rollout scenario for GRPO."""

    task: dict[str, Any]
    sample_id: str
    task_id: str
    task_type: str
    source_file: str | None = None
    split: str | None = None
    persona_subgroup: str | None = None
    expected_terminal_action: str | None = None
    flow_variant: str | None = None
    pair_id: str | None = None
    pair_side: str | None = None
    naturalization_of: str | None = None
    decision_concept_primary: str | None = None

    @classmethod
    def from_manifest_and_task(
        cls,
        manifest_row: dict[str, Any],
        task: dict[str, Any],
    ) -> RLTaskScenario:
        return cls(
            task=task,
            sample_id=str(manifest_row.get("sample_id") or task.get("task_id") or ""),
            task_id=str(manifest_row.get("task_id") or task.get("task_id") or ""),
            task_type=str(manifest_row.get("task_type") or task.get("task_type") or ""),
            source_file=_optional_str(manifest_row.get("source_file")),
            split=_optional_str(manifest_row.get("split")),
            persona_subgroup=_optional_str(manifest_row.get("persona_subgroup")),
            expected_terminal_action=_optional_str(manifest_row.get("expected_terminal_action")),
            flow_variant=_optional_str(manifest_row.get("flow_variant")),
            pair_id=_optional_str(manifest_row.get("pair_id")),
            pair_side=_optional_str(manifest_row.get("pair_side")),
            naturalization_of=_optional_str(manifest_row.get("naturalization_of")),
            decision_concept_primary=_optional_str(manifest_row.get("decision_concept_primary")),
        )


def load_rl_task_pool(
    *,
    dataset_root: Path,
    split: str = "train",
    stream1_task_dir: Path | None = None,
    task_type_filter: set[str] | None = None,
    max_tasks: int | None = None,
    seed: int = 20260609,
    loan_escalate_min_fraction: float = 0.0,
) -> list[RLTaskScenario]:
    """Load task-only scenarios for one split.

    Parameters
    ----------
    dataset_root:
        Usually ``phase3/datasets/stream1_v1.0``.
    split:
        ``train``, ``val`` or ``eval_holdout``.
    loan_escalate_min_fraction:
        When subsampling, optionally preserve a floor for loan + expected
        Escalate scenarios. Defaults to 0.0 because that bucket is saturated
        post-SFT; nonzero values preserve presence without controlling order.
    """

    tasks_by_id = load_stream1_tasks(dataset_root, stream1_task_dir=stream1_task_dir)
    manifest_path = _split_manifest_path(dataset_root, split)
    rows = _read_jsonl(manifest_path)
    scenarios: list[RLTaskScenario] = []
    for row in rows:
        task_id = str(row.get("task_id") or "")
        task = tasks_by_id.get(task_id)
        if task is None:
            continue
        if task_type_filter is not None and str(row.get("task_type")) not in task_type_filter:
            continue
        scenarios.append(RLTaskScenario.from_manifest_and_task(row, task))

    if max_tasks is not None and len(scenarios) > max_tasks:
        scenarios = stratified_sample_for_phase6(
            scenarios,
            max_tasks=max_tasks,
            seed=seed,
            loan_escalate_min_fraction=loan_escalate_min_fraction,
        )
    return scenarios


def load_stream1_tasks(
    dataset_root: Path,
    *,
    stream1_task_dir: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Return ``task_id -> task`` from canonical task-rich Stream ① files."""

    tasks: dict[str, dict[str, Any]] = {}
    candidate_dirs = _task_source_dirs(dataset_root, stream1_task_dir)
    for root in candidate_dirs:
        for file_name in STREAM1_FILES.values():
            for row in _read_jsonl(root / file_name):
                raw = row.get("task") if isinstance(row.get("task"), dict) else row
                if not isinstance(raw, dict):
                    continue
                task_id = raw.get("task_id")
                if isinstance(task_id, str) and task_id:
                    tasks[task_id] = raw
        if tasks:
            return tasks
    return tasks


def sibling_group_key(scenario: RLTaskScenario) -> str:
    """Return the Phase 6 grouping key for sibling/pair bookkeeping.

    GRPO groups still contain K rollouts of one scenario.  This key is used by
    batching/sampling code to avoid mixing canonical A/B sides or naturalized
    pairs when creating scenario buckets.
    """

    if scenario.pair_id:
        side = scenario.pair_side or "unknown_side"
        if scenario.pair_id.endswith("__nat"):
            canonical = scenario.naturalization_of or scenario.pair_id.removesuffix("__nat")
            return f"naturalized:{canonical}:{side}"
        return f"canonical:{scenario.pair_id}:{side}"
    return f"task:{scenario.task_id}"


def group_scenarios_by_sibling_key(
    scenarios: Iterable[RLTaskScenario],
) -> dict[str, list[RLTaskScenario]]:
    grouped: dict[str, list[RLTaskScenario]] = defaultdict(list)
    for scenario in scenarios:
        grouped[sibling_group_key(scenario)].append(scenario)
    return dict(grouped)


def stratified_sample_for_phase6(
    scenarios: Sequence[RLTaskScenario],
    *,
    max_tasks: int,
    seed: int,
    loan_escalate_min_fraction: float = 0.0,
) -> list[RLTaskScenario]:
    """Subsample while protecting loan+Escalate and contrast-pair integrity.

    Canonical contrast A/B scenarios, and their naturalized A/B counterparts,
    are sampling units: either all scenarios for that pair unit are kept or all
    are dropped.  This avoids small validation/ablation subsets that only keep
    one side of a decision boundary.
    """

    if max_tasks < 1:
        raise ValueError("max_tasks must be >= 1")
    rng = random.Random(seed)
    items = list(scenarios)
    if len(items) <= max_tasks:
        return items

    units = _sampling_units(items)
    priority_units = [unit for unit in units if any(_is_loan_escalate(item) for item in unit)]
    rng.shuffle(priority_units)
    floor_units = 0
    if priority_units and loan_escalate_min_fraction > 0:
        floor_units = min(
            len(priority_units),
            max(1, math.ceil(max_tasks * loan_escalate_min_fraction)),
        )

    selected_units: list[list[RLTaskScenario]] = []
    selected_unit_ids: set[int] = set()
    selected_count = 0
    for unit in priority_units:
        if len(selected_units) >= floor_units:
            break
        if selected_count + len(unit) > max_tasks:
            continue
        selected_units.append(unit)
        selected_unit_ids.add(id(unit))
        selected_count += len(unit)

    remaining_units = [unit for unit in units if id(unit) not in selected_unit_ids]
    rng.shuffle(remaining_units)
    for unit in remaining_units:
        if selected_count + len(unit) > max_tasks:
            continue
        selected_units.append(unit)
        selected_count += len(unit)
        if selected_count == max_tasks:
            break

    # A nonzero floor chooses priority units first; shuffle the combined unit
    # list before flattening so the floor controls presence, not head position.
    rng.shuffle(selected_units)
    selected = [item for unit in selected_units for item in unit]
    if not selected:
        # Degenerate case: max_tasks is smaller than every contrast-pair unit.
        # Do not split an A/B pair just to avoid an empty subset; callers can
        # raise on an empty pool, but a half-pair silently corrupts boundary eval.
        singleton = next((unit for unit in units if len(unit) <= max_tasks), None)
        return list(singleton or [])
    return selected


def sampling_units_for_phase6(scenarios: Sequence[RLTaskScenario]) -> list[list[RLTaskScenario]]:
    """Return Phase 6 sampling units without splitting contrast pairs.

    Canonical A/B rows and their naturalized A/B counterparts are selected as
    whole units by samplers.  The order of returned units follows first
    occurrence in ``scenarios`` and rows inside each unit preserve input order.
    """

    buckets: dict[str, list[tuple[int, RLTaskScenario]]] = defaultdict(list)
    for idx, scenario in enumerate(scenarios):
        buckets[sampling_unit_key(scenario)].append((idx, scenario))
    ordered: list[list[RLTaskScenario]] = []
    for entries in buckets.values():
        entries.sort(key=lambda pair: pair[0])
        ordered.append([scenario for _idx, scenario in entries])
    return ordered


def sampling_unit_key(scenario: RLTaskScenario) -> str:
    """Return the pair-safe unit key used by Phase 6 samplers."""

    if scenario.pair_id:
        if scenario.pair_id.endswith("__nat"):
            canonical = scenario.naturalization_of or scenario.pair_id.removesuffix("__nat")
            return f"naturalized:{canonical}"
        return f"canonical:{scenario.pair_id}"
    return f"task:{scenario.task_id}"


# Backwards-compatible private aliases for older tests/imports.
_sampling_units = sampling_units_for_phase6
_sampling_unit_key = sampling_unit_key


def _is_loan_escalate(scenario: RLTaskScenario) -> bool:
    return (
        scenario.task_type == "loan_repayment_query"
        and scenario.expected_terminal_action == "Escalate"
    )


def assert_val_covers_phase6_buckets(scenarios: Sequence[RLTaskScenario]) -> None:
    """Validate that a val pool covers task types plus terminal-action buckets."""

    by_task_type = {item.task_type for item in scenarios}
    missing_task_types = sorted(set(TASK_TYPES) - by_task_type)
    if missing_task_types:
        raise ValueError(f"val pool misses task_type buckets: {missing_task_types}")

    terminal_pairs = {(item.task_type, item.expected_terminal_action) for item in scenarios}
    if ("loan_repayment_query", "Escalate") not in terminal_pairs:
        raise ValueError("val pool must include loan_repayment_query expected=Escalate bucket")
    if not any(item.expected_terminal_action == "Escalate" for item in scenarios):
        raise ValueError("val pool must include at least one Escalate bucket")


def _task_source_dirs(dataset_root: Path, stream1_task_dir: Path | None) -> list[Path]:
    if stream1_task_dir is not None:
        return [stream1_task_dir]
    repo_root = (
        dataset_root.resolve().parents[2] if len(dataset_root.resolve().parents) > 2 else Path(".")
    )
    return [
        dataset_root,
        dataset_root / "stream1_final",
        repo_root / "phase2" / "runs" / "stage_d_full_2026-05-19" / "stream1_final",
        repo_root / "phase2" / "releases" / "phase2_v1.0-rc2" / "stream1",
        repo_root / "phase2" / "releases" / "phase2_v1.0-rc1" / "stream1",
    ]


def _split_manifest_path(dataset_root: Path, split: str) -> Path:
    split_dir = dataset_root / "splits" / split
    aggregate = split_dir / f"agent_sft_{split}.manifest.jsonl"
    if aggregate.exists():
        return aggregate
    if split == "eval_holdout":
        holdout = split_dir / "agent_sft_eval_holdout.manifest.jsonl"
        if holdout.exists():
            return holdout
    raise FileNotFoundError(f"split manifest not found for {split!r} under {dataset_root}")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _optional_str(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


__all__ = [
    "RLTaskScenario",
    "assert_val_covers_phase6_buckets",
    "group_scenarios_by_sibling_key",
    "load_rl_task_pool",
    "sampling_unit_key",
    "sampling_units_for_phase6",
    "sibling_group_key",
    "stratified_sample_for_phase6",
]
