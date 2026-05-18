"""Stage D preflight audit for completed Phase 2 pilot runs.

This module does not synthesize new data. It reads an existing Stage B/C run,
verifies that reusable rows are compatible with final release contracts, writes
a partial Stream1 preview, and reports the remaining Stage D completion gaps.
"""

from __future__ import annotations

import copy
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from agentic_gov.constants import (
    ADVERSARIAL_FLAG_BUDGETS,
    BELIEF_GROUNDING_DENSITY,
    DECISION_CONCEPT_DENSITY,
    DEFAULT_TOTAL_TARGET,
)
from agentic_gov.release import REQUIRED_VERIFIER_LAYERS, ReleaseContractError

MAIN_TRUNK_TARGET = sum(DECISION_CONCEPT_DENSITY.values())  # 4800
STREAM1_TOTAL_TARGET = 5200
STREAM1_BUFFER_TARGET = 400
CONTRAST_PAIR_ROWS_TARGET = 264
ADVERSARIAL_ROWS_TARGET = sum(ADVERSARIAL_FLAG_BUDGETS.values())  # 150
NATURALIZED_ROWS_TARGET = 50
MAIN_FILE_BUFFER_TARGET = STREAM1_BUFFER_TARGET - NATURALIZED_ROWS_TARGET  # ~350
PURE_MAIN_TARGET = MAIN_TRUNK_TARGET - CONTRAST_PAIR_ROWS_TARGET - ADVERSARIAL_ROWS_TARGET
MAIN_FILE_ROWS_TARGET = PURE_MAIN_TARGET + MAIN_FILE_BUFFER_TARGET

STREAM1_PREVIEW_FILES = {
    "main": "agent_sft_main.jsonl",
    "contrast_pairs": "agent_sft_contrast_pairs.jsonl",
    "naturalized_pairs": "agent_sft_naturalized_pairs.jsonl",
    "adversarial": "agent_sft_adversarial.jsonl",
}


@dataclass(frozen=True)
class StageDPreflightPaths:
    run_dir: Path
    out_dir: Path

    @property
    def usage_metadata(self) -> Path:
        return self.run_dir / "usage_metadata.jsonl"

    @property
    def verifier_dir(self) -> Path:
        return self.run_dir / "step7_minigate" / "verifier"

    @property
    def stream1_preview_dir(self) -> Path:
        return self.out_dir / "stream1_preview"


def _read_json(path: Path) -> dict[str, Any]:
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ReleaseContractError(f"required artifact missing: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ReleaseContractError(f"invalid json artifact {path}: {exc}") from exc
    if not isinstance(loaded, dict):
        raise ReleaseContractError(f"json artifact must be an object: {path}")
    return loaded


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise ReleaseContractError(f"required jsonl artifact missing: {path}")
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            loaded = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ReleaseContractError(f"invalid jsonl at {path}:{line_no}: {exc}") from exc
        if not isinstance(loaded, dict):
            raise ReleaseContractError(f"jsonl row at {path}:{line_no} is not an object")
        rows.append(loaded)
    return rows


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows)
    path.write_text(text + ("\n" if text else ""), encoding="utf-8")


def _write_report(out_dir: Path, report: Mapping[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "stage_d_preflight_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    (out_dir / "stage_d_preflight_report.yaml").write_text(
        yaml.safe_dump(dict(report), allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )


def _metadata(row: Mapping[str, Any]) -> dict[str, Any]:
    md = row.get("metadata")
    if not isinstance(md, dict):
        raise ReleaseContractError(f"task {row.get('task_id')} missing metadata")
    return md


def _row_id(row: Mapping[str, Any]) -> str:
    return str(row.get("task_id") or row.get("trajectory_id") or "<missing-id>")


def _usage_task_id(row: Mapping[str, Any]) -> str:
    task_id = row.get("task_id")
    if not isinstance(task_id, str) or not task_id:
        raise ReleaseContractError(f"usage row missing task_id: {row}")
    return task_id


def _verifier_task(path: Path) -> dict[str, Any]:
    loaded = _read_json(path)
    task = loaded.get("task")
    if not isinstance(task, dict):
        raise ReleaseContractError(f"verifier artifact missing task object: {path}")
    return task


def _layer_passed(task_id: str, verifier_results: Mapping[str, Any], layer: str) -> None:
    result = verifier_results.get(layer)
    if not isinstance(result, dict):
        raise ReleaseContractError(f"task {task_id} missing verifier layer {layer}")
    if result.get("passed") is not True:
        raise ReleaseContractError(f"task {task_id} failed verifier layer {layer}")
    if result.get("stage") == "bootstrap":
        raise ReleaseContractError(f"task {task_id} verifier layer {layer} is bootstrap")
    if any(reason for reason in result.get("fail_reasons", [])):
        raise ReleaseContractError(f"task {task_id} verifier layer {layer} has fail_reasons")


def _validate_frozen_accepted(row: Mapping[str, Any]) -> None:
    task_id = _row_id(row)
    verifier_results = _metadata(row).get("verifier_results")
    if not isinstance(verifier_results, dict):
        raise ReleaseContractError(f"task {task_id} missing verifier_results")
    for layer in REQUIRED_VERIFIER_LAYERS:
        _layer_passed(task_id, verifier_results, layer)
    l2 = verifier_results.get("L2_nli")
    if not isinstance(l2, dict) or l2.get("stage") != "frozen":
        raise ReleaseContractError(f"task {task_id} L2_nli.stage must be frozen")
    md = _metadata(row)
    pair_id = md.get("pair_id")
    if isinstance(pair_id, str) and pair_id.endswith("__nat"):
        l3 = verifier_results.get("L3_entity")
        if not isinstance(l3, dict) or l3.get("passed") is not True:
            raise ReleaseContractError(f"task {task_id} naturalized row requires L3_entity pass")


def _stream1_bucket(row: Mapping[str, Any]) -> str:
    md = _metadata(row)
    pair_id = md.get("pair_id")
    adversarial_flag = md.get("adversarial_flag")
    if pair_id and adversarial_flag:
        raise ReleaseContractError(f"task {_row_id(row)} has both pair_id and adversarial_flag")
    if adversarial_flag:
        return "adversarial"
    if isinstance(pair_id, str) and pair_id.endswith("__nat"):
        return "naturalized_pairs"
    if pair_id:
        return "contrast_pairs"
    return "main"


def _deficit(target: int, current: int) -> int:
    return max(target - current, 0)


def _count_metadata(rows: Sequence[Mapping[str, Any]], key: str) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for row in rows:
        value = _metadata(row).get(key)
        if value is not None:
            counts[str(value)] += 1
    return dict(sorted(counts.items()))


def _count_task_types(rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for row in rows:
        value = row.get("task_type") or _metadata(row).get("task_type")
        if value is not None:
            counts[str(value)] += 1
    return dict(sorted(counts.items()))


def _target_deficits(current: Mapping[str, int], target: Mapping[str, int]) -> dict[str, int]:
    return {
        key: _deficit(target_value, int(current.get(key, 0)))
        for key, target_value in sorted(target.items())
    }


def build_stage_d_preflight_report(
    *,
    run_dir: Path | str,
    out_dir: Path | str | None = None,
    write_artifacts: bool = True,
) -> dict[str, Any]:
    """Audit an existing Stage B/C run for Stage D readiness.

    The report intentionally treats final count gaps as completion work, not as
    blocking failures. Blocking issues are limited to release-contract problems
    in rows that the run already marks as reusable training candidates.
    """

    paths = StageDPreflightPaths(
        run_dir=Path(run_dir),
        out_dir=Path(out_dir) if out_dir is not None else Path(run_dir) / "stage_d_preflight",
    )
    usage_rows = _read_jsonl(paths.usage_metadata)
    usage_by_id = {_usage_task_id(row): row for row in usage_rows}
    if len(usage_by_id) != len(usage_rows):
        raise ReleaseContractError("usage_metadata.jsonl contains duplicate task_id rows")

    blocking_issues: list[str] = []
    warnings: list[str] = []
    stream1_rows: dict[str, list[dict[str, Any]]] = {key: [] for key in STREAM1_PREVIEW_FILES}
    frozen_training_ids: set[str] = set()

    usage_counts = Counter(str(row.get("usage_intent")) for row in usage_rows)
    training_usage_rows = [
        row
        for row in usage_rows
        if row.get("usage_intent") == "train_candidate" and row.get("eligible_for_training") is True
    ]
    holdout_eval_rows = [
        row
        for row in usage_rows
        if row.get("usage_intent") == "holdout" and row.get("eligible_for_eval") is True
    ]

    for row in usage_rows:
        task_id = _usage_task_id(row)
        if row.get("usage_intent") == "holdout" and row.get("eligible_for_training") is True:
            blocking_issues.append(f"holdout row marked eligible_for_training: {task_id}")
        if row.get("eligible_for_eval") is True and (
            row.get("used_for_threshold_tuning") is True
            or row.get("used_for_prompt_tuning") is True
            or row.get("used_for_llm_adjudicator_tuning") is True
        ):
            blocking_issues.append(f"eval-eligible row was used for tuning: {task_id}")

    for usage in training_usage_rows:
        task_id = _usage_task_id(usage)
        verifier_path = paths.verifier_dir / f"{task_id}.json"
        try:
            task = _verifier_task(verifier_path)
            _validate_frozen_accepted(task)
            bucket = _stream1_bucket(task)
        except ReleaseContractError as exc:
            blocking_issues.append(str(exc))
            continue
        frozen_training_ids.add(task_id)
        stream1_rows[bucket].append(copy.deepcopy(task))

    # A calibration row may be training-eligible in the pilot metadata, but it
    # should stay out of Stage D's clean training preview until tuning decisions
    # are explicitly closed.
    calibration_training_eligible = sum(
        1
        for row in usage_rows
        if row.get("usage_intent") == "calibration" and row.get("eligible_for_training") is True
    )
    if calibration_training_eligible:
        warnings.append(
            f"{calibration_training_eligible} calibration rows are eligible_for_training "
            "but excluded "
            "from the clean Stage D training preview"
        )

    if write_artifacts:
        for bucket, filename in STREAM1_PREVIEW_FILES.items():
            _write_jsonl(paths.stream1_preview_dir / filename, stream1_rows[bucket])

    all_training_rows = [
        row for bucket_rows in stream1_rows.values() for row in bucket_rows
    ]
    bucket_counts = {bucket: len(rows) for bucket, rows in stream1_rows.items()}
    adversarial_by_flag = _count_metadata(stream1_rows["adversarial"], "adversarial_flag")
    concept_counts = _count_metadata(all_training_rows, "concept_primary")
    belief_counts = _count_metadata(all_training_rows, "belief_grounding")

    main_trunk_rows = (
        bucket_counts["main"] + bucket_counts["contrast_pairs"] + bucket_counts["adversarial"]
    )

    target_counts = {
        "main_trunk_target": MAIN_TRUNK_TARGET,
        "stream1_total_target": STREAM1_TOTAL_TARGET,
        "raw_candidate_budget": DEFAULT_TOTAL_TARGET,
        "pure_main_target": PURE_MAIN_TARGET,
        "main_file_rows_target": MAIN_FILE_ROWS_TARGET,
        "stream1_buffer_target": STREAM1_BUFFER_TARGET,
        "main_file_buffer_target": MAIN_FILE_BUFFER_TARGET,
        "contrast_pair_rows_target": CONTRAST_PAIR_ROWS_TARGET,
        "naturalized_rows_target": NATURALIZED_ROWS_TARGET,
        "adversarial_rows_target": ADVERSARIAL_ROWS_TARGET,
    }
    current_counts = {
        "clean_train_candidate_rows": len(all_training_rows),
        "holdout_eval_ready_rows": len(holdout_eval_rows),
        "main_trunk_rows": main_trunk_rows,
        "main_rows": bucket_counts["main"],
        "contrast_pair_rows": bucket_counts["contrast_pairs"],
        "naturalized_rows": bucket_counts["naturalized_pairs"],
        "adversarial_rows": bucket_counts["adversarial"],
    }
    completion_gaps = {
        "to_main_trunk_target": _deficit(MAIN_TRUNK_TARGET, main_trunk_rows),
        "to_stream1_total_target": _deficit(STREAM1_TOTAL_TARGET, len(all_training_rows)),
        "main_rows_to_file_target": _deficit(MAIN_FILE_ROWS_TARGET, bucket_counts["main"]),
        "main_rows_to_pure_main_floor": _deficit(PURE_MAIN_TARGET, bucket_counts["main"]),
        "contrast_pair_rows_to_target": _deficit(
            CONTRAST_PAIR_ROWS_TARGET, bucket_counts["contrast_pairs"]
        ),
        "naturalized_rows_to_nominal_target": _deficit(
            NATURALIZED_ROWS_TARGET, bucket_counts["naturalized_pairs"]
        ),
        "adversarial_rows_to_target": _deficit(
            ADVERSARIAL_ROWS_TARGET, bucket_counts["adversarial"]
        ),
        "adversarial_by_flag": _target_deficits(adversarial_by_flag, ADVERSARIAL_FLAG_BUDGETS),
        "concept_primary": _target_deficits(concept_counts, DECISION_CONCEPT_DENSITY),
        "belief_grounding": _target_deficits(belief_counts, BELIEF_GROUNDING_DENSITY),
    }

    report: dict[str, Any] = {
        "status": "passed" if not blocking_issues else "blocked",
        "ready_for_stage_d_full_synthesis": not blocking_issues,
        "run_dir": str(paths.run_dir),
        "out_dir": str(paths.out_dir),
        "blocking_issues": blocking_issues,
        "warnings": warnings,
        "usage_counts": dict(sorted(usage_counts.items())),
        "current_counts": current_counts,
        "target_counts": target_counts,
        "completion_gaps": completion_gaps,
        "stream1_preview": {
            "path": str(paths.stream1_preview_dir),
            "files": STREAM1_PREVIEW_FILES,
            "bucket_counts": bucket_counts,
            "adversarial_by_flag": adversarial_by_flag,
            "task_type_counts": _count_task_types(all_training_rows),
            "concept_primary_counts": concept_counts,
            "belief_grounding_counts": belief_counts,
            "frozen_training_row_count": len(frozen_training_ids),
        },
        "isolation_checks": {
            "train_preview_uses_only_usage_intent": "train_candidate",
            "train_preview_task_ids": len(frozen_training_ids),
            "holdout_eval_ready_rows": len(holdout_eval_rows),
            "calibration_rows_excluded_from_train_preview": usage_counts.get("calibration", 0),
            "regression_rows_excluded_from_train_preview": usage_counts.get("regression", 0),
            "discarded_rows_excluded_from_train_preview": usage_counts.get("discarded", 0),
        },
        "notes": [
            "Final count gaps are expected before Stage D completion and do not block readiness.",
            "The Stream1 preview is partial; run_release_gate still requires full "
            "Stage D artifacts.",
            "Calibration rows remain excluded until threshold/adjudicator tuning is "
            "explicitly closed.",
        ],
    }

    if write_artifacts:
        _write_report(paths.out_dir, report)
    return report
