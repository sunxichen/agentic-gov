"""CPU-only, audit-only reorganization of the complete 960-row core surface.

This deliberately does not produce admissions, K8 work, generated data, or a
training plan.  It binds each current core candidate back to the frozen loader
inputs and makes missing difficulty, task-content, and Reward-v3 fields
explicit rather than inferring them from legacy probe columns.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from phase6.s4r2_final_eval_contract import (
    RECOVERY_C0_C15_TRAINING_ACTION_CENTER,
    RECOVERY_C0_C15_TRAINING_ACTION_SHARES,
    abf_finish_cell,
)
from phase6.s4r2_sr4_sampler_v3 import (
    DEFAULT_OVERLAY,
    DEFAULT_ROUTE,
    HARD_V2,
    HISTORICAL_T2,
    HISTORICAL_T7,
    SampleRecord,
    authenticate_lineage,
    load_sr4_pool,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "phase6/artifacts/s4r2_sr5_core_reorganization_dev_evidence"

SOURCE_LABELS = {
    HARD_V2: "hard_train_v2",
    HISTORICAL_T2: "historical_t2",
    HISTORICAL_T7: "historical_t7_hard",
}
SOURCE_ORDER = tuple(SOURCE_LABELS)
ACTIONS = tuple(RECOVERY_C0_C15_TRAINING_ACTION_SHARES)
UNKNOWN = "UNKNOWN"


class CoreReorganizationError(ValueError):
    """Raised when the frozen 960-candidate surface cannot be bound exactly."""


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_path(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _canonical_sha256(value: Mapping[str, Any]) -> str:
    return _sha256_bytes(
        json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode("utf-8")
    )


def _repo_relative(path: Path) -> str:
    try:
        return path.relative_to(REPO_ROOT).as_posix()
    except ValueError as exc:
        raise CoreReorganizationError(f"provenance input is outside repository: {path}") from exc


def _jsonl_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise CoreReorganizationError(f"missing required provenance input: {path}")
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise CoreReorganizationError(f"invalid JSONL at {path}:{line_no}") from exc
        if not isinstance(value, dict):
            raise CoreReorganizationError(f"non-object JSONL row at {path}:{line_no}")
        rows.append(
            {
                "line_no": line_no,
                "line_sha256": _sha256_bytes(line.encode("utf-8")),
                "value": value,
            }
        )
    return rows


def _index_by_task_id(rows: Iterable[Mapping[str, Any]], *, label: str) -> dict[str, Mapping[str, Any]]:
    indexed: dict[str, Mapping[str, Any]] = {}
    for row in rows:
        value = row["value"]
        if not isinstance(value, Mapping):
            raise CoreReorganizationError(f"{label}: malformed wrapped row")
        task_id = value.get("task_id")
        if not isinstance(task_id, str) or not task_id:
            raise CoreReorganizationError(f"{label}: missing task_id")
        if task_id in indexed:
            raise CoreReorganizationError(f"{label}: duplicate task_id={task_id!r}")
        indexed[task_id] = row
    return indexed


def _reference(path: Path, row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "path": _repo_relative(path),
        "file_sha256": _sha256_path(path),
        "line": int(row["line_no"]),
        "line_sha256": str(row["line_sha256"]),
    }


def _string_or_unknown(value: Any) -> str:
    return value if isinstance(value, str) and value else UNKNOWN


def _route_and_manifest_inputs() -> tuple[
    Path, dict[str, Path], dict[str, Mapping[str, Any]], dict[str, Mapping[str, Any]]
]:
    """Read only the route and its two historical manifests used by sampler-v3."""

    route_rows = _jsonl_rows(DEFAULT_ROUTE)
    if not route_rows or not isinstance(route_rows[0]["value"].get("_meta"), Mapping):
        raise CoreReorganizationError("learnability-v2 route has no metadata row")
    meta = route_rows[0]["value"]["_meta"]
    stream_path = meta.get("stream1_manifest_path")
    t7_path = meta.get("t7_manifest_path")
    if not isinstance(stream_path, str) or not isinstance(t7_path, str):
        raise CoreReorganizationError("learnability-v2 route metadata has missing manifests")
    paths = {
        HISTORICAL_T2: REPO_ROOT / stream_path,
        HISTORICAL_T7: REPO_ROOT / t7_path,
    }
    manifest_indexes = {
        source: _index_by_task_id(_jsonl_rows(path), label=SOURCE_LABELS[source])
        for source, path in paths.items()
    }
    route_indexes: dict[str, dict[str, Mapping[str, Any]]] = {
        HISTORICAL_T2: {},
        HISTORICAL_T7: {},
    }
    route_source_to_label = {"t2": HISTORICAL_T2, "t7": HISTORICAL_T7}
    for wrapped in route_rows[1:]:
        value = wrapped["value"]
        if value.get("v2_bucket") != "core":
            continue
        source = route_source_to_label.get(value.get("source"))
        task_id = value.get("task_id")
        if source is None or not isinstance(task_id, str) or not task_id:
            raise CoreReorganizationError("historical core route has malformed source or task_id")
        if task_id in route_indexes[source]:
            raise CoreReorganizationError(f"historical core route repeats task_id={task_id!r}")
        route_indexes[source][task_id] = wrapped
    return DEFAULT_ROUTE, paths, manifest_indexes, route_indexes


def _hard_input() -> tuple[Path, dict[str, Mapping[str, Any]]]:
    path = DEFAULT_OVERLAY / "direct_rl_manifest.jsonl"
    return path, _index_by_task_id(_jsonl_rows(path), label="hard_train_v2 direct_rl")


def _assert_loader_alignment(
    record: SampleRecord, raw_row: Mapping[str, Any], *, source: str
) -> None:
    """Fail closed rather than silently choosing one of disagreeing schemas."""

    fields = ("task_id", "task_type", "expected_terminal_action", "family_id")
    for field in fields:
        if getattr(record, field) != raw_row.get(field):
            raise CoreReorganizationError(
                f"loader/source disagreement for {source}:{record.task_id} field={field}"
            )


def _source_record(
    record: SampleRecord,
    *,
    route_path: Path,
    historical_paths: Mapping[str, Path],
    manifest_indexes: Mapping[str, Mapping[str, Mapping[str, Any]]],
    route_indexes: Mapping[str, Mapping[str, Mapping[str, Any]]],
    hard_path: Path,
    hard_index: Mapping[str, Mapping[str, Any]],
) -> tuple[Mapping[str, Any], dict[str, Any]]:
    if record.source == HARD_V2:
        wrapped = hard_index.get(record.task_id)
        if wrapped is None:
            raise CoreReorganizationError(f"hard_train_v2 candidate lacks source row: {record.task_id}")
        _assert_loader_alignment(record, wrapped["value"], source=record.source)
        return wrapped["value"], {"loader_input": _reference(hard_path, wrapped)}

    if record.source not in historical_paths:
        raise CoreReorganizationError(f"unexpected core source={record.source!r}")
    manifest = manifest_indexes[record.source].get(record.task_id)
    route = route_indexes[record.source].get(record.task_id)
    if manifest is None or route is None:
        raise CoreReorganizationError(
            f"historical candidate lacks manifest/route row: {record.source}:{record.task_id}"
        )
    _assert_loader_alignment(record, manifest["value"], source=record.source)
    return manifest["value"], {
        "loader_input": _reference(historical_paths[record.source], manifest),
        "core_route": _reference(route_path, route),
    }


def _duplicate_annotations(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Annotate observations; this function never removes or merges candidates."""

    by_raw_hash: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_task_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_raw_hash[row["provenance"]["loader_input"]["line_sha256"]].append(row)
        by_task_id[row["stable_identity"]["task_id"]].append(row)

    exact_groups = {
        digest: members for digest, members in by_raw_hash.items() if len(members) > 1
    }
    identity_groups = {
        task_id: members for task_id, members in by_task_id.items() if len(members) > 1
    }
    cross_source_groups = {
        task_id: members
        for task_id, members in identity_groups.items()
        if len({member["source"] for member in members}) > 1
    }
    for row in rows:
        raw_hash = row["provenance"]["loader_input"]["line_sha256"]
        task_id = row["stable_identity"]["task_id"]
        exact_group = exact_groups.get(raw_hash)
        identity_group = identity_groups.get(task_id)
        cross_source_group = cross_source_groups.get(task_id)
        row["deduplication"] = {
            "exact_duplicate_group": (
                f"raw:{raw_hash}" if exact_group is not None else UNKNOWN
            ),
            "identity_collision_group": (
                f"task_id:{task_id}" if identity_group is not None else UNKNOWN
            ),
            "content_collision_status": "UNKNOWN_NO_TASK_CONTENT_FIELD_IN_LOADER_INPUT",
            "cross_source_overlap_group": (
                f"task_id:{task_id}" if cross_source_group is not None else UNKNOWN
            ),
            "uniqueness_status": (
                "UNIQUE_BY_SOURCE_RECORD_AND_TASK_ID_CONTENT_UNASSESSABLE"
                if exact_group is None and identity_group is None
                else "RETAIN_ALL_PENDING_EXPLICIT_DUPLICATE_REVIEW"
            ),
            "retention_recommendation": "RETAIN_AS_AUDITABLE_RAW_CANDIDATE",
            "retention_reason": (
                "No observable duplicate/collision; task content is not present in loader inputs."
                if exact_group is None and identity_group is None
                else "Observed duplicate/collision is reported, not silently deleted or merged."
            ),
        }
    return {
        "candidate_count": len(rows),
        "exact_duplicate": {
            "group_count": len(exact_groups),
            "candidate_count_in_groups": sum(len(group) for group in exact_groups.values()),
            "definition": "same loader-input JSONL line SHA-256",
        },
        "identity_collision": {
            "group_count": len(identity_groups),
            "candidate_count_in_groups": sum(len(group) for group in identity_groups.values()),
            "definition": "same task_id independent of source",
        },
        "content_collision": {
            "status": "NOT_ASSESSABLE",
            "candidate_count_without_task_content_field": len(rows),
            "reason": "None of the direct sampler loader inputs carries prompt/messages/input/task-content.",
        },
        "cross_source_overlap": {
            "group_count": len(cross_source_groups),
            "candidate_count_in_groups": sum(len(group) for group in cross_source_groups.values()),
            "definition": "same task_id observed in more than one source",
        },
        "disposition": "NO_CANDIDATE_DELETED_OR_MERGED",
    }


def _action_gap_report(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    counts = Counter(str(row["expected_terminal_action"]) for row in rows)
    action_rows: dict[str, Any] = {}
    for action in ACTIONS:
        low, high = RECOVERY_C0_C15_TRAINING_ACTION_SHARES[action]
        center = RECOVERY_C0_C15_TRAINING_ACTION_CENTER[action]
        count = counts[action]
        share = count / total if total else 0.0
        action_rows[action] = {
            "candidate_count": count,
            "candidate_share": share,
            "contract_range": {"low": low, "high": high},
            "contract_center": center,
            "share_delta_from_center": share - center,
            "lower_share_shortfall_count_at_960_reference": max(0.0, low * total - count),
            "upper_share_excess_count_at_960_reference": max(0.0, count - high * total),
            "center_count_delta_at_960_reference": count - center * total,
        }
    abf = abf_finish_cell()
    abf_candidates = [
        row
        for row in rows
        if (row["task_type"], row["expected_terminal_action"]) == abf
    ]
    by_action_unknown_difficulty = {
        action: sum(1 for row in rows if row["expected_terminal_action"] == action)
        for action in ACTIONS
    }
    return {
        "reference_candidate_count": total,
        "action_composition": action_rows,
        "largest_lower_bound_shortfall": {
            "action": max(ACTIONS, key=lambda action: action_rows[action]["lower_share_shortfall_count_at_960_reference"]),
            "count": max(
                action_rows[action]["lower_share_shortfall_count_at_960_reference"] for action in ACTIONS
            ),
        },
        "largest_center_shortfall": {
            "action": min(ACTIONS, key=lambda action: action_rows[action]["center_count_delta_at_960_reference"]),
            "count": abs(
                min(action_rows[action]["center_count_delta_at_960_reference"] for action in ACTIONS)
            ),
        },
        "learnable_escalate_fwr_l1_l2": {
            "status": "NOT_QUANTIFIABLE",
            "reason": (
                "Difficulty/L1/L2 is absent from the direct loader inputs and every Reward-v3 "
                "eligibility is UNKNOWN; legacy success_count is excluded from this analysis."
            ),
            "known_l1_l2_candidate_count": 0,
            "unknown_difficulty_count_by_action": by_action_unknown_difficulty,
            "priority": "Evidence gap: characterize difficulty and Reward-v3 only after separate authorization; do not generate samples.",
        },
        "finish_retention": {
            "raw_finish_candidate_count": counts["Finish"],
            "recommendation": "RETAIN_ALL_FINISH_ROWS_AS_AUDITABLE_RAW_CANDIDATES",
            "reason": (
                "The observed Finish excess is a composition fact, not authorization to delete, relabel, "
                "or exclude individual candidates while difficulty and Reward-v3 remain UNKNOWN."
            ),
        },
        "abf_finish_direct_gradient_exposure": {
            "cell": list(abf),
            "core_candidate_count": len(abf_candidates),
            "required_share": 0.00,
            "admitted_candidate_count": 0,
            "actual_admitted_share": 0.00,
            "status": "ZERO_EXPOSURE_GUARD_REPORTED_NO_ADMISSION_OR_TRAINING",
        },
        "interpretation_boundary": (
            "All deltas are static 960-row reference arithmetic. They neither select rows nor instruct "
            "generation, relabeling, K8/probe work, CUDA, provider calls, or training."
        ),
    }


def _family_table(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    grouped: Counter[tuple[str, str, str, str, str]] = Counter(
        (
            str(row["source"]),
            str(row["task_type"]),
            str(row["expected_terminal_action"]),
            str(row["difficulty"]),
            str(row["family_id"]),
        )
        for row in rows
    )
    return [
        {
            "source": source,
            "task_type": task_type,
            "expected_terminal_action": action,
            "difficulty": difficulty,
            "family_id": family_id,
            "candidate_count": count,
            "reward_v3_eligibility": UNKNOWN,
            "gap_interpretation": "OBSERVATIONAL_ONLY_NO_SELECTION_OR_GENERATION",
        }
        for (source, task_type, action, difficulty, family_id), count in sorted(grouped.items())
    ]


def build_core_reorganization() -> dict[str, Any]:
    """Build a complete, fail-closed 960-row core inventory and gap analysis in memory."""

    # The frozen loader authenticates its own route and overlay contracts.  Its
    # legacy outcome columns are intentionally not copied into any artifact.
    records = [record for record in load_sr4_pool() if record.source in SOURCE_LABELS and record.route_bucket == "direct_rl"]
    lineage = authenticate_lineage()
    route_path, historical_paths, manifest_indexes, route_indexes = _route_and_manifest_inputs()
    hard_path, hard_index = _hard_input()

    expected_source_counts = {
        HARD_V2: 102,
        HISTORICAL_T2: 651,
        HISTORICAL_T7: 207,
    }
    observed_source_counts = Counter(record.source for record in records)
    if dict(observed_source_counts) != expected_source_counts:
        raise CoreReorganizationError(
            f"core source count mismatch: expected={expected_source_counts}, actual={dict(observed_source_counts)}"
        )

    rows: list[dict[str, Any]] = []
    for record in sorted(records, key=lambda item: (SOURCE_ORDER.index(item.source), item.task_id)):
        raw_row, provenance = _source_record(
            record,
            route_path=route_path,
            historical_paths=historical_paths,
            manifest_indexes=manifest_indexes,
            route_indexes=route_indexes,
            hard_path=hard_path,
            hard_index=hard_index,
        )
        source = SOURCE_LABELS[record.source]
        row = {
            "schema_version": 1,
            "stable_identity": {
                "canonical_candidate_id": f"{source}:{record.task_id}",
                "source": source,
                "task_id": record.task_id,
            },
            "source": source,
            "task_type": record.task_type,
            "expected_terminal_action": record.expected_terminal_action,
            "difficulty": UNKNOWN,
            "difficulty_status": "UNKNOWN_NO_DIFFICULTY_FIELD_IN_LOADER_INPUT",
            "family_id": _string_or_unknown(raw_row.get("family_id")),
            "concept_or_template": _string_or_unknown(
                raw_row.get("concept_template_prefix")
                or raw_row.get("decision_concept_primary")
                or raw_row.get("concept_id")
            ),
            "pair_id": _string_or_unknown(raw_row.get("pair_id")),
            "pair_side": _string_or_unknown(raw_row.get("pair_side")),
            "naturalization_of": _string_or_unknown(raw_row.get("naturalization_of")),
            "content_fingerprint": UNKNOWN,
            "content_fingerprint_status": "UNKNOWN_NO_TASK_CONTENT_FIELD_IN_LOADER_INPUT",
            "provenance": provenance,
            "reward_v3_eligibility": {
                "status": UNKNOWN,
                "reason": (
                    "No persisted Reward-v3 terminal-gated outcome is bound to this candidate; "
                    "legacy success_count/k is not reused."
                ),
            },
        }
        row["inventory_row_sha256"] = _canonical_sha256(row)
        rows.append(row)

    if len(rows) != 960:
        raise CoreReorganizationError(f"expected 960 canonical core candidates, got {len(rows)}")
    deduplication = _duplicate_annotations(rows)
    # Deduplication annotations are part of the canonical inventory binding.
    for row in rows:
        row["inventory_row_sha256"] = _canonical_sha256(
            {key: value for key, value in row.items() if key != "inventory_row_sha256"}
        )

    family_table = _family_table(rows)
    gap_report = _action_gap_report(rows)
    source_action_counts = {
        source: dict(
            sorted(
                Counter(
                    row["expected_terminal_action"] for row in rows if row["source"] == source
                ).items()
            )
        )
        for source in SOURCE_LABELS.values()
    }
    return {
        "inventory_rows": rows,
        "family_table": family_table,
        "report": {
            "schema_version": 1,
            "status": "CPU_ONLY_COMPLETE_CORE_REORGANIZATION_NO_K8_NO_TRAINING",
            "scope": "All 960 canonical direct-RL core candidates: hard_train_v2 + historical T2 + historical T7 hard.",
            "candidate_count": len(rows),
            "source_counts": {
                SOURCE_LABELS[source]: observed_source_counts[source] for source in SOURCE_ORDER
            },
            "terminal_action_counts": dict(sorted(Counter(row["expected_terminal_action"] for row in rows).items())),
            "source_terminal_action_counts": source_action_counts,
            "lineage": {
                "authenticated_loader_inputs": lineage,
                "historical_core_route": {"path": _repo_relative(route_path), "sha256": _sha256_path(route_path)},
                "historical_source_manifests": {
                    SOURCE_LABELS[source]: {"path": _repo_relative(path), "sha256": _sha256_path(path)}
                    for source, path in historical_paths.items()
                },
                "hard_train_v2_direct_rl_manifest": {
                    "path": _repo_relative(hard_path),
                    "sha256": _sha256_path(hard_path),
                },
            },
            "field_availability": {
                "stable_identity_source_task_id": "AVAILABLE",
                "task_type": "AVAILABLE",
                "expected_terminal_action": "AVAILABLE",
                "family_id": "AVAILABLE",
                "difficulty_l1_l2": "UNKNOWN_NO_FIELD",
                "task_content_for_content_deduplication": "UNKNOWN_NO_FIELD",
                "reward_v3_terminal_gated_outcome": "UNKNOWN_NO_FIELD",
                "legacy_success_count": "PRESENT_IN_SOME_LOADER_INPUTS_BUT_EXCLUDED_FROM_ELIGIBILITY_AND_GAPS",
            },
            "reward_v3_readiness": {
                "status": "UNKNOWN_FAIL_CLOSED",
                "unknown_candidate_count": len(rows),
                "legacy_success_count_is_not_reward_v3_provenance": True,
            },
            "deduplication": deduplication,
            "gap_analysis": gap_report,
            "stage1_120_task_panel": {
                "status": "PANEL_SCOPED_NO_GO_NOT_APPLIED_TO_960_CORE",
                "meaning": "Any Stage-1 120-task curriculum-panel NO-GO remains limited to that panel.",
            },
            "next_action": (
                "Do not start K8, probes, CUDA, provider/data generation, training, or final holdout. "
                "Use this artifact only to resolve structural field gaps under separate authorization."
            ),
            "authorization_boundary": {
                "cpu_only": True,
                "k8_started": False,
                "probe_executed": False,
                "cuda": False,
                "provider_calls": False,
                "data_generation": False,
                "training": False,
                "final_holdout_accessed": False,
            },
        },
    }


def _write_json(path: Path, value: Any) -> str:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return _sha256_path(path)


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    return _sha256_path(path)


def write_core_reorganization(output_dir: Path) -> dict[str, str]:
    """Write new evidence only; an existing evidence directory is never overwritten."""

    if output_dir.exists():
        raise CoreReorganizationError(f"refusing to overwrite evidence destination: {output_dir}")
    output_dir.mkdir(parents=True)
    data = build_core_reorganization()
    hashes = {
        "canonical_core_inventory.jsonl": _write_jsonl(
            output_dir / "canonical_core_inventory.jsonl", data["inventory_rows"]
        ),
        "source_task_action_difficulty_family_table.jsonl": _write_jsonl(
            output_dir / "source_task_action_difficulty_family_table.jsonl", data["family_table"]
        ),
        "core_reorganization_report.json": _write_json(
            output_dir / "core_reorganization_report.json", data["report"]
        ),
    }
    manifest = {
        "schema_version": 1,
        "status": "CPU_ONLY_COMPLETE_CORE_REORGANIZATION_NO_K8_NO_TRAINING",
        "files": dict(sorted(hashes.items())),
        "candidate_count": len(data["inventory_rows"]),
        "write_policy": "new evidence only; no existing evidence was overwritten",
    }
    hashes["manifest.json"] = _write_json(output_dir / "manifest.json", manifest)
    return dict(sorted(hashes.items()))


def cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CPU-only complete core reorganization and gap analysis")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)
    print(json.dumps(write_core_reorganization(args.output_dir), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
