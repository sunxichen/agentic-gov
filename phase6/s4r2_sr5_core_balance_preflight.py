"""CPU-only PRE_K8 core balance feasibility and generation preflight.

This module is deliberately narrow: it consumes the two immutable core audit
artifacts, calculates action-count feasibility, and writes deterministic
non-admission skeleton queues.  It never calls a provider, generates data,
starts K8, or creates a training packet.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from phase6.s4r2_final_eval_contract import (
    RECOVERY_C0_C15_TRAINING_ACTION_CENTER,
    RECOVERY_C0_C15_TRAINING_ACTION_SHARES,
    abf_finish_cell,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PAYLOAD_EVIDENCE_DIR = REPO_ROOT / "phase6/artifacts/s4r2_sr5_core_payload_provenance_dev_evidence"
PAYLOAD_INVENTORY_PATH = PAYLOAD_EVIDENCE_DIR / "recovered_task_provenance_inventory.jsonl"
PAYLOAD_REPORT_PATH = PAYLOAD_EVIDENCE_DIR / "provenance_recovery_report.json"
FAMILY_ZERO_PATH = PAYLOAD_EVIDENCE_DIR / "family_action_zero_matrix.jsonl"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "phase6/artifacts/s4r2_sr5_core_balance_preflight_dev_evidence"

ACTIONS = tuple(RECOVERY_C0_C15_TRAINING_ACTION_SHARES)
SOURCES = ("hard_train_v2", "historical_t2", "historical_t7_hard")
PRE_K8_STATUS = "PRE_K8_PENDING_NOT_ADMISSION_OR_GRADIENT_ELIGIBILITY"
UNKNOWN = "UNKNOWN"


class CoreBalancePreflightError(ValueError):
    """Raised when immutable core evidence cannot support this audit-only preflight."""


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_path(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _stable_hash(value: str) -> str:
    return _sha256_bytes(value.encode("utf-8"))


def _canonical_sha256(value: Mapping[str, Any]) -> str:
    return _sha256_bytes(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )


def _relative(path: Path) -> str:
    try:
        return path.relative_to(REPO_ROOT).as_posix()
    except ValueError as exc:
        raise CoreBalancePreflightError(f"path outside repository: {path}") from exc


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise CoreBalancePreflightError(f"required input missing: {path}")
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise CoreBalancePreflightError(f"invalid JSONL at {path}:{line_no}") from exc
        if not isinstance(value, dict):
            raise CoreBalancePreflightError(f"non-object JSONL row at {path}:{line_no}")
        rows.append(value)
    return rows


def _ceil_percent(total: int, percent: int) -> int:
    return math.ceil(total * percent / 100)


def _floor_percent(total: int, percent: int) -> int:
    return math.floor(total * percent / 100)


def _load_inputs() -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], dict[str, str]]:
    rows = _read_jsonl(PAYLOAD_INVENTORY_PATH)
    family_zero = _read_jsonl(FAMILY_ZERO_PATH)
    report = json.loads(PAYLOAD_REPORT_PATH.read_text(encoding="utf-8"))
    if not isinstance(report, dict):
        raise CoreBalancePreflightError("payload provenance report must be an object")
    if len(rows) != 960 or report.get("candidate_count") != 960:
        raise CoreBalancePreflightError("payload provenance evidence does not bind 960 candidates")
    if Counter(row.get("source") for row in rows) != {
        "hard_train_v2": 102,
        "historical_t2": 651,
        "historical_t7_hard": 207,
    }:
        raise CoreBalancePreflightError("payload provenance source counts differ from locked core")
    if Counter(row.get("expected_terminal_action") for row in rows) != {
        "Finish": 831,
        "Escalate": 101,
        "FinishWithRefusal": 28,
    }:
        raise CoreBalancePreflightError("payload provenance terminal-action counts differ from locked core")
    if report.get("difficulty_recovery", {}).get("explicit_l1_l2_candidate_count") != 0:
        raise CoreBalancePreflightError("explicit L1/L2 premise no longer matches locked evidence")
    guards = report.get("inherited_guards", {})
    if guards.get("abf_account_balance_query_finish_direct_gradient_required_share") != 0.0:
        raise CoreBalancePreflightError("ABF direct-gradient zero guard missing")
    if guards.get("reward_v3") != "UNKNOWN_960_FAIL_CLOSED":
        raise CoreBalancePreflightError("Reward-v3 UNKNOWN guard missing")
    if guards.get("stage1_120_task_panel") != "PANEL_SCOPED_NO_GO_NOT_APPLIED_TO_960_CORE":
        raise CoreBalancePreflightError("Stage-1 panel scope guard missing")
    return rows, family_zero, report, {
        "recovered_task_provenance_inventory.jsonl": _sha256_path(PAYLOAD_INVENTORY_PATH),
        "family_action_zero_matrix.jsonl": _sha256_path(FAMILY_ZERO_PATH),
        "provenance_recovery_report.json": _sha256_path(PAYLOAD_REPORT_PATH),
    }


def _is_abf_finish(row: Mapping[str, Any]) -> bool:
    return (row["task_type"], row["expected_terminal_action"]) == abf_finish_cell()


def _available_counts(rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    return {action: sum(row["expected_terminal_action"] == action and not _is_abf_finish(row) for row in rows) for action in ACTIONS}


def _range_vectors(total: int, available: Mapping[str, int]) -> list[dict[str, int]]:
    """Return all integer action vectors meeting the fixed recovery ranges."""

    f_low, f_high = (_ceil_percent(total, 45), _floor_percent(total, 55))
    e_low, e_high = (_ceil_percent(total, 20), _floor_percent(total, 30))
    r_low, r_high = (_ceil_percent(total, 20), _floor_percent(total, 30))
    vectors: list[dict[str, int]] = []
    for refusal in range(r_low, min(r_high, available["FinishWithRefusal"]) + 1):
        for escalate in range(e_low, min(e_high, available["Escalate"]) + 1):
            finish = total - refusal - escalate
            if f_low <= finish <= f_high and finish <= available["Finish"]:
                vectors.append(
                    {
                        "Finish": finish,
                        "Escalate": escalate,
                        "FinishWithRefusal": refusal,
                    }
                )
    return vectors


def _maximum_range_total(available: Mapping[str, int]) -> tuple[int, list[dict[str, int]]]:
    for total in range(sum(available.values()), -1, -1):
        vectors = _range_vectors(total, available)
        if vectors:
            return total, vectors
    raise CoreBalancePreflightError("no range-compliant existing-only action vector")


def _maximum_exact_center_vector(available: Mapping[str, int]) -> dict[str, int]:
    for total in range(sum(available.values()), -1, -1):
        if total % 4:
            continue
        vector = {"Finish": total // 2, "Escalate": total // 4, "FinishWithRefusal": total // 4}
        if all(vector[action] <= available[action] for action in ACTIONS):
            return vector
    raise CoreBalancePreflightError("no exact-center existing-only action vector")


def _select_action_rows(candidates: Sequence[Mapping[str, Any]], quota: int) -> list[Mapping[str, Any]]:
    """Select by source/task/family coverage only, then stable identity hash."""

    remaining = list(candidates)
    selected: list[Mapping[str, Any]] = []
    source_counts: Counter[str] = Counter()
    task_counts: Counter[str] = Counter()
    source_task_counts: Counter[tuple[str, str]] = Counter()
    family_counts: Counter[tuple[str, str, str]] = Counter()
    while len(selected) < quota:
        if not remaining:
            raise CoreBalancePreflightError("selection quota exceeds available action candidates")

        def score(row: Mapping[str, Any]) -> tuple[int, int, int, int, int, int, int, str]:
            source = str(row["source"])
            task_type = str(row["task_type"])
            family = str(row["family_id"])
            source_task = (source, task_type)
            source_task_family = (source, task_type, family)
            # Higher novelty is better; lower current concentration is better.
            return (
                int(source_task not in source_task_counts),
                int(source not in source_counts),
                int(task_type not in task_counts),
                int(source_task_family not in family_counts),
                -source_task_counts[source_task],
                -source_counts[source],
                -task_counts[task_type],
                _stable_hash(str(row["stable_identity"]["canonical_candidate_id"])),
            )

        picked = max(remaining, key=score)
        selected.append(picked)
        remaining.remove(picked)
        source = str(picked["source"])
        task_type = str(picked["task_type"])
        source_counts[source] += 1
        task_counts[task_type] += 1
        source_task_counts[(source, task_type)] += 1
        family_counts[(source, task_type, str(picked["family_id"]))] += 1
    return selected


def _selection_for_vector(rows: Sequence[Mapping[str, Any]], vector: Mapping[str, int]) -> list[Mapping[str, Any]]:
    selected: list[Mapping[str, Any]] = []
    for action in ACTIONS:
        candidates = [
            row for row in rows if row["expected_terminal_action"] == action and not _is_abf_finish(row)
        ]
        selected.extend(_select_action_rows(candidates, vector[action]))
    return sorted(selected, key=lambda row: str(row["stable_identity"]["canonical_candidate_id"]))


def _coverage_score(rows: Sequence[Mapping[str, Any]]) -> tuple[int, int, int, int, str]:
    """Only coverage quantities and stable hashes rank equally feasible range skeletons."""

    source_task_action = {
        (str(row["source"]), str(row["task_type"]), str(row["expected_terminal_action"]))
        for row in rows
    }
    source_task = {(str(row["source"]), str(row["task_type"])) for row in rows}
    source_task_family = {
        (str(row["source"]), str(row["task_type"]), str(row["family_id"])) for row in rows
    }
    source_action = {(str(row["source"]), str(row["expected_terminal_action"])) for row in rows}
    digest = _stable_hash(
        "\n".join(str(row["stable_identity"]["canonical_candidate_id"]) for row in rows)
    )
    return (len(source_task_action), len(source_task), len(source_action), len(source_task_family), digest)


def _best_range_skeleton(rows: Sequence[Mapping[str, Any]], available: Mapping[str, int]) -> tuple[dict[str, int], list[Mapping[str, Any]], dict[str, Any]]:
    total, vectors = _maximum_range_total(available)
    evaluated = [(vector, _selection_for_vector(rows, vector)) for vector in vectors]
    vector, selected = max(evaluated, key=lambda item: _coverage_score(item[1]))
    return vector, selected, {
        "maximum_total": total,
        "feasible_action_vector_count_at_maximum_total": len(vectors),
        "chosen_vector_coverage_score": _coverage_score(selected),
        "selection_rule": (
            "Among maximum-total range vectors: maximize source×task_type×action, source×task_type, "
            "source×action, then source×task_type×family coverage; stable candidate-id SHA-256 breaks ties."
        ),
    }


def _shares(vector: Mapping[str, int]) -> dict[str, float]:
    total = sum(vector.values())
    return {action: vector[action] / total for action in ACTIONS}


def _skeleton_rows(selected: Sequence[Mapping[str, Any]], *, skeleton_id: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for core in selected:
        row = {
            "schema_version": 1,
            "skeleton_id": skeleton_id,
            "status": PRE_K8_STATUS,
            "stable_identity": core["stable_identity"],
            "source": core["source"],
            "task_type": core["task_type"],
            "expected_terminal_action": core["expected_terminal_action"],
            "family_id": core["family_id"],
            "explicit_difficulty": core["explicit_difficulty"],
            "prior_recovered_inventory_row_sha256": core["recovered_inventory_row_sha256"],
            "selection_basis": "SOURCE_TASK_TYPE_FAMILY_COVERAGE_AND_STABLE_HASH_ONLY",
            "reward_v3_eligibility": UNKNOWN,
            "admission_boundary": "NOT_ADMISSION_NOT_GRADIENT_ELIGIBLE_NOT_TRAINING_PACKET",
        }
        row["skeleton_row_sha256"] = _canonical_sha256(row)
        rows.append(row)
    return rows


def _unselected_rows(
    all_rows: Sequence[Mapping[str, Any]], selected: Sequence[Mapping[str, Any]], *, skeleton_id: str
) -> list[dict[str, Any]]:
    selected_ids = {str(row["stable_identity"]["canonical_candidate_id"]) for row in selected}
    output: list[dict[str, Any]] = []
    for core in all_rows:
        candidate_id = str(core["stable_identity"]["canonical_candidate_id"])
        if candidate_id in selected_ids:
            continue
        reason = (
            "ABF_FINISH_DIRECT_GRADIENT_ZERO_GUARD_EXCLUDED"
            if _is_abf_finish(core)
            else "NOT_SELECTED_DETERMINISTIC_COVERAGE_ORDER_WITHIN_ACTION_CAPACITY"
        )
        row = {
            "schema_version": 1,
            "skeleton_id": skeleton_id,
            "status": PRE_K8_STATUS,
            "stable_identity": core["stable_identity"],
            "source": core["source"],
            "task_type": core["task_type"],
            "expected_terminal_action": core["expected_terminal_action"],
            "family_id": core["family_id"],
            "prior_recovered_inventory_row_sha256": core["recovered_inventory_row_sha256"],
            "unselected_reason": reason,
            "audit_boundary": "RETAINED_RAW_AUDIT_CANDIDATE_NOT_DELETED_OR_RELABELED",
        }
        row["audit_queue_row_sha256"] = _canonical_sha256(row)
        output.append(row)
    return sorted(output, key=lambda row: str(row["stable_identity"]["canonical_candidate_id"]))


def _selection_coverage(selected: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    task_types = sorted({str(row["task_type"]) for row in selected})
    dense: list[dict[str, Any]] = []
    counts = Counter((str(row["source"]), str(row["task_type"]), str(row["expected_terminal_action"])) for row in selected)
    for source in SOURCES:
        for task_type in task_types:
            for action in ACTIONS:
                count = counts[(source, task_type, action)]
                dense.append(
                    {
                        "source": source,
                        "task_type": task_type,
                        "expected_terminal_action": action,
                        "candidate_count": count,
                        "zero_status": "ZERO_STRUCTURAL_CELL" if count == 0 else "OBSERVED",
                    }
                )
    return {
        "selected_source_count": len({str(row["source"]) for row in selected}),
        "selected_task_type_count": len(task_types),
        "selected_family_count": len({str(row["family_id"]) for row in selected}),
        "source_task_type_action_cell_count": len(dense),
        "source_task_type_action_zero_cell_count": sum(row["zero_status"] == "ZERO_STRUCTURAL_CELL" for row in dense),
        "source_task_type_action_zero_cells": dense,
        "zero_interpretation": "Structural absence only; no quota, admission, or generation conclusion follows.",
    }


def _fixed_total_table(available: Mapping[str, int]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for total in (112, 140, 337, 404):
        lower = {"Finish": _ceil_percent(total, 45), "Escalate": _ceil_percent(total, 20), "FinishWithRefusal": _ceil_percent(total, 20)}
        exact_center = (
            {"Finish": total // 2, "Escalate": total // 4, "FinishWithRefusal": total // 4}
            if total % 4 == 0
            else None
        )
        rows.append(
            {
                "fixed_total": total,
                "range_lower_required_counts": lower,
                "range_lower_availability_deficit": {
                    action: max(0, lower[action] - available[action]) for action in ACTIONS
                },
                "exact_center_counts_if_integer": exact_center,
                "exact_center_availability_deficit_if_integer": (
                    {action: max(0, exact_center[action] - available[action]) for action in ACTIONS}
                    if exact_center is not None
                    else UNKNOWN
                ),
            }
        )
    return rows


def _all_escalate_refusal_math(available: Mapping[str, int]) -> dict[str, Any]:
    escalate = available["Escalate"]
    refusal = available["FinishWithRefusal"]
    # At range lower limits, E <=30% dictates N>=ceil(E/.30); R>=20% then dictates the minimum FWR.
    range_total = math.ceil(escalate / 0.30)
    range_refusal = _ceil_percent(range_total, 20)
    range_finish = range_total - escalate - range_refusal
    center_total = 4 * escalate
    center_refusal = escalate
    center_finish = 2 * escalate
    return {
        "condition": "retain all existing Escalate=101 and FinishWithRefusal=28; existing Finish is reusable",
        "range_lower_minimum": {
            "total": range_total,
            "Finish": range_finish,
            "Escalate": escalate,
            "FinishWithRefusal": range_refusal,
            "minimum_new_finish_with_refusal": range_refusal - refusal,
            "minimum_new_finish": 0,
            "minimum_new_escalate": 0,
        },
        "exact_center": {
            "total": center_total,
            "Finish": center_finish,
            "Escalate": escalate,
            "FinishWithRefusal": center_refusal,
            "minimum_new_finish_with_refusal": center_refusal - refusal,
            "minimum_new_finish": 0,
            "minimum_new_escalate": 0,
        },
    }


def _bounded_priorities(family_zero: Sequence[Mapping[str, Any]], *, action: str, limit: int = 24) -> list[dict[str, Any]]:
    """Return a bounded audit catalog, never an allocation or generation quota."""

    candidates = [
        row
        for row in family_zero
        if row.get("expected_terminal_action") == action and row.get("zero_status") == "ZERO_STRUCTURAL_CELL"
    ]
    selected: list[Mapping[str, Any]] = []
    remaining = list(candidates)
    source_task_counts: Counter[tuple[str, str]] = Counter()
    source_counts: Counter[str] = Counter()
    while remaining and len(selected) < limit:
        def score(row: Mapping[str, Any]) -> tuple[int, int, int, str]:
            source = str(row["source"])
            task_type = str(row["task_type"])
            key = (source, task_type)
            family = str(row["family_id"])
            return (
                int(key not in source_task_counts),
                -source_task_counts[key],
                -source_counts[source],
                _stable_hash(f"{source}|{task_type}|{family}|{action}"),
            )
        picked = max(remaining, key=score)
        selected.append(picked)
        remaining.remove(picked)
        source_task_counts[(str(picked["source"]), str(picked["task_type"]))] += 1
        source_counts[str(picked["source"])] += 1
    return [
        {
            "priority_rank": index,
            "source": row["source"],
            "task_type": row["task_type"],
            "family_id": row["family_id"],
            "expected_terminal_action": action,
            "observed_existing_count": 0,
            "structural_zero_status": "ZERO_STRUCTURAL_CELL",
            "request_boundary": (
                "PRIORITY_CATALOG_ONLY_NO_PER_FAMILY_QUOTA_NO_GENERATION_UNTIL_OWNER_AUTHORIZATION"
            ),
            "explicit_l1_l2_requirement": "REQUIRED_FOR_ANY_FUTURE_MORE_LEARNABLE_CLAIM",
        }
        for index, row in enumerate(selected, 1)
    ]


def _provider_preflight(all_escalate_refusal: Mapping[str, Any], family_zero: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    range_min = all_escalate_refusal["range_lower_minimum"]
    center = all_escalate_refusal["exact_center"]
    return {
        "status": "AUTHORIZATION_REQUIRED_NO_PROVIDER_CALLS_NO_DATA_GENERATION",
        "mathematical_minimum_supplements": {
            "range_lower": {
                "new_by_action": {
                    "Finish": range_min["minimum_new_finish"],
                    "Escalate": range_min["minimum_new_escalate"],
                    "FinishWithRefusal": range_min["minimum_new_finish_with_refusal"],
                },
                "resulting_action_vector": {
                    action: range_min[action] for action in ACTIONS
                },
                "resulting_total": range_min["total"],
            },
            "exact_center": {
                "new_by_action": {
                    "Finish": center["minimum_new_finish"],
                    "Escalate": center["minimum_new_escalate"],
                    "FinishWithRefusal": center["minimum_new_finish_with_refusal"],
                },
                "resulting_action_vector": {action: center[action] for action in ACTIONS},
                "resulting_total": center["total"],
            },
        },
        "recommended_generation_redundancy": "NOT_SET_REQUIRES_OWNER_DECISION_NO_BUDGET_OR_CALL_COUNT_PROPOSED",
        "explicit_l1_l2": {
            "currently_available": 0,
            "hard_or_unknown_must_not_be_relabelled_as_l1_l2": True,
            "future_requirement": (
                "Any future more-learnable FWR/Escalate target must carry explicit L1/L2 provenance "
                "from separately authorized design/generation; existing hard/UNKNOWN rows cannot satisfy it."
            ),
        },
        "bounded_cell_priorities": {
            "catalog_limit_per_action": 24,
            "FinishWithRefusal": _bounded_priorities(family_zero, action="FinishWithRefusal"),
            "Escalate": _bounded_priorities(family_zero, action="Escalate"),
            "interpretation": (
                "Catalog entries are deterministic structural-zero observations, ranked for source×task_type×family coverage. "
                "They assign no per-family quantity and are not a provider request."
            ),
        },
    }


def _decision_packet(
    *,
    range_vector: Mapping[str, int],
    center_vector: Mapping[str, int],
    all_escalate_refusal: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "document_type": "OWNER_DECISION_PACKET_NOT_HANDOFF",
        "status": "CPU_ONLY_DECISION_OPTIONS_NO_AUTHORIZATION_GRANTED",
        "options": {
            "A_existing_only": {
                "range_maximal_pre_k8_skeleton": {"total": sum(range_vector.values()), "actions": dict(range_vector)},
                "exact_center_maximal_pre_k8_skeleton": {"total": sum(center_vector.values()), "actions": dict(center_vector)},
                "later_k8_candidate_quantity": {
                    "range_skeleton": sum(range_vector.values()),
                    "exact_center_skeleton": sum(center_vector.values()),
                },
                "risk": "All rows remain Reward-v3 UNKNOWN and PRE_K8_PENDING; no admission, gradient, or training claim is allowed.",
            },
            "B_minimum_range_supplement": {
                "authorization": "AUTHORIZATION_REQUIRED",
                "total": all_escalate_refusal["range_lower_minimum"]["total"],
                "actions": {action: all_escalate_refusal["range_lower_minimum"][action] for action in ACTIONS},
                "minimum_new_finish_with_refusal": all_escalate_refusal["range_lower_minimum"]["minimum_new_finish_with_refusal"],
                "later_k8_candidate_quantity_if_authorized_and_materialized": all_escalate_refusal["range_lower_minimum"]["total"],
                "risk": "Mathematical balance does not supply explicit L1/L2 or Reward-v3 provenance.",
            },
            "C_exact_center_supplement": {
                "authorization": "AUTHORIZATION_REQUIRED",
                "total": all_escalate_refusal["exact_center"]["total"],
                "actions": {action: all_escalate_refusal["exact_center"][action] for action in ACTIONS},
                "minimum_new_finish_with_refusal": all_escalate_refusal["exact_center"]["minimum_new_finish_with_refusal"],
                "later_k8_candidate_quantity_if_authorized_and_materialized": all_escalate_refusal["exact_center"]["total"],
                "risk": "Mathematical centering does not authorize provider calls, K8, admission, or training.",
            },
        },
        "invariants": {
            "reward_v3": "960_UNKNOWN_FAIL_CLOSED",
            "abf_account_balance_query_finish_direct_gradient_share": 0.00,
            "stage1_panel_no_go": "PANEL_SCOPED_ONLY",
            "no_10_step_packet": True,
        },
    }


def build_core_balance_preflight() -> dict[str, Any]:
    """Calculate feasibility and non-admission skeletons from immutable core evidence."""

    rows, family_zero, payload_report, input_hashes = _load_inputs()
    available = _available_counts(rows)
    if available != {"Finish": 831, "Escalate": 101, "FinishWithRefusal": 28}:
        raise CoreBalancePreflightError(f"unexpected non-ABF availability: {available}")
    range_vector, range_selected, range_math = _best_range_skeleton(rows, available)
    center_vector = _maximum_exact_center_vector(available)
    center_selected = _selection_for_vector(rows, center_vector)
    if sum(range_vector.values()) != 140 or sum(center_vector.values()) != 112:
        raise CoreBalancePreflightError("locked feasibility arithmetic unexpectedly changed")
    for selected, vector in ((range_selected, range_vector), (center_selected, center_vector)):
        observed = Counter(str(row["expected_terminal_action"]) for row in selected)
        if dict(observed) != dict(vector) or any(_is_abf_finish(row) for row in selected):
            raise CoreBalancePreflightError("skeleton violates action vector or ABF zero guard")

    all_escalate_refusal = _all_escalate_refusal_math(available)
    range_skeleton_id = "MAXIMAL_RANGE_COMPLIANT_EXISTING_ONLY_PRE_K8_SKELETON"
    center_skeleton_id = "MAXIMAL_EXACT_CENTER_EXISTING_ONLY_PRE_K8_SKELETON"
    range_skeleton = _skeleton_rows(range_selected, skeleton_id=range_skeleton_id)
    center_skeleton = _skeleton_rows(center_selected, skeleton_id=center_skeleton_id)
    range_unselected = _unselected_rows(rows, range_selected, skeleton_id=range_skeleton_id)
    center_unselected = _unselected_rows(rows, center_selected, skeleton_id=center_skeleton_id)
    provider = _provider_preflight(all_escalate_refusal, family_zero)
    decision = _decision_packet(
        range_vector=range_vector,
        center_vector=center_vector,
        all_escalate_refusal=all_escalate_refusal,
    )
    report = {
        "schema_version": 1,
        "status": "CPU_ONLY_CORE_BALANCE_FEASIBILITY_PRE_K8_PENDING_NO_TRAINING",
        "scope": "Existing 960-core arithmetic and non-admission skeleton queues only.",
        "input_artifacts": input_hashes,
        "available_existing_candidates_excluding_abf_finish": available,
        "action_contract": {
            "ranges": RECOVERY_C0_C15_TRAINING_ACTION_SHARES,
            "center": RECOVERY_C0_C15_TRAINING_ACTION_CENTER,
            "interpretation": "Global reference arithmetic only; not a training scale or admission rule.",
        },
        "existing_only_feasibility": {
            "maximal_range_compliant": {
                "action_vector": range_vector,
                "total": sum(range_vector.values()),
                "shares": _shares(range_vector),
                "math": range_math,
                "selected_count": len(range_skeleton),
                "unselected_audit_queue_count": len(range_unselected),
                "coverage": _selection_coverage(range_selected),
            },
            "maximal_exact_center": {
                "action_vector": center_vector,
                "total": sum(center_vector.values()),
                "shares": _shares(center_vector),
                "selected_count": len(center_skeleton),
                "unselected_audit_queue_count": len(center_unselected),
                "coverage": _selection_coverage(center_selected),
            },
        },
        "retain_all_existing_escalate_and_fwr_math": all_escalate_refusal,
        "fixed_total_deficit_formula": {
            "range_lower_required": "ceil(0.45N) Finish, ceil(0.20N) Escalate, ceil(0.20N) FinishWithRefusal",
            "action_availability_deficit_for_target_q": "deficit[action] = max(0, q[action] - available_existing[action])",
            "table": _fixed_total_table(available),
        },
        "provider_generation_preflight": provider,
        "inherited_guards": {
            "reward_v3": "960_UNKNOWN_FAIL_CLOSED",
            "abf_account_balance_query_finish_direct_gradient_required_share": 0.00,
            "stage1_120_task_panel": "PANEL_SCOPED_NO_GO_NOT_APPLIED_TO_960_CORE",
            "explicit_l1_l2_available": payload_report["difficulty_recovery"]["explicit_l1_l2_candidate_count"],
            "no_10_step_packet": True,
        },
        "authorization_boundary": {
            "cpu_only": True,
            "provider_calls": False,
            "data_generation": False,
            "k8_started": False,
            "probe_executed": False,
            "cuda": False,
            "training": False,
            "final_holdout_accessed": False,
            "final_eval_data_accessed": False,
        },
    }
    return {
        "range_skeleton": range_skeleton,
        "range_unselected": range_unselected,
        "center_skeleton": center_skeleton,
        "center_unselected": center_unselected,
        "report": report,
        "decision_packet": decision,
    }


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    return _sha256_path(path)


def _write_json(path: Path, value: Any) -> str:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return _sha256_path(path)


def write_core_balance_preflight(output_dir: Path) -> dict[str, str]:
    """Write fresh evidence only and refuse overwrite of every evidence destination."""

    if output_dir.exists():
        raise CoreBalancePreflightError(f"refusing to overwrite evidence destination: {output_dir}")
    output_dir.mkdir(parents=True)
    data = build_core_balance_preflight()
    hashes = {
        "maximal_range_existing_only_skeleton.jsonl": _write_jsonl(
            output_dir / "maximal_range_existing_only_skeleton.jsonl", data["range_skeleton"]
        ),
        "maximal_range_unselected_audit_queue.jsonl": _write_jsonl(
            output_dir / "maximal_range_unselected_audit_queue.jsonl", data["range_unselected"]
        ),
        "maximal_exact_center_existing_only_skeleton.jsonl": _write_jsonl(
            output_dir / "maximal_exact_center_existing_only_skeleton.jsonl", data["center_skeleton"]
        ),
        "maximal_exact_center_unselected_audit_queue.jsonl": _write_jsonl(
            output_dir / "maximal_exact_center_unselected_audit_queue.jsonl", data["center_unselected"]
        ),
        "core_balance_preflight_report.json": _write_json(output_dir / "core_balance_preflight_report.json", data["report"]),
        "owner_decision_packet.json": _write_json(output_dir / "owner_decision_packet.json", data["decision_packet"]),
    }
    hashes["manifest.json"] = _write_json(
        output_dir / "manifest.json",
        {
            "schema_version": 1,
            "status": "CPU_ONLY_CORE_BALANCE_FEASIBILITY_PRE_K8_PENDING_NO_TRAINING",
            "files": dict(sorted(hashes.items())),
            "write_policy": "new evidence only; no existing artifact overwritten",
        },
    )
    return dict(sorted(hashes.items()))


def cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CPU-only core balance feasibility and PRE_K8 preflight")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)
    print(json.dumps(write_core_balance_preflight(args.output_dir), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
