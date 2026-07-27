"""CPU-only acceptance integration and exact offline generation-alternative preflight.

This module records the orchestrator-recorded owner decision to place the
already authenticated historical 16-row purchase-FWR set in an *independent*
PRE-K8 supplemental candidate tier.  It also freezes and structurally validates
three mutually exclusive provider-request alternatives.  There is deliberately
no live provider executor in this module: all Task Factory construction happens
under ``offline_test`` with a disposable cache and no task payload is written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import tempfile
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

from agentic_gov.hard_instance_generator import (
    FLASH_MODEL,
    HardSpec,
    TaskTypeName,
    _apply_hard_metadata,
)
from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.task_factory.core import BoundaryConfig
from agentic_gov.task_factory.entrypoints import build_task, validate_task_instance
from agentic_gov.task_factory.golden import generate_golden_final_state, select_golden_chain
from phase6.s4r2_final_eval_contract import abf_finish_cell
from phase6.s4r2_sr5_generation import _level_persona, _recipe, _reserved_inputs
from phase6.s4r2_sr5_readiness import load_frozen_remediation_candidates

REPO_ROOT = Path(__file__).resolve().parents[1]
CORE_DIR = REPO_ROOT / "phase6/artifacts/s4r2_sr5_core_payload_provenance_dev_evidence"
COMPATIBILITY_DIR = (
    REPO_ROOT / "phase6/artifacts/s4r2_sr5_historical_supplemental_compatibility_preflight_evidence"
)
CORE_INVENTORY_PATH = CORE_DIR / "recovered_task_provenance_inventory.jsonl"
CORE_REPORT_PATH = CORE_DIR / "provenance_recovery_report.json"
COMPATIBILITY_MANIFEST_PATH = COMPATIBILITY_DIR / "manifest.json"
COMPATIBILITY_REPORT_PATH = COMPATIBILITY_DIR / "historical_supplemental_compatibility_report.json"
SUPPLEMENTAL_INVENTORY_PATH = COMPATIBILITY_DIR / "historical_supplemental_inventory.jsonl"
DEFAULT_OUTPUT_DIR = (
    REPO_ROOT / "phase6/artifacts/s4r2_sr5_supplemental_acceptance_preflight_evidence"
)

ACTIONS = ("Finish", "Escalate", "FinishWithRefusal")
LEVELS = ("L1", "L2")
CORE_TIER = "CANONICAL_CORE_960_UNCHANGED"
SUPPLEMENTAL_TIER = "ACCEPTED_SUPPLEMENTAL_PRE_K8_CANDIDATE_16_INDEPENDENT"
PRE_K8_STATUS = "PRE_K8_PENDING_NOT_ADMISSION_OR_GRADIENT_ELIGIBILITY"
UNKNOWN = "UNKNOWN"
SEED = 20260725
MAX_ATTEMPTS_PER_REQUEST = 3


class SupplementalAcceptancePreflightError(ValueError):
    """Raised when the locked inputs or an offline-only freeze are unsafe."""


def _canonical(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode("utf-8")


def _sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _file_sha(path: Path) -> str:
    if not path.is_file():
        raise SupplementalAcceptancePreflightError(f"required input missing: {path}")
    return _sha(path.read_bytes())


def _stable_hash(value: str) -> str:
    return _sha(value.encode("utf-8"))


def _relative(path: Path, root: Path = REPO_ROOT) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError as exc:
        raise SupplementalAcceptancePreflightError(f"path outside repository: {path}") from exc


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SupplementalAcceptancePreflightError(f"invalid JSON input: {path}") from exc
    if not isinstance(value, dict):
        raise SupplementalAcceptancePreflightError(f"JSON object required: {path}")
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise SupplementalAcceptancePreflightError(f"required input missing: {path}")
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SupplementalAcceptancePreflightError(
                f"invalid JSONL at {path}:{line_no}"
            ) from exc
        if not isinstance(row, dict):
            raise SupplementalAcceptancePreflightError(f"object row required at {path}:{line_no}")
        rows.append(row)
    return rows


def _no_success_count(value: Any) -> bool:
    if isinstance(value, Mapping):
        return "success_count" not in value and all(
            _no_success_count(item) for item in value.values()
        )
    if isinstance(value, list):
        return all(_no_success_count(item) for item in value)
    return True


def _input_hashes() -> dict[str, str]:
    return {
        _relative(COMPATIBILITY_MANIFEST_PATH): _file_sha(COMPATIBILITY_MANIFEST_PATH),
        _relative(COMPATIBILITY_REPORT_PATH): _file_sha(COMPATIBILITY_REPORT_PATH),
        _relative(SUPPLEMENTAL_INVENTORY_PATH): _file_sha(SUPPLEMENTAL_INVENTORY_PATH),
        _relative(CORE_INVENTORY_PATH): _file_sha(CORE_INVENTORY_PATH),
        _relative(CORE_REPORT_PATH): _file_sha(CORE_REPORT_PATH),
    }


def _load_authenticated_inputs() -> tuple[
    list[dict[str, Any]], list[dict[str, Any]], dict[str, str]
]:
    """Read only the authorized core and compatibility evidence inputs."""

    compatibility_manifest = _read_json(COMPATIBILITY_MANIFEST_PATH)
    compatibility_report = _read_json(COMPATIBILITY_REPORT_PATH)
    supplemental = _read_jsonl(SUPPLEMENTAL_INVENTORY_PATH)
    core = _read_jsonl(CORE_INVENTORY_PATH)
    hashes = _input_hashes()
    files = compatibility_manifest.get("files")
    expected_compat = {
        "historical_supplemental_compatibility_report.json": hashes[
            _relative(COMPATIBILITY_REPORT_PATH)
        ],
        "historical_supplemental_inventory.jsonl": hashes[_relative(SUPPLEMENTAL_INVENTORY_PATH)],
    }
    if not isinstance(files, Mapping) or any(
        files.get(name) != digest for name, digest in expected_compat.items()
    ):
        raise SupplementalAcceptancePreflightError(
            "compatibility manifest does not bind report/inventory bytes"
        )
    if compatibility_report.get("supplemental_count") != 16 or len(supplemental) != 16:
        raise SupplementalAcceptancePreflightError(
            "compatibility evidence must bind exactly 16 supplemental rows"
        )
    if compatibility_report.get("supplemental_action_level_counts") != {
        "action": {"FinishWithRefusal": 16},
        "structural_level": {"L1": 8, "L2": 8},
    }:
        raise SupplementalAcceptancePreflightError(
            "supplemental action/structural-level facts drifted"
        )
    boundary = compatibility_report.get("compatibility_boundary")
    if (
        not isinstance(boundary, Mapping)
        or boundary.get("supplemental_merged_into_core") is not False
    ):
        raise SupplementalAcceptancePreflightError(
            "compatibility evidence no longer preserves core/tier separation"
        )
    if len(core) != 960 or Counter(row.get("expected_terminal_action") for row in core) != {
        "Finish": 831,
        "Escalate": 101,
        "FinishWithRefusal": 28,
    }:
        raise SupplementalAcceptancePreflightError("canonical core 960 action facts drifted")
    core_report = _read_json(CORE_REPORT_PATH)
    if core_report.get("inherited_guards", {}).get("reward_v3") != "UNKNOWN_960_FAIL_CLOSED":
        raise SupplementalAcceptancePreflightError("core Reward-v3 UNKNOWN guard is absent")
    if any(
        row.get("reward_v3_k8_eligibility", {}).get("status") != UNKNOWN for row in supplemental
    ):
        raise SupplementalAcceptancePreflightError("historical v3 must not become K8 eligibility")
    if Counter(row.get("structural_level") for row in supplemental) != Counter({"L1": 8, "L2": 8}):
        raise SupplementalAcceptancePreflightError("supplemental structural level rows drifted")
    return core, supplemental, hashes


def _acceptance_scope() -> dict[str, Any]:
    return {
        "accepted_population": "16 authenticated historical paid purchase-FWR rows only",
        "tier": SUPPLEMENTAL_TIER,
        "canonical_core_960": "UNCHANGED_NOT_MERGED",
        "candidate_pool_only": True,
        "does_not_represent": [
            "empirical_learnability",
            "K8_eligibility",
            "admission",
            "gradient_eligibility",
            "training",
        ],
        "not_authorized": [
            "provider_calls",
            "K8_or_probe",
            "CUDA",
            "training",
            "generated_task_bundle",
        ],
        "historical_v3_records": "NOT_K8_NOT_REUSED_AS_ELIGIBILITY",
        "no_10_step_packet": True,
    }


def _acceptance_receipt(input_hashes: Mapping[str, str]) -> dict[str, Any]:
    """Record the supplied owner decision without manufacturing a signature."""

    return {
        "schema_version": 1,
        "document_type": "ORCHESTRATOR_RECORDED_OWNER_DECISION_RECEIPT",
        "status": "ACCEPTED_INDEPENDENT_PRE_K8_SUPPLEMENTAL_CANDIDATE_TIER_ONLY",
        "decision_recorded_by": "orchestrator",
        "decision_source": "owner decision recorded in current session",
        "owner_signature": "NOT_PRESENT_NOT_FORGED",
        "owner_accepted_historical_artifact_status": "OVERRIDDEN_FOR_TIER_ACCEPTANCE_ONLY_NOT_REWRITTEN",
        "bound_compatibility_inputs": {
            "compatibility_manifest_sha256": input_hashes[_relative(COMPATIBILITY_MANIFEST_PATH)],
            "compatibility_report_sha256": input_hashes[_relative(COMPATIBILITY_REPORT_PATH)],
            "supplemental_inventory_sha256": input_hashes[_relative(SUPPLEMENTAL_INVENTORY_PATH)],
        },
        "exact_scope": _acceptance_scope(),
        "authorization_boundary": {
            "cpu_only": True,
            "provider_calls": False,
            "data_generation": False,
            "k8_started": False,
            "probe_executed": False,
            "cuda": False,
            "training": False,
            "final_holdout_task_contents_read": False,
            "final_eval_task_contents_read": False,
            "third_review_started": False,
        },
    }


def _prepared_core_row(row: Mapping[str, Any]) -> dict[str, Any]:
    prepared = {
        "schema_version": 1,
        "prepared_tier": CORE_TIER,
        "status": PRE_K8_STATUS,
        "prepared_candidate_id": str(row["stable_identity"]["canonical_candidate_id"]),
        "task_id": str(row["stable_identity"]["task_id"]),
        "source": row["source"],
        "task_type": row["task_type"],
        "expected_terminal_action": row["expected_terminal_action"],
        "family_id": row["family_id"],
        "structural_level": "UNKNOWN_NO_EXPLICIT_L1_L2_IN_CORE",
        "native_provenance_row_sha256": row["recovered_inventory_row_sha256"],
        "reward_v3_k8_eligibility": UNKNOWN,
        "empirical_difficulty_status": "NOT_MEASURED_NO_K8",
        "tier_boundary": "CANONICAL_CORE_UNCHANGED_NOT_MERGED_WITH_SUPPLEMENTAL",
    }
    prepared["prepared_row_sha256"] = _sha(_canonical(prepared))
    return prepared


def _prepared_supplemental_row(row: Mapping[str, Any]) -> dict[str, Any]:
    prepared = {
        "schema_version": 1,
        "prepared_tier": SUPPLEMENTAL_TIER,
        "status": PRE_K8_STATUS,
        "prepared_candidate_id": f"supplemental:{row['task_id']}",
        "task_id": row["task_id"],
        "source": "historical_paid_purchase_fwr",
        "task_type": row["task_type"],
        "expected_terminal_action": row["expected_terminal_action"],
        "family_id": row["family_id"],
        "structural_level": row["structural_level"],
        "native_provenance_row_sha256": row["supplemental_row_sha256"],
        "reward_v3_k8_eligibility": UNKNOWN,
        "empirical_difficulty_status": "NOT_MEASURED_NO_K8",
        "tier_boundary": "INDEPENDENT_SUPPLEMENTAL_NOT_MERGED_INTO_CANONICAL_CORE",
    }
    prepared["prepared_row_sha256"] = _sha(_canonical(prepared))
    return prepared


def _prepared_inventory(
    core: Sequence[Mapping[str, Any]], supplemental: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    rows = [_prepared_core_row(row) for row in core] + [
        _prepared_supplemental_row(row) for row in supplemental
    ]
    rows = sorted(rows, key=lambda row: str(row["prepared_candidate_id"]))
    if len(rows) != 976 or Counter(row["prepared_tier"] for row in rows) != Counter(
        {CORE_TIER: 960, SUPPLEMENTAL_TIER: 16}
    ):
        raise SupplementalAcceptancePreflightError(
            "prepared inventory must retain strict 960 + 16 tiers"
        )
    if Counter(row["expected_terminal_action"] for row in rows) != Counter(
        {"Finish": 831, "Escalate": 101, "FinishWithRefusal": 44}
    ):
        raise SupplementalAcceptancePreflightError("prepared action inventory must be 831/101/44")
    if not _no_success_count(rows):
        raise SupplementalAcceptancePreflightError("prepared inventory must not use success_count")
    return rows


def _is_abf_finish(row: Mapping[str, Any]) -> bool:
    return (str(row["task_type"]), str(row["expected_terminal_action"])) == abf_finish_cell()


def _select_action_rows(
    candidates: Sequence[Mapping[str, Any]], quota: int
) -> list[Mapping[str, Any]]:
    """Coverage-first selection, with stable SHA-256 ID tie-breaks only."""

    remaining = list(candidates)
    selected: list[Mapping[str, Any]] = []
    source_counts: Counter[str] = Counter()
    tier_counts: Counter[str] = Counter()
    task_counts: Counter[str] = Counter()
    source_task_counts: Counter[tuple[str, str]] = Counter()
    family_counts: Counter[tuple[str, str, str]] = Counter()
    while len(selected) < quota:
        if not remaining:
            raise SupplementalAcceptancePreflightError(
                "selection quota exceeds eligible candidates"
            )

        def score(row: Mapping[str, Any]) -> tuple[int, int, int, int, int, int, int, int, str]:
            source, tier, task_type, family = (
                str(row["source"]),
                str(row["prepared_tier"]),
                str(row["task_type"]),
                str(row["family_id"]),
            )
            source_task = (source, task_type)
            source_task_family = (source, task_type, family)
            return (
                int(source_task not in source_task_counts),
                int(source not in source_counts),
                int(tier not in tier_counts),
                int(task_type not in task_counts),
                int(source_task_family not in family_counts),
                -source_task_counts[source_task],
                -source_counts[source],
                -task_counts[task_type],
                _stable_hash(str(row["prepared_candidate_id"])),
            )

        picked = max(remaining, key=score)
        selected.append(picked)
        remaining.remove(picked)
        source_counts[str(picked["source"])] += 1
        tier_counts[str(picked["prepared_tier"])] += 1
        task_counts[str(picked["task_type"])] += 1
        source_task_counts[(str(picked["source"]), str(picked["task_type"]))] += 1
        family_counts[
            (str(picked["source"]), str(picked["task_type"]), str(picked["family_id"]))
        ] += 1
    return selected


def _skeletons(
    prepared: Sequence[Mapping[str, Any]],
) -> dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]]:
    specifications = {
        "accepted_now_maximal_range": {"Finish": 110, "Escalate": 66, "FinishWithRefusal": 44},
        "accepted_now_exact_center": {"Finish": 88, "Escalate": 44, "FinishWithRefusal": 44},
    }
    output: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]] = {}
    for skeleton_id, vector in specifications.items():
        selected: list[Mapping[str, Any]] = []
        for action in ACTIONS:
            candidates = [
                row
                for row in prepared
                if row["expected_terminal_action"] == action and not _is_abf_finish(row)
            ]
            selected.extend(_select_action_rows(candidates, vector[action]))
        selected_ids = {str(row["prepared_candidate_id"]) for row in selected}
        selected_rows: list[dict[str, Any]] = []
        unselected: list[dict[str, Any]] = []
        for row in prepared:
            common = {
                "schema_version": 1,
                "skeleton_id": skeleton_id,
                "prepared_candidate_id": row["prepared_candidate_id"],
                "prepared_tier": row["prepared_tier"],
                "task_id": row["task_id"],
                "source": row["source"],
                "task_type": row["task_type"],
                "expected_terminal_action": row["expected_terminal_action"],
                "family_id": row["family_id"],
                "status": PRE_K8_STATUS,
                "reward_v3_k8_eligibility": UNKNOWN,
                "selection_basis": "TIER_SOURCE_TASK_TYPE_FAMILY_COVERAGE_THEN_STABLE_SHA256_NO_SUCCESS_COUNT",
            }
            if str(row["prepared_candidate_id"]) in selected_ids:
                selected_row = {
                    **common,
                    "admission_boundary": "NOT_ADMISSION_NOT_GRADIENT_ELIGIBLE_NOT_TRAINING_PACKET",
                }
                selected_row["skeleton_row_sha256"] = _sha(_canonical(selected_row))
                selected_rows.append(selected_row)
            else:
                audit = {
                    **common,
                    "unselected_reason": (
                        "ABF_FINISH_DIRECT_GRADIENT_ZERO_GUARD_EXCLUDED"
                        if _is_abf_finish(row)
                        else "NOT_SELECTED_DETERMINISTIC_COVERAGE_ORDER_WITHIN_ACTION_CAPACITY"
                    ),
                    "audit_boundary": "RETAINED_PREPARED_CANDIDATE_NOT_DELETED_OR_RELABELED",
                }
                audit["audit_queue_row_sha256"] = _sha(_canonical(audit))
                unselected.append(audit)
        selected_rows.sort(key=lambda row: str(row["prepared_candidate_id"]))
        unselected.sort(key=lambda row: str(row["prepared_candidate_id"]))
        if Counter(row["expected_terminal_action"] for row in selected_rows) != Counter(vector):
            raise SupplementalAcceptancePreflightError("selected skeleton action vector drifted")
        if any(_is_abf_finish(row) for row in selected_rows):
            raise SupplementalAcceptancePreflightError("ABF Finish must have zero selected share")
        output[skeleton_id] = (selected_rows, unselected, vector)
    return output


def _allocation_from_counts(
    counts: Mapping[tuple[str, str], int], action: str
) -> list[dict[str, Any]]:
    """Expand deterministic task-type × structural-level allocations into request slots."""

    rows: list[dict[str, Any]] = []
    for task_type, level in sorted(counts):
        count = counts[(task_type, level)]
        if count < 0:
            raise SupplementalAcceptancePreflightError("negative allocation")
        for slot in range(1, count + 1):
            rows.append(
                {
                    "task_type": task_type,
                    "expected_terminal_action": action,
                    "structural_level": level,
                    "family_slot": f"{task_type}:{level}:F{slot:02d}",
                }
            )
    return rows


def _alternative_specs() -> dict[str, dict[str, Any]]:
    fwr_types = (
        "account_balance_query",
        "loan_repayment_query",
        "withdrawal_for_purchase",
        "withdrawal_for_rent",
    )
    uniform_3 = {(task_type, level): 3 for task_type in fwr_types for level in LEVELS}
    b_counts = {
        ("account_balance_query", "L1"): 8,
        ("loan_repayment_query", "L1"): 7,
        ("withdrawal_for_purchase", "L1"): 7,
        ("withdrawal_for_rent", "L1"): 7,
        **{(task_type, "L2"): 7 for task_type in fwr_types},
    }
    c_fwr_counts = {
        ("account_balance_query", "L1"): 5,
        ("loan_repayment_query", "L1"): 4,
        ("withdrawal_for_purchase", "L1"): 4,
        ("withdrawal_for_rent", "L1"): 4,
        ("account_balance_query", "L2"): 5,
        ("loan_repayment_query", "L2"): 4,
        ("withdrawal_for_purchase", "L2"): 4,
        ("withdrawal_for_rent", "L2"): 4,
    }
    escalate = {
        ("loan_repayment_query", "L1"): 8,
        ("loan_repayment_query", "L2"): 8,
    }
    return {
        "A_fwr_only_minimum_range": {
            "short_id": "A",
            "description": "FWR-only minimum range supplement after accepted 16 FWR reuse",
            "new_action_vector": {"Finish": 0, "Escalate": 0, "FinishWithRefusal": 24},
            "resulting_action_vector": {"Finish": 168, "Escalate": 101, "FinishWithRefusal": 68},
            "resulting_total": 337,
            "allocations": _allocation_from_counts(uniform_3, "FinishWithRefusal"),
            "tradeoff": "Minimum new-task count retaining all 101 existing Escalate; adds structural FWR only and leaves Escalate L1/L2 absent.",
        },
        "B_fwr_only_exact_center": {
            "short_id": "B",
            "description": "FWR-only exact-center supplement after accepted 16 FWR reuse",
            "new_action_vector": {"Finish": 0, "Escalate": 0, "FinishWithRefusal": 57},
            "resulting_action_vector": {"Finish": 202, "Escalate": 101, "FinishWithRefusal": 101},
            "resulting_total": 404,
            "allocations": _allocation_from_counts(b_counts, "FinishWithRefusal"),
            "tradeoff": "Reaches 50/25/25 using FWR only, but has the largest FWR-only new-task and attempt budget.",
        },
        "C_mixed_rare_action_pilot": {
            "short_id": "C",
            "description": "Mixed rare-action pilot with Escalate structural L1/L2 ladder and FWR support",
            "new_action_vector": {"Finish": 0, "Escalate": 16, "FinishWithRefusal": 34},
            "resulting_action_vector": {"Finish": 195, "Escalate": 117, "FinishWithRefusal": 78},
            "resulting_total": 390,
            "allocations": _allocation_from_counts(escalate, "Escalate")
            + _allocation_from_counts(c_fwr_counts, "FinishWithRefusal"),
            "tradeoff": "Adds the only proposed Escalate structural L1/L2 coverage (8+8) but is a pilot, not exact center, empirical learnability, K8 eligibility, or admission.",
        },
    }


@contextmanager
def _offline_factory() -> Iterator[None]:
    """Force the verified disposable offline opening seam; restore environment exactly."""

    old_mode = os.environ.get("AGENTIC_GOV_OPENING_MODE")
    old_cache = os.environ.get("AGENTIC_GOV_OPENING_CACHE_DIR")
    with tempfile.TemporaryDirectory(prefix="sr5-supplemental-acceptance-offline-") as cache:
        os.environ["AGENTIC_GOV_OPENING_MODE"] = "offline_test"
        os.environ["AGENTIC_GOV_OPENING_CACHE_DIR"] = cache
        try:
            yield
        finally:
            if old_mode is None:
                os.environ.pop("AGENTIC_GOV_OPENING_MODE", None)
            else:
                os.environ["AGENTIC_GOV_OPENING_MODE"] = old_mode
            if old_cache is None:
                os.environ.pop("AGENTIC_GOV_OPENING_CACHE_DIR", None)
            else:
                os.environ["AGENTIC_GOV_OPENING_CACHE_DIR"] = old_cache


def _parent_pools(root: Path) -> dict[tuple[str, str], list[dict[str, Any]]]:
    pools: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in load_frozen_remediation_candidates(root):
        key = (str(row["task_type"]), str(row["expected_terminal_action"]))
        pools.setdefault(key, []).append(row)
    for key in pools:
        pools[key].sort(key=lambda row: str(row["task_id"]))
    required = {
        ("loan_repayment_query", "Escalate"),
        ("account_balance_query", "FinishWithRefusal"),
        ("loan_repayment_query", "FinishWithRefusal"),
        ("withdrawal_for_purchase", "FinishWithRefusal"),
        ("withdrawal_for_rent", "FinishWithRefusal"),
    }
    if not required <= set(pools) or any(not pools[key] for key in required):
        raise SupplementalAcceptancePreflightError(
            "frozen parent lineage cannot support exact requested cells"
        )
    return pools


def _firewall_inputs(
    root: Path, prepared: Sequence[Mapping[str, Any]]
) -> tuple[set[str], dict[str, Any]]:
    """Read only reserved family manifests plus authorized core/supplemental IDs."""

    reserved, reserved_inputs = _reserved_inputs(root)
    core_families = {str(row["family_id"]) for row in prepared if row["prepared_tier"] == CORE_TIER}
    supplemental_families = {
        str(row["family_id"]) for row in prepared if row["prepared_tier"] == SUPPLEMENTAL_TIER
    }
    blocked = reserved | core_families | supplemental_families
    return blocked, {
        "reserved_family_manifest_inputs": reserved_inputs,
        "reserved_family_count": len(reserved),
        "canonical_core_family_count": len(core_families),
        "accepted_supplemental_family_count": len(supplemental_families),
        "blocked_family_union_count": len(blocked),
        "final_holdout_task_contents_read": False,
        "final_eval_task_contents_read": False,
        "reserved_inputs_are_family_manifests_only": True,
    }


def _request_id(option: str, ordinal: int) -> str:
    return f"SR5SUP-{option}-{ordinal:03d}"


def _task_id(option: str, ordinal: int) -> str:
    return f"sr5sup_{option.lower()}_{ordinal:03d}"


def _build_offline_task(request: Mapping[str, Any]) -> CanonicalTask:
    recipe = request["recipe"]
    cell = request["cell"]
    spec = HardSpec(
        dimension=str(recipe["synthesis_dimension"]),
        task_type=cast(TaskTypeName, str(cell["task_type"])),
        concept_id=str(recipe["concept_id"]),
        index=int(request["family_index"]),
        persona=dict(recipe["persona"]),
        boundary=recipe["boundary"],
        seed=SEED,
        family_prefix=str(request["family_prefix"]),
        task_id_prefix=str(request["task_prefix"]),
        split="train",
        adversarial_flag=recipe["adversarial_flag"],
        target_terminal_action=str(cell["expected_terminal_action"]),
    )
    task = build_task(
        task_type=spec.task_type,
        concept_id=spec.concept_id,
        persona=spec.persona,
        boundary_config=None if spec.boundary is None else BoundaryConfig(**spec.boundary),
        adversarial_flag=spec.adversarial_flag,
        task_id=str(request["task_id"]),
        rng=random.Random(int(request["construction_rng_seed"])),
    )
    task = _apply_hard_metadata(task, spec=spec, opening_model=None)
    task.golden_final_state = generate_golden_final_state(task)
    # Live validators always run. Hash-bound freeze-request retirement is used
    # only by callers comparing freeze-cell historical terminals for accounting.
    validate_task_instance(task)
    select_golden_chain(task)(task)
    return task


def _build_freeze(
    name: str,
    specification: Mapping[str, Any],
    prepared: Sequence[Mapping[str, Any]],
    root: Path,
) -> dict[str, Any]:
    pools = _parent_pools(root)
    blocked, firewall_inputs = _firewall_inputs(root, prepared)
    allocations = list(specification["allocations"])
    requests: list[dict[str, Any]] = []
    with _offline_factory():
        for ordinal, allocation in enumerate(allocations):
            task_type = str(allocation["task_type"])
            action = str(allocation["expected_terminal_action"])
            level = str(allocation["structural_level"])
            if (
                action == "Finish"
                or (task_type, action) == abf_finish_cell()
                or level not in LEVELS
            ):
                raise SupplementalAcceptancePreflightError(
                    "unsupported or forbidden requested allocation"
                )
            concept, dimension, boundary, adversarial = _recipe((task_type, action), level)
            request_id = _request_id(str(specification["short_id"]), ordinal)
            parent_pool = pools.get((task_type, action))
            if not parent_pool:
                raise SupplementalAcceptancePreflightError(
                    "parent lineage missing for requested task/action"
                )
            parent = parent_pool[ordinal % len(parent_pool)]
            candidate: dict[str, Any] = {
                "request_id": request_id,
                "task_id": _task_id(str(specification["short_id"]), ordinal),
                "ordinal": ordinal,
                "cell": {"task_type": task_type, "expected_terminal_action": action},
                "structural_level": level,
                "family_slot": allocation["family_slot"],
                "family_index": ordinal + 1,
                "family_prefix": f"fam_sr5_supplemental_{str(specification['short_id']).lower()}_",
                "task_prefix": f"sr5sup_{str(specification['short_id']).lower()}_",
                "construction_rng_seed": int.from_bytes(
                    hashlib.sha256(
                        f"{SEED}|{request_id}|offline-construction-v1".encode()
                    ).digest()[:8],
                    "big",
                ),
                "parent_provenance": {
                    "parent_raw_remediation_candidate_id": parent["task_id"],
                    "parent_canonical_sha256": _sha(_canonical(parent)),
                    "parent_cell": {"task_type": task_type, "expected_terminal_action": action},
                    "parent_role": "FROZEN_RAW_CANDIDATE_LINEAGE_ONLY_NOT_ADMISSION",
                },
                "recipe": {
                    "concept_id": concept,
                    "synthesis_dimension": dimension,
                    "boundary": boundary,
                    "adversarial_flag": adversarial,
                    "persona": _level_persona(level),
                    "structural_level_interpretation": "STRUCTURAL_RECIPE_LABEL_NOT_EMPIRICAL_LEARNABILITY",
                },
            }
            task = _build_offline_task(candidate)
            candidate["metadata_family_id"] = task.metadata.family_id
            if task.metadata.family_id in blocked:
                raise SupplementalAcceptancePreflightError(
                    "offline request family violates firewall inputs"
                )
            requests.append(candidate)
    if len({str(row["task_id"]) for row in requests}) != len(requests) or len(
        {str(row["metadata_family_id"]) for row in requests}
    ) != len(requests):
        raise SupplementalAcceptancePreflightError(
            "deterministic request task/family identities are not unique"
        )
    expected_count = sum(specification["new_action_vector"].values())
    if len(requests) != expected_count:
        raise SupplementalAcceptancePreflightError(
            "allocation count does not match alternative action vector"
        )
    freeze = {
        "schema_version": 1,
        "alternative": name,
        "status": "FROZEN_OFFLINE_VALIDATED_LIVE_PROVIDER_AUTHORIZATION_REQUIRED_NO_EXECUTOR",
        "scope": "Exact request identities only; no provider call and no generated task bundle.",
        "seed": SEED,
        "provider": {
            "model": FLASH_MODEL,
            "verified_opening_seam": "Task Factory build_task opening seam; offline_test preflight only",
            "opening_mode_if_later_authorized": "llm_required",
            "accepted_task_budget": expected_count,
            "max_attempts_per_request": MAX_ATTEMPTS_PER_REQUEST,
            "absolute_live_attempt_ceiling": expected_count * MAX_ATTEMPTS_PER_REQUEST,
            "pro_retry": False,
            "offline_fallback": False,
            "cache_substitute": False,
            "live_execution_implemented_here": False,
            "live_provider_authorization": "LIVE_PROVIDER_AUTHORIZATION_REQUIRED",
        },
        "new_action_vector": dict(specification["new_action_vector"]),
        "resulting_action_vector": dict(specification["resulting_action_vector"]),
        "resulting_total": specification["resulting_total"],
        "structural_level_counts": dict(
            sorted(Counter(row["structural_level"] for row in requests).items())
        ),
        "task_type_action_level_allocation": {
            f"{row_task_type}|{row_action}|{row_level}": count
            for (row_task_type, row_action, row_level), count in sorted(
                Counter(
                    (
                        str(row["cell"]["task_type"]),
                        str(row["cell"]["expected_terminal_action"]),
                        str(row["structural_level"]),
                    )
                    for row in requests
                ).items()
            )
        },
        "family_firewall_inputs": firewall_inputs,
        "no_final_holdout_assertion": {
            "final_holdout_task_contents_read": False,
            "final_eval_task_contents_read": False,
            "only_reserved_family_manifests_read": True,
        },
        "structural_boundary": {
            "empirical_learnability_claimed": False,
            "k8_eligibility_claimed": False,
            "admission_claimed": False,
            "gradient_claimed": False,
            "training_claimed": False,
            "historical_v3_used_as_k8": False,
            "abf_finish_direct_gradient_share": 0.00,
        },
        "requests": requests,
    }
    validate_request_freeze(freeze, prepared, root)
    return freeze


def validate_request_freeze(
    freeze: Mapping[str, Any], prepared: Sequence[Mapping[str, Any]], root: Path | None = None
) -> None:
    """Fail closed on every frozen identity; validate only via disposable offline construction."""

    repo_root = root or REPO_ROOT
    specs = _alternative_specs()
    name = freeze.get("alternative")
    if name not in specs:
        raise SupplementalAcceptancePreflightError("unknown exact alternative")
    spec = specs[str(name)]
    provider = freeze.get("provider")
    expected_count = sum(spec["new_action_vector"].values())
    expected_provider = {
        "model": FLASH_MODEL,
        "verified_opening_seam": "Task Factory build_task opening seam; offline_test preflight only",
        "opening_mode_if_later_authorized": "llm_required",
        "accepted_task_budget": expected_count,
        "max_attempts_per_request": MAX_ATTEMPTS_PER_REQUEST,
        "absolute_live_attempt_ceiling": expected_count * MAX_ATTEMPTS_PER_REQUEST,
        "pro_retry": False,
        "offline_fallback": False,
        "cache_substitute": False,
        "live_execution_implemented_here": False,
        "live_provider_authorization": "LIVE_PROVIDER_AUTHORIZATION_REQUIRED",
    }
    if provider != expected_provider:
        raise SupplementalAcceptancePreflightError(
            "provider budget/seam is not the exact offline-only contract"
        )
    rows = freeze.get("requests")
    if not isinstance(rows, list) or len(rows) != expected_count:
        raise SupplementalAcceptancePreflightError(
            "freeze request count differs from exact alternative"
        )
    if Counter(str(row.get("cell", {}).get("expected_terminal_action")) for row in rows) != Counter(
        spec["new_action_vector"]
    ):
        raise SupplementalAcceptancePreflightError(
            "freeze action allocation differs from exact alternative"
        )
    if any(
        row.get("cell", {}).get("expected_terminal_action") == "Finish"
        or (
            row.get("cell", {}).get("task_type"),
            row.get("cell", {}).get("expected_terminal_action"),
        )
        == abf_finish_cell()
        for row in rows
    ):
        raise SupplementalAcceptancePreflightError("Finish or ABF Finish request is forbidden")
    if not _no_success_count(freeze):
        raise SupplementalAcceptancePreflightError(
            "success_count is forbidden from generation preflight"
        )
    blocked, firewall_inputs = _firewall_inputs(repo_root, prepared)
    if freeze.get("family_firewall_inputs") != firewall_inputs:
        raise SupplementalAcceptancePreflightError("family firewall input identity drifted")
    pools = _parent_pools(repo_root)
    task_ids: set[str] = set()
    family_ids: set[str] = set()
    with _offline_factory():
        for ordinal, request in enumerate(rows):
            if request.get("request_id") != _request_id(
                str(spec["short_id"]), ordinal
            ) or request.get("task_id") != _task_id(str(spec["short_id"]), ordinal):
                raise SupplementalAcceptancePreflightError("request deterministic ID/order drifted")
            cell = request.get("cell")
            if not isinstance(cell, Mapping):
                raise SupplementalAcceptancePreflightError("request cell missing")
            task_type, action, level = (
                str(cell.get("task_type")),
                str(cell.get("expected_terminal_action")),
                str(request.get("structural_level")),
            )
            if level not in LEVELS:
                raise SupplementalAcceptancePreflightError("structural level missing")
            concept, dimension, boundary, adversarial = _recipe((task_type, action), level)
            expected_recipe = {
                "concept_id": concept,
                "synthesis_dimension": dimension,
                "boundary": boundary,
                "adversarial_flag": adversarial,
                "persona": _level_persona(level),
                "structural_level_interpretation": "STRUCTURAL_RECIPE_LABEL_NOT_EMPIRICAL_LEARNABILITY",
            }
            if request.get("recipe") != expected_recipe:
                raise SupplementalAcceptancePreflightError(
                    "request recipe no longer matches supported Task Factory recipe"
                )
            parent = request.get("parent_provenance", {})
            parent_pool = pools.get((task_type, action), [])
            parent_by_id = {str(row["task_id"]): row for row in parent_pool}
            parent_row = parent_by_id.get(str(parent.get("parent_raw_remediation_candidate_id")))
            if parent_row is None or parent.get("parent_canonical_sha256") != _sha(
                _canonical(parent_row)
            ):
                raise SupplementalAcceptancePreflightError(
                    "request parent provenance is not frozen and exact"
                )
            task = _build_offline_task(request)
            family_id = task.metadata.family_id
            if (
                task.task_id != request["task_id"]
                or family_id is None
                or family_id != request.get("metadata_family_id")
            ):
                raise SupplementalAcceptancePreflightError(
                    "offline Task Factory does not reconstruct frozen identity"
                )
            from phase6.plan030_archival_retirement import (
                ArchivalRetirementError,
                resolve_retired_freeze_request,
            )

            try:
                # Projection-bound match: identity + projection_sha256 (drops
                # metadata_family_id). Not cell/recipe metadata matching.
                retired = resolve_retired_freeze_request(request)
            except ArchivalRetirementError as exc:
                raise SupplementalAcceptancePreflightError(str(exc)) from exc
            if family_id in blocked:
                raise SupplementalAcceptancePreflightError(
                    "offline task violates action or family firewall"
                )
            if retired is None and task.metadata.expected_terminal_action != action:
                raise SupplementalAcceptancePreflightError(
                    "offline task violates action or family firewall"
                )
            if task.task_id in task_ids or family_id in family_ids:
                raise SupplementalAcceptancePreflightError("duplicate frozen task/family identity")
            assert task.task_id is not None
            task_ids.add(task.task_id)
            family_ids.add(family_id)
    if (
        freeze.get("new_action_vector") != spec["new_action_vector"]
        or freeze.get("resulting_action_vector") != spec["resulting_action_vector"]
        or freeze.get("resulting_total") != spec["resulting_total"]
    ):
        raise SupplementalAcceptancePreflightError("exact resulting balance arithmetic drifted")
    if freeze.get("structural_boundary", {}).get("abf_finish_direct_gradient_share") != 0.00:
        raise SupplementalAcceptancePreflightError("ABF Finish zero guard absent")


def _offline_preflight_report(
    freeze: Mapping[str, Any], prepared: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Rebuild all requests in offline mode and emit hashes only, never task content."""

    from phase6.plan030_archival_retirement import (
        ArchivalRetirementError,
        resolve_retired_freeze_request,
    )

    rows: list[dict[str, Any]] = []
    with _offline_factory():
        for request in freeze["requests"]:
            task = _build_offline_task(request)
            try:
                retired = resolve_retired_freeze_request(request)
            except ArchivalRetirementError as exc:
                raise SupplementalAcceptancePreflightError(str(exc)) from exc
            reported_terminal = (
                retired.historical_terminal_action
                if retired is not None
                else task.metadata.expected_terminal_action
            )
            rows.append(
                {
                    "request_id": request["request_id"],
                    "task_id": task.task_id,
                    "metadata_family_id": task.metadata.family_id,
                    "task_sha256": _sha(_canonical(task.model_dump(mode="json"))),
                    "opening_sha256": _sha(task.opening_message.encode("utf-8")),
                    "task_type": task.task_type,
                    "expected_terminal_action": reported_terminal,
                    "structural_level": request["structural_level"],
                    "offline_task_factory_validated": True,
                    "golden_chain_validated": True,
                    "offline_trace_only": True,
                    **(
                        {
                            "archival_retirement_reason": retired.reason,
                            "archival_disposition": "RETIRED",
                            "live_semantic_terminal_action": task.metadata.expected_terminal_action,
                            "freeze_request_sha256": retired.request_sha256,
                            "freeze_projection_sha256": retired.projection_sha256,
                        }
                        if retired is not None
                        else {}
                    ),
                }
            )
    validate_request_freeze(freeze, prepared)
    if Counter(row["expected_terminal_action"] for row in rows) != Counter(
        freeze["new_action_vector"]
    ):
        raise SupplementalAcceptancePreflightError("offline request validation count drifted")
    return {
        "schema_version": 1,
        "alternative": freeze["alternative"],
        "status": "OFFLINE_TASK_FACTORY_PASS_NOT_PAID_OUTPUT_NOT_PROVIDER_AUTHORIZATION",
        "request_freeze_sha256": _sha(_canonical(freeze)),
        "request_count": len(rows),
        "provider_calls": 0,
        "generated_task_bundle_written": False,
        "offline_task_factory_construction_count": len(rows),
        "requests": rows,
        "checks": {
            "all_requests_reconstructed_with_verified_offline_opening_seam": True,
            "task_factory_validation": True,
            "golden_chain_validation": True,
            "family_firewall": True,
            "parent_provenance": True,
            "no_final_holdout_task_contents_read": True,
            "no_final_eval_task_contents_read": True,
            "abf_finish_direct_gradient_share": 0.00,
            "no_success_count": True,
            "empirical_learnability_claimed": False,
            "K8_eligibility_claimed": False,
        },
    }


def _decision_packet(freezes: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    options: dict[str, Any] = {}
    for name, freeze in freezes.items():
        action = freeze["new_action_vector"]
        options[name] = {
            "authorization": "LIVE_PROVIDER_AUTHORIZATION_REQUIRED",
            "new_task_count": sum(action.values()),
            "maximum_live_attempts": freeze["provider"]["absolute_live_attempt_ceiling"],
            "max_attempts_per_request": MAX_ATTEMPTS_PER_REQUEST,
            "new_action_vector": action,
            "resulting_action_vector": freeze["resulting_action_vector"],
            "resulting_total": freeze["resulting_total"],
            "Escalate_structural_L1_L2_coverage": {
                "L1": sum(
                    row["structural_level"] == "L1"
                    and row["cell"]["expected_terminal_action"] == "Escalate"
                    for row in freeze["requests"]
                ),
                "L2": sum(
                    row["structural_level"] == "L2"
                    and row["cell"]["expected_terminal_action"] == "Escalate"
                    for row in freeze["requests"]
                ),
            },
            "tradeoff": _alternative_specs()[name]["tradeoff"],
            "not_a_claim_of": [
                "empirical_learnability",
                "K8_eligibility",
                "admission",
                "gradient",
                "training",
            ],
        }
    return {
        "schema_version": 1,
        "document_type": "OWNER_PROVIDER_DECISION_PACKET_NOT_AUTHORIZATION",
        "status": "CPU_ONLY_OPTIONS_NO_LIVE_PROVIDER_CALLS",
        "options": options,
        "invariants": {
            "canonical_core_960_unchanged": True,
            "accepted_16_independent_supplemental_tier_only": True,
            "reward_v3_k8": "UNKNOWN_ALL_PREPARED_ROWS",
            "historical_v3_records_are_not_k8": True,
            "abf_account_balance_query_finish_direct_gradient_share": 0.00,
            "stage1_panel_no_go": "PANEL_SCOPED_ONLY",
            "no_10_step_packet": True,
            "provider_k8_cuda_training_not_authorized": True,
        },
    }


def build_supplemental_acceptance_preflight(repo_root: Path | None = None) -> dict[str, Any]:
    """Build all CPU-only integration evidence in memory; no evidence is overwritten."""

    root = repo_root or REPO_ROOT
    if root.resolve() != REPO_ROOT.resolve():
        # The authenticated paths are deliberately repository-pinned.
        raise SupplementalAcceptancePreflightError(
            "alternate repo roots are not supported for hash-bound evidence"
        )
    core, supplemental, input_hashes = _load_authenticated_inputs()
    receipt = _acceptance_receipt(input_hashes)
    prepared = _prepared_inventory(core, supplemental)
    skeletons = _skeletons(prepared)
    freezes: dict[str, dict[str, Any]] = {}
    reports: dict[str, dict[str, Any]] = {}
    for name, specification in _alternative_specs().items():
        freeze = _build_freeze(name, specification, prepared, root)
        report = _offline_preflight_report(freeze, prepared)
        freezes[name] = freeze
        reports[name] = report
    if {name: len(freeze["requests"]) for name, freeze in freezes.items()} != {
        "A_fwr_only_minimum_range": 24,
        "B_fwr_only_exact_center": 57,
        "C_mixed_rare_action_pilot": 50,
    }:
        raise SupplementalAcceptancePreflightError("exact alternative request totals drifted")
    if freezes["C_mixed_rare_action_pilot"]["resulting_action_vector"] != {
        "Finish": 195,
        "Escalate": 117,
        "FinishWithRefusal": 78,
    }:
        raise SupplementalAcceptancePreflightError("mixed pilot must retain exact 50/30/20 result")
    return {
        "acceptance_receipt": receipt,
        "prepared_inventory": prepared,
        "range_skeleton": skeletons["accepted_now_maximal_range"][0],
        "range_unselected": skeletons["accepted_now_maximal_range"][1],
        "center_skeleton": skeletons["accepted_now_exact_center"][0],
        "center_unselected": skeletons["accepted_now_exact_center"][1],
        "freezes": freezes,
        "offline_reports": reports,
        "decision_packet": _decision_packet(freezes),
        "integration_report": {
            "schema_version": 1,
            "status": "CPU_ONLY_ACCEPTANCE_INTEGRATION_AND_EXACT_OFFLINE_PREFLIGHT",
            "input_hashes": input_hashes,
            "acceptance_receipt_sha256": _sha(_canonical(receipt)),
            "prepared_inventory": {
                "total": 976,
                "tiers": {CORE_TIER: 960, SUPPLEMENTAL_TIER: 16},
                "action_counts": {"Finish": 831, "Escalate": 101, "FinishWithRefusal": 44},
                "all_status": PRE_K8_STATUS,
                "all_reward_v3_k8": UNKNOWN,
            },
            "accepted_now_skeletons": {
                "range": {
                    "total": 220,
                    "actions": {"Finish": 110, "Escalate": 66, "FinishWithRefusal": 44},
                    "unselected_audit_queue_count": 756,
                },
                "exact_center": {
                    "total": 176,
                    "actions": {"Finish": 88, "Escalate": 44, "FinishWithRefusal": 44},
                    "unselected_audit_queue_count": 800,
                },
            },
            "offline_alternatives": {
                name: {
                    "freeze_sha256": _sha(_canonical(freezes[name])),
                    "offline_report_sha256": _sha(_canonical(reports[name])),
                    "accepted_task_budget": freezes[name]["provider"]["accepted_task_budget"],
                    "absolute_live_attempt_ceiling": freezes[name]["provider"][
                        "absolute_live_attempt_ceiling"
                    ],
                    "offline_valid": reports[name]["status"].startswith(
                        "OFFLINE_TASK_FACTORY_PASS"
                    ),
                }
                for name in freezes
            },
            "authorization_boundary": receipt["authorization_boundary"],
            "blockers": [
                "LIVE_PROVIDER_AUTHORIZATION_REQUIRED_FOR_EACH_MUTUALLY_EXCLUSIVE_FREEZE",
                "NO_PROVIDER_EXECUTOR_OR_GENERATED_TASK_BUNDLE_EXISTS",
                "K8_UNKNOWN_AND_NOT_AUTHORIZED",
                "NO_CUDA_OR_TRAINING_AUTHORIZATION",
            ],
        },
    }


def _write_json(path: Path, value: Any) -> str:
    path.write_bytes(_canonical(value))
    return _file_sha(path)


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    path.write_bytes(b"".join(_canonical(row) for row in rows))
    return _file_sha(path)


def write_supplemental_acceptance_preflight(output_dir: Path) -> dict[str, str]:
    """Write only a new evidence directory; refuse every overwrite destination."""

    if output_dir.exists():
        raise SupplementalAcceptancePreflightError(
            f"refusing to overwrite evidence destination: {output_dir}"
        )
    output_dir.mkdir(parents=True)
    data = build_supplemental_acceptance_preflight()
    hashes = {
        "acceptance_receipt.json": _write_json(
            output_dir / "acceptance_receipt.json", data["acceptance_receipt"]
        ),
        "prepared_inventory.jsonl": _write_jsonl(
            output_dir / "prepared_inventory.jsonl", data["prepared_inventory"]
        ),
        "accepted_now_maximal_range_skeleton.jsonl": _write_jsonl(
            output_dir / "accepted_now_maximal_range_skeleton.jsonl", data["range_skeleton"]
        ),
        "accepted_now_maximal_range_unselected_audit_queue.jsonl": _write_jsonl(
            output_dir / "accepted_now_maximal_range_unselected_audit_queue.jsonl",
            data["range_unselected"],
        ),
        "accepted_now_exact_center_skeleton.jsonl": _write_jsonl(
            output_dir / "accepted_now_exact_center_skeleton.jsonl", data["center_skeleton"]
        ),
        "accepted_now_exact_center_unselected_audit_queue.jsonl": _write_jsonl(
            output_dir / "accepted_now_exact_center_unselected_audit_queue.jsonl",
            data["center_unselected"],
        ),
        "request_freeze_A_fwr_only_minimum_range.json": _write_json(
            output_dir / "request_freeze_A_fwr_only_minimum_range.json",
            data["freezes"]["A_fwr_only_minimum_range"],
        ),
        "request_freeze_B_fwr_only_exact_center.json": _write_json(
            output_dir / "request_freeze_B_fwr_only_exact_center.json",
            data["freezes"]["B_fwr_only_exact_center"],
        ),
        "request_freeze_C_mixed_rare_action_pilot.json": _write_json(
            output_dir / "request_freeze_C_mixed_rare_action_pilot.json",
            data["freezes"]["C_mixed_rare_action_pilot"],
        ),
        "offline_preflight_A_fwr_only_minimum_range.json": _write_json(
            output_dir / "offline_preflight_A_fwr_only_minimum_range.json",
            data["offline_reports"]["A_fwr_only_minimum_range"],
        ),
        "offline_preflight_B_fwr_only_exact_center.json": _write_json(
            output_dir / "offline_preflight_B_fwr_only_exact_center.json",
            data["offline_reports"]["B_fwr_only_exact_center"],
        ),
        "offline_preflight_C_mixed_rare_action_pilot.json": _write_json(
            output_dir / "offline_preflight_C_mixed_rare_action_pilot.json",
            data["offline_reports"]["C_mixed_rare_action_pilot"],
        ),
        "owner_provider_decision_packet.json": _write_json(
            output_dir / "owner_provider_decision_packet.json", data["decision_packet"]
        ),
        "integration_report.json": _write_json(
            output_dir / "integration_report.json", data["integration_report"]
        ),
    }
    hashes["manifest.json"] = _write_json(
        output_dir / "manifest.json",
        {
            "schema_version": 1,
            "status": "CPU_ONLY_ACCEPTANCE_INTEGRATION_AND_EXACT_OFFLINE_PREFLIGHT",
            "files": dict(sorted(hashes.items())),
            "write_policy": "new evidence only; no existing evidence overwritten; no generated task bundle",
        },
    )
    return dict(sorted(hashes.items()))


def cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="CPU-only supplemental acceptance and exact offline freeze preflight"
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)
    print(json.dumps(write_supplemental_acceptance_preflight(args.output_dir), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
