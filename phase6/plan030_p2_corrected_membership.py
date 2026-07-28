"""Deterministic, CPU-only Plan 030 P2 corrected membership and K8 schedule.

This additive builder derives a diagnostic-only 32-task freeze directly from the
immutable 76-row S2-min source and the immutable owner corrective decision.
It never executes episodes, authorizes gradients, or changes historical bytes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from phase6 import plan030_p2_admission as admission

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_DIR = admission.DEFAULT_SOURCE_DIR
DEFAULT_HARD_VAL_FREEZE = admission.DEFAULT_HARD_VAL_FREEZE
DEFAULT_OWNER_DECISIONS = (
    REPO_ROOT / "phase6/artifacts/plan030_p2_corrective_owner_decisions/owner_decisions.json"
)
DEFAULT_DATA_DIR = REPO_ROOT / "phase6/data/plan030_p2_corrected_probe_v1"
DEFAULT_EVIDENCE_DIR = REPO_ROOT / "phase6/artifacts/plan030_p2_corrected_membership_evidence"

SCHEMA_VERSION = 1
MEMBERSHIP_ID = "plan030_p2_corrected_probe_v1"
K = 8
TASK_COUNT = 32
EPISODE_COUNT = TASK_COUNT * K
SCHEDULE_SEED = 20260728
OWNER_DECISIONS_SHA256 = "f190342f85ed1704de0daf18e825911d57be39004bc9ea5efb8335978ff8b508"

FWR_FAMILIES = {
    "contract_not_filed": 8,
    "no_active_loan": 8,
    "cooldown": 8,
}
ANCHOR_FAMILIES = {"user_requests_manual": 8}
QUARANTINE_FAMILIES = {"third_party_id": 16}
EVAL_RESERVED_FAMILIES = {
    "combined_loan": 4,
    "contract_buyer_mismatch": 8,
    "frozen_observable_balance": 4,
    "frozen_observable_purchase": 4,
    "frozen_observable_rent": 4,
    "loan_overdue": 4,
}
EXPECTED_TERMINALS = {"admitted_fwr": "FinishWithRefusal", "escalate_anchor": "Escalate"}
DATA_FILES = (
    "disposition_manifest.jsonl",
    "admitted_fwr_24.jsonl",
    "escalate_anchors_8.jsonl",
    "quarantined_third_party_16.jsonl",
    "eval_reserved_28.jsonl",
    "source_hash_ledger.json",
    "corrected_k8_freeze.json",
    "corrected_k8_schedule.jsonl",
)
EVIDENCE_FILES = ("corrected_membership_receipt.json", "hashes.json")


class CorrectedMembershipError(RuntimeError):
    """An immutable input or corrected-membership invariant failed closed."""


def canonical(value: Any) -> bytes:
    """Return canonical repository JSON bytes with one trailing newline."""

    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\n"
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def file_sha256(path: Path) -> str:
    if not path.is_file():
        raise CorrectedMembershipError(f"required file missing: {path}")
    return sha256_bytes(path.read_bytes())


def _relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError as exc:
        raise CorrectedMembershipError(f"path outside repository root: {path}") from exc


def _json_object(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_bytes())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CorrectedMembershipError(f"invalid {label}: {path}") from exc
    if not isinstance(value, dict):
        raise CorrectedMembershipError(f"{label} must be a JSON object: {path}")
    return value


def _row_self_hash(row: Mapping[str, Any]) -> str:
    unsigned = dict(row)
    unsigned.pop("row_self_sha256", None)
    return sha256_bytes(canonical(unsigned))


def _jsonl(rows: Sequence[Mapping[str, Any]]) -> bytes:
    return b"".join(canonical(dict(row)) for row in rows)


def _require_owner_decision(owner_path: Path) -> tuple[dict[str, Any], str]:
    """Pin the exact corrective decision and reject unauthorized delegation drift."""

    owner_sha = file_sha256(owner_path)
    if owner_sha != OWNER_DECISIONS_SHA256:
        raise CorrectedMembershipError("owner-decision artifact SHA-256 drift")
    owner = _json_object(owner_path, "owner decision")
    if owner.get("schema_version") != 1 or owner.get("decision_id") != (
        "PLAN030-P2-CORRECTIVE-OWNER-DECISIONS-20260728"
    ):
        raise CorrectedMembershipError("owner-decision identity drift")
    authorization = owner.get("authorization")
    if not isinstance(authorization, Mapping) or any(value is not False for value in authorization.values()):
        raise CorrectedMembershipError("owner-decision authorization must remain entirely false")
    required_authorizations = {
        "bridge32",
        "corrected_gpu_probe",
        "generation",
        "hard_val_v2_generation_or_freeze",
        "historical_branch_b_patch",
        "provider_calls",
        "training",
    }
    if set(authorization) != required_authorizations:
        raise CorrectedMembershipError("owner-decision authorization fields drift")
    delegation = owner.get("delegation")
    if not isinstance(delegation, Mapping) or delegation != {
        "corrected_probe_disposition": "QUARANTINE_ALL_THIRD_PARTY_ROWS",
        "future_eval_surface": "hard_val_v2",
        "future_eval_status": "RESERVED_NOT_AUTHORIZED",
    }:
        raise CorrectedMembershipError("owner-decision delegation disposition drift")
    terminals = owner.get("terminal_semantics")
    if not isinstance(terminals, Mapping) or terminals.get("CONTRACT_NOT_FILED") != "FinishWithRefusal":
        raise CorrectedMembershipError("owner-decision contract terminal drift")
    if terminals.get("ELIGIBILITY_COOLDOWN") != "FinishWithRefusal":
        raise CorrectedMembershipError("owner-decision cooldown terminal drift")
    if terminals.get("BANK_ACCOUNT_NOT_LINKED") != "Escalate":
        raise CorrectedMembershipError("owner-decision escalation terminal drift")
    return owner, owner_sha


def verify_immutable_inputs(
    source_dir: Path = DEFAULT_SOURCE_DIR,
    hard_val_freeze: Path = DEFAULT_HARD_VAL_FREEZE,
    owner_path: Path = DEFAULT_OWNER_DECISIONS,
) -> tuple[list[dict[str, Any]], dict[str, Any], str]:
    """Verify historical source/hard-val pins before deriving any corrected row."""

    try:
        source_rows = admission.verify_source(Path(source_dir), Path(hard_val_freeze))
    except admission.P2AdmissionError as exc:
        raise CorrectedMembershipError(f"historical source drift: {exc}") from exc
    owner, owner_sha = _require_owner_decision(Path(owner_path))
    if len(source_rows) != 76:
        raise CorrectedMembershipError("historical source must contain exactly 76 rows")
    return source_rows, owner, owner_sha


def _disposition_for_family(family: str) -> tuple[str, str, bool]:
    if family in FWR_FAMILIES:
        return "admitted_fwr", "diagnostic_fwr", True
    if family in ANCHOR_FAMILIES:
        return "escalate_anchor", "escalate_anchor", True
    if family in QUARANTINE_FAMILIES:
        return "quarantined", "historical_third_party_quarantine", False
    if family in EVAL_RESERVED_FAMILIES:
        return "eval_reserved", "hard_val_v1_prime_collision", False
    raise CorrectedMembershipError(f"unknown source family: {family!r}")


def build_disposition_rows(
    source_rows: Sequence[Mapping[str, Any]], *, owner_sha: str
) -> list[dict[str, Any]]:
    """Apply the binding corrective disposition; all rows remain gradient-ineligible."""

    if len(source_rows) != 76:
        raise CorrectedMembershipError("corrected disposition requires exactly 76 source rows")
    rows: list[dict[str, Any]] = []
    for source in sorted(source_rows, key=lambda row: str(row.get("task_id"))):
        task_id = source.get("task_id")
        family = source.get("source_trigger_family")
        terminal = source.get("original_terminal")
        if not isinstance(task_id, str) or not isinstance(family, str) or not isinstance(terminal, str):
            raise CorrectedMembershipError("verified source row lacks corrected-membership fields")
        disposition, role, may_enter_probe = _disposition_for_family(family)
        row: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "membership_id": MEMBERSHIP_ID,
            "task_id": task_id,
            "source_relative_path": source["source_relative_path"],
            "source_file_sha256": source["source_file_sha256"],
            "source_manifest_row_sha256": source["source_manifest_row_sha256"],
            "source_trigger_family": family,
            "source_synthesis_dimension": source["source_synthesis_dimension"],
            "original_terminal": terminal,
            "corrected_disposition": disposition,
            "corrected_probe_role": role,
            "may_enter_corrected_probe": may_enter_probe,
            "may_enter_gradient": False,
            "execution_authorized": False,
            "historical_third_party_quarantined": family in QUARANTINE_FAMILIES,
            "hard_val_v1_prime_collision_reserved": family in EVAL_RESERVED_FAMILIES,
            "future_hard_val_v2_eval_only": True,
            "future_hard_val_v2_generation_or_freeze_authorized": False,
            "owner_decisions_sha256": owner_sha,
        }
        row["row_self_sha256"] = _row_self_hash(row)
        rows.append(row)
    validate_disposition_rows(rows)
    return rows


def _expected_counts() -> dict[str, int]:
    return {
        "admitted_fwr": sum(FWR_FAMILIES.values()),
        "escalate_anchor": sum(ANCHOR_FAMILIES.values()),
        "quarantined": sum(QUARANTINE_FAMILIES.values()),
        "eval_reserved": sum(EVAL_RESERVED_FAMILIES.values()),
    }


def validate_disposition_rows(rows: Sequence[Mapping[str, Any]]) -> None:
    """Validate complete coverage, authorized roles, terminals, and no gradients."""

    if len(rows) != 76:
        raise CorrectedMembershipError(f"corrected manifest must contain 76 rows, got {len(rows)}")
    ids = [row.get("task_id") for row in rows]
    if not all(isinstance(task_id, str) and task_id for task_id in ids):
        raise CorrectedMembershipError("corrected manifest has missing task ID")
    task_ids = [str(task_id) for task_id in ids]
    if len(set(task_ids)) != 76:
        raise CorrectedMembershipError("duplicate corrected manifest task ID")
    if task_ids != sorted(task_ids):
        raise CorrectedMembershipError("corrected manifest must be task-ID sorted")
    counts: Counter[str] = Counter()
    family_counts: dict[str, Counter[str]] = {}
    selected_ids: set[str] = set()
    for row in rows:
        family = row.get("source_trigger_family")
        disposition = row.get("corrected_disposition")
        if not isinstance(family, str) or not isinstance(disposition, str):
            raise CorrectedMembershipError("corrected manifest row lacks family or disposition")
        expected_disposition, expected_role, selected = _disposition_for_family(family)
        if disposition != expected_disposition or row.get("corrected_probe_role") != expected_role:
            raise CorrectedMembershipError(f"corrected disposition drift: {row.get('task_id')}")
        if row.get("may_enter_corrected_probe") is not selected:
            raise CorrectedMembershipError(f"corrected probe authorization drift: {row.get('task_id')}")
        if row.get("may_enter_gradient") is not False or row.get("execution_authorized") is not False:
            raise CorrectedMembershipError(f"gradient or execution authorization drift: {row.get('task_id')}")
        if row.get("future_hard_val_v2_eval_only") is not True or row.get(
            "future_hard_val_v2_generation_or_freeze_authorized"
        ) is not False:
            raise CorrectedMembershipError(f"future delegation authorization drift: {row.get('task_id')}")
        if row.get("historical_third_party_quarantined") is not (family in QUARANTINE_FAMILIES):
            raise CorrectedMembershipError(f"third-party quarantine drift: {row.get('task_id')}")
        if row.get("hard_val_v1_prime_collision_reserved") is not (family in EVAL_RESERVED_FAMILIES):
            raise CorrectedMembershipError(f"hard-val reservation drift: {row.get('task_id')}")
        if row.get("owner_decisions_sha256") != OWNER_DECISIONS_SHA256:
            raise CorrectedMembershipError(f"owner-decision row binding drift: {row.get('task_id')}")
        if row.get("row_self_sha256") != _row_self_hash(row):
            raise CorrectedMembershipError(f"corrected manifest row hash drift: {row.get('task_id')}")
        if selected and row.get("original_terminal") != EXPECTED_TERMINALS[disposition]:
            raise CorrectedMembershipError(f"corrected terminal drift: {row.get('task_id')}")
        if selected:
            selected_ids.add(str(row["task_id"]))
        counts[disposition] += 1
        family_counts.setdefault(disposition, Counter())[family] += 1
    if dict(counts) != _expected_counts():
        raise CorrectedMembershipError(f"corrected disposition count drift: {dict(counts)}")
    expected_by_disposition = {
        "admitted_fwr": FWR_FAMILIES,
        "escalate_anchor": ANCHOR_FAMILIES,
        "quarantined": QUARANTINE_FAMILIES,
        "eval_reserved": EVAL_RESERVED_FAMILIES,
    }
    for disposition, expected in expected_by_disposition.items():
        if dict(family_counts.get(disposition, Counter())) != expected:
            raise CorrectedMembershipError(f"corrected family count drift: {disposition}")
    if len(selected_ids) != TASK_COUNT:
        raise CorrectedMembershipError("corrected selected task count drift")


def _partitions(rows: Sequence[Mapping[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    partitions: dict[str, list[dict[str, Any]]] = {
        "admitted_fwr": [],
        "escalate_anchor": [],
        "quarantined": [],
        "eval_reserved": [],
    }
    for row in rows:
        partitions[str(row["corrected_disposition"])].append(dict(row))
    return partitions


def _build_task_freeze(rows: Sequence[Mapping[str, Any]], owner_sha: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    selected = [
        row for row in rows if row["corrected_disposition"] in {"admitted_fwr", "escalate_anchor"}
    ]
    ordered = sorted(
        selected,
        key=lambda row: (
            0 if row["corrected_disposition"] == "admitted_fwr" else 1,
            str(row["source_trigger_family"]),
            str(row["task_id"]),
        ),
    )
    tasks: list[dict[str, Any]] = []
    schedule: list[dict[str, Any]] = []
    for task_index, row in enumerate(ordered):
        binding = {
            "task_index": task_index,
            "task_id": row["task_id"],
            "source_file_sha256": row["source_file_sha256"],
            "source_manifest_row_sha256": row["source_manifest_row_sha256"],
            "manifest_row_self_sha256": row["row_self_sha256"],
            "source_trigger_family": row["source_trigger_family"],
            "expected_terminal": row["original_terminal"],
            "corrected_disposition": row["corrected_disposition"],
            "corrected_probe_role": row["corrected_probe_role"],
            "may_enter_gradient": False,
            "execution_authorized": False,
        }
        binding["task_binding_sha256"] = sha256_bytes(canonical(binding))
        tasks.append(binding)
        for sample_index in range(K):
            seed_material = f"{SCHEDULE_SEED}|{binding['task_id']}|{sample_index}|{binding['task_binding_sha256']}"
            episode = {
                "schema_version": SCHEMA_VERSION,
                "episode_id": (
                    f"PLAN030-P2-CORRECTED-V1:{task_index:02d}:{sample_index:02d}:{binding['task_id']}"
                ),
                "task_index": task_index,
                "task_id": binding["task_id"],
                "sample_index": sample_index,
                "episode_seed_sha256": sha256_bytes(seed_material.encode("utf-8")),
                "source_file_sha256": binding["source_file_sha256"],
                "task_binding_sha256": binding["task_binding_sha256"],
                "source_trigger_family": binding["source_trigger_family"],
                "expected_terminal": binding["expected_terminal"],
                "corrected_probe_role": binding["corrected_probe_role"],
                "may_enter_gradient": False,
                "execution_authorized": False,
                "status": "FROZEN_DIAGNOSTIC_EVAL_ONLY_NOT_EXECUTED",
            }
            episode["episode_row_sha256"] = sha256_bytes(canonical(episode))
            schedule.append(episode)
    validate_task_freeze_and_schedule(tasks, schedule)
    schedule_sha = sha256_bytes(_jsonl(schedule))
    core = {
        "schema_version": SCHEMA_VERSION,
        "membership_id": MEMBERSHIP_ID,
        "status": "FROZEN_DIAGNOSTIC_EVAL_ONLY_NOT_EXECUTED",
        "purpose": "CORRECTED_MEMBERSHIP_K8_DIAGNOSTIC_EVAL_ONLY",
        "execution_authorized": False,
        "may_enter_gradient": False,
        "policy_identity": "P2-T11_POLICY_IDENTITY_PENDING_NOT_BOUND",
        "owner_decisions": {
            "path": _relative(DEFAULT_OWNER_DECISIONS),
            "sha256": owner_sha,
            "decision_id": "PLAN030-P2-CORRECTIVE-OWNER-DECISIONS-20260728",
        },
        "historical_source": {
            "path": _relative(DEFAULT_SOURCE_DIR),
            "freeze_json_sha256": admission.SOURCE_FREEZE_SHA256,
            "tasks_dir_tree_sha256": admission.SOURCE_TASK_TREE_SHA256,
            "split_proof_sha256": admission.SOURCE_SPLIT_PROOF_SHA256,
            "generation_manifest_sha256": admission.SOURCE_MANIFEST_SHA256,
            "source_mutation_status": "IMMUTABLE_NOT_MODIFIED_OR_SUPERSEDED",
        },
        "disposition_contract": {
            "third_party_id": "QUARANTINED_HISTORICAL_ROWS_NEVER_ENTER_CORRECTED_PROBE",
            "admitted_fwr": "24_ROWS_DIAGNOSTIC_EVAL_ONLY_NEVER_GRADIENT",
            "escalate_anchors": "8_USER_REQUESTS_MANUAL_ROWS_EXPECT_ESCALATE",
            "hard_val_v1_prime": "28_COLLISION_ROWS_EVAL_RESERVED_NEVER_TRAINING_OR_PROBE",
            "future_hard_val_v2": "RESERVED_EVAL_ONLY_GENERATION_AND_FREEZE_NOT_AUTHORIZED",
        },
        "deterministic_task_order": (
            "admitted_fwr then escalate_anchor; family ascending; task_id ascending"
        ),
        "schedule_order": "task_index ascending; sample_index ascending",
        "seed": SCHEDULE_SEED,
        "k": K,
        "task_count": TASK_COUNT,
        "episode_count": EPISODE_COUNT,
        "counts": {
            "admitted_fwr": 24,
            "escalate_anchors": 8,
            "quarantined_third_party": 16,
            "eval_reserved_hard_val_v1_prime_collision": 28,
            "manifest_total": 76,
        },
        "schedule": {"file": "corrected_k8_schedule.jsonl", "sha256": schedule_sha},
        "tasks": tasks,
    }
    return {**core, "freeze_contract_sha256": sha256_bytes(canonical(core))}, schedule


def validate_task_freeze_and_schedule(
    tasks: Sequence[Mapping[str, Any]], schedule: Sequence[Mapping[str, Any]]
) -> None:
    """Require exact K8 identity/order and diagnostic-only authorization flags."""

    if len(tasks) != TASK_COUNT or len(schedule) != EPISODE_COUNT:
        raise CorrectedMembershipError("corrected K8 task or episode count drift")
    expected_task_indices = list(range(TASK_COUNT))
    if [task.get("task_index") for task in tasks] != expected_task_indices:
        raise CorrectedMembershipError("corrected task freeze order drift")
    task_ids = [task.get("task_id") for task in tasks]
    if len(set(task_ids)) != TASK_COUNT:
        raise CorrectedMembershipError("duplicate corrected frozen task")
    for task in tasks:
        unsigned = dict(task)
        declared = unsigned.pop("task_binding_sha256", None)
        if declared != sha256_bytes(canonical(unsigned)):
            raise CorrectedMembershipError(f"corrected task binding hash drift: {task.get('task_id')}")
        if task.get("may_enter_gradient") is not False or task.get("execution_authorized") is not False:
            raise CorrectedMembershipError(f"corrected task authorization drift: {task.get('task_id')}")
    expected_pairs = [(index, sample) for index in range(TASK_COUNT) for sample in range(K)]
    if [(row.get("task_index"), row.get("sample_index")) for row in schedule] != expected_pairs:
        raise CorrectedMembershipError("corrected K8 schedule identity/order drift")
    by_index = {int(task["task_index"]): task for task in tasks}
    for row in schedule:
        unsigned = dict(row)
        declared = unsigned.pop("episode_row_sha256", None)
        if declared != sha256_bytes(canonical(unsigned)):
            raise CorrectedMembershipError(f"corrected episode row hash drift: {row.get('episode_id')}")
        task_index = row.get("task_index")
        if type(task_index) is not int:
            raise CorrectedMembershipError("corrected schedule task index type drift")
        schedule_task = by_index.get(task_index)
        if schedule_task is None or row.get("task_id") != schedule_task.get("task_id"):
            raise CorrectedMembershipError("corrected schedule task binding drift")
        if row.get("task_binding_sha256") != schedule_task.get("task_binding_sha256"):
            raise CorrectedMembershipError("corrected schedule task hash drift")
        if row.get("may_enter_gradient") is not False or row.get("execution_authorized") is not False:
            raise CorrectedMembershipError("corrected schedule authorization drift")


def build_bundle(
    source_dir: Path = DEFAULT_SOURCE_DIR,
    hard_val_freeze: Path = DEFAULT_HARD_VAL_FREEZE,
    owner_path: Path = DEFAULT_OWNER_DECISIONS,
) -> dict[str, dict[str, bytes]]:
    """Build all corrected data/evidence bytes in memory after immutable checks."""

    source_rows, owner, owner_sha = verify_immutable_inputs(source_dir, hard_val_freeze, owner_path)
    rows = build_disposition_rows(source_rows, owner_sha=owner_sha)
    partitions = _partitions(rows)
    freeze, schedule = _build_task_freeze(rows, owner_sha)
    source_ledger = {
        "schema_version": SCHEMA_VERSION,
        "membership_id": MEMBERSHIP_ID,
        "historical_source": {
            "path": _relative(Path(source_dir)),
            "freeze_json_sha256": admission.SOURCE_FREEZE_SHA256,
            "tasks_dir_tree_sha256": admission.SOURCE_TASK_TREE_SHA256,
            "split_proof_sha256": admission.SOURCE_SPLIT_PROOF_SHA256,
            "generation_manifest_sha256": admission.SOURCE_MANIFEST_SHA256,
            "source_mutation_status": "IMMUTABLE_NOT_MODIFIED_OR_SUPERSEDED",
        },
        "owner_decisions": {
            "path": _relative(Path(owner_path)),
            "sha256": owner_sha,
            "decision_id": owner["decision_id"],
        },
        "source_tasks": [
            {
                "task_id": row["task_id"],
                "source_relative_path": row["source_relative_path"],
                "source_file_sha256": row["source_file_sha256"],
                "source_manifest_row_sha256": row["source_manifest_row_sha256"],
            }
            for row in rows
        ],
    }
    files = {
        "disposition_manifest.jsonl": _jsonl(rows),
        "admitted_fwr_24.jsonl": _jsonl(partitions["admitted_fwr"]),
        "escalate_anchors_8.jsonl": _jsonl(partitions["escalate_anchor"]),
        "quarantined_third_party_16.jsonl": _jsonl(partitions["quarantined"]),
        "eval_reserved_28.jsonl": _jsonl(partitions["eval_reserved"]),
        "source_hash_ledger.json": canonical(source_ledger),
        "corrected_k8_freeze.json": canonical(freeze),
        "corrected_k8_schedule.jsonl": _jsonl(schedule),
    }
    data_hashes = {name: sha256_bytes(payload) for name, payload in files.items()}
    receipt_core = {
        "schema_version": SCHEMA_VERSION,
        "receipt_id": "PLAN030-P2-T12-CORRECTED-MEMBERSHIP-RECEIPT",
        "status": "PASS_CPU_ONLY_FROZEN_DIAGNOSTIC_MEMBERSHIP_NOT_EXECUTED",
        "execution_authorized": False,
        "may_enter_gradient": False,
        "counts": freeze["counts"],
        "disjointness": {
            "selected_intersection_quarantine": 0,
            "selected_intersection_eval_reserved": 0,
            "quarantine_intersection_eval_reserved": 0,
            "manifest_union": 76,
        },
        "order": {
            "manifest": "task_id ascending",
            "freeze": freeze["deterministic_task_order"],
            "schedule": freeze["schedule_order"],
            "k": K,
        },
        "immutable_input_recheck": {
            "source_freeze_json_sha256": admission.SOURCE_FREEZE_SHA256,
            "source_tasks_dir_tree_sha256": admission.SOURCE_TASK_TREE_SHA256,
            "owner_decisions_sha256": owner_sha,
            "no_source_mutation": True,
            "source_mutation_status": "IMMUTABLE_NOT_MODIFIED_OR_SUPERSEDED",
        },
        "future_hard_val_v2": {
            "eval_only": True,
            "generation_or_freeze_authorized": False,
        },
        "policy_identity": "P2-T11_POLICY_IDENTITY_PENDING_NOT_BOUND",
        "data_file_sha256": data_hashes,
    }
    receipt = {**receipt_core, "receipt_content_sha256": sha256_bytes(canonical(receipt_core))}
    evidence = {
        "corrected_membership_receipt.json": canonical(receipt),
        "hashes.json": canonical(
            {
                "data_file_sha256": data_hashes,
                "corrected_membership_receipt.json": sha256_bytes(canonical(receipt)),
            }
        ),
    }
    return {"files": files, "evidence": evidence}


def _write_stage(directory: Path, files: Mapping[str, bytes]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        (directory / name).write_bytes(content)


def _install_or_compare(stage: Path, destination: Path, names: Sequence[str]) -> None:
    if destination.exists():
        if not destination.is_dir() or {path.name for path in destination.iterdir()} != set(names):
            raise CorrectedMembershipError(f"destination inventory drift: {destination}")
        for name in names:
            if (destination / name).read_bytes() != (stage / name).read_bytes():
                raise CorrectedMembershipError(f"deterministic rebuild differs: {destination / name}")
        return
    os.replace(stage, destination)


def write_bundle(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
    source_dir: Path = DEFAULT_SOURCE_DIR,
    hard_val_freeze: Path = DEFAULT_HARD_VAL_FREEZE,
    owner_path: Path = DEFAULT_OWNER_DECISIONS,
) -> dict[str, str]:
    """Atomically install, or byte-compare, the additive corrected freeze."""

    bundle = build_bundle(source_dir, hard_val_freeze, owner_path)
    data_dir = Path(data_dir)
    evidence_dir = Path(evidence_dir)
    data_dir.parent.mkdir(parents=True, exist_ok=True)
    evidence_dir.parent.mkdir(parents=True, exist_ok=True)
    data_stage = Path(tempfile.mkdtemp(prefix=f".{data_dir.name}.stage-", dir=data_dir.parent))
    evidence_stage = Path(tempfile.mkdtemp(prefix=f".{evidence_dir.name}.stage-", dir=evidence_dir.parent))
    try:
        _write_stage(data_stage, bundle["files"])
        _write_stage(evidence_stage, bundle["evidence"])
        _install_or_compare(data_stage, data_dir, DATA_FILES)
        _install_or_compare(evidence_stage, evidence_dir, EVIDENCE_FILES)
        return {
            "freeze_sha256": file_sha256(data_dir / "corrected_k8_freeze.json"),
            "schedule_sha256": file_sha256(data_dir / "corrected_k8_schedule.jsonl"),
            "receipt_sha256": file_sha256(evidence_dir / "corrected_membership_receipt.json"),
        }
    finally:
        shutil.rmtree(data_stage, ignore_errors=True)
        shutil.rmtree(evidence_stage, ignore_errors=True)


def verify_bundle(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
    source_dir: Path = DEFAULT_SOURCE_DIR,
    hard_val_freeze: Path = DEFAULT_HARD_VAL_FREEZE,
    owner_path: Path = DEFAULT_OWNER_DECISIONS,
) -> dict[str, Any]:
    """Rebuild, byte-compare, and report the immutable corrected schedule identity."""

    bundle = build_bundle(source_dir, hard_val_freeze, owner_path)
    for name, content in bundle["files"].items():
        path = Path(data_dir) / name
        if not path.is_file() or path.read_bytes() != content:
            raise CorrectedMembershipError(f"persisted corrected data drift: {path}")
    for name, content in bundle["evidence"].items():
        path = Path(evidence_dir) / name
        if not path.is_file() or path.read_bytes() != content:
            raise CorrectedMembershipError(f"persisted corrected evidence drift: {path}")
    return {
        "status": "PASS",
        "task_count": TASK_COUNT,
        "episode_count": EPISODE_COUNT,
        "execution_authorized": False,
        "freeze_sha256": file_sha256(Path(data_dir) / "corrected_k8_freeze.json"),
        "schedule_sha256": file_sha256(Path(data_dir) / "corrected_k8_schedule.jsonl"),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plan 030 P2 corrected membership K8 freeze")
    parser.add_argument("command", choices=("build", "verify", "validate-only"))
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--hard-val-freeze", type=Path, default=DEFAULT_HARD_VAL_FREEZE)
    parser.add_argument("--owner-path", type=Path, default=DEFAULT_OWNER_DECISIONS)
    args = parser.parse_args(argv)
    try:
        result = (
            write_bundle(
                data_dir=args.data_dir,
                evidence_dir=args.evidence_dir,
                source_dir=args.source_dir,
                hard_val_freeze=args.hard_val_freeze,
                owner_path=args.owner_path,
            )
            if args.command == "build"
            else verify_bundle(
                data_dir=args.data_dir,
                evidence_dir=args.evidence_dir,
                source_dir=args.source_dir,
                hard_val_freeze=args.hard_val_freeze,
                owner_path=args.owner_path,
            )
        )
    except CorrectedMembershipError as exc:
        print(f"P2_CORRECTED_MEMBERSHIP_FAIL_CLOSED: {exc}")
        return 2
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
