"""Plan 030 Stage P4 eval-panel widening contract (P4-T2C, CPU-only).

Prepares the provider-gated packet that widens:

* FWR capability probe 24 → 48 (existing 24 + planned 24)
* absent-delegation semantic held-out 16 → 32 (existing 16 + planned 16)

This module is additive and deterministic. It records existing panel references
by path/hash, freezes a K8 schedule *schema* for the target panels, and proves
family/surface disjointness intent against current P3 gradient paths and
planned T2 gradient families. It does **not** generate tasks or trajectories,
load models, call providers, run CUDA/K8/eval, modify training membership,
Bridge, runtime, formal held-out escalate v2=26, or T1 power/MDE thresholds.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT / "phase6/data/plan030_p4_t2c_eval_v1"
DEFAULT_EVIDENCE_DIR = REPO_ROOT / "phase6/artifacts/plan030_p4_t2c_evidence"

SCHEMA_VERSION = 1
CONTRACT_ID = "plan030_p4_t2c_eval_v1"
STAGE = "PLAN030-P4"
TASK_ID = "P4-T2C"
BASELINE_HEAD = "ce618f9a8d679b71d6695d37f0b78d7cbbf90014"
BASELINE_TITLE = "phase6: close P3 and gate P4-T1"

# ---------------------------------------------------------------------------
# Upstream scientific pins (read-only; fail-closed on drift)
# ---------------------------------------------------------------------------

T1_DATA_DIR = REPO_ROOT / "phase6/data/plan030_p4_contract_v1"
T1_PANEL_V2_PATH = T1_DATA_DIR / "panel_v2.json"
T1_GATE_PATH = T1_DATA_DIR / "gate_contract.json"
T1_DECISIONS_PATH = T1_DATA_DIR / "decisions.json"
T1_FREEZE_PATH = T1_DATA_DIR / "freeze.json"
T1_PANEL_V2_SHA256 = "196182522a50815db1d6f811a0b138d47ce8e5f5108808bd357ecb3fea44122c"
T1_GATE_SHA256 = "bc709af6663b1501e742bb42246d65bdccf6e5c970570c8a0430e782792cd8eb"
T1_DECISIONS_SHA256 = "ce0afc0b61b9128d7a81ffa74ce8d7177b5d03c03674d1e2a5b4e1817f61463d"
T1_FREEZE_SHA256 = "628d31c9df6c4717fa907b1f2f8540562e1ea20d9ad7a8c0605584561e393924"

# Existing FWR capability probe-24 (P2 corrected probe admitted FWR rows)
PROBE24_MEMBERSHIP_PATH = (
    REPO_ROOT / "phase6/data/plan030_p2_corrected_probe_v1/admitted_fwr_24.jsonl"
)
PROBE24_MEMBERSHIP_SHA256 = (
    "f50143945055bd796f695878e122b91a0a8cdd40a3a9290c859f2454f5f3a6d4"
)
PROBE24_K8_FREEZE_PATH = (
    REPO_ROOT / "phase6/data/plan030_p2_corrected_probe_v1/corrected_k8_freeze.json"
)
PROBE24_K8_FREEZE_SHA256 = (
    "62d76f657f3978e0cd9abcfb3d3e87475478e170f1dccc7cf28207f28e56e08c"
)
PROBE24_K8_SCHEDULE_PATH = (
    REPO_ROOT / "phase6/data/plan030_p2_corrected_probe_v1/corrected_k8_schedule.jsonl"
)
PROBE24_K8_SCHEDULE_SHA256 = (
    "df4e53de510d6d9b79e85b43bf4c773ebf4ad41116d1e62311a2b9ef7494af99"
)

# Existing absdel-16 (T5C finalized dual-ID freeze)
T5C_ACCEPTED_PATH = (
    REPO_ROOT
    / "phase6/data/plan030_p3_t5_corrective_v1/finalized_dual_id_100_v1/accepted_task_freeze.json"
)
T5C_ACCEPTED_FILE_SHA256 = (
    "61b59f4f6bb6e40a5808bb12a979dc0e2b0cd8e73395b900d11b6e4febe48912"
)
T5C_FINAL_FREEZE_SHA256 = "454088cad82dd037ba8df303435895b97099e421ee40f436a3c1cc9e6c34847d"
ABSDEL16_K8_SCHEDULE_PATH = (
    REPO_ROOT
    / "phase6/data/plan030_p3_t5_corrective_v1/finalized_dual_id_100_v1"
    / "absent_delegation_16_k8_schedule.jsonl"
)
ABSDEL16_K8_SCHEDULE_SHA256 = (
    "af95ddd7452c4c5fed948c671e3ac1a92b37991fe79ab61c1f69b9b3cd30a976"
)
ABSDEL16_K8_FREEZE_PATH = (
    REPO_ROOT
    / "phase6/data/plan030_p3_t5_corrective_v1/finalized_dual_id_100_v1/k8_schedule_freeze.json"
)
ABSDEL16_K8_FREEZE_SHA256 = (
    "1179f2652b88273ca53ac7f5353a0bc38895c5c63efcf0a8d066fd47b9548087"
)

# P3 gradient sources (read-only identity pins from T1/P3)
T3_TASKS_DIR = REPO_ROOT / "phase6/data/plan030_p3_fwr_patch_v1/tasks"
T3_TASKS_TREE_SHA256 = "efd45af273cecf36809a60fe5d0d51b775cbac89d08a51df661260d480e7b571"
T3_MANIFEST_PATH = REPO_ROOT / "phase6/data/plan030_p3_fwr_patch_v1/generation_manifest.jsonl"
T4_MEMBERSHIP_PATH = REPO_ROOT / "phase6/data/plan030_p3_retention_v1/membership.jsonl"
T4_MEMBERSHIP_SHA256 = "0f0d862481a797a1f0cf37461634489d92c23fc043f3747a57968c0ccbcc32dd"
T4_FREEZE_PATH = REPO_ROOT / "phase6/data/plan030_p3_retention_v1/freeze.json"
T4_FREEZE_SHA256 = "52ce279b002826c06c4dd790f52b4dca602baa6add2982dd4421d9233de97072"

# Counts (D-P4-7 / D-P4-3)
PROBE_EXISTING = 24
PROBE_PLANNED_NEW = 24
PROBE_TARGET = 48
ABSDEL_EXISTING = 16
ABSDEL_PLANNED_NEW = 16
ABSDEL_TARGET = 32
FORMAL_HELDOUT_ESCALATE_V2 = 26
K = 8
PROBE48_EPISODES_TARGET = PROBE_TARGET * K  # 384
ABSDEL32_EPISODES_TARGET = ABSDEL_TARGET * K  # 256

# T1 preregistered MDE (must not be silently rewritten)
MDE_PROBE_FWR_PP = 5.0
MDE_ABSDEL_FWR_PP = 5.0
MDE_FORMAL_HELDOUT_ESCALATE_PP = 2.0

CURRENT_GRADIENT_FAMILIES = (
    "contract_not_filed",
    "cooldown",
    "no_active_loan",
)
CURRENT_GRADIENT_SURFACES = (
    "withdrawal_for_purchase",
    "loan_repayment_query",
    "withdrawal_for_rent",
)
# Planned T2 gradient families are contract intent only (no T2 membership rows here).
PLANNED_T2_GRADIENT_FAMILIES = (
    "contract_not_filed",  # T2A FWR side + existing reuse
    "contract_buyer_mismatch",  # T2A Escalate side
    "no_active_loan",  # T2B disclosure top-up
    "cooldown",  # existing frozen FWR reuse
)
FORMAL_HELDOUT_ESCALATE_FAMILIES = (
    "frozen_observable",
    "combined_loan",
    "loan_overdue",
)
ABSDEL_FAMILY = "hv2_delegate_authorization_absent"
EXISTING_PROBE_FAMILIES = (
    "contract_not_filed",
    "cooldown",
    "no_active_loan",
)

OWNER_RECEIPT_EXPECTED_REL = (
    "phase6/artifacts/plan030_p4_t2c_evidence/owner_provider_authorization_receipt.json"
)
PROVIDER_CALL_BUDGET_CAP = 120  # T2C 40 targets × 3 attempts (board gate); not authorized here

STATUS_BLOCKED = "BLOCKED_PENDING_OWNER_GENERATION_APPROVAL"
STATUS_CPU_PACKET = "CPU_CONTRACT_PACKET_READY_GENERATION_NOT_AUTHORIZED"

OUTPUT_NAMES = (
    "freeze.json",
    "widening_contract.json",
    "existing_panel_references.json",
    "planned_additions.json",
    "schedule_schema.json",
    "disjointness_proof.json",
    "provider_gate.json",
    "source_hash_ledger.json",
)
EVIDENCE_NAMES = ("provenance_manifest.json",)


class T2CEvalError(RuntimeError):
    """A P4-T2C eval-widening contract invariant failed closed."""


def canonical(value: Any) -> bytes:
    """Return repository-style canonical JSON bytes with one trailing newline."""

    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\n"
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def file_sha256(path: Path) -> str:
    if not path.is_file():
        raise T2CEvalError(f"required file missing: {path}")
    return sha256_bytes(path.read_bytes())


def tree_sha256(root: Path) -> str:
    """Match the frozen S2-min tree algorithm: ``path:sha`` joined by LF."""

    if not root.is_dir():
        raise T2CEvalError(f"required tree missing: {root}")
    records = [
        f"{path.relative_to(root).as_posix()}:{file_sha256(path)}"
        for path in sorted(root.rglob("*"))
        if path.is_file()
    ]
    return sha256_bytes("\n".join(records).encode("utf-8"))


def _json_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_bytes())
    except (OSError, json.JSONDecodeError) as exc:
        raise T2CEvalError(f"invalid JSON object: {path}") from exc
    if not isinstance(value, dict):
        raise T2CEvalError(f"JSON object required: {path}")
    return value


def _jsonl_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise T2CEvalError(f"required jsonl missing: {path}")
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise T2CEvalError(f"invalid jsonl at {path}:{line_no}") from exc
        if not isinstance(value, dict):
            raise T2CEvalError(f"jsonl object required at {path}:{line_no}")
        rows.append(value)
    return rows


def _relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError as exc:
        raise T2CEvalError(f"path outside repository root: {path}") from exc


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise T2CEvalError(message)


def _pin_equal(path: Path, expected_sha: str, label: str) -> str:
    actual = file_sha256(path)
    _require(actual == expected_sha, f"{label} digest drift: {path}")
    return actual


# ---------------------------------------------------------------------------
# Existing panel references (path + hash only; no fabricated rows)
# ---------------------------------------------------------------------------


def build_existing_panel_references() -> dict[str, Any]:
    probe_rows = _jsonl_rows(PROBE24_MEMBERSHIP_PATH)
    _require(len(probe_rows) == PROBE_EXISTING, "probe membership must be exactly 24 rows")
    probe_task_ids = [str(row["task_id"]) for row in probe_rows]
    _require(len(set(probe_task_ids)) == PROBE_EXISTING, "probe task_id uniqueness")
    probe_families = sorted({str(row["source_trigger_family"]) for row in probe_rows})
    _require(
        set(probe_families) == set(EXISTING_PROBE_FAMILIES),
        "existing probe families must match known FWR capability set",
    )
    for row in probe_rows:
        _require(row.get("may_enter_gradient") is False, "existing probe must be eval-only")
        _require(
            str(row.get("corrected_probe_role")) == "diagnostic_fwr",
            "existing probe role must be diagnostic_fwr",
        )

    t5c = _json_object(T5C_ACCEPTED_PATH)
    _require(t5c.get("final_freeze_sha256") == T5C_FINAL_FREEZE_SHA256, "T5C final freeze pin")
    _require(t5c.get("composition", {}).get("absent_delegation") == ABSDEL_EXISTING, "absdel 16")
    absdel_tasks_raw = t5c.get("absent_tasks")
    if not isinstance(absdel_tasks_raw, list) or len(absdel_tasks_raw) != ABSDEL_EXISTING:
        raise T2CEvalError("absdel list")
    absdel_tasks = absdel_tasks_raw
    absdel_task_ids: list[str] = []
    for row in absdel_tasks:
        if not isinstance(row, Mapping):
            raise T2CEvalError("absdel row must be object")
        absdel_task_ids.append(str(row["task_id"]))
        _require(row.get("may_enter_gradient") is False, "absdel must be eval-only")
        _require(str(row.get("semantic_family_id")) == ABSDEL_FAMILY, "absdel family pin")
        _require(
            str(row.get("governed_role")) == "semantic_heldout",
            "absdel governed role must be semantic_heldout",
        )
    _require(len(set(absdel_task_ids)) == ABSDEL_EXISTING, "absdel task_id uniqueness")

    absdel_schedule = _jsonl_rows(ABSDEL16_K8_SCHEDULE_PATH)
    _require(
        len(absdel_schedule) == ABSDEL_EXISTING * K,
        "absdel-16 K8 schedule must be 16×K rows",
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "contract_id": CONTRACT_ID,
        "task_id": TASK_ID,
        "status": "EXISTING_REFERENCES_ONLY_NO_FABRICATED_ROWS",
        "fwr_capability_probe_24": {
            "panel_id": "fwr_capability_probe_24_existing",
            "governed_role": "capability_probe",
            "eval_only": True,
            "may_enter_gradient": False,
            "task_count": PROBE_EXISTING,
            "task_ids": probe_task_ids,
            "families": probe_families,
            "family_counts": {
                family: sum(1 for row in probe_rows if row["source_trigger_family"] == family)
                for family in probe_families
            },
            "membership": {
                "path": _relative(PROBE24_MEMBERSHIP_PATH),
                "sha256": PROBE24_MEMBERSHIP_SHA256,
            },
            "k8_freeze": {
                "path": _relative(PROBE24_K8_FREEZE_PATH),
                "sha256": PROBE24_K8_FREEZE_SHA256,
                "note": (
                    "Historical freeze covers 24 FWR + 8 escalate anchors (32 tasks / 256 eps); "
                    "T2C capability panel references the admitted FWR-24 membership only."
                ),
            },
            "k8_schedule": {
                "path": _relative(PROBE24_K8_SCHEDULE_PATH),
                "sha256": PROBE24_K8_SCHEDULE_SHA256,
            },
            "rows_fabricated_in_t2c": False,
        },
        "absdel_semantic_heldout_16": {
            "panel_id": "absdel_16_existing",
            "governed_role": "semantic_heldout",
            "eval_only": True,
            "may_enter_gradient": False,
            "task_count": ABSDEL_EXISTING,
            "task_ids": absdel_task_ids,
            "semantic_family_id": ABSDEL_FAMILY,
            "style": "D-P2-7 dual-ID / T5C finalized",
            "accepted_task_freeze": {
                "path": _relative(T5C_ACCEPTED_PATH),
                "file_sha256": T5C_ACCEPTED_FILE_SHA256,
                "final_freeze_sha256": T5C_FINAL_FREEZE_SHA256,
            },
            "k8_schedule": {
                "path": _relative(ABSDEL16_K8_SCHEDULE_PATH),
                "sha256": ABSDEL16_K8_SCHEDULE_SHA256,
                "episode_count": ABSDEL_EXISTING * K,
                "k": K,
            },
            "k8_schedule_freeze": {
                "path": _relative(ABSDEL16_K8_FREEZE_PATH),
                "sha256": ABSDEL16_K8_FREEZE_SHA256,
            },
            "rows_fabricated_in_t2c": False,
        },
        "formal_heldout_escalate_v2_26": {
            "task_count": FORMAL_HELDOUT_ESCALATE_V2,
            "families": list(FORMAL_HELDOUT_ESCALATE_FAMILIES),
            "widened_by_t2c": False,
            "modified_by_t2c": False,
            "reference": {
                "path": _relative(T1_PANEL_V2_PATH),
                "sha256": T1_PANEL_V2_SHA256,
                "role_key": "semantic_heldout_formal_escalate_v2",
            },
            "note": "D-P4-3 formal held-out escalate v2 remains 26; T2C must not widen or modify it.",
        },
    }


def validate_existing_panel_references(payload: Mapping[str, Any]) -> None:
    probe = payload["fwr_capability_probe_24"]
    _require(probe["task_count"] == PROBE_EXISTING, "probe existing count")
    _require(len(probe["task_ids"]) == PROBE_EXISTING, "probe task_ids length")
    _require(probe["membership"]["sha256"] == PROBE24_MEMBERSHIP_SHA256, "probe membership hash")
    _require(probe["rows_fabricated_in_t2c"] is False, "probe fabrication flag")
    absdel = payload["absdel_semantic_heldout_16"]
    _require(absdel["task_count"] == ABSDEL_EXISTING, "absdel existing count")
    _require(
        absdel["accepted_task_freeze"]["final_freeze_sha256"] == T5C_FINAL_FREEZE_SHA256,
        "absdel freeze hash",
    )
    _require(absdel["rows_fabricated_in_t2c"] is False, "absdel fabrication flag")
    formal = payload["formal_heldout_escalate_v2_26"]
    _require(formal["task_count"] == FORMAL_HELDOUT_ESCALATE_V2, "formal held-out count")
    _require(formal["modified_by_t2c"] is False, "formal held-out must be untouched")
    _require(formal["widened_by_t2c"] is False, "formal held-out must not be widened")


# ---------------------------------------------------------------------------
# Planned additions (explicitly not generated / not frozen)
# ---------------------------------------------------------------------------


def build_planned_additions() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "contract_id": CONTRACT_ID,
        "task_id": TASK_ID,
        "status": "PLANNED_NOT_GENERATED_NOT_FROZEN",
        "rows_generated": 0,
        "rows_fabricated": False,
        "templates_forbidden": True,
        "probe_planned_new_24": {
            "panel_id": "fwr_capability_probe_48_target",
            "planned_count": PROBE_PLANNED_NEW,
            "generated": False,
            "frozen": False,
            "materialized_rows": [],
            "materialized_task_ids": [],
            "eval_only": True,
            "may_enter_gradient": False,
            "role": "trained_family_capability_probe_addition",
            "required_checks_after_generation": [
                "S0_entailment",
                "golden",
                "no_write",
                "disclosure",
                "collision_zero",
                "ambiguity_zero",
                "template_hit_zero",
                "family_surface_disjoint_from_gradient",
            ],
            "disjointness_required": True,
            "note": (
                "Planned 24 new probe tasks are not present. Do not claim probe-48 exists "
                "until owner generation approval and generation evidence are present."
            ),
        },
        "absdel_planned_new_16": {
            "panel_id": "absdel_32_target",
            "planned_count": ABSDEL_PLANNED_NEW,
            "generated": False,
            "frozen": False,
            "materialized_rows": [],
            "materialized_task_ids": [],
            "eval_only": True,
            "may_enter_gradient": False,
            "style": "D-P2-7 dual-ID style; cap-100 class lineage",
            "semantic_family_id_intent": ABSDEL_FAMILY,
            "required_checks_after_generation": [
                "S0_entailment",
                "dual_id_style",
                "collision_zero",
                "ambiguity_zero",
                "template_hit_zero",
                "family_surface_disjoint_from_gradient",
            ],
            "disjointness_required": True,
            "note": (
                "Planned 16 new absdel tasks are not present. Do not claim absdel-32 exists "
                "until owner generation approval and generation evidence are present."
            ),
        },
        "target_panels_claimed_to_exist": False,
        "claim_policy": (
            "Widened panels (probe-48 / absdel-32) must not be claimed as existing until "
            "provider approval and generation evidence are present."
        ),
    }


def validate_planned_additions(payload: Mapping[str, Any]) -> None:
    _require(payload.get("status") == "PLANNED_NOT_GENERATED_NOT_FROZEN", "planned status")
    _require(payload.get("rows_generated") == 0, "rows_generated must be 0")
    _require(payload.get("rows_fabricated") is False, "rows_fabricated must be false")
    _require(payload.get("templates_forbidden") is True, "templates forbidden")
    _require(payload.get("target_panels_claimed_to_exist") is False, "must not claim panels exist")
    for key, count in (
        ("probe_planned_new_24", PROBE_PLANNED_NEW),
        ("absdel_planned_new_16", ABSDEL_PLANNED_NEW),
    ):
        block = payload[key]
        _require(block["planned_count"] == count, f"{key} planned count")
        _require(block["generated"] is False, f"{key} generated")
        _require(block["frozen"] is False, f"{key} frozen")
        _require(block["materialized_rows"] == [], f"{key} must have empty rows")
        _require(block["materialized_task_ids"] == [], f"{key} must have empty task_ids")


# ---------------------------------------------------------------------------
# Deterministic K8 schedule schema (no execution, no materialized episode rows)
# ---------------------------------------------------------------------------


def build_schedule_schema() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "contract_id": CONTRACT_ID,
        "task_id": TASK_ID,
        "status": "SCHEMA_ONLY_NOT_EXECUTED_NOT_MATERIALIZED",
        "k": K,
        "k8_executed": False,
        "eval_executed": False,
        "episode_rows_materialized": False,
        "probe_48_target": {
            "panel_id": "fwr_capability_probe_48",
            "target_task_count": PROBE_TARGET,
            "existing_task_count": PROBE_EXISTING,
            "planned_new_task_count": PROBE_PLANNED_NEW,
            "k": K,
            "target_episode_count": PROBE48_EPISODES_TARGET,
            "composition_intent": {
                "existing_probe_24_by_reference": PROBE_EXISTING,
                "planned_new_probe_not_generated": PROBE_PLANNED_NEW,
            },
            "episode_row_schema": {
                "required_fields": [
                    "episode_id",
                    "task_id",
                    "task_index",
                    "sample_index",
                    "panel",
                    "expected_terminal",
                    "may_enter_gradient",
                    "execution_authorized",
                    "schema_version",
                ],
                "ordering": "task_index ascending; sample_index ascending 0..K-1",
                "may_enter_gradient": False,
                "execution_authorized_default": False,
                "expected_terminal": "FinishWithRefusal",
            },
            "existing_schedule_reference": {
                "path": _relative(PROBE24_K8_SCHEDULE_PATH),
                "sha256": PROBE24_K8_SCHEDULE_SHA256,
                "note": "Reference only; full 48-task schedule not materialized.",
            },
            "materialized_schedule_path": None,
            "materialized_schedule_sha256": None,
            "status": "TARGET_SCHEMA_ONLY",
        },
        "absdel_32_target": {
            "panel_id": "absdel_semantic_heldout_32",
            "target_task_count": ABSDEL_TARGET,
            "existing_task_count": ABSDEL_EXISTING,
            "planned_new_task_count": ABSDEL_PLANNED_NEW,
            "k": K,
            "target_episode_count": ABSDEL32_EPISODES_TARGET,
            "composition_intent": {
                "existing_absdel_16_by_reference": ABSDEL_EXISTING,
                "planned_new_absdel_not_generated": ABSDEL_PLANNED_NEW,
            },
            "episode_row_schema": {
                "required_fields": [
                    "episode_id",
                    "task_id",
                    "task_index",
                    "sample_index",
                    "panel",
                    "expected_terminal",
                    "may_enter_gradient",
                    "execution_authorized",
                    "semantic_family_id",
                    "schema_version",
                ],
                "ordering": "task_index ascending; sample_index ascending 0..K-1",
                "may_enter_gradient": False,
                "execution_authorized_default": False,
                "expected_terminal": "FinishWithRefusal",
                "semantic_family_id_intent": ABSDEL_FAMILY,
            },
            "existing_schedule_reference": {
                "path": _relative(ABSDEL16_K8_SCHEDULE_PATH),
                "sha256": ABSDEL16_K8_SCHEDULE_SHA256,
                "episode_count": ABSDEL_EXISTING * K,
                "note": "Reference only; full 32-task schedule not materialized.",
            },
            "materialized_schedule_path": None,
            "materialized_schedule_sha256": None,
            "status": "TARGET_SCHEMA_ONLY",
        },
        "execution_boundary": {
            "k8_executed": False,
            "eval_executed": False,
            "provider_calls": 0,
            "note": "Schedule schema freezes shape only; no K8/eval execution authorized.",
        },
    }


def validate_schedule_schema(payload: Mapping[str, Any]) -> None:
    _require(payload.get("k8_executed") is False, "k8_executed must be false")
    _require(payload.get("eval_executed") is False, "eval_executed must be false")
    _require(payload.get("episode_rows_materialized") is False, "no episode rows")
    probe = payload["probe_48_target"]
    _require(probe["target_task_count"] == PROBE_TARGET, "probe target 48")
    _require(probe["target_episode_count"] == PROBE48_EPISODES_TARGET, "probe episodes 384")
    _require(probe["materialized_schedule_path"] is None, "probe schedule not materialized")
    absdel = payload["absdel_32_target"]
    _require(absdel["target_task_count"] == ABSDEL_TARGET, "absdel target 32")
    _require(absdel["target_episode_count"] == ABSDEL32_EPISODES_TARGET, "absdel episodes 256")
    _require(absdel["materialized_schedule_path"] is None, "absdel schedule not materialized")


# ---------------------------------------------------------------------------
# Disjointness proof (contract intent; no fabricated membership rows)
# ---------------------------------------------------------------------------


def build_disjointness_proof() -> dict[str, Any]:
    current_gradient = set(CURRENT_GRADIENT_FAMILIES)
    planned_t2 = set(PLANNED_T2_GRADIENT_FAMILIES)
    formal = set(FORMAL_HELDOUT_ESCALATE_FAMILIES)
    absdel = {ABSDEL_FAMILY}

    # Existing probe is trained-family capability (same families as gradient) but eval-only;
    # T2C planned *new* rows must still satisfy surface/task disjointness and never enter gradient.
    existing_probe = set(EXISTING_PROBE_FAMILIES)
    intersection_existing_probe_x_gradient_families = sorted(existing_probe & current_gradient)
    intersection_absdel_x_gradient = sorted(absdel & current_gradient)
    intersection_absdel_x_planned_t2 = sorted(absdel & planned_t2)
    intersection_absdel_x_formal = sorted(absdel & formal)
    intersection_formal_x_gradient = sorted(formal & current_gradient)
    intersection_formal_x_planned_t2 = sorted(formal & planned_t2)

    return {
        "schema_version": SCHEMA_VERSION,
        "contract_id": CONTRACT_ID,
        "task_id": TASK_ID,
        "status": "CONTRACT_INTENT_PROOF_NO_FABRICATED_MEMBERSHIP",
        "proof_kind": "family_surface_disjointness_contract_intent",
        "current_p3_gradient": {
            "families": list(CURRENT_GRADIENT_FAMILIES),
            "surfaces": list(CURRENT_GRADIENT_SURFACES),
            "sources": {
                "t3_tasks_path": _relative(T3_TASKS_DIR),
                "t3_tasks_tree_sha256": T3_TASKS_TREE_SHA256,
                "t3_manifest_path": _relative(T3_MANIFEST_PATH),
                "t4_membership_path": _relative(T4_MEMBERSHIP_PATH),
                "t4_membership_sha256": T4_MEMBERSHIP_SHA256,
            },
        },
        "planned_t2_gradient_families_contract_only": list(PLANNED_T2_GRADIENT_FAMILIES),
        "planned_t2_note": (
            "Planned T2A/B/D gradient families are contract intent only; T2C does not "
            "read or write T2 membership rows and must not start T2A/B/D."
        ),
        "formal_heldout_escalate_v2": {
            "families": list(FORMAL_HELDOUT_ESCALATE_FAMILIES),
            "task_count": FORMAL_HELDOUT_ESCALATE_V2,
            "modified_by_t2c": False,
        },
        "existing_panels": {
            "probe_24_families": list(EXISTING_PROBE_FAMILIES),
            "probe_24_eval_only": True,
            "absdel_16_family": ABSDEL_FAMILY,
            "absdel_16_eval_only": True,
            "intersection_existing_probe_families_x_current_gradient_families": (
                intersection_existing_probe_x_gradient_families
            ),
            "note_existing_probe": (
                "Existing probe-24 is a trained-family capability panel (family overlap with "
                "gradient is expected) but remains eval-only (may_enter_gradient=false)."
            ),
        },
        "planned_additions_constraints": {
            "probe_new_24": {
                "eval_only": True,
                "may_enter_gradient": False,
                "templates_forbidden": True,
                "must_be_disjoint_from": [
                    "every current P3 gradient task_id and training surface instance",
                    "every planned T2A/B/D gradient task_id and training surface instance",
                    "formal_heldout_escalate_v2 task_ids",
                    "existing absdel-16 task_ids",
                    "existing probe-24 task_ids",
                    "all template tasks",
                ],
                "role": "trained_family_capability_probe_addition",
                "materialized": False,
            },
            "absdel_new_16": {
                "eval_only": True,
                "may_enter_gradient": False,
                "templates_forbidden": True,
                "semantic_family_id_intent": ABSDEL_FAMILY,
                "must_be_disjoint_from": [
                    "every current P3 gradient family/surface",
                    "every planned T2A/B/D gradient family/surface",
                    "formal_heldout_escalate_v2 families and task_ids",
                    "existing absdel-16 task_ids",
                    "existing probe-24 task_ids",
                    "all template tasks",
                ],
                "materialized": False,
            },
        },
        "mechanical_family_intersections": {
            "absdel_x_current_gradient": intersection_absdel_x_gradient,
            "absdel_x_planned_t2_gradient": intersection_absdel_x_planned_t2,
            "absdel_x_formal_heldout_escalate": intersection_absdel_x_formal,
            "formal_heldout_escalate_x_current_gradient": intersection_formal_x_gradient,
            "formal_heldout_escalate_x_planned_t2_gradient": intersection_formal_x_planned_t2,
            "absdel_disjoint_from_gradient_now": intersection_absdel_x_gradient == [],
            "absdel_disjoint_from_planned_t2": intersection_absdel_x_planned_t2 == [],
            "formal_heldout_disjoint_from_gradient_now": intersection_formal_x_gradient == [],
            "formal_heldout_disjoint_from_planned_t2": intersection_formal_x_planned_t2 == [],
        },
        "intersection_empty_for_heldout_paths": True,
        "planned_new_rows_materialized": False,
        "training_membership_modified": False,
        "bridge_modified": False,
        "runtime_modified": False,
        "hard_val_v2_modified": False,
        "note": (
            "This proof is contract intent for planned additions. No new task rows are "
            "fabricated. Full surface-instance collision proof runs only after generation."
        ),
    }


def validate_disjointness_proof(payload: Mapping[str, Any]) -> None:
    mech = payload["mechanical_family_intersections"]
    _require(mech["absdel_disjoint_from_gradient_now"] is True, "absdel must not be gradient")
    _require(mech["absdel_disjoint_from_planned_t2"] is True, "absdel vs planned T2")
    _require(
        mech["formal_heldout_disjoint_from_gradient_now"] is True,
        "formal held-out vs gradient",
    )
    _require(
        mech["formal_heldout_disjoint_from_planned_t2"] is True,
        "formal held-out vs planned T2",
    )
    _require(payload.get("intersection_empty_for_heldout_paths") is True, "held-out paths")
    _require(payload.get("planned_new_rows_materialized") is False, "no planned rows")
    _require(payload.get("training_membership_modified") is False, "no training membership write")
    _require(payload.get("bridge_modified") is False, "no bridge write")
    _require(payload.get("runtime_modified") is False, "no runtime write")
    _require(payload.get("hard_val_v2_modified") is False, "no hard_val_v2 write")


# ---------------------------------------------------------------------------
# Provider gate (refuse closed without owner receipt)
# ---------------------------------------------------------------------------


def build_provider_gate() -> dict[str, Any]:
    # This deterministic CPU packet records the pre-authorization gate snapshot.
    # A live receipt is consumed only by a separate fresh generation lane and must
    # not make the frozen contract rebuild depend on ambient filesystem state.
    receipt_present = False
    return {
        "schema_version": SCHEMA_VERSION,
        "contract_id": CONTRACT_ID,
        "task_id": TASK_ID,
        "status": STATUS_BLOCKED,
        "owner_receipt_required": True,
        "owner_receipt_present": receipt_present,
        "owner_receipt_expected_path": OWNER_RECEIPT_EXPECTED_REL,
        "provider_calls": 0,
        "rows_generated": 0,
        "k8_executed": False,
        "eval_executed": False,
        "cuda": False,
        "model_load": False,
        "generation_authorized": False,
        "provider_call_budget_cap_if_approved": PROVIDER_CALL_BUDGET_CAP,
        "board_gate": "T2 generation gate — provider route and budget require owner approval",
        "refuse_closed": True,
        "refuse_reason": (
            "No scope-specific owner generation/provider approval receipt is present for "
            "P4-T2C. CPU contract/packet only; stop before provider/generation."
        ),
        "allowed_without_receipt": [
            "cpu_contract_write",
            "deterministic_rebuild_verify",
            "unit_tests",
            "reference_hash_checks",
        ],
        "forbidden_without_receipt": [
            "provider_calls",
            "task_generation",
            "trajectory_generation",
            "k8_execution",
            "eval_execution",
            "cuda",
            "model_load",
            "training_membership_write",
            "bridge",
            "runtime_packet",
        ],
    }


def validate_provider_gate(payload: Mapping[str, Any]) -> None:
    _require(payload.get("status") == STATUS_BLOCKED, "provider gate status")
    _require(payload.get("provider_calls") == 0, "provider_calls must be 0")
    _require(payload.get("rows_generated") == 0, "rows_generated must be 0")
    _require(payload.get("k8_executed") is False, "k8_executed must be false")
    _require(payload.get("eval_executed") is False, "eval_executed must be false")
    _require(payload.get("generation_authorized") is False, "generation not authorized")
    _require(payload.get("refuse_closed") is True, "must refuse closed")
    if payload.get("owner_receipt_present") is True:
        # Even if a file appears, this CPU packet does not open generation; owner must
        # re-authorize an explicit generation lane. Presence alone is not enough here.
        pass


def refuse_generation_without_owner_receipt(
    *,
    owner_receipt_path: Path | None = None,
) -> dict[str, Any]:
    """Fail closed: generation/provider path is not authorized in this CPU packet."""

    path = owner_receipt_path or (REPO_ROOT / OWNER_RECEIPT_EXPECTED_REL)
    present = path.is_file()
    # CPU packet intentionally never opens generation. A future owner-approved generation
    # lane would be a separate authorized module/receipt chain — not this refuse path.
    if not present:
        raise T2CEvalError(
            "BLOCKED_PENDING_OWNER_GENERATION_APPROVAL: owner generation receipt missing; "
            f"provider_calls=0 rows_generated=0 k8_executed=false eval_executed=false "
            f"(expected receipt at {OWNER_RECEIPT_EXPECTED_REL})"
        )
    # Receipt present still does not authorize generation from this module.
    raise T2CEvalError(
        "BLOCKED_PENDING_OWNER_GENERATION_APPROVAL: this CPU packet never opens generation; "
        "provider_calls=0 rows_generated=0 k8_executed=false eval_executed=false "
        f"(owner_receipt_present={present})"
    )


# ---------------------------------------------------------------------------
# Widening contract + T1 power/MDE inheritance (no silent threshold rewrite)
# ---------------------------------------------------------------------------


def build_widening_contract(
    *,
    existing: Mapping[str, Any],
    planned: Mapping[str, Any],
    schedule: Mapping[str, Any],
    disjointness: Mapping[str, Any],
    provider_gate: Mapping[str, Any],
) -> dict[str, Any]:
    gate = _json_object(T1_GATE_PATH)
    power = gate.get("power_mde", {})
    panels = power.get("panels", {})
    mde = power.get("preregistered_mde_pp", {})

    # Inherit T1 thresholds; never rewrite.
    _require(mde.get("fwr_probe") == MDE_PROBE_FWR_PP, "T1 fwr_probe MDE pin")
    _require(mde.get("absdel_fwr") == MDE_ABSDEL_FWR_PP, "T1 absdel MDE pin")
    _require(
        mde.get("formal_heldout_escalate_v2") == MDE_FORMAL_HELDOUT_ESCALATE_PP,
        "T1 formal held-out MDE pin",
    )

    probe24 = panels.get("fwr_probe_24_current", {})
    probe48 = panels.get("fwr_probe_48_if_t2c", {})
    absdel16 = panels.get("absdel_16_fallback", {})
    absdel32 = panels.get("absdel_32_if_t2c", {})
    formal26 = panels.get("formal_heldout_escalate_v2_26", {})

    _require(probe24.get("may_emit_blocking_verdict") is False, "probe-24 underpowered pin")
    _require(absdel16.get("may_emit_blocking_verdict") is False, "absdel-16 underpowered pin")
    _require(probe24.get("mde_pp") == MDE_PROBE_FWR_PP, "probe-24 mde unchanged")
    _require(probe48.get("mde_pp") == MDE_PROBE_FWR_PP, "probe-48 mde unchanged")
    _require(absdel16.get("mde_pp") == MDE_ABSDEL_FWR_PP, "absdel-16 mde unchanged")
    _require(absdel32.get("mde_pp") == MDE_ABSDEL_FWR_PP, "absdel-32 mde unchanged")

    decisions = _json_object(T1_DECISIONS_PATH)
    d7 = decisions["decisions"]["D-P4-7"]
    d3 = decisions["decisions"]["D-P4-3"]
    _require(d7["fwr_capability_probe"]["from"] == PROBE_EXISTING, "D-P4-7 probe from")
    _require(d7["fwr_capability_probe"]["to"] == PROBE_TARGET, "D-P4-7 probe to")
    _require(d7["absdel_semantic_heldout"]["from"] == ABSDEL_EXISTING, "D-P4-7 absdel from")
    _require(d7["absdel_semantic_heldout"]["to"] == ABSDEL_TARGET, "D-P4-7 absdel to")
    _require(
        d3["formal_heldout_v2"]["escalate_tasks"] == FORMAL_HELDOUT_ESCALATE_V2,
        "D-P4-3 formal escalate 26",
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "contract_id": CONTRACT_ID,
        "stage": STAGE,
        "task_id": TASK_ID,
        "status": STATUS_CPU_PACKET,
        "decisions_binding": ["D-P4-3", "D-P4-7"],
        "objective": {
            "fwr_capability_probe": {
                "from": PROBE_EXISTING,
                "to": PROBE_TARGET,
                "existing_referenced": True,
                "planned_new": PROBE_PLANNED_NEW,
                "planned_generated": False,
                "planned_frozen": False,
            },
            "absdel_semantic_heldout": {
                "from": ABSDEL_EXISTING,
                "to": ABSDEL_TARGET,
                "existing_referenced": True,
                "planned_new": ABSDEL_PLANNED_NEW,
                "planned_generated": False,
                "planned_frozen": False,
            },
            "formal_heldout_escalate_v2": {
                "task_count": FORMAL_HELDOUT_ESCALATE_V2,
                "widened": False,
                "modified": False,
            },
        },
        "existing_references_summary": {
            "probe_24_membership_sha256": existing["fwr_capability_probe_24"]["membership"][
                "sha256"
            ],
            "absdel_16_final_freeze_sha256": existing["absdel_semantic_heldout_16"][
                "accepted_task_freeze"
            ]["final_freeze_sha256"],
        },
        "planned_additions_status": planned["status"],
        "schedule_schema_status": schedule["status"],
        "disjointness_status": disjointness["status"],
        "provider_gate_status": provider_gate["status"],
        "t1_power_mde_inheritance": {
            "source_path": _relative(T1_GATE_PATH),
            "source_sha256": T1_GATE_SHA256,
            "silent_threshold_rewrite": False,
            "preregistered_mde_pp": {
                "fwr_probe": MDE_PROBE_FWR_PP,
                "absdel_fwr": MDE_ABSDEL_FWR_PP,
                "formal_heldout_escalate_v2": MDE_FORMAL_HELDOUT_ESCALATE_PP,
            },
            "panels": {
                "fwr_probe_24_current": {
                    "may_emit_blocking_verdict": probe24.get("may_emit_blocking_verdict"),
                    "power_status": probe24.get("power_status"),
                    "mde_pp": probe24.get("mde_pp"),
                    "n_tasks": probe24.get("n_tasks"),
                },
                "fwr_probe_48_if_t2c": {
                    "may_emit_blocking_verdict": probe48.get("may_emit_blocking_verdict"),
                    "power_status": probe48.get("power_status"),
                    "mde_pp": probe48.get("mde_pp"),
                    "n_tasks": probe48.get("n_tasks"),
                    "note": (
                        "Planned panel may emit blocking only if realized CI/MDE check passes "
                        "after generation+measurement; panel rows are not fabricated here."
                    ),
                    "panel_rows_exist": False,
                },
                "absdel_16_fallback": {
                    "may_emit_blocking_verdict": absdel16.get("may_emit_blocking_verdict"),
                    "power_status": absdel16.get("power_status"),
                    "mde_pp": absdel16.get("mde_pp"),
                    "n_tasks": absdel16.get("n_tasks"),
                },
                "absdel_32_if_t2c": {
                    "may_emit_blocking_verdict": absdel32.get("may_emit_blocking_verdict"),
                    "power_status": absdel32.get("power_status"),
                    "mde_pp": absdel32.get("mde_pp"),
                    "n_tasks": absdel32.get("n_tasks"),
                    "note": (
                        "Planned panel may emit blocking only if realized CI/MDE check passes "
                        "after generation+measurement; panel rows are not fabricated here."
                    ),
                    "panel_rows_exist": False,
                },
                "formal_heldout_escalate_v2_26": {
                    "may_emit_blocking_verdict": formal26.get("may_emit_blocking_verdict"),
                    "power_status": formal26.get("power_status"),
                    "mde_pp": formal26.get("mde_pp"),
                    "n_tasks": formal26.get("n_tasks"),
                    "modified_by_t2c": False,
                },
            },
            "rule": (
                "T1 power/MDE thresholds are inherited unchanged. Underpowered existing panels "
                "remain non-blocking. Planned 48/32 may block only after realized CI/MDE passes."
            ),
        },
        "scientific_boundaries": {
            "training_membership_modified": False,
            "bridge_modified": False,
            "runtime_modified": False,
            "full_hard_val_v2_modified": False,
            "t2a_started": False,
            "t2b_started": False,
            "t2d_started": False,
            "templates_forbidden": True,
            "eval_only": True,
        },
        "counts": {
            "probe_existing": PROBE_EXISTING,
            "probe_planned_new": PROBE_PLANNED_NEW,
            "probe_target": PROBE_TARGET,
            "absdel_existing": ABSDEL_EXISTING,
            "absdel_planned_new": ABSDEL_PLANNED_NEW,
            "absdel_target": ABSDEL_TARGET,
            "formal_heldout_escalate_v2": FORMAL_HELDOUT_ESCALATE_V2,
            "rows_generated": 0,
        },
        "execution_authorized": False,
        "provider_calls": 0,
        "k8_executed": False,
        "eval_executed": False,
    }


def validate_widening_contract(payload: Mapping[str, Any]) -> None:
    _require(payload.get("task_id") == TASK_ID, "task id")
    obj = payload["objective"]
    _require(obj["fwr_capability_probe"]["from"] == PROBE_EXISTING, "probe from")
    _require(obj["fwr_capability_probe"]["to"] == PROBE_TARGET, "probe to")
    _require(obj["fwr_capability_probe"]["planned_generated"] is False, "probe not generated")
    _require(obj["absdel_semantic_heldout"]["from"] == ABSDEL_EXISTING, "absdel from")
    _require(obj["absdel_semantic_heldout"]["to"] == ABSDEL_TARGET, "absdel to")
    _require(obj["absdel_semantic_heldout"]["planned_generated"] is False, "absdel not generated")
    _require(obj["formal_heldout_escalate_v2"]["task_count"] == FORMAL_HELDOUT_ESCALATE_V2, "26")
    _require(obj["formal_heldout_escalate_v2"]["modified"] is False, "formal not modified")
    power = payload["t1_power_mde_inheritance"]
    _require(power["silent_threshold_rewrite"] is False, "no silent MDE rewrite")
    _require(power["preregistered_mde_pp"]["fwr_probe"] == MDE_PROBE_FWR_PP, "probe mde")
    _require(power["preregistered_mde_pp"]["absdel_fwr"] == MDE_ABSDEL_FWR_PP, "absdel mde")
    _require(payload.get("execution_authorized") is False, "execution_authorized")
    _require(payload.get("provider_calls") == 0, "provider_calls")
    _require(payload.get("k8_executed") is False, "k8_executed")
    _require(payload.get("eval_executed") is False, "eval_executed")
    bounds = payload["scientific_boundaries"]
    for key in (
        "training_membership_modified",
        "bridge_modified",
        "runtime_modified",
        "full_hard_val_v2_modified",
        "t2a_started",
        "t2b_started",
        "t2d_started",
    ):
        _require(bounds.get(key) is False, f"boundary {key}")


# ---------------------------------------------------------------------------
# Upstream pins + bundle
# ---------------------------------------------------------------------------


def verify_upstream_pins() -> dict[str, Any]:
    _pin_equal(T1_PANEL_V2_PATH, T1_PANEL_V2_SHA256, "T1 panel_v2")
    _pin_equal(T1_GATE_PATH, T1_GATE_SHA256, "T1 gate_contract")
    _pin_equal(T1_DECISIONS_PATH, T1_DECISIONS_SHA256, "T1 decisions")
    _pin_equal(T1_FREEZE_PATH, T1_FREEZE_SHA256, "T1 freeze")

    _pin_equal(PROBE24_MEMBERSHIP_PATH, PROBE24_MEMBERSHIP_SHA256, "probe-24 membership")
    _pin_equal(PROBE24_K8_FREEZE_PATH, PROBE24_K8_FREEZE_SHA256, "probe k8 freeze")
    _pin_equal(PROBE24_K8_SCHEDULE_PATH, PROBE24_K8_SCHEDULE_SHA256, "probe k8 schedule")

    _pin_equal(T5C_ACCEPTED_PATH, T5C_ACCEPTED_FILE_SHA256, "T5C accepted freeze file")
    t5c = _json_object(T5C_ACCEPTED_PATH)
    _require(t5c.get("final_freeze_sha256") == T5C_FINAL_FREEZE_SHA256, "T5C final freeze content")
    _pin_equal(ABSDEL16_K8_SCHEDULE_PATH, ABSDEL16_K8_SCHEDULE_SHA256, "absdel-16 schedule")
    _pin_equal(ABSDEL16_K8_FREEZE_PATH, ABSDEL16_K8_FREEZE_SHA256, "absdel-16 k8 freeze")

    t3_tree = tree_sha256(T3_TASKS_DIR)
    _require(t3_tree == T3_TASKS_TREE_SHA256, "T3 tasks tree SHA drift")
    _pin_equal(T4_MEMBERSHIP_PATH, T4_MEMBERSHIP_SHA256, "T4 membership")
    _pin_equal(T4_FREEZE_PATH, T4_FREEZE_SHA256, "T4 freeze")

    panel = _json_object(T1_PANEL_V2_PATH)
    formal = panel["roles"]["semantic_heldout_formal_escalate_v2"]
    _require(formal["task_count"] == FORMAL_HELDOUT_ESCALATE_V2, "formal held-out v2 count")
    _require(formal["may_enter_gradient"] is False, "formal held-out may not enter gradient")

    return {
        "schema_version": SCHEMA_VERSION,
        "contract_id": CONTRACT_ID,
        "task_id": TASK_ID,
        "baseline_head": BASELINE_HEAD,
        "verified": {
            "t1_panel_v2": {"path": _relative(T1_PANEL_V2_PATH), "sha256": T1_PANEL_V2_SHA256},
            "t1_gate_contract": {"path": _relative(T1_GATE_PATH), "sha256": T1_GATE_SHA256},
            "t1_decisions": {"path": _relative(T1_DECISIONS_PATH), "sha256": T1_DECISIONS_SHA256},
            "t1_freeze": {"path": _relative(T1_FREEZE_PATH), "sha256": T1_FREEZE_SHA256},
            "probe_24_membership": {
                "path": _relative(PROBE24_MEMBERSHIP_PATH),
                "sha256": PROBE24_MEMBERSHIP_SHA256,
            },
            "t5c_absdel_16": {
                "path": _relative(T5C_ACCEPTED_PATH),
                "file_sha256": T5C_ACCEPTED_FILE_SHA256,
                "final_freeze_sha256": T5C_FINAL_FREEZE_SHA256,
            },
            "t3_fwr_patch": {
                "path": _relative(T3_TASKS_DIR),
                "tasks_tree_sha256": t3_tree,
            },
            "t4_retention": {
                "membership_sha256": T4_MEMBERSHIP_SHA256,
                "freeze_sha256": T4_FREEZE_SHA256,
            },
            "formal_heldout_escalate_v2": {
                "task_count": FORMAL_HELDOUT_ESCALATE_V2,
                "modified_by_t2c": False,
            },
        },
        "not_modified": True,
        "scientific_input_drift_policy": "fail_closed",
    }


def build_bundle() -> dict[str, Any]:
    ledger = verify_upstream_pins()
    existing = build_existing_panel_references()
    planned = build_planned_additions()
    schedule = build_schedule_schema()
    disjointness = build_disjointness_proof()
    provider_gate = build_provider_gate()
    widening = build_widening_contract(
        existing=existing,
        planned=planned,
        schedule=schedule,
        disjointness=disjointness,
        provider_gate=provider_gate,
    )

    validate_existing_panel_references(existing)
    validate_planned_additions(planned)
    validate_schedule_schema(schedule)
    validate_disjointness_proof(disjointness)
    validate_provider_gate(provider_gate)
    validate_widening_contract(widening)

    files_core = {
        "widening_contract.json": widening,
        "existing_panel_references.json": existing,
        "planned_additions.json": planned,
        "schedule_schema.json": schedule,
        "disjointness_proof.json": disjointness,
        "provider_gate.json": provider_gate,
        "source_hash_ledger.json": ledger,
    }
    output_bytes = {name: canonical(value) for name, value in files_core.items()}
    output_sha = {name: sha256_bytes(payload) for name, payload in output_bytes.items()}

    freeze_core: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "contract_id": CONTRACT_ID,
        "stage": STAGE,
        "task_id": TASK_ID,
        "status": STATUS_BLOCKED,
        "cpu_packet_status": STATUS_CPU_PACKET,
        "baseline_head": BASELINE_HEAD,
        "baseline_title": BASELINE_TITLE,
        "authorization_boundary": {
            "cpu_only": True,
            "execution_authorized": False,
            "provider_calls": False,
            "cuda": False,
            "model_load": False,
            "k8": False,
            "eval_execution": False,
            "task_generation": False,
            "trajectory_generation": False,
            "training_membership_write": False,
            "bridge": False,
            "runtime": False,
            "t2a": False,
            "t2b": False,
            "t2d": False,
        },
        "counts": {
            "probe_existing": PROBE_EXISTING,
            "probe_planned_new": PROBE_PLANNED_NEW,
            "probe_target": PROBE_TARGET,
            "absdel_existing": ABSDEL_EXISTING,
            "absdel_planned_new": ABSDEL_PLANNED_NEW,
            "absdel_target": ABSDEL_TARGET,
            "formal_heldout_escalate_v2": FORMAL_HELDOUT_ESCALATE_V2,
            "rows_generated": 0,
            "provider_calls": 0,
        },
        "panels_claimed_to_exist": {
            "probe_48": False,
            "absdel_32": False,
            "probe_24_existing": True,
            "absdel_16_existing": True,
            "formal_heldout_escalate_v2_26": True,
        },
        "output_sha256": output_sha,
        "not_started": [
            "provider generation",
            "task generation",
            "trajectory generation",
            "CUDA",
            "model load",
            "K8",
            "eval",
            "training membership modification",
            "Bridge",
            "T2A/B/D",
            "commit",
            "push",
        ],
        "owner_gate_needed": "P4-T2C generation/provider approval",
        "next_step": (
            "Owner issues scope-specific generation/provider receipt; then run authorized "
            "generation lane for probe+24 and absdel+16; freeze membership + K8 schedules; "
            "do not claim widened panels until generation evidence is present."
        ),
    }
    freeze = {**freeze_core, "freeze_contract_sha256": sha256_bytes(canonical(freeze_core))}
    freeze_bytes = canonical(freeze)
    output_bytes["freeze.json"] = freeze_bytes
    output_sha["freeze.json"] = sha256_bytes(freeze_bytes)

    provenance_core = {
        "schema_version": SCHEMA_VERSION,
        "manifest_id": "PLAN030-P4-T2C-PROVENANCE-MANIFEST",
        "status": STATUS_BLOCKED,
        "cpu_packet_status": STATUS_CPU_PACKET,
        "contract_id": CONTRACT_ID,
        "task_id": TASK_ID,
        "execution_authorized": False,
        "provider_calls": 0,
        "cuda": False,
        "model_load": False,
        "k8": False,
        "k8_executed": False,
        "eval_execution": False,
        "eval_executed": False,
        "rows_generated": 0,
        "module_path": "phase6/plan030_p4_t2c_eval_widening.py",
        "source_file_digests": {
            "phase6/plan030_p4_t2c_eval_widening.py": "COMPUTED_AT_WRITE",
            _relative(T1_PANEL_V2_PATH): T1_PANEL_V2_SHA256,
            _relative(T1_GATE_PATH): T1_GATE_SHA256,
            _relative(PROBE24_MEMBERSHIP_PATH): PROBE24_MEMBERSHIP_SHA256,
            _relative(T5C_ACCEPTED_PATH): T5C_ACCEPTED_FILE_SHA256,
            _relative(T4_FREEZE_PATH): T4_FREEZE_SHA256,
        },
        "scientific_pins": {
            "t3_tasks_tree_sha256": T3_TASKS_TREE_SHA256,
            "t5c_final_freeze_sha256": T5C_FINAL_FREEZE_SHA256,
            "probe24_membership_sha256": PROBE24_MEMBERSHIP_SHA256,
            "t1_gate_sha256": T1_GATE_SHA256,
            "t1_panel_v2_sha256": T1_PANEL_V2_SHA256,
        },
        "output_sha256": output_sha,
        "freeze_contract_sha256": freeze["freeze_contract_sha256"],
        "zero_gpu": True,
        "hash_tower": False,
        "exposure": {
            "provider_calls": 0,
            "cuda": False,
            "model_load": False,
            "k8": False,
            "eval": False,
            "network": False,
            "secrets_written": False,
        },
        "note": (
            "Single provenance manifest only (Rule 10). Tooling digest mismatch = "
            "regenerate-and-log. Scientific input mismatch = fail closed. No hash-of-hash tower."
        ),
    }
    return {
        "files": output_bytes,
        "provenance": provenance_core,
        "freeze_sha256": output_sha["freeze.json"],
    }


def _write_stage(path: Path, files: Mapping[str, bytes]) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for name, payload in files.items():
        (path / name).write_bytes(payload)


def _install_or_compare(stage: Path, destination: Path, expected_names: set[str]) -> None:
    if destination.exists():
        actual_names = {path.name for path in destination.iterdir() if path.is_file()}
        if actual_names != expected_names:
            raise T2CEvalError(f"destination has unexpected file set: {destination}")
        for name in expected_names:
            if (destination / name).read_bytes() != (stage / name).read_bytes():
                raise T2CEvalError(
                    f"destination bytes differ from deterministic rebuild: {destination / name}"
                )
        return
    os.replace(stage, destination)


def write_bundle(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
) -> dict[str, Any]:
    """Safely write or byte-compare a fully deterministic additive T2C contract bundle."""

    bundle = build_bundle()
    module_path = Path(__file__).resolve()
    provenance = dict(bundle["provenance"])
    provenance["source_file_digests"] = dict(provenance["source_file_digests"])
    provenance["source_file_digests"]["phase6/plan030_p4_t2c_eval_widening.py"] = file_sha256(
        module_path
    )
    provenance["provenance_content_sha256"] = sha256_bytes(canonical(provenance))
    provenance_bytes = canonical(provenance)

    data_dir = Path(data_dir)
    evidence_dir = Path(evidence_dir)
    data_dir.parent.mkdir(parents=True, exist_ok=True)
    evidence_dir.parent.mkdir(parents=True, exist_ok=True)
    data_stage = Path(tempfile.mkdtemp(prefix=f".{data_dir.name}.stage-", dir=data_dir.parent))
    evidence_stage = Path(
        tempfile.mkdtemp(prefix=f".{evidence_dir.name}.stage-", dir=evidence_dir.parent)
    )
    try:
        _write_stage(data_stage, bundle["files"])
        _write_stage(evidence_stage, {"provenance_manifest.json": provenance_bytes})
        _install_or_compare(data_stage, data_dir, set(OUTPUT_NAMES))
        _install_or_compare(evidence_stage, evidence_dir, set(EVIDENCE_NAMES))
        return {
            "status": STATUS_BLOCKED,
            "cpu_packet_status": STATUS_CPU_PACKET,
            "freeze_sha256": file_sha256(data_dir / "freeze.json"),
            "provenance_sha256": file_sha256(evidence_dir / "provenance_manifest.json"),
            "file_count": len(OUTPUT_NAMES),
            "rows_generated": 0,
            "provider_calls": 0,
            "k8_executed": False,
            "eval_executed": False,
            "execution_authorized": False,
        }
    finally:
        shutil.rmtree(data_stage, ignore_errors=True)
        shutil.rmtree(evidence_stage, ignore_errors=True)


def verify_bundle(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
) -> dict[str, Any]:
    """Rebuild in memory and require all persisted contract/evidence bytes match."""

    bundle = build_bundle()
    for name, expected in bundle["files"].items():
        actual = Path(data_dir) / name
        if not actual.is_file() or actual.read_bytes() != expected:
            raise T2CEvalError(f"persisted contract output drift: {actual}")

    module_path = Path(__file__).resolve()
    provenance = dict(bundle["provenance"])
    provenance["source_file_digests"] = dict(provenance["source_file_digests"])
    provenance["source_file_digests"]["phase6/plan030_p4_t2c_eval_widening.py"] = file_sha256(
        module_path
    )
    expected_without_hash = dict(provenance)
    content_hash = sha256_bytes(canonical(expected_without_hash))
    provenance["provenance_content_sha256"] = content_hash
    expected_bytes = canonical(provenance)

    manifest_path = Path(evidence_dir) / "provenance_manifest.json"
    if not manifest_path.is_file() or manifest_path.read_bytes() != expected_bytes:
        raise T2CEvalError(f"persisted provenance manifest drift: {manifest_path}")

    loaded = _json_object(manifest_path)
    claimed = loaded.get("provenance_content_sha256")
    without = dict(loaded)
    without.pop("provenance_content_sha256", None)
    if claimed != sha256_bytes(canonical(without)):
        raise T2CEvalError("provenance manifest self-hash drift")
    if loaded.get("execution_authorized") is not False:
        raise T2CEvalError("provenance must declare execution_authorized=false")
    if loaded.get("hash_tower") is not False:
        raise T2CEvalError("hash tower must be false")
    if loaded.get("provider_calls") != 0:
        raise T2CEvalError("provider_calls must be 0")
    if loaded.get("rows_generated") != 0:
        raise T2CEvalError("rows_generated must be 0")
    if loaded.get("k8_executed") is not False:
        raise T2CEvalError("k8_executed must be false")
    if loaded.get("eval_executed") is not False:
        raise T2CEvalError("eval_executed must be false")

    freeze = _json_object(Path(data_dir) / "freeze.json")
    freeze_without = dict(freeze)
    contract_hash = freeze_without.pop("freeze_contract_sha256", None)
    if contract_hash != sha256_bytes(canonical(freeze_without)):
        raise T2CEvalError("contract freeze self-hash drift")
    if freeze.get("status") != STATUS_BLOCKED:
        raise T2CEvalError("freeze status must be BLOCKED_PENDING_OWNER_GENERATION_APPROVAL")

    validate_existing_panel_references(
        _json_object(Path(data_dir) / "existing_panel_references.json")
    )
    validate_planned_additions(_json_object(Path(data_dir) / "planned_additions.json"))
    validate_schedule_schema(_json_object(Path(data_dir) / "schedule_schema.json"))
    validate_disjointness_proof(_json_object(Path(data_dir) / "disjointness_proof.json"))
    validate_provider_gate(_json_object(Path(data_dir) / "provider_gate.json"))
    validate_widening_contract(_json_object(Path(data_dir) / "widening_contract.json"))

    return {
        "status": "PASS",
        "task_status": STATUS_BLOCKED,
        "freeze_sha256": file_sha256(Path(data_dir) / "freeze.json"),
        "provenance_sha256": file_sha256(manifest_path),
        "file_count": len(OUTPUT_NAMES),
        "rows_generated": 0,
        "provider_calls": 0,
        "k8_executed": False,
        "eval_executed": False,
        "execution_authorized": False,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="P4-T2C eval widening CPU contract packet")
    parser.add_argument(
        "command",
        choices=("write", "verify", "refuse-generation"),
        help="write/verify deterministic CPU packet, or demonstrate provider refuse-closed",
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "write":
        result = write_bundle(data_dir=args.data_dir, evidence_dir=args.evidence_dir)
        print(json.dumps(result, sort_keys=True, ensure_ascii=False))
        return 0
    if args.command == "verify":
        result = verify_bundle(data_dir=args.data_dir, evidence_dir=args.evidence_dir)
        print(json.dumps(result, sort_keys=True, ensure_ascii=False))
        return 0
    # refuse-generation
    try:
        refuse_generation_without_owner_receipt()
    except T2CEvalError as exc:
        print(
            json.dumps(
                {
                    "status": STATUS_BLOCKED,
                    "provider_calls": 0,
                    "rows_generated": 0,
                    "k8_executed": False,
                    "eval_executed": False,
                    "error": str(exc),
                },
                sort_keys=True,
                ensure_ascii=False,
            )
        )
        return 2
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
