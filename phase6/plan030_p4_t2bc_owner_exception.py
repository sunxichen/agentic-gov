"""Plan 030 P4-T2B/T2C additive owner admission exception.

This module does not make the original provider receipts compliant. It preserves the
recorded cap violations and binds an explicit owner exception to the already-published
fresh final rows. It never imports or calls a provider.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

REPO_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_VERSION = 1
DECISION_ID = "PLAN030-P4-T2BC-ADMISSION-EXCEPTION-20260803"
DECISION_RECORDED_AT_UTC = "2026-08-03T08:45:00Z"
OWNER_SELECTION = "豁免并接纳现有行（推荐）"

EXCEPTION_DIR = REPO_ROOT / "phase6/artifacts/plan030_p4_t2bc_owner_exception_evidence"
EXCEPTION_PATH = EXCEPTION_DIR / "owner_admission_exception.json"

T2B_EVIDENCE = REPO_ROOT / "phase6/artifacts/plan030_p4_t2b_generation_evidence"
T2B_DATA = REPO_ROOT / "phase6/data/plan030_p4_t2b_generated_v1"
T2B_OVERRIDE_PATH = T2B_EVIDENCE / "admission_override_by_owner_exception.json"
T2B_ROWS_OVERRIDE_PATH = T2B_EVIDENCE / "accepted_rows_admission_override.jsonl"

T2C_EVIDENCE = REPO_ROOT / "phase6/artifacts/plan030_p4_t2c_generation_evidence"
T2C_DATA = REPO_ROOT / "phase6/data/plan030_p4_t2c_generated_v1"
T2C_AUDIT = T2C_EVIDENCE / "cross_run_accounting_audit_v1"
T2C_OVERRIDE_PATH = T2C_EVIDENCE / "panel_admission_override_by_owner_exception.json"

T2B_RECEIPT_SHA256 = "bb7cb59045614b9e4638e85f808f9d6608777645e8bbf40efa726e8abdab012f"
T2C_RECEIPT_SHA256 = "96333662b5aa02ce57d9500edbc216258482cfd7898e0fdebaf6a7165630a037"


class P4OwnerExceptionError(RuntimeError):
    """Raised when owner-exception evidence is missing or inconsistent."""


def canonical(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode(
        "utf-8"
    )


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise P4OwnerExceptionError(message)


def _relative(path: Path) -> str:
    return path.relative_to(REPO_ROOT).as_posix()


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    _require(isinstance(value, dict), f"expected JSON object: {_relative(path)}")
    return cast(dict[str, Any], value)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            _require(isinstance(row, dict), f"expected JSONL object: {_relative(path)}")
            rows.append(cast(dict[str, Any], row))
    return rows


def _pin(path: Path) -> dict[str, Any]:
    return {"path": _relative(path), "sha256": file_sha256(path)}


def build_owner_exception() -> dict[str, Any]:
    """Build the exact additive owner exception from preserved evidence."""

    t2b_accounting_path = T2B_EVIDENCE / "cross_run_provider_accounting.json"
    t2b_admission_path = T2B_EVIDENCE / "admission_decision.json"
    t2b_rows_path = T2B_DATA / "accepted_rows.jsonl"
    t2b_review_path = T2B_EVIDENCE / "independent_review.json"
    t2c_accounting_path = T2C_AUDIT / "cross_run_accounting_audit.json"
    t2c_quarantine_path = T2C_AUDIT / "final_rows_quarantine_overlay.json"
    t2c_probe_path = T2C_DATA / "accepted_probe_24.jsonl"
    t2c_absdel_path = T2C_DATA / "accepted_absdel_16.jsonl"
    t2c_review_path = T2C_EVIDENCE / "independent_review.json"

    required = (
        t2b_accounting_path,
        t2b_admission_path,
        t2b_rows_path,
        t2b_review_path,
        t2c_accounting_path,
        t2c_quarantine_path,
        t2c_probe_path,
        t2c_absdel_path,
        t2c_review_path,
    )
    for path in required:
        _require(path.is_file(), f"missing source evidence: {_relative(path)}")

    t2b_accounting = _load_json(t2b_accounting_path)
    t2b_admission = _load_json(t2b_admission_path)
    t2c_accounting = _load_json(t2c_accounting_path)
    t2c_quarantine = _load_json(t2c_quarantine_path)

    _require(t2b_accounting.get("total_provider_calls") == 29, "T2B total drift")
    _require(t2b_accounting.get("slot_02_cumulative_provider_calls") == 4, "T2B slot drift")
    _require(t2b_admission.get("admitted_to_train") is False, "T2B original decision drift")
    _require(t2c_accounting.get("cumulative_totals", {}).get("provider_calls_preferred") == 79, "T2C preferred total drift")
    _require(t2c_accounting.get("cumulative_totals", {}).get("provider_calls_upper_bound") == 155, "T2C upper total drift")
    _require(t2c_quarantine.get("cumulative_outer_attempts_for_violators", {}).get("P4T2C-PROBE-016") == 8, "T2C attempt drift")
    _require(t2c_quarantine.get("admissible_for_formal_panel_use") is False, "T2C original decision drift")

    return {
        "schema_version": SCHEMA_VERSION,
        "document_type": "ORCHESTRATOR_RECORDED_OWNER_P4_T2BC_ADMISSION_EXCEPTION",
        "decision_id": DECISION_ID,
        "decision_recorded_at_utc": DECISION_RECORDED_AT_UTC,
        "decision_recorded_by": "orchestrator",
        "owner_authentication": "interactive_ask_user_selection",
        "owner_selection": OWNER_SELECTION,
        "status": "AUTHORIZED_ADMISSION_OF_EXISTING_FINAL_ROWS_BY_TRANSPARENT_EXCEPTION",
        "scientific_interpretation": {
            "original_receipts_remain_noncompliant": True,
            "original_cap_violations_preserved": True,
            "exception_is_not_a_rewrite_of_original_receipts": True,
            "content_validation_failures": 0,
            "reason_for_exception": "Attempt/call ceilings are operational governance limits, not observed content-quality failures.",
        },
        "t2b": {
            "task_id": "P4-T2B",
            "original_receipt_sha256": T2B_RECEIPT_SHA256,
            "published_run_id": "P4T2B-FRESH-20260803T075117Z-ca47cbdde9",
            "admit_existing_final_rows": True,
            "admitted_row_count": 24,
            "admitted_to_train": True,
            "waivers": {
                "max_attempts_per_request_3": True,
                "known_total_provider_calls": 29,
                "known_violating_slot": "p4t2b_slot_02",
                "known_violating_slot_calls": 4,
            },
            "source_pins": {
                "cross_run_accounting": _pin(t2b_accounting_path),
                "original_admission_decision": _pin(t2b_admission_path),
                "accepted_rows": _pin(t2b_rows_path),
                "independent_review": _pin(t2b_review_path),
            },
        },
        "t2c": {
            "task_id": "P4-T2C",
            "original_receipt_sha256": T2C_RECEIPT_SHA256,
            "published_run_id": "p4t2c-fresh-20260803T075720Z-3051001afb",
            "admit_existing_final_rows": True,
            "admitted_row_count": 40,
            "admissible_for_formal_panel_use": True,
            "may_enter_gradient": False,
            "waivers": {
                "max_attempts_per_target_3": True,
                "provider_call_budget_cap_120_and_accounting_uncertainty": True,
                "provider_calls_preferred": 79,
                "provider_calls_upper_bound": 155,
                "known_violating_target": "P4T2C-PROBE-016",
                "known_violating_target_outer_attempts": 8,
            },
            "source_pins": {
                "cross_run_accounting_audit": _pin(t2c_accounting_path),
                "original_quarantine_overlay": _pin(t2c_quarantine_path),
                "accepted_probe_24": _pin(t2c_probe_path),
                "accepted_absdel_16": _pin(t2c_absdel_path),
                "independent_review": _pin(t2c_review_path),
            },
        },
        "boundaries": {
            "provider_calls_newly_authorized": 0,
            "deepseek_v4_pro_authorized": False,
            "cuda_authorized": False,
            "model_load_authorized": False,
            "k8_authorized": False,
            "eval_execution_authorized": False,
            "training_execution_authorized": False,
            "incident_era_outputs_admitted": False,
            "incident_era_provider_accounting": "UNKNOWN_HISTORICAL_ONLY",
            "intermediate_failed_run_rows_admitted": False,
            "scope": "existing published post-recovery T2B and T2C final rows only",
        },
    }


def build_t2b_override(exception_sha256: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows = _load_jsonl(T2B_DATA / "accepted_rows.jsonl")
    _require(len(rows) == 24, "T2B accepted-row count drift")
    override_rows = [
        {
            "schema_version": SCHEMA_VERSION,
            "task_id": row["task_id"],
            "slot_id": row["slot_id"],
            "request_id": row.get("request_id"),
            "source_row_hash": row["source_row_hash"],
            "admission_status": "ADMITTED_BY_OWNER_EXCEPTION",
            "admitted_to_train": True,
            "owner_exception_sha256": exception_sha256,
        }
        for row in rows
    ]
    decision = {
        "schema_version": SCHEMA_VERSION,
        "document_type": "P4_T2B_ADMISSION_OVERRIDE_BY_OWNER_EXCEPTION",
        "task_id": "P4-T2B",
        "decision_id": DECISION_ID,
        "status": "ADMITTED_BY_OWNER_EXCEPTION",
        "admitted_row_count": 24,
        "admitted_to_train": True,
        "original_violation_preserved": True,
        "original_admission_decision_superseded_for_admission_only": True,
        "accepted_rows": _pin(T2B_DATA / "accepted_rows.jsonl"),
        "owner_exception": {"path": _relative(EXCEPTION_PATH), "sha256": exception_sha256},
        "provider_calls_newly_authorized": 0,
    }
    return decision, override_rows


def build_t2c_override(exception_sha256: str) -> dict[str, Any]:
    probe = _load_jsonl(T2C_DATA / "accepted_probe_24.jsonl")
    absdel = _load_jsonl(T2C_DATA / "accepted_absdel_16.jsonl")
    _require(len(probe) == 24 and len(absdel) == 16, "T2C accepted-row count drift")
    return {
        "schema_version": SCHEMA_VERSION,
        "document_type": "P4_T2C_PANEL_ADMISSION_OVERRIDE_BY_OWNER_EXCEPTION",
        "task_id": "P4-T2C",
        "decision_id": DECISION_ID,
        "status": "ADMITTED_FOR_FORMAL_PANEL_USE_BY_OWNER_EXCEPTION",
        "admitted_row_count": 40,
        "admissible_for_formal_panel_use": True,
        "may_enter_gradient": False,
        "original_violation_preserved": True,
        "original_quarantine_superseded_for_panel_admission_only": True,
        "accepted_probe_24": _pin(T2C_DATA / "accepted_probe_24.jsonl"),
        "accepted_absdel_16": _pin(T2C_DATA / "accepted_absdel_16.jsonl"),
        "owner_exception": {"path": _relative(EXCEPTION_PATH), "sha256": exception_sha256},
        "provider_calls_newly_authorized": 0,
        "k8_executed": False,
        "eval_executed": False,
    }


def write_exception_bundle() -> dict[str, Any]:
    exception = build_owner_exception()
    EXCEPTION_DIR.mkdir(parents=True, exist_ok=True)
    EXCEPTION_PATH.write_bytes(canonical(exception))
    exception_sha = file_sha256(EXCEPTION_PATH)

    t2b_decision, t2b_rows = build_t2b_override(exception_sha)
    T2B_OVERRIDE_PATH.write_bytes(canonical(t2b_decision))
    T2B_ROWS_OVERRIDE_PATH.write_bytes(b"".join(canonical(row) for row in t2b_rows))
    T2C_OVERRIDE_PATH.write_bytes(canonical(build_t2c_override(exception_sha)))
    return verify_exception_bundle()


def verify_exception_bundle() -> dict[str, Any]:
    _require(EXCEPTION_PATH.is_file(), "owner exception missing")
    expected_exception = build_owner_exception()
    actual_exception = _load_json(EXCEPTION_PATH)
    _require(actual_exception == expected_exception, "owner exception content drift")
    exception_sha = file_sha256(EXCEPTION_PATH)

    expected_t2b, expected_rows = build_t2b_override(exception_sha)
    _require(_load_json(T2B_OVERRIDE_PATH) == expected_t2b, "T2B override drift")
    _require(_load_jsonl(T2B_ROWS_OVERRIDE_PATH) == expected_rows, "T2B row override drift")
    _require(_load_json(T2C_OVERRIDE_PATH) == build_t2c_override(exception_sha), "T2C override drift")

    return {
        "status": "PASS_OWNER_EXCEPTION_BUNDLE",
        "decision_id": DECISION_ID,
        "owner_exception_sha256": exception_sha,
        "t2b_admitted_rows": 24,
        "t2c_admitted_rows": 40,
        "t2c_may_enter_gradient": False,
        "new_provider_calls_authorized": 0,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("write", "verify"))
    args = parser.parse_args(list(argv) if argv is not None else None)
    result = write_exception_bundle() if args.command == "write" else verify_exception_bundle()
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
