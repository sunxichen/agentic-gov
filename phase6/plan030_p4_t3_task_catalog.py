"""P4-T3 eval task catalog: resolve every scheduled task_id from frozen sources.

Covers probe48 (existing s2min + T2C additions), absdel32 (T5C + T2C), hardval176,
and surface12. Fail closed if any schedule task lacks exact source/binding.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from phase6.plan030_p4_t3_packet import (
    ABSDEL_TASKS,
    DEFAULT_DATA_DIR,
    EXECUTABLE_SCHEDULE_KEYS,
    FORMAL_HELDOUT_ESCALATE_V2_TASKS,
    HARDVAL_TASKS,
    PROBE_TASKS,
    PROGRAM_ID,
    REPO_ROOT,
    SOURCE_PINS,
    SURFACE_TASKS,
    P4T3Error,
    canonical,
    file_sha256,
    read_jsonl,
    require,
    sha256_bytes,
)

SCHEMA_VERSION = 1
# Exact unique eval task catalog: probe48 + hardval176 + absdel32 + surface12 = 268 (not 296).
UNIQUE_EVAL_TASKS = PROBE_TASKS + HARDVAL_TASKS + ABSDEL_TASKS + SURFACE_TASKS  # 268
assert UNIQUE_EVAL_TASKS == 268

S2MIN_TASKS_DIR = REPO_ROOT / "phase6/data/sr6_s2min_rare_action_v1/tasks"
T2C_PROBE_TASKS_DIR = REPO_ROOT / "phase6/data/plan030_p4_t2c_generated_v1/tasks/probe"
T2C_ABSDEL_TASKS_DIR = REPO_ROOT / "phase6/data/plan030_p4_t2c_generated_v1/tasks/absdel"
T5C_TASKS_DIR = REPO_ROOT / "phase6/data/plan030_p3_t5_corrective_v1/finalized_dual_id_100_v1/tasks"
HARD_VAL_SOURCE = REPO_ROOT / "phase6/data/hard_val_v1/hard_val_tasks_v1.jsonl"
T2C_ACCEPTED_PROBE = REPO_ROOT / SOURCE_PINS["t2c_accepted_probe_24"][0]
T2C_ACCEPTED_ABSDEL = REPO_ROOT / SOURCE_PINS["t2c_accepted_absdel_16"][0]

# Fields the proven live runtime requires before heavy open (opening + identity).
_REQUIRED_TASK_FIELDS = ("task_id", "opening_message", "task_type")


def _load_json_task(path: Path) -> dict[str, Any]:
    require(path.is_file() and not path.is_symlink(), f"task file missing: {path}")
    payload = json.loads(path.read_bytes())
    require(isinstance(payload, dict), f"task payload not object: {path}")
    assert isinstance(payload, dict)
    return payload


def validate_task_payload_for_runtime(tid: str, payload: Mapping[str, Any]) -> None:
    """Fail closed before heavy open: task_id matches key + opening/runtime fields."""
    require(isinstance(payload, Mapping), f"payload not mapping: {tid}")
    payload_tid = str(payload.get("task_id") or "")
    require(payload_tid == tid, f"task_id mismatch: key={tid} payload={payload_tid}")
    for field in _REQUIRED_TASK_FIELDS:
        require(field in payload, f"task {tid} missing required field {field}")
    opening = payload.get("opening_message")
    require(
        isinstance(opening, str) and bool(opening.strip()),
        f"task {tid} opening_message empty",
    )
    # Environment-like fields accepted by proven runtime (any of these may supply state).
    has_env_surface = any(
        payload.get(k) is not None
        for k in ("db_init_state", "sandbox_overrides", "policy_params", "hidden_truth")
    )
    require(has_env_surface, f"task {tid} missing environment/state surface fields")


def load_hardval_index() -> dict[str, dict[str, Any]]:
    require(HARD_VAL_SOURCE.is_file(), f"hard_val source missing: {HARD_VAL_SOURCE}")
    index: dict[str, dict[str, Any]] = {}
    for line in HARD_VAL_SOURCE.read_bytes().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        require(isinstance(row, dict), "hard_val row")
        tid = str(row["task_id"])
        require(tid not in index, f"duplicate hardval {tid}")
        index[tid] = row
    return index


def load_t5c_index() -> dict[str, dict[str, Any]]:
    require(T5C_TASKS_DIR.is_dir(), f"T5C tasks missing: {T5C_TASKS_DIR}")
    index: dict[str, dict[str, Any]] = {}
    for path in sorted(T5C_TASKS_DIR.glob("*.json")):
        if path.is_symlink() or not path.is_file():
            continue
        payload = _load_json_task(path)
        tid = str(payload.get("task_id") or path.stem)
        index[tid] = payload
    return index


def load_s2min_index() -> dict[str, dict[str, Any]]:
    require(S2MIN_TASKS_DIR.is_dir(), f"s2min tasks missing: {S2MIN_TASKS_DIR}")
    index: dict[str, dict[str, Any]] = {}
    for path in sorted(S2MIN_TASKS_DIR.glob("*.json")):
        if path.is_symlink() or not path.is_file():
            continue
        payload = _load_json_task(path)
        tid = str(payload.get("task_id") or path.stem)
        index[tid] = payload
    return index


def load_t2c_probe_index() -> dict[str, dict[str, Any]]:
    accepted = read_jsonl(T2C_ACCEPTED_PROBE)
    require(len(accepted) == 24, "T2C probe accepted 24")
    index: dict[str, dict[str, Any]] = {}
    for row in accepted:
        tid = str(row["task_id"])
        path = T2C_PROBE_TASKS_DIR / f"{tid}.json"
        payload = _load_json_task(path)
        # Prefer file payload; bind membership sha when present.
        expected = row.get("task_sha256")
        if isinstance(expected, str) and len(expected) == 64:
            actual = file_sha256(path)
            require(actual == expected, f"T2C probe task sha drift: {tid}")
        index[tid] = payload
    return index


def load_t2c_absdel_index() -> dict[str, dict[str, Any]]:
    accepted = read_jsonl(T2C_ACCEPTED_ABSDEL)
    require(len(accepted) == 16, "T2C absdel accepted 16")
    index: dict[str, dict[str, Any]] = {}
    for row in accepted:
        tid = str(row["task_id"])
        path = T2C_ABSDEL_TASKS_DIR / f"{tid}.json"
        payload = _load_json_task(path)
        expected = row.get("task_sha256")
        if isinstance(expected, str) and len(expected) == 64:
            actual = file_sha256(path)
            require(actual == expected, f"T2C absdel task sha drift: {tid}")
        index[tid] = payload
    return index


def build_probe48_reuse_invalidation(*, data_dir: Path = DEFAULT_DATA_DIR) -> dict[str, Any]:
    """Machine-readable proof that P4 probe-48 membership invalidates P3 C15 probe reuse."""
    data_dir = Path(data_dir)
    schedule = read_jsonl(data_dir / "schedules/c15_probe48_k8_schedule.jsonl")
    task_ids = sorted({str(r["task_id"]) for r in schedule})
    require(len(task_ids) == 48, "probe48 unique tasks")
    existing = [t for t in task_ids if t.startswith("sr6s2min_")]
    new_t2c = [t for t in task_ids if t.startswith("p4t2c_probe_")]
    require(len(existing) == 24 and len(new_t2c) == 24, "probe48 composition 24+24")
    schedule_sha = file_sha256(data_dir / "schedules/c15_probe48_k8_schedule.jsonl")
    proof = {
        "schema_version": SCHEMA_VERSION,
        "document_type": "P4_T3_PROBE48_REUSE_INVALIDATION",
        "program": PROGRAM_ID,
        "status": "C15_PROBE_RERUN_REQUIRED",
        "reason": (
            "P4 probe membership/schedule widened to 48 (existing 24 + T2C 24). "
            "P3-era corrected-probe C15 REUSE is invalid for this membership."
        ),
        "task_count": 48,
        "existing_s2min_count": 24,
        "t2c_addition_count": 24,
        "task_ids": task_ids,
        "existing_task_ids": existing,
        "t2c_task_ids": new_t2c,
        "c15_probe48_schedule_sha256": schedule_sha,
        "p3_c15_probe_reuse_authorized": False,
        "c15_probe_rerun_intentional": True,
        "execution_authorized": False,
    }
    proof["invalidation_sha256"] = sha256_bytes(
        canonical({k: v for k, v in proof.items() if k != "invalidation_sha256"})
    )
    return proof


def build_task_catalog_for_schedules(
    schedules: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, dict[str, Any]]:
    """Load only tasks referenced by frozen P4-T3 executable schedules."""
    hardval = load_hardval_index()
    t5c = load_t5c_index()
    s2min = load_s2min_index()
    t2c_probe = load_t2c_probe_index()
    t2c_absdel = load_t2c_absdel_index()

    catalog: dict[str, dict[str, Any]] = {}
    missing: list[str] = []
    for key, rows in schedules.items():
        require(key in EXECUTABLE_SCHEDULE_KEYS, f"unknown schedule key: {key}")
        for row in rows:
            tid = str(row["task_id"])
            if tid in catalog:
                continue
            panel = str(row.get("panel"))
            payload: dict[str, Any] | None = None
            if panel == "fwr_capability_probe_48":
                if tid in t2c_probe:
                    payload = t2c_probe[tid]
                elif tid in s2min:
                    payload = s2min[tid]
            elif panel == "absdel_semantic_heldout_32":
                if tid in t2c_absdel:
                    payload = t2c_absdel[tid]
                elif tid in t5c:
                    payload = t5c[tid]
            elif panel == "hard_val_v1_prime":
                payload = hardval.get(tid)
            elif panel == "surface_diagnostic_12":
                payload = t5c.get(tid)
            else:
                raise P4T3Error(f"unhandled panel: {panel}")
            if payload is None:
                missing.append(f"{panel}:{tid}")
            else:
                validate_task_payload_for_runtime(tid, payload)
                catalog[tid] = payload
    require(not missing, f"schedule tasks missing sources: {missing[:10]}")
    require(len(catalog) == UNIQUE_EVAL_TASKS, f"catalog size must be {UNIQUE_EVAL_TASKS}, got {len(catalog)}")
    return catalog


def assert_catalog_covers_schedules(
    schedules: Mapping[str, Sequence[Mapping[str, Any]]],
    catalog: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    scheduled_ids = sorted({str(r["task_id"]) for rows in schedules.values() for r in rows})
    missing = [tid for tid in scheduled_ids if tid not in catalog]
    require(not missing, f"catalog incomplete: {missing[:10]}")
    require(len(scheduled_ids) == UNIQUE_EVAL_TASKS, f"unique tasks must be {UNIQUE_EVAL_TASKS} not 296")
    require(len(catalog) == UNIQUE_EVAL_TASKS, f"catalog size must be {UNIQUE_EVAL_TASKS}")
    require(len(scheduled_ids) != 296, "stale 296 unique-task figure is forbidden")
    # Payload key identity + runtime fields before heavy open.
    for tid in scheduled_ids:
        validate_task_payload_for_runtime(tid, catalog[tid])
    # P4 additions must be present.
    p4_probe = [t for t in scheduled_ids if t.startswith("p4t2c_probe_")]
    p4_abs = [t for t in scheduled_ids if t.startswith("p4t2c_absdel_")]
    require(len(p4_probe) == 24, "must include 24 P4-T2C probe tasks")
    require(len(p4_abs) == 16, "must include 16 P4-T2C absdel tasks")
    return {
        "status": "PASS_CATALOG_COVERS_SCHEDULES",
        "scheduled_unique_tasks": len(scheduled_ids),
        "catalog_size": len(catalog),
        "unique_eval_tasks": UNIQUE_EVAL_TASKS,
        "p4_t2c_probe_tasks": 24,
        "p4_t2c_absdel_tasks": 16,
        "probe_tasks": PROBE_TASKS,
        "hardval_tasks_present": HARDVAL_TASKS,
        "absdel_tasks": ABSDEL_TASKS,
        "surface_tasks": SURFACE_TASKS,
        "formal_heldout_tasks": FORMAL_HELDOUT_ESCALATE_V2_TASKS,
        "stale_296_absent": True,
    }
