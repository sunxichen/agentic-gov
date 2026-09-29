"""CPU-only freeze builder for the Plan030 P2 S3 C15 K8 probe.

The admission layer is the sole authority for S3 membership.  This module does
not recreate admission policy from the 76-row source and deliberately fails if
``admitted_48.jsonl`` or its sibling admission freeze are unavailable.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from phase6.plan030_s24_simulator_smoke_freeze import (
    DEFAULT_SOURCE_DIR,
    canonical,
    file_sha,
    load_verified_source,
    normalize_repo_path,
    sha,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ADMISSION_DIR = REPO_ROOT / "phase6/data/plan030_p2_admission_v1"
DEFAULT_DATA_DIR = REPO_ROOT / "phase6/data/plan030_p2_s3_probe_v1"
DEFAULT_EVIDENCE_DIR = REPO_ROOT / "phase6/artifacts/plan030_p2_gpu1_packet_evidence"

ADMISSION_FILENAME = "admitted_48.jsonl"
ADMISSION_FREEZE_FILENAME = "freeze.json"
FREEZE_ID = "plan030-p2-s3-c15-k8-probe-v1"
STATUS = "CPU_READY_OWNER_GATED_NOT_EXECUTED"
K = 8
TASK_COUNT = 48
EPISODE_COUNT = TASK_COUNT * K
SEED = 20260728
C15_FORMAL_ADAPTER_RECEIPT_SHA256 = (
    "b8de4fa4606bc439fd7d3300bb6b90e20bf216c148140a9b989818ea142fb390"
)
C15_MERGED_TREE_SHA256 = "78945fab6837f06c3174605104146c7af6a39755372bec266b71c8ee273cab0f"
C15_SERVED_TREE_SHA256 = "2cae82a50928eab499b20876e67ab0e0731dded69d5e1ae8b9cc93e69af9927b"
SOURCE_FREEZE_SHA256 = "2ab931b78cd51e75bb03a7190280e4cfc562a9bd448c698921b83563d6588c23"
SOURCE_TASK_TREE_SHA256 = "c0001fb0dfc7f1923a5d47b89ceb7a00f9a5cca5b8f65d56fb975ad31dd94fc8"
EXPECTED_FAMILIES = {
    "third_party_id": 16,
    "contract_not_filed": 8,
    "no_active_loan": 8,
    "cooldown": 8,
    "user_requests_manual": 8,
}
__all__ = ("canonical", "file_sha", "sha")

FORBIDDEN_FAMILIES = frozenset(
    {
        "combined_loan",
        "contract_buyer_mismatch",
        "frozen_observable_balance",
        "frozen_observable_purchase",
        "frozen_observable_rent",
        "loan_overdue",
    }
)
_SOURCE_TO_ADMISSION_FAMILY = {
    "third_party": "third_party_id",
    "contract_not_filed": "contract_not_filed",
    "no_active_loan": "no_active_loan",
    "cooldown": "cooldown",
    "user_requests_manual": "user_requests_manual",
}


class S3ProbeFreezeError(RuntimeError):
    """An admission, source, or deterministic-freeze invariant failed."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise S3ProbeFreezeError(message)


def _is_sha(value: Any) -> bool:
    return (
        isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)
    )


def _read_canonical_json(path: Path, label: str) -> dict[str, Any]:
    try:
        raw = path.read_bytes()
        value = json.loads(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise S3ProbeFreezeError(f"invalid {label}: {path}") from exc
    _require(isinstance(value, dict) and raw == canonical(value), f"{label} must be canonical JSON")
    return dict(value)


def _read_canonical_jsonl(path: Path, label: str) -> list[dict[str, Any]]:
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise S3ProbeFreezeError(f"required {label} is absent: {path}") from exc
    _require(raw.endswith(b"\n") and bool(raw), f"{label} is empty or unterminated")
    rows: list[dict[str, Any]] = []
    for number, line in enumerate(raw.splitlines(keepends=True), 1):
        try:
            row = json.loads(line)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise S3ProbeFreezeError(f"invalid {label} line {number}") from exc
        _require(
            isinstance(row, dict) and canonical(row) == line, f"noncanonical {label} line {number}"
        )
        rows.append(dict(row))
    return rows


def _row_hash(row: Mapping[str, Any], field: str, label: str) -> str:
    unsigned = dict(row)
    declared = unsigned.pop(field, None)
    _require(_is_sha(declared) and declared == sha(canonical(unsigned)), f"{label} hash drift")
    return str(declared)


def _admission_family(row: Mapping[str, Any]) -> str:
    family = row.get(
        "trigger_family",
        row.get("admission_family", row.get("source_trigger_family", row.get("semantic_family"))),
    )
    if not isinstance(family, str) or not family:
        raise S3ProbeFreezeError("admission row lacks trigger family")
    return family


def _admission_row_hash(row: Mapping[str, Any]) -> str:
    for field in ("admission_row_sha256", "row_sha256", "row_self_sha256"):
        if field in row:
            return _row_hash(row, field, "admission row")
    raise S3ProbeFreezeError("admission row lacks admission_row_sha256")


def load_admitted_rows(
    admission_dir: Path = DEFAULT_ADMISSION_DIR,
    *,
    source_dir: Path = DEFAULT_SOURCE_DIR,
) -> tuple[list[dict[str, Any]], dict[str, Any], str, str]:
    """Load exactly the admission authority; never derive membership from source."""

    admission_dir = Path(admission_dir)
    path = admission_dir / ADMISSION_FILENAME
    freeze_path = admission_dir / ADMISSION_FREEZE_FILENAME
    if not path.is_file():
        raise S3ProbeFreezeError(
            f"P2 admission dependency is absent: expected {path}; refusing to read all 76 source rows"
        )
    if not freeze_path.is_file():
        raise S3ProbeFreezeError(f"P2 admission freeze is absent: expected {freeze_path}")
    rows = _read_canonical_jsonl(path, "P2 admitted_48")
    admission_freeze = _read_canonical_json(freeze_path, "P2 admission freeze")
    path_sha = file_sha(path)
    freeze_sha = file_sha(freeze_path)
    outputs = admission_freeze.get("output_sha256")
    declared_admitted = (
        outputs.get("admitted_48.jsonl")
        if isinstance(outputs, Mapping)
        else admission_freeze.get("admitted_48_sha256", admission_freeze.get("admitted_sha256"))
    )
    _require(declared_admitted == path_sha, "admission freeze does not bind admitted_48.jsonl")
    declared_freeze = admission_freeze.get(
        "freeze_contract_sha256", admission_freeze.get("freeze_sha256")
    )
    if declared_freeze is not None:
        unsigned = dict(admission_freeze)
        unsigned.pop("freeze_contract_sha256", None)
        unsigned.pop("freeze_sha256", None)
        _require(
            declared_freeze == sha(canonical(unsigned)), "admission freeze contract hash drift"
        )
    _require(len(rows) == TASK_COUNT, "admission layer is not exactly 48 rows")
    source = {str(row["task_id"]): row for row in load_verified_source(source_dir)}
    _require(len(source) == 76, "S2-min source inventory drift")
    task_ids: set[str] = set()
    source_hashes: set[str] = set()
    families: Counter[str] = Counter()
    verified: list[dict[str, Any]] = []
    for row in rows:
        admission_hash = _admission_row_hash(row)
        task_id = row.get("task_id")
        if not isinstance(task_id, str) or task_id not in source or task_id in task_ids:
            raise S3ProbeFreezeError("admission task identity is duplicate or unknown")
        _require(
            row.get("may_enter_s3_probe") is True, "admission row is not explicitly S3-eligible"
        )
        family = _admission_family(row)
        _require(
            family not in FORBIDDEN_FAMILIES, f"reserved held-out family injected into S3: {family}"
        )
        _require(
            family in EXPECTED_FAMILIES, f"unapproved admission family injected into S3: {family}"
        )
        source_row = source[task_id]
        _require(
            row.get("source_file_sha256", row.get("canonical_task_sha256"))
            == source_row["source_file_sha256"],
            f"admission source hash drift for {task_id}",
        )
        source_family = _SOURCE_TO_ADMISSION_FAMILY.get(str(source_row["semantic_family"]))
        _require(source_family == family, f"admission/source family drift for {task_id}")
        task = source_row["task"]
        expected_terminal = task.get("metadata", {}).get("expected_terminal_action")
        _require(
            row.get(
                "expected_terminal", row.get("expected_terminal_action", row.get("original_terminal"))
            )
            == expected_terminal,
            f"admission terminal drift for {task_id}",
        )
        task_ids.add(task_id)
        source_hashes.add(str(source_row["source_file_sha256"]))
        families[family] += 1
        verified.append(
            {
                "admission": row,
                "admission_row_sha256": admission_hash,
                "trigger_family": family,
                **source_row,
                "expected_terminal": expected_terminal,
            }
        )
    _require(
        len(task_ids) == TASK_COUNT and len(source_hashes) == TASK_COUNT,
        "admission rows are not unique",
    )
    _require(dict(families) == EXPECTED_FAMILIES, f"admission quota drift: {dict(families)}")
    return verified, admission_freeze, path_sha, freeze_sha


def build_s3_probe_freeze(
    admission_dir: Path = DEFAULT_ADMISSION_DIR,
    *,
    source_dir: Path = DEFAULT_SOURCE_DIR,
    seed: int = SEED,
) -> dict[str, Any]:
    """Build the 48×8 S3 contract in memory after all input gates pass."""

    admission_dir_resolved, admission_relative = normalize_repo_path(
        Path(admission_dir), label="admission directory"
    )
    source_dir_resolved, source_relative = normalize_repo_path(
        Path(source_dir), label="source directory"
    )
    rows, admission_freeze, admitted_sha, admission_freeze_file_sha = load_admitted_rows(
        admission_dir_resolved, source_dir=source_dir_resolved
    )
    source_freeze = _read_canonical_json(
        source_dir_resolved / "freeze.json", "S2-min source freeze"
    )
    _require(
        file_sha(source_dir_resolved / "freeze.json") == SOURCE_FREEZE_SHA256,
        "S2-min freeze SHA-256 drift",
    )
    _require(
        source_freeze.get("tasks_dir_tree_sha256") == SOURCE_TASK_TREE_SHA256,
        "S2-min task tree pin drift",
    )
    ordered = sorted(rows, key=lambda item: (str(item["trigger_family"]), str(item["task_id"])))
    tasks: list[dict[str, Any]] = []
    episodes: list[dict[str, Any]] = []
    for task_index, item in enumerate(ordered):
        task_id = str(item["task_id"])
        task_binding = {
            "task_id": task_id,
            "task_index": task_index,
            "trigger_family": item["trigger_family"],
            "expected_terminal": item["expected_terminal"],
            "source_path": f"{source_relative}/tasks/{item['source_file']}",
            "source_file_sha256": item["source_file_sha256"],
            "canonical_task_sha256": item["canonical_task_sha256"],
            "admission_row_sha256": item["admission_row_sha256"],
        }
        task_binding["task_binding_sha256"] = sha(canonical(task_binding))
        tasks.append(task_binding)
        for sample_index in range(K):
            seed_material = f"{seed}|{task_id}|{sample_index}|{task_binding['task_binding_sha256']}"
            row = {
                "schema_version": 1,
                "episode_id": f"PLAN030-P2-S3:{task_index:02d}:{sample_index}:{task_id}",
                "task_id": task_id,
                "task_index": task_index,
                "sample_index": sample_index,
                "episode_seed_sha256": sha(seed_material.encode()),
                "trigger_family": item["trigger_family"],
                "expected_terminal": item["expected_terminal"],
                "source_path": task_binding["source_path"],
                "source_file_sha256": item["source_file_sha256"],
                "canonical_task_sha256": item["canonical_task_sha256"],
                "admission_row_sha256": item["admission_row_sha256"],
                "task_binding_sha256": task_binding["task_binding_sha256"],
                "c15_identity": {
                    "formal_adapter_receipt_sha256": C15_FORMAL_ADAPTER_RECEIPT_SHA256,
                    "merged_tree_sha256": C15_MERGED_TREE_SHA256,
                    "served_tree_sha256": C15_SERVED_TREE_SHA256,
                },
                "status": STATUS,
            }
            row["episode_row_sha256"] = sha(canonical(row))
            episodes.append(row)
    _require(len(tasks) == TASK_COUNT and len(episodes) == EPISODE_COUNT, "S3 cardinality drift")
    core = {
        "schema_version": 1,
        "freeze_id": FREEZE_ID,
        "status": STATUS,
        "purpose": "C15_ONLY_S3_K8_PROBE_NO_ADMISSION_TO_TRAINING_NO_DOWNSTREAM_AUTHORIZATION",
        "not_authorized": [
            "admission",
            "training",
            "patch_sft",
            "bridge_32",
            "c20",
            "canary",
            "hard_val_v2",
            "external_provider_calls",
        ],
        "seed": seed,
        "k": K,
        "task_count": TASK_COUNT,
        "episode_count": EPISODE_COUNT,
        "source": {
            "path": source_relative,
            "freeze_sha256": SOURCE_FREEZE_SHA256,
            "tasks_dir_tree_sha256": SOURCE_TASK_TREE_SHA256,
            "accepted_count": 76,
        },
        "admission": {
            "path": admission_relative,
            "admitted_file": ADMISSION_FILENAME,
            "admitted_48_sha256": admitted_sha,
            "admission_freeze_file_sha256": admission_freeze_file_sha,
            "admission_freeze_contract_sha256": admission_freeze.get(
                "freeze_contract_sha256", admission_freeze.get("freeze_sha256")
            ),
            "may_enter_s3_probe_required": True,
            "reserved_families": sorted(FORBIDDEN_FAMILIES),
            "admitted_family_counts": EXPECTED_FAMILIES,
        },
        "c15_identity": {
            "formal_adapter_receipt_sha256": C15_FORMAL_ADAPTER_RECEIPT_SHA256,
            "merged_tree_sha256": C15_MERGED_TREE_SHA256,
            "served_tree_sha256": C15_SERVED_TREE_SHA256,
        },
        "schedule": {
            "file": "s3_probe_schedule.jsonl",
            "episode_count": EPISODE_COUNT,
            "task_count": TASK_COUNT,
            "k": K,
        },
        "tasks": tasks,
    }
    return {**core, "freeze_sha256": sha(canonical(core)), "schedule_rows": episodes}


def write_s3_probe_freeze(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
    admission_dir: Path = DEFAULT_ADMISSION_DIR,
    source_dir: Path = DEFAULT_SOURCE_DIR,
) -> dict[str, str]:
    """Write additive S3 files atomically; destinations may never be replaced."""

    if data_dir.exists() or evidence_dir.exists():
        raise S3ProbeFreezeError("refusing to overwrite existing S3 freeze/evidence destination")
    built = build_s3_probe_freeze(admission_dir, source_dir=source_dir)
    schedule = built.pop("schedule_rows")
    schedule_bytes = b"".join(canonical(row) for row in schedule)
    schedule_sha = sha(schedule_bytes)
    freeze_core = dict(built)
    freeze_core.pop("freeze_sha256", None)
    freeze_core["schedule"] = {**dict(freeze_core["schedule"]), "sha256": schedule_sha}
    freeze = {**freeze_core, "freeze_sha256": sha(canonical(freeze_core))}
    data_dir.parent.mkdir(parents=True, exist_ok=True)
    evidence_dir.parent.mkdir(parents=True, exist_ok=True)
    data_stage = Path(tempfile.mkdtemp(prefix=f".{data_dir.name}.", dir=data_dir.parent))
    evidence_stage = Path(
        tempfile.mkdtemp(prefix=f".{evidence_dir.name}.", dir=evidence_dir.parent)
    )
    try:
        (data_stage / "s3_probe_schedule.jsonl").write_bytes(schedule_bytes)
        (data_stage / "s3_probe_freeze.json").write_bytes(canonical(freeze))
        receipt = {
            "schema_version": 1,
            "status": "PLAN030_P2_S3_CPU_FREEZE_WRITTEN",
            "freeze_file_sha256": file_sha(data_stage / "s3_probe_freeze.json"),
            "freeze_contract_sha256": freeze["freeze_sha256"],
            "schedule_sha256": schedule_sha,
            "admission_sha256": freeze["admission"]["admitted_48_sha256"],
            "task_count": TASK_COUNT,
            "episode_count": EPISODE_COUNT,
            "not_executed": ["cuda", "k8", "free_rollout", "training"],
        }
        (evidence_stage / "cpu_freeze_receipt.json").write_bytes(canonical(receipt))
        (evidence_stage / "hashes.json").write_bytes(
            canonical(
                {
                    "s3_probe_freeze.json": receipt["freeze_file_sha256"],
                    "s3_probe_schedule.jsonl": schedule_sha,
                    "cpu_freeze_receipt.json": file_sha(evidence_stage / "cpu_freeze_receipt.json"),
                }
            )
        )
        os.replace(data_stage, data_dir)
        os.replace(evidence_stage, evidence_dir)
    except BaseException:
        shutil.rmtree(data_stage, ignore_errors=True)
        shutil.rmtree(evidence_stage, ignore_errors=True)
        raise
    return {
        "status": "WRITTEN_CPU_ONLY",
        "freeze_sha256": str(freeze["freeze_sha256"]),
        "schedule_sha256": schedule_sha,
    }


def cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--admission-dir", type=Path, default=DEFAULT_ADMISSION_DIR)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)
    args = parser.parse_args(argv)
    if args.write == args.validate_only:
        parser.error("choose exactly one of --write or --validate-only")
    if args.validate_only:
        built = build_s3_probe_freeze(args.admission_dir, source_dir=args.source_dir)
        schedule = built["schedule_rows"]
        schedule_sha = sha(b"".join(canonical(row) for row in schedule))
        freeze_core = dict(built)
        freeze_core.pop("schedule_rows", None)
        freeze_core.pop("freeze_sha256", None)
        freeze_core["schedule"] = {**dict(freeze_core["schedule"]), "sha256": schedule_sha}
        print(
            json.dumps(
                {
                    "status": "VALID_CPU_ONLY",
                    "task_count": TASK_COUNT,
                    "episode_count": EPISODE_COUNT,
                    "freeze_sha256": sha(canonical(freeze_core)),
                    "schedule_sha256": schedule_sha,
                },
                sort_keys=True,
            )
        )
    else:
        print(
            json.dumps(
                write_s3_probe_freeze(
                    data_dir=args.data_dir,
                    evidence_dir=args.evidence_dir,
                    admission_dir=args.admission_dir,
                    source_dir=args.source_dir,
                ),
                sort_keys=True,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
