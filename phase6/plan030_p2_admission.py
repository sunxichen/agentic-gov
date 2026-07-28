"""Deterministic, additive Plan 030 P2 admission layer (CPU-only).

This module classifies the frozen S2-min 76-row source layer without changing it.
It is deliberately a narrow admission contract: eligibility flags are not GPU or
training authorization, and held-out hard_val_v1_prime remains eval-only.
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

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_DIR = REPO_ROOT / "phase6/data/sr6_s2min_rare_action_v1"
DEFAULT_HARD_VAL_FREEZE = REPO_ROOT / "phase6/data/plan030_hard_val_v1_prime/freeze_manifest.json"
DEFAULT_DATA_DIR = REPO_ROOT / "phase6/data/plan030_p2_admission_v1"
DEFAULT_EVIDENCE_DIR = REPO_ROOT / "phase6/artifacts/plan030_p2_admission_evidence"

SCHEMA_VERSION = 1
ADMISSION_ID = "plan030_p2_admission_v1"
DISPOSITION_REASON = "D-P2-1"
SOURCE_FREEZE_SHA256 = "2ab931b78cd51e75bb03a7190280e4cfc562a9bd448c698921b83563d6588c23"
SOURCE_TASK_TREE_SHA256 = "c0001fb0dfc7f1923a5d47b89ceb7a00f9a5cca5b8f65d56fb975ad31dd94fc8"
SOURCE_SPLIT_PROOF_SHA256 = "9b7f6823cd5f896e20f03ba6a705a46f52347ce75686e622d736319b0f829230"
SOURCE_MANIFEST_SHA256 = "7f6788b03de69f3070651ef40940dcd683d3cbf68dcdf219636df0037ccc1bc7"
HARD_VAL_PANEL_SHA256 = "166c605a45f653b182e1502690c34b33fb28d8b66185afb352224211b7565539"

ADMITTED_COUNTS = {
    "third_party_id": 16,
    "contract_not_filed": 8,
    "no_active_loan": 8,
    "cooldown": 8,
    "user_requests_manual": 8,
}
RESERVED_COUNTS = {
    "combined_loan": 4,
    "contract_buyer_mismatch": 8,
    "frozen_observable_balance": 4,
    "frozen_observable_purchase": 4,
    "frozen_observable_rent": 4,
    "loan_overdue": 4,
}
HELD_OUT_FAMILIES = (
    "combined_loan",
    "contract_buyer_mismatch",
    "frozen_observable",
    "loan_overdue",
)
DIMENSION_TO_FAMILY = {
    "natural_third_party_proxy": "third_party_id",
    "contract_not_filed": "contract_not_filed",
    "contract_buyer_mismatch": "contract_buyer_mismatch",
    "eligibility_cooldown": "cooldown",
    "no_active_loan": "no_active_loan",
    "combined_loan": "combined_loan",
    "loan_overdue": "loan_overdue",
    "frozen_observable_balance": "frozen_observable_balance",
    "frozen_observable_rent": "frozen_observable_rent",
    "frozen_observable_purchase": "frozen_observable_purchase",
    "user_requests_manual": "user_requests_manual",
}
OUTPUT_NAMES = (
    "admission_manifest.jsonl",
    "admitted_48.jsonl",
    "reserved_28.jsonl",
    "freeze.json",
    "source_hash_ledger.json",
)


class P2AdmissionError(RuntimeError):
    """A frozen identity or P2 admission invariant failed closed."""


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
        raise P2AdmissionError(f"required file missing: {path}")
    return sha256_bytes(path.read_bytes())


def tree_sha256(root: Path) -> str:
    """Match the frozen S2-min tree algorithm: ``path:sha`` joined by LF."""

    if not root.is_dir():
        raise P2AdmissionError(f"required tree missing: {root}")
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
        raise P2AdmissionError(f"invalid JSON object: {path}") from exc
    if not isinstance(value, dict):
        raise P2AdmissionError(f"JSON object required: {path}")
    return value


def _relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError as exc:
        raise P2AdmissionError(f"path outside repository root: {path}") from exc


def _task_dimension(task: Mapping[str, Any]) -> str:
    metadata = task.get("metadata")
    hints = metadata.get("synthesis_hints") if isinstance(metadata, Mapping) else None
    if not isinstance(hints, list):
        raise P2AdmissionError(f"task {task.get('task_id')!r} missing synthesis_hints")
    dimensions = [
        hint.split(":", 1)[1]
        for hint in hints
        if isinstance(hint, str) and hint.startswith("synthesis_dimension:")
    ]
    if len(dimensions) != 1:
        raise P2AdmissionError(f"task {task.get('task_id')!r} has ambiguous synthesis dimension")
    return dimensions[0]


def _task_terminal(task: Mapping[str, Any]) -> str:
    metadata = task.get("metadata")
    terminal = metadata.get("expected_terminal_action") if isinstance(metadata, Mapping) else None
    if not isinstance(terminal, str) or not terminal:
        raise P2AdmissionError(f"task {task.get('task_id')!r} missing expected terminal")
    return terminal


def _row_self_hash(row: Mapping[str, Any]) -> str:
    payload = dict(row)
    payload.pop("row_self_sha256", None)
    return sha256_bytes(canonical(payload))


def _canonical_jsonl(rows: Sequence[Mapping[str, Any]]) -> bytes:
    return b"".join(canonical(dict(row)) for row in rows)


def _source_row_hash(row: Mapping[str, Any]) -> str:
    return sha256_bytes(canonical(dict(row)))


def verify_source(
    source_dir: Path = DEFAULT_SOURCE_DIR,
    hard_val_freeze: Path = DEFAULT_HARD_VAL_FREEZE,
) -> list[dict[str, Any]]:
    """Verify every immutable input and return independently bound source rows."""

    source_dir = Path(source_dir)
    source_rel = _relative(source_dir)
    freeze_path = source_dir / "freeze.json"
    split_path = source_dir / "split_proof.json"
    manifest_path = source_dir / "generation_manifest.json"
    tasks_dir = source_dir / "tasks"
    if file_sha256(freeze_path) != SOURCE_FREEZE_SHA256:
        raise P2AdmissionError("frozen source freeze.json SHA-256 drift")
    if file_sha256(split_path) != SOURCE_SPLIT_PROOF_SHA256:
        raise P2AdmissionError("frozen source split_proof.json SHA-256 drift")
    if file_sha256(manifest_path) != SOURCE_MANIFEST_SHA256:
        raise P2AdmissionError("frozen source generation_manifest.json SHA-256 drift")
    if tree_sha256(tasks_dir) != SOURCE_TASK_TREE_SHA256:
        raise P2AdmissionError("frozen source task tree SHA-256 drift")

    freeze = _json_object(freeze_path)
    if freeze.get("manifest_sha256") != SOURCE_MANIFEST_SHA256:
        raise P2AdmissionError("source freeze manifest pin drift")
    if freeze.get("tasks_dir_tree_sha256") != SOURCE_TASK_TREE_SHA256:
        raise P2AdmissionError("source freeze task tree pin drift")
    ledger = freeze.get("task_sha256_ledger")
    if not isinstance(ledger, Mapping) or len(ledger) != 76:
        raise P2AdmissionError("source freeze task hash ledger must contain exactly 76 rows")

    manifest = _json_object(manifest_path)
    manifest_rows = manifest.get("rows")
    if not isinstance(manifest_rows, list) or len(manifest_rows) != 76:
        raise P2AdmissionError("source generation manifest must contain exactly 76 rows")
    manifest_by_id: dict[str, Mapping[str, Any]] = {}
    for row in manifest_rows:
        if not isinstance(row, Mapping):
            raise P2AdmissionError("non-object source manifest row")
        task_id = row.get("task_id")
        if not isinstance(task_id, str) or not task_id or task_id in manifest_by_id:
            raise P2AdmissionError("source manifest has missing or duplicate task_id")
        manifest_by_id[task_id] = row

    hard_val = _json_object(hard_val_freeze)
    if hard_val.get("panel_176_skeleton_sha256") != HARD_VAL_PANEL_SHA256:
        raise P2AdmissionError("hard_val_v1_prime panel SHA-256 drift")
    held_out = hard_val.get("family_bucket_counts", {}).get("held_out")
    if not isinstance(held_out, Mapping) or set(held_out) != set(HELD_OUT_FAMILIES):
        raise P2AdmissionError("hard_val_v1_prime held-out family collision proof drift")

    paths = sorted(tasks_dir.glob("*.json"))
    if len(paths) != 76:
        raise P2AdmissionError("source tasks directory must contain exactly 76 JSON files")
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for path in paths:
        task = _json_object(path)
        task_id = task.get("task_id")
        if not isinstance(task_id, str) or not task_id or task_id in seen_ids:
            raise P2AdmissionError("source tasks have a missing or duplicate task_id")
        if path.name != f"{task_id}.json":
            raise P2AdmissionError(f"source task filename/id mismatch: {path.name}")
        source_sha = file_sha256(path)
        manifest_row = manifest_by_id.get(task_id)
        if manifest_row is None:
            raise P2AdmissionError(f"source task missing source manifest row: {task_id}")
        if ledger.get(task_id) != source_sha or manifest_row.get("task_sha256") != source_sha:
            raise P2AdmissionError(f"source task hash ledger drift: {task_id}")
        if sha256_bytes(canonical(task)) != source_sha:
            raise P2AdmissionError(f"source task noncanonical bytes or hash drift: {task_id}")
        dimension = _task_dimension(task)
        family = DIMENSION_TO_FAMILY.get(dimension)
        if family is None:
            raise P2AdmissionError(f"unknown source family dimension {dimension!r}: {task_id}")
        if manifest_row.get("trigger_family") != family:
            raise P2AdmissionError(f"source manifest family drift: {task_id}")
        terminal = _task_terminal(task)
        if manifest_row.get("expected_terminal_action") != terminal:
            raise P2AdmissionError(f"source manifest terminal drift: {task_id}")
        source_path = f"{source_rel}/tasks/{path.name}"
        rows.append(
            {
                "task_id": task_id,
                "source_relative_path": source_path,
                "source_file_sha256": source_sha,
                "source_manifest_row_sha256": _source_row_hash(manifest_row),
                "original_terminal": terminal,
                "source_trigger_family": family,
                "source_synthesis_dimension": dimension,
            }
        )
        seen_ids.add(task_id)
    if set(ledger) != seen_ids or set(manifest_by_id) != seen_ids:
        raise P2AdmissionError("source task files, freeze ledger, and manifest rows differ")
    return sorted(rows, key=lambda row: str(row["task_id"]))


def build_admission_rows(source_rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Apply D-P2-1 exactly; no caller-provided disposition is accepted."""

    if len(source_rows) != 76:
        raise P2AdmissionError("admission requires exactly 76 verified source rows")
    rows: list[dict[str, Any]] = []
    for source in sorted(source_rows, key=lambda row: str(row["task_id"])):
        family = source.get("source_trigger_family")
        if not isinstance(family, str):
            raise P2AdmissionError("source row missing trigger family")
        if family in ADMITTED_COUNTS:
            disposition = "admitted"
            allowed = True
        elif family in RESERVED_COUNTS:
            disposition = "eval_reserved"
            allowed = False
        else:
            raise P2AdmissionError(f"unknown or unauthorized trigger family: {family!r}")
        row: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "task_id": source["task_id"],
            "source_relative_path": source["source_relative_path"],
            "source_file_sha256": source["source_file_sha256"],
            "source_manifest_row_sha256": source["source_manifest_row_sha256"],
            "original_terminal": source["original_terminal"],
            "source_trigger_family": family,
            "source_synthesis_dimension": source["source_synthesis_dimension"],
            "p2_admission_disposition": disposition,
            "disposition_reason": DISPOSITION_REASON,
            "may_enter_s3_probe": allowed,
            "may_enter_gradient": allowed,
            "may_enter_range_n": allowed,
            "may_enter_bridge32": allowed,
            "may_be_anchor": allowed,
            "hard_val_v1_prime_collision_reserved": not allowed,
        }
        row["row_self_sha256"] = _row_self_hash(row)
        rows.append(row)
    validate_admission_rows(rows)
    return rows


def validate_admission_rows(rows: Sequence[Mapping[str, Any]]) -> None:
    """Reject every count, hash, disposition, or path authorization drift."""

    if len(rows) != 76:
        raise P2AdmissionError(f"admission row count must be 76, got {len(rows)}")
    task_ids: list[str] = []
    for row in rows:
        task_id = row.get("task_id")
        if not isinstance(task_id, str) or not task_id:
            raise P2AdmissionError("admission row missing task ID")
        task_ids.append(task_id)
    if len(set(task_ids)) != 76:
        raise P2AdmissionError("duplicate admission task ID")
    if task_ids != sorted(task_ids):
        raise P2AdmissionError("admission rows must be deterministically task-ID sorted")

    admitted: list[Mapping[str, Any]] = []
    reserved: list[Mapping[str, Any]] = []
    for row in rows:
        family = row.get("source_trigger_family")
        disposition = row.get("p2_admission_disposition")
        if family not in {*ADMITTED_COUNTS, *RESERVED_COUNTS}:
            raise P2AdmissionError(f"unknown trigger family in admission row: {family!r}")
        if row.get("disposition_reason") != DISPOSITION_REASON:
            raise P2AdmissionError("unexpected admission disposition reason")
        if row.get("row_self_sha256") != _row_self_hash(row):
            raise P2AdmissionError(f"admission row self-hash drift: {row.get('task_id')}")
        expected_admitted = family in ADMITTED_COUNTS
        if (disposition == "admitted") != expected_admitted:
            raise P2AdmissionError(f"unexpected disposition for family {family!r}")
        path_flags = (
            "may_enter_s3_probe",
            "may_enter_gradient",
            "may_enter_range_n",
            "may_enter_bridge32",
            "may_be_anchor",
        )
        if any(row.get(flag) is not expected_admitted for flag in path_flags):
            raise P2AdmissionError(f"path authorization drift: {row.get('task_id')}")
        if row.get("hard_val_v1_prime_collision_reserved") is not (not expected_admitted):
            raise P2AdmissionError(f"collision reservation drift: {row.get('task_id')}")
        (admitted if expected_admitted else reserved).append(row)

    admitted_counts = Counter(str(row["source_trigger_family"]) for row in admitted)
    reserved_counts = Counter(str(row["source_trigger_family"]) for row in reserved)
    if dict(sorted(admitted_counts.items())) != dict(sorted(ADMITTED_COUNTS.items())):
        raise P2AdmissionError(f"admitted family count drift: {dict(admitted_counts)}")
    if dict(sorted(reserved_counts.items())) != dict(sorted(RESERVED_COUNTS.items())):
        raise P2AdmissionError(f"reserved family count drift: {dict(reserved_counts)}")
    admitted_ids = {str(row["task_id"]) for row in admitted}
    reserved_ids = {str(row["task_id"]) for row in reserved}
    if admitted_ids & reserved_ids or len(admitted) != 48 or len(reserved) != 28:
        raise P2AdmissionError("admitted/reserved intersection or count drift")


def validate_output_partitions(
    manifest_rows: Sequence[Mapping[str, Any]],
    admitted_rows: Sequence[Mapping[str, Any]],
    reserved_rows: Sequence[Mapping[str, Any]],
) -> None:
    """Require the persisted partitions to be exact, disjoint manifest projections."""

    validate_admission_rows(manifest_rows)
    expected_admitted = [row for row in manifest_rows if row["p2_admission_disposition"] == "admitted"]
    expected_reserved = [row for row in manifest_rows if row["p2_admission_disposition"] == "eval_reserved"]
    if list(admitted_rows) != expected_admitted or list(reserved_rows) != expected_reserved:
        raise P2AdmissionError("admitted/reserved partition differs from admission manifest")
    admitted_ids = {str(row["task_id"]) for row in admitted_rows}
    reserved_ids = {str(row["task_id"]) for row in reserved_rows}
    if admitted_ids & reserved_ids or admitted_ids | reserved_ids != {
        str(row["task_id"]) for row in manifest_rows
    }:
        raise P2AdmissionError("admitted/reserved overlap or union drift")


def build_bundle(
    source_dir: Path = DEFAULT_SOURCE_DIR,
    hard_val_freeze: Path = DEFAULT_HARD_VAL_FREEZE,
) -> dict[str, Any]:
    """Build all output bytes in memory after full immutable-input verification."""

    source_rows = verify_source(source_dir, hard_val_freeze)
    admission_rows = build_admission_rows(source_rows)
    admitted = [row for row in admission_rows if row["p2_admission_disposition"] == "admitted"]
    reserved = [row for row in admission_rows if row["p2_admission_disposition"] == "eval_reserved"]
    source_dir = Path(source_dir)
    hard_val_freeze = Path(hard_val_freeze)
    source_hash_ledger: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "admission_id": ADMISSION_ID,
        "source_layer": {
            "path": _relative(source_dir),
            "freeze_json_sha256": file_sha256(source_dir / "freeze.json"),
            "generation_manifest_sha256": file_sha256(source_dir / "generation_manifest.json"),
            "split_proof_sha256": file_sha256(source_dir / "split_proof.json"),
            "tasks_dir_tree_sha256": tree_sha256(source_dir / "tasks"),
            "source_split_proof_status": "IMMUTABLE_NOT_MODIFIED_OR_SUPERSEDED",
        },
        "hard_val_v1_prime": {
            "freeze_manifest_path": _relative(hard_val_freeze),
            "panel_176_skeleton_sha256": HARD_VAL_PANEL_SHA256,
            "held_out_trigger_families": list(HELD_OUT_FAMILIES),
            "collision_reason": "D-P2-1 family collision with permanently eval-only hard_val_v1_prime",
        },
        "source_rows": [
            {
                "task_id": row["task_id"],
                "source_relative_path": row["source_relative_path"],
                "source_file_sha256": row["source_file_sha256"],
                "source_manifest_row_sha256": row["source_manifest_row_sha256"],
                "original_terminal": row["original_terminal"],
                "source_trigger_family": row["source_trigger_family"],
            }
            for row in source_rows
        ],
    }
    source_ledger_bytes = canonical(source_hash_ledger)
    manifest_bytes = _canonical_jsonl(admission_rows)
    admitted_bytes = _canonical_jsonl(admitted)
    reserved_bytes = _canonical_jsonl(reserved)
    output_sha = {
        "admission_manifest.jsonl": sha256_bytes(manifest_bytes),
        "admitted_48.jsonl": sha256_bytes(admitted_bytes),
        "reserved_28.jsonl": sha256_bytes(reserved_bytes),
        "source_hash_ledger.json": sha256_bytes(source_ledger_bytes),
    }
    freeze_core = {
        "schema_version": SCHEMA_VERSION,
        "admission_id": ADMISSION_ID,
        "status": "FROZEN_CPU_ADMISSION_ONLY_NO_GPU_OR_TRAINING_AUTHORIZATION",
        "owner_decision": DISPOSITION_REASON,
        "deterministic_order": "task_id ascending",
        "authorization_boundary": {
            "cpu_only": True,
            "cuda": False,
            "k8": False,
            "free_rollout": False,
            "training": False,
            "admission_is_not_training_or_gpu_authorization": True,
        },
        "source_layer": source_hash_ledger["source_layer"],
        "hard_val_v1_prime": {
            **source_hash_ledger["hard_val_v1_prime"],
            "permanently_eval_only": True,
        },
        "counts": {
            "source": 76,
            "admitted": 48,
            "reserved": 28,
            "union": 76,
            "intersection": 0,
            "admitted_by_family": ADMITTED_COUNTS,
            "reserved_by_family": RESERVED_COUNTS,
        },
        "disposition_contract": {
            "admitted": "may enter listed P2 candidate paths only; no training/GPU authorization",
            "eval_reserved": "prohibited from S3 probe, gradient, Range-N, Bridge-32, and anchors",
            "source_split_proof": "This additive layer does not modify or supersede frozen source split_proof.json.",
        },
        "output_sha256": output_sha,
    }
    freeze = {**freeze_core, "freeze_contract_sha256": sha256_bytes(canonical(freeze_core))}
    freeze_bytes = canonical(freeze)
    output_sha["freeze.json"] = sha256_bytes(freeze_bytes)
    # Freeze records hashes of all other files; source receipt records its final file hash.
    return {
        "files": {
            "admission_manifest.jsonl": manifest_bytes,
            "admitted_48.jsonl": admitted_bytes,
            "reserved_28.jsonl": reserved_bytes,
            "freeze.json": freeze_bytes,
            "source_hash_ledger.json": source_ledger_bytes,
        },
        "receipt": {
            "schema_version": SCHEMA_VERSION,
            "receipt_id": "PLAN030-P2-T2-CPU-ADMISSION-RECEIPT",
            "status": "PASS_CPU_ONLY_ADMISSION_LAYER_WRITTEN",
            "admission_id": ADMISSION_ID,
            "counts": freeze_core["counts"],
            "source_identity_recheck": source_hash_ledger["source_layer"],
            "hard_val_v1_prime": freeze_core["hard_val_v1_prime"],
            "output_sha256": output_sha,
            "not_started": ["CUDA", "K8", "free-rollout", "training", "model-load"],
            "zero_gpu": True,
        },
    }


def _write_stage(path: Path, files: Mapping[str, bytes]) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for name, payload in files.items():
        (path / name).write_bytes(payload)


def _install_or_compare(stage: Path, destination: Path, expected_names: set[str]) -> None:
    if destination.exists():
        actual_names = {path.name for path in destination.iterdir() if path.is_file()}
        if actual_names != expected_names:
            raise P2AdmissionError(f"destination has unexpected file set: {destination}")
        for name in expected_names:
            if (destination / name).read_bytes() != (stage / name).read_bytes():
                raise P2AdmissionError(f"destination bytes differ from deterministic rebuild: {destination/name}")
        return
    os.replace(stage, destination)


def write_bundle(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
    source_dir: Path = DEFAULT_SOURCE_DIR,
    hard_val_freeze: Path = DEFAULT_HARD_VAL_FREEZE,
) -> dict[str, Any]:
    """Safely write or byte-compare a fully deterministic additive bundle."""

    bundle = build_bundle(source_dir, hard_val_freeze)
    receipt_core = dict(bundle["receipt"])
    receipt_core["receipt_content_sha256"] = sha256_bytes(canonical(receipt_core))
    receipt_bytes = canonical(receipt_core)
    data_dir = Path(data_dir)
    evidence_dir = Path(evidence_dir)
    data_stage = Path(tempfile.mkdtemp(prefix=f".{data_dir.name}.stage-", dir=data_dir.parent))
    evidence_stage = Path(tempfile.mkdtemp(prefix=f".{evidence_dir.name}.stage-", dir=evidence_dir.parent))
    try:
        _write_stage(data_stage, bundle["files"])
        _write_stage(evidence_stage, {"cpu_admission_receipt.json": receipt_bytes})
        _install_or_compare(data_stage, data_dir, set(OUTPUT_NAMES))
        _install_or_compare(evidence_stage, evidence_dir, {"cpu_admission_receipt.json"})
        return {"freeze_sha256": file_sha256(data_dir / "freeze.json"), "receipt_sha256": file_sha256(evidence_dir / "cpu_admission_receipt.json")}
    finally:
        shutil.rmtree(data_stage, ignore_errors=True)
        shutil.rmtree(evidence_stage, ignore_errors=True)


def verify_bundle(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
    source_dir: Path = DEFAULT_SOURCE_DIR,
    hard_val_freeze: Path = DEFAULT_HARD_VAL_FREEZE,
) -> dict[str, Any]:
    """Rebuild in memory and require all persisted admission/evidence bytes match."""

    bundle = build_bundle(source_dir, hard_val_freeze)
    for name, expected in bundle["files"].items():
        actual = Path(data_dir) / name
        if not actual.is_file() or actual.read_bytes() != expected:
            raise P2AdmissionError(f"persisted admission output drift: {actual}")
    admitted_rows = [
        json.loads(line)
        for line in (Path(data_dir) / "admitted_48.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    reserved_rows = [
        json.loads(line)
        for line in (Path(data_dir) / "reserved_28.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    receipt_path = Path(evidence_dir) / "cpu_admission_receipt.json"
    receipt = _json_object(receipt_path)
    claimed = receipt.get("receipt_content_sha256")
    receipt_without_hash = dict(receipt)
    receipt_without_hash.pop("receipt_content_sha256", None)
    if claimed != sha256_bytes(canonical(receipt_without_hash)):
        raise P2AdmissionError("CPU admission receipt self-hash drift")
    if receipt.get("output_sha256", {}).get("freeze.json") != file_sha256(Path(data_dir) / "freeze.json"):
        raise P2AdmissionError("CPU admission receipt freeze hash drift")
    freeze = _json_object(Path(data_dir) / "freeze.json")
    freeze_without_hash = dict(freeze)
    contract = freeze_without_hash.pop("freeze_contract_sha256", None)
    if contract != sha256_bytes(canonical(freeze_without_hash)):
        raise P2AdmissionError("admission freeze contract self-hash drift")
    manifest_rows = [json.loads(line) for line in (Path(data_dir) / "admission_manifest.jsonl").read_text(encoding="utf-8").splitlines() if line]
    validate_output_partitions(manifest_rows, admitted_rows, reserved_rows)
    return {"status": "PASS", "freeze_sha256": file_sha256(Path(data_dir) / "freeze.json"), "row_count": len(manifest_rows)}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plan 030 P2 deterministic CPU admission layer")
    parser.add_argument("command", choices=("build", "verify"))
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--hard-val-freeze", type=Path, default=DEFAULT_HARD_VAL_FREEZE)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)
    args = parser.parse_args(argv)
    try:
        result = (
            write_bundle(
                data_dir=args.data_dir,
                evidence_dir=args.evidence_dir,
                source_dir=args.source_dir,
                hard_val_freeze=args.hard_val_freeze,
            )
            if args.command == "build"
            else verify_bundle(
                data_dir=args.data_dir,
                evidence_dir=args.evidence_dir,
                source_dir=args.source_dir,
                hard_val_freeze=args.hard_val_freeze,
            )
        )
    except P2AdmissionError as exc:
        print(f"P2_ADMISSION_FAIL_CLOSED: {exc}")
        return 2
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
