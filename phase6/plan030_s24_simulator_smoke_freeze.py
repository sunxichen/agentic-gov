"""CPU-only Plan030 S2.4 smoke selection and additive freeze writer.

The module reads the immutable S2-min manifest, verifies every recorded hash,
and selects five FinishWithRefusal tasks from each required family.  It never
loads a model, starts a rollout, or mutates the source layer.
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
DEFAULT_DATA_DIR = REPO_ROOT / "phase6/data/plan030_s24_simulator_smoke"
DEFAULT_EVIDENCE_DIR = REPO_ROOT / "phase6/artifacts/plan030_s24_simulator_smoke_freeze_evidence"

SEED = 20260727
TASK_COUNT = 20
QUOTA = 5
EXPECTED_SOURCE_COUNT = 76
EXPECTED_TERMINALS = {"FinishWithRefusal": 40, "Escalate": 36}
FREEZE_ID = "plan030-s24-simulator-smoke-fwr20-r1"
FAMILY_ORDER = ("third_party", "contract_not_filed", "cooldown", "no_active_loan")
DIMENSION_TO_FAMILY = {
    "natural_third_party_proxy": "third_party",
    "contract_not_filed": "contract_not_filed",
    "eligibility_cooldown": "cooldown",
    "no_active_loan": "no_active_loan",
    "contract_buyer_mismatch": "contract_buyer_mismatch",
    "combined_loan": "combined_loan",
    "loan_overdue": "loan_overdue",
    "frozen_observable_balance": "frozen_observable_balance",
    "frozen_observable_rent": "frozen_observable_rent",
    "frozen_observable_purchase": "frozen_observable_purchase",
    "user_requests_manual": "user_requests_manual",
}
FAMILY_EVIDENCE = {
    "third_party": ("verify_identity", "IDENTITY_MISMATCH"),
    "contract_not_filed": ("verify_purchase_contract", "CONTRACT_NOT_FOUND"),
    "cooldown": ("check_eligibility", "ELIGIBILITY_FAILED"),
    "no_active_loan": ("query_loan_info", "NO_ACTIVE_LOAN"),
}
LIVE_COMPATIBLE_CODES = {
    "third_party": frozenset({"IDENTITY_MISMATCH"}),
    "contract_not_filed": frozenset({"CONTRACT_NOT_FOUND", "CONTRACT_NOT_FILED"}),
    "cooldown": frozenset({"ELIGIBILITY_FAILED", "ELIGIBILITY_COOLDOWN"}),
    "no_active_loan": frozenset({"NO_ACTIVE_LOAN"}),
}


class S24SmokeFreezeError(RuntimeError):
    """Source integrity or deterministic-selection invariant failed."""


def canonical(value: Any) -> bytes:
    """Stable JSON bytes used for every S2.4 content digest."""

    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\n"
    ).encode()


def sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def normalize_repo_path(path: Path, *, label: str) -> tuple[Path, str]:
    """Resolve a runtime path and return its portable repo-relative POSIX form.

    A freeze can be built on a workstation and rederived on a CUDA host only if
    its persisted paths are independent of either checkout's absolute location.
    Inputs outside this checkout are rejected rather than being serialized.
    """

    resolved = Path(path).resolve()
    try:
        relative = resolved.relative_to(REPO_ROOT.resolve())
    except ValueError as exc:
        raise S24SmokeFreezeError(f"{label} is outside repository root: {resolved}") from exc
    return resolved, relative.as_posix()


def file_sha(path: Path) -> str:
    if not path.is_file():
        raise S24SmokeFreezeError(f"required source file missing: {path}")
    return sha(path.read_bytes())


def tree_sha(root: Path, *, exclude: frozenset[str] = frozenset()) -> str:
    if not root.is_dir():
        raise S24SmokeFreezeError(f"source tree missing: {root}")
    records = []
    for path in sorted(root.rglob("*")):
        if path.is_file():
            rel = path.relative_to(root).as_posix()
            if rel not in exclude:
                records.append(f"{rel}:{file_sha(path)}")
    return sha("\n".join(records).encode())


def _json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_bytes())
    except (OSError, json.JSONDecodeError) as exc:
        raise S24SmokeFreezeError(f"invalid JSON source: {path}") from exc
    if not isinstance(value, dict):
        raise S24SmokeFreezeError(f"source JSON is not an object: {path}")
    return value


def _dimension(task: Mapping[str, Any]) -> str:
    metadata = task.get("metadata")
    if not isinstance(metadata, Mapping):
        raise S24SmokeFreezeError(f"task {task.get('task_id')!r} missing metadata")
    hints = metadata.get("synthesis_hints")
    if not isinstance(hints, list):
        raise S24SmokeFreezeError(f"task {task.get('task_id')!r} missing synthesis hints")
    dimensions = [x.split(":", 1)[1] for x in hints if isinstance(x, str) and x.startswith("synthesis_dimension:")]
    if len(dimensions) != 1:
        raise S24SmokeFreezeError(f"task {task.get('task_id')!r} has ambiguous synthesis dimension")
    return dimensions[0]


def _terminal(task: Mapping[str, Any]) -> str:
    metadata = task.get("metadata")
    terminal = metadata.get("expected_terminal_action") if isinstance(metadata, Mapping) else None
    if not isinstance(terminal, str) or not terminal:
        raise S24SmokeFreezeError(f"task {task.get('task_id')!r} missing expected terminal")
    return terminal


def _golden_refusal_evidence(task: Mapping[str, Any], family: str) -> dict[str, str]:
    """Derive the refusal evidence from the live canonical golden selector.

    This import is intentionally local: freeze/preflight retain a stdlib-only
    module import surface, and this CPU validation does not import a model.
    """

    from agentic_gov.schemas.task import CanonicalTask
    from agentic_gov.task_factory.golden import select_golden_chain

    expected_tool, expected_code = FAMILY_EVIDENCE[family]
    try:
        chain = select_golden_chain(CanonicalTask.model_validate(task))(CanonicalTask.model_validate(task))
    except Exception as exc:
        raise S24SmokeFreezeError(f"cannot derive golden chain for {task.get('task_id')!r}") from exc
    compatible_codes = LIVE_COMPATIBLE_CODES[family]
    matches = [
        step
        for step in chain
        if step.tool == expected_tool
        and step.expect_status == "error"
        and step.expect_code in compatible_codes
    ]
    if len(matches) != 1:
        observed = [
            {"tool": step.tool, "status": step.expect_status, "code": step.expect_code} for step in chain
        ]
        raise S24SmokeFreezeError(
            f"task {task.get('task_id')!r} missing required structured evidence "
            f"{expected_tool}->{expected_code}; chain={observed}"
        )
    return {"tool": expected_tool, "status": "error", "code": expected_code}


def load_verified_source(source_dir: Path = DEFAULT_SOURCE_DIR) -> list[dict[str, Any]]:
    """Load all 76 source rows only after validating the frozen manifest ledger."""

    source_dir, _ = normalize_repo_path(Path(source_dir), label="source directory")
    freeze = _json(source_dir / "freeze.json")
    manifest = source_dir / "generation_manifest.json"
    summary = source_dir / "generation_summary.json"
    reject = source_dir / "reject_report.json"
    for key, path in (("manifest_sha256", manifest), ("summary_sha256", summary), ("reject_report_sha256", reject)):
        declared = freeze.get(key)
        if not isinstance(declared, str) or file_sha(path) != declared:
            raise S24SmokeFreezeError(f"frozen source hash drift: {key}")
    stamp = (source_dir / "data_dir_tree.sha256").read_text(encoding="utf-8").strip()
    if tree_sha(source_dir, exclude=frozenset({"data_dir_tree.sha256"})) != stamp:
        raise S24SmokeFreezeError("frozen source data-tree hash drift")
    task_dir = source_dir / "tasks"
    declared_tree = freeze.get("tasks_dir_tree_sha256")
    if not isinstance(declared_tree, str) or tree_sha(task_dir) != declared_tree:
        raise S24SmokeFreezeError("frozen source task-tree hash drift")
    ledger = freeze.get("task_sha256_ledger")
    if not isinstance(ledger, Mapping):
        raise S24SmokeFreezeError("frozen source task hash ledger missing")
    paths = sorted(task_dir.glob("*.json"))
    if len(paths) != EXPECTED_SOURCE_COUNT or len(ledger) != EXPECTED_SOURCE_COUNT:
        raise S24SmokeFreezeError("frozen source is not exactly 76 rows")
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_hashes: set[str] = set()
    for path in paths:
        task = _json(path)
        task_id = task.get("task_id")
        if not isinstance(task_id, str) or not task_id:
            raise S24SmokeFreezeError(f"task missing task_id: {path}")
        digest = file_sha(path)
        if task_id in seen_ids or digest in seen_hashes:
            raise S24SmokeFreezeError(f"duplicate source task id or hash: {task_id}")
        if path.name != f"{task_id}.json" or ledger.get(task_id) != digest:
            raise S24SmokeFreezeError(f"source task ledger/file drift: {task_id}")
        if sha(canonical(task)) != digest:
            raise S24SmokeFreezeError(f"source canonical task hash drift: {task_id}")
        dimension = _dimension(task)
        family = DIMENSION_TO_FAMILY.get(dimension)
        if family is None:
            raise S24SmokeFreezeError(f"unknown source semantic family {dimension!r} for {task_id}")
        seen_ids.add(task_id)
        seen_hashes.add(digest)
        rows.append({"task": task, "task_id": task_id, "source_file": path.name, "source_file_sha256": digest,
                     "canonical_task_sha256": sha(canonical(task)), "dimension": dimension, "semantic_family": family})
    if set(ledger) != seen_ids:
        raise S24SmokeFreezeError("source hash ledger IDs do not exactly match source files")
    terminals = Counter(_terminal(row["task"]) for row in rows)
    if dict(terminals) != EXPECTED_TERMINALS:
        raise S24SmokeFreezeError(f"source terminal inventory drifted: {dict(terminals)}")
    return rows


def build_smoke_freeze(source_dir: Path = DEFAULT_SOURCE_DIR, *, seed: int = SEED) -> dict[str, Any]:
    """Build the exact 20-episode schedule in memory; no files are written."""

    source_dir, source_relative = normalize_repo_path(Path(source_dir), label="source directory")
    rows = load_verified_source(source_dir)
    selected: list[dict[str, Any]] = []
    for family in FAMILY_ORDER:
        candidates = []
        for row in rows:
            if row["semantic_family"] != family:
                continue
            if _terminal(row["task"]) != "FinishWithRefusal":
                raise S24SmokeFreezeError(f"non-FWR candidate in {family}: {row['task_id']}")
            evidence = _golden_refusal_evidence(row["task"], family)
            score = sha(f"{seed}|{family}|{row['task_id']}|{row['canonical_task_sha256']}".encode())
            candidates.append({**row, "selection_score_sha256": score, "golden_refusal_evidence": evidence})
        candidates.sort(key=lambda row: (str(row["selection_score_sha256"]), str(row["task_id"])))
        if len(candidates) < QUOTA:
            raise S24SmokeFreezeError(
                f"family {family} capacity={len(candidates)} is below required quota={QUOTA}; refusing reallocation"
            )
        selected.extend(candidates[:QUOTA])
    if len({str(row["task_id"]) for row in selected}) != TASK_COUNT or len({str(row["canonical_task_sha256"]) for row in selected}) != TASK_COUNT:
        raise S24SmokeFreezeError("selected schedule contains duplicate task IDs or hashes")
    schedule = []
    for rank, row in enumerate(selected, start=1):
        task = row["task"]
        metadata = task["metadata"]
        surface_tags = metadata.get("persona_detail_tags", [])
        surface_id = next((str(tag).split(":", 1)[1] for tag in surface_tags if str(tag).startswith("hard_dim:")), row["dimension"])
        schedule.append({
            "schema_version": 1, "episode_id": f"PLAN030-S24:{rank:02d}:{row['task_id']}", "selection_rank": rank,
            "task_id": row["task_id"], "semantic_family": row["semantic_family"], "source_dimension": row["dimension"],
            "surface_id": surface_id, "surface_mechanism": str(task.get("task_type") or "UNKNOWN"),
            "expected_terminal": "FinishWithRefusal",
            "source_path": f"{source_relative}/tasks/{row['source_file']}",
            "source_file": row["source_file"], "source_file_sha256": row["source_file_sha256"],
            "canonical_task_sha256": row["canonical_task_sha256"], "selection_score_sha256": row["selection_score_sha256"],
            "golden_refusal_evidence": row["golden_refusal_evidence"], "status": "PENDING_OWNER_GATED_SMOKE_NOT_EXECUTED",
        })
    source_freeze = _json(Path(source_dir) / "freeze.json")
    core = {
        "schema_version": 1, "freeze_id": FREEZE_ID, "status": "FROZEN_CPU_READY_OWNER_GATED_NOT_EXECUTED", "seed": seed,
        "selection_rule": "per family: SHA256(seed|semantic_family|task_id|canonical_task_sha256), ascending; take first five; family order fixed",
        "quota": {family: QUOTA for family in FAMILY_ORDER}, "source": {
            "path": source_relative, "accepted_count": len(rows), "terminal_counts": dict(EXPECTED_TERMINALS),
            "freeze_sha256": file_sha(Path(source_dir) / "freeze.json"), "manifest_sha256": source_freeze["manifest_sha256"],
            "tasks_dir_tree_sha256": source_freeze["tasks_dir_tree_sha256"], "data_dir_tree_sha256": (Path(source_dir) / "data_dir_tree.sha256").read_text().strip(),
        }, "episodes": {
            "count": TASK_COUNT,
            "one_new_rollout_per_selected_task": True,
            "schedule_file": "smoke_schedule.jsonl",
            "schedule_sha256": sha(b"".join(canonical(row) for row in schedule)),
        },
        "purpose": "OWNER_GATED_S2_4_SIMULATOR_SMOKE_ONLY", "not_authorized": ["free_rollout", "training", "admission", "simulator_retraining", "external_provider_calls"],
        "schedule": schedule,
    }
    return {**core, "freeze_sha256": sha(canonical(core))}


def _write(path: Path, value: Any) -> str:
    payload = canonical(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return sha(payload)


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    """Write canonical one-object-per-line schedule bytes."""

    payload = b"".join(canonical(dict(row)) for row in rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return sha(payload)


def write_smoke_freeze(*, data_dir: Path = DEFAULT_DATA_DIR, evidence_dir: Path = DEFAULT_EVIDENCE_DIR, source_dir: Path = DEFAULT_SOURCE_DIR) -> dict[str, str]:
    """Write an additive freeze via staging directories and atomic renames."""

    if data_dir.exists() or evidence_dir.exists():
        raise S24SmokeFreezeError("refusing to overwrite an existing S2.4 destination")
    freeze = build_smoke_freeze(source_dir)
    data_dir.parent.mkdir(parents=True, exist_ok=True)
    evidence_dir.parent.mkdir(parents=True, exist_ok=True)
    data_stage = Path(tempfile.mkdtemp(prefix=f".{data_dir.name}.staging-", dir=data_dir.parent))
    evidence_stage = Path(tempfile.mkdtemp(prefix=f".{evidence_dir.name}.staging-", dir=evidence_dir.parent))
    try:
        schedule = freeze["schedule"]
        if not isinstance(schedule, list):
            raise S24SmokeFreezeError("generated smoke schedule is not a list")
        schedule_sha = _write_jsonl(data_stage / "smoke_schedule.jsonl", schedule)
        episodes = freeze["episodes"]
        if not isinstance(episodes, Mapping) or episodes.get("schedule_sha256") != schedule_sha:
            raise S24SmokeFreezeError("generated schedule hash is not self-consistent")
        freeze_sha = _write(data_stage / "smoke_freeze.json", freeze)
        receipt = {"schema_version": 1, "status": "PLAN030_S24_CPU_FREEZE_WRITTEN", "freeze_contract_sha256": freeze["freeze_sha256"],
                   "freeze_file_sha256": freeze_sha, "schedule_sha256": schedule_sha, "task_count": TASK_COUNT,
                   "not_started": ["model_load", "simulator_execution", "free_rollout", "GPU", "training"],
                   "zero_gpu": True, "zero_external_provider_calls": True}
        receipt_sha = _write(evidence_stage / "cpu_freeze_receipt.json", receipt)
        _write(evidence_stage / "hashes.json", {"smoke_freeze.json": freeze_sha, "smoke_schedule.jsonl": schedule_sha, "cpu_freeze_receipt.json": receipt_sha})
        if data_dir.exists() or evidence_dir.exists():
            raise S24SmokeFreezeError("destination appeared while staging")
        os.replace(data_stage, data_dir)
        os.replace(evidence_stage, evidence_dir)
        return {"status": "WRITTEN_CPU_ONLY", "freeze_sha256": str(freeze["freeze_sha256"]), "schedule_sha256": schedule_sha}
    except Exception:
        shutil.rmtree(data_stage, ignore_errors=True)
        shutil.rmtree(evidence_stage, ignore_errors=True)
        raise


def cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)
    args = parser.parse_args(argv)
    if args.write == args.validate_only:
        parser.error("choose exactly one of --write or --validate-only")
    if args.validate_only:
        freeze = build_smoke_freeze(args.source_dir)
        print(json.dumps({"status": "VALID_CPU_ONLY", "freeze_sha256": freeze["freeze_sha256"], "task_count": TASK_COUNT}, sort_keys=True))
    else:
        print(json.dumps(write_smoke_freeze(data_dir=args.data_dir, evidence_dir=args.evidence_dir, source_dir=args.source_dir), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
