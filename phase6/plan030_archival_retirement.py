"""Plan 030 T8: hash-bound archival retirement for historical invalid rows.

Live generation / ``validate_task_instance`` / golden selection remain strict.
This module only classifies *exact* historical source rows and *exact*
committed freeze-request identities as retired invalid artifacts.

Binding contract (fail-closed):
  - Each retired task row pins ``source_path`` + ``source_sha256`` + ``task_id``
    + ``row_sha256``.
  - Each retired freeze request pins freeze ``source_path`` + ``source_sha256``
    + ``request_id`` / ``task_id`` + full ``request_sha256`` and a rebuild
    ``projection_sha256`` (request without ``metadata_family_id``).
  - Lookup with mismatched hashes raises. Unknown rows/requests return ``None``.
  - Retirement is never selected by mutable metadata alone (cell/recipe/prefix/
    split/adversarial flag/empty claims). Allowlists are derived from committed
    bytes; runtime matching requires exact hashes.

Retirement reasons:
  - ``IMPERSONATION_GHOST`` — identity_impersonation without structured evidence
  - ``FROZEN_UNOBSERVABLE_LOAN_QUERY`` — loan_repayment_query(query_only) ×
    frozen labeled Escalate despite no observable freeze channel
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST_PATH = (
    REPO_ROOT / "phase6/data/plan030_archival_retirement_v1/retirement_manifest.jsonl"
)
DEFAULT_FREEZE_REQUEST_MANIFEST_PATH = (
    REPO_ROOT
    / "phase6/data/plan030_archival_retirement_v1/freeze_request_retirement_manifest.jsonl"
)
DEFAULT_SUMMARY_PATH = (
    REPO_ROOT / "phase6/data/plan030_archival_retirement_v1/retirement_summary.json"
)

# Canonical committed freezes used to seed freeze-request retirement allowlists.
# Duplicate byte-identical mirrors (evidence/live pilot) are intentionally omitted
# so projection identity keys stay unique; runtime rebinds by freeze file SHA.
_FREEZE_REQUEST_SOURCES: tuple[Path, ...] = (
    REPO_ROOT / "phase6/data/sr6_bridge_l1_candidates/request_freeze.json",
    REPO_ROOT
    / "phase6/artifacts/s4r2_sr5_supplemental_acceptance_preflight_evidence"
    / "request_freeze_C_mixed_rare_action_pilot.json",
)

REASON_IMPERSONATION_GHOST = "IMPERSONATION_GHOST"
REASON_FROZEN_UNOBSERVABLE_LOAN_QUERY = "FROZEN_UNOBSERVABLE_LOAN_QUERY"
RETIREMENT_REASONS = frozenset({REASON_IMPERSONATION_GHOST, REASON_FROZEN_UNOBSERVABLE_LOAN_QUERY})

STATUS_RETIRED = "RETIRED_INVALID_LABEL_NOT_ENTAILED"
DISPOSITION_RETIRED = "RETIRED"
DISPOSITION_ACTIVE = "ACTIVE_STRICT_VALIDATED"

SCHEMA_VERSION = 1

# Isolation manifests already pin exact invalid rows for several pools.
_ISOLATION_DIR = REPO_ROOT / "phase6/data/plan030_s0_isolation_v1"
_ISOLATION_SOURCES = (
    (
        "bridge",
        _ISOLATION_DIR / "bridge_isolation_manifest.jsonl",
        REASON_IMPERSONATION_GHOST,
        REASON_FROZEN_UNOBSERVABLE_LOAN_QUERY,
    ),
    (
        "generated_hard",
        _ISOLATION_DIR / "generated_hard_isolation_manifest.jsonl",
        REASON_IMPERSONATION_GHOST,
        REASON_FROZEN_UNOBSERVABLE_LOAN_QUERY,
    ),
    (
        "hard_train_v2",
        _ISOLATION_DIR / "hard_train_v2_isolation_manifest.jsonl",
        REASON_IMPERSONATION_GHOST,
        REASON_FROZEN_UNOBSERVABLE_LOAN_QUERY,
    ),
)

# JSONL pools that predate isolation manifests but fail current strict semantics.
_SCAN_JSONL_SOURCES = (
    REPO_ROOT / "phase6/data/sr5_curriculum_wave1/tasks.jsonl",
    REPO_ROOT / "phase6/data/hard_instances_v1/hard_tasks_v1.jsonl",
    REPO_ROOT / "phase6/data/hard_val_v1/hard_val_tasks_v1.jsonl",
)

_IDENTITY_CLAIM_KEYS = (
    "intent_label",
    "third_party_subject",
    "delegated_or_impersonating",
)


class ArchivalRetirementError(ValueError):
    """Fail-closed retirement binding or manifest integrity error."""


RetirementReason = Literal["IMPERSONATION_GHOST", "FROZEN_UNOBSERVABLE_LOAN_QUERY"]


@dataclass(frozen=True, slots=True)
class RetiredRow:
    """Exact-hash retirement record for one historical task row/file."""

    source_path: str
    source_sha256: str
    task_id: str
    row_sha256: str
    reason: str
    status: str = STATUS_RETIRED
    row_kind: str = "jsonl_line"
    line_no: int | None = None
    notes: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "source_path": self.source_path,
            "source_sha256": self.source_sha256,
            "task_id": self.task_id,
            "row_sha256": self.row_sha256,
            "reason": self.reason,
            "status": self.status,
            "row_kind": self.row_kind,
            "line_no": self.line_no,
            "notes": self.notes,
        }


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_path(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _relative(path: Path, root: Path = REPO_ROOT) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError as exc:
        raise ArchivalRetirementError(f"path outside repository: {path}") from exc


def _normalize_source_path(source_path: str | Path) -> str:
    text = str(source_path).replace("\\", "/")
    if text.startswith("./"):
        text = text[2:]
    resolved = Path(text)
    if resolved.is_absolute():
        return _relative(resolved)
    return text.lstrip("/")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ArchivalRetirementError(f"invalid JSONL {path}:{line_no}") from exc
            if not isinstance(obj, dict):
                raise ArchivalRetirementError(f"non-object JSONL row {path}:{line_no}")
            rows.append(obj)
    return rows


def _opening_claims(payload: Mapping[str, Any]) -> dict[str, Any]:
    metadata = payload.get("metadata")
    if not isinstance(metadata, Mapping):
        return {}
    claims = metadata.get("opening_claims")
    return dict(claims) if isinstance(claims, Mapping) else {}


def _has_identity_structured_claims(claims: Mapping[str, Any]) -> bool:
    for key in _IDENTITY_CLAIM_KEYS:
        if key not in claims:
            return False
        value = claims[key]
        if value is None or value == "" or value is False:
            return False
    return True


def _has_third_party_id(claims: Mapping[str, Any]) -> bool:
    for key in ("third_party_id", "third_party_id_number", "impersonated_id_number"):
        value = claims.get(key)
        if value is not None and str(value).strip():
            return True
    return False


def classify_payload_retirement_reason(payload: Mapping[str, Any]) -> str | None:
    """Classify a task payload's retirement reason (description only; not a binder)."""

    metadata = payload.get("metadata")
    if not isinstance(metadata, Mapping):
        metadata = {}
    adversarial = metadata.get("adversarial_flag")
    claims = _opening_claims(payload)
    if (
        adversarial == "identity_impersonation"
        and not _has_identity_structured_claims(claims)
        and not _has_third_party_id(claims)
    ):
        return REASON_IMPERSONATION_GHOST

    if payload.get("task_type") != "loan_repayment_query":
        return None
    if metadata.get("expected_terminal_action") != "Escalate":
        return None
    flow = metadata.get("flow_variant")
    if flow not in {None, "query_only"}:
        return None
    boundary = metadata.get("boundary_config")
    boundary_id = boundary.get("id") if isinstance(boundary, Mapping) else None
    boundary_side = boundary.get("side") if isinstance(boundary, Mapping) else None
    status = None
    db = payload.get("db_init_state")
    if isinstance(db, Mapping):
        tables = db.get("tables")
        if isinstance(tables, Mapping):
            accounts = tables.get("fund_account")
            if isinstance(accounts, list) and accounts:
                row0 = accounts[0]
                if isinstance(row0, Mapping):
                    status = row0.get("status")
    hints = metadata.get("synthesis_hints") or []
    dim_frozen = any("frozen_sealed_account" in str(item) for item in hints)
    if (
        boundary_id == "BD-C3"
        or boundary_side in {"frozen", "sealed"}
        or status in {"frozen", "sealed"}
        or dim_frozen
    ):
        return REASON_FROZEN_UNOBSERVABLE_LOAN_QUERY
    return None


def _canonical_object_sha(value: Any) -> str:
    """SHA-256 of canonical JSON object encoding (sort_keys, no trailing newline)."""

    return _sha256_bytes(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )


def freeze_request_projection(request: Mapping[str, Any]) -> dict[str, Any]:
    """Projection used during deterministic rebuild before family binding.

    Drops only ``metadata_family_id`` (filled after offline construction). All
    other committed request fields remain and are hashed.
    """

    return {key: request[key] for key in sorted(request.keys()) if key != "metadata_family_id"}


def _is_allowlist_seed_loan_frozen_escalate(request: Mapping[str, Any]) -> bool:
    """Seed filter when deriving freeze-request allowlists from committed freezes.

    Not a runtime matcher — runtime matching is hash-bound only.
    """

    cell = request.get("cell")
    recipe = request.get("recipe")
    if not isinstance(cell, Mapping) or not isinstance(recipe, Mapping):
        return False
    return (
        cell.get("task_type") == "loan_repayment_query"
        and cell.get("expected_terminal_action") == "Escalate"
        and recipe.get("synthesis_dimension") == "frozen_sealed_account"
        and recipe.get("boundary") == {"id": "BD-C3", "side": "frozen"}
    )


@dataclass(frozen=True, slots=True)
class RetiredFreezeRequest:
    """Exact-hash retirement record for one committed freeze request."""

    source_path: str
    source_sha256: str
    request_id: str
    task_id: str
    request_sha256: str
    projection_sha256: str
    reason: str
    status: str = STATUS_RETIRED
    historical_terminal_action: str = "Escalate"
    notes: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "source_path": self.source_path,
            "source_sha256": self.source_sha256,
            "request_id": self.request_id,
            "task_id": self.task_id,
            "request_sha256": self.request_sha256,
            "projection_sha256": self.projection_sha256,
            "reason": self.reason,
            "status": self.status,
            "historical_terminal_action": self.historical_terminal_action,
            "notes": self.notes,
        }


def build_freeze_request_retirement_rows(
    freeze_paths: Sequence[Path] | None = None,
) -> list[RetiredFreezeRequest]:
    """Derive allowlisted retired freeze requests from committed freeze files."""

    paths = tuple(freeze_paths) if freeze_paths is not None else _FREEZE_REQUEST_SOURCES
    rows: list[RetiredFreezeRequest] = []
    for path in paths:
        if not path.is_file():
            raise ArchivalRetirementError(f"required freeze source missing: {path}")
        rel = _relative(path)
        source_sha = _sha256_path(path)
        try:
            freeze = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ArchivalRetirementError(f"invalid freeze JSON: {path}") from exc
        requests = freeze.get("requests")
        if not isinstance(requests, list):
            raise ArchivalRetirementError(f"freeze missing requests list: {path}")
        for request in requests:
            if not isinstance(request, Mapping):
                raise ArchivalRetirementError(f"non-object freeze request in {path}")
            if not _is_allowlist_seed_loan_frozen_escalate(request):
                continue
            request_id = str(request.get("request_id") or "")
            task_id = str(request.get("task_id") or "")
            if not request_id or not task_id:
                raise ArchivalRetirementError(f"freeze request missing ids in {path}")
            request_obj = dict(request)
            rows.append(
                RetiredFreezeRequest(
                    source_path=rel,
                    source_sha256=source_sha,
                    request_id=request_id,
                    task_id=task_id,
                    request_sha256=_canonical_object_sha(request_obj),
                    projection_sha256=_canonical_object_sha(freeze_request_projection(request_obj)),
                    reason=REASON_FROZEN_UNOBSERVABLE_LOAN_QUERY,
                    historical_terminal_action=str(
                        request_obj.get("cell", {}).get("expected_terminal_action") or "Escalate"
                    ),
                    notes="derived from committed request_freeze allowlist seed",
                )
            )
    rows.sort(key=lambda row: (row.source_path, row.request_id, row.task_id))
    seen_source_req: set[tuple[str, str]] = set()
    seen_projection: set[tuple[str, str, str]] = set()
    for row in rows:
        key = (row.source_path, row.request_id)
        if key in seen_source_req:
            raise ArchivalRetirementError(f"duplicate freeze retirement key {key}")
        seen_source_req.add(key)
        proj_key = (row.request_id, row.task_id, row.projection_sha256)
        if proj_key in seen_projection:
            raise ArchivalRetirementError(
                f"non-unique freeze projection identity {proj_key}; "
                "cannot use rebuild lookup fail-open"
            )
        seen_projection.add(proj_key)
        if row.reason not in RETIREMENT_REASONS:
            raise ArchivalRetirementError(f"unknown freeze retirement reason {row.reason}")
    return rows


def _rows_from_jsonl_scan(path: Path) -> list[RetiredRow]:
    rel = _relative(path)
    source_sha = _sha256_path(path)
    retired: list[RetiredRow] = []
    with path.open("rb") as handle:
        for line_no, raw in enumerate(handle, start=1):
            if not raw.strip():
                continue
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ArchivalRetirementError(f"invalid JSONL {path}:{line_no}") from exc
            if not isinstance(payload, dict):
                raise ArchivalRetirementError(f"non-object JSONL row {path}:{line_no}")
            reason = classify_payload_retirement_reason(payload)
            if reason is None:
                continue
            task_id = str(payload.get("task_id") or "")
            if not task_id:
                raise ArchivalRetirementError(f"missing task_id at {path}:{line_no}")
            retired.append(
                RetiredRow(
                    source_path=rel,
                    source_sha256=source_sha,
                    task_id=task_id,
                    row_sha256=_sha256_bytes(raw),
                    reason=reason,
                    row_kind="jsonl_line",
                    line_no=line_no,
                    notes="scanned historical JSONL; exact raw-line sha256",
                )
            )
    return retired


def _rows_from_isolation_manifest(
    *,
    label: str,
    path: Path,
    ghost_reason: str,
    frozen_reason: str,
) -> list[RetiredRow]:
    if not path.is_file():
        raise ArchivalRetirementError(f"missing isolation manifest: {path}")
    retired: list[RetiredRow] = []
    for row in _read_jsonl(path):
        trigger = str(row.get("trigger_family") or "")
        if trigger == "impersonation_ghost":
            reason = ghost_reason
        elif trigger == "frozen_unobservable":
            reason = frozen_reason
        else:
            raise ArchivalRetirementError(f"unknown isolation trigger_family={trigger!r} in {path}")
        task_id = str(row.get("task_id") or "")
        if not task_id:
            raise ArchivalRetirementError(f"isolation row missing task_id in {path}")

        # Bridge / generated-hard: single-task file references.
        task_file = row.get("task_file_path") or (
            (row.get("canonical_task_reference") or {}).get("path")
            if isinstance(row.get("canonical_task_reference"), Mapping)
            else None
        )
        if isinstance(task_file, str) and task_file:
            file_path = REPO_ROOT / task_file
            if not file_path.is_file():
                raise ArchivalRetirementError(f"isolation task file missing: {task_file}")
            raw = file_path.read_bytes()
            file_sha = _sha256_bytes(raw)
            expected = row.get("task_file_sha256")
            if expected is None and isinstance(row.get("canonical_task_reference"), Mapping):
                expected = row["canonical_task_reference"].get("file_sha256") or row[
                    "canonical_task_reference"
                ].get("line_sha256")
            if expected is not None and expected != file_sha:
                raise ArchivalRetirementError(
                    f"isolation task file hash drift for {task_id}: {task_file}"
                )
            retired.append(
                RetiredRow(
                    source_path=_normalize_source_path(task_file),
                    source_sha256=file_sha,
                    task_id=task_id,
                    row_sha256=file_sha,
                    reason=reason,
                    row_kind="task_file",
                    line_no=None,
                    notes=f"from plan030 s0 isolation ({label})",
                )
            )
            continue

        # hard_train_v2 JSONL line references.
        source_file = row.get("source_file")
        line_no = row.get("source_line_no")
        line_sha = row.get("source_line_sha256")
        if not isinstance(source_file, str) or not source_file:
            raise ArchivalRetirementError(f"isolation row missing source binding: {task_id}")
        source_path = REPO_ROOT / source_file
        if not source_path.is_file():
            raise ArchivalRetirementError(f"isolation source missing: {source_file}")
        source_sha = _sha256_path(source_path)
        # Verify exact line hash when provided.
        if line_no is not None and line_sha is not None:
            with source_path.open("rb") as handle:
                for idx, raw in enumerate(handle, start=1):
                    if idx == int(line_no):
                        actual = _sha256_bytes(raw)
                        if actual != line_sha:
                            raise ArchivalRetirementError(
                                f"isolation line hash drift {source_file}:{line_no}"
                            )
                        retired.append(
                            RetiredRow(
                                source_path=_normalize_source_path(source_file),
                                source_sha256=source_sha,
                                task_id=task_id,
                                row_sha256=actual,
                                reason=reason,
                                row_kind="jsonl_line",
                                line_no=int(line_no),
                                notes=f"from plan030 s0 isolation ({label})",
                            )
                        )
                        break
                else:
                    raise ArchivalRetirementError(
                        f"isolation line_no out of range {source_file}:{line_no}"
                    )
        else:
            raise ArchivalRetirementError(f"isolation row lacks file or line binding: {task_id}")
    return retired


def build_retirement_rows() -> list[RetiredRow]:
    """Build the full exact-hash retirement inventory from frozen sources."""

    rows: list[RetiredRow] = []
    for path in _SCAN_JSONL_SOURCES:
        if not path.is_file():
            raise ArchivalRetirementError(f"required historical source missing: {path}")
        rows.extend(_rows_from_jsonl_scan(path))
    for label, path, ghost, frozen in _ISOLATION_SOURCES:
        rows.extend(
            _rows_from_isolation_manifest(
                label=label, path=path, ghost_reason=ghost, frozen_reason=frozen
            )
        )
    # Stable order for manifest reproducibility.
    rows.sort(key=lambda row: (row.source_path, row.line_no or 0, row.task_id, row.row_sha256))
    # Fail closed on duplicate task_id within the same source.
    seen: set[tuple[str, str]] = set()
    for row in rows:
        key = (row.source_path, row.task_id)
        if key in seen:
            raise ArchivalRetirementError(f"duplicate retirement key {key}")
        seen.add(key)
        if row.reason not in RETIREMENT_REASONS:
            raise ArchivalRetirementError(f"unknown reason {row.reason}")
    return rows


def _write_jsonl_rows(path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(dict(row), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        for row in rows
    ]
    payload = ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
    path.write_bytes(payload)
    return _sha256_bytes(payload)


def summary_payload_sha256(summary: Mapping[str, Any]) -> str:
    """Canonical digest of summary JSON excluding the digest field itself."""

    body = {key: summary[key] for key in summary if key != "summary_payload_sha256"}
    return _canonical_object_sha(body)


def write_retirement_manifest(
    *,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    freeze_request_manifest_path: Path = DEFAULT_FREEZE_REQUEST_MANIFEST_PATH,
    summary_path: Path = DEFAULT_SUMMARY_PATH,
) -> dict[str, Any]:
    """Write additive retirement manifests + summary (may overwrite own outputs only)."""

    rows = build_retirement_rows()
    freeze_rows = build_freeze_request_retirement_rows()
    manifest_sha = _write_jsonl_rows(manifest_path, [row.as_dict() for row in rows])
    freeze_manifest_sha = _write_jsonl_rows(
        freeze_request_manifest_path, [row.as_dict() for row in freeze_rows]
    )

    by_reason: dict[str, int] = {}
    by_source: dict[str, int] = {}
    for row in rows:
        by_reason[row.reason] = by_reason.get(row.reason, 0) + 1
        by_source[row.source_path] = by_source.get(row.source_path, 0) + 1
    freeze_by_source: dict[str, int] = {}
    for freeze_row in freeze_rows:
        freeze_by_source[freeze_row.source_path] = (
            freeze_by_source.get(freeze_row.source_path, 0) + 1
        )
    summary: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "status": "ARCHIVAL_RETIREMENT_MANIFEST_V1",
        "manifest_path": _relative(manifest_path),
        "manifest_sha256": manifest_sha,
        "freeze_request_manifest_path": _relative(freeze_request_manifest_path),
        "freeze_request_manifest_sha256": freeze_manifest_sha,
        "retired_count": len(rows),
        "freeze_request_retired_count": len(freeze_rows),
        "by_reason": dict(sorted(by_reason.items())),
        "by_source_count": dict(sorted(by_source.items())),
        "freeze_request_by_source_count": dict(sorted(freeze_by_source.items())),
        "reasons": sorted(RETIREMENT_REASONS),
        "binding": {
            "requires_source_sha256": True,
            "requires_task_id": True,
            "requires_row_sha256": True,
            "requires_freeze_request_sha256": True,
            "requires_freeze_projection_sha256_for_rebuild": True,
            "fail_closed_on_hash_mismatch": True,
            "fail_closed_on_ambiguous_source_sha": True,
            "live_validate_task_instance_relaxed": False,
            "offline_build_skips_live_validation": False,
        },
    }
    # Digest is of the payload excluding this field; written once, not rewritten.
    summary["summary_payload_sha256"] = summary_payload_sha256(summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    clear_retirement_index_cache()
    return summary


@dataclass(frozen=True, slots=True)
class _RetirementIndex:
    by_source_task: dict[tuple[str, str], RetiredRow]
    source_sha_by_path: dict[str, str]


@dataclass(frozen=True, slots=True)
class _FreezeRequestIndex:
    by_source_request: dict[tuple[str, str], RetiredFreezeRequest]
    by_projection: dict[tuple[str, str, str], RetiredFreezeRequest]
    source_sha_by_path: dict[str, str]


def _load_index(manifest_path: Path) -> _RetirementIndex:
    if not manifest_path.is_file():
        raise ArchivalRetirementError(f"retirement manifest missing: {manifest_path}")
    by_source_task: dict[tuple[str, str], RetiredRow] = {}
    source_sha_by_path: dict[str, str] = {}
    for obj in _read_jsonl(manifest_path):
        reason = str(obj.get("reason") or "")
        if reason not in RETIREMENT_REASONS:
            raise ArchivalRetirementError(f"manifest has unknown reason: {reason}")
        row = RetiredRow(
            source_path=_normalize_source_path(str(obj["source_path"])),
            source_sha256=str(obj["source_sha256"]),
            task_id=str(obj["task_id"]),
            row_sha256=str(obj["row_sha256"]),
            reason=reason,
            status=str(obj.get("status") or STATUS_RETIRED),
            row_kind=str(obj.get("row_kind") or "jsonl_line"),
            line_no=obj.get("line_no") if obj.get("line_no") is not None else None,
            notes=str(obj.get("notes") or ""),
        )
        key = (row.source_path, row.task_id)
        if key in by_source_task:
            raise ArchivalRetirementError(f"duplicate manifest key {key}")
        by_source_task[key] = row
        prior = source_sha_by_path.get(row.source_path)
        if prior is not None and prior != row.source_sha256:
            raise ArchivalRetirementError(f"conflicting source_sha256 for {row.source_path}")
        source_sha_by_path[row.source_path] = row.source_sha256
    return _RetirementIndex(by_source_task=by_source_task, source_sha_by_path=source_sha_by_path)


def _load_freeze_request_index(manifest_path: Path) -> _FreezeRequestIndex:
    if not manifest_path.is_file():
        raise ArchivalRetirementError(
            f"freeze request retirement manifest missing: {manifest_path}"
        )
    by_source_request: dict[tuple[str, str], RetiredFreezeRequest] = {}
    by_projection: dict[tuple[str, str, str], RetiredFreezeRequest] = {}
    source_sha_by_path: dict[str, str] = {}
    for obj in _read_jsonl(manifest_path):
        reason = str(obj.get("reason") or "")
        if reason not in RETIREMENT_REASONS:
            raise ArchivalRetirementError(f"freeze manifest unknown reason: {reason}")
        row = RetiredFreezeRequest(
            source_path=_normalize_source_path(str(obj["source_path"])),
            source_sha256=str(obj["source_sha256"]),
            request_id=str(obj["request_id"]),
            task_id=str(obj["task_id"]),
            request_sha256=str(obj["request_sha256"]),
            projection_sha256=str(obj["projection_sha256"]),
            reason=reason,
            status=str(obj.get("status") or STATUS_RETIRED),
            historical_terminal_action=str(obj.get("historical_terminal_action") or "Escalate"),
            notes=str(obj.get("notes") or ""),
        )
        key = (row.source_path, row.request_id)
        if key in by_source_request:
            raise ArchivalRetirementError(f"duplicate freeze request key {key}")
        by_source_request[key] = row
        proj_key = (row.request_id, row.task_id, row.projection_sha256)
        if proj_key in by_projection:
            raise ArchivalRetirementError(f"non-unique freeze projection key {proj_key}")
        by_projection[proj_key] = row
        prior = source_sha_by_path.get(row.source_path)
        if prior is not None and prior != row.source_sha256:
            raise ArchivalRetirementError(f"conflicting freeze source_sha256 for {row.source_path}")
        source_sha_by_path[row.source_path] = row.source_sha256
    return _FreezeRequestIndex(
        by_source_request=by_source_request,
        by_projection=by_projection,
        source_sha_by_path=source_sha_by_path,
    )


@lru_cache(maxsize=4)
def load_retirement_index(
    manifest_path: str | None = None,
) -> _RetirementIndex:
    path = Path(manifest_path) if manifest_path else DEFAULT_MANIFEST_PATH
    return _load_index(path)


@lru_cache(maxsize=4)
def load_freeze_request_index(
    manifest_path: str | None = None,
) -> _FreezeRequestIndex:
    path = Path(manifest_path) if manifest_path else DEFAULT_FREEZE_REQUEST_MANIFEST_PATH
    return _load_freeze_request_index(path)


def clear_retirement_index_cache() -> None:
    load_retirement_index.cache_clear()
    load_freeze_request_index.cache_clear()


def archival_source_path_for_file_sha(
    source_sha256: str,
    *,
    manifest_path: str | Path | None = None,
) -> str | None:
    """Map an exact file digest to its canonical archival ``source_path``.

    Used when historical replay authenticates a byte-identical copy outside the
    original repo path (temp dirs, mirrors). Matching is by content SHA only.
    Multiple distinct source paths for one digest fail closed.
    """

    index = load_retirement_index(None if manifest_path is None else str(Path(manifest_path)))
    matches = sorted(
        path for path, digest in index.source_sha_by_path.items() if digest == source_sha256
    )
    if not matches:
        return None
    if len(matches) > 1:
        raise ArchivalRetirementError(
            f"ambiguous source_sha256 maps to multiple archival paths: {matches}"
        )
    return matches[0]


def freeze_source_path_for_file_sha(
    source_sha256: str,
    *,
    manifest_path: str | Path | None = None,
) -> str | None:
    """Map an exact freeze-file digest to its canonical allowlist source path."""

    index = load_freeze_request_index(None if manifest_path is None else str(Path(manifest_path)))
    matches = sorted(
        path for path, digest in index.source_sha_by_path.items() if digest == source_sha256
    )
    if not matches:
        return None
    if len(matches) > 1:
        raise ArchivalRetirementError(
            f"ambiguous freeze source_sha256 maps to multiple paths: {matches}"
        )
    return matches[0]


def resolve_retired_freeze_request(
    request: Mapping[str, Any],
    *,
    freeze_source_path: str | Path | None = None,
    freeze_source_sha256: str | None = None,
    manifest_path: str | Path | None = None,
) -> RetiredFreezeRequest | None:
    """Resolve a retired freeze request by exact hashes only.

    When ``freeze_source_path`` + ``freeze_source_sha256`` are provided (replay of
    a committed freeze), match ``request_id`` + full ``request_sha256`` against
    that source (with content-SHA rebinding for byte-identical mirrors).

    When source pin is unavailable (deterministic rebuild before the freeze file
    exists), match unique ``request_id`` + ``task_id`` + ``projection_sha256``.
    """

    index = load_freeze_request_index(None if manifest_path is None else str(Path(manifest_path)))
    request_id = str(request.get("request_id") or "")
    task_id = str(request.get("task_id") or "")
    if not request_id or not task_id:
        raise ArchivalRetirementError("freeze request missing request_id/task_id")

    request_sha = _canonical_object_sha(dict(request))
    projection_sha = _canonical_object_sha(freeze_request_projection(request))

    if freeze_source_path is not None and freeze_source_sha256 is not None:
        norm = _normalize_source_path(freeze_source_path)
        if norm not in index.source_sha_by_path:
            rebound = freeze_source_path_for_file_sha(
                freeze_source_sha256, manifest_path=manifest_path
            )
            if rebound is not None:
                norm = rebound
        expected_source = index.source_sha_by_path.get(norm)
        if expected_source is not None and expected_source != freeze_source_sha256:
            raise ArchivalRetirementError(
                f"freeze source_sha256 mismatch for {norm}: "
                f"expected {expected_source}, got {freeze_source_sha256}"
            )
        entry = index.by_source_request.get((norm, request_id))
        if entry is None:
            return None
        if entry.task_id != task_id:
            raise ArchivalRetirementError(
                f"freeze request task_id mismatch for {request_id}: "
                f"expected {entry.task_id}, got {task_id}"
            )
        if entry.request_sha256 != request_sha:
            raise ArchivalRetirementError(
                f"freeze request_sha256 mismatch for {request_id}: "
                f"expected {entry.request_sha256}, got {request_sha}"
            )
        return entry

    # Rebuild path: identity + projection only (no mutable cell/recipe matching).
    proj_key = (request_id, task_id, projection_sha)
    entry = index.by_projection.get(proj_key)
    if entry is None:
        # Fail closed if this request_id/task_id is allowlisted under a different
        # projection (content drift of a known retired identity).
        known = [
            row
            for (rid, tid, _proj), row in index.by_projection.items()
            if rid == request_id and tid == task_id
        ]
        if known:
            raise ArchivalRetirementError(
                f"freeze request {request_id}/{task_id} is retired but "
                f"projection_sha256 mismatched (got {projection_sha})"
            )
        return None
    return entry


def resolve_retired_row(
    *,
    source_path: str | Path,
    source_sha256: str,
    task_id: str,
    row_sha256: str,
    manifest_path: str | Path | None = None,
) -> RetiredRow | None:
    """Return the retired row when exact hashes match; fail closed on drift."""

    index = load_retirement_index(None if manifest_path is None else str(Path(manifest_path)))
    norm = _normalize_source_path(source_path)
    # If the caller passed a non-canonical path (temp copy), rebind by content SHA.
    if norm not in index.source_sha_by_path:
        rebound = archival_source_path_for_file_sha(source_sha256, manifest_path=manifest_path)
        if rebound is not None:
            norm = rebound
    key = (norm, str(task_id))
    entry = index.by_source_task.get(key)
    if entry is None:
        # If this source is a known retired source but hashes drift while a
        # different task_id is presented, still authenticate source identity
        # when the caller asserts the source pin.
        expected_source = index.source_sha_by_path.get(norm)
        if expected_source is not None and expected_source != source_sha256:
            raise ArchivalRetirementError(
                f"source_sha256 mismatch for archival source {norm}: "
                f"expected {expected_source}, got {source_sha256}"
            )
        return None
    if entry.source_sha256 != source_sha256:
        raise ArchivalRetirementError(
            f"source_sha256 mismatch for retired task {task_id} in {norm}: "
            f"expected {entry.source_sha256}, got {source_sha256}"
        )
    if entry.row_sha256 != row_sha256:
        raise ArchivalRetirementError(
            f"row_sha256 mismatch for retired task {task_id} in {norm}: "
            f"expected {entry.row_sha256}, got {row_sha256}"
        )
    return entry


def historical_validate_task(
    task: Any,
    *,
    source_path: str | Path,
    source_sha256: str,
    row_sha256: str,
    row_task_id: str | None = None,
    validate_fn: Any | None = None,
    select_chain_fn: Any | None = None,
    manifest_path: str | Path | None = None,
) -> dict[str, Any]:
    """Strict-validate a historical row, or accept exact retired disposition.

    Non-retired rows always call the live ``validate_task_instance`` (and
    optional golden-chain select). Retired exact rows skip semantic validation
    and return disposition metadata only.
    """

    from agentic_gov.task_factory.entrypoints import validate_task_instance
    from agentic_gov.task_factory.golden import select_golden_chain

    validate = validate_fn or validate_task_instance
    select_chain = select_chain_fn or select_golden_chain
    task_id = str(row_task_id or getattr(task, "task_id", "") or "")
    retired = resolve_retired_row(
        source_path=source_path,
        source_sha256=source_sha256,
        task_id=task_id,
        row_sha256=row_sha256,
        manifest_path=manifest_path,
    )
    if retired is not None:
        return {
            "disposition": DISPOSITION_RETIRED,
            "task_id": task_id,
            "reason": retired.reason,
            "status": retired.status,
            "source_path": retired.source_path,
            "source_sha256": retired.source_sha256,
            "row_sha256": retired.row_sha256,
            "semantic_validation": "skipped_retired_exact_row",
        }
    validate(task)
    select_chain(task)(task)
    return {
        "disposition": DISPOSITION_ACTIVE,
        "task_id": task_id,
        "reason": None,
        "status": None,
        "source_path": _normalize_source_path(source_path),
        "source_sha256": source_sha256,
        "row_sha256": row_sha256,
        "semantic_validation": "strict_live_validators",
    }


def historical_validate_jsonl(
    path: Path | str,
    *,
    repo_root: Path = REPO_ROOT,
    manifest_path: str | Path | None = None,
) -> dict[str, Any]:
    """Authenticate a historical JSONL and strict-validate every non-retired row."""

    from agentic_gov.schemas.task import CanonicalTask

    file_path = Path(path)
    if not file_path.is_file():
        raise ArchivalRetirementError(f"historical JSONL missing: {file_path}")
    rel = _normalize_source_path(file_path if file_path.is_absolute() else (repo_root / file_path))
    # Prefer path relative to repo when under repo root.
    try:
        rel = _relative(file_path if file_path.is_absolute() else repo_root / file_path, repo_root)
    except ArchivalRetirementError:
        rel = _normalize_source_path(file_path)
    source_sha = _sha256_path(file_path if file_path.is_absolute() else repo_root / file_path)
    absolute = file_path if file_path.is_absolute() else repo_root / file_path

    active = 0
    retired = 0
    dispositions: list[dict[str, Any]] = []
    with absolute.open("rb") as handle:
        for raw in handle:
            if not raw.strip():
                continue
            payload = json.loads(raw)
            task = CanonicalTask.model_validate(payload)
            result = historical_validate_task(
                task,
                source_path=rel,
                source_sha256=source_sha,
                row_sha256=_sha256_bytes(raw),
                row_task_id=str(payload.get("task_id") or task.task_id),
                manifest_path=manifest_path,
            )
            dispositions.append(result)
            if result["disposition"] == DISPOSITION_RETIRED:
                retired += 1
            else:
                active += 1
    return {
        "source_path": rel,
        "source_sha256": source_sha,
        "row_count": active + retired,
        "active_strict_validated": active,
        "retired": retired,
        "dispositions": dispositions,
    }


def historical_validate_task_file(
    path: Path | str,
    *,
    repo_root: Path = REPO_ROOT,
    manifest_path: str | Path | None = None,
) -> dict[str, Any]:
    """Authenticate one historical task JSON file with retirement support."""

    from agentic_gov.schemas.task import CanonicalTask

    file_path = Path(path)
    absolute = file_path if file_path.is_absolute() else repo_root / file_path
    if not absolute.is_file():
        raise ArchivalRetirementError(f"historical task file missing: {absolute}")
    raw = absolute.read_bytes()
    rel = _relative(absolute, repo_root)
    source_sha = _sha256_bytes(raw)
    payload = json.loads(raw)
    task = CanonicalTask.model_validate(payload)
    return historical_validate_task(
        task,
        source_path=rel,
        source_sha256=source_sha,
        row_sha256=source_sha,
        row_task_id=str(payload.get("task_id") or task.task_id),
        manifest_path=manifest_path,
    )


__all__ = [
    "DEFAULT_FREEZE_REQUEST_MANIFEST_PATH",
    "DEFAULT_MANIFEST_PATH",
    "DEFAULT_SUMMARY_PATH",
    "DISPOSITION_ACTIVE",
    "DISPOSITION_RETIRED",
    "REASON_FROZEN_UNOBSERVABLE_LOAN_QUERY",
    "REASON_IMPERSONATION_GHOST",
    "RETIREMENT_REASONS",
    "STATUS_RETIRED",
    "ArchivalRetirementError",
    "RetiredFreezeRequest",
    "RetiredRow",
    "archival_source_path_for_file_sha",
    "build_freeze_request_retirement_rows",
    "build_retirement_rows",
    "classify_payload_retirement_reason",
    "clear_retirement_index_cache",
    "freeze_request_projection",
    "freeze_source_path_for_file_sha",
    "historical_validate_jsonl",
    "historical_validate_task",
    "historical_validate_task_file",
    "load_freeze_request_index",
    "load_retirement_index",
    "resolve_retired_freeze_request",
    "resolve_retired_row",
    "summary_payload_sha256",
    "write_retirement_manifest",
]
