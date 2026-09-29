"""Narrow, receipt-bound live executor for the authorized SR5 supplemental option C.

This is intentionally the only live call site for the exact 50-request freeze.
It has no K8, CUDA, training, admission, gradient, review, or final-evaluation
path.  It never serializes credentials, headers, or an environment dump.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import uuid
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

from agentic_gov.cli.run_phase2_u13_live_smoke import _load_dotenv
from agentic_gov.hard_instance_generator import (
    FLASH_MODEL,
    HardSpec,
    TaskTypeName,
    _apply_hard_metadata,
)
from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.task_factory import expression
from agentic_gov.task_factory.core import BoundaryConfig
from agentic_gov.task_factory.entrypoints import build_task, validate_task_instance
from agentic_gov.task_factory.expression import LlmOpeningResponse, OpeningGenerationResult
from agentic_gov.task_factory.golden import generate_golden_final_state, select_golden_chain
from phase6.s4r2_sr5_supplemental_acceptance_preflight import (
    _canonical,
    _file_sha,
    _load_authenticated_inputs,
    _prepared_inventory,
    _sha,
    validate_request_freeze,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = REPO_ROOT / "phase6/artifacts/s4r2_sr5_supplemental_acceptance_preflight_evidence"
FREEZE_PATH = SOURCE_DIR / "request_freeze_C_mixed_rare_action_pilot.json"
OFFLINE_REPORT_PATH = SOURCE_DIR / "offline_preflight_C_mixed_rare_action_pilot.json"
SOURCE_MANIFEST_PATH = SOURCE_DIR / "manifest.json"
OWNER_PACKET_PATH = SOURCE_DIR / "owner_provider_decision_packet.json"
ACCEPTANCE_RECEIPT_PATH = SOURCE_DIR / "acceptance_receipt.json"
AUTHORIZATION_DIR = (
    REPO_ROOT / "phase6/artifacts/s4r2_sr5_mixed_rare_action_live_authorization_evidence"
)
AUTHORIZATION_RECEIPT_PATH = AUTHORIZATION_DIR / "owner_provider_authorization_receipt.json"
DEFAULT_DATA_DIR = REPO_ROOT / "phase6/data/sr5_mixed_rare_action_pilot_live"
DEFAULT_EVIDENCE_DIR = REPO_ROOT / "phase6/artifacts/s4r2_sr5_mixed_rare_action_pilot_live_evidence"

EXPECTED_FREEZE_SHA256 = "54ff32c54157f374db5c6bff8997712dba8fc7b625739cc2378f51d6853d8205"
EXPECTED_OFFLINE_REPORT_SHA256 = "9b0d34a3f134643b96f42dcc5c8a3a7c3c84d8aeb5ed86033507391b37e90d36"
EXPECTED_REQUEST_COUNT = 50
EXPECTED_NEW_ACTIONS = {"Finish": 0, "Escalate": 16, "FinishWithRefusal": 34}
EXPECTED_MODEL = "deepseek-v4-flash"
MAX_ATTEMPTS_PER_REQUEST = 3
ABSOLUTE_ATTEMPT_CEILING = 150
SEED = 20260725


class MixedRareActionLiveError(RuntimeError):
    """Raised before any unsafe call or on a fail-closed persisted-run mismatch."""


def _read_json_bytes(path: Path) -> tuple[bytes, dict[str, Any]]:
    try:
        raw = path.read_bytes()
        value = json.loads(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise MixedRareActionLiveError(f"invalid required JSON artifact: {path}") from exc
    if not isinstance(value, dict) or _canonical(value) != raw:
        raise MixedRareActionLiveError(f"artifact must be canonical JSON: {path}")
    return raw, value


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        with temporary.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_json(path: Path, value: Any) -> None:
    _atomic_write(path, _canonical(value))


def _canonical_jsonl(rows: Sequence[Mapping[str, Any]]) -> bytes:
    return b"".join(_canonical(row) for row in rows)


def _lock_path(data_dir: Path) -> Path:
    return data_dir.parent / f".{data_dir.name}.live.lock"


def _acquire_lock(data_dir: Path) -> Path:
    lock = _lock_path(data_dir)
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise MixedRareActionLiveError(f"live executor lock exists: {lock}") from exc
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write("authorized SR5 mixed rare-action live execution in progress\n")
    return lock


def _source_manifest_valid() -> dict[str, Any]:
    _, manifest = _read_json_bytes(SOURCE_MANIFEST_PATH)
    files = manifest.get("files")
    if not isinstance(files, Mapping):
        raise MixedRareActionLiveError("source preflight manifest has no file ledger")
    for name, digest in files.items():
        if (
            not isinstance(name, str)
            or not isinstance(digest, str)
            or _file_sha(SOURCE_DIR / name) != digest
        ):
            raise MixedRareActionLiveError("source preflight manifest ledger mismatch")
    return manifest


def authorization_receipt() -> dict[str, Any]:
    """The current-session authorization, recorded by the orchestrator, unsigned."""

    return {
        "schema_version": 1,
        "document_type": "ORCHESTRATOR_RECORDED_OWNER_PROVIDER_AUTHORIZATION_RECEIPT",
        "status": "AUTHORIZED_EXACT_C_LIVE_OPENING_GENERATION_AND_CANDIDATE_EVIDENCE_PERSISTENCE_ONLY",
        "decision_recorded_by": "orchestrator",
        "decision_source": "owner authorization recorded in current session",
        "owner_signature": "NOT_PRESENT_NOT_FORGED",
        "exact_freeze": {
            "path": "phase6/artifacts/s4r2_sr5_supplemental_acceptance_preflight_evidence/request_freeze_C_mixed_rare_action_pilot.json",
            "sha256": EXPECTED_FREEZE_SHA256,
            "request_count": EXPECTED_REQUEST_COUNT,
            "new_action_vector": EXPECTED_NEW_ACTIONS,
        },
        "offline_preflight": {
            "path": "phase6/artifacts/s4r2_sr5_supplemental_acceptance_preflight_evidence/offline_preflight_C_mixed_rare_action_pilot.json",
            "sha256": EXPECTED_OFFLINE_REPORT_SHA256,
            "required_status": "OFFLINE_TASK_FACTORY_PASS_NOT_PAID_OUTPUT_NOT_PROVIDER_AUTHORIZATION",
        },
        "provider": {
            "model": EXPECTED_MODEL,
            "max_attempts_per_request": MAX_ATTEMPTS_PER_REQUEST,
            "absolute_live_attempt_ceiling": ABSOLUTE_ATTEMPT_CEILING,
            "scope": "exact frozen live openings and candidate evidence persistence only",
        },
        "source_authority": {
            "source_manifest_sha256": _file_sha(SOURCE_MANIFEST_PATH),
            "owner_provider_packet_sha256": _file_sha(OWNER_PACKET_PATH),
            "prior_acceptance_receipt_sha256": _file_sha(ACCEPTANCE_RECEIPT_PATH),
        },
        "not_authorized": [
            "K8",
            "probe",
            "CUDA",
            "training",
            "admission",
            "gradient",
            "10_step_packet",
            "final_holdout",
            "final_eval",
            "commit",
            "push",
        ],
    }


def write_authorization_receipt(path: Path = AUTHORIZATION_RECEIPT_PATH) -> str:
    """Write this additive receipt once; fail if a prior receipt differs."""

    receipt = authorization_receipt()
    expected = _canonical(receipt)
    if path.exists():
        if path.read_bytes() != expected:
            raise MixedRareActionLiveError(
                "authorization receipt destination differs; refusing overwrite"
            )
        return _sha(expected)
    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write(path, expected)
    return _sha(expected)


def _require_authorization(
    receipt_path: Path,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """All deterministic receipt/freeze/offline controls, before dotenv or provider use."""

    _source_manifest_valid()
    receipt_raw, receipt = _read_json_bytes(receipt_path)
    if receipt_raw != _canonical(authorization_receipt()):
        raise MixedRareActionLiveError(
            "owner authorization receipt does not match exact orchestrator-recorded authorization"
        )
    freeze_raw, freeze = _read_json_bytes(FREEZE_PATH)
    offline_raw, offline = _read_json_bytes(OFFLINE_REPORT_PATH)
    if (
        _sha(freeze_raw) != EXPECTED_FREEZE_SHA256
        or _sha(offline_raw) != EXPECTED_OFFLINE_REPORT_SHA256
    ):
        raise MixedRareActionLiveError(
            "freeze or offline preflight hash does not match authorization"
        )
    if receipt["exact_freeze"]["sha256"] != _sha(freeze_raw) or receipt["offline_preflight"][
        "sha256"
    ] != _sha(offline_raw):
        raise MixedRareActionLiveError("receipt does not bind exact freeze/offline evidence")
    if (
        freeze.get("alternative") != "C_mixed_rare_action_pilot"
        or freeze.get("new_action_vector") != EXPECTED_NEW_ACTIONS
    ):
        raise MixedRareActionLiveError("freeze does not contain authorized mixed C action vector")
    requests = freeze.get("requests")
    if not isinstance(requests, list) or len(requests) != EXPECTED_REQUEST_COUNT:
        raise MixedRareActionLiveError("freeze does not contain exactly 50 authorized requests")
    if Counter(
        str(row.get("cell", {}).get("expected_terminal_action")) for row in requests
    ) != Counter(EXPECTED_NEW_ACTIONS):
        raise MixedRareActionLiveError("freeze action counts do not match 16 Escalate / 34 FWR")
    if Counter(
        str(row.get("structural_level"))
        for row in requests
        if row.get("cell", {}).get("expected_terminal_action") == "Escalate"
    ) != Counter({"L1": 8, "L2": 8}):
        raise MixedRareActionLiveError("freeze does not contain the authorized 8/8 Escalate ladder")
    provider = freeze.get("provider")
    if provider != {
        "model": EXPECTED_MODEL,
        "verified_opening_seam": "Task Factory build_task opening seam; offline_test preflight only",
        "opening_mode_if_later_authorized": "llm_required",
        "accepted_task_budget": 50,
        "max_attempts_per_request": MAX_ATTEMPTS_PER_REQUEST,
        "absolute_live_attempt_ceiling": ABSOLUTE_ATTEMPT_CEILING,
        "pro_retry": False,
        "offline_fallback": False,
        "cache_substitute": False,
        "live_execution_implemented_here": False,
        "live_provider_authorization": "LIVE_PROVIDER_AUTHORIZATION_REQUIRED",
    }:
        raise MixedRareActionLiveError("freeze provider controls differ from authorization")
    if (
        offline.get("status") != receipt["offline_preflight"]["required_status"]
        or offline.get("request_count") != 50
    ):
        raise MixedRareActionLiveError("offline Task Factory validity is absent or stale")
    if (
        offline.get("provider_calls") != 0
        or offline.get("generated_task_bundle_written") is not False
    ):
        raise MixedRareActionLiveError("offline evidence is not zero-call/no-bundle")
    core, supplemental, _ = _load_authenticated_inputs()
    prepared = _prepared_inventory(core, supplemental)
    validate_request_freeze(freeze, prepared)
    return receipt, freeze, prepared


def zero_call_preflight(receipt_path: Path = AUTHORIZATION_RECEIPT_PATH) -> dict[str, Any]:
    """Prove all receipt, freeze, factory and credential prerequisites without a paid call."""

    receipt, freeze, prepared = _require_authorization(receipt_path)
    # Reuse the established dotenv seam. This only loads values into the process;
    # no credential value is returned, printed, or persisted.
    _load_dotenv(REPO_ROOT / ".env")
    credential_configured = bool(os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENAI_KEY"))
    endpoint_configured = bool(os.environ.get("OPENAI_BASE_URL"))
    if not credential_configured:
        raise MixedRareActionLiveError(
            "credential unavailable through configured dotenv/provider seam"
        )
    if not endpoint_configured:
        raise MixedRareActionLiveError(
            "provider endpoint unavailable through configured dotenv/provider seam"
        )
    if FLASH_MODEL != EXPECTED_MODEL:
        raise MixedRareActionLiveError(
            "configured project Flash model differs from authorized model"
        )
    return {
        "schema_version": 1,
        "status": "ZERO_CALL_PREFLIGHT_PASS_READY_FOR_EXACT_AUTHORIZED_LIVE_EXECUTION",
        "authorization_receipt_sha256": _sha(_canonical(receipt)),
        "freeze_sha256": _sha(_canonical(freeze)),
        "offline_preflight_sha256": EXPECTED_OFFLINE_REPORT_SHA256,
        "request_count": len(freeze["requests"]),
        "provider": {
            "model": EXPECTED_MODEL,
            "max_attempts_per_request": MAX_ATTEMPTS_PER_REQUEST,
            "absolute_live_attempt_ceiling": ABSOLUTE_ATTEMPT_CEILING,
            "credential_configured_via_dotenv_seam": True,
            "endpoint_configured_via_dotenv_seam": True,
        },
        "family_firewall_and_offline_task_factory_validated": True,
        "provider_calls": 0,
        "secret_redaction_check": {
            "credential_value_read_or_persisted": False,
            "headers_or_environment_dump_persisted": False,
        },
        "prepared_inventory_count": len(prepared),
    }


@contextmanager
def _live_opening_env(cache_dir: Path) -> Iterator[None]:
    old = {
        key: os.environ.get(key)
        for key in ("AGENTIC_GOV_OPENING_MODE", "OPENAI_MODEL", "AGENTIC_GOV_OPENING_CACHE_DIR")
    }
    os.environ["AGENTIC_GOV_OPENING_MODE"] = "llm_required"
    os.environ["OPENAI_MODEL"] = EXPECTED_MODEL
    os.environ["AGENTIC_GOV_OPENING_CACHE_DIR"] = str(cache_dir)
    try:
        yield
    finally:
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _sanitize_attempt(attempt: Mapping[str, Any]) -> dict[str, Any]:
    """Persist accounting fields only: never a provider error/header/body string."""

    return {
        key: attempt[key]
        for key in (
            "index",
            "source",
            "category",
            "success",
            "latency_ms",
            "retry_delay_ms",
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
        )
        if key in attempt
    }


def _sanitized_trace(trace: OpeningGenerationResult) -> dict[str, Any]:
    raw = trace.to_dict()
    raw["attempts"] = [_sanitize_attempt(item) for item in raw.get("attempts", [])]
    return raw


def _assert_live_trace(trace: OpeningGenerationResult) -> None:
    if (
        trace.mode != "llm_required"
        or trace.source != "llm"
        or trace.cache_hit
        or trace.fallback_used
        or trace.model != EXPECTED_MODEL
        or not 1 <= trace.llm_attempt_count <= MAX_ATTEMPTS_PER_REQUEST
        or any(item.source != "llm" for item in trace.attempts)
    ):
        raise MixedRareActionLiveError("opening trace is not fresh bounded exact-model live output")


def _build_live_task(request: Mapping[str, Any]) -> tuple[CanonicalTask, OpeningGenerationResult]:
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
    traces: list[OpeningGenerationResult] = []
    task = build_task(
        task_type=spec.task_type,
        concept_id=spec.concept_id,
        persona=spec.persona,
        boundary_config=None if spec.boundary is None else BoundaryConfig(**spec.boundary),
        adversarial_flag=spec.adversarial_flag,
        task_id=str(request["task_id"]),
        opening_observer=traces.append,
    )
    if len(traces) != 1:
        raise MixedRareActionLiveError("Task Factory did not return exactly one opening trace")
    trace = traces[0]
    _assert_live_trace(trace)
    task = _apply_hard_metadata(task, spec=spec, opening_model=trace.model)
    task.golden_final_state = generate_golden_final_state(task)
    validate_task_instance(task)
    select_golden_chain(task)(task)
    if (
        task.task_id != request["task_id"]
        or task.metadata.family_id != request["metadata_family_id"]
    ):
        raise MixedRareActionLiveError(
            "live Task Factory task identity differs from hash-bound freeze"
        )
    if task.metadata.expected_terminal_action != cell["expected_terminal_action"]:
        raise MixedRareActionLiveError("live task terminal action differs from exact request")
    return task, trace


@contextmanager
def _attempt_journal(request: Mapping[str, Any], attempts_dir: Path) -> Iterator[None]:
    """Patch only this process's seam to atomically journal each paid attempt."""

    original = expression._llm_generate_opening
    counter = 0

    def observed(prompt: str) -> LlmOpeningResponse:
        nonlocal counter
        counter += 1
        if counter > MAX_ATTEMPTS_PER_REQUEST:
            raise MixedRareActionLiveError(
                "Task Factory attempted beyond authorized per-request ceiling"
            )
        try:
            response = original(prompt)
        except Exception as exc:
            _atomic_json(
                attempts_dir / str(request["request_id"]) / f"attempt-{counter:02d}.json",
                {
                    "schema_version": 1,
                    "request_id": request["request_id"],
                    "attempt_index": counter,
                    "source": "llm",
                    "outcome": "ERROR",
                    "error_type": type(exc).__name__,
                    "error_category": getattr(exc, "category", "unknown"),
                    "secret_redaction": "NO_ERROR_MESSAGE_HEADER_OR_ENV_VALUE_PERSISTED",
                },
            )
            raise
        _atomic_json(
            attempts_dir / str(request["request_id"]) / f"attempt-{counter:02d}.json",
            {
                "schema_version": 1,
                "request_id": request["request_id"],
                "attempt_index": counter,
                "source": "llm",
                "outcome": "RESPONSE",
                "model": str(response.model),
                "prompt_tokens": int(response.prompt_tokens),
                "completion_tokens": int(response.completion_tokens),
                "total_tokens": int(response.total_tokens),
                "secret_redaction": "NO_SECRET_HEADER_OR_ENV_VALUE_PERSISTED",
            },
        )
        return response

    expression._llm_generate_opening = observed
    try:
        yield
    finally:
        expression._llm_generate_opening = original


def _request_path(data_dir: Path, request_id: str) -> Path:
    return data_dir / "request_records" / f"{request_id}.json"


def _task_path(data_dir: Path, task_id: str) -> Path:
    return data_dir / "tasks" / f"{task_id}.json"


def _record_hash(record: Mapping[str, Any]) -> str:
    unbound = dict(record)
    unbound.pop("record_sha256", None)
    return _sha(_canonical(unbound))


def _persist_terminal_request(
    data_dir: Path, record: dict[str, Any], task: CanonicalTask | None = None
) -> None:
    if task is not None:
        task_bytes = _canonical(task.model_dump(mode="json"))
        _atomic_write(_task_path(data_dir, task.task_id), task_bytes)
        record["task_path"] = _task_path(data_dir, task.task_id).relative_to(data_dir).as_posix()
        record["task_sha256"] = _sha(task_bytes)
    record["record_sha256"] = _record_hash(record)
    _atomic_json(_request_path(data_dir, str(record["request_id"])), record)


def _terminal_records(data_dir: Path, freeze: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for request in freeze["requests"]:
        path = _request_path(data_dir, str(request["request_id"]))
        if not path.exists():
            continue
        _, record = _read_json_bytes(path)
        if record.get("record_sha256") != _record_hash(record):
            raise MixedRareActionLiveError("request record hash mismatch; refusing resume")
        if record.get("request_sha256") != _sha(_canonical(request)):
            raise MixedRareActionLiveError("request record does not bind exact frozen request")
        state = record.get("state")
        if state not in {"ACCEPTED", "REJECTED"}:
            raise MixedRareActionLiveError("request record is not terminal; refusing paid replay")
        if state == "ACCEPTED":
            task_rel = record.get("task_path")
            if not isinstance(task_rel, str):
                raise MixedRareActionLiveError("accepted record lacks task path")
            task_path = data_dir / task_rel
            task_bytes = task_path.read_bytes()
            if _sha(task_bytes) != record.get("task_sha256"):
                raise MixedRareActionLiveError("accepted task bytes do not match record")
            task = CanonicalTask.model_validate_json(task_bytes)
            from phase6.plan030_archival_retirement import (
                ArchivalRetirementError,
                archival_source_path_for_file_sha,
                historical_validate_task,
            )

            task_sha = _sha(task_bytes)
            source_path = archival_source_path_for_file_sha(task_sha)
            if source_path is None:
                try:
                    source_path = task_path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
                except ValueError:
                    source_path = task_rel
            try:
                historical_validate_task(
                    task,
                    source_path=source_path,
                    source_sha256=task_sha,
                    row_sha256=task_sha,
                    row_task_id=str(task.task_id),
                )
            except ArchivalRetirementError as exc:
                raise MixedRareActionLiveError(str(exc)) from exc
            if (
                task.task_id != request["task_id"]
                or task.metadata.family_id != request["metadata_family_id"]
            ):
                raise MixedRareActionLiveError("accepted task does not reconstruct frozen identity")
            trace = record.get("opening")
            attempts = trace.get("attempts") if isinstance(trace, Mapping) else None
            if (
                not isinstance(trace, Mapping)
                or trace.get("mode") != "llm_required"
                or trace.get("source") != "llm"
                or trace.get("model") != EXPECTED_MODEL
                or trace.get("cache_hit") is not False
                or trace.get("fallback_used") is not False
                or not isinstance(attempts, list)
                or not 1 <= len(attempts) <= MAX_ATTEMPTS_PER_REQUEST
                or trace.get("llm_attempt_count") != len(attempts)
                or any(
                    not isinstance(item, Mapping) or item.get("source") != "llm"
                    for item in attempts
                )
            ):
                raise MixedRareActionLiveError(
                    "accepted trace violates exact-model/no-cache/bounded-live contract"
                )
        records[str(request["request_id"])] = record
    return records


def _initialize_or_resume(
    data_dir: Path, evidence_dir: Path, receipt: Mapping[str, Any], freeze: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    if data_dir.exists() != evidence_dir.exists():
        raise MixedRareActionLiveError("only one live destination exists; refusing unsafe resume")
    if not data_dir.exists():
        data_dir.mkdir(parents=True)
        evidence_dir.mkdir(parents=True)
        _atomic_write(data_dir / "request_freeze.json", _canonical(freeze))
        _atomic_write(data_dir / "authorization_receipt.json", _canonical(receipt))
        _atomic_json(
            data_dir / "run_state.json",
            {
                "schema_version": 1,
                "status": "LIVE_EXECUTION_IN_PROGRESS_EXACT_FREEZE_ONLY",
                "freeze_sha256": EXPECTED_FREEZE_SHA256,
                "authorization_receipt_sha256": _sha(_canonical(receipt)),
                "request_count": EXPECTED_REQUEST_COUNT,
                "max_attempts_per_request": MAX_ATTEMPTS_PER_REQUEST,
                "absolute_live_attempt_ceiling": ABSOLUTE_ATTEMPT_CEILING,
                "no_dynamic_requests": True,
                "no_provider_secret_persisted": True,
            },
        )
        return {}
    raw, _stored_freeze = _read_json_bytes(data_dir / "request_freeze.json")
    if raw != _canonical(freeze) or _sha(raw) != EXPECTED_FREEZE_SHA256:
        raise MixedRareActionLiveError("existing run destination freeze differs; refusing resume")
    raw, stored_receipt = _read_json_bytes(data_dir / "authorization_receipt.json")
    if raw != _canonical(receipt) or stored_receipt != receipt:
        raise MixedRareActionLiveError("existing run authorization differs; refusing resume")
    _, state = _read_json_bytes(data_dir / "run_state.json")
    if (
        state.get("freeze_sha256") != EXPECTED_FREEZE_SHA256
        or state.get("absolute_live_attempt_ceiling") != 150
    ):
        raise MixedRareActionLiveError("existing run state differs; refusing resume")
    return _terminal_records(data_dir, freeze)


def _attempt_count(data_dir: Path) -> int:
    count = 0
    for path in (
        (data_dir / "attempts").glob("*/*.json") if (data_dir / "attempts").exists() else []
    ):
        _read_json_bytes(path)
        count += 1
    if count > ABSOLUTE_ATTEMPT_CEILING:
        raise MixedRareActionLiveError(
            "persisted attempt journal exceeds absolute authorized ceiling"
        )
    return count


def _redaction_check(data_dir: Path, evidence_dir: Path) -> dict[str, Any]:
    """Reject credential/header/env-dump keys while allowing authorization metadata labels."""

    forbidden_keys = {
        "api_key",
        "openai_api_key",
        "openai_key",
        "authorization",
        "headers",
        "environment",
        "env",
    }
    checked = 0
    for base in (data_dir, evidence_dir):
        for path in base.rglob("*"):
            if not path.is_file():
                continue
            checked += 1
            raw = path.read_text(encoding="utf-8")
            try:
                values = [json.loads(raw)]
            except json.JSONDecodeError:
                try:
                    values = [json.loads(line) for line in raw.splitlines() if line]
                except json.JSONDecodeError:
                    raise MixedRareActionLiveError(
                        "non-JSON persisted live artifact blocks redaction validation"
                    ) from None
            pending: list[Any] = list(values)
            while pending:
                value = pending.pop()
                if isinstance(value, Mapping):
                    if forbidden_keys & {str(key).lower() for key in value}:
                        raise MixedRareActionLiveError(
                            "secret/header/environment field found in persisted live artifact"
                        )
                    pending.extend(value.values())
                elif isinstance(value, list):
                    pending.extend(value)
    return {"ok": True, "file_count_checked": checked, "forbidden_keys": sorted(forbidden_keys)}


def _finalize(
    data_dir: Path, evidence_dir: Path, receipt: Mapping[str, Any], freeze: Mapping[str, Any]
) -> dict[str, Any]:
    # Cache records are not candidate evidence and could only create a future cache-hit path.
    shutil.rmtree(data_dir / "opening_cache", ignore_errors=True)
    records = _terminal_records(data_dir, freeze)
    if len(records) != 50:
        raise MixedRareActionLiveError("cannot finalize an incomplete request set")
    accepted = [record for record in records.values() if record["state"] == "ACCEPTED"]
    rejected = [record for record in records.values() if record["state"] == "REJECTED"]
    attempts = _attempt_count(data_dir)
    if attempts > 150:
        raise MixedRareActionLiveError("actual attempt count exceeds authorization")
    action_counts = Counter(record["expected_terminal_action"] for record in accepted)
    level_counts = Counter(record["structural_level"] for record in accepted)
    accepted_tasks = []
    for record in accepted:
        task = CanonicalTask.model_validate_json((data_dir / record["task_path"]).read_bytes())
        accepted_tasks.append(task)
    families = [task.metadata.family_id for task in accepted_tasks]
    if len(families) != len(set(families)):
        raise MixedRareActionLiveError("accepted tasks contain duplicate formal families")
    validation = {
        "schema_version": 1,
        "status": "CPU_SCHEMA_CONTRACT_REPRODUCIBILITY_VALIDATED_PRE_K8_NOT_ADMITTED",
        "accepted_count": len(accepted),
        "rejected_count": len(rejected),
        "task_factory_validated": len(accepted),
        "golden_chain_validated": len(accepted),
        "family_disjoint_from_freeze_firewall": True,
        "family_internal_duplicate_count": 0,
        "actual_accepted_action_counts": dict(sorted(action_counts.items())),
        "actual_accepted_structural_level_counts": dict(sorted(level_counts.items())),
        "reward_v3_k8_eligibility": "UNKNOWN",
        "empirical_learnability": "NOT_MEASURED_NO_K8",
        "admitted": False,
        "gradient_eligible": False,
        "training_authorized": False,
    }
    _atomic_json(evidence_dir / "validation_report.json", validation)
    redaction = _redaction_check(data_dir, evidence_dir)
    summary = {
        "schema_version": 1,
        "status": "GENERATED_CANDIDATE_PRE_K8_NOT_ADMITTED",
        "freeze_sha256": EXPECTED_FREEZE_SHA256,
        "authorization_receipt_sha256": _sha(_canonical(receipt)),
        "intended_request_count": 50,
        "accepted_count": len(accepted),
        "rejected_count": len(rejected),
        "actual_provider_attempt_count": attempts,
        "max_attempts_per_request": 3,
        "absolute_live_attempt_ceiling": 150,
        "actual_accepted_action_counts": dict(sorted(action_counts.items())),
        "actual_accepted_structural_level_counts": dict(sorted(level_counts.items())),
        "resulting_core_plus_accepted_actions": (
            {"Finish": 195, "Escalate": 117, "FinishWithRefusal": 78}
            if len(accepted) == 50
            else "NOT_CLAIMED_INCOMPLETE_ACCEPTANCE"
        ),
        "validation": validation,
        "secret_redaction_check": redaction,
        "k8_started": False,
        "probe_executed": False,
        "cuda": False,
        "training": False,
        "admitted": False,
        "gradient_eligible": False,
        "final_holdout_task_contents_read": False,
        "final_eval_task_contents_read": False,
    }
    _atomic_json(evidence_dir / "generation_summary.json", summary)
    _atomic_json(
        data_dir / "run_state.json",
        {**_read_json_bytes(data_dir / "run_state.json")[1], "status": "COMPLETE"},
    )
    ledger: dict[str, str] = {}
    for base, prefix in ((data_dir, "data"), (evidence_dir, "evidence")):
        for path in sorted(base.rglob("*")):
            if path.is_file() and path.name != "hashes.json":
                ledger[f"{prefix}/{path.relative_to(base).as_posix()}"] = _file_sha(path)
    _atomic_json(evidence_dir / "hashes.json", ledger)
    return summary


def validate_persisted_run(
    data_dir: Path = DEFAULT_DATA_DIR, evidence_dir: Path = DEFAULT_EVIDENCE_DIR
) -> dict[str, Any]:
    """CPU-only contract/ledger validator; makes no provider call."""

    receipt, freeze, _ = _require_authorization(AUTHORIZATION_RECEIPT_PATH)
    records = _terminal_records(data_dir, freeze)
    if len(records) != 50:
        raise MixedRareActionLiveError("persisted run is incomplete")
    _, summary = _read_json_bytes(evidence_dir / "generation_summary.json")
    if summary.get("authorization_receipt_sha256") != _sha(_canonical(receipt)):
        raise MixedRareActionLiveError("summary authorization binding drifted")
    _, ledger = _read_json_bytes(evidence_dir / "hashes.json")
    expected: dict[str, str] = {}
    for base, prefix in ((data_dir, "data"), (evidence_dir, "evidence")):
        for path in sorted(base.rglob("*")):
            if path.is_file() and path.name != "hashes.json":
                expected[f"{prefix}/{path.relative_to(base).as_posix()}"] = _file_sha(path)
    if ledger != expected:
        raise MixedRareActionLiveError("persisted live ledger is incomplete or stale")
    _redaction_check(data_dir, evidence_dir)
    if _attempt_count(data_dir) != summary.get("actual_provider_attempt_count"):
        raise MixedRareActionLiveError(
            "provider attempt accounting does not match atomic attempt journal"
        )
    return summary


def execute(
    *,
    receipt_path: Path = AUTHORIZATION_RECEIPT_PATH,
    data_dir: Path = DEFAULT_DATA_DIR,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
) -> dict[str, Any]:
    """Execute only unfinished exact requests, atomically persisting every terminal record."""

    zero_call_preflight(receipt_path)
    receipt, freeze, _ = _require_authorization(receipt_path)
    lock = _acquire_lock(data_dir)
    try:
        terminal = _initialize_or_resume(data_dir, evidence_dir, receipt, freeze)
        if len(terminal) == 50:
            if (evidence_dir / "generation_summary.json").is_file():
                return validate_persisted_run(data_dir, evidence_dir)
            return _finalize(data_dir, evidence_dir, receipt, freeze)
        for request in freeze["requests"]:
            request_id = str(request["request_id"])
            if request_id in terminal:
                continue
            if _attempt_count(data_dir) >= ABSOLUTE_ATTEMPT_CEILING:
                raise MixedRareActionLiveError(
                    "absolute live attempt ceiling reached before request"
                )
            try:
                with (
                    _live_opening_env(data_dir / "opening_cache"),
                    _attempt_journal(request, data_dir / "attempts"),
                ):
                    task, trace = _build_live_task(request)
                record = {
                    "schema_version": 1,
                    "request_id": request_id,
                    "request_sha256": _sha(_canonical(request)),
                    "state": "ACCEPTED",
                    "task_id": task.task_id,
                    "metadata_family_id": task.metadata.family_id,
                    "task_type": task.task_type,
                    "expected_terminal_action": task.metadata.expected_terminal_action,
                    "structural_level": request["structural_level"],
                    "opening": _sanitized_trace(trace),
                    "candidate_status": "GENERATED_CANDIDATE_PRE_K8_NOT_ADMITTED",
                    "reward_v3_k8_eligibility": "UNKNOWN",
                    "empirical_learnability": "NOT_MEASURED_NO_K8",
                }
                _persist_terminal_request(data_dir, record, task)
            except Exception as exc:
                attempts = _attempt_count(data_dir)
                record = {
                    "schema_version": 1,
                    "request_id": request_id,
                    "request_sha256": _sha(_canonical(request)),
                    "state": "REJECTED",
                    "task_id": request["task_id"],
                    "metadata_family_id": request["metadata_family_id"],
                    "task_type": request["cell"]["task_type"],
                    "expected_terminal_action": request["cell"]["expected_terminal_action"],
                    "structural_level": request["structural_level"],
                    "failure_type": type(exc).__name__,
                    "failure_category": getattr(exc, "category", "unknown"),
                    "attempts_recorded_for_request": len(
                        list((data_dir / "attempts" / request_id).glob("*.json"))
                    ),
                    "candidate_status": "GENERATED_CANDIDATE_PRE_K8_NOT_ADMITTED",
                    "reward_v3_k8_eligibility": "UNKNOWN",
                    "empirical_learnability": "NOT_MEASURED_NO_K8",
                }
                _persist_terminal_request(data_dir, record)
                # Fatal credential/model/config failures cannot improve on later requests;
                # persist then stop without spending further authorization.
                if (
                    getattr(exc, "category", None) == "fatal"
                    or attempts >= ABSOLUTE_ATTEMPT_CEILING
                ):
                    raise MixedRareActionLiveError(
                        "live request rejected; persisted terminal record and stopped"
                    ) from None
        return _finalize(data_dir, evidence_dir, receipt, freeze)
    finally:
        lock.unlink(missing_ok=True)


def cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Authorized exact C live candidate executor")
    parser.add_argument("--write-authorization-receipt", action="store_true")
    parser.add_argument("--zero-call-preflight", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args(argv)
    if args.write_authorization_receipt:
        print(
            json.dumps(
                {"authorization_receipt_sha256": write_authorization_receipt()}, sort_keys=True
            )
        )
    elif args.zero_call_preflight:
        print(json.dumps(zero_call_preflight(), sort_keys=True))
    elif args.execute:
        print(json.dumps(execute(), sort_keys=True))
    elif args.validate:
        print(json.dumps(validate_persisted_run(), sort_keys=True))
    else:
        parser.error("choose one operation")
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
