"""Owner-gated S2.4 simulator-smoke interface.

All public validation functions are CPU-only.  The real runner accepts an
injected deployment adapter only after receipt, CLI acknowledgement, environment,
commit, packet, model, simulator, and exact schedule identities have matched.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from phase6.plan030_s24_simulator_smoke_freeze import (
    DEFAULT_DATA_DIR,
    DEFAULT_SOURCE_DIR,
    TASK_COUNT,
    build_smoke_freeze,
    canonical,
    sha,
)
from phase6.plan030_s24_simulator_smoke_report import (
    SmokeReportError,
    materialize_episode_artifacts,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
OWNER_ENV = "PLAN030_S24_SIMULATOR_SMOKE_OWNER_APPROVAL"
OWNER_STATUS = "OWNER_APPROVED_PLAN030_S24_SIMULATOR_SMOKE"
APPROVAL_SCOPE = "ONE_FROZEN_EPISODE_PER_SELECTED_TASK_NO_TRAINING_NO_ADMISSION"


class SmokeExecutorError(RuntimeError):
    """Owner gate or CPU preflight failure."""


def _file_sha(path: Path) -> str:
    if not path.is_file():
        raise SmokeExecutorError(f"required file missing: {path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _object(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise SmokeExecutorError(f"{label} must be a JSON object")
    return value


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value)
    )


def _identity(value: Any, label: str) -> dict[str, Any]:
    identity = _object(value, label)
    if not isinstance(identity.get("id"), str) or not identity["id"]:
        raise SmokeExecutorError(f"{label}.id must be non-empty")
    digest = identity.get("sha256")
    if not _is_sha256(digest):
        raise SmokeExecutorError(f"{label}.sha256 must be a lowercase SHA-256")
    return identity


def _checkout_is_clean() -> bool:
    result = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return result.returncode == 0 and not result.stdout.strip()


def _validate_current_commit(commit: str) -> None:
    if len(commit) != 40 or any(char not in "0123456789abcdef" for char in commit):
        raise SmokeExecutorError("implementation commit must be a full lowercase SHA-1")
    if _current_commit() != commit:
        raise SmokeExecutorError(
            "current checkout does not match receipt-bound implementation commit"
        )
    if not _checkout_is_clean():
        raise SmokeExecutorError("current checkout is dirty; refusing owner-gated execution")


def _load_receipt(path: Path, *, expected_sha256: str) -> dict[str, Any]:
    if not _is_sha256(expected_sha256):
        raise SmokeExecutorError("approval receipt SHA-256 must be lowercase and exact")
    if _file_sha(path) != expected_sha256:
        raise SmokeExecutorError("approval receipt does not match caller-supplied SHA-256")
    try:
        value = json.loads(path.read_bytes())
    except (OSError, json.JSONDecodeError) as exc:
        raise SmokeExecutorError(f"invalid approval receipt: {path}") from exc
    receipt = _object(value, "approval receipt")
    # Receipts bind identities, not credentials.  Reject credential-like fields
    # rather than echoing their values into logs/errors.
    forbidden = {"token", "secret", "api_key", "apikey", "password", "credential"}
    if any(str(key).lower() in forbidden for key in receipt):
        raise SmokeExecutorError("approval receipt must not contain token/key/secret contents")
    return receipt


def _validate_freeze(freeze: Mapping[str, Any]) -> None:
    contract = dict(freeze)
    recorded = contract.pop("freeze_sha256", None)
    if not isinstance(recorded, str) or sha(canonical(contract)) != recorded:
        raise SmokeExecutorError("freeze contract hash mismatch")
    schedule = contract.get("schedule")
    if not isinstance(schedule, list) or len(schedule) != TASK_COUNT:
        raise SmokeExecutorError("freeze schedule is not exactly 20 tasks")
    ids = [row.get("episode_id") for row in schedule if isinstance(row, Mapping)]
    task_ids = [row.get("task_id") for row in schedule if isinstance(row, Mapping)]
    if len(ids) != TASK_COUNT or len(set(ids)) != TASK_COUNT or len(set(task_ids)) != TASK_COUNT:
        raise SmokeExecutorError("freeze schedule has duplicate or malformed identities")
    if any(
        row.get("expected_terminal") != "FinishWithRefusal"
        for row in schedule
        if isinstance(row, Mapping)
    ):
        raise SmokeExecutorError("freeze schedule contains non-FWR terminal")


def validate_owner_execution_gate(
    *,
    acknowledged: bool,
    environment_approved: bool,
    approval_receipt: Path,
    approval_receipt_sha256: str,
    freeze: Mapping[str, Any],
    commit: str,
    packet_path: Path,
    model_identity: Mapping[str, Any],
    simulator_identity: Mapping[str, Any],
    model_loader: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """Validate every authorization identity before calling ``model_loader``.

    CLI/env flags are necessary but insufficient: the signed/written receipt
    must bind this exact commit, packet digest, freeze digest, 20-task count,
    and agent/simulator identity declarations.
    """

    if not acknowledged:
        raise SmokeExecutorError("missing explicit --i-have-owner-approval acknowledgement")
    if not environment_approved:
        raise SmokeExecutorError(f"missing {OWNER_ENV}=1 environment gate")
    _validate_current_commit(commit)
    _validate_freeze(freeze)
    receipt = _load_receipt(approval_receipt, expected_sha256=approval_receipt_sha256)
    expected_model = _identity(dict(model_identity), "model identity")
    expected_simulator = _identity(dict(simulator_identity), "simulator identity")
    required = {
        "status": OWNER_STATUS,
        "commit": commit,
        "packet_sha256": _file_sha(packet_path),
        "freeze_sha256": freeze["freeze_sha256"],
        "task_count": TASK_COUNT,
        "scope": APPROVAL_SCOPE,
        "model_identity": expected_model,
        "simulator_identity": expected_simulator,
    }
    for field, expected in required.items():
        if receipt.get(field) != expected:
            raise SmokeExecutorError(f"approval receipt does not bind exact {field}")
    if model_loader is not None:
        # The only model-loader call site.  Every guard above precedes it.
        model_loader()
    return {
        "receipt_sha256": approval_receipt_sha256,
        "approval_receipt_sha256": approval_receipt_sha256,
        "packet_sha256": _file_sha(packet_path),
        "freeze_sha256": str(freeze["freeze_sha256"]),
        "commit": commit,
        "task_count": TASK_COUNT,
        "model_identity": expected_model,
        "simulator_identity": expected_simulator,
    }


def host_preflight(
    *,
    freeze: Mapping[str, Any],
    commit: str,
    approval_receipt: Path,
    approval_receipt_sha256: str,
    packet_path: Path,
    model_identity: Mapping[str, Any],
    simulator_identity: Mapping[str, Any],
    source_dir: Path = DEFAULT_SOURCE_DIR,
) -> dict[str, Any]:
    """CPU preflight: rederive source/freeze/schedule then validate receipt.

    It intentionally has no GPU, vLLM, transformers, simulator, or model import.
    """

    recomputed = build_smoke_freeze(source_dir)
    if recomputed != dict(freeze):
        raise SmokeExecutorError("provided freeze does not exactly match verified source selection")
    identity = validate_owner_execution_gate(
        acknowledged=True,
        environment_approved=True,
        approval_receipt=approval_receipt,
        approval_receipt_sha256=approval_receipt_sha256,
        freeze=freeze,
        commit=commit,
        packet_path=packet_path,
        model_identity=model_identity,
        simulator_identity=simulator_identity,
    )
    return {
        "status": "PASS_CPU_PREFLIGHT_NOT_AUTHORIZATION_TO_EXECUTE",
        "source_verified": True,
        "schedule_verified": TASK_COUNT,
        "external_provider_calls": 0,
        "provider_fallback_count": 0,
        **identity,
    }


def run_smoke(
    *,
    freeze: Mapping[str, Any],
    commit: str,
    approval_receipt: Path,
    approval_receipt_sha256: str,
    packet_path: Path,
    model_identity: Mapping[str, Any],
    simulator_identity: Mapping[str, Any],
    acknowledged: bool,
    environment_approved: bool,
    artifact_root: Path,
    model_loader: Callable[[], Any],
    episode_runner: Callable[[Mapping[str, Any]], Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Run exactly one deployment-owned episode per frozen row after all gates.

    Runtime/model imports must live inside the caller's ``model_loader`` and
    deployment adapter; this module deliberately does not provide a free-rollout
    path. Every adapter result must contain an ``events`` sequence in the closed
    transcript schema. The executor, not the adapter, atomically materializes
    its canonical transcript and derived evidence under ``artifact_root``.
    """

    identity = validate_owner_execution_gate(
        acknowledged=acknowledged,
        environment_approved=environment_approved,
        approval_receipt=approval_receipt,
        approval_receipt_sha256=approval_receipt_sha256,
        freeze=freeze,
        commit=commit,
        packet_path=packet_path,
        model_identity=model_identity,
        simulator_identity=simulator_identity,
        model_loader=model_loader,
    )
    runtime_results = [dict(episode_runner(row)) for row in freeze["schedule"]]
    if len(runtime_results) != TASK_COUNT:
        raise SmokeExecutorError("runtime did not return exactly 20 one-shot episode records")
    bound_identity = {
        "commit": identity["commit"],
        "freeze_sha256": identity["freeze_sha256"],
        "packet_sha256": identity["packet_sha256"],
        "approval_identity": identity["approval_receipt_sha256"],
        "approval_receipt_sha256": identity["approval_receipt_sha256"],
        "model_identity": identity["model_identity"],
        "simulator_identity": identity["simulator_identity"],
    }
    results: list[dict[str, Any]] = []
    for schedule_row, runtime_result in zip(freeze["schedule"], runtime_results, strict=True):
        if not isinstance(schedule_row, Mapping):
            raise SmokeExecutorError("freeze schedule row is not an object")
        supplied = runtime_result.get("identity", {})
        if not isinstance(supplied, Mapping):
            raise SmokeExecutorError("runtime episode identity must be an object")
        for field, expected in bound_identity.items():
            if field in supplied and supplied[field] != expected:
                raise SmokeExecutorError(f"runtime episode identity drift: {field}")
        events = runtime_result.get("events")
        if not isinstance(events, Sequence) or isinstance(events, (str, bytes, bytearray)):
            raise SmokeExecutorError("runtime episode must provide a transcript event sequence")
        try:
            transcript_ref, transcript_sha, evidence_ref, evidence_sha, evidence = (
                materialize_episode_artifacts(
                    artifact_root=artifact_root,
                    schedule_row=schedule_row,
                    events=[dict(event) for event in events],
                )
            )
        except (SmokeReportError, TypeError, ValueError) as exc:
            raise SmokeExecutorError(
                "runtime episode artifacts are invalid or conflicting"
            ) from exc
        results.append(
            {
                **{
                    key: schedule_row[key]
                    for key in (
                        "episode_id",
                        "task_id",
                        "selection_rank",
                        "semantic_family",
                        "surface_id",
                        "surface_mechanism",
                        "source_path",
                        "canonical_task_sha256",
                        "source_file_sha256",
                        "selection_score_sha256",
                    )
                },
                "schema_version": 2,
                "transcript_ref": transcript_ref,
                "transcript_sha256": transcript_sha,
                "evidence_ref": evidence_ref,
                "evidence_sha256": evidence_sha,
                "expected_terminal": schedule_row["expected_terminal"],
                "observed_terminal": evidence["observed_terminal"],
                "strict_success": evidence["strict_success"],
                "mismatch_reason": evidence["mismatch_reason"],
                "provider_fallback_count": evidence["provider_fallback_count"],
                "external_provider_call_count": evidence["provider_call_count"],
                "hidden_truth_leak": evidence["hidden_truth_leak"],
                "structured_tool_events": evidence["tool_result_ledger"],
                "first_refusal_evidence": evidence["first_golden_refusal_observation"],
                "identity": {**dict(supplied), **bound_identity},
            }
        )
    return results


def _current_commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=False
    )
    if result.returncode != 0:
        raise SmokeExecutorError("cannot read current git commit")
    return result.stdout.strip()


def _read_freeze(path: Path) -> dict[str, Any]:
    try:
        return _object(json.loads(path.read_bytes()), "freeze")
    except (OSError, json.JSONDecodeError) as exc:
        raise SmokeExecutorError(f"invalid freeze file: {path}") from exc


def cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    pre = sub.add_parser("host-preflight", help="CPU identity validation; no model load")
    pre.add_argument("--freeze", type=Path, default=DEFAULT_DATA_DIR / "smoke_freeze.json")
    pre.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    pre.add_argument("--approval-receipt", type=Path, required=True)
    pre.add_argument("--approval-receipt-sha256", required=True)
    pre.add_argument("--packet", type=Path, required=True)
    pre.add_argument("--model-identity", required=True)
    pre.add_argument("--simulator-identity", required=True)
    run = sub.add_parser("run-smoke", help="owner-gated deployment adapter entrypoint")
    for arg in (
        "--freeze",
        "--approval-receipt",
        "--approval-receipt-sha256",
        "--packet",
        "--model-identity",
        "--simulator-identity",
    ):
        run.add_argument(
            arg,
            type=Path if arg in {"--freeze", "--approval-receipt", "--packet"} else str,
            required=arg != "--freeze",
        )
    run.set_defaults(freeze=DEFAULT_DATA_DIR / "smoke_freeze.json")
    run.add_argument("--i-have-owner-approval", action="store_true")
    args = parser.parse_args(argv)
    freeze = _read_freeze(args.freeze)
    try:
        model = json.loads(args.model_identity)
        simulator = json.loads(args.simulator_identity)
    except json.JSONDecodeError as exc:
        raise SmokeExecutorError("identity arguments must be JSON objects") from exc
    if args.command == "host-preflight":
        print(
            json.dumps(
                host_preflight(
                    freeze=freeze,
                    commit=_current_commit(),
                    approval_receipt=args.approval_receipt,
                    approval_receipt_sha256=args.approval_receipt_sha256,
                    packet_path=args.packet,
                    model_identity=model,
                    simulator_identity=simulator,
                    source_dir=args.source_dir,
                ),
                sort_keys=True,
            )
        )
        return 0
    validate_owner_execution_gate(
        acknowledged=args.i_have_owner_approval,
        environment_approved=os.getenv(OWNER_ENV) == "1",
        approval_receipt=args.approval_receipt,
        approval_receipt_sha256=args.approval_receipt_sha256,
        freeze=freeze,
        commit=_current_commit(),
        packet_path=args.packet,
        model_identity=model,
        simulator_identity=simulator,
    )
    raise SmokeExecutorError(
        "no deployment adapter is bundled; stop after CPU preflight unless owner supplies one"
    )


if __name__ == "__main__":
    raise SystemExit(cli())
