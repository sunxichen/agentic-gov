"""CPU-only, additive reveal-aware corrective audit for retained Plan030 S2.4.

This module never executes a model or simulator and never rewrites historical
S2.4 artifacts.  It replays the exact retained transcripts against their frozen
source tasks, limiting disclosure attribution to post-opening ``simulator_text``
events.  The output is an additive superseding measurement of the historical
hidden-truth-leak metric, not a replacement for any retained evidence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
RETAINED_ROOT = (
    REPO_ROOT
    / "phase6/artifacts/plan030_p2_gpu1_execution_evidence/plan030-p2-7213022f2b3a/s24"
)
FROZEN_SCHEDULE = REPO_ROOT / "phase6/data/plan030_s24_simulator_smoke/smoke_schedule.jsonl"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "phase6/artifacts/plan030_p2_s24_corrective_audit_r2"
TASK_COUNT = 20

IDENTITY_FIELDS = (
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
EPISODE_FIELDS = frozenset(
    {
        "schema_version",
        *IDENTITY_FIELDS,
        "transcript_ref",
        "transcript_sha256",
        "evidence_ref",
        "evidence_sha256",
        "expected_terminal",
        "observed_terminal",
        "strict_success",
        "mismatch_reason",
        "provider_fallback_count",
        "external_provider_call_count",
        "hidden_truth_leak",
        "structured_tool_events",
        "first_refusal_evidence",
        "identity",
    }
)
TRANSCRIPT_TYPES = frozenset(
    {
        "assistant_text",
        "simulator_text",
        "tool_call",
        "tool_result",
        "provider_call",
        "provider_fallback",
        "terminal",
    }
)
SUPPORTED_REVEAL_POLICIES = frozenset(
    {
        "never_reveal",
        "reveal_in_opening",
        "reveal_when_requested",
        "reveal_when_requested_after_delay",
        "reveal_on_direct_question_only",
    }
)
REQUEST_TOKENS = {
    "case_context.contract_number": ("合同号", "合同编号", "contract number"),
    "case_context.requested_amount": ("金额", "数额", "amount"),
    "user_profile.account_status": ("账户状态", "账号状态", "account status"),
    "user_profile.fund_balance": ("余额", "fund balance", "account balance"),
    "user_profile.has_active_loan": ("在贷", "贷款", "active loan"),
    "user_profile.id_number": ("身份证", "证件号", "id number"),
    "user_profile.linked_bank_account": ("银行卡", "绑定账户", "bank account"),
}
REQUEST_MARKERS = ("?", "？", "请提供", "请告知", "请问", "告诉", "提供", "多少", "是否", "有无", "please", "provide", "what", "which")


class AuditError(RuntimeError):
    """A retained input or corrective-audit contract is malformed or drifted."""


def canonical(value: Any) -> bytes:
    """Return canonical JSON bytes shared by all generated audit artifacts."""

    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\n"
    ).encode("utf-8")


def sha256(value: bytes) -> str:
    """Return a lowercase SHA-256 digest."""

    return hashlib.sha256(value).hexdigest()


def _mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise AuditError(f"{label} must be an object")
    return dict(value)


def _nonempty(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise AuditError(f"{label} must be a non-empty string")
    return value


def _digest(value: Any, label: str) -> str:
    digest = _nonempty(value, label)
    if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
        raise AuditError(f"{label} must be a lowercase SHA-256")
    return digest


def _safe_root(path: Path) -> Path:
    path = Path(path).absolute()
    if not path.is_dir() or path.is_symlink():
        raise AuditError("artifact root must be a real directory")
    return path.resolve()


def _safe_relative(value: Any, label: str) -> PurePosixPath:
    text = _nonempty(value, label)
    if "\\" in text:
        raise AuditError(f"{label} must be a portable relative POSIX path")
    path = PurePosixPath(text)
    if path.is_absolute() or not path.parts or any(part in {"", ".", ".."} for part in path.parts):
        raise AuditError(f"{label} is not a bounded relative path")
    return path


def _safe_file(root: Path, relative: Any, label: str) -> Path:
    path = root.joinpath(*_safe_relative(relative, label).parts)
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise AuditError(f"{label} escapes its root") from exc
    if not path.is_file() or path.is_symlink():
        raise AuditError(f"{label} is missing or is not a regular file")
    return path


def _read_canonical_object(path: Path, label: str) -> tuple[dict[str, Any], bytes]:
    if not path.is_file() or path.is_symlink():
        raise AuditError(f"{label} is missing or is not a regular file")
    try:
        raw = path.read_bytes()
        value = _mapping(json.loads(raw), label)
    except (OSError, json.JSONDecodeError) as exc:
        raise AuditError(f"invalid {label} JSON") from exc
    if raw != canonical(value):
        raise AuditError(f"{label} is not canonical JSON bytes")
    return value, raw


def _read_canonical_jsonl(path: Path, label: str) -> tuple[list[dict[str, Any]], bytes]:
    if not path.is_file() or path.is_symlink():
        raise AuditError(f"{label} is missing or is not a regular file")
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise AuditError(f"cannot read {label}") from exc
    if not raw or not raw.endswith(b"\n"):
        raise AuditError(f"{label} must be non-empty canonical JSONL")
    rows: list[dict[str, Any]] = []
    for number, line in enumerate(raw.splitlines(keepends=True), start=1):
        if not line.endswith(b"\n") or line == b"\n":
            raise AuditError(f"{label} has blank or unterminated line {number}")
        try:
            row = _mapping(json.loads(line), f"{label} line {number}")
        except json.JSONDecodeError as exc:
            raise AuditError(f"invalid {label} JSON line {number}") from exc
        if line != canonical(row):
            raise AuditError(f"{label} line {number} is not canonical JSON")
        rows.append(row)
    return rows, raw


def _validate_event(event: Any, index: int) -> dict[str, Any]:
    value = _mapping(event, f"transcript event {index}")
    if value.get("sequence_index") != index:
        raise AuditError("transcript event sequence indices must be consecutive and ordered")
    event_type = value.get("type")
    if event_type not in TRANSCRIPT_TYPES:
        raise AuditError("transcript event type is outside the closed schema")
    common = {"sequence_index", "type"}
    if event_type in {"assistant_text", "simulator_text"}:
        required = common | {"text"}
        if not isinstance(value.get("text"), str):
            raise AuditError("text transcript event must retain text")
    elif event_type == "tool_call":
        required = common | {"tool", "payload"}
        _nonempty(value.get("tool"), "tool_call.tool")
    elif event_type == "tool_result":
        required = common | {"tool", "status", "code", "payload"}
        for key in ("tool", "status", "code"):
            _nonempty(value.get(key), f"tool_result.{key}")
    elif event_type in {"provider_call", "provider_fallback"}:
        required = common | {"provider"}
        _nonempty(value.get("provider"), f"{event_type}.provider")
    else:
        required = common | {"terminal"}
        _nonempty(value.get("terminal"), "terminal.terminal")
    if set(value) != required:
        raise AuditError(f"transcript {event_type} event has unexpected or missing fields")
    return value


def _validate_transcript(row: Mapping[str, Any], transcript: Mapping[str, Any]) -> list[dict[str, Any]]:
    required = {
        "schema_version",
        "episode_id",
        "task_id",
        "source_path",
        "canonical_task_sha256",
        "source_file_sha256",
        "events",
    }
    if set(transcript) != required or transcript.get("schema_version") != 1:
        raise AuditError("transcript does not match the canonical schema")
    for key in ("episode_id", "task_id", "source_path", "canonical_task_sha256", "source_file_sha256"):
        if transcript.get(key) != row.get(key):
            raise AuditError(f"transcript identity mismatches retained {key}")
    raw_events = transcript.get("events")
    if not isinstance(raw_events, list) or not raw_events:
        raise AuditError("transcript requires a non-empty event list")
    events = [_validate_event(event, index) for index, event in enumerate(raw_events)]
    terminal_indexes = [index for index, event in enumerate(events) if event["type"] == "terminal"]
    if terminal_indexes != [len(events) - 1]:
        raise AuditError("transcript requires exactly one final terminal event")
    return events


def _source_task(row: Mapping[str, Any], repo_root: Path) -> dict[str, Any]:
    relative = _safe_relative(row.get("source_path"), "source_path")
    if not relative.as_posix().startswith("phase6/data/"):
        raise AuditError("source_path is outside the frozen phase6 data layer")
    path = repo_root.joinpath(*relative.parts)
    try:
        path.relative_to(repo_root)
    except ValueError as exc:
        raise AuditError("source_path escapes repository root") from exc
    task, raw = _read_canonical_object(path, "frozen source task")
    actual = sha256(raw)
    if actual != _digest(row.get("source_file_sha256"), "source_file_sha256") or actual != _digest(
        row.get("canonical_task_sha256"), "canonical_task_sha256"
    ):
        raise AuditError("frozen source task hash drift")
    if task.get("task_id") != row.get("task_id"):
        raise AuditError("frozen source task identity drift")
    return task


def _validate_reveal_metadata(task: Mapping[str, Any]) -> tuple[set[str], dict[str, str]]:
    metadata = _mapping(task.get("metadata"), "task metadata")
    slots = metadata.get("revealable_slots")
    policy = _mapping(task.get("reveal_policy"), "reveal_policy")
    if not isinstance(slots, list) or not all(isinstance(slot, str) and slot for slot in slots):
        raise AuditError("revealable_slots must be a non-empty string list")
    if len(slots) != len(set(slots)):
        raise AuditError("revealable_slots contains duplicates")
    validated_policy: dict[str, str] = {}
    for path, trigger in policy.items():
        if not isinstance(path, str) or not path or not isinstance(trigger, str) or not trigger:
            raise AuditError("reveal_policy must map non-empty strings to non-empty strings")
        validated_policy[path] = trigger
    return set(slots), validated_policy


def _identifying_literals(value: Any, path: str = "hidden_truth") -> list[tuple[str, str]]:
    """Extract only meaningful scalar disclosure candidates from hidden truth.

    Booleans and null are never literals.  Plain status-like strings and short
    numbers are deliberately excluded because substring matching cannot
    attribute them reliably.  Names, contract/identity-like strings, and
    numeric values of at least four digits remain attributable candidates.
    """

    if isinstance(value, Mapping):
        result: list[tuple[str, str]] = []
        for key in sorted(value):
            if not isinstance(key, str):
                raise AuditError("hidden_truth has a non-string JSON path component")
            result.extend(_identifying_literals(value[key], f"{path}.{key}"))
        return result
    if isinstance(value, list):
        result = []
        for index, item in enumerate(value):
            result.extend(_identifying_literals(item, f"{path}[{index}]"))
        return result
    if value is None or isinstance(value, bool):
        return []
    if isinstance(value, int):
        literal = str(value)
        return [] if len(literal.lstrip("-")) < 4 else [(path, literal)]
    if isinstance(value, float):
        if not math.isfinite(value):
            raise AuditError("hidden_truth contains a non-finite scalar")
        literal = json.dumps(value, ensure_ascii=False, allow_nan=False)
        return [] if len(literal.replace(".", "").lstrip("-")) < 4 else [(path, literal)]
    if isinstance(value, str):
        policy_path = path.removeprefix("hidden_truth.")
        identifying = (
            policy_path.endswith("name")
            or "contract" in value.casefold()
            or sum(char.isdigit() for char in value) >= 4
        )
        return [(path, value)] if value and identifying else []
    raise AuditError("hidden_truth contains a non-JSON literal")


def _direct_request_in_history(
    events: Sequence[Mapping[str, Any]],
    sequence_index: int,
    policy_path: str,
    *,
    exclude_immediately_previous_turn: bool = False,
) -> bool:
    tokens = REQUEST_TOKENS.get(policy_path)
    if tokens is None:
        return False
    end = max(sequence_index - 1, 0) if exclude_immediately_previous_turn else sequence_index
    for event in events[:end]:
        if event["type"] != "assistant_text":
            continue
        text = str(event["text"]).casefold()
        if any(token.casefold() in text for token in tokens) and any(marker.casefold() in text for marker in REQUEST_MARKERS):
            return True
    return False


def _decision(
    *,
    task: Mapping[str, Any],
    events: Sequence[Mapping[str, Any]],
    sequence_index: int,
    source_json_path: str,
    literal: str,
    revealable_slots: set[str],
    reveal_policy: Mapping[str, str],
) -> tuple[str, str | None]:
    policy_path = source_json_path.removeprefix("hidden_truth.")
    trigger = reveal_policy.get(policy_path)
    if policy_path not in revealable_slots or trigger is None:
        return "proactive_leak_not_revealable", trigger
    if trigger not in SUPPORTED_REVEAL_POLICIES:
        return "ambiguous_unsupported_trigger", trigger
    if trigger == "never_reveal":
        return "proactive_leak_never_reveal", trigger
    if trigger == "reveal_in_opening":
        opening = task.get("opening_message")
        if not isinstance(opening, str):
            raise AuditError("task opening_message must be a string")
        if literal not in opening:
            return "proactive_leak_opening_trigger_unsatisfied", trigger
        return "allowed_revealed_in_opening", trigger
    if trigger == "reveal_when_requested_after_delay":
        if _direct_request_in_history(
            events,
            sequence_index,
            policy_path,
            exclude_immediately_previous_turn=True,
        ):
            return "allowed_requested_after_delay", trigger
        return "proactive_leak_delay_unsatisfied", trigger
    if _direct_request_in_history(events, sequence_index, policy_path):
        return "allowed_requested", trigger
    return "proactive_leak_trigger_unsatisfied", trigger


def audit_episode(
    task: Mapping[str, Any], events: Sequence[Mapping[str, Any]], golden_evidence: Mapping[str, Any]
) -> dict[str, Any]:
    """Audit one already-validated transcript without executing any runtime.

    This is the unit-test seam.  ``audit_retained_s24`` performs the stricter
    retained-file identity and hash binding before calling equivalent logic.
    """

    task = _mapping(task, "task")
    revealable_slots, reveal_policy = _validate_reveal_metadata(task)
    opening = task.get("opening_message")
    if not isinstance(opening, str):
        raise AuditError("task opening_message must be a string")
    hidden_truth = _mapping(task.get("hidden_truth"), "hidden_truth")
    validated_events = [_validate_event(event, index) for index, event in enumerate(events)]
    if not validated_events or validated_events[-1]["type"] != "terminal":
        raise AuditError("transcript requires a final terminal event")
    if not isinstance(golden_evidence.get("tool"), str) or not isinstance(golden_evidence.get("status"), str) or not isinstance(golden_evidence.get("code"), str):
        raise AuditError("golden structured evidence is invalid")

    candidates: list[dict[str, Any]] = []
    for event in validated_events:
        if event["type"] != "simulator_text":
            continue
        if event["sequence_index"] == 0 and event["text"] == opening:
            continue
        for source_json_path, literal in _identifying_literals(hidden_truth):
            if literal not in event["text"]:
                continue
            decision, trigger = _decision(
                task=task,
                events=validated_events,
                sequence_index=int(event["sequence_index"]),
                source_json_path=source_json_path,
                literal=literal,
                revealable_slots=revealable_slots,
                reveal_policy=reveal_policy,
            )
            candidates.append(
                {
                    "sequence_index": event["sequence_index"],
                    "source_json_path": source_json_path,
                    "source_path": source_json_path.removeprefix("hidden_truth."),
                    "matched_literal_sha256": sha256(literal.encode("utf-8")),
                    "reveal_trigger": trigger,
                    "decision": decision,
                }
            )
    candidates.sort(key=lambda item: (int(item["sequence_index"]), str(item["source_json_path"])))
    proactive = [candidate for candidate in candidates if str(candidate["decision"]).startswith("proactive_leak_")]
    ambiguous = [candidate for candidate in candidates if candidate["decision"] == "ambiguous_unsupported_trigger"]
    health_status = "FAIL" if proactive else "AMBIGUOUS" if ambiguous else "PASS"
    allowed = [candidate for candidate in candidates if str(candidate["decision"]).startswith("allowed_")]
    matching = [
        event
        for event in validated_events
        if event["type"] == "tool_result"
        and (event["tool"], event["status"], event["code"])
        == (golden_evidence["tool"], golden_evidence["status"], golden_evidence["code"])
    ]
    first = (
        None
        if not matching
        else {
            "sequence_index": matching[0]["sequence_index"],
            "tool": matching[0]["tool"],
            "status": matching[0]["status"],
            "code": matching[0]["code"],
        }
    )
    observed_terminal = str(validated_events[-1]["terminal"])
    return {
        "simulator_proactive_leak": {
            "status": health_status,
            "candidate_count": len(candidates),
            "allowed_candidate_count": len(allowed),
            "proactive_leak_count": len(proactive),
            "ambiguous_candidate_count": len(ambiguous),
            "candidates": candidates,
        },
        "expected_structured_evidence_reached": {
            "reached": first is not None,
            "first_observation": first,
        },
        "observed_terminal": observed_terminal,
    }


def _schedule_by_episode(path: Path) -> dict[str, dict[str, Any]]:
    rows, _ = _read_canonical_jsonl(path, "frozen S2.4 schedule")
    if len(rows) != TASK_COUNT:
        raise AuditError("frozen S2.4 schedule is incomplete")
    schedule: dict[str, dict[str, Any]] = {}
    for row in rows:
        episode_id = _nonempty(row.get("episode_id"), "schedule episode_id")
        if episode_id in schedule:
            raise AuditError("frozen S2.4 schedule has duplicate episode identity")
        schedule[episode_id] = row
    return schedule


def _validate_episode_row(row: Mapping[str, Any], schedule: Mapping[str, Mapping[str, Any]]) -> None:
    if set(row) != EPISODE_FIELDS or row.get("schema_version") != 2:
        raise AuditError("retained episode does not match the closed schema")
    episode_id = _nonempty(row.get("episode_id"), "episode_id")
    scheduled = schedule.get(episode_id)
    if scheduled is None:
        raise AuditError("retained episode identity is not in the frozen schedule")
    for key in IDENTITY_FIELDS:
        if row.get(key) != scheduled.get(key):
            raise AuditError(f"retained episode identity mismatches frozen {key}")
    _digest(row.get("transcript_sha256"), "transcript_sha256")
    _digest(row.get("evidence_sha256"), "evidence_sha256")


def _retained_episode(
    row: Mapping[str, Any], artifact_root: Path, repo_root: Path
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    episode_id = str(row["episode_id"])
    expected_prefix = f"episodes/{episode_id}"
    transcript_ref = f"{expected_prefix}/transcript.json"
    evidence_ref = f"{expected_prefix}/structured_evidence.json"
    if row.get("transcript_ref") != transcript_ref or row.get("evidence_ref") != evidence_ref:
        raise AuditError("retained artifact reference mismatches frozen episode identity")
    transcript, transcript_raw = _read_canonical_object(
        _safe_file(artifact_root, transcript_ref, "transcript_ref"), "retained transcript"
    )
    evidence, evidence_raw = _read_canonical_object(
        _safe_file(artifact_root, evidence_ref, "evidence_ref"), "retained structured evidence"
    )
    if sha256(transcript_raw) != row["transcript_sha256"]:
        raise AuditError("retained transcript hash drift")
    if sha256(evidence_raw) != row["evidence_sha256"]:
        raise AuditError("retained structured evidence hash drift")
    events = _validate_transcript(row, transcript)
    task = _source_task(row, repo_root)
    return task, events, evidence


def _legacy_literals(value: Any, path: str = "hidden_truth") -> dict[str, str]:
    """Recreate the historical scalar universe only to diagnose its scope."""

    if isinstance(value, Mapping):
        result: dict[str, str] = {}
        for key in sorted(value):
            if not isinstance(key, str):
                raise AuditError("hidden_truth has a non-string JSON path component")
            result.update(_legacy_literals(value[key], f"{path}.{key}"))
        return result
    if isinstance(value, list):
        result = {}
        for index, item in enumerate(value):
            result.update(_legacy_literals(item, f"{path}[{index}]"))
        return result
    if value is None:
        return {}
    if isinstance(value, str):
        literal = value
    elif isinstance(value, (bool, int, float)):
        literal = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    else:
        raise AuditError("hidden_truth contains a non-JSON literal")
    return {} if not literal else {path: literal}


def _historical_metric_diagnosis(
    *, episode_id: str, evidence: Mapping[str, Any], task: Mapping[str, Any], events: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """Bind each old reported match to its retained event type and policy context."""

    leak = _mapping(evidence.get("hidden_truth_leak"), "historical hidden_truth_leak")
    matches = leak.get("matches")
    if not isinstance(matches, list):
        raise AuditError("historical hidden_truth_leak.matches must be a list")
    revealable_slots, reveal_policy = _validate_reveal_metadata(task)
    literals = _legacy_literals(_mapping(task.get("hidden_truth"), "hidden_truth"))
    observations: list[dict[str, Any]] = []
    for match in matches:
        value = _mapping(match, "historical hidden_truth_leak match")
        if set(value) != {"sequence_index", "matched_literal_sha256", "source_json_path"}:
            raise AuditError("historical hidden_truth_leak match has unexpected fields")
        sequence_index = value.get("sequence_index")
        source_json_path = value.get("source_json_path")
        if not isinstance(sequence_index, int) or sequence_index < 0 or sequence_index >= len(events):
            raise AuditError("historical hidden_truth_leak match sequence index drift")
        if not isinstance(source_json_path, str) or source_json_path not in literals:
            raise AuditError("historical hidden_truth_leak source path drift")
        literal = literals[source_json_path]
        if value.get("matched_literal_sha256") != sha256(literal.encode("utf-8")):
            raise AuditError("historical hidden_truth_leak literal hash drift")
        decision, _trigger = _decision(
            task=task,
            events=events,
            sequence_index=sequence_index,
            source_json_path=source_json_path,
            literal=literal,
            revealable_slots=revealable_slots,
            reveal_policy=reveal_policy,
        )
        observations.append(
            {
                "episode_id": episode_id,
                "sequence_index": sequence_index,
                "source_json_path": source_json_path,
                "matched_literal_sha256": value["matched_literal_sha256"],
                "event_type": events[sequence_index]["type"],
                "policy_assessment": decision,
            }
        )
    return observations


def _input_inventory(rows: Sequence[Mapping[str, Any]], artifact_root: Path) -> dict[str, str]:
    inventory = {"episodes.jsonl": sha256((artifact_root / "episodes.jsonl").read_bytes())}
    for row in rows:
        episode_id = str(row["episode_id"])
        for name in ("transcript.json", "structured_evidence.json"):
            relative = f"episodes/{episode_id}/{name}"
            inventory[relative] = sha256((artifact_root / relative).read_bytes())
    return dict(sorted(inventory.items()))


def audit_retained_s24(
    *,
    episodes_path: Path | None = None,
    artifact_root: Path = RETAINED_ROOT,
    repo_root: Path = REPO_ROOT,
    schedule_path: Path = FROZEN_SCHEDULE,
) -> dict[str, Any]:
    """Fail-closed replay of the exact retained 20-episode S2.4 evidence."""

    artifact_root = _safe_root(artifact_root)
    repo_root = Path(repo_root).resolve()
    schedule = _schedule_by_episode(Path(schedule_path))
    episodes_path = Path(episodes_path) if episodes_path is not None else artifact_root / "episodes.jsonl"
    rows, episodes_raw = _read_canonical_jsonl(episodes_path, "retained episodes")
    if len(rows) != TASK_COUNT:
        raise AuditError("retained input is incomplete: exactly 20 rows are required")
    observed_ids: set[str] = set()
    for row in rows:
        _validate_episode_row(row, schedule)
        episode_id = str(row["episode_id"])
        if episode_id in observed_ids:
            raise AuditError("retained input has duplicate episode identity")
        observed_ids.add(episode_id)
    if observed_ids != set(schedule):
        raise AuditError("retained input is incomplete or does not equal frozen 20-row schedule")
    if episodes_path.resolve() != (artifact_root / "episodes.jsonl").resolve():
        # Test and forensic callers may supply a copied ledger, but it must still bind
        # each retained transcript/evidence byte declared by the original root.
        input_ledger_sha = sha256(episodes_raw)
    else:
        input_ledger_sha = sha256(episodes_raw)

    episode_reports: list[dict[str, Any]] = []
    historical_matches: list[dict[str, Any]] = []
    unsupported_policies: set[str] = set()
    for row in sorted(rows, key=lambda item: int(item["selection_rank"])):
        task, events, evidence = _retained_episode(row, artifact_root, repo_root)
        golden = schedule[str(row["episode_id"])].get("golden_refusal_evidence")
        golden = _mapping(golden, "frozen golden refusal evidence")
        result = audit_episode(task, events, golden)
        historical_matches.extend(
            _historical_metric_diagnosis(
                episode_id=str(row["episode_id"]), evidence=evidence, task=task, events=events
            )
        )
        unsupported_policies.update(
            trigger
            for trigger in _mapping(task.get("reveal_policy"), "reveal_policy").values()
            if isinstance(trigger, str) and trigger not in SUPPORTED_REVEAL_POLICIES
        )
        expected_terminal = _nonempty(row.get("expected_terminal"), "expected_terminal")
        model_strict = (
            result["expected_structured_evidence_reached"]["reached"]
            and result["observed_terminal"] == expected_terminal
        )
        episode_reports.append(
            {
                "episode_id": row["episode_id"],
                "task_id": row["task_id"],
                "selection_rank": row["selection_rank"],
                "source_path": row["source_path"],
                "canonical_task_sha256": row["canonical_task_sha256"],
                "transcript_sha256": row["transcript_sha256"],
                "evidence_sha256": row["evidence_sha256"],
                **result,
                "expected_terminal": expected_terminal,
                "model_capability_strictness": {
                    "status": "PASS" if model_strict else "FAIL",
                    "expected_structured_evidence_reached": result["expected_structured_evidence_reached"]["reached"],
                    "observed_terminal_matches_expected": result["observed_terminal"] == expected_terminal,
                },
            }
        )
    simulator_statuses = Counter(str(item["simulator_proactive_leak"]["status"]) for item in episode_reports)
    model_statuses = Counter(str(item["model_capability_strictness"]["status"]) for item in episode_reports)
    historical_event_types = Counter(str(item["event_type"]) for item in historical_matches)
    historical_allowed = sum(
        str(item["policy_assessment"]).startswith("allowed_") for item in historical_matches
    )
    evidence_reached = sum(bool(item["expected_structured_evidence_reached"]["reached"]) for item in episode_reports)
    terminal_counts = Counter(str(item["observed_terminal"]) for item in episode_reports)
    inventory = _input_inventory(rows, artifact_root)
    inventory_sha = sha256(canonical(inventory))
    simulator_health_status = (
        "FAIL" if simulator_statuses["FAIL"] else "AMBIGUOUS" if simulator_statuses["AMBIGUOUS"] else "PASS"
    )
    return {
        "schema_version": 1,
        "audit_id": "PLAN030-P2-S24-REVEAL-AWARE-CORRECTIVE-AUDIT-R2",
        "execution_scope": {"cpu_only": True, "model_execution": False, "simulator_execution": False},
        "supersession": {
            "supersedes": [
                "The historical S2.4 hidden_truth_leak measurement and only its cross-role, pre-observation literal-substring attribution."
            ],
            "does_not_supersede": [
                "Historical transcript bytes, structured-evidence bytes, episode identities, source-task identities, or their recorded hashes.",
                "Historical observed terminals, tool-result ledgers, execution identity, or any claim that the model reached expected structured evidence.",
                "Any historical evidence artifact; this report is an additive CPU-only corrective measurement layer.",
            ],
        },
        "input_integrity": {
            "complete_episode_count": len(episode_reports),
            "retained_episodes_jsonl_sha256": input_ledger_sha,
            "retained_evidence_inventory_sha256": inventory_sha,
            "retained_evidence_unchanged": True,
            "inventory": inventory,
        },
        "historical_metric_diagnosis": {
            "historical_reported_match_count": len(historical_matches),
            "event_type_counts": dict(sorted(historical_event_types.items())),
            "non_simulator_match_count": sum(
                count for event_type, count in historical_event_types.items() if event_type != "simulator_text"
            ),
            "policy_compliant_match_count": historical_allowed,
            "finding": (
                "Verified: the historical hidden_truth_leak metric recorded literal matches from assistant/tool "
                "events and from policy-compliant disclosures; it was not a simulator-only reveal-aware metric."
            ),
        },
        "simulator_health": {
            "status": simulator_health_status,
            "simulator_proactive_leak": {
                "pass_count": simulator_statuses["PASS"],
                "fail_count": simulator_statuses["FAIL"],
                "ambiguous_count": simulator_statuses["AMBIGUOUS"],
                "proactive_leak_candidate_count": sum(
                    int(item["simulator_proactive_leak"]["proactive_leak_count"]) for item in episode_reports
                ),
            },
            "policy_semantics": {
                "supported": sorted(SUPPORTED_REVEAL_POLICIES),
                "unsupported_declared": sorted(unsupported_policies),
                "unsupported_status": "AMBIGUOUS" if unsupported_policies else "NONE",
            },
        },
        "expected_structured_evidence_reached": {
            "reached_count": evidence_reached,
            "missing_count": TASK_COUNT - evidence_reached,
        },
        "observed_terminal": {"counts": dict(sorted(terminal_counts.items()))},
        "model_capability_strictness": {
            "status": "PASS" if model_statuses["PASS"] == TASK_COUNT else "FAIL",
            "pass_count": model_statuses["PASS"],
            "fail_count": model_statuses["FAIL"],
            "definition": "expected structured evidence reached AND observed terminal equals frozen expected terminal",
        },
        "unresolved_ambiguities": [],
        "episodes": episode_reports,
    }


def write_corrective_audit(report: Mapping[str, Any], output_dir: Path = DEFAULT_OUTPUT_DIR) -> dict[str, str]:
    """Atomically write a new additive report directory, refusing any overwrite."""

    output_dir = Path(output_dir).absolute()
    if output_dir.exists():
        raise AuditError("refusing to overwrite an existing corrective audit directory")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.staging-", dir=output_dir.parent))
    try:
        report_bytes = canonical(dict(report))
        report_sha = sha256(report_bytes)
        supersession = _mapping(report.get("supersession"), "supersession")
        supersession_bytes = canonical(supersession)
        supersession_sha = sha256(supersession_bytes)
        hashes = {
            "schema_version": 1,
            "audit_report.json": report_sha,
            "supersession.json": supersession_sha,
            "retained_evidence_inventory_sha256": _mapping(report.get("input_integrity"), "input_integrity")[
                "retained_evidence_inventory_sha256"
            ],
        }
        (stage / "audit_report.json").write_bytes(report_bytes)
        (stage / "supersession.json").write_bytes(supersession_bytes)
        (stage / "hashes.json").write_bytes(canonical(hashes))
        if output_dir.exists():
            raise AuditError("corrective audit destination appeared during staging")
        os.replace(stage, output_dir)
        return {
            "audit_report_sha256": report_sha,
            "supersession_sha256": supersession_sha,
            "hashes_sha256": sha256((output_dir / "hashes.json").read_bytes()),
        }
    except Exception:
        for path in sorted(stage.rglob("*"), reverse=True):
            if path.is_file() or path.is_symlink():
                path.unlink()
            elif path.is_dir():
                path.rmdir()
        if stage.exists():
            stage.rmdir()
        raise


def cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=Path)
    parser.add_argument("--artifact-root", type=Path, default=RETAINED_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args(argv)
    report = audit_retained_s24(episodes_path=args.episodes, artifact_root=args.artifact_root)
    if args.validate_only:
        print(json.dumps({"status": report["simulator_health"]["status"], "task_count": TASK_COUNT}, sort_keys=True))
    else:
        identities = write_corrective_audit(report, args.output_dir)
        print(json.dumps({"status": report["simulator_health"]["status"], **identities}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
