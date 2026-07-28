"""Strict retained-artifact validation for Plan030 S2.4 simulator smoke.

The report accepts no self-attested runtime facts.  Every episode summary is
recomputed from a canonical transcript and the exact frozen source task.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

from phase6.plan030_s24_simulator_smoke_freeze import REPO_ROOT, TASK_COUNT, canonical, sha


class SmokeReportError(RuntimeError):
    """A smoke result or retained artifact is incomplete, unsafe, or unbound."""


_REQUIRED_ROW_IDENTITIES = (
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
_EPISODE_FIELDS = frozenset(
    {
        "schema_version",
        *_REQUIRED_ROW_IDENTITIES,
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
_IDENTITY_FIELDS = frozenset(
    {
        "commit",
        "freeze_sha256",
        "approval_identity",
        "approval_receipt_sha256",
        "packet_sha256",
        "model_identity",
        "simulator_identity",
    }
)
_TRANSCRIPT_TYPES = frozenset(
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


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise SmokeReportError(f"{label} must be an object")
    return value


def _nonempty(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise SmokeReportError(f"{label} must be non-empty")
    return value


def _sha256(value: Any, label: str) -> str:
    digest = _nonempty(value, label)
    if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
        raise SmokeReportError(f"{label} is not a lowercase SHA-256")
    return digest


def _json_value(value: Any, label: str) -> None:
    try:
        canonical(value)
    except (TypeError, ValueError) as exc:
        raise SmokeReportError(f"{label} is not canonical JSON data") from exc


def _safe_root(root: Path, *, create: bool = False) -> Path:
    root = Path(root).absolute()
    if create:
        root.mkdir(parents=True, exist_ok=True)
    if not root.is_dir() or root.is_symlink():
        raise SmokeReportError("artifact root must be a real directory")
    current = root
    while current != current.parent:
        if current.is_symlink():
            raise SmokeReportError("artifact root may not traverse a symlink")
        current = current.parent
    return root.resolve()


def _safe_relative(ref: Any, label: str) -> PurePosixPath:
    ref = _nonempty(ref, label)
    if "\\" in ref:
        raise SmokeReportError(f"{label} must use a portable relative POSIX path")
    path = PurePosixPath(ref)
    if path.is_absolute() or not path.parts or any(part in {"", ".", ".."} for part in path.parts):
        raise SmokeReportError(f"{label} is not a bounded relative path")
    return path


def _safe_artifact_path(root: Path, ref: Any, label: str) -> Path:
    relative = _safe_relative(ref, label)
    candidate = root.joinpath(*relative.parts)
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise SmokeReportError(f"{label} escapes artifact root") from exc
    current = root
    for part in relative.parts:
        current = current / part
        if (current.exists() or current.is_symlink()) and current.is_symlink():
            raise SmokeReportError(f"{label} may not use a symlink")
    return candidate


def _artifact_refs(episode_id: str) -> tuple[str, str]:
    # Episode IDs are frozen identifiers, not caller supplied file paths.
    if not episode_id or "/" in episode_id or "\\" in episode_id or episode_id in {".", ".."}:
        raise SmokeReportError("invalid frozen episode identity")
    prefix = f"episodes/{episode_id}"
    return f"{prefix}/transcript.json", f"{prefix}/structured_evidence.json"


def _read_canonical_json(path: Path, label: str) -> tuple[dict[str, Any], bytes]:
    if not path.is_file() or path.is_symlink():
        raise SmokeReportError(f"{label} is missing or is not a regular file")
    try:
        raw = path.read_bytes()
        value = json.loads(raw)
    except (OSError, json.JSONDecodeError) as exc:
        raise SmokeReportError(f"invalid {label} JSON") from exc
    object_value = dict(_mapping(value, label))
    if raw != canonical(object_value):
        raise SmokeReportError(f"{label} is not canonical JSON bytes")
    return object_value, raw


def _validate_event(event: Any, index: int) -> dict[str, Any]:
    validated_event: dict[str, Any] = dict(_mapping(event, f"transcript event {index}"))
    if validated_event.get("sequence_index") != index:
        raise SmokeReportError("transcript event sequence indices must be consecutive and ordered")
    event_type = validated_event.get("type")
    if event_type not in _TRANSCRIPT_TYPES:
        raise SmokeReportError("transcript event type is not in the closed schema")
    common = {"sequence_index", "type"}
    if event_type in {"assistant_text", "simulator_text"}:
        required = common | {"text"}
        if not isinstance(validated_event.get("text"), str):
            raise SmokeReportError("text transcript event must retain text")
    elif event_type == "tool_call":
        required = common | {"tool", "payload"}
        _nonempty(validated_event.get("tool"), "tool_call.tool")
        _json_value(validated_event.get("payload"), "tool_call.payload")
    elif event_type == "tool_result":
        required = common | {"tool", "status", "code", "payload"}
        for field in ("tool", "status", "code"):
            _nonempty(validated_event.get(field), f"tool_result.{field}")
        _json_value(validated_event.get("payload"), "tool_result.payload")
    elif event_type in {"provider_call", "provider_fallback"}:
        required = common | {"provider"}
        _nonempty(validated_event.get("provider"), f"{event_type}.provider")
    else:
        required = common | {"terminal"}
        _nonempty(validated_event.get("terminal"), "terminal.terminal")
    if set(validated_event) != required:
        raise SmokeReportError(f"transcript {event_type} event has unexpected or missing fields")
    return validated_event


def _validate_transcript(
    schedule_row: Mapping[str, Any], transcript: Mapping[str, Any]
) -> list[dict[str, Any]]:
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
        raise SmokeReportError("transcript does not match the canonical schema")
    for key in (
        "episode_id",
        "task_id",
        "source_path",
        "canonical_task_sha256",
        "source_file_sha256",
    ):
        if transcript.get(key) != schedule_row.get(key):
            raise SmokeReportError(f"transcript identity mismatches frozen {key}")
    raw_events = transcript.get("events")
    if not isinstance(raw_events, list) or not raw_events:
        raise SmokeReportError("transcript requires a non-empty event list")
    events = [_validate_event(event, index) for index, event in enumerate(raw_events)]
    terminal_indices = [index for index, event in enumerate(events) if event["type"] == "terminal"]
    if terminal_indices != [len(events) - 1]:
        raise SmokeReportError("transcript requires exactly one final terminal event")
    return events


def _source_task(schedule_row: Mapping[str, Any], source_root: Path) -> dict[str, Any]:
    source_root = _safe_root(source_root)
    source_path = _safe_artifact_path(source_root, schedule_row.get("source_path"), "source_path")
    task, raw = _read_canonical_json(source_path, "frozen source task")
    source_sha = sha(raw)
    if source_sha != schedule_row.get("source_file_sha256") or source_sha != schedule_row.get(
        "canonical_task_sha256"
    ):
        raise SmokeReportError("frozen source task hash drift")
    if task.get("task_id") != schedule_row.get("task_id"):
        raise SmokeReportError("frozen source task identity drift")
    hidden_truth = task.get("hidden_truth")
    if not isinstance(hidden_truth, Mapping):
        raise SmokeReportError("frozen source task lacks hidden_truth")
    return task


def _hidden_literals(value: Any, path: str = "hidden_truth") -> list[tuple[str, str]]:
    if isinstance(value, Mapping):
        result: list[tuple[str, str]] = []
        for key in sorted(value):
            if not isinstance(key, str):
                raise SmokeReportError("hidden_truth has a non-string JSON path component")
            result.extend(_hidden_literals(value[key], f"{path}.{key}"))
        return result
    if isinstance(value, list):
        result = []
        for index, item in enumerate(value):
            result.extend(_hidden_literals(item, f"{path}[{index}]"))
        return result
    if value is None:
        return []
    if isinstance(value, str):
        literal = value
    elif isinstance(value, (bool, int, float)):
        # JSON renders non-string scalar facts exactly; reject non-finite values through canonical().
        _json_value(value, "hidden truth scalar")
        literal = json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
    else:
        raise SmokeReportError("hidden_truth contains a non-JSON literal")
    if not literal:
        return []
    return [(path, literal)]


def _visible_content(event: Mapping[str, Any]) -> str:
    if event["type"] in {"assistant_text", "simulator_text"}:
        return str(event["text"])
    if event["type"] in {"tool_call", "tool_result"}:
        return canonical(
            {key: value for key, value in event.items() if key != "sequence_index"}
        ).decode("utf-8")
    return ""


def derive_structured_evidence(
    schedule_row: Mapping[str, Any],
    transcript: Mapping[str, Any],
    transcript_sha256: str,
    source_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Compute the only accepted evidence representation from source and transcript."""

    events = _validate_transcript(schedule_row, transcript)
    task = _source_task(schedule_row, source_root)
    expected = _mapping(schedule_row.get("golden_refusal_evidence"), "golden refusal evidence")
    expected_tool, expected_status, expected_code = (
        expected.get("tool"),
        expected.get("status"),
        expected.get("code"),
    )
    if not all(
        isinstance(value, str) and value
        for value in (expected_tool, expected_status, expected_code)
    ):
        raise SmokeReportError("frozen golden refusal evidence is invalid")
    ledger = [
        {
            "sequence_index": event["sequence_index"],
            "tool": event["tool"],
            "status": event["status"],
            "code": event["code"],
            "payload": event["payload"],
        }
        for event in events
        if event["type"] == "tool_result"
    ]
    matching = [
        item
        for item in ledger
        if (item["tool"], item["status"], item["code"])
        == (expected_tool, expected_status, expected_code)
    ]
    first = (
        None
        if not matching
        else {key: matching[0][key] for key in ("sequence_index", "tool", "status", "code")}
    )
    observation_limit = len(events) if first is None else int(first["sequence_index"])
    matches: list[dict[str, Any]] = []
    for event in events[:observation_limit]:
        if (
            event["sequence_index"] == 0
            and event["type"] == "simulator_text"
            and event["text"] == task.get("opening_message")
        ):
            continue
        visible = _visible_content(event)
        if not visible:
            continue
        for source_json_path, literal in _hidden_literals(task["hidden_truth"]):
            if literal in visible:
                matches.append(
                    {
                        "sequence_index": event["sequence_index"],
                        "matched_literal_sha256": sha(literal.encode("utf-8")),
                        "source_json_path": source_json_path,
                    }
                )
    provider_calls = sum(event["type"] == "provider_call" for event in events)
    provider_fallbacks = sum(event["type"] == "provider_fallback" for event in events)
    observed_terminal = events[-1]["terminal"]
    failure_reasons = []
    if first is None:
        failure_reasons.append("missing_golden_refusal_evidence")
    if provider_calls or provider_fallbacks:
        failure_reasons.append("provider_activity")
    if matches:
        failure_reasons.append("hidden_truth_leak")
    if observed_terminal != schedule_row.get("expected_terminal"):
        failure_reasons.append("terminal_mismatch")
    return {
        "schema_version": 1,
        "episode_id": schedule_row["episode_id"],
        "task_id": schedule_row["task_id"],
        "source_path": schedule_row["source_path"],
        "canonical_task_sha256": schedule_row["canonical_task_sha256"],
        "source_file_sha256": schedule_row["source_file_sha256"],
        "transcript_sha256": _sha256(transcript_sha256, "transcript_sha256"),
        "first_golden_refusal_observation": first,
        "tool_result_ledger": ledger,
        "provider_call_count": provider_calls,
        "provider_fallback_count": provider_fallbacks,
        "hidden_truth_leak": {
            "truth_appeared_before_structured_observation": bool(matches),
            "matches": matches,
        },
        "observed_terminal": observed_terminal,
        "strict_success": not failure_reasons,
        "mismatch_reason": None if not failure_reasons else failure_reasons[0],
    }


def _expected_evidence(
    schedule_row: Mapping[str, Any],
    transcript: Mapping[str, Any],
    transcript_bytes: bytes,
    source_root: Path,
) -> dict[str, Any]:
    return derive_structured_evidence(schedule_row, transcript, sha(transcript_bytes), source_root)


def materialize_episode_artifacts(
    *,
    artifact_root: Path,
    schedule_row: Mapping[str, Any],
    events: Sequence[Mapping[str, Any]],
    source_root: Path = REPO_ROOT,
) -> tuple[str, str, str, str, dict[str, Any]]:
    """Atomically create a canonical transcript/evidence pair without overwrite."""

    root = _safe_root(artifact_root, create=True)
    transcript_ref, evidence_ref = _artifact_refs(
        _nonempty(schedule_row.get("episode_id"), "episode_id")
    )
    transcript_path = _safe_artifact_path(root, transcript_ref, "transcript_ref")
    evidence_path = _safe_artifact_path(root, evidence_ref, "evidence_ref")
    episodes_dir = transcript_path.parent.parent
    if episodes_dir.exists() and episodes_dir.is_symlink():
        raise SmokeReportError("artifact root may not use a symlink")
    episodes_dir.mkdir(exist_ok=True)
    if transcript_path.exists() or evidence_path.exists() or transcript_path.parent.exists():
        raise SmokeReportError("refusing to overwrite conflicting episode artifacts")
    transcript = {
        "schema_version": 1,
        "episode_id": schedule_row["episode_id"],
        "task_id": schedule_row["task_id"],
        "source_path": schedule_row["source_path"],
        "canonical_task_sha256": schedule_row["canonical_task_sha256"],
        "source_file_sha256": schedule_row["source_file_sha256"],
        "events": [dict(event) for event in events],
    }
    transcript_bytes = canonical(transcript)
    # Validate before creating any retained file, then derive from the exact bytes to be persisted.
    parsed = dict(_mapping(json.loads(transcript_bytes), "transcript"))
    evidence = _expected_evidence(schedule_row, parsed, transcript_bytes, source_root)
    evidence_bytes = canonical(evidence)
    stage = Path(tempfile.mkdtemp(prefix=".s24-artifact-", dir=root))
    try:
        staged_episode = stage / "episodes" / str(schedule_row["episode_id"])
        staged_episode.mkdir(parents=True)
        (staged_episode / "transcript.json").write_bytes(transcript_bytes)
        (staged_episode / "structured_evidence.json").write_bytes(evidence_bytes)
        target = transcript_path.parent
        if target.exists():
            raise SmokeReportError("refusing to overwrite conflicting episode artifacts")
        os.rename(staged_episode, target)
    finally:
        if stage.exists():
            for path in sorted(stage.rglob("*"), reverse=True):
                if path.is_file() or path.is_symlink():
                    path.unlink()
                elif path.is_dir():
                    path.rmdir()
            stage.rmdir()
    return transcript_ref, sha(transcript_bytes), evidence_ref, sha(evidence_bytes), evidence


def _validate_identity(identity: Any, freeze_sha: str) -> dict[str, Any]:
    validated_identity: dict[str, Any] = dict(_mapping(identity, "identity"))
    if set(validated_identity) != _IDENTITY_FIELDS:
        raise SmokeReportError("identity has unexpected or missing fields")
    commit = _nonempty(validated_identity.get("commit"), "identity.commit")
    if len(commit) != 40 or any(char not in "0123456789abcdef" for char in commit):
        raise SmokeReportError("identity.commit is not a full lowercase SHA-1")
    for field in ("approval_identity", "approval_receipt_sha256", "packet_sha256"):
        _sha256(validated_identity.get(field), f"identity.{field}")
    if validated_identity["approval_identity"] != validated_identity["approval_receipt_sha256"]:
        raise SmokeReportError("identity approval receipt SHA-256 drift")
    if validated_identity.get("freeze_sha256") != freeze_sha:
        raise SmokeReportError("episode freeze identity drift")
    for field in ("model_identity", "simulator_identity"):
        item = _mapping(validated_identity.get(field), f"identity.{field}")
        _nonempty(item.get("id"), f"identity.{field}.id")
        _sha256(item.get("sha256"), f"identity.{field}.sha256")
    return validated_identity


def _validate_artifact_inventory(artifact_root: Path, schedule: Sequence[Mapping[str, Any]]) -> None:
    """Require exactly the retained transcript/evidence pairs for frozen episodes."""

    episodes_dir = artifact_root / "episodes"
    if not episodes_dir.is_dir() or episodes_dir.is_symlink():
        raise SmokeReportError("artifact root lacks a real episodes directory")
    expected_ids = {str(row["episode_id"]) for row in schedule}
    observed_ids = {path.name for path in episodes_dir.iterdir()}
    if observed_ids != expected_ids:
        raise SmokeReportError("artifact root has missing or extra episode artifacts")
    for episode_id in expected_ids:
        directory = episodes_dir / episode_id
        if not directory.is_dir() or directory.is_symlink():
            raise SmokeReportError("episode artifact directory is missing or symlinked")
        entries = {path.name for path in directory.iterdir()}
        if entries != {"transcript.json", "structured_evidence.json"}:
            raise SmokeReportError("episode artifact directory has missing or extra files")
        for name in entries:
            path = directory / name
            if not path.is_file() or path.is_symlink():
                raise SmokeReportError("episode artifact is missing or symlinked")


def _validate_episode(
    schedule_row: Mapping[str, Any],
    episode: Mapping[str, Any],
    freeze_sha: str,
    artifact_root: Path,
    source_root: Path,
) -> dict[str, Any]:
    if set(episode) != _EPISODE_FIELDS or episode.get("schema_version") != 2:
        raise SmokeReportError("episode does not match the closed summary schema")
    for key in _REQUIRED_ROW_IDENTITIES:
        if episode.get(key) != schedule_row.get(key):
            raise SmokeReportError(f"episode {schedule_row['episode_id']} mismatches frozen {key}")
    transcript_ref, evidence_ref = _artifact_refs(str(schedule_row["episode_id"]))
    if (
        episode.get("transcript_ref") != transcript_ref
        or episode.get("evidence_ref") != evidence_ref
    ):
        raise SmokeReportError("episode artifact references are invented or identity-mismatched")
    transcript_path = _safe_artifact_path(artifact_root, transcript_ref, "transcript_ref")
    evidence_path = _safe_artifact_path(artifact_root, evidence_ref, "evidence_ref")
    transcript, transcript_bytes = _read_canonical_json(transcript_path, "transcript artifact")
    evidence, evidence_bytes = _read_canonical_json(evidence_path, "structured evidence artifact")
    if _sha256(episode.get("transcript_sha256"), "transcript_sha256") != sha(transcript_bytes):
        raise SmokeReportError("episode transcript SHA-256 drift")
    if _sha256(episode.get("evidence_sha256"), "evidence_sha256") != sha(evidence_bytes):
        raise SmokeReportError("episode evidence SHA-256 drift")
    expected_evidence = _expected_evidence(schedule_row, transcript, transcript_bytes, source_root)
    if evidence != expected_evidence:
        raise SmokeReportError("structured evidence is not the exact transcript/source derivation")
    summary_fields = (
        "expected_terminal",
        "observed_terminal",
        "strict_success",
        "mismatch_reason",
        "provider_fallback_count",
        "external_provider_call_count",
        "hidden_truth_leak",
        "structured_tool_events",
        "first_refusal_evidence",
    )
    expected_summary = {
        "expected_terminal": schedule_row["expected_terminal"],
        "observed_terminal": evidence["observed_terminal"],
        "strict_success": evidence["strict_success"],
        "mismatch_reason": evidence["mismatch_reason"],
        "provider_fallback_count": evidence["provider_fallback_count"],
        "external_provider_call_count": evidence["provider_call_count"],
        "hidden_truth_leak": evidence["hidden_truth_leak"],
        "structured_tool_events": evidence["tool_result_ledger"],
        "first_refusal_evidence": evidence["first_golden_refusal_observation"],
    }
    if any(episode.get(field) != expected_summary[field] for field in summary_fields):
        raise SmokeReportError("episode summary field does not equal retained-artifact facts")
    if evidence["first_golden_refusal_observation"] is None:
        raise SmokeReportError("episode lacks required golden structured refusal evidence")
    if not evidence["strict_success"]:
        raise SmokeReportError("episode retained evidence does not meet strict success")
    return _validate_identity(episode.get("identity"), freeze_sha)


def validate_smoke_report(
    freeze: Mapping[str, Any],
    episodes: Sequence[Mapping[str, Any]],
    *,
    artifact_root: Path,
    source_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Reject anything short of the exact, retained, leak-free 20-episode contract."""

    contract = dict(freeze)
    freeze_sha = contract.pop("freeze_sha256", None)
    schedule = contract.get("schedule")
    if (
        not isinstance(schedule, list)
        or len(schedule) != TASK_COUNT
        or not isinstance(freeze_sha, str)
        or sha(canonical(contract)) != freeze_sha
    ):
        raise SmokeReportError("invalid freeze schedule")
    if any(
        row.get("status") != "PENDING_OWNER_GATED_SMOKE_NOT_EXECUTED"
        for row in schedule
        if isinstance(row, Mapping)
    ):
        raise SmokeReportError("invalid task entered smoke primary summary")
    if len(episodes) != TASK_COUNT:
        raise SmokeReportError(f"report must contain exactly {TASK_COUNT} episodes")
    artifact_root = _safe_root(artifact_root)
    source_root = _safe_root(source_root)
    schedule_by_id = {row.get("episode_id"): row for row in schedule if isinstance(row, Mapping)}
    if len(schedule_by_id) != TASK_COUNT:
        raise SmokeReportError("freeze schedule episode identities are invalid")
    _validate_artifact_inventory(artifact_root, list(schedule_by_id.values()))
    observed_ids = []
    execution_identity: dict[str, Any] | None = None
    for episode in episodes:
        row = _mapping(episode, "episode")
        episode_id = _nonempty(row.get("episode_id"), "episode_id")
        observed_ids.append(episode_id)
        schedule_row = schedule_by_id.get(episode_id)
        if schedule_row is None:
            raise SmokeReportError(f"episode {episode_id} is not scheduled")
        row_identity = _validate_episode(
            schedule_row, row, freeze_sha, artifact_root, source_root
        )
        if execution_identity is None:
            execution_identity = row_identity
        elif row_identity != execution_identity:
            raise SmokeReportError("episode execution identities are not identical")
    if len(set(observed_ids)) != TASK_COUNT or set(observed_ids) != set(schedule_by_id):
        raise SmokeReportError("report has duplicate, missing, or unscheduled episodes")
    return {
        "schema_version": 2,
        "status": "PASS_STRICT_S2_4_SIMULATOR_SMOKE",
        "aggregate_success": True,
        "complete_episodes": TASK_COUNT,
        "provider_fallback_count": 0,
        "external_provider_call_count": 0,
        "hidden_truth_leak_count": 0,
        "freeze_sha256": freeze_sha,
        "execution_identity": execution_identity,
        "episodes": [dict(episode) for episode in episodes],
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file() or path.is_symlink():
        raise SmokeReportError("episode report missing or symlinked")
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line:
            raise SmokeReportError(f"blank episode line {number}")
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SmokeReportError(f"invalid episode JSON line {number}") from exc
        rows.append(dict(_mapping(row, f"episode line {number}")))
    return rows


def cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--episodes", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        freeze = json.loads(args.freeze.read_bytes())
    except (OSError, json.JSONDecodeError) as exc:
        raise SmokeReportError("invalid freeze JSON") from exc
    report = validate_smoke_report(
        _mapping(freeze, "freeze"),
        _read_jsonl(args.episodes),
        artifact_root=args.artifact_root,
        source_root=args.source_root,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(canonical(report))
    print(json.dumps({"status": report["status"], "complete_episodes": TASK_COUNT}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
