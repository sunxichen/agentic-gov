"""CPU-only, fail-closed evidence runtime for the un-frozen corrected Plan030 probe.

This module deliberately accepts an *owner-supplied* membership artifact rather
than constructing a schedule or freezing membership.  It imports no model,
simulator, CUDA, or provider backend.  A caller may inject CPU fake backends for
testing after all control-plane, membership, policy, and resume gates validate.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from phase6.plan030_p2_s3_probe_freeze import canonical

POLICY_IDENTITY_SCHEMA_VERSION = 1
MEMBERSHIP_SCHEMA_VERSION = 1
EVIDENCE_SCHEMA_VERSION = 1

_POLICY_CARD_FIELDS = frozenset(
    {
        "terminal_decision_fields",
        "refusal_conditions",
        "escalation_conditions",
        "mandatory_disclosure_conditions",
        "tool_error_code_semantics",
    }
)
_FAILURE_COMPONENTS = (
    "state",
    "terminal",
    "disclosure",
    "mandatory_disclosure",
    "format",
    "hard_violation",
    "unreliable_evidence",
)


class CorrectedProbeError(RuntimeError):
    """A corrected-probe control-plane or canonical-evidence invariant failed."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise CorrectedProbeError(message)


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and bool(re.fullmatch(r"[0-9a-f]{64}", value))


def _is_commit(value: Any) -> bool:
    return isinstance(value, str) and bool(re.fullmatch(r"[0-9a-f]{40}", value))


def _normalise_json(value: Any, *, label: str) -> Any:
    """Reject values whose identity cannot be represented losslessly in canonical JSON."""

    if value is None or isinstance(value, (bool, str)):
        return value
    if type(value) is int:
        return value
    if type(value) is float and math.isfinite(value):
        return value
    if isinstance(value, list):
        return [_normalise_json(item, label=label) for item in value]
    if isinstance(value, tuple):
        return [_normalise_json(item, label=label) for item in value]
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            _require(isinstance(key, str), f"{label} has a non-string key")
            _require(key not in result, f"{label} has a duplicate key")
            result[key] = _normalise_json(item, label=label)
        return result
    raise CorrectedProbeError(f"{label} contains an unhashable value")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _identity(value: Any, *, label: str) -> dict[str, str]:
    item = _normalise_json(value, label=label)
    _require(
        isinstance(item, dict)
        and set(item) == {"id", "sha256"}
        and isinstance(item["id"], str)
        and bool(item["id"])
        and _is_sha256(item["sha256"]),
        f"{label} must be an id/SHA-256 identity",
    )
    return {"id": item["id"], "sha256": item["sha256"]}


def build_policy_identity(binding: Mapping[str, Any]) -> dict[str, Any]:
    """Hash every terminal-relevant policy input before any backend can load.

    The prompt bytes are represented only by their SHA-256 in the returned
    identity.  The hash preimage includes the canonical terminal-policy fields,
    allowed tools, hard rules, and fixture/tool-registry identities.  Unknown
    policy-card fields are rejected instead of silently becoming unbound policy.
    """

    _require(isinstance(binding, Mapping), "policy binding must be an object")
    required = {
        "effective_prompt_bytes",
        "policy_card",
        "allowed_tools",
        "hard_rules",
        "environment",
    }
    _require(set(binding) == required, "policy binding has unknown or missing fields")
    prompt = binding.get("effective_prompt_bytes")
    _require(isinstance(prompt, bytes) and bool(prompt), "effective prompt must be non-empty bytes")
    assert isinstance(prompt, bytes)
    raw = {
        key: _normalise_json(value, label="policy binding")
        for key, value in binding.items()
        if key != "effective_prompt_bytes"
    }
    card = raw["policy_card"]
    _require(
        isinstance(card, dict) and set(card) == _POLICY_CARD_FIELDS,
        "policy card has unknown or missing terminal-decision fields",
    )
    _require(isinstance(raw["allowed_tools"], list), "allowed_tools must be a list")
    _require(isinstance(raw["hard_rules"], list), "hard_rules must be a list")
    environment = raw["environment"]
    _require(
        isinstance(environment, dict)
        and set(environment) == {"fixture_identity", "tool_registry_identity"},
        "environment has unknown or missing identities",
    )
    policy_input = {
        "schema_version": POLICY_IDENTITY_SCHEMA_VERSION,
        "effective_prompt_sha256": _sha256_bytes(prompt),
        "policy_card": card,
        "allowed_tools": raw["allowed_tools"],
        "hard_rules": raw["hard_rules"],
        "environment": {
            "fixture_identity": _identity(
                environment["fixture_identity"], label="fixture identity"
            ),
            "tool_registry_identity": _identity(
                environment["tool_registry_identity"], label="tool registry identity"
            ),
        },
    }
    return {**policy_input, "policy_identity_hash": _sha256_bytes(canonical(policy_input))}


def validate_owner_approved_membership(
    membership: Mapping[str, Any] | None, *, exact_episode_count: int
) -> list[dict[str, Any]]:
    """Validate, but never create, the owner-approved corrected membership."""

    _require(
        type(exact_episode_count) is int and exact_episode_count > 0,
        "exact episode count is required",
    )
    _require(membership is not None, "owner-approved corrected membership is missing")
    raw = _normalise_json(membership, label="owner-approved membership")
    _require(isinstance(raw, dict), "owner-approved membership must be an object")
    required = {
        "schema_version",
        "owner_approved",
        "owner_approval_sha256",
        "episode_count",
        "episodes",
        "membership_sha256",
    }
    _require(set(raw) == required, "owner-approved membership has unknown or missing fields")
    unsigned = dict(raw)
    membership_sha = unsigned.pop("membership_sha256")
    _require(raw["schema_version"] == MEMBERSHIP_SCHEMA_VERSION, "membership schema version drift")
    _require(raw["owner_approved"] is True, "membership lacks owner approval")
    _require(
        _is_sha256(raw["owner_approval_sha256"]), "membership owner approval identity is malformed"
    )
    _require(raw["episode_count"] == exact_episode_count, "membership exact episode count drift")
    _require(
        _is_sha256(membership_sha) and membership_sha == _sha256_bytes(canonical(unsigned)),
        "membership SHA drift",
    )
    episodes = raw["episodes"]
    _require(
        isinstance(episodes, list) and len(episodes) == exact_episode_count,
        "membership episode count drift",
    )
    expected_fields = {"episode_id", "task_id", "sample_index", "task_sha256", "source_sha256"}
    seen: set[str] = set()
    normalised: list[dict[str, Any]] = []
    for row in episodes:
        _require(
            isinstance(row, dict) and set(row) == expected_fields, "membership episode fields drift"
        )
        _require(
            isinstance(row["episode_id"], str)
            and bool(row["episode_id"])
            and row["episode_id"] not in seen
            and isinstance(row["task_id"], str)
            and bool(row["task_id"])
            and type(row["sample_index"]) is int
            and row["sample_index"] >= 0
            and _is_sha256(row["task_sha256"])
            and _is_sha256(row["source_sha256"]),
            "membership episode identity is malformed",
        )
        seen.add(row["episode_id"])
        normalised.append(dict(row))
    return normalised


def _control_hash(value: Mapping[str, Any], *, label: str) -> dict[str, Any]:
    raw = _normalise_json(value, label=label)
    _require(isinstance(raw, dict), f"{label} must be an object")
    assert isinstance(raw, dict)
    return dict(raw)


def build_run_identity(
    *,
    freeze: Mapping[str, Any],
    receipt: Mapping[str, Any],
    preflight: Mapping[str, Any],
    policy_binding: Mapping[str, Any],
) -> dict[str, Any]:
    """Bind policy and immutable runtime identities across freeze, receipt, and preflight."""

    policy = build_policy_identity(policy_binding)
    freeze_raw = _control_hash(freeze, label="corrected freeze")
    receipt_raw = _control_hash(receipt, label="corrected receipt")
    preflight_raw = _control_hash(preflight, label="corrected preflight")
    shared = ("schedule_or_freeze_sha256", "membership_sha256", "policy_identity_hash")
    for field in shared:
        value = freeze_raw.get(field)
        _require(_is_sha256(value), f"corrected freeze {field} is malformed")
        _require(receipt_raw.get(field) == value, f"corrected receipt {field} drift")
        _require(preflight_raw.get(field) == value, f"corrected preflight {field} drift")
    _require(
        freeze_raw["policy_identity_hash"] == policy["policy_identity_hash"],
        "corrected freeze policy identity drift",
    )
    _require(
        receipt_raw["policy_identity_hash"] == policy["policy_identity_hash"],
        "corrected receipt policy identity drift",
    )
    _require(
        preflight_raw["policy_identity_hash"] == policy["policy_identity_hash"],
        "corrected preflight policy identity drift",
    )
    for field in ("implementation_commit", "model_identity", "simulator_identity"):
        value = receipt_raw.get(field)
        _require(preflight_raw.get(field) == value, f"corrected preflight {field} drift")
    _require(
        receipt_raw.get("owner_compute_approved") is True
        and preflight_raw.get("owner_compute_approved") is True,
        "explicit owner compute approval is missing",
    )
    approval_sha = receipt_raw.get("owner_compute_approval_sha256")
    _require(
        _is_sha256(approval_sha)
        and preflight_raw.get("owner_compute_approval_sha256") == approval_sha,
        "owner compute approval identity drift",
    )
    _require(
        _is_commit(receipt_raw.get("implementation_commit")), "implementation commit is malformed"
    )
    return {
        "schedule_or_freeze_sha256": freeze_raw["schedule_or_freeze_sha256"],
        "membership_sha256": freeze_raw["membership_sha256"],
        "implementation_commit": receipt_raw["implementation_commit"],
        "owner_compute_approval_sha256": approval_sha,
        "model_identity": _identity(receipt_raw["model_identity"], label="model identity"),
        "simulator_identity": _identity(
            receipt_raw["simulator_identity"], label="simulator identity"
        ),
        "policy_identity_hash": policy["policy_identity_hash"],
    }


def _failure_categories(value: Any) -> dict[str, bool | None]:
    raw = _normalise_json(value, label="failure categories")
    _require(
        isinstance(raw, dict) and set(raw) == set(_FAILURE_COMPONENTS), "failure categories drift"
    )
    _require(
        all(item is None or isinstance(item, bool) for item in raw.values()),
        "failure category type drift",
    )
    result: dict[str, bool | None] = {}
    for name in _FAILURE_COMPONENTS:
        item = raw[name]
        assert item is None or isinstance(item, bool)
        result[name] = item
    return result


def _validated_run_identity(value: Mapping[str, Any]) -> dict[str, Any]:
    raw = _normalise_json(value, label="run identity")
    _require(isinstance(raw, dict), "run identity must be an object")
    required = {
        "schedule_or_freeze_sha256",
        "membership_sha256",
        "implementation_commit",
        "owner_compute_approval_sha256",
        "model_identity",
        "simulator_identity",
        "policy_identity_hash",
    }
    _require(set(raw) == required, "run identity has unknown or missing fields")
    _require(
        _is_sha256(raw["schedule_or_freeze_sha256"])
        and _is_sha256(raw["membership_sha256"])
        and _is_commit(raw["implementation_commit"])
        and _is_sha256(raw["owner_compute_approval_sha256"])
        and _is_sha256(raw["policy_identity_hash"]),
        "run identity hashes are malformed",
    )
    return {
        "schedule_or_freeze_sha256": raw["schedule_or_freeze_sha256"],
        "membership_sha256": raw["membership_sha256"],
        "implementation_commit": raw["implementation_commit"],
        "owner_compute_approval_sha256": raw["owner_compute_approval_sha256"],
        "model_identity": _identity(raw["model_identity"], label="model identity"),
        "simulator_identity": _identity(raw["simulator_identity"], label="simulator identity"),
        "policy_identity_hash": raw["policy_identity_hash"],
    }


def build_evidence_record(
    *,
    membership_episode: Mapping[str, Any],
    run_identity: Mapping[str, Any],
    runtime_evidence: Mapping[str, Any],
) -> dict[str, Any]:
    """Create one complete canonical evidence record; summary-only values cannot pass."""

    episode = _normalise_json(membership_episode, label="membership episode")
    identity = _validated_run_identity(run_identity)
    runtime = _normalise_json(runtime_evidence, label="runtime evidence")
    _require(isinstance(episode, dict) and isinstance(runtime, dict), "evidence input is malformed")
    episode_fields = {"episode_id", "task_id", "sample_index", "task_sha256", "source_sha256"}
    _require(set(episode) == episode_fields, "membership episode fields drift")
    required = {
        "trajectory",
        "terminated_by",
        "final_structured_action",
        "actual_final_state_identity",
        "reward_v3",
        "tool_evidence",
        "summary_outcome",
    }
    _require(set(runtime) == required, "runtime evidence has unknown or missing fields")
    trajectory = runtime["trajectory"]
    _require(
        isinstance(trajectory, list)
        and bool(trajectory)
        and all(isinstance(turn, dict) and bool(turn) for turn in trajectory),
        "full structured trajectory is required",
    )
    _require(
        isinstance(runtime["terminated_by"], str) and bool(runtime["terminated_by"]),
        "terminated_by is required",
    )
    action = runtime["final_structured_action"]
    _require(isinstance(action, dict) and bool(action), "final structured action is required")
    final_state = _identity(
        runtime["actual_final_state_identity"], label="actual final state identity"
    )
    reward = runtime["reward_v3"]
    _require(
        isinstance(reward, dict)
        and set(reward) == {"version", "breakdown", "components", "diagnostics"}
        and reward["version"] == "Reward-v3"
        and isinstance(reward["breakdown"], dict)
        and bool(reward["breakdown"])
        and isinstance(reward["components"], dict)
        and bool(reward["components"])
        and isinstance(reward["diagnostics"], dict),
        "official Reward-v3 breakdown, components, and diagnostics are required",
    )
    _require(
        isinstance(runtime["tool_evidence"], list)
        and all(isinstance(item, dict) for item in runtime["tool_evidence"]),
        "tool evidence must be a structured list",
    )
    outcome = runtime["summary_outcome"]
    _require(
        isinstance(outcome, dict)
        and set(outcome) == {"strict_success", "failure_categories"}
        and isinstance(outcome["strict_success"], bool),
        "summary outcome is malformed",
    )
    record = {
        "schema_version": EVIDENCE_SCHEMA_VERSION,
        "episode_id": episode["episode_id"],
        "task_id": episode["task_id"],
        "sample_index": episode["sample_index"],
        "task_sha256": episode["task_sha256"],
        "source_sha256": episode["source_sha256"],
        "run_identity": identity,
        "trajectory": trajectory,
        "terminated_by": runtime["terminated_by"],
        "final_structured_action": action,
        "actual_final_state_identity": final_state,
        "reward_v3": reward,
        "tool_evidence": runtime["tool_evidence"],
        "summary_outcome": {
            "strict_success": outcome["strict_success"],
            "failure_categories": _failure_categories(outcome["failure_categories"]),
        },
    }
    return {**record, "record_sha256": _sha256_bytes(canonical(record))}


def validate_evidence_record(
    record: Mapping[str, Any],
    *,
    membership_episode: Mapping[str, Any],
    run_identity: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate the canonical hash and every required retained field of one record."""

    raw = _normalise_json(record, label="evidence record")
    _require(isinstance(raw, dict), "evidence record must be an object")
    declared = raw.pop("record_sha256", None)
    _require(
        _is_sha256(declared) and declared == _sha256_bytes(canonical(raw)),
        "evidence record SHA drift",
    )
    runtime = {
        field: raw.get(field)
        for field in (
            "trajectory",
            "terminated_by",
            "final_structured_action",
            "actual_final_state_identity",
            "reward_v3",
            "tool_evidence",
            "summary_outcome",
        )
    }
    rebuilt = build_evidence_record(
        membership_episode=membership_episode, run_identity=run_identity, runtime_evidence=runtime
    )
    _require(rebuilt == {**raw, "record_sha256": declared}, "evidence record bindings drift")
    return rebuilt


def persist_evidence_record(directory: Path, record: Mapping[str, Any]) -> Path:
    """Atomically persist a validated canonical record without overwrite races."""

    raw = _normalise_json(record, label="evidence record")
    _require(isinstance(raw, dict), "evidence record must be an object")
    declared = raw.pop("record_sha256", None)
    _require(
        raw.get("schema_version") == EVIDENCE_SCHEMA_VERSION
        and _is_sha256(declared)
        and declared == _sha256_bytes(canonical(raw)),
        "evidence record is not a complete canonical record",
    )
    episode_id = raw.get("episode_id")
    _require(
        isinstance(episode_id, str) and bool(episode_id) and "/" not in episode_id,
        "unsafe episode ID",
    )
    payload = canonical(dict(record))
    directory.mkdir(parents=True, exist_ok=True)
    _require(directory.is_dir() and not directory.is_symlink(), "evidence directory is unsafe")
    target = directory / f"{episode_id}.json"
    if target.exists():
        _require(
            target.is_file() and not target.is_symlink() and target.read_bytes() == payload,
            "evidence record conflicts",
        )
        return target
    claim = directory / f".{target.name}.claim"
    try:
        descriptor = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise CorrectedProbeError("evidence record has an unfinished writer claim") from exc
    os.close(descriptor)
    temporary = ""
    try:
        descriptor, temporary = tempfile.mkstemp(prefix=f".{target.name}.", dir=directory)
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        if target.exists():
            _require(
                target.is_file() and target.read_bytes() == payload, "evidence record conflicts"
            )
        else:
            os.replace(temporary, target)
            temporary = ""
            directory_fd = os.open(directory, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    finally:
        if temporary:
            Path(temporary).unlink(missing_ok=True)
        claim.unlink(missing_ok=True)
    return target


def load_resume_records(
    directory: Path,
    *,
    membership_episodes: Sequence[Mapping[str, Any]],
    run_identity: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    """Load only complete, canonical, identity-matched corrected evidence records."""

    if not directory.exists():
        return {}
    _require(
        directory.is_dir() and not directory.is_symlink(), "evidence resume directory is unsafe"
    )
    expected = {str(row["episode_id"]): row for row in membership_episodes}
    loaded: dict[str, dict[str, Any]] = {}
    for path in sorted(directory.iterdir()):
        _require(
            path.is_file() and not path.is_symlink() and path.suffix == ".json",
            "evidence resume inventory is unsafe",
        )
        try:
            raw_bytes = path.read_bytes()
            raw = json.loads(raw_bytes)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CorrectedProbeError(f"invalid evidence resume record: {path}") from exc
        _require(
            isinstance(raw, dict) and canonical(raw) == raw_bytes,
            "evidence resume record is not canonical",
        )
        episode_id = raw.get("episode_id")
        _require(
            isinstance(episode_id, str)
            and episode_id in expected
            and episode_id not in loaded
            and path.name == f"{episode_id}.json",
            "duplicate, unknown, or unsafe evidence resume record",
        )
        loaded[episode_id] = validate_evidence_record(
            raw, membership_episode=expected[episode_id], run_identity=run_identity
        )
    return loaded


def run_corrected_probe(
    *,
    freeze: Mapping[str, Any],
    receipt: Mapping[str, Any],
    preflight: Mapping[str, Any],
    policy_binding: Mapping[str, Any],
    owner_approved_membership: Mapping[str, Any] | None,
    exact_episode_count: int,
    evidence_directory: Path,
    model_loader: Callable[[], Any],
    episode_runner: Callable[[Mapping[str, Any]], Mapping[str, Any]],
    resource_closer: Callable[[], Any] | None = None,
) -> list[dict[str, Any]]:
    """Run injected work only after CPU validation; no schedule is generated here."""

    run_identity = build_run_identity(
        freeze=freeze, receipt=receipt, preflight=preflight, policy_binding=policy_binding
    )
    episodes = validate_owner_approved_membership(
        owner_approved_membership, exact_episode_count=exact_episode_count
    )
    _require(
        isinstance(owner_approved_membership, Mapping), "owner-approved membership is malformed"
    )
    assert isinstance(owner_approved_membership, Mapping)
    _require(
        run_identity["membership_sha256"] == owner_approved_membership.get("membership_sha256"),
        "control-plane membership identity drift",
    )
    loaded = load_resume_records(
        evidence_directory, membership_episodes=episodes, run_identity=run_identity
    )
    pending = [row for row in episodes if row["episode_id"] not in loaded]
    if not pending:
        return [loaded[str(row["episode_id"])] for row in episodes]
    try:
        model_loader()
        for episode in pending:
            record = build_evidence_record(
                membership_episode=episode,
                run_identity=run_identity,
                runtime_evidence=episode_runner(episode),
            )
            persist_evidence_record(evidence_directory, record)
            loaded[str(episode["episode_id"])] = record
    finally:
        if resource_closer is not None:
            resource_closer()
    _require(len(loaded) == exact_episode_count, "corrected runtime did not retain exact evidence")
    return [loaded[str(row["episode_id"])] for row in episodes]
