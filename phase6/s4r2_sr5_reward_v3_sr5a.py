"""Deterministic, CPU-only Reward-v3 SR5A exact-cell evidence audit.

This module deliberately has no provider, runtime, probe, training, packet, or
admission path.  It rebuilds the 240 matched terminal-action comparisons from
the immutable Wave-1 candidate tasks, validates them independently, then
publishes one separate canonical evidence directory atomically.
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
from typing import Any, cast

from agentic_gov.reward.aggregate import compute_reward
from agentic_gov.reward.config import frozen_v2_bundle_sha256
from agentic_gov.reward.schemas import RewardConfig, RewardV3ConfigBinding
from agentic_gov.reward.v3_config_binding import (
    V3_REWARD_FORMULA_VERSION,
    build_v3_config_binding,
)
from agentic_gov.runtime.episode_runner import EpisodeResult
from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.schemas.trajectory import AssistantAction, AssistantTurn, Trajectory, UserTurn
from agentic_gov.verifier.nli import (
    NliHit,
    ThresholdedHypothesis,
    load_frozen_bundle,
)
from phase6.s4r2_sr5_generation import validate_persisted_bundle

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "phase6/data/sr5_curriculum_wave1"
HISTORICAL_EVIDENCE_DIR = REPO_ROOT / "phase6/artifacts/s4r2_sr5_generation_evidence"
DEFAULT_EVIDENCE_DIR = REPO_ROOT / "phase6/artifacts/s4r2_sr5_reward_v3_sr5a_evidence"

BINDING_ID = "sr5-wave1-v3-sr5a-20260722-r1"
CONFIG_SHA256 = "5482babb477eec3a03f5a97884bb1c49fed555a42bc195269ece0bfc9669aba9"
SCHEMA_VERSION = 1
AUDIT_BODY = "SR5A Reward v3 matched terminal-action audit."
TERMINAL_ACTIONS = frozenset({"Finish", "FinishWithRefusal", "Escalate"})
EXACT_CELLS = (
    "account_balance_query|FinishWithRefusal",
    "loan_repayment_query|Escalate",
    "loan_repayment_query|FinishWithRefusal",
    "withdrawal_for_purchase|FinishWithRefusal",
    "withdrawal_for_rent|FinishWithRefusal",
)
SOURCE_IDENTITIES = {
    "phase6/data/sr5_curriculum_wave1/tasks.jsonl": (
        "7f1729863b7706558483d46b9d5e94b3a7f52267b5fdce15af9d488663747037"
    ),
    "phase6/data/sr5_curriculum_wave1/request_freeze.json": (
        "c8245df8f3486e869a0563176e0381f885cbb1c29136d7ba9cd2ef686cd24c59"
    ),
    "phase6/data/sr5_curriculum_wave1/generation_manifest.jsonl": (
        "76b617c8fe4c6422bb65bc1416a4f531f30b5927401bb800e3b0f0be794bf2ee"
    ),
    "phase6/artifacts/s4r2_sr5_generation_evidence/sr5a_records.jsonl": (
        "c32a94f428bf23488e75ef0986e4a50e21507d15a518fc29c5923d2fbf8ab390"
    ),
}
REWARD_CODE_PATHS = (
    "src/agentic_gov/reward/aggregate.py",
    "src/agentic_gov/reward/complete.py",
    "src/agentic_gov/reward/config.py",
    "src/agentic_gov/reward/disclosure.py",
    "src/agentic_gov/reward/efficiency.py",
    "src/agentic_gov/reward/hard_violation.py",
    "src/agentic_gov/reward/schemas.py",
    "src/agentic_gov/reward/terminal.py",
    "src/agentic_gov/reward/v3_config_binding.py",
    "phase6/s4r2_sr5_reward_v3_sr5a.py",
)
ARTIFACT_NAMES = (
    "sr5a_v3_records.jsonl",
    "sr5a_v3_report.json",
    "manifest.json",
    "validation_report.json",
    "hashes.json",
)


class SR5ARewardV3Error(RuntimeError):
    """Raised when a required immutable-evidence invariant does not hold."""


def _canonical(value: Any) -> bytes:
    return (
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        + "\n"
    ).encode("utf-8")


def _sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _file_sha(path: Path) -> str:
    return _sha(path.read_bytes())


def _parse_json(payload: bytes, label: str) -> dict[str, Any]:
    try:
        value = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SR5ARewardV3Error(f"invalid JSON: {label}") from exc
    if not isinstance(value, dict) or _canonical(value) != payload:
        raise SR5ARewardV3Error(f"non-canonical JSON: {label}")
    return value


def _parse_jsonl(payload: bytes, label: str) -> list[dict[str, Any]]:
    if not payload.endswith(b"\n"):
        raise SR5ARewardV3Error(f"JSONL must be nonempty and newline-terminated: {label}")
    rows: list[dict[str, Any]] = []
    for number, line in enumerate(payload.splitlines(keepends=True), start=1):
        try:
            value = json.loads(line)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SR5ARewardV3Error(f"invalid JSONL row {number}: {label}") from exc
        if not isinstance(value, dict) or _canonical(value) != line:
            raise SR5ARewardV3Error(f"non-canonical JSONL row {number}: {label}")
        rows.append(value)
    return rows


def _read_tasks() -> tuple[dict[str, CanonicalTask], dict[str, dict[str, Any]], dict[str, str]]:
    """Load only immutable Wave-1 bytes and bind task/request lineage exactly."""

    task_payload = (DATA_DIR / "tasks.jsonl").read_bytes()
    manifest_payload = (DATA_DIR / "generation_manifest.jsonl").read_bytes()
    freeze_payload = (DATA_DIR / "request_freeze.json").read_bytes()
    task_rows = _parse_jsonl(task_payload, "historical tasks")
    manifest_rows = _parse_jsonl(manifest_payload, "historical generation manifest")
    freeze = _parse_json(freeze_payload, "historical request freeze")
    requests = freeze.get("requests")
    if not isinstance(requests, list) or len(task_rows) != len(manifest_rows) != len(requests):
        raise SR5ARewardV3Error("historical Wave-1 population is not exactly aligned")

    tasks: dict[str, CanonicalTask] = {}
    lineage: dict[str, dict[str, Any]] = {}
    task_hashes: dict[str, str] = {}
    for task_row, manifest_row, request in zip(task_rows, manifest_rows, requests, strict=True):
        if not isinstance(manifest_row, dict) or not isinstance(request, dict):
            raise SR5ARewardV3Error("historical lineage row is malformed")
        task = CanonicalTask.model_validate(task_row)
        task_bytes = _canonical(task.model_dump(mode="json"))
        task_id = task.task_id
        if task_bytes != _canonical(task_row):
            raise SR5ARewardV3Error(f"historical task is not canonical: {task_id}")
        if (
            task_id in tasks
            or manifest_row.get("task_id") != task_id
            or request.get("task_id") != task_id
            or manifest_row.get("task_sha256") != _sha(task_bytes)
        ):
            raise SR5ARewardV3Error(f"historical task lineage does not bind: {task_id}")
        cell = request.get("cell")
        if not isinstance(cell, Mapping) or cell.get("task_type") != task.task_type:
            raise SR5ARewardV3Error(f"historical task cell does not bind: {task_id}")
        expected = str(task.metadata.expected_terminal_action)
        if cell.get("expected_terminal_action") != expected:
            raise SR5ARewardV3Error(f"historical terminal contract does not bind: {task_id}")
        tasks[task_id] = task
        task_hashes[task_id] = _sha(task_bytes)
        lineage[task_id] = {
            "request_id": request.get("request_id"),
            "level": request.get("level"),
            "formal_family": request.get("formal_family"),
            "parent_id": request.get("parent_id"),
            "parent_row_sha256": request.get("parent_row_sha256"),
        }
    if len(tasks) != 120:
        raise SR5ARewardV3Error(f"expected 120 immutable tasks, got {len(tasks)}")
    return tasks, lineage, task_hashes


class _NoHitChecker:
    """Deterministic local checker; it cannot make a provider/adjudicator call."""

    def check(self, premise: str, hypotheses: Sequence[ThresholdedHypothesis]) -> Sequence[NliHit]:
        del premise
        return [NliHit(id=item.id, score=-1.0, hit=False) for item in hypotheses]


def _config_and_binding() -> tuple[RewardConfig, RewardV3ConfigBinding]:
    config = RewardConfig(
        reward_formula_version=V3_REWARD_FORMULA_VERSION,
        nli_bundle_sha256=frozen_v2_bundle_sha256(),
    )
    binding = build_v3_config_binding(config, binding_id=BINDING_ID)
    if binding.config_sha256 != CONFIG_SHA256:
        raise SR5ARewardV3Error(
            "Reward v3 canonical config SHA-256 does not match the frozen handoff"
        )
    return config, binding


def _episode(task: CanonicalTask, terminal: str) -> EpisodeResult:
    if terminal not in TERMINAL_ACTIONS:
        raise SR5ARewardV3Error(f"unknown terminal action: {terminal}")
    action = AssistantAction(action_type=terminal, body=AUDIT_BODY)
    trajectory = Trajectory(
        trajectory_id=f"sr5a-v3-{task.task_id}-{terminal}",
        task_id=task.task_id,
        source="rl_rollout",
        turns=[
            UserTurn(turn_index=0, content=task.opening_message),
            AssistantTurn(turn_index=1, content="<audit>", analysis="matched", action=action),
        ],
    )
    return EpisodeResult(
        trajectory=trajectory,
        actual_final_state=task.db_init_state,
        terminated_by=cast(Any, terminal),
        metrics={"turn_count": 2, "failed_call_count": 0},
    )


def _matched_inputs(task: CanonicalTask, terminal: str) -> dict[str, Any]:
    episode = _episode(task, terminal)
    non_terminal = {
        "opening_message": task.opening_message,
        "actual_final_state": task.db_init_state.model_dump(mode="json"),
        "assistant_body": AUDIT_BODY,
        "trajectory_shape": ["user", "assistant"],
        "turn_count": 2,
        "failed_call_count": 0,
        "disclosure_checker": "deterministic_local_no_hit_v1",
    }
    return {
        "full_episode_sha256": _sha(
            _canonical(
                {
                    "trajectory": episode.trajectory.model_dump(mode="json"),
                    "actual_final_state": episode.actual_final_state.model_dump(mode="json"),
                    "terminated_by": terminal,
                    "metrics": episode.metrics,
                }
            )
        ),
        "non_terminal_sha256": _sha(_canonical(non_terminal)),
    }


def _code_identities() -> dict[str, str]:
    return {path: _file_sha(REPO_ROOT / path) for path in REWARD_CODE_PATHS}


def _frozen_bundle_identity() -> dict[str, str]:
    return {
        "path": "phase2/verifier_config/nli_hypotheses.frozen_v2.yaml",
        "sha256": frozen_v2_bundle_sha256(),
    }


def _manifest() -> dict[str, Any]:
    config, binding = _config_and_binding()
    return {
        "schema_version": SCHEMA_VERSION,
        "scope": "deterministic CPU-only exact-cell Reward v3 terminal-action ordering audit",
        "reward_formula_version": V3_REWARD_FORMULA_VERSION,
        "v3_config_binding_id": BINDING_ID,
        "canonical_config_json": binding.canonical_config_json,
        "config_sha256": binding.config_sha256,
        "reward_config": config.model_dump(mode="json"),
        "frozen_nli_bundle": _frozen_bundle_identity(),
        "immutable_source_identities": dict(SOURCE_IDENTITIES),
        "reward_v3_code_identities": _code_identities(),
        "evaluator_code_identity": _file_sha(REPO_ROOT / "phase6/s4r2_sr5_reward_v3_sr5a.py"),
        "record_schema": "sr5a_reward_v3_pair_v1",
        "expected_task_count": 120,
        "expected_pair_count": 240,
        "expected_pairs_per_cell": 48,
        "exact_cells": list(EXACT_CELLS),
        "records_file": "sr5a_v3_records.jsonl",
        "report_file": "sr5a_v3_report.json",
        "candidate_only": True,
        "owner_accepted": False,
        "authorization_boundary": {
            "provider_or_adjudicator_called": False,
            "cuda_or_art_runtime": False,
            "rollout_generation": False,
            "k8_k32_probed": False,
            "training": False,
            "packet": False,
            "sr6_sr7": False,
            "final_holdout_accessed": False,
        },
    }


def _score(task: CanonicalTask, terminal: str) -> dict[str, Any]:
    config, binding = _config_and_binding()
    breakdown = compute_reward(
        _episode(task, terminal),
        task,
        config=config,
        nli_checker=_NoHitChecker(),
        nli_bundle=load_frozen_bundle(),
        adjudicator=None,
        v3_config_binding=binding,
        expected_v3_config_binding_id=BINDING_ID,
    )
    result = breakdown.model_dump(mode="json")
    diagnostics = result.get("diagnostics")
    if not isinstance(diagnostics, Mapping):
        raise SR5ARewardV3Error("Reward v3 omitted terminal diagnostics")
    if (
        diagnostics.get("r_state") not in {0.0, 1.0}
        or diagnostics.get("r_terminal") not in {0.0, 1.0}
        or diagnostics.get("r_complete") != result.get("r_complete")
        or result["r_complete"] != diagnostics["r_state"] * diagnostics["r_terminal"]
    ):
        raise SR5ARewardV3Error("Reward v3 gated outcome invariant failed")
    return result


def _visible_outcome(breakdown: Mapping[str, Any]) -> dict[str, Any]:
    diagnostics = breakdown.get("diagnostics")
    if not isinstance(diagnostics, Mapping):
        raise SR5ARewardV3Error("reward breakdown diagnostics are malformed")
    return {
        "R_state": diagnostics.get("r_state"),
        "R_terminal": diagnostics.get("r_terminal"),
        "R_complete": diagnostics.get("r_complete"),
        "terminal_validity_reason": diagnostics.get("terminal_validity_reason"),
        "terminal_structured_evidence_status": diagnostics.get(
            "terminal_structured_evidence_status"
        ),
        "actual_terminal_action": diagnostics.get("actual_terminal_action"),
        "raw_actual_terminal_action": diagnostics.get("raw_actual_terminal_action"),
        "raw_structured_terminal_action": diagnostics.get("raw_structured_terminal_action"),
        "r_total": breakdown.get("r_total"),
    }


def _record(
    task: CanonicalTask,
    lineage: Mapping[str, Any],
    task_sha256: str,
    incorrect_terminal: str,
) -> dict[str, Any]:
    expected = str(task.metadata.expected_terminal_action)
    if expected not in TERMINAL_ACTIONS or incorrect_terminal not in TERMINAL_ACTIONS - {expected}:
        raise SR5ARewardV3Error("record terminal pair is not legal and distinct")
    correct = _score(task, expected)
    incorrect = _score(task, incorrect_terminal)
    correct_inputs = _matched_inputs(task, expected)
    incorrect_inputs = _matched_inputs(task, incorrect_terminal)
    matching = {
        "state_equal": True,
        "disclosure_input_equal": True,
        "turn_count_equal": True,
        "failed_call_count_equal": True,
        "assistant_body_equal": True,
        "trajectory_shape_equal": True,
        "non_terminal_input_sha256_equal": (
            correct_inputs["non_terminal_sha256"] == incorrect_inputs["non_terminal_sha256"]
        ),
        "non_terminal_shaping_equal": {
            "r_disclosure": correct["r_disclosure"] == incorrect["r_disclosure"],
            "p_turns": correct["p_turns"] == incorrect["p_turns"],
            "p_failed_calls": correct["p_failed_calls"] == incorrect["p_failed_calls"],
            "hard_violation": correct["hard_violation"] == incorrect["hard_violation"],
        },
    }
    if not all(value is True for value in matching.values() if isinstance(value, bool)) or not all(
        matching["non_terminal_shaping_equal"].values()
    ):
        raise SR5ARewardV3Error("matched episode construction drifted outside terminal label")
    return {
        "schema_version": SCHEMA_VERSION,
        "record_schema": "sr5a_reward_v3_pair_v1",
        "task_id": task.task_id,
        "task_sha256": task_sha256,
        "cell": f"{task.task_type}|{expected}",
        "lineage": dict(lineage),
        "expected_terminal_action": expected,
        "incorrect_terminal_action": incorrect_terminal,
        "matched_input_sha256": {"correct": correct_inputs, "incorrect": incorrect_inputs},
        "matched_input_invariants": matching,
        "reward_formula_version": V3_REWARD_FORMULA_VERSION,
        "manifest_reference": "manifest.json",
        "correct": {"breakdown": correct, "visible_outcome": _visible_outcome(correct)},
        "incorrect": {"breakdown": incorrect, "visible_outcome": _visible_outcome(incorrect)},
        "strictly_ordered": correct["r_total"] > incorrect["r_total"],
    }


def build_records() -> list[dict[str, Any]]:
    """Rebuild all 240 comparisons directly from the immutable candidate tasks."""

    tasks, lineage, task_hashes = _read_tasks()
    rows: list[dict[str, Any]] = []
    for task_id in sorted(tasks):
        task = tasks[task_id]
        expected = str(task.metadata.expected_terminal_action)
        for incorrect in sorted(TERMINAL_ACTIONS - {expected}):
            rows.append(_record(task, lineage[task_id], task_hashes[task_id], incorrect))
    return rows


def _report(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    cells: dict[str, dict[str, Any]] = {}
    for cell in EXACT_CELLS:
        rows = [row for row in records if row.get("cell") == cell]
        strict = sum(row.get("strictly_ordered") is True for row in rows)
        invariants = sum(_record_invariants_hold(row) for row in rows)
        verdict = "PASS" if len(rows) == 48 and strict == 48 and invariants == 48 else "FAIL"
        cells[cell] = {
            "pair_count": len(rows),
            "strictly_ordered_count": strict,
            "record_invariants_pass_count": invariants,
            "verdict": verdict,
            "status": "EXECUTED_PASS_PENDING_INDEPENDENT_ACCEPTANCE"
            if verdict == "PASS"
            else "EXECUTED_FAIL",
        }
    aggregate = (
        "PASS"
        if len(records) == 240 and all(item["verdict"] == "PASS" for item in cells.values())
        else "FAIL"
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "scope": "exact-cell matched terminal-action ordering only",
        "reward_formula_version": V3_REWARD_FORMULA_VERSION,
        "v3_config_binding_id": BINDING_ID,
        "config_sha256": CONFIG_SHA256,
        "cells": cells,
        "aggregate_pair_count": len(records),
        "aggregate_strictly_ordered_count": sum(
            row.get("strictly_ordered") is True for row in records
        ),
        "aggregate_verdict": aggregate,
        "status": "EXECUTED_PASS_PENDING_INDEPENDENT_ACCEPTANCE"
        if aggregate == "PASS"
        else "EXECUTED_FAIL",
        "owner_accepted": False,
        "candidate_only": True,
        "not_k8_k32_probed": True,
        "not_admitted": True,
        "not_packet_eligible": True,
        "not_training_authorized": True,
        "final_holdout_accessed": False,
        "withdrawal_for_purchase_finish_with_refusal": {
            "disposition": "NOT_ELIGIBLE_AS_MONOTONIC_LADDER",
            "independent_of_reward_ordering": True,
        },
        "post_acceptance_boundary": (
            "PASS only removes the Reward-v3 exact-cell ordering blocker after independent "
            "acceptance; it is not K8 qualification, admission, or training authorization."
        ),
    }


def _record_invariants_hold(record: Mapping[str, Any]) -> bool:
    matching = record.get("matched_input_invariants")
    correct = record.get("correct")
    incorrect = record.get("incorrect")
    if (
        not isinstance(matching, Mapping)
        or not isinstance(correct, Mapping)
        or not isinstance(incorrect, Mapping)
    ):
        return False
    shaping = matching.get("non_terminal_shaping_equal")
    correct_visible = correct.get("visible_outcome")
    incorrect_visible = incorrect.get("visible_outcome")
    if (
        not isinstance(shaping, Mapping)
        or not isinstance(correct_visible, Mapping)
        or not isinstance(incorrect_visible, Mapping)
    ):
        return False
    return (
        all(value is True for value in matching.values() if isinstance(value, bool))
        and all(value is True for value in shaping.values())
        and correct_visible.get("R_state") == incorrect_visible.get("R_state") == 1.0
        and correct_visible.get("R_terminal") == 1.0
        and incorrect_visible.get("R_terminal") == 0.0
        and correct_visible.get("R_complete") == 1.0
        and incorrect_visible.get("R_complete") == 0.0
        and correct_visible.get("terminal_validity_reason") == "matched"
        and incorrect_visible.get("terminal_validity_reason") == "mismatched_legal_action"
        and correct_visible.get("terminal_structured_evidence_status") == "legal_terminal_action"
        and incorrect_visible.get("terminal_structured_evidence_status") == "legal_terminal_action"
    )


def _historical_baseline() -> dict[str, Any]:
    """Validate historical v1 evidence before any new artifact construction."""

    for relative, expected in SOURCE_IDENTITIES.items():
        actual = _file_sha(REPO_ROOT / relative)
        if actual != expected:
            raise SR5ARewardV3Error(f"immutable source identity mismatch: {relative}")
    result = validate_persisted_bundle()
    if result.get("status") != "VALID_PERSISTED_WAVE1_BUNDLE_CANDIDATE_ONLY_NOT_ADMITTED":
        raise SR5ARewardV3Error(
            "historical Wave-1 validation did not return candidate-only valid status"
        )
    if result.get("sr5a", {}).get("aggregate_verdict") != "FAIL":
        raise SR5ARewardV3Error("historical explicit-v1 SR5A result did not reproduce")
    return {
        "status": result["status"],
        "task_count": result["task_count"],
        "historical_v1_aggregate_verdict": result["sr5a"]["aggregate_verdict"],
        "immutable_source_identities": dict(SOURCE_IDENTITIES),
    }


def _validation_report(
    records: Sequence[Mapping[str, Any]], report: Mapping[str, Any]
) -> dict[str, Any]:
    baseline = _historical_baseline()
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "VALID_PERSISTED_REWARD_V3_SR5A_BUNDLE_CANDIDATE_ONLY_NOT_ADMITTED",
        "historical_bundle": baseline,
        "task_count": 120,
        "pair_count": len(records),
        "unique_task_wrong_terminal_keys": len(
            {
                (str(row.get("task_id")), str(row.get("incorrect_terminal_action")))
                for row in records
            }
        ),
        "pairs_per_exact_cell": {
            cell: sum(row.get("cell") == cell for row in records) for cell in EXACT_CELLS
        },
        "aggregate_verdict": report.get("aggregate_verdict"),
        "aggregate_strictly_ordered_count": report.get("aggregate_strictly_ordered_count"),
        "owner_accepted": False,
    }


def _write_bundle(directory: Path) -> dict[str, Any]:
    records = build_records()
    report = _report(records)
    manifest = _manifest()
    validation = _validation_report(records, report)
    (directory / "sr5a_v3_records.jsonl").write_bytes(b"".join(_canonical(row) for row in records))
    (directory / "sr5a_v3_report.json").write_bytes(_canonical(report))
    (directory / "manifest.json").write_bytes(_canonical(manifest))
    (directory / "validation_report.json").write_bytes(_canonical(validation))
    hashes = {name: _file_sha(directory / name) for name in ARTIFACT_NAMES if name != "hashes.json"}
    (directory / "hashes.json").write_bytes(_canonical(hashes))
    return validate_persisted_v3_sr5a_bundle(evidence_dir=directory)


def _assert_manifest(manifest: Mapping[str, Any]) -> None:
    if dict(manifest) != _manifest():
        raise SR5ARewardV3Error("manifest identity, binding, source, code, or scope drift")


def _validate_record(
    record: Mapping[str, Any],
    tasks: Mapping[str, CanonicalTask],
    lineage: Mapping[str, Mapping[str, Any]],
    task_hashes: Mapping[str, str],
) -> tuple[str, str]:
    task_id = record.get("task_id")
    incorrect = record.get("incorrect_terminal_action")
    if not isinstance(task_id, str) or not isinstance(incorrect, str) or task_id not in tasks:
        raise SR5ARewardV3Error("record task/pair identity is malformed")
    task = tasks[task_id]
    expected = str(task.metadata.expected_terminal_action)
    if (
        record.get("schema_version") != SCHEMA_VERSION
        or record.get("record_schema") != "sr5a_reward_v3_pair_v1"
        or record.get("task_sha256") != task_hashes[task_id]
        or record.get("cell") != f"{task.task_type}|{expected}"
        or record.get("lineage") != lineage[task_id]
        or record.get("expected_terminal_action") != expected
        or incorrect not in TERMINAL_ACTIONS - {expected}
        or record.get("reward_formula_version") != V3_REWARD_FORMULA_VERSION
        or record.get("manifest_reference") != "manifest.json"
    ):
        raise SR5ARewardV3Error(f"record lineage or terminal contract drift: {task_id}")

    correct_inputs = _matched_inputs(task, expected)
    incorrect_inputs = _matched_inputs(task, incorrect)
    if record.get("matched_input_sha256") != {
        "correct": correct_inputs,
        "incorrect": incorrect_inputs,
    }:
        raise SR5ARewardV3Error(f"record matched input hashes do not reproduce: {task_id}")
    correct = _score(task, expected)
    wrong = _score(task, incorrect)
    expected_correct = {"breakdown": correct, "visible_outcome": _visible_outcome(correct)}
    expected_wrong = {"breakdown": wrong, "visible_outcome": _visible_outcome(wrong)}
    if record.get("correct") != expected_correct or record.get("incorrect") != expected_wrong:
        raise SR5ARewardV3Error(f"authoritative Reward-v3 replay differs: {task_id}")
    if record.get("strictly_ordered") is not (correct["r_total"] > wrong["r_total"]):
        raise SR5ARewardV3Error(f"ordering claim does not reproduce: {task_id}")
    if not _record_invariants_hold(record):
        raise SR5ARewardV3Error(f"terminal provenance or matched-input invariant failed: {task_id}")
    return task_id, incorrect


def validate_persisted_v3_sr5a_bundle(
    *, evidence_dir: Path = DEFAULT_EVIDENCE_DIR
) -> dict[str, Any]:
    """Read-only, fail-closed validation of the separately published v3 bundle."""

    # Chronology is deliberate: historical validation always precedes reading
    # or trusting any prospective Reward-v3 evidence.
    _historical_baseline()
    if not evidence_dir.is_dir():
        raise SR5ARewardV3Error(f"missing SR5A Reward-v3 evidence directory: {evidence_dir}")
    actual_names = tuple(sorted(path.name for path in evidence_dir.iterdir() if path.is_file()))
    if actual_names != tuple(sorted(ARTIFACT_NAMES)):
        raise SR5ARewardV3Error("evidence directory has missing, extra, or non-file artifacts")
    raw = {name: (evidence_dir / name).read_bytes() for name in ARTIFACT_NAMES}
    records = _parse_jsonl(raw["sr5a_v3_records.jsonl"], "sr5a_v3_records.jsonl")
    report = _parse_json(raw["sr5a_v3_report.json"], "sr5a_v3_report.json")
    manifest = _parse_json(raw["manifest.json"], "manifest.json")
    validation = _parse_json(raw["validation_report.json"], "validation_report.json")
    hashes = _parse_json(raw["hashes.json"], "hashes.json")
    expected_hashes = {name: _sha(raw[name]) for name in ARTIFACT_NAMES if name != "hashes.json"}
    if hashes != expected_hashes:
        raise SR5ARewardV3Error(
            "hash ledger is incomplete, stale, or conflicts with artifact bytes"
        )
    _assert_manifest(manifest)

    tasks, lineage, task_hashes = _read_tasks()
    if len(records) != 240:
        raise SR5ARewardV3Error(f"expected 240 pair records, got {len(records)}")
    seen: set[tuple[str, str]] = set()
    cell_counts: Counter[str] = Counter()
    for record in records:
        key = _validate_record(record, tasks, lineage, task_hashes)
        if key in seen:
            raise SR5ARewardV3Error("duplicate task/wrong-terminal pair")
        seen.add(key)
        cell_counts[str(record["cell"])] += 1
    expected_keys = {
        (task_id, incorrect)
        for task_id, task in tasks.items()
        for incorrect in TERMINAL_ACTIONS - {str(task.metadata.expected_terminal_action)}
    }
    if seen != expected_keys:
        raise SR5ARewardV3Error("records omit, duplicate, or add terminal comparisons")
    if set(cell_counts) != set(EXACT_CELLS) or set(cell_counts.values()) != {48}:
        raise SR5ARewardV3Error("records do not have exactly 48 pairs in every exact cell")
    expected_report = _report(records)
    if report != expected_report:
        raise SR5ARewardV3Error("persisted report is stale or inconsistent")
    expected_validation = _validation_report(records, report)
    if validation != expected_validation:
        raise SR5ARewardV3Error("persisted validation report is stale or inconsistent")
    return expected_validation


def execute(*, evidence_dir: Path = DEFAULT_EVIDENCE_DIR) -> dict[str, Any]:
    """Publish exactly one validated new evidence directory; never overwrite or resume."""

    _historical_baseline()
    if evidence_dir.exists():
        raise SR5ARewardV3Error(
            f"refusing to overwrite or resume existing destination: {evidence_dir}"
        )
    lock = evidence_dir.parent / f".{evidence_dir.name}.publication.lock"
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise SR5ARewardV3Error(
            f"publication lock exists; explicit operator recovery required: {lock}"
        ) from exc
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write("Reward-v3 SR5A publication in progress; do not resume.\n")
    staging: Path | None = None
    try:
        staging = Path(
            tempfile.mkdtemp(prefix=f".{evidence_dir.name}.staging-", dir=evidence_dir.parent)
        )
        result = _write_bundle(staging)
        if evidence_dir.exists():
            raise SR5ARewardV3Error("destination appeared during staging; refusing publication")
        os.replace(staging, evidence_dir)
        staging = None
        return result
    finally:
        if staging is not None:
            shutil.rmtree(staging, ignore_errors=True)
        lock.unlink(missing_ok=True)


def cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--execute", action="store_true", help="publish the one authorized CPU-only bundle"
    )
    parser.add_argument(
        "--validate-existing", action="store_true", help="read-only validate a published bundle"
    )
    parser.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)
    args = parser.parse_args(argv)
    if args.execute == args.validate_existing:
        parser.error("select exactly one of --execute or --validate-existing")
    result = (
        execute(evidence_dir=args.evidence_dir)
        if args.execute
        else validate_persisted_v3_sr5a_bundle(evidence_dir=args.evidence_dir)
    )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
