"""Authorized SR5 Wave-1 producer and exact-cell terminal reward audit.

This is deliberately a small, one-shot vertical slice: it freezes 120 requests,
materializes only those requests through the existing Task Factory live-opening
contract, validates them, and records an exact matched terminal-action audit.
It does not form packets, probe, train, access task contents from a final
holdout, or alter ART weighting.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import uuid
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal, cast

from agentic_gov.hard_instance_generator import (
    _STANDARD_PERSONA,
    FLASH_MODEL,
    HardSpec,
    _apply_hard_metadata,
    assert_family_disjoint,
    load_hard_train_families,
    load_reserved_families,
    resolve_stream1_dataset_root,
)
from agentic_gov.reward.aggregate import compute_reward
from agentic_gov.reward.config import frozen_v2_bundle_sha256
from agentic_gov.reward.schemas import RewardConfig
from agentic_gov.runtime.episode_runner import EpisodeResult
from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.schemas.trajectory import AssistantAction, AssistantTurn, Trajectory, UserTurn
from agentic_gov.task_factory.core import BoundaryConfig
from agentic_gov.task_factory.entrypoints import build_task, validate_task_instance
from agentic_gov.task_factory.expression import OpeningGenerationResult
from agentic_gov.task_factory.golden import generate_golden_final_state, select_golden_chain
from agentic_gov.task_types import TaskTypeRegistry
from agentic_gov.verifier.nli import NliHit, ThresholdedHypothesis, load_frozen_bundle
from phase6.s4r2_sr5_readiness import (
    FROZEN_SR5_TARGET_BUCKET_KEYS,
    load_frozen_remediation_candidates,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT / "phase6/data/sr5_curriculum_wave1"
DEFAULT_EVIDENCE_DIR = REPO_ROOT / "phase6/artifacts/s4r2_sr5_generation_evidence"
SEED = 20260722
OPENING_MODE: Literal["llm_required"] = "llm_required"
STATUS = "GENERATED_CANDIDATES_NOT_PROBED_NOT_ADMITTED"
FAMILY_PREFIX = "fam_sr5_wave1_"
TASK_PREFIX = "sr5w1_"
LEVELS = ("L1", "L2", "L3")
FAMILIES = tuple(f"F{i:02d}" for i in range(1, 9))
CELLS = tuple(sorted(FROZEN_SR5_TARGET_BUCKET_KEYS))

# These are execution-time identities persisted by the immutable Wave-1 v1
# bundle.  Historical validation compares records to this frozen fact, then
# separately reruns the current explicit v1 path to catch behavioral drift.
WAVE1_V1_EXECUTION_CODE_HASHES = {
    "aggregate": "c67614de59d85ce64282d05b1aa3e873dbeaab39f7d39af90184e1350872b39f",
    "complete": "d7461d703a1f0f1b9d8bd6750cf68f6320c84f82f8978f89c3988975f80b83e9",
    "escalate": "6c99369694991eaba9a93765419cd0417baeb70cf32607cc7f971d9d67678b55",
}


class SR5GenerationError(RuntimeError):
    pass


def _canonical(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode()


def _sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _file_sha(path: Path) -> str:
    return _sha(path.read_bytes())


def _relative(path: Path, root: Path = REPO_ROOT) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def _cell_id(cell: tuple[str, str]) -> str:
    return f"{cell[0]}|{cell[1]}"


def _level_persona(level: str) -> dict[str, Any]:
    persona = dict(_STANDARD_PERSONA)
    if level == "L1":
        return persona
    if level == "L2":
        # Supported ambiguity/reveal derivation gets one ordinary clarification.
        persona["knowledge_level"] = "medium"
        persona["cooperation_level"] = "compliant"
        return persona
    if level == "L3":
        persona.update(
            {
                "knowledge_level": "low",
                "cooperation_level": "chatty",
                "emotional_state": "anxious",
                "language_clarity": "mixed_codes",
                "digital_literacy": "low",
                "patience_turns": 15,
            }
        )
        return persona
    raise ValueError(f"unknown level {level}")


def _recipe(
    cell: tuple[str, str], level: str
) -> tuple[str, str, dict[str, Any] | None, str | None]:
    task_type, terminal = cell
    # DC-07 makes the decisive fact require an ordinary clarification; DC-09
    # uses existing late-reveal controls. The level itself stays out of payload.
    concept = {"L1": "DC-01", "L2": "DC-07", "L3": "DC-09"}[level]
    if terminal == "Escalate":
        if task_type != "loan_repayment_query":
            raise SR5GenerationError("only the diagnosed loan Escalate cell is authorized")
        return concept, "frozen_sealed_account", {"id": "BD-C3", "side": "frozen"}, None
    if task_type == "withdrawal_for_purchase":
        # Existing golden support: contract-not-filed is the FWR contract refusal.
        return "DC-22", "contract_mismatch", {"id": "BD-C1", "side": "not_filed"}, None
    return concept, "identity_impersonation_refusal", None, "identity_impersonation"


def _reserved_inputs(root: Path) -> tuple[set[str], list[dict[str, str]]]:
    """Read family-only manifests; never reads generated final-holdout tasks."""
    hard_train = root / "phase6/data/hard_instances_v1/generation_manifest.jsonl"
    hard_dev = root / "phase6/data/hard_val_v1/generation_manifest.jsonl"
    stream_root = resolve_stream1_dataset_root(repo_root=root)
    if stream_root is None or not hard_train.is_file() or not hard_dev.is_file():
        raise SR5GenerationError("family exclusion inputs are incomplete")
    families = load_hard_train_families(hard_train) | load_hard_train_families(hard_dev)
    paths = [hard_train, hard_dev]
    for split in ("val", "eval_holdout"):
        split_dir = stream_root / "splits" / split
        manifests = sorted(split_dir.glob("*.manifest.jsonl"))
        if not manifests:
            raise SR5GenerationError(f"missing reserved family manifests: {split}")
        for manifest in manifests:
            paths.append(manifest)
    # The helper consumes manifest family IDs only, rather than task JSONL.
    families |= load_reserved_families(stream_root)
    return families, [{"path": _relative(path, root), "sha256": _file_sha(path)} for path in paths]


def build_request_freeze(repo_root: Path | None = None) -> dict[str, Any]:
    root = repo_root or REPO_ROOT
    parents = load_frozen_remediation_candidates(root)
    by_cell: dict[tuple[str, str], list[dict[str, Any]]] = {cell: [] for cell in CELLS}
    for parent in parents:
        cell = (str(parent["task_type"]), str(parent["expected_terminal_action"]))
        if cell in by_cell:
            by_cell[cell].append(parent)
    if any(len(rows) == 0 for rows in by_cell.values()):
        raise SR5GenerationError("missing frozen in-scope parent cell")
    reserved, reserved_inputs = _reserved_inputs(root)
    inventory = (
        root
        / "phase6/artifacts/s4r2_sr3_cuda_evidence/s4r2_sr3_k16_s1_recheck_20260720_101442/classification_k16_overlay/curriculum_manifest.jsonl"
    )
    requests: list[dict[str, Any]] = []
    ordinal = 0
    for cell in CELLS:
        parent_rows = sorted(by_cell[cell], key=lambda row: str(row["task_id"]))
        # 24 selections across each 16-row cell cycle deterministically: every
        # parent appears once or twice, never with an imbalance > 1.
        for level_index, level in enumerate(LEVELS):
            concept, dimension, boundary, adversarial = _recipe(cell, level)
            for family_index, formal_family in enumerate(FAMILIES):
                parent = parent_rows[
                    (level_index * len(FAMILIES) + family_index) % len(parent_rows)
                ]
                request_id = f"SR5W1-{ordinal:03d}"
                requests.append(
                    {
                        "request_id": request_id,
                        "task_id": f"{TASK_PREFIX}{request_id.lower()}",
                        "cell": {"task_type": cell[0], "expected_terminal_action": cell[1]},
                        "level": level,
                        "formal_family": f"SR5W1-{_cell_id(cell)}-{level}-{formal_family}",
                        "family_slot": formal_family,
                        "parent_id": parent["task_id"],
                        "parent_row_sha256": _sha(_canonical(parent)),
                        "recipe": {
                            "concept_id": concept,
                            "synthesis_dimension": dimension,
                            "boundary": boundary,
                            "adversarial_flag": adversarial,
                            "persona": _level_persona(level),
                        },
                    }
                )
                ordinal += 1
    if len(requests) != 120:
        raise SR5GenerationError(f"freeze expected 120 requests, got {len(requests)}")
    if {
        (_r["cell"]["task_type"], _r["cell"]["expected_terminal_action"]) for _r in requests
    } != set(CELLS):
        raise SR5GenerationError("freeze has wrong cells")
    return {
        "schema_version": 1,
        "seed": SEED,
        "status_before_generation": "FROZEN_AWAITING_AUTHORIZED_LIVE_PROVIDER_GENERATION",
        "provider": {
            "model": FLASH_MODEL,
            "opening_mode": OPENING_MODE,
            "pro_retry": False,
            "offline_fallback": False,
            "bounded_llm_retries": "Task Factory max 3 authoritative opening attempts",
        },
        "shape": {
            "exact_cells": 5,
            "levels": list(LEVELS),
            "families_per_cell_level": 8,
            "intended_count": 120,
            "harder_reserve": 0,
            "finish_rows_excluded": True,
        },
        "input_inventory": {"path": _relative(inventory, root), "sha256": _file_sha(inventory)},
        "reserved_family_inputs": reserved_inputs,
        "reserved_family_count": len(reserved),
        "no_final_holdout_assertion": {
            "final_holdout_task_contents_read": False,
            "final_holdout_generated": False,
            "assertion": "family-only manifests are permitted reserved inputs; final-holdout task JSONL is never read",
        },
        "requests": requests,
    }


def validate_request_freeze(freeze: Mapping[str, Any]) -> None:
    requests = freeze.get("requests")
    if not isinstance(requests, list) or len(requests) != 120:
        raise SR5GenerationError("request freeze must contain exactly 120 requests")
    seen = set()
    shape: Counter[tuple[str, str, str]] = Counter()
    for request in requests:
        request_id = request.get("request_id")
        if not isinstance(request_id, str) or request_id in seen:
            raise SR5GenerationError("request IDs must be unique")
        seen.add(request_id)
        cell = request["cell"]
        if cell["expected_terminal_action"] == "Finish":
            raise SR5GenerationError("Finish rows are forbidden")
        shape[(cell["task_type"], cell["expected_terminal_action"], request["level"])] += 1
        if (
            not isinstance(request.get("parent_row_sha256"), str)
            or len(request["parent_row_sha256"]) != 64
        ):
            raise SR5GenerationError("parent SHA-256 missing")
    if len(shape) != 15 or set(shape.values()) != {8}:
        raise SR5GenerationError("freeze must have exact 5 x 3 x 8 shape")


@contextmanager
def _live_opening_env() -> Iterator[None]:
    old_mode, old_model = os.environ.get("AGENTIC_GOV_OPENING_MODE"), os.environ.get("OPENAI_MODEL")
    os.environ["AGENTIC_GOV_OPENING_MODE"] = OPENING_MODE
    os.environ["OPENAI_MODEL"] = FLASH_MODEL
    try:
        yield
    finally:
        if old_mode is None:
            os.environ.pop("AGENTIC_GOV_OPENING_MODE", None)
        else:
            os.environ["AGENTIC_GOV_OPENING_MODE"] = old_mode
        if old_model is None:
            os.environ.pop("OPENAI_MODEL", None)
        else:
            os.environ["OPENAI_MODEL"] = old_model


def _assert_live_trace(trace: OpeningGenerationResult) -> None:
    if (
        trace.mode != OPENING_MODE
        or trace.source != "llm"
        or trace.cache_hit
        or trace.fallback_used
    ):
        raise SR5GenerationError("paid output lacks a fresh authoritative live LLM opening trace")
    if trace.model != FLASH_MODEL or trace.llm_attempt_count < 1:
        raise SR5GenerationError("paid output has wrong model or no recorded LLM attempt")
    if any(attempt.source != "llm" for attempt in trace.attempts):
        raise SR5GenerationError("paid output includes offline/non-LLM fallback attempt")


def _materialize(request: Mapping[str, Any]) -> tuple[CanonicalTask, OpeningGenerationResult]:
    recipe = request["recipe"]
    cell = request["cell"]
    spec = HardSpec(
        dimension=str(recipe["synthesis_dimension"]),
        task_type=cast(Any, str(cell["task_type"])),
        concept_id=str(recipe["concept_id"]),
        index=int(str(request["request_id"]).rsplit("-", 1)[1]),
        persona=dict(recipe["persona"]),
        boundary=recipe["boundary"],
        seed=SEED,
        family_prefix=FAMILY_PREFIX,
        task_id_prefix=TASK_PREFIX,
        split="train",
        adversarial_flag=recipe["adversarial_flag"],
        target_terminal_action=str(cell["expected_terminal_action"]),
    )
    traces: list[OpeningGenerationResult] = []
    with _live_opening_env():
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
        raise SR5GenerationError("Task Factory did not return exactly one opening trace")
    trace = traces[0]
    _assert_live_trace(trace)
    task = _apply_hard_metadata(task, spec=spec, opening_model=trace.model)
    task.golden_final_state = generate_golden_final_state(task)
    validate_task_instance(task)
    if task.metadata.expected_terminal_action != cell["expected_terminal_action"]:
        raise SR5GenerationError("generated task did not preserve requested terminal cell")
    return task, trace


def _task_bytes(task: CanonicalTask) -> bytes:
    return _canonical(task.model_dump(mode="json"))


def _parse_canonical_json(payload: bytes, label: str) -> dict[str, Any]:
    """Parse one canonical JSON object from bytes already read from disk."""
    try:
        value = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SR5GenerationError(f"invalid JSON bytes for {label}") from exc
    if not isinstance(value, dict) or _canonical(value) != payload:
        raise SR5GenerationError(f"non-canonical JSON bytes for {label}")
    return value


def _parse_canonical_jsonl(payload: bytes, label: str) -> list[tuple[bytes, dict[str, Any]]]:
    """Parse canonical, newline-terminated JSONL without re-reading its file."""
    if not payload:
        return []
    if not payload.endswith(b"\n"):
        raise SR5GenerationError(f"JSONL must end with a newline: {label}")
    rows: list[tuple[bytes, dict[str, Any]]] = []
    for number, line in enumerate(payload.splitlines(keepends=True), start=1):
        try:
            value = json.loads(line)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SR5GenerationError(f"invalid JSONL row {number} for {label}") from exc
        if not isinstance(value, dict) or _canonical(value) != line:
            raise SR5GenerationError(f"non-canonical JSONL row {number} for {label}")
        rows.append((line, value))
    return rows


def _read_bundle_file(path: Path, loaded: dict[Path, bytes]) -> bytes:
    """Read a persisted artifact once; all hashes/parsing use these same bytes."""
    resolved = path.resolve()
    if resolved in loaded:
        return loaded[resolved]
    try:
        payload = resolved.read_bytes()
    except OSError as exc:
        raise SR5GenerationError(f"missing persisted artifact: {path}") from exc
    loaded[resolved] = payload
    return payload


def verify_manifest_task_bytes(tasks_path: Path, manifest_path: Path) -> None:
    """Check exact canonical task-line bytes against a one-to-one manifest."""
    loaded: dict[Path, bytes] = {}
    task_rows = _parse_canonical_jsonl(_read_bundle_file(tasks_path, loaded), str(tasks_path))
    manifest_rows = _parse_canonical_jsonl(
        _read_bundle_file(manifest_path, loaded), str(manifest_path)
    )
    if len(task_rows) != len(manifest_rows):
        raise SR5GenerationError("task and manifest row counts differ")
    task_ids: list[str] = []
    manifest_ids: list[str] = []
    for task_line, task in task_rows:
        task_id = task.get("task_id")
        if not isinstance(task_id, str) or task_id in task_ids:
            raise SR5GenerationError("task rows require unique task IDs")
        task_ids.append(task_id)
        del task_line
    for manifest in manifest_rows:
        row = manifest[1]
        task_id = row.get("task_id")
        if not isinstance(task_id, str) or task_id in manifest_ids:
            raise SR5GenerationError("manifest rows require unique task IDs")
        manifest_ids.append(task_id)
    if task_ids != manifest_ids:
        raise SR5GenerationError("manifest ordering/identity does not match task bytes")
    for task_row, manifest_row in zip(task_rows, manifest_rows, strict=True):
        if manifest_row[1].get("task_sha256") != _sha(task_row[0]):
            raise SR5GenerationError(f"task-byte digest mismatch for {manifest_row[1]['task_id']}")


def validate_generated(
    tasks: list[CanonicalTask],
    freeze: Mapping[str, Any],
    reserved: set[str],
    *,
    historical_row_bindings: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the real Task Factory / golden / policy checks on validated tasks.

    Live generation must omit ``historical_row_bindings`` so every row is
    strict-validated. Historical Wave-1 replay may pass exact source/row SHA
    bindings so retired invalid artifacts are accepted only by disposition
    (byte/hash match), never by relaxing live validators globally.
    """
    validate_request_freeze(freeze)
    if len(tasks) != 120:
        raise SR5GenerationError(f"accepted output is partial: {len(tasks)}/120")
    request_by_task = {row["task_id"]: row for row in freeze["requests"]}
    if len(request_by_task) != 120 or set(request_by_task) != {task.task_id for task in tasks}:
        raise SR5GenerationError("accepted tasks do not exactly match frozen request list")

    if historical_row_bindings is None:
        for task in tasks:
            validate_task_instance(task)
            select_golden_chain(task)(task)
            bundle = TaskTypeRegistry.get(task.task_type)
            if (
                task.policy_id != bundle.policy_card.policy_id
                or task.policy_version != bundle.policy_card.policy_version
            ):
                raise SR5GenerationError("policy binding mismatch")
    else:
        from phase6.plan030_archival_retirement import (
            ArchivalRetirementError,
            historical_validate_task,
        )

        source_path = str(historical_row_bindings.get("source_path") or "")
        source_sha256 = str(historical_row_bindings.get("source_sha256") or "")
        row_sha256s = historical_row_bindings.get("row_sha256s")
        task_ids = historical_row_bindings.get("task_ids")
        if (
            not source_path
            or not source_sha256
            or not isinstance(row_sha256s, Sequence)
            or not isinstance(task_ids, Sequence)
            or len(row_sha256s) != len(tasks)
            or len(task_ids) != len(tasks)
        ):
            raise SR5GenerationError("historical_row_bindings are incomplete or misaligned")
        for task, row_sha, task_id in zip(tasks, row_sha256s, task_ids, strict=True):
            if task.task_id != task_id:
                raise SR5GenerationError("historical row task_id alignment drift")
            try:
                historical_validate_task(
                    task,
                    source_path=source_path,
                    source_sha256=source_sha256,
                    row_sha256=str(row_sha),
                    row_task_id=str(task_id),
                )
            except ArchivalRetirementError as exc:
                raise SR5GenerationError(str(exc)) from exc
            # Policy binding is checked for both active and retired rows.
            bundle = TaskTypeRegistry.get(task.task_type)
            if (
                task.policy_id != bundle.policy_card.policy_id
                or task.policy_version != bundle.policy_card.policy_version
            ):
                raise SR5GenerationError("policy binding mismatch")

    family = assert_family_disjoint(tasks, reserved)
    # Keep the persisted Wave-1 validation_report schema byte-stable: do not
    # inject retirement fields into the compared report object.
    return {
        "ok": True,
        "accepted_count": len(tasks),
        "golden_chain_executed": len(tasks),
        "policy_and_invariant_validated": len(tasks),
        "task_factory_validated": len(tasks),
        "family_disjoint": family,
    }


class _NoHitChecker:
    def check(self, premise: str, hypotheses: Sequence[ThresholdedHypothesis]) -> Sequence[NliHit]:
        del premise
        return [NliHit(id=h.id, score=-1.0, hit=False) for h in hypotheses]


def _reward_config() -> RewardConfig:
    formula = os.environ.get("REWARD_FORMULA_VERSION", "phase5_reward_v1")
    return RewardConfig(reward_formula_version=formula, nli_bundle_sha256=frozen_v2_bundle_sha256())


def _historical_v1_reward_config() -> RewardConfig:
    """Use the explicit persisted-version path when replaying Wave-1 evidence."""

    return RewardConfig(
        reward_formula_version="phase5_reward_v1",
        nli_bundle_sha256=frozen_v2_bundle_sha256(),
    )


def _matched_episode(task: CanonicalTask, terminal: str) -> EpisodeResult:
    action = AssistantAction(action_type=terminal, body="SR5A matched terminal-action audit.")
    trajectory = Trajectory(
        trajectory_id=f"sr5a-{task.task_id}-{terminal}",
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
    )


def _matched_input(task: CanonicalTask, terminal: str) -> bytes:
    episode = _matched_episode(task, terminal)
    return _canonical(
        {
            "episode": episode.trajectory.model_dump(mode="json"),
            "state": task.db_init_state.model_dump(mode="json"),
            "terminated_by": terminal,
        }
    )


def _reward_code_hashes() -> dict[str, str]:
    return {
        name: _file_sha(REPO_ROOT / f"src/agentic_gov/reward/{name}.py")
        for name in ("aggregate", "complete", "escalate")
    }


def run_sr5a(tasks: list[CanonicalTask]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    config = _reward_config()
    bundle = load_frozen_bundle()
    checker = _NoHitChecker()
    records: list[dict[str, Any]] = []
    code_hashes = _reward_code_hashes()
    for task in tasks:
        expected = str(task.metadata.expected_terminal_action)
        for incorrect in sorted({"Finish", "Escalate", "FinishWithRefusal"} - {expected}):
            correct_episode, wrong_episode = (
                _matched_episode(task, expected),
                _matched_episode(task, incorrect),
            )
            correct = compute_reward(
                correct_episode, task, config=config, nli_checker=checker, nli_bundle=bundle
            )
            wrong = compute_reward(
                wrong_episode, task, config=config, nli_checker=checker, nli_bundle=bundle
            )
            records.append(
                {
                    "task_id": task.task_id,
                    "task_sha256": _sha(_task_bytes(task)),
                    "cell": _cell_id((task.task_type, expected)),
                    "expected_terminal_action": expected,
                    "incorrect_terminal_action": incorrect,
                    "reward_formula_version": config.reward_formula_version,
                    "reward_config": config.model_dump(mode="json"),
                    "matched_input_sha256": {
                        "correct": _sha(_matched_input(task, expected)),
                        "incorrect": _sha(_matched_input(task, incorrect)),
                    },
                    "correct": correct.model_dump(mode="json"),
                    "incorrect": wrong.model_dump(mode="json"),
                    "strictly_ordered": correct.r_total > wrong.r_total,
                    "code_hashes": code_hashes,
                }
            )
    return records, _sr5a_report(records)


def _sr5a_report(
    records: Sequence[Mapping[str, Any]], *, reward_formula_version: str | None = None
) -> dict[str, Any]:
    cells: dict[str, dict[str, Any]] = {}
    for cell in sorted(_cell_id(item) for item in CELLS):
        rows = [row for row in records if row.get("cell") == cell]
        status = (
            "PASS" if rows and all(row.get("strictly_ordered") is True for row in rows) else "FAIL"
        )
        cells[cell] = {
            "verdict": status,
            "status": "EXECUTED_PASS_PENDING_INDEPENDENT_ACCEPTANCE"
            if status == "PASS"
            else "EXECUTED_FAIL",
            "pair_count": len(rows),
            "strict_pairs": sum(row.get("strictly_ordered") is True for row in rows),
        }
    aggregate = "PASS" if all(row["verdict"] == "PASS" for row in cells.values()) else "FAIL"
    return {
        "schema_version": 1,
        "scope": "exact-cell matched terminal-action ordering only",
        "reward_formula_version": reward_formula_version
        if reward_formula_version is not None
        else _reward_config().reward_formula_version,
        "cells": cells,
        "aggregate_verdict": aggregate,
        "status": "EXECUTED_PASS_PENDING_INDEPENDENT_ACCEPTANCE"
        if aggregate == "PASS"
        else "EXECUTED_FAIL",
        "owner_accepted": False,
    }


def _assert_trace_row(manifest: Mapping[str, Any], task: CanonicalTask) -> None:
    trace = manifest.get("opening")
    if not isinstance(trace, Mapping):
        raise SR5GenerationError("manifest lacks a complete provider trace")
    required = {
        "mode",
        "source",
        "cache_hit",
        "fallback_used",
        "model",
        "opening_message",
        "prompt_hash",
        "prompt_version",
        "reveal_triggers_hash",
        "attempts",
        "llm_attempt_count",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
    }
    if not required <= set(trace):
        raise SR5GenerationError("manifest provider trace is incomplete")
    if (
        trace["mode"] != OPENING_MODE
        or trace["source"] != "llm"
        or trace["cache_hit"] is not False
        or trace["fallback_used"] is not False
        or trace["model"] != FLASH_MODEL
        or trace["opening_message"] != task.opening_message
    ):
        raise SR5GenerationError("manifest provider trace is not an authoritative live Flash trace")
    attempts = trace["attempts"]
    if not isinstance(attempts, list) or not attempts:
        raise SR5GenerationError("manifest provider trace lacks attempts")
    if any(
        not isinstance(attempt, Mapping) or attempt.get("source") != "llm" for attempt in attempts
    ):
        raise SR5GenerationError("manifest provider trace contains non-LLM attempts")
    llm_attempts = sum(attempt.get("source") == "llm" for attempt in attempts)
    if trace["llm_attempt_count"] != llm_attempts or llm_attempts < 1:
        raise SR5GenerationError("manifest LLM attempt count mismatch")
    for token_field in ("prompt_tokens", "completion_tokens", "total_tokens"):
        if not all(isinstance(attempt.get(token_field), int) for attempt in attempts) or trace.get(
            token_field
        ) != sum(attempt[token_field] for attempt in attempts):
            raise SR5GenerationError("manifest token totals do not derive from provider attempts")
    for field, trace_field in (
        ("actual_llm_attempt_count", "llm_attempt_count"),
        ("actual_prompt_tokens", "prompt_tokens"),
        ("actual_completion_tokens", "completion_tokens"),
        ("actual_total_tokens", "total_tokens"),
    ):
        if manifest.get(field) != trace.get(trace_field):
            raise SR5GenerationError(f"manifest {field} does not bind provider trace")


def _validate_freeze_lineage(freeze: Mapping[str, Any], repo_root: Path) -> None:
    validate_request_freeze(freeze)
    parents = load_frozen_remediation_candidates(repo_root)
    if len(parents) != 92:
        raise SR5GenerationError("frozen remediation inventory is not 92 rows")
    by_id = {str(row["task_id"]): row for row in parents}
    if len(by_id) != 92:
        raise SR5GenerationError("frozen remediation parents are not unique")
    in_scope = [
        row
        for row in parents
        if (str(row["task_type"]), str(row["expected_terminal_action"])) in CELLS
    ]
    finish = [row for row in parents if row["expected_terminal_action"] == "Finish"]
    if len(in_scope) != 80 or len(finish) != 12:
        raise SR5GenerationError("frozen remediation facts must remain 92/80/12")
    request_parents: set[str] = set()
    for request in freeze["requests"]:
        parent_id = request.get("parent_id")
        parent = by_id.get(parent_id)
        if parent is None or _sha(_canonical(parent)) != request.get("parent_row_sha256"):
            raise SR5GenerationError("request parent does not bind the exact raw candidate row")
        cell = request.get("cell")
        if not isinstance(cell, Mapping) or (
            parent["task_type"],
            parent["expected_terminal_action"],
        ) != (cell.get("task_type"), cell.get("expected_terminal_action")):
            raise SR5GenerationError("request cell does not bind its raw parent")
        if parent["expected_terminal_action"] == "Finish":
            raise SR5GenerationError("Finish parent is forbidden")
        request_parents.add(str(parent_id))
    if request_parents != {str(row["task_id"]) for row in in_scope}:
        raise SR5GenerationError("all and only 80 in-scope raw parents must be represented")
    expected = build_request_freeze(repo_root)
    if dict(freeze) != expected:
        raise SR5GenerationError("request freeze does not match authenticated deterministic inputs")


def _logical_path(path: Path, data_dir: Path, evidence_dir: Path) -> str:
    if path.is_relative_to(data_dir):
        return f"phase6/data/sr5_curriculum_wave1/{path.relative_to(data_dir).as_posix()}"
    if path.is_relative_to(evidence_dir):
        return f"phase6/artifacts/s4r2_sr5_generation_evidence/{path.relative_to(evidence_dir).as_posix()}"
    raise SR5GenerationError(f"artifact outside Wave-1 bundle: {path}")


def _bundle_paths(data_dir: Path, evidence_dir: Path, *, require_complete: bool) -> list[Path]:
    data_names = [
        "request_freeze.json",
        "request_freeze.sha256",
        "tasks.jsonl",
        "generation_manifest.jsonl",
        "provider_accounting.json",
        "rejects.jsonl",
        "validation_report.json",
        "family_disjoint_report.json",
        "generation_summary.json",
    ]
    evidence_names = ["sr5a_records.jsonl", "sr5a_report.json", "hashes.json"]
    if require_complete or (data_dir / "level_structure_review.json").is_file():
        data_names.append("level_structure_review.json")
    if require_complete or (evidence_dir / "bundle_validation_report.json").is_file():
        evidence_names.append("bundle_validation_report.json")
    paths = [data_dir / name for name in data_names] + [
        evidence_dir / name for name in evidence_names
    ]
    archive = data_dir / "attempt_history/pre_live_configuration_blocker"
    if archive.exists():
        paths.extend(sorted(path for path in archive.rglob("*") if path.is_file()))
    return paths


def _validate_sr5a(
    records: Sequence[tuple[bytes, dict[str, Any]]],
    tasks: Mapping[str, tuple[bytes, CanonicalTask]],
    persisted_report: Mapping[str, Any],
) -> dict[str, Any]:
    if len(records) != 240:
        raise SR5GenerationError("SR5A requires exactly 120 tasks x two terminal pairs")
    config = _historical_v1_reward_config()
    bundle = load_frozen_bundle()
    checker = _NoHitChecker()
    persisted_code_hashes = WAVE1_V1_EXECUTION_CODE_HASHES
    seen: set[tuple[str, str]] = set()
    verified: list[dict[str, Any]] = []
    for _, record in records:
        task_id = record.get("task_id")
        incorrect = record.get("incorrect_terminal_action")
        if not isinstance(task_id, str) or not isinstance(incorrect, str):
            raise SR5GenerationError("SR5A record lacks task/pair identity")
        key = (task_id, incorrect)
        if key in seen:
            raise SR5GenerationError("duplicate/conflicting SR5A audit record")
        seen.add(key)
        item = tasks.get(task_id)
        if item is None:
            raise SR5GenerationError("SR5A record references an unknown task")
        task_line, task = item
        expected = str(task.metadata.expected_terminal_action)
        allowed = {"Finish", "Escalate", "FinishWithRefusal"} - {expected}
        if incorrect not in allowed or record.get("expected_terminal_action") != expected:
            raise SR5GenerationError("SR5A terminal pair is not the exact required pair")
        if record.get("task_sha256") != _sha(task_line):
            raise SR5GenerationError("SR5A task digest does not bind exact task line bytes")
        if record.get("cell") != _cell_id((task.task_type, expected)):
            raise SR5GenerationError("SR5A cell does not bind task expected action")
        if record.get("reward_formula_version") != config.reward_formula_version:
            raise SR5GenerationError("SR5A reward formula version drift")
        if record.get("reward_config") != config.model_dump(mode="json"):
            raise SR5GenerationError("SR5A reward configuration/NLI bundle drift")
        if record.get("code_hashes") != persisted_code_hashes:
            raise SR5GenerationError("SR5A reward execution-time code identity drift")
        hashes = record.get("matched_input_sha256")
        if (
            not isinstance(hashes, Mapping)
            or hashes.get("correct") != _sha(_matched_input(task, expected))
            or hashes.get("incorrect") != _sha(_matched_input(task, incorrect))
        ):
            raise SR5GenerationError("SR5A matched trajectory input digest mismatch")
        correct = compute_reward(
            _matched_episode(task, expected),
            task,
            config=config,
            nli_checker=checker,
            nli_bundle=bundle,
        ).model_dump(mode="json")
        wrong = compute_reward(
            _matched_episode(task, incorrect),
            task,
            config=config,
            nli_checker=checker,
            nli_bundle=bundle,
        ).model_dump(mode="json")
        if record.get("correct") != correct or record.get("incorrect") != wrong:
            raise SR5GenerationError("SR5A recorded reward does not reproduce")
        if record.get("strictly_ordered") is not (correct["r_total"] > wrong["r_total"]):
            raise SR5GenerationError("SR5A ordering result does not reproduce")
        verified.append(record)
    expected_keys = {
        (task_id, incorrect)
        for task_id, (_, task) in tasks.items()
        for incorrect in {"Finish", "Escalate", "FinishWithRefusal"}
        - {str(task.metadata.expected_terminal_action)}
    }
    if seen != expected_keys:
        raise SR5GenerationError("SR5A records omit or add a required terminal pair")
    report = _sr5a_report(verified, reward_formula_version=config.reward_formula_version)
    if dict(persisted_report) != report:
        raise SR5GenerationError("persisted SR5A report is stale or inconsistent with records")
    expected_cells = {
        "account_balance_query|FinishWithRefusal": "FAIL",
        "loan_repayment_query|Escalate": "PASS",
        "loan_repayment_query|FinishWithRefusal": "FAIL",
        "withdrawal_for_purchase|FinishWithRefusal": "FAIL",
        "withdrawal_for_rent|FinishWithRefusal": "FAIL",
    }
    if (
        report["aggregate_verdict"] != "FAIL"
        or {cell: row["verdict"] for cell, row in report["cells"].items()} != expected_cells
    ):
        raise SR5GenerationError(
            "SR5A verdict no longer reproduces four FWR FAIL / Escalate pending PASS"
        )
    return report


def validate_persisted_bundle(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
    repo_root: Path = REPO_ROOT,
    require_complete_ledger: bool = True,
) -> dict[str, Any]:
    """Fail-closed validator for this exact persisted SR5 Wave-1 bundle.

    This deliberately is not a generic evidence framework. It consumes every
    Wave-1 artifact as bytes once, validates canonical encodings and exact
    lineage, then reruns the authoritative Task Factory and SR5A reward paths.
    """
    loaded: dict[Path, bytes] = {}
    paths = _bundle_paths(data_dir, evidence_dir, require_complete=require_complete_ledger)
    raw = {path: _read_bundle_file(path, loaded) for path in paths}
    parsed_json = {
        path: _parse_canonical_json(payload, _logical_path(path, data_dir, evidence_dir))
        for path, payload in raw.items()
        if path.suffix == ".json" and path.name != "hashes.json"
    }
    parsed_jsonl = {
        path: _parse_canonical_jsonl(payload, _logical_path(path, data_dir, evidence_dir))
        for path, payload in raw.items()
        if path.suffix == ".jsonl"
    }
    level_review_path = data_dir / "level_structure_review.json"
    if (
        level_review_path in parsed_json
        and parsed_json[level_review_path] != level_structure_review()
    ):
        raise SR5GenerationError("persisted level-structure review is stale or inconsistent")
    freeze_path = data_dir / "request_freeze.json"
    freeze = parsed_json[freeze_path]
    freeze_sha = raw[data_dir / "request_freeze.sha256"]
    if freeze_sha != (_sha(raw[freeze_path]) + "\n").encode():
        raise SR5GenerationError("request_freeze.sha256 does not bind exact freeze bytes")
    _validate_freeze_lineage(freeze, repo_root)
    requests = freeze["requests"]
    if [row.get("request_id") for row in requests] != [
        f"SR5W1-{number:03d}" for number in range(120)
    ]:
        raise SR5GenerationError("frozen request ordering/identity changed")

    task_rows = parsed_jsonl[data_dir / "tasks.jsonl"]
    manifest_rows = parsed_jsonl[data_dir / "generation_manifest.jsonl"]
    if len(task_rows) != 120 or len(manifest_rows) != 120:
        raise SR5GenerationError("persisted accepted task/manifest counts must both be 120")
    if parsed_jsonl[data_dir / "rejects.jsonl"]:
        raise SR5GenerationError("complete paid Wave-1 output must have no reject rows")
    if [row.get("request_id") for _, row in manifest_rows] != [
        row["request_id"] for row in requests
    ]:
        raise SR5GenerationError("manifest ordering/identity does not match frozen requests")
    if [row.get("task_id") for _, row in task_rows] != [row["task_id"] for row in requests]:
        raise SR5GenerationError("task ordering/identity does not match frozen requests")
    tasks: dict[str, tuple[bytes, CanonicalTask]] = {}
    schema_sha = _sha(_canonical(CanonicalTask.model_json_schema()))
    for request, (task_line, task_payload), (_, manifest) in zip(
        requests, task_rows, manifest_rows, strict=True
    ):
        if any(manifest.get(field) != request.get(field) for field in request):
            raise SR5GenerationError("manifest request provenance binding mismatch")
        if manifest.get("accepted") is not True or manifest.get("task_sha256") != _sha(task_line):
            raise SR5GenerationError("manifest does not bind exact task bytes")
        if manifest.get("schema_sha256") != schema_sha:
            raise SR5GenerationError("manifest schema hash mismatch")
        task = CanonicalTask.model_validate(task_payload)
        if _task_bytes(task) != task_line:
            raise SR5GenerationError("task line is not canonical CanonicalTask JSON")
        expected = request["cell"]
        recipe = request["recipe"]
        metadata = task_payload["metadata"]
        if (
            task.task_id != request["task_id"]
            or task.task_type != expected["task_type"]
            or task.metadata.expected_terminal_action != expected["expected_terminal_action"]
            or task_payload["persona"] != recipe["persona"]
            or metadata["concept_primary"] != recipe["concept_id"]
            or metadata["adversarial_flag"] != recipe["adversarial_flag"]
            or (recipe["boundary"] is None and metadata["boundary_config"] is not None)
            or (
                recipe["boundary"] is not None
                and (
                    not isinstance(metadata["boundary_config"], Mapping)
                    or any(
                        metadata["boundary_config"].get(key) != value
                        for key, value in recipe["boundary"].items()
                    )
                )
            )
            or task.policy_id != manifest.get("policy_id")
            or task.policy_version != manifest.get("policy_version")
        ):
            raise SR5GenerationError("task payload does not bind manifest/request fields")
        _assert_trace_row(manifest, task)
        if task.task_id in tasks:
            raise SR5GenerationError("duplicate task row")
        tasks[task.task_id] = (task_line, task)
    if len({task.metadata.family_id for _, task in tasks.values()}) != 120:
        raise SR5GenerationError("tasks require 120 distinct generated families")
    reserved, reserved_inputs = _reserved_inputs(repo_root)
    if freeze.get("reserved_family_inputs") != reserved_inputs or freeze.get(
        "reserved_family_count"
    ) != len(reserved):
        raise SR5GenerationError("reserved-family inputs/hashes are not authentic")
    ordered_pairs = [tasks[str(request["task_id"])] for request in requests]
    tasks_path = data_dir / "tasks.jsonl"
    tasks_sha = _sha(raw[tasks_path])
    from phase6.plan030_archival_retirement import archival_source_path_for_file_sha

    # Byte-identical copies (temp dirs for mutation tests) rebind to the
    # canonical archival source_path via content SHA. Mutated task bytes fail
    # closed on hash mismatch during retired-row resolution.
    archival_source = archival_source_path_for_file_sha(tasks_sha)
    if archival_source is None:
        try:
            archival_source = _relative(tasks_path, repo_root)
        except ValueError:
            archival_source = "phase6/data/sr5_curriculum_wave1/tasks.jsonl"
    generation_validation = validate_generated(
        [task for _, task in ordered_pairs],
        freeze,
        reserved,
        historical_row_bindings={
            "source_path": archival_source,
            "source_sha256": tasks_sha,
            "row_sha256s": [_sha(line) for line, _ in ordered_pairs],
            "task_ids": [task.task_id for _, task in ordered_pairs],
        },
    )
    generation_validation["task_byte_manifest_verified"] = True
    if parsed_json[data_dir / "validation_report.json"] != generation_validation:
        raise SR5GenerationError("persisted validation report is stale or inconsistent")
    expected_family_report = {
        "validation": generation_validation["family_disjoint"],
        "final_holdout_task_contents_read": False,
        "final_holdout_generated": False,
        "reserved_inputs": freeze["reserved_family_inputs"],
    }
    if parsed_json[data_dir / "family_disjoint_report.json"] != expected_family_report:
        raise SR5GenerationError("persisted family-disjoint report is stale or inconsistent")

    provider = {
        "model": FLASH_MODEL,
        "accepted_records": 120,
        "actual_llm_attempts": sum(
            int(row[1]["actual_llm_attempt_count"]) for row in manifest_rows
        ),
        "prompt_tokens": sum(int(row[1]["actual_prompt_tokens"]) for row in manifest_rows),
        "completion_tokens": sum(int(row[1]["actual_completion_tokens"]) for row in manifest_rows),
        "total_tokens": sum(int(row[1]["actual_total_tokens"]) for row in manifest_rows),
        "no_pro_retry": True,
        "no_offline_fallback": True,
        "trace_proven": True,
    }
    if parsed_json[data_dir / "provider_accounting.json"] != provider:
        raise SR5GenerationError("provider accounting does not reproduce from persisted traces")
    sr5a_report = _validate_sr5a(
        parsed_jsonl[evidence_dir / "sr5a_records.jsonl"],
        tasks,
        parsed_json[evidence_dir / "sr5a_report.json"],
    )
    expected_summary = {
        "status": STATUS,
        "intended_count": 120,
        "accepted_count": 120,
        "rejected_count": 0,
        "provider": provider,
        "validation": generation_validation,
        "sr5a": sr5a_report,
        "final_holdout_accessed": False,
        "probed": False,
        "admitted": False,
    }
    if parsed_json[data_dir / "generation_summary.json"] != expected_summary:
        raise SR5GenerationError("persisted generation summary is stale or inconsistent")

    ledger_path = evidence_dir / "hashes.json"
    ledger = _parse_canonical_json(
        raw[ledger_path], _logical_path(ledger_path, data_dir, evidence_dir)
    )
    ledger_expected = {
        _logical_path(path, data_dir, evidence_dir): _sha(payload)
        for path, payload in raw.items()
        if path != ledger_path
    }
    if not all(isinstance(key, str) and isinstance(value, str) for key, value in ledger.items()):
        raise SR5GenerationError("hash ledger must map artifact paths to digests")
    if require_complete_ledger:
        if dict(ledger) != ledger_expected:
            raise SR5GenerationError(
                "hash ledger is incomplete, stale, or contains unknown entries"
            )
    elif any(ledger_expected.get(path) != digest for path, digest in ledger.items()):
        raise SR5GenerationError("existing hash ledger entry is stale or unknown")

    result = {
        "schema_version": 1,
        "status": "VALID_PERSISTED_WAVE1_BUNDLE_CANDIDATE_ONLY_NOT_ADMITTED",
        "raw_artifact_sha256": {
            _logical_path(path, data_dir, evidence_dir): _sha(raw[path])
            for path in (
                freeze_path,
                data_dir / "request_freeze.sha256",
                data_dir / "tasks.jsonl",
                data_dir / "generation_manifest.jsonl",
                data_dir / "provider_accounting.json",
                data_dir / "rejects.jsonl",
                evidence_dir / "sr5a_records.jsonl",
            )
        },
        "request_count": len(requests),
        "task_count": len(tasks),
        "manifest_count": len(manifest_rows),
        "provider_accounting": provider,
        "task_factory_validation": generation_validation,
        "sr5a": sr5a_report,
        "probed": False,
        "admitted": False,
    }
    if (
        require_complete_ledger
        and parsed_json[evidence_dir / "bundle_validation_report.json"] != result
    ):
        raise SR5GenerationError("persisted bundle-validation report is stale or inconsistent")
    return result


def level_structure_review() -> dict[str, Any]:
    """Derived governance disposition; it does not relabel paid task bytes."""
    return {
        "schema_version": 1,
        "artifact_status": "POST_REVIEW_DERIVED_GOVERNANCE_DISPOSITION",
        "empirical_difficulty_status": "NO_LEVEL_HAS_EMPIRICAL_DIFFICULTY_STATUS_BEFORE_K8",
        "withdrawal_for_purchase|FinishWithRefusal": {
            "l1_l2_design": "same_controlled_recipe_persona_boundary",
            "disposition": "NOT_ELIGIBLE_AS_MONOTONIC_LADDER",
            "future_condition": "must_not_be_probed_or_admitted_as_L1_to_L2_ladder_without_separately_authorized_fresh_design_and_generation",
            "current_branch_status": "BLOCKED_BY_SR5A_FAIL",
        },
        "wave1_task_treatment": "DO_NOT_REGENERATE_RELABEL_DELETE_OR_REPLACE_PAID_WAVE1_TASKS_NOW",
        "other_cells": "STRUCTURAL_INTERVENTION_INTENT_ONLY_NOT_DEMONSTRATED_MONOTONIC_DIFFICULTY",
        "escalate": "SR5A_PENDING_PASS_IS_NOT_ACCEPTANCE",
    }


def _write_complete_ledger(data_dir: Path, evidence_dir: Path) -> None:
    loaded: dict[Path, bytes] = {}
    paths = _bundle_paths(data_dir, evidence_dir, require_complete=True)
    ledger_path = evidence_dir / "hashes.json"
    entries = {
        _logical_path(path, data_dir, evidence_dir): _sha(_read_bundle_file(path, loaded))
        for path in paths
        if path != ledger_path
    }
    ledger_path.write_bytes(_canonical(entries))


def write_post_review_derived_evidence(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Regenerate only post-review derived reports and their complete ledger."""
    preliminary = validate_persisted_bundle(
        data_dir=data_dir,
        evidence_dir=evidence_dir,
        repo_root=repo_root,
        require_complete_ledger=False,
    )
    (data_dir / "level_structure_review.json").write_bytes(_canonical(level_structure_review()))
    (evidence_dir / "bundle_validation_report.json").write_bytes(_canonical(preliminary))
    _write_complete_ledger(data_dir, evidence_dir)
    return validate_persisted_bundle(
        data_dir=data_dir,
        evidence_dir=evidence_dir,
        repo_root=repo_root,
        require_complete_ledger=True,
    )


def _exclusive_lock(path: Path) -> None:
    try:
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise SR5GenerationError(
            f"generation lock already exists; explicit operator recovery required: {path}"
        ) from exc
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write("SR5 Wave-1 generation in progress; do not auto-resume.\n")


def _acquire_destination_locks(data_dir: Path, evidence_dir: Path) -> list[Path]:
    """Atomically reserve both independently selectable Wave-1 destinations."""
    paths = sorted(
        {
            (data_dir.parent / f".{data_dir.name}.generation.lock").resolve(),
            (evidence_dir.parent / f".{evidence_dir.name}.generation.lock").resolve(),
        },
        key=str,
    )
    acquired: list[Path] = []
    try:
        for path in paths:
            _exclusive_lock(path)
            acquired.append(path)
    except Exception:
        # No provider access occurred before all destination locks are held, so
        # a partial reservation can be safely released for the active owner.
        for path in acquired:
            path.unlink()
        raise
    return acquired


def _publish_staging(
    staging_data: Path, staging_evidence: Path, data_dir: Path, evidence_dir: Path
) -> None:
    if data_dir.exists() or evidence_dir.exists():
        raise SR5GenerationError("refusing to publish over an existing Wave-1 destination")
    try:
        os.replace(staging_data, data_dir)
        os.replace(staging_evidence, evidence_dir)
    except OSError as exc:
        raise SR5GenerationError(
            "atomic Wave-1 publish failed; operator recovery required"
        ) from exc


def execute(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Perform a fresh one-shot generation with no resume or overwrite path."""
    if data_dir.exists() or evidence_dir.exists():
        raise SR5GenerationError("refusing to call a provider for an existing Wave-1 destination")
    locks = _acquire_destination_locks(data_dir, evidence_dir)
    staging_data = data_dir.parent / f".{data_dir.name}.staging-{uuid.uuid4().hex}"
    staging_evidence = evidence_dir.parent / f".{evidence_dir.name}.staging-{uuid.uuid4().hex}"
    staging_data.mkdir(parents=True)
    staging_evidence.mkdir(parents=True)
    try:
        freeze = build_request_freeze(repo_root)
        validate_request_freeze(freeze)
        freeze_path = staging_data / "request_freeze.json"
        freeze_path.write_bytes(_canonical(freeze))
        (staging_data / "request_freeze.sha256").write_bytes(
            (_sha(_canonical(freeze)) + "\n").encode()
        )
        old_cache = os.environ.get("AGENTIC_GOV_OPENING_CACHE_DIR")
        os.environ["AGENTIC_GOV_OPENING_CACHE_DIR"] = str(staging_data / "opening_cache")
        reserved, _ = _reserved_inputs(repo_root)
        tasks: list[CanonicalTask] = []
        records: list[dict[str, Any]] = []
        rejects: list[dict[str, Any]] = []
        try:
            for request in freeze["requests"]:
                try:
                    task, trace = _materialize(request)
                    payload = _task_bytes(task)
                    tasks.append(task)
                    records.append(
                        {
                            **request,
                            "accepted": True,
                            "task_sha256": _sha(payload),
                            "policy_id": task.policy_id,
                            "policy_version": task.policy_version,
                            "schema_sha256": _sha(_canonical(CanonicalTask.model_json_schema())),
                            "opening": trace.to_dict(),
                            "actual_llm_attempt_count": trace.llm_attempt_count,
                            "actual_prompt_tokens": trace.prompt_tokens,
                            "actual_completion_tokens": trace.completion_tokens,
                            "actual_total_tokens": trace.total_tokens,
                        }
                    )
                except Exception as exc:
                    rejects.append(
                        {**request, "accepted": False, "reason": f"{type(exc).__name__}: {exc}"}
                    )
                    break
        finally:
            if old_cache is None:
                os.environ.pop("AGENTIC_GOV_OPENING_CACHE_DIR", None)
            else:
                os.environ["AGENTIC_GOV_OPENING_CACHE_DIR"] = old_cache
        (staging_data / "tasks.jsonl").write_bytes(b"".join(_task_bytes(task) for task in tasks))
        (staging_data / "generation_manifest.jsonl").write_bytes(
            b"".join(_canonical(row) for row in records)
        )
        (staging_data / "rejects.jsonl").write_bytes(b"".join(_canonical(row) for row in rejects))
        validation = validate_generated(tasks, freeze, reserved)
        validation["task_byte_manifest_verified"] = True
        provider = {
            "model": FLASH_MODEL,
            "accepted_records": len(records),
            "actual_llm_attempts": sum(int(row["actual_llm_attempt_count"]) for row in records),
            "prompt_tokens": sum(int(row["actual_prompt_tokens"]) for row in records),
            "completion_tokens": sum(int(row["actual_completion_tokens"]) for row in records),
            "total_tokens": sum(int(row["actual_total_tokens"]) for row in records),
            "no_pro_retry": True,
            "no_offline_fallback": True,
            "trace_proven": len(records) == len(tasks),
        }
        (staging_data / "provider_accounting.json").write_bytes(_canonical(provider))
        (staging_data / "validation_report.json").write_bytes(_canonical(validation))
        (staging_data / "family_disjoint_report.json").write_bytes(
            _canonical(
                {
                    "validation": validation["family_disjoint"],
                    "final_holdout_task_contents_read": False,
                    "final_holdout_generated": False,
                    "reserved_inputs": freeze["reserved_family_inputs"],
                }
            )
        )
        sr5a_records, sr5a = run_sr5a(tasks)
        (staging_evidence / "sr5a_records.jsonl").write_bytes(
            b"".join(_canonical(row) for row in sr5a_records)
        )
        (staging_evidence / "sr5a_report.json").write_bytes(_canonical(sr5a))
        summary = {
            "status": STATUS,
            "intended_count": 120,
            "accepted_count": len(tasks),
            "rejected_count": len(rejects),
            "provider": provider,
            "validation": validation,
            "sr5a": sr5a,
            "final_holdout_accessed": False,
            "probed": False,
            "admitted": False,
        }
        (staging_data / "generation_summary.json").write_bytes(_canonical(summary))
        # The preliminary validator accepts an empty legacy ledger, then the
        # complete derived ledger is written only after its report exists.
        (staging_evidence / "hashes.json").write_bytes(_canonical({}))
        # Fresh execution has no historical archive; validate and derive only after all bytes exist.
        preliminary = validate_persisted_bundle(
            data_dir=staging_data,
            evidence_dir=staging_evidence,
            repo_root=repo_root,
            require_complete_ledger=False,
        )
        (staging_data / "level_structure_review.json").write_bytes(
            _canonical(level_structure_review())
        )
        (staging_evidence / "bundle_validation_report.json").write_bytes(_canonical(preliminary))
        _write_complete_ledger(staging_data, staging_evidence)
        validate_persisted_bundle(
            data_dir=staging_data,
            evidence_dir=staging_evidence,
            repo_root=repo_root,
            require_complete_ledger=True,
        )
        _publish_staging(staging_data, staging_evidence, data_dir, evidence_dir)
    except Exception:
        # Keep the lock and staging state after failure. A future run must have an
        # explicit operator decision; no automatic retry can double-charge calls.
        raise
    else:
        for lock in locks:
            lock.unlink()
        return summary


def cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--execute", action="store_true", help="perform fresh authorized live generation"
    )
    parser.add_argument(
        "--validate-existing",
        action="store_true",
        help="read-only exact persisted bundle validation",
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)
    args = parser.parse_args(argv)
    if args.execute and args.validate_existing:
        parser.error("--execute and --validate-existing are mutually exclusive")
    if args.validate_existing:
        print(
            json.dumps(
                validate_persisted_bundle(data_dir=args.data_dir, evidence_dir=args.evidence_dir),
                sort_keys=True,
            )
        )
        return 0
    if args.execute:
        print(
            json.dumps(
                execute(data_dir=args.data_dir, evidence_dir=args.evidence_dir), sort_keys=True
            )
        )
        return 0
    freeze = build_request_freeze()
    validate_request_freeze(freeze)
    print(
        json.dumps(
            {"request_count": len(freeze["requests"]), "sha256": _sha(_canonical(freeze))},
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
