"""CPU-only, non-executing training-readiness preflight for frozen Reward-v3 K8 facts.

This is deliberately not a training package: it selects only hash-bound K8
candidate records, preserves every source tier, and reports the current trainer
integration blocker without initializing ART, CUDA, a provider, or a model.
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

from phase6.s4r2_final_eval_contract import (
    RECOVERY_C0_C15_TRAINING_ACTION_CENTER,
    RECOVERY_C0_C15_TRAINING_ACTION_SHARES,
    abf_finish_cell,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE_DATA = REPO_ROOT / "phase6/data/sr5_final_prepared_pool_k8_preflight"
AUDIT_PATH = REPO_ROOT / "phase6/artifacts/sr5_final_reward_v3_k8_cpu_post_run_audit_20260724/audit.json"
CLASSIFICATION_PATH = REPO_ROOT / (
    "phase6/artifacts/sr5_final_reward_v3_k8_cuda_execution_evidence/"
    "sr5_final_reward_v3_k8_20260724_014656/classification_report.json"
)
DEFAULT_DATA_DIR = REPO_ROOT / "phase6/data/sr5_final_reward_v3_k8_cpu_training_readiness_preflight"
DEFAULT_EVIDENCE_DIR = REPO_ROOT / "phase6/artifacts/sr5_final_reward_v3_k8_cpu_training_readiness_preflight_20260724"

GRADIENT = "GRADIENT_CANDIDATE_ONLY_NOT_ADMISSION_NOT_TRAINING"
FORBIDDEN_CLASSIFICATIONS = {
    "MONITORING_ONLY_NEVER_GRADIENT", "NON_GRADIENT", "UNKNOWN_FAIL_CLOSED"
}
ACTIONS = ("Finish", "Escalate", "FinishWithRefusal")
RANGE80 = {"Finish": 40, "Escalate": 24, "FinishWithRefusal": 16}
CENTER64 = {"Finish": 32, "Escalate": 16, "FinishWithRefusal": 16}
SELECTOR_ID = "sr5-reward-v3-k8-unique-coverage-first-v1"


class TrainingReadinessError(RuntimeError):
    """A frozen input or non-executing readiness invariant is unsafe."""


def _canonical(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def _sha_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha(value: Any) -> str:
    return _sha_bytes(_canonical(value))


def _file_sha(path: Path) -> str:
    return _sha_bytes(path.read_bytes())


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_bytes())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TrainingReadinessError(f"invalid JSON input: {path}") from exc
    if not isinstance(value, dict):
        raise TrainingReadinessError(f"JSON object required: {path}")
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    try:
        lines = path.read_bytes().splitlines(keepends=True)
    except OSError as exc:
        raise TrainingReadinessError(f"missing JSONL input: {path}") from exc
    rows: list[dict[str, Any]] = []
    for number, line in enumerate(lines, 1):
        try:
            row = json.loads(line)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise TrainingReadinessError(f"invalid JSONL at {path}:{number}") from exc
        if not isinstance(row, dict) or _canonical(row) != line:
            raise TrainingReadinessError(f"noncanonical JSONL at {path}:{number}")
        rows.append(row)
    return rows


def _input_identity() -> dict[str, str]:
    return {
        str(AUDIT_PATH.relative_to(REPO_ROOT)): _file_sha(AUDIT_PATH),
        str(CLASSIFICATION_PATH.relative_to(REPO_ROOT)): _file_sha(CLASSIFICATION_PATH),
        str((SOURCE_DATA / "balanced_candidate_skeleton.jsonl").relative_to(REPO_ROOT)): _file_sha(SOURCE_DATA / "balanced_candidate_skeleton.jsonl"),
        str((SOURCE_DATA / "reward_v3_k8_execution_freeze.json").relative_to(REPO_ROOT)): _file_sha(SOURCE_DATA / "reward_v3_k8_execution_freeze.json"),
    }


def _load_eligible() -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    audit = _read_json(AUDIT_PATH)
    classification = _read_json(CLASSIFICATION_PATH)
    freeze = _read_json(SOURCE_DATA / "reward_v3_k8_execution_freeze.json")
    skeleton_rows = _read_jsonl(SOURCE_DATA / "balanced_candidate_skeleton.jsonl")
    skeleton = {str(row.get("prepared_candidate_id")): row for row in skeleton_rows}
    candidates = classification.get("candidates")
    if not isinstance(candidates, list) or len(candidates) != 390 or len(skeleton) != 390:
        raise TrainingReadinessError("expected exact 390-row K8 classification/skeleton inputs")
    if len({str(row.get("prepared_candidate_id")) for row in candidates if isinstance(row, Mapping)}) != 390:
        raise TrainingReadinessError("classification candidates are not unique")
    eligible: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    for raw in candidates:
        if not isinstance(raw, Mapping):
            raise TrainingReadinessError("classification candidate is malformed")
        candidate_id = raw.get("prepared_candidate_id")
        if not isinstance(candidate_id, str) or candidate_id not in skeleton:
            raise TrainingReadinessError("classification/skeleton candidate join failed")
        status = raw.get("classification")
        if not isinstance(status, str):
            raise TrainingReadinessError("classification status is malformed")
        counts[status] += 1
        if status != GRADIENT:
            continue
        base = skeleton[candidate_id]
        if raw.get("valid_unique_episode_count") != 8 or raw.get("k") != 8:
            raise TrainingReadinessError("gradient candidate is not complete exact K8")
        score = raw.get("r_complete_one_count")
        if not isinstance(score, int) or not 2 <= score <= 6:
            raise TrainingReadinessError("gradient candidate K8 score is outside 2..6")
        if base.get("expected_terminal_action") not in ACTIONS:
            raise TrainingReadinessError("gradient candidate action is unknown")
        if (
            raw.get("classification") != GRADIENT
            or base.get("admission_boundary") != "NOT_ADMISSION_NOT_GRADIENT_ELIGIBLE_NOT_TRAINING_PACKET"
        ):
            raise TrainingReadinessError("candidate authorization boundary drifted")
        eligible.append({**base, "k8_classification": dict(raw)})
    expected = {GRADIENT: 175, "MONITORING_ONLY_NEVER_GRADIENT": 111, "NON_GRADIENT": 78, "UNKNOWN_FAIL_CLOSED": 26}
    if dict(counts) != expected or len(eligible) != 175:
        raise TrainingReadinessError("frozen K8 classification totals drifted")
    if audit.get("gradient_candidate_only", {}).get("candidate_count") != 175:
        raise TrainingReadinessError("post-run audit does not attest 175 gradient candidates")
    reward = freeze.get("reward_v3_k8_contract", {}).get("authoritative_reward")
    if not isinstance(reward, Mapping) or not all(isinstance(reward.get(key), str) for key in ("binding_id", "config_sha256", "reward_formula_version")):
        raise TrainingReadinessError("frozen Reward-v3 identity is unavailable")
    return sorted(eligible, key=lambda row: str(row["prepared_candidate_id"])), freeze, audit


def _rank(candidate: Mapping[str, Any], *, selection_key: str) -> str:
    return _sha_bytes((selection_key + "\0" + str(candidate["prepared_candidate_id"])).encode())


def _select_action(candidates: Sequence[Mapping[str, Any]], count: int, *, action: str, selection_key: str) -> list[dict[str, Any]]:
    """Greedy coverage-first selection with stable hash-only tie breaks.

    It first preserves an unseen value of source/task_type/tier/difficulty/K8
    score whenever possible; no scalar reward, duplicate, resampling, or weight
    is introduced.
    """
    pool = [dict(row) for row in candidates if row["expected_terminal_action"] == action]
    if len(pool) < count:
        raise TrainingReadinessError(f"insufficient {action} candidates")
    selected: list[dict[str, Any]] = []
    seen = {field: set() for field in ("source", "task_type", "prepared_tier", "structural_level", "score")}
    while len(selected) < count:
        def priority(row: Mapping[str, Any]) -> tuple[int, str]:
            score = int(row["k8_classification"]["r_complete_one_count"])
            values = {"source": row["source"], "task_type": row["task_type"], "prepared_tier": row["prepared_tier"], "structural_level": row["structural_level"], "score": score}
            novelty = sum(value not in seen[field] for field, value in values.items())
            return (-novelty, _rank(row, selection_key=selection_key))
        chosen = min(pool, key=priority)
        pool.remove(chosen)
        selected.append(chosen)
        for field, value in (("source", chosen["source"]), ("task_type", chosen["task_type"]), ("prepared_tier", chosen["prepared_tier"]), ("structural_level", chosen["structural_level"]), ("score", int(chosen["k8_classification"]["r_complete_one_count"]))):
            seen[field].add(value)
    return selected


def _select(eligible: Sequence[Mapping[str, Any]], quotas: Mapping[str, int], *, label: str, freeze_sha: str) -> list[dict[str, Any]]:
    if set(quotas) != set(ACTIONS):
        raise TrainingReadinessError("action quota keys drifted")
    key = f"{SELECTOR_ID}|{freeze_sha}|{label}"
    selected = [
        row
        for action in ACTIONS
        for row in _select_action(eligible, quotas[action], action=action, selection_key=key)
    ]
    if len(selected) != len({str(row["prepared_candidate_id"]) for row in selected}):
        raise TrainingReadinessError("selection duplicated a candidate")
    return sorted(selected, key=lambda row: str(row["prepared_candidate_id"]))


def _candidate_record(row: Mapping[str, Any], *, label: str, input_hashes: Mapping[str, str], freeze: Mapping[str, Any]) -> dict[str, Any]:
    classified = row["k8_classification"]
    record = {
        "schema_version": 1,
        "record_type": "reward_v3_k8_unique_candidate_not_training_input",
        "selection_label": label,
        "prepared_candidate_id": row["prepared_candidate_id"],
        "task_id": row["task_id"],
        "expected_terminal_action": row["expected_terminal_action"],
        "source": row["source"],
        "task_type": row["task_type"],
        "prepared_tier": row["prepared_tier"],
        "tier_source": row["tier_source"],
        "source_skeleton_status": row["status"],
        "source_admission_boundary": row["admission_boundary"],
        "structural_level": row["structural_level"],
        "family_id": row["family_id"],
        "full_payload_identity": row["full_payload_identity"],
        "canonical_task_input_identity": row["canonical_task_input_identity"],
        "canonical_task_reference": row["canonical_task_reference"],
        "native_provenance_row_sha256": row["native_provenance_row_sha256"],
        "source_skeleton_row_sha256": row["skeleton_row_sha256"],
        "k8": {"k": classified["k"], "valid_unique_episode_count": classified["valid_unique_episode_count"], "r_complete_one_count": classified["r_complete_one_count"], "classification": classified["classification"], "reason": classified["reason"]},
        "reward_v3_identity": freeze["reward_v3_k8_contract"]["authoritative_reward"],
        "freeze_sha256": _file_sha(SOURCE_DATA / "reward_v3_k8_execution_freeze.json"),
        "schedule_sha256": freeze["episodes"]["schedule_sha256"],
        "source_input_sha256": dict(sorted(input_hashes.items())),
        "selection_policy": SELECTOR_ID,
        "weight": "FORBIDDEN_NO_WEIGHTING",
        "multiplicity": 1,
        "authorization_boundary": "CPU_READINESS_ONLY_NOT_ADMISSION_NOT_TRAINING_NOT_TEN_STEP_PACKET",
    }
    record["candidate_record_sha256"] = _sha(record)
    return record


def _distribution(rows: Sequence[Mapping[str, Any]], field: str) -> dict[str, int]:
    if field == "k8_score":
        values = (str(row["k8"]["r_complete_one_count"]) for row in rows)
    else:
        values = (str(row[field]) for row in rows)
    return dict(sorted(Counter(values).items()))


def _coverage(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, int]]:
    return {field: _distribution(rows, field) for field in ("source", "task_type", "prepared_tier", "structural_level", "k8_score")}


def _validate_selection(rows: Sequence[Mapping[str, Any]], quotas: Mapping[str, int], *, eligible_ids: set[str]) -> None:
    if len(rows) != sum(quotas.values()) or len({row["prepared_candidate_id"] for row in rows}) != len(rows):
        raise TrainingReadinessError("selected records are not exact unique quotas")
    if Counter(row["expected_terminal_action"] for row in rows) != Counter(quotas):
        raise TrainingReadinessError("selected action quotas drifted")
    if any(row["prepared_candidate_id"] not in eligible_ids for row in rows):
        raise TrainingReadinessError("non-gradient candidate inclusion")
    if any(row["k8"]["classification"] != GRADIENT or row["k8"]["valid_unique_episode_count"] != 8 or not 2 <= row["k8"]["r_complete_one_count"] <= 6 for row in rows):
        raise TrainingReadinessError("selected K8 gate drifted")
    abf = abf_finish_cell()
    if any((row["task_type"], row["expected_terminal_action"]) == abf for row in rows):
        raise TrainingReadinessError("ABF × Finish direct-gradient exposure is nonzero")
    if any(row["multiplicity"] != 1 or row["weight"] != "FORBIDDEN_NO_WEIGHTING" for row in rows):
        raise TrainingReadinessError("duplicate/oversample/weighting introduced")


def _audit_queue(eligible: Sequence[Mapping[str, Any]], selected_ids: set[str], *, input_hashes: Mapping[str, str]) -> list[dict[str, Any]]:
    queue = []
    for row in eligible:
        if row["prepared_candidate_id"] in selected_ids:
            continue
        item = {
            "schema_version": 1,
            "record_type": "reward_v3_k8_gradient_candidate_unselected_audit",
            "prepared_candidate_id": row["prepared_candidate_id"],
            "expected_terminal_action": row["expected_terminal_action"],
            "source": row["source"], "task_type": row["task_type"], "prepared_tier": row["prepared_tier"],
            "structural_level": row["structural_level"], "source_skeleton_row_sha256": row["skeleton_row_sha256"],
            "k8": {key: row["k8_classification"][key] for key in ("k", "valid_unique_episode_count", "r_complete_one_count", "classification", "reason")},
            "unselected_reason": "NOT_SELECTED_BY_DETERMINISTIC_RANGE80_COVERAGE_FIRST_UNIQUE_QUOTA",
            "source_input_sha256": dict(sorted(input_hashes.items())),
        }
        item["audit_queue_row_sha256"] = _sha(item)
        queue.append(item)
    return sorted(queue, key=lambda row: str(row["prepared_candidate_id"]))


def _trainer_readiness() -> dict[str, Any]:
    return {
        "inspected_trainer": "phase6/art/train_grpo.py:GRPOTrainConfig/train_grpo",
        "direct_exact_manifest_consumption": False,
        "observed_interface": "loads RLTaskScenario through load_rl_task_pool or pre-existing learnability sidecars; no exact Reward-v3-K8 candidate-manifest input exists",
        "minimal_blocker_only": "A separately authorized, minimal manifest-to-RLTaskScenario loader must validate each candidate_record_sha256, source payload/provenance reference, Reward-v3 binding/config/freeze hashes, and exact no-resampling order before train_grpo can consume this selection. No trainer refactor is proposed.",
        "not_checked_or_changed": ["ART weighting prototype", "optimizer semantics", "CUDA backend", "training policy"],
    }


def build_cpu_training_readiness_preflight() -> dict[str, Any]:
    eligible, freeze, audit = _load_eligible()
    input_hashes = _input_identity()
    freeze_sha = _file_sha(SOURCE_DATA / "reward_v3_k8_execution_freeze.json")
    range_rows = [_candidate_record(row, label="range80", input_hashes=input_hashes, freeze=freeze) for row in _select(eligible, RANGE80, label="range80", freeze_sha=freeze_sha)]
    center_rows = [_candidate_record(row, label="center64", input_hashes=input_hashes, freeze=freeze) for row in _select(eligible, CENTER64, label="center64", freeze_sha=freeze_sha)]
    eligible_ids = {str(row["prepared_candidate_id"]) for row in eligible}
    _validate_selection(range_rows, RANGE80, eligible_ids=eligible_ids)
    _validate_selection(center_rows, CENTER64, eligible_ids=eligible_ids)
    queue = _audit_queue(eligible, {str(row["prepared_candidate_id"]) for row in range_rows}, input_hashes=input_hashes)
    if len(queue) != 95:
        raise TrainingReadinessError("range80 unselected audit queue must be exactly 95")
    reward = freeze["reward_v3_k8_contract"]["authoritative_reward"]
    range_shares = {action: RANGE80[action] / 80 for action in ACTIONS}
    center_shares = {action: CENTER64[action] / 64 for action in ACTIONS}
    report = {
        "schema_version": 1,
        "status": "CPU_ONLY_TRAINING_READINESS_PREFLIGHT_NOT_A_TRAINING_PACKAGE",
        "selection_policy": SELECTOR_ID,
        "input_hashes": input_hashes,
        "frozen_identity": {"freeze_sha256": freeze_sha, "schedule_sha256": freeze["episodes"]["schedule_sha256"], "reward_v3": reward},
        "eligible_population": {"count": len(eligible), "classification": GRADIENT, "actions": _distribution([_candidate_record(row, label="population", input_hashes=input_hashes, freeze=freeze) for row in eligible], "expected_terminal_action")},
        "maximum_range_proof": {
            "contract_ranges": RECOVERY_C0_C15_TRAINING_ACTION_SHARES,
            "fwr_population": 16,
            "bound": "FinishWithRefusal share >= 20%, so N <= floor(16 / 0.20) = 80",
            "feasible_vector": RANGE80,
            "maximum": 80,
            "shares": range_shares,
        },
        "exact_center_maximum_proof": {
            "contract_center": RECOVERY_C0_C15_TRAINING_ACTION_CENTER,
            "fwr_population": 16,
            "bound": "FinishWithRefusal exact center is 25%, so N <= 16 / 0.25 = 64",
            "feasible_vector": CENTER64,
            "maximum": 64,
            "shares": center_shares,
        },
        "proposed_dataset": {"recommendation": "range80", "size": 80, "manifest": "range80_unique_candidate_skeleton.jsonl", "not_a_training_package": True},
        "range80": {"count": 80, "actions": _distribution(range_rows, "expected_terminal_action"), "coverage": _coverage(range_rows), "manifest_sha256": _sha_bytes(b"".join(_canonical(row) for row in range_rows))},
        "center64": {"count": 64, "actions": _distribution(center_rows, "expected_terminal_action"), "coverage": _coverage(center_rows), "manifest_sha256": _sha_bytes(b"".join(_canonical(row) for row in center_rows))},
        "unselected_range80_audit_queue": {"count": 95, "file": "range80_unselected_audit_queue.jsonl", "reason": "deterministic unique quota selection; retained solely for audit"},
        "validation": {
            "monitoring_inclusion": 0, "non_gradient_inclusion": 0, "unknown_inclusion": 0,
            "all_valid_unique_episode_count_8": True, "all_k8_scores_2_through_6": True,
            "abf_account_balance_query_x_finish_direct_gradient_exposure": 0.0,
            "payload_and_provenance_bound": True, "core_supplemental_live_tier_status_rewritten": False,
            "no_duplicate_oversample_or_weighting": True,
        },
        "mechanical_boundary": {
            "existing_contract": "phase6/s4r2_final_eval_contract.py:RECOVERY_C0_C15_TRAINING_EXPOSURE_AMENDMENT",
            "C0_to_C15_membership": "immutable within C0→C15; reassessment only at C15",
            "SR6_10_step_reference": "phase6/s4r2_sr5_readiness.py: SR6 is separate C0-based 10-step K8 mechanical validation, not an efficacy prefix",
            "no_10_step_packet_created_or_executed": True,
            "no_fixed_numeric_optimizer_steps_budget_recovered": "The reviewed accepted C0→C15 and SR6 boundary contracts specify action/membership/K8 boundaries, not a numeric optimizer/step/budget tuple. This preflight does not guess or set one.",
        },
        "trainer_readiness": _trainer_readiness(),
        "authorization_boundary": {"cpu_only": True, "cuda": False, "provider_calls": False, "training": False, "admission": False, "ten_step_packet": False, "final_holdout_accessed": False, "final_eval_accessed": False, "commit": False, "push": False, "third_review": False},
        "excluded_prototype": "phase6/s4r2_sr5_art_weighting_contract.py remains PROPOSED_PENDING_OWNER_ACCEPTANCE and is neither read as selection input nor used for weights",
        "frozen_post_run_audit_status": audit.get("status"),
    }
    owner = {
        "schema_version": 1,
        "document_type": "SHORT_NEXT_AUTHORIZATION_MATERIAL_NOT_AUTHORIZATION",
        "recommendation": "range80",
        "reason": "It is the proven maximum range-compliant unique skeleton (40 Finish / 24 Escalate / 16 FinishWithRefusal), preserving all 16 rare FWR candidates without duplication or weights; center64 is available as the lower-volume exact-center alternative.",
        "only_if_separately_authorized": ["exact selected manifest hash", "existing frozen Reward-v3 binding/config", "fixed optimizer/steps/budget/monitoring recovered from an accepted execution contract (not inferred here)", "CUDA/training authorization"],
        "still_forbidden": ["CUDA now", "training now", "admission", "10-step packet creation or execution", "final holdout", "final eval", "commit", "push"],
        "current_blocker": _trainer_readiness()["minimal_blocker_only"],
    }
    return {"range_rows": range_rows, "center_rows": center_rows, "queue": queue, "report": report, "owner": owner}


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    payload = b"".join(_canonical(row) for row in rows)
    path.write_bytes(payload)
    return _sha_bytes(payload)


def _write_json(path: Path, value: Mapping[str, Any]) -> str:
    payload = _canonical(value)
    path.write_bytes(payload)
    return _sha_bytes(payload)


def _ledger(data_dir: Path, evidence_dir: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for base, prefix in ((data_dir, "data"), (evidence_dir, "evidence")):
        for path in sorted(base.rglob("*")):
            if path.is_file() and path.name != "hashes.json":
                result[f"{prefix}/{path.relative_to(base).as_posix()}"] = _file_sha(path)
    return result


def write_cpu_training_readiness_preflight(data_dir: Path = DEFAULT_DATA_DIR, evidence_dir: Path = DEFAULT_EVIDENCE_DIR) -> dict[str, str]:
    if data_dir.exists() or evidence_dir.exists():
        raise TrainingReadinessError("refusing to overwrite readiness preflight destination")
    payload = build_cpu_training_readiness_preflight()
    data_dir.parent.mkdir(parents=True, exist_ok=True)
    evidence_dir.parent.mkdir(parents=True, exist_ok=True)
    data_stage = Path(tempfile.mkdtemp(prefix=f".{data_dir.name}.staging-", dir=data_dir.parent))
    evidence_stage = Path(tempfile.mkdtemp(prefix=f".{evidence_dir.name}.staging-", dir=evidence_dir.parent))
    try:
        _write_jsonl(data_stage / "range80_unique_candidate_skeleton.jsonl", payload["range_rows"])
        _write_jsonl(data_stage / "center64_unique_candidate_skeleton.jsonl", payload["center_rows"])
        _write_jsonl(data_stage / "range80_unselected_audit_queue.jsonl", payload["queue"])
        _write_json(evidence_stage / "training_readiness_preflight.json", payload["report"])
        _write_json(evidence_stage / "owner_next_authorization_material.json", payload["owner"])
        _write_json(evidence_stage / "hashes.json", _ledger(data_stage, evidence_stage))
        if data_dir.exists() or evidence_dir.exists():
            raise TrainingReadinessError("destination appeared while staging")
        os.replace(data_stage, data_dir)
        data_stage = None  # type: ignore[assignment]
        os.replace(evidence_stage, evidence_dir)
        evidence_stage = None  # type: ignore[assignment]
        return validate_cpu_training_readiness_preflight(data_dir, evidence_dir)
    finally:
        if data_stage is not None:
            shutil.rmtree(data_stage, ignore_errors=True)
        if evidence_stage is not None:
            shutil.rmtree(evidence_stage, ignore_errors=True)


def validate_cpu_training_readiness_preflight(data_dir: Path = DEFAULT_DATA_DIR, evidence_dir: Path = DEFAULT_EVIDENCE_DIR) -> dict[str, str]:
    rebuilt = build_cpu_training_readiness_preflight()
    for name, rows in {
        "range80_unique_candidate_skeleton.jsonl": rebuilt["range_rows"],
        "center64_unique_candidate_skeleton.jsonl": rebuilt["center_rows"],
        "range80_unselected_audit_queue.jsonl": rebuilt["queue"],
    }.items():
        if _read_jsonl(data_dir / name) != rows:
            raise TrainingReadinessError(f"persisted {name} differs from deterministic rebuild")
    for name, value in {"training_readiness_preflight.json": rebuilt["report"], "owner_next_authorization_material.json": rebuilt["owner"]}.items():
        if _read_json(evidence_dir / name) != value:
            raise TrainingReadinessError(f"persisted {name} differs from deterministic rebuild")
    ledger = _read_json(evidence_dir / "hashes.json")
    actual = _ledger(data_dir, evidence_dir)
    if ledger != actual:
        raise TrainingReadinessError("readiness ledger is incomplete or stale")
    return dict(sorted(ledger.items()))


def cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true")
    group.add_argument("--validate", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)
    args = parser.parse_args(argv)
    result = write_cpu_training_readiness_preflight(args.data_dir, args.evidence_dir) if args.write else validate_cpu_training_readiness_preflight(args.data_dir, args.evidence_dir)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
