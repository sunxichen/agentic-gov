"""Generic fail-closed analyzer for the final prepared-pool Reward-v3 K=8 freeze.

It consumes only hash-bound atomic pairs made by
``sr5_final_reward_v3_k8_runtime``.  It does not inspect legacy rollout rows,
call the old 120-task combined analyzer, admit candidates, prepare training, or
produce a ten-step packet.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from phase6.sr5_final_reward_v3_k8_runtime import (
    DEFAULT_FREEZE,
    FreezeContract,
    FreezeRuntimeError,
    _read_canonical_json,
    load_freeze_contract,
    validate_execution_identity,
    validate_pair,
)

GRADIENT_CANDIDATE = "GRADIENT_CANDIDATE_ONLY_NOT_ADMISSION_NOT_TRAINING"
MONITORING_ONLY = "MONITORING_ONLY_NEVER_GRADIENT"
NON_GRADIENT = "NON_GRADIENT"
UNKNOWN_FAIL_CLOSED = "UNKNOWN_FAIL_CLOSED"


def _candidate_ids(contract: FreezeContract) -> list[str]:
    return sorted({str(row["prepared_candidate_id"]) for row in contract.skeleton})


def analyze_pair_payloads(
    contract: FreezeContract,
    identity: Mapping[str, Any],
    pairs: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Classify arbitrary freeze-bound pair payloads without a filesystem.

    A malformed pair is attributed to its candidate only if that identity can be
    read safely; otherwise every candidate is unknown.  This intentionally
    favors a false block over a false eligibility claim.
    """
    expected: dict[str, set[int]] = defaultdict(set)
    for row in contract.schedule:
        expected[str(row["prepared_candidate_id"])].add(int(row["rollout_index"]))
    valid: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
    invalid: set[str] = set()
    global_invalid = False
    for pair in pairs:
        raw_detail = pair.get("detail") if isinstance(pair, Mapping) else None
        candidate = raw_detail.get("prepared_candidate_id") if isinstance(raw_detail, Mapping) else None
        try:
            detail = validate_pair(contract, identity, pair)
            candidate_id, replicate = str(detail["prepared_candidate_id"]), int(detail["replicate"])
            if candidate_id not in expected or replicate in valid[candidate_id]:
                raise FreezeRuntimeError("duplicate or foreign candidate pair")
            valid[candidate_id][replicate] = detail
        except (FreezeRuntimeError, TypeError, ValueError):
            if isinstance(candidate, str) and candidate in expected:
                invalid.add(candidate)
            else:
                global_invalid = True
    rows: list[dict[str, Any]] = []
    for candidate in _candidate_ids(contract):
        episodes = valid[candidate]
        complete = set(episodes) == expected[candidate] and len(episodes) == 8
        if global_invalid or candidate in invalid or not complete:
            status, successful = UNKNOWN_FAIL_CLOSED, None
            reason = "INVALID_PAIR" if global_invalid or candidate in invalid else "INCOMPLETE_K8"
        else:
            successful = sum(episode["R_complete"] == 1.0 for episode in episodes.values())
            if 2 <= successful <= 6:
                status = GRADIENT_CANDIDATE
            elif 7 <= successful <= 8:
                status = MONITORING_ONLY
            else:
                status = NON_GRADIENT
            reason = "EXACT_COMPLETE_K8"
        rows.append({
            "prepared_candidate_id": candidate,
            "k": 8,
            "valid_unique_episode_count": len(episodes),
            "r_complete_one_count": successful,
            "classification": status,
            "reason": reason,
            "admission": "NOT_AUTHORIZED",
            "training": "NOT_AUTHORIZED",
            "ten_step_packet": "NOT_AUTHORIZED",
        })
    return {
        "schema_version": 1,
        "analysis_type": "GENERIC_FREEZE_BOUND_REWARD_V3_K8_ONLY",
        "freeze_sha256": contract.freeze_sha256,
        "schedule_sha256": contract.schedule_sha256,
        "binding_id": contract.binding_id,
        "config_sha256": contract.config_sha256,
        "candidate_count": len(rows),
        "pair_count_seen": len(pairs),
        "global_invalid_pair": global_invalid,
        "candidates": rows,
        "authorization_boundary": {
            "admission": False, "training": False, "ten_step_packet": False,
            "final_holdout_accessed": False, "final_eval_accessed": False,
        },
    }


def analyze_persisted_pairs(
    output_dir: Path,
    execution_identity: Mapping[str, Any] | None,
    *,
    allow_fake_identity: bool = False,
    contract: FreezeContract | None = None,
) -> dict[str, Any]:
    """Analyze persisted pairs.  Missing, orphan, duplicate, and drifted rows block.

    The returned candidate row is ``UNKNOWN_FAIL_CLOSED`` rather than an
    eligibility result for any incomplete/invalid candidate.
    """
    checked_contract = contract or load_freeze_contract(DEFAULT_FREEZE)
    identity = validate_execution_identity(execution_identity, allow_fake_identity=allow_fake_identity)
    pair_dir = output_dir / "pairs"
    if not pair_dir.exists():
        return analyze_pair_payloads(checked_contract, identity, [])
    pairs: list[dict[str, Any]] = []
    for path in sorted(pair_dir.glob("*.json")):
        try:
            pairs.append(_read_canonical_json(path))
        except FreezeRuntimeError:
            # Attribute-free parse failure must block the complete freeze.
            pairs.append({"invalid_pair": path.name})
    # Legacy split files are never silently ignored; they are orphan evidence.
    for legacy in (output_dir / "details", output_dir / "trajectories"):
        if legacy.exists() and any(legacy.iterdir()):
            pairs.append({"invalid_pair": f"orphan:{legacy.name}"})
    return analyze_pair_payloads(checked_contract, identity, pairs)
