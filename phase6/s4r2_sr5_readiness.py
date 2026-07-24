"""Dev-only deterministic readiness facts for the prospective A7 SR5 route.

This module deliberately stops before packet formation, generation, probe
execution, or training.  It validates immutable input lineage and exposes only
small pure classification facts that cannot authorize work.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

BucketKey = tuple[str, str]

STATUS_DRAFT_BLOCKED = "DRAFT_BLOCKED_PENDING_GENERATION_AND_AUTHORIZATION"
ACCEPTED = "ACCEPTED"

_OVERLAY_DIR = Path(
    "phase6/artifacts/s4r2_sr3_cuda_evidence/"
    "s4r2_sr3_k16_s1_recheck_20260720_101442/classification_k16_overlay"
)
_OVERLAY_HASHES = _OVERLAY_DIR.parent / "hashes.json"
_SR4_CONTRACT = Path(
    "phase6/artifacts/s4r2_sr4_amendment_evidence/canary_retention_gate_report.json"
)
_SCALE_CONTRACT = Path(
    "phase6/artifacts/s4r_scale_protocol_evidence/prospective_doubling_scale_contract.json"
)

# Historical SR3 K16 evidence is read only as raw-candidate lineage. A7 does
# not rewrite it or permit it as an active route.
_PINNED_HASH_LEDGER_SHA256 = "700579f81982847be8404964b7007de1e79f2886957f29f934509123e3a03edd"
_PINNED_SR4_CONTRACT_SHA256 = "e7297b3245cba66c626ceffb7926b335bf41b3c7087103e21f7ae316893b4828"
_PINNED_SR4_CANARY_MANIFEST_SHA256 = (
    "d5a25b13d660e80d23fd8307afc180cca9f9d749a02e875e663cab6a7b7aee34"
)
_PINNED_SCALE_CONTRACT_SHA256 = "587318ec0daf4aa241cb2f067736d182698ad3f69c7e07849b142f5091fbfd0e"
_EXPECTED_SCALE_CONTRACT_ID = "phase6-s4r-prospective-doubling-scale"
_EXPECTED_SCALE_CONTRACT_STATUS = "OWNER_CONFIRMED_GOVERNANCE_ONLY"
_PINNED_OVERLAY_INPUT_SHA256: dict[str, str] = {
    "curriculum_manifest.jsonl": "a21634586bf60df82df33b7798c7d396a0413cc7321cb832769a389333b5e6e7",
    "classification_summary.json": "f333eda9b00fff41eed1e256994bd9c8b0bf7e8cb052d8cec983fd7f3af3b87f",
    "overlay_provenance.json": "0e0bdcaf11c118dc8fdc4e26210a1d1a447c65f4f5ec2f1758ad3c92cb4ca4d9",
}
_EXPECTED_SR4_AMENDMENT_ID = "SR2-AMENDMENT-ABF-CANARY-ONLY-20260721"

FROZEN_SR5_TARGET_BUCKET_KEYS: frozenset[BucketKey] = frozenset(
    {
        ("account_balance_query", "FinishWithRefusal"),
        ("loan_repayment_query", "Escalate"),
        ("loan_repayment_query", "FinishWithRefusal"),
        ("withdrawal_for_purchase", "FinishWithRefusal"),
        ("withdrawal_for_rent", "FinishWithRefusal"),
    }
)
_FINISH_OUT_OF_SCOPE_BUCKET_KEYS: frozenset[BucketKey] = frozenset(
    {
        ("loan_repayment_query", "Finish"),
        ("withdrawal_for_purchase", "Finish"),
        ("withdrawal_for_rent", "Finish"),
    }
)
_EXPECTED_REMEDIATION_CELLS = FROZEN_SR5_TARGET_BUCKET_KEYS | _FINISH_OUT_OF_SCOPE_BUCKET_KEYS

SOURCE_SHARE_PLAN: dict[str, float] = {
    "hard_train_v2": 0.50,
    "historical_t2": 0.25,
    "historical_t7_hard": 0.15,
    "accepted_curriculum": 0.10,
}
SEGMENTS: dict[str, tuple[int, int]] = {"P0": (0, 15), "P1": (15, 30), "P2": (30, 50)}


class SR5ReadinessError(ValueError):
    """Raised when immutable readiness lineage or a pure A7 fact is unsafe."""


@dataclass(frozen=True, slots=True)
class _ValidatedSR5Snapshot:
    repo_root: Path
    candidate_rows_json: tuple[str, ...]
    input_hashes: tuple[tuple[str, str], ...]
    scale_contract_json: str


@dataclass(frozen=True, slots=True)
class SR5ProbeEvidence:
    """Accepted, hash-bound observation from a non-training K8 or K32 probe."""

    bucket_key: BucketKey
    k: Literal[8, 32]
    success_count: int
    status: str
    checkpoint_sha256: str
    probe_artifact_sha256: str

    def validate(self) -> None:
        if self.status != ACCEPTED:
            raise SR5ReadinessError("probe evidence must be ACCEPTED")
        if not 0 <= self.success_count <= self.k:
            raise SR5ReadinessError("probe success_count is outside the probe K")
        _require_sha256(self.checkpoint_sha256, "probe checkpoint")
        _require_sha256(self.probe_artifact_sha256, "probe artifact")


@dataclass(frozen=True, slots=True)
class SR6MechanicalContract:
    """Pure statement of the separate C0-based mechanical validation facts."""

    start_checkpoint: str
    steps: int
    training_group_k: int
    counts_toward_c0_c50_efficacy_prefix: bool


@dataclass(frozen=True, slots=True)
class SR5RuntimeConfig:
    """Temporary no-activation diagnostic; it cannot authorize an SR5 run."""

    enabled: bool = False
    gradient_group_k: int = 8


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _require_sha256(value: str, label: str) -> None:
    if len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
        raise SR5ReadinessError(f"{label} requires a lowercase SHA-256 digest")


def _read_frozen_bytes(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError as exc:
        raise SR5ReadinessError(f"unable to read frozen input: {path}") from exc


def _parse_json_bytes(payload: bytes, path: Path) -> dict[str, Any]:
    try:
        value = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SR5ReadinessError(f"invalid JSON: {path}") from exc
    if not isinstance(value, dict):
        raise SR5ReadinessError(f"JSON object required: {path}")
    return value


def _parse_jsonl_bytes(payload: bytes, path: Path) -> list[dict[str, Any]]:
    try:
        rows = [json.loads(line) for line in payload.decode("utf-8").splitlines() if line]
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SR5ReadinessError(f"invalid JSONL: {path}") from exc
    if not all(isinstance(row, dict) for row in rows):
        raise SR5ReadinessError(f"non-object row in {path}")
    return rows


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def _relative(repo_root: Path, path: Path) -> str:
    return str(path.relative_to(repo_root))


def _candidate_key(row: Mapping[str, Any]) -> BucketKey:
    task_type = row.get("task_type")
    action = row.get("expected_terminal_action")
    if not isinstance(task_type, str) or not isinstance(action, str):
        raise SR5ReadinessError("candidate lacks task_type or expected_terminal_action")
    return (task_type, action)


def _validate_candidates(rows: Sequence[dict[str, Any]]) -> tuple[dict[str, Any], ...]:
    if len(rows) != 92:
        raise SR5ReadinessError(
            f"expected exactly 92 raw remediation candidates, found {len(rows)}"
        )
    task_ids: set[str] = set()
    counts: Counter[BucketKey] = Counter()
    in_scope = 0
    out_of_scope = 0
    for row in rows:
        task_id = row.get("task_id")
        if not isinstance(task_id, str) or not task_id or task_id in task_ids:
            raise SR5ReadinessError("raw candidates require unique non-empty task_id values")
        task_ids.add(task_id)
        key = _candidate_key(row)
        counts[key] += 1
        if (
            row.get("route_bucket") != "curriculum"
            or row.get("destination") != "curriculum_manifest"
        ):
            raise SR5ReadinessError(f"task_id={task_id} is not frozen raw-candidate lineage")
        if row.get("gradient_eligible") is not False:
            raise SR5ReadinessError(f"task_id={task_id} must remain non-gradient raw lineage")
        if key in FROZEN_SR5_TARGET_BUCKET_KEYS:
            in_scope += 1
        elif key in _FINISH_OUT_OF_SCOPE_BUCKET_KEYS:
            out_of_scope += 1
        else:
            raise SR5ReadinessError(f"task_id={task_id} has an out-of-inventory remediation cell")
    if set(counts) != _EXPECTED_REMEDIATION_CELLS or len(counts) != 8:
        raise SR5ReadinessError(
            "raw remediation inventory must contain exactly the frozen eight cells"
        )
    if in_scope != 80 or out_of_scope != 12:
        raise SR5ReadinessError(
            f"raw remediation inventory must split 80 in-scope and 12 Finish out-of-scope, got {in_scope}/{out_of_scope}"
        )
    return tuple(sorted(rows, key=lambda row: (_candidate_key(row), str(row["task_id"]))))


def _validate_sr4_contract(contract: Mapping[str, Any]) -> None:
    if (
        contract.get("schema_version") != 2
        or contract.get("amendment_id") != _EXPECTED_SR4_AMENDMENT_ID
    ):
        raise SR5ReadinessError("unexpected SR4 amendment contract")
    if contract.get("status") != "PENDING":
        raise SR5ReadinessError("SR4 contract must retain pending status")
    panel = contract.get("frozen_panel")
    if (
        not isinstance(panel, Mapping)
        or panel.get("manifest_sha256") != _PINNED_SR4_CANARY_MANIFEST_SHA256
    ):
        raise SR5ReadinessError("SR4 frozen panel manifest is not pinned")


def _validate_scale_contract(contract: Mapping[str, Any]) -> None:
    if contract.get("contract_id") != _EXPECTED_SCALE_CONTRACT_ID:
        raise SR5ReadinessError("unexpected H=50 scale contract ID")
    if contract.get("status") != _EXPECTED_SCALE_CONTRACT_STATUS:
        raise SR5ReadinessError("unexpected H=50 scale contract status")


def _load_validated_snapshot(repo_root: Path | None = None) -> _ValidatedSR5Snapshot:
    root = repo_root or Path(__file__).resolve().parents[1]
    overlay_dir = root / _OVERLAY_DIR
    hashes_path = root / _OVERLAY_HASHES
    sr4_path = root / _SR4_CONTRACT
    scale_path = root / _SCALE_CONTRACT
    hashes_bytes = _read_frozen_bytes(hashes_path)
    sr4_bytes = _read_frozen_bytes(sr4_path)
    scale_bytes = _read_frozen_bytes(scale_path)
    if _sha256_bytes(hashes_bytes) != _PINNED_HASH_LEDGER_SHA256:
        raise SR5ReadinessError(
            "frozen overlay hash ledger does not match code-pinned trust anchor"
        )
    if _sha256_bytes(sr4_bytes) != _PINNED_SR4_CONTRACT_SHA256:
        raise SR5ReadinessError("SR4 contract does not match code-pinned trust anchor")
    if _sha256_bytes(scale_bytes) != _PINNED_SCALE_CONTRACT_SHA256:
        raise SR5ReadinessError("H=50 scale contract does not match code-pinned trust anchor")
    hash_ledger = _parse_json_bytes(hashes_bytes, hashes_path)
    sr4_contract = _parse_json_bytes(sr4_bytes, sr4_path)
    scale_contract = _parse_json_bytes(scale_bytes, scale_path)
    _validate_sr4_contract(sr4_contract)
    _validate_scale_contract(scale_contract)

    input_hashes = {
        _relative(root, hashes_path): _PINNED_HASH_LEDGER_SHA256,
        _relative(root, sr4_path): _PINNED_SR4_CONTRACT_SHA256,
        _relative(root, scale_path): _PINNED_SCALE_CONTRACT_SHA256,
    }
    payloads: dict[str, bytes] = {}
    for name, expected_sha in _PINNED_OVERLAY_INPUT_SHA256.items():
        path = overlay_dir / name
        payload = _read_frozen_bytes(path)
        if _sha256_bytes(payload) != expected_sha:
            raise SR5ReadinessError(f"pinned overlay input digest mismatch: {name}")
        payloads[name] = payload
        input_hashes[_relative(root, path)] = expected_sha
    output = hash_ledger.get("output")
    if (
        not isinstance(output, Mapping)
        or output.get("classification_k16_overlay/curriculum_manifest.jsonl")
        != _PINNED_OVERLAY_INPUT_SHA256["curriculum_manifest.jsonl"]
    ):
        raise SR5ReadinessError("frozen overlay ledger lacks the pinned raw-candidate manifest")
    candidates = _validate_candidates(
        _parse_jsonl_bytes(
            payloads["curriculum_manifest.jsonl"], overlay_dir / "curriculum_manifest.jsonl"
        )
    )
    return _ValidatedSR5Snapshot(
        repo_root=root,
        candidate_rows_json=tuple(_canonical_json(row) for row in candidates),
        input_hashes=tuple(sorted(input_hashes.items())),
        scale_contract_json=_canonical_json(scale_contract),
    )


def _snapshot_candidates(snapshot: _ValidatedSR5Snapshot) -> tuple[dict[str, Any], ...]:
    return tuple(json.loads(row) for row in snapshot.candidate_rows_json)


def load_frozen_remediation_candidates(repo_root: Path | None = None) -> list[dict[str, Any]]:
    """Return a defensive copy of validated historical raw-candidate lineage."""

    return copy.deepcopy(list(_snapshot_candidates(_load_validated_snapshot(repo_root))))


def classify_k8_admission(probe: SR5ProbeEvidence) -> str:
    """Return A7's K8 fact for an already accepted future effective task.

    Calling this pure function neither creates nor admits a task.
    """

    probe.validate()
    if probe.k != 8:
        raise SR5ReadinessError("gradient eligibility is determined only by frozen K8 evidence")
    if 2 <= probe.success_count <= 6:
        return "GRADIENT_ELIGIBLE"
    if probe.success_count >= 7:
        return "MONITORING_ONLY"
    return "NON_GRADIENT"


def harder_reserve_status(probe: SR5ProbeEvidence) -> str:
    """State the non-promoting A7 reserve rule regardless of its K8 result."""

    classify_k8_admission(probe)
    return "CANDIDATE_ONLY_REQUIRES_LATER_EXPLICIT_HASH_BOUND_PACKET_DECISION"


def validate_l1_k32_decision(
    *,
    level: str,
    is_easiest_effective_l1: bool,
    k8: SR5ProbeEvidence,
    k32: SR5ProbeEvidence,
    trains_model: bool = False,
    counted_in_training_accounting: bool = False,
) -> str:
    """Validate the sole A7 K32 decision; return a non-authorizing outcome."""

    k8.validate()
    k32.validate()
    if level != "L1" or not is_easiest_effective_l1 or k8.k != 8 or k8.success_count != 0:
        raise SR5ReadinessError("K32 is allowed only for the easiest effective L1 observed 0/8")
    if (
        k32.k != 32
        or k32.bucket_key != k8.bucket_key
        or k32.checkpoint_sha256 != k8.checkpoint_sha256
    ):
        raise SR5ReadinessError("K32 decision evidence must be exact-branch and checkpoint-bound")
    if trains_model or counted_in_training_accounting:
        raise SR5ReadinessError("L1 K32 is non-training and excluded from all training accounting")
    return "MAY_SEPARATELY_PROPOSE_SR5C" if k32.success_count == 0 else "NO_AUTOMATIC_BOOSTER"


def validate_sr6_mechanical_contract(contract: SR6MechanicalContract) -> None:
    if (
        contract.start_checkpoint != "C0"
        or contract.steps != 10
        or contract.training_group_k != 8
        or contract.counts_toward_c0_c50_efficacy_prefix
    ):
        raise SR5ReadinessError("SR6 is a separate C0-based 10-step K8 mechanical validation")


def assert_sr5_runtime_guard(
    config: SR5RuntimeConfig, *, actual_gradient_group_k: int | None = None
) -> None:
    """Reject every current SR5 activation before ART/backend registration."""

    if config.gradient_group_k != 8 or (
        config.enabled and actual_gradient_group_k is not None and actual_gradient_group_k != 8
    ):
        raise SR5ReadinessError("SR5 runtime rejects mixed-K or non-K8 gradient groups")
    if config.enabled:
        raise SR5ReadinessError(
            "SR5 runtime activation is blocked: A7 readiness is Dev-only and cannot authorize execution"
        )


def _build_readiness_packet_from_snapshot(snapshot: _ValidatedSR5Snapshot) -> dict[str, Any]:
    candidates = _snapshot_candidates(snapshot)
    counts = Counter(_candidate_key(row) for row in candidates)
    in_scope_counts = {key: counts[key] for key in sorted(FROZEN_SR5_TARGET_BUCKET_KEYS)}
    finish_counts = {key: counts[key] for key in sorted(_FINISH_OUT_OF_SCOPE_BUCKET_KEYS)}
    scale_contract = json.loads(snapshot.scale_contract_json)
    return {
        "schema_version": 4,
        "status": STATUS_DRAFT_BLOCKED,
        "scope": "Dev-only A7 readiness facts; no packet formation, generation, provider, CUDA, probe, rollout, training, SFT, SR6, or final-holdout execution",
        "frozen_inputs": dict(snapshot.input_hashes),
        "historical_input_lineage": {
            "raw_candidate_source": "frozen_s1_k16_effective_overlay.curriculum_manifest",
            "historical_k16_overlay_rewritten": False,
            "raw_candidates_are_not_accepted_effective_curriculum": True,
        },
        "raw_remediation_inventory": {
            "raw_candidate_count": 92,
            "cell_count": 8,
            "in_scope_count": 80,
            "in_scope_cells": [list(key) for key in sorted(FROZEN_SR5_TARGET_BUCKET_KEYS)],
            "in_scope_cell_counts": {
                "|".join(key): count for key, count in in_scope_counts.items()
            },
            "finish_out_of_scope_count": 12,
            "finish_out_of_scope_cells": [
                list(key) for key in sorted(_FINISH_OUT_OF_SCOPE_BUCKET_KEYS)
            ],
            "finish_out_of_scope_cell_counts": {
                "|".join(key): count for key, count in finish_counts.items()
            },
            "silent_admission_forbidden": True,
        },
        "generation_admission_facts": {
            "effective_levels": ["L1", "L2", "L3", "Target"],
            "generated_tasks_or_hashes_present": False,
            "future_required_checks": [
                "current_supported_task_type_tool_schema",
                "golden_chain",
                "policy",
                "formal_family_disjoint",
                "existing_invariants",
                "frozen_k8_probe",
            ],
            "k8_routes": {
                "2-6/8": "gradient_eligible_if_later_accepted",
                "7-8/8": "monitoring_only",
                "0-1/8": "non_gradient",
            },
            "harder_reserve": {
                "candidate_only": True,
                "not_effective_curriculum_or_target": True,
                "not_gradient_or_packet_eligible": True,
                "not_P0_P1_P2": True,
                "not_curriculum_10_percent_from_k8_alone": True,
                "automatic_promotion": False,
                "count_ids_hashes_code_pinned": False,
                "later_promotion_requires": "explicit_hash_bound_packet_decision_under_all_A7_gates",
            },
        },
        "k_facts": {
            "gradient_group_k": 8,
            "active_target_k16_plan": False,
            "target_k16": "DEFERRED_REQUIRES_NEW_OWNER_DECISION_AND_ACCEPTED_PRODUCTION_WEIGHTING_RETENTION_CONTRACT",
            "target_k32_plan": False,
            "l1_k32": "ONLY_EASIEST_EFFECTIVE_L1_FROZEN_K8_0_8_NON_TRAINING_0_32_MAY_SEPARATELY_PROPOSE_SR5C",
        },
        "future_packet_requirements_not_preflight": {
            "sr5a": "EXACT_CELL_ACCEPTED_PASS_REQUIRED_BEFORE_AFFECTED_PACKET_ACCEPTANCE_OR_EXECUTION; MISSING_NOT_RUN_FAIL_CLOSED",
            "segments": {
                packet: {"start": start, "end": end, "immutable": True}
                for packet, (start, end) in SEGMENTS.items()
            },
            "packet_changes_only_at": ["C15", "C30"],
            "C50": "EVIDENCE_ONLY_NO_P3_NO_AUTOMATIC_C100",
            "routing_panel": "C0_C15_C30_IDS_HASHES_AND_FORMAL_FAMILY_DISJOINTNESS_REQUIRED; HARD_DEV_RESERVED_FOR_C50; FINAL_UNAVAILABLE",
            "step_shape": {"non_gradient_canary": 1, "training_groups": 7},
            "immutable_source_shares": SOURCE_SHARE_PLAN,
            "source_and_route_role": "SEPARATE_FIELDS_TO_BE_DERIVED_AND_AUDITED_FROM_A_LATER_BOUND_PACKET_REPLAY_HORIZON; MISMATCH_FAIL_CLOSED",
        },
        "sr6": "SEPARATE_C0_BASED_10_STEP_K8_MECHANICAL_VALIDATION_NOT_EFFICACY_PREFIX",
        "c100": {
            "authorized": False,
            "h50_scale_contract_reference": {
                "path": str(_SCALE_CONTRACT),
                "sha256": _PINNED_SCALE_CONTRACT_SHA256,
                "contract_id": scale_contract["contract_id"],
                "expected_status": _EXPECTED_SCALE_CONTRACT_STATUS,
                "actual_status": scale_contract["status"],
            },
            "continuation": "REQUIRES_THE_FULL_REFERENCED_H50_CONTRACT_PLUS_OWNER_RECORDED_CONTINUATION_JUSTIFICATION",
        },
        "execution_facts": {
            "packet_formed": False,
            "generation_occurred": False,
            "provider_or_cuda_occurred": False,
            "probe_occurred": False,
            "training_occurred": False,
            "sft_occurred": False,
            "final_holdout_accessed": False,
        },
    }


def _readiness_candidate_rows_from_snapshot(
    snapshot: _ValidatedSR5Snapshot,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw in _snapshot_candidates(snapshot):
        key = _candidate_key(raw)
        rows.append(
            {
                "raw_remediation_candidate": copy.deepcopy(raw),
                "raw_remediation_candidate_only": True,
                "a7_generation_scope": "IN_SCOPE_80"
                if key in FROZEN_SR5_TARGET_BUCKET_KEYS
                else "OUT_OF_SCOPE_FINISH_12",
                "effective_task_generated": False,
                "admitted_to_packet": False,
            }
        )
    return rows


def build_readiness_packet(repo_root: Path | None = None) -> dict[str, Any]:
    """Build deterministic Dev-only A7 readiness facts from pinned inputs."""

    return _build_readiness_packet_from_snapshot(_load_validated_snapshot(repo_root))


def readiness_candidate_rows(repo_root: Path | None = None) -> list[dict[str, Any]]:
    """Emit raw historical rows with explicit A7 scope and no admission claim."""

    return _readiness_candidate_rows_from_snapshot(_load_validated_snapshot(repo_root))


def write_dev_evidence(output_dir: Path, repo_root: Path | None = None) -> dict[str, Path]:
    """Regenerate both deterministic Dev-only evidence artifacts from one snapshot."""

    snapshot = _load_validated_snapshot(repo_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    packet_path = output_dir / "sr5_readiness_packet.json"
    candidates_path = output_dir / "sr5_raw_remediation_candidates.jsonl"
    packet_path.write_text(
        json.dumps(_build_readiness_packet_from_snapshot(snapshot), indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    candidates_path.write_text(
        "".join(
            json.dumps(row, sort_keys=True) + "\n"
            for row in _readiness_candidate_rows_from_snapshot(snapshot)
        ),
        encoding="utf-8",
    )
    return {"packet": packet_path, "candidates": candidates_path}


def _cli() -> int:
    parser = argparse.ArgumentParser(description="Regenerate Dev-only A7 SR5 readiness evidence")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("phase6/artifacts/s4r2_sr5_dev_evidence")
    )
    paths = write_dev_evidence(parser.parse_args().output_dir)
    print(json.dumps({name: str(path) for name, path in paths.items()}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())


__all__ = [
    "ACCEPTED",
    "FROZEN_SR5_TARGET_BUCKET_KEYS",
    "SEGMENTS",
    "SOURCE_SHARE_PLAN",
    "STATUS_DRAFT_BLOCKED",
    "SR5ProbeEvidence",
    "SR5ReadinessError",
    "SR5RuntimeConfig",
    "SR6MechanicalContract",
    "assert_sr5_runtime_guard",
    "build_readiness_packet",
    "classify_k8_admission",
    "harder_reserve_status",
    "load_frozen_remediation_candidates",
    "readiness_candidate_rows",
    "validate_l1_k32_decision",
    "validate_sr6_mechanical_contract",
    "write_dev_evidence",
]
