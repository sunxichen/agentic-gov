"""Dev-only SR5 readiness inventory and fail-closed per-target K collection plan.

This module reads a *validated immutable snapshot* of the frozen effective SR3
K=16 overlay and current SR4 amendment contract. It deliberately has no
provider, CUDA, ART, or trainer imports. Its packet is prospective evidence
only: it neither accepts raw SR3 remediation rows as active curriculum nor
authorizes an SR5 branch.

The heterogeneous-K planner is collection planning only. Local ART inspection
shows per-TrajectoryGroup reward centering/scaling, but its packed loss averages
over assistant tokens after each trajectory is weighted as one total unit. A
K=16 group can consequently carry roughly twice a K=8 group's batch
contribution. No accepted per-group loss-weighting contract exists, so
``train_grpo`` rejects every enabled SR5 K-boost configuration before
model/backend registration. Do not use this module to bypass that blocker.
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
from typing import Any

BucketKey = tuple[str, str]

STATUS_DRAFT_BLOCKED = "DRAFT_BLOCKED_PENDING_GENERATION_AND_CUDA"
PENDING_NOT_RUN = "PENDING_NOT_RUN"

_OVERLAY_DIR = Path(
    "phase6/artifacts/s4r2_sr3_cuda_evidence/"
    "s4r2_sr3_k16_s1_recheck_20260720_101442/classification_k16_overlay"
)
_OVERLAY_HASHES = _OVERLAY_DIR.parent / "hashes.json"
_SR4_CONTRACT = Path(
    "phase6/artifacts/s4r2_sr4_amendment_evidence/canary_retention_gate_report.json"
)

# Code-held trust anchors. These values are deliberately not sourced from a
# mutable in-repo ledger at runtime.
_PINNED_HASH_LEDGER_SHA256 = "700579f81982847be8404964b7007de1e79f2886957f29f934509123e3a03edd"
_PINNED_SR4_CONTRACT_SHA256 = "e7297b3245cba66c626ceffb7926b335bf41b3c7087103e21f7ae316893b4828"
_PINNED_SR4_CANARY_MANIFEST_SHA256 = (
    "d5a25b13d660e80d23fd8307afc180cca9f9d749a02e875e663cab6a7b7aee34"
)
_PINNED_OVERLAY_INPUT_SHA256: dict[str, str] = {
    "curriculum_manifest.jsonl": "a21634586bf60df82df33b7798c7d396a0413cc7321cb832769a389333b5e6e7",
    "classification_summary.json": "f333eda9b00fff41eed1e256994bd9c8b0bf7e8cb052d8cec983fd7f3af3b87f",
    "overlay_provenance.json": "0e0bdcaf11c118dc8fdc4e26210a1d1a447c65f4f5ec2f1758ad3c92cb4ca4d9",
}

_EXPECTED_SR4_AMENDMENT_ID = "SR2-AMENDMENT-ABF-CANARY-ONLY-20260721"

# A5-4 restricts SR5 terminal-action recovery to FinishWithRefusal by default
# and specifically diagnosed Escalate. These are the only recovered target
# cells in the frozen 92-row raw-remediation inventory. Finish stays outside
# SR5's reward/K-boost surface.
FROZEN_SR5_TARGET_BUCKET_KEYS: frozenset[BucketKey] = frozenset(
    {
        ("account_balance_query", "FinishWithRefusal"),
        ("loan_repayment_query", "Escalate"),
        ("loan_repayment_query", "FinishWithRefusal"),
        ("withdrawal_for_purchase", "FinishWithRefusal"),
        ("withdrawal_for_rent", "FinishWithRefusal"),
    }
)
_EXPECTED_REMEDIATION_CELLS: frozenset[BucketKey] = frozenset(
    {
        ("account_balance_query", "FinishWithRefusal"),
        ("loan_repayment_query", "Escalate"),
        ("loan_repayment_query", "Finish"),
        ("loan_repayment_query", "FinishWithRefusal"),
        ("withdrawal_for_purchase", "Finish"),
        ("withdrawal_for_purchase", "FinishWithRefusal"),
        ("withdrawal_for_rent", "Finish"),
        ("withdrawal_for_rent", "FinishWithRefusal"),
    }
)


class SR5ReadinessError(ValueError):
    """Raised when a frozen input or proposed K-boost plan is unsafe."""


class SR5KBoostRuntimeBlocked(SR5ReadinessError):
    """Raised before ART registration when heterogeneous-K training is requested."""


@dataclass(frozen=True, slots=True)
class _ValidatedSR5Snapshot:
    """One verified immutable in-memory read of every SR5 frozen input.

    JSON payloads are canonical strings rather than mutable dictionaries, so a
    caller cannot alter a validated snapshot after the trust checks complete.
    """

    repo_root: Path
    candidate_rows_json: tuple[str, ...]
    input_hashes: tuple[tuple[str, str], ...]
    hash_ledger_json: str
    classification_summary_json: str
    overlay_provenance_json: str
    sr4_contract_json: str


@dataclass(frozen=True, slots=True)
class SR5ProbeEvidence:
    """Accepted immutable pass@K evidence bound to one target cell and artifact."""

    bucket_key: BucketKey
    k: int
    success_count: int
    status: str
    checkpoint_sha256: str
    probe_lineage_sha256: str
    probe_artifact_sha256: str

    def validate(self) -> None:
        if self.k not in {8, 32}:
            raise SR5ReadinessError(f"SR5 probe K must be 8 or 32, got {self.k}")
        if not 0 <= self.success_count <= self.k:
            raise SR5ReadinessError(f"success_count={self.success_count} is outside 0..{self.k}")
        if self.status != "ACCEPTED":
            raise SR5ReadinessError("K boost requires accepted, not pending, probe evidence")
        _require_sha256(self.checkpoint_sha256, "probe checkpoint")
        _require_sha256(self.probe_lineage_sha256, "probe lineage")
        _require_sha256(self.probe_artifact_sha256, "probe artifact")


@dataclass(frozen=True, slots=True)
class SR5ARankingAuditEvidence:
    """PASS-only narrow SR5A terminal-action ranking audit for one target cell."""

    bucket_key: BucketKey
    status: str
    artifact_sha256: str

    def validate(self) -> None:
        if self.status != "PASS":
            raise SR5ReadinessError("K16 requires SR5A PASS for the exact target bucket")
        _require_sha256(self.artifact_sha256, "SR5A ranking-audit artifact")


@dataclass(frozen=True, slots=True)
class SR5L1CurriculumEvidence:
    """Accepted effective L1 curriculum manifest for one target-cell branch."""

    bucket_key: BucketKey
    status: str
    curriculum_level: str
    manifest_sha256: str

    def validate(self) -> None:
        if self.status != "ACCEPTED":
            raise SR5ReadinessError("K16 requires accepted effective L1 curriculum evidence")
        if self.curriculum_level != "L1":
            raise SR5ReadinessError("K16 requires curriculum level L1")
        _require_sha256(self.manifest_sha256, "accepted L1 curriculum manifest")


@dataclass(frozen=True, slots=True)
class SR5KBoostBranch:
    """A target-cell branch eligible only for an audited K16 collection plan."""

    bucket_key: BucketKey
    pass_at_8: SR5ProbeEvidence
    pass_at_32: SR5ProbeEvidence
    ranking_audit: SR5ARankingAuditEvidence
    l1_curriculum: SR5L1CurriculumEvidence
    branch_status: str = "ACCEPTED_FOR_COLLECTION_PLAN_ONLY"

    def validates_k16_rule(self) -> bool:
        self.pass_at_8.validate()
        self.pass_at_32.validate()
        self.ranking_audit.validate()
        self.l1_curriculum.validate()
        return (
            self.branch_status == "ACCEPTED_FOR_COLLECTION_PLAN_ONLY"
            and self.bucket_key in FROZEN_SR5_TARGET_BUCKET_KEYS
            and self.pass_at_8.bucket_key == self.bucket_key
            and self.pass_at_32.bucket_key == self.bucket_key
            and self.ranking_audit.bucket_key == self.bucket_key
            and self.l1_curriculum.bucket_key == self.bucket_key
            and self.pass_at_8.k == 8
            and self.pass_at_8.success_count == 0
            and self.pass_at_32.k == 32
            and self.pass_at_32.success_count > 0
            and self.pass_at_8.checkpoint_sha256 == self.pass_at_32.checkpoint_sha256
            and self.pass_at_8.probe_lineage_sha256 == self.pass_at_32.probe_lineage_sha256
            and self.pass_at_8.probe_artifact_sha256 != self.pass_at_32.probe_artifact_sha256
        )


@dataclass(frozen=True, slots=True)
class SR5SelectedGroup:
    """Selected group identity required for K16 eligibility, before ART collection."""

    bucket_key: BucketKey
    route_bucket: str
    curriculum_level: str | None
    curriculum_manifest_sha256: str | None
    accepted_effective_l1: bool
    canary: bool


@dataclass(frozen=True, slots=True)
class SR5KBoostConfig:
    """Explicit, default-off K-boost collection-plan configuration.

    ``enabled=False`` and ``max_boosted_groups_per_step=0`` preserve the
    existing scalar-K training path exactly. Enabling builds a collection plan
    only; the trainer rejects it until ART loss weighting is prospectively
    accepted.
    """

    enabled: bool = False
    global_group_size_k: int = 8
    target_bucket_keys: frozenset[BucketKey] = frozenset()
    accepted_branches: tuple[SR5KBoostBranch, ...] = ()
    max_boosted_groups_per_step: int = 0


@dataclass(frozen=True, slots=True)
class SR5GroupSizePlan:
    """Auditable K plan; source/cell shares remain group-level."""

    group_sizes: tuple[int, ...]
    k8_group_count: int
    k16_group_count: int
    submitted_group_count: int
    submitted_rollout_count: int
    baseline_k8_rollout_count: int
    rollout_cost_ratio: float


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _read_frozen_bytes(path: Path) -> bytes:
    """Read one frozen input exactly once for both digesting and parsing."""

    try:
        return path.read_bytes()
    except OSError as exc:
        raise SR5ReadinessError(f"unable to read frozen input: {path}") from exc


def _require_sha256(value: str, label: str) -> None:
    if len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
        raise SR5ReadinessError(f"{label} requires a lowercase SHA-256 digest")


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


def _snapshot_candidates(snapshot: _ValidatedSR5Snapshot) -> tuple[dict[str, Any], ...]:
    return tuple(json.loads(row) for row in snapshot.candidate_rows_json)


def _snapshot_json(payload: str) -> dict[str, Any]:
    value = json.loads(payload)
    if not isinstance(value, dict):  # Defensive: constructor only receives objects.
        raise SR5ReadinessError("validated snapshot JSON object was malformed")
    return value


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
        raise SR5ReadinessError(f"expected exactly 92 remediation candidates, found {len(rows)}")
    task_ids: set[str] = set()
    cells: set[BucketKey] = set()
    for row in rows:
        task_id = row.get("task_id")
        if not isinstance(task_id, str) or not task_id or task_id in task_ids:
            raise SR5ReadinessError(
                "remediation candidates require unique non-empty task_id values"
            )
        task_ids.add(task_id)
        cells.add(_candidate_key(row))
        if (
            row.get("route_bucket") != "curriculum"
            or row.get("destination") != "curriculum_manifest"
        ):
            raise SR5ReadinessError(f"task_id={task_id} is not a frozen curriculum raw candidate")
        if row.get("success_count") != 0 or row.get("pass_rate") != 0.0:
            raise SR5ReadinessError(
                f"task_id={task_id} is not a zero-success raw remediation candidate"
            )
        if row.get("gradient_eligible") is not False:
            raise SR5ReadinessError(f"task_id={task_id} must remain non-gradient")
    if cells != _EXPECTED_REMEDIATION_CELLS:
        raise SR5ReadinessError(f"unexpected raw remediation cells: {sorted(cells)}")
    return tuple(sorted(rows, key=lambda row: (_candidate_key(row), str(row["task_id"]))))


def _validate_sr4_contract(contract: Mapping[str, Any]) -> None:
    if contract.get("schema_version") != 2:
        raise SR5ReadinessError("SR4 contract schema_version must remain 2")
    if contract.get("amendment_id") != _EXPECTED_SR4_AMENDMENT_ID:
        raise SR5ReadinessError("unexpected SR4 amendment identifier")
    if contract.get("status") != "PENDING":
        raise SR5ReadinessError("SR4 contract must retain pending status")
    scope = contract.get("scope")
    if (
        not isinstance(scope, str)
        or "No provider calls" not in scope
        or "SR5/SR6 execution" not in scope
    ):
        raise SR5ReadinessError("SR4 contract lost its prospective no-execution scope")
    checkpoint = contract.get("checkpoint_evaluation")
    if not isinstance(checkpoint, Mapping):
        raise SR5ReadinessError("SR4 contract lacks checkpoint evaluation")
    if checkpoint.get("status") != PENDING_NOT_RUN:
        raise SR5ReadinessError("SR4 checkpoint evaluation must remain pending/not-run")
    if checkpoint.get("baseline_manifest_is_not_a_retention_result") is not True:
        raise SR5ReadinessError("SR4 baseline retention semantics changed")
    if (
        checkpoint.get("result_artifact")
        != "manual input only after separately authorized checkpoint evaluation"
    ):
        raise SR5ReadinessError("SR4 checkpoint input must remain manual and separately authorized")
    panel = contract.get("frozen_panel")
    if not isinstance(panel, Mapping):
        raise SR5ReadinessError("SR4 contract lacks frozen panel")
    lineage = panel.get("lineage")
    if not isinstance(lineage, Mapping):
        raise SR5ReadinessError("SR4 contract lacks frozen lineage")
    expected_lineage = {
        "curriculum_manifest.jsonl": _PINNED_OVERLAY_INPUT_SHA256["curriculum_manifest.jsonl"],
        "classification_summary.json": _PINNED_OVERLAY_INPUT_SHA256["classification_summary.json"],
        "overlay_provenance.json": _PINNED_OVERLAY_INPUT_SHA256["overlay_provenance.json"],
        "frozen_k16_hash_ledger_sha256": _PINNED_HASH_LEDGER_SHA256,
        "overlay_hash_ledger.json": _PINNED_HASH_LEDGER_SHA256,
    }
    for key, expected in expected_lineage.items():
        if lineage.get(key) != expected:
            raise SR5ReadinessError(f"SR4 lineage mismatch for {key}")
    if panel.get("manifest_sha256") != _PINNED_SR4_CANARY_MANIFEST_SHA256:
        raise SR5ReadinessError("SR4 frozen panel manifest is not the pinned canary-only manifest")


def _load_validated_snapshot(repo_root: Path | None = None) -> _ValidatedSR5Snapshot:
    """Read each frozen input once, then hash and parse those same bytes."""

    root = repo_root or Path(__file__).resolve().parents[1]
    overlay_dir = root / _OVERLAY_DIR
    hashes_path = root / _OVERLAY_HASHES
    sr4_path = root / _SR4_CONTRACT
    hashes_bytes = _read_frozen_bytes(hashes_path)
    sr4_bytes = _read_frozen_bytes(sr4_path)
    hashes_sha = _sha256_bytes(hashes_bytes)
    sr4_sha = _sha256_bytes(sr4_bytes)
    if hashes_sha != _PINNED_HASH_LEDGER_SHA256:
        raise SR5ReadinessError(
            "frozen overlay hash ledger does not match code-pinned trust anchor"
        )
    if sr4_sha != _PINNED_SR4_CONTRACT_SHA256:
        raise SR5ReadinessError("SR4 contract does not match code-pinned trust anchor")
    hash_ledger = _parse_json_bytes(hashes_bytes, hashes_path)
    sr4_contract = _parse_json_bytes(sr4_bytes, sr4_path)

    output = hash_ledger.get("output")
    if not isinstance(output, Mapping):
        raise SR5ReadinessError("frozen overlay hash ledger lacks output hashes")
    ledger_curriculum = output.get("classification_k16_overlay/curriculum_manifest.jsonl")
    if ledger_curriculum != _PINNED_OVERLAY_INPUT_SHA256["curriculum_manifest.jsonl"]:
        raise SR5ReadinessError("hash ledger curriculum digest does not match code-pinned input")

    input_hashes: dict[str, str] = {
        _relative(root, hashes_path): hashes_sha,
        _relative(root, sr4_path): sr4_sha,
    }
    input_bytes: dict[str, bytes] = {}
    for name, expected_sha in _PINNED_OVERLAY_INPUT_SHA256.items():
        path = overlay_dir / name
        payload = _read_frozen_bytes(path)
        actual_sha = _sha256_bytes(payload)
        if actual_sha != expected_sha:
            raise SR5ReadinessError(f"pinned overlay input digest mismatch: {name}")
        input_hashes[_relative(root, path)] = actual_sha
        input_bytes[name] = payload

    summary_path = overlay_dir / "classification_summary.json"
    summary = _parse_json_bytes(input_bytes["classification_summary.json"], summary_path)
    if (
        summary.get("ok") is not True
        or summary.get("overlay") != "s1_k16_effective"
        or summary.get("curriculum") != 92
        or summary.get("probe_k") != 8
    ):
        raise SR5ReadinessError(
            "classification summary no longer matches frozen effective-overlay semantics"
        )
    provenance_path = overlay_dir / "overlay_provenance.json"
    provenance = _parse_json_bytes(input_bytes["overlay_provenance.json"], provenance_path)
    routes = provenance.get("effective_routes")
    if not isinstance(routes, Mapping) or routes.get("curriculum") != 92:
        raise SR5ReadinessError("overlay provenance no longer records 92 effective curriculum rows")
    if provenance.get("preserve_original_k8") is not True or provenance.get("k") != 16:
        raise SR5ReadinessError("overlay provenance lost frozen K8/K16 lineage semantics")

    _validate_sr4_contract(sr4_contract)
    candidate_path = overlay_dir / "curriculum_manifest.jsonl"
    candidates = _validate_candidates(
        _parse_jsonl_bytes(input_bytes["curriculum_manifest.jsonl"], candidate_path)
    )
    return _ValidatedSR5Snapshot(
        repo_root=root,
        candidate_rows_json=tuple(_canonical_json(row) for row in candidates),
        input_hashes=tuple(sorted(input_hashes.items())),
        hash_ledger_json=_canonical_json(hash_ledger),
        classification_summary_json=_canonical_json(summary),
        overlay_provenance_json=_canonical_json(provenance),
        sr4_contract_json=_canonical_json(sr4_contract),
    )


def _candidate_rows_from_snapshot(snapshot: _ValidatedSR5Snapshot) -> list[dict[str, Any]]:
    return copy.deepcopy(list(_snapshot_candidates(snapshot)))


def load_frozen_remediation_candidates(repo_root: Path | None = None) -> list[dict[str, Any]]:
    """Return candidates from a fresh, internally validated frozen snapshot."""

    return _candidate_rows_from_snapshot(_load_validated_snapshot(repo_root))


def _pending_probe(k: int, bucket_key: BucketKey) -> dict[str, Any]:
    return {
        "bucket_key": list(bucket_key),
        "k": k,
        "status": PENDING_NOT_RUN,
        "success_count": None,
        "pass_rate": None,
        "checkpoint_sha256": None,
        "probe_lineage_sha256": None,
        "probe_artifact_sha256": None,
        "execution_occurred": False,
    }


def _build_readiness_packet_from_snapshot(snapshot: _ValidatedSR5Snapshot) -> dict[str, Any]:
    """Build deterministic prospective evidence from an internal trusted snapshot."""

    candidates = _snapshot_candidates(snapshot)
    hash_ledger = _snapshot_json(snapshot.hash_ledger_json)
    sr4_contract = _snapshot_json(snapshot.sr4_contract_json)
    cell_counts = Counter(_candidate_key(row) for row in candidates)
    cells: list[dict[str, Any]] = []
    for key in sorted(cell_counts):
        sr5_target = key in FROZEN_SR5_TARGET_BUCKET_KEYS
        cells.append(
            {
                "task_type": key[0],
                "expected_terminal_action": key[1],
                "raw_remediation_candidate_count": cell_counts[key],
                "raw_remediation_candidates_are_not_accepted_curriculum": True,
                "effective_l1_l2_l3_curriculum_status": PENDING_NOT_RUN,
                "sr5a_terminal_action_ranking_audit": {
                    "required_under_a5_4": sr5_target,
                    "scope": "narrow_terminal_action_ordering"
                    if sr5_target
                    else "out_of_sr5_scope",
                    "status": PENDING_NOT_RUN,
                    "artifact_sha256": None,
                    "reward_change_authorized": False,
                },
                "branch_inputs": {
                    "pass_at_8": _pending_probe(8, key),
                    "pass_at_32": _pending_probe(32, key),
                },
                "accepted_effective_l1_curriculum": {
                    "status": PENDING_NOT_RUN if sr5_target else "NOT_APPLICABLE",
                    "curriculum_level": None,
                    "manifest_sha256": None,
                },
                "prospective_route": "UNRESOLVED_PENDING_PROBES",
                "k16_collection_plan_status": PENDING_NOT_RUN if sr5_target else "NOT_APPLICABLE",
                "sft_booster_status": PENDING_NOT_RUN if sr5_target else "NOT_APPLICABLE",
            }
        )
    ledger_output = hash_ledger["output"]
    return {
        "schema_version": 2,
        "status": STATUS_DRAFT_BLOCKED,
        "scope": "SR5 dev-only readiness; no generation, CUDA, probe, rollout, training, SFT, or SR6",
        "frozen_inputs": dict(snapshot.input_hashes),
        "frozen_hash_ledger_reference": {
            "path": _relative(snapshot.repo_root, snapshot.repo_root / _OVERLAY_HASHES),
            "sha256": _PINNED_HASH_LEDGER_SHA256,
            "curriculum_manifest_sha256": ledger_output[
                "classification_k16_overlay/curriculum_manifest.jsonl"
            ],
        },
        "sr4_contract_reference": {
            "path": _relative(snapshot.repo_root, snapshot.repo_root / _SR4_CONTRACT),
            "sha256": _PINNED_SR4_CONTRACT_SHA256,
            "amendment_id": sr4_contract["amendment_id"],
            "status": sr4_contract["status"],
            "checkpoint_evaluation_status": sr4_contract["checkpoint_evaluation"]["status"],
        },
        "raw_remediation_inventory": {
            "candidate_count": len(candidates),
            "cell_count": len(cells),
            "exact_cells": [
                [cell["task_type"], cell["expected_terminal_action"]] for cell in cells
            ],
            "source_route": "frozen_s1_k16_effective_overlay.curriculum_manifest",
            "status": "RAW_REMEDIATION_CANDIDATES_ONLY_NOT_ACCEPTED_EFFECTIVE_CURRICULUM",
        },
        "sr5_target_bucket_keys": [list(key) for key in sorted(FROZEN_SR5_TARGET_BUCKET_KEYS)],
        "cells": cells,
        "default_runtime_contract": {
            "global_group_size_k": 8,
            "non_target_group_size_k": 8,
            "target_k16_max_groups_per_step": "1_or_2_only_after_accepted_branch",
            "selection_source_and_cell_shares_unit": "group",
            "canary": "never_k_boosted_and_never_gradient_under_A3",
        },
        "heterogeneous_k_runtime_blocker": {
            "status": "BLOCKED_PENDING_ACCEPTED_ART_GROUP_LOSS_WEIGHTING_CONTRACT",
            "local_art_evidence": [
                "ART/src/art/preprocessing/tokenize.py: per-TrajectoryGroup reward centering/scaling",
                "ART/src/art/preprocessing/pack.py: packed loss normalizes across assistant tokens",
                "ART/src/art/loss.py: mean reduction over assistant-token mask",
            ],
            "reason": "No accepted proof that K=8 and K=16 groups retain intended group-level loss weighting.",
        },
        "execution_facts": {
            "sr5a_ranking_audit_occurred": False,
            "generation_occurred": False,
            "k8_probe_occurred": False,
            "k32_diagnosis_occurred": False,
            "k16_boost_occurred": False,
            "sft_booster_occurred": False,
            "training_occurred": False,
        },
    }


def _readiness_candidate_rows_from_snapshot(
    snapshot: _ValidatedSR5Snapshot,
) -> list[dict[str, Any]]:
    """Emit rows from one internal trusted snapshot, preserving raw candidates."""

    output: list[dict[str, Any]] = []
    for row in _snapshot_candidates(snapshot):
        cell = _candidate_key(row)
        output.append(
            {
                "task_id": row["task_id"],
                "cell": list(cell),
                "raw_remediation_candidate": copy.deepcopy(row),
                "raw_remediation_candidate_only": True,
                "accepted_effective_l1_l2_l3_curriculum": False,
                "sr5a_ranking_audit_required": cell in FROZEN_SR5_TARGET_BUCKET_KEYS,
                "pass_at_8": _pending_probe(8, cell),
                "pass_at_32": _pending_probe(32, cell),
                "status": STATUS_DRAFT_BLOCKED,
            }
        )
    return output


def build_readiness_packet(repo_root: Path | None = None) -> dict[str, Any]:
    """Build evidence from a fresh, internally validated frozen snapshot."""

    return _build_readiness_packet_from_snapshot(_load_validated_snapshot(repo_root))


def readiness_candidate_rows(repo_root: Path | None = None) -> list[dict[str, Any]]:
    """Emit rows from a fresh, internally validated frozen snapshot."""

    return _readiness_candidate_rows_from_snapshot(_load_validated_snapshot(repo_root))


def write_dev_evidence(output_dir: Path, repo_root: Path | None = None) -> dict[str, Path]:
    """Regenerate both artifacts from one verified read of frozen inputs."""

    snapshot = _load_validated_snapshot(repo_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    packet = _build_readiness_packet_from_snapshot(snapshot)
    candidates = _readiness_candidate_rows_from_snapshot(snapshot)
    packet_path = output_dir / "sr5_readiness_packet.json"
    candidates_path = output_dir / "sr5_raw_remediation_candidates.jsonl"
    packet_path.write_text(
        json.dumps(packet, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    candidates_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in candidates),
        encoding="utf-8",
    )
    return {"packet": packet_path, "candidates": candidates_path}


def _validate_k_boost_config(config: SR5KBoostConfig) -> dict[BucketKey, SR5KBoostBranch]:
    if config.global_group_size_k != 8:
        raise SR5ReadinessError("SR5 K-boost collection plan requires global K=8")
    if not config.enabled:
        if (
            config.target_bucket_keys
            or config.accepted_branches
            or config.max_boosted_groups_per_step
        ):
            raise SR5ReadinessError(
                "disabled SR5 K-boost config must not contain active boost rules"
            )
        return {}
    if config.max_boosted_groups_per_step not in {1, 2}:
        raise SR5ReadinessError(
            "enabled SR5 K boost requires a max of exactly 1 or 2 groups per step"
        )
    if not config.target_bucket_keys:
        raise SR5ReadinessError("enabled SR5 K boost requires explicit frozen target bucket keys")
    if not config.target_bucket_keys <= FROZEN_SR5_TARGET_BUCKET_KEYS:
        extra = sorted(config.target_bucket_keys - FROZEN_SR5_TARGET_BUCKET_KEYS)
        raise SR5ReadinessError(
            f"SR5 K boost contains non-frozen or out-of-scope target keys: {extra}"
        )
    branches: dict[BucketKey, SR5KBoostBranch] = {}
    evidence_artifacts: dict[str, BucketKey] = {}
    for branch in config.accepted_branches:
        if branch.bucket_key in branches:
            raise SR5ReadinessError(f"duplicate SR5 branch for target bucket {branch.bucket_key}")
        if branch.bucket_key not in config.target_bucket_keys:
            raise SR5ReadinessError(
                f"branch key {branch.bucket_key} is not an explicitly requested target"
            )
        if not branch.validates_k16_rule():
            raise SR5ReadinessError(
                f"target {branch.bucket_key} lacks accepted bucket-bound pass@8=0, pass@32>0, SR5A PASS, or L1 evidence"
            )
        for artifact in (
            branch.pass_at_8.probe_artifact_sha256,
            branch.pass_at_32.probe_artifact_sha256,
            branch.ranking_audit.artifact_sha256,
            branch.l1_curriculum.manifest_sha256,
        ):
            existing_bucket = evidence_artifacts.setdefault(artifact, branch.bucket_key)
            if existing_bucket != branch.bucket_key:
                raise SR5ReadinessError(
                    "SR5 evidence artifact cannot be reused across target cells"
                )
        branches[branch.bucket_key] = branch
    if set(branches) != set(config.target_bucket_keys):
        raise SR5ReadinessError("every requested K16 target requires exactly one accepted branch")
    return branches


def plan_sr5_group_sizes(
    groups: Sequence[SR5SelectedGroup], *, config: SR5KBoostConfig | None = None
) -> SR5GroupSizePlan:
    """Make a pure audited K8/K16 plan, rejecting invalid K16 selected groups."""

    resolved_config = config or SR5KBoostConfig()
    branches = _validate_k_boost_config(resolved_config)
    sizes: list[int] = []
    boosted = 0
    for group in groups:
        branch = branches.get(group.bucket_key)
        if branch is None:
            sizes.append(resolved_config.global_group_size_k)
            continue
        if group.canary:
            raise SR5ReadinessError("canary groups must never be K-boosted")
        if group.route_bucket != "curriculum":
            raise SR5ReadinessError("K16 target group must be on the accepted curriculum route")
        if group.curriculum_level != "L1" or not group.accepted_effective_l1:
            raise SR5ReadinessError("K16 target group must be accepted effective L1 curriculum")
        if group.curriculum_manifest_sha256 != branch.l1_curriculum.manifest_sha256:
            raise SR5ReadinessError(
                "K16 target group curriculum manifest does not match accepted branch"
            )
        sizes.append(16)
        boosted += 1
    if boosted > resolved_config.max_boosted_groups_per_step:
        raise SR5ReadinessError(
            f"selected {boosted} K16 groups exceeds configured maximum "
            f"{resolved_config.max_boosted_groups_per_step}"
        )
    rollouts = sum(sizes)
    baseline = len(sizes) * resolved_config.global_group_size_k
    return SR5GroupSizePlan(
        group_sizes=tuple(sizes),
        k8_group_count=sum(size == 8 for size in sizes),
        k16_group_count=sum(size == 16 for size in sizes),
        submitted_group_count=len(sizes),
        submitted_rollout_count=rollouts,
        baseline_k8_rollout_count=baseline,
        rollout_cost_ratio=(rollouts / baseline) if baseline else 1.0,
    )


def assert_sr5_k_boost_runtime_blocked(config: SR5KBoostConfig) -> None:
    """Fail before ART/model registration if a heterogeneous-K run is requested."""

    _validate_k_boost_config(config)
    if config.enabled:
        raise SR5KBoostRuntimeBlocked(
            "SR5 K16 runtime is blocked: local ART code does not prove safe group-level "
            "loss weighting for heterogeneous K; only the audited collection-plan seam exists"
        )


def _cli() -> int:
    parser = argparse.ArgumentParser(description="Regenerate dev-only SR5 readiness evidence")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("phase6/artifacts/s4r2_sr5_dev_evidence"),
    )
    args = parser.parse_args()
    paths = write_dev_evidence(args.output_dir)
    print(json.dumps({name: str(path) for name, path in paths.items()}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())


__all__ = [
    "FROZEN_SR5_TARGET_BUCKET_KEYS",
    "PENDING_NOT_RUN",
    "STATUS_DRAFT_BLOCKED",
    "SR5ARankingAuditEvidence",
    "SR5GroupSizePlan",
    "SR5KBoostBranch",
    "SR5KBoostConfig",
    "SR5KBoostRuntimeBlocked",
    "SR5L1CurriculumEvidence",
    "SR5ProbeEvidence",
    "SR5ReadinessError",
    "SR5SelectedGroup",
    "assert_sr5_k_boost_runtime_blocked",
    "build_readiness_packet",
    "load_frozen_remediation_candidates",
    "plan_sr5_group_sizes",
    "readiness_candidate_rows",
    "write_dev_evidence",
]
