"""Checkpoint-bound ABF canary retention gate for the prospective SR2 amendment.

The frozen K16 overlay defines an authenticated *panel*, not a retention result.
A separately authorized manual checkpoint evaluation must provide a result
artifact before any checkpoint can pass this gate.  This module never runs
rollouts, training, providers, CUDA, probes, or final-holdout work.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from phase6.s4r2_final_eval_contract import (
    ABF_CANARY_FAMILY_COUNT,
    ABF_CANARY_K,
    ABF_CANARY_ROLLOUTS,
    ABF_CANARY_ROW_COUNT,
    ABF_TASK_TYPE,
    ABF_TERMINAL_ACTION,
    abf_finish_cell,
)
from phase6.s4r2_sr4_sampler_v3 import DEFAULT_OVERLAY, authenticate_lineage, sha256

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CANARY_MANIFEST = DEFAULT_OVERLAY / "canary_manifest.jsonl"
AMENDMENT_ID = "SR2-AMENDMENT-ABF-CANARY-ONLY-20260721"
CHECKPOINT_RESULT_SCHEMA_VERSION = 1
CANARY_BAND_MIN_SUCCESS = 7
AGGREGATE_TOLERANCE_MAX_7_8_CLUSTERS = 2
HORIZON_BOUNDARY_EXAMPLES: tuple[int, ...] = (50, 100, 200, 400, 800, 1600, 3200, 6400)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class RetentionGateError(ValueError):
    """Raised when an authenticated panel or manual result artifact is invalid."""


@dataclass(frozen=True, slots=True)
class CanaryCluster:
    """An ordered task/family identity in the frozen canary panel."""

    task_id: str
    family_id: str
    k: int
    task_type: str
    expected_terminal_action: str


@dataclass(frozen=True, slots=True)
class FrozenCanaryPanel:
    """Ledger-authenticated, ordered ABF × Finish panel definition."""

    manifest_path: str
    manifest_sha256: str
    lineage: Mapping[str, str]
    runtime_identifiers: Mapping[str, Any]
    clusters: tuple[CanaryCluster, ...]

    @property
    def identities(self) -> tuple[tuple[str, str], ...]:
        return tuple((cluster.task_id, cluster.family_id) for cluster in self.clusters)


@dataclass(frozen=True, slots=True)
class EvaluatedCheckpointResult:
    """Diagnostic output of a fail-closed checkpoint artifact evaluation.

    This value cannot authorize a checkpoint directly: eligibility always
    receives a raw artifact and invokes :func:`evaluate_checkpoint_result` in
    its controlled entry point.
    """

    checkpoint_id: str
    checkpoint_sha256: str
    total_horizon_steps: int | None
    panel_manifest_sha256: str
    status: str
    gate_passed: bool
    gates: Mapping[str, bool]
    validation_errors: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class AcceptedCheckpoint:
    """The last manual checkpoint accepted by the retention eligibility check."""

    checkpoint_sha256: str
    total_horizon_steps: int


def _read_json_object(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise RetentionGateError(f"checkpoint result artifact missing: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RetentionGateError(f"{path}: invalid JSON") from exc
    if not isinstance(value, dict):
        raise RetentionGateError(f"{path}: artifact must be an object")
    return value


def load_checkpoint_result(path: Path) -> dict[str, Any]:
    """Load (but do not authorize) a manually produced checkpoint result artifact."""

    return _read_json_object(path)


def _read_canary_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise RetentionGateError(f"frozen canary manifest missing: {path}")
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise RetentionGateError(f"{path}:{line_no}: invalid JSON") from exc
        if not isinstance(value, dict):
            raise RetentionGateError(f"{path}:{line_no}: row must be an object")
        rows.append(value)
    return rows


def _repo_relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError as exc:
        raise RetentionGateError(f"frozen panel path must be inside repository: {path}") from exc


def _anchored_manifest(*, canary_manifest: Path | None, overlay_dir: Path) -> Path:
    """Return only the overlay-local manifest authenticated by the K16 ledger."""

    anchored = (overlay_dir / "canary_manifest.jsonl").resolve()
    requested = anchored if canary_manifest is None else canary_manifest.resolve()
    if requested != anchored:
        raise RetentionGateError(
            "canary manifest must be exactly the ledger-anchored overlay_dir/canary_manifest.jsonl"
        )
    return anchored


def freeze_abf_canary_panel(
    *,
    canary_manifest: Path | None = None,
    overlay_dir: Path = DEFAULT_OVERLAY,
) -> FrozenCanaryPanel:
    """Authenticate and freeze the ordered ABF × Finish panel identities.

    The supplied manifest is accepted only when it resolves to the manifest in
    ``overlay_dir``.  ``authenticate_lineage`` then pins that overlay to the
    immutable K16 ledger, so a forged side manifest cannot be evaluated.
    """

    manifest = _anchored_manifest(canary_manifest=canary_manifest, overlay_dir=overlay_dir)
    lineage = authenticate_lineage(overlay_dir=overlay_dir)
    abf_cell = abf_finish_cell()
    clusters: list[CanaryCluster] = []
    for row in _read_canary_rows(manifest):
        if (str(row.get("task_type")), str(row.get("expected_terminal_action"))) != abf_cell:
            continue
        if str(row.get("route_bucket")) != "canary":
            raise RetentionGateError(
                f"task_id={row.get('task_id')!r}: ABF row is not routed canary"
            )
        try:
            cluster = CanaryCluster(
                task_id=str(row["task_id"]),
                family_id=str(row["family_id"]),
                k=int(row["k"]),
                task_type=str(row["task_type"]),
                expected_terminal_action=str(row["expected_terminal_action"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise RetentionGateError(f"ABF canary row is incomplete: {row!r}") from exc
        if not cluster.task_id or not cluster.family_id:
            raise RetentionGateError("ABF canary row has an empty task_id or family_id")
        if cluster.k != ABF_CANARY_K:
            raise RetentionGateError(
                f"task_id={cluster.task_id!r}: frozen panel requires K={ABF_CANARY_K}"
            )
        clusters.append(cluster)

    tasks = [cluster.task_id for cluster in clusters]
    families = [cluster.family_id for cluster in clusters]
    if len(clusters) != ABF_CANARY_ROW_COUNT:
        raise RetentionGateError(f"frozen ABF panel requires {ABF_CANARY_ROW_COUNT} clusters")
    if len(set(tasks)) != ABF_CANARY_ROW_COUNT or len(set(families)) != ABF_CANARY_FAMILY_COUNT:
        raise RetentionGateError(
            "frozen ABF panel task/family identities must be one-to-one and unique"
        )

    provenance_path = overlay_dir / "overlay_provenance.json"
    try:
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RetentionGateError(
            f"cannot read frozen overlay provenance: {provenance_path}"
        ) from exc
    if not isinstance(provenance, dict):
        raise RetentionGateError("frozen overlay provenance must be an object")
    runtime_identifiers = {
        "pass_criterion": provenance.get("pass_criterion"),
        "probe_checkpoint": provenance.get("probe_checkpoint"),
        "sampling_params": provenance.get("sampling_params"),
        "overlay_provenance_sha256": sha256(provenance_path),
    }
    if any(value is None for value in runtime_identifiers.values()):
        raise RetentionGateError("frozen overlay provenance lacks runtime identifiers")

    return FrozenCanaryPanel(
        manifest_path=_repo_relative(manifest),
        manifest_sha256=sha256(manifest),
        lineage=dict(lineage),
        runtime_identifiers=runtime_identifiers,
        clusters=tuple(clusters),
    )


def load_abf_canary_clusters(
    *,
    canary_manifest: Path | None = None,
    overlay_dir: Path = DEFAULT_OVERLAY,
) -> list[CanaryCluster]:
    """Compatibility loader for the authenticated frozen panel identities only."""

    return list(
        freeze_abf_canary_panel(
            canary_manifest=canary_manifest,
            overlay_dir=overlay_dir,
        ).clusters
    )


def checkpoint_result_schema() -> dict[str, Any]:
    """Describe the small manual-input artifact; this function creates no result."""

    return {
        "schema_version": CHECKPOINT_RESULT_SCHEMA_VERSION,
        "amendment_id": AMENDMENT_ID,
        "required_fields": {
            "checkpoint_id": "non-empty string",
            "checkpoint_sha256": "64 lowercase hexadecimal characters",
            "total_horizon_steps": "positive integer total horizon",
            "panel_manifest_sha256": "SHA-256 of frozen panel manifest",
            "runtime_identifiers": "exact frozen runtime identifiers from panel evidence",
            "cluster_results": (
                "ordered one-for-one frozen task/family results; each requires K=8, "
                "success_count, hard_violation_count, required pass_rate, and 8 completed outcomes"
            ),
        },
        "outcome_fields": {
            "completed": True,
            "success": "boolean",
            "hard_violation": "boolean actual target-cell outcome",
        },
        "production": "manual input only after separately authorized checkpoint evaluation",
    }


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and bool(_SHA256_RE.fullmatch(value))


def _result_error(errors: list[str], message: str) -> None:
    errors.append(message)


def _bool_gate(gates: dict[str, bool], name: str, condition: bool) -> None:
    gates[name] = condition


def _evaluated_result(
    *,
    checkpoint_id: str,
    checkpoint_sha256: str,
    total_horizon_steps: int | None,
    panel_manifest_sha256: str,
    gates: Mapping[str, bool],
    errors: Sequence[str],
) -> EvaluatedCheckpointResult:
    passed = not errors and all(gates.values())
    return EvaluatedCheckpointResult(
        checkpoint_id=checkpoint_id,
        checkpoint_sha256=checkpoint_sha256,
        total_horizon_steps=total_horizon_steps,
        panel_manifest_sha256=panel_manifest_sha256,
        status="PASS" if passed else "FAIL_CLOSED",
        gate_passed=passed,
        gates=dict(gates),
        validation_errors=tuple(errors),
    )


def evaluate_checkpoint_result(
    artifact: object,
    *,
    panel: FrozenCanaryPanel | None = None,
) -> EvaluatedCheckpointResult:
    """Validate and recompute every retention gate from a checkpoint artifact.

    Invalid artifacts become ``FAIL_CLOSED`` evaluation results rather than
    exceptions so callers can preserve their previous accepted checkpoint.
    """

    panel = freeze_abf_canary_panel() if panel is None else panel
    errors: list[str] = []
    gates: dict[str, bool] = {}
    if not isinstance(artifact, Mapping):
        _result_error(errors, "checkpoint result must be an object")
        artifact = {}

    checkpoint_id_raw = artifact.get("checkpoint_id")
    checkpoint_id = checkpoint_id_raw if isinstance(checkpoint_id_raw, str) else ""
    checkpoint_sha_raw = artifact.get("checkpoint_sha256")
    checkpoint_sha = checkpoint_sha_raw if isinstance(checkpoint_sha_raw, str) else ""
    horizon_raw = artifact.get("total_horizon_steps")
    horizon = horizon_raw if _is_int(horizon_raw) else None
    panel_sha_raw = artifact.get("panel_manifest_sha256")
    panel_sha = panel_sha_raw if isinstance(panel_sha_raw, str) else ""

    schema_valid = artifact.get("schema_version") == CHECKPOINT_RESULT_SCHEMA_VERSION
    amendment_valid = artifact.get("amendment_id") == AMENDMENT_ID
    checkpoint_valid = bool(checkpoint_id) and _is_sha256(checkpoint_sha)
    horizon_valid = horizon is not None and horizon > 0
    panel_hash_valid = panel_sha == panel.manifest_sha256
    runtime_valid = artifact.get("runtime_identifiers") == panel.runtime_identifiers
    _bool_gate(
        gates, "checkpoint_result_schema_and_amendment_valid", schema_valid and amendment_valid
    )
    _bool_gate(gates, "checkpoint_identifier_and_hash_valid", checkpoint_valid)
    _bool_gate(gates, "total_horizon_present", horizon_valid)
    _bool_gate(gates, "frozen_panel_manifest_hash_matches", panel_hash_valid)
    _bool_gate(gates, "frozen_runtime_identifiers_match", runtime_valid)
    if not schema_valid:
        _result_error(errors, "wrong or missing checkpoint result schema_version")
    if not amendment_valid:
        _result_error(errors, "wrong or missing amendment_id")
    if not checkpoint_valid:
        _result_error(errors, "checkpoint_id and SHA-256 checkpoint_sha256 are required")
    if not horizon_valid:
        _result_error(errors, "total_horizon_steps must be a positive integer")
    if not panel_hash_valid:
        _result_error(errors, "panel_manifest_sha256 does not match authenticated frozen panel")
    if not runtime_valid:
        _result_error(errors, "runtime_identifiers do not match frozen panel evidence")

    raw_clusters = artifact.get("cluster_results")
    cluster_rows = raw_clusters if isinstance(raw_clusters, list) else []
    if not isinstance(raw_clusters, list):
        _result_error(errors, "cluster_results must be a list")

    identities: list[tuple[str, str]] = []
    k_valid = len(cluster_rows) == ABF_CANARY_ROW_COUNT
    outcomes_complete = len(cluster_rows) == ABF_CANARY_ROW_COUNT
    counts_valid = len(cluster_rows) == ABF_CANARY_ROW_COUNT
    hard_violations_zero = len(cluster_rows) == ABF_CANARY_ROW_COUNT
    canary_band = len(cluster_rows) == ABF_CANARY_ROW_COUNT
    tolerance_count = 0

    for index, raw_cluster in enumerate(cluster_rows):
        label = f"cluster_results[{index}]"
        if not isinstance(raw_cluster, Mapping):
            _result_error(errors, f"{label} must be an object")
            k_valid = outcomes_complete = counts_valid = hard_violations_zero = canary_band = False
            continue
        task_id = raw_cluster.get("task_id")
        family_id = raw_cluster.get("family_id")
        if not isinstance(task_id, str) or not isinstance(family_id, str):
            _result_error(errors, f"{label} requires task_id and family_id")
            identities.append(("", ""))
        else:
            identities.append((task_id, family_id))

        k = raw_cluster.get("k")
        if not _is_int(k) or k != ABF_CANARY_K:
            _result_error(errors, f"{label} requires K={ABF_CANARY_K}")
            k_valid = False
            k = ABF_CANARY_K

        outcomes = raw_cluster.get("outcomes")
        if not isinstance(outcomes, list) or len(outcomes) != ABF_CANARY_K:
            _result_error(errors, f"{label} requires exactly {ABF_CANARY_K} outcomes")
            outcomes_complete = False
            counts_valid = False
            hard_violations_zero = False
            canary_band = False
            continue

        successes = 0
        actual_hard_violations = 0
        cluster_completed = True
        for outcome_index, outcome in enumerate(outcomes):
            outcome_label = f"{label}.outcomes[{outcome_index}]"
            if not isinstance(outcome, Mapping):
                _result_error(errors, f"{outcome_label} must be an object")
                cluster_completed = False
                continue
            completed = outcome.get("completed")
            success = outcome.get("success")
            hard_violation = outcome.get("hard_violation")
            if completed is not True:
                _result_error(errors, f"{outcome_label}.completed must be true")
                cluster_completed = False
            if not isinstance(success, bool):
                _result_error(errors, f"{outcome_label}.success must be boolean")
                counts_valid = False
            elif success:
                successes += 1
            if not isinstance(hard_violation, bool):
                _result_error(errors, f"{outcome_label}.hard_violation must be boolean")
                hard_violations_zero = False
            elif hard_violation:
                actual_hard_violations += 1
        outcomes_complete = outcomes_complete and cluster_completed

        success_count = raw_cluster.get("success_count")
        hard_violation_count = raw_cluster.get("hard_violation_count")
        if isinstance(success_count, int) and not isinstance(success_count, bool):
            success_count_valid = 0 <= success_count <= ABF_CANARY_K and success_count == successes
        else:
            success_count_valid = False
        if not success_count_valid:
            _result_error(errors, f"{label}.success_count must be 0..8 and match outcomes")
            counts_valid = False
            canary_band = False
        else:
            assert isinstance(success_count, int) and not isinstance(success_count, bool)
            if success_count < CANARY_BAND_MIN_SUCCESS:
                canary_band = False
            elif success_count == CANARY_BAND_MIN_SUCCESS:
                tolerance_count += 1

        if isinstance(hard_violation_count, int) and not isinstance(hard_violation_count, bool):
            hard_violation_count_valid = (
                0 <= hard_violation_count <= ABF_CANARY_K
                and hard_violation_count == actual_hard_violations
            )
        else:
            hard_violation_count_valid = False
        if not hard_violation_count_valid:
            _result_error(errors, f"{label}.hard_violation_count must be 0..8 and match outcomes")
            hard_violations_zero = False
        elif hard_violation_count != 0:
            hard_violations_zero = False

        pass_rate = raw_cluster.get("pass_rate")
        expected_rate = successes / ABF_CANARY_K
        if (
            not isinstance(pass_rate, (int, float))
            or isinstance(pass_rate, bool)
            or not math.isclose(float(pass_rate), expected_rate, abs_tol=1e-12)
        ):
            _result_error(errors, f"{label}.pass_rate is required and must match outcomes")
            counts_valid = False

    identities_match = tuple(identities) == panel.identities
    if not identities_match:
        _result_error(
            errors, "cluster task/family identities must exactly match frozen ordered panel"
        )
    _bool_gate(gates, "exact_frozen_18_task_family_identities", identities_match)
    _bool_gate(gates, "every_cluster_k_is_8", k_valid)
    _bool_gate(gates, "all_144_outcomes_completed", outcomes_complete)
    _bool_gate(gates, "success_counts_are_bounded_and_consistent", counts_valid)
    _bool_gate(gates, "zero_actual_target_cell_hard_violations", hard_violations_zero)
    _bool_gate(gates, "every_task_success_count_ge_7_of_8", canary_band)
    _bool_gate(
        gates,
        "aggregate_tolerance_at_most_two_7_of_8_clusters",
        tolerance_count <= AGGREGATE_TOLERANCE_MAX_7_8_CLUSTERS,
    )
    return _evaluated_result(
        checkpoint_id=checkpoint_id,
        checkpoint_sha256=checkpoint_sha,
        total_horizon_steps=horizon,
        panel_manifest_sha256=panel_sha,
        gates=gates,
        errors=errors,
    )


def horizon_boundaries() -> tuple[int, ...]:
    """Return displayed examples only; the valid boundary set has no maximum."""

    return HORIZON_BOUNDARY_EXAMPLES


def is_horizon_boundary(total_steps: int) -> bool:
    """Return whether H = 50 × 2**n for any integer n >= 0."""

    if not _is_int(total_steps) or total_steps < 50 or total_steps % 50 != 0:
        return False
    multiplier = total_steps // 50
    return multiplier > 0 and multiplier & (multiplier - 1) == 0


def _checkpoint_dict(value: AcceptedCheckpoint | None) -> dict[str, Any] | None:
    return asdict(value) if value is not None else None


def checkpoint_eligibility(
    *,
    total_steps: int,
    checkpoint_sha256: str,
    checkpoint_artifact: Mapping[str, Any] | object,
    last_accepted_checkpoint: AcceptedCheckpoint | None,
) -> dict[str, Any]:
    """Apply a checkpoint-bound, fail-closed manual eligibility decision.

    This controlled entry point accepts only the raw manual artifact, freezes
    the ledger-anchored panel itself, and recomputes its evaluation. Caller-
    constructed ``EvaluatedCheckpointResult`` or ``FrozenCanaryPanel`` values,
    including forged PASS values, cannot authorize a checkpoint. Any failure
    preserves the last accepted checkpoint unchanged.
    """

    boundary = is_horizon_boundary(total_steps)
    panel = freeze_abf_canary_panel()
    evaluated = evaluate_checkpoint_result(checkpoint_artifact, panel=panel)
    horizon_matches = evaluated.total_horizon_steps == total_steps
    checkpoint_matches = evaluated.checkpoint_sha256 == checkpoint_sha256
    gates_pass = evaluated.gate_passed
    eligible = bool(boundary and horizon_matches and checkpoint_matches and gates_pass)
    accepted = (
        AcceptedCheckpoint(checkpoint_sha256=checkpoint_sha256, total_horizon_steps=total_steps)
        if eligible
        else last_accepted_checkpoint
    )
    return {
        "total_steps": total_steps,
        "checkpoint_sha256": checkpoint_sha256,
        "is_horizon_boundary": boundary,
        "checkpoint_result_evaluated": True,
        "checkpoint_result_status": evaluated.status,
        "checkpoint_result_horizon_matches": horizon_matches,
        "checkpoint_result_hash_matches": checkpoint_matches,
        "retention_gate_passed": gates_pass,
        "checkpoint_eligible": eligible,
        "last_accepted_checkpoint_preserved": _checkpoint_dict(accepted),
        "rule": (
            "At each H=50*2^n total-horizon boundary and before SR8 eligibility, "
            "only a matching validated checkpoint result may pass. Failure preserves "
            "the last accepted checkpoint; no rerouting or active-run patching occurs."
        ),
        "no_rerouting": True,
        "no_active_run_patching": True,
    }


def before_sr8_eligibility(
    *,
    total_steps: int,
    checkpoint_sha256: str,
    checkpoint_artifact: Mapping[str, Any] | object,
    last_accepted_checkpoint: AcceptedCheckpoint | None,
) -> dict[str, Any]:
    """Perform the separate manual SR8 precondition without weakening boundaries."""

    decision = checkpoint_eligibility(
        total_steps=total_steps,
        checkpoint_sha256=checkpoint_sha256,
        checkpoint_artifact=checkpoint_artifact,
        last_accepted_checkpoint=last_accepted_checkpoint,
    )
    return {**decision, "eligibility_context": "before_sr8_manual_check"}


def build_retention_report(
    *,
    canary_manifest: Path | None = None,
    overlay_dir: Path = DEFAULT_OVERLAY,
) -> dict[str, Any]:
    """Build baseline panel evidence; it intentionally contains no PASS result."""

    panel = freeze_abf_canary_panel(canary_manifest=canary_manifest, overlay_dir=overlay_dir)
    return {
        "schema_version": 2,
        "amendment_id": AMENDMENT_ID,
        "status": "PENDING",
        "cell": [ABF_TASK_TYPE, ABF_TERMINAL_ACTION],
        "frozen_panel": {
            "manifest_path": panel.manifest_path,
            "manifest_sha256": panel.manifest_sha256,
            "lineage": dict(panel.lineage),
            "runtime_identifiers": dict(panel.runtime_identifiers),
            "cluster_count": len(panel.clusters),
            "family_count": ABF_CANARY_FAMILY_COUNT,
            "k_required": ABF_CANARY_K,
            "rollouts_required_after_checkpoint_evaluation": ABF_CANARY_ROLLOUTS,
            "ordered_task_family_identities": [list(identity) for identity in panel.identities],
        },
        "checkpoint_evaluation": {
            "status": "PENDING_NOT_RUN",
            "result_artifact": "manual input only after separately authorized checkpoint evaluation",
            "pass_condition": "A supplied checkpoint-bound result artifact validates and passes all gates.",
            "baseline_manifest_is_not_a_retention_result": True,
        },
        "checkpoint_result_schema": checkpoint_result_schema(),
        "horizon_boundary_examples": list(HORIZON_BOUNDARY_EXAMPLES),
        "horizon_boundary_rule": "H >= 50 and H / 50 is an integer power of two; no maximum.",
        "threshold_semantics": (
            "Operational fail-closed threshold, not a formal independence, noninferiority, "
            "or broad-mastery claim. Outcomes are assessed as task/family clusters."
        ),
        "permitted_claims_after_validated_checkpoint_result": [
            "retention under zero direct gradient exposure"
        ],
        "prohibited_claims": [
            "zero exposure caused efficacy improvement",
            "KL alone prevented forgetting",
            "144/144 proves broad mastery",
        ],
        "scope": (
            "Prospective SR2 amendment panel and manual gate contract only. No provider calls, "
            "CUDA, probes, training, SR5/SR6 execution, sampler changes, final holdout access, "
            "rolling online rescreening, or automatic rerouting."
        ),
    }


def write_retention_evidence(
    out_dir: Path,
    *,
    canary_manifest: Path | None = None,
    overlay_dir: Path = DEFAULT_OVERLAY,
) -> dict[str, str]:
    """Write deterministic prospective panel evidence with checkpoint status pending."""

    report = build_retention_report(canary_manifest=canary_manifest, overlay_dir=overlay_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "canary_retention_gate_report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {report_path.name: sha256(report_path)}


def cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="S4-R2 SR4 checkpoint-bound canary retention gate")
    parser.add_argument("--write-evidence", type=Path)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args(argv)
    build_retention_report()
    if args.write_evidence:
        write_retention_evidence(args.write_evidence)
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
