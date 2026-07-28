"""CPU-only reporting for canonical corrected Plan030 probe evidence."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from phase6.plan030_p2_corrected_probe import (
    _FAILURE_COMPONENTS,
    EVIDENCE_SCHEMA_VERSION,
    _normalise_json,
    _validated_run_identity,
    validate_evidence_record,
    validate_owner_approved_membership,
)
from phase6.plan030_p2_s3_probe_freeze import canonical, sha


class CorrectedProbeReportError(RuntimeError):
    """Corrected evidence cannot support the requested report."""


def _report_require(condition: bool, message: str) -> None:
    if not condition:
        raise CorrectedProbeReportError(message)


def build_corrected_report(
    *,
    records: Sequence[Mapping[str, Any]],
    owner_approved_membership: Mapping[str, Any] | None,
    exact_episode_count: int,
    run_identity: Mapping[str, Any],
) -> dict[str, Any]:
    """Decompose retained strict failures without inventing absent evidence."""

    try:
        episodes = validate_owner_approved_membership(
            owner_approved_membership, exact_episode_count=exact_episode_count
        )
    except Exception as exc:
        raise CorrectedProbeReportError(str(exc)) from exc
    try:
        identity = _validated_run_identity(run_identity)
    except Exception as exc:
        raise CorrectedProbeReportError(str(exc)) from exc
    _report_require(
        isinstance(owner_approved_membership, Mapping)
        and identity["membership_sha256"] == owner_approved_membership.get("membership_sha256"),
        "report membership identity drift",
    )
    expected = {str(row["episode_id"]): row for row in episodes}
    loaded: dict[str, dict[str, Any]] = {}
    for record in records:
        try:
            raw = _normalise_json(record, label="report evidence record")
            _report_require(isinstance(raw, dict), "report evidence record is malformed")
            episode_id = raw.get("episode_id")
            _report_require(
                isinstance(episode_id, str) and episode_id in expected and episode_id not in loaded,
                "duplicate or unknown corrected evidence record",
            )
            loaded[episode_id] = validate_evidence_record(
                raw, membership_episode=expected[episode_id], run_identity=identity
            )
        except CorrectedProbeReportError:
            raise
        except Exception as exc:
            raise CorrectedProbeReportError(str(exc)) from exc
    decomposition: dict[str, dict[str, int]] = {
        name: {"failure_count": 0, "available_count": 0, "unavailable_count": 0}
        for name in _FAILURE_COMPONENTS
    }
    strict_failure_count = 0
    for record in loaded.values():
        outcome = record["summary_outcome"]
        if not outcome["strict_success"]:
            strict_failure_count += 1
        for name, value in outcome["failure_categories"].items():
            if value is None:
                decomposition[name]["unavailable_count"] += 1
            else:
                decomposition[name]["available_count"] += 1
                if value:
                    decomposition[name]["failure_count"] += 1
    missing = len(expected) - len(loaded)
    if missing:
        decomposition["unreliable_evidence"]["failure_count"] += missing
        decomposition["unreliable_evidence"]["unavailable_count"] += missing
    report = {
        "schema_version": 1,
        "evidence_schema_version": EVIDENCE_SCHEMA_VERSION,
        "status": "PASS_COMPLETE_CORRECTED_EVIDENCE"
        if not missing
        else "INCOMPLETE_CORRECTED_EVIDENCE",
        "corrected_branch_diagnostic": not missing,
        "run_identity": identity,
        "expected_episode_count": exact_episode_count,
        "retained_episode_count": len(loaded),
        "missing_evidence_count": missing,
        "strict_failure_count": strict_failure_count,
        "failure_decomposition": decomposition,
        "per_episode": [
            loaded[str(row["episode_id"])] for row in episodes if str(row["episode_id"]) in loaded
        ],
    }
    report["report_sha256"] = sha(canonical(report))
    return report


def mark_legacy_rows_historical(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Keep legacy summary rows readable, expressly outside corrected attribution."""

    # Legacy rows can contain only terminal summaries.  Do not try to validate or
    # derive a corrected scientific outcome from them.
    count = 0
    for row in rows:
        _report_require(isinstance(row, Mapping), "historical legacy row is malformed")
        count += 1
    return {
        "status": "HISTORICAL_EVIDENCE_NON_DIAGNOSTIC_FOR_CORRECTED_BRANCH_ATTRIBUTION",
        "legacy_row_count": count,
        "corrected_branch_diagnostic": False,
        "reason": "legacy rows are retained historical summaries without canonical trajectories and Reward-v3 components",
    }
