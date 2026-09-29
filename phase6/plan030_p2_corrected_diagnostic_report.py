"""Corrected P2 diagnostic report and D-P2-4 branch-only decision logic."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from phase6.plan030_p2_corrected_probe_report import build_corrected_report
from phase6.plan030_p2_corrected_receipt import build_execution_membership

FWR_RANGE = range(2, 7)  # inclusive denominator is per FWR task K=8


class CorrectedDiagnosticReportError(RuntimeError):
    """Corrected evidence cannot support a P2 diagnostic conclusion."""


def persist_d_p2_4_report(path: Path, report: Mapping[str, Any]) -> Path:
    """Atomically retain one canonical report without overwrite or symlink races."""
    from phase6.plan030_p2_corrected_membership import canonical

    payload = canonical(dict(report))
    parent = path.parent
    if not parent.is_dir() or parent.is_symlink() or path.is_symlink():
        raise CorrectedDiagnosticReportError("D-P2-4 report path is unsafe")
    if path.exists():
        if not path.is_file() or path.read_bytes() != payload:
            raise CorrectedDiagnosticReportError("D-P2-4 report overwrite drift")
        return path
    claim = parent / f".{path.name}.claim"
    try:
        descriptor = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise CorrectedDiagnosticReportError("D-P2-4 report has an unfinished writer") from exc
    os.close(descriptor)
    temporary = ""
    try:
        descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=parent)
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        if path.exists():
            if not path.is_file() or path.read_bytes() != payload:
                raise CorrectedDiagnosticReportError("D-P2-4 report overwrite drift")
        else:
            os.replace(temporary, path)
            temporary = ""
            directory_fd = os.open(parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    finally:
        if temporary:
            Path(temporary).unlink(missing_ok=True)
        claim.unlink(missing_ok=True)
    return path


def build_d_p2_4_report(
    *, records: Sequence[Mapping[str, Any]], run_identity: Mapping[str, Any]
) -> dict[str, Any]:
    """Report 24 FWR tasks + 8 anchors without reusing legacy denominators.

    The result can only say whether a downstream branch is eligible; it never
    authorizes downstream execution or training.
    """
    membership = build_execution_membership()
    base = build_corrected_report(
        records=records,
        owner_approved_membership=membership,
        exact_episode_count=256,
        run_identity=run_identity,
    )
    by_episode = {str(row["episode_id"]): row for row in base["per_episode"]}
    tasks: dict[str, dict[str, Any]] = {}
    for episode in membership["episodes"]:
        task = tasks.setdefault(str(episode["task_id"]), {"episodes": []})
        row = by_episode.get(str(episode["episode_id"]))
        if row is not None:
            task["episodes"].append(row)
    # Generic membership deliberately has no role summary. Recover roles solely
    # from the two frozen selected-task partitions, never from output behavior.
    from phase6.plan030_p2_corrected_identity import collect_policy_identity

    identity = collect_policy_identity()
    if run_identity.get("policy_identity_hash") != identity["policy_identity_hash"]:
        raise CorrectedDiagnosticReportError(
            "run identity policy hash differs from live corrected identity"
        )
    source_roles: dict[str, str] = {}
    import json

    from phase6.plan030_p2_corrected_membership import DEFAULT_DATA_DIR

    for filename, manifest_role in (
        ("admitted_fwr_24.jsonl", "diagnostic_fwr"),
        ("escalate_anchors_8.jsonl", "escalate_anchor"),
    ):
        for line in (DEFAULT_DATA_DIR / filename).read_bytes().splitlines():
            source_roles[str(json.loads(line)["task_id"])] = manifest_role
    per_task: list[dict[str, Any]] = []
    fwr_qualifying = 0
    anchors_complete = 0
    for task_id in sorted(tasks):
        retained = tasks[task_id]["episodes"]
        role = source_roles.get(task_id)
        if role is None:
            raise CorrectedDiagnosticReportError("unknown selected task role")
        assert role is not None
        successes = sum(bool(row["summary_outcome"]["strict_success"]) for row in retained)
        incomplete = len(retained) != 8
        qualifies = role == "diagnostic_fwr" and not incomplete and successes in FWR_RANGE
        fwr_qualifying += int(qualifies)
        anchors_complete += int(role == "escalate_anchor" and not incomplete)
        per_task.append(
            {
                "task_id": task_id,
                "role": role,
                "retained_k8": len(retained),
                "strict_success_k8": successes,
                "incomplete": incomplete,
                "fwr_2_to_6_of_8": qualifies,
            }
        )
    diagnostic_complete = base["status"] == "PASS_COMPLETE_CORRECTED_EVIDENCE"
    eligible = diagnostic_complete and fwr_qualifying >= 6 and anchors_complete == 8
    _identity = collect_policy_identity()
    _report = {
        "schema_version": 1,
        "gate_id": "D-P2-4",
        "corrected_report_sha256": base["report_sha256"],
        "policy_identity_hash": _identity["policy_identity_hash"],
        "diagnostic_complete": diagnostic_complete,
        "population": {
            "fwr_task_count": 24,
            "escalate_anchor_count": 8,
            "k": 8,
            "historical_denominator_reused": False,
        },
        "per_task_k8": per_task,
        "failure_decomposition": base["failure_decomposition"],
        "fwr_2_to_6_of_8_count": fwr_qualifying,
        "threshold": {"minimum_fwr_tasks": 6, "range": "2-6/8"},
        "branch_eligibility": "ELIGIBLE_FOR_OWNER_REVIEW_ONLY" if eligible else "NOT_ELIGIBLE",
        "downstream_authorization": False,
    }
    from phase6.plan030_p2_corrected_membership import canonical, sha256_bytes

    _report["report_sha256"] = sha256_bytes(canonical(_report))
    return _report
