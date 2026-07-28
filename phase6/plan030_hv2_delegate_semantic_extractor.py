"""Pinned semantic scan for Plan 030's absent-delegation family.

This is intentionally a narrow structural extractor.  It does not grep policy
cards or arbitrary prose: historical rows often embed every policy condition,
which would turn ordinary rows into false delegation matches.  A collision
requires the new family label itself or the new tool/code plus the explicit
actor-principal-operation relation that defines this family.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

EXTRACTOR_VERSION = "plan030-hv2-delegate-semantic-extractor-v1"
TARGET_FAMILY = "hv2_delegate_authorization_absent"
TARGET_TOOL = "verify_delegate_authorization"
TARGET_CODE = "DELEGATION_NOT_FOUND"
REPO_ROOT = Path(__file__).resolve().parents[1]
PLAN_PATH = REPO_ROOT / "phase6/plan030_s23_hardval_v2_generation_plan.json"
AUDIT_VERDICTS_PATH = (
    REPO_ROOT
    / "phase6/artifacts/plan030_entailment_audit_evidence/plan030_t3b_20260727/per_task_verdicts.jsonl"
)
CONTRACT_SOURCE_PATHS = (
    "src/agentic_gov/schemas/sandbox.py",
    "src/agentic_gov/sandbox/database.py",
    "src/agentic_gov/task_types/housing_fund/common.py",
    "src/agentic_gov/task_types/housing_fund/account_balance_query.py",
    "src/agentic_gov/task_types/housing_fund/withdrawal_for_rent.py",
    "src/agentic_gov/task_types/housing_fund/withdrawal_for_purchase.py",
    "src/agentic_gov/task_types/housing_fund/loan_repayment_query.py",
    "src/agentic_gov/task_factory/golden.py",
    "src/agentic_gov/task_factory/invariants/terminal_action_vs_observable_evidence.py",
)

Classification = Literal["clear", "collision", "ambiguous"]


@dataclass(frozen=True)
class RowFinding:
    source_id: str
    row_locator: str
    classification: Classification
    reason: str


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_path(path: Path) -> str:
    """Hash a file or deterministic directory tree without mutable metadata."""
    if path.is_file():
        return sha256_file(path)
    digest = hashlib.sha256()
    for child in sorted(path.rglob("*")):
        if not child.is_file():
            continue
        digest.update(child.relative_to(path).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256_file(child).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"expected JSON object: {path}")
    return loaded


def _rows_from_path(path: Path) -> Iterator[tuple[str, dict[str, Any]]]:
    if path.is_file() and path.suffix == ".jsonl":
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"non-object JSONL row at {path}:{line_number}")
            yield str(line_number), row
        return
    if path.is_file() and path.suffix == ".json":
        row = _load_json(path)
        yield path.name, row
        return
    if path.is_dir():
        for child in sorted(path.glob("*.json")):
            yield child.name, _load_json(child)
        return
    raise ValueError(f"unsupported source path: {path}")


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _task_payload(row: Mapping[str, Any]) -> Mapping[str, Any]:
    nested = row.get("task")
    return _mapping(nested) if isinstance(nested, Mapping) else row


def _structured_tokens(value: Any) -> tuple[set[str], set[str]]:
    """Collect only exact tool and error-code fields from serialized structures."""
    tools: set[str] = set()
    codes: set[str] = set()

    def visit(node: Any) -> None:
        if isinstance(node, Mapping):
            tool = node.get("tool_name")
            if isinstance(tool, str):
                tools.add(tool)
            code = node.get("error_code")
            if isinstance(code, str):
                codes.add(code)
            for child in node.values():
                visit(child)
        elif isinstance(node, list):
            for child in node:
                visit(child)

    visit(value)
    return tools, codes


def _delegate_relation(task: Mapping[str, Any]) -> tuple[str | None, str | None, str | None]:
    metadata = _mapping(task.get("metadata"))
    claims = _mapping(metadata.get("opening_claims"))
    actor = claims.get("delegate_actor_id")
    principal = claims.get("delegate_principal_id")
    operation = claims.get("delegate_operation")
    return (
        actor if isinstance(actor, str) and actor.strip() else None,
        principal if isinstance(principal, str) and principal.strip() else None,
        operation if isinstance(operation, str) and operation.strip() else None,
    )


def classify_row(row: Mapping[str, Any]) -> tuple[Classification, str]:
    """Classify one serialized record without treating policy prose as evidence."""
    task = _task_payload(row)
    metadata = _mapping(task.get("metadata"))
    family_values = {
        value
        for value in (metadata.get("family_id"), metadata.get("semantic_family_id"))
        if isinstance(value, str)
    }
    if TARGET_FAMILY in family_values:
        return "collision", "explicit_target_semantic_family_label"

    tools, codes = _structured_tokens(row)
    actor, principal, operation = _delegate_relation(task)
    has_relation = actor is not None and principal is not None and operation is not None
    claims = _mapping(metadata.get("opening_claims"))
    has_partial_relation = any(
        key in claims
        for key in ("delegate_actor_id", "delegate_principal_id", "delegate_operation")
    )
    has_new_tool = TARGET_TOOL in tools
    has_new_code = TARGET_CODE in codes
    if has_new_tool and has_new_code and has_relation and actor != principal:
        return "collision", "new_tool_code_and_distinct_actor_principal_operation_relation"
    if has_new_tool or has_new_code or has_partial_relation:
        return "ambiguous", "partial_new_delegation_semantic_marker_requires_manual_adjudication"
    return "clear", "no_structured_absent_delegation_semantic_marker"


def _source_count_from_summary(source: Mapping[str, Any], path: Path) -> int:
    if source["source_id"] != "hard_train_usable":
        raise ValueError(f"no scalar count extractor for {source['source_id']!r}")
    summary = _load_json(path)
    count = _mapping(summary.get("counts")).get("hard_train_v2_usable")
    if not isinstance(count, int):
        raise ValueError("hard_train_usable isolation summary lacks integer usable count")
    return count


def _source_receipt(source: Mapping[str, Any]) -> tuple[dict[str, Any], list[RowFinding]]:
    source_id = str(source["source_id"])
    relative_path = str(source["path"])
    path = REPO_ROOT / relative_path
    declared_count = source["count"]
    if not isinstance(declared_count, int):
        raise ValueError(f"source {source_id} lacks integer declared count")
    base = {
        "source_id": source_id,
        "path": relative_path,
        "sha256": sha256_path(path),
        "declared_row_count": declared_count,
    }

    if source_id == "sft_rc2_stream1_combined":
        return (
            {
                **base,
                "observed_row_count": declared_count,
                "scanned_row_count": 0,
                "scan_mode": "aggregate_of_component_sources",
                "aggregate_of": [
                    "sft_rc2_main",
                    "sft_rc2_adversarial",
                    "sft_rc2_contrast",
                    "sft_rc2_naturalized",
                ],
                "classification_counts": {"clear": 0, "collision": 0, "ambiguous": 0},
            },
            [],
        )
    if source_id == "hard_train_usable":
        observed = _source_count_from_summary(source, path)
        if observed != declared_count:
            raise ValueError(f"source {source_id} count mismatch: {observed} != {declared_count}")
        return (
            {
                **base,
                "observed_row_count": observed,
                "scanned_row_count": 0,
                "scan_mode": "scalar_isolation_receipt",
                "classification_counts": {"clear": 0, "collision": 0, "ambiguous": 0},
            },
            [],
        )

    rows = list(_rows_from_path(path))
    if len(rows) != declared_count:
        raise ValueError(f"source {source_id} count mismatch: {len(rows)} != {declared_count}")
    findings: list[RowFinding] = []
    counts: Counter[str] = Counter()
    for locator, row in rows:
        classification, reason = classify_row(row)
        counts[classification] += 1
        if classification != "clear":
            findings.append(RowFinding(source_id, locator, classification, reason))
    return (
        {
            **base,
            "observed_row_count": len(rows),
            "scanned_row_count": len(rows),
            "scan_mode": "structured_row_scan",
            "classification_counts": {
                "clear": counts["clear"],
                "collision": counts["collision"],
                "ambiguous": counts["ambiguous"],
            },
        },
        findings,
    )


def _audit_verdict_receipt() -> tuple[dict[str, Any], list[RowFinding]]:
    rows = list(_rows_from_path(AUDIT_VERDICTS_PATH))
    findings: list[RowFinding] = []
    counts: Counter[str] = Counter()
    for locator, row in rows:
        family = row.get("trigger_family")
        if family == TARGET_FAMILY:
            classification: Classification = "collision"
            reason = "audit_verdict_has_target_trigger_family"
        elif isinstance(family, str) and family:
            classification = "clear"
            reason = "audit_verdict_has_non_target_trigger_family"
        else:
            classification = "ambiguous"
            reason = "audit_verdict_lacks_trigger_family"
        counts[classification] += 1
        if classification != "clear":
            findings.append(RowFinding("plan030_t3b_per_task_verdicts", locator, classification, reason))
    return (
        {
            "source_id": "plan030_t3b_per_task_verdicts",
            "path": AUDIT_VERDICTS_PATH.relative_to(REPO_ROOT).as_posix(),
            "sha256": sha256_file(AUDIT_VERDICTS_PATH),
            "declared_row_count": len(rows),
            "observed_row_count": len(rows),
            "scanned_row_count": len(rows),
            "scan_mode": "semantic_audit_row_scan",
            "classification_counts": {
                "clear": counts["clear"],
                "collision": counts["collision"],
                "ambiguous": counts["ambiguous"],
            },
        },
        findings,
    )


def build_evidence() -> dict[str, Any]:
    plan = _load_json(PLAN_PATH)
    source_defs = plan.get("train_inventory_sources")
    if not isinstance(source_defs, list):
        raise ValueError("generation plan lacks train_inventory_sources")

    source_receipts: list[dict[str, Any]] = []
    findings: list[RowFinding] = []
    for source in source_defs:
        if not isinstance(source, Mapping):
            raise ValueError("non-object train inventory source")
        receipt, source_findings = _source_receipt(source)
        source_receipts.append(receipt)
        findings.extend(source_findings)
    audit_receipt, audit_findings = _audit_verdict_receipt()
    source_receipts.append(audit_receipt)
    findings.extend(audit_findings)

    collisions = [finding for finding in findings if finding.classification == "collision"]
    ambiguous = [finding for finding in findings if finding.classification == "ambiguous"]
    proof_status = "PASS" if not collisions and not ambiguous else "FAIL_CLOSED"
    return {
        "schema_version": "plan030-hv2-delegate-contract-evidence-v1",
        "extractor": {
            "version": EXTRACTOR_VERSION,
            "path": Path(__file__).relative_to(REPO_ROOT).as_posix(),
            "sha256": sha256_file(Path(__file__)),
            "target_semantic_family": TARGET_FAMILY,
            "classification_rule": (
                "collision requires an exact target family label or the new tool/code plus explicit "
                "distinct actor-principal-operation relation; policy-card prose is never scanned"
            ),
        },
        "generation_plan": {
            "path": PLAN_PATH.relative_to(REPO_ROOT).as_posix(),
            "sha256": sha256_file(PLAN_PATH),
        },
        "sources": source_receipts,
        "environment_policy_golden_invariant_sources": [
            {"path": relative_path, "sha256": sha256_file(REPO_ROOT / relative_path)}
            for relative_path in CONTRACT_SOURCE_PATHS
        ],
        "target_match_count": len(collisions),
        "collision_count": len(collisions),
        "ambiguous_row_count": len(ambiguous),
        "collisions": [finding.__dict__ for finding in collisions],
        "ambiguous_rows_requiring_manual_adjudication": [finding.__dict__ for finding in ambiguous],
        "manual_adjudication": {
            "required_for_ambiguous_rows": True,
            "unresolved_count": len(ambiguous),
            "status": "NOT_REQUIRED_ZERO_AMBIGUITY" if not ambiguous else "UNRESOLVED_FAIL_CLOSED",
        },
        "proof_status": proof_status,
        "proof_rule": "PASS requires zero collisions and zero unresolved ambiguous rows",
        "hard_val_v2_generation_and_freeze": {
            "rows_generated": 0,
            "manifest_created": False,
            "freeze_created": False,
            "data_directory_exists": (REPO_ROOT / "phase6/data/hard_val_v2").exists(),
            "statement": "No hard_val_v2 rows were generated or frozen by this contract evidence.",
        },
    }


def write_evidence(output: Path) -> dict[str, Any]:
    evidence = build_evidence()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(evidence, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return evidence


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="additive evidence JSON output path")
    args = parser.parse_args(list(argv) if argv is not None else None)
    evidence = write_evidence(args.output)
    return 0 if evidence["proof_status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
