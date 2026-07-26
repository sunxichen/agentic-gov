"""Bridge L1 K8 classification and fail-closed 6+6 target selection.

CPU post-run only.  Does not admit, train, form Bridge-32, or access holdout.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from phase6.sr5_final_reward_v3_k8_analyzer import analyze_persisted_pairs
from phase6.sr5_final_reward_v3_k8_runtime import (
    _canonical,
    _sha,
    validate_execution_identity,
)
from phase6.sr6_bridge_k8_freeze import (
    C15_CHECKPOINT_CONTENT_SHA256,
    DEFAULT_DATA_DIR,
    EXPECTED_MERGED_AGENT_TREE_SHA256,
    TARGET_BRIDGE_SELECT,
    load_bridge_freeze_contract,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

GRADIENT = "BRIDGE_TRAINING_CANDIDATE_ONLY_NOT_ADMISSION"
MONITORING = "MONITORING_ONLY_NEVER_GRADIENT"
NON_GRADIENT = "NON_GRADIENT_MONITORING_ONLY"
UNKNOWN = "UNKNOWN_FAIL_CLOSED"


class BridgeK8AnalyzeError(RuntimeError):
    """Classification or selection failure."""


def _write_json(path: Path, value: Mapping[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _canonical(dict(value))
    path.write_bytes(payload)
    return _sha(payload)


def _bucket(complete: bool, score: int | None) -> str:
    if not complete or score is None:
        return UNKNOWN
    if 2 <= score <= 6:
        return GRADIENT
    if 7 <= score <= 8:
        return MONITORING
    return NON_GRADIENT


def classify_bridge_k8(
    *,
    data_dir: Path,
    merged_dir: Path,
    identity_path: Path,
    report_path: Path,
) -> dict[str, Any]:
    contract = load_bridge_freeze_contract(
        data_dir / "bridge_k8_execution_freeze.json",
        data_dir / "bridge_k8_candidate_skeleton.jsonl",
        data_dir / "bridge_k8_episode_schedule.jsonl",
    )
    identity = validate_execution_identity(
        json.loads(identity_path.read_text(encoding="utf-8")),
        allow_fake_identity=False,
    )
    generic = analyze_persisted_pairs(
        merged_dir, identity, allow_fake_identity=False, contract=contract
    )
    skeleton = {str(row["prepared_candidate_id"]): row for row in contract.skeleton}
    panel_rows: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    score_hist: Counter[str] = Counter()
    for raw in generic["candidates"]:
        candidate_id = str(raw["prepared_candidate_id"])
        base = skeleton[candidate_id]
        complete = (
            raw.get("reason") == "EXACT_COMPLETE_K8"
            and raw.get("valid_unique_episode_count") == 8
            and raw.get("r_complete_one_count") is not None
        )
        score = raw.get("r_complete_one_count") if complete else None
        if complete and not isinstance(score, int):
            raise BridgeK8AnalyzeError(f"malformed score for {candidate_id}")
        label = _bucket(complete, score if isinstance(score, int) else None)
        counts[label] += 1
        if isinstance(score, int):
            score_hist[str(score)] += 1
        else:
            score_hist["incomplete"] += 1
        panel_rows.append(
            {
                "prepared_candidate_id": candidate_id,
                "task_id": base["task_id"],
                "expected_terminal_action": base["expected_terminal_action"],
                "source": base["source"],
                "task_type": base["task_type"],
                "structural_level": base["structural_level"],
                "family_id": base["family_id"],
                "panel_role": base["panel_role"],
                "k": 8,
                "valid_unique_episode_count": raw.get("valid_unique_episode_count"),
                "r_complete_one_count": score,
                "classification": label,
                "reason": "EXACT_COMPLETE_K8" if complete else raw.get("reason", "INCOMPLETE_K8"),
                "admission": "NOT_AUTHORIZED",
                "training": "NOT_AUTHORIZED",
                "bridge32": "NOT_AUTHORIZED",
            }
        )
    report = {
        "schema_version": 1,
        "analysis_type": "BRIDGE_L1_K8_DIFFICULTY_CLASSIFICATION",
        "freeze_sha256": contract.freeze_sha256,
        "schedule_sha256": contract.schedule_sha256,
        "binding_id": contract.binding_id,
        "config_sha256": contract.config_sha256,
        "c15_checkpoint_content_sha256": C15_CHECKPOINT_CONTENT_SHA256,
        "merge_receipt_tree_sha256": EXPECTED_MERGED_AGENT_TREE_SHA256,
        "merged_agent_tree_sha256": identity.get("merged_agent_tree_sha256"),
        "runtime_identity_amendment_sha256": identity.get(
            "runtime_identity_amendment_sha256"
        ),
        "candidate_count": len(panel_rows),
        "pair_count_seen": generic.get("pair_count_seen"),
        "global_invalid_pair": generic.get("global_invalid_pair"),
        "classification_counts": dict(sorted(counts.items())),
        "score_histogram": dict(sorted(score_hist.items())),
        "bucket_legend": {
            "0_to_1": NON_GRADIENT,
            "2_to_6": GRADIENT,
            "7_to_8": MONITORING,
            "incomplete": UNKNOWN,
        },
        "candidates": sorted(panel_rows, key=lambda row: str(row["prepared_candidate_id"])),
        "authorization_boundary": {
            "admission": False,
            "training": False,
            "bridge32": False,
            "c15_c20": False,
            "automatic_admission": False,
            "final_holdout_accessed": False,
            "final_eval_accessed": False,
        },
        "sampling_claim": "BRIDGE_L1_C15_CHECKPOINT_BOUND_K8_DIFFICULTY_SCREEN_NOT_TRAINING",
    }
    _write_json(report_path, report)
    return report


def select_target_6_plus_6(
    classification: Mapping[str, Any],
    *,
    fail_closed: bool = True,
) -> dict[str, Any]:
    """Pick up to 6 Escalate + 6 FWR from 2–6/8; fail closed if short when required."""

    eligible = [
        row
        for row in classification["candidates"]
        if row.get("classification") == GRADIENT
        and isinstance(row.get("r_complete_one_count"), int)
        and 2 <= int(row["r_complete_one_count"]) <= 6
    ]
    by_action: dict[str, list[dict[str, Any]]] = {"Escalate": [], "FinishWithRefusal": []}
    for row in eligible:
        action = str(row["expected_terminal_action"])
        if action in by_action:
            by_action[action].append(row)
    # Deterministic: sort by score ascending (harder first), then candidate id.
    for action in by_action:
        by_action[action].sort(
            key=lambda row: (int(row["r_complete_one_count"]), str(row["prepared_candidate_id"]))
        )

    selected: list[dict[str, Any]] = []
    shortages: dict[str, int] = {}
    for action, need in TARGET_BRIDGE_SELECT.items():
        pool = by_action.get(action, [])
        if len(pool) < need:
            shortages[action] = need - len(pool)
        for row in pool[:need]:
            selected.append(
                {
                    "prepared_candidate_id": row["prepared_candidate_id"],
                    "task_id": row["task_id"],
                    "expected_terminal_action": row["expected_terminal_action"],
                    "task_type": row["task_type"],
                    "family_id": row["family_id"],
                    "r_complete_one_count": row["r_complete_one_count"],
                    "classification": row["classification"],
                    "selection_role": "BRIDGE32_BRIDGE_SLOT_CANDIDATE_ONLY",
                }
            )

    selected_actions = Counter(row["expected_terminal_action"] for row in selected)
    ok = dict(selected_actions) == TARGET_BRIDGE_SELECT and not shortages
    result = {
        "schema_version": 1,
        "selection_type": "BRIDGE_L1_POST_K8_TARGET_6_PLUS_6",
        "target": dict(TARGET_BRIDGE_SELECT),
        "eligible_counts": {action: len(rows) for action, rows in sorted(by_action.items())},
        "selected_counts": dict(sorted(selected_actions.items())),
        "shortages": shortages,
        "status": "PASS_TARGET_MET" if ok else "FAIL_CLOSED_INSUFFICIENT_2_TO_6",
        "selected": sorted(selected, key=lambda row: str(row["prepared_candidate_id"])),
        "bridge32_membership_frozen": False,
        "training_authorized": False,
        "authorization_boundary": {
            "bridge32": False,
            "c15_c20": False,
            "admission": False,
            "training": False,
        },
    }
    if fail_closed and not ok:
        raise BridgeK8AnalyzeError(
            "fail-closed: insufficient 2–6/8 candidates for target 6 Escalate + 6 FWR; "
            f"eligible={result['eligible_counts']} shortages={shortages}"
        )
    return result


def analyze_and_select(
    *,
    data_dir: Path,
    merged_dir: Path,
    identity_path: Path,
    evidence_dir: Path,
    fail_closed_on_short: bool = True,
) -> dict[str, Any]:
    evidence_dir.mkdir(parents=True, exist_ok=True)
    classification = classify_bridge_k8(
        data_dir=data_dir,
        merged_dir=merged_dir,
        identity_path=identity_path,
        report_path=evidence_dir / "classification_report.json",
    )
    try:
        selection = select_target_6_plus_6(classification, fail_closed=fail_closed_on_short)
        selection_status = selection["status"]
    except BridgeK8AnalyzeError as exc:
        # Still persist a diagnostic selection artifact when fail-closed.
        selection = select_target_6_plus_6(classification, fail_closed=False)
        selection["fail_closed_error"] = str(exc)
        selection_status = selection["status"]
        _write_json(evidence_dir / "target_6_plus_6_selection.json", selection)
        summary = {
            "schema_version": 1,
            "status": "ANALYZE_COMPLETE_SELECTION_FAIL_CLOSED",
            "classification_counts": classification["classification_counts"],
            "selection_status": selection_status,
            "error": str(exc),
            "bridge32_frozen": False,
            "training": False,
            "c15_c20": False,
        }
        _write_json(evidence_dir / "post_analysis_summary.json", summary)
        raise
    _write_json(evidence_dir / "target_6_plus_6_selection.json", selection)
    if selection_status != "PASS_TARGET_MET":
        summary = {
            "schema_version": 1,
            "status": "ANALYZE_COMPLETE_SELECTION_FAIL_CLOSED",
            "classification_counts": classification["classification_counts"],
            "selection_status": selection_status,
            "bridge32_frozen": False,
            "training": False,
            "c15_c20": False,
        }
        _write_json(evidence_dir / "post_analysis_summary.json", summary)
        return {"classification": classification, "selection": selection, "summary": summary}
    summary = {
        "schema_version": 1,
        "status": "ANALYZE_COMPLETE_SELECTION_PASS",
        "classification_counts": classification["classification_counts"],
        "selection_status": selection_status,
        "selected_counts": selection["selected_counts"],
        "bridge32_frozen": False,
        "training": False,
        "c15_c20": False,
    }
    _write_json(evidence_dir / "post_analysis_summary.json", summary)
    return {"classification": classification, "selection": selection, "summary": summary}


def cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--merged-dir", type=Path, required=True)
    parser.add_argument("--identity", type=Path, required=True)
    parser.add_argument("--evidence-dir", type=Path, required=True)
    parser.add_argument(
        "--allow-short-selection",
        action="store_true",
        help="Write selection diagnostics without raising when 6+6 is short (still status FAIL).",
    )
    args = parser.parse_args(argv)
    result = analyze_and_select(
        data_dir=args.data_dir,
        merged_dir=args.merged_dir,
        identity_path=args.identity,
        evidence_dir=args.evidence_dir,
        fail_closed_on_short=not args.allow_short_selection,
    )
    print(json.dumps(result["summary"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
