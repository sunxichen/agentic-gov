"""C15 re-K8 panel classification, SFT→C15 transition report, P1 preflight.

No automatic admission/training/C30.  Transition reports are count/bucket
migrations only — not seed-paired causal claims.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from phase6.s4r2_final_eval_contract import (
    RECOVERY_C0_C15_TRAINING_ACTION_CENTER,
    RECOVERY_C0_C15_TRAINING_ACTION_SHARES,
    abf_finish_cell,
)
from phase6.sr5_final_reward_v3_k8_analyzer import analyze_persisted_pairs
from phase6.sr5_final_reward_v3_k8_runtime import (
    _canonical,
    _sha,
    validate_execution_identity,
)
from phase6.sr6_c15_rek8_freeze import (
    AUTHORIZED_GENERATED_SOURCE,
    C15_CHECKPOINT_CONTENT_SHA256,
    DEFAULT_DATA_DIR,
    PANEL_PROMOTION,
    PANEL_RETENTION,
    load_c15_freeze_contract,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
ACTIONS = ("Finish", "Escalate", "FinishWithRefusal")
SELECTOR_ID = "c15-rek8-p1-unique-coverage-first-v1"

# Promotion queue labels
P1_PROMOTION = "P1_PROMOTION_CANDIDATE_ONLY"
MONITORING = "MONITORING"
HOLD = "HOLD"
# Trained Range80 labels
RETAIN = "RETAIN_CANDIDATE_ONLY"
SATURATED = "SATURATED_MONITORING"
REGRESSION = "REGRESSION_HOLD"
UNKNOWN = "UNKNOWN"


class AnalyzeError(RuntimeError):
    """Classification or preflight failure."""


def _file_sha(path: Path) -> str:
    return _sha(path.read_bytes())


def _write_json(path: Path, value: Mapping[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _canonical(dict(value))
    path.write_bytes(payload)
    return _sha(payload)


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = b"".join(_canonical(dict(row)) for row in rows)
    path.write_bytes(payload)
    return _sha(payload)


def _panel_label(panel_role: str, complete: bool, score: int | None) -> str:
    if not complete or score is None:
        return UNKNOWN
    if panel_role == PANEL_PROMOTION:
        if 2 <= score <= 6:
            return P1_PROMOTION
        if 7 <= score <= 8:
            return MONITORING
        return HOLD
    if panel_role == PANEL_RETENTION:
        if 2 <= score <= 6:
            return RETAIN
        if 7 <= score <= 8:
            return SATURATED
        return REGRESSION
    raise AnalyzeError(f"unknown panel_role {panel_role}")


def classify_c15(
    *,
    data_dir: Path,
    merged_dir: Path,
    identity_path: Path,
    report_path: Path,
) -> dict[str, Any]:
    contract = load_c15_freeze_contract(
        data_dir / "c15_rek8_execution_freeze.json",
        data_dir / "c15_rek8_candidate_skeleton.jsonl",
        data_dir / "c15_rek8_episode_schedule.jsonl",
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
            raise AnalyzeError(f"malformed score for {candidate_id}")
        label = _panel_label(str(base["panel_role"]), complete, score if isinstance(score, int) else None)
        counts[label] += 1
        panel_rows.append(
            {
                "prepared_candidate_id": candidate_id,
                "task_id": base["task_id"],
                "expected_terminal_action": base["expected_terminal_action"],
                "source": base["source"],
                "task_type": base["task_type"],
                "prepared_tier": base["prepared_tier"],
                "structural_level": base["structural_level"],
                "panel_role": base["panel_role"],
                "sft_k8": base.get("sft_k8"),
                "k": 8,
                "valid_unique_episode_count": raw.get("valid_unique_episode_count"),
                "r_complete_one_count": score,
                "c15_classification": label,
                "reason": "EXACT_COMPLETE_K8" if complete else raw.get("reason", "INCOMPLETE_K8"),
                "admission": "NOT_AUTHORIZED",
                "training": "NOT_AUTHORIZED",
                "c30": "NOT_AUTHORIZED",
            }
        )
    report = {
        "schema_version": 1,
        "analysis_type": "C15_REK8_PANEL_CLASSIFICATION",
        "freeze_sha256": contract.freeze_sha256,
        "schedule_sha256": contract.schedule_sha256,
        "binding_id": contract.binding_id,
        "config_sha256": contract.config_sha256,
        "c15_checkpoint_content_sha256": C15_CHECKPOINT_CONTENT_SHA256,
        "candidate_count": len(panel_rows),
        "pair_count_seen": generic.get("pair_count_seen"),
        "global_invalid_pair": generic.get("global_invalid_pair"),
        "classification_counts": dict(sorted(counts.items())),
        "candidates": sorted(panel_rows, key=lambda row: str(row["prepared_candidate_id"])),
        "authorization_boundary": {
            "admission": False,
            "training": False,
            "c30": False,
            "automatic_admission": False,
            "final_holdout_accessed": False,
            "final_eval_accessed": False,
        },
        "sampling_claim": "C15_INDEPENDENT_K8_ROUTING_SAMPLE_NOT_SEED_PAIRED_NOT_REPLAY_EQUIVALENT",
    }
    _write_json(report_path, report)
    return report


def build_transition_report(classification: Mapping[str, Any]) -> dict[str, Any]:
    """Bucket migration counts only — not seed-paired causal claims."""
    migrations: Counter[str] = Counter()
    generated_promoted = 0
    generated_total = 0
    generated_by_label: Counter[str] = Counter()
    by_panel: dict[str, Counter[str]] = defaultdict(Counter)
    score_hist: dict[str, Counter[int]] = defaultdict(Counter)
    for row in classification["candidates"]:
        sft = row.get("sft_k8") or {}
        sft_class = sft.get("classification", "UNKNOWN")
        sft_score = sft.get("r_complete_one_count")
        c15_class = row["c15_classification"]
        c15_score = row.get("r_complete_one_count")
        migrations[f"{sft_class}|score={sft_score} -> {c15_class}|score={c15_score}"] += 1
        by_panel[str(row["panel_role"])][c15_class] += 1
        if isinstance(c15_score, int):
            score_hist[str(row["panel_role"])][c15_score] += 1
        if row.get("source") == AUTHORIZED_GENERATED_SOURCE and row.get("panel_role") == PANEL_PROMOTION:
            generated_total += 1
            generated_by_label[c15_class] += 1
            if c15_class == P1_PROMOTION:
                generated_promoted += 1
    return {
        "schema_version": 1,
        "report_type": "SFT_TO_C15_BUCKET_MIGRATION_COUNTS_ONLY",
        "causal_claim": "FORBIDDEN_NOT_SEED_PAIRED_NOT_REPLAY_EQUIVALENT",
        "freeze_sha256": classification.get("freeze_sha256"),
        "classification_counts": classification.get("classification_counts"),
        "by_panel_role": {role: dict(sorted(counter.items())) for role, counter in sorted(by_panel.items())},
        "score_histograms": {
            role: {str(k): v for k, v in sorted(hist.items())} for role, hist in sorted(score_hist.items())
        },
        "migration_counts": dict(sorted(migrations.items())),
        "authorized_generated_hard": {
            "source": AUTHORIZED_GENERATED_SOURCE,
            "panel": PANEL_PROMOTION,
            "total_in_panel": generated_total,
            "expected_total": 47,
            "promoted_to_P1_2_to_6": generated_promoted,
            "by_c15_label": dict(sorted(generated_by_label.items())),
        },
        "authorization_boundary": {
            "admission": False,
            "training": False,
            "c30": False,
        },
    }


def _rank(candidate: Mapping[str, Any], *, selection_key: str) -> str:
    return hashlib.sha256((selection_key + "\0" + str(candidate["prepared_candidate_id"])).encode()).hexdigest()


def _select_action(
    candidates: Sequence[Mapping[str, Any]], count: int, *, action: str, selection_key: str
) -> list[dict[str, Any]]:
    pool = [dict(row) for row in candidates if row["expected_terminal_action"] == action]
    if len(pool) < count:
        raise AnalyzeError(f"insufficient {action} for P1: need {count}, have {len(pool)}")
    selected: list[dict[str, Any]] = []
    seen = {field: set() for field in ("source", "task_type", "prepared_tier", "structural_level", "score", "panel_role")}
    while len(selected) < count:
        def priority(row: Mapping[str, Any]) -> tuple[int, str]:
            score = int(row["r_complete_one_count"])
            values = {
                "source": row["source"],
                "task_type": row["task_type"],
                "prepared_tier": row["prepared_tier"],
                "structural_level": row["structural_level"],
                "score": score,
                "panel_role": row["panel_role"],
            }
            novelty = sum(value not in seen[field] for field, value in values.items())
            return (-novelty, _rank(row, selection_key=selection_key))

        chosen = min(pool, key=priority)
        pool.remove(chosen)
        selected.append(chosen)
        for field, value in (
            ("source", chosen["source"]),
            ("task_type", chosen["task_type"]),
            ("prepared_tier", chosen["prepared_tier"]),
            ("structural_level", chosen["structural_level"]),
            ("score", int(chosen["r_complete_one_count"])),
            ("panel_role", chosen["panel_role"]),
        ):
            seen[field].add(value)
    return selected


def build_p1_preflight(classification: Mapping[str, Any], data_dir: Path) -> dict[str, Any]:
    """Build candidate P1 balanced unique skeleton preflight from 2-6 pools only."""
    eligible = [
        row
        for row in classification["candidates"]
        if row["c15_classification"] in {P1_PROMOTION, RETAIN}
        and row.get("valid_unique_episode_count") == 8
        and isinstance(row.get("r_complete_one_count"), int)
        and 2 <= row["r_complete_one_count"] <= 6
    ]
    action_pop = Counter(row["expected_terminal_action"] for row in eligible)
    abf = abf_finish_cell()
    if any((row["task_type"], row["expected_terminal_action"]) == abf for row in eligible):
        # Eligible pool may contain ABF elsewhere; selection must still keep ABF×Finish = 0.
        pass
    fwr_pop = action_pop.get("FinishWithRefusal", 0)
    # Max range N under Finish 45-55 / Esc 20-30 / FWR 20-30 with integer counts.
    # FWR share >= 20% => N <= floor(fwr_pop / 0.20)
    max_range = min(sum(action_pop.values()), (fwr_pop * 5) if fwr_pop else 0)
    # Also bound by escalate and finish availability for min shares.
    # Greedy: find largest N with integer quotas in ranges and available pop.
    best_range: dict[str, int] | None = None
    for n in range(max_range, 0, -1):
        quotas = _feasible_quotas(n, action_pop, ranges=RECOVERY_C0_C15_TRAINING_ACTION_SHARES)
        if quotas is not None:
            best_range = quotas
            break
    best_center: dict[str, int] | None = None
    for n in range(sum(action_pop.values()), 0, -1):
        quotas = _feasible_quotas(n, action_pop, centers=RECOVERY_C0_C15_TRAINING_ACTION_CENTER)
        if quotas is not None:
            best_center = quotas
            break

    selected_rows: list[dict[str, Any]] = []
    hold_queue: list[dict[str, Any]] = []
    selection_label = "p1_range_max" if best_range else "EMPTY"
    freeze_sha = str(classification.get("freeze_sha256") or "")
    if best_range:
        key = f"{SELECTOR_ID}|{freeze_sha}|{selection_label}"
        selected: list[dict[str, Any]] = []
        for action in ACTIONS:
            selected.extend(
                _select_action(eligible, best_range[action], action=action, selection_key=key)
            )
        selected = sorted(selected, key=lambda row: str(row["prepared_candidate_id"]))
        selected_ids = {row["prepared_candidate_id"] for row in selected}
        if any((row["task_type"], row["expected_terminal_action"]) == abf for row in selected):
            raise AnalyzeError("P1 selection has ABF×Finish exposure")
        for row in selected:
            record = {
                "schema_version": 1,
                "record_type": "c15_rek8_p1_unique_candidate_not_training_input",
                "selection_label": selection_label,
                "prepared_candidate_id": row["prepared_candidate_id"],
                "task_id": row["task_id"],
                "expected_terminal_action": row["expected_terminal_action"],
                "source": row["source"],
                "task_type": row["task_type"],
                "prepared_tier": row["prepared_tier"],
                "structural_level": row["structural_level"],
                "panel_role": row["panel_role"],
                "c15_classification": row["c15_classification"],
                "k8": {
                    "k": 8,
                    "valid_unique_episode_count": row["valid_unique_episode_count"],
                    "r_complete_one_count": row["r_complete_one_count"],
                    "classification": row["c15_classification"],
                },
                "weight": "FORBIDDEN_NO_WEIGHTING",
                "multiplicity": 1,
                "authorization_boundary": "P1_PREFLIGHT_ONLY_NOT_ADMISSION_NOT_TRAINING_NOT_C30",
                "freeze_sha256": freeze_sha,
                "c15_checkpoint_content_sha256": C15_CHECKPOINT_CONTENT_SHA256,
            }
            record["candidate_record_sha256"] = _sha(_canonical(record))
            selected_rows.append(record)
        for row in eligible:
            if row["prepared_candidate_id"] in selected_ids:
                continue
            hold_queue.append(
                {
                    "prepared_candidate_id": row["prepared_candidate_id"],
                    "expected_terminal_action": row["expected_terminal_action"],
                    "source": row["source"],
                    "task_type": row["task_type"],
                    "panel_role": row["panel_role"],
                    "c15_classification": row["c15_classification"],
                    "r_complete_one_count": row["r_complete_one_count"],
                    "unselected_reason": "NOT_SELECTED_BY_DETERMINISTIC_P1_COVERAGE_FIRST_UNIQUE_QUOTA",
                }
            )
    # Also put HOLD/REGRESSION/MONITORING etc. in broader hold inventory (not selected).
    non_eligible_hold = [
        {
            "prepared_candidate_id": row["prepared_candidate_id"],
            "expected_terminal_action": row["expected_terminal_action"],
            "source": row["source"],
            "panel_role": row["panel_role"],
            "c15_classification": row["c15_classification"],
            "r_complete_one_count": row.get("r_complete_one_count"),
            "hold_reason": row["c15_classification"],
        }
        for row in classification["candidates"]
        if row["c15_classification"] not in {P1_PROMOTION, RETAIN}
    ]
    report = {
        "schema_version": 1,
        "status": "C15_REK8_P1_PREFLIGHT_NOT_A_TRAINING_PACKAGE_C30_NOT_STARTED",
        "selection_policy": SELECTOR_ID,
        "eligible_2_to_6_pool": {
            "count": len(eligible),
            "actions": dict(sorted(action_pop.items())),
            "by_label": dict(
                sorted(Counter(row["c15_classification"] for row in eligible).items())
            ),
        },
        "contract_ranges": RECOVERY_C0_C15_TRAINING_ACTION_SHARES,
        "contract_center": RECOVERY_C0_C15_TRAINING_ACTION_CENTER,
        "maximum_range": {
            "feasible": best_range is not None,
            "quotas": best_range,
            "n": sum(best_range.values()) if best_range else 0,
            "shares": (
                {a: best_range[a] / sum(best_range.values()) for a in ACTIONS} if best_range else None
            ),
        },
        "maximum_center": {
            "feasible": best_center is not None,
            "quotas": best_center,
            "n": sum(best_center.values()) if best_center else 0,
            "shares": (
                {a: best_center[a] / sum(best_center.values()) for a in ACTIONS}
                if best_center
                else None
            ),
        },
        "selected": {
            "label": selection_label,
            "count": len(selected_rows),
            "actions": dict(Counter(row["expected_terminal_action"] for row in selected_rows)),
            "sources": dict(Counter(row["source"] for row in selected_rows)),
            "scores": dict(
                Counter(str(row["k8"]["r_complete_one_count"]) for row in selected_rows)
            ),
            "panel_roles": dict(Counter(row["panel_role"] for row in selected_rows)),
        },
        "hold_queue_unselected_eligible": {"count": len(hold_queue)},
        "hold_inventory_non_2_to_6": {"count": len(non_eligible_hold)},
        "validation": {
            "abf_account_balance_query_x_finish": 0,
            "no_weight_or_oversample": True,
            "c30_started": False,
            "admission": False,
            "training": False,
        },
        "authorization_boundary": {
            "preflight_only": True,
            "c30": False,
            "training": False,
            "admission": False,
        },
    }
    return {
        "report": report,
        "selected_rows": selected_rows,
        "hold_queue": sorted(hold_queue, key=lambda r: str(r["prepared_candidate_id"])),
        "hold_inventory": sorted(non_eligible_hold, key=lambda r: str(r["prepared_candidate_id"])),
    }


def _feasible_quotas(
    n: int,
    population: Mapping[str, int],
    *,
    ranges: Mapping[str, Sequence[float]] | None = None,
    centers: Mapping[str, float] | None = None,
) -> dict[str, int] | None:
    if n <= 0:
        return None
    if centers is not None:
        # Exact center shares within 1 count tolerance for integer rounding.
        raw = {action: centers[action] * n for action in ACTIONS}
        quotas = {action: int(round(raw[action])) for action in ACTIONS}
        # Fix rounding to sum to n.
        while sum(quotas.values()) > n:
            action = max(ACTIONS, key=lambda a: quotas[a] - raw[a])
            quotas[action] -= 1
        while sum(quotas.values()) < n:
            action = min(ACTIONS, key=lambda a: quotas[a] - raw[a])
            quotas[action] += 1
        for action in ACTIONS:
            share = quotas[action] / n
            if abs(share - centers[action]) > 0.02:
                return None
            if quotas[action] > population.get(action, 0) or quotas[action] < 0:
                return None
        return quotas
    assert ranges is not None
    # Search integer Finish count in range, then Escalate, FWR fills rest.
    f_lo = int((ranges["Finish"][0] * n + 1e-9) // 1) if ranges["Finish"][0] * n > 0 else 0
    # ceil for lower bounds
    import math

    f_lo = math.ceil(ranges["Finish"][0] * n - 1e-12)
    f_hi = math.floor(ranges["Finish"][1] * n + 1e-12)
    e_lo = math.ceil(ranges["Escalate"][0] * n - 1e-12)
    e_hi = math.floor(ranges["Escalate"][1] * n + 1e-12)
    w_lo = math.ceil(ranges["FinishWithRefusal"][0] * n - 1e-12)
    w_hi = math.floor(ranges["FinishWithRefusal"][1] * n + 1e-12)
    for finish in range(max(0, f_lo), min(population.get("Finish", 0), f_hi) + 1):
        for escalate in range(max(0, e_lo), min(population.get("Escalate", 0), e_hi) + 1):
            fwr = n - finish - escalate
            if fwr < 0:
                continue
            if not (w_lo <= fwr <= w_hi):
                continue
            if fwr > population.get("FinishWithRefusal", 0):
                continue
            return {"Finish": finish, "Escalate": escalate, "FinishWithRefusal": fwr}
    return None


def write_pair_ledger(merged_dir: Path, ledger_path: Path) -> int:
    pairs_dir = merged_dir / "pairs"
    rows: list[dict[str, Any]] = []
    if pairs_dir.is_dir():
        for path in sorted(pairs_dir.glob("*.json")):
            pair = json.loads(path.read_text(encoding="utf-8"))
            detail = pair.get("detail") or {}
            rows.append(
                {
                    "episode_id": detail.get("episode_id"),
                    "prepared_candidate_id": detail.get("prepared_candidate_id"),
                    "replicate": detail.get("replicate"),
                    "R_complete": detail.get("R_complete"),
                    "file_sha256": _file_sha(path),
                    "pair_sha256": pair.get("pair_sha256"),
                }
            )
    _write_jsonl(ledger_path, rows)
    return len(rows)


def run_post(
    *,
    data_dir: Path,
    merged_dir: Path,
    identity_path: Path,
    evidence_dir: Path,
) -> dict[str, Any]:
    evidence_dir.mkdir(parents=True, exist_ok=True)
    classification = classify_c15(
        data_dir=data_dir,
        merged_dir=merged_dir,
        identity_path=identity_path,
        report_path=evidence_dir / "classification_report.json",
    )
    transition = build_transition_report(classification)
    _write_json(evidence_dir / "sft_to_c15_transition_report.json", transition)
    p1 = build_p1_preflight(classification, data_dir)
    _write_json(evidence_dir / "p1_preflight_report.json", p1["report"])
    if p1["selected_rows"]:
        _write_jsonl(evidence_dir / "p1_unique_candidate_skeleton.jsonl", p1["selected_rows"])
    _write_jsonl(evidence_dir / "p1_hold_queue_unselected_eligible.jsonl", p1["hold_queue"])
    _write_jsonl(evidence_dir / "p1_hold_inventory_non_2_to_6.jsonl", p1["hold_inventory"])
    ledger_count = write_pair_ledger(merged_dir, evidence_dir / "pair_ledger.jsonl")
    # Collect reject files if present.
    rejects: list[dict[str, Any]] = []
    for name in ("rejected_episodes.jsonl", "shard0_rejected_episodes.jsonl", "shard1_rejected_episodes.jsonl"):
        path = merged_dir / name
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rejects.append(json.loads(line))
    for shard in (merged_dir.parent / "shard0", merged_dir.parent / "shard1"):
        path = shard / "rejected_episodes.jsonl"
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rejects.append(json.loads(line))
    if rejects:
        _write_jsonl(evidence_dir / "rejected_episodes.jsonl", rejects)
    summary = {
        "schema_version": 1,
        "status": "C15_REK8_POST_ANALYSIS_COMPLETE_C30_NOT_STARTED",
        "classification_counts": classification.get("classification_counts"),
        "authorized_generated_promoted": transition["authorized_generated_hard"]["promoted_to_P1_2_to_6"],
        "authorized_generated_total": transition["authorized_generated_hard"]["total_in_panel"],
        "p1_max_range_n": p1["report"]["maximum_range"]["n"],
        "p1_max_center_n": p1["report"]["maximum_center"]["n"],
        "p1_selected_n": p1["report"]["selected"]["count"],
        "pair_ledger_rows": ledger_count,
        "reject_rows": len(rejects),
        "c30_started": False,
    }
    _write_json(evidence_dir / "post_analysis_summary.json", summary)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--merged-dir", type=Path, required=True)
    parser.add_argument("--identity", type=Path, required=True)
    parser.add_argument("--evidence-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    summary = run_post(
        data_dir=args.data_dir,
        merged_dir=args.merged_dir,
        identity_path=args.identity,
        evidence_dir=args.evidence_dir,
    )
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
