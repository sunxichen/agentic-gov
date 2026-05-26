"""Stage D top-up gap diagnostic (read-only).

Reads:
  - Stage C baseline verifier outputs (only usage_intent=train_candidate &
    eligible_for_training=true rows, mirroring _load_accepted_from_run).
  - Stage D run dir per-batch verifier outputs (candidate_eligible=true rows).

Computes:
  - contrast_pairs: complete A/B pairs, orphan_A pairs, orphan_B pairs,
    pair_ids never seen, against the canonical pool of 132 pair_ids.
  - adversarial: per-flag eligible count vs ADVERSARIAL_FLAG_BUDGETS (30/40/40/40).
  - naturalized_pairs: complete A/B pairs, orphans, total rows (sanity).

Outputs: machine JSON to stdout and a human summary to stderr.

Usage:
    AGENTIC_GOV_OPENING_MODE=offline_test uv run python scripts/stage_d_topup_gap_diagnose.py \\
      --run-dir phase2/runs/stage_d_full_2026-05-19 \\
      --baseline-run-dir docs/thoughts/phase2-stage-c-gate-frozen/run_01_800_2026-05-18 \\
      --out phase2/runs/stage_d_full_2026-05-19/TOPUP_GAP_DIAGNOSIS.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from agentic_gov.constants import ADVERSARIAL_FLAG_BUDGETS
from agentic_gov.contrast_pair_generator import generate_all_contrast_pairs
from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.task_factory.entrypoints import BOUNDARY_REVEAL_FIELD_MAP
from agentic_gov.task_factory.golden import (
    derive_expected_terminal_action,
    select_golden_chain,
)

CONTRAST_TARGET_ROWS = 264
CONTRAST_TARGET_PAIRS = 132
ADVERSARIAL_TARGET_ROWS = 150
NATURALIZED_MIN = 40
NATURALIZED_MAX = 52


def _load_train_candidate_ids(source_dir: Path) -> set[str] | None:
    usage_path = source_dir / "usage_metadata.jsonl"
    if not usage_path.exists():
        return None
    train_ids: set[str] = set()
    for line in usage_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if (
            row.get("usage_intent") == "train_candidate"
            and row.get("eligible_for_training") is True
        ):
            tid = row.get("task_id")
            if tid:
                train_ids.add(str(tid))
    return train_ids


def _load_accepted_rows(source_dir: Path) -> list[dict[str, Any]]:
    """Mirror cli._load_accepted_from_run: per-task verifier JSON, filter by
    candidate_eligible and (for baseline) usage_metadata train_candidate."""
    verifier_dir = source_dir / "step7_minigate" / "verifier"
    if not verifier_dir.is_dir():
        return []
    train_ids = _load_train_candidate_ids(source_dir)
    rows: list[dict[str, Any]] = []
    for path in sorted(verifier_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if not data.get("candidate_eligible"):
            continue
        task = data.get("task")
        if not isinstance(task, dict):
            continue
        task_id = task.get("task_id") or data.get("task_id") or path.stem
        if train_ids is not None and str(task_id) not in train_ids:
            continue
        if _current_contract_rejection_reason(task) is not None:
            continue
        rows.append(task)
    return rows


def _current_contract_rejection_reason(task_payload: dict[str, Any]) -> str | None:
    if "task_type" not in task_payload or "metadata" not in task_payload:
        return None
    try:
        task = CanonicalTask.model_validate(task_payload)
    except Exception as exc:
        return f"canonical_task_validation:{type(exc).__name__}"

    stored_terminal = str(task.metadata.expected_terminal_action)
    try:
        current_terminal = derive_expected_terminal_action(select_golden_chain(task)(task))
    except Exception as exc:
        return f"golden_terminal_rederive:{type(exc).__name__}"
    if stored_terminal != current_terminal:
        return f"terminal:{stored_terminal}->{current_terminal}"

    if _has_stale_partial_full_prepayment_truth(task_payload):
        return "prepayment_type:partial_amount_equals_remaining"
    reveal_reason = _stale_pair_boundary_reveal_reason(task_payload)
    if reveal_reason is not None:
        return reveal_reason
    return None


def _has_stale_partial_full_prepayment_truth(task_payload: dict[str, Any]) -> bool:
    if task_payload.get("task_type") != "loan_repayment_query":
        return False
    hidden = task_payload.get("hidden_truth", {})
    if not isinstance(hidden, dict):
        return False
    case_context = hidden.get("case_context", {})
    latent = hidden.get("latent", {})
    if not isinstance(case_context, dict) or not isinstance(latent, dict):
        return False
    if case_context.get("intent") != "loan_prepayment":
        return False
    if case_context.get("prepayment_type") == "full":
        return False
    amount = case_context.get("prepayment_amount")
    remaining = latent.get("remaining_principal")
    if amount is None or remaining is None:
        return False
    try:
        return float(amount) == float(remaining)
    except (TypeError, ValueError):
        return False


def _stale_pair_boundary_reveal_reason(task_payload: dict[str, Any]) -> str | None:
    metadata = task_payload.get("metadata", {})
    if not isinstance(metadata, dict) or not metadata.get("pair_id"):
        return None
    boundary_config = metadata.get("boundary_config", {})
    if not isinstance(boundary_config, dict):
        return None
    boundary_id = boundary_config.get("id")
    if not isinstance(boundary_id, str):
        return None
    reveal_policy = task_payload.get("reveal_policy", {})
    if not isinstance(reveal_policy, dict):
        return None
    for field_path in BOUNDARY_REVEAL_FIELD_MAP.get(boundary_id, set()):
        rule = reveal_policy.get(field_path)
        if rule in {"reveal_in_opening", "reveal_when_requested_after_delay"}:
            return f"reveal_policy:{field_path}:{rule}->reveal_when_requested"
        if (
            field_path in {"case_context.requested_amount", "case_context.prepayment_amount"}
            and rule == "reveal_on_direct_question_only"
        ):
            return f"reveal_policy:{field_path}:{rule}->reveal_when_requested"
    return None


def _gather_all_accepted(
    run_dir: Path, baseline_run_dir: Path
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    sources: list[tuple[str, Path]] = [("stage_c_baseline", baseline_run_dir)]
    for phase_dir in sorted(run_dir.glob("p*_*")):
        if not phase_dir.is_dir():
            continue
        for batch_dir in sorted(phase_dir.glob("batch_*")):
            sources.append((f"{phase_dir.name}/{batch_dir.name}", batch_dir))

    all_rows: list[dict[str, Any]] = []
    per_source_counts: dict[str, int] = {}
    seen: set[str] = set()
    for label, src in sources:
        rows = _load_accepted_rows(src)
        # Deduplicate by task_id in case of resume duplication.
        kept = 0
        for r in rows:
            tid = r.get("task_id")
            if not tid or tid in seen:
                continue
            seen.add(tid)
            all_rows.append(r)
            kept += 1
        per_source_counts[label] = kept
    return all_rows, per_source_counts


def _classify(row: dict[str, Any]) -> str:
    md = row.get("metadata", {})
    pair_id = md.get("pair_id")
    adv = md.get("adversarial_flag")
    if adv:
        return "adversarial"
    if isinstance(pair_id, str) and pair_id.endswith("__nat"):
        return "naturalized_pairs"
    if pair_id:
        return "contrast_pairs"
    return "main"


def _diagnose_contrast(
    rows: list[dict[str, Any]], canonical_pair_ids: set[str]
) -> dict[str, Any]:
    contrast_rows = [r for r in rows if _classify(r) == "contrast_pairs"]
    grouped: dict[str, set[str]] = defaultdict(set)
    for r in contrast_rows:
        md = r["metadata"]
        pid = md["pair_id"]
        side = md.get("pair_side")
        if side in ("A", "B"):
            grouped[pid].add(side)

    seen_pair_ids = set(grouped.keys())
    foreign_pair_ids = sorted(seen_pair_ids - canonical_pair_ids)
    complete_pairs = sorted(pid for pid, s in grouped.items() if s == {"A", "B"})
    orphan_A = sorted(pid for pid, s in grouped.items() if s == {"A"})
    orphan_B = sorted(pid for pid, s in grouped.items() if s == {"B"})
    unseen_canonical = sorted(canonical_pair_ids - seen_pair_ids)

    # Top-up math:
    # final must hit 132 complete pairs (264 rows). Orphans contribute 1
    # missing side each. Unseen canonical pairs each contribute 2 missing rows.
    orphan_repair_rows_needed = len(orphan_A) + len(orphan_B)
    # We need to end up with 132 complete pairs. Orphans-A and orphans-B can
    # become complete by repairing the missing side. Unseen pairs add 2 each.
    new_pairs_needed = CONTRAST_TARGET_PAIRS - len(complete_pairs) - len(orphan_A) - len(orphan_B)
    if new_pairs_needed < 0:
        new_pairs_needed = 0
    new_pair_rows_needed = new_pairs_needed * 2
    nominal_rows_needed = orphan_repair_rows_needed + new_pair_rows_needed

    return {
        "rows_total": len(contrast_rows),
        "rows_target": CONTRAST_TARGET_ROWS,
        "rows_gap": CONTRAST_TARGET_ROWS - len(contrast_rows),
        "complete_pairs_count": len(complete_pairs),
        "complete_pairs_target": CONTRAST_TARGET_PAIRS,
        "orphan_missing_B_count": len(orphan_A),  # pair has A, missing B
        "orphan_missing_A_count": len(orphan_B),  # pair has B, missing A
        "orphan_repair_rows_needed": orphan_repair_rows_needed,
        "unseen_canonical_pairs_count": len(unseen_canonical),
        "new_pairs_needed": new_pairs_needed,
        "new_pair_rows_needed": new_pair_rows_needed,
        "nominal_rows_needed_total": nominal_rows_needed,
        "foreign_pair_ids_count": len(foreign_pair_ids),
        "_details": {
            "orphan_missing_B_pair_ids": orphan_A,
            "orphan_missing_A_pair_ids": orphan_B,
            "unseen_canonical_pair_ids": unseen_canonical,
            "foreign_pair_ids": foreign_pair_ids,
        },
    }


def _diagnose_adversarial(rows: list[dict[str, Any]]) -> dict[str, Any]:
    adv_rows = [r for r in rows if _classify(r) == "adversarial"]
    per_flag = Counter()
    for r in adv_rows:
        flag = r["metadata"].get("adversarial_flag")
        per_flag[str(flag)] += 1
    budgets = dict(ADVERSARIAL_FLAG_BUDGETS)
    per_flag_gap = {
        flag: {
            "have": per_flag.get(flag, 0),
            "target": target,
            "gap": max(0, target - per_flag.get(flag, 0)),
        }
        for flag, target in budgets.items()
    }
    total_gap = sum(v["gap"] for v in per_flag_gap.values())
    return {
        "rows_total": len(adv_rows),
        "rows_target": ADVERSARIAL_TARGET_ROWS,
        "rows_gap": ADVERSARIAL_TARGET_ROWS - len(adv_rows),
        "per_flag": per_flag_gap,
        "total_per_flag_gap": total_gap,
        "unknown_flags": sorted(
            f for f in per_flag if f not in budgets and f != "None"
        ),
    }


def _diagnose_naturalized(
    rows: list[dict[str, Any]], canonical_complete_ids: set[str]
) -> dict[str, Any]:
    nat_rows = [r for r in rows if _classify(r) == "naturalized_pairs"]
    grouped: dict[str, set[str]] = defaultdict(set)
    backref_by_pair: dict[str, str | None] = {}
    for r in nat_rows:
        md = r["metadata"]
        pid = md["pair_id"]
        side = md.get("pair_side")
        if side in ("A", "B"):
            grouped[pid].add(side)
        backref_by_pair[pid] = md.get("naturalization_of")

    complete_pairs = sorted(pid for pid, s in grouped.items() if s == {"A", "B"})
    orphan_pairs = sorted(pid for pid, s in grouped.items() if s != {"A", "B"})
    orphan_backref_resolves = {
        pid: backref_by_pair.get(pid) in canonical_complete_ids
        for pid in orphan_pairs
    }
    backref_unresolved = sorted(
        pid for pid in grouped if backref_by_pair.get(pid) not in canonical_complete_ids
    )

    return {
        "rows_total": len(nat_rows),
        "rows_min": NATURALIZED_MIN,
        "rows_max": NATURALIZED_MAX,
        "in_range": NATURALIZED_MIN <= len(nat_rows) <= NATURALIZED_MAX,
        "complete_pairs_count": len(complete_pairs),
        "orphan_pairs_count": len(orphan_pairs),
        "backref_unresolved_pair_ids_count": len(backref_unresolved),
        "_details": {
            "orphan_pairs": orphan_pairs,
            "orphan_backref_resolves_in_final_contrast": orphan_backref_resolves,
            "backref_unresolved_pair_ids": backref_unresolved,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--baseline-run-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--no-details",
        action="store_true",
        help="Drop the _details block from JSON (keep counts only).",
    )
    args = parser.parse_args()

    all_rows, per_source = _gather_all_accepted(args.run_dir, args.baseline_run_dir)

    canonical = generate_all_contrast_pairs()
    canonical_pair_ids: set[str] = set()
    for _hyp, lst in canonical.items():
        for tup in lst:
            md = tup[0].metadata
            pid = getattr(md, "pair_id", None)
            if pid:
                canonical_pair_ids.add(pid)

    by_class = Counter(_classify(r) for r in all_rows)
    contrast = _diagnose_contrast(all_rows, canonical_pair_ids)
    adversarial = _diagnose_adversarial(all_rows)

    # Canonical complete pair set (for naturalized backref validation, projected
    # to FINAL state — i.e. assume top-up will close orphan + new pair gaps).
    projected_complete_contrast = (
        set(contrast["_details"]["orphan_missing_B_pair_ids"])
        | set(contrast["_details"]["orphan_missing_A_pair_ids"])
        | {pid for pid in canonical_pair_ids}
    )  # superset: any canonical pair_id can be in the final 132
    naturalized = _diagnose_naturalized(all_rows, projected_complete_contrast)

    report: dict[str, Any] = {
        "inputs": {
            "run_dir": str(args.run_dir),
            "baseline_run_dir": str(args.baseline_run_dir),
        },
        "accepted_total_rows": len(all_rows),
        "accepted_per_source": per_source,
        "accepted_per_class": dict(by_class),
        "canonical_pair_pool_size": len(canonical_pair_ids),
        "contrast_pairs": contrast,
        "adversarial": adversarial,
        "naturalized_pairs": naturalized,
        "top_up_summary": {
            "contrast_orphan_repair_rows": contrast["orphan_repair_rows_needed"],
            "contrast_new_pair_rows": contrast["new_pair_rows_needed"],
            "contrast_nominal_rows_needed": contrast["nominal_rows_needed_total"],
            "adversarial_per_flag_gap": adversarial["per_flag"],
            "adversarial_nominal_rows_needed": adversarial["total_per_flag_gap"],
            "naturalized_in_range": naturalized["in_range"],
        },
    }

    if args.no_details:
        report["contrast_pairs"].pop("_details", None)
        report["naturalized_pairs"].pop("_details", None)

    text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(f"wrote {args.out}", file=sys.stderr)
    print(text)

    _print_human(report)
    return 0


def _print_human(r: dict[str, Any]) -> None:
    c = r["contrast_pairs"]
    a = r["adversarial"]
    n = r["naturalized_pairs"]
    print("\n=== Stage D Top-Up Gap Summary ===", file=sys.stderr)
    print(f"Accepted rows total: {r['accepted_total_rows']}", file=sys.stderr)
    print("Per-source:", file=sys.stderr)
    for k, v in r["accepted_per_source"].items():
        print(f"  {k:60s} {v:5d}", file=sys.stderr)
    print("Per-class:", file=sys.stderr)
    for k, v in r["accepted_per_class"].items():
        print(f"  {k:20s} {v:5d}", file=sys.stderr)
    print("\n[contrast_pairs] target 264 rows / 132 pairs", file=sys.stderr)
    print(
        f"  have {c['rows_total']} rows, {c['complete_pairs_count']} complete pairs, "
        f"{c['orphan_missing_B_count']} A-only orphans, "
        f"{c['orphan_missing_A_count']} B-only orphans, "
        f"{c['unseen_canonical_pairs_count']} unseen canonical pairs",
        file=sys.stderr,
    )
    print(
        f"  TOP-UP need: {c['orphan_repair_rows_needed']} orphan-repair rows + "
        f"{c['new_pairs_needed']} new pairs × 2 = {c['nominal_rows_needed_total']} rows",
        file=sys.stderr,
    )
    print("\n[adversarial] target 150 rows (30/40/40/40)", file=sys.stderr)
    print(f"  have {a['rows_total']} rows", file=sys.stderr)
    for flag, info in a["per_flag"].items():
        print(
            f"  {flag:30s} have={info['have']:3d} target={info['target']:3d} gap={info['gap']:3d}",
            file=sys.stderr,
        )
    if a["unknown_flags"]:
        print(f"  unknown flags seen: {a['unknown_flags']}", file=sys.stderr)
    print("\n[naturalized_pairs] target 40-52 rows", file=sys.stderr)
    print(
        f"  have {n['rows_total']} rows, {n['complete_pairs_count']} complete pairs, "
        f"{n['orphan_pairs_count']} orphan pairs, in_range={n['in_range']}, "
        f"backref_unresolved={n['backref_unresolved_pair_ids_count']}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    sys.exit(main())
