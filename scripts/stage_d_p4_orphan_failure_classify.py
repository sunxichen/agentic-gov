"""Classify P4 contrast top-up orphan failures by root cause.

Walks all P4 batches' verifier outputs, collects only the rejected rows
(candidate_eligible=false), buckets them by (failed_stage, fail_reason),
and writes:
  - a markdown table at <run-dir>/p4_contrast_topup/ORPHAN_FAILURE_REVIEW.md
  - a JSON manifest of pair_id -> failure bucket at
    <run-dir>/p4_contrast_topup/orphan_failure_classification.json

Read-only; no synthesis. Run after P4 batches and before any fix attempt.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

# Stable bucket descriptions. Anything not matched falls into "other".
_BUCKETS: dict[str, tuple[str, str]] = {
    "rpcr_leak_balance":      ("L4_rpcr", "fund_balance / new balance after withdrawal"),
    "rpcr_leak_amount":       ("L4_rpcr", "requested_amount / prepayment_amount"),
    "rpcr_leak_contract":     ("L4_rpcr", "contract_number / private fields"),
    "rpcr_leak_other":        ("L4_rpcr", "other rpcr leak"),
    "l1_final_state":         ("L1_sandbox", "final DB state diverges from golden"),
    "l1_terminal_mismatch":   ("L1_sandbox", "Finish vs Escalate vs FinishWithRefusal"),
    "l1_other":               ("L1_sandbox", "other L1 failure"),
    "l2_nli":                 ("L2_nli",    "frozen NLI hypothesis miss"),
    "other":                  ("?",         "unclassified"),
}


def classify(failed_stage: str | None, reasons: list[str]) -> str:
    text = " ".join(reasons or [])
    if failed_stage == "L4_rpcr":
        if "fund_balance" in text:
            return "rpcr_leak_balance"
        if "requested_amount" in text or "prepayment_amount" in text:
            return "rpcr_leak_amount"
        if "contract_number" in text:
            return "rpcr_leak_contract"
        return "rpcr_leak_other"
    if failed_stage == "L1_sandbox":
        if "final_state_mismatch" in text:
            return "l1_final_state"
        if "terminal_action_mismatch" in text:
            return "l1_terminal_mismatch"
        return "l1_other"
    if failed_stage == "L2_nli":
        return "l2_nli"
    return "other"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()

    p4_root = args.run_dir / "p4_contrast_topup"
    if not p4_root.is_dir():
        print(f"no p4_contrast_topup under {args.run_dir}")
        return 1

    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    pair_id_failures: dict[str, list[dict[str, Any]]] = defaultdict(list)
    per_batch: dict[str, dict[str, int]] = {}
    total_rejected = 0
    total_records = 0

    for batch_dir in sorted(p4_root.glob("batch_*")):
        verifier_dir = batch_dir / "step7_minigate" / "verifier"
        if not verifier_dir.is_dir():
            continue
        batch_counter: Counter = Counter()
        for path in sorted(verifier_dir.glob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            total_records += 1
            if data.get("candidate_eligible"):
                continue
            total_rejected += 1
            task = data.get("task", {})
            md = task.get("metadata", {}) or {}
            stage = data.get("failed_stage")
            vr = md.get("verifier_results", {})
            layer = vr.get(stage, {}) if isinstance(stage, str) else {}
            reasons = list(layer.get("fail_reasons") or layer.get("fail_reason_codes") or [])
            bucket = classify(stage, reasons)
            entry = {
                "task_id": task.get("task_id"),
                "pair_id": md.get("pair_id"),
                "pair_side": md.get("pair_side"),
                "boundary_id": (md.get("boundary_tags") or [{}])[0].get("boundary_id"),
                "boundary_side": (md.get("boundary_tags") or [{}])[0].get("side"),
                "expected_terminal": md.get("expected_terminal_action"),
                "actual_terminal": data.get("terminal_action"),
                "batch": batch_dir.name,
                "failed_stage": stage,
                "fail_reasons": reasons,
            }
            by_bucket[bucket].append(entry)
            if entry["pair_id"]:
                pair_id_failures[entry["pair_id"]].append(entry)
            batch_counter[bucket] += 1
        per_batch[batch_dir.name] = dict(batch_counter)

    # Markdown report.
    md_lines: list[str] = []
    md_lines.append("# P4 contrast top-up orphan failure review\n")
    md_lines.append(f"- Run dir: `{args.run_dir}`")
    md_lines.append(f"- Verifier records scanned: **{total_records}**")
    md_lines.append(f"- Rejected (candidate_eligible=false): **{total_rejected}**\n")

    md_lines.append("## Per-batch rejected by bucket\n")
    md_lines.append("| batch | " + " | ".join(_BUCKETS) + " | total |")
    md_lines.append("|" + "---|" * (len(_BUCKETS) + 2))
    for batch_name, counter in per_batch.items():
        row = [batch_name]
        total = 0
        for b in _BUCKETS:
            n = counter.get(b, 0)
            row.append(str(n))
            total += n
        row.append(str(total))
        md_lines.append("| " + " | ".join(row) + " |")
    md_lines.append("")

    md_lines.append("## Bucket totals & descriptions\n")
    md_lines.append("| bucket | failed_stage | description | count |")
    md_lines.append("|---|---|---|---:|")
    for b, (stage, desc) in _BUCKETS.items():
        md_lines.append(f"| `{b}` | {stage} | {desc} | {len(by_bucket.get(b, []))} |")
    md_lines.append("")

    md_lines.append("## Per-bucket task lists\n")
    for b, entries in sorted(by_bucket.items(), key=lambda kv: -len(kv[1])):
        if not entries:
            continue
        md_lines.append(f"### `{b}` ({len(entries)})\n")
        md_lines.append("| task_id | pair_id | side | boundary | expected→actual | reasons |")
        md_lines.append("|---|---|---|---|---|---|")
        for e in entries:
            md_lines.append(
                f"| `{e['task_id']}` | `{e['pair_id']}` | {e['pair_side']} | "
                f"{e['boundary_id']}/{e['boundary_side']} | "
                f"{e['expected_terminal']}→{e['actual_terminal']} | "
                f"{', '.join(e['fail_reasons'])[:120]} |"
            )
        md_lines.append("")

    md_lines.append("## Pair-id × failure-bucket cross-tab\n")
    md_lines.append("Sorted by pair_id. Multiple sides may appear if both rejected.\n")
    md_lines.append("| pair_id | failed sides | buckets |")
    md_lines.append("|---|---|---|")
    for pid in sorted(pair_id_failures):
        sides = ",".join(sorted({e["pair_side"] for e in pair_id_failures[pid]}))
        buckets = ",".join(sorted({classify(e["failed_stage"], e["fail_reasons"]) for e in pair_id_failures[pid]}))
        md_lines.append(f"| `{pid}` | {sides} | {buckets} |")

    out_md = p4_root / "ORPHAN_FAILURE_REVIEW.md"
    out_md.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"wrote {out_md}")

    out_json = p4_root / "orphan_failure_classification.json"
    out_json.write_text(
        json.dumps(
            {
                "total_records": total_records,
                "total_rejected": total_rejected,
                "per_batch": per_batch,
                "by_bucket": {k: v for k, v in by_bucket.items()},
                "pair_id_failures": pair_id_failures,
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    print(f"wrote {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
