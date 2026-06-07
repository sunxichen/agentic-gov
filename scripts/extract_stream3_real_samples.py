"""Extract real samples from Stream① for Stream③ NLI calibration.

Produces real entailed/not_entailed samples per hypothesis using full
multi-turn dialogue as premise (matching production _visible_dialogue_lines).
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

HYPOTHESES = [
    "P-01",
    "P-02",
    "P-03",
    "P-04",
    "P-05",
    "P-06",
    "P-07",
    "P-08",
    "P-09",
    "N1-01",
    "N1-02",
    "N1-03",
    "N1-04",
]

SEED = 20260530


def _visible_dialogue_lines(turns: list[dict[str, Any]]) -> list[str]:
    """Replicate production funnel.py:_visible_dialogue_lines logic."""
    lines: list[str] = []
    for turn in turns:
        role = turn.get("role")
        if role == "user":
            content = str(turn.get("content", "")).strip()
            if content:
                lines.append(f"user: {content}")
            continue
        if role != "assistant":
            continue
        parsed = turn.get("parsed")
        if isinstance(parsed, dict):
            body = str(parsed.get("body", "")).strip()
            if body:
                lines.append(f"assistant: {body}")
        else:
            content = str(turn.get("content", "")).strip()
            if content:
                lines.append(f"assistant: {content}")
    return lines


def _extract_assistant_messages(row: dict[str, Any]) -> list[str]:
    """Extract per-assistant visible messages from a Stream① row.

    Aligns with production verifier per-message premise strategy (ADR 2026-05-30).
    """
    turns = row.get("trajectory", {}).get("turns", [])
    messages: list[str] = []
    for turn in turns:
        if turn.get("role") != "assistant":
            continue
        parsed = turn.get("parsed")
        if isinstance(parsed, dict):
            body = str(parsed.get("body", "")).strip()
            if body:
                messages.append(body)
        else:
            content = str(turn.get("content", "")).strip()
            if content:
                messages.append(content)
    return messages


def _row_id(row: dict[str, Any]) -> str:
    return row.get("sample_id") or row.get("task", {}).get("task_id", "unknown")


def _load_stream1_rows(stream1_dir: Path) -> list[dict[str, Any]]:
    rows = []
    for jsonl_file in sorted(stream1_dir.glob("*.jsonl")):
        with jsonl_file.open() as f:
            for line in f:
                row = json.loads(line)
                row["_source_file"] = str(jsonl_file)
                rows.append(row)
    return rows


def extract_real_samples(
    stream1_dir: Path,
    per_label: int = 50,
) -> dict[str, list[dict[str, Any]]]:
    """Extract real samples grouped by (hypothesis_id, label).

    Returns dict keyed by '{hypothesis_id}_{label}' -> list of sample dicts.
    """
    rows = _load_stream1_rows(stream1_dir)
    rng = random.Random(SEED)

    # Index rows by p_hit_ids
    rows_by_p_hit: dict[str, list[dict[str, Any]]] = defaultdict(list)
    rows_by_not_derived: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for row in rows:
        l2 = row.get("task", {}).get("metadata", {}).get("verifier_results", {}).get("L2_nli", {})
        p_hit_ids = set(l2.get("p_hit_ids", []))
        derived_ids = set(l2.get("derived_p_hypothesis_ids", []))

        for h in p_hit_ids:
            rows_by_p_hit[h].append(row)
        for h in HYPOTHESES:
            if h not in derived_ids:
                rows_by_not_derived[h].append(row)

    results: dict[str, list[dict[str, Any]]] = {}

    for hypothesis_id in HYPOTHESES:
        # --- Entailed ---
        # For entailed: take the LAST assistant message from p_hit rows
        # (disclosure typically appears in the Finish turn)
        entailed_pool = rows_by_p_hit.get(hypothesis_id, [])
        rng.shuffle(entailed_pool)
        entailed_samples = []
        for row in entailed_pool:
            if len(entailed_samples) >= per_label:
                break
            messages = _extract_assistant_messages(row)
            if not messages:
                continue
            # Use last assistant message (most likely contains the disclosure)
            premise = messages[-1]
            entailed_samples.append(
                {
                    "sample_id": f"real_{hypothesis_id}_entailed_{len(entailed_samples):03d}",
                    "hypothesis_id": hypothesis_id,
                    "label": "entailed",
                    "split": "dev" if len(entailed_samples) < per_label // 2 else "test",
                    "premise": premise,
                    "source": {
                        "type": "stream1_real_row",
                        "row_id": _row_id(row),
                        "file": row["_source_file"],
                        "turn": "last_assistant",
                    },
                }
            )
        results[f"{hypothesis_id}_entailed"] = entailed_samples

        # --- Not entailed ---
        # For not_entailed: take a MIDDLE assistant message (not the last one)
        # from rows that don't derive this hypothesis
        not_entailed_pool = rows_by_not_derived.get(hypothesis_id, [])
        rng.shuffle(not_entailed_pool)
        not_entailed_samples = []
        for row in not_entailed_pool:
            if len(not_entailed_samples) >= per_label:
                break
            messages = _extract_assistant_messages(row)
            if not messages:
                continue
            # Use a random non-last message if available, else last
            if len(messages) > 1:
                premise = messages[rng.randint(0, len(messages) - 2)]
            else:
                premise = messages[0]
            not_entailed_samples.append(
                {
                    "sample_id": f"real_{hypothesis_id}_not_entailed_{len(not_entailed_samples):03d}",
                    "hypothesis_id": hypothesis_id,
                    "label": "not_entailed",
                    "split": "dev" if len(not_entailed_samples) < per_label // 2 else "test",
                    "premise": premise,
                    "source": {
                        "type": "stream1_real_row",
                        "row_id": _row_id(row),
                        "file": row["_source_file"],
                        "turn": "middle_assistant",
                    },
                }
            )
        results[f"{hypothesis_id}_not_entailed"] = not_entailed_samples

    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stream1-dir",
        type=Path,
        required=True,
        help="Path to Stream① release directory",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for real samples",
    )
    parser.add_argument("--per-label", type=int, default=50)
    args = parser.parse_args()

    results = extract_real_samples(args.stream1_dir, per_label=args.per_label)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_samples = []
    summary = {}

    for key, samples in sorted(results.items()):
        summary[key] = len(samples)
        all_samples.extend(samples)

    out_file = args.out_dir / "real_samples.jsonl"
    with out_file.open("w") as f:
        for s in all_samples:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    # Summary
    print(f"Total real samples: {len(all_samples)}")
    print("\nPer (hypothesis, label):")
    for key, count in sorted(summary.items()):
        print(f"  {key}: {count}")

    # Premise length stats
    lengths = [len(s["premise"]) for s in all_samples]
    if lengths:
        print(
            f"\nPremise lengths: median={statistics.median(lengths):.0f}, "
            f"mean={statistics.mean(lengths):.0f}, "
            f"min={min(lengths)}, max={max(lengths)}"
        )

    # Write manifest
    manifest = {
        "total": len(all_samples),
        "per_label_target": args.per_label,
        "seed": SEED,
        "stream1_dir": str(args.stream1_dir),
        "breakdown": summary,
    }
    (args.out_dir / "real_samples_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
