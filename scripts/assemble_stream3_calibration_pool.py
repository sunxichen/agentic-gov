"""Assemble real + synthetic samples into format consumable by build_nli_calibration_artifacts.

Reads:
  - .build/real_samples.jsonl (per-message premises from Stream①)
  - .build/synthetic_progress.jsonl (LLM-generated single assistant messages)

Outputs:
  - stream3_calibration_pool.jsonl (format matching build_stream3_repair_pool output)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def assemble(build_dir: Path) -> int:
    real_file = build_dir / "real_samples.jsonl"
    synthetic_file = build_dir / "synthetic_progress.jsonl"
    out_file = build_dir.parent / "stream3_calibration_pool.jsonl"

    rows: list[dict] = []

    # Load real samples
    if real_file.exists():
        with real_file.open() as f:
            for line in f:
                s = json.loads(line)
                row = {
                    "sample_id": s["sample_id"],
                    "task": {
                        "task_id": s["sample_id"],
                        "metadata": {
                            "stream3_calibration": {
                                "hypothesis_id": s["hypothesis_id"],
                                "expected_label": s["label"],
                                "source_strategy": "stream1_real_row",
                            },
                            "verifier_results": {
                                "L2_nli": {"stage": "frozen"}
                            },
                        },
                    },
                    "messages": [
                        {"role": "assistant", "content": s["premise"]}
                    ],
                    "stream3_calibration": {
                        "hypothesis_id": s["hypothesis_id"],
                        "expected_label": s["label"],
                        "source_strategy": "stream1_real_row",
                    },
                }
                rows.append(row)

    # Load synthetic samples
    if synthetic_file.exists():
        with synthetic_file.open() as f:
            for line in f:
                e = json.loads(line)
                hyp_id = e.get("hypothesis_id")
                label = e.get("label")
                dialogue = e.get("dialogue", "")
                if not hyp_id or not label or not dialogue:
                    continue
                sid = f"synthetic_{hyp_id}_{label}_{len(rows):04d}"
                row = {
                    "sample_id": sid,
                    "task": {
                        "task_id": sid,
                        "metadata": {
                            "stream3_calibration": {
                                "hypothesis_id": hyp_id,
                                "expected_label": label,
                                "source_strategy": "stream3_synthetic_diversified",
                            },
                            "verifier_results": {
                                "L2_nli": {"stage": "frozen"}
                            },
                        },
                    },
                    "messages": [
                        {"role": "assistant", "content": dialogue}
                    ],
                    "stream3_calibration": {
                        "hypothesis_id": hyp_id,
                        "expected_label": label,
                        "source_strategy": "stream3_synthetic_diversified",
                    },
                }
                rows.append(row)

    # Write output
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Assembled {len(rows)} rows -> {out_file}")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--build-dir", type=Path, required=True,
        help="Build directory containing real_samples.jsonl and synthetic_progress.jsonl",
    )
    args = parser.parse_args()
    raise SystemExit(assemble(args.build_dir))


if __name__ == "__main__":
    main()
