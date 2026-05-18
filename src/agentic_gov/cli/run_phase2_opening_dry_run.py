"""Run the Step 5 opening-generation live/offline dry-run batch."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from agentic_gov.task_factory.opening_batch import (
    build_default_opening_dry_run_specs,
    run_opening_batch,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the Phase 2 opening dry-run batch.")
    parser.add_argument(
        "--sample-count",
        type=int,
        default=60,
        help="Number of opening requests to run (1-100, default: 60).",
    )
    parser.add_argument(
        "--output-dir",
        default="docs/thoughts/phase2-opening-dry-run",
        help="Directory for checkpoint, task JSONs, diagnose pool, and reports.",
    )
    parser.add_argument(
        "--mode",
        choices=["llm_required", "offline_test", "llm_then_offline_metered"],
        default="llm_required",
        help="Opening generation mode for this run.",
    )
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="Retry prior failed jobs instead of skipping them from checkpoint.",
    )
    parser.add_argument(
        "--input-price-per-1m-tokens",
        type=float,
        default=None,
        help="Optional pricing override for prompt tokens.",
    )
    parser.add_argument(
        "--output-price-per-1m-tokens",
        type=float,
        default=None,
        help="Optional pricing override for completion tokens.",
    )
    args = parser.parse_args(argv)

    os.environ["AGENTIC_GOV_OPENING_MODE"] = args.mode
    specs = build_default_opening_dry_run_specs(args.sample_count)
    report = run_opening_batch(
        specs=specs,
        output_dir=Path(args.output_dir),
        retry_failed=args.retry_failed,
        input_price_per_1m=args.input_price_per_1m_tokens,
        output_price_per_1m=args.output_price_per_1m_tokens,
    )
    print(f"mode={report['mode']}")
    print(f"gate={report['gate']['status']}")
    print(f"output={args.output_dir}")
    if report["gate"]["reasons"]:
        for reason in report["gate"]["reasons"]:
            print(f"reason={reason}")
    return 0 if report["gate"]["status"] == "go" else 1


if __name__ == "__main__":
    sys.exit(main())
