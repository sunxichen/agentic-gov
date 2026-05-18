"""Run Stage D preflight on an existing Phase 2 Stage B/C output directory.

This command never starts synthesis. It audits already-produced artifacts,
writes a partial Stream1 preview, and reports remaining completion gaps.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from agentic_gov.release import ReleaseContractError
from agentic_gov.release.preflight import build_stage_d_preflight_report


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Defaults to <run-dir>/stage_d_preflight.",
    )
    parser.add_argument(
        "--no-write-artifacts",
        action="store_true",
        help="Only print the report summary; do not write preview files or reports.",
    )
    return parser


def _short_summary(report: dict[str, Any]) -> dict[str, Any]:
    gaps = report.get("completion_gaps", {})
    return {
        "status": report.get("status"),
        "ready_for_stage_d_full_synthesis": report.get("ready_for_stage_d_full_synthesis"),
        "blocking_issues": report.get("blocking_issues", []),
        "warnings": report.get("warnings", []),
        "current_counts": report.get("current_counts", {}),
        "key_completion_gaps": {
            "to_stream1_total_target": gaps.get("to_stream1_total_target"),
            "to_main_trunk_target": gaps.get("to_main_trunk_target"),
            "main_rows_to_file_target": gaps.get("main_rows_to_file_target"),
            "main_rows_to_pure_main_floor": gaps.get("main_rows_to_pure_main_floor"),
            "contrast_pair_rows_to_target": gaps.get("contrast_pair_rows_to_target"),
            "naturalized_rows_to_nominal_target": gaps.get("naturalized_rows_to_nominal_target"),
            "adversarial_rows_to_target": gaps.get("adversarial_rows_to_target"),
        },
        "report_dir": report.get("out_dir"),
    }


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        report = build_stage_d_preflight_report(
            run_dir=args.run_dir,
            out_dir=args.out_dir,
            write_artifacts=not args.no_write_artifacts,
        )
    except ReleaseContractError as exc:
        print(f"Stage D preflight failed: {exc}")
        return 2
    print(json.dumps(_short_summary(report), ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if report.get("ready_for_stage_d_full_synthesis") else 1


if __name__ == "__main__":
    raise SystemExit(main())
