"""Build Stream③ NLI calibration artifacts from explicit source directories."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from agentic_gov.release import (
    build_nli_calibration_artifacts,
    validate_and_publish_nli_calibration,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", action="append", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--hypotheses-yaml",
        type=Path,
        default=Path("phase2/verifier_config/nli_hypotheses.frozen.yaml"),
    )
    parser.add_argument("--thresholds-hash", default=None)
    parser.add_argument(
        "--labeling-mode",
        choices=("llm", "frozen_metadata"),
        default="llm",
    )
    parser.add_argument("--allow-frozen-metadata-replay", action="store_true")
    parser.add_argument("--human-review-jsonl", type=Path, default=None)
    parser.add_argument("--resume", action="store_true")
    return parser


def _load_review_jsonl(path: Path | None) -> dict[str, dict[str, Any]]:
    if path is None:
        return {}
    reviews: dict[str, dict[str, Any]] = {}
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"review row at {path}:{line_no} is not an object")
        sample_id = row.get("sample_id")
        if not sample_id:
            raise ValueError(f"review row at {path}:{line_no} missing sample_id")
        reviews[str(sample_id)] = row
    return reviews


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    artifacts = build_nli_calibration_artifacts(
        source_dirs=args.source_dir,
        hypotheses_yaml=args.hypotheses_yaml,
        thresholds_hash=args.thresholds_hash,
        human_review_policy={"mode": "stratified_low_conflict"},
        labeling_mode=args.labeling_mode,
        human_review_decisions=_load_review_jsonl(args.human_review_jsonl),
        allow_frozen_metadata_replay=args.allow_frozen_metadata_replay,
        resume_work_dir=args.out_dir / ".build",
        resume=args.resume,
    )
    validate_and_publish_nli_calibration(artifacts=artifacts, out_dir=args.out_dir)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
