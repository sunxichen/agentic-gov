"""Publish Phase 2 release artifacts."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence
from pathlib import Path

from agentic_gov.release import (
    build_agent_fixed_eval_set,
    build_nli_calibration_artifacts,
    build_simulator_sft,
    extract_stream2_candidates_from_stream1,
    publish_phase2_stream1_release,
    validate_and_publish_nli_calibration,
)
from agentic_gov.u16 import build_rpcr_eval_set


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--stream1-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--release-id", default="phase2_v1.0-rc1")
    parser.add_argument("--audit", dest="audits", action="append", type=Path, default=[])
    parser.add_argument("--build-stream2", action="store_true")
    parser.add_argument("--build-stream3", action="store_true")
    parser.add_argument("--build-stream4", action="store_true")
    parser.add_argument("--build-stream5", action="store_true")
    parser.add_argument(
        "--hypotheses-yaml",
        type=Path,
        default=Path("phase2/verifier_config/nli_hypotheses.frozen.yaml"),
    )
    parser.add_argument("--thresholds-hash", default=None)
    parser.add_argument(
        "--stream3-labeling-mode",
        choices=("llm",),
        default="llm",
    )
    parser.add_argument("--stream3-human-review-jsonl", type=Path, default=None)
    parser.add_argument("--stream5-count", type=int, default=1200)
    parser.add_argument("--stream5-dry-run", action="store_true")
    parser.add_argument("--stream5-retry-attempts", type=int, default=3)
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Resume Stream③/④/⑤ from per-item cache under <stream_dir>/.build/."
            " On resume, cached LLM judge results / built task rows are reused"
            " and only missing items are produced."
        ),
    )
    return parser


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _load_review_jsonl(path: Path | None) -> dict[str, dict[str, object]]:
    if path is None:
        return {}
    reviews: dict[str, dict[str, object]] = {}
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
    _load_dotenv(Path(".env"))
    publish_phase2_stream1_release(
        run_dir=args.run_dir,
        stream1_dir=args.stream1_dir,
        out_dir=args.out_dir,
        release_id=args.release_id,
        audit_paths=args.audits,
    )
    stream1_files = [
        args.out_dir / "stream1" / name
        for name in (
            "agent_sft_main.jsonl",
            "agent_sft_contrast_pairs.jsonl",
            "agent_sft_naturalized_pairs.jsonl",
            "agent_sft_adversarial.jsonl",
        )
    ]
    if args.build_stream2:
        candidates = extract_stream2_candidates_from_stream1(
            stream1_dir=args.out_dir / "stream1",
            source_manifest_id=f"stream1::{args.release_id}",
        )
        build_simulator_sft(out_dir=args.out_dir / "stream2", candidates=candidates)
    if args.build_stream3:
        stream3_dir = args.out_dir / "stream3_nli_calibration"
        artifacts = build_nli_calibration_artifacts(
            source_dirs=[args.out_dir / "stream1"],
            hypotheses_yaml=args.hypotheses_yaml,
            thresholds_hash=args.thresholds_hash,
            human_review_policy={"mode": "stratified_low_conflict"},
            labeling_mode=args.stream3_labeling_mode,
            human_review_decisions=_load_review_jsonl(args.stream3_human_review_jsonl),
            resume_work_dir=stream3_dir / ".build",
            resume=args.resume,
        )
        validate_and_publish_nli_calibration(artifacts=artifacts, out_dir=stream3_dir)
    if args.build_stream4:
        stream4_dir = args.out_dir / "stream4_rpcr_eval"
        build_rpcr_eval_set(
            out_dir=stream4_dir,
            resume_work_dir=stream4_dir / ".build",
            resume=args.resume,
        )
    if args.build_stream5:
        stream5_file = (
            args.out_dir / "stream5_agent_fixed_eval.dry_run.jsonl"
            if args.stream5_dry_run
            else args.out_dir / "stream5_agent_fixed_eval.jsonl"
        )
        build_agent_fixed_eval_set(
            out_file=stream5_file,
            train_files=stream1_files,
            target_count=args.stream5_count,
            dry_run=args.stream5_dry_run,
            resume_work_dir=stream5_file.parent / ".build_stream5",
            resume=args.resume,
            retry_attempts=args.stream5_retry_attempts,
        )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
