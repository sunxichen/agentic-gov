#!/usr/bin/env python3
"""Phase 6 T7 — new-instance probe-gate CLI.

Two subcommands:

* ``candidates`` — build a deterministic candidate manifest from committed
  T5 hard-instance artifacts.  This is the input for the S3 ``cuda-t7-hard-probe``
  run.

* ``classify`` — join a completed T1 learnability sidecar to the candidate
  manifest and produce the training manifest, curriculum queue, canary
  manifest, count table, and rejected report.  Post-probe outputs are produced
  from the sidecar; before S3 only fixture/test sidecars are available.

Never prints or commits secrets.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_HARD_TASKS = REPO_ROOT / "phase6" / "data" / "hard_instances_v1" / "hard_tasks_v1.jsonl"
DEFAULT_GEN_MANIFEST = (
    REPO_ROOT / "phase6" / "data" / "hard_instances_v1" / "generation_manifest.jsonl"
)
DEFAULT_CANDIDATE_MANIFEST = (
    REPO_ROOT / "phase6" / "data" / "hard_instances_v1" / "t7_candidate_manifest.jsonl"
)
DEFAULT_GEN_SUMMARY = (
    REPO_ROOT / "phase6" / "data" / "hard_instances_v1" / "generation_summary.json"
)


def _emit(event: dict[str, object]) -> None:
    print(json.dumps(event, ensure_ascii=False), flush=True)


def cmd_candidates(args: argparse.Namespace) -> int:
    from agentic_gov.t7_probe_gate import (
        build_candidate_manifest,
        load_reserved_families,
        resolve_stream1_dataset_root,
        validate_candidate_manifest,
        write_candidate_manifest,
    )

    dataset_root = resolve_stream1_dataset_root(
        args.dataset_root,
        repo_root=REPO_ROOT,
    )
    reserved: set[str] = set()
    if dataset_root is not None:
        reserved = load_reserved_families(dataset_root)

    _emit(
        {
            "event": "candidates_start",
            "hard_tasks_path": str(args.hard_tasks),
            "generation_manifest_path": str(args.gen_manifest),
            "output_path": str(args.output),
            "dataset_root": str(dataset_root) if dataset_root is not None else None,
            "reserved_families": len(reserved),
            "generation_summary_path": str(args.gen_summary),
        }
    )

    candidates = build_candidate_manifest(
        args.hard_tasks,
        args.gen_manifest,
        source_artifact=args.source_artifact,
        source_version=args.source_version,
    )

    summary = validate_candidate_manifest(
        candidates,
        reserved_families=reserved or None,
        generation_summary_path=args.gen_summary,
    )
    write_candidate_manifest(candidates, args.output, validation_summary=summary)

    _emit(
        {
            "event": "candidates_done",
            "candidate_count": len(candidates),
            "output_path": str(args.output),
            "validation": summary,
        }
    )
    return 0


def cmd_classify(args: argparse.Namespace) -> int:
    from agentic_gov.t7_probe_gate import (
        classify_candidates,
        load_candidate_manifest,
        write_classification_outputs,
    )

    candidates = load_candidate_manifest(args.candidate_manifest)
    sidecar_rows: list[dict[str, object]] = []
    if args.sidecar.is_file():
        for line in args.sidecar.read_text(encoding="utf-8").splitlines():
            if line.strip():
                sidecar_rows.append(json.loads(line))

    _emit(
        {
            "event": "classify_start",
            "candidate_manifest": str(args.candidate_manifest),
            "sidecar_path": str(args.sidecar),
            "candidate_count": len(candidates),
            "sidecar_count": len(sidecar_rows),
            "expected_probe_checkpoint": args.expected_probe_checkpoint,
            "strict": not args.partial,
        }
    )

    result = classify_candidates(
        candidates,
        sidecar_rows,
        expected_probe_checkpoint=args.expected_probe_checkpoint,
        strict=not args.partial,
    )

    paths = write_classification_outputs(result, args.output_dir)

    _emit(
        {
            "event": "classify_done",
            "summary": result.summary,
            "paths": {k: str(v) for k, v in paths.items()},
        }
    )

    # Fail-closed: exit nonzero when not OK in strict mode.
    if not result.ok and result.strict:
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    # --- candidates ---
    p_cand = sub.add_parser("candidates", help="Build candidate manifest from T5 artifacts")
    p_cand.add_argument("--hard-tasks", type=Path, default=DEFAULT_HARD_TASKS)
    p_cand.add_argument("--gen-manifest", type=Path, default=DEFAULT_GEN_MANIFEST)
    p_cand.add_argument("--gen-summary", type=Path, default=DEFAULT_GEN_SUMMARY)
    p_cand.add_argument("--output", "-o", type=Path, default=DEFAULT_CANDIDATE_MANIFEST)
    p_cand.add_argument("--source-artifact", default="hard_instances_v1")
    p_cand.add_argument("--source-version", default="v1")
    p_cand.add_argument(
        "--dataset-root",
        type=Path,
        default=None,
        help="Stream1 dataset root for family disjointness (auto-resolved if omitted)",
    )
    p_cand.set_defaults(func=cmd_candidates)

    # --- classify ---
    p_cls = sub.add_parser("classify", help="Join sidecar to candidates and route buckets")
    p_cls.add_argument("--candidate-manifest", type=Path, default=DEFAULT_CANDIDATE_MANIFEST)
    p_cls.add_argument("--sidecar", type=Path, required=True, help="T1 learnability_sidecar.jsonl")
    p_cls.add_argument("--expected-probe-checkpoint", required=True)
    p_cls.add_argument("--output-dir", "-o", type=Path, required=True)
    p_cls.add_argument(
        "--partial",
        action="store_true",
        help=(
            "Diagnostics-only partial mode: admit joinable candidates even when "
            "others are rejected.  Default is strict fail-closed (exit 1, "
            "empty admitted manifests)."
        ),
    )
    p_cls.set_defaults(func=cmd_classify)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    func: Callable[[argparse.Namespace], int] = args.func
    return func(args)


if __name__ == "__main__":
    raise SystemExit(main())
