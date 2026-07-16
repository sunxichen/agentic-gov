#!/usr/bin/env python3
"""Build the learnability-v2 pool composition from frozen T2/T7 artifacts.

Produces executable runtime artifacts:
  * v2 route JSONL (per-task bucket + pass_rate + pair metadata, SHA-bearing)
  * exact R3 queue (35 T2 s=1 task_ids)
  * core / easy_canary / curriculum task lists
  * composition table / report (SHA-bearing)
  * stratified task_type x action weights

Usage:
    python scripts/build_learnability_v2_pool.py \
        --t2-sidecar phase6/runs/t2_full_pool_probe_20260714_195755/learnability_sidecar_merged.jsonl \
        --t7-sidecar phase6/runs/s3_control/cuda-t7-hard-probe/evidence/merged/learnability_sidecar.jsonl \
        --t7-manifest phase6/runs/s3_control/cuda-t7-hard-probe/evidence/classification/training_manifest.jsonl \
        --stream1-manifest phase3/datasets/stream1_v1.0/splits/train/agent_sft_train.manifest.jsonl \
        --output-dir phase6/artifacts/learnability_v2

This script only reads the frozen pre-B1 T2 sidecar (SHA
6dcd1ed7d7ade5c8b580dc865f6e51898404bb1beac136c51ca063b84ce94b5c) and
the T7 probe merged sidecar / training manifest.  No B1 run result is
read or used.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Ensure the repo root is on sys.path so `phase6.art` is importable.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from phase6.art.learnability_pool_v2 import (  # noqa: E402
    CORE,
    CURRICULUM,
    EASY_CANARY,
    FROZEN_T2_SIDECAR_SHA,
    R3_QUEUE,
    build_v2_pool_composition,
    serialize_v2_route,
    v2_composition_report,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build learnability-v2 pool from frozen T2/T7 artifacts"
    )
    parser.add_argument(
        "--t2-sidecar",
        type=Path,
        required=True,
        help="Path to the frozen T2 learnability sidecar JSONL",
    )
    parser.add_argument(
        "--t7-sidecar",
        type=Path,
        required=True,
        help="Path to the T7 merged learnability sidecar JSONL",
    )
    parser.add_argument(
        "--t7-manifest",
        type=Path,
        required=True,
        help="Path to the T7 training manifest JSONL (207 learnable rows)",
    )
    parser.add_argument(
        "--stream1-manifest",
        type=Path,
        required=True,
        help="Path to the Stream1 train manifest JSONL (pair_id metadata)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("phase6/artifacts/learnability_v2"),
        help="Output directory for runtime artifacts",
    )
    parser.add_argument(
        "--t2-sha",
        default=FROZEN_T2_SIDECAR_SHA,
        help="Expected SHA-256 of the T2 sidecar",
    )
    parser.add_argument("--seed", type=int, default=20260715)
    args = parser.parse_args()

    t2_path: Path = args.t2_sidecar
    t7_path: Path = args.t7_sidecar
    t7_manifest_path: Path = args.t7_manifest
    stream1_manifest_path: Path = args.stream1_manifest
    output_dir: Path = args.output_dir

    for label, p in [
        ("T2 sidecar", t2_path),
        ("T7 sidecar", t7_path),
        ("T7 manifest", t7_manifest_path),
        ("Stream1 manifest", stream1_manifest_path),
    ]:
        if not p.exists():
            print(f"ERROR: {label} not found: {p}", file=sys.stderr)
            return 1

    print(f"[v2] T2 sidecar:      {t2_path}")
    print(f"[v2] T7 sidecar:      {t7_path}")
    print(f"[v2] T7 manifest:     {t7_manifest_path}")
    print(f"[v2] Stream1 manifest: {stream1_manifest_path}")
    print(f"[v2] Expected T2 SHA: {args.t2_sha}")

    composition = build_v2_pool_composition(
        t2_sidecar_path=t2_path,
        t7_sidecar_path=t7_path,
        t2_expected_sha=args.t2_sha,
        stream1_manifest_path=stream1_manifest_path,
        t7_manifest_path=t7_manifest_path,
        seed=args.seed,
    )

    report = v2_composition_report(composition)

    # Verify no B1 result was used.
    assert report["no_b1_result_used"] is True

    # Verify R3 queue is exactly 35.
    r3_count = report["task_lists"]["r3_queue_count"]
    assert r3_count == 35, f"R3 queue must be exactly 35, got {r3_count}"

    # Write all runtime artifacts.
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. v2 route JSONL (SHA-bearing).
    route_path = output_dir / "learnability_v2_route.jsonl"
    route_sha = serialize_v2_route(composition.route, route_path)

    # 2. Exact R3 queue.
    r3_queue_path = output_dir / "r3_queue.jsonl"
    r3_queue_lines = [
        json.dumps({"task_id": tid, "v2_bucket": R3_QUEUE}, ensure_ascii=False, sort_keys=True)
        for tid in composition.r3_queue_task_ids
    ]
    r3_queue_path.write_text("\n".join(r3_queue_lines) + "\n", encoding="utf-8")
    r3_queue_sha = __file_sha(r3_queue_path)

    # 3. Core task list.
    core_path = output_dir / "core_task_list.jsonl"
    core_lines = [
        json.dumps({"task_id": tid, "v2_bucket": CORE}, ensure_ascii=False, sort_keys=True)
        for tid in composition.core_task_ids
    ]
    core_path.write_text("\n".join(core_lines) + "\n", encoding="utf-8")
    core_sha = __file_sha(core_path)

    # 4. Easy canary task list.
    canary_path = output_dir / "easy_canary_task_list.jsonl"
    canary_lines = [
        json.dumps({"task_id": tid, "v2_bucket": EASY_CANARY}, ensure_ascii=False, sort_keys=True)
        for tid in composition.easy_canary_task_ids
    ]
    canary_path.write_text("\n".join(canary_lines) + "\n", encoding="utf-8")
    canary_sha = __file_sha(canary_path)

    # 5. Curriculum task list.
    curriculum_path = output_dir / "curriculum_task_list.jsonl"
    curriculum_lines = [
        json.dumps({"task_id": tid, "v2_bucket": CURRICULUM}, ensure_ascii=False, sort_keys=True)
        for tid in composition.curriculum_task_ids
    ]
    curriculum_path.write_text("\n".join(curriculum_lines) + "\n", encoding="utf-8")
    curriculum_sha = __file_sha(curriculum_path)

    # 6. Composition report (SHA-bearing).
    report_path = output_dir / "learnability_v2_composition_report.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    report_sha = __file_sha(report_path)

    # 7. Global stratified weights used within each training bucket.
    strat_path = output_dir / "stratified_weights.json"
    strat_data = {
        str(f"{tt}/{act}"): {
            "weight": w,
            "training_count": composition.stratified_weights.counts.get((tt, act), 0),
        }
        for (tt, act), w in composition.stratified_weights.weights.items()
    }
    strat_path.write_text(
        json.dumps(strat_data, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    strat_sha = __file_sha(strat_path)

    checksums_path = output_dir / "checksums.json"
    checksums = {
        "learnability_v2_route.jsonl": route_sha,
        "r3_queue.jsonl": r3_queue_sha,
        "core_task_list.jsonl": core_sha,
        "easy_canary_task_list.jsonl": canary_sha,
        "curriculum_task_list.jsonl": curriculum_sha,
        "learnability_v2_composition_report.json": report_sha,
        "stratified_weights.json": strat_sha,
    }
    checksums_path.write_text(
        json.dumps(checksums, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    # 8. Human-readable summary.
    summary_path = output_dir / "learnability_v2_composition_summary.md"
    summary_lines = [
        "# Learnability-v2 Pool Composition Report",
        "",
        f"**Pool version:** `{report['pool_version']}`",
        f"**Amendment:** {report['amendment']}",
        f"**Ticket:** {report['ticket']}",
        "",
        "## Inputs (frozen, pre-B1)",
        "",
        "| Source | Path | SHA-256 |",
        "|---|---|---|",
        f"| T2 sidecar | `{report['inputs']['t2_sidecar_path']}` | `{report['inputs']['t2_sidecar_sha256'][:12]}...` |",
        f"| T7 sidecar | `{report['inputs']['t7_sidecar_path']}` | `{report['inputs']['t7_sidecar_sha256'][:12]}...` |",
        f"| T7 manifest | `{report['inputs']['t7_manifest_path']}` | `{report['inputs']['t7_manifest_sha256'][:12] if report['inputs']['t7_manifest_sha256'] else 'N/A'}...` |",
        f"| Stream1 manifest | `{report['inputs']['stream1_manifest_path']}` | `{report['inputs']['stream1_manifest_sha256'][:12] if report['inputs']['stream1_manifest_sha256'] else 'N/A'}...` |",
        "",
        "## v2 Bucket Rules (Amendment A1-3, individual assignment)",
        "",
        f"- **core**: {report['v2_bucket_rules']['core']}",
        f"- **easy_canary**: {report['v2_bucket_rules']['easy_canary']}",
        f"- **r3_queue**: {report['v2_bucket_rules']['r3_queue']}",
        f"- **curriculum**: {report['v2_bucket_rules']['curriculum']}",
        "",
        f"**Pair atomicity:** {report['pair_atomicity']['rule']}",
        f"**Metadata source:** {report['pair_atomicity']['metadata_source']}",
        "",
        "## Raw Bucket Counts (individual)",
        "",
        "| Bucket | Count |",
        "|---|---|",
    ]
    for bucket, count in report["raw_bucket_counts"].items():
        summary_lines.append(f"| {bucket} | {count} |")
    summary_lines.extend(
        [
            "",
            "## Runtime Bucket Counts (after pair-unit routing)",
            "",
            "| Bucket | Count |",
            "|---|---|",
        ]
    )
    for bucket, count in report["runtime_bucket_counts"].items():
        summary_lines.append(f"| {bucket} | {count} |")
    summary_lines.extend(
        [
            "",
            "## Binomial Expected Drop (15-step deterministic sampler replay)",
            "",
            f"- **Core count:** {report['expected_drop']['core_count']}",
            f"- **Expected all-fail drop:** {report['expected_drop']['expected_all_fail']:.6%}",
            f"- **Expected all-pass drop:** {report['expected_drop']['expected_all_pass']:.6%}",
            f"- **Expected total drop:** {report['expected_drop']['expected_total']:.6%}",
            f"- **All-fail <= 6%:** {report['expected_drop']['all_fail_passes']}",
            "",
            "## Stratified Weights (task_type x action, all training buckets)",
            "",
            "| Stratum | Weight | Training Count |",
            "|---|---|---|",
        ]
    )
    for stratum, info in report["stratified_weights"].items():
        summary_lines.append(f"| {stratum} | {info['weight']:.6f} | {info['training_count']} |")
    summary_lines.extend(
        [
            "",
            "## Task Lists",
            "",
            f"- **R3 queue:** {report['task_lists']['r3_queue_count']} tasks (exactly 35)",
            f"- **Core:** {report['task_lists']['core_count']} tasks",
            f"- **Easy canary:** {report['task_lists']['easy_canary_count']} tasks",
            f"- **Curriculum:** {report['task_lists']['curriculum_count']} tasks",
            "",
            "## Pass-Rate Metadata",
            "",
            f"- **Total pass_rate entries:** {report['pass_rate_metadata']['total_count']}",
            f"- **T7 pass_rate entries:** {report['pass_rate_metadata']['t7_count']}",
            "",
            "## Runtime Artifacts",
            "",
            "| Artifact | Path | SHA-256 |",
            "|---|---|---|",
            f"| v2 route | `{route_path}` | `{route_sha[:12]}...` |",
            f"| R3 queue | `{r3_queue_path}` | `{r3_queue_sha[:12]}...` |",
            f"| Core list | `{core_path}` | `{core_sha[:12]}...` |",
            f"| Easy canary list | `{canary_path}` | `{canary_sha[:12]}...` |",
            f"| Curriculum list | `{curriculum_path}` | `{curriculum_sha[:12]}...` |",
            f"| Composition report | `{report_path}` | `{report_sha[:12]}...` |",
            f"| Stratified weights | `{strat_path}` | `{strat_sha[:12]}...` |",
            "",
            "## Provenance",
            "",
            f"- **No B1 result used:** {report['no_b1_result_used']}",
            f"- **Report SHA-256:** `{report_sha}`",
            f"- **Checksums:** `{checksums_path}`",
        ]
    )
    summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    print()
    print(f"[v2] Artifacts written to: {output_dir}")
    print(f"[v2] Pool version: {report['pool_version']}")
    print(f"[v2] Report SHA-256: {report_sha}")
    print(f"[v2] Route SHA-256: {route_sha}")
    print(f"[v2] Raw bucket counts: {report['raw_bucket_counts']}")
    print(f"[v2] Runtime bucket counts: {report['runtime_bucket_counts']}")
    print(
        f"[v2] Expected all-fail drop: {report['expected_drop']['expected_all_fail']:.6%} "
        f"(threshold 6%, passes: {report['expected_drop']['all_fail_passes']})"
    )
    print(f"[v2] R3 queue: {r3_count} tasks (exactly 35: {'OK' if r3_count == 35 else 'FAIL'})")
    print(
        f"[v2] Core: {report['task_lists']['core_count']}, "
        f"Canary: {report['task_lists']['easy_canary_count']}, "
        f"Curriculum: {report['task_lists']['curriculum_count']}"
    )
    print(f"[v2] Pass-rate entries: {report['pass_rate_metadata']['total_count']}")
    print(f"[v2] No B1 result used: {report['no_b1_result_used']}")

    return 0


def __file_sha(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    sys.exit(main())
