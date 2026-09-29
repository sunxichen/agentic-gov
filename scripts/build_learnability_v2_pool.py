#!/usr/bin/env python3
"""Build the learnability-v2 pool composition from frozen T2/T7 artifacts.

Produces executable runtime artifacts:
  * v2 route JSONL (per-task bucket + pass_rate + pair metadata, SHA-bearing)
  * exact R3 queue (35 T2 s=1 task_ids)
  * core / easy_canary / curriculum runtime task lists
  * diagnostic queue for unresolved non-runtime evidence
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
import hashlib
import json
import shutil
import sys
from pathlib import Path

# Ensure the repo root is on sys.path so `phase6.art` is importable.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from phase3.data.convert_stream1_to_llamafactory import STREAM1_FILES  # noqa: E402
from phase6.art.learnability_pool_v2 import (  # noqa: E402
    CORE,
    CURRICULUM,
    DIAGNOSTIC_QUEUE,
    EASY_CANARY,
    FROZEN_T2_SIDECAR_SHA,
    R3_PASS_CRITERION,
    R3_PROBE_CHECKPOINT,
    R3_QUEUE,
    R3_SAMPLING_PARAMS,
    build_v2_pool_composition,
    serialize_v2_route,
    v2_composition_report,
)
from phase6.free_rollout_eval import load_stream1_task_corpus  # noqa: E402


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
    parser.add_argument(
        "--r3-sidecar",
        type=Path,
        help="Optional completed R3 K=16 sidecar, validated before overlaying the route",
    )
    parser.add_argument(
        "--r3-stream1-source-dir",
        type=Path,
        default=Path("phase2/releases/phase2_v1.0-rc4/stream1"),
        help="Frozen raw Stream1 corpus used to package the self-contained R3 evaluator input",
    )
    args = parser.parse_args()

    t2_path: Path = args.t2_sidecar
    t7_path: Path = args.t7_sidecar
    t7_manifest_path: Path = args.t7_manifest
    stream1_manifest_path: Path = args.stream1_manifest
    output_dir: Path = args.output_dir
    r3_stream1_source_dir: Path = args.r3_stream1_source_dir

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
        r3_sidecar_path=args.r3_sidecar,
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

    # Preserve an applied R3 overlay inside the checked-in artifact bundle so
    # subsequent rebuilds do not depend on ignored run evidence.
    r3_overlay_path: Path | None = None
    r3_overlay_sha: str | None = None
    if args.r3_sidecar is not None:
        r3_overlay_path = output_dir / "r3_overlay_sidecar.jsonl"
        if args.r3_sidecar.resolve() != r3_overlay_path.resolve():
            shutil.copyfile(args.r3_sidecar, r3_overlay_path)
        r3_overlay_sha = __file_sha(r3_overlay_path)
        if r3_overlay_sha != composition.route.r3_sidecar_sha:
            raise RuntimeError("packaged R3 sidecar SHA does not match the validated overlay")
        composition = build_v2_pool_composition(
            t2_sidecar_path=t2_path,
            t7_sidecar_path=t7_path,
            t2_expected_sha=args.t2_sha,
            stream1_manifest_path=stream1_manifest_path,
            t7_manifest_path=t7_manifest_path,
            r3_sidecar_path=r3_overlay_path,
            seed=args.seed,
        )
        report = v2_composition_report(composition)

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
    curriculum_path.write_text(
        "\n".join(curriculum_lines) + ("\n" if curriculum_lines else ""),
        encoding="utf-8",
    )
    curriculum_sha = __file_sha(curriculum_path)

    # 6. Diagnostic queue. This is non-runtime evidence, unlike curriculum.
    diagnostic_path = output_dir / "diagnostic_queue.jsonl"
    diagnostic_lines = [
        json.dumps(
            {
                "individual_bucket": composition.route.rows[tid].individual_bucket,
                "task_id": tid,
                "v2_bucket": DIAGNOSTIC_QUEUE,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        for tid in composition.diagnostic_queue_task_ids
    ]
    diagnostic_path.write_text("\n".join(diagnostic_lines) + "\n", encoding="utf-8")
    diagnostic_sha = __file_sha(diagnostic_path)

    # 7. Complete raw s=0 lineage, independent of final D6 runtime routing.
    raw_s0_path = output_dir / "raw_s0_evidence.jsonl"
    raw_s0_lines = [
        json.dumps(
            {
                "final_runtime_bucket": composition.route.rows[tid].v2_bucket,
                "individual_bucket": DIAGNOSTIC_QUEUE,
                "k": composition.route.rows[tid].k,
                "pass_rate": composition.route.rows[tid].pass_rate,
                "success_count": composition.route.rows[tid].success_count,
                "task_id": tid,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        for tid in composition.raw_s0_task_ids
    ]
    raw_s0_path.write_text("\n".join(raw_s0_lines) + "\n", encoding="utf-8")
    raw_s0_sha = __file_sha(raw_s0_path)

    # 8. Frozen CUDA-ready R3 evaluator packet and contract.
    source_manifest_rows = {
        raw["task_id"]: raw
        for raw in (
            json.loads(line)
            for line in stream1_manifest_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    if set(composition.r3_queue_task_ids) - set(source_manifest_rows):
        raise RuntimeError("R3 source IDs are missing from the frozen Stream1 manifest")
    r3_manifest_path = output_dir / "r3_cuda_manifest.jsonl"
    r3_manifest_path.write_text(
        "\n".join(
            json.dumps(source_manifest_rows[task_id], ensure_ascii=False, sort_keys=True)
            for task_id in composition.r3_queue_task_ids
        )
        + "\n",
        encoding="utf-8",
    )
    r3_manifest_sha = __file_sha(r3_manifest_path)
    r3_stream1_dir = output_dir / "r3_cuda_stream1"
    r3_stream1_dir.mkdir(parents=True, exist_ok=True)
    source_rows, source_files = _load_and_select_r3_stream1_rows(
        r3_stream1_source_dir,
        set(composition.r3_queue_task_ids),
    )
    packaged_files: dict[str, dict[str, int | str]] = {}
    for file_name in STREAM1_FILES.values():
        rows = source_rows[file_name]
        packaged_path = r3_stream1_dir / file_name
        content = "\n".join(json.dumps(row, ensure_ascii=False, sort_keys=True) for row in rows)
        if content:
            content += "\n"
        packaged_path.write_text(content, encoding="utf-8")
        packaged_files[file_name] = {
            "count": len(rows),
            "sha256": __file_sha(packaged_path),
        }
    # Bind the packet to the evaluator's actual strict loader before writing the contract.
    packaged_corpus = load_stream1_task_corpus(r3_stream1_dir, set(composition.r3_queue_task_ids))
    assert set(packaged_corpus) == set(composition.r3_queue_task_ids)
    r3_contract_path = output_dir / "r3_cuda_contract.json"
    r3_contract_path.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "source_task_ids": composition.r3_queue_task_ids,
                "source_task_count": 35,
                "source_t2_sidecar_sha256": composition.t2_sidecar_sha,
                "r3_manifest_sha256": r3_manifest_sha,
                "evaluator": {
                    "entrypoint": "phase6/free_rollout_eval.py",
                    "stream1_dir": "r3_cuda_stream1",
                    "manifest": "r3_cuda_manifest.jsonl",
                    "fixed_cli_args": {
                        "--rollouts-per-task": 16,
                        "--max-turns": 15,
                        "--agent-temperature": R3_SAMPLING_PARAMS["agent_temperature"],
                        "--agent-top-p": R3_SAMPLING_PARAMS["agent_top_p"],
                        "--agent-max-tokens": R3_SAMPLING_PARAMS["agent_max_tokens"],
                        "--simulator-temperature": R3_SAMPLING_PARAMS["simulator_temperature"],
                        "--simulator-top-p": R3_SAMPLING_PARAMS["simulator_top_p"],
                        "--simulator-max-tokens": R3_SAMPLING_PARAMS["simulator_max_tokens"],
                        "--pass-criterion": "strict_success",
                        "--probe-checkpoint": R3_PROBE_CHECKPOINT,
                    },
                    "expected_output_sidecar": "learnability_sidecar.jsonl",
                    "external_machine_inputs": [
                        "--out-dir",
                        "--agent-model",
                        "--agent-lora-path",
                        "--agent-tokenizer",
                        "--simulator-model",
                        "--simulator-lora-path",
                        "--simulator-tokenizer",
                    ],
                },
                "sidecar_pass_criterion": R3_PASS_CRITERION,
                "sampling_params": R3_SAMPLING_PARAMS,
                "k": 16,
                "total_rollouts": 560,
                "ingestion": "Pass --r3-sidecar only after exact source-ID and contract validation.",
                "source_stream1": {
                    "logical_path": str(r3_stream1_source_dir),
                    "files": source_files,
                },
                "packaged_stream1": {
                    "logical_path": "r3_cuda_stream1",
                    "files": packaged_files,
                },
            },
            indent=2,
            ensure_ascii=False,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    r3_contract_sha = __file_sha(r3_contract_path)

    # 9. Composition report (SHA-bearing).
    report_path = output_dir / "learnability_v2_composition_report.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    report_sha = __file_sha(report_path)

    # 8. Global stratified weights used within each training bucket.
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
        "diagnostic_queue.jsonl": diagnostic_sha,
        "raw_s0_evidence.jsonl": raw_s0_sha,
        "r3_cuda_manifest.jsonl": r3_manifest_sha,
        "r3_cuda_contract.json": r3_contract_sha,
        **{
            f"r3_cuda_stream1/{file_name}": str(info["sha256"])
            for file_name, info in packaged_files.items()
        },
        **({"r3_overlay_sidecar.jsonl": r3_overlay_sha} if r3_overlay_sha is not None else {}),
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
            f"- **Diagnostic queue:** {report['task_lists']['diagnostic_queue_count']} tasks",
            f"- **Raw s=0 evidence:** {report['task_lists']['raw_s0_evidence_count']} tasks",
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
            f"| Diagnostic queue | `{diagnostic_path}` | `{diagnostic_sha[:12]}...` |",
            f"| Raw s=0 evidence | `{raw_s0_path}` | `{raw_s0_sha[:12]}...` |",
            f"| R3 CUDA manifest | `{r3_manifest_path}` | `{r3_manifest_sha[:12]}...` |",
            f"| R3 CUDA contract | `{r3_contract_path}` | `{r3_contract_sha[:12]}...` |",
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
        f"Curriculum: {report['task_lists']['curriculum_count']}, "
        f"Diagnostic: {report['task_lists']['diagnostic_queue_count']}"
    )
    print(f"[v2] Pass-rate entries: {report['pass_rate_metadata']['total_count']}")
    print(f"[v2] No B1 result used: {report['no_b1_result_used']}")

    return 0


def __file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_and_select_r3_stream1_rows(
    source_dir: Path,
    required_task_ids: set[str],
) -> tuple[dict[str, list[dict[str, object]]], dict[str, dict[str, str]]]:
    """Read all frozen Stream1 files and select exactly the R3 source task rows."""
    selected: dict[str, list[dict[str, object]]] = {
        file_name: [] for file_name in STREAM1_FILES.values()
    }
    source_files: dict[str, dict[str, str]] = {}
    seen: set[str] = set()
    for file_name in STREAM1_FILES.values():
        path = source_dir / file_name
        if not path.is_file():
            raise RuntimeError(f"R3 source corpus is missing required file: {path}")
        source_files[file_name] = {
            "logical_path": str(path),
            "sha256": __file_sha(path),
        }
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line:
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"R3 source corpus {path} line {line_no}: invalid JSON") from exc
            if not isinstance(raw, dict):
                raise RuntimeError(f"R3 source corpus {path} line {line_no}: row must be an object")
            task = raw.get("task") if isinstance(raw.get("task"), dict) else raw
            task_id = task.get("task_id") if isinstance(task, dict) else None
            if not isinstance(task_id, str) or not task_id:
                raise RuntimeError(f"R3 source corpus {path} line {line_no}: missing task_id")
            if task_id in seen:
                raise RuntimeError(f"R3 source corpus has duplicate task_id={task_id!r}")
            seen.add(task_id)
            if task_id in required_task_ids:
                selected[file_name].append(raw)
    selected_ids = {
        row["task"]["task_id"] if isinstance(row.get("task"), dict) else row["task_id"]
        for rows in selected.values()
        for row in rows
    }
    if selected_ids != required_task_ids:
        missing = sorted(required_task_ids - selected_ids)
        extra = sorted(selected_ids - required_task_ids)
        raise RuntimeError(
            f"R3 source corpus does not exactly cover the raw queue; missing={missing}, extra={extra}"
        )
    return selected, source_files


if __name__ == "__main__":
    sys.exit(main())
