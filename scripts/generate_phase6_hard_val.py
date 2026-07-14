#!/usr/bin/env python3
"""Phase 6 T6 — generate and freeze the hard-val slice (150–200 tasks).

Uses the same accepted T5 generator/configuration family but with an
independent family namespace (``fam_hard_val_v1_``) and a distinct
deterministic seed (``20260711``) so family IDs are provably disjoint from:

  * T5 hard train candidates (``phase6/data/hard_instances_v1``)
  * old ``val`` and ``eval_holdout`` (Stream① splits)

The script loads all three reserved-family sets, passes them to the generator,
and writes a family-disjoint proof alongside the standard batch artifacts.

Never prints or commits secrets.  Loads ``.env`` via key=value only into
os.environ when keys are missing.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Default paths (repository-relative, never machine-absolute).
DEFAULT_OUTPUT_DIR = REPO_ROOT / "phase6" / "data" / "hard_val_v1"
DEFAULT_HARD_TRAIN_MANIFEST = (
    REPO_ROOT / "phase6" / "data" / "hard_instances_v1" / "generation_manifest.jsonl"
)


def _load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        if key and key not in os.environ:
            os.environ[key] = value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )
    parser.add_argument(
        "--hard-train-manifest",
        type=Path,
        default=DEFAULT_HARD_TRAIN_MANIFEST,
        help="T5 hard-train generation manifest for family exclusion.",
    )
    parser.add_argument("--seed", type=int, default=20260711)
    parser.add_argument("--target-count", type=int, default=180)
    parser.add_argument("--primary-model", default="deepseek-v4-flash")
    parser.add_argument("--escalate-model", default="deepseek-v4-pro")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=None,
        help=(
            "Stream1 dataset root for val/eval_holdout family exclusion. "
            "Falls back to AGENTIC_GOV_STREAM1_ROOT, then "
            "phase3/datasets/stream1_v1.0 under the repo root."
        ),
    )
    parser.add_argument(
        "--opening-mode",
        default="llm_required",
        choices=["llm_required", "offline_test", "llm_then_offline_metered"],
    )
    parser.add_argument(
        "--no-pro-retry",
        action="store_true",
        help="Disable deepseek-v4-pro retries for weak openings",
    )
    parser.add_argument(
        "--revalidate",
        action="store_true",
        help="Re-execute golden chains on the accepted batch before write",
    )
    parser.add_argument(
        "--allow-fallback",
        action="store_true",
        help=(
            "Allow offline fallback openings in accepted rows. "
            "By default the script fails if any accepted row has "
            "fallback_used=true or offline_fallback quality flag."
        ),
    )
    args = parser.parse_args(argv)

    _load_dotenv(REPO_ROOT / ".env")
    os.environ.setdefault("AGENTIC_GOV_OPENING_MODE", args.opening_mode)
    os.environ.setdefault("OPENAI_MODEL", args.primary_model)

    from agentic_gov.hard_instance_generator import (
        HARD_VAL_FAMILY_PREFIX,
        HARD_VAL_SPLIT,
        HARD_VAL_TASK_ID_PREFIX,
        generate_hard_instances,
        load_hard_train_families,
        load_reserved_families,
        resolve_stream1_dataset_root,
        revalidate_all,
        write_batch_artifacts,
    )

    # ------------------------------------------------------------------ reserved
    hard_train_families = load_hard_train_families(args.hard_train_manifest)
    dataset_root = resolve_stream1_dataset_root(
        args.dataset_root,
        repo_root=REPO_ROOT,
    )
    stream1_families: set[str] = set()
    if dataset_root is not None:
        stream1_families = load_reserved_families(dataset_root)
    reserved = hard_train_families | stream1_families

    print(
        json.dumps(
            {
                "event": "preflight",
                "hard_train_families": len(hard_train_families),
                "stream1_reserved_families": len(stream1_families),
                "total_reserved_families": len(reserved),
                "dataset_root": str(dataset_root) if dataset_root is not None else None,
                "family_prefix": HARD_VAL_FAMILY_PREFIX,
                "task_id_prefix": HARD_VAL_TASK_ID_PREFIX,
                "split": HARD_VAL_SPLIT,
                "opening_mode": os.environ.get("AGENTIC_GOV_OPENING_MODE"),
                "primary_model": args.primary_model,
                "escalate_model": args.escalate_model,
                "target_count": args.target_count,
                "seed": args.seed,
            },
            ensure_ascii=False,
        )
    )

    # ------------------------------------------------------------------ generate
    allow_pro = not args.no_pro_retry

    def _progress(done: int, total: int, rec: object) -> None:
        accepted = getattr(rec, "accepted", False)
        task_id = getattr(rec, "task_id", "?")
        dim = getattr(rec, "dimension", "?")
        status = "ok" if accepted else f"reject:{getattr(rec, 'reject_reason', '')[:80]}"
        if done == 1 or done % 10 == 0 or not accepted:
            print(
                json.dumps(
                    {
                        "event": "progress",
                        "done": done,
                        "total": total,
                        "task_id": task_id,
                        "dimension": dim,
                        "status": status,
                        "model": getattr(rec, "model", None),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )

    result = generate_hard_instances(
        target_count=args.target_count,
        seed=args.seed,
        primary_model=args.primary_model,
        escalate_model=args.escalate_model,
        allow_pro_retry=allow_pro,
        reserved_families=reserved,
        max_attempts_factor=3.0,
        progress_callback=_progress,
        family_prefix=HARD_VAL_FAMILY_PREFIX,
        task_id_prefix=HARD_VAL_TASK_ID_PREFIX,
        split=HARD_VAL_SPLIT,
    )

    if args.revalidate:
        revalidate_all(result.accepted)

    # ------------------------------------------------------------------ fallback gate
    # Hard-val accepted rows must use real LLM openings, not offline fallback.
    # Pro retry remains quality-gated only (triggered by weak Flash openings).
    if not args.allow_fallback:
        fallback_rows = [
            {
                "task_id": r.task_id,
                "fallback_used": r.fallback_used,
                "quality_flags": r.quality_flags,
            }
            for r in result.records
            if r.accepted and (r.fallback_used or "offline_fallback" in r.quality_flags)
        ]
        if fallback_rows:
            print(
                json.dumps(
                    {
                        "event": "fallback_gate_failed",
                        "fallback_row_count": len(fallback_rows),
                        "sample": fallback_rows[:5],
                        "action": "reject_batch",
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 4

    paths = write_batch_artifacts(
        result,
        args.output_dir,
        seed=args.seed,
        primary_model=args.primary_model,
        escalate_model=args.escalate_model,
        family_prefix=HARD_VAL_FAMILY_PREFIX,
        task_id_prefix=HARD_VAL_TASK_ID_PREFIX,
        split=HARD_VAL_SPLIT,
        tasks_filename="hard_val_tasks_v1.jsonl",
    )

    # ------------------------------------------------------------------ disjoint proof
    new_families = {
        str(task.metadata.family_id) for task in result.accepted if task.metadata.family_id
    }
    overlap_hard_train = sorted(new_families & hard_train_families)
    overlap_stream1 = sorted(new_families & stream1_families)
    proof = {
        "namespace": HARD_VAL_FAMILY_PREFIX,
        "seed": args.seed,
        "new_family_count": len(new_families),
        "reserved_sources": {
            "hard_train": {
                "manifest": str(args.hard_train_manifest.relative_to(REPO_ROOT))
                if args.hard_train_manifest.is_relative_to(REPO_ROOT)
                else str(args.hard_train_manifest),
                "family_count": len(hard_train_families),
                "overlap_count": len(overlap_hard_train),
                "overlap_sample": overlap_hard_train[:10],
            },
            "stream1_val_eval_holdout": {
                "dataset_root": (
                    str(dataset_root.relative_to(REPO_ROOT))
                    if dataset_root is not None and dataset_root.is_relative_to(REPO_ROOT)
                    else ("external" if dataset_root is not None else None)
                ),
                "family_count": len(stream1_families),
                "overlap_count": len(overlap_stream1),
                "overlap_sample": overlap_stream1[:10],
            },
        },
        "total_reserved": len(reserved),
        "total_overlap": len(overlap_hard_train) + len(overlap_stream1),
        "ok": not overlap_hard_train and not overlap_stream1,
    }
    proof_path = args.output_dir / "family_disjoint_proof.json"
    proof_path.write_text(
        json.dumps(proof, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    paths["family_disjoint_proof"] = proof_path

    print(
        json.dumps(
            {
                "event": "hard_val_done",
                "accepted": len(result.accepted),
                "attempted": len(result.records),
                "model_counts": dict(result.model_counts),
                "dimension_counts": dict(result.dimension_counts),
                "family_disjoint": result.family_disjoint,
                "disjoint_proof": proof,
                "paths": {k: str(v) for k, v in paths.items()},
            },
            ensure_ascii=False,
            indent=2,
        )
    )

    if len(result.accepted) < 150:
        print(
            json.dumps(
                {
                    "event": "below_target",
                    "accepted": len(result.accepted),
                    "min_required": 150,
                },
                ensure_ascii=False,
            )
        )
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
