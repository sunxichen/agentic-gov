#!/usr/bin/env python3
"""Phase 6 T5 — generate verified hard RL task definitions.

Quality process (packet):
  1. Small Flash sample quality gate
  2. Escalate weak/rejected openings to Pro only if needed
  3. Full batch generate + acceptance checks

Never prints or commits secrets. Loads ``.env`` via key=value only into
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
        default=REPO_ROOT / "phase6" / "data" / "hard_instances_v1",
    )
    parser.add_argument("--seed", type=int, default=20260709)
    parser.add_argument("--target-count", type=int, default=400)
    parser.add_argument("--sample-count", type=int, default=24, help="Flash quality sample size")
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
        "--sample-only",
        action="store_true",
        help="Run only the Flash quality sample gate and exit",
    )
    parser.add_argument(
        "--skip-sample-gate",
        action="store_true",
        help="Skip the small sample gate and generate the full batch",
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
    args = parser.parse_args(argv)

    _load_dotenv(REPO_ROOT / ".env")
    os.environ.setdefault("AGENTIC_GOV_OPENING_MODE", args.opening_mode)
    os.environ.setdefault("OPENAI_MODEL", args.primary_model)

    from agentic_gov.hard_instance_generator import (
        DEFAULT_DIMENSION_QUOTAS,
        generate_hard_instances,
        load_reserved_families,
        resolve_stream1_dataset_root,
        revalidate_all,
        write_batch_artifacts,
    )

    dataset_root = resolve_stream1_dataset_root(
        args.dataset_root,
        repo_root=REPO_ROOT,
    )
    reserved: set[str] = set()
    if dataset_root is not None:
        reserved = load_reserved_families(dataset_root)
    print(
        json.dumps(
            {
                "event": "preflight",
                "dataset_root": str(dataset_root) if dataset_root is not None else None,
                "reserved_families": len(reserved),
                "family_exclusion_enabled": dataset_root is not None,
                "opening_mode": os.environ.get("AGENTIC_GOV_OPENING_MODE"),
                "primary_model": args.primary_model,
                "escalate_model": args.escalate_model,
                "target_count": args.target_count,
            },
            ensure_ascii=False,
        )
    )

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

    allow_pro = not args.no_pro_retry

    # ------------------------------------------------------------------ sample
    if not args.skip_sample_gate:
        # Even distribution across dimensions for the sample.
        sample_quotas = {
            dim: max(1, args.sample_count // len(DEFAULT_DIMENSION_QUOTAS))
            for dim in DEFAULT_DIMENSION_QUOTAS
        }
        # Top up to sample_count.
        while sum(sample_quotas.values()) < args.sample_count:
            for dim in sample_quotas:
                if sum(sample_quotas.values()) >= args.sample_count:
                    break
                sample_quotas[dim] += 1

        print(
            json.dumps({"event": "sample_gate_start", "quotas": sample_quotas}, ensure_ascii=False)
        )
        sample = generate_hard_instances(
            target_count=args.sample_count,
            seed=args.seed,
            primary_model=args.primary_model,
            escalate_model=args.escalate_model,
            allow_pro_retry=allow_pro,
            reserved_families=reserved,
            dimension_quotas=sample_quotas,
            max_attempts_factor=3.0,
            progress_callback=_progress,
        )
        sample_dir = args.output_dir / "sample_gate"
        write_batch_artifacts(
            sample,
            sample_dir,
            seed=args.seed,
            primary_model=args.primary_model,
            escalate_model=args.escalate_model,
        )
        accept_rate = sample.quality_report["accepted"] / max(sample.quality_report["attempted"], 1)
        fallback_rate = sample.quality_report["fallback_used_accepted"] / max(
            sample.quality_report["accepted"], 1
        )
        gate = {
            "event": "sample_gate_result",
            "accepted": sample.quality_report["accepted"],
            "attempted": sample.quality_report["attempted"],
            "accept_rate": round(accept_rate, 3),
            "fallback_rate": round(fallback_rate, 3),
            "model_counts": sample.quality_report["model_counts"],
            "quality_flag_histogram": sample.quality_report["quality_flag_histogram"],
            "reject_counts": sample.quality_report["reject_counts"],
            "pass": accept_rate >= 0.5
            and sample.quality_report["accepted"] >= max(8, args.sample_count // 3),
        }
        print(json.dumps(gate, ensure_ascii=False, indent=2))
        if not gate["pass"]:
            print(
                json.dumps(
                    {
                        "event": "sample_gate_failed",
                        "action": "continue_with_pro_retry_enabled"
                        if allow_pro
                        else "abort_suggested",
                    },
                    ensure_ascii=False,
                )
            )
            # Packet: escalate weak rows to Pro. Keep going if Pro retry is enabled.
            if not allow_pro and args.sample_only:
                return 2
        if args.sample_only:
            return 0 if gate["pass"] else 2

    # ------------------------------------------------------------------ full batch
    print(
        json.dumps({"event": "full_batch_start", "target": args.target_count}, ensure_ascii=False)
    )
    # Prefer full DEFAULT quotas scaled to target.
    result = generate_hard_instances(
        target_count=args.target_count,
        seed=args.seed + 1,  # distinct from sample indices
        primary_model=args.primary_model,
        escalate_model=args.escalate_model,
        allow_pro_retry=allow_pro,
        reserved_families=reserved,
        max_attempts_factor=2.5,
        progress_callback=_progress,
    )
    if args.revalidate:
        revalidate_all(result.accepted)

    paths = write_batch_artifacts(
        result,
        args.output_dir,
        seed=args.seed + 1,
        primary_model=args.primary_model,
        escalate_model=args.escalate_model,
    )
    print(
        json.dumps(
            {
                "event": "full_batch_done",
                "accepted": len(result.accepted),
                "attempted": len(result.records),
                "model_counts": dict(result.model_counts),
                "dimension_counts": dict(result.dimension_counts),
                "family_disjoint": result.family_disjoint,
                "paths": {k: str(v) for k, v in paths.items()},
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    if len(result.accepted) < 300:
        print(
            json.dumps(
                {
                    "event": "below_target",
                    "accepted": len(result.accepted),
                    "min_required": 300,
                },
                ensure_ascii=False,
            )
        )
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
