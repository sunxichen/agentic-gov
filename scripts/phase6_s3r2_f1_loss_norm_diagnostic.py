#!/usr/bin/env python3
"""Offline F1 diagnostic for T4-R step-14 grad-guard skips (no CUDA).

Reads checked-in T4-R evidence only. Does not mutate historical run dirs.
Prints corrected normalization facts and the Option A policy-only floor table.

Documented invocation (plain python3, no venv required for imports)::

    python3 scripts/phase6_s3r2_f1_loss_norm_diagnostic.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from _phase6_script_path import ensure_repo_import_paths

ensure_repo_import_paths(__file__)

from phase6.art.loss_norm_floor import (  # noqa: E402
    DEFAULT_LOSS_NORM_N,
    N_NORM_RATIONALE,
    diagnose_skip_batch_scales,
)


def _walk_skips(obj: object) -> list[dict]:
    found: list[dict] = []
    if isinstance(obj, dict):
        if obj.get("event") == "phase6_grad_guard_skip":
            found.append(obj)
        for value in obj.values():
            found.extend(_walk_skips(value))
    elif isinstance(obj, list):
        for value in obj:
            found.extend(_walk_skips(value))
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("phase6/runs/s3_control/cuda-t4r-b1r/evidence/b1r_report.json"),
        help="T4-R b1r_report.json (read-only)",
    )
    parser.add_argument(
        "--history",
        type=Path,
        default=Path(
            "phase6/runs/s3_control/cuda-t4r-b1r/evidence/.art/"
            "agentic-gov-phase6-grpo/models/"
            "agent-grpo-s3r_t4r_b1r_20260716_184720/history.jsonl"
        ),
        help="T4-R history.jsonl (read-only)",
    )
    parser.add_argument(
        "--n-norm",
        type=float,
        default=DEFAULT_LOSS_NORM_N,
        help="Policy-only floor N_norm to evaluate (F1-V candidate, not proven P50)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional JSON report path",
    )
    args = parser.parse_args()

    report = json.loads(args.report.read_text(encoding="utf-8"))
    skips = _walk_skips(report)
    assistant = [float(s["batch_metadata"]["assistant_tokens"]) for s in skips]
    grads = [float(s["grad_norm"]) for s in skips]
    seq_lens = [float(s["batch_metadata"]["seq_len"]) for s in skips]
    batch_sizes = [float(s["batch_metadata"]["batch_size"]) for s in skips]
    group_counts = [float(s["batch_metadata"]["group_count"]) for s in skips]

    history_rows: list[dict] = []
    if args.history.exists():
        history_rows = [
            json.loads(line)
            for line in args.history.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    completion_means = [
        float(row["train/completion_tokens"])
        for row in history_rows
        if "train/completion_tokens" in row
    ]

    scale_rows = diagnose_skip_batch_scales(assistant, n_norm=args.n_norm)
    projected = []
    for skip, scale_row in zip(skips, scale_rows, strict=True):
        factor = float(scale_row["policy_loss_scale_factor"])
        g = float(skip["grad_norm"])
        projected.append(
            {
                "assistant_tokens": scale_row["assistant_tokens"],
                "observed_grad_norm": g,
                "policy_loss_scale_factor": factor,
                "entropy_scale_factor": 1.0,
                "projected_grad_norm_if_policy_loss_linear": g * factor,
                "threshold": float(skip.get("threshold", 2.0)),
            }
        )

    payload = {
        "ticket": "S3-R2-F1",
        "evidence": {
            "report": str(args.report),
            "history": str(args.history),
            "n_skips": len(skips),
        },
        "corrected_facts": {
            "seq_len_is_pad_width": True,
            "observed_seq_lens": seq_lens,
            "observed_batch_sizes": batch_sizes,
            "observed_group_counts": group_counts,
            "policy_loss_floor_only": True,
            "entropy_and_kl_stock_denominator": True,
            "grad_guard_unchanged": True,
            "healthy_completion_token_means": completion_means,
            "skip_assistant_tokens": assistant,
            "note": (
                "Healthy T4-R steps already have completion_tokens≈170–200, "
                "overlapping skip assistant_tokens. Length alone does not "
                "separate skips; policy-only floor applies N/max(N,N_norm) "
                "to policy loss. Entropy telemetry is not rescaled."
            ),
        },
        "n_norm": args.n_norm,
        "n_norm_rationale": N_NORM_RATIONALE,
        "scale_table": scale_rows,
        "projected_grad_norms": projected,
        "env_flags": {
            "PHASE6_LOSS_NORM_FLOOR": "1 to enable (default off)",
            "PHASE6_LOSS_NORM_N": str(args.n_norm),
        },
        "cuda_acceptance": (
            "F1-V owns whether adv-family pre-clip grad_norm falls under guard; "
            "Dev does not claim 512 proves the 16.4 outlier is fixed."
        ),
    }

    print("=== S3-R2 F1 offline loss-norm diagnostic ===")
    print(f"skips: {len(skips)}")
    print(f"assistant_tokens: {sorted(assistant)}")
    print(f"grad_norms: {sorted(grads)}")
    print(f"seq_lens (pad width): {sorted(set(seq_lens))}")
    print(f"batch_size/group_count unique: {set(batch_sizes)} / {set(group_counts)}")
    if completion_means:
        print(
            "history completion_tokens mean range: "
            f"{min(completion_means):.1f} .. {max(completion_means):.1f}"
        )
    print(f"\nN_norm={args.n_norm} (F1-V candidate, not observed P50) policy scale:")
    for row in projected:
        print(
            f"  N={row['assistant_tokens']:.0f} grad={row['observed_grad_norm']:.3f} "
            f"×{row['policy_loss_scale_factor']:.3f} -> "
            f"{row['projected_grad_norm_if_policy_loss_linear']:.3f} "
            f"(threshold {row['threshold']}; entropy_scale=1.0)"
        )
    print(f"\n{N_NORM_RATIONALE}")
    print(
        "\nFacts: seq_len is pad width; policy floor only; entropy/KL/guard stock; "
        "singleton weight mean-norm + mean reduction is the true path."
    )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
