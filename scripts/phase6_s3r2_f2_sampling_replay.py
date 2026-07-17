#!/usr/bin/env python3
"""Offline 15-step F2 sampling-surface replay (no CUDA, frozen route only).

Documented invocation (plain python3, no venv required for imports)::

    python3 scripts/phase6_s3r2_f2_sampling_replay.py

Exit codes:
  0 — Amendment A3 gradient-surface gates pass (non-canary AP<8%, AF<2%)
  2 — gradient-surface or structural D6 derivation gates fail
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from _phase6_script_path import ensure_repo_import_paths

ensure_repo_import_paths(__file__)

from phase6.art.learnability_pool_v2 import (  # noqa: E402
    load_v2_route,
    replay_f2_sampling_surface,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--route",
        type=Path,
        default=Path("phase6/artifacts/learnability_v2/learnability_v2_route.jsonl"),
    )
    parser.add_argument("--steps", type=int, default=15)
    parser.add_argument("--seed", type=int, default=20260609)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    route = load_v2_route(args.route)
    report = replay_f2_sampling_surface(route, train_steps=args.steps, seed=args.seed)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    # Amendment A3: accepted tracks gradient-surface gates only.
    return 0 if report["accepted"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
