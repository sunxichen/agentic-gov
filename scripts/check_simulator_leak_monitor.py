"""Validate the Phase 6 simulator leak-rate monitor against Phase 4 artifacts.

Phase 6 is not built yet, so this script feeds the monitor the 580 trajectories
already produced by the Phase 4 rollout eval. It proves the wiring works and
lets us fix the warn threshold before hooking the monitor into a live GRPO loop.

Usage:
    PYTHONPATH=src:. python scripts/check_simulator_leak_monitor.py \
        --trajectories phase4/eval_result/simulator_sft/checkpoint-2070/trajectories.jsonl \
        --tasks phase2/releases/phase2_v1.0-rc4/stream4_rpcr_eval/tasks.jsonl \
        --threshold 0.05
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from agentic_gov.runtime.simulator_leak_monitor import monitor_rollout_leaks


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trajectories",
        default="phase4/eval_result/simulator_sft/checkpoint-2070/trajectories.jsonl",
    )
    parser.add_argument(
        "--tasks",
        default="phase2/releases/phase2_v1.0-rc4/stream4_rpcr_eval/tasks.jsonl",
    )
    parser.add_argument("--threshold", type=float, default=0.05)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    trajectories = _read_jsonl(Path(args.trajectories))
    tasks = _read_jsonl(Path(args.tasks))

    # Align tasks to trajectories by task_id (trajectories carry task_id).
    tasks_by_id = {str(t.get("task_id")): t for t in tasks}
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    missing = 0
    for traj in trajectories:
        task = tasks_by_id.get(str(traj.get("task_id")))
        if task is None:
            missing += 1
            continue
        pairs.append((traj, task))

    report = monitor_rollout_leaks(pairs, warn_threshold=args.threshold)

    print(f"paired={len(pairs)} missing_task={missing}")
    print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))

    if args.out:
        Path(args.out).write_text(
            json.dumps(report.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
