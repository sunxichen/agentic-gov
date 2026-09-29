"""P5_T3B_W11_PURFIX realization driver.

Runs the 70 pur×Esc L1 mains (train 45 + dev 8 + holdout 17) through the
live realization runner with the real provider, gated by the D receipt
(owner-approved 2026-08-11). Mirrors the D-bulk invocation pattern
(``run_realization`` with ``plan_ids``, ``mode=llm_required``,
``reserve_fallback=True``, per-run ledger + resume).

Usage:
    python scripts/p5_t3b_w11_purfix_realize.py [--offline] [--resume]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for p in (REPO, REPO / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def load_dotenv(path: Path) -> None:
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true", help="offline sanity run (0 provider)")
    parser.add_argument("--resume", action="store_true", help="resume an existing run")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    import phase6.plan030_p5_t3b_live as live

    plans_path = REPO / "phase6/data/plan030_p5_t3b_opening_design_v1/plans.jsonl"
    receipt_path = (
        REPO
        / "phase6/artifacts/plan030_p5_t3b_live_d_evidence/owner_d_provider_authorization_receipt.json"
    )
    run_dir = args.out or (
        REPO / "phase6/artifacts/plan030_p5_t3b_live_d_evidence/runs/stage_w11_purfix"
    )

    rows = live.load_plan_rows(plans_path)
    mains = [
        r
        for r in rows
        if r.plan.cell_key == "withdrawal_for_purchase×Escalate"
        and r.plan.level == "L1"
        and r.plan.split != "reserve"
    ]
    order = {"train": 0, "dev": 1, "holdout": 2}
    mains.sort(key=lambda r: (order[r.plan.split], r.plan.plan_id))
    plan_ids = [r.plan.plan_id for r in mains]
    print(f"pur×Esc L1 mains: {len(plan_ids)} "
          f"(train {sum(1 for r in mains if r.plan.split=='train')} / "
          f"dev {sum(1 for r in mains if r.plan.split=='dev')} / "
          f"holdout {sum(1 for r in mains if r.plan.split=='holdout')})")

    if args.offline:
        references = {r.plan.plan_id: r.opening_text for r in rows}
        provider: live.RealizationProvider = live.OfflineRealizer(references)
        mode, source = "offline_test", "offline"
    else:
        load_dotenv(REPO / ".env")
        provider = live.LlmRealizationProvider()
        mode, source = "llm_required", "llm"

    summary = live.run_realization(
        plans_path=plans_path,
        run_dir=run_dir,
        provider=provider,
        mode=mode,
        source=source,
        plan_ids=plan_ids,
        resume=args.resume,
        reserve_fallback=True,
        receipt_path=receipt_path if not args.offline else None,
        provider_call_budget=None if args.offline else 2_239,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=1, sort_keys=True)[:4000])
    print(
        f"W11_REALIZE_{'DRY' if args.offline else 'LIVE'}_DONE "
        f"run={summary['run_id']} attempted={summary['stats']['plans_attempted']} "
        f"accepted={summary['stats']['plans_accepted']} calls={summary['total_calls']} "
        f"provider_calls={summary['provider_calls']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
