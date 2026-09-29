"""CPU-only core inventory for the next Reward-v3 K=8 probe.

The inventory is intentionally narrow: it reports raw expected-terminal-action
counts on the authenticated SR4 core candidate surface and refuses to infer
Reward-v3 eligibility from historical ``strict_success`` probes.  It neither
runs a probe nor admits a task to training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from phase6.s4r2_sr4_sampler_v3 import (
    HARD_V2,
    HISTORICAL_T2,
    HISTORICAL_T7,
    SampleRecord,
    authenticate_lineage,
    load_sr4_pool,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "phase6/artifacts/s4r2_sr5_core_inventory_dev_evidence"

SOURCE_LABELS = {
    HARD_V2: "hard_train_v2",
    HISTORICAL_T2: "historical_t2",
    HISTORICAL_T7: "historical_t7_hard",
}


class CoreInventoryError(ValueError):
    """Raised when the authenticated core surface cannot be inventoried."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _action_counts(records: Sequence[SampleRecord]) -> dict[str, int]:
    return dict(sorted(Counter(row.expected_terminal_action for row in records).items()))


def _legacy_probe_counts(records: Sequence[SampleRecord]) -> dict[str, int]:
    """Expose legacy counts as raw facts only, never as Reward-v3 eligibility."""

    return dict(sorted(Counter(f"{row.success_count}/{row.k}" for row in records).items()))


def _is_core_candidate(record: SampleRecord) -> bool:
    """Keep only direct-RL rows; routing is not a Reward-v3 admission claim."""

    return record.route_bucket == "direct_rl"


def build_core_inventory() -> dict[str, Any]:
    """Return authenticated raw counts and fail-closed Reward-v3 readiness facts."""

    records = load_sr4_pool()
    lineage = authenticate_lineage()
    grouped = {
        source: [record for record in records if record.source == source]
        for source in SOURCE_LABELS
    }
    if any(not rows for rows in grouped.values()):
        missing = [SOURCE_LABELS[source] for source, rows in grouped.items() if not rows]
        raise CoreInventoryError(f"authenticated core inventory lacks sources: {missing}")

    by_source: dict[str, Any] = {}
    total_core_candidates = 0
    for source, rows in grouped.items():
        core = [row for row in rows if _is_core_candidate(row)]
        if not core:
            raise CoreInventoryError(f"source has no direct-RL core candidates: {SOURCE_LABELS[source]}")
        total_core_candidates += len(core)
        by_source[SOURCE_LABELS[source]] = {
            "raw_candidate_surface_count": len(rows),
            "raw_action_counts": _action_counts(rows),
            "raw_legacy_probe_success_counts": _legacy_probe_counts(rows),
            "route_bucket_counts": dict(sorted(Counter(row.route_bucket for row in rows).items())),
            "core_candidate_count": len(core),
            "core_candidate_raw_action_counts": _action_counts(core),
            "reward_v3_2_to_6_eligibility": {
                "status": "UNKNOWN",
                "unknown_candidate_count": len(core),
                "reason": (
                    "No persisted Reward-v3 terminal-gated K=8 outcome provenance is bound "
                    "to this historical core surface; legacy success_count/k facts are not reused."
                ),
            },
        }

    return {
        "schema_version": 1,
        "status": "CPU_ONLY_CORE_INVENTORY_PENDING_REWARD_V3_K8",
        "scope": (
            "Authenticated SR4 core candidate surface only; raw action counts are not "
            "Reward-v3 eligibility or training admission."
        ),
        "inputs": {
            **lineage,
            "classification_k16_overlay/direct_rl_manifest.jsonl": _sha256(
                REPO_ROOT
                / "phase6/artifacts/s4r2_sr3_cuda_evidence/"
                "s4r2_sr3_k16_s1_recheck_20260720_101442/"
                "classification_k16_overlay/direct_rl_manifest.jsonl"
            ),
        },
        "sources": by_source,
        "reward_v3_readiness": {
            "candidate_core_count": total_core_candidates,
            "gradient_eligible_2_to_6_count": 0,
            "monitoring_only_7_to_8_count": 0,
            "non_gradient_0_to_1_count": 0,
            "unknown_count": total_core_candidates,
            "status": "UNKNOWN_FAIL_CLOSED",
            "requirement": (
                "Each candidate requires persisted Reward-v3 terminal-gated K=8 outcomes "
                "before 2–6/8, 7–8/8, or 0–1/8 classification."
            ),
            "legacy_success_count_is_not_reward_v3_provenance": True,
        },
        "next_action": (
            "Prepare a hash-bound, CPU-only Reward-v3 K=8 core probe preflight for these "
            "UNKNOWN candidates; do not admit, relabel, or train them."
        ),
        "authorization_boundary": {
            "cuda": False,
            "provider_calls": False,
            "probe_executed": False,
            "training": False,
            "final_holdout_accessed": False,
        },
    }


def write_core_inventory(output_dir: Path) -> dict[str, str]:
    """Write one new canonical evidence artifact without modifying source evidence."""

    if output_dir.exists():
        raise CoreInventoryError(f"refusing to overwrite evidence destination: {output_dir}")
    output_dir.mkdir(parents=True)
    path = output_dir / "core_inventory.json"
    payload = json.dumps(build_core_inventory(), indent=2, sort_keys=True) + "\n"
    path.write_text(payload, encoding="utf-8")
    return {path.name: _sha256(path)}


def cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build CPU-only Reward-v3 core inventory")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)
    print(json.dumps(write_core_inventory(args.output_dir), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
