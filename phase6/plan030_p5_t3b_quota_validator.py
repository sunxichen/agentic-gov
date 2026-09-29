"""Plan 030 P5-T3B quota validator (additive, CPU-only, fail-closed).

Validates a membership manifest against the frozen quota table
(``phase6/data/plan030_p5_t3b_quota_v1.json`` — the single source of truth,
never modified): every cell × level × split count must equal the quota table
exactly; totals must equal 1,800 / 300 / 1,000; reserve rows must be ≤ 100 and
must never carry a split membership. Any drift — including a reserve row that
leaked into a split or a level shift that still sums to the same cell total —
raises ``QuotaDriftError`` (fail-closed).

The validator is deliberately mutation-hostile: the unit tests mutate
membership rows (level swaps, reserve leaks, cell moves) and assert every
mutation is rejected.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from phase6.plan030_p5_t3b_opening import QuotaTable, load_quota

REPO_ROOT = Path(__file__).resolve().parents[1]
QUOTA_PATH = REPO_ROOT / "phase6/data/plan030_p5_t3b_quota_v1.json"
DEFAULT_MEMBERSHIP_PATH = (
    REPO_ROOT / "phase6/data/plan030_p5_t3b_opening_design_v1/membership.jsonl"
)

EXPECTED_SPLITS: tuple[str, ...] = ("train", "dev", "holdout")
RESERVE_MAX = 100
EXPECTED_TOTALS: dict[str, int] = {"train": 1800, "dev": 300, "holdout": 1000}


class QuotaDriftError(RuntimeError):
    """Fail-closed quota drift (any deviation from the frozen table)."""


def _jsonl_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise QuotaDriftError(f"membership manifest missing (fail-closed): {path}")
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            payload = json.loads(line)
            if not isinstance(payload, dict):
                raise QuotaDriftError(f"non-object membership row in {path}")
            rows.append(payload)
    if not rows:
        raise QuotaDriftError(f"membership manifest empty (fail-closed): {path}")
    return rows


def validate_membership(
    rows: Sequence[Mapping[str, Any]],
    quota: QuotaTable,
) -> dict[str, Any]:
    """Fail-closed quota validation of a membership manifest.

    Checks, in order:
      1. every row has cell / difficulty_level / split fields;
      2. cell keys and levels are within the quota table's domain;
      3. per (cell, split, level) counts equal the quota table exactly;
      4. split totals equal 1,800 / 300 / 1,000;
      5. reserve rows ≤ 100 and are flagged ``reserve_not_in_any_split``
         (a reserve row must never carry train/dev/holdout membership);
      6. every holdout row has ``may_enter_gradient: false``.
    """

    failures: list[str] = []
    counts: dict[tuple[str, str, str], int] = Counter()
    reserve_count = 0
    for row in rows:
        cell = str(row.get("cell", ""))
        split = str(row.get("split", ""))
        level = str(row.get("difficulty_level", ""))
        if not cell or not split or not level:
            failures.append(f"row missing cell/split/difficulty_level: {row.get('task_id')}")
            continue
        if cell not in quota.cells:
            failures.append(f"unknown cell {cell!r}")
            continue
        if level not in {"L1", "L2", "L3"}:
            failures.append(f"unknown difficulty level {level!r}")
            continue
        if split == "reserve":
            reserve_count += 1
            if row.get("reserve_not_in_any_split") is not True:
                failures.append(
                    f"reserve row {row.get('task_id')} lacks reserve_not_in_any_split=true"
                )
            if row.get("may_enter_gradient") is True:
                failures.append(f"reserve row {row.get('task_id')} must not enter gradient")
            continue
        if split not in EXPECTED_SPLITS:
            failures.append(f"unknown split {split!r}")
            continue
        if split == "holdout" and row.get("may_enter_gradient") is True:
            failures.append(f"holdout row {row.get('task_id')} must not enter gradient")
        counts[(cell, split, level)] += 1

    for cell_key in sorted(quota.cells):
        for split in EXPECTED_SPLITS:
            expected = quota.cell_level_quota(cell_key, split)
            for index, level in enumerate(("L1", "L2", "L3")):
                actual = counts[(cell_key, split, level)]
                if actual != expected[index]:
                    failures.append(
                        f"{cell_key}/{split}/{level}: {actual} != expected {expected[index]}"
                    )

    actual_totals = {
        split: sum(
            counts[(cell_key, split, level)]
            for cell_key in quota.cells
            for level in ("L1", "L2", "L3")
        )
        for split in EXPECTED_SPLITS
    }
    for split, expected in EXPECTED_TOTALS.items():
        if actual_totals[split] != expected:
            failures.append(f"split total {split}: {actual_totals[split]} != {expected}")

    if reserve_count > RESERVE_MAX:
        failures.append(f"reserve count {reserve_count} > {RESERVE_MAX}")

    if failures:
        raise QuotaDriftError("quota drift (fail-closed): " + "; ".join(sorted(failures)))

    return {
        "status": "PASS",
        "membership_rows": len(rows),
        "totals": actual_totals,
        "reserve_count": reserve_count,
        "cells": len(quota.cells),
        "quota_version": quota.quota_version,
        "note": "composition matches plan030_p5_t3b_quota_v1.json exactly; reserve isolated",
    }


def validate_membership_file(
    membership_path: Path = DEFAULT_MEMBERSHIP_PATH,
    quota_path: Path = QUOTA_PATH,
) -> dict[str, Any]:
    """File-level entry: validate the persisted membership manifest."""

    rows = _jsonl_rows(membership_path)
    quota = load_quota(quota_path)
    return validate_membership(rows, quota)


__all__ = [
    "DEFAULT_MEMBERSHIP_PATH",
    "EXPECTED_SPLITS",
    "EXPECTED_TOTALS",
    "QUOTA_PATH",
    "QuotaDriftError",
    "validate_membership",
    "validate_membership_file",
]
