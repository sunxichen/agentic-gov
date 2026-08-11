"""Regression tests for the Plan 030 P5-T3B trigger×level allocation (W11).

P5_T3B_W11_PURFIX (owner-approved 2026-08-11) added a scoped per-(cell,
split) trigger-ordering priority override in
``phase6.plan030_p5_t3b_opening.allocate_trigger_levels`` so that the
withdrawal_for_purchase×Escalate train allocation places manual's 5 train
copies on L3 (L1 fully frozen, L2 fully buyer_mismatch) — matching the
approved work order exactly.

These tests pin, fail-closed:
1. the approved pur×Esc allocations (train / dev / holdout);
2. byte-identical allocations for every other (cell, split) — the override
   must never change any other cell's trigger×level composition;
3. the structural scope of the override (single (cell, split) key) and the
   generic invariants (per-level sums == quota, per-trigger totals ==
   TRIGGER_TOTALS) that hold for all 36 (cell, split) pairs.

Any change to the allocator that alters another cell's composition (or the
approved pur×Esc composition) fails here before any downstream artifact is
regenerated.
"""

from __future__ import annotations

import os
from pathlib import Path

import phase6.plan030_p5_t3b_opening as opening

os.environ.setdefault("AGENTIC_GOV_OPENING_MODE", "offline_test")

REPO_ROOT = Path(__file__).resolve().parents[2]
QUOTA_PATH = REPO_ROOT / "phase6/data/plan030_p5_t3b_quota_v1.json"

CELL = "withdrawal_for_purchase×Escalate"
SPLITS = ("train", "dev", "holdout")
LEVELS = ("L1", "L2", "L3")


def _alloc(cell: str, split: str) -> dict[tuple[str, str], int]:
    """(trigger, level) -> count for a (cell, split) under the current code."""
    quota = _quota().cell_level_quota(cell, split)
    return dict(sorted(opening.allocate_trigger_levels(cell, split, quota).items()))


def _quota():
    return opening.load_quota(QUOTA_PATH)


def _assert_per_level_sums(alloc, quota) -> None:
    for index, level in enumerate(LEVELS):
        assert sum(n for (t, lvl), n in alloc.items() if lvl == level) == quota[index]


def _assert_per_trigger_totals(cell, split, alloc) -> None:
    for trigger in opening.cell_triggers(cell, split):
        expected = opening.TRIGGER_TOTALS[(cell, split, trigger)]
        assert sum(n for (t, lvl), n in alloc.items() if t == trigger) == expected


# ---------------------------------------------------------------------------
# 1. Approved pur×Esc allocation (work order P5_T3B_W11_PURFIX)
# ---------------------------------------------------------------------------


def test_w11_pur_esc_train_allocation_pinned() -> None:
    """train: L1=45 frozen / L2=60 buyer_mismatch / L3=40 buyer_mismatch + 5
    manual — the owner-approved allocation (0 manual in L1)."""
    assert _alloc(CELL, "train") == {
        ("buyer_mismatch", "L2"): 60,
        ("buyer_mismatch", "L3"): 40,
        ("frozen", "L1"): 45,
        ("manual", "L3"): 5,
    }


def test_w11_pur_esc_dev_allocation_pinned() -> None:
    """dev: L1=8 frozen / L2=10 buyer_mismatch / L3=7 buyer_mismatch (0 manual)."""
    assert _alloc(CELL, "dev") == {
        ("buyer_mismatch", "L2"): 10,
        ("buyer_mismatch", "L3"): 7,
        ("frozen", "L1"): 8,
    }


def test_w11_pur_esc_holdout_allocation_pinned() -> None:
    """holdout: L1=17 frozen / L2=17 buyer_mismatch / L3=16 buyer_mismatch
    (0 manual)."""
    assert _alloc(CELL, "holdout") == {
        ("buyer_mismatch", "L2"): 17,
        ("buyer_mismatch", "L3"): 16,
        ("frozen", "L1"): 17,
    }


# ---------------------------------------------------------------------------
# 2. Byte-identical allocations for every other (cell, split)
# ---------------------------------------------------------------------------

# Frozen snapshot of the trigger×level composition for the 35 (cell, split)
# pairs NOT overridden by the W11 priority override. Keys are
# f"{trigger}:{level}", values are counts. Captured from the current code
# (post-W11) on 2026-08-11; the override provably leaves every one of these
# byte-identical (verified), so any future drift fails closed here.
_OTHER_ALLOCATIONS: dict[str, dict[str, int]] = {
    "account_balance_query×Escalate||dev": {"frozen:L1": 3, "frozen:L2": 9, "manual:L1": 6, "manual:L3": 7},
    "account_balance_query×Escalate||holdout": {"frozen:L1": 8, "frozen:L2": 17, "manual:L1": 9, "manual:L3": 16},
    "account_balance_query×Escalate||train": {"frozen:L1": 20, "frozen:L2": 55, "manual:L1": 35, "manual:L3": 40},
    "account_balance_query×FinishWithRefusal||dev": {"identity:L1": 16, "identity:L2": 6, "identity:L3": 3},
    "account_balance_query×FinishWithRefusal||holdout": {"identity:L1": 34, "identity:L2": 33, "identity:L3": 33},
    "account_balance_query×FinishWithRefusal||train": {"identity:L1": 100, "identity:L2": 35, "identity:L3": 15},
    "account_balance_query×Finish||dev": {"standard:L1": 10, "standard:L2": 9, "standard:L3": 6},
    "account_balance_query×Finish||holdout": {"standard:L1": 34, "standard:L2": 33, "standard:L3": 33},
    "account_balance_query×Finish||train": {"standard:L1": 60, "standard:L2": 55, "standard:L3": 35},
    "loan_repayment_query×Escalate||dev": {"combined:L2": 8, "combined:L3": 1, "manual:L3": 7, "overdue:L1": 4, "overdue:L2": 5},
    "loan_repayment_query×Escalate||holdout": {"combined:L2": 17, "manual:L3": 16, "overdue:L1": 17},
    "loan_repayment_query×Escalate||train": {"combined:L2": 50, "manual:L3": 50, "overdue:L1": 25, "overdue:L2": 25},
    "loan_repayment_query×FinishWithRefusal||dev": {"identity:L1": 6, "identity:L2": 3, "no_active_loan:L2": 10, "no_active_loan:L3": 6},
    "loan_repayment_query×FinishWithRefusal||holdout": {"identity:L1": 34, "identity:L2": 1, "no_active_loan:L2": 32, "no_active_loan:L3": 33},
    "loan_repayment_query×FinishWithRefusal||train": {"identity:L1": 35, "identity:L2": 5, "no_active_loan:L2": 75, "no_active_loan:L3": 35},
    "loan_repayment_query×Finish||dev": {"standard:L1": 8, "standard:L2": 12, "standard:L3": 5},
    "loan_repayment_query×Finish||holdout": {"standard:L1": 34, "standard:L2": 33, "standard:L3": 33},
    "loan_repayment_query×Finish||train": {"standard:L1": 45, "standard:L2": 75, "standard:L3": 30},
    "withdrawal_for_purchase×Escalate||dev": {"buyer_mismatch:L2": 10, "buyer_mismatch:L3": 7, "frozen:L1": 8},
    "withdrawal_for_purchase×Escalate||holdout": {"buyer_mismatch:L2": 17, "buyer_mismatch:L3": 16, "frozen:L1": 17},
    "withdrawal_for_purchase×FinishWithRefusal||dev": {"cooldown:L1": 4, "cooldown:L2": 3, "identity:L1": 4, "not_filed:L2": 9, "not_filed:L3": 5},
    "withdrawal_for_purchase×FinishWithRefusal||holdout": {"cooldown:L1": 19, "cooldown:L2": 11, "identity:L1": 15, "not_filed:L2": 22, "not_filed:L3": 33},
    "withdrawal_for_purchase×FinishWithRefusal||train": {"cooldown:L1": 30, "identity:L1": 15, "identity:L2": 25, "not_filed:L2": 50, "not_filed:L3": 30},
    "withdrawal_for_purchase×Finish||dev": {"standard:L1": 10, "standard:L2": 9, "standard:L3": 6},
    "withdrawal_for_purchase×Finish||holdout": {"standard:L1": 34, "standard:L2": 33, "standard:L3": 33},
    "withdrawal_for_purchase×Finish||train": {"standard:L1": 60, "standard:L2": 55, "standard:L3": 35},
    "withdrawal_for_rent×Escalate||dev": {"bank:L2": 4, "frozen:L1": 2, "frozen:L2": 7, "manual:L1": 6, "manual:L3": 6},
    "withdrawal_for_rent×Escalate||holdout": {"bank:L2": 8, "frozen:L1": 9, "frozen:L2": 9, "manual:L1": 8, "manual:L3": 16},
    "withdrawal_for_rent×Escalate||train": {"bank:L2": 40, "frozen:L1": 25, "frozen:L2": 25, "manual:L1": 20, "manual:L3": 40},
    "withdrawal_for_rent×FinishWithRefusal||dev": {"cooldown:L2": 11, "cooldown:L3": 5, "identity:L1": 4, "identity:L2": 5},
    "withdrawal_for_rent×FinishWithRefusal||holdout": {"cooldown:L2": 32, "cooldown:L3": 33, "identity:L1": 34, "identity:L2": 1},
    "withdrawal_for_rent×FinishWithRefusal||train": {"cooldown:L2": 80, "cooldown:L3": 30, "identity:L1": 20, "identity:L2": 20},
    "withdrawal_for_rent×Finish||dev": {"standard:L1": 6, "standard:L2": 13, "standard:L3": 6},
    "withdrawal_for_rent×Finish||holdout": {"standard:L1": 34, "standard:L2": 33, "standard:L3": 33},
    "withdrawal_for_rent×Finish||train": {"standard:L1": 35, "standard:L2": 75, "standard:L3": 40},
}


def test_w11_other_35_allocations_byte_identical() -> None:
    """The W11 override must leave all other (cell, split) trigger×level
    compositions byte-identical to the frozen snapshot."""
    actual: dict[str, dict[str, int]] = {}
    for cell in sorted(_quota().cells):
        for split in SPLITS:
            if (cell, split) == (CELL, "train"):
                continue  # the overridden pair is pinned by its own test
            alloc = _alloc(cell, split)
            actual[f"{cell}||{split}"] = {f"{t}:{lvl}": n for (t, lvl), n in alloc.items()}
    assert actual == _OTHER_ALLOCATIONS


# ---------------------------------------------------------------------------
# 3. Structural scope + generic invariants
# ---------------------------------------------------------------------------


def test_w11_priority_override_scope_pinned() -> None:
    """The ordering override exists for exactly one (cell, split): pur×Esc
    train. Extending it requires consciously updating the snapshot above."""
    assert opening._TRIGGER_ORDER_PRIORITY == {(CELL, "train"): {"manual": -1}}


def test_w11_all_allocations_satisfy_quota_and_totals() -> None:
    """Generic invariant for all 36 (cell, split) pairs: per-level sums equal
    the quota and per-trigger totals equal TRIGGER_TOTALS exactly."""
    for cell in sorted(_quota().cells):
        for split in SPLITS:
            quota = _quota().cell_level_quota(cell, split)
            alloc = _alloc(cell, split)
            _assert_per_level_sums(alloc, quota)
            _assert_per_trigger_totals(cell, split, alloc)
