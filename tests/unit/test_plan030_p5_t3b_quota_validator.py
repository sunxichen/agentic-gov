"""Tests for the Plan 030 P5-T3B quota validator (fail-closed).

The validator reads the frozen quota table and the census membership; every
synthetic drift mutation must raise ``QuotaDriftError``: level swaps that
still sum to the same cell total, reserve rows leaking into a split, cell
moves, missing reserve flags, count drift, and empty manifests.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from phase6.plan030_p5_t3b_opening import load_quota
from phase6.plan030_p5_t3b_quota_validator import (
    QuotaDriftError,
    validate_membership,
)

QUOTA = load_quota()


def _membership_rows() -> list[dict[str, object]]:
    """A valid minimal membership: 12 cells × 3 levels × 3 splits, exact."""

    rows: list[dict[str, object]] = []
    for cell_key in QUOTA.cells:
        for split in ("train", "dev", "holdout"):
            expected = QUOTA.cell_level_quota(cell_key, split)
            for index, level in enumerate(("L1", "L2", "L3")):
                for _ in range(expected[index]):
                    rows.append(
                        {
                            "task_id": f"{cell_key}-{split}-{level}-{len(rows)}",
                            "cell": cell_key,
                            "difficulty_level": level,
                            "split": split,
                            "may_enter_gradient": split == "train",
                            "reserve_not_in_any_split": False,
                        }
                    )
    return rows


class TestValidateMembership:
    def test_valid_membership_passes(self) -> None:
        result = validate_membership(_membership_rows(), QUOTA)
        assert result["status"] == "PASS"
        assert result["totals"] == {"train": 1800, "dev": 300, "holdout": 1000}

    def test_level_swap_drift_rejected(self) -> None:
        rows = _membership_rows()
        # swap one L1 train row to L2 (per-level drift, cell total unchanged)
        target = next(r for r in rows if r["split"] == "train" and r["difficulty_level"] == "L1")
        target["difficulty_level"] = "L2"
        with pytest.raises(QuotaDriftError, match="L1"):
            validate_membership(rows, QUOTA)

    def test_cell_move_rejected(self) -> None:
        rows = _membership_rows()
        rows[0]["cell"] = "withdrawal_for_purchase×Finish"
        with pytest.raises(QuotaDriftError):
            validate_membership(rows, QUOTA)

    def test_unknown_split_rejected(self) -> None:
        rows = _membership_rows()
        rows[0]["split"] = "val"
        with pytest.raises(QuotaDriftError, match="unknown split"):
            validate_membership(rows, QUOTA)

    def test_reserve_leak_rejected(self) -> None:
        rows = _membership_rows()
        rows.append(
            {
                "task_id": "leak",
                "cell": "account_balance_query×Finish",
                "difficulty_level": "L1",
                "split": "train",
                "may_enter_gradient": True,
                "reserve_not_in_any_split": False,
            }
        )
        with pytest.raises(QuotaDriftError):
            validate_membership(rows, QUOTA)

    def test_reserve_row_missing_flag_rejected(self) -> None:
        rows = _membership_rows()
        rows.append(
            {
                "task_id": "res1",
                "cell": "account_balance_query×Finish",
                "difficulty_level": "L1",
                "split": "reserve",
                "may_enter_gradient": False,
            }
        )
        with pytest.raises(QuotaDriftError, match="reserve_not_in_any_split"):
            validate_membership(rows, QUOTA)

    def test_reserve_over_100_rejected(self) -> None:
        rows = _membership_rows()
        for i in range(101):
            rows.append(
                {
                    "task_id": f"res{i}",
                    "cell": "account_balance_query×Finish",
                    "difficulty_level": "L1",
                    "split": "reserve",
                    "may_enter_gradient": False,
                    "reserve_not_in_any_split": True,
                }
            )
        with pytest.raises(QuotaDriftError, match="reserve count"):
            validate_membership(rows, QUOTA)

    def test_holdout_may_enter_gradient_rejected(self) -> None:
        rows = _membership_rows()
        holdout = next(r for r in rows if r["split"] == "holdout")
        holdout["may_enter_gradient"] = True
        with pytest.raises(QuotaDriftError, match="holdout row"):
            validate_membership(rows, QUOTA)

    def test_empty_manifest_rejected(self) -> None:
        with pytest.raises(QuotaDriftError):
            validate_membership([], QUOTA)


class TestMembershipFile:
    def test_real_membership_passes(self) -> None:
        """The census membership manifest must validate (end-to-end)."""

        membership_path = (
            Path(__file__).resolve().parents[2]
            / "phase6/data/plan030_p5_t3b_opening_design_v1/membership.jsonl"
        )
        if not membership_path.is_file():
            pytest.skip("census membership not present in this checkout")
        from phase6.plan030_p5_t3b_quota_validator import _jsonl_rows

        rows = _jsonl_rows(membership_path)
        result = validate_membership(rows, QUOTA)
        assert result["status"] == "PASS"
        assert result["membership_rows"] == 3200
        assert result["reserve_count"] == 100
