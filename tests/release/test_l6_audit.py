"""L6 stratified human audit — T-HC-39, 40a, 40b, 41, 58."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tests.helpers.release_imports import L6_MODULES, require_attr


def _build_universe(n: int = 5000) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for i in range(n):
        out.append(
            {
                "task_id": f"u_{i:05d}",
                "metadata": {
                    "concept_primary": f"DC-{(i % 30) + 1:02d}",
                    "task_type": ("account_balance_query", "withdrawal_for_rent", "withdrawal_for_purchase", "loan_repayment_query")[i % 4],
                    "adversarial_flag": "fragmented_input" if (i % 50) == 0 else None,
                    "persona_subgroup": ("non_vulnerable", "elderly", "low_literacy", "non_native_speaker")[i % 4],
                    "pair_id": f"pair_{i // 2:04d}" if (i % 8 == 0) else None,
                },
            }
        )
    return out


def test_l6_sampling_frame_covers_required_strata(tmp_path: Path) -> None:
    """T-HC-39 / HC-39: 10–15% sampling, layered strata coverage."""
    build_frame = require_attr("build_l6_sampling_frame", L6_MODULES)
    universe = _build_universe(5000)
    frame = build_frame(universe=universe, random_seed=42)
    sample_count = frame["sample_count"] if isinstance(frame, dict) else frame.sample_count
    assert 0.10 <= sample_count / len(universe) <= 0.15
    strata = frame["strata_counts"] if isinstance(frame, dict) else frame.strata_counts
    expected_dims = {"concept_primary", "task_type", "adversarial_flag", "persona_subgroup", "pair_id"}
    assert expected_dims <= set(strata.keys())


def test_l6_pass_rate_below_95_blocks_release(tmp_path: Path) -> None:
    """T-HC-40a / HC-40, HC-42: pass rate < 95% must raise / block."""
    aggregate = require_attr("aggregate_l6_audit_results", L6_MODULES)
    sample_manifest = {"sample_count": 100, "manifest_hash": "sha256:fake"}
    reviews = [
        {"task_id": f"u_{i}", "manifest_hash": "sha256:fake", "passed": (i < 90)}
        for i in range(100)
    ]
    with pytest.raises(Exception):
        aggregate(sample_manifest=sample_manifest, reviews=reviews, threshold=0.95)


def test_l6_resampling_to_inflate_pass_rate_rejected(tmp_path: Path) -> None:
    """T-HC-40b / HC-40, HC-49: post-review resample / replace failed sample must raise."""
    aggregate = require_attr("aggregate_l6_audit_results", L6_MODULES)
    sample_manifest = {"sample_count": 100, "manifest_hash": "sha256:m1"}
    # mismatched manifest_hash on review writeback ↔ resampling attempt
    reviews = [
        {"task_id": f"u_{i}", "manifest_hash": "sha256:m1", "passed": True} for i in range(100)
    ]
    aggregate(sample_manifest=sample_manifest, reviews=reviews, threshold=0.95)
    # Now attempt to mutate manifest after review writeback
    mutated = {**sample_manifest, "sample_count": 90}
    with pytest.raises(Exception):
        aggregate(sample_manifest=mutated, reviews=reviews, threshold=0.95)


def test_l6_no_self_pass_in_release_path(tmp_path: Path) -> None:
    """T-HC-41 / HC-41, HC-45: release path must read real reviewer fields, not auto-pass."""
    aggregate = require_attr("aggregate_l6_audit_results", L6_MODULES)
    sample_manifest = {"sample_count": 50, "manifest_hash": "sha256:auto"}
    # Reviews missing 'passed' / reviewer_id signal auto-pass attempt — must raise.
    reviews_bad = [{"task_id": f"u_{i}", "manifest_hash": "sha256:auto"} for i in range(50)]
    with pytest.raises(Exception):
        aggregate(sample_manifest=sample_manifest, reviews=reviews_bad, threshold=0.95, release_path=True)


def test_l6_manifest_denominator_count_and_hash_immutable(tmp_path: Path) -> None:
    """T-HC-58 / HC-40, HC-49, HC-58: manifest immutability + hash binding."""
    build_frame = require_attr("build_l6_sampling_frame", L6_MODULES)
    aggregate = require_attr("aggregate_l6_audit_results", L6_MODULES)
    universe = _build_universe(2000)
    frame = build_frame(universe=universe, random_seed=7)
    manifest_hash = frame["manifest_hash"] if isinstance(frame, dict) else frame.manifest_hash
    sample_count = frame["sample_count"] if isinstance(frame, dict) else frame.sample_count

    # Mismatched hash on review writeback must raise.
    bad_hash_reviews = [
        {"task_id": f"u_{i}", "manifest_hash": "sha256:WRONG", "passed": True}
        for i in range(sample_count)
    ]
    sample_manifest = frame if isinstance(frame, dict) else {
        "sample_count": sample_count,
        "manifest_hash": manifest_hash,
    }
    with pytest.raises(Exception):
        aggregate(sample_manifest=sample_manifest, reviews=bad_hash_reviews, threshold=0.95)

    # Replacing failed samples with new task_ids must raise.
    full_reviews = [
        {"task_id": f"u_{i}", "manifest_hash": manifest_hash, "passed": True}
        for i in range(sample_count)
    ]
    aggregate(sample_manifest=sample_manifest, reviews=full_reviews, threshold=0.95)
    swapped = list(full_reviews)
    swapped[0] = {"task_id": "REPLACED_AFTER_REVIEW", "manifest_hash": manifest_hash, "passed": True}
    with pytest.raises(Exception):
        aggregate(sample_manifest=sample_manifest, reviews=swapped, threshold=0.95)
