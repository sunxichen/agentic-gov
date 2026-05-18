"""L6 stratified human audit — T-HC-39, 40a, 40b, 41, 58."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tests.helpers.release_imports import L6_MODULES, require_attr

_REQUIRED_STRATA_DIMS = {
    "concept_primary",
    "task_type",
    "adversarial_flag",
    "persona_subgroup",
    "l3_rare_value",
    "vulnerable_persona",
    "boundary_pair",
    "contrast_pair",
    "naturalized_pair",
}

_REQUIRED_MANIFEST_FIELDS = {
    "sampling_universe_id",
    "sampling_universe_hash",
    "denominator",
    "sample_count",
    "strata_counts",
    "random_seed",
    "created_at",
    "manifest_hash",
}


def _build_universe(n: int = 5000) -> list[dict[str, Any]]:
    """Build a deterministic sampling universe with full verifier_results (U15 accepted)."""
    out: list[dict[str, Any]] = []
    for i in range(n):
        is_adv = (i % 50) == 0
        is_pair = i % 8 == 0
        is_nat = i % 16 == 0
        is_boundary = i % 32 == 0
        is_vulnerable = i % 5 == 0
        l3_rare = i % 40 == 0
        md: dict[str, Any] = {
            "concept_primary": f"DC-{(i % 30) + 1:02d}",
            "task_type": (
                "account_balance_query",
                "withdrawal_for_rent",
                "withdrawal_for_purchase",
                "loan_repayment_query",
            )[i % 4],
            "adversarial_flag": "fragmented_input" if is_adv else None,
            "persona_subgroup": ("non_vulnerable", "elderly", "low_literacy", "non_native_speaker")[
                i % 4
            ],
            # All universe tasks must carry U15 accepted verifier_results (HC-39, HC-51)
            "verifier_results": {
                "L0_format": {"passed": True, "fail_reasons": []},
                "L1_sandbox": {"passed": True, "fail_reasons": []},
                "L2_nli": {"passed": True, "fail_reasons": [], "stage": "frozen"},
                "L4_rpcr": {"passed": True, "fail_reasons": []},
                "L5_judge": {"passed": True, "fail_reasons": []},
            },
        }
        if is_pair:
            md["pair_id"] = f"pair_{i // 2:04d}"
            if is_nat:
                md["pair_id"] = f"pair_{i // 2:04d}__nat"
                md["naturalization_of"] = f"pair_{i // 2:04d}"
            elif is_boundary:
                md["boundary_config"] = "edge_case"
        if is_vulnerable:
            md["vulnerable_persona"] = True
        if l3_rare:
            md["l3_rare_value"] = True
        out.append({"task_id": f"u_{i:05d}", "metadata": md})
    return out


def _get(d: Any, key: str) -> Any:
    return d[key] if isinstance(d, dict) else getattr(d, key)


def test_l6_sampling_frame_covers_required_strata(tmp_path: Path) -> None:
    """T-HC-39 / HC-39: 10–15% sampling; all required strata dimensions present;
    universe must be Stream① U15 accepted tasks with verifier_results."""
    build_frame = require_attr("build_l6_sampling_frame", L6_MODULES)
    # Universe = Stream① four-file union of U15 accepted tasks (with verifier_results)
    universe = _build_universe(5000)
    frame = build_frame(universe=universe, random_seed=42)
    sample_count = _get(frame, "sample_count")
    denominator = _get(frame, "denominator")
    assert 0.10 <= sample_count / len(universe) <= 0.15, (
        f"sample_count/universe ratio {sample_count / len(universe):.3f} not in [0.10, 0.15]"
    )
    # Ratio must also match manifest: sample_count / denominator ∈ [10%, 15%]
    assert denominator == len(universe), (
        "denominator must equal universe size (Stream① U15 accepted)"
    )
    strata = _get(frame, "strata_counts")
    present_dims = set(strata.keys())
    missing = _REQUIRED_STRATA_DIMS - present_dims
    assert not missing, f"missing required strata dimensions: {missing}"
    # Required manifest fields
    for field in _REQUIRED_MANIFEST_FIELDS:
        val = _get(frame, field) if isinstance(frame, dict) else getattr(frame, field, None)
        assert val is not None, f"manifest missing required field '{field}'"
    # Universe tasks must carry verifier_results (U15 accepted) — spot check first 10
    for task in universe[:10]:
        vr = task.get("metadata", {}).get("verifier_results", {})
        assert vr, f"universe task {task['task_id']} must have verifier_results (U15 accepted)"
        for layer in ("L0_format", "L1_sandbox", "L2_nli", "L4_rpcr", "L5_judge"):
            if layer in vr:
                assert vr[layer].get("passed") is True, (
                    f"universe task {task['task_id']} layer {layer} must be passed"
                )
        assert vr.get("L2_nli", {}).get("stage") == "frozen", (
            f"universe task {task['task_id']} L2_nli.stage must be 'frozen'"
        )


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
    """T-HC-40b / HC-40, HC-49.

    Post-review resample / replace failed sample / mutate manifest must raise.

    Uses frozen sample_ids in the manifest so replacement detection is reliable —
    replacement task_ids that are NOT in sample_ids are provably outside the manifest.
    """
    aggregate = require_attr("aggregate_l6_audit_results", L6_MODULES)
    # Frozen sample_ids enable faithful replacement detection (HC-58 requirement)
    sample_ids = [f"u_{i}" for i in range(100)]
    sample_manifest = {
        "sample_count": 100,
        "manifest_hash": "sha256:m1",
        "denominator": 5000,
        "sample_ids": sample_ids,
    }

    # 100 reviews using manifest-derived ids: 95 pass, 5 fail
    reviews = [
        {"task_id": sample_ids[i], "manifest_hash": "sha256:m1", "passed": (i < 95)}
        for i in range(100)
    ]
    aggregate(sample_manifest=sample_manifest, reviews=reviews, threshold=0.95)

    # Attempt 1: mutate manifest after review (change denominator to shrink)
    mutated_manifest = {**sample_manifest, "sample_count": 90, "denominator": 4500}
    with pytest.raises(Exception):
        aggregate(sample_manifest=mutated_manifest, reviews=reviews, threshold=0.95)

    # Attempt 2: replace FAILED samples with new ids NOT in sample_ids (outside manifest)
    replaced_reviews = list(reviews)
    for i in range(95, 100):
        replaced_reviews[i] = {
            "task_id": f"u_REPLACEMENT_{i}",  # Not in sample_ids — provably outside manifest
            "manifest_hash": "sha256:m1",
            "passed": True,
        }
    with pytest.raises(Exception):
        aggregate(sample_manifest=sample_manifest, reviews=replaced_reviews, threshold=0.95)

    # Attempt 3: re-draw (mismatched manifest_hash)
    mismatch_reviews = [
        {"task_id": sample_ids[i], "manifest_hash": "sha256:DIFFERENT", "passed": True}
        for i in range(100)
    ]
    with pytest.raises(Exception):
        aggregate(sample_manifest=sample_manifest, reviews=mismatch_reviews, threshold=0.95)


def test_l6_no_self_pass_in_release_path(tmp_path: Path) -> None:
    """T-HC-41 / HC-41, HC-45: release path must read real reviewer fields in
    metadata.l6_audit shape {reviewer_id, score, note, passed}, not auto-pass."""
    aggregate = require_attr("aggregate_l6_audit_results", L6_MODULES)
    sample_manifest = {
        "sample_count": 50,
        "manifest_hash": "sha256:auto",
        "denominator": 2000,
    }
    # Reviews missing 'l6_audit' sub-dict — signals auto-pass attempt — must raise.
    reviews_bad = [{"task_id": f"u_{i}", "manifest_hash": "sha256:auto"} for i in range(50)]
    with pytest.raises(Exception):
        aggregate(
            sample_manifest=sample_manifest, reviews=reviews_bad, threshold=0.95, release_path=True
        )

    # Reviews with flat 'passed' but no l6_audit sub-dict must also raise
    reviews_flat = [
        {"task_id": f"u_{i}", "manifest_hash": "sha256:auto", "passed": True} for i in range(50)
    ]
    with pytest.raises(Exception):
        aggregate(
            sample_manifest=sample_manifest, reviews=reviews_flat, threshold=0.95, release_path=True
        )

    # Valid reviews must use metadata.l6_audit = {reviewer_id, score, note, passed} shape
    reviews_valid = [
        {
            "task_id": f"u_{i}",
            "manifest_hash": "sha256:auto",
            "metadata": {
                "l6_audit": {
                    "reviewer_id": f"reviewer_{i % 3}",
                    "score": 5,
                    "note": "looks good",
                    "passed": True,
                }
            },
        }
        for i in range(50)
    ]
    result = aggregate(
        sample_manifest=sample_manifest, reviews=reviews_valid, threshold=0.95, release_path=True
    )
    # Result must bind pass_rate with the correct value
    result_dict = (
        result
        if isinstance(result, dict)
        else {k: getattr(result, k) for k in dir(result) if not k.startswith("_")}
    )
    pass_rate = result_dict.get("pass_rate") or getattr(result, "pass_rate", None)
    assert pass_rate is not None, "aggregate result must include pass_rate"
    assert pass_rate >= 0.95, (
        f"all 50 reviews passed, so pass_rate must be >= 0.95, got {pass_rate}"
    )


def test_l6_manifest_denominator_count_and_hash_immutable(tmp_path: Path) -> None:
    """T-HC-58 / HC-40, HC-49, HC-58: manifest immutability + hash binding + required fields.

    Reviews derive task_ids from the manifest's sample_ids (not invented),
    so replacement detection is faithful to the actual contract.
    Requires build_l6_sampling_frame to include sample_ids/samples in the frame —
    no sequential-id fallback is accepted.
    """
    build_frame = require_attr("build_l6_sampling_frame", L6_MODULES)
    aggregate = require_attr("aggregate_l6_audit_results", L6_MODULES)
    universe = _build_universe(2000)
    frame = build_frame(universe=universe, random_seed=7)
    manifest_hash = _get(frame, "manifest_hash")
    sample_count = _get(frame, "sample_count")
    denominator = _get(frame, "denominator")

    # Verify all required manifest fields present
    for field in _REQUIRED_MANIFEST_FIELDS:
        val = _get(frame, field) if isinstance(frame, dict) else getattr(frame, field, None)
        assert val is not None, f"manifest missing required field '{field}'"

    # Derive the actual sample task_ids from the frame — NO fallback sequential ids.
    # If build_l6_sampling_frame does not include sample_ids/samples, this test fails
    # with a clear contract-violation message (implementation incomplete per HC-58).
    sample_ids: set[str] = set()
    if isinstance(frame, dict):
        if "sample_ids" in frame:
            sample_ids = set(frame["sample_ids"])
        elif "samples" in frame:
            sample_ids = {s["task_id"] if isinstance(s, dict) else s for s in frame["samples"]}
    assert sample_ids, (
        "build_l6_sampling_frame must return 'sample_ids' or 'samples' in the frame "
        "listing which universe task_ids were selected — required by HC-58 for faithful "
        "replacement detection. No sequential-id fallback is accepted."
    )
    sample_id_list = sorted(sample_ids)[:sample_count]

    # Build sample_manifest dict for aggregate
    sample_manifest = (
        frame
        if isinstance(frame, dict)
        else {
            "sample_count": sample_count,
            "manifest_hash": manifest_hash,
            "denominator": denominator,
            "sample_ids": sample_id_list,
        }
    )

    # Mismatched hash on review writeback must raise.
    bad_hash_reviews = [
        {"task_id": tid, "manifest_hash": "sha256:WRONG", "passed": True} for tid in sample_id_list
    ]
    with pytest.raises(Exception):
        aggregate(sample_manifest=sample_manifest, reviews=bad_hash_reviews, threshold=0.95)

    # Valid reviews using manifest-derived task_ids must pass
    full_reviews = [
        {
            "task_id": tid,
            "manifest_hash": manifest_hash,
            "passed": True,
            "reviewer_id": f"rev_{i % 3}",
            "score": 5,
            "note": "ok",
        }
        for i, tid in enumerate(sample_id_list)
    ]
    aggregate(sample_manifest=sample_manifest, reviews=full_reviews, threshold=0.95)

    # Replacing a failed sample with a task_id NOT in the manifest must raise.
    swapped = list(full_reviews)
    swapped[0] = {
        "task_id": "REPLACED_AFTER_REVIEW_NOT_IN_MANIFEST",
        "manifest_hash": manifest_hash,
        "passed": True,
        "reviewer_id": "rev_0",
        "score": 5,
        "note": "ok",
    }
    with pytest.raises(Exception):
        aggregate(sample_manifest=sample_manifest, reviews=swapped, threshold=0.95)

    # Modifying denominator post-review must raise.
    mutated_manifest = {
        **(
            sample_manifest
            if isinstance(sample_manifest, dict)
            else {
                "sample_count": sample_count,
                "manifest_hash": manifest_hash,
                "denominator": denominator,
            }
        ),
        "denominator": denominator + 100,
    }
    with pytest.raises(Exception):
        aggregate(sample_manifest=mutated_manifest, reviews=full_reviews, threshold=0.95)
