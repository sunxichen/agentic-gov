"""Coverage-guided expansion — T-HC-31..34a/b."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tests.helpers.release_imports import COVERAGE_MODULES, require_attr


def test_expansion_runs_only_after_verifier(tmp_path: Path) -> None:
    """T-HC-31 / HC-31: expansion before U15 completion must raise."""
    expand = require_attr("run_coverage_guided_expansion", COVERAGE_MODULES)
    with pytest.raises(Exception):
        expand(out_dir=tmp_path, verifier_complete=False)


def test_expansion_density_uses_concept_primary(tmp_path: Path) -> None:
    """T-HC-32 / HC-32, HC-49: density counted by concept_primary, not decision_concept_ids."""
    compute = require_attr("compute_coverage_report", COVERAGE_MODULES)
    pool = [
        {
            "task_id": "t1",
            "metadata": {"concept_primary": "DC-02", "decision_concept_ids": ["DC-02", "DC-07"]},
        },
        {
            "task_id": "t2",
            "metadata": {"concept_primary": "DC-02", "decision_concept_ids": ["DC-02"]},
        },
    ]
    report = compute(pool)
    densities = report["densities"] if isinstance(report, dict) else getattr(report, "densities")
    assert densities.get("DC-07", 0) == 0, "DC-07 must not be inflated by decision_concept_ids"
    assert densities.get("DC-02", 0) == 2


def test_chitchat_vent_not_compressed_in_stream1(tmp_path: Path) -> None:
    """T-HC-33 / HC-11b, HC-33: chitchat/vent deficits route to supplement_D, not Stream①."""
    compute = require_attr("compute_coverage_report", COVERAGE_MODULES)
    pool = [
        {"task_id": "t1", "metadata": {"concept_primary": "DC-01", "topic_drift": "chitchat"}},
        {"task_id": "t2", "metadata": {"concept_primary": "DC-01", "topic_drift": "vent"}},
    ]
    report = compute(pool)
    # Stream① must not count chitchat/vent as its deficit
    deficits_key = "stream1_deficits"
    deficits = report[deficits_key] if isinstance(report, dict) else getattr(report, deficits_key)
    for d in deficits:
        td = d.get("topic_drift") if isinstance(d, dict) else getattr(d, "topic_drift", None)
        assert td not in {"chitchat", "vent"}, "chitchat/vent must not appear as Stream① deficit"
    # supplement_D request must contain the deficit
    sup_d_key = "supplement_d_requests"
    sup_d = (
        report.get(sup_d_key, []) if isinstance(report, dict) else getattr(report, sup_d_key, [])
    )
    drift_types_in_d = set()
    for req in sup_d:
        td = req.get("topic_drift") if isinstance(req, dict) else getattr(req, "topic_drift", None)
        if td:
            drift_types_in_d.add(td)
    assert "chitchat" in drift_types_in_d or "vent" in drift_types_in_d, (
        "chitchat/vent deficit must be written to supplement_D request"
    )


def test_expansion_uses_real_factory_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """T-HC-34a / HC-34, HC-45: stub generators must be rejected.

    Tests both: (1) generator="stub" parameter, (2) injecting a stub object.
    Error must mention stub/factory as the reason.
    """
    expand = require_attr("run_coverage_guided_expansion", COVERAGE_MODULES)

    # Case 1: string parameter
    with pytest.raises(Exception) as exc1:
        expand(out_dir=tmp_path, verifier_complete=True, generator="stub")
    msg1 = str(exc1.value).lower()
    assert "stub" in msg1 or "factory" in msg1, (
        "error must mention stub/factory as the rejection reason"
    )

    # Case 2: actual stub generator object
    class _FakeGenerator:
        name = "stub"

        def generate(self, *a: Any, **k: Any) -> Any:
            return []

    with pytest.raises(Exception) as exc2:
        expand(out_dir=tmp_path / "stub2", verifier_complete=True, generators=[_FakeGenerator()])
    msg2 = str(exc2.value).lower()
    assert "stub" in msg2 or "factory" in msg2, (
        "error must mention stub/factory as the rejection reason"
    )


def test_expansion_caps_at_two_rounds_and_blocks_remaining_deficit(tmp_path: Path) -> None:
    """T-HC-34b / HC-34, HC-55: capped at 2 rounds; non-zero deficit must block release;
    report must contain denominator/deficit/round/requested/generated/accepted."""
    expand = require_attr("run_coverage_guided_expansion", COVERAGE_MODULES)

    class _StuckCoverage:
        round_count = 0

        def under_covered(self) -> list[str]:
            self.round_count += 1
            return ["DC-09"]

    cov = _StuckCoverage()
    result = expand(out_dir=tmp_path, verifier_complete=True, coverage=cov, max_rounds=2)
    assert cov.round_count <= 2, f"expansion ran {cov.round_count} rounds, must cap at 2"

    # Must report final non-exempt deficit and force release block.
    result_dict = (
        result
        if isinstance(result, dict)
        else {
            k: getattr(result, k)
            for k in (
                "release_block",
                "remaining_deficit",
                "round",
                "denominator",
                "deficit",
                "requested",
                "generated",
                "accepted",
            )
            if hasattr(result, k)
        }
    )

    block = result_dict.get("release_block")
    assert block is True, "2-round expansion with remaining deficit must block release"
    deficits = result_dict.get("remaining_deficit") or result_dict.get("deficit")
    assert deficits is not None, "remaining deficit must be present"
    assert "DC-09" in deficits, "remaining deficit must list DC-09"

    # Coverage report required fields: denominator, deficit, round, requested, generated, accepted
    for required_field in ("denominator", "deficit", "round", "requested", "generated", "accepted"):
        assert required_field in result_dict, (
            f"coverage report must contain '{required_field}' per HC-34/HC-55"
        )
