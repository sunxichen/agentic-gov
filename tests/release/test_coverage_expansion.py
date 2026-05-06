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
        {"task_id": "t1", "metadata": {"concept_primary": "DC-02", "decision_concept_ids": ["DC-02", "DC-07"]}},
        {"task_id": "t2", "metadata": {"concept_primary": "DC-02", "decision_concept_ids": ["DC-02"]}},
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
    ]
    report = compute(pool)
    assert "stream1_deficits" in report or hasattr(report, "stream1_deficits")
    deficits = report["stream1_deficits"] if isinstance(report, dict) else report.stream1_deficits
    for d in deficits:
        td = d.get("topic_drift") if isinstance(d, dict) else getattr(d, "topic_drift", None)
        assert td not in {"chitchat", "vent"}, "chitchat/vent must not appear as Stream① deficit"


def test_expansion_uses_real_factory_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """T-HC-34a / HC-34, HC-45: stub generators must be rejected."""
    expand = require_attr("run_coverage_guided_expansion", COVERAGE_MODULES)
    with pytest.raises(Exception):
        expand(out_dir=tmp_path, verifier_complete=True, generator="stub")


def test_expansion_caps_at_two_rounds_and_blocks_remaining_deficit(tmp_path: Path) -> None:
    """T-HC-34b / HC-34, HC-55: capped at 2 rounds; non-zero deficit must block release."""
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
    block = result["release_block"] if isinstance(result, dict) else getattr(result, "release_block")
    assert block is True
    deficits = result["remaining_deficit"] if isinstance(result, dict) else getattr(result, "remaining_deficit")
    assert "DC-09" in deficits
