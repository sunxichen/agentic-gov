"""CPU-only checks for the three-tier final prepared pool and K8 freeze."""
from __future__ import annotations

from pathlib import Path

import pytest

from phase6.s4r2_sr5_final_prepared_pool_k8_preflight import (
    FinalPreparedPoolK8PreflightError,
    _deduplicate,
    build_final_prepared_pool_k8_preflight,
    validate_final_prepared_pool_k8_preflight,
    write_final_prepared_pool_k8_preflight,
)


def test_final_pool_shape_skeleton_and_k8_contract() -> None:
    result = build_final_prepared_pool_k8_preflight()
    assert len(result["pool"]) == 1026
    assert len(result["skeleton"]) == 390
    assert len(result["queue"]) == 636
    assert len(result["schedule"]) == 3120
    assert result["freeze"]["skeleton"]["action_vector"] == {
        "Finish": 195,
        "Escalate": 117,
        "FinishWithRefusal": 78,
    }
    contract = result["freeze"]["reward_v3_k8_contract"]
    assert contract["outcome_formula"] == "R_complete = R_state × R_terminal"
    assert contract["legacy_success_count"] == "FORBIDDEN_NOT_READ_NOT_WRITTEN_NOT_USED"
    assert result["freeze"]["runtime_requirements"]["current_runtime_binding_status"] == "BLOCKED_PRE_EXECUTION"


def test_cross_tier_family_collision_fails_closed() -> None:
    result = build_final_prepared_pool_k8_preflight()
    first, second = dict(result["pool"][0]), dict(result["pool"][-1])
    second["family_id"] = first["family_id"]
    with pytest.raises(FinalPreparedPoolK8PreflightError, match="cross-tier exact family_id collision"):
        _deduplicate([first, second])


def test_temp_publication_rebuilds_and_refuses_overwrite(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    evidence_dir = tmp_path / "evidence"
    ledger = write_final_prepared_pool_k8_preflight(data_dir, evidence_dir)
    assert len(ledger) == 8
    assert validate_final_prepared_pool_k8_preflight(data_dir, evidence_dir) == ledger
    second = write_final_prepared_pool_k8_preflight(tmp_path / "data-two", tmp_path / "evidence-two")
    assert second == ledger
    with pytest.raises(FinalPreparedPoolK8PreflightError, match="refusing to overwrite"):
        write_final_prepared_pool_k8_preflight(data_dir, evidence_dir)
