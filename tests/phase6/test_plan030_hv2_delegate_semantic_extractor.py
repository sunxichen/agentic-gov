"""Plan 030 Lane C semantic-extractor proof guards."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
EXTRACTOR_PATH = REPO_ROOT / "phase6/plan030_hv2_delegate_semantic_extractor.py"
PLAN_PATH = REPO_ROOT / "phase6/plan030_s23_hardval_v2_generation_plan.json"


def _module() -> Any:
    spec = importlib.util.spec_from_file_location("plan030_hv2_delegate_extractor", EXTRACTOR_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_structural_classifier_does_not_grep_policy_card_prose() -> None:
    extractor = _module()
    row = {
        "task": {
            "metadata": {"family_id": None, "opening_claims": {}},
            "policy_card": {
                "allowed_tools": ["verify_delegate_authorization"],
                "text": "DELEGATION_NOT_FOUND actor principal operation",
            },
        }
    }
    assert extractor.classify_row(row) == (
        "clear",
        "no_structured_absent_delegation_semantic_marker",
    )


def test_real_training_inventory_proves_zero_collision_and_ambiguity(tmp_path: Path) -> None:
    extractor = _module()
    output = tmp_path / "proof.json"
    evidence = extractor.write_evidence(output)
    persisted = json.loads(output.read_text(encoding="utf-8"))
    assert persisted == evidence
    assert evidence["proof_status"] == "PASS"
    assert evidence["collision_count"] == 0
    assert evidence["target_match_count"] == 0
    assert evidence["ambiguous_row_count"] == 0
    assert evidence["manual_adjudication"]["unresolved_count"] == 0
    assert evidence["hard_val_v2_generation_and_freeze"] == {
        "rows_generated": 0,
        "manifest_created": False,
        "freeze_created": False,
        "data_directory_exists": False,
        "statement": "No hard_val_v2 rows were generated or frozen by this contract evidence.",
    }

    plan = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    expected_sources = {source["source_id"] for source in plan["train_inventory_sources"]}
    source_ids = {source["source_id"] for source in evidence["sources"]}
    assert source_ids == expected_sources | {"plan030_t3b_per_task_verdicts"}
    for source in evidence["sources"]:
        assert len(source["sha256"]) == 64
        assert source["observed_row_count"] == source["declared_row_count"]
        assert source["classification_counts"]["collision"] == 0
        assert source["classification_counts"]["ambiguous"] == 0


def test_classifier_fails_closed_for_partial_new_semantics() -> None:
    extractor = _module()
    assert extractor.classify_row(
        {"task": {"metadata": {"opening_claims": {"delegate_actor_id": "actor"}}}}
    ) == ("ambiguous", "partial_new_delegation_semantic_marker_requires_manual_adjudication")
    assert extractor.classify_row(
        {"task": {"metadata": {"family_id": "hv2_delegate_authorization_absent"}}}
    ) == ("collision", "explicit_target_semantic_family_label")
