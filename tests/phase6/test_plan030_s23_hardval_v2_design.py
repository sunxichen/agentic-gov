"""Structural guards for the Plan 030 S2.3 design-only package."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
PLAN_PATH = REPO_ROOT / "phase6/plan030_s23_hardval_v2_generation_plan.json"
SCHEMA_PATH = REPO_ROOT / "phase6/plan030_s23_hardval_v2_schema.json"
S2MIN_ROOT = REPO_ROOT / "phase6/data/sr6_s2min_rare_action_v1"


def _read_json(path: Path) -> dict[str, Any]:
    value: object = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(value, dict)
    return value


def _nonblank_jsonl_count(path: Path) -> int:
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def _families(plan: dict[str, Any]) -> list[dict[str, Any]]:
    families = plan["proposed_families"]
    assert isinstance(families, list)
    return [family for family in families if isinstance(family, dict)]


def _by_terminal(
    families: Iterable[dict[str, Any]], terminal: str
) -> list[dict[str, Any]]:
    return [family for family in families if family["terminal"] == terminal]


def test_real_source_inventory_counts_are_pinned() -> None:
    plan = _read_json(PLAN_PATH)
    sources = plan["train_inventory_sources"]
    assert isinstance(sources, list)
    by_id = {source["source_id"]: source for source in sources if isinstance(source, dict)}

    jsonl_counts = {
        "sft_rc2_main": 3656,
        "sft_rc2_adversarial": 150,
        "sft_rc2_contrast": 264,
        "sft_rc2_naturalized": 40,
        "prepared_pool": 1026,
        "hard_train_source": 300,
        "range80": 80,
        "curriculum_wave1": 120,
        "purchase_fwr": 16,
    }
    for source_id, expected_count in jsonl_counts.items():
        source = by_id[source_id]
        path = REPO_ROOT / source["path"]
        assert path.is_file(), source_id
        assert source["count"] == expected_count
        assert _nonblank_jsonl_count(path) == expected_count

    directory_counts = {"generated_hard": 50, "bridge": 24, "s2min": 76}
    for source_id, expected_count in directory_counts.items():
        source = by_id[source_id]
        path = REPO_ROOT / source["path"]
        assert path.is_dir(), source_id
        assert source["count"] == expected_count
        assert len(list(path.glob("*.json"))) == expected_count

    usable = by_id["hard_train_usable"]
    usable_summary = _read_json(REPO_ROOT / usable["path"])
    assert usable["count"] == 228
    assert usable_summary["counts"]["hard_train_v2_usable"] == 228

    proof = plan["train_inventory_proof"]
    assert proof["observed_counts"]["phase2_rc2_stream1"]["total"] == 4110
    assert "rc4" not in json.dumps(sources)


def test_s2min_is_exactly_76_rows_and_train_only() -> None:
    tasks = sorted((S2MIN_ROOT / "tasks").glob("*.json"))
    assert len(tasks) == 76

    freeze = _read_json(S2MIN_ROOT / "freeze.json")
    summary = _read_json(S2MIN_ROOT / "generation_summary.json")
    split_proof = _read_json(S2MIN_ROOT / "split_proof.json")
    assert freeze["accepted_count"] == 76
    assert summary["accepted_count"] == 76
    assert summary["split_counts"] == {"train": 76}
    assert split_proof["train"] == 76
    assert split_proof["eval_reserved"] == 0
    assert split_proof["eval_trigger_families"] == []
    assert split_proof["future_hard_val_v2_requires_new_trigger_families"] is True


def test_each_candidate_is_declared_disjoint_from_all_train_keys() -> None:
    plan = _read_json(PLAN_PATH)
    train_keys = set(plan["train_semantic_keys"])
    inventory_keys = {item["semantic_key"] for item in plan["train_semantic_family_inventory"]}
    assert train_keys == inventory_keys

    for family in _families(plan):
        assert family["semantic_key"] not in train_keys
        assert set(family["compared_train_families"]) == train_keys
        proof = family["disjointness_proof_against_train_families"]
        assert set(proof) == train_keys
        assert all(len(explanation) >= 50 for explanation in proof.values())
        assert family["semantic_disjointness_state"] == "blocked_pending_semantic_preflight"


def test_each_planned_family_has_four_or_more_surfaces() -> None:
    for family in _families(_read_json(PLAN_PATH)):
        surfaces = family["surfaces"]
        assert len(surfaces) >= 4
        surface_ids = {surface["surface_id"] for surface in surfaces}
        assert len(surface_ids) >= 4
        assert all(surface["surface_mechanism"] for surface in surfaces)


def test_fwr_floor_and_escalate_balance_rule() -> None:
    plan = _read_json(PLAN_PATH)
    families = _families(plan)
    fwr = _by_terminal(families, "FinishWithRefusal")
    escalate = _by_terminal(families, "Escalate")
    assert sum(int(family["quota"]) for family in fwr) >= 40

    balance = plan["balance_rule"]
    quotas = [int(family["quota"]) for family in escalate]
    assert len(escalate) == balance["required_family_count"]
    assert max(quotas) - min(quotas) == 0
    assert max(quotas) - min(quotas) == 0
    assert balance["rule"].startswith("all non-rejected Escalate")


def test_contract_authenticity_is_explicitly_blocked() -> None:
    authenticity = next(
        family
        for family in _families(_read_json(PLAN_PATH))
        if family["semantic_key"] == "contract_authenticity_disputed"
    )
    assert authenticity["status"] == "blocked_pending_owner_extension"
    assert authenticity["allowed_tools_reachability"]["reachable"] is False
    assert "not available" in authenticity["evidence"]["source"]


def test_future_row_schema_requires_provenance_and_eval_firewall() -> None:
    schema = _read_json(SCHEMA_PATH)
    assert "future_row_contract" in schema["required"]
    row = schema["$defs"]["row"]
    required = set(row["required"])
    assert {
        "semantic_family_id",
        "semantic_family_version",
        "semantic_trigger_precondition",
        "disjointness_basis",
        "compared_train_families",
        "evidence_source",
        "allowed_tools_reachability",
        "terminal",
        "task_type",
        "surface_id",
        "surface_mechanism",
        "source_hashes",
        "generator_hashes",
        "code_hashes",
        "validity_and_golden_validation_receipt",
        "template_prohibition_checks",
        "split_role",
        "no_training_reuse_declaration",
    }.issubset(required)
    assert row["properties"]["split_role"] == {"const": "eval"}
    assert row["properties"]["no_training_reuse_declaration"] == {"const": True}


def test_design_only_package_has_not_created_a_dataset_or_freeze() -> None:
    assert not (REPO_ROOT / "phase6/data/hard_val_v2").exists()
    assert not (REPO_ROOT / "phase6/artifacts/plan030_s23_hardval_v2_evidence").exists()
    plan = _read_json(PLAN_PATH)
    assert plan["state"].startswith("NO_GO")
    assert "no hard_val_v2 rows" in plan["scope"]
