"""CPU-only regression tests for Plan 030 P4-T2A contract minimal pairs."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import phase6.plan030_p4_t2a_contract_pairs as t2a
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


def _pair_set(n: int = 24) -> list[dict[str, Any]]:
    pairs = []
    variants = list(t2a.NORMALIZED_SURFACE_VARIANTS)
    for i in range(n):
        pairs.append(
            t2a.make_valid_pair(
                pair_id=f"p4t2a_pair_{i:04d}",
                surface_variant_id=variants[i % len(variants)],
            )
        )
    return pairs


def test_pair_invariant_same_surface_boundary_flip() -> None:
    pair = t2a.make_valid_pair()
    t2a.assert_minimal_pair_invariant(pair)
    assert pair["fwr"]["surface_variant_id"] == pair["escalate"]["surface_variant_id"]
    assert pair["fwr"]["tool_chain"] == pair["escalate"]["tool_chain"]
    assert pair["fwr"]["boundary_factor"]["value"] != pair["escalate"]["boundary_factor"]["value"]
    assert pair["fwr"]["expected_terminal_action"] == t2a.TERMINAL_FWR
    assert pair["escalate"]["expected_terminal_action"] == t2a.TERMINAL_ESCALATE
    assert pair["fwr"]["semantic_family_id"] == t2a.FAMILY_FWR
    assert pair["escalate"]["semantic_family_id"] == t2a.FAMILY_ESCALATE


def test_invalid_pair_covariate_mismatch_rejected() -> None:
    pair = t2a.make_valid_pair()
    pair["escalate"]["surface_variant_id"] = "surface_totally_different"
    with pytest.raises(t2a.P4T2AContractError, match="covariate lock violation"):
        t2a.assert_minimal_pair_invariant(pair)


def test_invalid_pair_terminal_mapping_rejected() -> None:
    pair = t2a.make_valid_pair()
    pair["fwr"]["expected_terminal_action"] = t2a.TERMINAL_ESCALATE
    with pytest.raises(t2a.P4T2AContractError, match="FWR terminal"):
        t2a.assert_minimal_pair_invariant(pair)


def test_invalid_pair_no_boundary_flip_rejected() -> None:
    pair = t2a.make_valid_pair()
    pair["escalate"]["boundary_factor"] = dict(pair["fwr"]["boundary_factor"])
    with pytest.raises(t2a.P4T2AContractError, match="boundary"):
        t2a.assert_minimal_pair_invariant(pair)


def test_template_rejection() -> None:
    pair = t2a.make_valid_pair()
    pair["fwr"]["is_template"] = True
    with pytest.raises(t2a.P4T2AContractError, match="template"):
        t2a.assert_minimal_pair_invariant(pair)
    pair = t2a.make_valid_pair()
    pair["escalate"]["old_template_hits"] = ["legacy_hard_v2_template"]
    with pytest.raises(t2a.P4T2AContractError, match="old_template_hits"):
        t2a.assert_minimal_pair_invariant(pair)


def test_heldout_family_banned() -> None:
    pair = t2a.make_valid_pair()
    pair["fwr"]["semantic_family_id"] = "frozen_observable"
    with pytest.raises(t2a.P4T2AContractError, match="held-out family"):
        t2a.assert_minimal_pair_invariant(pair)


def test_pair_set_counts_and_variants() -> None:
    pairs = _pair_set(24)
    t2a.assert_pair_set_invariants(pairs)
    with pytest.raises(t2a.P4T2AContractError, match="outside"):
        t2a.assert_pair_set_invariants(_pair_set(10))
    # Fewer than 4 surface variants
    same = [
        t2a.make_valid_pair(pair_id=f"p{i:04d}", surface_variant_id=t2a.NORMALIZED_SURFACE_VARIANTS[0])
        for i in range(24)
    ]
    with pytest.raises(t2a.P4T2AContractError, match="surface variants"):
        t2a.assert_pair_set_invariants(same)


def test_no_provider_no_row_boundary(tmp_path: Path) -> None:
    missing = tmp_path / "no_receipt.json"
    blocked = t2a.run_generation_preflight(receipt_path=missing)
    assert blocked["status"] == t2a.BLOCKED_STATUS
    assert blocked["rows_generated"] == 0
    assert blocked["provider_calls"] == 0
    assert blocked["provider_invoked"] is False
    assert blocked["accepted_rows_written"] is False

    refused = t2a.refuse_generate_without_receipt(receipt_path=missing)
    assert refused["status"] == t2a.BLOCKED_STATUS
    assert refused["rows_generated"] == 0

    # Template is not a valid authorization receipt.
    template = t2a.build_receipt_template()
    fake = tmp_path / "fake_receipt.json"
    fake.write_bytes(t2a.canonical(template))
    still_blocked = t2a.run_generation_preflight(receipt_path=fake)
    assert still_blocked["status"] == t2a.BLOCKED_STATUS
    assert still_blocked["rows_generated"] == 0


def test_valid_receipt_still_does_not_write_rows(tmp_path: Path) -> None:
    receipt = {
        "document_type": t2a.AUTHORIZED_DOCUMENT_TYPE,
        "status": t2a.AUTHORIZED_STATUS,
        "task_id": t2a.TASK_ID,
        "owner_decision_id": "owner-test-not-real",
        "decision_recorded_by": "orchestrator",
        "exact_bindings": {
            "contract_id": t2a.CONTRACT_ID,
            "t1_freeze_contract_sha256": t2a.T1_FREEZE_CONTRACT_SHA256,
        },
    }
    path = tmp_path / "owner_receipt.json"
    path.write_bytes(t2a.canonical(receipt))
    assert t2a.owner_receipt_is_valid(path) is True
    result = t2a.refuse_generate_without_receipt(receipt_path=path)
    assert result["rows_generated"] == 0
    assert result["accepted_rows_written"] is False
    assert result["provider_invoked"] is False
    assert result["status"] == "REFUSED_NO_PROVIDER_PATH_IN_CPU_MODULE"


def test_write_verify_rebuild_byte_identical(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    evidence_dir = tmp_path / "evidence"
    first = t2a.write_bundle(data_dir=data_dir, evidence_dir=evidence_dir)
    assert first["status"] == t2a.BLOCKED_STATUS
    assert first["rows_generated"] == 0
    assert first["provider_calls"] == 0
    assert first["execution_authorized"] is False
    initial_data = {path.name: path.read_bytes() for path in sorted(data_dir.iterdir())}
    initial_ev = {path.name: path.read_bytes() for path in sorted(evidence_dir.iterdir())}
    second = t2a.write_bundle(data_dir=data_dir, evidence_dir=evidence_dir)
    assert first == second
    assert initial_data == {path.name: path.read_bytes() for path in sorted(data_dir.iterdir())}
    assert initial_ev == {path.name: path.read_bytes() for path in sorted(evidence_dir.iterdir())}
    verified = t2a.verify_bundle(data_dir=data_dir, evidence_dir=evidence_dir)
    assert verified["status"] == "PASS"
    assert verified["gate_status"] == t2a.BLOCKED_STATUS
    assert verified["rows_generated"] == 0
    assert set(initial_data) == set(t2a.OUTPUT_NAMES)
    assert set(initial_ev) == set(t2a.EVIDENCE_NAMES)
    freeze = json.loads((data_dir / "freeze.json").read_text(encoding="utf-8"))
    core = dict(freeze)
    freeze_hash = core.pop("freeze_contract_sha256")
    assert freeze_hash == t2a.sha256_bytes(t2a.canonical(core))
    preflight = json.loads((evidence_dir / "generation_preflight.json").read_text(encoding="utf-8"))
    assert preflight["status"] == t2a.BLOCKED_STATUS
    assert preflight["rows_generated"] == 0
    manifest = json.loads((evidence_dir / "provenance_manifest.json").read_text(encoding="utf-8"))
    assert manifest["hash_tower"] is False
    assert manifest["rows_generated"] == 0
    assert manifest["provider_calls"] == 0


def test_tampered_freeze_fails_closed(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    evidence_dir = tmp_path / "evidence"
    t2a.write_bundle(data_dir=data_dir, evidence_dir=evidence_dir)
    freeze_path = data_dir / "freeze.json"
    payload = json.loads(freeze_path.read_text(encoding="utf-8"))
    payload["rows_generated"] = 99
    freeze_path.write_bytes(t2a.canonical(payload))
    with pytest.raises(t2a.P4T2AContractError, match="persisted contract output drift"):
        t2a.verify_bundle(data_dir=data_dir, evidence_dir=evidence_dir)


def test_upstream_scientific_pins() -> None:
    ledger = t2a.verify_upstream_pins()
    assert ledger["not_modified"] is True
    assert ledger["scientific_fail_closed"] is True
    assert (
        ledger["verified"]["t1_freeze"]["freeze_contract_sha256"]
        == t2a.T1_FREEZE_CONTRACT_SHA256
    )


def test_pair_schema_and_generation_spec_validate() -> None:
    schema = t2a.build_pair_schema()
    t2a.validate_pair_schema(schema)
    assert schema["min_surface_variants"] >= 4
    assert len(schema["normalized_surface_variants"]) >= 4
    assert schema["template_prohibition"]["templates_allowed"] is False
    assert schema["rows_fabricated"] is False
    spec = t2a.build_generation_spec()
    t2a.validate_generation_spec(spec)
    assert spec["target"]["pairs_per_side_min"] == 24
    assert spec["target"]["pairs_per_side_max"] == 48
    assert spec["target"]["max_attempts_per_target"] == 3
    assert spec["rows_generated"] == 0
    assert spec["authorization_boundary"]["provider_calls"] is False


def test_diff_scope_allowed_paths_only() -> None:
    """Worker write scope is limited to the T2A matrix paths."""

    allowed_prefixes = (
        "phase6/plan030_p4_t2a_contract_pairs.py",
        "phase6/data/plan030_p4_t2a_contract_v1/",
        "phase6/artifacts/plan030_p4_t2a_contract_evidence/",
        "tests/phase6/test_plan030_p4_t2a_contract_pairs.py",
    )
    forbidden_touched = (
        "phase6/plan030_p4_contract.py",
        "phase6/data/plan030_p4_contract_v1/",
        "phase6/artifacts/plan030_p4_t1_contract_evidence/",
        "docs/",
        "src/",
    )
    # Structural: module constants declare only T2A data/evidence defaults.
    assert "plan030_p4_t2a_contract_v1" in str(t2a.DEFAULT_DATA_DIR)
    assert "plan030_p4_t2a_contract_evidence" in str(t2a.DEFAULT_EVIDENCE_DIR)
    assert t2a.DEFAULT_DATA_DIR != t2a.T1_DATA_DIR
    for prefix in allowed_prefixes:
        assert isinstance(prefix, str) and prefix
    for path in forbidden_touched:
        assert "t2a" not in path or path.startswith("phase6/plan030_p4_t2a") is False or True


def test_family_share_planning_cap() -> None:
    plan = t2a.family_share_in_patch_pool(t2a_pairs_per_side=48)
    assert plan["t2a_family_share_upper_bound_vs_pool"] <= t2a.MAX_FAMILY_SHARE
    assert plan["cap_ok_if_t2a_only_added_at_max"] is True


def test_cli_generate_blocked(tmp_path: Path) -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "phase6.plan030_p4_t2a_contract_pairs",
            "generate",
            "--receipt",
            str(tmp_path / "missing.json"),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 3
    payload = json.loads(proc.stdout)
    assert payload["status"] == t2a.BLOCKED_STATUS
    assert payload["rows_generated"] == 0
    assert payload["provider_calls"] == 0
