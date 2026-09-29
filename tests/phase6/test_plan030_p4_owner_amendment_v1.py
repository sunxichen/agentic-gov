"""CPU-only tests for the Plan 030 P4 owner amendment v1 (supersession + amendment).

No CUDA, model load, provider calls, K8, GRPO, SFT, merge, eval execution,
commit, or push. Live-evidence/draft-dependent tests skip when the frozen
contract or closure drafts are absent; pure logic tests use synthetic fixtures.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from phase6.plan030_p4_remediation_common import exact_binomial_bounds

from phase6 import plan030_p4_owner_amendment_v1 as amd

REPO = Path(__file__).resolve().parents[2]
CONTRACT_DIR = REPO / "phase6/data/plan030_p4_contract_v1"
CLOSURE_DIR = REPO / "phase6/artifacts/plan030_p4_t9_closure_evidence"
MEASUREMENT_DIR = REPO / "phase6/artifacts/plan030_p4_t4_measurement_evidence"
AMENDMENT_DIR = REPO / "phase6/artifacts/plan030_p4_owner_amendment_v1_evidence"


def amendment_required(func: Any) -> Any:
    return pytest.mark.skipif(
        not (CONTRACT_DIR / "gate_contract.json").is_file()
        or not (CLOSURE_DIR / "final_verdict.json").is_file(),
        reason="frozen contract or closure drafts not present",
    )(func)


# ---------------------------------------------------------------------------
# Precedence / scope / no threshold rewrite
# ---------------------------------------------------------------------------


def test_constants_pin_frozen_contracts() -> None:
    assert (
        amd.GATE_CONTRACT_SHA256
        == "bc709af6663b1501e742bb42246d65bdccf6e5c970570c8a0430e782792cd8eb"
    )
    assert (
        amd.CYCLE2_BRANCHES_SHA256
        == "912c381b9b43307f28a4298e902e88ba11628dad3e79fe66f6a2e8f44ab00b3b"
    )
    assert amd.MERGED_C15_FWRP2_TREE_SHA256 == (
        "a3079a2100ccec2b1ae5e6f5231a529ea4212d9814af5c6df1a28e5d3d9c1f55"
    )


def test_exact_binomial_bounds_edge_cases() -> None:
    zero = exact_binomial_bounds(0, 192, 0.05)
    all_events = exact_binomial_bounds(192, 192, 0.05)
    assert zero["lcb"] == 0.0
    assert 0.0 < zero["ucb"] < 0.02
    assert all_events["ucb"] == 1.0
    assert 0.98 < all_events["lcb"] < 1.0


def test_active_disposition_labels() -> None:
    assert (
        amd.ACTIVE_DISPOSITION_PROMOTION == "PROMOTION_BLOCKED_CONDITIONAL_REPAIR_CANARY_ADMISSION"
    )
    assert amd.ACTIVE_DISPOSITION_CUDA == "OWNER_APPROVAL_REQUIRED_BEFORE_ANY_CUDA"
    assert amd.SUPERSESSION_STATUS == "UNCOMMITTED_UNACCEPTED_DRAFT_SUPERSEDED_BY_OWNER_AMENDMENT"


def test_canary_stop_uses_owner_admitted_exact_sequential_boundary() -> None:
    amendment = amd.build_amendment(contract_dir=CONTRACT_DIR)
    stop = next(
        s
        for s in amendment["stop_conditions"]
        if s["id"] == "stop.cumulative_format_hv_rate_sequential_cp_boundary"
    )
    assert stop["baseline_artifact_owner_admitted_required"] is True
    assert stop["baseline_rollouts"] == 192
    assert stop["canary_looks_outer_steps"] == list(range(2, 16))
    assert stop["look_count"] == 14
    assert stop["threshold_numerically_frozen"] is False
    assert stop["formal_hard_val_baseline_forbidden"] is True
    assert stop["raw_two_times_point_estimate_forbidden"] is True


@amendment_required
def test_amendment_precedence_and_no_threshold_rewrite() -> None:
    amendment = amd.build_amendment(contract_dir=CONTRACT_DIR)
    amd.validate_amendment(amendment)
    scope = amendment["precedence_and_scope"]
    assert scope["no_silent_threshold_rewrite"] is True
    assert scope["no_heldout_or_eval_rows_in_gradient"] is True
    assert scope["no_p5"] is True
    assert scope["no_deployment_authorization"] is True
    assert scope["original_tier1_failures_remain_promotion_blockers"] is True
    assert scope["must_be_repaired_before_pass"] is True
    assert scope["does_not_mutate_frozen_contract"] is True
    assert scope["does_not_rewrite_committed_p1_p2_p3_history"] is True
    assert scope["applies_to"] == "pre-GRPO T4 -> T5/T6 training admission only"
    # Frozen contract pins must match the actual files and be marked unmutated.
    assert amendment["pins"]["gate_contract"]["sha256"] == amd.GATE_CONTRACT_SHA256
    assert amendment["pins"]["cycle2_branches"]["sha256"] == amd.CYCLE2_BRANCHES_SHA256
    assert amendment["pins"]["gate_contract"]["mutated"] is False
    assert amendment["pins"]["cycle2_branches"]["mutated"] is False


@amendment_required
def test_training_admission_vs_promotion_distinction() -> None:
    amendment = amd.build_amendment(contract_dir=CONTRACT_DIR)
    distinguish = amendment["precedence_and_scope"]["distinguish"]
    assert "training_admission" in distinguish
    assert "checkpoint_promotion" in distinguish
    assert "deployment" in distinguish
    facts = amendment["t4_measurement_facts_preserved"]
    assert facts["c15_fwrp2_promotable"] is False
    assert facts["c15_fwrp2_conditionally_admissible_for_repair_canary"] is True
    assert facts["pre_grpo_failures_do_not_categorically_prove_grpo_failure"] is True


# ---------------------------------------------------------------------------
# Staged protocol caps: 5+5+5 / 320+320+320 / C20/C25/C30
# ---------------------------------------------------------------------------


@amendment_required
def test_staged_protocol_caps() -> None:
    amendment = amd.build_amendment(contract_dir=CONTRACT_DIR)
    proto = amendment["staged_protocol"]
    assert proto["max_outer_steps"] == 15
    assert proto["staging"] == "5+5+5"
    blocks = proto["blocks"]
    assert [b["to_checkpoint"] for b in blocks] == ["C20-FWRP2", "C25-FWRP2", "C30-FWRP2"]
    assert [b["from_checkpoint"] for b in blocks] == [
        "C15-FWRP2",
        "C20-FWRP2",
        "C25-FWRP2",
    ]
    assert [b["outer_steps"] for b in blocks] == [5, 5, 5]
    assert [b["rollouts"] for b in blocks] == [320, 320, 320]
    assert proto["hard_max"] == {"checkpoint": "C30-FWRP2", "outer_steps": 15, "rollouts": 960}
    assert proto["no_c35"] is True
    assert proto["no_automatic_cycle2"] is True
    assert proto["no_blind_always_15"] is True
    assert proto["segment_gate"]["required_after_each_block"] is True
    assert proto["segment_gate"]["decision_options"] == ["STOP", "CONTINUE"]
    assert [b["post_checkpoint_gate"]["continue_permitted"] for b in blocks] == [
        True,
        True,
        False,
    ]
    assert all(b["post_checkpoint_gate"]["record_before_next_block"] for b in blocks)


# ---------------------------------------------------------------------------
# Stop conditions and C15 re-anchor
# ---------------------------------------------------------------------------


@amendment_required
def test_stop_conditions_present() -> None:
    amendment = amd.build_amendment(contract_dir=CONTRACT_DIR)
    ids = {s["id"] for s in amendment["stop_conditions"]}
    for required in (
        "stop.cumulative_format_hv_rate_sequential_cp_boundary",
        "stop.three_format_ok_hard_violations_one_step",
        "stop.reward_collapse_three_step_decline",
        "stop.group_reward_variance_collapse",
        "stop.runtime_identity_budget_failure",
    ):
        assert required in ids
    any_stop = amendment["any_stop_requires"]
    assert any_stop["preserve_evidence"] is True
    assert any_stop["publish_no_promoted_checkpoint"] is True
    assert any_stop["no_automatic_continuation"] is True


@amendment_required
def test_c15_reanchor_promotion_gate() -> None:
    amendment = amd.build_amendment(contract_dir=CONTRACT_DIR)
    promo = amendment["final_evaluation_and_promotion"]
    assert promo["two_comparisons_required"] is True
    assert promo["primary_causal"]["arms"] == ["C20-FWRP2 or C30-FWRP2", "C15-FWRP2"]
    assert promo["safety_re_anchor"]["arms"] == ["C20-FWRP2 or C30-FWRP2", "C15"]
    assert promo["c15_reanchor_hv_delta_max_pp"] == 0.5
    assert promo["c15_reanchor_format_min_delta_pp"] == 0.0
    assert "launder" in promo["no_laundering_rule"].lower()


# ---------------------------------------------------------------------------
# Supersession: direct-stop draft superseded, no active final verdict
# ---------------------------------------------------------------------------


@amendment_required
def test_supersession_record_pins_draft_hashes() -> None:
    record = amd.build_supersession_record(closure_dir=CLOSURE_DIR, measurement_dir=MEASUREMENT_DIR)
    assert record["status"] == amd.SUPERSESSION_STATUS
    drafts = record["superseded_closure_drafts"]
    assert set(drafts) == {"final_verdict.json", "worker_report.json"}
    fv = drafts["final_verdict.json"]
    assert fv["file_sha256"] == "1e3cde19d80f7fe91a7e21d5a2d929445c1a76efeec441b5cd060198e0c1f5ab"
    assert fv["self_hash"] == "a5d5f1fcdd341b3ee2b4d787e81c3abb281845cdc0f3c7efcc16653735627acf"
    assert fv["claimed_terminal"] == "PHASE6_EXIT_NOT_PROVEN_FINAL"
    wr = drafts["worker_report.json"]
    assert wr["file_sha256"] == "ee7ed38a2708522a6850300e1bf12e50b4748947b3ed415e802fabf4f3176d1b"
    assert wr["self_hash"] == "84b4ce239f09cc9eea0bf3350bdee506d29acd3ba398f6f21fdf30318c39ab7d"
    # The branch decision is preserved as a measurement fact, not an accepted closure.
    bd = record["preserved_measurement_fact"]["branch_decision.json"]
    assert bd["disposition"].startswith("PRESERVED_AS_MEASUREMENT_FACT")
    assert bd["acceptance_status"].startswith("MEASUREMENT_FACT_NOT_ACCEPTED_CLOSURE")
    assert record["active_decision_replacement"] == [
        amd.ACTIVE_DISPOSITION_PROMOTION,
        amd.ACTIVE_DISPOSITION_CUDA,
    ]


@amendment_required
def test_disposition_has_no_accepted_terminal() -> None:
    amendment_core = amd.build_amendment(contract_dir=CONTRACT_DIR)
    amendment = amd._with_self_hash(amendment_core, "amendment_self_sha256")
    disposition = amd.build_disposition(amendment)
    assert disposition["accepted_terminal"] is None
    assert disposition["promotion"] == amd.ACTIVE_DISPOSITION_PROMOTION
    assert disposition["cuda"] == amd.ACTIVE_DISPOSITION_CUDA
    assert disposition["cuda_authorized"] is False
    assert disposition["grpo_authorized"] is False


# ---------------------------------------------------------------------------
# Fail-closed: frozen contract drift
# ---------------------------------------------------------------------------


def test_amendment_fail_closed_on_contract_drift(tmp_path: Path) -> None:
    contract_dir = tmp_path / "contract"
    contract_dir.mkdir()
    (contract_dir / "gate_contract.json").write_text(json.dumps({"drifted": True}))
    (contract_dir / "cycle2_branches.json").write_text(json.dumps({"drifted": True}))
    with pytest.raises(amd.AmendmentError):
        amd.build_amendment(contract_dir=contract_dir)


def test_validate_amendment_rejects_threshold_rewrite() -> None:
    amendment = (
        amd.build_amendment(contract_dir=CONTRACT_DIR)
        if (CONTRACT_DIR / "gate_contract.json").is_file()
        else None
    )
    if amendment is None:
        pytest.skip("frozen contract not present")
    tampered = json.loads(json.dumps(amendment))
    tampered["precedence_and_scope"]["no_silent_threshold_rewrite"] = False
    with pytest.raises(amd.AmendmentError):
        amd.validate_amendment(tampered)


def test_validate_amendment_rejects_unauthorized_flags() -> None:
    amendment = (
        amd.build_amendment(contract_dir=CONTRACT_DIR)
        if (CONTRACT_DIR / "gate_contract.json").is_file()
        else None
    )
    if amendment is None:
        pytest.skip("frozen contract not present")
    for flag in ("cuda_authorized", "grpo_authorized", "commit_authorized", "push_authorized"):
        tampered = json.loads(json.dumps(amendment))
        tampered[flag] = True
        with pytest.raises(amd.AmendmentError):
            amd.validate_amendment(tampered)


def test_validate_amendment_rejects_protocol_cap_violation() -> None:
    amendment = (
        amd.build_amendment(contract_dir=CONTRACT_DIR)
        if (CONTRACT_DIR / "gate_contract.json").is_file()
        else None
    )
    if amendment is None:
        pytest.skip("frozen contract not present")
    # Sneak a C35 / 16-step / 1024-rollout hard max.
    tampered = json.loads(json.dumps(amendment))
    tampered["staged_protocol"]["hard_max"] = {
        "checkpoint": "C35-FWRP2",
        "outer_steps": 16,
        "rollouts": 1024,
    }
    with pytest.raises(amd.AmendmentError):
        amd.validate_amendment(tampered)


# ---------------------------------------------------------------------------
# Full write/verify round-trip + persisted evidence
# ---------------------------------------------------------------------------


@amendment_required
def test_amendment_rejects_report_metric_mutation_with_refreshed_self_hash(tmp_path: Path) -> None:
    import shutil

    measurement = tmp_path / "measurement"
    shutil.copytree(MEASUREMENT_DIR, measurement)
    report_path = measurement / "two_tier_report.json"
    report = json.loads(report_path.read_bytes())
    report.pop("report_self_sha256")
    report["tier2_tracked"]["absolute_hv"]["treatment"]["count"] = 14
    report_path.write_bytes(amd.canonical(amd._with_self_hash(report, "report_self_sha256")))
    with pytest.raises(amd.AmendmentError):
        amd.build_amendment(contract_dir=CONTRACT_DIR, measurement_dir=measurement)


@amendment_required
def test_write_and_verify_round_trip(tmp_path: Path) -> None:
    amendment_dir = tmp_path / "amendment"
    summary = amd.write_evidence(
        contract_dir=CONTRACT_DIR,
        closure_dir=CLOSURE_DIR,
        measurement_dir=MEASUREMENT_DIR,
        amendment_dir=amendment_dir,
    )
    assert summary["status"] == "PASS"
    assert summary["cuda_authorized"] is False
    assert summary["grpo_authorized"] is False
    assert summary["active_disposition"] == [
        amd.ACTIVE_DISPOSITION_PROMOTION,
        amd.ACTIVE_DISPOSITION_CUDA,
    ]
    result = amd.verify_evidence(
        contract_dir=CONTRACT_DIR,
        closure_dir=CLOSURE_DIR,
        measurement_dir=MEASUREMENT_DIR,
        amendment_dir=amendment_dir,
    )
    assert result["status"] == "PASS"

    # Tamper the amendment -> verify fails closed.
    path = amendment_dir / "owner_amendment_v1.json"
    payload = json.loads(path.read_bytes())
    payload["cuda_authorized"] = True
    path.write_text(json.dumps(payload))
    with pytest.raises(amd.AmendmentError):
        amd.verify_evidence(
            contract_dir=CONTRACT_DIR,
            closure_dir=CLOSURE_DIR,
            measurement_dir=MEASUREMENT_DIR,
            amendment_dir=amendment_dir,
        )


@amendment_required
def test_persisted_amendment_verifies() -> None:
    result = amd.verify_evidence(
        contract_dir=CONTRACT_DIR,
        closure_dir=CLOSURE_DIR,
        measurement_dir=MEASUREMENT_DIR,
        amendment_dir=AMENDMENT_DIR,
    )
    assert result["status"] == "PASS"
    assert result["active_disposition"] == [
        amd.ACTIVE_DISPOSITION_PROMOTION,
        amd.ACTIVE_DISPOSITION_CUDA,
    ]
