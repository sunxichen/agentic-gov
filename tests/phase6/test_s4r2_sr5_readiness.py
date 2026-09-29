"""Focused external tests for the Dev-only A7 SR5 readiness facts."""

from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path
from typing import Any, cast

import pytest
from phase6.art.train_grpo import GRPOTrainConfig, train_grpo
from phase6.s4r2_sr5_readiness import (
    ACCEPTED,
    SEGMENTS,
    SOURCE_SHARE_PLAN,
    SR5ProbeEvidence,
    SR5ReadinessError,
    SR5RuntimeConfig,
    SR6MechanicalContract,
    assert_sr5_runtime_guard,
    build_readiness_packet,
    classify_k8_admission,
    harder_reserve_status,
    readiness_candidate_rows,
    validate_l1_k32_decision,
    validate_sr6_mechanical_contract,
    write_dev_evidence,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_OVERLAY_ROOT = Path(
    "phase6/artifacts/s4r2_sr3_cuda_evidence/s4r2_sr3_k16_s1_recheck_20260720_101442"
)
_SR4_CONTRACT = Path(
    "phase6/artifacts/s4r2_sr4_amendment_evidence/canary_retention_gate_report.json"
)
_SCALE_CONTRACT = Path(
    "phase6/artifacts/s4r_scale_protocol_evidence/prospective_doubling_scale_contract.json"
)
_SCALE_SHA256 = "587318ec0daf4aa241cb2f067736d182698ad3f69c7e07849b142f5091fbfd0e"


def _sha(char: str) -> str:
    return char * 64


def _probe(bucket: tuple[str, str], success_count: int, *, k: int = 8) -> SR5ProbeEvidence:
    return SR5ProbeEvidence(
        bucket,
        cast(Any, k),
        success_count,
        ACCEPTED,
        _sha("a"),
        _sha("b") if k == 8 else _sha("c"),
    )


def _copy_frozen_inputs(destination: Path) -> None:
    for relative in (
        _OVERLAY_ROOT / "hashes.json",
        _OVERLAY_ROOT / "classification_k16_overlay/curriculum_manifest.jsonl",
        _OVERLAY_ROOT / "classification_k16_overlay/classification_summary.json",
        _OVERLAY_ROOT / "classification_k16_overlay/overlay_provenance.json",
        _SR4_CONTRACT,
        _SCALE_CONTRACT,
    ):
        source = _REPO_ROOT / relative
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def test_packet_records_exact_92_80_12_inventory_without_silent_admission() -> None:
    packet = build_readiness_packet()
    rows = readiness_candidate_rows()
    inventory = packet["raw_remediation_inventory"]

    assert inventory["raw_candidate_count"] == len(rows) == 92
    assert inventory["cell_count"] == 8
    assert inventory["in_scope_count"] == 80
    assert len(inventory["in_scope_cells"]) == 5
    assert inventory["finish_out_of_scope_count"] == 12
    assert len(inventory["finish_out_of_scope_cells"]) == 3
    assert inventory["silent_admission_forbidden"] is True
    assert sum(row["a7_generation_scope"] == "IN_SCOPE_80" for row in rows) == 80
    assert sum(row["a7_generation_scope"] == "OUT_OF_SCOPE_FINISH_12" for row in rows) == 12
    assert all(
        not row["effective_task_generated"] and not row["admitted_to_packet"] for row in rows
    )


def test_loader_fails_closed_on_pinned_raw_or_scale_contract_mutation(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _copy_frozen_inputs(source)
    assert build_readiness_packet(source)["raw_remediation_inventory"]["in_scope_count"] == 80

    raw_manifest = source / _OVERLAY_ROOT / "classification_k16_overlay/curriculum_manifest.jsonl"
    raw_manifest.write_text(raw_manifest.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(SR5ReadinessError, match="digest mismatch"):
        build_readiness_packet(source)

    source = tmp_path / "scale-mutation"
    _copy_frozen_inputs(source)
    scale_contract = source / _SCALE_CONTRACT
    contract = json.loads(scale_contract.read_text(encoding="utf-8"))
    contract["status"] = "MUTATED"
    scale_contract.write_text(json.dumps(contract), encoding="utf-8")
    with pytest.raises(SR5ReadinessError, match="H=50 scale contract"):
        build_readiness_packet(source)


def test_packet_is_truthful_readiness_documentation_not_executable_preflight() -> None:
    packet = build_readiness_packet()

    assert packet["schema_version"] == 4
    assert "no packet formation" in packet["scope"]
    assert packet["historical_input_lineage"]["historical_k16_overlay_rewritten"] is False
    assert packet["generation_admission_facts"]["generated_tasks_or_hashes_present"] is False
    assert packet["generation_admission_facts"]["harder_reserve"]["automatic_promotion"] is False
    assert packet["k_facts"]["gradient_group_k"] == 8
    assert packet["k_facts"]["active_target_k16_plan"] is False
    assert packet["k_facts"]["target_k32_plan"] is False
    assert packet["future_packet_requirements_not_preflight"]["step_shape"] == {
        "non_gradient_canary": 1,
        "training_groups": 7,
    }
    assert (
        packet["future_packet_requirements_not_preflight"]["immutable_source_shares"]
        == SOURCE_SHARE_PLAN
    )
    assert packet["future_packet_requirements_not_preflight"]["packet_changes_only_at"] == [
        "C15",
        "C30",
    ]
    assert (
        packet["future_packet_requirements_not_preflight"]["C50"]
        == "EVIDENCE_ONLY_NO_P3_NO_AUTOMATIC_C100"
    )
    assert packet["execution_facts"] == {
        "packet_formed": False,
        "generation_occurred": False,
        "provider_or_cuda_occurred": False,
        "probe_occurred": False,
        "training_occurred": False,
        "sft_occurred": False,
        "final_holdout_accessed": False,
    }


def test_c100_retains_full_hash_pinned_h50_scale_contract_reference() -> None:
    c100 = build_readiness_packet()["c100"]

    assert c100["authorized"] is False
    assert c100["h50_scale_contract_reference"] == {
        "path": str(_SCALE_CONTRACT),
        "sha256": _SCALE_SHA256,
        "contract_id": "phase6-s4r-prospective-doubling-scale",
        "expected_status": "OWNER_CONFIRMED_GOVERNANCE_ONLY",
        "actual_status": "OWNER_CONFIRMED_GOVERNANCE_ONLY",
    }


@pytest.mark.parametrize(
    ("success_count", "expected"),
    [
        (0, "NON_GRADIENT"),
        (1, "NON_GRADIENT"),
        (2, "GRADIENT_ELIGIBLE"),
        (6, "GRADIENT_ELIGIBLE"),
        (7, "MONITORING_ONLY"),
        (8, "MONITORING_ONLY"),
    ],
)
def test_only_accepted_effective_k8_facts_have_a7_gradient_eligibility(
    success_count: int, expected: str
) -> None:
    bucket = ("loan_repayment_query", "Escalate")
    assert classify_k8_admission(_probe(bucket, success_count)) == expected
    with pytest.raises(SR5ReadinessError, match="gradient eligibility"):
        classify_k8_admission(_probe(bucket, 1, k=32))


def test_harder_reserve_stays_candidate_only_even_with_k8_gradient_range() -> None:
    bucket = ("loan_repayment_query", "Escalate")
    assert harder_reserve_status(_probe(bucket, 3)) == (
        "CANDIDATE_ONLY_REQUIRES_LATER_EXPLICIT_HASH_BOUND_PACKET_DECISION"
    )


def test_k32_is_l1_only_nontraining_and_never_a_target_or_k16_route() -> None:
    bucket = ("loan_repayment_query", "Escalate")
    assert (
        validate_l1_k32_decision(
            level="L1",
            is_easiest_effective_l1=True,
            k8=_probe(bucket, 0),
            k32=_probe(bucket, 0, k=32),
        )
        == "MAY_SEPARATELY_PROPOSE_SR5C"
    )
    assert (
        validate_l1_k32_decision(
            level="L1",
            is_easiest_effective_l1=True,
            k8=_probe(bucket, 0),
            k32=_probe(bucket, 1, k=32),
        )
        == "NO_AUTOMATIC_BOOSTER"
    )
    with pytest.raises(SR5ReadinessError, match="only for the easiest effective L1"):
        validate_l1_k32_decision(
            level="Target",
            is_easiest_effective_l1=False,
            k8=_probe(bucket, 0),
            k32=_probe(bucket, 0, k=32),
        )
    with pytest.raises(SR5ReadinessError, match="non-training"):
        validate_l1_k32_decision(
            level="L1",
            is_easiest_effective_l1=True,
            k8=_probe(bucket, 0),
            k32=_probe(bucket, 0, k=32),
            trains_model=True,
        )


def test_segments_are_documented_as_immutable_and_c50_is_evidence_only() -> None:
    documented = build_readiness_packet()["future_packet_requirements_not_preflight"]["segments"]
    assert documented == {
        packet: {"start": start, "end": end, "immutable": True}
        for packet, (start, end) in SEGMENTS.items()
    }
    assert build_readiness_packet()["c100"]["authorized"] is False


def test_sr6_is_separate_c0_based_k8_mechanical_validation() -> None:
    validate_sr6_mechanical_contract(SR6MechanicalContract("C0", 10, 8, False))
    with pytest.raises(SR5ReadinessError, match="separate C0-based"):
        validate_sr6_mechanical_contract(SR6MechanicalContract("C10", 10, 8, True))


def test_runtime_activation_with_valid_looking_digest_is_unconditionally_blocked_before_art(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_digest = "0" * 64
    with pytest.raises(TypeError, match="accepted_curriculum_packet_sha256"):
        SR5RuntimeConfig(enabled=True, accepted_curriculum_packet_sha256=fake_digest)  # type: ignore[call-arg]
    with pytest.raises(SR5ReadinessError, match="Dev-only"):
        assert_sr5_runtime_guard(SR5RuntimeConfig(enabled=True), actual_gradient_group_k=8)
    with pytest.raises(SR5ReadinessError, match="mixed-K"):
        assert_sr5_runtime_guard(SR5RuntimeConfig(enabled=True, gradient_group_k=16))

    registered = False

    async def unexpected_register(*_args: Any, **_kwargs: Any) -> Any:
        nonlocal registered
        registered = True
        raise AssertionError("ART registration must not occur")

    monkeypatch.setattr("phase6.art.train_grpo.register_model_with_backend", unexpected_register)
    with pytest.raises(SR5ReadinessError, match="Dev-only"):
        asyncio.run(
            train_grpo(
                model_config=cast(Any, object()),
                backend_config=cast(Any, object()),
                train_config=GRPOTrainConfig(
                    group_size_k=8,
                    sr5_runtime=SR5RuntimeConfig(enabled=True),
                ),
                simulator=object(),
                reward_clients=cast(Any, object()),
            )
        )
    assert registered is False


def test_evidence_regeneration_is_byte_deterministic(tmp_path: Path) -> None:
    first = write_dev_evidence(tmp_path / "first")
    second = write_dev_evidence(tmp_path / "second")
    assert first["packet"].read_bytes() == second["packet"].read_bytes()
    assert first["candidates"].read_bytes() == second["candidates"].read_bytes()
