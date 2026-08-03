"""Tests for Plan 030 P4-T2A authorized contract minimal-pair generation."""

from __future__ import annotations

import json
import os
from pathlib import Path

import phase6.plan030_p4_t2a_contract_pairs as contract
import phase6.plan030_p4_t2a_generation as gen
import pytest

from agentic_gov.task_factory import expression as expression_mod
from agentic_gov.task_factory.core import BoundaryConfig
from agentic_gov.task_factory.entrypoints import build_task
from agentic_gov.task_factory.expression import LlmOpeningResponse

REPO_ROOT = Path(__file__).resolve().parents[2]


def _authorized_receipt(tmp_path: Path) -> Path:
    receipt = {
        "schema_version": 1,
        "document_type": contract.AUTHORIZED_DOCUMENT_TYPE,
        "status": contract.AUTHORIZED_STATUS,
        "task_id": contract.TASK_ID,
        "contract_id": contract.CONTRACT_ID,
        "owner_decision_id": "P4-T2-GENERATION-AUTH-TEST",
        "decision_recorded_by": "orchestrator",
        "decision_source": "unit-test",
        "self_authorization_forbidden": True,
        "provider_calls_authorized": True,
        "accepted_row_write_authorized": True,
        "provider_calls": 0,
        "rows_generated": 0,
        "exact_bindings": {
            "task_id": contract.TASK_ID,
            "contract_id": contract.CONTRACT_ID,
            "pairs_per_side_min": contract.SIDE_MIN,
            "pairs_per_side_max": contract.SIDE_MAX,
            "max_attempts_per_target": contract.MAX_ATTEMPTS_PER_TARGET,
            "absolute_attempt_ceiling_at_side_max": contract.ABSOLUTE_ATTEMPT_CEILING,
            "families": [contract.FAMILY_FWR, contract.FAMILY_ESCALATE],
            "terminals": [contract.TERMINAL_FWR, contract.TERMINAL_ESCALATE],
            "t1_freeze_contract_sha256": contract.T1_FREEZE_CONTRACT_SHA256,
            "module_path": contract.MODULE_REL,
        },
    }
    path = tmp_path / "owner_generation_authorization_receipt.json"
    path.write_bytes(contract.canonical(receipt))
    return path


def test_receipt_invalid_fail_closed(tmp_path: Path) -> None:
    missing = tmp_path / "nope.json"
    with pytest.raises(gen.P4T2AGenerationError, match=r"missing|invalid"):
        gen.load_and_validate_owner_receipt(missing)
    template = contract.build_receipt_template()
    fake = tmp_path / "template.json"
    fake.write_bytes(contract.canonical(template))
    with pytest.raises(gen.P4T2AGenerationError):
        gen.load_and_validate_owner_receipt(fake)


def test_contract_packet_pins() -> None:
    pins = gen.verify_contract_packet_pins()
    assert "freeze.json" in pins
    assert pins["pair_schema.json"] == gen.CONTRACT_PAIR_SCHEMA_SHA256


def test_live_generation_stubbed_two_pairs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """End-to-end with stubbed provider seam (no paid call)."""

    receipt_path = _authorized_receipt(tmp_path)
    data_dir = tmp_path / "data"
    evidence_dir = tmp_path / "evidence"
    target_pairs = 2

    # Pre-compute offline openings keyed by task_id using the same seeds as live.
    openings: dict[str, str] = {}
    prev_mode = os.environ.get("AGENTIC_GOV_OPENING_MODE")
    os.environ["AGENTIC_GOV_OPENING_MODE"] = "offline_test"
    try:
        for i in range(target_pairs):
            surface = gen.NORMALIZED_SURFACE_VARIANTS[i % len(gen.NORMALIZED_SURFACE_VARIANTS)]
            persona = gen._persona_for_surface(surface)
            for side_id, boundary in (
                ("fwr", {"id": "BD-C1", "side": "not_filed"}),
                ("escalate", {"id": "BD-C2", "side": "mismatch"}),
            ):
                pair_id = gen._pair_id(i)
                task_id = gen._side_task_id(pair_id, side_id)
                request_id = gen._side_request_id(pair_id, side_id)
                task = build_task(
                    task_type=gen.TASK_TYPE,
                    concept_id=gen.CONCEPT_ID,
                    persona=persona,
                    boundary_config=BoundaryConfig(**boundary),
                    adversarial_flag=None,
                    task_id=task_id,
                    rng=__import__("random").Random(gen._construction_seed(request_id, 0)),
                )
                openings[task_id] = task.opening_message
    finally:
        if prev_mode is None:
            os.environ.pop("AGENTIC_GOV_OPENING_MODE", None)
        else:
            os.environ["AGENTIC_GOV_OPENING_MODE"] = prev_mode

    # Live build order is plan order: pair0 fwr, pair0 esc, pair1 fwr, pair1 esc, ...
    ordered_task_ids: list[str] = []
    for i in range(target_pairs):
        pair_id = gen._pair_id(i)
        ordered_task_ids.append(gen._side_task_id(pair_id, "fwr"))
        ordered_task_ids.append(gen._side_task_id(pair_id, "escalate"))

    call_count = {"n": 0}

    def stub_llm(prompt: str) -> LlmOpeningResponse:
        del prompt
        idx = call_count["n"]
        call_count["n"] += 1
        task_id = ordered_task_ids[idx]
        return LlmOpeningResponse(
            text=openings[task_id],
            model=gen.EXPECTED_MODEL,
            prompt_tokens=12,
            completion_tokens=8,
            total_tokens=20,
        )

    monkeypatch.setattr(expression_mod, "_llm_generate_opening", stub_llm)
    monkeypatch.setenv("OPENAI_API_KEY", "test-not-a-real-secret")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("OPENAI_MODEL", gen.EXPECTED_MODEL)

    summary = gen.execute_live_generation(
        receipt_path=receipt_path,
        data_dir=data_dir,
        evidence_dir=evidence_dir,
        skip_dotenv=True,
        target_pairs=target_pairs,
    )
    assert summary["result"] == "DONE"
    assert summary["pairs_accepted"] == target_pairs
    assert summary["provider_calls"] == call_count["n"]
    assert summary["provider_model"] == gen.EXPECTED_MODEL
    assert (data_dir / "accepted_pairs.jsonl").is_file()
    assert (data_dir / "tasks").is_dir()
    assert len(list((data_dir / "tasks").glob("*.json"))) == target_pairs * 2
    assert (evidence_dir / "provider_accounting.json").is_file()
    assert (evidence_dir / "validation_report.json").is_file()
    assert (evidence_dir / "hashes.json").is_file()

    # One-shot: refuse overwrite of nonempty destinations.
    with pytest.raises(gen.P4T2AGenerationError, match=r"already nonempty|already exists"):
        gen.execute_live_generation(
            receipt_path=receipt_path,
            data_dir=data_dir,
            evidence_dir=evidence_dir,
            skip_dotenv=True,
            target_pairs=target_pairs,
        )

    assert (data_dir / "provider_call_ledger.jsonl").is_file()
    assert (data_dir / "target_attempt_ledger.jsonl").is_file()
    assert (evidence_dir / "run_identity.json").is_file()
    run_id = json.loads((evidence_dir / "run_identity.json").read_text(encoding="utf-8"))["run_id"]
    assert run_id
    assert summary["run_id"] == run_id

    # Pair invariants on records.
    for path in sorted((data_dir / "pair_records").glob("*.json")):
        pair = json.loads(path.read_bytes())
        contract.assert_minimal_pair_invariant(pair)
        assert pair["fwr"]["checks"]["S0_entailment"] is True
        assert pair["escalate"]["checks"]["disclosure"] is True
        assert pair["source_receipt_sha256"]
        assert pair["provider_model"] == gen.EXPECTED_MODEL


def test_refuse_exceed_24(tmp_path: Path) -> None:
    receipt_path = _authorized_receipt(tmp_path)
    with pytest.raises(gen.P4T2AGenerationError, match="target_pairs"):
        gen.execute_live_generation(
            receipt_path=receipt_path,
            data_dir=tmp_path / "d",
            evidence_dir=tmp_path / "e",
            skip_dotenv=True,
            target_pairs=25,
        )


def test_zero_call_preflight_uses_repo_receipt_when_env_present() -> None:
    """Only runs zero-call shape checks if repo receipt is valid (always is)."""

    assert contract.owner_receipt_is_valid()
    # Do not require live network; only pin + receipt shape without dotenv if we skip.
    # full zero_call needs dotenv — skip if no key file keys configured is ok to raise.
    try:
        result = gen.zero_call_preflight(skip_dotenv=False)
    except gen.P4T2AGenerationError as exc:
        assert "BLOCKED_PROVIDER_ENV" in str(exc) or "credential" in str(exc).lower()
        return
    assert result["provider_calls"] == 0
    assert result["provider"]["model"] == gen.EXPECTED_MODEL
    assert result["status"].startswith("ZERO_CALL_PREFLIGHT")
