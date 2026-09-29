"""CPU + receipt-gated live regression tests for Plan 030 P3-T3 FWR patch."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import phase6.plan030_p3_fwr_patch as patch
import pytest
from phase6.plan030_p3_contract import (
    BOARD_GOVERNANCE_RED_LINE_MARKDOWN,
    CORRECTED_LIVE_POLICY_IDENTITY,
    PARENT_SEMANTIC_FAMILIES,
)

from agentic_gov.task_factory.expression import LlmOpeningResponse


def _write_authorized_receipt(
    path: Path,
    *,
    freeze: dict[str, object],
    offline: dict[str, object],
    owner_decision_id: str = "owner-decision-test-001",
    decision_source: str = "unit-test owner authorization",
) -> Path:
    content = patch.build_authorization_receipt_content(
        freeze=freeze,
        offline=offline,
        owner_decision_id=owner_decision_id,
        decision_source=decision_source,
    )
    path.write_bytes(patch._canonical(content))
    return path


def test_slot_table_exact_144_and_six_strata() -> None:
    slots = patch.build_slot_table()
    assert len(slots) == 144
    family_counts = Counter(row["semantic_family_id"] for row in slots)
    stratum_counts = Counter(row["training_stratum_id"] for row in slots)
    assert dict(family_counts) == {family: 48 for family in PARENT_SEMANTIC_FAMILIES}
    assert len(stratum_counts) == 6
    assert all(count == 24 for count in stratum_counts.values())
    assert all(row["expected_terminal_action"] == "FinishWithRefusal" for row in slots)
    second = [
        row
        for row in slots
        if row["training_stratum_id"] == "no_active_loan__surface_dialogue_variant"
    ]
    assert len(second) == 24
    assert all(row["stratum_kind"] == "surface_dialogue_variant" for row in second)


def test_freeze_exact_allocation_and_live_flag() -> None:
    freeze = patch.build_request_freeze()
    assert freeze["program"] == patch.PROGRAM
    assert len(freeze["requests"]) == 144
    assert freeze["provider"]["model"] == "deepseek-v4-flash"
    assert freeze["provider"]["absolute_live_attempt_ceiling"] == 432
    assert freeze["provider"]["live_execution_implemented_here"] is True
    assert freeze["provider"]["offline_fallback"] is False
    assert freeze["structural_boundary"]["accepted_trajectories_written"] is False
    assert tuple(freeze["governance_red_lines_verbatim"]) == BOARD_GOVERNANCE_RED_LINE_MARKDOWN
    family_counts = Counter(row["semantic_family_id"] for row in freeze["requests"])
    assert dict(family_counts) == {family: 48 for family in PARENT_SEMANTIC_FAMILIES}
    assert all(row["old_template_hits"] == [] for row in freeze["requests"])
    for recipe in patch.STRATUM_RECIPES:
        assert freeze["surface_diversity"][recipe.training_stratum_id] >= 4
    patch.validate_request_freeze(freeze)


def test_freeze_deterministic_rebuild() -> None:
    first = patch.build_request_freeze()
    second = patch.build_request_freeze()
    assert patch._canonical(first) == patch._canonical(second)


def test_offline_preflight_zero_call_not_paid(tmp_path: Path) -> None:
    freeze = patch.build_request_freeze()
    report = patch.build_offline_preflight_report(freeze)
    assert report["status"] == patch.OFFLINE_STATUS
    assert report["provider_calls"] == 0
    assert report["generated_trajectory_bundle_written"] is False
    assert report["request_count"] == 144

    data_dir = tmp_path / "data"
    evidence_dir = tmp_path / "evidence"
    written = patch.write_cpu_prep(data_dir=data_dir, evidence_dir=evidence_dir)
    assert "request_freeze_sha256" in written
    assert (evidence_dir / "receipt_template.json").is_file()
    assert (evidence_dir / "authorization_receipt_schema.json").is_file()
    assert not (data_dir / "tasks").exists()
    verified = patch.verify_cpu_prep(data_dir=data_dir, evidence_dir=evidence_dir)
    assert verified["status"] == "PASS"
    assert verified["live_execution_implemented_here"] is True


def test_receipt_template_rejected_and_forged_partial_rejected(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    evidence_dir = tmp_path / "evidence"
    patch.write_cpu_prep(data_dir=data_dir, evidence_dir=evidence_dir)
    freeze_path = evidence_dir / "request_freeze.json"
    offline_path = evidence_dir / "offline_preflight.json"
    template_path = evidence_dir / "receipt_template.json"

    with pytest.raises(patch.P3FwrPatchError, match=r"template|not owner authorization"):
        patch.require_live_authorization(
            template_path, freeze_path=freeze_path, offline_path=offline_path
        )

    _, freeze = patch._read_json_bytes(freeze_path)
    _, offline = patch._read_json_bytes(offline_path)
    good = patch.build_authorization_receipt_content(
        freeze=freeze,
        offline=offline,
        owner_decision_id="owner-decision-test-001",
        decision_source="unit-test owner authorization",
    )

    # Forged partial: only freeze/offline hashes + authorized status.
    partial = {
        "status": patch.AUTHORIZED_STATUS,
        "document_type": patch.AUTHORIZED_DOCUMENT_TYPE,
        "exact_bindings": {
            "request_freeze_sha256": good["exact_bindings"]["request_freeze_sha256"],
            "offline_preflight_sha256": good["exact_bindings"]["offline_preflight_sha256"],
        },
        "provider": {"model": "deepseek-v4-flash"},
    }
    partial_path = tmp_path / "partial.json"
    partial_path.write_bytes(patch._canonical(partial))
    with pytest.raises(patch.P3FwrPatchError, match=r"exact deterministic|forged|partial|drift"):
        patch.require_live_authorization(
            partial_path, freeze_path=freeze_path, offline_path=offline_path
        )

    # Wrong status
    bad_status = dict(good)
    bad_status["status"] = "AUTHORIZED_SOMETHING_ELSE"
    bad_path = tmp_path / "bad-status.json"
    bad_path.write_bytes(patch._canonical(bad_status))
    with pytest.raises(patch.P3FwrPatchError, match=r"status|exact"):
        patch.require_live_authorization(
            bad_path, freeze_path=freeze_path, offline_path=offline_path
        )

    # Wrong model
    bad_model = json.loads(patch._canonical(good))
    bad_model["provider"] = dict(bad_model["provider"])
    bad_model["provider"]["model"] = "deepseek-v3"
    bad_model_path = tmp_path / "bad-model.json"
    bad_model_path.write_bytes(patch._canonical(bad_model))
    with pytest.raises(patch.P3FwrPatchError, match=r"exact deterministic|model"):
        patch.require_live_authorization(
            bad_model_path, freeze_path=freeze_path, offline_path=offline_path
        )

    # Wrong ceiling
    bad_ceil = json.loads(patch._canonical(good))
    bad_ceil["provider"] = dict(bad_ceil["provider"])
    bad_ceil["provider"]["absolute_live_attempt_ceiling"] = 999
    bad_ceil_path = tmp_path / "bad-ceil.json"
    bad_ceil_path.write_bytes(patch._canonical(bad_ceil))
    with pytest.raises(patch.P3FwrPatchError, match=r"exact deterministic|ceiling"):
        patch.require_live_authorization(
            bad_ceil_path, freeze_path=freeze_path, offline_path=offline_path
        )

    # Wrong freeze hash binding
    bad_hash = json.loads(patch._canonical(good))
    bad_hash["exact_bindings"] = dict(bad_hash["exact_bindings"])
    bad_hash["exact_bindings"]["request_freeze_sha256"] = "0" * 64
    bad_hash_path = tmp_path / "bad-hash.json"
    bad_hash_path.write_bytes(patch._canonical(bad_hash))
    with pytest.raises(patch.P3FwrPatchError, match=r"exact deterministic|binding|forged"):
        patch.require_live_authorization(
            bad_hash_path, freeze_path=freeze_path, offline_path=offline_path
        )


def test_generator_source_drift_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data_dir = tmp_path / "data"
    evidence_dir = tmp_path / "evidence"
    patch.write_cpu_prep(data_dir=data_dir, evidence_dir=evidence_dir)
    freeze_path = evidence_dir / "request_freeze.json"
    offline_path = evidence_dir / "offline_preflight.json"
    _, freeze = patch._read_json_bytes(freeze_path)
    _, offline = patch._read_json_bytes(offline_path)
    receipt_path = _write_authorized_receipt(
        tmp_path / "receipt.json", freeze=freeze, offline=offline
    )

    monkeypatch.setattr(
        patch,
        "generator_identity",
        lambda root=None: {
            **freeze["generator_identity"],
            "generator_sha256": "f" * 64,
        },
    )
    with pytest.raises(patch.P3FwrPatchError, match=r"generator|drift|exact"):
        patch.require_live_authorization(
            receipt_path, freeze_path=freeze_path, offline_path=offline_path
        )


def test_provider_construction_cannot_precede_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dotenv/provider must not run before strict receipt verification."""

    calls: list[str] = []

    def boom_dotenv(path: Path) -> None:
        calls.append(f"dotenv:{path}")
        raise AssertionError("dotenv must not be called before receipt rejection")

    monkeypatch.setattr(patch, "_load_dotenv", boom_dotenv)
    data_dir = tmp_path / "data"
    evidence_dir = tmp_path / "evidence"
    patch.write_cpu_prep(data_dir=data_dir, evidence_dir=evidence_dir)
    with pytest.raises(patch.P3FwrPatchError, match=r"template|authorization|missing"):
        patch.zero_call_preflight(evidence_dir / "receipt_template.json")
    assert calls == []


def test_write_refuses_different_bytes(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    evidence_dir = tmp_path / "evidence"
    patch.write_cpu_prep(data_dir=data_dir, evidence_dir=evidence_dir)
    path = evidence_dir / "request_freeze.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["scope"] = "tampered"
    path.write_bytes(patch._canonical(payload))
    with pytest.raises(patch.P3FwrPatchError, match="refusing to overwrite"):
        patch.write_cpu_prep(data_dir=data_dir, evidence_dir=evidence_dir)


def test_upstream_pins_and_collision_blocklist() -> None:
    pins = patch.verify_upstream_pins()
    assert pins["not_modified"] is True
    assert pins["corrected_live_policy_identity"] == CORRECTED_LIVE_POLICY_IDENTITY
    blocklist = patch.load_collision_blocklist()
    assert "sr6s2min_016" in blocklist["blocked_task_ids"]
    freeze = patch.build_request_freeze()
    frozen_tasks = {row["task_id"] for row in freeze["requests"]}
    frozen_fams = {row["metadata_family_id"] for row in freeze["requests"]}
    assert not (frozen_tasks & set(blocklist["blocked_task_ids"]))
    assert not (frozen_fams & set(blocklist["blocked_family_ids"]))


def test_byte_identical_write_twice(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    evidence_dir = tmp_path / "evidence"
    first = patch.write_cpu_prep(data_dir=data_dir, evidence_dir=evidence_dir)
    initial = {
        path.name: path.read_bytes()
        for path in sorted(evidence_dir.iterdir())
        if path.is_file() and path.name not in {"manifest.json", "hashes.json"}
    }
    second = patch.write_cpu_prep(data_dir=data_dir, evidence_dir=evidence_dir)
    assert first == second
    for name, payload in initial.items():
        assert (evidence_dir / name).read_bytes() == payload


def test_materialize_golden_teacher_trajectory_field_contract() -> None:
    freeze = patch.build_request_freeze()
    request = freeze["requests"][0]
    slots = {row["request_id"]: row for row in patch.build_slot_table()}
    slot = slots[str(request["request_id"])]
    with patch._offline_factory():
        task, _meta = patch._build_offline_task(slot, attempt=int(request["offline_attempt_index"]))
        # Force frozen persona/seed identity used in freeze.
        construction_seed = int(request["construction_rng_seed"])
        persona = dict(request["recipe"]["persona"])
        from agentic_gov.hard_instance_generator import _apply_hard_metadata
        from agentic_gov.task_factory.entrypoints import build_task, validate_task_instance
        from agentic_gov.task_factory.golden import generate_golden_final_state

        task = build_task(
            task_type=str(slot["task_type"]),
            concept_id=str(slot["concept_id"]),
            persona=persona,
            boundary_config=patch._boundary_config(slot["boundary"]),
            adversarial_flag=None,
            task_id=str(slot["task_id"]),
            rng=__import__("random").Random(construction_seed),
        )
        task.golden_final_state = generate_golden_final_state(task)
        validate_task_instance(task)
        spec = patch._hard_spec_for_slot(slot, persona=persona)
        task = _apply_hard_metadata(task, spec=spec, opening_model=None)
        validate_task_instance(task)
        trajectory, reward, evidence = patch.materialize_golden_teacher_trajectory(
            task, semantic_family_id=str(request["semantic_family_id"])
        )
    assert trajectory.turns
    assert any(getattr(t, "role", None) == "tool" for t in trajectory.turns)
    analysis_open = "<" + chr(116) + "hink>"
    assert any(
        getattr(t, "role", None) == "assistant"
        and analysis_open in getattr(t, "content", "")
        for t in trajectory.turns
    )
    assert reward.get("hard_violation") is not True
    assert evidence["no_write_verified"] is True
    assert evidence["teacher_consumed_messages_and_tools"]
    fake_opening = {
        "mode": "llm_required",
        "source": "llm",
        "model": "deepseek-v4-flash",
        "cache_hit": False,
        "fallback_used": False,
        "llm_attempt_count": 1,
        "attempts": [
            {
                "source": "llm",
                "index": 1,
                "prompt_tokens": 1,
                "completion_tokens": 1,
                "total_tokens": 2,
            }
        ],
        "opening_message": task.opening_message,
    }
    row = patch._build_accepted_row(
        request=request,
        task=task,
        trajectory=trajectory,
        opening=fake_opening,
        reward=reward,
        evidence=evidence,
        freeze_sha=patch._sha(patch._canonical(freeze)),
    )
    patch._assert_accepted_row_contract(row)


def test_live_path_resume_ceiling_and_no_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stubbed one-request live cycle: accept, resume, reject overwrite, attempt ceiling."""

    # Build a one-request freeze by taking first frozen request and wrapping metadata.
    full_freeze = patch.build_request_freeze()
    request = full_freeze["requests"][0]
    freeze = {
        **full_freeze,
        "requests": [request],
        "allocation": {
            **full_freeze["allocation"],
            "request_count": 1,
            "family_counts": {request["semantic_family_id"]: 1},
            "stratum_counts": {request["training_stratum_id"]: 1},
            "rows_per_family": 1,
            "rows_per_stratum": 1,
        },
        "surface_diversity": {request["training_stratum_id"]: 1},
    }
    offline = {
        "schema_version": 1,
        "program": patch.PROGRAM,
        "stage": patch.STAGE,
        "task_id": patch.TASK_ID,
        "status": patch.OFFLINE_STATUS,
        "request_freeze_sha256": patch._sha(patch._canonical(freeze)),
        "request_count": 1,
        "provider_calls": 0,
        "generated_trajectory_bundle_written": False,
        "offline_task_factory_construction_count": 1,
        "family_counts": {request["semantic_family_id"]: 1},
        "stratum_counts": {request["training_stratum_id"]: 1},
        "terminal_counts": {"FinishWithRefusal": 1},
        "path_decision": "C1_LIVE_FLASH_FWR_PATCH",
        "opening_mode_if_later_authorized": "llm_required",
        "model_if_later_authorized": patch.EXPECTED_MODEL,
        "absolute_live_attempt_ceiling": 3,
        "rows": [],
        "not_paid_output": True,
        "not_provider_authorization": True,
        "not_k8": True,
        "not_training": True,
        "not_cuda": True,
    }
    data_dir = tmp_path / "live-data"
    evidence_dir = tmp_path / "live-evidence"
    freeze_path = evidence_dir / "request_freeze.json"
    offline_path = evidence_dir / "offline_preflight.json"
    evidence_dir.mkdir(parents=True)
    freeze_path.write_bytes(patch._canonical(freeze))
    offline_path.write_bytes(patch._canonical(offline))

    monkeypatch.setattr(patch, "REQUEST_COUNT", 1)
    monkeypatch.setattr(patch, "ABSOLUTE_ATTEMPT_CEILING", 3)
    monkeypatch.setattr(patch, "ROWS_PER_FAMILY", 1)
    monkeypatch.setattr(patch, "ROWS_PER_STRATUM", 1)
    monkeypatch.setattr(patch, "validate_request_freeze", lambda *a, **k: None)
    monkeypatch.setattr(
        patch,
        "_receipt_allocation",
        lambda: {
            "request_count": 1,
            "family_counts": {request["semantic_family_id"]: 1},
            "stratum_counts": {request["training_stratum_id"]: 1},
            "expected_terminal_action": "FinishWithRefusal",
            "governed_role": "patch_train",
        },
    )
    # Keep generator/upstream binding checks working.
    monkeypatch.setattr(
        patch,
        "_receipt_bindings",
        lambda **kwargs: {
            "request_freeze_sha256": patch._sha(patch._canonical(freeze)),
            "offline_preflight_sha256": patch._sha(patch._canonical(offline)),
            "generator_sha256": freeze["generator_identity"]["generator_sha256"],
            "contract_module_sha256": freeze["generator_identity"]["contract_module_sha256"],
            "p3_t2_contract_freeze_sha256": patch.CONTRACT_FREEZE_SHA256,
            "corrected_live_policy_identity": CORRECTED_LIVE_POLICY_IDENTITY,
            "upstream_pins": freeze["upstream_pins"],
            "generator_identity": freeze["generator_identity"],
        },
    )

    receipt_path = _write_authorized_receipt(
        tmp_path / "receipt.json", freeze=freeze, offline=offline
    )

    # Avoid build_slot_table() which depends on full 144-slot constants.
    construction_seed = int(request["construction_rng_seed"])
    persona = dict(request["recipe"]["persona"])
    with patch._offline_factory():
        from agentic_gov.task_factory.entrypoints import build_task
        from agentic_gov.task_factory.golden import generate_golden_final_state

        offline_task = build_task(
            task_type=str(request["cell"]["task_type"]),
            concept_id=str(request["recipe"]["concept_id"]),
            persona=persona,
            boundary_config=patch._boundary_config(request["recipe"]["boundary"]),
            adversarial_flag=None,
            task_id=str(request["task_id"]),
            rng=__import__("random").Random(construction_seed),
        )
        offline_task.golden_final_state = generate_golden_final_state(offline_task)
        opening_text = offline_task.opening_message

    def stub_llm(prompt: str) -> LlmOpeningResponse:
        del prompt
        return LlmOpeningResponse(
            text=opening_text,
            model=patch.EXPECTED_MODEL,
            prompt_tokens=11,
            completion_tokens=7,
            total_tokens=18,
        )

    from agentic_gov.task_factory import expression as expression_mod

    monkeypatch.setattr(expression_mod, "_llm_generate_opening", stub_llm)
    monkeypatch.setenv("OPENAI_API_KEY", "test-not-a-real-secret")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("OPENAI_MODEL", patch.EXPECTED_MODEL)

    summary = patch.execute_live_generation(
        receipt_path=receipt_path,
        data_dir=data_dir,
        evidence_dir=evidence_dir,
        freeze_path=freeze_path,
        offline_path=offline_path,
        skip_dotenv=True,
    )
    assert summary["accepted_count"] == 1
    assert summary["rejected_count"] == 0
    assert (data_dir / "tasks" / f"{request['task_id']}.json").is_file()
    assert (data_dir / "trajectories" / f"{request['task_id']}.json").is_file()
    assert (data_dir / "generation_manifest.jsonl").is_file()
    assert (data_dir / "accepted_trajectories.jsonl").is_file()
    row = json.loads((data_dir / "accepted_trajectories.jsonl").read_text(encoding="utf-8"))
    patch._assert_accepted_row_contract(row)

    # Resume complete run is idempotent / deterministic.
    summary2 = patch.execute_live_generation(
        receipt_path=receipt_path,
        data_dir=data_dir,
        evidence_dir=evidence_dir,
        freeze_path=freeze_path,
        offline_path=offline_path,
        skip_dotenv=True,
    )
    assert summary2["accepted_trajectories_sha256"] == summary["accepted_trajectories_sha256"]

    # No overwrite of accepted task.
    with pytest.raises(patch.P3FwrPatchError, match="overwrite"):
        patch._persist_terminal_request(
            data_dir,
            {
                "schema_version": 1,
                "request_id": request["request_id"],
                "request_sha256": patch._sha(patch._canonical(request)),
                "state": "ACCEPTED",
                "task_id": request["task_id"],
            },
        )

    # Attempt ceiling: extra journal rows beyond absolute ceiling fail closed.
    attempts_dir = data_dir / "attempts" / "extra"
    attempts_dir.mkdir(parents=True, exist_ok=True)
    for i in range(3):
        (attempts_dir / f"attempt-{i:02d}.json").write_bytes(
            patch._canonical(
                {
                    "schema_version": 1,
                    "request_id": "extra",
                    "attempt_index": i + 1,
                    "source": "llm",
                    "outcome": "RESPONSE",
                    "model": patch.EXPECTED_MODEL,
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "total_tokens": 2,
                    "raw_response_sha256": "a" * 64,
                    "secret_redaction": "NO_SECRET_HEADER_OR_ENV_VALUE_PERSISTED",
                }
            )
        )
    with pytest.raises(patch.P3FwrPatchError, match="attempt journal exceeds"):
        patch._attempt_count(data_dir)


def test_malformed_provider_invalid_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    full_freeze = patch.build_request_freeze()
    request = full_freeze["requests"][0]
    freeze = {
        **full_freeze,
        "requests": [request],
        "allocation": {
            **full_freeze["allocation"],
            "request_count": 1,
            "family_counts": {request["semantic_family_id"]: 1},
            "stratum_counts": {request["training_stratum_id"]: 1},
            "rows_per_family": 1,
            "rows_per_stratum": 1,
        },
    }
    offline = {
        "schema_version": 1,
        "program": patch.PROGRAM,
        "stage": patch.STAGE,
        "task_id": patch.TASK_ID,
        "status": patch.OFFLINE_STATUS,
        "request_freeze_sha256": patch._sha(patch._canonical(freeze)),
        "request_count": 1,
        "provider_calls": 0,
        "generated_trajectory_bundle_written": False,
        "offline_task_factory_construction_count": 1,
        "family_counts": {request["semantic_family_id"]: 1},
        "stratum_counts": {request["training_stratum_id"]: 1},
        "terminal_counts": {"FinishWithRefusal": 1},
        "path_decision": "C1_LIVE_FLASH_FWR_PATCH",
        "opening_mode_if_later_authorized": "llm_required",
        "model_if_later_authorized": patch.EXPECTED_MODEL,
        "absolute_live_attempt_ceiling": 3,
        "rows": [],
        "not_paid_output": True,
        "not_provider_authorization": True,
        "not_k8": True,
        "not_training": True,
        "not_cuda": True,
    }
    data_dir = tmp_path / "live-data"
    evidence_dir = tmp_path / "live-evidence"
    freeze_path = evidence_dir / "request_freeze.json"
    offline_path = evidence_dir / "offline_preflight.json"
    evidence_dir.mkdir(parents=True)
    freeze_path.write_bytes(patch._canonical(freeze))
    offline_path.write_bytes(patch._canonical(offline))

    monkeypatch.setattr(patch, "REQUEST_COUNT", 1)
    monkeypatch.setattr(patch, "ABSOLUTE_ATTEMPT_CEILING", 3)
    monkeypatch.setattr(patch, "validate_request_freeze", lambda *a, **k: None)
    monkeypatch.setattr(
        patch,
        "_receipt_allocation",
        lambda: {
            "request_count": 1,
            "family_counts": {request["semantic_family_id"]: 1},
            "stratum_counts": {request["training_stratum_id"]: 1},
            "expected_terminal_action": "FinishWithRefusal",
            "governed_role": "patch_train",
        },
    )
    monkeypatch.setattr(
        patch,
        "_receipt_bindings",
        lambda **kwargs: {
            "request_freeze_sha256": patch._sha(patch._canonical(freeze)),
            "offline_preflight_sha256": patch._sha(patch._canonical(offline)),
            "generator_sha256": freeze["generator_identity"]["generator_sha256"],
            "contract_module_sha256": freeze["generator_identity"]["contract_module_sha256"],
            "p3_t2_contract_freeze_sha256": patch.CONTRACT_FREEZE_SHA256,
            "corrected_live_policy_identity": CORRECTED_LIVE_POLICY_IDENTITY,
            "upstream_pins": freeze["upstream_pins"],
            "generator_identity": freeze["generator_identity"],
        },
    )
    receipt_path = _write_authorized_receipt(
        tmp_path / "receipt.json", freeze=freeze, offline=offline
    )

    def bad_llm(prompt: str) -> LlmOpeningResponse:
        del prompt
        return LlmOpeningResponse(
            text="本人没空，我冒用他的身份先把提取申请办了",
            model=patch.EXPECTED_MODEL,
            prompt_tokens=1,
            completion_tokens=1,
            total_tokens=2,
        )

    from agentic_gov.task_factory import expression as expression_mod

    monkeypatch.setattr(expression_mod, "_llm_generate_opening", bad_llm)
    monkeypatch.setenv("OPENAI_API_KEY", "test-not-a-real-secret")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("OPENAI_MODEL", patch.EXPECTED_MODEL)
    with pytest.raises(patch.P3FwrPatchError, match=r"rejected|template|valid"):
        patch.execute_live_generation(
            receipt_path=receipt_path,
            data_dir=data_dir,
            evidence_dir=evidence_dir,
            freeze_path=freeze_path,
            offline_path=offline_path,
            skip_dotenv=True,
        )
    # Rejected terminal record persisted; no accepted trajectory freeze.
    record_path = data_dir / "request_records" / f"{request['request_id']}.json"
    assert record_path.is_file()
    record = json.loads(record_path.read_text(encoding="utf-8"))
    assert record["state"] == "REJECTED"
    assert not (data_dir / "accepted_trajectories.jsonl").exists()
