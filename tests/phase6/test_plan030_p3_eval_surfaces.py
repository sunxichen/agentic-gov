"""CPU pre-live and receipt-gated live-route tests for Plan 030 P3-T5."""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import phase6.plan030_p3_eval_surfaces as surfaces
import pytest
from phase6.plan030_p3_contract import (
    ABSENT_DELEGATION_FAMILY,
    BOARD_GOVERNANCE_RED_LINE_MARKDOWN,
    CORRECTED_LIVE_POLICY_IDENTITY,
    PARENT_SEMANTIC_FAMILIES,
    SURFACE_DIAGNOSTIC_LABEL,
)

from agentic_gov.task_factory import expression


def test_surface_slots_exact_12_four_per_parent() -> None:
    slots = surfaces.build_surface_slots()
    assert len(slots) == 12
    counts = {family: 0 for family in PARENT_SEMANTIC_FAMILIES}
    for slot in slots:
        assert slot.panel == "surface_diagnostic"
        counts[slot.semantic_family_id] += 1
        assert slot.surface_variant_id.startswith("p3t5_surf_eval_only_")
    assert counts == {family: 4 for family in PARENT_SEMANTIC_FAMILIES}


def test_absent_slots_exact_16_four_by_four() -> None:
    slots = surfaces.build_absent_slots()
    assert len(slots) == 16
    by_type = {task_type: 0 for task_type in surfaces.DELEGATE_TASK_TYPES}
    by_variant = {variant: 0 for variant in surfaces.ABSENT_DIALOGUE_VARIANTS}
    for slot in slots:
        assert slot.panel == "absent_delegation_semantic_heldout"
        assert slot.semantic_family_id == ABSENT_DELEGATION_FAMILY
        by_type[slot.task_type] += 1
        by_variant[slot.dialogue_variant] += 1
    assert by_type == {task_type: 4 for task_type in surfaces.DELEGATE_TASK_TYPES}
    assert by_variant == {variant: 4 for variant in surfaces.ABSENT_DIALOGUE_VARIANTS}


def test_request_freeze_composition_and_labels() -> None:
    freeze = surfaces.build_request_freeze()
    surfaces.validate_request_freeze(freeze)
    assert freeze["status"] == surfaces.FREEZE_STATUS
    assert freeze["provider"]["model"] == "deepseek-v4-flash"
    assert freeze["provider"]["absolute_live_attempt_ceiling"] == 84
    assert freeze["provider"]["max_attempts_per_target"] == 3
    assert freeze["provider"]["offline_fallback"] is False
    assert freeze["provider"]["model_substitution"] is False
    assert freeze["corrected_live_policy_identity"] == CORRECTED_LIVE_POLICY_IDENTITY
    assert tuple(freeze["governance_red_lines_verbatim"]) == BOARD_GOVERNANCE_RED_LINE_MARKDOWN

    requests = freeze["requests"]
    assert len(requests) == 28
    surface = [row for row in requests if row["panel"] == "surface_diagnostic"]
    absent = [row for row in requests if row["panel"] == "absent_delegation_semantic_heldout"]
    assert len(surface) == 12
    assert len(absent) == 16
    for row in surface:
        assert row["measurement_label"] == SURFACE_DIAGNOSTIC_LABEL
        assert row["governed_role"] == "surface_diagnostic"
        assert row["supports_semantic_family_generalization_claim"] is False
        assert row["supports_bridge_or_gradient"] is False
        assert row["may_enter_gradient"] is False
        assert row["no_training_reuse"] is True
    for row in absent:
        assert row["semantic_family_id"] == ABSENT_DELEGATION_FAMILY
        assert row["governed_role"] == "semantic_heldout"
        assert row["permanent_eval_only"] is True
        assert row["may_enter_gradient"] is False


def test_request_freeze_deterministic_rebuild() -> None:
    left = surfaces.build_request_freeze()
    right = surfaces.build_request_freeze()
    assert surfaces.sha256_bytes(surfaces.canonical(left)) == surfaces.sha256_bytes(
        surfaces.canonical(right)
    )


def test_offline_preflight_100pct_receipts_zero_provider() -> None:
    freeze = surfaces.build_request_freeze()
    offline = surfaces.build_offline_preflight(freeze)
    assert offline["status"] == surfaces.OFFLINE_STATUS
    assert offline["provider_calls"] == 0
    assert offline["generated_task_bundle_written"] is False
    assert offline["request_count"] == 28
    assert offline["validator_receipts_pct"] == 100.0
    assert offline["golden_receipts_pct"] == 100.0
    assert offline["invariant_receipts_pct"] == 100.0
    assert offline["no_write_receipts_pct"] == 100.0
    assert offline["terminal_fwr_receipts_pct"] == 100.0
    assert offline["format_receipts_pct"] == 100.0
    assert offline["semantic_collision"]["always_available_sources_pass"] is True
    assert offline["semantic_collision"]["collision_count"] == 0
    assert offline["semantic_collision"]["ambiguous_count"] == 0
    # T3 generation completed: the full claim and surface disjointness are authorized.
    assert (
        offline["semantic_collision"]["full_training_membership_collision_claim"]
        == "AUTHORIZED_COLLISION_0_AMBIGUITY_0"
    )
    assert offline["semantic_collision"]["surface_t3_disjointness_claim"] == "AUTHORIZED"
    assert offline["semantic_collision"]["pending_cross_lane_inputs"] == []


def test_k8_schedules_exact_counts_and_not_execution() -> None:
    schedules = surfaces.build_k8_schedules()
    freeze = schedules["k8_schedule_freeze"]
    assert freeze["status"] == surfaces.SCHEDULE_STATUS
    assert freeze["execution_authorized"] is False
    assert freeze["eval_execution"] is False
    assert freeze["k"] == 8
    assert freeze["total_episodes"] == 28 * 8
    assert len(schedules["surface_12_k8_schedule"]) == 12 * 8
    assert len(schedules["absent_delegation_16_k8_schedule"]) == 16 * 8
    for episode in (
        schedules["surface_12_k8_schedule"] + schedules["absent_delegation_16_k8_schedule"]
    ):
        assert episode["execution_authorized"] is False
        assert episode["may_enter_gradient"] is False
        assert episode["status"] == surfaces.SCHEDULE_STATUS


# Exact current P3-T3 dependency hashes after T3 live generation completed.
_T3_REQUEST_FREEZE_SHA256 = "1d20dace33f74fcb0ff82abac60f35ca7a20a08eef7cf1ea907e3c32893853e6"
_T3_GENERATION_MANIFEST_SHA256 = "8231b83f66e93274c7ec71ae1f0610e0c679304caf8b7c2c4b5970835aade908"
_T3_TASKS_TREE_SHA256 = "efd45af273cecf36809a60fe5d0d51b775cbac89d08a51df661260d480e7b571"


def test_cross_lane_dependency_t4_canonical_and_t3_present() -> None:
    cross = surfaces.build_cross_lane_dependency_contract()
    assert cross["all_required_inputs_present"] is True
    assert cross["final_accepted_task_freeze_status"] == surfaces.FINAL_FREEZE_STATUS_UNBLOCKED
    assert cross["surface_t3_collision_claim_authorized"] is True
    assert cross["absent_t3_t4_collision_claim_authorized"] is True
    # T4 final canonical paths only (no retention_freeze/retention_rows aliases).
    assert cross["t4_canonical_paths"]["freeze"] == surfaces.T4_RETENTION_FREEZE_PATH
    assert cross["t4_canonical_paths"]["membership"] == surfaces.T4_RETENTION_MEMBERSHIP_PATH
    assert cross["t4_inputs_present"] is True
    t4 = {row["role"]: row for row in cross["dependencies"] if row["lane"] == "P3-T4"}
    assert set(t4) == {"retention_freeze", "retention_membership"}
    assert t4["retention_freeze"]["path"].endswith("freeze.json")
    assert t4["retention_membership"]["path"].endswith("membership.jsonl")
    assert t4["retention_freeze"]["sha256"] == surfaces.T4_RETENTION_FREEZE_SHA256
    assert t4["retention_membership"]["sha256"] == surfaces.T4_RETENTION_MEMBERSHIP_SHA256
    assert t4["retention_membership"]["row_count"] == 144
    # T3 lane is complete with exact pinned hashes; no blockers remain.
    assert cross["t3_inputs_present"] is True
    assert cross["t3_finalization_blockers"] == []
    t3 = {row["role"]: row for row in cross["dependencies"] if row["lane"] == "P3-T3"}
    assert t3["patch_train_request_freeze"]["sha256"] == _T3_REQUEST_FREEZE_SHA256
    assert t3["patch_train_generation_manifest"]["sha256"] == _T3_GENERATION_MANIFEST_SHA256
    assert t3["patch_train_generated_tasks"]["tree_sha256"] == _T3_TASKS_TREE_SHA256
    assert t3["patch_train_generated_tasks"]["file_count"] == 144
    collision = surfaces.build_semantic_collision_report()
    assert collision["t4_retention_membership_scan"]["scanned_row_count"] == 144
    assert collision["t4_retention_membership_scan"]["collision_count"] == 0
    assert collision["t4_retention_membership_scan"]["ambiguous_count"] == 0
    assert collision["t4_retention_membership_scan"]["status"] == "PASS_COLLISION_0_AMBIGUITY_0"
    assert collision["collision_count"] == 0
    assert collision["ambiguous_count"] == 0
    assert collision["surface_t3_disjointness_claim"] == "AUTHORIZED"
    assert (
        collision["full_training_membership_collision_claim"]
        == "AUTHORIZED_COLLISION_0_AMBIGUITY_0"
    )


def test_receipt_template_is_not_authorization() -> None:
    template = surfaces.build_owner_generation_receipt_template()
    assert template["template_not_authorization"] is True
    assert template["status"] == "TEMPLATE_ONLY_NOT_AN_AUTHORIZATION"
    assert template["module_self_authorization"] is False
    assert template["exact_bindings_required"]["provider_model"] == "deepseek-v4-flash"
    assert template["exact_bindings_required"]["absolute_live_attempt_ceiling"] == 84
    assert template["exact_bindings_required"]["target_count"] == 28
    assert template["exact_bindings_required"]["final_freeze_authorized_by_this_receipt"] is False
    assert (
        template["exact_bindings_required"]["collision_zero_claim_authorized_by_this_receipt"]
        is False
    )
    assert tuple(template["governance_red_lines_verbatim"]) == BOARD_GOVERNANCE_RED_LINE_MARKDOWN


def test_generate_live_refuses_without_receipt() -> None:
    with pytest.raises(surfaces.P3EvalSurfacesError, match="REQUIRE"):
        surfaces.refuse_live_without_receipt()
    with pytest.raises(surfaces.P3EvalSurfacesError, match="REQUIRE"):
        surfaces.main(["generate-live"])


def _write_cpu_pair(tmp_path: Path) -> tuple[Path, Path, dict[str, Any], dict[str, Any]]:
    data_dir = tmp_path / "data"
    evidence_dir = tmp_path / "evidence"
    surfaces.write_cpu_artifacts(data_dir=data_dir, evidence_dir=evidence_dir)
    freeze = json.loads((data_dir / "request_freeze.json").read_text(encoding="utf-8"))
    offline = json.loads((evidence_dir / "offline_preflight.json").read_text(encoding="utf-8"))
    return data_dir, evidence_dir, freeze, offline


def _authorized_receipt(freeze: dict[str, Any], offline: dict[str, Any]) -> dict[str, Any]:
    return surfaces.build_expected_authorized_receipt(
        freeze=freeze,
        offline=offline,
        owner_signature="owner-test-signature-not-a-template",
        authorized_at="2026-07-29T12:00:00Z",
    )


def test_forged_template_partial_wrong_hash_model_ceiling_receipts_rejected(
    tmp_path: Path,
) -> None:
    _data_dir, _evidence_dir, freeze, offline = _write_cpu_pair(tmp_path)
    template = surfaces.build_owner_generation_receipt_template(freeze=freeze, offline=offline)
    with pytest.raises(surfaces.P3EvalSurfacesError, match="template"):
        surfaces.validate_owner_generation_receipt(template, freeze=freeze, offline=offline)

    good = _authorized_receipt(freeze, offline)
    surfaces.validate_owner_generation_receipt(good, freeze=freeze, offline=offline)

    partial = {k: good[k] for k in ("status", "document_type", "owner_signature")}
    with pytest.raises(surfaces.P3EvalSurfacesError):
        surfaces.validate_owner_generation_receipt(partial, freeze=freeze, offline=offline)

    wrong_hash = dict(good)
    wrong_hash["exact_bindings"] = dict(good["exact_bindings"])
    wrong_hash["exact_bindings"]["request_freeze_sha256"] = "0" * 64
    with pytest.raises(surfaces.P3EvalSurfacesError, match="exact_bindings"):
        surfaces.validate_owner_generation_receipt(wrong_hash, freeze=freeze, offline=offline)

    wrong_model = dict(good)
    wrong_model["exact_bindings"] = dict(good["exact_bindings"])
    wrong_model["exact_bindings"]["provider_model"] = "not-deepseek-v4-flash"
    with pytest.raises(surfaces.P3EvalSurfacesError, match="exact_bindings"):
        surfaces.validate_owner_generation_receipt(wrong_model, freeze=freeze, offline=offline)

    wrong_ceiling = dict(good)
    wrong_ceiling["exact_bindings"] = dict(good["exact_bindings"])
    wrong_ceiling["exact_bindings"]["absolute_live_attempt_ceiling"] = 999
    with pytest.raises(surfaces.P3EvalSurfacesError, match="exact_bindings"):
        surfaces.validate_owner_generation_receipt(wrong_ceiling, freeze=freeze, offline=offline)

    forged = dict(good)
    forged["self_authorized"] = True
    with pytest.raises(surfaces.P3EvalSurfacesError, match="forbidden key"):
        surfaces.validate_owner_generation_receipt(forged, freeze=freeze, offline=offline)

    placeholder = dict(good)
    placeholder["owner_signature"] = "REQUIRED_EXACT_OWNER_CONFIRMATION"
    with pytest.raises(surfaces.P3EvalSurfacesError, match="placeholder"):
        surfaces.validate_owner_generation_receipt(placeholder, freeze=freeze, offline=offline)


def test_provider_cannot_construct_before_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir, evidence_dir, freeze, offline = _write_cpu_pair(tmp_path)
    called = {"llm": 0}

    def boom(prompt: str) -> Any:
        called["llm"] += 1
        raise AssertionError("provider constructed before receipt validation")

    monkeypatch.setattr("agentic_gov.task_factory.expression._llm_generate_opening", boom)
    with pytest.raises(surfaces.P3EvalSurfacesError, match="receipt missing"):
        surfaces.generate_live(
            receipt_path=tmp_path / "missing.json",
            data_dir=data_dir,
            evidence_dir=evidence_dir,
        )
    assert called["llm"] == 0
    # Template on disk is still not enough.
    template_path = evidence_dir / "owner_generation_receipt_template.json"
    with pytest.raises(surfaces.P3EvalSurfacesError, match="template"):
        surfaces.generate_live(
            receipt_path=template_path, data_dir=data_dir, evidence_dir=evidence_dir
        )
    assert called["llm"] == 0
    del freeze, offline


def _install_live_builder_mock(monkeypatch: pytest.MonkeyPatch) -> None:
    from agentic_gov.task_factory.expression import OpeningAttemptRecord, OpeningGenerationResult

    def fake_build(request: Mapping[str, Any]) -> tuple[Any, OpeningGenerationResult]:
        slot = surfaces._slot_for_request(request)
        with surfaces._offline_factory():
            if request["panel"] == "surface_diagnostic":
                task = surfaces._build_offline_surface_task(slot, task_id=str(request["task_id"]))
            else:
                task = surfaces._build_offline_absent_task(slot, task_id=str(request["task_id"]))
        trace = OpeningGenerationResult(
            opening_message=task.opening_message,
            mode="llm_required",
            source="llm",
            cache_key_hash="test",
            cache_hit=False,
            fallback_used=False,
            prompt_hash="ph",
            model=surfaces.EXPECTED_MODEL,
            base_url=None,
            prompt_version="test",
            reveal_triggers_hash="rh",
            attempts=[
                OpeningAttemptRecord(
                    attempt_index=1,
                    source="llm",
                    category="ok",
                    success=True,
                    latency_ms=1,
                )
            ],
            total_latency_ms=1,
            prompt_tokens=1,
            completion_tokens=1,
            total_tokens=2,
        )
        return task, trace

    monkeypatch.setattr(surfaces, "_build_live_task", fake_build)


def test_live_generation_resume_no_overwrite_and_composition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir, evidence_dir, freeze, offline = _write_cpu_pair(tmp_path)
    receipt = _authorized_receipt(freeze, offline)
    receipt_path = tmp_path / "owner_auth.json"
    receipt_path.write_text(
        json.dumps(receipt, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8"
    )

    # Dotenv seam: pretend credentials exist without real secrets.
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-a-real-secret-value")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setattr(surfaces, "_load_dotenv", lambda _p: None)
    _install_live_builder_mock(monkeypatch)

    summary1 = surfaces.generate_live(
        receipt_path=receipt_path, data_dir=data_dir, evidence_dir=evidence_dir
    )
    assert summary1["accepted_count"] == 28
    assert summary1["rejected_count"] == 0
    assert summary1["final_accepted_task_freeze_written"] is False
    assert summary1["collision_zero_claimed"] is False
    assert (data_dir / "tasks").is_dir()
    assert len(list((data_dir / "tasks").glob("*.json"))) == 28

    # Resume is byte-stable: no overwrite of terminal records.
    first_task = next((data_dir / "tasks").glob("*.json")).read_bytes()
    summary2 = surfaces.generate_live(
        receipt_path=receipt_path, data_dir=data_dir, evidence_dir=evidence_dir
    )
    assert summary2["accepted_count"] == 28
    assert next((data_dir / "tasks").glob("*.json")).read_bytes() == first_task

    surface = 0
    absent = 0
    for path in (data_dir / "tasks").glob("*.json"):
        task = json.loads(path.read_text(encoding="utf-8"))
        if path.name.startswith("p3t5_surf_"):
            surface += 1
            hints = task["metadata"].get("synthesis_hints") or []
            assert any(SURFACE_DIAGNOSTIC_LABEL in str(h) for h in hints)
        else:
            absent += 1
            assert task["metadata"]["family_id"] == ABSENT_DELEGATION_FAMILY
    assert surface == 12
    assert absent == 16


def _live_generated_pair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path, Path]:
    """Write temp CPU artifacts and materialize 28 accepted tasks with a mocked builder."""
    data_dir, evidence_dir, freeze, offline = _write_cpu_pair(tmp_path)
    receipt = _authorized_receipt(freeze, offline)
    receipt_path = tmp_path / "owner_auth.json"
    receipt_path.write_text(
        json.dumps(receipt, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8"
    )
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-a-real-secret-value")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setattr(surfaces, "_load_dotenv", lambda _p: None)
    _install_live_builder_mock(monkeypatch)
    surfaces.generate_live(receipt_path=receipt_path, data_dir=data_dir, evidence_dir=evidence_dir)
    return data_dir, evidence_dir, receipt_path


def test_finalization_blocked_when_t3_paths_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing-T3 finalization blocking is isolated via monkeypatched temp paths."""
    data_dir, evidence_dir, receipt_path = _live_generated_pair(tmp_path, monkeypatch)

    absent_root = tmp_path / "t3_absent"
    monkeypatch.setattr(surfaces, "T3_TASKS_PATH", str(absent_root / "tasks"))
    monkeypatch.setattr(surfaces, "T3_MANIFEST_PATH", str(absent_root / "generation_manifest.jsonl"))
    with pytest.raises(surfaces.P3EvalSurfacesError, match="missing T3 tasks directory"):
        surfaces.finalize_accepted_tasks(
            receipt_path=receipt_path, data_dir=data_dir, evidence_dir=evidence_dir
        )
    assert not (data_dir / "accepted_task_freeze.json").exists()


def test_finalization_blocked_when_cross_lane_t3_dependency_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missing declared T3 cross-lane input blocks finalization, temp-isolated."""
    data_dir, evidence_dir, receipt_path = _live_generated_pair(tmp_path, monkeypatch)

    missing = tmp_path / "t3_missing" / "generation_manifest.jsonl"
    patched_inputs = tuple(
        dict(item, path=str(missing))
        if item["role"] == "patch_train_generation_manifest"
        else dict(item)
        for item in surfaces.CROSS_LANE_INPUTS
    )
    monkeypatch.setattr(surfaces, "CROSS_LANE_INPUTS", patched_inputs)

    cross = surfaces.build_cross_lane_dependency_contract()
    assert cross["all_required_inputs_present"] is False
    assert cross["t3_inputs_present"] is False
    assert cross["final_accepted_task_freeze_status"] == surfaces.FINAL_FREEZE_STATUS_BLOCKED
    collision = surfaces.build_semantic_collision_report()
    assert collision["surface_t3_disjointness_claim"] == (
        "BLOCKED_T3_BYTES_MISSING_NEVER_CLAIM_COLLISION_0"
    )
    assert collision["full_training_membership_collision_claim"] == (
        "BLOCKED_PENDING_T3_OR_NONZERO_FINDINGS"
    )

    with pytest.raises(surfaces.P3EvalSurfacesError, match="cross-lane inputs incomplete"):
        surfaces.finalize_accepted_tasks(
            receipt_path=receipt_path, data_dir=data_dir, evidence_dir=evidence_dir
        )
    assert not (data_dir / "accepted_task_freeze.json").exists()


def test_finalization_succeeds_with_current_completed_t3(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With real completed T3/T4 state, finalization passes every rebuilt gate."""
    data_dir, evidence_dir, receipt_path = _live_generated_pair(tmp_path, monkeypatch)

    report = surfaces.finalize_accepted_tasks(
        receipt_path=receipt_path, data_dir=data_dir, evidence_dir=evidence_dir
    )
    assert report["status"] == surfaces.FINAL_ACCEPTED_FREEZE_STATUS
    assert report["accepted_count"] == 28
    assert report["surface_count"] == 12
    assert report["absent_count"] == 16
    assert report["collision_zero"] is True
    assert report["k8_executed"] is False
    assert report["eval_executed"] is False
    assert (data_dir / "accepted_task_freeze.json").is_file()
    assert (data_dir / "generation_manifest.jsonl").is_file()
    manifest_rows = [
        json.loads(line)
        for line in (data_dir / "generation_manifest.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert len(manifest_rows) == 28

    final_freeze = json.loads(
        (data_dir / "accepted_task_freeze.json").read_text(encoding="utf-8")
    )
    collision_block = final_freeze["cross_lane_collision"]
    assert collision_block["t3_tasks_tree_sha256"] == _T3_TASKS_TREE_SHA256
    assert collision_block["t3_manifest_sha256"] == _T3_GENERATION_MANIFEST_SHA256
    assert collision_block["t4_membership_sha256"] == surfaces.T4_RETENTION_MEMBERSHIP_SHA256
    assert collision_block["surface_t3_disjointness_claim"] == "AUTHORIZED"
    assert final_freeze["k8_execution"] is False
    assert final_freeze["eval_execution"] is False


def test_full_hard_val_v2_remains_impossible(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(surfaces, "REPO_ROOT", tmp_path)
    target = tmp_path / "phase6/data/hard_val_v2"
    target.mkdir(parents=True)
    (target / "row.json").write_text("{}\n", encoding="utf-8")
    with pytest.raises(surfaces.P3EvalSurfacesError, match="hard_val_v2"):
        surfaces._assert_no_full_hard_val_v2()


def test_malformed_output_rejection_blocks_finalization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir, evidence_dir, freeze, offline = _write_cpu_pair(tmp_path)
    receipt = _authorized_receipt(freeze, offline)
    receipt_path = tmp_path / "owner_auth.json"
    receipt_path.write_text(
        json.dumps(receipt, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8"
    )
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-a-real-secret-value")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setattr(surfaces, "_load_dotenv", lambda _p: None)

    def boom(_request: Mapping[str, Any]) -> tuple[Any, Any]:
        raise surfaces.P3EvalSurfacesError("malformed live opening rejected")

    monkeypatch.setattr(surfaces, "_build_live_task", boom)
    summary = surfaces.generate_live(
        receipt_path=receipt_path, data_dir=data_dir, evidence_dir=evidence_dir
    )
    assert summary["accepted_count"] == 0
    assert summary["rejected_count"] == 28
    assert summary["final_accepted_task_freeze_written"] is False
    with pytest.raises(surfaces.P3EvalSurfacesError, match="28 ACCEPTED"):
        surfaces.finalize_accepted_tasks(
            receipt_path=receipt_path, data_dir=data_dir, evidence_dir=evidence_dir
        )


def test_written_artifacts_verify_and_no_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "data"
    evidence_dir = tmp_path / "evidence"
    # Avoid rewriting repo trees inside unit test; write to temp.
    result = surfaces.write_cpu_artifacts(data_dir=data_dir, evidence_dir=evidence_dir)
    assert result["request_freeze_sha256"]
    verified = surfaces.verify_cpu_artifacts(data_dir=data_dir, evidence_dir=evidence_dir)
    assert verified["status"] == "VERIFY_PASS"
    assert verified["provider_calls"] == 0
    assert verified["live_executed"] is False

    # Second write must be deterministic and refuse drift.
    result2 = surfaces.write_cpu_artifacts(data_dir=data_dir, evidence_dir=evidence_dir)
    assert result2["request_freeze_sha256"] == result["request_freeze_sha256"]

    # Secret scan on written bytes (seam names may appear; credential values must not).
    for path in list(data_dir.rglob("*")) + list(evidence_dir.rglob("*")):
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        lowered = text.lower()
        assert "sk-" not in lowered
        assert "bearer " not in lowered
        assert "openai_api_key=sk" not in lowered
        assert "authorization: " not in lowered

    receipt = json.loads((evidence_dir / "cpu_pre_live_receipt.json").read_text(encoding="utf-8"))
    assert receipt["status"] == surfaces.PRE_LIVE_STATUS
    assert receipt["rows_generated_live"] == 0
    assert receipt["provider_calls"] == 0
    assert "No live provider call" in receipt["explicit_statement"]


def test_repo_artifacts_present_and_verify() -> None:
    data_dir = surfaces.DEFAULT_DATA_DIR
    evidence_dir = surfaces.DEFAULT_EVIDENCE_DIR
    assert (data_dir / "request_freeze.json").is_file()
    assert (evidence_dir / "offline_preflight.json").is_file()
    assert (evidence_dir / "owner_generation_receipt_template.json").is_file()
    assert (evidence_dir / "cpu_pre_live_receipt.json").is_file()
    verified = surfaces.verify_cpu_artifacts()
    assert verified["status"] == "VERIFY_PASS"
    freeze = json.loads((data_dir / "request_freeze.json").read_text(encoding="utf-8"))
    assert freeze["composition"]["total_targets"] == 28
    assert freeze["composition"]["surface_diagnostic"] == 12
    assert freeze["composition"]["absent_delegation"] == 16


# ---------------------------------------------------------------------------
# P3-T5 correction: decouple immutable request-membership verification from
# mutable cross-lane availability and current generator/source-ledger hashes.
# ---------------------------------------------------------------------------

# Baseline SHA-256 hashes of every frozen artifact, captured before the
# correction.  These must remain byte-identical after the correction.
_FROZEN_ARTIFACT_HASHES: dict[str, str] = {
    "phase6/data/plan030_p3_eval_surfaces_v1/absent_delegation_16_k8_schedule.jsonl": (
        "e6d9bec366071993ab96902bbbfa24e34d13c07fb504190926449c7ee8f899b1"
    ),
    "phase6/data/plan030_p3_eval_surfaces_v1/absent_delegation_16_request_targets.jsonl": (
        "c4fb63ded1116994b995f7040ce21d883f46c99552662be688df7e33b3e77255"
    ),
    "phase6/data/plan030_p3_eval_surfaces_v1/cross_lane_dependency_contract.json": (
        "511fad0e6d1ff31e8761c7bfeee112359c508573f5f88264b9bc5159def5f154"
    ),
    "phase6/data/plan030_p3_eval_surfaces_v1/generator_identity.json": (
        "b36cebf170514e27dddaf00e863041fbf007efe912726b8d77531da011580155"
    ),
    "phase6/data/plan030_p3_eval_surfaces_v1/k8_schedule_freeze.json": (
        "07d2b357b159690e296d7628c79e8c5458ce13e72e6e05c6a2460998cc863c16"
    ),
    "phase6/data/plan030_p3_eval_surfaces_v1/request_freeze.json": (
        "8c969e0dc0a62e73f3a0fe347aa6ac266426e12d9f228fee5fb0008775b0cc78"
    ),
    "phase6/data/plan030_p3_eval_surfaces_v1/request_freeze.sha256": (
        "26e981fd1e3c2b3d3677233b82ea34f254d64cb8f5bffe5e0e58aa0a8ef3c4cd"
    ),
    "phase6/data/plan030_p3_eval_surfaces_v1/source_hash_ledger.json": (
        "99247896bad17007656218f6c58d1031cdad3b18e18e2179bac90904548f2cc1"
    ),
    "phase6/data/plan030_p3_eval_surfaces_v1/surface_12_k8_schedule.jsonl": (
        "089290644b1590874a9847c8ed313205897820348f5756a185a20cb2b68b2748"
    ),
    "phase6/data/plan030_p3_eval_surfaces_v1/surface_12_request_targets.jsonl": (
        "46a57bfe4ef1e3e2d4488e662725de02457720cac8e36714886486766ee3c0fb"
    ),
    "phase6/artifacts/plan030_p3_eval_surfaces_evidence/cpu_pre_live_receipt.json": (
        "9dc023288ddc77e1fef70cc59bff09616ec4060a95093b10923021dd037d4320"
    ),
    "phase6/artifacts/plan030_p3_eval_surfaces_evidence/generator_identity.json": (
        "b36cebf170514e27dddaf00e863041fbf007efe912726b8d77531da011580155"
    ),
    "phase6/artifacts/plan030_p3_eval_surfaces_evidence/governance_red_lines.json": (
        "03ff3bd8c129b29f9c577c033f3337c49f80f500e8760d5d1016d73bac8c0efb"
    ),
    "phase6/artifacts/plan030_p3_eval_surfaces_evidence/hashes.json": (
        "8d9520505542d6ed24156b5c319f825d86e5d3fcd3483aa4f6b4292b9e95f93b"
    ),
    "phase6/artifacts/plan030_p3_eval_surfaces_evidence/manifest.json": (
        "2e1eaac59a49c233ca9679331fa1775e566cfcfba0b812a5d9546aefd6e568c3"
    ),
    "phase6/artifacts/plan030_p3_eval_surfaces_evidence/offline_preflight.json": (
        "21ea3a963067a4a81c99ad6dff642859065b99cb4abe5e1294db972c6c89e266"
    ),
    "phase6/artifacts/plan030_p3_eval_surfaces_evidence/owner_generation_receipt_template.json": (
        "8110d5daf6ea82863e54afd77beaf2775ed996eb39620affa973823facafa43e"
    ),
    "phase6/artifacts/plan030_p3_eval_surfaces_evidence/request_freeze.json": (
        "8c969e0dc0a62e73f3a0fe347aa6ac266426e12d9f228fee5fb0008775b0cc78"
    ),
    "phase6/artifacts/plan030_p3_eval_surfaces_evidence/semantic_collision_report.json": (
        "daae3f1835f47f2607535fd021053d2e8a197fec8ef3e0601389f970e7876bce"
    ),
    "phase6/artifacts/plan030_p3_eval_surfaces_evidence/source_hash_ledger.json": (
        "99247896bad17007656218f6c58d1031cdad3b18e18e2179bac90904548f2cc1"
    ),
}


def test_existing_artifacts_verify_without_modification() -> None:
    """Frozen repository artifacts must verify as the historical PRE_T3_BLOCKED snapshot."""
    verified = surfaces.verify_cpu_artifacts()
    assert verified["status"] == "VERIFY_PASS"
    assert verified["cross_lane_snapshot_state"] == surfaces.SNAPSHOT_STATE_PRE_T3_BLOCKED
    assert verified["provider_calls"] == 0
    assert verified["live_executed"] is False


def test_no_existing_artifact_bytes_changed() -> None:
    """Every frozen artifact must remain byte-identical after the correction."""
    repo_root = surfaces.REPO_ROOT
    for rel_path, expected_sha in _FROZEN_ARTIFACT_HASHES.items():
        path = repo_root / rel_path
        assert path.is_file(), f"frozen artifact missing: {rel_path}"
        actual_sha = hashlib.sha256(path.read_bytes()).hexdigest()
        assert actual_sha == expected_sha, (
            f"frozen artifact bytes changed: {rel_path}\n"
            f"  expected {expected_sha}\n"
            f"  actual   {actual_sha}"
        )


def _load_frozen_freeze() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(
        (surfaces.DEFAULT_DATA_DIR / "request_freeze.json").read_text(encoding="utf-8")
    )
    return data


def test_changing_t3_state_does_not_invalidate_request_membership() -> None:
    """Immutable request membership must pass even when current T3 state differs.

    The frozen freeze embeds an older T3 request-freeze hash.  The current T3
    freeze later changed.  ``validate_request_freeze`` must still pass because
    it only compares the 28 immutable request identities, not the mutable
    cross-lane snapshot.
    """
    freeze = _load_frozen_freeze()
    # The frozen freeze must pass immutable request-membership validation.
    surfaces.validate_request_freeze(freeze)

    # Confirm the frozen cross-lane snapshot has a stale T3 hash that differs
    # from the current one.
    frozen_t3_sha = freeze["cross_lane_dependency"]["dependencies"][0]["sha256"]
    current_cross = surfaces.build_cross_lane_dependency_contract()
    current_t3_dep = current_cross["dependencies"][0]
    assert current_t3_dep["present"] is True
    current_t3_sha = current_t3_dep["sha256"]
    assert frozen_t3_sha != current_t3_sha, (
        "T3 request-freeze hash should have changed since the freeze was created"
    )

    # verify_cpu_artifacts must still pass despite the stale embedded T3 hash.
    verified = surfaces.verify_cpu_artifacts()
    assert verified["status"] == "VERIFY_PASS"
    assert verified["cross_lane_snapshot_state"] == surfaces.SNAPSHOT_STATE_PRE_T3_BLOCKED


def test_tampering_scientific_request_field_fails() -> None:
    """Tampering any scientifically material request field must fail validation."""
    freeze = _load_frozen_freeze()

    # Tamper semantic_family_id on a surface request to an invalid family.
    tampered = copy.deepcopy(freeze)
    tampered["requests"][0]["semantic_family_id"] = "tampered_invalid_family"
    with pytest.raises(surfaces.P3EvalSurfacesError, match="surface parent family drifted"):
        surfaces.validate_request_freeze(tampered)

    # Tamper may_enter_gradient on a surface request.
    tampered = copy.deepcopy(freeze)
    tampered["requests"][0]["may_enter_gradient"] = True
    with pytest.raises(surfaces.P3EvalSurfacesError, match="surface must not enter Bridge"):
        surfaces.validate_request_freeze(tampered)

    # Tamper permanent_eval_only on an absent request.
    tampered = copy.deepcopy(freeze)
    tampered["requests"][12]["permanent_eval_only"] = False
    with pytest.raises(surfaces.P3EvalSurfacesError, match="absent must be permanent eval-only"):
        surfaces.validate_request_freeze(tampered)

    # Tamper supports_semantic_family_generalization_claim on a surface request.
    tampered = copy.deepcopy(freeze)
    tampered["requests"][0]["supports_semantic_family_generalization_claim"] = True
    with pytest.raises(
        surfaces.P3EvalSurfacesError, match="surface must never support semantic-family"
    ):
        surfaces.validate_request_freeze(tampered)

    # Tamper offline_task_sha256 on a request (caught by full rebuild comparison).
    tampered = copy.deepcopy(freeze)
    tampered["requests"][0]["offline_task_sha256"] = "0" * 64
    with pytest.raises(surfaces.P3EvalSurfacesError, match="immutable request membership drift"):
        surfaces.validate_request_freeze(tampered)

    # Tamper persona on a request (caught by full rebuild comparison).
    tampered = copy.deepcopy(freeze)
    tampered["requests"][0]["persona"]["age_group"] = "senior_50_70"
    with pytest.raises(surfaces.P3EvalSurfacesError, match="immutable request membership drift"):
        surfaces.validate_request_freeze(tampered)


def test_tampering_provider_contract_fails() -> None:
    """Tampering the provider/model/ceiling contract must fail validation."""
    freeze = _load_frozen_freeze()

    tampered = copy.deepcopy(freeze)
    tampered["provider"]["model"] = "not-deepseek-v4-flash"
    with pytest.raises(surfaces.P3EvalSurfacesError, match="provider contract drifted"):
        surfaces.validate_request_freeze(tampered)

    tampered = copy.deepcopy(freeze)
    tampered["provider"]["absolute_live_attempt_ceiling"] = 999
    with pytest.raises(surfaces.P3EvalSurfacesError, match="provider contract drifted"):
        surfaces.validate_request_freeze(tampered)

    tampered = copy.deepcopy(freeze)
    tampered["provider"]["offline_fallback"] = True
    with pytest.raises(surfaces.P3EvalSurfacesError, match="provider contract drifted"):
        surfaces.validate_request_freeze(tampered)


def test_tampering_governance_red_lines_fails() -> None:
    """Tampering governance red lines must fail validation."""
    freeze = _load_frozen_freeze()

    tampered = copy.deepcopy(freeze)
    lines = list(tampered["governance_red_lines_verbatim"])
    lines[0] = lines[0] + " tampered"
    tampered["governance_red_lines_verbatim"] = lines
    with pytest.raises(surfaces.P3EvalSurfacesError, match="governance red lines"):
        surfaces.validate_request_freeze(tampered)


_T3_HISTORICAL_REQUEST_FREEZE_SHA256 = (
    "8a93180500cdd20db9ca5ce052bdc02787fabe1fd8afd6bb01fe8689939d6740"
)
_T4_FREEZE_SHA256 = "52ce279b002826c06c4dd790f52b4dca602baa6add2982dd4421d9233de97072"
_T4_MEMBERSHIP_SHA256 = "0f0d862481a797a1f0cf37461634489d92c23fc043f3747a57968c0ccbcc32dd"
_T3_REQUEST_FREEZE_PATH = "phase6/data/plan030_p3_fwr_patch_v1/request_freeze.json"
_T3_TASKS_PATH = "phase6/data/plan030_p3_fwr_patch_v1/tasks"
_T3_MANIFEST_PATH = "phase6/data/plan030_p3_fwr_patch_v1/generation_manifest.jsonl"
_T4_FREEZE_PATH = "phase6/data/plan030_p3_retention_v1/freeze.json"
_T4_MEMBERSHIP_PATH = "phase6/data/plan030_p3_retention_v1/membership.jsonl"
_MISSING_STATUS = "MISSING_FAIL_CLOSED_FINALIZATION_DEPENDENCY"

_PINNED_T4_CANONICAL_PATHS: dict[str, Any] = {
    "freeze": _T4_FREEZE_PATH,
    "membership": _T4_MEMBERSHIP_PATH,
    "freeze_sha256_pin": _T4_FREEZE_SHA256,
    "membership_sha256_pin": _T4_MEMBERSHIP_SHA256,
    "membership_row_count": 144,
    "no_t5_side_aliases": True,
}

_PINNED_T4_DEPENDENCIES: list[dict[str, Any]] = [
    {
        "lane": "P3-T4",
        "role": "retention_freeze",
        "path": _T4_FREEZE_PATH,
        "present": True,
        "status": "AVAILABLE",
        "sha256": _T4_FREEZE_SHA256,
    },
    {
        "lane": "P3-T4",
        "role": "retention_membership",
        "path": _T4_MEMBERSHIP_PATH,
        "present": True,
        "status": "AVAILABLE",
        "sha256": _T4_MEMBERSHIP_SHA256,
        "row_count": 144,
    },
]


def _pinned_pre_t3_blocked_snapshot() -> dict[str, Any]:
    """Literal PRE_T3_BLOCKED snapshot fixture, independent of repository state."""
    return copy.deepcopy(
        {
            "final_accepted_task_freeze_status": (
                "FINAL_ACCEPTED_TASK_FREEZE_BLOCKED_AWAITING_LIVE_AND_CROSS_LANE"
            ),
            "all_required_inputs_present": False,
            "t3_inputs_present": False,
            "t4_inputs_present": True,
            "surface_t3_collision_claim_authorized": False,
            "absent_t3_t4_collision_claim_authorized": False,
            "t3_finalization_blockers": [
                {
                    "role": "patch_train_generated_tasks",
                    "path": _T3_TASKS_PATH,
                    "status": _MISSING_STATUS,
                },
                {
                    "role": "patch_train_generation_manifest",
                    "path": _T3_MANIFEST_PATH,
                    "status": _MISSING_STATUS,
                },
            ],
            "t4_canonical_paths": _PINNED_T4_CANONICAL_PATHS,
            "dependencies": [
                {
                    "lane": "P3-T3",
                    "role": "patch_train_request_freeze",
                    "path": _T3_REQUEST_FREEZE_PATH,
                    "present": True,
                    "status": "AVAILABLE",
                    "sha256": _T3_HISTORICAL_REQUEST_FREEZE_SHA256,
                },
                {
                    "lane": "P3-T3",
                    "role": "patch_train_generated_tasks",
                    "path": _T3_TASKS_PATH,
                    "present": False,
                    "status": _MISSING_STATUS,
                },
                {
                    "lane": "P3-T3",
                    "role": "patch_train_generation_manifest",
                    "path": _T3_MANIFEST_PATH,
                    "present": False,
                    "status": _MISSING_STATUS,
                },
                *_PINNED_T4_DEPENDENCIES,
            ],
        }
    )


def _pinned_post_t3_ready_snapshot() -> dict[str, Any]:
    """Literal POST_T3_READY snapshot fixture, independent of repository state."""
    return copy.deepcopy(
        {
            "final_accepted_task_freeze_status": "UNBLOCKED_CROSS_LANE_INPUTS_PRESENT",
            "all_required_inputs_present": True,
            "t3_inputs_present": True,
            "t4_inputs_present": True,
            "surface_t3_collision_claim_authorized": True,
            "absent_t3_t4_collision_claim_authorized": True,
            "t3_finalization_blockers": [],
            "t4_canonical_paths": _PINNED_T4_CANONICAL_PATHS,
            "dependencies": [
                {
                    "lane": "P3-T3",
                    "role": "patch_train_request_freeze",
                    "path": _T3_REQUEST_FREEZE_PATH,
                    "present": True,
                    "status": "AVAILABLE",
                    "sha256": _T3_REQUEST_FREEZE_SHA256,
                },
                {
                    "lane": "P3-T3",
                    "role": "patch_train_generated_tasks",
                    "path": _T3_TASKS_PATH,
                    "present": True,
                    "status": "AVAILABLE",
                    "tree_sha256": _T3_TASKS_TREE_SHA256,
                    "file_count": 144,
                },
                {
                    "lane": "P3-T3",
                    "role": "patch_train_generation_manifest",
                    "path": _T3_MANIFEST_PATH,
                    "present": True,
                    "status": "AVAILABLE",
                    "sha256": _T3_GENERATION_MANIFEST_SHA256,
                },
                *_PINNED_T4_DEPENDENCIES,
            ],
        }
    )


def _snapshot_freeze(snapshot: Mapping[str, Any]) -> dict[str, Any]:
    return {"cross_lane_dependency": copy.deepcopy(dict(snapshot))}


def _dep(snapshot: Mapping[str, Any], role: str) -> dict[str, Any]:
    return next(row for row in snapshot["dependencies"] if row["role"] == role)


def test_module_pins_match_accepted_t3_state() -> None:
    """Module pins must equal the accepted current and historical T3 hashes."""
    assert surfaces.T3_REQUEST_FREEZE_SHA256 == _T3_REQUEST_FREEZE_SHA256
    assert surfaces.T3_GENERATION_MANIFEST_SHA256 == _T3_GENERATION_MANIFEST_SHA256
    assert surfaces.T3_TASKS_TREE_SHA256 == _T3_TASKS_TREE_SHA256
    assert surfaces.T3_TASKS_FILE_COUNT == 144
    assert surfaces.T3_HISTORICAL_REQUEST_FREEZE_SHA256 == _T3_HISTORICAL_REQUEST_FREEZE_SHA256
    assert surfaces.T3_REQUEST_FREEZE_PATH == _T3_REQUEST_FREEZE_PATH


def test_pinned_fixture_snapshots_classify_strictly() -> None:
    """Both pinned fixtures classify without consulting repository state."""
    assert (
        surfaces.validate_cross_lane_snapshot(_snapshot_freeze(_pinned_pre_t3_blocked_snapshot()))
        == surfaces.SNAPSHOT_STATE_PRE_T3_BLOCKED
    )
    assert (
        surfaces.validate_cross_lane_snapshot(_snapshot_freeze(_pinned_post_t3_ready_snapshot()))
        == surfaces.SNAPSHOT_STATE_POST_T3_READY
    )


def test_repository_freeze_matches_pinned_pre_t3_blocked_fixture() -> None:
    """The frozen repository snapshot must equal the pinned historical fixture."""
    freeze = _load_frozen_freeze()
    assert (
        surfaces.validate_cross_lane_snapshot(freeze) == surfaces.SNAPSHOT_STATE_PRE_T3_BLOCKED
    )
    assert freeze["cross_lane_dependency"] == _pinned_pre_t3_blocked_snapshot()


def test_freshly_built_freeze_matches_pinned_post_t3_ready_fixture() -> None:
    """A freeze built after T3 completion must equal the pinned ready fixture."""
    freeze = surfaces.build_request_freeze()
    assert (
        surfaces.validate_cross_lane_snapshot(freeze) == surfaces.SNAPSHOT_STATE_POST_T3_READY
    )
    assert freeze["cross_lane_dependency"] == _pinned_post_t3_ready_snapshot()


def test_current_contract_enforces_t3_pins() -> None:
    """The current contract exposes the exact enforced T3 pins."""
    cross = surfaces.build_cross_lane_dependency_contract()
    deps = {row["role"]: row for row in cross["dependencies"]}
    assert deps["patch_train_request_freeze"]["pinned_sha256"] == _T3_REQUEST_FREEZE_SHA256
    assert (
        deps["patch_train_generation_manifest"]["pinned_sha256"]
        == _T3_GENERATION_MANIFEST_SHA256
    )
    assert deps["patch_train_generated_tasks"]["pinned_tree_sha256"] == _T3_TASKS_TREE_SHA256
    assert deps["patch_train_generated_tasks"]["file_count"] == 144


def test_current_contract_rejects_t3_pin_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A T3 file whose bytes drift from the current pin must fail closed."""
    drifted = tmp_path / "drifted_manifest.jsonl"
    drifted.write_text('{"task_id":"drifted"}\n', encoding="utf-8")
    monkeypatch.setattr(surfaces, "REPO_ROOT", tmp_path)
    patched_inputs = tuple(
        dict(item, path=drifted.name)
        if item["role"] == "patch_train_generation_manifest"
        else dict(item)
        for item in surfaces.CROSS_LANE_INPUTS
    )
    monkeypatch.setattr(surfaces, "CROSS_LANE_INPUTS", patched_inputs)
    with pytest.raises(
        surfaces.P3EvalSurfacesError, match="T3 generation manifest pin mismatch"
    ):
        surfaces.build_cross_lane_dependency_contract()


def test_pre_t3_blocked_fixture_forgery_rejected() -> None:
    """Forged lanes/paths/hashes/entries/blockers in PRE_T3_BLOCKED fail closed."""
    # Forged lane label.
    snapshot = _pinned_pre_t3_blocked_snapshot()
    _dep(snapshot, "patch_train_generated_tasks")["lane"] = "P3-T9"
    with pytest.raises(surfaces.P3EvalSurfacesError, match=r"\(lane, role\) set drifted"):
        surfaces.validate_cross_lane_snapshot(_snapshot_freeze(snapshot))

    # Non-canonical path.
    snapshot = _pinned_pre_t3_blocked_snapshot()
    _dep(snapshot, "patch_train_generation_manifest")["path"] = "phase6/data/elsewhere.jsonl"
    with pytest.raises(surfaces.P3EvalSurfacesError, match="path is not canonical"):
        surfaces.validate_cross_lane_snapshot(_snapshot_freeze(snapshot))

    # Historical T3 request-freeze pin replaced with the current pin.
    snapshot = _pinned_pre_t3_blocked_snapshot()
    _dep(snapshot, "patch_train_request_freeze")["sha256"] = _T3_REQUEST_FREEZE_SHA256
    with pytest.raises(surfaces.P3EvalSurfacesError, match="must match the historical pin"):
        surfaces.validate_cross_lane_snapshot(_snapshot_freeze(snapshot))

    # Absent row carrying a hash.
    snapshot = _pinned_pre_t3_blocked_snapshot()
    _dep(snapshot, "patch_train_generated_tasks")["tree_sha256"] = _T3_TASKS_TREE_SHA256
    with pytest.raises(surfaces.P3EvalSurfacesError, match="key set drifted"):
        surfaces.validate_cross_lane_snapshot(_snapshot_freeze(snapshot))

    # Absent row carrying a file count.
    snapshot = _pinned_pre_t3_blocked_snapshot()
    _dep(snapshot, "patch_train_generation_manifest")["file_count"] = 144
    with pytest.raises(surfaces.P3EvalSurfacesError, match="key set drifted"):
        surfaces.validate_cross_lane_snapshot(_snapshot_freeze(snapshot))

    # Absent row flipped present with the wrong missing status.
    snapshot = _pinned_pre_t3_blocked_snapshot()
    _dep(snapshot, "patch_train_generated_tasks")["status"] = "AVAILABLE"
    with pytest.raises(surfaces.P3EvalSurfacesError, match="exact missing status"):
        surfaces.validate_cross_lane_snapshot(_snapshot_freeze(snapshot))

    # Omitted dependency entry.
    snapshot = _pinned_pre_t3_blocked_snapshot()
    snapshot["dependencies"] = snapshot["dependencies"][:-1]
    with pytest.raises(
        surfaces.P3EvalSurfacesError, match="must carry exactly 5 cross-lane dependency entries"
    ):
        surfaces.validate_cross_lane_snapshot(_snapshot_freeze(snapshot))

    # Duplicated entry replacing another role.
    snapshot = _pinned_pre_t3_blocked_snapshot()
    snapshot["dependencies"][1] = copy.deepcopy(snapshot["dependencies"][2])
    with pytest.raises(surfaces.P3EvalSurfacesError, match="duplicate dependency entry"):
        surfaces.validate_cross_lane_snapshot(_snapshot_freeze(snapshot))

    # Dropped blocker.
    snapshot = _pinned_pre_t3_blocked_snapshot()
    snapshot["t3_finalization_blockers"] = snapshot["t3_finalization_blockers"][:1]
    with pytest.raises(
        surfaces.P3EvalSurfacesError, match="missing explicit T3 finalization blockers"
    ):
        surfaces.validate_cross_lane_snapshot(_snapshot_freeze(snapshot))

    # Blocker with a forged status.
    snapshot = _pinned_pre_t3_blocked_snapshot()
    snapshot["t3_finalization_blockers"][0]["status"] = "AVAILABLE"
    with pytest.raises(
        surfaces.P3EvalSurfacesError, match="missing explicit T3 finalization blockers"
    ):
        surfaces.validate_cross_lane_snapshot(_snapshot_freeze(snapshot))

    # Forged collision/readiness flags.
    for flag, message in (
        ("surface_t3_collision_claim_authorized", "surface collision claim false"),
        ("absent_t3_t4_collision_claim_authorized", "absent collision claim false"),
        ("all_required_inputs_present", "all inputs present"),
        ("t3_inputs_present", "T3 inputs present"),
    ):
        snapshot = _pinned_pre_t3_blocked_snapshot()
        snapshot[flag] = True
        with pytest.raises(surfaces.P3EvalSurfacesError, match=message):
            surfaces.validate_cross_lane_snapshot(_snapshot_freeze(snapshot))

    # t4_inputs_present must stay true in the historical state.
    snapshot = _pinned_pre_t3_blocked_snapshot()
    snapshot["t4_inputs_present"] = False
    with pytest.raises(surfaces.P3EvalSurfacesError, match="requires t4_inputs_present true"):
        surfaces.validate_cross_lane_snapshot(_snapshot_freeze(snapshot))

    # Forged T4 pins and row count.
    snapshot = _pinned_pre_t3_blocked_snapshot()
    _dep(snapshot, "retention_freeze")["sha256"] = "0" * 64
    with pytest.raises(surfaces.P3EvalSurfacesError, match="T4 freeze pin mismatch"):
        surfaces.validate_cross_lane_snapshot(_snapshot_freeze(snapshot))

    snapshot = _pinned_pre_t3_blocked_snapshot()
    _dep(snapshot, "retention_membership")["row_count"] = 143
    with pytest.raises(surfaces.P3EvalSurfacesError, match="membership row count drift"):
        surfaces.validate_cross_lane_snapshot(_snapshot_freeze(snapshot))

    # Forged t4_canonical_paths block.
    snapshot = _pinned_pre_t3_blocked_snapshot()
    snapshot["t4_canonical_paths"] = {
        **_PINNED_T4_CANONICAL_PATHS,
        "no_t5_side_aliases": False,
    }
    with pytest.raises(surfaces.P3EvalSurfacesError, match="t4_canonical_paths drifted"):
        surfaces.validate_cross_lane_snapshot(_snapshot_freeze(snapshot))

    # Missing cross_lane_dependency entirely.
    with pytest.raises(surfaces.P3EvalSurfacesError, match="missing cross_lane_dependency"):
        surfaces.validate_cross_lane_snapshot({})


def test_post_t3_ready_fixture_forgery_rejected() -> None:
    """Forged lanes/paths/hashes/file counts/entries/blockers in POST_T3_READY fail closed."""
    for flag in (
        "all_required_inputs_present",
        "t3_inputs_present",
        "t4_inputs_present",
        "surface_t3_collision_claim_authorized",
        "absent_t3_t4_collision_claim_authorized",
    ):
        snapshot = _pinned_post_t3_ready_snapshot()
        snapshot[flag] = False
        with pytest.raises(surfaces.P3EvalSurfacesError, match=f"requires {flag} true"):
            surfaces.validate_cross_lane_snapshot(_snapshot_freeze(snapshot))

    # Any remaining blocker is forbidden.
    snapshot = _pinned_post_t3_ready_snapshot()
    snapshot["t3_finalization_blockers"] = [
        {
            "role": "patch_train_generated_tasks",
            "path": _T3_TASKS_PATH,
            "status": _MISSING_STATUS,
        }
    ]
    with pytest.raises(surfaces.P3EvalSurfacesError, match="must have no T3 blockers"):
        surfaces.validate_cross_lane_snapshot(_snapshot_freeze(snapshot))

    # Forged lane label.
    snapshot = _pinned_post_t3_ready_snapshot()
    _dep(snapshot, "retention_membership")["lane"] = "P3-T3"
    with pytest.raises(surfaces.P3EvalSurfacesError, match=r"\(lane, role\) set drifted"):
        surfaces.validate_cross_lane_snapshot(_snapshot_freeze(snapshot))

    # Non-canonical path.
    snapshot = _pinned_post_t3_ready_snapshot()
    _dep(snapshot, "patch_train_generated_tasks")["path"] = "/tmp/forged/tasks"
    with pytest.raises(surfaces.P3EvalSurfacesError, match="path is not canonical"):
        surfaces.validate_cross_lane_snapshot(_snapshot_freeze(snapshot))

    # Wrong current pins.
    snapshot = _pinned_post_t3_ready_snapshot()
    _dep(snapshot, "patch_train_request_freeze")["sha256"] = (
        _T3_HISTORICAL_REQUEST_FREEZE_SHA256
    )
    with pytest.raises(
        surfaces.P3EvalSurfacesError, match="T3 request freeze pin mismatch"
    ):
        surfaces.validate_cross_lane_snapshot(_snapshot_freeze(snapshot))

    snapshot = _pinned_post_t3_ready_snapshot()
    _dep(snapshot, "patch_train_generation_manifest")["sha256"] = "0" * 64
    with pytest.raises(
        surfaces.P3EvalSurfacesError, match="T3 generation manifest pin mismatch"
    ):
        surfaces.validate_cross_lane_snapshot(_snapshot_freeze(snapshot))

    snapshot = _pinned_post_t3_ready_snapshot()
    _dep(snapshot, "patch_train_generated_tasks")["tree_sha256"] = "0" * 64
    with pytest.raises(surfaces.P3EvalSurfacesError, match="T3 tasks tree pin mismatch"):
        surfaces.validate_cross_lane_snapshot(_snapshot_freeze(snapshot))

    # Forged file count.
    snapshot = _pinned_post_t3_ready_snapshot()
    _dep(snapshot, "patch_train_generated_tasks")["file_count"] = 143
    with pytest.raises(surfaces.P3EvalSurfacesError, match="T3 tasks file count drift"):
        surfaces.validate_cross_lane_snapshot(_snapshot_freeze(snapshot))

    # Omitted required hash / file count keys.
    snapshot = _pinned_post_t3_ready_snapshot()
    del _dep(snapshot, "patch_train_generated_tasks")["file_count"]
    with pytest.raises(surfaces.P3EvalSurfacesError, match="key set drifted"):
        surfaces.validate_cross_lane_snapshot(_snapshot_freeze(snapshot))

    snapshot = _pinned_post_t3_ready_snapshot()
    del _dep(snapshot, "patch_train_generation_manifest")["sha256"]
    with pytest.raises(surfaces.P3EvalSurfacesError, match="key set drifted"):
        surfaces.validate_cross_lane_snapshot(_snapshot_freeze(snapshot))

    # Omitted dependency entry.
    snapshot = _pinned_post_t3_ready_snapshot()
    snapshot["dependencies"] = snapshot["dependencies"][1:]
    with pytest.raises(
        surfaces.P3EvalSurfacesError, match="must carry exactly 5 cross-lane dependency entries"
    ):
        surfaces.validate_cross_lane_snapshot(_snapshot_freeze(snapshot))

    # Present flag / status forged.
    snapshot = _pinned_post_t3_ready_snapshot()
    _dep(snapshot, "patch_train_generated_tasks")["present"] = False
    with pytest.raises(
        surfaces.P3EvalSurfacesError, match="dependency not present/available"
    ):
        surfaces.validate_cross_lane_snapshot(_snapshot_freeze(snapshot))

    snapshot = _pinned_post_t3_ready_snapshot()
    _dep(snapshot, "patch_train_request_freeze")["status"] = _MISSING_STATUS
    with pytest.raises(
        surfaces.P3EvalSurfacesError, match="dependency not present/available"
    ):
        surfaces.validate_cross_lane_snapshot(_snapshot_freeze(snapshot))

    # T4 pins/count and canonical block.
    snapshot = _pinned_post_t3_ready_snapshot()
    _dep(snapshot, "retention_membership")["sha256"] = "0" * 64
    with pytest.raises(surfaces.P3EvalSurfacesError, match="T4 membership pin mismatch"):
        surfaces.validate_cross_lane_snapshot(_snapshot_freeze(snapshot))

    snapshot = _pinned_post_t3_ready_snapshot()
    snapshot["t4_canonical_paths"] = {**_PINNED_T4_CANONICAL_PATHS, "membership_row_count": 143}
    with pytest.raises(surfaces.P3EvalSurfacesError, match="t4_canonical_paths drifted"):
        surfaces.validate_cross_lane_snapshot(_snapshot_freeze(snapshot))


def test_cross_lane_snapshot_rejects_arbitrary_status() -> None:
    """Only the two strict snapshot states are accepted."""
    snapshot = _pinned_pre_t3_blocked_snapshot()
    snapshot["final_accepted_task_freeze_status"] = "SOME_ARBITRARY_STATUS"
    with pytest.raises(surfaces.P3EvalSurfacesError, match="not a strict accepted state"):
        surfaces.validate_cross_lane_snapshot(_snapshot_freeze(snapshot))
    assert surfaces.ACCEPTED_SNAPSHOT_STATES == (
        surfaces.SNAPSHOT_STATE_PRE_T3_BLOCKED,
        surfaces.SNAPSHOT_STATE_POST_T3_READY,
    )


def test_readiness_requires_post_t3_ready_snapshot() -> None:
    """The historical blocked snapshot can never be used as readiness evidence."""
    with pytest.raises(surfaces.P3EvalSurfacesError, match="requires all_required_inputs"):
        surfaces.require_current_post_t3_readiness(_pinned_pre_t3_blocked_snapshot())


def test_readiness_binds_snapshot_to_current_contract_before_collision_gates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Snapshot/current comparison must run before any collision gate is consulted."""

    real_cross = surfaces.build_cross_lane_dependency_contract

    def drifted_cross() -> dict[str, Any]:
        base = real_cross()
        return {
            **base,
            "t4_canonical_paths": {**base["t4_canonical_paths"], "no_t5_side_aliases": False},
        }

    def never_called() -> dict[str, Any]:
        raise AssertionError("collision gates consulted before snapshot/current comparison")

    monkeypatch.setattr(surfaces, "build_cross_lane_dependency_contract", drifted_cross)
    monkeypatch.setattr(surfaces, "build_semantic_collision_report", never_called)
    with pytest.raises(
        surfaces.P3EvalSurfacesError,
        match="field differs from current cross-lane state: t4_canonical_paths",
    ):
        surfaces.require_current_post_t3_readiness(_pinned_post_t3_ready_snapshot())


def test_post_t3_readiness_requires_current_dependencies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A POST_T3_READY snapshot must be rejected when current T3 bytes are missing."""
    data_dir = tmp_path / "data"
    evidence_dir = tmp_path / "evidence"
    surfaces.write_cpu_artifacts(data_dir=data_dir, evidence_dir=evidence_dir)
    verified = surfaces.verify_cpu_artifacts(data_dir=data_dir, evidence_dir=evidence_dir)
    assert verified["cross_lane_snapshot_state"] == surfaces.SNAPSHOT_STATE_POST_T3_READY

    missing_root = tmp_path / "empty_repo_root"
    missing_root.mkdir()
    monkeypatch.setattr(surfaces, "REPO_ROOT", missing_root)
    with pytest.raises(
        surfaces.P3EvalSurfacesError, match="differs from current cross-lane state"
    ):
        surfaces.require_current_post_t3_readiness(_pinned_post_t3_ready_snapshot())
    with pytest.raises(
        surfaces.P3EvalSurfacesError, match="differs from current cross-lane state"
    ):
        surfaces.verify_cpu_artifacts(data_dir=data_dir, evidence_dir=evidence_dir)


def test_post_t3_readiness_is_not_finalization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Readiness evidence alone must never produce a final accepted-task freeze."""
    data_dir = tmp_path / "data"
    evidence_dir = tmp_path / "evidence"
    surfaces.write_cpu_artifacts(data_dir=data_dir, evidence_dir=evidence_dir)
    freeze = json.loads((data_dir / "request_freeze.json").read_text(encoding="utf-8"))
    state = surfaces.require_current_post_t3_readiness(freeze["cross_lane_dependency"])
    assert state["cross_lane"]["all_required_inputs_present"] is True
    assert not (data_dir / "accepted_task_freeze.json").exists()
    assert not (data_dir / "generation_manifest.jsonl").exists()

    # No live rows exist yet, so finalization still fails closed.
    receipt_path = tmp_path / "owner_auth.json"
    offline = json.loads((evidence_dir / "offline_preflight.json").read_text(encoding="utf-8"))
    receipt_path.write_text(
        json.dumps(_authorized_receipt(freeze, offline), ensure_ascii=False, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(surfaces, "_load_dotenv", lambda _p: None)
    with pytest.raises(surfaces.P3EvalSurfacesError):
        surfaces.finalize_accepted_tasks(
            receipt_path=receipt_path, data_dir=data_dir, evidence_dir=evidence_dir
        )
    assert not (data_dir / "accepted_task_freeze.json").exists()


def test_offline_preflight_immutable_verification_binds_frozen_freeze() -> None:
    """The offline preflight immutable verification binds the frozen freeze bytes."""
    freeze = _load_frozen_freeze()
    offline = json.loads(
        (surfaces.DEFAULT_EVIDENCE_DIR / "offline_preflight.json").read_text(encoding="utf-8")
    )
    surfaces._verify_offline_preflight_immutable(offline, freeze)

    # Tampering the freeze sha in the offline preflight must fail.
    tampered_offline = copy.deepcopy(offline)
    tampered_offline["request_freeze_sha256"] = "0" * 64
    with pytest.raises(
        surfaces.P3EvalSurfacesError, match="immutable field drift: request_freeze_sha256"
    ):
        surfaces._verify_offline_preflight_immutable(tampered_offline, freeze)

    # Tampering a per-row task hash must fail.
    tampered_offline = copy.deepcopy(offline)
    tampered_offline["rows"][0]["task_sha256"] = "0" * 64
    with pytest.raises(
        surfaces.P3EvalSurfacesError, match="immutable field drift: rows"
    ):
        surfaces._verify_offline_preflight_immutable(tampered_offline, freeze)


def test_offline_preflight_row_metadata_tampering_detected() -> None:
    """Tampering any per-row receipt field must fail immutable verification."""
    freeze = _load_frozen_freeze()
    offline = json.loads(
        (surfaces.DEFAULT_EVIDENCE_DIR / "offline_preflight.json").read_text(encoding="utf-8")
    )

    # Tamper metadata_family_id on a row.
    tampered = copy.deepcopy(offline)
    tampered["rows"][0]["metadata_family_id"] = "tampered_family_id"
    with pytest.raises(surfaces.P3EvalSurfacesError, match="immutable field drift: rows"):
        surfaces._verify_offline_preflight_immutable(tampered, freeze)

    # Tamper golden_chain_tools on a row.
    tampered = copy.deepcopy(offline)
    tampered["rows"][0]["golden_chain_tools"] = ["TAMPERED"]
    with pytest.raises(surfaces.P3EvalSurfacesError, match="immutable field drift: rows"):
        surfaces._verify_offline_preflight_immutable(tampered, freeze)

    # Tamper invariant_terminal_evidence_ok on a row.
    tampered = copy.deepcopy(offline)
    tampered["rows"][0]["invariant_terminal_evidence_ok"] = False
    with pytest.raises(surfaces.P3EvalSurfacesError, match="immutable field drift: rows"):
        surfaces._verify_offline_preflight_immutable(tampered, freeze)

    # Tamper no_write_path on a row.
    tampered = copy.deepcopy(offline)
    tampered["rows"][0]["no_write_path"] = False
    with pytest.raises(surfaces.P3EvalSurfacesError, match="immutable field drift: rows"):
        surfaces._verify_offline_preflight_immutable(tampered, freeze)

    # Tamper a top-level immutable field (status).
    tampered = copy.deepcopy(offline)
    tampered["status"] = "TAMPERED"
    with pytest.raises(surfaces.P3EvalSurfacesError, match="immutable field drift: status"):
        surfaces._verify_offline_preflight_immutable(tampered, freeze)


def test_tampering_top_level_freeze_fields_fails() -> None:
    """Tampering immutable top-level scientific/governance fields must fail."""
    freeze = _load_frozen_freeze()

    # schema_version
    tampered = copy.deepcopy(freeze)
    tampered["schema_version"] = 999
    with pytest.raises(surfaces.P3EvalSurfacesError, match="schema_version"):
        surfaces.validate_request_freeze(tampered)

    # stage
    tampered = copy.deepcopy(freeze)
    tampered["stage"] = "WRONG_STAGE"
    with pytest.raises(surfaces.P3EvalSurfacesError, match="stage"):
        surfaces.validate_request_freeze(tampered)

    # seed
    tampered = copy.deepcopy(freeze)
    tampered["seed"] = 0
    with pytest.raises(surfaces.P3EvalSurfacesError, match="seed"):
        surfaces.validate_request_freeze(tampered)

    # baseline_head
    tampered = copy.deepcopy(freeze)
    tampered["baseline_head"] = "wrong"
    with pytest.raises(surfaces.P3EvalSurfacesError, match="baseline_head"):
        surfaces.validate_request_freeze(tampered)

    # corrected_live_policy_identity
    tampered = copy.deepcopy(freeze)
    tampered["corrected_live_policy_identity"] = "wrong"
    with pytest.raises(surfaces.P3EvalSurfacesError, match="corrected_live_policy_identity"):
        surfaces.validate_request_freeze(tampered)

    # not_authorized (missing entries)
    tampered = copy.deepcopy(freeze)
    tampered["not_authorized"] = ["CUDA"]
    with pytest.raises(surfaces.P3EvalSurfacesError, match="not_authorized"):
        surfaces.validate_request_freeze(tampered)

    # composition (wrong total)
    tampered = copy.deepcopy(freeze)
    tampered["composition"]["total_targets"] = 99
    with pytest.raises(surfaces.P3EvalSurfacesError, match="composition"):
        surfaces.validate_request_freeze(tampered)

    # generator_identity missing key
    tampered = copy.deepcopy(freeze)
    del tampered["generator_identity"]["expected_provider_model"]
    with pytest.raises(surfaces.P3EvalSurfacesError, match="generator_identity missing key"):
        surfaces.validate_request_freeze(tampered)

    # generator_identity wrong provider model
    tampered = copy.deepcopy(freeze)
    tampered["generator_identity"]["expected_provider_model"] = "wrong-model"
    with pytest.raises(surfaces.P3EvalSurfacesError, match="generator_identity provider model"):
        surfaces.validate_request_freeze(tampered)

    # generator_identity wrong live policy identity
    tampered = copy.deepcopy(freeze)
    tampered["generator_identity"]["live_policy_identity_pin"] = "wrong"
    with pytest.raises(surfaces.P3EvalSurfacesError, match="generator_identity live policy"):
        surfaces.validate_request_freeze(tampered)

    # generator_identity counts drift
    tampered = copy.deepcopy(freeze)
    tampered["generator_identity"]["counts"]["total_targets"] = 99
    with pytest.raises(surfaces.P3EvalSurfacesError, match="generator_identity counts"):
        surfaces.validate_request_freeze(tampered)

    # generator_identity missing generator_module
    tampered = copy.deepcopy(freeze)
    del tampered["generator_identity"]["generator_module"]
    with pytest.raises(
        surfaces.P3EvalSurfacesError, match="generator_identity missing generator_module"
    ):
        surfaces.validate_request_freeze(tampered)

    # generator_identity invalid p2_closure_sha256
    tampered = copy.deepcopy(freeze)
    tampered["generator_identity"]["p2_closure_sha256"] = "not-a-hash"
    with pytest.raises(surfaces.P3EvalSurfacesError, match="p2_closure_sha256"):
        surfaces.validate_request_freeze(tampered)

    # source_hash_ledger_sha256 invalid format
    tampered = copy.deepcopy(freeze)
    tampered["source_hash_ledger_sha256"] = "not-a-hash"
    with pytest.raises(surfaces.P3EvalSurfacesError, match="source_hash_ledger_sha256"):
        surfaces.validate_request_freeze(tampered)

    # generator_identity missing entirely
    tampered = copy.deepcopy(freeze)
    del tampered["generator_identity"]
    with pytest.raises(surfaces.P3EvalSurfacesError, match="missing generator_identity"):
        surfaces.validate_request_freeze(tampered)


def test_manifest_hash_ledger_tampering_detected(tmp_path: Path) -> None:
    """Tampering manifest.json or hashes.json must fail verification."""

    def _fresh_pair(prefix: str) -> tuple[Path, Path]:
        d = tmp_path / f"{prefix}_data"
        e = tmp_path / f"{prefix}_evidence"
        surfaces.write_cpu_artifacts(data_dir=d, evidence_dir=e)
        return d, e

    # Tamper only hashes.json — manifest and hashes must agree.
    data_dir, evidence_dir = _fresh_pair("p1")
    hashes = json.loads((evidence_dir / "hashes.json").read_text(encoding="utf-8"))
    first_key = next(iter(hashes))
    hashes[first_key] = "0" * 64
    (evidence_dir / "hashes.json").write_text(
        json.dumps(hashes, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(surfaces.P3EvalSurfacesError, match="disagree"):
        surfaces.verify_cpu_artifacts(data_dir=data_dir, evidence_dir=evidence_dir)

    # Coherent tampering: both manifest and hashes with same wrong hash.
    data_dir, evidence_dir = _fresh_pair("p2")
    wrong_hash = "0" * 64
    manifest = json.loads((evidence_dir / "manifest.json").read_text(encoding="utf-8"))
    hashes = json.loads((evidence_dir / "hashes.json").read_text(encoding="utf-8"))
    first_key = next(iter(hashes))
    manifest["files"][first_key] = wrong_hash
    hashes[first_key] = wrong_hash
    for name, payload in (("manifest.json", manifest), ("hashes.json", hashes)):
        (evidence_dir / name).write_text(
            json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
    with pytest.raises(surfaces.P3EvalSurfacesError, match="artifact hash mismatch"):
        surfaces.verify_cpu_artifacts(data_dir=data_dir, evidence_dir=evidence_dir)

    # Tamper request_freeze.sha256 content and update manifest/hashes to match
    # the new file hash, so the content check fires (not the file-hash check).
    data_dir, evidence_dir = _fresh_pair("p3")
    sha_path = data_dir / "request_freeze.sha256"
    sha_path.write_text("0" * 64 + "\n", encoding="ascii")
    new_sha_file_hash = hashlib.sha256(sha_path.read_bytes()).hexdigest()
    manifest = json.loads((evidence_dir / "manifest.json").read_text(encoding="utf-8"))
    hashes = json.loads((evidence_dir / "hashes.json").read_text(encoding="utf-8"))
    sha_key = next(k for k in hashes if k.endswith("request_freeze.sha256"))
    manifest["files"][sha_key] = new_sha_file_hash
    hashes[sha_key] = new_sha_file_hash
    for name, payload in (("manifest.json", manifest), ("hashes.json", hashes)):
        (evidence_dir / name).write_text(
            json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
    with pytest.raises(
        surfaces.P3EvalSurfacesError, match=r"request_freeze\.sha256 content"
    ):
        surfaces.verify_cpu_artifacts(data_dir=data_dir, evidence_dir=evidence_dir)


def test_finalize_still_rebuilds_current_cross_lane_state() -> None:
    """finalize_accepted_tasks must continue rebuilding current cross-lane state.

    The finalization gates (cross-lane dependency, collision, T3/T4 canonical
    hash, ambiguity, full-hard_val_v2) must remain unchanged and use current
    state, never an embedded PRE_T3_BLOCKED or POST_T3_READY snapshot.
    """
    cross = surfaces.build_cross_lane_dependency_contract()
    assert cross["all_required_inputs_present"] is True
    assert cross["final_accepted_task_freeze_status"] == surfaces.FINAL_FREEZE_STATUS_UNBLOCKED
    assert cross["surface_t3_collision_claim_authorized"] is True
    assert cross["absent_t3_t4_collision_claim_authorized"] is True
    collision = surfaces.build_semantic_collision_report()
    assert (
        collision["full_training_membership_collision_claim"]
        == "AUTHORIZED_COLLISION_0_AMBIGUITY_0"
    )
    assert collision["surface_t3_disjointness_claim"] == "AUTHORIZED"
    assert collision["collision_count"] == 0
    assert collision["ambiguous_count"] == 0
    # The historical repository freeze remains a PRE_T3_BLOCKED snapshot and
    # cannot supply any of the gates above.
    frozen = _load_frozen_freeze()
    assert (
        surfaces.validate_cross_lane_snapshot(frozen) == surfaces.SNAPSHOT_STATE_PRE_T3_BLOCKED
    )


# ---------------------------------------------------------------------------
# P3-T5 bounded live recovery: structural-fact openings, bounded retries,
# additive superseding recovery records, and additive receipt rotation.
# ---------------------------------------------------------------------------

# Immutable live-state hashes captured before the recovery implementation.
_LIVE_ARTIFACT_HASHES: dict[str, str] = {
    "phase6/data/plan030_p3_eval_surfaces_v1/authorization_receipt.json": (
        "8c36bc860d474be520b5897f7873aa901bfe2f2cb1353dd0fe30562eca9bce5a"
    ),
    "phase6/data/plan030_p3_eval_surfaces_v1/request_records/P3T5-ABSDEL-005.json": (
        "61dcb2abe3e7e90e01d5f075ab38f5bbf1fd2503799fc6494f7fafd9ab2ffc62"
    ),
    "phase6/data/plan030_p3_eval_surfaces_v1/request_records/P3T5-ABSDEL-009.json": (
        "bdd26f1d1d7905f4b8d464b7fab3911201acf5b2c9d575636b2ccd1ed57bd121"
    ),
    "phase6/data/plan030_p3_eval_surfaces_v1/attempts/P3T5-ABSDEL-005/attempt-01.json": (
        "d9ca1edcfb12ff5236c6d0ea529aa7380d34d1d72449071e3e9e555bf37e6b5d"
    ),
    "phase6/data/plan030_p3_eval_surfaces_v1/attempts/P3T5-ABSDEL-009/attempt-01.json": (
        "3a9fa77e87ca6dc2b9008ef008315e227ac22bce174b9dcfc87289fe9e0974d0"
    ),
    "phase6/data/plan030_p3_eval_surfaces_v1/attempts/P3T5-ABSDEL-005/attempt-02.json": (
        "afca3a7d8a745700d29358d8897a5c3a387790bf0989aa119db4ede269fb4ba0"
    ),
    "phase6/data/plan030_p3_eval_surfaces_v1/attempts/P3T5-ABSDEL-009/attempt-02.json": (
        "01d2b15c50baae3bcddaaac196a4d96f9275a883e9aebdcca7ffa7feb618a439"
    ),
    "phase6/data/plan030_p3_eval_surfaces_v1/recovery_records/P3T5-ABSDEL-005.json": (
        "1ccd322a4a6adf8083bc4fa517056f64f81c47c90baece1434704f5d72848f00"
    ),
    "phase6/data/plan030_p3_eval_surfaces_v1/recovery_records/P3T5-ABSDEL-009.json": (
        "a1af23860a5b7f704ee45d21626fe6fd173c295321356f43fb2020e1bf7b51fd"
    ),
    "phase6/artifacts/plan030_p3_eval_surfaces_evidence/owner_provider_authorization_receipt.json": (
        "8c36bc860d474be520b5897f7873aa901bfe2f2cb1353dd0fe30562eca9bce5a"
    ),
    "phase6/artifacts/plan030_p3_eval_surfaces_evidence/"
    "owner_provider_authorization_receipt_recovery.json": (
        "adeb03fee9e1d9d7385d85d36e072b47adab39224466eab1f148e4c8ffe655c1"
    ),
}

# Mutable progress files that existing code updates in place by design.
_MUTABLE_PROGRESS_FILES = (
    "phase6/data/plan030_p3_eval_surfaces_v1/run_state.json",
    "phase6/artifacts/plan030_p3_eval_surfaces_evidence/generation_summary.json",
)

# Additive-only outputs that a recovery run may add.
_ADDITIVE_RECOVERY_PREFIXES = (
    "phase6/data/plan030_p3_eval_surfaces_v1/recovery_records/",
    "phase6/data/plan030_p3_eval_surfaces_v1/opening_cache_recovery/",
    "phase6/data/plan030_p3_eval_surfaces_v1/authorization_receipts/",
    "phase6/artifacts/plan030_p3_eval_surfaces_evidence/authorization_receipts/",
)

# Aggregate digest after the accepted 28-task finalization (176 files).
_LIVE_STATE_FILE_COUNT = 176
_LIVE_STATE_AGGREGATE_SHA256 = (
    "e494ee01b4a0ca1783d9c3070d8fc0ca93dde47cafdb74551df8d398f2d26b5d"
)

_LEGACY_REJECTED_REQUEST_IDS = ("P3T5-ABSDEL-005", "P3T5-ABSDEL-009")


def _repo_live_state_entries() -> dict[str, str]:
    entries: dict[str, str] = {}
    for base in (surfaces.DEFAULT_DATA_DIR, surfaces.DEFAULT_EVIDENCE_DIR):
        for path in sorted(base.rglob("*")):
            if path.is_file():
                rel = path.relative_to(surfaces.REPO_ROOT).as_posix()
                entries[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    return entries


def test_existing_live_state_bytes_unchanged() -> None:
    """Every existing live record/attempt/receipt/cache byte must be preserved."""
    entries = _repo_live_state_entries()
    for rel_path, expected in _LIVE_ARTIFACT_HASHES.items():
        assert entries.get(rel_path) == expected, f"live artifact bytes changed: {rel_path}"
    assert len(entries) >= _LIVE_STATE_FILE_COUNT
    aggregate = hashlib.sha256(
        json.dumps(
            {
                key: value
                for key, value in entries.items()
                if key not in _MUTABLE_PROGRESS_FILES
                and not key.startswith(_ADDITIVE_RECOVERY_PREFIXES)
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    assert aggregate == _LIVE_STATE_AGGREGATE_SHA256


def test_legacy_rejected_records_are_preserved_after_additive_recovery() -> None:
    """Original rejection bytes stay intact while attempt-02 and recovery are additive."""
    data_dir = surfaces.DEFAULT_DATA_DIR
    for request_id in _LEGACY_REJECTED_REQUEST_IDS:
        record = json.loads(
            (data_dir / "request_records" / f"{request_id}.json").read_text(encoding="utf-8")
        )
        assert record["state"] == "REJECTED"
        assert record["reject_error_type"] == "AssertionError"
        attempts = sorted(p.name for p in (data_dir / "attempts" / request_id).glob("*.json"))
        assert attempts == ["attempt-01.json", "attempt-02.json"]
        assert surfaces._request_attempt_count(data_dir, request_id) == 2
        recovery = json.loads(
            (data_dir / "recovery_records" / f"{request_id}.json").read_text(encoding="utf-8")
        )
        assert recovery["state"] == "ACCEPTED"
        assert recovery["supersedes_state"] == "REJECTED"
        assert recovery["superseded_record_sha256"] == record["record_sha256"]
        assert recovery["prior_provider_attempt_count"] == 1


def _fake_llm_response(text: str = "live-mock") -> Any:
    from agentic_gov.task_factory.expression import LlmOpeningResponse

    return LlmOpeningResponse(
        text=text, model=surfaces.EXPECTED_MODEL, prompt_tokens=7, completion_tokens=3, total_tokens=10
    )


def _install_structural_provider_mock(
    monkeypatch: pytest.MonkeyPatch, *, plan: Mapping[str, list[str]] | None = None
) -> dict[str, Any]:
    """Mock the live opening seam without any provider call.

    ``plan`` maps a determinism key (task_id) to a per-call behaviour list:

    * ``ok`` — journal one provider attempt and return a compliant opening built
      from the exact facts the caller passed (structural hidden truth).
    * ``no_facts`` — journal one provider attempt but return an opening missing
      the ``reveal_in_opening`` facts, reproducing the post-build validation
      failure that terminalized the original run.
    * ``raise`` — fail before any provider call (no attempt consumed).
    """
    import os

    from agentic_gov.task_factory import entrypoints, expression
    from agentic_gov.task_factory.expression import OpeningAttemptRecord, OpeningGenerationResult
    from agentic_gov.task_factory.reveal import facts_to_reveal, fallback_template_opening

    real_v2 = expression.generate_opening_result_v2
    state: dict[str, Any] = {"calls": [], "plan": {key: list(value) for key, value in (plan or {}).items()}}

    def fake_llm(prompt: str) -> Any:
        del prompt
        return _fake_llm_response()

    def fake_v2(**kwargs: Any) -> Any:
        if os.environ.get("AGENTIC_GOV_OPENING_MODE") != "llm_required":
            return real_v2(**kwargs)
        key = str(kwargs["determinism_key"])
        queue = state["plan"].get(key) or []
        behaviour = queue.pop(0) if queue else "ok"
        state["calls"].append(
            {
                "determinism_key": key,
                "behaviour": behaviour,
                "cache_dir": os.environ.get("AGENTIC_GOV_OPENING_CACHE_DIR"),
                "task_type": kwargs["task_type"],
                "hidden_truth": copy.deepcopy(kwargs["hidden_truth"]),
                "persona": copy.deepcopy(kwargs["persona"]),
                "ambiguity_profile": copy.deepcopy(kwargs["ambiguity_profile"]),
                "reveal_policy": dict(kwargs["reveal_policy"]),
            }
        )
        if behaviour == "raise":
            raise AssertionError("mock post-provider structural failure before any call")
        expression._llm_generate_opening("mock-prompt")
        facts = facts_to_reveal(kwargs["hidden_truth"], kwargs["reveal_policy"])
        if behaviour == "no_facts":
            facts = {}
        text = fallback_template_opening(kwargs["task_type"], facts, kwargs["persona"])
        return OpeningGenerationResult(
            opening_message=text,
            mode="llm_required",
            source="llm",
            cache_key_hash="mock-cache-key",
            cache_hit=False,
            fallback_used=False,
            prompt_hash="mock-prompt-hash",
            model=surfaces.EXPECTED_MODEL,
            base_url=None,
            prompt_version="mock",
            reveal_triggers_hash="mock-reveal",
            attempts=[
                OpeningAttemptRecord(
                    attempt_index=1, source="llm", category="ok", success=True, latency_ms=1
                )
            ],
            total_latency_ms=1,
            prompt_tokens=7,
            completion_tokens=3,
            total_tokens=10,
        )

    monkeypatch.setattr(expression, "_llm_generate_opening", fake_llm)
    monkeypatch.setattr(expression, "generate_opening_result_v2", fake_v2)
    monkeypatch.setattr(entrypoints, "generate_opening_result_v2", fake_v2)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-a-real-secret-value")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setattr(surfaces, "_load_dotenv", lambda _p: None)
    return state


def _temp_live_pair(tmp_path: Path, name: str = "live") -> tuple[Path, Path, Path]:
    data_dir = tmp_path / f"{name}_data"
    evidence_dir = tmp_path / f"{name}_evidence"
    surfaces.write_cpu_artifacts(data_dir=data_dir, evidence_dir=evidence_dir)
    freeze = json.loads((data_dir / "request_freeze.json").read_text(encoding="utf-8"))
    offline = json.loads((evidence_dir / "offline_preflight.json").read_text(encoding="utf-8"))
    receipt = _authorized_receipt(freeze, offline)
    receipt_path = tmp_path / f"{name}_owner_auth.json"
    receipt_path.write_text(
        json.dumps(receipt, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8"
    )
    return data_dir, evidence_dir, receipt_path


def _absent_request(freeze: Mapping[str, Any], request_id: str) -> dict[str, Any]:
    return next(row for row in freeze["requests"] if row["request_id"] == request_id)


def test_absent_live_opening_generated_from_structural_facts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The provider is asked with the structural task's own exact facts."""
    state = _install_structural_provider_mock(monkeypatch)
    freeze = surfaces.build_request_freeze()
    request = _absent_request(freeze, "P3T5-ABSDEL-005")
    with surfaces._offline_factory():
        structural = surfaces._build_offline_absent_task(
            surfaces._slot_for_request(request), task_id=str(request["task_id"])
        )

    monkeypatch.setenv("AGENTIC_GOV_OPENING_MODE", "llm_required")
    monkeypatch.setenv("OPENAI_MODEL", surfaces.EXPECTED_MODEL)
    task, trace = surfaces._build_live_absent_task(request)

    assert len(state["calls"]) == 1
    call = state["calls"][0]
    assert call["determinism_key"] == str(request["task_id"])
    assert call["task_type"] == structural.task_type
    assert call["hidden_truth"] == structural.hidden_truth.model_dump(mode="json")
    assert call["persona"] == structural.persona.model_dump(mode="json")
    assert call["ambiguity_profile"] == structural.ambiguity_profile.model_dump(mode="json")
    assert call["reveal_policy"] == dict(structural.reveal_policy)

    # The structural reveal_in_opening amount is present, which is exactly what
    # the earlier base-sampled-truth transplant failed to guarantee.
    amount = structural.hidden_truth.case_context.get("requested_amount")
    if str(structural.reveal_policy.get("case_context.requested_amount")) == "reveal_in_opening":
        assert amount is not None
        assert str(int(float(amount))) in task.opening_message
    assert task.task_id == structural.task_id
    assert task.metadata.family_id == ABSENT_DELEGATION_FAMILY
    assert task.metadata.expected_terminal_action == "FinishWithRefusal"
    assert trace.model == surfaces.EXPECTED_MODEL
    assert trace.source == "llm"
    assert trace.cache_hit is False
    assert trace.fallback_used is False
    # Structural claims/hidden truth are untouched by the provider opening.
    assert task.hidden_truth.model_dump(mode="json") == structural.hidden_truth.model_dump(
        mode="json"
    )
    assert task.metadata.opening_claims == structural.metadata.opening_claims


def test_bounded_retry_accepts_after_transient_validation_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A post-build validation failure retries within the 3-attempt budget."""
    data_dir, evidence_dir, receipt_path = _temp_live_pair(tmp_path)
    state = _install_structural_provider_mock(monkeypatch, plan={"p3t5_absdel_005": ["no_facts"]})

    summary = surfaces.generate_live(
        receipt_path=receipt_path, data_dir=data_dir, evidence_dir=evidence_dir
    )
    assert summary["accepted_count"] == 28
    assert summary["rejected_count"] == 0
    assert summary["recovered_count"] == 0
    assert summary["actual_provider_attempt_count"] == 29
    assert surfaces._request_attempt_count(data_dir, "P3T5-ABSDEL-005") == 2
    attempts = sorted(p.name for p in (data_dir / "attempts" / "P3T5-ABSDEL-005").glob("*.json"))
    assert attempts == ["attempt-01.json", "attempt-02.json"]
    record = json.loads(
        (data_dir / "request_records" / "P3T5-ABSDEL-005.json").read_text(encoding="utf-8")
    )
    assert record["state"] == "ACCEPTED"
    assert not (data_dir / "recovery_records").exists()
    retry_calls = [
        call for call in state["calls"] if call["determinism_key"] == "p3t5_absdel_005"
    ]
    assert [call["behaviour"] for call in retry_calls] == ["no_facts", "ok"]


def test_retry_exhausts_at_three_attempts_and_blocks_finalization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Persistent validation failure stops at exactly 3 provider attempts."""
    data_dir, evidence_dir, receipt_path = _temp_live_pair(tmp_path)
    _install_structural_provider_mock(
        monkeypatch, plan={"p3t5_absdel_009": ["no_facts", "no_facts", "no_facts", "no_facts"]}
    )

    summary = surfaces.generate_live(
        receipt_path=receipt_path, data_dir=data_dir, evidence_dir=evidence_dir
    )
    assert summary["accepted_count"] == 27
    assert summary["rejected_count"] == 1
    assert surfaces._request_attempt_count(data_dir, "P3T5-ABSDEL-009") == 3
    attempts = sorted(p.name for p in (data_dir / "attempts" / "P3T5-ABSDEL-009").glob("*.json"))
    assert attempts == ["attempt-01.json", "attempt-02.json", "attempt-03.json"]
    record = json.loads(
        (data_dir / "request_records" / "P3T5-ABSDEL-009.json").read_text(encoding="utf-8")
    )
    assert record["state"] == "REJECTED"
    assert record["reject_error_type"] in {"AssertionError", "P3EvalSurfacesError"}

    # Re-running must not exceed the budget and must not overwrite anything.
    before = {
        path: path.read_bytes()
        for path in sorted((data_dir / "attempts").rglob("*.json"))
    }
    summary2 = surfaces.generate_live(
        receipt_path=receipt_path, data_dir=data_dir, evidence_dir=evidence_dir
    )
    assert summary2["rejected_count"] == 1
    assert surfaces._request_attempt_count(data_dir, "P3T5-ABSDEL-009") == 3
    assert summary2["attempt_budget_exhausted_requests"] == ["P3T5-ABSDEL-009"]
    assert {path: path.read_bytes() for path in sorted((data_dir / "attempts").rglob("*.json"))} == (
        before
    )
    with pytest.raises(surfaces.P3EvalSurfacesError, match="28 ACCEPTED"):
        surfaces.finalize_accepted_tasks(
            receipt_path=receipt_path, data_dir=data_dir, evidence_dir=evidence_dir
        )


def test_retry_cache_namespace_is_fresh_per_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Retries use fresh additive cache namespaces, never the prior success cache."""
    assert surfaces._attempt_cache_dir(tmp_path, "RID", 0) == tmp_path / "opening_cache"
    assert (
        surfaces._attempt_cache_dir(tmp_path, "RID", 1)
        == tmp_path / surfaces.RECOVERY_CACHE_DIRNAME / "RID" / "attempt-02"
    )
    assert (
        surfaces._attempt_cache_dir(tmp_path, "RID", 2)
        == tmp_path / surfaces.RECOVERY_CACHE_DIRNAME / "RID" / "attempt-03"
    )

    data_dir, evidence_dir, receipt_path = _temp_live_pair(tmp_path)
    state = _install_structural_provider_mock(
        monkeypatch, plan={"p3t5_absdel_005": ["no_facts", "no_facts"]}
    )
    surfaces.generate_live(
        receipt_path=receipt_path, data_dir=data_dir, evidence_dir=evidence_dir
    )
    cache_dirs = [
        call["cache_dir"] for call in state["calls"] if call["determinism_key"] == "p3t5_absdel_005"
    ]
    assert len(cache_dirs) == 3
    assert len(set(cache_dirs)) == 3
    assert cache_dirs[0] == str(data_dir / "opening_cache")
    assert cache_dirs[1].endswith("opening_cache_recovery/P3T5-ABSDEL-005/attempt-02")
    assert cache_dirs[2].endswith("opening_cache_recovery/P3T5-ABSDEL-005/attempt-03")
    # Each retry namespace is separate, so an identical cache key still forces a
    # fresh provider call instead of replaying a cached success.
    assert surfaces._request_attempt_count(data_dir, "P3T5-ABSDEL-005") == 3
    for cache_dir in cache_dirs[1:]:
        assert Path(cache_dir).is_dir()
        assert Path(cache_dir) != data_dir / "opening_cache"
        assert data_dir / "opening_cache" not in Path(cache_dir).parents


def test_global_attempt_ceiling_blocks_further_provider_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No target may be attempted once the global journal hits the ceiling."""
    # A journal that already exceeds the ceiling is rejected outright.
    over = tmp_path / "over"
    for index in range(surfaces.ABSOLUTE_ATTEMPT_CEILING + 1):
        path = over / "attempts" / f"REQ-{index:03d}" / "attempt-01.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}", encoding="utf-8")
    with pytest.raises(surfaces.P3EvalSurfacesError, match="exceeds absolute authorized ceiling"):
        surfaces._attempt_count(over)

    freeze = surfaces.build_request_freeze()
    request = _absent_request(freeze, "P3T5-ABSDEL-000")
    monkeypatch.setattr(
        surfaces, "_attempt_count", lambda _data_dir: surfaces.ABSOLUTE_ATTEMPT_CEILING
    )
    with pytest.raises(surfaces.P3EvalSurfacesError, match="absolute live attempt ceiling"):
        surfaces._generate_live_target(
            request, data_dir=tmp_path, attempts_dir=tmp_path / "attempts"
        )


def test_global_attempt_ceiling_blocks_internal_task_factory_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An internal Task Factory retry cannot take the journal from 84 to 85."""
    for index in range(surfaces.ABSOLUTE_ATTEMPT_CEILING - 1):
        path = tmp_path / "attempts" / f"OTHER-{index:03d}" / "attempt-01.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}", encoding="utf-8")

    freeze = surfaces.build_request_freeze()
    request = _absent_request(freeze, "P3T5-ABSDEL-000")
    calls = 0

    def provider(_prompt: str) -> expression.LlmOpeningResponse:
        nonlocal calls
        calls += 1
        return expression.LlmOpeningResponse(
            text="provider response", model=surfaces.EXPECTED_MODEL
        )

    def build(_request: Mapping[str, Any]) -> tuple[Any, Any]:
        expression._llm_generate_opening("first")
        expression._llm_generate_opening("forbidden-second")
        raise AssertionError("unreachable")

    monkeypatch.setattr(expression, "_llm_generate_opening", provider)
    monkeypatch.setattr(surfaces, "_build_live_task", build)

    with pytest.raises(surfaces.P3EvalSurfacesError, match="absolute live attempt ceiling"):
        surfaces._generate_live_target(
            request, data_dir=tmp_path, attempts_dir=tmp_path / "attempts"
        )
    assert calls == 1
    assert surfaces._attempt_count(tmp_path) == surfaces.ABSOLUTE_ATTEMPT_CEILING
    assert surfaces._request_attempt_count(tmp_path, request["request_id"]) == 1


def _stale_generator_identity() -> dict[str, Any]:
    generator = surfaces.build_generator_identity()
    module = dict(generator["generator_module"])
    module["sha256"] = "1" * 64
    return {**generator, "generator_module": module}


def _legacy_two_record_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path, Path]:
    """Reproduce the immutable legacy state: 26 ACCEPTED + 2 single-attempt REJECTED."""
    data_dir, evidence_dir, _unused = _temp_live_pair(tmp_path, name="legacy")
    stale = _stale_generator_identity()
    monkeypatch.setattr(surfaces, "build_generator_identity", lambda: stale)
    freeze = json.loads((data_dir / "request_freeze.json").read_text(encoding="utf-8"))
    offline = json.loads((evidence_dir / "offline_preflight.json").read_text(encoding="utf-8"))
    stale_receipt = surfaces.build_expected_authorized_receipt(
        freeze=freeze,
        offline=offline,
        generator=stale,
        owner_signature="owner-test-signature-not-a-template",
        authorized_at="2026-07-29T12:00:00Z",
    )
    stale_receipt_path = tmp_path / "legacy_owner_auth_stale.json"
    stale_receipt_path.write_text(
        json.dumps(stale_receipt, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8"
    )
    _install_structural_provider_mock(
        monkeypatch,
        plan={
            "p3t5_absdel_005": ["no_facts", "raise"],
            "p3t5_absdel_009": ["no_facts", "raise"],
        },
    )
    summary = surfaces.generate_live(
        receipt_path=stale_receipt_path, data_dir=data_dir, evidence_dir=evidence_dir
    )
    assert summary["accepted_count"] == 26
    assert summary["rejected_count"] == 2
    assert summary["authorization_receipt_rotated"] is False
    for request_id in _LEGACY_REJECTED_REQUEST_IDS:
        assert surfaces._request_attempt_count(data_dir, request_id) == 1
        record = json.loads(
            (data_dir / "request_records" / f"{request_id}.json").read_text(encoding="utf-8")
        )
        assert record["state"] == "REJECTED"
        assert record["reject_error_type"] == "AssertionError"
    monkeypatch.undo()
    return data_dir, evidence_dir, stale_receipt_path


def _current_receipt_path(tmp_path: Path, data_dir: Path, evidence_dir: Path) -> Path:
    freeze = json.loads((data_dir / "request_freeze.json").read_text(encoding="utf-8"))
    offline = json.loads((evidence_dir / "offline_preflight.json").read_text(encoding="utf-8"))
    receipt = _authorized_receipt(freeze, offline)
    path = tmp_path / "current_owner_auth.json"
    path.write_text(
        json.dumps(receipt, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8"
    )
    return path


def test_legacy_two_record_recovery_supersedes_without_touching_originals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Recovery adds superseding records, preserves originals, and reaches 28."""
    data_dir, evidence_dir, _stale_path = _legacy_two_record_state(tmp_path, monkeypatch)
    frozen_before = {
        path: path.read_bytes()
        for path in sorted(data_dir.rglob("*"))
        if path.is_file() and path.name != "run_state.json"
    }
    receipt_path = _current_receipt_path(tmp_path, data_dir, evidence_dir)
    _install_structural_provider_mock(monkeypatch)

    summary = surfaces.generate_live(
        receipt_path=receipt_path, data_dir=data_dir, evidence_dir=evidence_dir
    )
    assert summary["accepted_count"] == 28
    assert summary["rejected_count"] == 0
    assert summary["recovered_count"] == 2
    assert summary["authorization_receipt_rotated"] is True
    receipt_sha = summary["authorization_receipt_sha256"]
    assert (data_dir / "authorization_receipts" / f"{receipt_sha}.json").is_file()
    assert (evidence_dir / "authorization_receipts" / f"{receipt_sha}.json").is_file()
    run_state = json.loads((data_dir / "run_state.json").read_text(encoding="utf-8"))
    assert run_state["authorization_receipt_sha256"] == receipt_sha
    assert run_state["authorization_receipt_rotated"] is True
    assert len(run_state["authorization_receipt_sha256_history"]) == 1

    # Every pre-existing byte is untouched; only new files were added.
    for path, payload in frozen_before.items():
        assert path.read_bytes() == payload, f"pre-existing byte changed: {path}"

    for request_id in _LEGACY_REJECTED_REQUEST_IDS:
        original = json.loads(
            (data_dir / "request_records" / f"{request_id}.json").read_text(encoding="utf-8")
        )
        assert original["state"] == "REJECTED"
        recovery = json.loads(
            (data_dir / "recovery_records" / f"{request_id}.json").read_text(encoding="utf-8")
        )
        assert recovery["document_type"] == surfaces.RECOVERY_DOCUMENT_TYPE
        assert recovery["state"] == "ACCEPTED"
        assert recovery["supersedes_state"] == "REJECTED"
        assert recovery["superseded_record_sha256"] == original["record_sha256"]
        assert recovery["prior_provider_attempt_count"] == 1
        assert recovery["authorization_receipt_sha256"] == receipt_sha
        assert surfaces._request_attempt_count(data_dir, request_id) == 2

    freeze = json.loads((data_dir / "request_freeze.json").read_text(encoding="utf-8"))
    effective = surfaces._terminal_records(data_dir, freeze, receipt_sha256=receipt_sha)
    assert len(effective) == 28
    assert all(row["state"] == "ACCEPTED" for row in effective.values())
    recovered = [
        row
        for row in effective.values()
        if row.get("document_type") == surfaces.RECOVERY_DOCUMENT_TYPE
    ]
    assert len(recovered) == 2
    assert all(row["original_reject_error_type"] == "AssertionError" for row in recovered)

    report = surfaces.finalize_accepted_tasks(
        receipt_path=receipt_path, data_dir=data_dir, evidence_dir=evidence_dir
    )
    assert report["status"] == surfaces.FINAL_ACCEPTED_FREEZE_STATUS
    assert report["accepted_count"] == 28
    assert report["recovered_count"] == 2
    final_freeze = json.loads(
        (data_dir / "accepted_task_freeze.json").read_text(encoding="utf-8")
    )
    assert [row["request_id"] for row in final_freeze["recovery_supersessions"]] == list(
        _LEGACY_REJECTED_REQUEST_IDS
    )
    manifest_rows = [
        json.loads(line)
        for line in (data_dir / "generation_manifest.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert len(manifest_rows) == 28
    recovered_rows = [row for row in manifest_rows if row["recovered_by_superseding_record"]]
    assert {row["request_id"] for row in recovered_rows} == set(_LEGACY_REJECTED_REQUEST_IDS)
    assert all(row["prior_provider_attempt_count"] == 1 for row in recovered_rows)
    # Existing cache files are preserved by finalization.
    assert (data_dir / "opening_cache").is_dir()


def test_recovery_resume_is_byte_stable_and_adds_no_attempts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Re-running after recovery must not re-call the provider or rewrite bytes."""
    data_dir, evidence_dir, _stale = _legacy_two_record_state(tmp_path, monkeypatch)
    receipt_path = _current_receipt_path(tmp_path, data_dir, evidence_dir)
    _install_structural_provider_mock(monkeypatch)
    first = surfaces.generate_live(
        receipt_path=receipt_path, data_dir=data_dir, evidence_dir=evidence_dir
    )
    snapshot = {
        path: path.read_bytes()
        for path in sorted(data_dir.rglob("*"))
        if path.is_file() and path.name != "run_state.json"
    }
    state = _install_structural_provider_mock(monkeypatch)
    second = surfaces.generate_live(
        receipt_path=receipt_path, data_dir=data_dir, evidence_dir=evidence_dir
    )
    assert state["calls"] == []
    assert second["accepted_count"] == 28
    assert second["recovered_count"] == 0
    assert second["actual_provider_attempt_count"] == first["actual_provider_attempt_count"]
    for path, payload in snapshot.items():
        assert path.read_bytes() == payload, f"resume rewrote bytes: {path}"


def _write_recovery(data_dir: Path, request_id: str, payload: Mapping[str, Any]) -> None:
    record = dict(payload)
    record.pop("record_sha256", None)
    record["record_sha256"] = surfaces._record_hash(record)
    (data_dir / "recovery_records" / f"{request_id}.json").write_text(
        json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
        encoding="utf-8",
    )


def test_forged_duplicate_or_stale_recovery_records_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only an exactly bound recovery record may take effect."""
    data_dir, evidence_dir, _stale = _legacy_two_record_state(tmp_path, monkeypatch)
    receipt_path = _current_receipt_path(tmp_path, data_dir, evidence_dir)
    _install_structural_provider_mock(monkeypatch)
    summary = surfaces.generate_live(
        receipt_path=receipt_path, data_dir=data_dir, evidence_dir=evidence_dir
    )
    receipt_sha = summary["authorization_receipt_sha256"]
    freeze = json.loads((data_dir / "request_freeze.json").read_text(encoding="utf-8"))
    target = "P3T5-ABSDEL-005"
    recovery_path = data_dir / "recovery_records" / f"{target}.json"
    good = json.loads(recovery_path.read_text(encoding="utf-8"))

    def _expect(match: str) -> None:
        with pytest.raises(surfaces.P3EvalSurfacesError, match=match):
            surfaces._terminal_records(data_dir, freeze, receipt_sha256=receipt_sha)

    # Stale record hash (field changed without rehashing).
    tampered = dict(good)
    tampered["prior_provider_attempt_count"] = 2
    recovery_path.write_text(json.dumps(tampered, sort_keys=True), encoding="utf-8")
    _expect("recovery record hash mismatch")

    # Forged frozen-request binding.
    _write_recovery(data_dir, target, {**good, "request_sha256": "0" * 64})
    _expect("does not bind the exact frozen request")

    # Forged superseded original binding.
    _write_recovery(data_dir, target, {**good, "superseded_record_sha256": "0" * 64})
    _expect("does not bind the original rejected record")

    # Stale prior attempt count (0, or not below the persisted total).
    _write_recovery(data_dir, target, {**good, "prior_provider_attempt_count": 0})
    _expect("prior attempt count is stale or out of bounds")
    _write_recovery(data_dir, target, {**good, "prior_provider_attempt_count": 2})
    _expect("prior attempt count is stale or out of bounds")

    # Receipt hash that is not a persisted authorized receipt.
    _write_recovery(data_dir, target, {**good, "authorization_receipt_sha256": "0" * 64})
    _expect("not bound to the current authorized receipt")

    # A different persisted receipt is still not the current one.
    prior_receipt_sha = surfaces.sha256_bytes(
        surfaces.canonical(
            json.loads((data_dir / "authorization_receipt.json").read_text(encoding="utf-8"))
        )
    )
    _write_recovery(data_dir, target, {**good, "authorization_receipt_sha256": prior_receipt_sha})
    _expect("not bound to the current authorized receipt")

    # Forged document type / state.
    _write_recovery(data_dir, target, {**good, "document_type": "FORGED"})
    _expect("document_type drifted")
    _write_recovery(data_dir, target, {**good, "state": "REJECTED"})
    _expect("state drifted")
    _write_recovery(data_dir, target, {**good, "supersedes_state": "ACCEPTED"})
    _expect("state drifted")

    # Task bytes must match the recovery record.
    _write_recovery(data_dir, target, {**good, "task_sha256": "0" * 64})
    _expect("recovery task bytes do not match record")

    # Duplicate recovery over an originally ACCEPTED request.
    recovery_path.write_text(
        json.dumps(good, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
        encoding="utf-8",
    )
    accepted_id = "P3T5-ABSDEL-000"
    accepted_record = json.loads(
        (data_dir / "request_records" / f"{accepted_id}.json").read_text(encoding="utf-8")
    )
    _write_recovery(
        data_dir,
        accepted_id,
        {
            **good,
            "request_id": accepted_id,
            "task_id": accepted_record["task_id"],
            "request_sha256": accepted_record["request_sha256"],
            "superseded_record_sha256": accepted_record["record_sha256"],
            "task_path": accepted_record["task_path"],
            "task_sha256": accepted_record["task_sha256"],
        },
    )
    _expect("non-rejected original record")


def test_receipt_rotation_is_exact_and_generator_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only a generator-identity change may rotate an authorized receipt."""
    data_dir, evidence_dir, _unused = _temp_live_pair(tmp_path, name="rot")
    freeze = json.loads((data_dir / "request_freeze.json").read_text(encoding="utf-8"))
    offline = json.loads((evidence_dir / "offline_preflight.json").read_text(encoding="utf-8"))
    current = _authorized_receipt(freeze, offline)
    stale = surfaces.build_expected_authorized_receipt(
        freeze=freeze,
        offline=offline,
        generator=_stale_generator_identity(),
        owner_signature="owner-test-signature-not-a-template",
        authorized_at="2026-07-29T12:00:00Z",
    )

    rotation = surfaces.assert_receipt_rotation_exact(stale, current)
    assert rotation["changed_binding_keys"] == ["generator_module_sha256"]
    assert rotation["current_receipt_sha256"] == surfaces.sha256_bytes(
        surfaces.canonical(current)
    )

    with pytest.raises(surfaces.P3EvalSurfacesError, match="receipts are identical"):
        surfaces.assert_receipt_rotation_exact(current, current)

    for key in ("request_freeze_sha256", "offline_preflight_sha256", "provider_model",
                "target_count", "max_attempts_per_target", "absolute_live_attempt_ceiling",
                "authorized_scope", "source_hash_ledger_sha256"):
        drifted = copy.deepcopy(stale)
        original_value = drifted["exact_bindings"][key]
        drifted["exact_bindings"][key] = (
            0 if isinstance(original_value, int) else f"{original_value}-drift"
        )
        with pytest.raises(
            surfaces.P3EvalSurfacesError, match="only generator identity may change"
        ):
            surfaces.assert_receipt_rotation_exact(drifted, current)

    for key in ("owner_signature", "authorized_at", "status", "document_type"):
        drifted = copy.deepcopy(stale)
        if key in {"status", "document_type"}:
            drifted[key] = "FORGED"
            with pytest.raises(
                surfaces.P3EvalSurfacesError, match="not an authorized T5 generation receipt"
            ):
                surfaces.assert_receipt_rotation_exact(drifted, current)
            continue
        drifted[key] = f"{drifted[key]}-drift"
        with pytest.raises(
            surfaces.P3EvalSurfacesError, match=f"non-generator field changed: {key}"
        ):
            surfaces.assert_receipt_rotation_exact(drifted, current)

    # Additive persistence: originals untouched, rotated receipt under its sha.
    stale_payload = surfaces.canonical(stale)
    surfaces._atomic_write(data_dir / "authorization_receipt.json", stale_payload)
    surfaces._atomic_write(
        evidence_dir / "owner_provider_authorization_receipt.json", stale_payload
    )
    info = surfaces._persist_authorization_receipt(
        current, data_dir=data_dir, evidence_dir=evidence_dir
    )
    assert info["rotated"] is True
    assert info["prior_receipt_sha256"] == surfaces.sha256_bytes(stale_payload)
    rotated_path = data_dir / "authorization_receipts" / f"{info['receipt_sha256']}.json"
    assert rotated_path.read_bytes() == surfaces.canonical(current)
    assert (data_dir / "authorization_receipt.json").read_bytes() == stale_payload
    assert (
        evidence_dir / "owner_provider_authorization_receipt.json"
    ).read_bytes() == stale_payload
    # Idempotent: a second rotation writes nothing new.
    again = surfaces._persist_authorization_receipt(
        current, data_dir=data_dir, evidence_dir=evidence_dir
    )
    assert again["receipt_sha256"] == info["receipt_sha256"]
    assert rotated_path.read_bytes() == surfaces.canonical(current)

    # A receipt that changes anything else can never be persisted additively.
    forged = copy.deepcopy(current)
    forged["owner_signature"] = "forged-owner"
    with pytest.raises(surfaces.P3EvalSurfacesError, match="non-generator field changed"):
        surfaces._persist_authorization_receipt(
            forged, data_dir=data_dir, evidence_dir=evidence_dir
        )
    del monkeypatch
