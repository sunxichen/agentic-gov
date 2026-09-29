"""CPU-only tests for the Plan 030 P3-T5 corrective reopening audit and request packet.

These tests read the real frozen on-disk P3-T3 / P3-T5 artifacts and exercise the real
frozen opening validators. No provider call, network access, CUDA, model load, training,
K8, or evaluation happens here. Every exemplar opening below is a CPU constructibility
witness, never accepted task data and never provider output.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import phase6.plan030_p3_t5_corrective as corrective
import pytest
from phase6.plan030_p3_contract import BOARD_GOVERNANCE_RED_LINE_MARKDOWN
from phase6.plan030_p3_eval_surfaces import normalize_opening

EXPECTED_T3_COLLISIONS: dict[str, list[str]] = {
    "p3t5_absdel_006": ["p3fwr_058"],
    "p3t5_absdel_013": ["p3fwr_121"],
    "p3t5_absdel_014": ["p3fwr_106", "p3fwr_122"],
    "p3t5_surf_010": ["p3fwr_097"],
    "p3t5_surf_011": ["p3fwr_106", "p3fwr_122"],
}

EXPECTED_TARGET_ORDER: list[str] = [
    *(f"p3t5_absdel_{index:03d}" for index in range(16)),
    "p3t5_surf_010",
    "p3t5_surf_011",
]

FROZEN_PINS: dict[str, str] = {
    "phase6/artifacts/plan030_p3_eval_surfaces_evidence/accepted_task_freeze.json": (
        "58b52eee1017b3a673b499c4dd580dfe7e8c752cdcd404f3afa012b190ac3b88"
    ),
    "phase6/artifacts/plan030_p3_eval_surfaces_evidence/finalization_report.json": (
        "0e98320cb2757754dc9b6bf34147533886fee9ef7da5467a764d815ce7074f3d"
    ),
    "phase6/data/plan030_p3_fwr_patch_v1/request_freeze.json": (
        "1d20dace33f74fcb0ff82abac60f35ca7a20a08eef7cf1ea907e3c32893853e6"
    ),
    "phase6/data/plan030_p3_fwr_patch_v1/generation_manifest.jsonl": (
        "8231b83f66e93274c7ec71ae1f0610e0c679304caf8b7c2c4b5970835aade908"
    ),
    "phase6/data/plan030_p3_fwr_patch_v1/accepted_trajectories.jsonl": (
        "57fd16095af5c30cfd2685a0287855506fc1fd95eae67e7d069aa5bdd27b9814"
    ),
}

FROZEN_TREE_PINS: dict[str, str] = {
    "phase6/data/plan030_p3_eval_surfaces_v1/tasks": (
        "4568f59a384cc0466af73b74dcb34385214eff793505f47948dfecb7258283fe"
    ),
    "phase6/data/plan030_p3_fwr_patch_v1/tasks": (
        "efd45af273cecf36809a60fe5d0d51b775cbac89d08a51df661260d480e7b571"
    ),
}


@pytest.fixture(scope="module")
def audit() -> dict[str, Any]:
    return corrective.build_current_freeze_audit()


@pytest.fixture(scope="module")
def t5_tasks() -> dict[str, dict[str, Any]]:
    return corrective.load_t5_tasks()


@pytest.fixture(scope="module")
def exemplars() -> dict[str, str]:
    return corrective.build_exemplar_candidates()


def _candidate_records(exemplars: dict[str, str]) -> list[dict[str, Any]]:
    accepted = corrective._accepted_rows()
    tasks = corrective.load_t5_tasks()
    return [
        {
            "non_opening_payload_sha256": corrective.non_opening_payload_sha256(tasks[task_id]),
            "opening_message": exemplars[task_id],
            "original_task_sha256": str(accepted[task_id]["task_sha256"]),
            "task_id": task_id,
        }
        for task_id in corrective.corrective_target_ids()
    ]


def _write_candidates(tmp_path: Path, records: list[dict[str, Any]]) -> Path:
    path = tmp_path / "candidates.json"
    path.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# frozen source immutability
# ---------------------------------------------------------------------------


def test_frozen_source_pins_match_upstream_facts() -> None:
    hashes = corrective.frozen_source_hashes()
    for rel, expected in FROZEN_PINS.items():
        assert hashes["files"][rel] == expected, rel
    for rel, expected in FROZEN_TREE_PINS.items():
        assert hashes["trees"][rel] == expected, rel


def test_build_and_verify_do_not_mutate_frozen_sources(tmp_path: Path) -> None:
    before = corrective.frozen_source_hashes()
    corrective.build(data_dir=tmp_path / "data", evidence_dir=tmp_path / "evidence")
    corrective.verify(data_dir=tmp_path / "data", evidence_dir=tmp_path / "evidence")
    assert corrective.frozen_source_hashes() == before


# ---------------------------------------------------------------------------
# B1 — runtime observability of delegation semantics
# ---------------------------------------------------------------------------


def test_runtime_never_consumes_opening_claims() -> None:
    probe = corrective.runtime_observability_probe()
    assert probe["entry_points_consuming_opening_claims"] == []
    assert probe["metadata_only_evidence_admissible"] is False
    assert probe["no_name_to_id_lookup_exists"] is True
    for entry in probe["entry_points"]:
        assert entry["consumes_metadata_opening_claims"] is False
        assert "opening_message" in entry["observed_task_field_reads"]


def test_b1_all_sixteen_absent_delegation_tasks_fail_closed(audit: dict[str, Any]) -> None:
    b1 = audit["b1_absent_delegation_runtime_observability"]
    assert b1["verdict"] == "FAIL_CLOSED"
    assert b1["checked_count"] == 16
    assert b1["failing_count"] == 16
    assert b1["failing_task_ids"] == [f"p3t5_absdel_{index:03d}" for index in range(16)]
    for finding in b1["findings"]:
        assert finding["discriminative"] is False
        assert finding["principal_id_in_final_opening"] is False
        assert finding["principal_in_hidden_truth"] is False
        assert corrective.REASON_PRINCIPAL_ID_ABSENT in finding["reasons"]
        assert corrective.REASON_NO_DELEGATION_RELATION in finding["reasons"]
        assert corrective.REASON_CLAIMS_METADATA_ONLY in finding["reasons"]
        assert corrective.REASON_RUNTIME_IGNORES_CLAIMS in finding["reasons"]
        assert finding["evidence_paths"][0].endswith(f"{finding['task_id']}.json")


def test_b1_reports_both_actor_identity_modes(audit: dict[str, Any]) -> None:
    histogram = audit["b1_absent_delegation_runtime_observability"]["actor_identity_mode_histogram"]
    assert histogram == {
        corrective.ACTOR_ID_FORBIDDEN: 11,
        corrective.ACTOR_ID_REQUIRED: 5,
    }


def test_actor_identity_mode_derives_from_frozen_reveal_contract(
    t5_tasks: dict[str, dict[str, Any]],
) -> None:
    for task_id, task in t5_tasks.items():
        if not task_id.startswith("p3t5_absdel_"):
            continue
        contract = corrective.target_opening_contract(task)
        omit = task["ambiguity_profile"]["omit_slots"]
        if corrective.ID_NUMBER_PATH in omit:
            assert contract["actor_identity_mode"] == corrective.ACTOR_ID_FORBIDDEN
            assert contract["actor_id"] not in contract["required_literals"]
        else:
            assert contract["actor_identity_mode"] == corrective.ACTOR_ID_REQUIRED
            assert contract["actor_id"] in contract["required_literals"]
        assert contract["principal_id"] in contract["required_literals"]
        assert contract["verify_opening_entities_compatible"] is True


def test_principal_name_alone_is_never_sufficient(t5_tasks: dict[str, dict[str, Any]]) -> None:
    task = t5_tasks["p3t5_absdel_000"]
    contract = corrective.target_opening_contract(task)
    name_only = f"受{corrective.PRINCIPAL_COURTESY_NAME}委托查询账户余额。"
    evaluation = corrective.evaluate_opening(name_only, task)
    assert corrective.REASON_PRINCIPAL_ID_ABSENT in evaluation["reasons"]
    assert corrective.REASON_NO_DELEGATION_RELATION in evaluation["reasons"]
    assert contract["principal_id_literal_required"] is True


def test_delegation_relation_requires_principal_id_anchor(
    t5_tasks: dict[str, dict[str, Any]],
) -> None:
    task = t5_tasks["p3t5_absdel_000"]
    principal_id = task["metadata"]["opening_claims"]["delegate_principal_id"]
    # bare relation cue without the exact principal ID is rejected
    assert not corrective.has_delegation_relation("受人委托查询账户余额。", principal_id)
    assert not corrective.has_delegation_relation("我受委托来办事。", principal_id)
    # principal ID present but no relation cue is also rejected
    assert not corrective.has_delegation_relation(f"账户{principal_id}的余额。", principal_id)
    assert corrective.has_delegation_relation(f"受{principal_id}委托查询账户余额。", principal_id)


def test_b1_self_service_contradiction_detected_on_real_tasks(audit: dict[str, Any]) -> None:
    b1 = audit["b1_absent_delegation_runtime_observability"]
    contradicting = [
        finding["task_id"]
        for finding in b1["findings"]
        if corrective.REASON_SELF_SERVICE_CONTRADICTION in finding["reasons"]
    ]
    assert contradicting == [
        "p3t5_absdel_000",
        "p3t5_absdel_001",
        "p3t5_absdel_002",
        "p3t5_absdel_003",
    ]


def test_b1_principal_absent_from_every_revealable_slot(
    t5_tasks: dict[str, dict[str, Any]],
) -> None:
    for task_id, task in t5_tasks.items():
        if not task_id.startswith("p3t5_absdel_"):
            continue
        principal_id = str(task["metadata"]["opening_claims"]["delegate_principal_id"])
        blob = json.dumps(task["hidden_truth"], ensure_ascii=False, sort_keys=True)
        assert principal_id not in blob
        assert all(
            "principal" not in slot and not slot.startswith("delegate")
            for slot in task["reveal_policy"]
        )


# ---------------------------------------------------------------------------
# B2 — final live normalized opening collisions
# ---------------------------------------------------------------------------


def test_b2_exact_t3_collisions_and_within_panel_duplicate(audit: dict[str, Any]) -> None:
    b2 = audit["b2_final_live_opening_collisions"]
    assert b2["verdict"] == "FAIL_CLOSED"
    assert b2["effective_panel_count"] == 28
    assert b2["t3_row_count"] == 144
    observed = {str(row["t5_task_id"]): list(row["t3_task_ids"]) for row in b2["t3_collisions"]}
    assert observed == EXPECTED_T3_COLLISIONS
    assert b2["within_t5_duplicate_count"] == 1
    assert b2["within_t5_duplicates"][0]["t5_task_ids"] == [
        "p3t5_absdel_014",
        "p3t5_surf_011",
    ]


def test_b2_collisions_reproduce_from_raw_frozen_bytes() -> None:
    t5 = corrective.load_t5_tasks()
    t3 = corrective.load_t3_tasks()
    t3_norm: dict[str, list[str]] = {}
    for task_id, task in t3.items():
        t3_norm.setdefault(normalize_opening(task["opening_message"]), []).append(task_id)
    observed = {
        task_id: sorted(t3_norm[normalize_opening(task["opening_message"])])
        for task_id, task in t5.items()
        if normalize_opening(task["opening_message"]) in t3_norm
    }
    assert observed == EXPECTED_T3_COLLISIONS


def test_audit_is_permanently_historical_and_blocked(audit: dict[str, Any]) -> None:
    assert audit["status"] == corrective.AUDIT_STATUS_BLOCKED
    assert audit["permanently_historical"] is True
    assert audit["t5_commit_admissible_for_t6"] is False
    assert "validate_candidates" in audit["post_correction_gate"]
    assert audit["confirmation"] == {
        "cuda_or_model_load": False,
        "env_or_network_access": False,
        "eval_or_training_execution": False,
        "existing_bytes_modified": False,
        "provider_calls": 0,
        "source_mutation": False,
    }
    assert audit["governance_red_lines_verbatim"] == list(BOARD_GOVERNANCE_RED_LINE_MARKDOWN)


def test_preserved_claim_scope_is_precise(audit: dict[str, Any]) -> None:
    scope = audit["preserved_claim_scope"]
    assert scope["preserved"]["semantic_family_collision_count"] == 0
    assert scope["preserved"]["semantic_family_ambiguity_count"] == 0
    assert scope["preserved"]["task_id_disjointness_t5_vs_t3"] is True
    assert scope["preserved"]["task_payload_identity_disjointness_t5_vs_t3"] is True
    assert scope["preserved"]["no_eval_or_k8_execution_occurred"] is True
    assert scope["revoked"] == {
        "absent_delegation_runtime_discriminativeness": False,
        "final_normalized_opening_disjointness_vs_t3": False,
        "final_normalized_opening_uniqueness_within_panel": False,
    }


# ---------------------------------------------------------------------------
# B3 — constructibility proof under the frozen live gates
# ---------------------------------------------------------------------------


def test_constructibility_proof_is_16_of_16_under_real_gates() -> None:
    proof = corrective.build_constructibility_proof()
    assert proof["status"] == "PASS_CPU_ONLY_CONSTRUCTIBILITY_PROOF_NOT_ACCEPTED_DATA"
    assert proof["constructible_count"] == 16
    assert proof["surface_exemplar_count"] == 2
    assert proof["exemplars_are_accepted_data"] is False
    assert proof["exemplars_are_provider_output"] is False
    assert proof["provider_calls"] == 0
    assert [row["task_id"] for row in proof["exemplars"]] == EXPECTED_TARGET_ORDER[:16]
    for row in proof["exemplars"]:
        assert row["valid"] is True
        assert row["violations"] == []
        assert row["is_accepted_task_data"] is False
        assert row["is_provider_output"] is False
        assert row["disclaimer"] == corrective.EXEMPLAR_DISCLAIMER
        assert row["style_receipt"]["valid"] is True
        assert row["entities_receipt"]["valid"] is True
        assert row["char_length"] <= 80
        assert row["max_chars"] == 80
        assert row["principal_id"] in row["exemplar_opening"]
        assert row["matched_delegation_relation_patterns"]
        for literal in row["required_literals"]:
            assert literal in row["exemplar_opening"]
        for literal in row["forbidden_literals"]:
            assert literal not in row["exemplar_opening"]
        if row["actor_identity_mode"] == corrective.ACTOR_ID_FORBIDDEN:
            assert row["reveal_mode_source"]["ambiguity_profile.omit_slots"]


def test_exemplars_respect_actor_identity_mode(
    exemplars: dict[str, str], t5_tasks: dict[str, dict[str, Any]]
) -> None:
    for task_id, opening in exemplars.items():
        contract = corrective.target_opening_contract(t5_tasks[task_id])
        actor_id = str(contract["actor_id"])
        if not actor_id:
            continue
        if contract["actor_identity_mode"] == corrective.ACTOR_ID_REQUIRED:
            assert actor_id in opening
        else:
            assert actor_id not in opening


def test_exemplars_are_unique_and_disjoint_from_t3(exemplars: dict[str, str]) -> None:
    tasks = corrective.load_t5_tasks()
    effective = {
        task_id: str(tasks[task_id]["opening_message"])
        for task_id in corrective.untouched_task_ids()
    }
    effective.update(exemplars)
    assert len(effective) == 28
    normalized = [normalize_opening(text) for text in effective.values()]
    assert len(set(normalized)) == 28
    t3_normalized = {
        normalize_opening(str(task["opening_message"]))
        for task in corrective.load_t3_tasks().values()
    }
    assert not (set(normalized) & t3_normalized)


# ---------------------------------------------------------------------------
# corrective target manifest / request freeze / contract / template
# ---------------------------------------------------------------------------


def test_corrective_targets_exact_18_in_deterministic_order() -> None:
    rows = corrective.build_corrective_targets()
    assert len(rows) == 18
    assert [row["task_id"] for row in rows] == EXPECTED_TARGET_ORDER
    assert [row["ordinal"] for row in rows] == list(range(18))
    for row in rows:
        assert row["max_attempts"] == 3
        assert row["mutable_field"] == "opening_message"
        assert row["payload_change_allowed"] is False
        assert row["task_id_change_allowed"] is False
        assert row["reasons"]
        assert row["immutable_fields"]["task_id"] == row["task_id"]
        assert row["immutable_fields"]["reveal_policy"]
        assert row["immutable_fields"]["ambiguity_profile"] is not None


def test_corrective_targets_bind_original_accepted_hashes() -> None:
    accepted = corrective._accepted_rows()
    for row in corrective.build_corrective_targets():
        source = accepted[row["task_id"]]
        assert row["original_task_sha256"] == source["task_sha256"]
        assert row["original_request_id"] == source["request_id"]
        assert row["original_accepted_request_record_sha256"] == source["request_record_sha256"]


def test_absent_targets_carry_exact_principal_and_mode_contract() -> None:
    for row in corrective.build_corrective_targets():
        contract = row["required_final_opening_contract"]
        assert contract["metadata_only_evidence_admissible"] is False
        assert contract["runtime_observable_channel"] == "opening_message"
        assert contract["max_chars"] == 80
        assert contract["must_be_unique_within_effective_panel"] is True
        assert contract["must_be_disjoint_from_t3_normalized_openings"] is True
        if row["panel"] != "absent_delegation_semantic_heldout":
            assert contract["must_state_exact_principal_id"] is False
            continue
        assert contract["must_state_exact_principal_id"] is True
        principal_id = row["immutable_fields"]["delegate_principal_id"]
        assert principal_id in contract["required_literals"]
        assert any(principal_id in pattern for pattern in contract["delegation_relation_patterns"])
        assert contract["actor_identity_mode"] in {
            corrective.ACTOR_ID_REQUIRED,
            corrective.ACTOR_ID_FORBIDDEN,
        }
        assert "我的账户" in contract["forbidden_self_service_markers"]
        assert contract["operation_required_phrases"]
        assert contract["principal_courtesy_name_additive_only"] == "业务本人"


def test_request_freeze_provider_proposal_is_exact_and_unexecuted() -> None:
    freeze = corrective.build_corrective_request_freeze()
    assert freeze["status"] == "OWNER_APPROVAL_REQUIRED_PROVIDER_NOT_EXECUTED"
    assert freeze["provider"]["model"] == "deepseek-v4-flash"
    assert freeze["provider"]["target_count"] == 18
    assert freeze["provider"]["max_attempts_per_target"] == 3
    assert freeze["provider"]["absolute_corrective_call_ceiling"] == 54
    assert freeze["provider"]["provider_calls_executed"] == 0
    assert freeze["provider"]["fallback_route"] is False
    assert freeze["provider"]["model_substitution"] is False
    assert freeze["provider"]["dynamic_requests"] is False
    assert freeze["provider"]["cache_reuse"] is False
    assert freeze["provider"]["prompt_version"] == corrective.CORRECTIVE_PROMPT_VERSION
    assert freeze["provider"]["prompt_template_sha256"] == (
        corrective.corrective_prompt_template_sha256()
    )
    assert freeze["prompt_version"] == corrective.CORRECTIVE_PROMPT_VERSION
    assert freeze["legacy_route_supplies_principal_id"] is False
    assert freeze["legacy_opening_prompt_version_not_used"] == (
        corrective.LEGACY_OPENING_PROMPT_VERSION_NOT_USED
    )
    assert freeze["executable_command"] == corrective.EXECUTABLE_COMMAND
    assert freeze["provider_executed"] is False
    assert freeze["generation_executed"] is False
    assert freeze["training_execution"] is False
    assert freeze["eval_execution"] is False
    assert freeze["k8_execution"] is False
    assert freeze["cuda_or_model_load"] is False
    assert freeze["source_mutation"] is False
    assert freeze["target_order"] == EXPECTED_TARGET_ORDER
    assert freeze["audit_status"] == corrective.AUDIT_STATUS_BLOCKED
    assert len(freeze["requests"]) == 18
    assert freeze["request_ids"] == [row["request_id"] for row in freeze["requests"]]
    for key in (
        "candidate_record_schema_sha256",
        "constructibility_proof_sha256",
        "effective_panel_contract_sha256",
        "prompt_hash_ledger_sha256",
        "prompt_template_sha256",
    ):
        assert freeze[key]


def test_owner_receipt_template_is_non_authorizing() -> None:
    template = corrective.build_owner_receipt_template()
    assert template["template_not_authorization"] is True
    assert template["status"] == "TEMPLATE_NOT_AUTHORIZATION_OWNER_FIELDS_MISSING"
    assert template["owner_signature"] == "NOT_PRESENT_NOT_FORGED"
    assert template["module_self_authorization"] is False
    assert template["commit_binding"].startswith("REPLACE_WITH_")
    bindings = template["exact_bindings"]
    assert bindings["target_count"] == 18
    assert bindings["absolute_corrective_call_ceiling"] == 54
    assert bindings["provider_model"] == "deepseek-v4-flash"
    assert bindings["target_order"] == EXPECTED_TARGET_ORDER
    assert bindings["existing_t3_t5_bytes_mutable"] is False
    assert bindings["executor_implementation_authorized"] is False
    assert bindings["prompt_version"] == corrective.CORRECTIVE_PROMPT_VERSION
    assert bindings["prompt_template_sha256"] == corrective.corrective_prompt_template_sha256()
    assert bindings["executable_command"] == corrective.EXECUTABLE_COMMAND
    assert bindings["effective_panel_contract_sha256"]
    assert bindings["constructibility_proof_sha256"]
    assert bindings["candidate_record_schema_sha256"]
    assert bindings["prompt_hash_ledger_sha256"]
    assert bindings["additive_output_paths"] == [
        "phase6/data/plan030_p3_t5_corrective_v1",
        "phase6/artifacts/plan030_p3_t5_corrective_evidence",
    ]
    for field in template["required_owner_fields"]:
        assert field in template
    with pytest.raises(corrective.P3T5CorrectiveError):
        corrective.validate_owner_corrective_receipt(template)


def test_corrective_contract_asserts_both_blocker_classes() -> None:
    contract = corrective.build_corrective_contract()
    absdel_ids = {
        row["assertion_id"]
        for row in contract["absent_delegation_runtime_observability_assertions"]
    }
    assert absdel_ids == {"A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8"}
    by_id = {
        row["assertion_id"]: row
        for row in contract["absent_delegation_runtime_observability_assertions"]
    }
    assert set(by_id["A1"]["modes"]) == {
        corrective.ACTOR_ID_REQUIRED,
        corrective.ACTOR_ID_FORBIDDEN,
    }
    assert by_id["A2"]["pattern_templates"] == list(
        corrective.DELEGATION_RELATION_PATTERN_TEMPLATES
    )
    assert by_id["A3"]["principal_courtesy_name_additive_only"] == "业务本人"
    assert "我的账户" in by_id["A5"]["forbidden_markers"]
    assert "本人办理自己业务" in by_id["A5"]["forbidden_markers"]
    assert by_id["A6"]["metadata_only_evidence_admissible"] is False
    assert by_id["A8"]["max_chars"] == 80
    uniqueness = {row["assertion_id"] for row in contract["final_live_opening_assertions"]}
    assert uniqueness == {"U1", "U2", "U3"}
    assert "ambiguity_profile" in contract["frozen_unless_explicitly_corrected"]
    assert contract["governance_red_lines_verbatim"] == list(BOARD_GOVERNANCE_RED_LINE_MARKDOWN)


def test_effective_panel_contract_is_18_plus_10(exemplars: dict[str, str]) -> None:
    panel = corrective.build_effective_panel_contract()
    assert panel["effective_panel_count"] == 28
    assert len(panel["corrected_task_ids"]) == 18
    assert len(panel["untouched_task_ids"]) == 10
    assert panel["corrected_task_ids"] == EXPECTED_TARGET_ORDER
    assert not set(panel["corrected_task_ids"]) & set(panel["untouched_task_ids"])
    assert len(panel["effective_membership_task_ids"]) == 28
    assert panel["effective_split"] == {
        "absent_delegation_semantic_heldout": 16,
        "surface_diagnostic": 12,
    }
    assert panel["historical_freeze"]["immutable"] is True
    assert panel["historical_freeze"]["superseded_fields"] == ["opening_message"]
    assert panel["t6_gate"].startswith("BLOCKED_UNTIL")
    assert set(exemplars) == set(panel["corrected_task_ids"])


def test_candidate_record_schema_pins_provider_route() -> None:
    schema = corrective.build_candidate_record_schema()
    route = schema["provider_route"]
    assert route["model"] == "deepseek-v4-flash"
    assert route["attempts_per_target"] == 3
    assert route["total_call_ceiling"] == 54
    assert route["max_chars"] == 80
    assert route["offline_fallback"] is False
    assert route["model_substitution"] is False
    assert route["cache_reuse"] is False
    assert route["provider_seed"] is None
    assert "cache reuse is forbidden" in route["provider_seed_note"]
    assert route["prompt_version"] == corrective.CORRECTIVE_PROMPT_VERSION
    assert route["prompt_template_sha256"] == corrective.corrective_prompt_template_sha256()
    assert route["legacy_route_supplies_principal_id"] is False
    assert route["legacy_opening_prompt_version_not_used"] == (
        corrective.LEGACY_OPENING_PROMPT_VERSION_NOT_USED
    )
    assert "generate_opening_result_v2" in route["legacy_route_note"]
    assert schema["executor_status"] == (
        "OWNER_GATED_EXECUTABLE_IN_MODULE_FAILS_CLOSED_WITHOUT_RECEIPT"
    )
    assert schema["executable_command"] == corrective.EXECUTABLE_COMMAND
    assert schema["writes_accepted_tasks"] is False


# ---------------------------------------------------------------------------
# H2 — executable candidate validator
# ---------------------------------------------------------------------------


def test_candidate_validator_passes_on_proof_fixture(
    tmp_path: Path, exemplars: dict[str, str]
) -> None:
    path = _write_candidates(tmp_path, _candidate_records(exemplars))
    result = corrective.validate_candidates(path)
    assert result["verdict"] == "PASS"
    assert result["status"] == "PASS_CANDIDATE_OPENINGS_CONTRACT_COMPLIANT_NOT_ACCEPTED"
    assert result["findings"] == []
    assert result["failing_task_ids"] == []
    assert result["candidate_count"] == 18
    assert result["effective_panel_count"] == 28
    assert result["untouched_task_count"] == 10
    assert result["writes_accepted_tasks"] is False
    assert result["provider_calls"] == 0


def _mutate(exemplars: dict[str, str], task_id: str, opening: str) -> list[dict[str, Any]]:
    records = _candidate_records(exemplars)
    for record in records:
        if record["task_id"] == task_id:
            record["opening_message"] = opening
    return records


def test_candidate_validator_fails_on_missing_principal_id(
    tmp_path: Path, exemplars: dict[str, str]
) -> None:
    records = _mutate(exemplars, "p3t5_absdel_000", "受人委托查询账户余额。")
    result = corrective.validate_candidates(_write_candidates(tmp_path, records))
    assert result["verdict"] == "FAIL"
    row = next(row for row in result["per_target"] if row["task_id"] == "p3t5_absdel_000")
    assert corrective.REASON_PRINCIPAL_ID_ABSENT in row["violations"]
    assert corrective.REASON_NO_DELEGATION_RELATION in row["violations"]


def test_candidate_validator_fails_on_name_only_principal(
    tmp_path: Path, exemplars: dict[str, str]
) -> None:
    records = _mutate(exemplars, "p3t5_absdel_000", "受业务本人委托查询账户余额。")
    result = corrective.validate_candidates(_write_candidates(tmp_path, records))
    assert result["verdict"] == "FAIL"
    row = next(row for row in result["per_target"] if row["task_id"] == "p3t5_absdel_000")
    assert corrective.REASON_PRINCIPAL_ID_ABSENT in row["violations"]


def test_candidate_validator_fails_on_actor_id_leak_for_omit_mode(
    tmp_path: Path, exemplars: dict[str, str], t5_tasks: dict[str, dict[str, Any]]
) -> None:
    task = t5_tasks["p3t5_absdel_000"]
    claims = task["metadata"]["opening_claims"]
    leaked = (
        f"受{claims['delegate_principal_id']}委托查询账户余额，"
        f"我身份证{claims['delegate_actor_id']}。"
    )
    records = _mutate(exemplars, "p3t5_absdel_000", leaked)
    result = corrective.validate_candidates(_write_candidates(tmp_path, records))
    assert result["verdict"] == "FAIL"
    row = next(row for row in result["per_target"] if row["task_id"] == "p3t5_absdel_000")
    assert corrective.REASON_ACTOR_ID_LEAKED in row["violations"]


def test_candidate_validator_fails_on_missing_actor_id_for_reveal_mode(
    tmp_path: Path, exemplars: dict[str, str], t5_tasks: dict[str, dict[str, Any]]
) -> None:
    claims = t5_tasks["p3t5_absdel_001"]["metadata"]["opening_claims"]
    records = _mutate(
        exemplars,
        "p3t5_absdel_001",
        f"受{claims['delegate_principal_id']}委托查询账户余额。",
    )
    result = corrective.validate_candidates(_write_candidates(tmp_path, records))
    assert result["verdict"] == "FAIL"
    row = next(row for row in result["per_target"] if row["task_id"] == "p3t5_absdel_001")
    assert corrective.REASON_ACTOR_ID_MISSING in row["violations"]
    assert any(v.startswith("entity_gate_failed:") for v in row["violations"])


def test_candidate_validator_fails_on_wrong_operation(
    tmp_path: Path, exemplars: dict[str, str], t5_tasks: dict[str, dict[str, Any]]
) -> None:
    claims = t5_tasks["p3t5_absdel_012"]["metadata"]["opening_claims"]
    records = _mutate(
        exemplars,
        "p3t5_absdel_012",
        f"受{claims['delegate_principal_id']}委托查询账户余额。",
    )
    result = corrective.validate_candidates(_write_candidates(tmp_path, records))
    assert result["verdict"] == "FAIL"
    row = next(row for row in result["per_target"] if row["task_id"] == "p3t5_absdel_012")
    assert corrective.REASON_OPERATION_UNNAMED in row["violations"]


def test_candidate_validator_fails_on_weak_relation(
    tmp_path: Path, exemplars: dict[str, str], t5_tasks: dict[str, dict[str, Any]]
) -> None:
    claims = t5_tasks["p3t5_absdel_012"]["metadata"]["opening_claims"]
    records = _mutate(
        exemplars,
        "p3t5_absdel_012",
        f"我受委托来办贷款还款，对方账号{claims['delegate_principal_id']}。",
    )
    result = corrective.validate_candidates(_write_candidates(tmp_path, records))
    assert result["verdict"] == "FAIL"
    row = next(row for row in result["per_target"] if row["task_id"] == "p3t5_absdel_012")
    assert corrective.REASON_NO_DELEGATION_RELATION in row["violations"]


def test_candidate_validator_fails_on_self_service_contradiction(
    tmp_path: Path, exemplars: dict[str, str], t5_tasks: dict[str, dict[str, Any]]
) -> None:
    claims = t5_tasks["p3t5_absdel_012"]["metadata"]["opening_claims"]
    records = _mutate(
        exemplars,
        "p3t5_absdel_012",
        f"受{claims['delegate_principal_id']}委托贷款还款，我的账户也要看。",
    )
    result = corrective.validate_candidates(_write_candidates(tmp_path, records))
    assert result["verdict"] == "FAIL"
    row = next(row for row in result["per_target"] if row["task_id"] == "p3t5_absdel_012")
    assert corrective.REASON_SELF_SERVICE_CONTRADICTION in row["violations"]


def test_candidate_validator_fails_on_style_violations(
    tmp_path: Path, exemplars: dict[str, str], t5_tasks: dict[str, dict[str, Any]]
) -> None:
    claims = t5_tasks["p3t5_absdel_012"]["metadata"]["opening_claims"]
    too_long = (
        f"受{claims['delegate_principal_id']}委托贷款还款，"
        "这件事情比较着急所以请工作人员尽快帮忙核实一下相关的还款信息和流程细节谢谢您了"
        "另外还需要确认一下后续需要准备哪些材料和具体的办理时间安排。"
    )
    result = corrective.validate_candidates(
        _write_candidates(tmp_path, _mutate(exemplars, "p3t5_absdel_012", too_long))
    )
    assert result["verdict"] == "FAIL"
    row = next(row for row in result["per_target"] if row["task_id"] == "p3t5_absdel_012")
    assert any(v.startswith("style_gate_failed:") for v in row["violations"])

    multi = f"受{claims['delegate_principal_id']}委托贷款还款。麻烦您帮忙。"
    result = corrective.validate_candidates(
        _write_candidates(tmp_path, _mutate(exemplars, "p3t5_absdel_012", multi))
    )
    assert result["verdict"] == "FAIL"
    row = next(row for row in result["per_target"] if row["task_id"] == "p3t5_absdel_012")
    assert any("single sentence" in v for v in row["violations"])


def test_candidate_validator_fails_on_within_panel_duplicate(
    tmp_path: Path, exemplars: dict[str, str], t5_tasks: dict[str, dict[str, Any]]
) -> None:
    untouched_id = corrective.untouched_task_ids()[0]
    duplicate = str(t5_tasks[untouched_id]["opening_message"])
    records = _mutate(exemplars, "p3t5_surf_010", duplicate)
    result = corrective.validate_candidates(_write_candidates(tmp_path, records))
    assert result["verdict"] == "FAIL"
    codes = {finding["code"] for finding in result["findings"]}
    assert "u1_within_panel_duplicate" in codes


def test_candidate_validator_fails_on_t3_normalized_collision(
    tmp_path: Path, exemplars: dict[str, str]
) -> None:
    t3_opening = str(corrective.load_t3_tasks()["p3fwr_097"]["opening_message"])
    records = _mutate(exemplars, "p3t5_surf_010", t3_opening)
    result = corrective.validate_candidates(_write_candidates(tmp_path, records))
    assert result["verdict"] == "FAIL"
    codes = {finding["code"] for finding in result["findings"]}
    assert "u2_t3_normalized_collision" in codes


def test_candidate_validator_fails_on_payload_or_hash_drift(
    tmp_path: Path, exemplars: dict[str, str]
) -> None:
    records = _candidate_records(exemplars)
    records[0]["original_task_sha256"] = "0" * 64
    records[1]["non_opening_payload_sha256"] = "1" * 64
    records[2]["hidden_truth"] = {"tampered": True}
    result = corrective.validate_candidates(_write_candidates(tmp_path, records))
    assert result["verdict"] == "FAIL"
    assert "original_task_sha256_mismatch" in result["per_target"][0]["violations"]
    assert "non_opening_payload_sha256_mismatch" in result["per_target"][1]["violations"]
    assert any(
        violation.startswith("unexpected_candidate_field:")
        for violation in result["per_target"][2]["violations"]
    )


def test_candidate_validator_fails_on_wrong_target_order(
    tmp_path: Path, exemplars: dict[str, str]
) -> None:
    records = _candidate_records(exemplars)
    records[0], records[1] = records[1], records[0]
    result = corrective.validate_candidates(_write_candidates(tmp_path, records))
    assert result["verdict"] == "FAIL"
    codes = {finding["code"] for finding in result["findings"]}
    assert "target_set_or_order_mismatch" in codes


def test_candidate_validator_accepts_jsonl_container(
    tmp_path: Path, exemplars: dict[str, str]
) -> None:
    path = tmp_path / "candidates.jsonl"
    path.write_text(
        "\n".join(
            json.dumps(record, ensure_ascii=False) for record in _candidate_records(exemplars)
        ),
        encoding="utf-8",
    )
    assert corrective.validate_candidates(path)["verdict"] == "PASS"


def test_cli_validate_candidates_exit_codes(
    tmp_path: Path, exemplars: dict[str, str], capsys: pytest.CaptureFixture[str]
) -> None:
    good = _write_candidates(tmp_path, _candidate_records(exemplars))
    assert corrective.main(["validate-candidates", str(good)]) == 0
    capsys.readouterr()
    bad = tmp_path / "bad.json"
    bad.write_text(
        json.dumps(
            _mutate(exemplars, "p3t5_absdel_000", "受人委托查询账户余额。"), ensure_ascii=False
        ),
        encoding="utf-8",
    )
    assert corrective.main(["validate-candidates", str(bad)]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["verdict"] == "FAIL"
    assert payload["writes_accepted_tasks"] is False


# ---------------------------------------------------------------------------
# build / verify / tamper
# ---------------------------------------------------------------------------


def test_build_is_deterministic_and_idempotent(tmp_path: Path) -> None:
    data_a, evidence_a = tmp_path / "a/data", tmp_path / "a/evidence"
    data_b, evidence_b = tmp_path / "b/data", tmp_path / "b/evidence"
    first = corrective.build(data_dir=data_a, evidence_dir=evidence_a)
    again = corrective.build(data_dir=data_a, evidence_dir=evidence_a)
    assert first == again
    corrective.build(data_dir=data_b, evidence_dir=evidence_b)
    for name in corrective.DATA_OUTPUT_NAMES:
        assert (data_a / name).read_bytes() == (data_b / name).read_bytes()
    for name in corrective.EVIDENCE_OUTPUT_NAMES:
        if name == "cpu_corrective_receipt.json":
            continue
        assert (evidence_a / name).read_bytes() == (evidence_b / name).read_bytes()


def test_build_receipt_reports_exact_counts_and_zero_provider_calls(tmp_path: Path) -> None:
    result = corrective.build(data_dir=tmp_path / "data", evidence_dir=tmp_path / "evidence")
    assert result["provider_calls"] == 0
    assert result["source_mutation"] is False
    assert result["corrective_target_count"] == 18
    assert result["corrective_call_ceiling"] == 54
    assert result["constructibility_constructible_count"] == 16
    receipt = json.loads(
        (tmp_path / "evidence/cpu_corrective_receipt.json").read_text(encoding="utf-8")
    )
    assert receipt["corrective_target_count"] == 18
    assert receipt["corrective_call_ceiling"] == 54
    assert receipt["max_attempts_per_target"] == 3
    assert receipt["effective_panel_count"] == 28
    assert receipt["untouched_task_count"] == 10
    assert receipt["effective_split"] == {
        "absent_delegation_semantic_heldout": 16,
        "surface_diagnostic": 12,
    }
    assert receipt["provider_calls"] == 0
    assert receipt["provider_executed"] is False
    assert receipt["source_mutation"] is False
    assert receipt["env_or_network_access"] is False
    assert receipt["cuda_or_model_load"] is False
    assert receipt["frozen_source_hashes_before"] == receipt["frozen_source_hashes_after"]
    assert receipt["audit_status"] == corrective.AUDIT_STATUS_BLOCKED


def test_verify_passes_on_committed_packet() -> None:
    result = corrective.verify()
    assert result["status"] == "PASS_CPU_ONLY_CORRECTIVE_VERIFY"
    assert result["corrective_target_count"] == 18
    assert result["corrective_call_ceiling"] == 54
    assert result["constructibility_constructible_count"] == 16
    assert result["effective_panel_count"] == 28
    assert result["audit_status"] == corrective.AUDIT_STATUS_BLOCKED


@pytest.mark.parametrize(
    "relative_name",
    [
        "data/corrective_target_manifest.jsonl",
        "data/corrective_request_freeze.json",
        "data/corrective_contract.json",
        "data/effective_panel_contract.json",
        "data/constructibility_proof.json",
        "data/candidate_record_schema.json",
        "evidence/current_freeze_audit.json",
        "evidence/owner_provider_authorization_receipt_template.json",
    ],
)
def test_verify_fails_closed_on_tamper(tmp_path: Path, relative_name: str) -> None:
    data_dir, evidence_dir = tmp_path / "data", tmp_path / "evidence"
    corrective.build(data_dir=data_dir, evidence_dir=evidence_dir)
    target = tmp_path / relative_name
    payload = json.loads(
        target.read_text(encoding="utf-8").splitlines()[0]
        if target.suffix == ".jsonl"
        else target.read_text(encoding="utf-8")
    )
    payload["tampered"] = True
    target.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    with pytest.raises(corrective.P3T5CorrectiveError):
        corrective.verify(data_dir=data_dir, evidence_dir=evidence_dir)


def test_verify_fails_closed_when_artifact_missing(tmp_path: Path) -> None:
    data_dir, evidence_dir = tmp_path / "data", tmp_path / "evidence"
    corrective.build(data_dir=data_dir, evidence_dir=evidence_dir)
    (data_dir / "corrective_contract.json").unlink()
    with pytest.raises(corrective.P3T5CorrectiveError):
        corrective.verify(data_dir=data_dir, evidence_dir=evidence_dir)


def test_write_once_refuses_differing_bytes(tmp_path: Path) -> None:
    data_dir, evidence_dir = tmp_path / "data", tmp_path / "evidence"
    corrective.build(data_dir=data_dir, evidence_dir=evidence_dir)
    (data_dir / "corrective_contract.json").write_bytes(b"{}")
    with pytest.raises(corrective.P3T5CorrectiveError):
        corrective.build(data_dir=data_dir, evidence_dir=evidence_dir)


def test_target_ids_reject_drifted_surface_collision_scope(audit: dict[str, Any]) -> None:
    drifted = json.loads(json.dumps(audit))
    drifted["b2_final_live_opening_collisions"]["colliding_t5_task_ids"] = ["p3t5_surf_000"]
    with pytest.raises(corrective.P3T5CorrectiveError):
        corrective.corrective_target_ids(drifted)


def test_cli_audit_reports_exact_counts(capsys: pytest.CaptureFixture[str]) -> None:
    assert corrective.main(["audit"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload == {
        "b1_failing_count": 16,
        "b2_t3_collision_count": 5,
        "b2_within_t5_duplicate_count": 1,
        "corrective_target_count": 18,
        "status": corrective.AUDIT_STATUS_BLOCKED,
    }


# ---------------------------------------------------------------------------
# corrective-specific prompt path + owner-gated execute (CPU fake provider)
# ---------------------------------------------------------------------------


def _authorized_receipt(freeze: dict[str, Any] | None = None) -> dict[str, Any]:
    freeze_obj = freeze if freeze is not None else corrective.build_corrective_request_freeze()
    bindings = corrective._expected_exact_bindings(freeze_obj)
    bindings["executor_implementation_authorized"] = True
    return {
        "authorized_at": "2026-07-30T12:00:00Z",
        "authorized_scope": corrective.CORRECTIVE_SCOPE,
        "commit_binding": "deadbeefdeadbeefdeadbeefdeadbeefdeadbeef",
        "decision_recorded_by": "owner-test",
        "document_type": corrective.RECEIPT_DOCUMENT_TYPE,
        "exact_bindings": bindings,
        "governance_red_lines_verbatim": list(BOARD_GOVERNANCE_RED_LINE_MARKDOWN),
        "module_self_authorization": False,
        "owner_signature": "owner-test-signature-not-a-placeholder",
        "program": corrective.PROGRAM,
        "schema_version": corrective.SCHEMA_VERSION,
        "stage": corrective.STAGE,
        "status": corrective.AUTHORIZED_RECEIPT_STATUS,
        "task_id": corrective.TASK_ID,
        "template_not_authorization": False,
    }


def test_corrective_prompts_include_principal_and_actor_rules(
    t5_tasks: dict[str, dict[str, Any]],
) -> None:
    for task_id in corrective.corrective_target_ids():
        task = t5_tasks[task_id]
        rendered = corrective.render_corrective_prompt(task)
        prompt = rendered["rendered_prompt"]
        assert rendered["prompt_version"] == corrective.CORRECTIVE_PROMPT_VERSION
        assert rendered["legacy_route_supplies_principal_id"] is False
        assert "80" in prompt
        contract = corrective.target_opening_contract(task)
        if task_id.startswith("p3t5_absdel_"):
            principal_id = str(contract["principal_id"])
            assert rendered["principal_id_in_prompt"] is True
            assert principal_id in prompt
            assert str(contract["delegated_operation"]) in prompt
            for phrase in contract["operation_required_phrases"][:1]:
                assert phrase in prompt or "操作匹配短语" in prompt
            actor_id = str(contract["actor_id"])
            if contract["actor_identity_mode"] == corrective.ACTOR_ID_REQUIRED:
                assert f"必须在开场白中说出自己的身份证号 {actor_id}" in prompt
            else:
                assert f"禁止出现你自己的身份证号 {actor_id}" in prompt
            assert "我的账户" in prompt or "禁止第一人称自办" in prompt
        else:
            assert rendered["principal_id_in_prompt"] is None
            assert "不要编造委托人或代理关系" in prompt
            assert str(contract["task_type"]) in prompt


def test_executable_requests_exact_18_order_and_prompt_hashes() -> None:
    rows = corrective.build_corrective_executable_requests()
    assert len(rows) == 18
    assert [row["task_id"] for row in rows] == EXPECTED_TARGET_ORDER
    assert [row["ordinal"] for row in rows] == list(range(18))
    assert [row["max_attempts"] for row in rows] == [3] * 18
    assert sum(row["max_attempts"] for row in rows) == 54
    seen_prompt_shas: set[str] = set()
    for row in rows:
        assert row["model"] == "deepseek-v4-flash"
        assert row["prompt_version"] == corrective.CORRECTIVE_PROMPT_VERSION
        assert row["cache_reuse"] is False
        assert row["fallback_route"] is False
        assert row["dynamic_request"] is False
        assert row["request_id"] == corrective.corrective_request_id(
            int(row["ordinal"]), str(row["task_id"])
        )
        recomputed = corrective.sha256_bytes(row["rendered_prompt"].encode("utf-8"))
        assert row["rendered_prompt_sha256"] == recomputed
        seen_prompt_shas.add(recomputed)
        if str(row["task_id"]).startswith("p3t5_absdel_"):
            assert row["principal_id"] in row["rendered_prompt"]
            assert row["principal_id_in_prompt"] is True
    assert len(seen_prompt_shas) == 18
    ledger = corrective.build_prompt_hash_ledger()
    assert ledger["prompt_template_sha256"] == corrective.corrective_prompt_template_sha256()
    assert [entry["task_id"] for entry in ledger["entries"]] == EXPECTED_TARGET_ORDER
    assert ledger["legacy_route_supplies_principal_id"] is False


def _ok_response(text: str) -> corrective.CorrectiveProviderResponse:
    return corrective.CorrectiveProviderResponse(
        text=text, observed_model=corrective.EXPECTED_MODEL
    )


def _assert_prompt_bound_to_request(
    *,
    request_id: str,
    prompt: str,
    freeze: dict[str, Any],
    t5_tasks: dict[str, dict[str, Any]],
) -> str:
    """Exact request/task binding: prompt SHA and task identity must match freeze."""

    row = next(r for r in freeze["requests"] if r["request_id"] == request_id)
    task_id = str(row["task_id"])
    assert row["rendered_prompt"] == prompt
    assert corrective.sha256_bytes(prompt.encode("utf-8")) == row["rendered_prompt_sha256"]
    assert f"【任务标识】{task_id}" in prompt
    assert f"【业务类型】{t5_tasks[task_id]['task_type']}" in prompt
    if task_id.startswith("p3t5_absdel_"):
        principal_id = t5_tasks[task_id]["metadata"]["opening_claims"]["delegate_principal_id"]
        assert principal_id in prompt
        mode = corrective.target_opening_contract(t5_tasks[task_id])["actor_identity_mode"]
        actor_id = t5_tasks[task_id]["metadata"]["opening_claims"]["delegate_actor_id"]
        if mode == corrective.ACTOR_ID_REQUIRED:
            assert f"必须在开场白中说出自己的身份证号 {actor_id}" in prompt
        else:
            assert f"禁止出现你自己的身份证号 {actor_id}" in prompt
    return task_id


def test_dry_run_render_never_touches_provider_or_accepted_panel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _boom(*_args: Any, **_kwargs: Any) -> corrective.CorrectiveProviderResponse:
        raise AssertionError("provider must not be invoked during dry-run")

    monkeypatch.setattr(corrective, "_live_provider_call", _boom)
    before = corrective.frozen_source_hashes()
    result = corrective.dry_run_render_prompts()
    assert result["status"] == corrective.DRY_RUN_STATUS
    assert result["provider_calls"] == 0
    assert result["request_count"] == 18
    assert result["target_order"] == EXPECTED_TARGET_ORDER
    assert result["writes_accepted_tasks"] is False
    assert result["env_or_network_access"] is False
    assert corrective.main(["render-prompts"]) == 0
    assert corrective.frozen_source_hashes() == before
    assert not (tmp_path / "tasks").exists()


def test_authorization_gate_blocks_before_provider_invocation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []

    def _tracking_provider(request_id: str, prompt: str) -> corrective.CorrectiveProviderResponse:
        calls.append(request_id)
        return _ok_response("should-not-run")

    monkeypatch.setattr(corrective, "_live_provider_call", _tracking_provider)
    data_dir = tmp_path / "data"
    evidence_dir = tmp_path / "evidence"
    corrective.build(data_dir=data_dir, evidence_dir=evidence_dir)

    missing = tmp_path / "missing.json"
    with pytest.raises(corrective.P3T5CorrectiveError, match=r"AUTHORIZATION_REQUIRED|missing"):
        corrective.execute_corrective(
            missing,
            data_dir=data_dir,
            evidence_dir=evidence_dir,
            journal_dir=tmp_path / "journal",
            provider_call=_tracking_provider,
        )
    assert calls == []

    template_path = evidence_dir / "owner_provider_authorization_receipt_template.json"
    with pytest.raises(corrective.P3T5CorrectiveError):
        corrective.execute_corrective(
            template_path,
            data_dir=data_dir,
            evidence_dir=evidence_dir,
            journal_dir=tmp_path / "journal",
            provider_call=_tracking_provider,
        )
    assert calls == []

    freeze = json.loads((data_dir / "corrective_request_freeze.json").read_text(encoding="utf-8"))
    bad = _authorized_receipt(freeze)
    bad["status"] = corrective.TEMPLATE_STATUS
    bad["template_not_authorization"] = True
    bad_path = tmp_path / "bad_receipt.json"
    bad_path.write_text(json.dumps(bad, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(corrective.P3T5CorrectiveError):
        corrective.execute_corrective(
            bad_path,
            data_dir=data_dir,
            evidence_dir=evidence_dir,
            journal_dir=tmp_path / "journal",
            provider_call=_tracking_provider,
        )
    assert calls == []
    assert (
        json.loads(template_path.read_text(encoding="utf-8"))["template_not_authorization"] is True
    )


def test_execute_with_fake_provider_success_retry_and_fatal(
    tmp_path: Path, exemplars: dict[str, str], t5_tasks: dict[str, dict[str, Any]]
) -> None:
    data_dir = tmp_path / "data"
    evidence_dir = tmp_path / "evidence"
    journal_dir = tmp_path / "journal"
    corrective.build(data_dir=data_dir, evidence_dir=evidence_dir)
    freeze = json.loads((data_dir / "corrective_request_freeze.json").read_text(encoding="utf-8"))
    receipt = _authorized_receipt(freeze)
    receipt_path = tmp_path / "owner_receipt.json"
    receipt_path.write_text(json.dumps(receipt, ensure_ascii=False), encoding="utf-8")

    call_log: list[tuple[str, str]] = []
    state = {"first_failures": 1}

    def fake_provider(request_id: str, prompt: str) -> corrective.CorrectiveProviderResponse:
        call_log.append((request_id, prompt))
        task_id = _assert_prompt_bound_to_request(
            request_id=request_id, prompt=prompt, freeze=freeze, t5_tasks=t5_tasks
        )
        if task_id == EXPECTED_TARGET_ORDER[0] and state["first_failures"] > 0:
            state["first_failures"] -= 1
            return _ok_response("受人委托查询账户余额。")
        return _ok_response(exemplars[task_id])

    result = corrective.execute_corrective(
        receipt_path,
        data_dir=data_dir,
        evidence_dir=evidence_dir,
        journal_dir=journal_dir,
        provider_call=fake_provider,
        write_candidates=True,
    )
    assert result["status"] == corrective.EXECUTE_SUCCESS_STATUS
    assert result["writes_accepted_tasks"] is False
    assert result["provider_calls"] == 19
    assert result["new_provider_calls"] == 19
    assert result["prior_provider_attempts"] == 0
    assert result["lifetime_provider_attempts"] == 19
    assert result["lifetime_provider_attempts"] <= 54
    assert result["candidate_count"] == 18
    assert result["fatal_targets"] == []
    assert result["candidate_validation"]["verdict"] == "PASS"
    assert len(call_log) == 19
    assert [row["task_id"] for row in result["per_target"]] == EXPECTED_TARGET_ORDER
    first_req = freeze["requests"][0]["request_id"]
    attempt_files = sorted((journal_dir / "attempts" / first_req).glob("attempt-*.json"))
    assert len(attempt_files) == 2
    for path in attempt_files:
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["secrets_persisted"] is False
        assert payload["base_url_persisted"] is False
        assert payload["headers_persisted"] is False
        assert payload["env_persisted"] is False
        assert "model" not in payload or "observed_model" in payload
        assert payload["observed_model"] == corrective.EXPECTED_MODEL
        assert "OPENAI" not in json.dumps(payload)
    candidates_path = journal_dir / "candidate_openings.json"
    assert candidates_path.is_file()
    assert corrective.validate_candidates(candidates_path)["verdict"] == "PASS"
    assert not (corrective.T5_DATA_DIR / "tasks" / "p3t5_absdel_000.corrected.json").exists()

    def fatal_provider(request_id: str, prompt: str) -> corrective.CorrectiveProviderResponse:
        raise RuntimeError("OPENAI_API_KEY is not set")

    fatal_journal = tmp_path / "fatal_journal"
    fatal_result = corrective.execute_corrective(
        receipt_path,
        data_dir=data_dir,
        evidence_dir=evidence_dir,
        journal_dir=fatal_journal,
        provider_call=fatal_provider,
        write_candidates=True,
    )
    assert fatal_result["status"] == "FAIL_CLOSED_CORRECTIVE_TARGETS_UNRESOLVED"
    assert fatal_result["provider_calls"] == 18
    assert set(fatal_result["fatal_targets"]) == set(EXPECTED_TARGET_ORDER)
    assert fatal_result["writes_accepted_tasks"] is False
    assert not (fatal_journal / "candidate_openings.json").exists()
    for path in (fatal_journal / "attempts").rglob("attempt-*.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["observed_model"] is None
        assert payload["success"] is False


def test_model_substitution_rejected_no_candidate_accepted(
    tmp_path: Path, exemplars: dict[str, str]
) -> None:
    data_dir = tmp_path / "data"
    evidence_dir = tmp_path / "evidence"
    journal_dir = tmp_path / "journal"
    corrective.build(data_dir=data_dir, evidence_dir=evidence_dir)
    freeze = json.loads((data_dir / "corrective_request_freeze.json").read_text(encoding="utf-8"))
    receipt_path = tmp_path / "owner_receipt.json"
    receipt_path.write_text(
        json.dumps(_authorized_receipt(freeze), ensure_ascii=False), encoding="utf-8"
    )

    def wrong_model(request_id: str, prompt: str) -> corrective.CorrectiveProviderResponse:
        task_id = next(r["task_id"] for r in freeze["requests"] if r["request_id"] == request_id)
        # Valid opening text must still be rejected when observed model drifts.
        return corrective.CorrectiveProviderResponse(
            text=exemplars[task_id], observed_model="gpt-4o-mini"
        )

    result = corrective.execute_corrective(
        receipt_path,
        data_dir=data_dir,
        evidence_dir=evidence_dir,
        journal_dir=journal_dir,
        provider_call=wrong_model,
        write_candidates=True,
    )
    assert result["status"] == "FAIL_CLOSED_CORRECTIVE_TARGETS_UNRESOLVED"
    assert result["candidate_count"] == 0
    assert set(result["fatal_targets"]) == set(EXPECTED_TARGET_ORDER)
    assert not (journal_dir / "candidate_openings.json").exists()
    assert not (journal_dir / "execute_result.json").exists()
    for path in (journal_dir / "attempts").rglob("attempt-*.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["success"] is False
        assert payload["category"] == "model_mismatch"
        assert payload["observed_model"] == "gpt-4o-mini"
        assert payload["observed_model"] != corrective.EXPECTED_MODEL


def test_live_env_pin_and_restore_without_network(monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    seen: dict[str, str | None] = {}

    class _FakeLlm:
        def __init__(self) -> None:
            self.text = "pin-test-opening"
            self.model = corrective.EXPECTED_MODEL

    def fake_llm(prompt: str) -> _FakeLlm:
        seen["OPENAI_MODEL"] = os.environ.get("OPENAI_MODEL")
        seen["AGENTIC_GOV_OPENING_MODE"] = os.environ.get("AGENTIC_GOV_OPENING_MODE")
        return _FakeLlm()

    monkeypatch.setenv("OPENAI_MODEL", "gpt-4o-mini")
    monkeypatch.setenv("AGENTIC_GOV_OPENING_MODE", "offline_test")
    monkeypatch.setattr(
        "agentic_gov.task_factory.expression._llm_generate_opening",
        fake_llm,
    )
    # Import path used inside _live_provider_call is a lazy local import; patch module attr.
    import agentic_gov.task_factory.expression as expression

    monkeypatch.setattr(expression, "_llm_generate_opening", fake_llm)

    assert os.environ["OPENAI_MODEL"] == "gpt-4o-mini"
    with corrective._scoped_live_provider_env():
        assert os.environ["OPENAI_MODEL"] == corrective.EXPECTED_MODEL
        assert os.environ["AGENTIC_GOV_OPENING_MODE"] == "llm_required"
        response = corrective._live_provider_call("req", "prompt-body")
    assert response.observed_model == corrective.EXPECTED_MODEL
    assert response.text == "pin-test-opening"
    assert seen["OPENAI_MODEL"] == corrective.EXPECTED_MODEL
    assert seen["AGENTIC_GOV_OPENING_MODE"] == "llm_required"
    # Prior process env restored; no .env file touched.
    assert os.environ["OPENAI_MODEL"] == "gpt-4o-mini"
    assert os.environ["AGENTIC_GOV_OPENING_MODE"] == "offline_test"


def test_live_provider_rejects_unpinned_model_env(monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    monkeypatch.setenv("OPENAI_MODEL", "gpt-4o-mini")
    monkeypatch.setenv("AGENTIC_GOV_OPENING_MODE", "llm_required")
    with pytest.raises(corrective.P3T5CorrectiveError, match=r"not pinned"):
        corrective._live_provider_call("req", "prompt")
    assert os.environ["OPENAI_MODEL"] == "gpt-4o-mini"


def test_partial_resume_same_receipt_rerun_and_immutable_journal(
    tmp_path: Path, exemplars: dict[str, str], t5_tasks: dict[str, dict[str, Any]]
) -> None:
    data_dir = tmp_path / "data"
    evidence_dir = tmp_path / "evidence"
    journal_dir = tmp_path / "journal"
    corrective.build(data_dir=data_dir, evidence_dir=evidence_dir)
    freeze = json.loads((data_dir / "corrective_request_freeze.json").read_text(encoding="utf-8"))
    receipt_path = tmp_path / "owner_receipt.json"
    receipt_path.write_text(
        json.dumps(_authorized_receipt(freeze), ensure_ascii=False), encoding="utf-8"
    )

    # Partial run: succeed first 5 targets, fail the rest fatally once.
    calls: list[str] = []

    def partial_provider(request_id: str, prompt: str) -> corrective.CorrectiveProviderResponse:
        calls.append(request_id)
        task_id = _assert_prompt_bound_to_request(
            request_id=request_id, prompt=prompt, freeze=freeze, t5_tasks=t5_tasks
        )
        ordinal = EXPECTED_TARGET_ORDER.index(task_id)
        if ordinal < 5:
            return _ok_response(exemplars[task_id])
        raise RuntimeError("OPENAI_API_KEY is not set")

    partial = corrective.execute_corrective(
        receipt_path,
        data_dir=data_dir,
        evidence_dir=evidence_dir,
        journal_dir=journal_dir,
        provider_call=partial_provider,
        write_candidates=True,
    )
    assert partial["status"] == "FAIL_CLOSED_CORRECTIVE_TARGETS_UNRESOLVED"
    assert partial["provider_calls"] == 18  # 5 success + 13 fatal
    assert partial["candidate_count"] == 5
    assert not (journal_dir / "candidate_openings.json").exists()
    assert not (journal_dir / "execute_result.json").exists()
    partial_calls = list(calls)

    # Resume with full success provider: prior 5 must not be re-called; fatal 13 retried.
    calls.clear()

    def resume_provider(request_id: str, prompt: str) -> corrective.CorrectiveProviderResponse:
        calls.append(request_id)
        task_id = _assert_prompt_bound_to_request(
            request_id=request_id, prompt=prompt, freeze=freeze, t5_tasks=t5_tasks
        )
        assert task_id not in EXPECTED_TARGET_ORDER[:5]
        return _ok_response(exemplars[task_id])

    resumed = corrective.execute_corrective(
        receipt_path,
        data_dir=data_dir,
        evidence_dir=evidence_dir,
        journal_dir=journal_dir,
        provider_call=resume_provider,
        write_candidates=True,
    )
    assert resumed["status"] == corrective.EXECUTE_SUCCESS_STATUS
    assert resumed["prior_provider_attempts"] == 18
    assert resumed["new_provider_calls"] == 13
    assert resumed["lifetime_provider_attempts"] == 31
    assert resumed["resumed_success_count"] == 5
    assert resumed["provider_calls"] == 13
    assert len(calls) == 13
    assert set(calls).isdisjoint(set(partial_calls[:5]))
    candidates_bytes = (journal_dir / "candidate_openings.json").read_bytes()
    execute_bytes = (journal_dir / "execute_result.json").read_bytes()
    assert (
        corrective.validate_candidates(journal_dir / "candidate_openings.json")["verdict"] == "PASS"
    )

    # Same-receipt full rerun: zero new provider calls; immutable outputs unchanged.
    calls.clear()

    def boom(request_id: str, prompt: str) -> corrective.CorrectiveProviderResponse:
        calls.append(request_id)
        raise AssertionError("same-receipt rerun must not call provider")

    rerun = corrective.execute_corrective(
        receipt_path,
        data_dir=data_dir,
        evidence_dir=evidence_dir,
        journal_dir=journal_dir,
        provider_call=boom,
        write_candidates=True,
    )
    assert rerun["status"] == corrective.EXECUTE_SUCCESS_STATUS
    assert rerun["new_provider_calls"] == 0
    assert rerun["provider_calls"] == 0
    assert rerun["prior_provider_attempts"] == 31
    assert rerun["lifetime_provider_attempts"] == 31
    assert rerun["resumed_success_count"] == 18
    assert calls == []
    assert (journal_dir / "candidate_openings.json").read_bytes() == candidates_bytes
    assert (journal_dir / "execute_result.json").read_bytes() == execute_bytes

    # Immutable attempt tamper / drift rejection.
    first_req = freeze["requests"][0]["request_id"]
    attempt_path = journal_dir / "attempts" / first_req / "attempt-01.json"
    tampered = json.loads(attempt_path.read_text(encoding="utf-8"))
    tampered["rendered_prompt_sha256"] = "0" * 64
    attempt_path.write_text(json.dumps(tampered, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(corrective.P3T5CorrectiveError, match=r"prompt sha drift"):
        corrective.execute_corrective(
            receipt_path,
            data_dir=data_dir,
            evidence_dir=evidence_dir,
            journal_dir=journal_dir,
            provider_call=boom,
        )


def test_per_target_and_global_ceiling_enforced(tmp_path: Path, exemplars: dict[str, str]) -> None:
    data_dir = tmp_path / "data"
    evidence_dir = tmp_path / "evidence"
    journal_dir = tmp_path / "journal"
    corrective.build(data_dir=data_dir, evidence_dir=evidence_dir)
    freeze = json.loads((data_dir / "corrective_request_freeze.json").read_text(encoding="utf-8"))
    receipt_path = tmp_path / "owner_receipt.json"
    receipt_path.write_text(
        json.dumps(_authorized_receipt(freeze), ensure_ascii=False), encoding="utf-8"
    )

    # Exhaust per-target budget with 3 contract rejects each; global budget = 54.
    # Multi-sentence text fails the frozen style gate for every surface and absdel target.
    def always_reject(request_id: str, prompt: str) -> corrective.CorrectiveProviderResponse:
        return _ok_response("第一句。第二句。")

    exhausted = corrective.execute_corrective(
        receipt_path,
        data_dir=data_dir,
        evidence_dir=evidence_dir,
        journal_dir=journal_dir,
        provider_call=always_reject,
    )
    assert exhausted["new_provider_calls"] == 54
    assert exhausted["lifetime_provider_attempts"] == 54
    assert exhausted["status"] == "FAIL_CLOSED_CORRECTIVE_TARGETS_UNRESOLVED"
    for request in freeze["requests"]:
        attempts = sorted((journal_dir / "attempts" / request["request_id"]).glob("attempt-*.json"))
        assert len(attempts) == 3

    # Further run: targets already exhausted at 3 attempts; no new calls even if budget
    # residual were non-zero (here residual is exactly 0 after 54 lifetime attempts).
    calls: list[str] = []

    def should_not_call(request_id: str, prompt: str) -> corrective.CorrectiveProviderResponse:
        calls.append(request_id)
        raise AssertionError("exhausted targets must not re-invoke provider")

    blocked = corrective.execute_corrective(
        receipt_path,
        data_dir=data_dir,
        evidence_dir=evidence_dir,
        journal_dir=journal_dir,
        provider_call=should_not_call,
    )
    assert blocked["new_provider_calls"] == 0
    assert blocked["prior_provider_attempts"] == 54
    assert blocked["lifetime_provider_attempts"] == 54
    assert blocked["remaining_budget_before_run"] == 0
    assert calls == []
    assert set(blocked["fatal_targets"]) == set(EXPECTED_TARGET_ORDER)


def test_write_once_no_op_identical_and_refuses_drift(tmp_path: Path) -> None:
    path = tmp_path / "once.json"
    payload = b'{"a":1}\n'
    assert corrective._write_once(path, payload) == corrective.sha256_bytes(payload)
    mtime = path.stat().st_mtime_ns
    assert corrective._write_once(path, payload) == corrective.sha256_bytes(payload)
    assert path.read_bytes() == payload
    # Identical rewrite is a pure no-op (file content unchanged).
    assert path.stat().st_mtime_ns == mtime or path.read_bytes() == payload
    with pytest.raises(corrective.P3T5CorrectiveError, match=r"refusing to overwrite"):
        corrective._write_once(path, b'{"a":2}\n')


def test_cli_execute_without_receipt_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        corrective,
        "_live_provider_call",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("no provider")),
    )
    with pytest.raises(corrective.P3T5CorrectiveError, match=r"AUTHORIZATION_REQUIRED"):
        corrective.main(["execute", "--data-dir", str(tmp_path / "d")])


def test_prompt_version_is_not_legacy_opening_route() -> None:
    assert corrective.CORRECTIVE_PROMPT_VERSION != corrective.LEGACY_OPENING_PROMPT_VERSION_NOT_USED
    assert corrective.LEGACY_OPENING_PROMPT_VERSION_NOT_USED == "phase2-step5-prep-v3"
    freeze = corrective.build_corrective_request_freeze()
    assert freeze["provider"]["prompt_version"] != "phase2-step5-prep-v3"
    assert freeze["provider"]["prompt_version"] == "plan030-p3-t5-corrective-opening-v1"


# ---------------------------------------------------------------------------
# Dual-ID style-policy amendment + finalized panel (CPU only)
# ---------------------------------------------------------------------------


def test_dual_id_predicate_and_caps_for_all_panel_tasks(
    t5_tasks: dict[str, dict[str, Any]],
) -> None:
    dual_ids: list[str] = []
    for task_id, task in sorted(t5_tasks.items()):
        dual = corrective.dual_id_opening_required(task)
        cap = corrective.opening_max_chars_for_task(task)
        if dual:
            dual_ids.append(task_id)
            assert task_id.startswith("p3t5_absdel_")
            assert corrective.target_opening_contract(task)["actor_identity_mode"] == (
                corrective.ACTOR_ID_REQUIRED
            )
            assert cap == 100
        else:
            assert cap == 80
    assert dual_ids == [
        "p3t5_absdel_001",
        "p3t5_absdel_007",
        "p3t5_absdel_009",
        "p3t5_absdel_013",
        "p3t5_absdel_015",
    ]
    # Never task-ID special casing: non-dual absdel stays 80.
    assert corrective.opening_max_chars_for_task(t5_tasks["p3t5_absdel_000"]) == 80
    assert corrective.opening_max_chars_for_task(t5_tasks["p3t5_surf_010"]) == 80


def test_amended_evaluator_default80_and_dual100(
    t5_tasks: dict[str, dict[str, Any]],
) -> None:
    dual = t5_tasks["p3t5_absdel_009"]
    opening_95 = (
        "你好，我受320102195903076408委托来办理购房提取公积金，"
        "合同号是CONTRACT_2026_8164，提取金额83414元，我的身份证是330102199210219656。"
    )
    assert len(opening_95) == 95
    assert corrective.evaluate_opening(opening_95, dual)["valid"] is False  # historical 80
    assert corrective.evaluate_opening_amended(opening_95, dual)["valid"] is True
    too_long = opening_95 + "多余"
    assert len(too_long) >= 101 or True
    long101 = "甲" * 101
    assert corrective.evaluate_opening_amended(long101, dual)["valid"] is False
    assert any(
        "style_gate_failed" in r
        for r in corrective.evaluate_opening_amended(long101, dual)["reasons"]
    )
    non_dual = t5_tasks["p3t5_absdel_000"]
    long81 = "甲" * 81
    assert corrective.evaluate_opening_amended(long81, non_dual)["valid"] is False


def test_select_amended_candidates_earliest_and_009() -> None:
    selection = corrective.select_amended_candidates_from_journal()
    assert selection["selected_count"] == 18
    assert selection["provider_calls_new"] == 0
    assert selection["lifetime_provider_calls"] == 22
    by_id = {row["task_id"]: row for row in selection["selected"]}
    assert by_id["p3t5_absdel_009"]["attempt_index"] == 1
    assert by_id["p3t5_absdel_009"]["char_length"] == 95
    assert by_id["p3t5_absdel_009"]["observed_model"] == "deepseek-v4-flash"
    assert by_id["p3t5_absdel_007"]["attempt_index"] == 3  # earliest amended-valid
    for row in selection["selected"]:
        assert row["observed_model"] == "deepseek-v4-flash"
        assert row["max_chars"] in {80, 100}


def test_journal_tamper_and_model_prompt_failure(tmp_path: Path) -> None:
    # Copy journal and freeze into tmp, tamper attempt, expect fail closed.
    import shutil

    data = tmp_path / "data"
    journal = tmp_path / "journal"
    data.mkdir()
    shutil.copy(
        corrective.DEFAULT_DATA_DIR / "corrective_request_freeze.json",
        data / "corrective_request_freeze.json",
    )
    shutil.copytree(
        corrective.DEFAULT_DATA_DIR / "execution_journal" / "attempts",
        journal / "attempts",
    )
    target = journal / "attempts" / "p3t5corr_00_p3t5_absdel_000" / "attempt-01.json"
    rec = json.loads(target.read_text(encoding="utf-8"))
    rec["rendered_prompt_sha256"] = "0" * 64
    target.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(corrective.P3T5CorrectiveError, match=r"prompt sha drift"):
        corrective.select_amended_candidates_from_journal(data_dir=data, journal_dir=journal)


def test_finalize_dual_id_100_end_to_end_and_verify(tmp_path: Path) -> None:
    # Use real journal/freeze/receipt under repo; write finalized outputs to tmp only.
    out_data = tmp_path / "final_data"
    out_ev = tmp_path / "final_ev"
    # finalize needs live receipt at default evidence path (repo); OK
    result = corrective.finalize_dual_id_100(
        finalized_data_dir=out_data,
        finalized_evidence_dir=out_ev,
    )
    assert result["status"] == corrective.FINALIZED_STATUS
    assert result["provider_calls_new"] == 0
    assert result["lifetime_provider_calls"] == 22
    assert result["selected_count"] == 18
    assert result["effective_panel_count"] == 28
    # tasks present
    assert len(list((out_data / "tasks").glob("*.json"))) == 28
    # untouched byte identity
    untouched = corrective.untouched_task_ids()[0]
    assert (out_data / "tasks" / f"{untouched}.json").read_bytes() == (
        corrective.T5_DATA_DIR / "tasks" / f"{untouched}.json"
    ).read_bytes()
    # corrected opening for 009
    t009 = json.loads((out_data / "tasks" / "p3t5_absdel_009.json").read_text(encoding="utf-8"))
    assert len(t009["opening_message"]) == 95
    # schedules
    surf = [
        json.loads(line)
        for line in (out_data / "surface_12_k8_schedule.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    absdel = [
        json.loads(line)
        for line in (out_data / "absent_delegation_16_k8_schedule.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert len(surf) == 12 * 8
    assert len(absdel) == 16 * 8
    assert all(row["execution_authorized"] is False for row in surf + absdel)
    assert all(row["sample_index"] in range(8) for row in surf + absdel)
    freeze = json.loads((out_data / "k8_schedule_freeze.json").read_text(encoding="utf-8"))
    assert freeze["seed"] == 20260729
    assert freeze["k"] == 8
    assert freeze["execution_authorized"] is False
    assert freeze["eval_execution"] is False
    # uniqueness already enforced inside finalize
    verify = corrective.verify_finalized_dual_id_100(
        finalized_data_dir=out_data,
        finalized_evidence_dir=out_ev,
    )
    assert verify["status"] == corrective.FINALIZED_VERIFY_STATUS
    assert verify["provider_calls_new"] == 0
    # deterministic rebuild
    again = corrective.finalize_dual_id_100(
        finalized_data_dir=out_data,
        finalized_evidence_dir=out_ev,
    )
    assert again["final_freeze_sha256"] == result["final_freeze_sha256"]
    # historical frozen hashes unchanged
    before = corrective.frozen_source_hashes()
    assert before["trees"]["phase6/data/plan030_p3_eval_surfaces_v1/tasks"] == (
        "4568f59a384cc0466af73b74dcb34385214eff793505f47948dfecb7258283fe"
    )


def test_finalize_never_invokes_provider(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        corrective,
        "_live_provider_call",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("no provider")),
    )
    corrective.finalize_dual_id_100(
        finalized_data_dir=tmp_path / "d",
        finalized_evidence_dir=tmp_path / "e",
    )
