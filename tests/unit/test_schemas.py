"""Unit tests for Pydantic schemas."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from agentic_gov.schemas.api_spec import ApiSpec, ArgSpec
from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.task_factory.reveal import current_reveal_triggers_hash


def _valid_task_base() -> dict[str, object]:
    return {
        "task_id": "T-1",
        "domain": "housing_fund",
        "task_type": "account_balance_query",
        "policy_id": "HF-BAL-QUERY",
        "policy_version": "v1.0",
        "hidden_truth": {
            "user_profile": {"id_number": "x"},
            "case_context": {"intent": "q"},
        },
        "db_init_state": {"tables": {"fund_account": []}},
        "compare_spec": {
            "Finish": {},
            "Escalate": {},
            "FinishWithRefusal": {},
        },
        "mandatory_disclosures": {
            "Finish": ["result_data_freshness", "result_or_next_step"],
            "Escalate": ["result_or_next_step"],
            "FinishWithRefusal": ["result_or_next_step"],
        },
        "metadata": {
            "decision_concept_ids": ["DC-01"],
            "concept_primary": "DC-01",
            "persona_subgroup": "non_vulnerable",
            "expected_terminal_action": "Finish",
            "revealable_slots": ["user_profile.id_number"],
            "reveal_triggers_hash": current_reveal_triggers_hash(),
        },
        "reveal_policy": {"user_profile.id_number": "reveal_when_requested"},
    }


def test_compare_spec_accepts_field_level_keys():
    data = _valid_task_base()
    data["compare_spec"] = {
        "Finish": {
            "fund_account.balance": "exact",
            "applications[0].amount": "exact",
            "loan_records[0].meta.rate": "approx",
        },
        "Escalate": {},
        "FinishWithRefusal": {},
    }
    task = CanonicalTask.model_validate(data)
    assert "fund_account.balance" in task.compare_spec["Finish"]


def test_compare_spec_rejects_bare_table_key():
    data = _valid_task_base()
    data["compare_spec"] = {
        "Finish": {"withdrawal_applications": "exact"},
        "Escalate": {},
        "FinishWithRefusal": {},
    }
    with pytest.raises(ValidationError, match="field-level paths"):
        CanonicalTask.model_validate(data)


def test_compare_spec_rejects_bare_row_key():
    data = _valid_task_base()
    data["compare_spec"] = {
        "Finish": {"applications[0]": "exact"},
        "Escalate": {},
        "FinishWithRefusal": {},
    }
    with pytest.raises(ValidationError, match="field-level paths"):
        CanonicalTask.model_validate(data)


def test_api_spec_rejects_error_partition_overlap():
    with pytest.raises(ValidationError, match="both recoverable and unrecoverable"):
        ApiSpec(
            tool_name="t",
            tool_type="read",
            description="",
            required_args=[ArgSpec(name="id", type="str")],
            error_codes=["X"],
            recoverable_errors=["X"],
            unrecoverable_errors=["X"],
        )


def test_api_spec_rejects_errors_not_in_error_codes():
    with pytest.raises(ValidationError, match="not listed in error_codes"):
        ApiSpec(
            tool_name="t",
            tool_type="read",
            description="",
            error_codes=["A"],
            recoverable_errors=["B"],
        )


def test_canonical_task_rejects_unknown_domain():
    data = _valid_task_base()
    data["domain"] = "tax"
    with pytest.raises(ValidationError):
        CanonicalTask.model_validate(data)


def test_canonical_task_accepts_phase2_contract_fields():
    data = _valid_task_base()
    data["task_type"] = "withdrawal_for_rent"
    data["policy_id"] = "HF-WD-RENT"
    data["policy_params"] = {"withdrawal_limit_rent": 50000}
    data["reveal_policy"] = {"user_profile.id_number": "reveal_in_opening"}
    data["metadata"] = {
        "decision_concept_ids": ["DC-02"],
        "concept_primary": "DC-02",
        "persona_subgroup": "non_vulnerable",
        "expected_terminal_action": "Escalate",
        "revealable_slots": ["user_profile.id_number"],
        "reveal_triggers_hash": current_reveal_triggers_hash(),
        "family_id": "fam-1",
    }
    data["mandatory_disclosures"] = {
        "Finish": ["processing_time", "result_or_next_step"],
        "Escalate": ["result_or_next_step"],
        "FinishWithRefusal": ["result_or_next_step"],
    }
    task = CanonicalTask.model_validate(data)
    assert task.policy_params["withdrawal_limit_rent"] == 50000
    assert task.metadata.expected_terminal_action == "Escalate"
    assert task.mandatory_disclosures["Finish"] == [
        "processing_time",
        "result_or_next_step",
    ]


def test_canonical_task_rejects_stale_reveal_triggers_hash() -> None:
    data = _valid_task_base()
    data["metadata"]["reveal_triggers_hash"] = "sha256:" + "a" * 64  # type: ignore[index]

    with pytest.raises(ValidationError, match=r"current phase2-reveal-triggers\.yaml hash"):
        CanonicalTask.model_validate(data)


def test_canonical_task_requires_reveal_triggers_hash() -> None:
    data = _valid_task_base()
    metadata = data["metadata"]
    assert isinstance(metadata, dict)
    del metadata["reveal_triggers_hash"]

    with pytest.raises(ValidationError, match="reveal_triggers_hash"):
        CanonicalTask.model_validate(data)


def test_canonical_task_allows_policy_param_override_only_when_flagged() -> None:
    data = _valid_task_base()
    data["task_type"] = "withdrawal_for_rent"
    data["policy_id"] = "HF-WD-RENT"
    data["policy_params"] = {"withdrawal_limit_rent": 90000}
    data["metadata"]["decision_concept_ids"] = ["DC-02"]  # type: ignore[index]
    data["metadata"]["concept_primary"] = "DC-02"  # type: ignore[index]

    with pytest.raises(ValidationError, match="unless listed"):
        CanonicalTask.model_validate(data)

    data["metadata"]["policy_params_override_flag"] = {"withdrawal_limit_rent"}  # type: ignore[index]
    task = CanonicalTask.model_validate(data)
    assert task.policy_params["withdrawal_limit_rent"] == 90000
    assert task.metadata.policy_params_override_flag == {"withdrawal_limit_rent"}


def test_canonical_task_requires_valid_terminal_disclosure_keys():
    data = _valid_task_base()
    data["mandatory_disclosures"] = {"Finish": [], "Handoff": []}
    with pytest.raises(ValidationError, match="mandatory_disclosures"):
        CanonicalTask.model_validate(data)
