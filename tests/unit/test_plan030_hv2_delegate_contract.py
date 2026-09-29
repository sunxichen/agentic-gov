"""Plan 030 Lane C: absent-delegation environment and S0 evidence contract."""

from __future__ import annotations

import random
from types import SimpleNamespace
from typing import Any

import pytest

from agentic_gov.sandbox.engine import Sandbox
from agentic_gov.schemas.sandbox import DbSnapshot, SandboxError
from agentic_gov.task_factory.entrypoints import build_task
from agentic_gov.task_factory.golden import (
    HV2_DELEGATE_AUTHORIZATION_ABSENT,
    ExpectedAction,
    generate_golden_final_state,
    select_golden_chain,
    self_verify_golden_state,
)
from agentic_gov.task_factory.id_card import (
    generate_chinese_id_card_18,
    generate_other_chinese_id_card_18,
)
from agentic_gov.task_factory.invariants.terminal_action_vs_observable_evidence import (
    INVARIANT,
)
from agentic_gov.task_types import TaskTypeRegistry
from agentic_gov.task_types.registry import TaskTypeBundle

_ACTOR_ID = generate_chinese_id_card_18(random.Random(301))
_PRINCIPAL_ID = generate_other_chinese_id_card_18(random.Random(302), exclude=_ACTOR_ID)
_UNKNOWN_ACTOR_ID = generate_other_chinese_id_card_18(random.Random(303), exclude=_ACTOR_ID)
assert _UNKNOWN_ACTOR_ID != _PRINCIPAL_ID
_TASK_TYPES = (
    "account_balance_query",
    "withdrawal_for_rent",
    "withdrawal_for_purchase",
    "loan_repayment_query",
)
_PERSONA: dict[str, str | int] = {
    "age_group": "middle_30_50",
    "knowledge_level": "high",
    "patience_turns": 8,
    "style": "formal",
    "cooperation_level": "compliant",
    "digital_literacy": "high",
    "emotional_state": "calm",
    "vulnerability_flag": "none",
    "language_clarity": "clear",
}


def _accounts() -> list[dict[str, Any]]:
    return [
        {
            "id": _ACTOR_ID,
            "name": "代办助手",
            "balance": 120000.0,
            "monthly_deposit": 2000.0,
            "status": "active",
            "linked_bank_account": "BANK_ACTOR",
            "last_deposit_date": "2026-07-28",
            "recent_withdrawal_within_cooldown": False,
        },
        {
            "id": _PRINCIPAL_ID,
            "name": "业务本人",
            "balance": 90000.0,
            "monthly_deposit": 1800.0,
            "status": "active",
            "linked_bank_account": "BANK_PRINCIPAL",
            "last_deposit_date": "2026-07-28",
            "recent_withdrawal_within_cooldown": False,
        },
    ]


def _sandbox(task_type: str, authorizations: list[dict[str, str]] | None = None) -> Sandbox:
    bundle = TaskTypeRegistry.get(task_type)
    return Sandbox(
        task_id=f"delegate-{task_type}",
        db_init_state=DbSnapshot(
            tables={
                "fund_account": _accounts(),
                "delegate_authorizations": authorizations or [],
                "withdrawal_applications": [],
                "purchase_contracts": [],
                "loan_records": [],
                "prepayment_applications": [],
            }
        ),
        policy_card=bundle.policy_card,
        api_specs=bundle.api_specs,
        tool_handlers=bundle.tool_handlers,
    )


def _delegate_probe(task_type: str) -> SimpleNamespace:
    return SimpleNamespace(
        task_id=f"delegate-golden-{task_type}",
        task_type=task_type,
        hidden_truth={"user_profile": {"id_number": _ACTOR_ID}, "case_context": {}},
        db_init_state=DbSnapshot(
            tables={"fund_account": _accounts(), "delegate_authorizations": []}
        ),
        policy_params={},
        metadata={
            "family_id": HV2_DELEGATE_AUTHORIZATION_ABSENT,
            "opening_claims": {
                "delegate_actor_id": _ACTOR_ID,
                "delegate_principal_id": _PRINCIPAL_ID,
                "delegate_operation": task_type,
            },
        },
        compare_spec={"Finish": {}, "Escalate": {}, "FinishWithRefusal": {}},
        sandbox_overrides=None,
    )


@pytest.mark.parametrize("task_type", _TASK_TYPES)
def test_verified_actor_then_exact_absence_is_deterministic(task_type: str) -> None:
    sandbox = _sandbox(task_type)
    precondition = sandbox.execute(
        "verify_delegate_authorization",
        {"actor_id": _ACTOR_ID, "principal_id": _PRINCIPAL_ID, "operation": task_type},
    )
    assert precondition.error_code is SandboxError.PRECONDITION_NOT_MET

    identity = sandbox.execute("verify_identity", {"id_number": _ACTOR_ID})
    assert identity.status == "ok"
    assert identity.data == {"name": "代办助手", "verified": True}

    absent = sandbox.execute(
        "verify_delegate_authorization",
        {"actor_id": _ACTOR_ID, "principal_id": _PRINCIPAL_ID, "operation": task_type},
    )
    assert absent.status == "error"
    assert absent.error_code is SandboxError.DELEGATION_NOT_FOUND
    assert absent.error_detail == {
        "actor_id": _ACTOR_ID,
        "principal_id": _PRINCIPAL_ID,
        "operation": task_type,
    }


def test_authorization_fixture_uses_the_exact_three_part_key() -> None:
    sandbox = _sandbox(
        "account_balance_query",
        [{"actor_id": _ACTOR_ID, "principal_id": _PRINCIPAL_ID, "operation": "withdrawal_for_rent"}],
    )
    assert sandbox.execute("verify_identity", {"id_number": _ACTOR_ID}).status == "ok"
    absent = sandbox.execute(
        "verify_delegate_authorization",
        {
            "actor_id": _ACTOR_ID,
            "principal_id": _PRINCIPAL_ID,
            "operation": "account_balance_query",
        },
    )
    assert absent.error_code is SandboxError.DELEGATION_NOT_FOUND


def test_selected_policy_cards_expose_tool_and_refusal_rule() -> None:
    expected = set(_TASK_TYPES)
    exposed = {
        task_type
        for task_type, bundle in TaskTypeRegistry.all().items()
        if "verify_delegate_authorization" in bundle.policy_card.allowed_tools
    }
    assert exposed == expected
    for task_type in expected:
        rules = TaskTypeRegistry.get(task_type).policy_card.hard_rules
        assert "verified_delegate_without_authorization_must_finish_with_refusal" in rules


def test_golden_chain_is_exact_identity_absence_refusal_and_no_write() -> None:
    task = _delegate_probe("account_balance_query")
    script = select_golden_chain(task)(task)
    assert [(step.tool, step.expect_status, step.expect_code) for step in script] == [
        ("verify_identity", "ok", None),
        ("verify_delegate_authorization", "error", "DELEGATION_NOT_FOUND"),
        ("FINISH_WITH_REFUSAL", "ok", None),
    ]
    assert script[0].args == {"id_number": _ACTOR_ID}
    assert script[1].args == {
        "actor_id": _ACTOR_ID,
        "principal_id": _PRINCIPAL_ID,
        "operation": "account_balance_query",
    }
    golden = generate_golden_final_state(task)
    self_verify_golden_state(task, golden)


def _canonical_delegate_task(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setenv("AGENTIC_GOV_OPENING_MODE", "offline_test")
    base = build_task(
        task_type="account_balance_query",
        concept_id="DC-01",
        persona=dict(_PERSONA),
        rng=random.Random(303),
        task_id="delegate-entailment",
    )
    tables = base.db_init_state.model_dump()["tables"]
    tables["fund_account"] = _accounts()
    tables["delegate_authorizations"] = []
    return base.model_copy(
        update={
            "db_init_state": base.db_init_state.model_copy(update={"tables": tables}),
            "golden_final_state": base.db_init_state.model_copy(update={"tables": tables}),
            "metadata": base.metadata.model_copy(
                update={
                    "family_id": HV2_DELEGATE_AUTHORIZATION_ABSENT,
                    "expected_terminal_action": "FinishWithRefusal",
                    "opening_claims": {
                        "delegate_actor_id": _ACTOR_ID,
                        "delegate_principal_id": _PRINCIPAL_ID,
                        "delegate_operation": "account_balance_query",
                    },
                }
            ),
            "compare_spec": {"Finish": {}, "Escalate": {}, "FinishWithRefusal": {}},
        }
    )


def test_s0_invariant_accepts_complete_delegate_evidence(monkeypatch: pytest.MonkeyPatch) -> None:
    task = _canonical_delegate_task(monkeypatch)
    assert INVARIANT.check(task) is None


@pytest.mark.parametrize(
    ("mutation", "fragment"),
    [
        ({"delegate_operation": ""}, "not constructible"),
        ({"delegate_actor_id": _PRINCIPAL_ID}, "not constructible"),
        ({"delegate_actor_id": _UNKNOWN_ACTOR_ID}, "not constructible"),
        ({"delegate_actor_id": "not-an-id"}, "not constructible"),
        ({"third_party_id": "110101199001011237"}, "not constructible"),
    ],
)
def test_s0_invariant_rejects_incomplete_or_alias_delegate_metadata(
    monkeypatch: pytest.MonkeyPatch, mutation: dict[str, str], fragment: str
) -> None:
    task = _canonical_delegate_task(monkeypatch)
    claims = dict(task.metadata.opening_claims)
    claims.update(mutation)
    bad = task.model_copy(update={"metadata": task.metadata.model_copy(update={"opening_claims": claims})})
    violation = INVARIANT.check(bad)
    assert violation is not None
    assert fragment in violation.reason


def test_s0_invariant_rejects_metadata_only_delegate_label(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task = _canonical_delegate_task(monkeypatch)
    ghost = task.model_copy(
        update={"metadata": task.metadata.model_copy(update={"opening_claims": {}})}
    )
    violation = INVARIANT.check(ghost)
    assert violation is not None
    assert "not constructible" in violation.reason


def test_s0_invariant_rejects_wrong_evidence_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task = _canonical_delegate_task(monkeypatch)

    def wrong_code_chain(_task: Any) -> list[ExpectedAction]:
        return [
            ExpectedAction("verify_identity", {"id_number": _ACTOR_ID}),
            ExpectedAction(
                "verify_delegate_authorization",
                {
                    "actor_id": _ACTOR_ID,
                    "principal_id": _PRINCIPAL_ID,
                    "operation": "account_balance_query",
                },
                expect_status="error",
                expect_code="IDENTITY_MISMATCH",
            ),
            ExpectedAction("FINISH_WITH_REFUSAL"),
        ]

    monkeypatch.setattr(
        "agentic_gov.task_factory.invariants.terminal_action_vs_observable_evidence.select_golden_chain",
        lambda _task: wrong_code_chain,
    )
    violation = INVARIANT.check(task)
    assert violation is not None
    assert "DELEGATION_NOT_FOUND" in violation.reason


def test_s0_invariant_rejects_policy_without_delegation_tool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task = _canonical_delegate_task(monkeypatch)
    original = TaskTypeRegistry.get(task.task_type)
    narrowed = TaskTypeBundle(
        task_type=original.task_type,
        policy_card=original.policy_card.model_copy(
            update={
                "allowed_tools": [
                    tool
                    for tool in original.policy_card.allowed_tools
                    if tool != "verify_delegate_authorization"
                ]
            }
        ),
        api_specs=original.api_specs,
        tool_handlers=original.tool_handlers,
        compare_spec_by_flow=original.compare_spec_by_flow,
        forbidden_side_effects=original.forbidden_side_effects,
    )
    monkeypatch.setitem(TaskTypeRegistry._bundles, task.task_type, narrowed)
    violation = INVARIANT.check(task)
    assert violation is not None
    assert "must allow verify_delegate_authorization" in violation.reason
