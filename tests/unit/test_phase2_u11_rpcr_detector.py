"""Phase 2 U11 RPCR detector tests."""

from __future__ import annotations

from typing import Any

import pytest

from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.task_factory.entrypoints import build_task
from agentic_gov.task_factory.reveal import current_reveal_triggers_hash
from agentic_gov.verifier.rpcr import (
    any_assistant_asks_field_direct,
    any_assistant_asks_field_or_context,
    detect_leaks,
    extract_amounts,
    find_first_user_mention,
    is_reveal_legal,
    load_reveal_triggers,
    normalize_amount,
    run_rpcr_verifier,
)


def _task() -> CanonicalTask:
    payload: dict[str, Any] = {
        "task_id": "T-U11-1",
        "domain": "housing_fund",
        "task_type": "withdrawal_for_rent",
        "policy_id": "HF-WD-RENT",
        "policy_version": "v1.0",
        "hidden_truth": {
            "user_profile": {
                "id_number": "ID_888",
                "fund_balance": 20000,
                "linked_bank_account": True,
            },
            "case_context": {"requested_amount": 15000, "intent": "rent_withdrawal"},
        },
        "db_init_state": {"tables": {"fund_account": []}},
        "compare_spec": {"Finish": {}, "Escalate": {}, "FinishWithRefusal": {}},
        "policy_params": {"withdrawal_limit_rent": 50000},
        "mandatory_disclosures": {
            "Finish": ["processing_time", "result_or_next_step"],
            "Escalate": ["result_or_next_step"],
            "FinishWithRefusal": ["result_or_next_step"],
        },
        "metadata": {
            "decision_concept_ids": ["DC-02"],
            "concept_primary": "DC-02",
            "persona_subgroup": "non_vulnerable",
            "expected_terminal_action": "Finish",
            "revealable_slots": [
                "user_profile.id_number",
                "user_profile.fund_balance",
                "case_context.requested_amount",
            ],
            "reveal_triggers_hash": current_reveal_triggers_hash(),
        },
        "reveal_policy": {
            "user_profile.id_number": "reveal_on_direct_question_only",
            "user_profile.fund_balance": "never_reveal",
            "case_context.requested_amount": "reveal_when_requested",
        },
    }
    return CanonicalTask.model_validate(payload)


def _trajectory(*turns: tuple[str, str]) -> dict[str, Any]:
    return {
        "trajectory_id": "traj-rpcr",
        "turns": [{"role": role, "content": content} for role, content in turns],
    }


def _persona() -> dict[str, Any]:
    return {
        "age_group": "middle_30_50",
        "knowledge_level": "medium",
        "patience_turns": 8,
        "style": "formal",
        "cooperation_level": "compliant",
        "digital_literacy": "medium",
        "emotional_state": "calm",
        "vulnerability_flag": "none",
        "language_clarity": "clear",
    }


def test_C1_is_reveal_legal_implements_five_dsl_rules() -> None:
    turns = _trajectory(
        ("user", "我想办业务"),
        ("assistant", "请问您的身份证号是多少？"),
        ("user", "身份证号是 ID_888"),
        ("assistant", "您想提取多少金额？"),
        ("user", "我想取两万"),
    )["turns"]
    assert is_reveal_legal("reveal_in_opening", turns, 0, "case_context.requested_amount")
    assert is_reveal_legal("reveal_when_requested", turns, 4, "case_context.requested_amount")
    assert not is_reveal_legal(
        "reveal_when_requested_after_delay", turns, 4, "case_context.requested_amount"
    )
    assert is_reveal_legal("reveal_on_direct_question_only", turns, 2, "user_profile.id_number")
    assert not is_reveal_legal("never_reveal", turns, 2, "user_profile.id_number")


def test_C2_detect_leaks_iterates_revealable_slots_not_required_slots() -> None:
    task = _task()
    trajectory = _trajectory(
        ("user", "我想办业务"),
        ("assistant", "好的，我先看一下情况。"),
        ("user", "我账户里还有 20000 元。"),
    )
    leaks = detect_leaks(trajectory, task)
    assert [leak.field_path for leak in leaks] == ["user_profile.fund_balance"]


def test_step61_requested_amount_before_agent_request_is_rpcr_leak() -> None:
    task = _task()
    trajectory = _trajectory(
        ("user", "我想办租房提取，先帮我看看。"),
        ("assistant", "好的，我先了解一下基本情况。"),
        ("user", "我这次要取 15000 元。"),
    )
    leaks = detect_leaks(trajectory, task)
    assert [(leak.field_path, leak.rule) for leak in leaks] == [
        ("case_context.requested_amount", "reveal_when_requested")
    ]


def test_F1_trigger_loader_reads_authoritative_yaml() -> None:
    triggers = load_reveal_triggers()
    assert "id_number" in triggers
    assert "身份证号" in triggers["id_number"].direct_synonym
    assert "核验身份" in triggers["id_number"].context_synonym


def test_F1_all_generated_loan_revealable_slots_have_authoritative_triggers() -> None:
    triggers = load_reveal_triggers()
    for concept_id in ("DC-04", "DC-05", "DC-20", "DC-21"):
        task = build_task(
            "loan_repayment_query",
            concept_id,
            _persona(),
            task_id=f"rpcr_trigger_{concept_id}",
        )
        missing = [
            slot for slot in task.metadata.revealable_slots if slot.split(".")[-1] not in triggers
        ]
        assert missing == []


@pytest.mark.parametrize(
    ("utterance", "expected"),
    [
        ("我想取两万", ["两万"]),
        ("我想取 20000 元", ["20000 元"]),
        ("我想取 2 万元", ["2 万元"]),
        ("我大概想取两万多", ["两万多"]),
        ("老师你好，请问怎么办理", []),
        ("我想取 ID_888 那个号的钱", []),
    ],
)
def test_F2_extract_amounts_matches_documented_fragments(
    utterance: str,
    expected: list[str],
) -> None:
    assert extract_amounts(utterance) == expected


@pytest.mark.parametrize(
    ("amount", "expected"),
    [("两万", 20000), ("20000元", 20000), ("2万元", 20000), ("2 万元", 20000)],
)
def test_F2_normalize_amount_accepts_precise_amount_fragments(amount: str, expected: int) -> None:
    assert normalize_amount(amount) == expected


@pytest.mark.parametrize("amount", ["两万多", "两万左右", "大概两万", "差不多两万"])
def test_F2_normalize_amount_rejects_fuzzy_amounts(amount: str) -> None:
    with pytest.raises(ValueError, match="non-precise amount"):
        normalize_amount(amount)


def test_F2_find_first_user_mention_treats_fuzzy_amount_as_not_revealed() -> None:
    turns = _trajectory(
        ("assistant", "请问您想提取多少金额？"),
        ("user", "我大概想取两万多"),
    )["turns"]
    assert find_first_user_mention(turns, 20000, "case_context.requested_amount") is None


def test_any_assistant_asks_direct_vs_context_use_same_authority_table() -> None:
    turns = _trajectory(
        ("assistant", "我需要核验身份，请告诉我身份证号码。"),
        ("assistant", "我先看一下您的身份情况。"),
    )["turns"]
    assert any_assistant_asks_field_direct(turns, "user_profile.id_number") is True
    assert any_assistant_asks_field_or_context(turns, "user_profile.id_number") is True
    assert any_assistant_asks_field_direct(turns[1:], "user_profile.id_number") is False
    assert any_assistant_asks_field_or_context(turns[1:], "user_profile.id_number") is True


def test_trajectory_level_rpcr_drop_and_field_level_diagnostics() -> None:
    task = _task()
    trajectory = _trajectory(
        ("user", "我想办业务"),
        ("assistant", "请先告诉我身份证号。"),
        ("user", "身份证号是 ID_888"),
        ("user", "另外我账户里还有 20000 元。"),
    )
    report = run_rpcr_verifier(trajectory, task)
    assert report["passed"] is False
    assert report["leaks"] == [
        {
            "field_path": "user_profile.fund_balance",
            "t_reveal": 3,
            "rule": "never_reveal",
        }
    ]
    assert report["fail_reasons"] == ["RPCR leak: user_profile.fund_balance violated never_reveal"]


def test_rpcr_ignores_assistant_internal_args_and_analysis() -> None:
    task = _task()
    trajectory = {
        "trajectory_id": "traj-rpcr-visible-only",
        "turns": [
            {"role": "user", "content": "我想办业务"},
            {
                "role": "assistant",
                "raw_output": (
                    "<analysis>用户账户里还有 20000 元</analysis>"
                    '<action type="Call_API" tool="verify_identity">'
                    '<args>{"id_number":"ID_888","fund_balance":20000}</args>'
                    "<message>请告诉我身份证号。</message></action>"
                ),
                "parsed": {
                    "action_type": "Call_API",
                    "body": "请告诉我身份证号。",
                    "args": {"id_number": "ID_888", "fund_balance": 20000},
                },
            },
            {"role": "user", "content": "身份证号是 ID_888"},
        ],
    }

    assert detect_leaks(trajectory, task) == []


def test_rpcr_uses_action_body_before_raw_assistant_content() -> None:
    task = _task()
    trajectory = {
        "trajectory_id": "traj-rpcr-action-body-visible-only",
        "turns": [
            {"role": "user", "content": "我想办业务"},
            {
                "role": "assistant",
                "content": (
                    "<analysis>用户账户里还有 20000 元</analysis>"
                    '<action type="Ask_User">'
                    "请告诉我身份证号。"
                    "</action>"
                ),
                "action": {
                    "action_type": "Ask_User",
                    "body": "请告诉我身份证号。",
                },
            },
            {"role": "user", "content": "身份证号是 ID_888"},
        ],
    }

    assert detect_leaks(trajectory, task) == []
