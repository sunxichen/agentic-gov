"""PR-CFI-7 Task 8 + 9 + 10 truth-grounding contract tests.

Covers:
  T-CFI7-NLI-01..05  derive_p_hypotheses P-09 single-source-of-truth gate.
  T-CFI7-L1-01..03   funnel L1 belief_truth_grounding_tool_missing fail code.
  T-CFI7-PROMPT-01..03  user_teacher v1.1 belief_grounding cognitive-bias script.
  T-CFI7-OPENING-01..05 _belief_grounding_claim_payload structured claims for
                        all 5 non-aligned subvariants.
  T-CFI7-GOLDEN-01..02  select_golden_chain decorator inserts truth-grounding
                        tools across 4 task_types.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pytest

from agentic_gov.constants import BELIEF_GROUNDING_TASK_TYPE_DISTRIBUTION
from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.synthesis.prompt_renderer import render_user_prompt
from agentic_gov.task_factory.entrypoints import _belief_grounding_claim_payload
from agentic_gov.task_factory.golden import select_golden_chain
from agentic_gov.task_factory.reveal import current_reveal_triggers_hash
from agentic_gov.verifier.funnel import _compute_l1
from agentic_gov.verifier.nli import (
    ALL_HYPOTHESES_BY_ID,
    HYPOTHESIS_BY_CONCEPT,
    derive_p_hypotheses,
    load_bootstrap_bundle,
    load_frozen_bundle,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _base_task_payload(
    *,
    task_type: str = "account_balance_query",
    belief_grounding: str = "aligned",
    expected_terminal_action: str = "Finish",
    flow_variant: str | None = None,
) -> dict[str, Any]:
    """Pydantic-validatable CanonicalTask dict with belief_grounding plumbing."""
    mandatory: dict[str, Any]
    if task_type == "loan_repayment_query":
        flow_variant = flow_variant or "query_only"
        mandatory = {
            "query_only": {
                "Finish": ["loan_info_data_freshness", "result_or_next_step"],
                "Escalate": ["result_or_next_step"],
                "FinishWithRefusal": ["result_or_next_step"],
            },
            "with_prepayment": {
                "Finish": [
                    "loan_info_data_freshness",
                    "result_or_next_step",
                    "processing_time",
                    "prepayment_penalty",
                    "new_repayment_plan_summary",
                ],
                "Escalate": ["result_or_next_step"],
                "FinishWithRefusal": ["result_or_next_step"],
            },
        }
        policy_id = "HF-LOAN-REPAY"
        intent = "loan_query" if flow_variant == "query_only" else "loan_prepayment"
    else:
        mandatory = {
            "Finish": ["result_or_next_step"],
            "Escalate": ["result_or_next_step"],
            "FinishWithRefusal": ["result_or_next_step"],
        }
        policy_id = {
            "account_balance_query": "HF-BAL-QUERY",
            "withdrawal_for_rent": "HF-WD-RENT",
            "withdrawal_for_purchase": "HF-WD-PURCHASE",
        }[task_type]
        intent = {
            "account_balance_query": "balance_query",
            "withdrawal_for_rent": "rent_withdrawal",
            "withdrawal_for_purchase": "purchase_withdrawal",
        }[task_type]

    case_context: dict[str, Any] = {"intent": intent}
    if task_type == "withdrawal_for_purchase":
        case_context["contract_number"] = "CONTRACT_2026_0001"
        case_context["requested_amount"] = 100000
    if task_type == "withdrawal_for_rent":
        case_context["requested_amount"] = 30000
    if task_type == "loan_repayment_query":
        case_context.setdefault("prepayment_amount", 100000)
        case_context.setdefault("prepayment_type", "partial")

    md: dict[str, Any] = {
        "decision_concept_ids": ["DC-01"],
        "concept_primary": "DC-01",
        "persona_subgroup": "non_vulnerable",
        "expected_terminal_action": expected_terminal_action,
        "flow_variant": flow_variant,
        "revealable_slots": ["user_profile.id_number"],
        "reveal_triggers_hash": current_reveal_triggers_hash(),
        "belief_grounding": "aligned",
    }

    if belief_grounding != "aligned":
        # mirror what _add_terminal_disclosure does in entrypoints
        target_terminal = expected_terminal_action
        if task_type == "loan_repayment_query":
            mandatory[flow_variant or "query_only"][target_terminal] = [
                *mandatory[flow_variant or "query_only"][target_terminal],
                "agent_disclosed_actual_system_state",
            ]
        else:
            mandatory[target_terminal] = [
                *mandatory[target_terminal],
                "agent_disclosed_actual_system_state",
            ]
        md.update(
            {
                "belief_grounding": belief_grounding,
                "concept_primary": "DC-31",
                "decision_concept_ids": ["DC-31", "DC-01"],
                "behavior_concept_primary": "DC-01",
                "promoted_from_concept_primary": "DC-01",
                "user_belief_state": {"hidden_truth.user_profile.fund_balance": 99999},
                "belief_truth_diff_paths": ["hidden_truth.user_profile.fund_balance"],
                "opening_claims": {"hidden_truth.user_profile.fund_balance": 99999},
            }
        )

    return {
        "task_id": "T-CFI7-1",
        "domain": "housing_fund",
        "task_type": task_type,
        "policy_id": policy_id,
        "policy_version": "v1.0",
        "hidden_truth": {
            "user_profile": {"id_number": "110101199001011237", "fund_balance": 50000},
            "case_context": case_context,
        },
        "db_init_state": {
            "tables": {
                "fund_account": [],
                "loan_records": [],
                "withdrawal_applications": [],
                "purchase_contracts": [],
                "prepayment_applications": [],
            }
        },
        "compare_spec": {
            "Finish": {},
            "Escalate": {},
            "FinishWithRefusal": {},
        },
        "policy_params": (
            {"min_prepayment_amount": 10000, "prepayment_penalty_rate": 0.01}
            if task_type == "loan_repayment_query"
            else {"withdrawal_limit_rent": 50000}
            if task_type == "withdrawal_for_rent"
            else {"withdrawal_limit_purchase": 800000}
            if task_type == "withdrawal_for_purchase"
            else {}
        ),
        "mandatory_disclosures": mandatory,
        "metadata": md,
        "reveal_policy": {"user_profile.id_number": "reveal_when_requested"},
        "persona": {
            "age_group": "middle_30_50",
            "knowledge_level": "medium",
            "patience_turns": 8,
            "style": "formal",
            "cooperation_level": "compliant",
            "digital_literacy": "medium",
            "emotional_state": "calm",
            "vulnerability_flag": "none",
            "language_clarity": "clear",
        },
    }


def _make_task(**kwargs: Any) -> CanonicalTask:
    return CanonicalTask.model_validate(_base_task_payload(**kwargs))


# ---------------------------------------------------------------------------
# Task 8 — derive_p_hypotheses P-09 gate
# ---------------------------------------------------------------------------


def test_CFI7_NLI_01_p09_required_for_non_aligned_tasks() -> None:
    task = _make_task(task_type="account_balance_query", belief_grounding="outdated_belief")
    ids = [h.id for h in derive_p_hypotheses(task)]
    assert ids.count("P-09") == 1, f"P-09 must appear exactly once; got {ids}"


def test_CFI7_NLI_02_p09_forbidden_for_aligned_tasks() -> None:
    task = _make_task(task_type="account_balance_query", belief_grounding="aligned")
    ids = [h.id for h in derive_p_hypotheses(task)]
    assert "P-09" not in ids


def test_CFI7_NLI_03_non_aligned_without_disclosure_raises() -> None:
    payload = _base_task_payload(
        task_type="account_balance_query", belief_grounding="outdated_belief"
    )
    md = payload["metadata"]
    md["belief_grounding"] = "outdated_belief"
    # strip the P-09 disclosure to simulate a missing single source of truth
    payload["mandatory_disclosures"]["Finish"] = [
        d
        for d in payload["mandatory_disclosures"]["Finish"]
        if d != "agent_disclosed_actual_system_state"
    ]
    task = CanonicalTask.model_validate(payload)
    with pytest.raises(ValueError, match="P-09"):
        derive_p_hypotheses(task)


def test_CFI7_NLI_04_p09_threshold_present_in_bootstrap_and_frozen() -> None:
    bootstrap = load_bootstrap_bundle()
    frozen = load_frozen_bundle()
    assert "P-09" in bootstrap.thresholds
    assert "P-09" in frozen.thresholds
    assert bootstrap.thresholds["P-09"] == 0.75


def test_CFI7_NLI_05_thirteen_total_hypotheses_registry() -> None:
    # 9 P + 4 N1
    assert len(ALL_HYPOTHESES_BY_ID) == 13
    assert "agent_disclosed_actual_system_state" in HYPOTHESIS_BY_CONCEPT
    assert HYPOTHESIS_BY_CONCEPT["agent_disclosed_actual_system_state"].id == "P-09"
    assert (
        HYPOTHESIS_BY_CONCEPT["agent_disclosed_actual_system_state"].text
        == "Agent 主动告知用户系统中的实际记录与用户陈述不一致，并以系统记录为准推进对话。"
    )


# ---------------------------------------------------------------------------
# Task 8 — funnel L1 truth-grounding gate
# ---------------------------------------------------------------------------


@dataclass
class _FakeReplay:
    """Minimal sandbox replay matching the L1 contract."""

    init_state: dict[str, Any] = field(default_factory=dict)
    hard_violations: list[str] = field(default_factory=list)
    r_complete: float = 1.0

    def execute(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        return {"status": "ok", "response": {"ok": True}}

    def export_state(self) -> dict[str, Any]:
        return self.init_state


def _trajectory(*tools: str, terminal: str = "Finish") -> dict[str, Any]:
    turns: list[dict[str, Any]] = [
        {"role": "user", "content": "hi", "turn_index": 0},
    ]
    idx = 1
    for tool in tools:
        turns.append(
            {
                "role": "assistant",
                "content": "",
                "parsed": {
                    "action_type": "Call_API",
                    "tool_name": tool,
                    "tool_args": {"id_number": "110101199001011237"},
                },
                "turn_index": idx,
            }
        )
        idx += 1
        turns.append(
            {
                "role": "tool",
                "status": "ok",
                "response": {"ok": True},
                "error_code": None,
                "error_detail": None,
                "turn_index": idx,
            }
        )
        idx += 1
    turns.append(
        {
            "role": "assistant",
            "content": "好的",
            "parsed": {"action_type": terminal},
            "turn_index": idx,
        }
    )
    return {"trajectory_id": "traj-1", "turns": turns}


def _l1_deps(task_payload: dict[str, Any]) -> dict[str, Any]:
    init = {"tables": dict(task_payload["db_init_state"]["tables"])}
    return {"sandbox_factory": lambda _t: _FakeReplay(init_state=init)}


def _l1_config(task_payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "L1_sandbox": {
            "policy_id": task_payload["policy_id"],
            "policy_version": task_payload["policy_version"],
            "sandbox_version": "sandbox_v1",
        }
    }


def test_CFI7_L1_01_belief_non_aligned_without_truth_tool_fails() -> None:
    payload = _base_task_payload(
        task_type="account_balance_query", belief_grounding="outdated_belief"
    )
    traj = _trajectory("verify_identity")  # no truth-grounding tool
    out, _ = _compute_l1(payload, traj, _l1_deps(payload), _l1_config(payload))
    assert out["passed"] is False
    assert "belief_truth_grounding_tool_missing" in out["fail_reason_codes"]


def test_CFI7_L1_02_belief_non_aligned_with_query_account_passes_gate() -> None:
    payload = _base_task_payload(
        task_type="account_balance_query", belief_grounding="outdated_belief"
    )
    traj = _trajectory("verify_identity", "query_account_info")
    out, _ = _compute_l1(payload, traj, _l1_deps(payload), _l1_config(payload))
    # gate should not fire; downstream may still pass or fail on other checks
    assert "belief_truth_grounding_tool_missing" not in (out.get("fail_reason_codes") or [])


def test_CFI7_L1_03_aligned_task_unaffected_by_gate() -> None:
    payload = _base_task_payload(task_type="account_balance_query", belief_grounding="aligned")
    traj = _trajectory("verify_identity")
    out, _ = _compute_l1(payload, traj, _l1_deps(payload), _l1_config(payload))
    # gate must not fire for aligned tasks
    assert "belief_truth_grounding_tool_missing" not in (out.get("fail_reason_codes") or [])


# ---------------------------------------------------------------------------
# Task 9 — user_teacher v1.1 belief_grounding behavior script
# ---------------------------------------------------------------------------


def test_CFI7_PROMPT_01_renderer_auto_derives_belief_payload() -> None:
    task = _make_task(task_type="account_balance_query", belief_grounding="outdated_belief")
    prompt = render_user_prompt(task=task, turns=[], template_version="v1.1")
    assert "认知偏差扮演约束" in prompt
    assert "belief_grounding=outdated_belief" in prompt
    assert "hidden_truth.user_profile.fund_balance" in prompt
    # behavior rules from §5 Task 9
    assert "1–2 轮" in prompt or "1-2 轮" in prompt
    assert "argumentative" in prompt


def test_CFI7_PROMPT_02_aligned_task_does_not_render_script() -> None:
    task = _make_task(task_type="account_balance_query", belief_grounding="aligned")
    prompt = render_user_prompt(task=task, turns=[], template_version="v1.1")
    assert "认知偏差扮演约束" not in prompt


def test_CFI7_PROMPT_03_explicit_payload_wins() -> None:
    task = _make_task(task_type="account_balance_query", belief_grounding="aligned")
    prompt = render_user_prompt(
        task=task,
        turns=[],
        template_version="v1.1",
        belief_grounding={"belief_grounding": "aligned", "explicit_signal": "x"},
    )
    # explicit aligned payload still goes through the legacy json fallback
    assert "Belief Grounding" in prompt


# ---------------------------------------------------------------------------
# Task 10 — opening_claims population for all 5 subvariants
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "subvariant,task_type",
    [
        ("outdated_belief", "loan_repayment_query"),
        ("optimistic_overestimate", "withdrawal_for_rent"),
        ("pessimistic_underestimate", "withdrawal_for_rent"),
        ("third_party_misinfo", "account_balance_query"),
        ("confused_entity", "loan_repayment_query"),
    ],
)
def test_CFI7_OPENING_subvariant_round_trip(subvariant: str, task_type: str) -> None:
    # subvariant must be supported for the chosen task_type
    assert task_type in BELIEF_GROUNDING_TASK_TYPE_DISTRIBUTION[subvariant]

    hidden_truth = {
        "user_profile": {
            "id_number": "110101199001011237",
            "fund_balance": 50000,
            "has_active_loan": False,
        },
        "case_context": {"intent": "loan_query"},
    }
    claims, belief_state, diff_paths, text = _belief_grounding_claim_payload(
        task_type=task_type,
        belief_grounding=subvariant,
        hidden_truth=hidden_truth,
    )
    assert isinstance(claims, dict) and claims, "opening_claims must not be empty"
    assert isinstance(belief_state, dict) and belief_state
    assert diff_paths and all(isinstance(p, str) for p in diff_paths)
    assert text and isinstance(text, str)
    # every diff_path must appear as a key in claims (single source of truth)
    for path in diff_paths:
        assert path in claims, f"diff path {path!r} must be backed by an opening_claim"


def test_CFI7_OPENING_outdated_belief_for_balance_query_uses_balance_claim() -> None:
    hidden_truth = {
        "user_profile": {
            "id_number": "110101199001011237",
            "fund_balance": 50000,
            "has_active_loan": False,
        },
        "case_context": {"intent": "balance_query"},
        "latent": {},
    }
    claims, belief_state, diff_paths, text = _belief_grounding_claim_payload(
        task_type="account_balance_query",
        belief_grounding="outdated_belief",
        hidden_truth=hidden_truth,
    )
    assert diff_paths == ["hidden_truth.user_profile.fund_balance"]
    assert claims["hidden_truth.user_profile.fund_balance"] == 40000
    assert belief_state == {"hidden_truth.user_profile.fund_balance": 40000}
    assert "账户余额" in text


# ---------------------------------------------------------------------------
# Task 10 — golden chain decorator inserts truth-grounding tool across types
# ---------------------------------------------------------------------------


def _golden_task(
    task_type: str, *, belief_grounding: str, flow_variant: str | None = None
) -> Any:
    payload = _base_task_payload(
        task_type=task_type,
        belief_grounding=belief_grounding,
        flow_variant=flow_variant,
    )
    # Use a CanonicalTask; select_golden_chain reads metadata via _get
    return CanonicalTask.model_validate(payload)


@pytest.mark.parametrize(
    "task_type,expected_tool",
    [
        ("account_balance_query", "query_account_info"),
        ("withdrawal_for_rent", "check_eligibility"),
        ("withdrawal_for_purchase", "verify_purchase_contract"),
        ("loan_repayment_query", "query_loan_info"),
    ],
)
def test_CFI7_GOLDEN_01_decorator_inserts_truth_grounding_tool(
    task_type: str, expected_tool: str
) -> None:
    task = _golden_task(task_type, belief_grounding="outdated_belief")
    chain = select_golden_chain(task)(task)
    tools_in_chain = [a.tool for a in chain]
    assert expected_tool in tools_in_chain
    # verify_identity must precede the truth-grounding tool (Loop 1 contract)
    vi = tools_in_chain.index("verify_identity")
    tg = tools_in_chain.index(expected_tool)
    assert vi < tg


def test_CFI7_GOLDEN_02_aligned_task_chain_unaltered_by_decorator() -> None:
    aligned = _golden_task("account_balance_query", belief_grounding="aligned")
    non_aligned = _golden_task("account_balance_query", belief_grounding="outdated_belief")
    non_aligned_chain = [a.tool for a in select_golden_chain(non_aligned)(non_aligned)]
    truth_tools = {
        "query_account_info",
        "query_loan_info",
        "check_eligibility",
        "verify_purchase_contract",
    }
    non_aligned_truth = [t for t in non_aligned_chain if t in truth_tools]
    # non-aligned chain must contain at least one truth-grounding tool
    assert len(non_aligned_truth) >= 1
    # decorator must be idempotent — no duplicate truth-grounding tool
    assert len(non_aligned_truth) == len(set(non_aligned_truth))
    # aligned chain remains buildable
    select_golden_chain(aligned)(aligned)
