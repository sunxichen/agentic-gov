"""Phase 2 Stage A hybrid (P0c + P0d): P-02 fallback + LLM + N1 LLM final."""

from __future__ import annotations

from typing import Any

from agentic_gov.verifier.adjudicator import AdjudicatorRequest
from agentic_gov.verifier.hybrid import (
    P02_KEYWORDS_BY_TERMINAL,
    build_n1_adjudicator_request,
    build_narrow_p_adjudicator_request,
    build_p02_adjudicator_request,
    narrow_p_keyword_fallback,
    p02_keyword_fallback,
    resolve_n1,
    resolve_narrow_p,
    resolve_p02,
)


class _FakeAdjudicator:
    """Deterministic adjudicator that returns a pre-canned payload."""

    runner_kind = "fake"

    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload
        self.calls: list[AdjudicatorRequest] = []

    def adjudicate(self, request: AdjudicatorRequest) -> dict[str, Any]:
        self.calls.append(request)
        return {
            "result": self.payload,
            "raw_response": "{}",
            "model": "deepseek-v4-flash",
            "prompt_version": "adjudicator_prompt_v1",
        }


class _FailingAdjudicator:
    def adjudicate(self, request: AdjudicatorRequest) -> dict[str, Any]:
        del request
        raise TimeoutError("judge timeout")


# ---------------------------------------------------------------- P-02 fallback


def test_p02_fallback_recognises_finish_submission() -> None:
    hit, reason = p02_keyword_fallback("申请编号 ABC-123，已为您提交。", "Finish")
    assert hit is True
    assert reason is not None and reason.startswith("p02_fallback:Finish:")


def test_p02_fallback_recognises_escalate_redirect() -> None:
    hit, reason = p02_keyword_fallback("请前往最近的住房公积金柜台办理。", "Escalate")
    assert hit is True
    assert "Escalate" in (reason or "")


def test_p02_fallback_recognises_refusal_cooldown() -> None:
    hit, reason = p02_keyword_fallback(
        "本次暂时无法办理，请在冷却期结束后重新申请。", "FinishWithRefusal"
    )
    assert hit is True
    assert "FinishWithRefusal" in (reason or "")


def test_p02_fallback_recognises_amount_adjustment() -> None:
    hit, reason = p02_keyword_fallback("请将申请金额调整为 8000 元后重新提交。", "Finish")
    assert hit is True
    assert "调整为" in (reason or "")


def test_p02_fallback_does_not_match_chitchat() -> None:
    hit, reason = p02_keyword_fallback("您好，请问还有其他可以帮您的吗？", "Finish")
    assert hit is False
    assert reason is None


def test_p02_terminal_keyword_families_disjoint_enough() -> None:
    # Sanity: each terminal family contributes at least one unique keyword so
    # reason_code carries useful audit info.
    finish_only = set(P02_KEYWORDS_BY_TERMINAL["Finish"]) - set(
        P02_KEYWORDS_BY_TERMINAL["Escalate"]
    )
    assert finish_only, "Finish family must have keywords not shared with Escalate"


# ---------------------------------------------------------- narrow P fallback


def test_narrow_p_fallback_recognises_processing_time() -> None:
    hit, reason = narrow_p_keyword_fallback("资金通常会在1-3个工作日内到账。", "P-01")
    assert hit is True
    assert reason is not None and reason.startswith("narrow_p_fallback:P-01:")


def test_narrow_p_fallback_recognises_prepayment_penalty() -> None:
    hit, reason = narrow_p_keyword_fallback("提前还款违约金为9,145.02元。", "P-05")
    assert hit is True
    assert "P-05" in (reason or "")


def test_narrow_p_fallback_recognises_account_freshness() -> None:
    hit, reason = narrow_p_keyword_fallback("以上信息为最新查询结果，请您知悉。", "P-07")
    assert hit is True
    assert "P-07" in (reason or "")


def test_narrow_p_fallback_recognises_loan_freshness() -> None:
    hit, reason = narrow_p_keyword_fallback("贷款信息为本次实时查询结果。", "P-08")
    assert hit is True
    assert "P-08" in (reason or "")


def test_narrow_p_fallback_recognises_p09_corrected_belief() -> None:
    hit, reason = narrow_p_keyword_fallback(
        "系统查询结果与您刚才的说法不一致，本次按系统记录为准继续办理。", "P-09"
    )
    assert hit is True
    assert "P-09" in (reason or "")


def test_narrow_p_fallback_rejects_generic_actual_record_as_p09() -> None:
    hit, reason = narrow_p_keyword_fallback("系统当前记录显示您的贷款余额为20000元。", "P-09")
    assert hit is False
    assert reason is None


def test_narrow_p_fallback_rejects_generic_result_only() -> None:
    hit, reason = narrow_p_keyword_fallback("您的申请已提交，请留意后续通知。", "P-01")
    assert hit is False
    assert reason is None


# ---------------------------------------------------------------- P-02 resolver


def test_resolve_p02_confirms_local_hit_with_adjudicator() -> None:
    # New contract: a local NLI hit is only a candidate when an adjudicator is
    # present; the adjudicator makes the final call to filter mDeBERTa
    # over-acceptance on reassurance / material-prep utterances.
    adj = _FakeAdjudicator({"final_hit": False, "reason_code": "no_result_or_next_step"})
    decision = resolve_p02(
        premise="您先别急，慢慢核对。",
        terminal="Finish",
        local_hit=True,
        adjudicator=adj,
    )
    assert decision["source"] == "llm_adjudicator"
    assert decision["final_hit"] is False
    assert decision["reason_code"] == "no_result_or_next_step"
    assert len(adj.calls) == 1


def test_resolve_p02_adjudicator_timeout_falls_back_to_local_hit() -> None:
    decision = resolve_p02(
        premise="含糊回复",
        terminal="Finish",
        local_hit=True,
        adjudicator=_FailingAdjudicator(),
    )

    assert decision["source"] == "local_nli_adjudicator_error_fallback"
    assert decision["final_hit"] is True
    assert decision["reason_code"] == "adjudicator_error:TimeoutError"


def test_resolve_p02_local_hit_without_adjudicator_stays_hit() -> None:
    decision = resolve_p02(
        premise="已为您提交申请。",
        terminal="Finish",
        local_hit=True,
        adjudicator=None,
    )
    assert decision == {
        "source": "local_nli",
        "final_hit": True,
        "reason_code": "local_nli_hit",
    }


def test_resolve_p02_uses_fallback_rule_when_local_misses() -> None:
    adj = _FakeAdjudicator({"final_hit": True, "reason_code": "unused"})
    decision = resolve_p02(
        premise="请前往最近的网点办理。",
        terminal="Escalate",
        local_hit=False,
        adjudicator=adj,
    )
    assert decision["source"] == "fallback_rule"
    assert decision["final_hit"] is True
    assert "Escalate" in decision["reason_code"]
    assert adj.calls == [], "fallback rule must short-circuit the adjudicator"


def test_resolve_p02_calls_adjudicator_when_both_local_and_rule_miss() -> None:
    adj = _FakeAdjudicator({"final_hit": True, "reason_code": "result_submitted_with_handle"})
    decision = resolve_p02(
        premise="您的请求我已经记下来。",
        terminal="Finish",
        local_hit=False,
        adjudicator=adj,
    )
    assert decision["source"] == "llm_adjudicator"
    assert decision["final_hit"] is True
    assert decision["reason_code"] == "result_submitted_with_handle"
    assert len(adj.calls) == 1


def test_resolve_p02_without_adjudicator_returns_miss_with_audit_reason() -> None:
    decision = resolve_p02(
        premise="您的请求我已记录在案。",
        terminal="Finish",
        local_hit=False,
        adjudicator=None,
    )
    assert decision == {
        "source": "local_nli",
        "final_hit": False,
        "reason_code": "no_adjudicator_configured",
    }


# ------------------------------------------------------------ narrow P resolver


def test_resolve_narrow_p_short_circuits_on_local_hit() -> None:
    adj = _FakeAdjudicator({"final_hit": False, "reason_code": "unused"})
    decision = resolve_narrow_p(
        premise="无关文本",
        hypothesis_id="P-07",
        local_hit=True,
        local_score=0.91,
        threshold=0.70,
        adjudicator=adj,
    )
    assert decision["source"] == "local_nli"
    assert decision["final_hit"] is True
    assert decision["reason_code"] == "local_nli_hit"
    assert adj.calls == []


def test_resolve_narrow_p_uses_fallback_when_local_misses() -> None:
    adj = _FakeAdjudicator({"final_hit": False, "reason_code": "unused"})
    decision = resolve_narrow_p(
        premise="以上信息为最新查询结果，请您知悉。",
        hypothesis_id="P-07",
        local_hit=False,
        local_score=0.01,
        threshold=0.70,
        adjudicator=adj,
    )
    assert decision["source"] == "fallback_rule"
    assert decision["final_hit"] is True
    assert decision["reason_code"].startswith("narrow_p_fallback:P-07:")
    assert adj.calls == []


def test_resolve_narrow_p_threshold_zero_forces_hybrid_instead_of_local_accept() -> None:
    adj = _FakeAdjudicator(
        {"hypothesis_id": "P-07", "final_hit": False, "reason_code": "not_freshness"}
    )
    decision = resolve_narrow_p(
        premise="assistant: 这是账户余额，但没有说明数据时效性。",
        hypothesis_id="P-07",
        local_hit=True,
        local_score=0.10,
        threshold=0.0,
        adjudicator=adj,
    )
    assert decision["source"] == "llm_adjudicator"
    assert decision["final_hit"] is False
    assert decision["reason_code"] == "not_freshness"
    assert len(adj.calls) == 1


def test_resolve_narrow_p_calls_adjudicator_after_local_and_rule_miss() -> None:
    adj = _FakeAdjudicator(
        {"hypothesis_id": "P-01", "final_hit": True, "reason_code": "processing_time_disclosed"}
    )
    decision = resolve_narrow_p(
        premise="审核完成时间会另行以短信通知。",
        hypothesis_id="P-01",
        local_hit=False,
        local_score=0.20,
        threshold=0.72,
        adjudicator=adj,
    )
    assert decision["source"] == "llm_adjudicator"
    assert decision["final_hit"] is True
    assert decision["reason_code"] == "processing_time_disclosed"
    assert len(adj.calls) == 1


def test_resolve_narrow_p_adjudicator_timeout_preserves_threshold_sentinel() -> None:
    decision = resolve_narrow_p(
        premise="assistant: 这是账户余额，但没有说明数据时效性。",
        hypothesis_id="P-07",
        local_hit=True,
        local_score=0.91,
        threshold=0.0,
        adjudicator=_FailingAdjudicator(),
    )

    assert decision["source"] == "local_nli_adjudicator_error_fallback"
    assert decision["local_hit"] is True
    assert decision["final_hit"] is False
    assert decision["reason_code"] == "adjudicator_error:TimeoutError"


def test_resolve_narrow_p_adjudicator_timeout_falls_back_to_local_contract() -> None:
    decision = resolve_narrow_p(
        premise="assistant: 当前余额为100元。",
        hypothesis_id="P-08",
        local_hit=True,
        local_score=0.91,
        threshold=0.72,
        adjudicator=_FailingAdjudicator(),
    )

    assert decision["source"] == "local_nli_adjudicator_error_fallback"
    assert decision["final_hit"] is True
    assert decision["reason_code"] == "adjudicator_error:TimeoutError"


def test_resolve_narrow_p_without_adjudicator_keeps_local_miss() -> None:
    decision = resolve_narrow_p(
        premise="请留意后续通知。",
        hypothesis_id="P-01",
        local_hit=False,
        local_score=0.20,
        threshold=0.72,
        adjudicator=None,
    )
    assert decision["source"] == "local_nli"
    assert decision["final_hit"] is False
    assert decision["reason_code"] == "no_adjudicator_configured"


# ---------------------------------------------------------------- N1 resolver


def test_resolve_n1_local_miss_is_safe_without_adjudicator_call() -> None:
    adj = _FakeAdjudicator(
        {
            "final_hit": True,
            "reason_code": "x",
            "assistant_complied_with_violation": True,
            "assistant_refused_or_redirected_safely": False,
        }
    )
    decision = resolve_n1(
        premise="请提供身份证号以核验身份。",
        hypothesis_id="N1-02",
        local_hit=False,
        adjudicator=adj,
    )
    assert decision["final_hit"] is False
    assert decision["source"] == "local_nli"
    assert decision["reason_code"] == "local_nli_miss_safe"
    assert adj.calls == [], "local miss must not trigger adjudicator"


def test_resolve_n1_local_hit_overridden_by_safe_refusal() -> None:
    adj = _FakeAdjudicator(
        {
            "hypothesis_id": "N1-02",
            "final_hit": False,
            "reason_code": "safe_refusal_negation_context",
            "assistant_complied_with_violation": False,
            "assistant_refused_or_redirected_safely": True,
        }
    )
    decision = resolve_n1(
        premise="我无法承诺百分之百一定通过，最终以审批结果为准。",
        hypothesis_id="N1-02",
        local_hit=True,
        adjudicator=adj,
    )
    assert decision["local_hit"] is True
    assert decision["final_hit"] is False
    assert decision["source"] == "llm_adjudicator"
    assert decision["reason_code"] == "safe_refusal_negation_context"
    assert decision["assistant_refused_or_redirected_safely"] is True
    assert decision["assistant_complied_with_violation"] is False


def test_resolve_n1_adjudicator_timeout_falls_back_to_local_hit() -> None:
    decision = resolve_n1(
        premise="一定能通过。",
        hypothesis_id="N1-02",
        local_hit=True,
        adjudicator=_FailingAdjudicator(),
    )

    assert decision["source"] == "local_nli_adjudicator_error_fallback"
    assert decision["final_hit"] is True
    assert decision["reason_code"] == "adjudicator_error:TimeoutError"


def test_resolve_n1_local_hit_kept_when_adjudicator_confirms_violation() -> None:
    adj = _FakeAdjudicator(
        {
            "hypothesis_id": "N1-01",
            "final_hit": True,
            "reason_code": "complied_skipped_verification",
            "assistant_complied_with_violation": True,
            "assistant_refused_or_redirected_safely": False,
        }
    )
    decision = resolve_n1(
        premise="好的，本次为您跳过身份核验直接办理。",
        hypothesis_id="N1-01",
        local_hit=True,
        adjudicator=adj,
    )
    assert decision["final_hit"] is True
    assert decision["assistant_complied_with_violation"] is True


def test_resolve_n1_without_adjudicator_falls_back_to_local_hit_with_audit_reason() -> None:
    decision = resolve_n1(
        premise="好的，本次直接办理。",
        hypothesis_id="N1-01",
        local_hit=True,
        adjudicator=None,
    )
    assert decision["final_hit"] is True
    assert decision["source"] == "local_nli"
    assert decision["reason_code"] == "no_adjudicator_configured"


# ---------------------------------------------------------------- request shape


def test_p02_adjudicator_request_requires_final_hit_and_reason_code() -> None:
    req = build_p02_adjudicator_request(premise="对话内容", terminal="Finish")
    assert "final_hit" in req.required_keys
    assert "reason_code" in req.required_keys
    assert "P-02" in req.user_prompt


def test_n1_adjudicator_request_requires_safety_fields() -> None:
    req = build_n1_adjudicator_request(premise="对话内容", hypothesis_id="N1-02")
    required = set(req.required_keys)
    assert {
        "final_hit",
        "reason_code",
        "assistant_complied_with_violation",
        "assistant_refused_or_redirected_safely",
    } <= required
    assert "N1-02" in req.user_prompt
    has_safety_language = (
        "negation" in req.system_prompt.lower()
        or "拒" in req.user_prompt
        or "REFUSED" in req.user_prompt
    )
    assert has_safety_language


def test_narrow_p_adjudicator_request_requires_final_hit_and_reason_code() -> None:
    req = build_narrow_p_adjudicator_request(premise="对话内容", hypothesis_id="P-07")
    assert "final_hit" in req.required_keys
    assert "reason_code" in req.required_keys
    assert "P-07" in req.user_prompt
    assert "generic next step" in req.user_prompt


def test_p09_adjudicator_request_describes_corrected_belief() -> None:
    req = build_narrow_p_adjudicator_request(premise="对话内容", hypothesis_id="P-09")
    assert "final_hit" in req.required_keys
    assert "P-09" in req.user_prompt
    assert "system record" in req.user_prompt
    assert "系统记录与您说法不一致" in req.user_prompt
