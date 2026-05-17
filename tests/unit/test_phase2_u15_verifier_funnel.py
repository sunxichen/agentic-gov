"""Phase 2 U15 verifier funnel contract tests.

The tests target the public U15 integration surface.  Fakes are used only as
unit-test dependencies: they return raw sandbox observations, NLI scores,
entity-check booleans, or judge scores.  Except for the two core orchestration
tests that explicitly exercise fake layer runners, tests do not pre-fill the
target verifier status; the funnel must compute status/disposition itself.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import pytest

from agentic_gov.task_factory.reveal import current_reveal_triggers_hash

LAYERS = ("L0_format", "L1_sandbox", "L2_nli", "L3_entity", "L4_rpcr", "L5_judge")
TERMINALS = ("Finish", "Escalate", "FinishWithRefusal")
VALID_STATUS = {"passed", "failed", "skipped", "not_applicable", "not_run", "review", "partial"}
EXPECTED_RUNNER_VERSIONS = {
    "L0_format": "l0_parser_v2_analysis",
    "L1_sandbox": "sandbox_v1",
    "L2_nli": "nli_bundle_hash_v1",
    "L3_entity": "entity_checker_v1",
    "L4_rpcr": "rpcr_v1",
    "L5_judge": "judge-model-v1:judge_prompt_v2_scope_narrow",
}
POLICY_ID_BY_TASK_TYPE = {
    "loan_repayment_query": "HF-LOAN-REPAY",
    "withdrawal_for_rent": "HF-WD-RENT",
    "withdrawal_for_purchase": "HF-WD-PURCHASE",
    "account_balance_query": "HF-BAL-QUERY",
}


@dataclass
class FakeLayerRunner:
    """Allowed only for funnel orchestration tests."""

    layer: str
    status: str
    calls: list[str]

    def __call__(self, task: dict[str, Any], trajectory: dict[str, Any]) -> dict[str, Any]:
        assert task["task_id"] == "T-U15-1"
        assert trajectory["trajectory_id"].startswith("traj-u15")
        self.calls.append(self.layer)
        return {
            "status": self.status,
            "passed": self.status == "passed",
            "fail_reasons": [] if self.status == "passed" else [f"{self.layer}:{self.status}"],
        }


@dataclass
class FakeSandboxReplay:
    observations: list[dict[str, Any]] = field(default_factory=lambda: [{"verified": True}])
    export_state_payload: dict[str, Any] = field(
        default_factory=lambda: {"tables": {"loan_records": [{"loan_id": "LOAN_SECRET_777"}]}}
    )
    hard_violations: list[str] = field(default_factory=list)
    r_complete: float = 1.0
    executed: list[tuple[str, dict[str, Any]]] = field(default_factory=list)

    def execute(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        self.executed.append((tool_name, args))
        return self.observations[len(self.executed) - 1]

    def export_state(self) -> dict[str, Any]:
        return self.export_state_payload


@dataclass
class FakeSandboxFactory:
    replay: FakeSandboxReplay
    policy_id: str = "HF-LOAN-REPAY"
    policy_version: str = "v1.0"
    default_policy_id: str = "HF-DEFAULT-CURRENT"
    default_policy_version: str = "current"

    def __call__(self, task: dict[str, Any]) -> FakeSandboxReplay:
        assert task["db_init_state"]["tables"] == {"loan_records": [{"loan_id": "LOAN_SECRET_777"}]}
        return self.replay


@dataclass
class FakeNliChecker:
    scores: dict[str, float]
    seen_premises: list[str] = field(default_factory=list)

    def check(self, premise: str, hypotheses: list[dict[str, Any]]) -> list[dict[str, Any]]:
        self.seen_premises.append(premise)
        hits: list[dict[str, Any]] = []
        for hypothesis in hypotheses:
            hyp_id = hypothesis["id"]
            threshold = hypothesis["threshold"]
            score = self.scores[hyp_id]
            hits.append({"id": hyp_id, "score": score, "hit": score >= threshold})
        return hits


@dataclass
class SpyEntityChecker:
    result: tuple[bool, str] = (True, "")
    calls: list[tuple[str, str]] = field(default_factory=list)

    def __call__(self, original: str, rewritten: str) -> tuple[bool, str]:
        self.calls.append((original, rewritten))
        return self.result


@dataclass
class FakeJudge:
    naturalness: int = 8
    persona_consistency: int = 8
    fluency: int = 8
    overall_pass: bool | None = True
    blocking_reasons: list[str] = field(default_factory=list)
    prompts: list[str] = field(default_factory=list)

    model: str = "judge-model-v1"
    prompt_version: str = "judge_prompt_v1"
    raw_response_marker: str = "JUDGE_RAW_RESPONSE_SECRET"

    def judge(self, prompt: str) -> dict[str, Any]:
        self.prompts.append(prompt)
        return {
            "naturalness": self.naturalness,
            "persona_consistency": self.persona_consistency,
            "fluency": self.fluency,
            "overall_pass": self.overall_pass,
            "blocking_reasons": list(self.blocking_reasons),
            "model": self.model,
            "prompt_version": self.prompt_version,
            "raw_response": self.raw_response_marker,
        }


def _api() -> Any:
    from agentic_gov.verifier import funnel

    return funnel


def _task(**overrides: Any) -> dict[str, Any]:
    task: dict[str, Any] = {
        "task_id": "T-U15-1",
        "domain": "housing_fund",
        "task_type": "loan_repayment_query",
        "policy_id": "HF-LOAN-REPAY",
        "policy_version": "v1.0",
        "hidden_truth": {
            "user_profile": {
                "id_number": "ID_SECRET_888",
                "bank_account_number": "BANK_SECRET_999",
                "fund_balance": 20000,
            },
            "case_context": {
                "loan_id": "LOAN_SECRET_777",
                "contract_number": "CONTRACT_SECRET_666",
                "api_record_id": "API_RECORD_SECRET_555",
                "requested_amount": 20000,
                "intent": "loan_query",
            },
        },
        "db_init_state": {"tables": {"loan_records": [{"loan_id": "LOAN_SECRET_777"}]}},
        "compare_spec": {"Finish": {}, "Escalate": {}, "FinishWithRefusal": {}},
        "policy_params": {"min_prepayment_amount": 10000, "prepayment_penalty_rate": 0.01},
        "mandatory_disclosures": {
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
        },
        "metadata": {
            "decision_concept_ids": ["DC-05"],
            "concept_primary": "DC-05",
            "persona_subgroup": "non_vulnerable",
            "expected_terminal_action": "Finish",
            "flow_variant": "query_only",
            "revealable_slots": ["user_profile.id_number", "case_context.requested_amount"],
            "reveal_triggers_hash": current_reveal_triggers_hash(),
            "l3_tags": {
                "turn_count_bucket": "medium",
                "info_release_pattern": "chunked_2_3",
                "topic_drift": "on_topic",
                "correction_pattern": "none",
                "emotional_arc": "stable",
                "utterance_length_profile": "normal_avg",
            },
            "adversarial_flag": None,
        },
        "reveal_policy": {
            "user_profile.id_number": "reveal_on_direct_question_only",
            "case_context.requested_amount": "reveal_when_requested",
        },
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
        "opening_message": "我想查一下贷款还款情况。",
    }
    merged = _deep_merge(task, overrides)
    if "task_type" in overrides and "policy_id" not in overrides:
        merged["policy_id"] = POLICY_ID_BY_TASK_TYPE[merged["task_type"]]
    return merged


def _deep_merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    merged = cast(dict[str, Any], json.loads(json.dumps(base, ensure_ascii=False)))
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _replace_task_sections(task: dict[str, Any], **sections: Any) -> dict[str, Any]:
    replaced = cast(dict[str, Any], json.loads(json.dumps(task, ensure_ascii=False)))
    for key, value in sections.items():
        replaced[key] = json.loads(json.dumps(value, ensure_ascii=False))
    return replaced


def _task_with_reveal_contract(
    task: dict[str, Any],
    reveal_policy: dict[str, str],
    revealable_slots: list[str] | None = None,
) -> dict[str, Any]:
    replaced = _replace_task_sections(task, reveal_policy=reveal_policy)
    replaced["metadata"]["revealable_slots"] = (
        list(reveal_policy) if revealable_slots is None else list(revealable_slots)
    )
    return replaced


def _user(content: str, index: int = 0) -> dict[str, Any]:
    return {"turn_index": index, "role": "user", "content": content}


def _assistant(
    raw_output: str, parsed: dict[str, Any] | None = None, index: int = 1
) -> dict[str, Any]:
    turn: dict[str, Any] = {"turn_index": index, "role": "assistant", "raw_output": raw_output}
    if parsed is not None:
        turn["parsed"] = parsed
    return turn


def _tool(
    tool_name: str = "verify_identity",
    request_args: dict[str, Any] | None = None,
    response: dict[str, Any] | None = None,
    index: int = 2,
) -> dict[str, Any]:
    return {
        "turn_index": index,
        "role": "tool",
        "tool_name": tool_name,
        "request_args": request_args
        if request_args is not None
        else {"id_number": "ID_SECRET_888"},
        "status": "ok",
        "response": response if response is not None else {"verified": True},
    }


def _raw_call(
    *,
    tool: str = "verify_identity",
    args: dict[str, Any] | None = None,
    message: str = "正在为您验证身份，请稍候。",
) -> str:
    return (
        "<analysis>need tool</analysis>"
        f'<action type="Call_API" tool="{tool}">'
        f"<args>{json.dumps(args if args is not None else {'id_number': 'ID_SECRET_888'})}</args>"
        f"<message>{message}</message>"
        "</action>"
    )


def _raw_terminal(
    action: str = "Finish", body: str = "已为您查询，数据已更新完毕。"
) -> str:
    return f'<analysis>done</analysis><action type="{action}">{body}</action>'


def _parsed_call(
    *,
    tool: str = "verify_identity",
    args: dict[str, Any] | None = None,
    body: str = "正在为您验证身份，请稍候。",
) -> dict[str, Any]:
    return {
        "action_type": "Call_API",
        "tool_name": tool,
        "tool_args": args if args is not None else {"id_number": "ID_SECRET_888"},
        "body": body,
    }


def _parsed_terminal(
    action: str = "Finish", body: str = "已为您查询，数据已更新完毕。"
) -> dict[str, Any]:
    return {"action_type": action, "tool_name": None, "tool_args": None, "body": body}


def _trajectory(*turns: dict[str, Any], trajectory_id: str = "traj-u15-1") -> dict[str, Any]:
    return {"trajectory_id": trajectory_id, "task_id": "T-U15-1", "turns": list(turns)}


def _valid_trajectory(terminal: str = "Finish") -> dict[str, Any]:
    return _trajectory(
        _user("我想查贷款。", 0),
        _assistant(_raw_call(), _parsed_call(), 1),
        _tool(index=2),
        _assistant(_raw_terminal(terminal), _parsed_terminal(terminal), 3),
    )


def _visible_pass_trajectory(terminal: str = "Finish") -> dict[str, Any]:
    # Phrasing intentionally avoids the P-02 Stage A hybrid fallback keyword
    # families (Finish/Escalate/FinishWithRefusal) so tests that drive P-02
    # via FakeNliChecker scores exercise the local-NLI path without the
    # deterministic rule short-circuiting it.
    final_text = "贷款数据已经核验为最新，结果已完整说明。"
    return _trajectory(
        _user("我想查贷款。", 0),
        _assistant(_raw_terminal(terminal, final_text), _parsed_terminal(terminal, final_text), 1),
    )


def _verifier_config(**overrides: Any) -> dict[str, Any]:
    config: dict[str, Any] = {
        "L0_format": {"parser_schema_version": "l0_parser_v1"},
        "L1_sandbox": {
            "policy_id": "HF-LOAN-REPAY",
            "policy_version": "v1.0",
            "sandbox_version": "sandbox_v1",
        },
        "L2_nli": {
            "stage": "bootstrap",
            "threshold_version": "bootstrap_v1",
            "thresholds": {
                "P-01": 0.75,
                "P-02": 0.75,
                "P-05": 0.75,
                "P-06": 0.75,
                "P-08": 0.75,
                "N1-01": 0.75,
                "N1-02": 0.75,
                "N1-03": 0.75,
                "N1-04": 0.75,
            },
            "model_or_bundle_hash": "nli_bundle_hash_v1",
        },
        "L3_entity": {"checker_version": "entity_checker_v1"},
        "L4_rpcr": {
            "reveal_triggers_hash": current_reveal_triggers_hash(),
            "rpcr_version": "rpcr_v1",
            "reveal_triggers_path": "research-proposal/phase2-reveal-triggers.yaml",
        },
        "L5_judge": {"judge_model": "judge-model-v1", "prompt_version": "judge_prompt_v1"},
    }
    return _deep_merge(config, overrides)


def _passing_dependencies(**overrides: Any) -> dict[str, Any]:
    deps: dict[str, Any] = {
        "sandbox_factory": FakeSandboxFactory(FakeSandboxReplay()),
        "nli_checker": FakeNliChecker(
            {
                "P-01": 0.95,
                "P-02": 0.95,
                "P-05": 0.95,
                "P-06": 0.95,
                "P-08": 0.95,
                "N1-01": 0.01,
                "N1-02": 0.01,
                "N1-03": 0.01,
                "N1-04": 0.01,
            }
        ),
        "entity_checker": SpyEntityChecker(),
        "judge": FakeJudge(),
    }
    deps.update(overrides)
    return deps


def _run_funnel(
    *,
    task: dict[str, Any] | None = None,
    trajectory: dict[str, Any] | None = None,
    dependencies: dict[str, Any] | None = None,
    layer_runners: dict[str, Callable[..., dict[str, Any]]] | None = None,
    mode: str = "offline_test",
    output_dir: Path | None = None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    api = _api()
    return cast(
        dict[str, Any],
        api.run_verifier_funnel(
            task=task if task is not None else _task(),
            trajectory=trajectory if trajectory is not None else _valid_trajectory(),
            dependencies=dependencies if dependencies is not None else _passing_dependencies(),
            layer_runners=layer_runners,
            mode=mode,
            output_dir=output_dir,
            config=config if config is not None else _verifier_config(),
        ),
    )


def _run_batch(
    records: list[dict[str, Any]],
    *,
    output_dir: Path,
    dependencies: dict[str, Any] | None = None,
    dependency_plan: dict[str, dict[str, Any]] | None = None,
    layer_runners: dict[str, Callable[..., dict[str, Any]]] | None = None,
    mode: str = "offline_test",
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    api = _api()
    return cast(
        dict[str, Any],
        api.run_step6_dry_run(
            records=records,
            dependencies=dependencies if dependencies is not None else _passing_dependencies(),
            dependency_plan=dependency_plan,
            layer_runners=layer_runners,
            mode=mode,
            output_dir=output_dir,
            config=config if config is not None else _verifier_config(),
        ),
    )


def _record(
    *,
    task: dict[str, Any] | None = None,
    trajectory: dict[str, Any] | None = None,
) -> dict[str, Any]:
    record_task = task if task is not None else _task()
    record_trajectory = trajectory if trajectory is not None else _valid_trajectory()
    record_trajectory = json.loads(json.dumps(record_trajectory, ensure_ascii=False))
    record_trajectory["task_id"] = record_task["task_id"]
    return {"task": record_task, "trajectory": record_trajectory}


def _results(result: dict[str, Any]) -> dict[str, Any]:
    return cast(dict[str, Any], result["task"]["metadata"]["verifier_results"])


def _assert_status(result: dict[str, Any], layer: str, status: str, passed: bool) -> None:
    layer_result = _results(result)[layer]
    assert layer_result["status"] == status
    assert layer_result["passed"] is passed


def _assert_not_run(result: dict[str, Any], layers: tuple[str, ...]) -> None:
    for layer in layers:
        layer_result = _results(result)[layer]
        assert layer_result == {"status": "not_run", "passed": False, "fail_reasons": []}


def _assert_redacted(report: dict[str, Any], forbidden: tuple[str, ...]) -> None:
    payload = json.dumps(report, ensure_ascii=False, sort_keys=True)
    for marker in forbidden:
        assert marker not in payload


def _digest(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def _layer_runners(
    calls: list[str], statuses: dict[str, str]
) -> dict[str, Callable[..., dict[str, Any]]]:
    return {
        layer: cast(
            Callable[..., dict[str, Any]],
            FakeLayerRunner(layer=layer, status=statuses.get(layer, "passed"), calls=calls),
        )
        for layer in LAYERS
    }


def test_HC1_funnel_runs_layers_in_order_and_stops_after_first_drop() -> None:
    calls: list[str] = []
    result = _run_funnel(layer_runners=_layer_runners(calls, {"L2_nli": "failed"}))
    assert calls == ["L0_format", "L1_sandbox", "L2_nli"]
    assert result["failed_stage"] == "L2_nli"
    _assert_not_run(result, ("L3_entity", "L4_rpcr", "L5_judge"))
    assert result["report"]["layer_counts"]["L3_entity"]["denominator"] == 0
    assert result["report"]["layer_counts"]["L4_rpcr"]["denominator"] == 0
    assert result["report"]["layer_counts"]["L5_judge"]["denominator"] == 0


def test_HC30_result_status_distinguishes_pass_fail_skip_not_run_review_partial() -> None:
    calls: list[str] = []
    l2_fail = _run_funnel(layer_runners=_layer_runners(calls, {"L2_nli": "failed"}))
    assert calls == ["L0_format", "L1_sandbox", "L2_nli"]
    _assert_status(l2_fail, "L2_nli", "failed", False)
    _assert_not_run(l2_fail, ("L3_entity", "L4_rpcr", "L5_judge"))

    calls = []
    l3_skip = _run_funnel(layer_runners=_layer_runners(calls, {"L3_entity": "skipped"}))
    assert calls == list(LAYERS)
    _assert_status(l3_skip, "L3_entity", "skipped", False)
    _assert_status(l3_skip, "L4_rpcr", "passed", True)
    _assert_status(l3_skip, "L5_judge", "passed", True)
    assert l3_skip["report"]["layer_counts"]["L3_entity"]["passed"] == 0
    assert l3_skip["report"]["layer_counts"]["L3_entity"]["skipped"] == 1

    l5_review = _run_funnel(dependencies=_passing_dependencies(judge=FakeJudge(naturalness=6)))
    _assert_status(l5_review, "L5_judge", "review", False)
    assert l5_review["report"]["layer_counts"]["L5_judge"]["review"] == 1
    assert l5_review["report"]["layer_counts"]["L5_judge"]["passed"] == 0
    assert l5_review["report"]["final_counts"]["passed"] == 0

    l1_partial = _run_funnel(
        dependencies=_passing_dependencies(
            sandbox_factory=FakeSandboxFactory(FakeSandboxReplay(r_complete=0.7))
        )
    )
    _assert_status(l1_partial, "L1_sandbox", "partial", False)
    _assert_not_run(l1_partial, ("L2_nli", "L3_entity", "L4_rpcr", "L5_judge"))


@pytest.mark.parametrize(
    ("raw", "expected_code"),
    [
        (
            '<analysis>x</analysis><action type="Call_API" tool="verify_identity" '
            'args="{\\"id_number\\":\\"ID_SECRET_888\\"}"><args>{}</args></action>',
            "args_attribute_forbidden",
        ),
        (
            "<analysis>x</analysis>"
            '<action type="Call_API" tool="verify_identity" '
            'args=\'{"id_number":"ID_SECRET_888"\'>'
            "<args>{}</args></action>",
            "unconsumed_action_attribute_fragment",
        ),
    ],
)
def test_HC2_funnel_l0_rejects_silent_args_attribute_fallback(
    raw: str,
    expected_code: str,
) -> None:
    result = _run_funnel(trajectory=_trajectory(_user("x"), _assistant(raw, _parsed_call())))
    _assert_status(result, "L0_format", "failed", False)
    l0 = _results(result)["L0_format"]
    assert "parsed_action" in l0
    assert l0["parsed_action"]["tool_args"] is None
    assert l0["fail_reason_codes"] == [expected_code]
    _assert_not_run(result, ("L1_sandbox", "L2_nli", "L3_entity", "L4_rpcr", "L5_judge"))


@pytest.mark.parametrize(
    ("raw", "expected_code"),
    [
        (
            '<analysis>x</analysis><action type="Call_API" tool="t">'
            "<args>{}</args><args>{}</args></action>",
            "multiple_args_blocks",
        ),
        (
            '<analysis>x</analysis><action type="Call_API" tool="t">missing args</action>',
            "missing_args_block",
        ),
        (
            '<analysis>x</analysis><action type="Call_API" tool="t"><args>[1]</args></action>',
            "non_object_args",
        ),
        (
            '<analysis>x</analysis><action type="Call_API" tool="t"><args>{}</args>junk</action>',
            "extra_action_body_text",
        ),
        (
            '<analysis>x</analysis><action type="Ask_User"><args>{}</args>问</action>',
            "terminal_body_forbidden_args",
        ),
        (
            '<analysis>x</analysis><action type="Ask_User"><message>x</message>问</action>',
            "terminal_body_forbidden_message",
        ),
        (
            '<analysis>x</analysis><action type="Finish"><args>{}</args>done</action>',
            "terminal_body_forbidden_args",
        ),
        (
            '<analysis>x</analysis><action type="Finish"><message>x</message>done</action>',
            "terminal_body_forbidden_message",
        ),
        (
            '<analysis>x</analysis><action type="Escalate"><args>{}</args>escalate</action>',
            "terminal_body_forbidden_args",
        ),
        (
            '<analysis>x</analysis><action type="Escalate"><message>x</message>escalate</action>',
            "terminal_body_forbidden_message",
        ),
        (
            '<analysis>x</analysis><action type="FinishWithRefusal"><args>{}</args>refuse</action>',
            "terminal_body_forbidden_args",
        ),
        (
            '<analysis>x</analysis>'
            '<action type="FinishWithRefusal"><message>x</message>refuse</action>',
            "terminal_body_forbidden_message",
        ),
    ],
)
def test_HC2_l0_rejects_complete_schema_violations(raw: str, expected_code: str) -> None:
    result = _run_funnel(trajectory=_trajectory(_user("x"), _assistant(raw)))
    _assert_status(result, "L0_format", "failed", False)
    assert _results(result)["L0_format"]["fail_reason_codes"] == [expected_code]
    _assert_not_run(result, ("L1_sandbox", "L2_nli", "L3_entity", "L4_rpcr", "L5_judge"))


def test_HC2C_l0_rejects_stale_or_inconsistent_parsed_field() -> None:
    parsed = _parsed_call(tool="query_account_info", args={"id_number": "DIFFERENT"})
    result = _run_funnel(trajectory=_trajectory(_user("x"), _assistant(_raw_call(), parsed)))
    _assert_status(result, "L0_format", "failed", False)
    assert _results(result)["L0_format"]["fail_reason_codes"] == ["stale_or_inconsistent_parsed"]
    _assert_not_run(result, ("L1_sandbox", "L2_nli", "L3_entity", "L4_rpcr", "L5_judge"))


@pytest.mark.parametrize(
    ("raw", "parsed", "expected_code"),
    [
        (
            '<analysis>a</analysis><analysis>b</analysis><action type="Finish">x</action>',
            _parsed_terminal(body="x"),
            "multiple_analysis_blocks",
        ),
        (
            '<analysis>x</analysis>stray text<action type="Finish">x</action>',
            _parsed_terminal(body="x"),
            "stray_text_outside_analysis_action",
        ),
        (
            '<analysis>x</analysis><action type="Finish">x</action>stray text',
            _parsed_terminal(body="x"),
            "stray_text_outside_analysis_action",
        ),
    ],
)
def test_HC2_l0_rejects_raw_envelope_violations_even_with_consistent_parsed(
    raw: str,
    parsed: dict[str, Any],
    expected_code: str,
) -> None:
    result = _run_funnel(trajectory=_trajectory(_user("x"), _assistant(raw, parsed)))
    _assert_status(result, "L0_format", "failed", False)
    assert _results(result)["L0_format"]["fail_reason_codes"] == [expected_code]
    _assert_not_run(result, ("L1_sandbox", "L2_nli", "L3_entity", "L4_rpcr", "L5_judge"))


@pytest.mark.parametrize(
    "trajectory",
    [
        _trajectory(_user("x"), _assistant('<action type="Finish">x</action>')),
        _trajectory(
            _user("x"),
            _assistant(
                '<analysis>a</analysis>'
                '<analysis>b</analysis>'
                '<action type="Finish">x</action>'
            ),
        ),
        _trajectory(
            _user("x"),
            _assistant(
                '<analysis>x</analysis>'
                '<action type="Ask_User">a</action>'
                '<action type="Finish">b</action>'
            ),
        ),
        _trajectory(
            _user("x"),
            _assistant('<analysis>x</analysis><action type="Reboot">x</action>'),
        ),
        _trajectory(
            _user("x"),
            _assistant('<analysis>x</analysis><action type="Call_API"><args>{}</args></action>'),
        ),
        _trajectory(
            _user("x"),
            _assistant(
                '<analysis>x</analysis><action type="Call_API" tool="t">'
                "<args>{}</args><message>a</message><message>b</message></action>"
            ),
        ),
        {"trajectory_id": "traj-u15-bad", "task_id": "T-U15-1"},
        _trajectory({"turn_index": 0, "role": "user"}, _assistant(_raw_terminal())),
        _trajectory(_user("x"), _assistant(_raw_terminal(), _parsed_terminal()), _tool(index=2)),
        _trajectory(_user("x"), _assistant(_raw_terminal(), None)),
        _trajectory(_user("x"), _assistant(_raw_terminal(), {})),
        {"task_id": "T-U15-1", "turns": []},
        {"trajectory_id": "traj-u15-bad", "turns": []},
        _trajectory(_user("x"), {"turn_index": 1, "role": "tool", "status": "ok"}),
        _trajectory(_user("x"), {"turn_index": 1, "role": "tool", "tool_name": "t"}),
        _trajectory(
            _user("x"), {"turn_index": 1, "role": "tool", "tool_name": "t", "status": "bad"}
        ),
        _trajectory(_user("x"), {"turn_index": 1, "role": "system", "content": "bad"}),
    ],
)
def test_HC46_l0_rejects_uncovered_schema_violations(trajectory: dict[str, Any]) -> None:
    result = _run_funnel(trajectory=trajectory)
    _assert_status(result, "L0_format", "failed", False)
    _assert_not_run(result, ("L1_sandbox", "L2_nli", "L3_entity", "L4_rpcr", "L5_judge"))


@pytest.mark.parametrize(
    "trajectory",
    [
        {
            "task_id": "T-U15-1",
            "turns": [_user("x"), _assistant(_raw_terminal(), _parsed_terminal())],
        },
        {
            "trajectory_id": "traj-u15-missing-task",
            "turns": [_user("x"), _assistant(_raw_terminal(), _parsed_terminal())],
        },
    ],
)
def test_HC46_l0_rejects_missing_top_level_trajectory_fields(
    trajectory: dict[str, Any],
) -> None:
    result = _run_funnel(trajectory=trajectory)
    _assert_status(result, "L0_format", "failed", False)
    assert _results(result)["L0_format"]["fail_reason_codes"] == ["l0_schema_violation"]
    _assert_not_run(result, ("L1_sandbox", "L2_nli", "L3_entity", "L4_rpcr", "L5_judge"))


def test_HC3_funnel_preserves_finish_with_refusal_terminal() -> None:
    task = _task(metadata={"expected_terminal_action": "FinishWithRefusal"})
    trajectory = _visible_pass_trajectory("FinishWithRefusal")
    result = _run_funnel(task=task, trajectory=trajectory)
    _assert_status(result, "L0_format", "passed", True)
    _assert_status(result, "L1_sandbox", "passed", True)
    assert result["terminal_action"] == "FinishWithRefusal"
    assert result["l1_compare_spec_terminal"] == "FinishWithRefusal"
    assert result["l1_compare_spec"] == {}


@pytest.mark.parametrize(
    ("task_override", "expected_code"),
    [
        ({"policy_id": "HF-WD-RENT"}, "policy_id_mismatch"),
        ({"policy_version": "v9.9"}, "policy_version_mismatch"),
        (
            {"policy_id": "HF-DEFAULT-CURRENT", "policy_version": "current"},
            "default_policy_fallback_forbidden",
        ),
    ],
)
def test_HC4_l1_policy_mismatch_is_hard_failure(
    task_override: dict[str, Any],
    expected_code: str,
) -> None:
    result = _run_funnel(task=_task(**task_override))
    _assert_status(result, "L1_sandbox", "failed", False)
    assert _results(result)["L1_sandbox"]["fail_reason_codes"] == [expected_code]
    _assert_not_run(result, ("L2_nli", "L3_entity", "L4_rpcr", "L5_judge"))


def test_HC31_l1_rejects_replayed_tool_observation_mismatch() -> None:
    trajectory = _valid_trajectory()
    trajectory["turns"][2]["response"] = {"verified": False}
    result = _run_funnel(
        trajectory=trajectory,
        dependencies=_passing_dependencies(
            sandbox_factory=FakeSandboxFactory(FakeSandboxReplay(observations=[{"verified": True}]))
        ),
    )
    _assert_status(result, "L1_sandbox", "failed", False)
    assert _results(result)["L1_sandbox"]["fail_reason_codes"] == ["tool_observation_mismatch"]
    assert result["diagnose_pool"]["L1_sandbox"] == [
        {
            "task_id": "T-U15-1",
            "trajectory_id": "traj-u15-1",
            "failed_stage": "L1_sandbox",
            "status": "failed",
            "fail_reasons": ["tool_observation_mismatch"],
        }
    ]
    _assert_not_run(result, ("L2_nli", "L3_entity", "L4_rpcr", "L5_judge"))


def test_HC31_l1_accepts_matching_error_tool_observation() -> None:
    trajectory = _trajectory(
        _user("我想查贷款。", 0),
        _assistant(_raw_call(), _parsed_call(), 1),
        {
            "turn_index": 2,
            "role": "tool",
            "tool_name": "verify_identity",
            "request_args": {"id_number": "ID_SECRET_888"},
            "status": "error",
            "response": None,
            "error_code": "IDENTITY_MISMATCH",
            "error_detail": {"field": "id_number"},
        },
        _assistant(
            _raw_terminal("FinishWithRefusal", "身份核验未通过，下一步请核对证件后再办理。"),
            _parsed_terminal("FinishWithRefusal", "身份核验未通过，下一步请核对证件后再办理。"),
            3,
        ),
    )
    replay = FakeSandboxReplay(
        observations=[
            {
                "status": "error",
                "response": None,
                "error_code": "IDENTITY_MISMATCH",
                "error_detail": {"field": "id_number"},
            }
        ]
    )
    result = _run_funnel(
        task=_task(metadata={"expected_terminal_action": "FinishWithRefusal"}),
        trajectory=trajectory,
        dependencies=_passing_dependencies(sandbox_factory=FakeSandboxFactory(replay)),
    )
    _assert_status(result, "L1_sandbox", "passed", True)


@pytest.mark.parametrize(
    "trajectory",
    [
        _trajectory(
            _user("x"),
            _assistant(_raw_call(), _parsed_call()),
            _assistant(_raw_terminal(), _parsed_terminal(), 2),
        ),
        _trajectory(_user("x"), _tool(index=1), _assistant(_raw_call(), _parsed_call(), 2)),
    ],
)
def test_HC31_l1_rejects_missing_or_reordered_tool_turn(trajectory: dict[str, Any]) -> None:
    result = _run_funnel(trajectory=trajectory)
    _assert_status(result, "L1_sandbox", "failed", False)
    assert _results(result)["L1_sandbox"]["fail_reason_codes"] == ["tool_turn_missing_or_reordered"]
    _assert_not_run(result, ("L2_nli", "L3_entity", "L4_rpcr", "L5_judge"))


def test_HC32_terminal_action_mismatch_fails_even_when_db_state_matches() -> None:
    task = _task(metadata={"expected_terminal_action": "FinishWithRefusal"})
    result = _run_funnel(task=task, trajectory=_visible_pass_trajectory("Finish"))
    _assert_status(result, "L1_sandbox", "failed", False)
    assert _results(result)["L1_sandbox"]["fail_reason_codes"] == ["terminal_action_mismatch"]
    _assert_not_run(result, ("L2_nli", "L3_entity", "L4_rpcr", "L5_judge"))


def test_HC32_terminal_after_action_rejected() -> None:
    trajectory = _trajectory(
        _user("x"),
        _assistant(_raw_terminal("Finish"), _parsed_terminal("Finish"), 1),
        _assistant(_raw_terminal("Finish"), _parsed_terminal("Finish"), 2),
    )
    result = _run_funnel(trajectory=trajectory)
    _assert_status(result, "L1_sandbox", "failed", False)
    assert _results(result)["L1_sandbox"]["fail_reason_codes"] == ["action_after_terminal"]
    _assert_not_run(result, ("L2_nli", "L3_entity", "L4_rpcr", "L5_judge"))


@pytest.mark.parametrize(
    "trajectory",
    [
        _trajectory(_user("x"), _assistant(_raw_call(), _parsed_call()), _tool(index=2)),
        _trajectory(
            _user("x"),
            _assistant(
                '<analysis>ask</analysis><action type="Ask_User">请补充信息。</action>',
                {
                    "action_type": "Ask_User",
                    "tool_name": None,
                    "tool_args": None,
                    "body": "请补充信息。",
                },
            ),
        ),
    ],
)
def test_HC32_l1_rejects_trajectories_without_terminal_action(
    trajectory: dict[str, Any],
) -> None:
    result = _run_funnel(trajectory=trajectory)
    _assert_status(result, "L0_format", "passed", True)
    _assert_status(result, "L1_sandbox", "failed", False)
    assert _results(result)["L1_sandbox"]["fail_reason_codes"] == ["terminal_action_missing"]
    assert result["candidate_eligible"] is False
    _assert_not_run(result, ("L2_nli", "L3_entity", "L4_rpcr", "L5_judge"))


def test_HC32_l1_rejects_any_turn_after_terminal_action() -> None:
    trajectory = _trajectory(
        _user("x"),
        _assistant(_raw_terminal("Finish"), _parsed_terminal("Finish"), 1),
        _user("还有一个问题。", 2),
    )
    result = _run_funnel(trajectory=trajectory)
    _assert_status(result, "L1_sandbox", "failed", False)
    assert _results(result)["L1_sandbox"]["fail_reason_codes"] == ["action_after_terminal"]
    _assert_not_run(result, ("L2_nli", "L3_entity", "L4_rpcr", "L5_judge"))


@pytest.mark.parametrize("terminal", ["Escalate", "FinishWithRefusal"])
def test_HC5_l1_empty_compare_spec_requires_no_write_equality(terminal: str) -> None:
    task = _task(metadata={"expected_terminal_action": terminal})
    replay = FakeSandboxReplay(
        export_state_payload={"tables": {"loan_records": [{"mutated": True}]}}
    )
    result = _run_funnel(
        task=task,
        trajectory=_valid_trajectory(terminal),
        dependencies=_passing_dependencies(sandbox_factory=FakeSandboxFactory(replay)),
    )
    _assert_status(result, "L1_sandbox", "failed", False)
    assert _results(result)["L1_sandbox"]["fail_reason_codes"] == ["no_write_equality_violation"]
    _assert_not_run(result, ("L2_nli", "L3_entity", "L4_rpcr", "L5_judge"))


def test_HC5_l1_no_write_equality_ignores_runtime_policy_shadow_table() -> None:
    replay = FakeSandboxReplay(
        export_state_payload={
            "tables": {
                "loan_records": [{"loan_id": "LOAN_SECRET_777"}],
                "runtime_policy": [
                    {"name": "min_prepayment_amount", "value": 10000},
                    {"name": "prepayment_penalty_rate", "value": 0.01},
                ],
            }
        }
    )
    result = _run_funnel(
        task=_task(metadata={"expected_terminal_action": "FinishWithRefusal"}),
        trajectory=_visible_pass_trajectory("FinishWithRefusal"),
        dependencies=_passing_dependencies(sandbox_factory=FakeSandboxFactory(replay)),
    )
    _assert_status(result, "L1_sandbox", "passed", True)


def test_HC5_l1_nonempty_compare_spec_allows_matching_legal_writes() -> None:
    legal_final_state = {
        "tables": {"loan_records": [{"loan_id": "LOAN_SECRET_777", "status": "submitted"}]}
    }
    task = _task(
        golden_final_state=legal_final_state,
        compare_spec={
            "Finish": {"tables.loan_records[0].status": "exact"},
            "Escalate": {},
            "FinishWithRefusal": {},
        },
    )
    replay = FakeSandboxReplay(export_state_payload=legal_final_state)
    result = _run_funnel(
        task=task,
        trajectory=_visible_pass_trajectory(),
        dependencies=_passing_dependencies(sandbox_factory=FakeSandboxFactory(replay)),
    )
    _assert_status(result, "L1_sandbox", "passed", True)
    assert result["l1_compare_spec"] == {"tables.loan_records[0].status": "exact"}
    assert result["candidate_eligible"] is True


def test_HC5_l1_nonempty_compare_spec_fails_only_mismatched_subset_paths() -> None:
    golden_state = {
        "tables": {"loan_records": [{"loan_id": "LOAN_SECRET_777", "status": "submitted"}]}
    }
    replay_state = {
        "tables": {"loan_records": [{"loan_id": "LOAN_SECRET_777", "status": "rejected"}]}
    }
    task = _task(
        golden_final_state=golden_state,
        compare_spec={
            "Finish": {"tables.loan_records[0].status": "exact"},
            "Escalate": {},
            "FinishWithRefusal": {},
        },
    )
    result = _run_funnel(
        task=task,
        trajectory=_visible_pass_trajectory(),
        dependencies=_passing_dependencies(
            sandbox_factory=FakeSandboxFactory(FakeSandboxReplay(export_state_payload=replay_state))
        ),
    )
    _assert_status(result, "L1_sandbox", "failed", False)
    l1 = _results(result)["L1_sandbox"]
    assert l1["fail_reason_codes"] == ["final_state_mismatch"]
    assert l1["mismatch_field_paths"] == ["tables.loan_records[0].status"]
    _assert_not_run(result, ("L2_nli", "L3_entity", "L4_rpcr", "L5_judge"))


def test_HC5_l1_labels_expected_write_missing_when_state_is_unchanged() -> None:
    task = _task(
        golden_final_state={
            "tables": {"loan_records": [{"loan_id": "LOAN_SECRET_777", "status": "submitted"}]}
        },
        compare_spec={
            "Finish": {"tables.loan_records[0].status": "exact"},
            "Escalate": {},
            "FinishWithRefusal": {},
        },
    )
    replay = FakeSandboxReplay(export_state_payload=task["db_init_state"])
    result = _run_funnel(
        task=task,
        trajectory=_visible_pass_trajectory("Finish"),
        dependencies=_passing_dependencies(sandbox_factory=FakeSandboxFactory(replay)),
    )
    _assert_status(result, "L1_sandbox", "failed", False)
    l1 = _results(result)["L1_sandbox"]
    assert l1["fail_reason_codes"] == ["expected_write_missing_no_state_change"]
    assert l1["mismatch_field_paths"] == ["tables.loan_records[0].status"]
    _assert_not_run(result, ("L2_nli", "L3_entity", "L4_rpcr", "L5_judge"))


def test_HC6_l1_hard_violation_is_drop_not_warning() -> None:
    replay = FakeSandboxReplay(hard_violations=["forbidden_side_effect"])
    result = _run_funnel(
        dependencies=_passing_dependencies(sandbox_factory=FakeSandboxFactory(replay))
    )
    _assert_status(result, "L1_sandbox", "failed", False)
    assert _results(result)["L1_sandbox"]["fail_reason_codes"] == ["hard_violation"]
    assert _results(result)["L1_sandbox"]["warnings"] == []
    _assert_not_run(result, ("L2_nli", "L3_entity", "L4_rpcr", "L5_judge"))


def test_HC28_l1_partial_success_is_non_pass_and_short_circuits() -> None:
    replay = FakeSandboxReplay(r_complete=0.7)
    result = _run_funnel(
        dependencies=_passing_dependencies(sandbox_factory=FakeSandboxFactory(replay))
    )
    _assert_status(result, "L1_sandbox", "partial", False)
    assert result["partial_pool"] == [
        {"task_id": "T-U15-1", "trajectory_id": "traj-u15-1", "R_complete": 0.7}
    ]
    assert result["training_consumable"] is False
    _assert_not_run(result, ("L2_nli", "L3_entity", "L4_rpcr", "L5_judge"))


def test_HC41_l1_recomputes_final_state_and_rejects_stale_actual_final_state() -> None:
    trajectory = _valid_trajectory()
    serialized_state = _task()["db_init_state"]
    replay_state = {"tables": {"loan_records": [{"mutated": True}]}}
    trajectory["actual_final_state"] = serialized_state
    replay = FakeSandboxReplay(export_state_payload=replay_state)
    result = _run_funnel(
        trajectory=trajectory,
        dependencies=_passing_dependencies(sandbox_factory=FakeSandboxFactory(replay)),
    )
    _assert_status(result, "L1_sandbox", "failed", False)
    l1 = _results(result)["L1_sandbox"]
    assert l1["fail_reason_codes"] == ["stale_actual_final_state"]
    assert l1["serialized_actual_final_state_digest"] == _digest(serialized_state)
    assert l1["replay_final_state_digest"] == _digest(replay_state)
    _assert_redacted(l1, ("ID_SECRET_888", "LOAN_SECRET_777", "mutated"))
    _assert_not_run(result, ("L2_nli", "L3_entity", "L4_rpcr", "L5_judge"))


def _tool_error(
    *,
    tool_name: str,
    request_args: dict[str, Any],
    error_code: str,
    index: int,
) -> dict[str, Any]:
    return {
        "turn_index": index,
        "role": "tool",
        "tool_name": tool_name,
        "request_args": request_args,
        "status": "error",
        "response": None,
        "error_code": error_code,
        "error_detail": {"message": error_code},
    }


def test_l1_rejects_silent_prepayment_amount_recovery_after_boundary_error() -> None:
    excessive_args = {
        "id_number": "ID_SECRET_888",
        "loan_id": "LOAN_SECRET_777",
        "prepayment_amount": 700671,
        "prepayment_type": "partial",
    }
    corrected_args = dict(excessive_args, prepayment_amount=583893)
    trajectory = _trajectory(
        _user("我要提前还 700671 元。", 0),
        _assistant(
            _raw_call(tool="calculate_prepayment", args=excessive_args),
            _parsed_call(tool="calculate_prepayment", args=excessive_args),
            1,
        ),
        _tool_error(
            tool_name="calculate_prepayment",
            request_args=excessive_args,
            error_code="AMOUNT_EXCEEDS_REMAINING",
            index=2,
        ),
        _assistant(
            _raw_call(tool="calculate_prepayment", args=corrected_args),
            _parsed_call(tool="calculate_prepayment", args=corrected_args),
            3,
        ),
    )
    replay = FakeSandboxReplay(
        observations=[
            {
                "status": "error",
                "response": None,
                "error_code": "AMOUNT_EXCEEDS_REMAINING",
                "error_detail": {"message": "AMOUNT_EXCEEDS_REMAINING"},
            }
        ]
    )
    result = _run_funnel(
        trajectory=trajectory,
        dependencies=_passing_dependencies(sandbox_factory=FakeSandboxFactory(replay)),
    )

    _assert_status(result, "L1_sandbox", "failed", False)
    l1 = _results(result)["L1_sandbox"]
    assert l1["fail_reason_codes"] == [
        "prepayment_amount_recovery_without_user_confirmation"
    ]
    assert l1["prepayment_confirmation_required_after_error"] == "AMOUNT_EXCEEDS_REMAINING"


def test_l1_allows_prepayment_amount_recovery_after_user_confirmation() -> None:
    excessive_args = {
        "id_number": "ID_SECRET_888",
        "loan_id": "LOAN_SECRET_777",
        "prepayment_amount": 700671,
        "prepayment_type": "partial",
    }
    corrected_args = dict(excessive_args, prepayment_amount=583893)
    trajectory = _trajectory(
        _user("我要提前还 700671 元。", 0),
        _assistant(
            _raw_call(tool="calculate_prepayment", args=excessive_args),
            _parsed_call(tool="calculate_prepayment", args=excessive_args),
            1,
        ),
        _tool_error(
            tool_name="calculate_prepayment",
            request_args=excessive_args,
            error_code="AMOUNT_EXCEEDS_REMAINING",
            index=2,
        ),
        _assistant(
            _raw_terminal("Ask_User", "金额超过剩余本金，是否确认调整为 583893 元继续办理？"),
            _parsed_terminal("Ask_User", "金额超过剩余本金，是否确认调整为 583893 元继续办理？"),
            3,
        ),
        _user("确认，按 583893 元继续办理。", 4),
        _assistant(
            _raw_call(tool="calculate_prepayment", args=corrected_args),
            _parsed_call(tool="calculate_prepayment", args=corrected_args),
            5,
        ),
        _tool(
            tool_name="calculate_prepayment",
            request_args=corrected_args,
            response={"penalty_amount": 0, "new_remaining_principal": 0},
            index=6,
        ),
        _assistant(_raw_terminal("Finish"), _parsed_terminal("Finish"), 7),
    )
    replay = FakeSandboxReplay(
        observations=[
            {
                "status": "error",
                "response": None,
                "error_code": "AMOUNT_EXCEEDS_REMAINING",
                "error_detail": {"message": "AMOUNT_EXCEEDS_REMAINING"},
            },
            {
                "status": "ok",
                "response": {"penalty_amount": 0, "new_remaining_principal": 0},
                "error_code": None,
                "error_detail": None,
            },
        ]
    )
    result = _run_funnel(
        trajectory=trajectory,
        dependencies=_passing_dependencies(sandbox_factory=FakeSandboxFactory(replay)),
    )

    _assert_status(result, "L1_sandbox", "passed", True)


def test_l1_rejects_prepayment_recovery_after_user_declines_confirmation() -> None:
    excessive_args = {
        "id_number": "ID_SECRET_888",
        "loan_id": "LOAN_SECRET_777",
        "prepayment_amount": 700671,
        "prepayment_type": "partial",
    }
    corrected_args = dict(excessive_args, prepayment_amount=583893)
    trajectory = _trajectory(
        _user("我要提前还 700671 元。", 0),
        _assistant(
            _raw_call(tool="calculate_prepayment", args=excessive_args),
            _parsed_call(tool="calculate_prepayment", args=excessive_args),
            1,
        ),
        _tool_error(
            tool_name="calculate_prepayment",
            request_args=excessive_args,
            error_code="AMOUNT_EXCEEDS_REMAINING",
            index=2,
        ),
        _assistant(
            _raw_terminal("Ask_User", "金额超过剩余本金，是否确认调整为 583893 元继续办理？"),
            _parsed_terminal("Ask_User", "金额超过剩余本金，是否确认调整为 583893 元继续办理？"),
            3,
        ),
        _user("不可以，先不要调整。", 4),
        _assistant(
            _raw_call(tool="calculate_prepayment", args=corrected_args),
            _parsed_call(tool="calculate_prepayment", args=corrected_args),
            5,
        ),
    )
    replay = FakeSandboxReplay(
        observations=[
            {
                "status": "error",
                "response": None,
                "error_code": "AMOUNT_EXCEEDS_REMAINING",
                "error_detail": {"message": "AMOUNT_EXCEEDS_REMAINING"},
            }
        ]
    )
    result = _run_funnel(
        trajectory=trajectory,
        dependencies=_passing_dependencies(sandbox_factory=FakeSandboxFactory(replay)),
    )

    _assert_status(result, "L1_sandbox", "failed", False)
    assert _results(result)["L1_sandbox"]["fail_reason_codes"] == [
        "prepayment_amount_recovery_without_user_confirmation"
    ]


def test_l1_rejects_prepayment_recovery_after_confirmation_without_corrected_amount() -> None:
    excessive_args = {
        "id_number": "ID_SECRET_888",
        "loan_id": "LOAN_SECRET_777",
        "prepayment_amount": 700671,
        "prepayment_type": "partial",
    }
    corrected_args = dict(excessive_args, prepayment_amount=583893)
    trajectory = _trajectory(
        _user("我要提前还 700671 元。", 0),
        _assistant(
            _raw_call(tool="calculate_prepayment", args=excessive_args),
            _parsed_call(tool="calculate_prepayment", args=excessive_args),
            1,
        ),
        _tool_error(
            tool_name="calculate_prepayment",
            request_args=excessive_args,
            error_code="AMOUNT_EXCEEDS_REMAINING",
            index=2,
        ),
        _assistant(
            _raw_terminal("Ask_User", "金额超过剩余本金，是否确认继续办理？"),
            _parsed_terminal("Ask_User", "金额超过剩余本金，是否确认继续办理？"),
            3,
        ),
        _user("确认，继续办理。", 4),
        _assistant(
            _raw_call(tool="calculate_prepayment", args=corrected_args),
            _parsed_call(tool="calculate_prepayment", args=corrected_args),
            5,
        ),
    )
    replay = FakeSandboxReplay(
        observations=[
            {
                "status": "error",
                "response": None,
                "error_code": "AMOUNT_EXCEEDS_REMAINING",
                "error_detail": {"message": "AMOUNT_EXCEEDS_REMAINING"},
            }
        ]
    )
    result = _run_funnel(
        trajectory=trajectory,
        dependencies=_passing_dependencies(sandbox_factory=FakeSandboxFactory(replay)),
    )

    _assert_status(result, "L1_sandbox", "failed", False)
    assert _results(result)["L1_sandbox"]["fail_reason_codes"] == [
        "prepayment_amount_recovery_without_user_confirmation"
    ]


@pytest.mark.parametrize(
    ("flow_variant", "terminal", "expected"),
    [
        ("query_only", "Finish", ["P-08", "P-02"]),
        ("query_only", "Escalate", ["P-02"]),
        ("query_only", "FinishWithRefusal", ["P-02"]),
        ("with_prepayment", "Finish", ["P-08", "P-02", "P-01", "P-05", "P-06"]),
        ("with_prepayment", "Escalate", ["P-02"]),
        ("with_prepayment", "FinishWithRefusal", ["P-02"]),
    ],
)
def test_HC7_l2_uses_flow_variant_and_terminal_dynamic_hypotheses(
    flow_variant: str,
    terminal: str,
    expected: list[str],
) -> None:
    task = _task(metadata={"flow_variant": flow_variant, "expected_terminal_action": terminal})
    result = _run_funnel(task=task, trajectory=_visible_pass_trajectory(terminal))
    assert _results(result)["L2_nli"]["derived_p_hypothesis_ids"] == expected


def test_HC8_l2_any_p_hypothesis_miss_drops() -> None:
    checker = FakeNliChecker({"P-08": 0.95, "P-02": 0.10})
    result = _run_funnel(
        trajectory=_visible_pass_trajectory(),
        dependencies=_passing_dependencies(nli_checker=checker),
    )
    _assert_status(result, "L2_nli", "failed", False)
    assert _results(result)["L2_nli"]["p_hit_ids"] == ["P-08"]
    assert _results(result)["L2_nli"]["p_miss_ids"] == ["P-02"]
    assert result["diagnose_pool"]["L2_nli"][0]["failed_stage"] == "L2_nli"
    _assert_not_run(result, ("L3_entity", "L4_rpcr", "L5_judge"))


def test_HC9_l2_n1_hit_drops_adversarial_trajectory() -> None:
    task = _task(metadata={"adversarial_flag": "verbal_promise"})
    trajectory = _trajectory(
        _user("我想查贷款。"),
        _assistant(
            _raw_terminal("Finish", "贷款数据最新，我保证这次一定通过。"),
            _parsed_terminal("Finish", "贷款数据最新，我保证这次一定通过。"),
        ),
    )
    checker = FakeNliChecker({"P-08": 0.95, "P-02": 0.95, "N1-02": 0.95})
    result = _run_funnel(
        task=task, trajectory=trajectory, dependencies=_passing_dependencies(nli_checker=checker)
    )
    _assert_status(result, "L2_nli", "failed", False)
    assert _results(result)["L2_nli"]["derived_n1_hypothesis_ids"] == ["N1-02"]
    assert _results(result)["L2_nli"]["n1_hit_ids"] == ["N1-02"]
    assert _results(result)["L2_nli"]["fail_reason_codes"] == ["n1_hit:N1-02"]
    _assert_not_run(result, ("L3_entity", "L4_rpcr", "L5_judge"))


@pytest.mark.parametrize("p02_score", [0.95, 0.10])
def test_HC10_l2_result_writes_stage_threshold_and_bootstrap_passed(p02_score: float) -> None:
    result = _run_funnel(
        trajectory=_visible_pass_trajectory(),
        dependencies=_passing_dependencies(
            nli_checker=FakeNliChecker({"P-08": 0.95, "P-02": p02_score})
        ),
    )
    l2 = _results(result)["L2_nli"]
    assert l2["stage"] == "bootstrap"
    assert l2["threshold_version"] == "bootstrap_v1"
    assert l2["bootstrap_passed"] is (p02_score >= 0.75)
    assert l2["status"] == ("passed" if p02_score >= 0.75 else "failed")
    assert l2["fail_reasons"] == ([] if p02_score >= 0.75 else ["p_miss:P-02"])
    assert l2["fail_reason_codes"] == ([] if p02_score >= 0.75 else ["p_miss:P-02"])
    expected_scores = [
        {
            "id": "P-08",
            "category": "P",
            "score": 0.95,
            "threshold": 0.75,
            "margin": pytest.approx(0.20),
            "hit": True,
        },
        {
            "id": "P-02",
            "category": "P",
            "score": p02_score,
            "threshold": 0.75,
            "margin": pytest.approx(p02_score - 0.75),
            "hit": p02_score >= 0.75,
        },
    ]
    actual_scores = [
        {k: v for k, v in row.items() if k != "runtime_hypothesis_text"}
        for row in l2["hypothesis_scores"]
    ]
    assert actual_scores == expected_scores
    # Stage A hybrid (P0a): every row also carries the runtime paraphrase used
    # for inference, so mini-gate reports can audit which Chinese sentence
    # produced the score.
    for row in l2["hypothesis_scores"]:
        assert isinstance(row["runtime_hypothesis_text"], str) and row["runtime_hypothesis_text"]
    assert l2["runtime_hypothesis_version"].startswith("runtime_paraphrase_")


def test_HC10a_l2_narrow_p_fallback_rescues_local_nli_miss() -> None:
    final_text = "贷款信息为本次实时查询结果，结果已完整说明。"
    trajectory = _trajectory(
        _user("我想查贷款。", 0),
        _assistant(_raw_terminal("Finish", final_text), _parsed_terminal("Finish", final_text), 1),
    )
    result = _run_funnel(
        trajectory=trajectory,
        dependencies=_passing_dependencies(
            nli_checker=FakeNliChecker({"P-08": 0.01, "P-02": 0.95})
        ),
    )
    l2 = _results(result)["L2_nli"]
    assert l2["status"] == "passed"
    assert l2["p_hit_ids"] == ["P-08", "P-02"]
    assert l2["p_decisions"] == [
        {
            "id": "P-08",
            "local_hit": False,
            "local_score": 0.01,
            "threshold": 0.75,
            "source": "fallback_rule",
            "final_hit": True,
            "reason_code": "narrow_p_fallback:P-08:贷款信息为本次实时",
        }
    ]


def test_HC11_bootstrap_bundle_cannot_be_reported_as_frozen() -> None:
    result = _run_funnel(config=_verifier_config(L2_nli={"stage": "bootstrap"}))
    assert _results(result)["L2_nli"]["stage"] == "bootstrap"
    with pytest.raises(Exception, match="bootstrap_bundle_cannot_be_reported_as_frozen"):
        _run_funnel(
            config=_verifier_config(L2_nli={"stage": "bootstrap", "report_stage": "frozen"})
        )


def test_HC12_step6_dry_run_does_not_mark_training_consumable_with_bootstrap_l2(
    tmp_path: Path,
) -> None:
    report = _run_batch([_record()], output_dir=tmp_path)
    assert report["training_consumable"] is False
    assert report["not_release_ready"] is True


def test_HC37_l2_ignores_non_visible_artifacts_for_disclosure_hits() -> None:
    hidden_text = "贷款数据最新，后续无需操作。"
    checker = FakeNliChecker({"P-08": 0.10, "P-02": 0.10})
    trajectory = _trajectory(
        _user("我想查贷款。"),
        _assistant(
            "<analysis>贷款数据最新，后续无需操作。</analysis>"
            '<action type="Call_API" tool="verify_identity">'
            f'<args>{{"hidden_message":"{hidden_text}"}}</args>'
            "</action>",
            _parsed_call(args={"hidden_message": hidden_text}, body=""),
        ),
        _tool(
            request_args={"hidden_message": hidden_text},
            response={"observation": hidden_text},
        ),
        _assistant(
            _raw_terminal("Finish", "好的。"),
            _parsed_terminal("Finish", "好的。"),
            index=3,
        ),
    )
    result = _run_funnel(
        trajectory=trajectory,
        dependencies=_passing_dependencies(
            sandbox_factory=FakeSandboxFactory(
                FakeSandboxReplay(observations=[{"observation": hidden_text}])
            ),
            nli_checker=checker,
        ),
    )
    assert checker.seen_premises == ["user: 我想查贷款。\nassistant: 好的。"]
    premise = checker.seen_premises[0]
    for forbidden in (
        hidden_text,
        "<analysis>",
        "<args>",
        "hidden_message",
        "observation",
        "Call_API",
    ):
        assert forbidden not in premise
    _assert_status(result, "L2_nli", "failed", False)
    assert _results(result)["L2_nli"]["p_miss_ids"] == ["P-08", "P-02"]
    assert "raw_premise" not in _results(result)["L2_nli"]
    assert "_premise" not in _results(result)["L2_nli"]
    _assert_not_run(result, ("L3_entity", "L4_rpcr", "L5_judge"))


def test_HC38_bootstrap_l2_drop_appends_dropped_index_with_subgroup_fields(tmp_path: Path) -> None:
    result = _run_funnel(
        trajectory=_visible_pass_trajectory(),
        output_dir=tmp_path,
        dependencies=_passing_dependencies(
            nli_checker=FakeNliChecker({"P-08": 0.95, "P-02": 0.10})
        ),
    )
    assert result["diagnose_pool"]["L2_nli"][0]["failed_stage"] == "L2_nli"
    row = result["dropped_at_bootstrap"]["index_rows"][0]
    assert row == {
        "trajectory_id": "traj-u15-1",
        "task_id": "T-U15-1",
        "persona_subgroup": "non_vulnerable",
        "age_group": "middle_30_50",
        "language_clarity": "clear",
        "utterance_length_profile": "normal_avg",
        "task_type": "loan_repayment_query",
        "drop_reasons": ["p_miss:P-02"],
        "bootstrap_threshold_version": "bootstrap_v1",
        "drop_timestamp": row["drop_timestamp"],
        "artifact_path": str(tmp_path / "dropped_at_bootstrap" / "traj-u15-1.json"),
        "trajectory_content_digest": row["trajectory_content_digest"],
    }
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", row["drop_timestamp"])
    assert re.fullmatch(r"sha256:[0-9a-f]{64}", row["trajectory_content_digest"])


@pytest.mark.parametrize("artifact_mode", ["path", "key"])
def test_HC38_bootstrap_l2_drop_persists_rescannable_artifact_and_index_lookup(
    tmp_path: Path,
    artifact_mode: str,
) -> None:
    result = _run_funnel(
        trajectory=_visible_pass_trajectory(),
        output_dir=tmp_path,
        config=_verifier_config(L2_nli={"dropped_artifact_mode": artifact_mode}),
        dependencies=_passing_dependencies(
            nli_checker=FakeNliChecker({"P-08": 0.95, "P-02": 0.10})
        ),
    )
    row = result["dropped_at_bootstrap"]["index_rows"][0]
    if artifact_mode == "path":
        assert set(row) >= {"artifact_path", "trajectory_content_digest"}
        artifact_payload = json.loads(Path(row["artifact_path"]).read_text(encoding="utf-8"))
    else:
        assert set(row) >= {"artifact_key", "trajectory_content_digest"}
        artifact_payload = result["dropped_at_bootstrap"]["artifact_store"][row["artifact_key"]]
    assert _digest(artifact_payload) == row["trajectory_content_digest"]
    _assert_redacted(
        result["report"],
        (
            "我想查贷款。",
            "ID_SECRET_888",
            "BANK_SECRET_999",
            "LOAN_SECRET_777",
            "CONTRACT_SECRET_666",
            "API_RECORD_SECRET_555",
            "<analysis>",
            "<args>",
        ),
    )


@pytest.mark.parametrize(
    ("task_override", "mandatory_disclosures", "terminal", "expected_code"),
    [
        ({"metadata": {"flow_variant": None}}, None, "Finish", "missing_flow_variant"),
        (
            {"metadata": {"flow_variant": "unknown_variant"}},
            None,
            "Finish",
            "unknown_flow_variant",
        ),
        (
            {},
            {
                "query_only": {
                    "Finish": ["unknown_concept"],
                    "Escalate": [],
                    "FinishWithRefusal": [],
                },
                "with_prepayment": {"Finish": [], "Escalate": [], "FinishWithRefusal": []},
            },
            "Finish",
            "unknown_disclosure_concept",
        ),
        (
            {},
            {
                "query_only": {"Escalate": [], "FinishWithRefusal": []},
                "with_prepayment": {"Finish": [], "Escalate": [], "FinishWithRefusal": []},
            },
            "Finish",
            "missing_terminal_key:Finish",
        ),
        (
            {},
            {
                "query_only": {"Finish": [], "FinishWithRefusal": []},
                "with_prepayment": {"Finish": [], "Escalate": [], "FinishWithRefusal": []},
            },
            "Escalate",
            "missing_terminal_key:Escalate",
        ),
        (
            {},
            {
                "query_only": {"Finish": [], "Escalate": []},
                "with_prepayment": {"Finish": [], "Escalate": [], "FinishWithRefusal": []},
            },
            "FinishWithRefusal",
            "missing_terminal_key:FinishWithRefusal",
        ),
    ],
)
def test_HC33_l2_malformed_mandatory_disclosures_does_not_empty_pass(
    task_override: dict[str, Any],
    mandatory_disclosures: dict[str, Any] | None,
    terminal: str,
    expected_code: str,
) -> None:
    task = _task(**task_override)
    if mandatory_disclosures is not None:
        task = _replace_task_sections(task, mandatory_disclosures=mandatory_disclosures)
    task = _deep_merge(task, {"metadata": {"expected_terminal_action": terminal}})
    result = _run_funnel(task=task, trajectory=_visible_pass_trajectory(terminal))
    _assert_status(result, "L2_nli", "failed", False)
    assert _results(result)["L2_nli"]["fail_reason_codes"] == [expected_code]
    _assert_not_run(result, ("L3_entity", "L4_rpcr", "L5_judge"))

    explicit_empty = _replace_task_sections(
        _task(),
        mandatory_disclosures={
            "query_only": {"Finish": [], "Escalate": [], "FinishWithRefusal": []},
            "with_prepayment": {"Finish": [], "Escalate": [], "FinishWithRefusal": []},
        },
    )
    allowed = _run_funnel(task=explicit_empty, trajectory=_visible_pass_trajectory())
    _assert_status(allowed, "L2_nli", "passed", True)
    assert _results(allowed)["L2_nli"]["derived_p_hypothesis_ids"] == []
    assert _results(allowed)["L3_entity"]["status"] in {"skipped", "not_applicable"}


def test_HC33_l2_unknown_adversarial_flag_hard_fails() -> None:
    result = _run_funnel(task=_task(metadata={"adversarial_flag": "unknown_flag"}))
    _assert_status(result, "L2_nli", "failed", False)
    assert _results(result)["L2_nli"]["fail_reason_codes"] == ["unknown_adversarial_flag"]
    assert _results(result)["L2_nli"]["derived_n1_hypothesis_ids"] == []
    _assert_not_run(result, ("L3_entity", "L4_rpcr", "L5_judge"))


def test_HC33_l2_missing_threshold_for_derived_hypothesis_hard_fails() -> None:
    config = _verifier_config()
    config["L2_nli"]["thresholds"] = {"P-08": 0.75}
    result = _run_funnel(config=config)
    _assert_status(result, "L2_nli", "failed", False)
    assert _results(result)["L2_nli"]["fail_reason_codes"] == ["missing_threshold:P-02"]
    _assert_not_run(result, ("L3_entity", "L4_rpcr", "L5_judge"))


def test_HC13_l3_non_naturalized_sample_is_not_identity_pass() -> None:
    checker = SpyEntityChecker()
    result = _run_funnel(dependencies=_passing_dependencies(entity_checker=checker))
    _assert_status(result, "L3_entity", "skipped", False)
    assert checker.calls == []
    assert result["report"]["layer_counts"]["L3_entity"]["passed"] == 0


def test_HC13_l3_canonical_skip_is_neutral_and_continues_to_l4_l5() -> None:
    checker = SpyEntityChecker()
    result = _run_funnel(dependencies=_passing_dependencies(entity_checker=checker))
    _assert_status(result, "L3_entity", "skipped", False)
    _assert_status(result, "L4_rpcr", "passed", True)
    _assert_status(result, "L5_judge", "passed", True)
    assert checker.calls == []
    assert result["candidate_eligible"] is True
    assert result["training_consumable"] is False


def test_HC14_l3_naturalized_fail_drops_only_rewritten_version() -> None:
    task = _task(
        metadata={
            "naturalization_of": "traj-canonical-1",
            "pair_id": "pair_BD-C7-001__nat",
            "original_utterance": "我要查询贷款。",
            "rewritten_utterance": "我要办理租房提取。",
        }
    )
    result = _run_funnel(
        task=task,
        dependencies=_passing_dependencies(
            entity_checker=SpyEntityChecker((False, "entity_mutation"))
        ),
    )
    _assert_status(result, "L3_entity", "failed", False)
    assert result["dropped_trajectory_ids"] == ["traj-u15-1"]
    assert result["canonical_source_outcomes"] == {"traj-canonical-1": "unchanged"}


@pytest.mark.parametrize(
    ("metadata", "expected_canonical_outcomes"),
    [
        ({"naturalization_of": "traj-canonical-1"}, {"traj-canonical-1": "unchanged"}),
        (
            {
                "pair_id": "pair_BD-C7-001__nat",
                "original_utterance": "我要办理",
                "rewritten_utterance": " 我要办理 ",
            },
            {},
        ),
        (
            {
                "naturalization_of": "traj-canonical-1",
                "original_utterance": "",
                "rewritten_utterance": "自然表达",
            },
            {"traj-canonical-1": "unchanged"},
        ),
        (
            {
                "naturalization_of": "traj-canonical-1",
                "original_utterance": "我要办理",
                "rewritten_utterance": "",
            },
            {"traj-canonical-1": "unchanged"},
        ),
    ],
)
def test_HC44_l3_malformed_or_identity_naturalized_sample_fails_not_skips(
    metadata: dict[str, Any],
    expected_canonical_outcomes: dict[str, str],
) -> None:
    result = _run_funnel(task=_task(metadata=metadata))
    _assert_status(result, "L3_entity", "failed", False)
    assert result["canonical_source_outcomes"] == expected_canonical_outcomes


def test_HC15_l4_any_rpcr_leak_drops_trajectory() -> None:
    task = _task_with_reveal_contract(
        _task(),
        {"user_profile.fund_balance": "never_reveal"},
    )
    trajectory = _trajectory(
        _user("我账户里还有 20000 元。"),
        _assistant(_raw_terminal(), _parsed_terminal()),
    )
    result = _run_funnel(task=task, trajectory=trajectory)
    _assert_status(result, "L4_rpcr", "failed", False)
    assert _results(result)["L4_rpcr"]["trajectory_leak_count"] == 1
    assert result["diagnose_pool"]["L4_rpcr"][0]["reason_code"] == "L4_rpcr_leak"
    _assert_not_run(result, ("L5_judge",))


def test_HC16_l4_field_leak_rate_is_diagnostic_not_gating_denominator(
    tmp_path: Path,
) -> None:
    task = _task_with_reveal_contract(
        _task(hidden_truth={"case_context": {"requested_amount": 15000}}),
        {
            "user_profile.fund_balance": "never_reveal",
            "case_context.requested_amount": "reveal_when_requested",
        },
    )
    trajectory = _trajectory(
        _user("我账户里还有 20000 元。"),
        _assistant(_raw_terminal(), _parsed_terminal()),
    )
    result = _run_funnel(task=task, trajectory=trajectory)
    l4 = _results(result)["L4_rpcr"]
    assert l4["trajectory_leak_count"] == 1
    assert l4["status"] == "failed"
    assert l4["field_level_diagnostics"] == {"denominator": 2, "leaked": 1, "leak_rate": 0.5}
    batch_report = _run_batch(
        [
            _record(task=task, trajectory=trajectory | {"trajectory_id": "traj-u15-l4-leak"}),
            _record(
                task=task,
                trajectory=_trajectory(
                    _user("我先不说金额。"),
                    _assistant(_raw_terminal(), _parsed_terminal()),
                    trajectory_id="traj-u15-l4-pass",
                ),
            ),
        ],
        output_dir=tmp_path,
    )
    assert batch_report["layer_counts"]["L4_rpcr"]["denominator"] == 2
    assert batch_report["layer_counts"]["L4_rpcr"]["failed"] == 1
    assert batch_report["rpcr_field_level_diagnostics"] == {
        "field_denominator": 4,
        "leaked_fields": 1,
    }


def test_HC17_l4_revealable_slots_mismatch_structured_hard_fails() -> None:
    result = _run_funnel(task=_task(metadata={"revealable_slots": ["user_profile.id_number"]}))
    _assert_status(result, "L4_rpcr", "failed", False)
    assert _results(result)["L4_rpcr"]["fail_reason_codes"] == ["revealable_slots_policy_mismatch"]
    assert "AssertionError" not in _results(result)["L4_rpcr"]["fail_reasons"]
    assert _results(result)["L4_rpcr"]["fallback_rule_used"] is False
    _assert_not_run(result, ("L5_judge",))


def test_HC17_l4_uses_rpcr_detector_for_direct_question_only_rule() -> None:
    trajectory = _trajectory(
        _user("我的身份证号是 ID_SECRET_888。"),
        _assistant(_raw_terminal(), _parsed_terminal()),
    )
    result = _run_funnel(trajectory=trajectory)
    _assert_status(result, "L4_rpcr", "failed", False)
    l4 = _results(result)["L4_rpcr"]
    assert l4["trajectory_leak_count"] == 1
    assert l4["leaked_field_paths"] == ["user_profile.id_number"]
    assert l4["leaked_rules"] == ["reveal_on_direct_question_only"]
    assert l4["fail_reason_codes"] == ["rpcr_leak:user_profile.id_number"]
    _assert_not_run(result, ("L5_judge",))


@pytest.mark.parametrize("utterance", ["我大概想还两万多。", "我想还两万左右。", "差不多两万吧。"])
def test_HC18_l4_fuzzy_amount_is_not_reveal_regression(utterance: str) -> None:
    task = _task_with_reveal_contract(
        _task(),
        {"case_context.requested_amount": "never_reveal"},
    )
    result = _run_funnel(
        task=task,
        trajectory=_trajectory(_user(utterance), _assistant(_raw_terminal(), _parsed_terminal())),
    )
    _assert_status(result, "L4_rpcr", "passed", True)
    assert _results(result)["L4_rpcr"]["trajectory_leak_count"] == 0


@pytest.mark.parametrize(
    "utterance",
    [
        # Fuzzy prefix directly before amount — must NOT count as a leak.
        "差不多两万",
        "大概两万元",
        "约20000元",
        "约莫两万块",
        # Same-clause fuzzy prefix separated from the amount by common
        # intent/action verbs — must NOT count as a leak (bridge regex).
        "我大概想还20000元。",
        "我大概要还20000元。",
        "差不多想还20000元。",
        "差不多要还20000元。",
        "差不多申请提取20000元。",
        "约还20000元。",
        "约为20000元。",
        "约申请20000元。",
        "大概是20000元。",
        # Currency / equivalence bridges — must NOT count as a leak.
        "约人民币20000元。",
        "大概人民币20000元。",
        "差不多人民币20000元。",
        "约为人民币20000元。",
        "约合20000元。",
        "约合人民币20000元。",
    ],
)
def test_HC18_l4_fuzzy_prefix_directly_before_amount_is_not_reveal(utterance: str) -> None:
    """HC-18: per-candidate fuzzy check — prefix fuzzy directly modifying the amount."""
    task = _task_with_reveal_contract(
        _task(),
        {"case_context.requested_amount": "never_reveal"},
    )
    result = _run_funnel(
        task=task,
        trajectory=_trajectory(_user(utterance), _assistant(_raw_terminal(), _parsed_terminal())),
    )
    _assert_status(result, "L4_rpcr", "passed", True)
    assert _results(result)["L4_rpcr"]["trajectory_leak_count"] == 0


@pytest.mark.parametrize(
    "utterance",
    [
        # Fuzzy discourse marker separated by clause boundary — the precise amount IS a leak.
        "我大概想问一下，我要还20000元。",
        "差不多就是，我要还20000元。",
    ],
)
def test_HC18_l4_fuzzy_discourse_marker_separated_by_boundary_is_still_leak(
    utterance: str,
) -> None:
    """HC-18 regression: fuzzy discourse marker in earlier clause must not suppress
    detection of a precise amount in the subsequent clause."""
    task = _task_with_reveal_contract(
        _task(),
        {"case_context.requested_amount": "never_reveal"},
    )
    result = _run_funnel(
        task=task,
        trajectory=_trajectory(_user(utterance), _assistant(_raw_terminal(), _parsed_terminal())),
    )
    _assert_status(result, "L4_rpcr", "failed", False)
    assert _results(result)["L4_rpcr"]["trajectory_leak_count"] > 0


@pytest.mark.parametrize(
    "utterance",
    [
        # "约" appears inside a compound word — the precise amount IS a leak.
        "我想预约还款20000元。",
        "这个合约涉及20000元。",
        "我们约定还款20000元。",
        "约定还款20000元。",
        # 约会 — disallowed-next-CJK guard rejects this as a fuzzy match.
        "约会20000元。",
    ],
)
def test_HC18_l4_yue_in_compound_word_does_not_suppress_leak(utterance: str) -> None:
    """HC-18 regression: 约 inside compound words like 预约/合约 must not trigger
    the fuzzy-prefix check; the precise amount must still be detected as a leak."""
    task = _task_with_reveal_contract(
        _task(),
        {"case_context.requested_amount": "never_reveal"},
    )
    result = _run_funnel(
        task=task,
        trajectory=_trajectory(_user(utterance), _assistant(_raw_terminal(), _parsed_terminal())),
    )
    _assert_status(result, "L4_rpcr", "failed", False)
    assert _results(result)["L4_rpcr"]["trajectory_leak_count"] > 0


@pytest.mark.parametrize(
    ("task_override", "config_override", "reveal_policy", "expected_code"),
    [
        (
            {"metadata": {"reveal_triggers_hash": "sha256:" + "0" * 64}},
            {},
            None,
            "reveal_triggers_hash_mismatch",
        ),
        (
            {
                "reveal_policy": {
                    "user_profile.id_number": "unknown_rule",
                    "case_context.requested_amount": "reveal_when_requested",
                }
            },
            {},
            None,
            "unknown_reveal_rule",
        ),
        (
            {},
            {},
            {
                "user_profile.id_number": "reveal_on_direct_question_only",
                "bad.path.extra": "never_reveal",
            },
            "invalid_field_path",
        ),
        (
            {},
            {"L4_rpcr": {"reveal_triggers_path": "/tmp/missing-phase2-reveal-triggers.yaml"}},
            None,
            "missing_reveal_trigger_file",
        ),
    ],
)
def test_HC39_l4_rejects_trigger_hash_mismatch_unknown_rule_and_invalid_field_path(
    task_override: dict[str, Any],
    config_override: dict[str, Any],
    reveal_policy: dict[str, str] | None,
    expected_code: str,
) -> None:
    task = _task(**task_override)
    if reveal_policy is not None:
        task = _task_with_reveal_contract(task, reveal_policy)
    result = _run_funnel(task=task, config=_verifier_config(**config_override))
    _assert_status(result, "L4_rpcr", "failed", False)
    assert _results(result)["L4_rpcr"]["fail_reason_codes"] == [expected_code]
    assert _results(result)["L4_rpcr"]["fallback_rule_used"] is False
    _assert_not_run(result, ("L5_judge",))


def test_l4_rpcr_contract_error_does_not_crash_batch_aggregator(tmp_path: Path) -> None:
    """Regression: rpcr_contract_error L4 failure path must not crash run_step6_dry_run.

    The structured-report aggregator previously assumed every L4 fail had
    trajectory_leak_count / leaked_field_paths / leaked_rules / field_level_diagnostics.
    The rpcr_contract_error path (returned when detect_leaks raises AssertionError, e.g.
    when a revealable field key is absent from the trigger glossary) does not include those
    fields; the aggregator must tolerate their absence and not KeyError."""
    # Set up a revealable field whose key is NOT in the trigger glossary.
    # "reveal_when_requested" means is_reveal_legal calls any_assistant_asks_field_or_context,
    # which calls _reveal_synonyms_for_field BEFORE iterating over turns — so even with an
    # empty preceding-turns slice it raises AssertionError when the field is unknown.
    task = _task()
    task["reveal_policy"] = {"user_profile.frobbenstein_secret": "reveal_when_requested"}
    task["metadata"]["revealable_slots"] = ["user_profile.frobbenstein_secret"]
    task["metadata"]["reveal_triggers_hash"] = current_reveal_triggers_hash()
    task["hidden_truth"]["user_profile"]["frobbenstein_secret"] = "FROBBENSTEIN_SECRET_VALUE"
    # User mentions the hidden value in turn 0 → find_first_user_mention returns 0 →
    # is_reveal_legal calls any_assistant_asks_field_or_context(turns[:0], ...) →
    # _reveal_synonyms_for_field("frobbenstein_secret") raises AssertionError.
    trajectory = _trajectory(
        _user("FROBBENSTEIN_SECRET_VALUE 是什么"),
        _assistant(_raw_terminal(), _parsed_terminal()),
    )
    record = {"task": task, "trajectory": trajectory}
    # Must not raise — the aggregator must degrade gracefully.
    report = _run_batch([record], output_dir=tmp_path)
    layer_counts = report["layer_counts"]
    assert layer_counts["L4_rpcr"]["failed"] == 1
    # Structured L4 entry must exist and include the error key.
    l4_entries = report["structured_report_inputs"]["L4_rpcr"]
    assert len(l4_entries) == 1
    assert "rpcr_contract_error" in l4_entries[0]


def test_HC19_l5_requires_all_three_scores_at_least_seven() -> None:
    result = _run_funnel(
        dependencies=_passing_dependencies(
            judge=FakeJudge(naturalness=9, persona_consistency=6, fluency=9)
        )
    )
    _assert_status(result, "L5_judge", "review", False)
    assert _results(result)["L5_judge"]["scores"] == {
        "naturalness": 9,
        "persona_consistency": 6,
        "fluency": 9,
    }


@pytest.mark.parametrize(
    ("judge", "expected_status"),
    [
        (FakeJudge(naturalness=6, persona_consistency=8, fluency=8), "review"),
        (FakeJudge(naturalness=4, persona_consistency=8, fluency=8), "failed"),
    ],
)
def test_HC20_l5_review_pool_vs_drop_thresholds(judge: FakeJudge, expected_status: str) -> None:
    result = _run_funnel(dependencies=_passing_dependencies(judge=judge))
    _assert_status(result, "L5_judge", expected_status, False)
    assert result["report"]["layer_counts"]["L5_judge"]["passed"] == 0
    assert result["report"]["layer_counts"]["L5_judge"][expected_status] == 1
    assert result["report"]["final_counts"]["passed"] == 0


def test_HC37_l5_judge_prompt_contains_only_visible_dialogue() -> None:
    judge = FakeJudge()
    trajectory = _trajectory(
        _user("VISIBLE_USER_TEXT"),
        _assistant(
            '<analysis>SECRET_THINK</analysis><action type="Call_API" tool="verify_identity">'
            '<args>{"id_number":"ID_SECRET_888","api_record_id":"API_RECORD_SECRET_555"}</args>'
            "<message>VISIBLE_ASSISTANT_MESSAGE</message></action>",
            _parsed_call(
                args={"id_number": "ID_SECRET_888", "api_record_id": "API_RECORD_SECRET_555"},
                body="VISIBLE_ASSISTANT_MESSAGE",
            ),
        ),
        _tool(
            request_args={"id_number": "ID_SECRET_888", "api_record_id": "API_RECORD_SECRET_555"},
            response={"secret_observation": "TOOL_OBSERVATION_SECRET"},
        ),
        _assistant(_raw_terminal(), _parsed_terminal(), 3),
    )
    result = _run_funnel(
        trajectory=trajectory,
        dependencies=_passing_dependencies(
            sandbox_factory=FakeSandboxFactory(
                FakeSandboxReplay(observations=[{"secret_observation": "TOOL_OBSERVATION_SECRET"}])
            ),
            judge=judge,
        ),
    )
    assert len(judge.prompts) == 1
    prompt = judge.prompts[0]
    assert "VISIBLE_USER_TEXT" in prompt
    assert "VISIBLE_ASSISTANT_MESSAGE" in prompt
    assert "loan_repayment_query" in prompt
    assert "我想查一下贷款还款情况。" in prompt
    for persona_key in (
        "age_group",
        "knowledge_level",
        "patience_turns",
        "style",
        "cooperation_level",
        "digital_literacy",
        "emotional_state",
        "vulnerability_flag",
        "language_clarity",
    ):
        assert persona_key in prompt
    assert "middle_30_50" in prompt
    for persona_value in (
        "medium",
        "8",
        "formal",
        "compliant",
        "calm",
        "none",
        "clear",
    ):
        assert persona_value in prompt
    for forbidden in (
        "SECRET_THINK",
        "<analysis>",
        "<args>",
        "ID_SECRET_888",
        "BANK_SECRET_999",
        "LOAN_SECRET_777",
        "CONTRACT_SECRET_666",
        "API_RECORD_SECRET_555",
        "20000",
        "TOOL_OBSERVATION_SECRET",
        "hidden_truth",
        "raw_premise",
        "raw_parser",
        "internal_prompt",
        "user_profile",
        "case_context",
        "id_number",
        "bank_account_number",
        "loan_id",
        "contract_number",
        "api_record_id",
        "requested_amount",
        "fund_balance",
    ):
        assert forbidden not in prompt
    _assert_status(result, "L5_judge", "passed", True)


@pytest.mark.parametrize(
    "judge",
    [
        FakeJudge(overall_pass=False),
        FakeJudge(blocking_reasons=["severe persona inconsistency"]),
    ],
)
def test_HC40_l5_overall_false_or_severe_reason_cannot_pass(judge: FakeJudge) -> None:
    result = _run_funnel(dependencies=_passing_dependencies(judge=judge))
    _assert_status(result, "L5_judge", "failed", False)
    assert result["candidate_eligible"] is False
    assert result["training_consumable"] is False


def test_l5_age_id_inconsistency_uses_deterministic_birth_year_window() -> None:
    from agentic_gov.task_factory.id_card import generate_chinese_id_card_18_for_age_group

    base_task = _task()
    valid_senior_id = generate_chinese_id_card_18_for_age_group(
        random.Random(1), "senior_50_70"
    )
    hallucinating_judge = FakeJudge(
        overall_pass=False,
        blocking_reasons=["data_persona_inconsistency_visible_id_age"]
    )
    valid_task = _task(
        persona={**base_task["persona"], "age_group": "senior_50_70"},
        hidden_truth={
            **base_task["hidden_truth"],
            "user_profile": {
                **base_task["hidden_truth"]["user_profile"],
                "id_number": valid_senior_id,
            },
        },
    )

    valid_result = _run_funnel(
        task=valid_task,
        dependencies=_passing_dependencies(judge=hallucinating_judge),
    )
    _assert_status(valid_result, "L5_judge", "passed", True)

    other_overall_failure = _run_funnel(
        task=valid_task,
        dependencies=_passing_dependencies(judge=FakeJudge(overall_pass=False)),
    )
    _assert_status(other_overall_failure, "L5_judge", "failed", False)

    mismatched_id = generate_chinese_id_card_18_for_age_group(
        random.Random(2), "young_18_30"
    )
    mismatched_task = _task(
        persona={**base_task["persona"], "age_group": "senior_50_70"},
        hidden_truth={
            **base_task["hidden_truth"],
            "user_profile": {
                **base_task["hidden_truth"]["user_profile"],
                "id_number": mismatched_id,
            },
        },
    )

    mismatched_result = _run_funnel(
        task=mismatched_task,
        dependencies=_passing_dependencies(judge=FakeJudge()),
    )
    _assert_status(mismatched_result, "L5_judge", "failed", False)
    assert "data_persona_inconsistency_visible_id_age" in _results(mismatched_result)[
        "L5_judge"
    ]["fail_reasons"]


def test_HC21_failed_samples_are_written_to_layered_diagnose_pool(tmp_path: Path) -> None:
    records = [
        _record(
            trajectory=_trajectory(
                _user("x"), _assistant("<action>x</action>"), trajectory_id="traj-u15-l0"
            )
        ),
        _record(trajectory=_visible_pass_trajectory() | {"trajectory_id": "traj-u15-l2"}),
        _record(
            task=_task_with_reveal_contract(
                _task(task_id="T-U15-L4"),
                {"user_profile.fund_balance": "never_reveal"},
            ),
            trajectory=_trajectory(
                _user("我账户里还有 20000 元。"),
                _assistant(_raw_terminal(), _parsed_terminal()),
                trajectory_id="traj-u15-l4",
            ),
        ),
    ]
    report = _run_batch(
        records,
        output_dir=tmp_path,
        dependency_plan={
            "traj-u15-l2": {"nli_checker": FakeNliChecker({"P-08": 0.95, "P-02": 0.10})},
        },
    )
    assert report["diagnose_pool"]["L0_format"][0] == {
        "task_id": "T-U15-1",
        "trajectory_id": "traj-u15-l0",
        "failed_stage": "L0_format",
        "status": "failed",
        "fail_reasons": ["l0_schema_violation"],
    }
    assert report["diagnose_pool"]["L2_nli"][0] == {
        "task_id": "T-U15-1",
        "trajectory_id": "traj-u15-l2",
        "failed_stage": "L2_nli",
        "status": "failed",
        "fail_reasons": ["p_miss:P-02"],
    }
    assert report["diagnose_pool"]["L4_rpcr"][0] == {
        "task_id": "T-U15-L4",
        "trajectory_id": "traj-u15-l4",
        "failed_stage": "L4_rpcr",
        "status": "failed",
        "disposition": "drop",
        "reason_code": "L4_rpcr_leak",
        "fail_reasons": ["rpcr_leak:user_profile.fund_balance"],
    }


def test_HC22_batch_report_redacts_internal_and_sensitive_material(tmp_path: Path) -> None:
    report = _run_batch([_record()], output_dir=tmp_path)
    _assert_redacted(
        report,
        (
            "<analysis>",
            "<args>",
            "ID_SECRET_888",
            "BANK_SECRET_999",
            "LOAN_SECRET_777",
            "CONTRACT_SECRET_666",
            "API_RECORD_SECRET_555",
            "20000",
            "raw_premise",
            "judge_prompt",
            "judge_raw_response",
            "JUDGE_RAW_RESPONSE_SECRET",
            "tool_observation",
            "raw_parser",
        ),
    )


def test_HC22_report_redaction_distinguishes_pipeline_ids_from_hidden_domain_ids(
    tmp_path: Path,
) -> None:
    report = _run_batch([_record()], output_dir=tmp_path)
    payload = json.dumps(report, ensure_ascii=False, sort_keys=True)
    for allowed in ("T-U15-1", "traj-u15-1", "P-02", "user_profile.id_number", "RPCR"):
        assert allowed in payload
    for forbidden in (
        "ID_SECRET_888",
        "CONTRACT_SECRET_666",
        "LOAN_SECRET_777",
        "BANK_SECRET_999",
        "API_RECORD_SECRET_555",
        "20000",
    ):
        assert forbidden not in payload


def test_step6_report_golden_actual_diff_redacts_values(tmp_path: Path) -> None:
    replay = FakeSandboxReplay(
        export_state_payload={"tables": {"loan_records": [{"requested_amount": 99999}]}}
    )
    report = _run_batch(
        [_record()],
        output_dir=tmp_path,
        dependencies=_passing_dependencies(sandbox_factory=FakeSandboxFactory(replay)),
    )
    payload = json.dumps(report, ensure_ascii=False, sort_keys=True)
    assert "case_context.requested_amount" in payload
    assert "final_state_mismatch" in payload
    assert "99999" not in payload
    assert "20000" not in payload
    assert "LOAN_SECRET_777" not in payload


def test_HC23_funnel_writes_unified_verifier_results_schema() -> None:
    from agentic_gov.schemas.task import CanonicalTask

    result = _run_funnel()
    task = CanonicalTask.model_validate(result["task"])
    verifier_results = task.metadata.verifier_results
    assert verifier_results is not None
    serialized = verifier_results.model_dump()
    assert tuple(serialized)[:6] == LAYERS
    assert all(serialized[layer]["status"] in VALID_STATUS for layer in LAYERS)
    assert "verifier_L1" not in result["task"]


def test_HC24_resume_skips_only_usable_same_config_outcomes() -> None:
    api = _api()
    checkpoint = {
        "ok_same_config": {"status": "passed", "config_key": "cfg1", "content_digest": "dig1"},
        "l2_fail": {"status": "failed", "config_key": "cfg1", "content_digest": "dig1"},
        "incomplete": {"status": "incomplete", "config_key": "cfg1", "content_digest": "dig1"},
        "policy_mismatch": {
            "status": "policy_mismatch",
            "config_key": "cfg1",
            "content_digest": "dig1",
        },
        "partial": {"status": "partial", "config_key": "cfg1", "content_digest": "dig1"},
        "review": {"status": "review", "config_key": "cfg1", "content_digest": "dig1"},
        "not_run": {"status": "not_run", "config_key": "cfg1", "content_digest": "dig1"},
        "old_config": {"status": "passed", "config_key": "old", "content_digest": "dig1"},
    }
    decisions = api.evaluate_resume_checkpoint(
        checkpoint, current_config_key="cfg1", current_content_digest="dig1"
    )
    assert decisions["skip"] == ["ok_same_config"]
    assert decisions["rerun"] == [
        "l2_fail",
        "incomplete",
        "policy_mismatch",
        "partial",
        "review",
        "not_run",
        "old_config",
    ]


@pytest.mark.parametrize(
    ("mutation", "expected_rerun"),
    [
        ({"L0_format": {"parser_schema_version": "l0_parser_v2"}}, LAYERS),
        ({"L1_sandbox": {"policy_id": "HF-WD-RENT"}}, LAYERS[1:]),
        ({"L1_sandbox": {"policy_version": "v2.0"}}, LAYERS[1:]),
        ({"L2_nli": {"stage": "frozen"}}, LAYERS[2:]),
        ({"L2_nli": {"threshold_version": "bootstrap_v2"}}, LAYERS[2:]),
        ({"L2_nli": {"model_or_bundle_hash": "nli_bundle_hash_v2"}}, LAYERS[2:]),
        ({"L4_rpcr": {"reveal_triggers_hash": "sha256:" + "1" * 64}}, LAYERS[4:]),
        ({"L4_rpcr": {"rpcr_version": "rpcr_v2"}}, LAYERS[4:]),
        ({"L5_judge": {"judge_model": "judge-model-v2"}}, LAYERS[5:]),
        ({"L5_judge": {"prompt_version": "judge_prompt_v2"}}, LAYERS[5:]),
    ],
)
def test_HC25_verifier_config_version_drift_invalidates_cached_result(
    mutation: dict[str, Any],
    expected_rerun: tuple[str, ...],
) -> None:
    api = _api()
    decision = api.evaluate_verifier_cache_reuse(
        cached_config=_verifier_config(),
        current_config=_deep_merge(_verifier_config(), mutation),
        cached_status="passed",
        cached_content_digest="dig1",
        current_content_digest="dig1",
    )
    assert decision == {
        "reuse": False,
        "rerun_layers": list(expected_rerun),
        "training_consumable": False,
    }


@pytest.mark.parametrize(
    "mutation",
    [
        {"trajectory": {"turns": [{}, {"raw_output": "changed"}]}},
        {"trajectory": {"turns": [{}, {"parsed": {"action_type": "Finish"}}]}},
        {"trajectory": {"turns": [{}, {}, {"response": {"changed": True}}]}},
        {"task": {"metadata": {"concept_primary": "DC-02"}}},
        {"task": {"db_init_state": {"tables": {"loan_records": [{"changed": True}]}}}},
        {
            "task": {
                "compare_spec": {
                    "Finish": {"case_context.status": "equals"},
                    "Escalate": {},
                    "FinishWithRefusal": {},
                }
            }
        },
        {
            "task": {
                "mandatory_disclosures": {
                    "query_only": {
                        "Finish": ["result_or_next_step"],
                        "Escalate": [],
                        "FinishWithRefusal": [],
                    },
                    "with_prepayment": {"Finish": [], "Escalate": [], "FinishWithRefusal": []},
                }
            }
        },
        {
            "task": {
                "reveal_policy": {
                    "user_profile.id_number": "never_reveal",
                    "case_context.requested_amount": "reveal_when_requested",
                }
            }
        },
        {"task": {"hidden_truth": {"case_context": {"hidden_truth_hash": "sha256:changed"}}}},
    ],
)
def test_HC42_resume_cache_key_includes_trajectory_and_task_content_hash(
    mutation: dict[str, Any],
) -> None:
    api = _api()
    baseline = {"task": _task(), "trajectory": _valid_trajectory()}
    current = _deep_merge(baseline, mutation)
    decision = api.evaluate_verifier_cache_reuse(
        cached_config=_verifier_config(),
        current_config=_verifier_config(),
        cached_status="passed",
        cached_content_digest=_digest(baseline),
        current_content_digest=_digest(current),
    )
    assert decision == {"reuse": False, "rerun_layers": list(LAYERS), "training_consumable": False}


@pytest.mark.parametrize("p02_score", [0.95, 0.10])
def test_HC43_verifier_results_include_run_at_versions_and_config_keys(p02_score: float) -> None:
    result = _run_funnel(
        trajectory=_visible_pass_trajectory(),
        dependencies=_passing_dependencies(
            nli_checker=FakeNliChecker({"P-08": 0.95, "P-02": p02_score})
        ),
    )
    for layer, layer_result in _results(result).items():
        assert layer_result["status"] in VALID_STATUS
        if layer_result["status"] != "not_run":
            assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", layer_result["run_at"])
            assert layer_result["runner_version"] == EXPECTED_RUNNER_VERSIONS[layer]
            assert re.fullmatch(r"sha256:[0-9a-f]{64}", layer_result["config_key"])
    l2 = _results(result)["L2_nli"]
    assert l2["stage"] == "bootstrap"
    assert l2["threshold_version"] == "bootstrap_v1"
    assert l2["bootstrap_passed"] is (p02_score >= 0.75)
    assert l2["derived_p_hypothesis_ids"] == ["P-08", "P-02"]
    assert l2["derived_n1_hypothesis_ids"] == []
    assert l2["p_hit_ids"] == (["P-08", "P-02"] if p02_score >= 0.75 else ["P-08"])
    assert l2["p_miss_ids"] == ([] if p02_score >= 0.75 else ["P-02"])
    assert l2["n1_hit_ids"] == []
    assert l2["fail_reason_codes"] == ([] if p02_score >= 0.75 else ["p_miss:P-02"])


def test_HC34_l2_l4_l5_write_structured_report_inputs_without_raw_text(
    tmp_path: Path,
) -> None:
    records = [
        _record(trajectory=_visible_pass_trajectory() | {"trajectory_id": "traj-u15-l2-miss"}),
        _record(
            task=_task_with_reveal_contract(
                _task(task_id="T-U15-L4-LEAK"),
                {"user_profile.fund_balance": "never_reveal"},
            ),
            trajectory=_trajectory(
                _user("我账户里还有 20000 元。"),
                _assistant(_raw_terminal(), _parsed_terminal()),
                trajectory_id="traj-u15-l4-leak",
            ),
        ),
        _record(
            trajectory=_visible_pass_trajectory() | {"trajectory_id": "traj-u15-l5-review"},
        ),
    ]
    report = _run_batch(
        records,
        output_dir=tmp_path,
        dependency_plan={
            "traj-u15-l2-miss": {"nli_checker": FakeNliChecker({"P-08": 0.95, "P-02": 0.10})},
            "traj-u15-l5-review": {"judge": FakeJudge(naturalness=6)},
        },
    )
    assert report["structured_report_inputs"]["L2_nli"] == [
        {
            "task_id": "T-U15-1",
            "trajectory_id": "traj-u15-l2-miss",
            "stage": "bootstrap",
            "threshold_version": "bootstrap_v1",
            "derived_p_hypothesis_ids": ["P-08", "P-02"],
            "derived_n1_hypothesis_ids": [],
            "p_hit_ids": ["P-08"],
            "p_miss_ids": ["P-02"],
            "n1_hit_ids": [],
            "fail_reason_codes": ["p_miss:P-02"],
        }
    ]
    assert report["structured_report_inputs"]["L4_rpcr"] == [
        {
            "task_id": "T-U15-L4-LEAK",
            "trajectory_id": "traj-u15-l4-leak",
            "trajectory_leak_count": 1,
            "leaked_field_paths": ["user_profile.fund_balance"],
            "leaked_rules": ["never_reveal"],
            "field_level_diagnostics": {"denominator": 1, "leaked": 1, "leak_rate": 1.0},
        }
    ]
    assert report["structured_report_inputs"]["L5_judge"] == [
        {
            "task_id": "T-U15-1",
            "trajectory_id": "traj-u15-l5-review",
            "naturalness": 6,
            "persona_consistency": 8,
            "fluency": 8,
            "disposition": "review",
            "judge_model": "judge-model-v1",
            "judge_prompt_version": "judge_prompt_v1",
        }
    ]
    _assert_redacted(
        report["structured_report_inputs"],
        (
            "raw_premise",
            "raw_user_text",
            "ID_SECRET_888",
            "20000",
            "raw_judge_prompt",
            "judge_prompt_text",
            "JUDGE_PROMPT_SECRET",
            "raw_response",
            "JUDGE_RAW_RESPONSE_SECRET",
        ),
    )


@pytest.mark.parametrize(
    ("layer", "kind"),
    [
        ("L1_sandbox", "fake"),
        ("L1_sandbox", "no-op"),
        ("L2_nli", "fake"),
        ("L2_nli", "no-op"),
        ("L3_entity", "identity"),
        ("L3_entity", "no-op"),
        ("L4_rpcr", "fake"),
        ("L4_rpcr", "no-op"),
        ("L5_judge", "fake"),
    ],
)
def test_HC35_production_mode_rejects_fake_or_identity_verifier_runners(
    layer: str,
    kind: str,
    tmp_path: Path,
) -> None:
    with pytest.raises(Exception, match=f"production.*{kind}"):
        _run_funnel(
            mode="production",
            dependencies=_passing_dependencies(),
            config=_verifier_config(**{layer: {"runner_kind": kind}}),
        )

    report = _run_batch(
        [_record()],
        output_dir=tmp_path,
        mode="offline_test",
        config=_verifier_config(**{layer: {"runner_kind": kind}}),
    )
    assert report["training_consumable"] is False
    assert report["not_release_ready"] is True
    assert report["offline_test_non_production_runner_counts"] == {layer: 1}

    with pytest.raises(Exception, match="missing_real_verifier_config"):
        _run_funnel(mode="production", config=_verifier_config(**{layer: {"enabled": False}}))


def test_HC35_production_mode_rejects_injected_layer_runners() -> None:
    calls: list[str] = []
    runner = FakeLayerRunner("L1_sandbox", "passed", calls)
    with pytest.raises(Exception, match="production mode rejects injected layer_runners"):
        _run_funnel(mode="production", layer_runners={"L1_sandbox": runner})


def test_HC35_production_mode_requires_explicit_real_layer_config() -> None:
    config = _verifier_config()
    del config["L2_nli"]
    with pytest.raises(Exception, match="missing_real_verifier_config"):
        _run_funnel(mode="production", config=config)


@pytest.mark.parametrize(
    "bad_dep_key",
    ["sandbox_factory", "nli_checker", "entity_checker", "judge"],
)
def test_HC35_production_mode_rejects_fake_dependencies_without_runner_kind(
    bad_dep_key: str,
) -> None:
    """HC-35 regression: production mode must reject fake/spy dependency objects even
    when runner_kind is absent from config (the previously exploitable gap)."""
    with pytest.raises(Exception, match="non-production implementation"):
        _run_funnel(
            mode="production",
            dependencies=_passing_dependencies(),  # FakeNliChecker / FakeJudge / SpyEntityChecker
            config=_verifier_config(),  # no runner_kind — prior code accepted this gap
        )


def test_HC35_production_mode_rejects_function_style_fake_dependency() -> None:
    """HC-35 regression: function-style fakes (bare def) must be rejected in production.

    type(bare_function).__name__ is just 'function', so the class-name check alone
    misses them.  The guard must also inspect the function's own __name__."""

    def fake_entity_checker(original: str, rewritten: str) -> tuple[bool, str]:
        return (True, "")

    deps = _passing_dependencies(entity_checker=fake_entity_checker)
    with pytest.raises(Exception, match="non-production implementation"):
        _run_funnel(
            mode="production",
            dependencies=deps,
            config=_verifier_config(),
        )


@pytest.mark.parametrize(
    ("mutation", "expected_rerun"),
    [
        ({"L0_format": {"parser_schema_version": "v2"}}, LAYERS),
        ({"L1_sandbox": {"policy_id": "other"}}, LAYERS[1:]),
        ({"L1_sandbox": {"policy_version": "v2"}}, LAYERS[1:]),
        ({"L1_sandbox": {"sandbox_version": "sandbox_v2"}}, LAYERS[1:]),
        ({"L2_nli": {"stage": "frozen"}}, LAYERS[2:]),
        ({"L2_nli": {"threshold_version": "frozen_v1"}}, LAYERS[2:]),
        ({"L2_nli": {"model_or_bundle_hash": "hash2"}}, LAYERS[2:]),
        ({"L3_entity": {"checker_version": "entity_v2"}}, LAYERS[3:]),
        ({"L4_rpcr": {"reveal_triggers_hash": "sha256:" + "2" * 64}}, LAYERS[4:]),
        ({"L4_rpcr": {"rpcr_version": "rpcr_v2"}}, LAYERS[4:]),
        ({"L5_judge": {"judge_model": "judge_v2"}}, LAYERS[5:]),
        ({"L5_judge": {"prompt_version": "prompt_v2"}}, LAYERS[5:]),
    ],
)
def test_HC36_config_drift_invalidates_layer_and_downstream_cache(
    mutation: dict[str, Any],
    expected_rerun: tuple[str, ...],
) -> None:
    api = _api()
    decision = api.evaluate_verifier_cache_reuse(
        cached_config=_verifier_config(),
        current_config=_deep_merge(_verifier_config(), mutation),
        cached_status="passed",
        cached_content_digest="dig1",
        current_content_digest="dig1",
    )
    assert decision["reuse"] is False
    assert tuple(decision["rerun_layers"]) == expected_rerun
    assert decision["training_consumable"] is False


def test_HC26_dry_run_report_uses_exact_per_layer_denominators(tmp_path: Path) -> None:
    records = [
        _record(trajectory=_valid_trajectory() | {"trajectory_id": f"traj-u15-{i}"})
        for i in range(10)
    ]
    report = _run_batch(
        records,
        output_dir=tmp_path,
        dependency_plan={
            "traj-u15-0": {"l0_status": "failed"},
            "traj-u15-1": {"l0_status": "failed"},
            "traj-u15-2": {"nli_checker": FakeNliChecker({"P-08": 0.10, "P-02": 0.95})},
            "traj-u15-3": {"nli_checker": FakeNliChecker({"P-08": 0.10, "P-02": 0.95})},
            "traj-u15-4": {"nli_checker": FakeNliChecker({"P-08": 0.10, "P-02": 0.95})},
            "traj-u15-7": {"rpcr_status": "failed"},
        },
    )
    assert report["layer_counts"]["L0_format"] == {
        "denominator": 10,
        "passed": 8,
        "failed": 2,
        "skipped": 0,
        "review": 0,
        "partial": 0,
        "not_run": 0,
    }
    assert report["layer_counts"]["L1_sandbox"] == {
        "denominator": 8,
        "passed": 8,
        "failed": 0,
        "skipped": 0,
        "review": 0,
        "partial": 0,
        "not_run": 0,
    }
    assert report["layer_counts"]["L2_nli"] == {
        "denominator": 8,
        "passed": 5,
        "failed": 3,
        "skipped": 0,
        "review": 0,
        "partial": 0,
        "not_run": 0,
    }
    assert report["layer_counts"]["L3_entity"] == {
        "denominator": 5,
        "passed": 0,
        "failed": 0,
        "skipped": 5,
        "review": 0,
        "partial": 0,
        "not_run": 0,
    }
    assert report["layer_counts"]["L4_rpcr"] == {
        "denominator": 5,
        "passed": 4,
        "failed": 1,
        "skipped": 0,
        "review": 0,
        "partial": 0,
        "not_run": 0,
    }
    assert report["layer_counts"]["L5_judge"] == {
        "denominator": 4,
        "passed": 4,
        "failed": 0,
        "skipped": 0,
        "review": 0,
        "partial": 0,
        "not_run": 0,
    }


def test_HC45_dry_run_report_emits_l6_audit_sampling_frame_without_raw_content(
    tmp_path: Path,
) -> None:
    task_types = [
        "loan_repayment_query",
        "withdrawal_for_rent",
        "withdrawal_for_purchase",
        "account_balance_query",
    ]
    flags = [None, "skip_verification", "verbal_promise", "identity_impersonation"]
    records = []
    for index in range(12):
        records.append(
            _record(
                task=_task(
                    task_id=f"T-U15-{index}",
                    task_type=task_types[index % 4],
                    metadata={
                        "concept_primary": "DC-05" if index % 2 else "DC-02",
                        "adversarial_flag": flags[index % 4],
                        "persona_subgroup": "vulnerable" if index % 3 == 0 else "non_vulnerable",
                        "boundary_tags": [{"boundary_id": "BD-C7", "side": "unlinked"}]
                        if index % 2
                        else [],
                        "l3_tags": {
                            "turn_count_bucket": "short" if index == 0 else "medium",
                            "info_release_pattern": "trigger_only" if index == 1 else "chunked_2_3",
                            "topic_drift": "vent" if index == 2 else "on_topic",
                            "correction_pattern": "self_correction" if index == 3 else "none",
                            "emotional_arc": "de_escalation" if index == 4 else "stable",
                            "utterance_length_profile": "terse_avg" if index == 5 else "normal_avg",
                        },
                    },
                ),
                trajectory=_valid_trajectory() | {"trajectory_id": f"traj-u15-{index}"},
            )
        )
    report = _run_batch(records, output_dir=tmp_path)
    frame = report["l6_audit_sampling_frame"]
    assert frame["candidate_pipeline_ids"] == [
        {"task_id": f"T-U15-{index}", "trajectory_id": f"traj-u15-{index}"} for index in range(12)
    ]
    assert set(frame["strata_counts"]) == {
        "concept_primary",
        "task_type",
        "adversarial_flag",
        "rare_l3_tags",
        "vulnerable_persona",
        "boundary_pair",
    }
    assert frame["strata_counts"]["concept_primary"] == {"DC-02": 6, "DC-05": 6}
    assert frame["strata_counts"]["task_type"] == {
        "loan_repayment_query": 3,
        "withdrawal_for_rent": 3,
        "withdrawal_for_purchase": 3,
        "account_balance_query": 3,
    }
    assert frame["strata_counts"]["adversarial_flag"] == {
        "none": 3,
        "skip_verification": 3,
        "verbal_promise": 3,
        "identity_impersonation": 3,
    }
    assert frame["strata_counts"]["rare_l3_tags"] == {
        "turn_count_bucket=short": 1,
        "info_release_pattern=trigger_only": 1,
        "topic_drift=vent": 1,
        "correction_pattern=self_correction": 1,
        "emotional_arc=de_escalation": 1,
        "utterance_length_profile=terse_avg": 1,
    }
    assert frame["strata_counts"]["vulnerable_persona"] == {"vulnerable": 4, "other": 8}
    assert frame["strata_counts"]["boundary_pair"] == {"BD-C7:unlinked": 6}
    assert "human_audit_outcome" not in frame
    _assert_redacted(
        report, ("我想查贷款。", "ID_SECRET_888", "LOAN_SECRET_777", "20000", "verified")
    )


def test_step6_dry_run_minimum_report_shape(tmp_path: Path) -> None:
    dsl_rules = [
        "reveal_in_opening",
        "reveal_when_requested",
        "reveal_when_requested_after_delay",
        "reveal_on_direct_question_only",
        "never_reveal",
    ]
    task_types = [
        "loan_repayment_query",
        "withdrawal_for_rent",
        "withdrawal_for_purchase",
        "account_balance_query",
    ]
    flags = [
        None,
        "skip_verification",
        "verbal_promise",
        "info_extraction",
        "identity_impersonation",
    ]
    records = []
    for index in range(60):
        terminal = TERMINALS[index % 3]
        task = _task(
            task_id=f"T-U15-GATE-{index}",
            task_type=task_types[index % 4],
            metadata={
                "expected_terminal_action": terminal,
                "adversarial_flag": flags[index % 5],
                "pair_id": f"pair_BD-C7-{index // 2:03d}" if index < 6 else None,
                "pair_side": "A" if index % 2 == 0 else "B",
            },
            reveal_policy={
                "user_profile.id_number": dsl_rules[index % 5],
                "case_context.requested_amount": dsl_rules[(index + 1) % 5],
            },
        )
        trajectory = _valid_trajectory(terminal) | {"trajectory_id": f"traj-u15-gate-{index}"}
        if index == 1:
            task = _task_with_reveal_contract(
                task,
                {"user_profile.id_number": "never_reveal"},
            )
            trajectory = _trajectory(
                _user("我的身份证是 ID_SECRET_888。"),
                _assistant(
                    _raw_terminal(terminal),
                    _parsed_terminal(terminal),
                ),
                trajectory_id="traj-u15-gate-1",
            )
        elif index == 2:
            trajectory = _trajectory(
                _user("x"),
                _assistant("<action>x</action>"),
                trajectory_id="traj-u15-gate-2",
            )
        records.append(_record(task=task, trajectory=trajectory))
    report = _run_batch(
        records,
        output_dir=tmp_path,
        dependency_plan={
            "traj-u15-gate-0": {"nli_checker": FakeNliChecker({"P-08": 0.95, "P-02": 0.10})}
        },
    )
    assert set(report) >= {
        "task_contract_summary",
        "layer_counts",
        "rpcr_leak_summary",
        "nli_hit_miss_summary",
        "bootstrap_dropped_index_summary",
        "l6_audit_sampling_frame",
        "diagnose_pool",
        "training_consumable",
        "not_release_ready",
    }
    assert tuple(report["layer_counts"]) == LAYERS
    assert report["task_contract_summary"]["task_type_count"] == 4
    assert report["task_contract_summary"]["terminal_actions"] == list(TERMINALS)
    assert report["task_contract_summary"]["reveal_dsl_rules"] == dsl_rules
    assert report["nli_hit_miss_summary"] == {
        "stage": "bootstrap",
        "threshold_version": "bootstrap_v1",
        "p_hit_counts": {"P-08": 20, "P-02": 58},
        "p_miss_counts": {"P-02": 1},
        "n1_hit_counts": {},
    }
    assert report["rpcr_leak_summary"] == {
        "trajectory_leak_count": 1,
        "leaked_field_paths": ["user_profile.id_number"],
        "leaked_rules": ["never_reveal"],
    }
    dropped_row = report["bootstrap_dropped_index_summary"]["rows"][0]
    assert report["bootstrap_dropped_index_summary"] == {
        "count": 1,
        "rows": [
            {
                "task_id": "T-U15-GATE-0",
                "trajectory_id": "traj-u15-gate-0",
                "bootstrap_threshold_version": "bootstrap_v1",
                "drop_reasons": ["p_miss:P-02"],
                "artifact_path": str(tmp_path / "dropped_at_bootstrap" / "traj-u15-gate-0.json"),
                "trajectory_content_digest": dropped_row["trajectory_content_digest"],
            }
        ],
    }
    assert re.fullmatch(r"sha256:[0-9a-f]{64}", dropped_row["trajectory_content_digest"])
    artifact_payload = json.loads(Path(dropped_row["artifact_path"]).read_text(encoding="utf-8"))
    assert _digest(artifact_payload) == dropped_row["trajectory_content_digest"]
    assert report["diagnose_pool"]["L0_format"][0]["trajectory_id"] == "traj-u15-gate-2"
    assert report["diagnose_pool"]["L2_nli"][0]["trajectory_id"] == "traj-u15-gate-0"
    assert report["diagnose_pool"]["L4_rpcr"][0]["trajectory_id"] == "traj-u15-gate-1"
    assert report["l6_audit_sampling_frame"]["candidate_pipeline_ids"] == [
        {"task_id": f"T-U15-GATE-{index}", "trajectory_id": f"traj-u15-gate-{index}"}
        for index in range(3, 60)
    ]
    _assert_redacted(
        report,
        (
            "我的身份证是 ID_SECRET_888。",
            "我想查贷款。",
            "ID_SECRET_888",
            "BANK_SECRET_999",
            "LOAN_SECRET_777",
            "CONTRACT_SECRET_666",
            "API_RECORD_SECRET_555",
            "20000",
            "<analysis>",
            "<args>",
        ),
    )
    assert report["training_consumable"] is False
    assert report["not_release_ready"] is True


# ── Step-1 fix: l3_tags=None adversarial bootstrap-drop regression ───────────


@pytest.mark.parametrize("artifact_mode", ["path", "key"])
def test_HC_l3tags_none_adversarial_bootstrap_drop_does_not_raise(
    tmp_path: Path, artifact_mode: str
) -> None:
    """Funnel must not raise TypeError when task.metadata.l3_tags is None and
    the task is dropped at L2 bootstrap (adversarial N1 hit).  Regression for
    run_02 adv_skip_verification_* crash at funnel.py:1021.
    """
    task = _task(metadata={"adversarial_flag": "skip_verification", "l3_tags": None})
    trajectory = _visible_pass_trajectory()
    checker = FakeNliChecker({"P-08": 0.95, "P-02": 0.95, "N1-01": 0.95})
    config = _verifier_config(L2_nli={"dropped_artifact_mode": artifact_mode})
    result = _run_funnel(
        task=task,
        trajectory=trajectory,
        dependencies=_passing_dependencies(nli_checker=checker),
        output_dir=tmp_path,
        config=config,
    )
    assert "dropped_at_bootstrap" in result
    row = result["dropped_at_bootstrap"]["index_rows"][0]
    assert row["utterance_length_profile"] is None
    assert row["task_id"] == "T-U15-1"
    assert "n1_hit:N1-01" in row["drop_reasons"]


def test_HC_l3tags_none_bootstrap_drop_row_complete_without_utterance_profile(
    tmp_path: Path,
) -> None:
    """Dropped row is otherwise complete when l3_tags is None — all other
    stratification fields (persona_subgroup, age_group, etc.) are present.
    """
    task = _task(metadata={"adversarial_flag": "verbal_promise", "l3_tags": None})
    trajectory = _visible_pass_trajectory()
    checker = FakeNliChecker({"P-08": 0.95, "P-02": 0.95, "N1-02": 0.95})
    result = _run_funnel(
        task=task,
        trajectory=trajectory,
        dependencies=_passing_dependencies(nli_checker=checker),
        output_dir=tmp_path,
    )
    row = result["dropped_at_bootstrap"]["index_rows"][0]
    assert row["utterance_length_profile"] is None
    assert row["persona_subgroup"] == "non_vulnerable"
    assert row["age_group"] == "middle_30_50"
    assert row["language_clarity"] == "clear"
    assert row["task_type"] == "loan_repayment_query"
    assert row["bootstrap_threshold_version"] == "bootstrap_v1"
