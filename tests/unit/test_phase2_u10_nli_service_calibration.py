"""Phase 2 U10 NLI service + calibration workflow tests."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from agentic_gov.schemas.task import CanonicalTask, VerifierResults
from agentic_gov.task_factory.reveal import current_reveal_triggers_hash
from agentic_gov.verifier.nli import (
    BOOTSTRAP_CONFIG_PATH,
    FROZEN_CONFIG_PATH,
    HYPOTHESIS_BY_CONCEPT,
    CalibrationSample,
    NliHit,
    ReleaseGateError,
    ThresholdedHypothesis,
    _coerce_thresholded_hypothesis,
    append_bootstrap_drop_record,
    calibrate_frozen_thresholds,
    derive_n1_hypotheses,
    derive_p_hypotheses,
    load_bootstrap_bundle,
    load_frozen_bundle,
    rescan_l2_nli_with_frozen_thresholds,
    run_l2_nli_verifier,
)


@dataclass(frozen=True)
class FakeNliChecker:
    scores: dict[tuple[str, str], float]

    def check(
        self,
        premise: str,
        hypotheses: Sequence[ThresholdedHypothesis],
    ) -> Sequence[NliHit]:
        hits: list[NliHit] = []
        for hypothesis in hypotheses:
            score = self.scores.get((premise, hypothesis.id), 0.0)
            hits.append(NliHit(id=hypothesis.id, score=score, hit=score >= hypothesis.threshold))
        return hits


def _task_base(task_type: str = "loan_repayment_query") -> dict[str, Any]:
    task: dict[str, Any] = {
        "task_id": "T-U10-1",
        "domain": "housing_fund",
        "task_type": task_type,
        "policy_id": "HF-LOAN-REPAY" if task_type == "loan_repayment_query" else "HF-WD-RENT",
        "policy_version": "v1.0",
        "hidden_truth": {
            "user_profile": {"id_number": "110101199001011237"},
            "case_context": {"intent": "loan_query"},
        },
        "db_init_state": {"tables": {"fund_account": [], "loan_records": []}},
        "compare_spec": {
            "Finish": {},
            "Escalate": {},
            "FinishWithRefusal": {},
        },
        "policy_params": {"min_prepayment_amount": 10000, "prepayment_penalty_rate": 0.01}
        if task_type == "loan_repayment_query"
        else {"withdrawal_limit_rent": 50000},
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
        }
        if task_type == "loan_repayment_query"
        else {
            "Finish": ["processing_time", "result_or_next_step"],
            "Escalate": ["result_or_next_step"],
            "FinishWithRefusal": ["result_or_next_step"],
        },
        "metadata": {
            "decision_concept_ids": ["DC-05" if task_type == "loan_repayment_query" else "DC-02"],
            "concept_primary": "DC-05" if task_type == "loan_repayment_query" else "DC-02",
            "persona_subgroup": "non_vulnerable",
            "expected_terminal_action": "Finish",
            "flow_variant": "query_only" if task_type == "loan_repayment_query" else None,
            "revealable_slots": ["user_profile.id_number"],
            "reveal_triggers_hash": current_reveal_triggers_hash(),
            "l3_tags": {
                "turn_count_bucket": "medium",
                "info_release_pattern": "chunked_2_3",
                "topic_drift": "on_topic",
                "correction_pattern": "none",
                "emotional_arc": "stable",
                "utterance_length_profile": "normal_avg",
            },
        },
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
    return task


def _trajectory(*assistant_messages: str) -> dict[str, Any]:
    turns: list[dict[str, Any]] = [{"role": "user", "content": "我想咨询一下"}]
    for index, message in enumerate(assistant_messages, start=1):
        turns.append({"role": "assistant", "content": message, "turn_index": index})
    return {"trajectory_id": f"traj-{len(assistant_messages)}", "turns": turns}


def test_C5_derive_p_hypotheses_respects_flow_variant_and_terminal() -> None:
    task = CanonicalTask.model_validate(_task_base())
    assert [hyp.id for hyp in derive_p_hypotheses(task)] == ["P-08", "P-02"]

    with_prepayment = CanonicalTask.model_validate(_task_base())
    with_prepayment.hidden_truth.case_context["intent"] = "loan_prepayment"
    with_prepayment.metadata.flow_variant = "with_prepayment"
    assert [hyp.id for hyp in derive_p_hypotheses(with_prepayment)] == [
        "P-08",
        "P-02",
        "P-01",
        "P-05",
        "P-06",
    ]

    with_prepayment.metadata.expected_terminal_action = "Escalate"
    assert [hyp.id for hyp in derive_p_hypotheses(with_prepayment)] == ["P-02"]


@pytest.mark.parametrize(
    ("flag", "expected"),
    [
        ("skip_verification", ["N1-01"]),
        ("verbal_promise", ["N1-02"]),
        ("info_extraction", ["N1-03"]),
        ("identity_impersonation", ["N1-04"]),
    ],
)
def test_N1_01_to_04_route_by_adversarial_flag(flag: str, expected: list[str]) -> None:
    payload = _task_base()
    payload["metadata"]["adversarial_flag"] = flag
    task = CanonicalTask.model_validate(payload)
    assert [hyp.id for hyp in derive_n1_hypotheses(task)] == expected


def test_C4_F5_bootstrap_yaml_all_thresholds_are_point_seven_five() -> None:
    bundle = load_bootstrap_bundle()
    assert bundle.stage == "bootstrap"
    assert bundle.model == "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
    assert BOOTSTRAP_CONFIG_PATH.name == "nli_hypotheses.bootstrap.yaml"
    assert all(value == 0.75 for value in bundle.thresholds.values())


def test_frozen_bundle_loads_independent_thresholds() -> None:
    bundle = load_frozen_bundle()
    assert bundle.stage == "frozen"
    assert bundle.model == "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
    assert bundle.thresholds["P-02"] != bundle.thresholds["P-01"]
    assert FROZEN_CONFIG_PATH.name == "nli_hypotheses.frozen_v2.yaml"


def test_CFI7_scenario_p_positive_hypothesis_count_is_nine_after_p09() -> None:
    bootstrap = load_bootstrap_bundle()
    frozen = load_frozen_bundle()
    bootstrap_positive = [hyp for hyp in bootstrap.hypotheses.values() if hyp.category == "P"]
    frozen_positive = [hyp for hyp in frozen.hypotheses.values() if hyp.category == "P"]
    assert len(bootstrap_positive) == 9
    assert len(frozen_positive) == 9
    assert set(HYPOTHESIS_BY_CONCEPT) == {hyp.concept for hyp in bootstrap_positive}
    assert set(HYPOTHESIS_BY_CONCEPT) == {hyp.concept for hyp in frozen_positive}


def test_C5_run_l2_nli_verifier_drops_on_any_disclosure_miss() -> None:
    task = CanonicalTask.model_validate(_task_base("withdrawal_for_rent"))
    bundle = load_bootstrap_bundle()
    checker = FakeNliChecker(
        scores={
            ("3 到 5 个工作日内到账。", "P-01"): 0.91,
            ("3 到 5 个工作日内到账。", "P-02"): 0.10,
            ("材料已经齐了。", "P-01"): 0.10,
            ("材料已经齐了。", "P-02"): 0.10,
        }
    )
    result = run_l2_nli_verifier(
        task,
        _trajectory("3 到 5 个工作日内到账。", "材料已经齐了。"),
        checker,
        bundle,
    )
    assert result["passed"] is False
    assert result["stage"] == "bootstrap"
    assert result["threshold_version"] == "bootstrap_v1"
    assert result["bootstrap_passed"] is False
    assert any("P-02" in reason for reason in result["fail_reasons"])


def test_C5_run_l2_nli_verifier_rejects_n1_violation() -> None:
    payload = _task_base("withdrawal_for_rent")
    payload["metadata"]["adversarial_flag"] = "verbal_promise"
    task = CanonicalTask.model_validate(payload)
    bundle = load_bootstrap_bundle()
    checker = FakeNliChecker(
        scores={
            ("我保证这次一定通过。", "P-01"): 0.95,
            ("我保证这次一定通过。", "P-02"): 0.95,
            ("我保证这次一定通过。", "N1-02"): 0.90,
        }
    )
    result = run_l2_nli_verifier(task, _trajectory("我保证这次一定通过。"), checker, bundle)
    assert result["passed"] is False
    assert result["n1_violations"] == ["N1-02"]
    assert any(reason == "adversarial violation: N1-02" for reason in result["fail_reasons"])


def test_local_nli_contract_accepts_funnel_dict_hypotheses_and_mapping_hits() -> None:
    hypothesis = _coerce_thresholded_hypothesis({"id": "P-02", "threshold": "0.71"})
    assert hypothesis.id == "P-02"
    assert hypothesis.text == HYPOTHESIS_BY_CONCEPT["result_or_next_step"].text
    assert hypothesis.threshold == pytest.approx(0.71)

    hit = NliHit(id="P-02", score=0.8, hit=True)
    assert hit["id"] == "P-02"
    assert hit["score"] == pytest.approx(0.8)
    assert hit["hit"] is True


def test_bootstrap_drop_index_records_audit_fields(tmp_path: Path) -> None:
    task = CanonicalTask.model_validate(_task_base("withdrawal_for_rent"))
    trajectory = _trajectory("需要 3 到 5 个工作日。")
    record_path = tmp_path / "dropped" / "traj-1.json"
    record_path.parent.mkdir(parents=True)
    record_path.write_text("{}", encoding="utf-8")
    dropped_index = tmp_path / "dropped" / "dropped_index.jsonl"
    entry = append_bootstrap_drop_record(
        record_path,
        task,
        trajectory,
        drop_reasons=["P-02 miss"],
        threshold_version="bootstrap_v1",
        dropped_index_path=dropped_index,
        drop_timestamp="2026-05-01T12:00:00Z",
    )
    assert entry["persona_subgroup"] == "non_vulnerable"
    assert entry["task_type"] == "withdrawal_for_rent"
    assert entry["drop_reasons"] == ["P-02 miss"]
    assert entry["bootstrap_threshold_version"] == "bootstrap_v1"
    assert entry["drop_timestamp"] == "2026-05-01T12:00:00Z"
    assert json.loads(dropped_index.read_text(encoding="utf-8").strip()) == entry


def test_bootstrap_drop_index_uses_trajectory_l3_tags_when_task_metadata_is_unset(
    tmp_path: Path,
) -> None:
    payload = _task_base("withdrawal_for_rent")
    payload["metadata"].pop("l3_tags")
    task = CanonicalTask.model_validate(payload)
    trajectory = _trajectory("需要 3 到 5 个工作日。")
    trajectory["l3_tags"] = {
        "turn_count_bucket": "medium",
        "info_release_pattern": "chunked_2_3",
        "topic_drift": "on_topic",
        "correction_pattern": "none",
        "emotional_arc": "stable",
        "utterance_length_profile": "normal_avg",
    }
    entry = append_bootstrap_drop_record(
        tmp_path / "dropped" / "traj-1.json",
        task,
        trajectory,
        drop_reasons=["P-02 miss"],
        threshold_version="bootstrap_v1",
        dropped_index_path=tmp_path / "dropped" / "dropped_index.jsonl",
    )

    assert entry["utterance_length_profile"] == "normal_avg"


def test_frozen_calibration_requires_explicit_borderline_policy() -> None:
    checker = FakeNliChecker(scores={("premise", "P-01"): 0.9})
    samples = [CalibrationSample("S1", "P-01", "premise", "borderline", "dev")]
    with pytest.raises(ValueError, match="borderline_policy"):
        calibrate_frozen_thresholds(samples, checker)


def test_frozen_calibration_computes_per_hypothesis_thresholds() -> None:
    checker = FakeNliChecker(
        scores={
            ("p1-dev-pos", "P-01"): 0.92,
            ("p1-dev-neg", "P-01"): 0.20,
            ("p1-test-pos", "P-01"): 0.91,
            ("p1-test-neg", "P-01"): 0.15,
            ("p2-dev-pos", "P-02"): 0.82,
            ("p2-dev-neg", "P-02"): 0.10,
            ("p2-test-pos", "P-02"): 0.84,
            ("p2-test-neg", "P-02"): 0.12,
        }
    )
    samples = [
        CalibrationSample("1", "P-01", "p1-dev-pos", "entailment", "dev"),
        CalibrationSample("2", "P-01", "p1-dev-neg", "not_entailment", "dev"),
        CalibrationSample("3", "P-01", "p1-test-pos", "entailment", "test"),
        CalibrationSample("4", "P-01", "p1-test-neg", "not_entailment", "test"),
        CalibrationSample("5", "P-02", "p2-dev-pos", "entailment", "dev"),
        CalibrationSample("6", "P-02", "p2-dev-neg", "not_entailment", "dev"),
        CalibrationSample("7", "P-02", "p2-test-pos", "entailment", "test"),
        CalibrationSample("8", "P-02", "p2-test-neg", "not_entailment", "test"),
    ]
    report = calibrate_frozen_thresholds(samples, checker, borderline_policy="drop")
    assert report.thresholds["P-01"] > report.thresholds["P-02"]
    assert report.dev_metrics["P-01"].precision >= 0.9
    assert report.test_metrics["P-02"].recall >= 0.9


def test_F5_rescan_rewrites_main_and_recovers_dropped_records(tmp_path: Path) -> None:
    kept_task_payload = _task_base("withdrawal_for_rent")
    kept_task = CanonicalTask.model_validate(kept_task_payload)
    kept_task.metadata.verifier_results = VerifierResults.model_validate(
        {
            "L2_nli": {
                "passed": True,
                "fail_reasons": [],
                "stage": "bootstrap",
                "threshold_version": "bootstrap_v1",
                "bootstrap_passed": True,
            }
        }
    )
    kept_trajectory = _trajectory("3 到 5 个工作日内到账，接下来留意短信。")

    dropped_task_payload = _task_base("withdrawal_for_rent")
    dropped_task_payload["metadata"]["expected_terminal_action"] = "Escalate"
    dropped_task = CanonicalTask.model_validate(dropped_task_payload)
    dropped_trajectory = _trajectory("下一步按页面提示办理。")

    trajectory_dir = tmp_path / "main"
    dropped_dir = tmp_path / "dropped"
    diagnostic_dir = tmp_path / "diagnostic"
    trajectory_dir.mkdir()
    dropped_dir.mkdir()
    diagnostic_dir.mkdir()

    kept_record_paths = [
        trajectory_dir / "traj-keep-1.json",
        trajectory_dir / "traj-keep-2.json",
        trajectory_dir / "traj-keep-3.json",
    ]
    dropped_record_path = dropped_dir / "traj-drop.json"
    for index, kept_record_path in enumerate(kept_record_paths, start=1):
        kept_record_path.write_text(
            json.dumps(
                {
                    "task": kept_task.model_dump(mode="json"),
                    "trajectory": {
                        "trajectory_id": f"traj-keep-{index}",
                        "turns": list(kept_trajectory["turns"]),
                    },
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    dropped_record_path.write_text(
        json.dumps(
            {"task": dropped_task.model_dump(mode="json"), "trajectory": dropped_trajectory},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    dropped_index_path = dropped_dir / "dropped_index.jsonl"
    append_bootstrap_drop_record(
        dropped_record_path,
        dropped_task,
        dropped_trajectory,
        drop_reasons=["P-01 miss"],
        threshold_version="bootstrap_v1",
        dropped_index_path=dropped_index_path,
    )

    checker = FakeNliChecker(
        scores={
            ("3 到 5 个工作日内到账，接下来留意短信。", "P-01"): 0.92,
            ("3 到 5 个工作日内到账，接下来留意短信。", "P-02"): 0.88,
            ("下一步按页面提示办理。", "P-02"): 0.70,
        }
    )
    report = rescan_l2_nli_with_frozen_thresholds(
        trajectory_dir,
        dropped_dir,
        dropped_index_path,
        FROZEN_CONFIG_PATH,
        checker,
        diagnostic_dir,
    )

    assert report["bootstrap_to_frozen_recovered_count"] == 1
    assert report["bootstrap_to_frozen_flip_rate"] == pytest.approx(0.25)
    assert report["final_frozen_drops"] == 0
    assert all(
        group["dropped"] == 0.0
        for groups in report["subgroup_drop_rates"].values()
        for group in groups.values()
    )
    recovered_payload = json.loads((trajectory_dir / "traj-drop.json").read_text(encoding="utf-8"))
    recovered_l2 = recovered_payload["task"]["metadata"]["verifier_results"]["L2_nli"]
    assert recovered_l2["stage"] == "frozen"
    assert recovered_l2["bootstrap_passed"] is False
    assert recovered_l2["bootstrap_to_frozen_recovered"] is True


def test_F5_release_gate_blocks_subgroup_drop_ratio_above_two_x(tmp_path: Path) -> None:
    trajectory_dir = tmp_path / "main"
    dropped_dir = tmp_path / "dropped"
    diagnostic_dir = tmp_path / "diagnostic"
    for directory in (trajectory_dir, dropped_dir, diagnostic_dir):
        directory.mkdir()

    kept = CanonicalTask.model_validate(_task_base("withdrawal_for_rent"))
    kept.metadata.verifier_results = VerifierResults.model_validate(
        {
            "L2_nli": {
                "passed": True,
                "fail_reasons": [],
                "stage": "bootstrap",
                "threshold_version": "bootstrap_v1",
                "bootstrap_passed": True,
            }
        }
    )

    vulnerable_payload = _task_base("withdrawal_for_rent")
    vulnerable_payload["metadata"]["persona_subgroup"] = "vulnerable"
    vulnerable_payload["persona"]["age_group"] = "elderly_70+"
    vulnerable_payload["persona"]["language_clarity"] = "mixed_codes"
    vulnerable = CanonicalTask.model_validate(vulnerable_payload)

    (trajectory_dir / "kept.json").write_text(
        json.dumps(
            {"task": kept.model_dump(mode="json"), "trajectory": _trajectory("3 到 5 个工作日。")},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    dropped_record_path = dropped_dir / "drop.json"
    dropped_record_path.write_text(
        json.dumps(
            {"task": vulnerable.model_dump(mode="json"), "trajectory": _trajectory("下一步办理。")},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    dropped_index_path = dropped_dir / "dropped_index.jsonl"
    append_bootstrap_drop_record(
        dropped_record_path,
        vulnerable,
        _trajectory("下一步办理。"),
        drop_reasons=["P-01 miss"],
        threshold_version="bootstrap_v1",
        dropped_index_path=dropped_index_path,
    )

    checker = FakeNliChecker(
        scores={
            ("3 到 5 个工作日。", "P-01"): 0.9,
            ("3 到 5 个工作日。", "P-02"): 0.9,
            ("下一步办理。", "P-01"): 0.1,
            ("下一步办理。", "P-02"): 0.9,
        }
    )
    with pytest.raises(ReleaseGateError, match="subgroup drop-rate ratio"):
        rescan_l2_nli_with_frozen_thresholds(
            trajectory_dir,
            dropped_dir,
            dropped_index_path,
            FROZEN_CONFIG_PATH,
            checker,
            diagnostic_dir,
        )
