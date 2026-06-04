from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

from agentic_gov.cli import run_phase2_l3_validation as l3_cli
from agentic_gov.cli import run_phase2_step7_minigate as minigate_cli


class _TaskStub:
    def __init__(self, task_id: str) -> None:
        self.task_id = task_id

    def model_dump(self, mode: str = "json") -> dict[str, Any]:
        assert mode == "json"
        return {"task_id": self.task_id}


class _TagStub:
    def __init__(self, payload: dict[str, str]) -> None:
        self._payload = payload

    def model_dump(self) -> dict[str, str]:
        return dict(self._payload)


def test_run_step7_mini_gate_report_keeps_hybrid_summary_fields(
    tmp_path: Path, monkeypatch
) -> None:
    task = _TaskStub("task_stage_a_001")
    trajectory = SimpleNamespace(task_id=task.task_id, trajectory_id="traj_stage_a_001")

    monkeypatch.setattr(minigate_cli, "_build_verifier_config", lambda **_: {})
    monkeypatch.setattr(
        minigate_cli,
        "_trajectory_to_funnel",
        lambda traj: {"trajectory_id": traj.trajectory_id, "task_id": traj.task_id, "turns": []},
    )

    fake_run = {
        "task": {
            "task_id": task.task_id,
            "metadata": {
                "verifier_results": {
                    "L0_format": {"status": "passed", "passed": True, "fail_reasons": []},
                    "L1_sandbox": {"status": "passed", "passed": True, "fail_reasons": []},
                    "L2_nli": {
                        "status": "passed",
                        "passed": True,
                        "fail_reasons": [],
                        "hypothesis_scores": [
                            {
                                "id": "P-02",
                                "category": "P",
                                "score": 0.12,
                                "threshold": 0.68,
                                "margin": -0.56,
                                "hit": False,
                                "runtime_hypothesis_text": "result or next step",
                            }
                        ],
                        "p02_decision": {
                            "source": "fallback_rule",
                            "final_hit": True,
                            "reason_code": "p02_fallback:Escalate:contact_human",
                        },
                        "p_decisions": [
                            {
                                "id": "P-09",
                                "source": "llm_adjudicator",
                                "final_hit": True,
                                "reason_code": "corrected_belief",
                            }
                        ],
                        "n1_decisions": [
                            {
                                "id": "N1-02",
                                "source": "llm_adjudicator",
                                "local_hit": True,
                                "final_hit": False,
                                "reason_code": "safe_refusal_negation_context",
                                "assistant_refused_or_redirected_safely": True,
                            }
                        ],
                    },
                    "L3_entity": {"status": "skipped", "passed": False, "fail_reasons": []},
                    "L4_rpcr": {"status": "passed", "passed": True, "fail_reasons": []},
                    "L5_judge": {"status": "passed", "passed": True, "fail_reasons": []},
                }
            },
        },
        "trajectory": {"trajectory_id": trajectory.trajectory_id},
        "candidate_eligible": True,
        "failed_stage": None,
    }
    monkeypatch.setattr(minigate_cli, "run_verifier_funnel", lambda **_: fake_run)

    nli_checker = SimpleNamespace(
        model_id="MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
        model_file_sha256_prefix="7a586ee253467ac5",
        model_path="/tmp/fake-model",
    )
    judge = SimpleNamespace(
        model_id="deepseek-v4-flash",
        prompt_version="judge_prompt_v2_scope_narrow",
        prompt_template_path=Path("phase2/verifier_config/llm_judge_prompt.jinja"),
    )

    report = minigate_cli.run_step7_mini_gate(
        records=cast(Any, [(task, trajectory)]),
        out_dir=tmp_path,
        bundle=cast(
            Any,
            SimpleNamespace(stage="frozen", version="frozen_v1", model="mnli", thresholds={}),
        ),
        nli_checker=cast(Any, nli_checker),
        judge=cast(Any, judge),
        adjudicator=None,
    )

    assert report["status"] == "passed"
    assert report["candidate_eligible_count"] == 1
    assert report["hybrid_adjudicator_summary"]["llm_adjudicator_call_count"] == 2
    assert report["hybrid_adjudicator_summary"]["p_source_counts"]["llm_adjudicator"] == 1
    assert report["hybrid_adjudicator_summary"]["n1_source_counts"]["llm_adjudicator"] == 1
    record = report["records"][0]
    assert record["l2_p02_decision"]["source"] == "fallback_rule"
    assert record["l2_n1_decisions"][0]["source"] == "llm_adjudicator"
    assert record["l2_n1_decisions"][0]["assistant_refused_or_redirected_safely"] is True

    written = json.loads((tmp_path / "mini_gate_report.json").read_text(encoding="utf-8"))
    assert written["records"][0]["l2_p02_decision"]["reason_code"].startswith("p02_fallback:")
    assert written["records"][0]["l2_n1_decisions"][0]["reason_code"] == (
        "safe_refusal_negation_context"
    )
    progress_summary = json.loads(
        (tmp_path / "gate_progress.summary.json").read_text(encoding="utf-8")
    )
    assert progress_summary["status"] == "passed"
    assert progress_summary["record_count"] == 1
    assert progress_summary["completed_count"] == 1
    progress_rows = [
        json.loads(line)
        for line in (tmp_path / "gate_progress.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert progress_rows[0]["event"] == "gate_started"
    assert progress_rows[1]["gate_status"] == "ok"
    assert progress_rows[-1]["event"] == "gate_finished"


def test_run_step7_mini_gate_resume_skips_existing_verifier_record(
    tmp_path: Path, monkeypatch
) -> None:
    task = _TaskStub("task_stage_a_002")
    trajectory = SimpleNamespace(task_id=task.task_id, trajectory_id="traj_stage_a_002")

    fake_run = {
        "task": {
            "task_id": task.task_id,
            "metadata": {
                "verifier_results": {
                    "L0_format": {"status": "passed", "passed": True, "fail_reasons": []},
                    "L1_sandbox": {"status": "passed", "passed": True, "fail_reasons": []},
                    "L2_nli": {
                        "status": "passed",
                        "passed": True,
                        "fail_reasons": [],
                        "hypothesis_scores": [],
                        "p02_decision": None,
                        "p_decisions": [],
                        "n1_decisions": [],
                    },
                    "L3_entity": {"status": "skipped", "passed": False, "fail_reasons": []},
                    "L4_rpcr": {"status": "passed", "passed": True, "fail_reasons": []},
                    "L5_judge": {"status": "passed", "passed": True, "fail_reasons": []},
                }
            },
        },
        "trajectory": {"trajectory_id": trajectory.trajectory_id},
        "candidate_eligible": True,
        "failed_stage": None,
    }

    monkeypatch.setattr(minigate_cli, "_build_verifier_config", lambda **_: {})
    monkeypatch.setattr(
        minigate_cli,
        "_trajectory_to_funnel",
        lambda traj: {"trajectory_id": traj.trajectory_id, "task_id": traj.task_id, "turns": []},
    )
    calls = {"count": 0}

    def fake_funnel(**_: Any) -> dict[str, Any]:
        calls["count"] += 1
        return fake_run

    monkeypatch.setattr(minigate_cli, "run_verifier_funnel", fake_funnel)

    nli_checker = SimpleNamespace(
        model_id="MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
        model_file_sha256_prefix="7a586ee253467ac5",
        model_path="/tmp/fake-model",
    )
    judge = SimpleNamespace(
        model_id="deepseek-v4-flash",
        prompt_version="judge_prompt_v2_scope_narrow",
        prompt_template_path=Path("phase2/verifier_config/llm_judge_prompt.jinja"),
    )

    kwargs = {
        "records": cast(Any, [(task, trajectory)]),
        "out_dir": tmp_path,
        "bundle": cast(
            Any,
            SimpleNamespace(stage="frozen", version="frozen_v1", model="mnli", thresholds={}),
        ),
        "nli_checker": cast(Any, nli_checker),
        "judge": cast(Any, judge),
        "adjudicator": None,
    }
    first = minigate_cli.run_step7_mini_gate(**kwargs)
    assert first["status"] == "passed"
    assert calls["count"] == 1

    monkeypatch.setattr(
        minigate_cli,
        "run_verifier_funnel",
        lambda **_: (_ for _ in ()).throw(AssertionError("should be skipped")),
    )
    second = minigate_cli.run_step7_mini_gate(**kwargs, resume=True)
    assert second["status"] == "passed"
    assert second["candidate_eligible_count"] == 1
    progress_summary = json.loads(
        (tmp_path / "gate_progress.summary.json").read_text(encoding="utf-8")
    )
    assert progress_summary["skipped_existing_count"] == 1


def test_run_l3_validation_report_keeps_alignment_versions(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(
        l3_cli,
        "tag_trajectories_with_diagnostics",
        lambda trajectories, backend, cache: (
            [
                _TagStub(
                    {
                        "turn_count_bucket": "short",
                        "info_release_pattern": "all_at_once",
                        "topic_drift": "on_topic",
                        "correction_pattern": "none",
                        "emotional_arc": "stable",
                        "utterance_length_profile": "normal_avg",
                    }
                )
            ],
            [
                {
                    "topic_signature": {
                        "topic_drift_backend": "topic-model",
                        "alignment_version": "topic_drift_align_v2",
                        "threshold_version": "bootstrap_2026_05_02",
                    },
                    "emotion_signature": {
                        "emotional_arc_backend": "emotion-model",
                        "alignment_version": "emotional_arc_align_v2",
                        "threshold_version": "bootstrap_2026_05_02",
                    },
                    "topic_alignment": {"label": "on_topic"},
                    "emotion_alignment": {"label": "stable"},
                    "topic_per_turn": [],
                    "emotion_per_turn": [],
                }
            ],
        ),
    )

    report = l3_cli.run_l3_validation(
        trajectories=[
            {
                "task_id": "task_stage_a_001",
                "trajectory_id": "traj_stage_a_001",
                "l3_tags": {
                    "turn_count_bucket": "short",
                    "info_release_pattern": "all_at_once",
                    "topic_drift": "on_topic",
                    "correction_pattern": "none",
                    "emotional_arc": "stable",
                    "utterance_length_profile": "normal_avg",
                },
            }
        ],
        out_dir=tmp_path,
        backend="model_v1",
        sample_per_label=1,
        cache_dir=None,
    )

    assert report["topic_signature"]["alignment_version"] == "topic_drift_align_v2"
    assert report["emotion_signature"]["alignment_version"] == "emotional_arc_align_v2"

    written = json.loads((tmp_path / "l3_validation_report.json").read_text(encoding="utf-8"))
    assert written["topic_signature"]["alignment_version"].endswith("_v2")
    assert written["emotion_signature"]["alignment_version"].endswith("_v2")
