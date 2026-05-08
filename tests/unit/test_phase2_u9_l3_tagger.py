"""Phase 2 U9 L3 post-hoc tagger contract tests."""

from __future__ import annotations

from agentic_gov.constants import L3_TAG_DIMENSIONS, L3_TAG_VALUE_ENUMS
from agentic_gov.l3_tagger import (
    EMOTIONAL_ARC_BACKEND,
    TARGET_EMOTIONAL_ARC_AUDIT_BACKEND,
    TARGET_EMOTIONAL_ARC_BACKEND,
    TARGET_TOPIC_DRIFT_BACKEND,
    TOPIC_DRIFT_BACKEND,
    annotate_trajectory_payload,
    classifier_backend_versions,
    tag_trajectory,
    validate_l3_tags,
)
from agentic_gov.schemas.trajectory import Trajectory


def test_U9_writes_all_six_l3_tags_with_frozen_enums() -> None:
    trajectory = {
        "trajectory_id": "traj_001",
        "task_id": "task_001",
        "source": "sft_gen",
        "turns": [
            {
                "turn_index": 0,
                "role": "user",
                "content": "我想租房提取，身份证是 110101199001011235。",
            },
            {"turn_index": 1, "role": "assistant", "content": "请问提取金额是多少？"},
            {"turn_index": 2, "role": "user", "content": "金额是 20000 元。"},
        ],
    }
    annotated = annotate_trajectory_payload(trajectory, backend="rules_v1")

    assert set(annotated["l3_tags"]) == set(L3_TAG_DIMENSIONS)
    validate_l3_tags(annotated)
    parsed = Trajectory.model_validate(annotated)
    assert parsed.l3_tags is not None


def test_U9_record_payload_writes_l3_tags_to_task_metadata_and_trajectory() -> None:
    record = {
        "task": {
            "task_id": "task_001",
            "metadata": {
                "decision_concept_ids": ["DC-02"],
                "concept_primary": "DC-02",
            },
        },
        "trajectory": {
            "trajectory_id": "traj_001",
            "task_id": "task_001",
            "source": "sft_gen",
            "turns": [
                {"turn_index": 0, "role": "user", "content": "我想办理租房提取。"},
                {"turn_index": 1, "role": "assistant", "content": "请提供身份证。"},
            ],
        },
    }

    annotated = annotate_trajectory_payload(record, backend="rules_v1")

    trajectory_tags = annotated["trajectory"]["l3_tags"]
    assert set(trajectory_tags) == set(L3_TAG_DIMENSIONS)
    assert annotated["task"]["metadata"]["l3_tags"] == trajectory_tags


def test_U9_rule_tags_cover_turn_count_info_release_correction_and_length() -> None:
    trajectory = {
        "turns": [
            {"turn_index": 0, "role": "user", "content": "我要查公积金。"},
            {"turn_index": 1, "role": "assistant", "content": "请提供身份证。"},
            {"turn_index": 2, "role": "user", "content": "不对，刚才说错了。"},
            {"turn_index": 3, "role": "assistant", "content": "请提供正确身份证。"},
            {"turn_index": 4, "role": "user", "content": "更正为 310115195112092504。"},
            {"turn_index": 5, "role": "assistant", "content": "收到。"},
        ],
    }
    tags = tag_trajectory(trajectory, backend="rules_v1")

    assert tags.turn_count_bucket == "medium"
    assert tags.info_release_pattern == "chunked_2_3"
    assert tags.correction_pattern == "self_correction"
    assert tags.utterance_length_profile in L3_TAG_VALUE_ENUMS["utterance_length_profile"]


def test_U9_topic_drift_and_emotional_arc_are_deterministic_four_value_enum() -> None:
    trajectory = {
        "turns": [
            {"turn_index": 0, "role": "user", "content": "我很急，担心今天办不了公积金提取。"},
            {"turn_index": 1, "role": "assistant", "content": "我来帮您核验。"},
            {"turn_index": 2, "role": "user", "content": "太慢了，我要投诉，真是气死了。"},
            {"turn_index": 3, "role": "assistant", "content": "抱歉，我继续处理。"},
        ],
    }
    first = tag_trajectory(trajectory, backend="rules_v1")
    second = tag_trajectory(trajectory, backend="rules_v1")

    assert first == second
    assert first.topic_drift == "vent"
    assert first.emotional_arc in L3_TAG_VALUE_ENUMS["emotional_arc"]
    assert set(L3_TAG_VALUE_ENUMS["emotional_arc"]) == {
        "stable",
        "rising_anxiety",
        "escalating_frustration",
        "de_escalation",
    }


def test_U9_classifier_backend_versions_are_exposed() -> None:
    # 2026-05-03 (Reviewer A B1): default backend is now model_v1; rules_v1 is
    # only reported when explicitly requested.
    rules_backends = classifier_backend_versions(backend="rules_v1")
    assert rules_backends == {
        "backend": "rules_v1",
        "topic_drift_backend": "rules_v1",
        "emotional_arc_backend": "rules_v1",
    }
    model_backends = classifier_backend_versions(backend="model_v1")
    assert model_backends["backend"] == "model_v1"
    assert (
        model_backends["topic_drift_backend"]
        == "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    assert model_backends["emotional_arc_backend"] == "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
    assert TOPIC_DRIFT_BACKEND == "rules_v1"
    assert EMOTIONAL_ARC_BACKEND == "rules_v1"
    assert (
        TARGET_TOPIC_DRIFT_BACKEND == "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    # 2026-05-02 (Q1): primary emotional backend switched from Erlangshen
    # binary sentiment to mDeBERTa zero-shot NLI; Erlangshen retained as audit.
    assert TARGET_EMOTIONAL_ARC_BACKEND == "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
    assert TARGET_EMOTIONAL_ARC_AUDIT_BACKEND == "IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment"
