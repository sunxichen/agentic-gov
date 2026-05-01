"""Phase 2 U9 L3 post-hoc trajectory tagger."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

from agentic_gov.constants import L3_TAG_VALUE_ENUMS
from agentic_gov.schemas.task import L3Tags

TOPIC_DRIFT_BACKEND = "rules_v1"
EMOTIONAL_ARC_BACKEND = "rules_v1"
TARGET_TOPIC_DRIFT_BACKEND = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
TARGET_EMOTIONAL_ARC_BACKEND = "IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment"

_SLOT_PATTERNS: dict[str, re.Pattern[str]] = {
    "id_number": re.compile(r"ID_\d+|\d{17}[\dXx]"),
    "contract_number": re.compile(r"CONTRACT_[A-Za-z0-9_]+"),
    "loan_id": re.compile(r"L_\d+"),
    "amount": re.compile(
        r"\d+(?:\.\d+)?\s*(?:万|万元|元|块)?|"
        r"[一二两三四五六七八九十百千万]+(?:多|左右|上下|元|块|万|万元)?"
    ),
    "prepayment_type": re.compile(r"部分提前还款|全部提前还款|还清|部分|全部"),
}

_CORRECTION_KEYWORDS = ("不对", "打错", "其实是", "更正", "搞错", "改成", "不是")
_CLARIFY_KEYWORDS = ("我想问", "顺便问", "还有个问题", "另外", "怎么回事", "什么意思")
_VENT_KEYWORDS = ("烦", "生气", "投诉", "太慢", "坑人", "崩溃", "急死", "气死")
_CHITCHAT_KEYWORDS = ("天气", "吃饭", "孩子", "新闻", "闲聊", "你是机器人", "你叫什么")
_ANXIETY_KEYWORDS = ("急", "担心", "怕", "焦虑", "赶紧", "马上", "着急")
_FRUSTRATION_KEYWORDS = ("烦", "生气", "投诉", "崩溃", "气死", "不办了", "坑人")
_DEESCALATION_KEYWORDS = ("谢谢", "明白", "清楚", "好的", "可以了", "辛苦")
_TOPIC_KEYWORDS = ("公积金", "提取", "贷款", "还款", "身份证", "合同", "余额", "账户", "银行卡")


@dataclass(frozen=True)
class TurnView:
    role: str
    content: str


def classifier_backend_versions() -> dict[str, str]:
    """Expose current U9 classifier backends for downstream audit/versioning."""
    return {
        "topic_drift_backend": TOPIC_DRIFT_BACKEND,
        "emotional_arc_backend": EMOTIONAL_ARC_BACKEND,
    }


def _turns_from_trajectory(trajectory: Any) -> list[TurnView]:
    raw_turns = _read_value(trajectory, "turns", [])
    turns: list[TurnView] = []
    if not isinstance(raw_turns, Sequence) or isinstance(raw_turns, str):
        return turns
    for raw in raw_turns:
        role = str(_read_value(raw, "role", ""))
        content = _turn_content(raw)
        if role in {"user", "assistant", "tool"}:
            turns.append(TurnView(role=role, content=content))
    return turns


def _read_value(source: Any, key: str, default: Any = None) -> Any:
    if isinstance(source, Mapping):
        return source.get(key, default)
    return getattr(source, key, default)


def _turn_content(turn: Any) -> str:
    content = _read_value(turn, "content")
    if isinstance(content, str):
        return content
    response = _read_value(turn, "response")
    if isinstance(response, Mapping):
        return str(response)
    request_args = _read_value(turn, "request_args")
    if isinstance(request_args, Mapping):
        return str(request_args)
    return ""


def tag_turn_count(trajectory: Any) -> str:
    """Tag turn count bucket from user+assistant turns."""
    n = sum(1 for turn in _turns_from_trajectory(trajectory) if turn.role in {"user", "assistant"})
    if n <= 5:
        return "short"
    if n <= 10:
        return "medium"
    if n <= 20:
        return "long"
    return "overlong"


def _slots_in_text(text: str) -> set[str]:
    return {name for name, pattern in _SLOT_PATTERNS.items() if pattern.search(text)}


def tag_info_release_pattern(trajectory: Any) -> str:
    """Tag how user-provided entities are released across the dialogue."""
    user_turns = [
        turn.content for turn in _turns_from_trajectory(trajectory) if turn.role == "user"
    ]
    if not user_turns:
        return "trigger_only"
    slot_turns = [idx for idx, text in enumerate(user_turns) if _slots_in_text(text)]
    if not slot_turns:
        return "trigger_only"
    if len(slot_turns) == 1 and slot_turns[0] == 0:
        return "all_at_once"
    if len(slot_turns) <= 3:
        return "chunked_2_3"
    return "piecemeal_4+"


def _contains_any(text: str, keywords: tuple[str, ...]) -> bool:
    return any(keyword in text for keyword in keywords)


def tag_topic_drift(trajectory: Any) -> str:
    """Deterministically approximate the specified light classifier."""
    user_turns = [
        turn.content for turn in _turns_from_trajectory(trajectory) if turn.role == "user"
    ]
    if any(_contains_any(text, _VENT_KEYWORDS) for text in user_turns):
        return "vent"
    if any(_contains_any(text, _CHITCHAT_KEYWORDS) for text in user_turns):
        return "chitchat"
    if any(
        _contains_any(text, _CLARIFY_KEYWORDS) and _contains_any(text, _TOPIC_KEYWORDS)
        for text in user_turns[1:]
    ):
        return "mid_clarify"
    return "on_topic"


def tag_correction_pattern(trajectory: Any) -> str:
    """Tag user correction behavior."""
    user_turns = [
        turn.content for turn in _turns_from_trajectory(trajectory) if turn.role == "user"
    ]
    for idx, text in enumerate(user_turns):
        if not _contains_any(text, _CORRECTION_KEYWORDS):
            continue
        later_slot = any(_slots_in_text(later) for later in user_turns[idx + 1 :])
        return "self_correction" if later_slot else "agent_correction_refused"
    return "none"


def _emotion_score(text: str) -> float:
    score = 0.0
    if _contains_any(text, _ANXIETY_KEYWORDS):
        score = max(score, 1.0)
    if _contains_any(text, _FRUSTRATION_KEYWORDS):
        score = max(score, 2.0)
    if _contains_any(text, _DEESCALATION_KEYWORDS):
        score = min(score, 0.2)
    return score


def tag_emotional_arc(trajectory: Any) -> str:
    """Rule-shaped deterministic classifier for the frozen 4-value enum."""
    scores = [
        _emotion_score(turn.content)
        for turn in _turns_from_trajectory(trajectory)
        if turn.role == "user"
    ]
    if not scores:
        return "stable"
    start = scores[0]
    end = scores[-1]
    peak = max(scores)
    spread = peak - min(scores)
    monotonicish_up = all(b >= a - 0.3 for a, b in pairwise(scores))

    if spread <= 0.5:
        return "stable"
    if peak >= start + 0.8 and end <= start + 0.3:
        return "de_escalation"
    if monotonicish_up and end - start >= 1.0 and peak >= 2.0:
        return "escalating_frustration"
    if monotonicish_up and end - start >= 0.8:
        return "rising_anxiety"
    if peak >= 2.0:
        return "escalating_frustration" if end >= 1.0 else "de_escalation"
    return "rising_anxiety" if end > start else "stable"


def tag_utterance_length_profile(trajectory: Any) -> str:
    """Tag average user utterance length."""
    user_texts = [
        turn.content for turn in _turns_from_trajectory(trajectory) if turn.role == "user"
    ]
    if not user_texts:
        return "terse_avg"
    avg = sum(len(text) for text in user_texts) / len(user_texts)
    if avg < 15:
        return "terse_avg"
    if avg <= 60:
        return "normal_avg"
    return "verbose_avg"


def tag_trajectory(trajectory: Any) -> L3Tags:
    """Return full six-dimensional L3 tags for a trajectory."""
    tags = {
        "turn_count_bucket": tag_turn_count(trajectory),
        "info_release_pattern": tag_info_release_pattern(trajectory),
        "topic_drift": tag_topic_drift(trajectory),
        "correction_pattern": tag_correction_pattern(trajectory),
        "emotional_arc": tag_emotional_arc(trajectory),
        "utterance_length_profile": tag_utterance_length_profile(trajectory),
    }
    for dimension, value in tags.items():
        if value not in L3_TAG_VALUE_ENUMS[dimension]:
            raise AssertionError(f"{dimension}={value!r} is not in frozen L3 enum")
    return L3Tags.model_validate(tags)


def annotate_trajectory_payload(trajectory: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of a trajectory or task-record payload with full ``l3_tags`` written."""
    if isinstance(trajectory.get("trajectory"), Mapping):
        annotated = dict(trajectory)
        trajectory_payload = dict(trajectory["trajectory"])
        tags = tag_trajectory(trajectory_payload).model_dump()
        trajectory_payload["l3_tags"] = tags
        annotated["trajectory"] = trajectory_payload

        task_payload = annotated.get("task")
        if isinstance(task_payload, Mapping):
            task_copy = dict(task_payload)
            metadata = dict(task_copy.get("metadata", {}))
            metadata["l3_tags"] = tags
            task_copy["metadata"] = metadata
            annotated["task"] = task_copy
        return annotated

    annotated = dict(trajectory)
    annotated["l3_tags"] = tag_trajectory(trajectory).model_dump()
    return annotated


def validate_l3_tags(trajectory: Any) -> None:
    """Assert a trajectory has all six L3 tags and frozen enum values."""
    tags = _read_value(trajectory, "l3_tags")
    if tags is None:
        raise AssertionError("trajectory.l3_tags is required")
    L3Tags.model_validate(tags)
