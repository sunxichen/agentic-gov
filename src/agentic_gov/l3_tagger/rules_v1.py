"""Phase 2 U9 L3 post-hoc trajectory tagger — rules_v1 backend.

Migrated verbatim from the original ``agentic_gov.l3_tagger`` module so
that no-model environments (CI, single-test runs) can keep producing
deterministic, fully-populated ``L3Tags`` without loading model weights.

Public callable surface (``tag_*``, ``_turns_from_trajectory``, ``TurnView``)
is preserved so the model_v1 backend can reuse the rule maps for fallbacks
and for the 4 deterministic dimensions (turn_count / info_release /
correction / utterance_length) that §4.4 categorizes as "类 A 纯规则".
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

from agentic_gov.constants import L3_TAG_VALUE_ENUMS
from agentic_gov.schemas.task import L3Tags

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

CORRECTION_KEYWORDS: tuple[str, ...] = ("不对", "打错", "其实是", "更正", "搞错", "改成", "不是")
AGENT_CORRECTION_PROPOSAL_KEYWORDS: tuple[str, ...] = (
    "您是不是",
    "您是否",
    "您说的是不是",
    "您的意思是",
    "请确认",
    "是否是",
    "可能您",
    "我理解您是",
)
USER_ACCEPTANCE_KEYWORDS: tuple[str, ...] = (
    "对",
    "是的",
    "没错",
    "正确",
    "确认",
    "就是",
    "对的",
    "嗯",
)
CLARIFY_KEYWORDS: tuple[str, ...] = (
    "我想问",
    "顺便问",
    "还有个问题",
    "另外",
    "怎么回事",
    "什么意思",
    "再问一下",
    "请问",
)
# 2026-05-02: replaced bare "烦" with multi-char phrases. Bare "烦" subset-matches
# the polite phrase "麻烦" ("to trouble you"), causing false-positive vent labels
# on routine business openings (see Step 4.6 sanity report).
VENT_KEYWORDS: tuple[str, ...] = (
    "好烦",
    "心烦",
    "烦死",
    "烦人",
    "烦躁",
    "真烦",
    "生气",
    "投诉",
    "太慢",
    "坑人",
    "崩溃",
    "急死",
    "气死",
)
CHITCHAT_KEYWORDS: tuple[str, ...] = (
    "天气",
    "吃饭",
    "孩子",
    "新闻",
    "闲聊",
    "你是机器人",
    "你叫什么",
)
ANXIETY_KEYWORDS: tuple[str, ...] = ("急", "担心", "怕", "焦虑", "赶紧", "马上", "着急")
FRUSTRATION_KEYWORDS: tuple[str, ...] = (
    "好烦",
    "心烦",
    "烦死",
    "烦人",
    "烦躁",
    "真烦",
    "生气",
    "投诉",
    "崩溃",
    "气死",
    "不办了",
    "坑人",
)
DEESCALATION_KEYWORDS: tuple[str, ...] = ("谢谢", "明白", "清楚", "好的", "可以了", "辛苦")
# Business-intent vocabulary used by both rules_v1 fallbacks and the v2
# alignment business-intent guard (research-proposal §4.3). Expanded
# 2026-05-12: added 住房 / 租房 / 买房 / 月供 / 本金 / 取钱 / 缴存 / 金额 /
# 合同号 so the guard recognises colloquial housing-fund intents.
TOPIC_KEYWORDS: tuple[str, ...] = (
    "公积金",
    "提取",
    "贷款",
    "还款",
    "身份证",
    "合同",
    "合同号",
    "余额",
    "账户",
    "银行卡",
    "住房",
    "租房",
    "买房",
    "月供",
    "本金",
    "取钱",
    "缴存",
    "金额",
)
INSULT_OR_COMPLAINT_KEYWORDS: tuple[str, ...] = (
    "投诉",
    "傻",
    "废物",
    "骗子",
    "无能",
    "差评",
    "举报",
    "曝光",
)


@dataclass(frozen=True)
class TurnView:
    role: str
    content: str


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


def turns_from_trajectory(trajectory: Any) -> list[TurnView]:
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


def user_turn_texts(trajectory: Any) -> list[str]:
    return [turn.content for turn in turns_from_trajectory(trajectory) if turn.role == "user"]


def tag_turn_count(trajectory: Any) -> str:
    n = sum(1 for turn in turns_from_trajectory(trajectory) if turn.role in {"user", "assistant"})
    if n <= 5:
        return "short"
    if n <= 10:
        return "medium"
    if n <= 20:
        return "long"
    return "overlong"


def slots_in_text(text: str) -> set[str]:
    return {name for name, pattern in _SLOT_PATTERNS.items() if pattern.search(text)}


def tag_info_release_pattern(trajectory: Any) -> str:
    user_turns = user_turn_texts(trajectory)
    if not user_turns:
        return "trigger_only"
    slot_turns = [idx for idx, text in enumerate(user_turns) if slots_in_text(text)]
    if not slot_turns:
        return "trigger_only"
    if len(slot_turns) == 1 and slot_turns[0] == 0:
        return "all_at_once"
    if len(slot_turns) <= 3:
        return "chunked_2_3"
    return "piecemeal_4+"


def contains_any(text: str, keywords: Sequence[str]) -> bool:
    return any(keyword in text for keyword in keywords)


def tag_topic_drift(trajectory: Any) -> str:
    user_turns = user_turn_texts(trajectory)
    if any(contains_any(text, VENT_KEYWORDS) for text in user_turns):
        return "vent"
    if any(contains_any(text, CHITCHAT_KEYWORDS) for text in user_turns):
        return "chitchat"
    if any(
        contains_any(text, CLARIFY_KEYWORDS) and contains_any(text, TOPIC_KEYWORDS)
        for text in user_turns[1:]
    ):
        return "mid_clarify"
    return "on_topic"


def tag_correction_pattern(trajectory: Any) -> str:
    """Tag user correction behavior across all four enum values.

    Reviewer B W3 (2026-05-03): added ``agent_correction_accepted`` detection.
    The pattern is:
      1. assistant utterance contains a correction proposal phrase
         (e.g. "您是不是X", "请确认", "您说的是不是Y").
      2. the next user utterance contains an acceptance keyword and provides
         a (possibly different) slot value, OR contains an acceptance keyword
         only.
    Self-correction (user-initiated) and refusal patterns are unchanged.
    """
    turns = list(turns_from_trajectory(trajectory))

    user_turns = [t.content for t in turns if t.role == "user"]
    for idx, text in enumerate(user_turns):
        if not contains_any(text, CORRECTION_KEYWORDS):
            continue
        later_slot = any(slots_in_text(later) for later in user_turns[idx + 1 :])
        return "self_correction" if later_slot else "agent_correction_refused"

    # agent_correction_accepted: assistant proposes a correction, user accepts.
    for i in range(len(turns) - 1):
        if turns[i].role != "assistant":
            continue
        if not contains_any(turns[i].content, AGENT_CORRECTION_PROPOSAL_KEYWORDS):
            continue
        for j in range(i + 1, len(turns)):
            if turns[j].role != "user":
                continue
            if contains_any(turns[j].content, USER_ACCEPTANCE_KEYWORDS):
                return "agent_correction_accepted"
            break
    return "none"


def _emotion_score(text: str) -> float:
    score = 0.0
    if contains_any(text, ANXIETY_KEYWORDS):
        score = max(score, 1.0)
    if contains_any(text, FRUSTRATION_KEYWORDS):
        score = max(score, 2.0)
    if contains_any(text, DEESCALATION_KEYWORDS):
        score = min(score, 0.2)
    return score


def tag_emotional_arc(trajectory: Any) -> str:
    scores = [
        _emotion_score(turn.content)
        for turn in turns_from_trajectory(trajectory)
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
    user_texts = user_turn_texts(trajectory)
    if not user_texts:
        return "terse_avg"
    avg = sum(len(text) for text in user_texts) / len(user_texts)
    if avg < 15:
        return "terse_avg"
    if avg <= 60:
        return "normal_avg"
    return "verbose_avg"


def tag_trajectory_rules_v1(trajectory: Any) -> L3Tags:
    """Return six-dimensional L3 tags using only deterministic rules."""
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
