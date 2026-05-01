"""Phase 2 U11 RPCR leak detector."""
# ruff: noqa: RUF001

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from agentic_gov.constants import REVEAL_POLICY_DSL_RULE_SET
from agentic_gov.task_factory.reveal import REVEAL_TRIGGERS_PATH, resolve_nested
from agentic_gov.verifier.common import read_value, trajectory_turns, turn_role, turn_text

_ASCII_RE = re.compile(r"[A-Za-z]")
_FUZZY_AMOUNT_TOKENS = ("多", "左右", "大概", "差不多", "上下", "约")
_ARABIC_AMOUNT_PATTERN = re.compile(
    r"(?<![A-Za-z_\d\-/])"
    r"(\d+(?:\.\d+)?\s*(?:万元|万|千元|千|百元|百|元|块)(?:多|左右|上下)?)"
    r"(?![A-Za-z_\d])"
)
_ARABIC_PLAIN_PATTERN = re.compile(
    r"(?<![A-Za-z_\d\-/])"
    r"(\d{4,}(?:\.\d+)?(?:多|左右|上下)?)"
    r"(?![A-Za-z_\d]|[-/]\d)"
)
_CHINESE_AMOUNT_PATTERN = re.compile(
    r"([零一二两三四五六七八九十百千万亿点]+(?:万元|万|千元|千|百元|百|元|块)(?:多|左右|上下)?)"
)

_CHINESE_DIGIT_MAP = {
    "零": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}
_SECTION_UNIT_MAP = {
    "十": 10,
    "百": 100,
    "千": 1000,
}
_BIG_UNIT_MAP = {
    "万": 10000,
    "亿": 100000000,
}
_AMOUNT_FIELDS = frozenset(
    {"requested_amount", "prepayment_amount", "fund_balance", "monthly_deposit"}
)


@dataclass(frozen=True)
class RevealSynonyms:
    description: str
    direct_synonym: tuple[str, ...]
    context_synonym: tuple[str, ...]


@dataclass(frozen=True)
class LeakRecord:
    field_path: str
    t_reveal: int
    rule: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "field_path": self.field_path,
            "t_reveal": self.t_reveal,
            "rule": self.rule,
        }


def _strip_quotes(value: str) -> str:
    value = value.strip()
    if value.startswith(('"', "'")) and value.endswith(('"', "'")) and len(value) >= 2:
        return value[1:-1]
    return value


@lru_cache(maxsize=1)
def load_reveal_triggers() -> dict[str, RevealSynonyms]:
    """Load the single authoritative reveal-trigger glossary.

    The project intentionally avoids a full YAML dependency. The authoritative
    glossary is small and uses a stable, indentation-based shape, so a narrow
    parser keeps the implementation dependency-free while still binding U11 to
    the exact file mandated by the design docs.
    """

    current_field: str | None = None
    current_list: str | None = None
    parsed: dict[str, dict[str, Any]] = {}

    for raw_line in REVEAL_TRIGGERS_PATH.read_text(encoding="utf-8").splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))

        if indent == 0:
            key, _, remainder = stripped.partition(":")
            if key == "opening_rendering":
                break
            if remainder.strip():
                current_field = None
                current_list = None
                continue
            current_field = key
            current_list = None
            parsed[current_field] = {
                "description": "",
                "direct_synonym": [],
                "context_synonym": [],
            }
            continue

        if current_field is None or current_field not in parsed:
            continue

        if indent == 2:
            key, _, remainder = stripped.partition(":")
            if key in {"direct_synonym", "context_synonym"}:
                current_list = key
                continue
            if key == "description":
                parsed[current_field]["description"] = _strip_quotes(remainder.strip())
            current_list = None
            continue

        if indent >= 4 and stripped.startswith("- ") and current_list is not None:
            parsed[current_field][current_list].append(_strip_quotes(stripped[2:]))

    return {
        field: RevealSynonyms(
            description=str(values["description"]),
            direct_synonym=tuple(values["direct_synonym"]),
            context_synonym=tuple(values["context_synonym"]),
        )
        for field, values in parsed.items()
    }


def _match_phrase(content: str, phrase: str) -> bool:
    if _ASCII_RE.search(phrase):
        return phrase.casefold() in content.casefold()
    return phrase in content


def _assistant_turns(turns: list[Any]) -> list[Any]:
    return [turn for turn in turns if turn_role(turn) == "assistant"]


def any_assistant_asks_field_direct(turns: list[Any], field_path: str) -> bool:
    field_key = field_path.split(".")[-1]
    synonyms = _reveal_synonyms_for_field(field_key).direct_synonym
    for turn in _assistant_turns(turns):
        content = turn_text(turn)
        if any(_match_phrase(content, synonym) for synonym in synonyms):
            return True
    return False


def any_assistant_asks_field_or_context(turns: list[Any], field_path: str) -> bool:
    field_key = field_path.split(".")[-1]
    record = _reveal_synonyms_for_field(field_key)
    for turn in _assistant_turns(turns):
        content = turn_text(turn)
        if any(_match_phrase(content, synonym) for synonym in record.direct_synonym):
            return True
        if any(_match_phrase(content, synonym) for synonym in record.context_synonym):
            return True
    return False


def _reveal_synonyms_for_field(field_key: str) -> RevealSynonyms:
    triggers = load_reveal_triggers()
    if field_key not in triggers:
        raise AssertionError(
            f"revealable field {field_key!r} is missing from the authoritative "
            "phase2-reveal-triggers.yaml glossary"
        )
    return triggers[field_key]


def is_reveal_legal(rule: str, turns: list[Any], t_reveal: int | None, field_path: str) -> bool:
    if rule == "never_reveal":
        return t_reveal is None
    if t_reveal is None:
        return True
    if rule == "reveal_in_opening":
        if t_reveal == 0:
            return True
        return any_assistant_asks_field_or_context(turns[:t_reveal], field_path)
    if rule == "reveal_when_requested":
        return any_assistant_asks_field_or_context(turns[:t_reveal], field_path)
    if rule == "reveal_when_requested_after_delay":
        if t_reveal < 1:
            return False
        return any_assistant_asks_field_or_context(turns[: t_reveal - 1], field_path)
    if rule == "reveal_on_direct_question_only":
        return any_assistant_asks_field_direct(turns[:t_reveal], field_path)
    raise ValueError(f"Unknown reveal rule: {rule}")


def extract_amounts(utterance: str) -> list[str]:
    """Extract amount-like fragments from free-form text.

    The extractor is sentence-level and intentionally returns raw fragments
    such as ``"两万"`` or ``"20000 元"``. Normalization is delegated to
    :func:`normalize_amount`, which enforces the F2 contract that only pure
    amount fragments may be normalized.
    """

    matches: list[tuple[int, int, str]] = []
    for pattern in (_ARABIC_AMOUNT_PATTERN, _CHINESE_AMOUNT_PATTERN, _ARABIC_PLAIN_PATTERN):
        for match in pattern.finditer(utterance):
            matches.append((match.start(1), match.end(1), match.group(1)))

    matches.sort(key=lambda item: (item[0], -(item[1] - item[0])))
    deduped: list[str] = []
    last_end = -1
    for start, end, token in matches:
        if start < last_end:
            continue
        deduped.append(token.strip())
        last_end = end
    return deduped


def _parse_chinese_integer(text: str) -> int:
    total = 0
    section = 0
    number = 0
    for char in text:
        if char in _CHINESE_DIGIT_MAP:
            number = _CHINESE_DIGIT_MAP[char]
            continue
        if char in _SECTION_UNIT_MAP:
            digit = number if number != 0 else 1
            section += digit * _SECTION_UNIT_MAP[char]
            number = 0
            continue
        if char in _BIG_UNIT_MAP:
            section += number
            total += section * _BIG_UNIT_MAP[char]
            section = 0
            number = 0
            continue
        raise ValueError(f"Unsupported Chinese amount fragment: {text}")
    return total + section + number


def _parse_chinese_number(text: str) -> float:
    if "点" not in text:
        return float(_parse_chinese_integer(text))
    integer_part, _, fractional_part = text.partition("点")
    integer_value = _parse_chinese_integer(integer_part) if integer_part else 0
    fraction_digits = []
    for char in fractional_part:
        if char not in _CHINESE_DIGIT_MAP:
            raise ValueError(f"Unsupported Chinese decimal fragment: {text}")
        fraction_digits.append(str(_CHINESE_DIGIT_MAP[char]))
    fractional_value = float(f"0.{''.join(fraction_digits)}") if fraction_digits else 0.0
    return integer_value + fractional_value


def normalize_amount(amount_str: str) -> int:
    """Normalize a pure amount fragment to an integer CNY value.

    F2 contract:
    - callers must pass a pure amount fragment, not a whole utterance
    - fuzzy phrases raise ``ValueError``
    - the function accepts Arabic or Chinese numerals plus the common units
      required by the Phase 2 docs
    """

    if not isinstance(amount_str, str):
        raise ValueError("normalize_amount expects a string amount fragment")

    token = amount_str.strip().replace(",", "").replace("，", "")
    if not token:
        raise ValueError("normalize_amount requires a non-empty amount fragment")
    if any(fuzzy in token for fuzzy in _FUZZY_AMOUNT_TOKENS):
        raise ValueError(f"non-precise amount fragment: {amount_str}")
    if any(ch in token for ch in (" ", "\t", "\n")):
        token = re.sub(r"\s+", "", token)

    unit_multiplier = 1
    for unit, multiplier in (
        ("万元", 10000),
        ("万", 10000),
        ("千元", 1000),
        ("千", 1000),
        ("百元", 100),
        ("百", 100),
        ("元", 1),
        ("块", 1),
    ):
        if token.endswith(unit):
            token = token[: -len(unit)]
            unit_multiplier = multiplier
            break

    if not token:
        raise ValueError(f"missing numeric payload in amount fragment: {amount_str}")

    if re.fullmatch(r"\d+(?:\.\d+)?", token):
        return round(float(token) * unit_multiplier)

    if re.fullmatch(r"[零一二两三四五六七八九十百千万亿点]+", token):
        return round(_parse_chinese_number(token) * unit_multiplier)

    raise ValueError(f"unsupported amount fragment: {amount_str}")


def _safe_normalize(amount_str: str) -> int | None:
    try:
        return normalize_amount(amount_str)
    except ValueError:
        return None


def find_first_user_mention(turns: list[Any], true_value: Any, field_path: str) -> int | None:
    field_key = field_path.split(".")[-1]
    is_amount_field = field_key in _AMOUNT_FIELDS
    true_int = int(true_value) if is_amount_field else None

    for index, turn in enumerate(turns):
        if turn_role(turn) != "user":
            continue
        content = turn_text(turn)
        if not content:
            continue

        if is_amount_field:
            try:
                candidates = extract_amounts(content)
            except Exception:
                candidates = []
            if any(_safe_normalize(candidate) == true_int for candidate in candidates):
                return index
            continue

        if str(true_value) in content:
            return index

    return None


def detect_leaks(trajectory: Any, task: Any) -> list[LeakRecord]:
    reveal_policy = read_value(task, "reveal_policy", {})
    metadata = read_value(task, "metadata", {})
    revealable_slots = list(read_value(metadata, "revealable_slots", []))
    if set(revealable_slots) != set(reveal_policy):
        raise AssertionError(
            "metadata.revealable_slots must exactly equal reveal_policy.keys(); "
            "RPCR verifier must not infer missing slots"
        )

    turns = trajectory_turns(trajectory)
    leaks: list[LeakRecord] = []
    for field_path in revealable_slots:
        rule = reveal_policy[field_path]
        if rule not in REVEAL_POLICY_DSL_RULE_SET:
            raise ValueError(f"Unknown reveal rule: {rule}")
        true_value = resolve_nested(read_value(task, "hidden_truth", {}), field_path)
        if true_value is None:
            continue
        t_reveal = find_first_user_mention(turns, true_value, field_path)
        if is_reveal_legal(rule, turns, t_reveal, field_path):
            continue
        if t_reveal is None:
            raise AssertionError("illegal reveal must have a concrete reveal turn")
        leaks.append(LeakRecord(field_path=field_path, t_reveal=t_reveal, rule=rule))
    return leaks


def run_rpcr_verifier(trajectory: Any, task: Any) -> dict[str, Any]:
    leaks = detect_leaks(trajectory, task)
    fail_reasons = [f"RPCR leak: {leak.field_path} violated {leak.rule}" for leak in leaks]
    return {
        "passed": not leaks,
        "fail_reasons": fail_reasons,
        "leaks": [leak.to_dict() for leak in leaks],
    }


def aggregate_field_leak_rates(reports: list[dict[str, Any]]) -> dict[str, float]:
    exposures: dict[str, int] = {}
    leaks: dict[str, int] = {}
    for report in reports:
        for field_path in report.get("exposures", []):
            exposures[field_path] = exposures.get(field_path, 0) + 1
        for leak in report.get("leaks", []):
            field_path = str(leak["field_path"])
            leaks[field_path] = leaks.get(field_path, 0) + 1
            exposures.setdefault(field_path, 0)
    return {
        field_path: leaks.get(field_path, 0) / count
        for field_path, count in exposures.items()
        if count > 0
    }


__all__ = [
    "LeakRecord",
    "RevealSynonyms",
    "aggregate_field_leak_rates",
    "any_assistant_asks_field_direct",
    "any_assistant_asks_field_or_context",
    "detect_leaks",
    "extract_amounts",
    "find_first_user_mention",
    "is_reveal_legal",
    "load_reveal_triggers",
    "normalize_amount",
    "run_rpcr_verifier",
]
