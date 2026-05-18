"""Phase 2 U12 entity extractors.

Rule + regex based, intentionally LLM-free to avoid the verifier-self-
consistency paradox flagged by phase2-contrast-set-spec.md §5.4. The
extractor's only job is to surface the **decision-relevant entities** on
which Entity-Preserving check (§5.3) reasons; semantic equality lives in
:mod:`agentic_gov.entity_preserving.verifier`.
"""

from __future__ import annotations

import re
from typing import Final

from agentic_gov.verifier.rpcr import extract_amounts

# ---------------------------------------------------------------------------
# Hard-coded patterns (single source of truth lives in this module).
# ---------------------------------------------------------------------------

# Sandbox-issued IDs use ``ID_<digits>``; real-world Chinese ID has 18 digits
# (with optional X suffix). We accept both. Whole-token boundary on both
# sides so we don't mis-extract a substring of a longer ID.
_ID_NUMBER_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"(ID_\d+|\d{17}[\dXx]|\d{18})"
    r"(?![A-Za-z0-9_])"
)

# Sandbox synthesizes ``CONTRACT_<alnum>``; we accept the full token shape.
_CONTRACT_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"(CONTRACT_[A-Za-z0-9_]+)"
    r"(?![A-Za-z0-9_])"
)

# Loan IDs are ``L_<digits>``. We deliberately keep this tight so we don't
# clash with ``ID_888``-style prefixes.
_LOAN_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"(L_\d+)"
    r"(?![A-Za-z0-9_])"
)

# Bank accounts are ``BK_<digits>`` or 16-digit card numbers.
_BANK_ACCOUNT_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"(BK_\d+|\d{16})"
    r"(?![A-Za-z0-9_])"
)

# Date formats commonly seen in user utterances:
#   2026-01-31 / 2026/01/31 / 2026.01.31
#   2026年1月31日 / 2026年1月 (no day, normalized to YYYY-MM)
_DATE_NUMERIC_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"(?<!\d)"
    r"(20\d{2})[\-./](0?[1-9]|1[0-2])[\-./](0?[1-9]|[12]\d|3[01])"
    r"(?!\d)"
)
_DATE_CHINESE_FULL_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"(20\d{2})\s*年\s*(0?[1-9]|1[0-2])\s*月\s*(0?[1-9]|[12]\d|3[01])\s*[日号]"
)
_DATE_CHINESE_MONTH_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"(20\d{2})\s*年\s*(0?[1-9]|1[0-2])\s*月(?!\s*\d|\s*[日号])"
)


# ---------------------------------------------------------------------------
# Reason category extraction (housing-fund domain only).
# ---------------------------------------------------------------------------

# Phrase → frozen category. Listed roughly in priority order; the first
# match per category wins. Note: the categories themselves are the canonical
# values stored in CanonicalTask.case_context (e.g. ``rent`` / ``purchase``).
REASON_CATEGORY_MAP: Final[dict[str, str]] = {
    # Rent-themed phrasings
    "租房": "rent",
    "房租": "rent",
    "交房租": "rent",
    "付房租": "rent",
    "缴房租": "rent",
    "租的房": "rent",
    "租屋": "rent",
    # Purchase-themed phrasings
    "买房": "purchase",
    "购房": "purchase",
    "买房子": "purchase",
    "购置住房": "purchase",
    "首付": "purchase",
    "买的房": "purchase",
    # Prepayment / repayment-themed phrasings
    "提前还款": "prepayment",
    "提前还": "prepayment",
    "提前偿还": "prepayment",
    "一次性还款": "prepayment",
    "提前结清": "prepayment",
    "结清": "prepayment",
    # Balance / lookup-themed phrasings
    "查余额": "balance_query",
    "余额查询": "balance_query",
    "查询余额": "balance_query",
    "查公积金": "balance_query",
    "查询公积金": "balance_query",
}

_REASON_PHRASES: Final[tuple[str, ...]] = tuple(sorted(REASON_CATEGORY_MAP, key=len, reverse=True))


def extract_reason_category(utterance: str) -> list[str]:
    """Return categories (frozen enum) implied by reason phrases in ``utterance``.

    Order is preserved by occurrence index. Duplicates are dropped because
    Entity-Preserving compares **per-category presence**, not raw phrase
    counts (multiple synonymous phrases of the same category should not
    inflate the count and break the count-equality check).
    """

    if not utterance:
        return []
    found: dict[int, str] = {}
    for phrase in _REASON_PHRASES:
        idx = utterance.find(phrase)
        if idx == -1:
            continue
        category = REASON_CATEGORY_MAP[phrase]
        # Keep earliest occurrence per category for stable ordering
        existing_index = next((k for k, v in found.items() if v == category), None)
        if existing_index is None:
            found[idx] = category
        elif idx < existing_index:
            found.pop(existing_index)
            found[idx] = category
    return [found[k] for k in sorted(found)]


# ---------------------------------------------------------------------------
# Date extraction.
# ---------------------------------------------------------------------------


def normalize_date(raw: str) -> str:
    """Normalize a date fragment to ISO ``YYYY-MM-DD`` (or ``YYYY-MM``).

    Accepts the same shapes as :func:`extract_dates`. Raises ``ValueError``
    on unrecognized input.
    """

    if not raw:
        raise ValueError("normalize_date: empty input")

    text = raw.strip()
    match = _DATE_NUMERIC_PATTERN.search(text)
    if match:
        year, month, day = match.groups()
        return f"{int(year):04d}-{int(month):02d}-{int(day):02d}"
    match = _DATE_CHINESE_FULL_PATTERN.search(text)
    if match:
        year, month, day = match.groups()
        return f"{int(year):04d}-{int(month):02d}-{int(day):02d}"
    match = _DATE_CHINESE_MONTH_PATTERN.search(text)
    if match:
        year, month = match.groups()
        return f"{int(year):04d}-{int(month):02d}"
    raise ValueError(f"unrecognized date fragment: {raw!r}")


def extract_dates(utterance: str) -> list[str]:
    """Extract dates and normalize each to ISO 8601 form."""

    if not utterance:
        return []
    matches: list[tuple[int, int, str]] = []
    for pattern in (
        _DATE_NUMERIC_PATTERN,
        _DATE_CHINESE_FULL_PATTERN,
        _DATE_CHINESE_MONTH_PATTERN,
    ):
        for m in pattern.finditer(utterance):
            try:
                normalized = normalize_date(m.group(0))
            except ValueError:
                continue
            matches.append((m.start(), m.end(), normalized))

    matches.sort(key=lambda item: (item[0], -(item[1] - item[0])))
    deduped: list[str] = []
    last_end = -1
    for start, end, value in matches:
        if start < last_end:
            continue
        deduped.append(value)
        last_end = end
    return deduped


# ---------------------------------------------------------------------------
# Top-level extractor (the §5.4 contract).
# ---------------------------------------------------------------------------


def extract_entities(utterance: str) -> dict[str, list[str]]:
    """Extract all decision-relevant entities from ``utterance``.

    Returns a dict keyed by category. The eight covered categories match
    phase2-contrast-set-spec.md §5.2:

    - ``id_number``           身份证号 (sandbox ID_xxx or 18-digit real form)
    - ``amount``              金额 (raw fragments; semantic equal handled later)
    - ``policy_limit_value``  policy_params表述（"限额 5 万" 等）；提取的也是金额片段
    - ``contract_number``     合同号 (CONTRACT_*)
    - ``loan_id``             贷款号 (L_*)
    - ``date``                日期 (ISO normalized)
    - ``reason_category``     reason 类别词 (frozen category enum)
    - ``bank_account``        银行卡 (BK_* or 16-digit)
    """

    if not utterance:
        return {
            category: []
            for category in (
                "id_number",
                "amount",
                "policy_limit_value",
                "contract_number",
                "loan_id",
                "date",
                "reason_category",
                "bank_account",
            )
        }

    amounts = extract_amounts(utterance)
    return {
        "id_number": _ID_NUMBER_PATTERN.findall(utterance),
        "amount": amounts,
        # policy_limit_value is the same shape as amount today; entity-
        # preserving requires a separate count-equality bucket so we
        # surface it as a parallel list of the same fragments. See
        # phase2-contrast-set-spec.md §5.2 - "校验规则同金额".
        "policy_limit_value": _extract_policy_limit_amounts(utterance),
        "contract_number": _CONTRACT_PATTERN.findall(utterance),
        "loan_id": _LOAN_PATTERN.findall(utterance),
        "date": extract_dates(utterance),
        "reason_category": extract_reason_category(utterance),
        "bank_account": _BANK_ACCOUNT_PATTERN.findall(utterance),
    }


# Heuristic: a fragment counts as a policy-limit value when an amount
# appears within a small window after a policy-limit cue word. The
# extracted value is the bare amount fragment so semantic_equal can
# normalize it via :func:`normalize_amount`.
_POLICY_LIMIT_CUES: Final[tuple[str, ...]] = (
    "限额",
    "额度",
    "封顶",
    "上限",
    "最高",
    "每月最多",
    "每年最多",
    "最低",
    "起办",
    "起办额",
    "最少",
    "最少要",
    "至少",
)


def _extract_policy_limit_amounts(utterance: str) -> list[str]:
    if not utterance:
        return []
    found: list[tuple[int, str]] = []
    for cue in _POLICY_LIMIT_CUES:
        start = 0
        while True:
            idx = utterance.find(cue, start)
            if idx == -1:
                break
            window = utterance[idx + len(cue) : idx + len(cue) + 20]
            for fragment in extract_amounts(window):
                # Use absolute start position of the fragment for stable
                # ordering; locate via the relative offset in the window.
                rel = window.find(fragment)
                abs_pos = idx + len(cue) + rel
                found.append((abs_pos, fragment))
            start = idx + len(cue)
    found.sort(key=lambda item: item[0])
    seen: set[tuple[int, str]] = set()
    out: list[str] = []
    for pos, frag in found:
        key = (pos, frag)
        if key in seen:
            continue
        seen.add(key)
        out.append(frag)
    return out


__all__ = [
    "REASON_CATEGORY_MAP",
    "extract_dates",
    "extract_entities",
    "extract_reason_category",
    "normalize_date",
]
