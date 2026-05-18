"""Chinese ID card generation and validation (GB 11643-1999).

Provides deterministic, checksum-correct 18-digit mainland China ID numbers
for task-factory use.  The 15-digit legacy format is NOT supported.

Checksum weights (GB 11643 mod-11 mapping):

    i:   1  2  3  4  5  6  7  8  9 10 11 12 13 14 15 16 17
    w:   7  9 10  5  8  4  2  1  6  3  7  9  10  5  8  4  2

Check character = ``"10X98765432"[sum(d_i * w_i for i, d_i in enumerate(digits)) % 11]``.
"""

from __future__ import annotations

import hashlib
import random
import re

__all__ = [
    "BIRTH_YEAR_RANGE_BY_AGE_GROUP",
    "DATASET_REFERENCE_YEAR",
    "birth_year_from_id",
    "birth_year_range_for_age_group",
    "generate_chinese_id_card_18",
    "generate_chinese_id_card_18_for_age_group",
    "generate_other_chinese_id_card_18",
    "is_valid_chinese_id_card",
]

# Reference year used to convert persona.age_group windows into 18-digit ID
# birth-year ranges. Pinned so a deterministic task replay does not drift as
# the wall clock advances; refresh by hand when the dataset is regenerated.
DATASET_REFERENCE_YEAR: int = 2026

# Mapping from persona.age_group → inclusive birth-year window. Windows are
# clamped to the 1950-2005 range that ``generate_chinese_id_card_18`` supports
# so the generator can always honour the constraint.
BIRTH_YEAR_RANGE_BY_AGE_GROUP: dict[str, tuple[int, int]] = {
    "young_18_30": (
        max(1950, DATASET_REFERENCE_YEAR - 30),
        min(2005, DATASET_REFERENCE_YEAR - 18),
    ),
    "middle_30_50": (
        max(1950, DATASET_REFERENCE_YEAR - 50),
        min(2005, DATASET_REFERENCE_YEAR - 30),
    ),
    "senior_50_70": (
        max(1950, DATASET_REFERENCE_YEAR - 70),
        min(2005, DATASET_REFERENCE_YEAR - 50),
    ),
    # The 1950 lower bound is imposed by ``generate_chinese_id_card_18``;
    # IDs older than that are not modelled by the generator.
    "elderly_70+": (1950, min(2005, DATASET_REFERENCE_YEAR - 70)),
}


def birth_year_range_for_age_group(age_group: str) -> tuple[int, int]:
    """Return the inclusive ``(lo, hi)`` birth-year window for an age group.

    Falls back to the ``middle_30_50`` window for unknown age groups so the
    caller does not have to defend against schema drift.
    """
    return BIRTH_YEAR_RANGE_BY_AGE_GROUP.get(
        age_group, BIRTH_YEAR_RANGE_BY_AGE_GROUP["middle_30_50"]
    )


def birth_year_from_id(s: str) -> int | None:
    """Extract the 4-digit birth year from a valid 18-digit Chinese ID.

    Returns ``None`` for any input that is not a syntactically valid 18-digit
    ID (length / regex / checksum) so callers can treat unknown formats as a
    no-op rather than raising.
    """
    if not is_valid_chinese_id_card(s):
        return None
    return int(s[6:10])


# ── region codes (6-digit administrative division codes) ──────────────
# A representative subset covering major municipalities and provinces.
_REGION_CODES: tuple[str, ...] = (
    "110101",  # 北京 东城区
    "110102",  # 北京 西城区
    "310101",  # 上海 黄浦区
    "310115",  # 上海 浦东新区
    "440103",  # 广州 荔湾区
    "440304",  # 深圳 福田区
    "510104",  # 成都 锦江区
    "330102",  # 杭州 上城区
    "420102",  # 武汉 江岸区
    "320102",  # 南京 玄武区
    "500103",  # 重庆 渝中区
    "610102",  # 西安 新城区
    "210102",  # 沈阳 和平区
    "430103",  # 长沙 天心区
    "350102",  # 福州 鼓楼区
    "530102",  # 昆明 五华区
)

# GB 11643 checksum weights and remainder-to-check-code mapping.
_CHECKSUM_WEIGHTS: tuple[int, ...] = (7, 9, 10, 5, 8, 4, 2, 1, 6, 3, 7, 9, 10, 5, 8, 4, 2)
_CHECKSUM_CHARS: str = "10X98765432"

_ID18_RE: re.Pattern[str] = re.compile(
    r"^[1-9]\d{5}(19|20)\d{2}(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])\d{3}[\dX]$"
)


def _compute_check_char(digits_17: str) -> str:
    """Return the 18th character for the given 17-digit prefix."""
    s = sum(int(d) * w for d, w in zip(digits_17, _CHECKSUM_WEIGHTS, strict=True))
    return _CHECKSUM_CHARS[s % 11]


def generate_chinese_id_card_18(rng: random.Random) -> str:
    """Generate a valid 18-digit Chinese ID number (GB 11643).

    Parameters
    ----------
    rng:
        Seeded PRNG for deterministic output.

    Returns
    -------
    str
        18-character ID with valid checksum (may end with ``"X"``).
    """
    region = rng.choice(_REGION_CODES)
    year = rng.randint(1950, 2005)
    month = rng.randint(1, 12)
    max_day = (
        31
        if month in (1, 3, 5, 7, 8, 10, 12)
        else (30 if month != 2 else (29 if _is_leap_year(year) else 28))
    )
    day = rng.randint(1, max_day)
    seq = rng.randint(0, 999)
    digits_17 = f"{region}{year:04d}{month:02d}{day:02d}{seq:03d}"
    return digits_17 + _compute_check_char(digits_17)


def generate_chinese_id_card_18_for_age_group(rng: random.Random, age_group: str) -> str:
    """Generate a valid 18-digit Chinese ID whose birth year matches *age_group*.

    Internally delegates to :func:`generate_chinese_id_card_18` (so the
    *outer* PRNG stream advances by exactly the same amount as the legacy
    code path — keeping downstream deterministic outputs stable) and only
    re-rolls the YYYY/MM/DD section if the sampled year falls outside the
    age group's window. The re-roll uses a derived sub-PRNG seeded from the
    base ID so the outer stream is untouched.
    """
    base = generate_chinese_id_card_18(rng)
    year_lo, year_hi = birth_year_range_for_age_group(age_group)
    base_year = int(base[6:10])
    if year_lo <= base_year <= year_hi:
        return base
    # Year is outside the persona window — rewrite YYYY/MM/DD via a derived
    # sub-PRNG. Region (chars 0..5) and seq+gender (chars 14..16) are kept
    # from the base ID; only the date portion is replaced before the
    # checksum is recomputed.
    seed_bytes = hashlib.sha256(f"id_card_age_group:{base}:{age_group}".encode()).digest()
    sub = random.Random(int.from_bytes(seed_bytes[:8], "big"))
    year = sub.randint(year_lo, year_hi)
    month = sub.randint(1, 12)
    max_day = (
        31
        if month in (1, 3, 5, 7, 8, 10, 12)
        else (30 if month != 2 else (29 if _is_leap_year(year) else 28))
    )
    day = sub.randint(1, max_day)
    region = base[:6]
    seq = base[14:17]
    digits_17 = f"{region}{year:04d}{month:02d}{day:02d}{seq}"
    return digits_17 + _compute_check_char(digits_17)


def generate_other_chinese_id_card_18(rng: random.Random, *, exclude: str) -> str:
    """Generate a valid 18-digit Chinese ID different from *exclude*.

    Parameters
    ----------
    rng:
        Seeded PRNG for deterministic output.
    exclude:
        An 18-digit ID that the result must not equal.

    Returns
    -------
    str
        A valid 18-digit ID ≠ *exclude*.
    """
    for _ in range(100):  # 100 attempts is more than sufficient
        candidate = generate_chinese_id_card_18(rng)
        if candidate != exclude:
            return candidate
    raise RuntimeError("failed to generate a distinct 18-digit ID after 100 attempts")


def is_valid_chinese_id_card(s: str) -> bool:
    """Return ``True`` if *s* is a valid 18-digit GB 11643 ID number.

    Checks:
      1. Length == 18.
      2. First 17 chars are digits; 18th is digit or ``X``.
      3. Date portion (chars 6-13) is a plausible calendar date.
      4. Checksum is correct.
    """
    if len(s) != 18:
        return False
    if not _ID18_RE.match(s):
        return False
    # Validate date portion
    year = int(s[6:10])
    month = int(s[10:12])
    day = int(s[12:14])
    if month < 1 or month > 12:
        return False
    max_day = (
        31
        if month in (1, 3, 5, 7, 8, 10, 12)
        else (30 if month != 2 else (29 if _is_leap_year(year) else 28))
    )
    if day < 1 or day > max_day:
        return False
    # Validate checksum
    return s[17] == _compute_check_char(s[:17])


def _is_leap_year(year: int) -> bool:
    return (year % 4 == 0 and year % 100 != 0) or (year % 400 == 0)
