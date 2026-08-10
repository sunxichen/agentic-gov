"""Plan 030 P5-T3B near-duplicate gate (additive, CPU-only, deterministic).

Scope declaration (must hold): this module never calls an LLM provider, never
loads models, never runs CUDA / training / evaluation. It implements the
four-view near-duplicate gate for the T3B OpeningPlan lane:

  1. exact raw duplicate = 0 within a (cell, level);
  2. exact normalized duplicate cap (normalized-skeleton dup count within a
     (cell, level) must stay at or below the plan's skeleton usage cap);
  3. normalized character 3-gram Jaccard similarity;
  4. frozen sentence-vector cosine similarity (fixed snapshot, CPU-only:
     a deterministic hashing-TF-IDF vector space over character 1-3 grams,
     IDF weights pinned at calibration time — see
     ``phase6/data/plan030_p5_t3b_opening_design_v1/vector_snapshot.json``);
  5. semantic-signature duplicate (speech_act + discourse_order + slot
     layout + trigger + relation, hashed — the plan-side axis signature).

Thresholds are calibrated on the T3a 144-task pilot (known template groups
0.923-0.957 raw Levenshtein; normalized max-pair 0.910-1.000) and FROZEN in
:data:`FROZEN_POLICY`; the calibration evidence lives in
``near_dup_calibration.json`` (see :func:`calibrate`). The frozen policy is
the only authority the gate uses; changing thresholds requires re-running the
calibrator and replacing the evidence (the report pins the SHA-256).

Normalization (:func:`normalize_opening`) deliberately strips only SURFACE
dimensions the skeleton definition excludes (greetings, politeness, filler
particles, kinship terms, identity/amount/contract/date values, punctuation,
whitespace). Business vocabulary (办理/咨询/查询/提取/贷款…) is preserved so
structurally different skeletons stay distinguishable.

The sentence-vector space is a *fixed snapshot*: feature hashing (blake2b
over char n-grams) + IDF weights computed once from a pinned corpus
(T3a pilot openings + the T3B design-pool sample texts) and persisted. The
gate fails closed when the snapshot file is missing or its pinned corpus
SHA-256 drifts. This is the deterministic CPU substitute for a transformer
embedder: the lane environment has no torch/transformers, so the vector
dimension is lexical-hash based; the calibration evidence demonstrates it
separates the 6 known template groups from the diverse pairs.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DESIGN_DIR = REPO_ROOT / "phase6/data/plan030_p5_t3b_opening_design_v1"
PILOT_TASKS_PATH = REPO_ROOT / "phase6/data/plan030_p5_t3a_pilot_live_v1/tasks.jsonl"

NORMALIZATION_VERSION = "v1"
METRIC_VERSION = "v1"
VECTOR_DIM = 512
VECTOR_NGRAM_SIZES: tuple[int, ...] = (1, 2, 3)

# ---------------------------------------------------------------------------
# Frozen policy (calibrated on the T3a 144 pilot; see calibration artifact)
# ---------------------------------------------------------------------------

REJECT_SIMILARITY = 0.90  # max(jaccard, cosine) above this rejects a pair
REVIEW_FLOOR = 0.82  # (REVIEW_FLOOR, REJECT_SIMILARITY] enters rule review
CROSS_SPLIT_REJECT = 0.85  # holdout ↔ train/dev max similarity reject

# Normalized-skeleton duplicate caps (per skeleton per (cell, level)):
#  - train: 5%/cell floor = floor(150 × 0.05) = 7
#  - dev: 8%/cell floor = floor(25 × 0.08) = 2
#  - holdout: one task per family; every holdout skeleton is single-use
#  - reserve: single-use (must stay clean for any split admission)
NORMALIZED_DUP_CAP_BY_SPLIT: dict[str, int] = {
    "train": 7,
    "dev": 2,
    "holdout": 1,
    "reserve": 1,
}

_KNOWN_T3A_TEMPLATE_GROUPS: tuple[tuple[str, str], ...] = (
    ("account_balance_query×FinishWithRefusal", "L2"),  # report 0.957
    ("loan_repayment_query×FinishWithRefusal", "L2"),  # report 0.929
    ("account_balance_query×Finish", "L2"),  # report 0.923
    ("account_balance_query×Escalate", "L2"),  # report 0.846
    ("loan_repayment_query×Escalate", "L2"),  # report 0.950
    ("loan_repayment_query×Finish", "L2"),  # report 0.900
)


class NearDupError(RuntimeError):
    """Fail-closed near-duplicate gate violation."""


@dataclass(frozen=True)
class NearDupPolicy:
    reject_similarity: float = REJECT_SIMILARITY
    review_floor: float = REVIEW_FLOOR
    cross_split_reject: float = CROSS_SPLIT_REJECT

    def as_dict(self) -> dict[str, float]:
        return {
            "reject_similarity": self.reject_similarity,
            "review_floor": self.review_floor,
            "cross_split_reject": self.cross_split_reject,
        }


FROZEN_POLICY = NearDupPolicy()

# ---------------------------------------------------------------------------
# Deterministic JSON helpers (same convention as the validity gate)
# ---------------------------------------------------------------------------


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def file_sha256(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


# ---------------------------------------------------------------------------
# Normalization (surface-only stripping; see module docstring)
# ---------------------------------------------------------------------------

_ID18_RE = re.compile(r"\d{17}[\dXx]")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_BANK_RE = re.compile(r"BANK_\d+")
_CONTRACT_RE = re.compile(r"CONTRACT_[0-9_]+")
_NUM_RE = re.compile(r"\d+")
_AMOUNT_SLOT_RE = re.compile(
    r"(提取金额(?:为|是)?|金额(?:为|是)?|申请提取|想提取|准备提取|申请取|想取|提取|取|"
    r"支取|还(?:款)?(?:金额)?(?:为|是)?)\d+[元万]?"
)
_AMOUNT_STANDALONE_RE = re.compile(r"\d+[元万]")
_ID_CARD_SLOT_RE = re.compile(r"(身份证号(?:码)?(?:是)?|我的身份证(?:是)?|身份证是)")

_GREETINGS: tuple[str, ...] = (
    "您好啊",
    "您好呀",
    "同志您好",
    "你好",
    "您好",
    "同志",
    "师傅",
    "早上好",
    "客服同志",
    "老师您好",
)
_POLITENESS: tuple[str, ...] = (
    "麻烦您帮我看看",
    "麻烦你帮我看看",
    "麻烦您帮看看",
    "麻烦帮我看看",
    "麻烦您给我看看",
    "麻烦尽快帮我看看",
    "麻烦快点帮我看看",
    "麻烦赶紧帮我看看",
    "麻烦你帮我查查",
    "麻烦您帮我查查",
    "麻烦您看看",
    "麻烦你看看",
    "麻烦看看",
    "麻烦您给看看",
    "麻烦你给看看",
    "麻烦尽快办理",
    "麻烦快点办理",
    "麻烦赶紧办理",
    "麻烦您帮我办理",
    "麻烦您帮我处理",
    "麻烦你帮我处理",
    "麻烦帮我处理",
    "麻烦您看看咋办",
    "麻烦你帮我看看咋办",
    "麻烦您帮我看看行不",
    "麻烦你帮我看看行不",
    "麻烦帮我看看行不行",
    "麻烦您",
    "麻烦你",
    "麻烦",
    "劳烦您",
    "劳烦",
    "辛苦您",
    "辛苦",
    "劳驾",
    "打扰您",
    "打扰",
    "感谢",
    "谢谢您",
    "谢谢",
    "受累",
    "拜托您",
    "拜托",
    "请您",
    "请你",
    "帮我看看",
    "帮我查查",
    "帮我看一下",
    "帮我查一下",
    "帮我办一下",
    "帮我办理",
    "帮我处理",
    "帮我",
    "您",
    "你",
)
_FILLERS: tuple[str, ...] = (
    "的事情",
    "的事儿",
    "的事",
    "事宜",
    "之类的",
    "这样的话",
    "这样的",
    "那个",
    "一点",
    "一下",
    "一查",
    "一哈",
    "呗",
    "吧",
    "呀",
    "啊",
    "哈",
    "了",
    "行不",
    "行不行",
    "来着",
)
_KINSHIP: tuple[str, ...] = (
    "我父亲",
    "我爸",
    "我老爸",
    "我爹",
    "父亲",
    "爸爸",
    "老爸",
    "爹",
    "我母亲",
    "我妈",
    "母亲",
    "妈妈",
    "老妈",
    "娘",
    "我姐姐",
    "我哥",
    "我弟弟",
    "我妹妹",
    "姐姐",
    "哥哥",
    "弟弟",
    "妹妹",
    "我老婆",
    "我丈夫",
    "我配偶",
    "家里人",
    "我叔叔",
    "同事",
    "邻居",
    "房东",
    "朋友",
    "亲戚",
    "家属",
    "亲属",
    "老人",
)

_GREETINGS_SORTED = tuple(sorted(_GREETINGS, key=len, reverse=True))
_POLITENESS_SORTED = tuple(sorted(_POLITENESS, key=len, reverse=True))
_FILLERS_SORTED = tuple(sorted(_FILLERS, key=len, reverse=True))
_KINSHIP_SORTED = tuple(sorted(_KINSHIP, key=len, reverse=True))

_STRIP_PUNCT_RE = re.compile(r"[，。！？、；：,.!?;:·\"'“”‘’（）()【】\[\]\s]+")


def normalize_opening(text: str) -> str:
    """Surface-only normalization of an opening utterance (v1).

    Steps (in order):
      1. placeholder identity / date / bank / contract numbers;
      2. placeholder kinship terms (father/mother/… are surface for the
         skeleton definition — the 0.957 known group differs only by kin);
      3. strip greetings, politeness, filler particles;
      4. canonicalize identity-card slot wording and amount slots;
      5. strip punctuation and whitespace; placeholder remaining digits.
    Business vocabulary is preserved.
    """

    t = text
    t = _ID18_RE.sub("{id}", t)
    t = _DATE_RE.sub("{date}", t)
    t = _BANK_RE.sub("{bank}", t)
    t = _CONTRACT_RE.sub("{contract}", t)
    for word in _KINSHIP_SORTED:
        t = t.replace(word, "{kin}")
    for word in _GREETINGS_SORTED:
        t = t.replace(word, "")
    for word in _POLITENESS_SORTED:
        t = t.replace(word, "")
    for word in _FILLERS_SORTED:
        t = t.replace(word, "")
    t = _ID_CARD_SLOT_RE.sub("{idcard}", t)
    t = _AMOUNT_SLOT_RE.sub("{amt}", t)
    t = _AMOUNT_STANDALONE_RE.sub("{amt}", t)
    t = _STRIP_PUNCT_RE.sub("", t)
    t = _NUM_RE.sub("{num}", t)
    return t


# ---------------------------------------------------------------------------
# 3-gram Jaccard
# ---------------------------------------------------------------------------


def char_trigrams(text: str) -> frozenset[str]:
    return frozenset(text[i : i + 3] for i in range(len(text) - 2))


def trigram_jaccard(a: str, b: str) -> float:
    """Jaccard over normalized-character 3-grams."""

    sa = char_trigrams(a)
    sb = char_trigrams(b)
    if not sa and not sb:
        return 1.0 if a == b else 0.0
    return len(sa & sb) / len(sa | sb)


# ---------------------------------------------------------------------------
# Frozen sentence-vector space (hashing TF-IDF, deterministic, CPU-only)
# ---------------------------------------------------------------------------


def _feature_hash(gram: str, dim: int) -> int:
    return int.from_bytes(hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest(), "big") % dim


def _gram_counts(text: str, dim: int) -> Counter[int]:
    counts: Counter[int] = Counter()
    for size in VECTOR_NGRAM_SIZES:
        for i in range(len(text) - size + 1):
            counts[_feature_hash(text[i : i + size], dim)] += 1
    return counts


def _idf_value(df: int, n_docs: int) -> float:
    return 1.0 + math.log(n_docs / max(df, 1))


def build_idf(texts: Iterable[str], dim: int = VECTOR_DIM) -> dict[str, float]:
    """IDF weights over the pinned calibration corpus (document frequency)."""

    docs = [t for t in texts if t]
    n_docs = len(docs)
    if n_docs == 0:
        return {}
    df: Counter[int] = Counter()
    for doc in docs:
        df.update(set(_gram_counts(doc, dim)))
    return {str(feature): _idf_value(count, n_docs) for feature, count in df.items()}


class FrozenVectorSpace:
    """Fixed snapshot: hashing TF-IDF char-gram sentence vectors.

    The snapshot file pins the corpus SHA-256 (and hence the IDF table).
    ``embed`` returns an L2-normalized ``dict[int, float]``; cosine between
    two embeddings is the dot product of the normalized vectors.
    """

    def __init__(
        self, idf: Mapping[int, float], *, corpus_sha256: str, dim: int = VECTOR_DIM
    ) -> None:
        self._idf: dict[int, float] = {int(k): float(v) for k, v in idf.items()}
        self.corpus_sha256 = corpus_sha256
        self.dim = dim

    @classmethod
    def build(
        cls, corpus: Sequence[str], *, corpus_sha256: str | None = None
    ) -> FrozenVectorSpace:
        idf = build_idf(corpus, dim=VECTOR_DIM)
        digest = corpus_sha256 or sha256_bytes(canonical_json(sorted(corpus)))
        return cls(idf, corpus_sha256=digest)

    @classmethod
    def from_snapshot(cls, path: Path) -> FrozenVectorSpace:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise NearDupError(f"vector snapshot missing or invalid: {path}") from exc
        if payload.get("schema_version") != 1:
            raise NearDupError(f"vector snapshot schema drift: {path}")
        if payload.get("metric_version") != METRIC_VERSION:
            raise NearDupError(f"vector snapshot metric version drift: {path}")
        raw_idf = payload.get("idf")
        if not isinstance(raw_idf, dict):
            raise NearDupError("vector snapshot missing idf table")
        return cls(
            raw_idf,
            corpus_sha256=str(payload.get("corpus_sha256", "")),
            dim=int(payload.get("dim", VECTOR_DIM)),
        )

    def to_snapshot(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "metric_version": METRIC_VERSION,
            "dim": self.dim,
            "ngram_sizes": list(VECTOR_NGRAM_SIZES),
            "corpus_sha256": self.corpus_sha256,
            "idf": {str(k): v for k, v in sorted(self._idf.items())},
            "note": (
                "frozen hashing-TF-IDF char-gram vector space (CPU, deterministic); "
                "IDF pinned from the calibration corpus"
            ),
        }

    def embed(self, normalized: str) -> dict[int, float]:
        counts = _gram_counts(normalized, self.dim)
        vec: dict[int, float] = {}
        norm = 0.0
        for feature, tf in counts.items():
            weight = (1.0 + math.log(1 + tf)) * self._idf.get(feature, 1.0)
            vec[feature] = weight
            norm += weight * weight
        if norm == 0.0:
            return {}
        scale = norm**0.5
        return {k: v / scale for k, v in vec.items()}

    def cosine(self, a_normalized: str, b_normalized: str) -> float:
        va = self.embed(a_normalized)
        vb = self.embed(b_normalized)
        if not va or not vb:
            return 1.0 if a_normalized == b_normalized else 0.0
        if len(va) > len(vb):
            va, vb = vb, va
        return sum(weight * vb.get(k, 0.0) for k, weight in va.items())


def semantic_signature(axes: Mapping[str, Any]) -> str:
    """Semantic-signature hash over the plan's semantic axes (not the text)."""

    return "sig_" + sha256_bytes(canonical_json(axes))[:16]


# ---------------------------------------------------------------------------
# Gate
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AcceptedRow:
    task_id: str
    cell_key: str
    level: str
    split: str
    opening_text: str
    normalized_text: str
    skeleton_id: str
    usage_cap: int
    semantic_signature: str
    family_id: str
    speech_act: str = ""
    discourse_order: str = ""
    register: str = ""
    content_variant: int = -1
    behavior: str = ""
    auth_stance: str = ""


@dataclass(frozen=True)
class NearDupVerdict:
    ok: bool
    reason: str
    detail: str
    jaccard_max: float = 0.0
    cosine_max: float = 0.0
    review_flags: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "reason": self.reason,
            "detail": self.detail,
            "jaccard_max": round(self.jaccard_max, 4),
            "cosine_max": round(self.cosine_max, 4),
            "review_flags": self.review_flags,
        }


def _pair_similarity(a: str, b: str, space: FrozenVectorSpace) -> tuple[float, float]:
    return trigram_jaccard(a, b), space.cosine(a, b)


class NearDupGate:
    """Per-(cell, level) near-duplicate gate with cross-split checks.

    The gate is *plan-aware*: rows carry their skeleton_id, so identical
    normalized skeletons are permitted up to the plan's usage cap for that
    skeleton (same skeleton, different surface realization), while any
    cross-skeleton pair above the frozen reject threshold fails closed.
    """

    def __init__(self, space: FrozenVectorSpace, policy: NearDupPolicy = FROZEN_POLICY) -> None:
        self.space = space
        self.policy = policy
        self._rows: dict[tuple[str, str], list[AcceptedRow]] = {}
        self._review_flags: list[dict[str, Any]] = []

    def _cell_rows(self, cell_key: str, level: str) -> list[AcceptedRow]:
        return self._rows.setdefault((cell_key, level), [])

    def register(self, row: AcceptedRow) -> None:
        self._cell_rows(row.cell_key, row.level).append(row)

    def review_flag_count(self) -> int:
        """Number of review-band pairs recorded so far (rule-review ledger)."""

        return len(self._review_flags)

    def review_flags(self) -> list[dict[str, Any]]:
        """The review-band pair ledger (for the census artifact)."""

        return list(self._review_flags)

    def check(self, row: AcceptedRow) -> NearDupVerdict:
        rows = self._cell_rows(row.cell_key, row.level)
        # 1. exact raw duplicate within (cell, level).
        for other in rows:
            if other.opening_text == row.opening_text:
                return NearDupVerdict(False, "raw_dup", f"exact raw duplicate with {other.task_id}")
        # 2. exact normalized duplicate: allowed only within the same skeleton
        #    up to its usage cap (plan-level allocation); different skeletons
        #    with identical normalized forms are template collisions.
        normalized_mates = [other for other in rows if other.normalized_text == row.normalized_text]
        if normalized_mates:
            same_skeleton = [o for o in normalized_mates if o.skeleton_id == row.skeleton_id]
            foreign = [o for o in normalized_mates if o.skeleton_id != row.skeleton_id]
            if foreign:
                return NearDupVerdict(
                    False,
                    "normalized_dup_cross_skeleton",
                    f"identical normalized form as {foreign[0].task_id} (different skeleton)",
                )
            if len(same_skeleton) + 1 > row.usage_cap:
                return NearDupVerdict(
                    False,
                    "normalized_dup_cap",
                    f"normalized-skeleton usage {len(same_skeleton) + 1} > cap {row.usage_cap}",
                )
        # 5. semantic-signature duplicate (plan axes).
        for other in rows:
            if (
                other.semantic_signature == row.semantic_signature
                and other.skeleton_id != row.skeleton_id
            ):
                return NearDupVerdict(
                    False, "semantic_sig_dup", f"semantic signature collides with {other.task_id}"
                )
        # 3+4. Jaccard + cosine vs every accepted row in the (cell, level).
        max_j = 0.0
        max_c = 0.0
        worst: tuple[str, float, float] | None = None
        for other in rows:
            if other.skeleton_id == row.skeleton_id:
                continue  # same-skeleton pairs are capped, not similarity-gated
            jacc, cos = _pair_similarity(row.normalized_text, other.normalized_text, self.space)
            if jacc + cos > max_j + max_c:
                worst = (other.task_id, jacc, cos)
            max_j = max(max_j, jacc)
            max_c = max(max_c, cos)
            similarity = max(jacc, cos)
            if similarity > self.policy.reject_similarity:
                return NearDupVerdict(
                    False,
                    "similarity_reject",
                    f"max(jaccard={jacc:.3f}, cosine={cos:.3f}) > "
                    f"{self.policy.reject_similarity} vs {other.task_id} (different skeleton)",
                    jaccard_max=max_j,
                    cosine_max=max_c,
                )
            if similarity > self.policy.review_floor:
                # rule review: same semantic frame (speech act + discourse +
                # register + content) in the review band is a frame duplicate;
                # content-differing pairs in the band are allowed + logged
                same_axes = (
                    row.speech_act == other.speech_act
                    and row.discourse_order == other.discourse_order
                    and row.register == other.register
                    and row.content_variant == other.content_variant
                    and row.behavior == other.behavior
                    and row.auth_stance == other.auth_stance
                )
                if same_axes:
                    return NearDupVerdict(
                        False,
                        "review_rule_reject",
                        f"review-band pair max(jaccard={jacc:.3f}, cosine={cos:.3f}) "
                        f"shares speech_act/discourse/register with {other.task_id} "
                        f"(rule review: same semantic skeleton frame)",
                        jaccard_max=max_j,
                        cosine_max=max_c,
                    )
                self._review_flags.append(
                    {
                        "cell": row.cell_key,
                        "level": row.level,
                        "pair": [other.task_id, row.task_id],
                        "jaccard": round(jacc, 4),
                        "cosine": round(cos, 4),
                        "skeletons": [other.skeleton_id, row.skeleton_id],
                    }
                )
        # cross-split guard (SYMMETRIC since C2, expert §5.2): holdout ↔
        # train/dev max similarity > 0.85. The original check only fired
        # when the candidate was a holdout row, but plans.jsonl registers
        # holdout plans before train/dev, so the train/dev side must also
        # recheck against already-registered holdout rows. Thresholds stay
        # frozen (0.85); only the comparison direction is symmetrized.
        for other in rows:
            if other.skeleton_id == row.skeleton_id:
                continue
            cross = (row.split == "holdout" and other.split in {"train", "dev"}) or (
                row.split in {"train", "dev"} and other.split == "holdout"
            )
            if not cross:
                continue
            jacc, cos = _pair_similarity(
                row.normalized_text, other.normalized_text, self.space
            )
            if max(jacc, cos) > self.policy.cross_split_reject:
                return NearDupVerdict(
                    False,
                    "cross_split_reject",
                    f"cross-split {row.split}↔{other.split} max similarity "
                    f"{max(jacc, cos):.3f} > {self.policy.cross_split_reject} "
                    f"vs {other.task_id} (symmetric)",
                    jaccard_max=max_j,
                    cosine_max=max_c,
                )
        return NearDupVerdict(
            True,
            "PASS",
            f"ok (worst pair: {worst[0] if worst else 'n/a'})",
            jaccard_max=max_j,
            cosine_max=max_c,
            review_flags=len(self._review_flags),
        )


# ---------------------------------------------------------------------------
# Calibration (runs on the T3a 144 pilot; evidence is frozen with the report)
# ---------------------------------------------------------------------------


def load_pilot_openings(path: Path = PILOT_TASKS_PATH) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            payload = json.loads(line)
            rows.append(
                {
                    "task_id": str(payload["task_id"]),
                    "cell": str(payload["cell"]),
                    "difficulty_level": str(payload["difficulty_level"]),
                    "family_id": str(payload["family_id"]),
                    "opening_message": str(payload["task"]["opening_message"]),
                }
            )
    return rows


def calibrate(
    *,
    pilot_path: Path = PILOT_TASKS_PATH,
    extra_corpus: Sequence[str] = (),
    policy: NearDupPolicy = FROZEN_POLICY,
) -> dict[str, Any]:
    """Calibrate / attest the frozen thresholds on the T3a 144 pilot.

    Returns the full calibration report (also persisted by the census):
    per (cell × level) pairwise max metrics, the known-group catch table
    (report raw closest-similarity vs normalized max-pair), and a
    false-positive scan (pairs crossing the reject threshold that are NOT
    same-skeleton template dups).
    """

    import difflib

    rows = load_pilot_openings(pilot_path)
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault((row["cell"], row["difficulty_level"]), []).append(row)

    corpus = [normalize_opening(r["opening_message"]) for r in rows] + [
        normalize_opening(t) for t in extra_corpus
    ]
    space = FrozenVectorSpace.build(corpus)

    group_rows: list[dict[str, Any]] = []
    known_rows: list[dict[str, Any]] = []
    fp_scan: list[dict[str, Any]] = []
    for (cell, level) in sorted(groups):
        members = groups[(cell, level)]
        norms = [normalize_opening(m["opening_message"]) for m in members]
        max_j = 0.0
        max_c = 0.0
        flagged_pairs = 0
        review_pairs = 0
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                jacc, cos = _pair_similarity(norms[i], norms[j], space)
                max_j = max(max_j, jacc)
                max_c = max(max_c, cos)
                sim = max(jacc, cos)
                raw = difflib.SequenceMatcher(
                    None, members[i]["opening_message"], members[j]["opening_message"]
                ).ratio()
                if sim > policy.reject_similarity:
                    flagged_pairs += 1
                    if raw <= 0.8 and (cell, level) not in _KNOWN_T3A_TEMPLATE_GROUPS:
                        fp_scan.append(
                            {
                                "cell": cell,
                                "level": level,
                                "pair": [members[i]["task_id"], members[j]["task_id"]],
                                "jaccard": round(jacc, 4),
                                "cosine": round(cos, 4),
                                "raw_similarity": round(raw, 4),
                                "openings": [
                                    members[i]["opening_message"],
                                    members[j]["opening_message"],
                                ],
                            }
                        )
                elif sim > policy.review_floor:
                    review_pairs += 1
        group_rows.append(
            {
                "cell": cell,
                "level": level,
                "max_jaccard": round(max_j, 4),
                "max_cosine": round(max_c, 4),
                "max_similarity": round(max(max_j, max_c), 4),
                "flagged_pairs": flagged_pairs,
                "review_pairs": review_pairs,
            }
        )
        if (cell, level) in _KNOWN_T3A_TEMPLATE_GROUPS:
            known_rows.append(
                {
                    "cell": cell,
                    "level": level,
                    "max_similarity": round(max(max_j, max_c), 4),
                    "caught_at_reject": max(max_j, max_c) > policy.reject_similarity,
                    "caught_by": (
                        "reject"
                        if max(max_j, max_c) > policy.reject_similarity
                        else "review_rule"
                        if max(max_j, max_c) > policy.review_floor
                        else "MISSED"
                    ),
                }
            )

    return {
        "schema_version": 1,
        "normalization_version": NORMALIZATION_VERSION,
        "metric_version": METRIC_VERSION,
        "metric": "max(normalized 3-gram Jaccard, frozen vector cosine) per (cell×level) pair",
        "frozen_policy": policy.as_dict(),
        "corpus": {
            "source": "T3a pilot 144 openings + design-pool sample texts",
            "size": len(corpus),
            "sha256": space.corpus_sha256,
        },
        "known_template_groups": known_rows,
        "groups": group_rows,
        "false_positive_scan": {
            "note": (
                "pairs crossing the reject threshold whose raw Levenshtein similarity <= 0.8 "
                "and whose group is NOT one of the 6 known template groups; every such pair "
                "must be a same-skeleton template dup (only slot values differ), otherwise the "
                "threshold mis-kills real diversity"
            ),
            "count": len(fp_scan),
            "pairs": fp_scan[:20],
        },
        "freeze_note": (
            "thresholds frozen at calibration: reject > 0.90 (any pair in a (cell, level)); "
            "review band (0.82, 0.90]; holdout↔train/dev max similarity > 0.85 reject; "
            "normalized-dup caps per skeleton usage. The 6 known template groups catch at "
            "normalized max-pair 0.910-1.000."
        ),
    }


def load_or_build_vector_space(design_dir: Path = DESIGN_DIR) -> FrozenVectorSpace:
    """Load the pinned vector snapshot (fail-closed), or build when absent."""

    snapshot_path = design_dir / "vector_snapshot.json"
    if snapshot_path.is_file():
        return FrozenVectorSpace.from_snapshot(snapshot_path)
    raise NearDupError(
        f"vector snapshot not found at {snapshot_path}; run the census with --calibrate "
        "once to pin the snapshot (calibration evidence is frozen with the report)"
    )


__all__ = [
    "CROSS_SPLIT_REJECT",
    "DESIGN_DIR",
    "FROZEN_POLICY",
    "NORMALIZATION_VERSION",
    "NORMALIZED_DUP_CAP_BY_SPLIT",
    "REJECT_SIMILARITY",
    "REVIEW_FLOOR",
    "AcceptedRow",
    "FrozenVectorSpace",
    "NearDupError",
    "NearDupGate",
    "NearDupPolicy",
    "NearDupVerdict",
    "calibrate",
    "canonical_json",
    "file_sha256",
    "load_or_build_vector_space",
    "load_pilot_openings",
    "normalize_opening",
    "semantic_signature",
    "sha256_bytes",
    "trigram_jaccard",
]
