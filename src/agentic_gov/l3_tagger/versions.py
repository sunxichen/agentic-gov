"""Version registry for U9 L3 tagger backends, alignment, thresholds.

All version strings are frozen and participate in cache keys.
"""

from __future__ import annotations

from typing import Final

# Backend identifiers (research label).
BACKEND_RULES_V1: Final[str] = "rules_v1"
BACKEND_MODEL_V1: Final[str] = "model_v1"

# Concrete model targets used by model_v1 (recorded in audit).
TARGET_TOPIC_DRIFT_BACKEND: Final[str] = (
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
# Decision 2026-05-02 (Q1): primary emotional backend uses zero-shot NLI via
# mDeBERTa-v3-base-mnli-xnli. Erlangshen-Roberta-110M-Sentiment is retained as
# optional audit signal only and is NOT the primary classifier.
TARGET_EMOTIONAL_ARC_BACKEND: Final[str] = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
TARGET_EMOTIONAL_ARC_AUDIT_BACKEND: Final[str] = "IDEA-CCNL/Erlangshen-Roberta-110M-Sentiment"

# Topic vocabulary version (frozen 2026-05-02 per Q2).
TOPIC_VOCAB_VERSION: Final[str] = "topic_vocab_v1"

# Alignment layer version. Bump when alignment rule logic changes.
# v2 (2026-05-12, Stage A P1 follow-up): business-intent guard on multi-turn
# drift runs, vent now requires explicit complaint/insult keywords (no
# emotion-only triggering), and emotional_arc downgrades angry-without-
# complaint turns to anxious. See research-proposal/phase2-nli-llm-hybrid-
# calibration-plan.md §§4.3 + §9.2.
TOPIC_DRIFT_ALIGNMENT_VERSION: Final[str] = "topic_drift_align_v2"
EMOTIONAL_ARC_ALIGNMENT_VERSION: Final[str] = "emotional_arc_align_v2"

# Threshold version. "bootstrap" until Step 6 dry-run calibration freezes it.
TOPIC_DRIFT_THRESHOLD_VERSION: Final[str] = "bootstrap_2026_05_02"
EMOTIONAL_ARC_THRESHOLD_VERSION: Final[str] = "bootstrap_2026_05_02"

# Bootstrap thresholds.
TOPIC_DRIFT_COSINE_THRESHOLD: Final[float] = 0.4
TOPIC_DRIFT_MIN_CONSECUTIVE_LOW_TURNS: Final[int] = 2

# emotional_arc score-sequence rule thresholds (per design §4.4).
EMO_DIFF_STABLE: Final[float] = 0.3
EMO_RANGE_STABLE: Final[float] = 0.5
EMO_RISE_ANXIETY_DELTA: Final[float] = 0.8
EMO_RISE_FRUSTRATION_DELTA: Final[float] = 1.0
EMO_DEESCALATION_PEAK_DELTA: Final[float] = 0.8
EMO_DEESCALATION_END_DELTA: Final[float] = 0.3

# Calibrated NLI margin floor used to declare an emotion class confident.
NLI_MARGIN_FLOOR: Final[float] = 0.05


def all_versions() -> dict[str, str]:
    """Return a flat dict of every U9 version constant for audit/cache keys."""
    return {
        "topic_vocab_version": TOPIC_VOCAB_VERSION,
        "topic_drift_alignment_version": TOPIC_DRIFT_ALIGNMENT_VERSION,
        "emotional_arc_alignment_version": EMOTIONAL_ARC_ALIGNMENT_VERSION,
        "topic_drift_threshold_version": TOPIC_DRIFT_THRESHOLD_VERSION,
        "emotional_arc_threshold_version": EMOTIONAL_ARC_THRESHOLD_VERSION,
    }
