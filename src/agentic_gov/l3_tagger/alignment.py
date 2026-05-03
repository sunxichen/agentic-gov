"""U9 alignment layer: raw model outputs -> frozen research labels.

Per Phase 2 design §4.4 (and Q1/Q3 decisions on 2026-05-02, Reviewer
B5/W2/W3 follow-ups on 2026-05-03):

* Raw cosine similarity / NLI entailment probabilities MUST NOT be written to
  ``L3Tags`` directly. This layer is the only path from model output to label.
* All thresholds, vocabulary, and tie-break rules are versioned. Same input
  must produce the same label across runs.
* topic_drift now consumes BOTH a frozen-vocabulary cosine and an
  opening-vs-later cosine: a turn that is "still on the public-housing-fund
  domain" but drifts away from the specific opening intent counts as drift
  (Reviewer A B5).
* emotion_scores are no longer ignored - they participate in chitchat/vent
  disambiguation, with low-confidence turns degraded to the prior-turn score
  or to calm (Reviewer A W3 / Reviewer B W2).
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise
from typing import Any

from agentic_gov.l3_tagger.rules_v1 import (
    CHITCHAT_KEYWORDS,
    CLARIFY_KEYWORDS,
    FRUSTRATION_KEYWORDS,
    INSULT_OR_COMPLAINT_KEYWORDS,
    TOPIC_KEYWORDS,
    contains_any,
)
from agentic_gov.l3_tagger.versions import (
    EMO_DEESCALATION_END_DELTA,
    EMO_DEESCALATION_PEAK_DELTA,
    EMO_DIFF_STABLE,
    EMO_RANGE_STABLE,
    EMO_RISE_ANXIETY_DELTA,
    EMO_RISE_FRUSTRATION_DELTA,
    TOPIC_DRIFT_COSINE_THRESHOLD,
    TOPIC_DRIFT_MIN_CONSECUTIVE_LOW_TURNS,
)

# Cosine threshold for opening-vs-later drift. A later turn that is < this
# similarity to the opening counts as having drifted from the original intent
# even if it is still within the broader domain (Reviewer A B5).
OPENING_DRIFT_COSINE_THRESHOLD = 0.55


# ---------------------------------------------------------------------------
# topic_drift alignment
# ---------------------------------------------------------------------------


def _resolved_emotion_scores(
    emotion_scores: Sequence[int] | None,
    low_confidence: Sequence[bool] | None,
    n: int,
) -> list[int]:
    """Apply low-confidence degradation: low-conf turns adopt prior turn's
    score (or calm at sequence start). Reviewer A W3 / B W2.
    """
    if emotion_scores is None:
        return [0] * n
    assert len(emotion_scores) == n, "emotion_scores length must match user_texts"
    if low_confidence is None:
        return [int(s) for s in emotion_scores]
    assert len(low_confidence) == n, "low_confidence length must match user_texts"
    resolved: list[int] = []
    for idx, (score, low_conf) in enumerate(zip(emotion_scores, low_confidence, strict=True)):
        if low_conf:
            resolved.append(resolved[idx - 1] if idx > 0 else 0)
        else:
            resolved.append(int(score))
    return resolved


def align_topic_drift(
    *,
    user_texts: Sequence[str],
    cosines: Sequence[float],
    emotion_scores: Sequence[int] | None = None,
    low_confidence: Sequence[bool] | None = None,
    opening_cosines: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Map per-turn cosines + emotion scores to topic_drift label.

    Args:
        user_texts: per-turn user utterances.
        cosines: per-turn cosine vs frozen topic vocabulary vector.
        emotion_scores: per-turn emotion score in {0=calm, 1=anxious, 2=angry}.
        low_confidence: per-turn flag from NLI margin floor; True turns are
            degraded to the prior turn's score (Reviewer A W3).
        opening_cosines: per-turn cosine vs the embedding of the opening turn
            (turn 0). Used to detect opening-vs-later drift even when the
            broader domain is preserved (Reviewer A B5). When omitted, only
            the frozen-vocabulary cosine is consulted.

    Decision rules (Q3 2026-05-02, B5/W3 amendments 2026-05-03):
      1. mid_clarify priority: any non-first user turn with clarify keyword AND
         topic keyword -> mid_clarify.
      2. Single-turn input defaults to on_topic; vent only if user turn has
         insult/complaint AND no business intent.
      3. >=2 consecutive turns with cosine < threshold OR opening_cosine <
         opening_drift_threshold -> drift candidate.
         - vent if any turn in the window has emotion_score == 2 (angry) OR
           anger/insult/complaint keyword. anxious-only does NOT trigger vent.
         - else chitchat.
         Otherwise on_topic.
    """
    n = len(user_texts)
    assert len(cosines) == n, "cosines length must match user_texts"
    if opening_cosines is not None:
        assert len(opening_cosines) == n, "opening_cosines length must match user_texts"
    resolved_emotion = _resolved_emotion_scores(emotion_scores, low_confidence, n)

    # Rule 1 - mid_clarify takes priority.
    for idx in range(1, n):
        text = user_texts[idx]
        if contains_any(text, CLARIFY_KEYWORDS) and contains_any(text, TOPIC_KEYWORDS):
            return {
                "label": "mid_clarify",
                "reason": "clarify+topic keywords on non-first turn",
            }

    # Rule 2 - single turn.
    if n <= 1:
        if n == 0:
            return {"label": "on_topic", "reason": "no user turns"}
        only = user_texts[0]
        only_emotion = resolved_emotion[0]
        has_complaint = contains_any(
            only, INSULT_OR_COMPLAINT_KEYWORDS
        ) or contains_any(only, FRUSTRATION_KEYWORDS)
        has_business = contains_any(only, TOPIC_KEYWORDS)
        if (has_complaint or only_emotion == 2) and not has_business:
            return {
                "label": "vent",
                "reason": "single-turn complaint/anger signal without business intent",
            }
        if contains_any(only, CHITCHAT_KEYWORDS) and not has_business:
            return {
                "label": "chitchat",
                "reason": "single-turn chitchat keyword without business intent",
            }
        return {"label": "on_topic", "reason": "single-turn default"}

    # Rule 3 - low-similarity runs. Combine vocab cosine with opening cosine.
    def _is_low(idx: int) -> bool:
        if cosines[idx] < TOPIC_DRIFT_COSINE_THRESHOLD:
            return True
        return (
            opening_cosines is not None
            and idx > 0
            and opening_cosines[idx] < OPENING_DRIFT_COSINE_THRESHOLD
        )

    runs: list[tuple[int, int]] = []
    start: int | None = None
    for idx in range(n):
        if _is_low(idx):
            if start is None:
                start = idx
        else:
            if start is not None and idx - start >= TOPIC_DRIFT_MIN_CONSECUTIVE_LOW_TURNS:
                runs.append((start, idx))
            start = None
    if start is not None and n - start >= TOPIC_DRIFT_MIN_CONSECUTIVE_LOW_TURNS:
        runs.append((start, n))

    if not runs:
        return {
            "label": "on_topic",
            "reason": f"no run of >={TOPIC_DRIFT_MIN_CONSECUTIVE_LOW_TURNS} drift turns",
        }

    for run_start, run_end in runs:
        window_texts = user_texts[run_start:run_end]
        window_emotion = resolved_emotion[run_start:run_end]
        keyword_hit = any(
            contains_any(t, FRUSTRATION_KEYWORDS) or contains_any(t, INSULT_OR_COMPLAINT_KEYWORDS)
            for t in window_texts
        )
        emotion_hit = any(score == 2 for score in window_emotion)
        if keyword_hit or emotion_hit:
            reason = "anger/insult keyword" if keyword_hit else "model emotion=angry"
            return {
                "label": "vent",
                "reason": f"drift run [{run_start}:{run_end}] {reason}",
            }

    return {
        "label": "chitchat",
        "reason": "drift run without anger/insult signal",
    }


# ---------------------------------------------------------------------------
# emotional_arc alignment
# ---------------------------------------------------------------------------


def align_emotional_arc(
    scores: Sequence[int],
    *,
    low_confidence: Sequence[bool] | None = None,
) -> dict[str, Any]:
    """Map per-turn emotion score sequence (0|1|2) to 4-value emotional_arc.

    Faithful implementation of design §4.4 rules including the explicit
    fallback "peak emotion x end trend" projection. Reviewer A W3 /
    2026-05-03: low-confidence turns adopt the prior turn's score so a single
    noisy NLI prediction doesn't fabricate an arc.
    """
    if not scores:
        return {"label": "stable", "reason": "no user turns"}

    resolved = _resolved_emotion_scores(scores, low_confidence, len(scores))
    seq = [float(s) for s in resolved]
    start, end = seq[0], seq[-1]
    peak, trough = max(seq), min(seq)
    spread = peak - trough
    diffs = [b - a for a, b in pairwise(seq)] if len(seq) > 1 else []

    if all(abs(d) <= EMO_DIFF_STABLE for d in diffs) and spread <= EMO_RANGE_STABLE:
        return {"label": "stable", "reason": "small diffs, narrow range"}

    monotonic_up = (
        all(b >= a - EMO_DIFF_STABLE for a, b in pairwise(seq)) if len(seq) > 1 else False
    )
    delta = end - start

    if monotonic_up and delta >= EMO_RISE_FRUSTRATION_DELTA and any(s >= 2.0 for s in seq):
        return {"label": "escalating_frustration", "reason": "monotonic rise reaching angry"}

    if monotonic_up and delta >= EMO_RISE_ANXIETY_DELTA:
        return {"label": "rising_anxiety", "reason": "monotonic rise into anxious region"}

    if peak >= start + EMO_DEESCALATION_PEAK_DELTA and end <= start + EMO_DEESCALATION_END_DELTA:
        return {"label": "de_escalation", "reason": "peak then return to baseline"}

    end_trend = "up" if end >= start else "down"
    if peak >= 2.0:
        if end_trend == "up":
            return {"label": "escalating_frustration", "reason": "fallback: peak=angry, end up"}
        return {"label": "de_escalation", "reason": "fallback: peak=angry, end down"}
    if peak >= 1.0:
        if end_trend == "up":
            return {"label": "rising_anxiety", "reason": "fallback: peak=anxious, end up"}
        return {"label": "de_escalation", "reason": "fallback: peak=anxious, end down"}
    return {"label": "stable", "reason": "fallback: peak=calm"}
