"""Phase 2 U9 L3 post-hoc tagger - public API.

Backend selection (Q4 / decision 2026-05-02, Reviewer A B1 follow-up
2026-05-03):

* ``model_v1`` is the default for every public entrypoint
  (``tag_trajectory``, ``tag_trajectories``, ``annotate_trajectory_payload``,
  ``classifier_backend_versions``). No implicit downgrade: ``rules_v1`` only
  runs when the caller passes ``backend="rules_v1"`` or sets the env var
  ``AGENTIC_GOV_U9_BACKEND=rules_v1``.
* ``rules_v1`` is preserved as a deterministic, model-free fallback for CI
  and unit tests.

Batch behavior (Reviewer A B3, 2026-05-03):

* ``tag_trajectories`` flattens user turns across ALL trajectories, calls the
  topic embedder once and the NLI pipeline once, then reconstructs per-
  trajectory diagnostics. Single-trajectory ``tag_trajectory`` reuses the
  same flat path so the model is invoked once even from the singleton
  entrypoint.

Per-output metadata (Reviewer A B4, 2026-05-03):

* ``annotate_trajectory_payload`` writes ``l3_tags_meta`` alongside
  ``l3_tags``: backend identifier, topic/emotion model ids + hash prefixes,
  alignment versions, and threshold versions. ``trajectory.metadata.l3_tags``
  remains the primary tag block.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Mapping, Sequence
from typing import Any

from agentic_gov.constants import L3_TAG_VALUE_ENUMS
from agentic_gov.l3_tagger.alignment import align_emotional_arc, align_topic_drift
from agentic_gov.l3_tagger.cache import TaggerCache, derive_key
from agentic_gov.l3_tagger.rules_v1 import (
    TurnView,
    tag_correction_pattern,
    tag_emotional_arc,
    tag_info_release_pattern,
    tag_topic_drift,
    tag_trajectory_rules_v1,
    tag_turn_count,
    tag_utterance_length_profile,
    turns_from_trajectory,
    user_turn_texts,
)
from agentic_gov.l3_tagger.versions import (
    BACKEND_MODEL_V1,
    BACKEND_RULES_V1,
    EMOTIONAL_ARC_ALIGNMENT_VERSION,
    EMOTIONAL_ARC_THRESHOLD_VERSION,
    TARGET_EMOTIONAL_ARC_AUDIT_BACKEND,
    TARGET_EMOTIONAL_ARC_BACKEND,
    TARGET_TOPIC_DRIFT_BACKEND,
    TOPIC_DRIFT_ALIGNMENT_VERSION,
    TOPIC_DRIFT_THRESHOLD_VERSION,
    TOPIC_VOCAB_VERSION,
)
from agentic_gov.schemas.task import L3Tags

# Legacy aliases kept for backward compatibility with existing snapshot tests.
TOPIC_DRIFT_BACKEND: str = BACKEND_RULES_V1
EMOTIONAL_ARC_BACKEND: str = BACKEND_RULES_V1


def _resolve_backend(backend: str | None) -> str:
    if backend is not None:
        chosen = backend
    else:
        chosen = os.environ.get("AGENTIC_GOV_U9_BACKEND", BACKEND_MODEL_V1)
    if chosen not in {BACKEND_RULES_V1, BACKEND_MODEL_V1}:
        raise ValueError(f"unknown U9 backend: {chosen!r}")
    return chosen


def _read_value(source: Any, key: str, default: Any = None) -> Any:
    if isinstance(source, Mapping):
        return source.get(key, default)
    return getattr(source, key, default)


def _validate_enum(tags: dict[str, str]) -> None:
    for dimension, value in tags.items():
        if value not in L3_TAG_VALUE_ENUMS[dimension]:
            raise AssertionError(f"{dimension}={value!r} is not in frozen L3 enum")


def classifier_backend_versions(backend: str | None = None) -> dict[str, str]:
    """Expose the currently-configured U9 backends for downstream audit.

    Default (no kwarg) reports model_v1 - matching the post-Step-4.6 default
    so synthesis pipelines never silently use rules_v1. Pass
    ``backend="rules_v1"`` for the rules-only signature.
    """
    chosen = _resolve_backend(backend)
    if chosen == BACKEND_RULES_V1:
        return {
            "backend": BACKEND_RULES_V1,
            "topic_drift_backend": BACKEND_RULES_V1,
            "emotional_arc_backend": BACKEND_RULES_V1,
        }
    return {
        "backend": BACKEND_MODEL_V1,
        "topic_drift_backend": TARGET_TOPIC_DRIFT_BACKEND,
        "emotional_arc_backend": TARGET_EMOTIONAL_ARC_BACKEND,
        "emotional_arc_audit_backend": TARGET_EMOTIONAL_ARC_AUDIT_BACKEND,
        "topic_vocab_version": TOPIC_VOCAB_VERSION,
        "topic_drift_alignment_version": TOPIC_DRIFT_ALIGNMENT_VERSION,
        "topic_drift_threshold_version": TOPIC_DRIFT_THRESHOLD_VERSION,
        "emotional_arc_alignment_version": EMOTIONAL_ARC_ALIGNMENT_VERSION,
        "emotional_arc_threshold_version": EMOTIONAL_ARC_THRESHOLD_VERSION,
    }


# ---------------------------------------------------------------------------
# Batched model_v1 core.
# ---------------------------------------------------------------------------


def _trajectory_signature(trajectory: Any) -> str:
    """Deterministic hash of the FULL trajectory turn sequence.

    Reviewer 2026-05-03 B1: keying the final cache on user_texts alone is
    unsafe because turn_count_bucket and correction_pattern depend on the
    interleaved assistant / tool turns. We canonicalize every turn:
    role + content + tool_name + request_args + response + status.
    """
    digest = hashlib.sha256()
    digest.update(b"l3_tags_v1_full_trajectory\n")
    for turn in turns_from_trajectory(trajectory):
        digest.update(turn.role.encode("utf-8"))
        digest.update(b"\x01")
        digest.update(turn.content.encode("utf-8"))
        digest.update(b"\x01")
    raw_turns = trajectory.get("turns", []) if isinstance(trajectory, Mapping) else []
    for raw in raw_turns:
        if not isinstance(raw, Mapping):
            continue
        digest.update(b"\x02")
        for key in ("role", "tool_name", "status", "error_code"):
            digest.update(key.encode("utf-8"))
            digest.update(b"=")
            digest.update(str(raw.get(key, "")).encode("utf-8"))
            digest.update(b";")
        for key in ("request_args", "response", "error_detail"):
            value = raw.get(key)
            if value is not None:
                digest.update(key.encode("utf-8"))
                digest.update(b"=")
                digest.update(_canonical_json(value).encode("utf-8"))
                digest.update(b";")
    return digest.hexdigest()


def _canonical_json(value: Any) -> str:
    import json as _json

    return _json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _trajectory_cache_key(
    trajectory: Any,
    *,
    topic_sig: dict[str, str],
    emotion_sig: dict[str, str],
) -> str:
    """Cache key for the FINAL trajectory-level l3_tags.

    Reviewer 2026-05-03 B1: covers the FULL trajectory (every turn), not just
    user_texts, so identical user utterances with different assistant context
    don't collide.
    """
    return derive_key(
        text=_trajectory_signature(trajectory),
        model_id=f"{topic_sig['topic_drift_backend']}+{emotion_sig['emotional_arc_backend']}",
        model_file_sha256_prefix=(
            f"{topic_sig['model_file_sha256_prefix']}+"
            f"{emotion_sig['model_file_sha256_prefix']}"
        ),
        backend_version=BACKEND_MODEL_V1,
        alignment_version=(
            f"{topic_sig['alignment_version']}+{emotion_sig['alignment_version']}"
        ),
        threshold_version=(
            f"{topic_sig['threshold_version']}+{emotion_sig['threshold_version']}"
        ),
        extra=[("topic_vocab_version", topic_sig["topic_vocab_version"])],
    )


def _build_l3_tags_meta(
    *,
    topic_sig: dict[str, str],
    emotion_sig: dict[str, str],
) -> dict[str, str]:
    """Per-output metadata block written next to ``l3_tags`` (Reviewer A B4)."""
    return {
        "backend": BACKEND_MODEL_V1,
        "topic_drift_backend": topic_sig["topic_drift_backend"],
        "topic_drift_model_hash_prefix": topic_sig["model_file_sha256_prefix"],
        "topic_vocab_version": topic_sig["topic_vocab_version"],
        "topic_drift_alignment_version": topic_sig["alignment_version"],
        "topic_drift_threshold_version": topic_sig["threshold_version"],
        "emotional_arc_backend": emotion_sig["emotional_arc_backend"],
        "emotional_arc_model_hash_prefix": emotion_sig["model_file_sha256_prefix"],
        "emotional_arc_alignment_version": emotion_sig["alignment_version"],
        "emotional_arc_threshold_version": emotion_sig["threshold_version"],
    }


def _tag_batch_model_v1(
    trajectories: Sequence[Any],
    *,
    cache: TaggerCache | None,
) -> tuple[list[L3Tags], list[dict[str, Any]]]:
    """Cross-trajectory batched model_v1 inference + alignment.

    Flattens ``user_texts`` from all trajectories into a single list, calls
    the topic embedder once and the NLI pipeline once, and reconstructs
    per-trajectory diagnostics + final L3Tags. Reviewer A B3.
    """
    from agentic_gov.l3_tagger.model_v1 import (
        emotion_model_signature,
        encode_texts_batch,
        score_emotion_batch,
        topic_model_signature,
    )

    topic_sig = topic_model_signature()
    emotion_sig = emotion_model_signature()

    # Trajectory-level final-tag cache (Reviewer A B4).
    final_results: list[L3Tags | None] = [None] * len(trajectories)
    final_diagnostics: list[dict[str, Any] | None] = [None] * len(trajectories)
    pending_indices: list[int] = []
    pending_user_texts: list[list[str]] = []

    for i, traj in enumerate(trajectories):
        user_texts = user_turn_texts(traj)
        if cache is not None:
            key = _trajectory_cache_key(
                traj, topic_sig=topic_sig, emotion_sig=emotion_sig
            )
            cached = cache.get("l3_tags_v1", key)
            if cached is not None and "tags" in cached:
                tags_dict = cached["tags"]
                final_results[i] = L3Tags.model_validate(tags_dict)
                final_diagnostics[i] = {
                    "trajectory_cache_hit": True,
                    "topic_signature": topic_sig,
                    "emotion_signature": emotion_sig,
                    "cached_payload": cached,
                }
                continue
        pending_indices.append(i)
        pending_user_texts.append(user_texts)

    # Flatten across pending trajectories.
    flat_texts: list[str] = []
    spans: list[tuple[int, int]] = []
    cursor = 0
    for texts in pending_user_texts:
        spans.append((cursor, cursor + len(texts)))
        flat_texts.extend(texts)
        cursor += len(texts)

    if flat_texts:
        topic_per_text, embeddings = encode_texts_batch(flat_texts, cache=cache)
        emotion_per_text = score_emotion_batch(flat_texts, cache=cache)
    else:
        topic_per_text = []
        embeddings = None
        emotion_per_text = []

    for slot, (i, user_texts, (start, end)) in enumerate(
        zip(pending_indices, pending_user_texts, spans, strict=True)
    ):
        del slot
        traj = trajectories[i]
        topic_slice = topic_per_text[start:end]
        emotion_slice = emotion_per_text[start:end]
        cosines = [t["cosine"] for t in topic_slice]
        emotion_scores = [int(e["score"]) for e in emotion_slice]
        low_confidence = [bool(e.get("low_confidence", False)) for e in emotion_slice]

        opening_cosines: list[float] | None = None
        if embeddings is not None and end > start:
            import numpy as np

            opening_emb = embeddings[start]
            opening_cosines = [float(opening_emb @ embeddings[j]) for j in range(start, end)]
            del np  # nothing else needs it here

        topic_alignment = align_topic_drift(
            user_texts=user_texts,
            cosines=cosines,
            emotion_scores=emotion_scores,
            low_confidence=low_confidence,
            opening_cosines=opening_cosines,
        )
        emotion_alignment = align_emotional_arc(
            emotion_scores, low_confidence=low_confidence
        )

        tags_dict = {
            "turn_count_bucket": tag_turn_count(traj),
            "info_release_pattern": tag_info_release_pattern(traj),
            "topic_drift": topic_alignment["label"],
            "correction_pattern": tag_correction_pattern(traj),
            "emotional_arc": emotion_alignment["label"],
            "utterance_length_profile": tag_utterance_length_profile(traj),
        }
        _validate_enum(tags_dict)
        l3_tags = L3Tags.model_validate(tags_dict)
        final_results[i] = l3_tags
        diag: dict[str, Any] = {
            "trajectory_cache_hit": False,
            "topic_signature": topic_sig,
            "emotion_signature": emotion_sig,
            "topic_per_turn": topic_slice,
            "emotion_per_turn": emotion_slice,
            "opening_cosines": opening_cosines,
            "topic_alignment": topic_alignment,
            "emotion_alignment": emotion_alignment,
            "topic_cache_hits": sum(1 for t in topic_slice if t.get("cached")),
            "emotion_cache_hits": sum(1 for e in emotion_slice if e.get("cached")),
        }
        final_diagnostics[i] = diag

        if cache is not None:
            key = _trajectory_cache_key(
                traj, topic_sig=topic_sig, emotion_sig=emotion_sig
            )
            cache.put(
                "l3_tags_v1",
                key,
                {
                    "tags": tags_dict,
                    "topic_signature": topic_sig,
                    "emotion_signature": emotion_sig,
                    "topic_alignment": topic_alignment,
                    "emotion_alignment": emotion_alignment,
                },
            )

    assert all(r is not None for r in final_results)
    assert all(d is not None for d in final_diagnostics)
    return (
        [r for r in final_results if r is not None],
        [d for d in final_diagnostics if d is not None],
    )


# ---------------------------------------------------------------------------
# Public API.
# ---------------------------------------------------------------------------


def tag_trajectory(
    trajectory: Any,
    *,
    backend: str | None = None,
    cache: TaggerCache | None = None,
) -> L3Tags:
    """Return full six-dimensional L3 tags for a single trajectory.

    Default (no kwargs) uses ``model_v1``. Reviewer A B1 / 2026-05-03.
    """
    chosen = _resolve_backend(backend)
    if chosen == BACKEND_RULES_V1:
        return tag_trajectory_rules_v1(trajectory)
    if cache is None:
        cache = TaggerCache()
    tags, _ = _tag_batch_model_v1([trajectory], cache=cache)
    return tags[0]


def tag_trajectory_with_diagnostics(
    trajectory: Any,
    *,
    backend: str | None = None,
    cache: TaggerCache | None = None,
) -> tuple[L3Tags, dict[str, Any]]:
    """Return tags + diagnostics for a single trajectory."""
    chosen = _resolve_backend(backend)
    if chosen == BACKEND_RULES_V1:
        return tag_trajectory_rules_v1(trajectory), {
            "backend": BACKEND_RULES_V1,
            "topic_signature": {"topic_drift_backend": BACKEND_RULES_V1},
            "emotion_signature": {"emotional_arc_backend": BACKEND_RULES_V1},
        }
    if cache is None:
        cache = TaggerCache()
    tags, diags = _tag_batch_model_v1([trajectory], cache=cache)
    return tags[0], diags[0]


def tag_trajectories(
    trajectories: Sequence[Any],
    *,
    backend: str | None = None,
    cache: TaggerCache | None = None,
) -> list[L3Tags]:
    """Batch entrypoint with TRUE cross-trajectory batching.

    All user turns from all trajectories are flattened into a single tensor
    pass for both the topic embedder and the NLI pipeline. Cache hits at
    either the per-text level or the trajectory level skip the corresponding
    work. Reviewer A B3 / 2026-05-03.
    """
    chosen = _resolve_backend(backend)
    if chosen == BACKEND_RULES_V1:
        return [tag_trajectory_rules_v1(t) for t in trajectories]
    if cache is None:
        cache = TaggerCache()
    tags, _ = _tag_batch_model_v1(trajectories, cache=cache)
    return tags


def tag_trajectories_with_diagnostics(
    trajectories: Sequence[Any],
    *,
    backend: str | None = None,
    cache: TaggerCache | None = None,
) -> tuple[list[L3Tags], list[dict[str, Any]]]:
    chosen = _resolve_backend(backend)
    if chosen == BACKEND_RULES_V1:
        return (
            [tag_trajectory_rules_v1(t) for t in trajectories],
            [
                {
                    "backend": BACKEND_RULES_V1,
                    "topic_signature": {"topic_drift_backend": BACKEND_RULES_V1},
                    "emotion_signature": {"emotional_arc_backend": BACKEND_RULES_V1},
                }
                for _ in trajectories
            ],
        )
    if cache is None:
        cache = TaggerCache()
    return _tag_batch_model_v1(trajectories, cache=cache)


def tag_tasks(
    tasks: Sequence[Mapping[str, Any]],
    *,
    backend: str | None = None,
    cache: TaggerCache | None = None,
) -> list[L3Tags]:
    """Tag task records as if each task's opening were a single user turn."""
    synthesized: list[dict[str, Any]] = []
    for task in tasks:
        opening = task.get("opening_message", "") if isinstance(task, Mapping) else ""
        synthesized.append({"turns": [{"role": "user", "content": opening}]})
    return tag_trajectories(synthesized, backend=backend, cache=cache)


def annotate_trajectory_payload(
    trajectory: dict[str, Any],
    *,
    backend: str | None = None,
    cache: TaggerCache | None = None,
) -> dict[str, Any]:
    """Annotate a trajectory or {task, trajectory} record with l3_tags + meta.

    Reviewer A B4 / 2026-05-03: ``l3_tags_meta`` is now written alongside
    ``l3_tags`` so every consumer can audit which backend / model / threshold
    produced the tags.
    """
    chosen = _resolve_backend(backend)
    if cache is None and chosen == BACKEND_MODEL_V1:
        cache = TaggerCache()

    def _meta_for_chosen() -> dict[str, str]:
        if chosen == BACKEND_RULES_V1:
            return {
                "backend": BACKEND_RULES_V1,
                "topic_drift_backend": BACKEND_RULES_V1,
                "emotional_arc_backend": BACKEND_RULES_V1,
            }
        from agentic_gov.l3_tagger.model_v1 import (
            emotion_model_signature,
            topic_model_signature,
        )

        return _build_l3_tags_meta(
            topic_sig=topic_model_signature(),
            emotion_sig=emotion_model_signature(),
        )

    if isinstance(trajectory.get("trajectory"), Mapping):
        annotated = dict(trajectory)
        trajectory_payload = dict(trajectory["trajectory"])
        tags_dump = tag_trajectory(
            trajectory_payload, backend=chosen, cache=cache
        ).model_dump()
        meta = _meta_for_chosen()
        trajectory_payload["l3_tags"] = tags_dump
        trajectory_payload["l3_tags_meta"] = meta
        annotated["trajectory"] = trajectory_payload

        task_payload = annotated.get("task")
        if isinstance(task_payload, Mapping):
            task_copy = dict(task_payload)
            metadata = dict(task_copy.get("metadata", {}))
            metadata["l3_tags"] = tags_dump
            metadata["l3_tags_meta"] = meta
            task_copy["metadata"] = metadata
            annotated["task"] = task_copy
        return annotated

    annotated = dict(trajectory)
    tags_dump = tag_trajectory(trajectory, backend=chosen, cache=cache).model_dump()
    annotated["l3_tags"] = tags_dump
    annotated["l3_tags_meta"] = _meta_for_chosen()
    return annotated


def validate_l3_tags(trajectory: Any) -> None:
    """Assert a trajectory has all six L3 tags and frozen enum values."""
    tags = _read_value(trajectory, "l3_tags")
    if tags is None:
        raise AssertionError("trajectory.l3_tags is required")
    L3Tags.model_validate(tags)


__all__ = [
    "BACKEND_MODEL_V1",
    "BACKEND_RULES_V1",
    "EMOTIONAL_ARC_BACKEND",
    "TARGET_EMOTIONAL_ARC_AUDIT_BACKEND",
    "TARGET_EMOTIONAL_ARC_BACKEND",
    "TARGET_TOPIC_DRIFT_BACKEND",
    "TOPIC_DRIFT_BACKEND",
    "TaggerCache",
    "TurnView",
    "annotate_trajectory_payload",
    "classifier_backend_versions",
    "tag_correction_pattern",
    "tag_emotional_arc",
    "tag_info_release_pattern",
    "tag_tasks",
    "tag_topic_drift",
    "tag_trajectories",
    "tag_trajectories_with_diagnostics",
    "tag_trajectory",
    "tag_trajectory_with_diagnostics",
    "tag_turn_count",
    "tag_utterance_length_profile",
    "turns_from_trajectory",
    "user_turn_texts",
    "validate_l3_tags",
]
