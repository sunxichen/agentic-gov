"""U9 model_v1 backend: SentenceTransformer + zero-shot NLI emotion classifier.

This module owns *only* the model lifecycle and raw inference:

* topic_drift backend  : sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
* emotional_arc backend: MoritzLaurer/mDeBERTa-v3-base-mnli-xnli (zero-shot NLI)

Raw outputs (cosine similarity, entailment probabilities) are NEVER written to
``L3Tags`` directly - the alignment layer (``alignment.py``) maps them to
research labels.

Models are loaded lazily on first batch call to avoid forcing CI / no-GPU
environments to import torch at module import time.

Batch behavior (Reviewer A B3 / 2026-05-03):

* ``encode_texts_batch`` and ``score_emotion_batch`` accept a flat list of
  texts and run a single model invocation (with internal mini-batches),
  not a Python loop. ``tag_trajectories`` flattens all user turns across
  trajectories before calling these functions.
* Mini-batch sizes are env-controlled:
    AGENTIC_GOV_U9_TOPIC_BATCH_SIZE   (default 32)
    AGENTIC_GOV_U9_EMOTION_BATCH_SIZE (default 8)
    AGENTIC_GOV_U9_DEVICE             (cpu|mps, default cpu)
"""
# ruff: noqa: RUF001

from __future__ import annotations

import functools
import hashlib
import logging
import os
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from agentic_gov.l3_tagger.cache import TaggerCache, derive_key, normalize_text
from agentic_gov.l3_tagger.topic_vocab import TOPIC_VOCAB_V1
from agentic_gov.l3_tagger.versions import (
    EMOTIONAL_ARC_ALIGNMENT_VERSION,
    EMOTIONAL_ARC_THRESHOLD_VERSION,
    NLI_MARGIN_FLOOR,
    TARGET_EMOTIONAL_ARC_BACKEND,
    TARGET_TOPIC_DRIFT_BACKEND,
    TOPIC_DRIFT_ALIGNMENT_VERSION,
    TOPIC_DRIFT_THRESHOLD_VERSION,
    TOPIC_VOCAB_VERSION,
)

if TYPE_CHECKING:  # pragma: no cover
    import numpy as np
    from sentence_transformers import SentenceTransformer
    from transformers import Pipeline

logger = logging.getLogger(__name__)

_DEFAULT_MODEL_ROOT = Path(__file__).resolve().parents[3] / "models" / "huggingface"

# Files included in the snapshot hash (Reviewer A W2 / 2026-05-03): weight file
# alone misses tokenizer/config drift. We hash the weights plus a small set of
# files that materially affect inference behavior.
_HASH_FILE_CANDIDATES = (
    "model.safetensors",
    "pytorch_model.bin",
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "sentence_bert_config.json",
    # Reviewer 2026-05-03 W2: SentenceTransformer pipelines pull pooling and
    # module configs at load time; their drift would not invalidate cache
    # under the previous candidate list.
    "modules.json",
    "config_sentence_transformers.json",
    "1_Pooling/config.json",
)


def _local_path(model_id: str) -> Path:
    """Map HF model id to the local snapshot directory used in this repo."""
    return _DEFAULT_MODEL_ROOT / model_id.replace("/", "__")


def _file_hash_prefix(path: Path) -> str:
    """sha256[:16] of weight + tokenizer/config files in deterministic order.

    Reviewer A W2: hashing only model.safetensors is too narrow - tokenizer or
    config swaps would not invalidate the cache. We extend the hash input to
    cover every file in ``_HASH_FILE_CANDIDATES`` that exists, in a fixed order.
    Missing files contribute their name only, so the hash still changes if a
    previously-present file disappears.
    """
    digest = hashlib.sha256()
    for name in _HASH_FILE_CANDIDATES:
        digest.update(name.encode("utf-8"))
        candidate = path / name
        if candidate.exists():
            with candidate.open("rb") as fh:
                while chunk := fh.read(1 << 20):
                    digest.update(chunk)
        else:
            digest.update(b"<missing>")
    return digest.hexdigest()[:16]


def _device() -> str:
    return os.environ.get("AGENTIC_GOV_U9_DEVICE", "cpu")


def _topic_batch_size() -> int:
    return int(os.environ.get("AGENTIC_GOV_U9_TOPIC_BATCH_SIZE", "32"))


def _emotion_batch_size() -> int:
    return int(os.environ.get("AGENTIC_GOV_U9_EMOTION_BATCH_SIZE", "8"))


# ---------------------------------------------------------------------------
# Topic drift backend (sentence embedding + cosine vs frozen topic vector).
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=1)
def _load_topic_model() -> tuple[SentenceTransformer, str]:
    from sentence_transformers import SentenceTransformer

    path = _local_path(TARGET_TOPIC_DRIFT_BACKEND)
    if not path.exists():
        raise FileNotFoundError(
            f"Local topic model snapshot not found at {path}. "
            "Re-download or set AGENTIC_GOV_U9_BACKEND=rules_v1."
        )
    model = SentenceTransformer(str(path), device=_device())
    return model, _file_hash_prefix(path)


@functools.lru_cache(maxsize=1)
def _topic_vector() -> np.ndarray:
    import numpy as np

    model, _ = _load_topic_model()
    embeddings = model.encode(
        list(TOPIC_VOCAB_V1),
        normalize_embeddings=True,
        show_progress_bar=False,
        batch_size=_topic_batch_size(),
    )
    arr = np.asarray(embeddings)
    vec = np.mean(arr, axis=0)
    norm = float(np.linalg.norm(vec))
    if norm == 0:
        raise RuntimeError("topic vector norm is zero")
    return cast("np.ndarray", vec / norm)


def topic_model_signature() -> dict[str, str]:
    path = _local_path(TARGET_TOPIC_DRIFT_BACKEND)
    return {
        "topic_drift_backend": TARGET_TOPIC_DRIFT_BACKEND,
        "model_path": str(path),
        "model_file_sha256_prefix": _file_hash_prefix(path) if path.exists() else "missing",
        "topic_vocab_version": TOPIC_VOCAB_VERSION,
        "alignment_version": TOPIC_DRIFT_ALIGNMENT_VERSION,
        "threshold_version": TOPIC_DRIFT_THRESHOLD_VERSION,
    }


def encode_texts_batch(
    texts: Sequence[str],
    *,
    cache: TaggerCache | None,
) -> tuple[list[dict[str, Any]], np.ndarray | None]:
    """Encode a flat list of texts in one batched call.

    Returns:
        results: per-text dicts with text_sha256, cosine, embedding shape, cached.
        embeddings: full np.ndarray of L2-normalized embeddings (one row per text)
                    or None if all texts were cache hits.

    Cache stores cosine + embedding (as list[float]); embeddings are needed by
    the opening-vs-later drift signal in alignment.
    """
    import numpy as np

    if not texts:
        return [], None

    sig = topic_model_signature()
    namespace = "topic_drift_v1"
    results: list[dict[str, Any] | None] = [None] * len(texts)
    pending: list[tuple[int, str, str]] = []
    cached_embeddings: dict[int, list[float]] = {}

    for idx, text in enumerate(texts):
        key = derive_key(
            text=text,
            model_id=sig["topic_drift_backend"],
            model_file_sha256_prefix=sig["model_file_sha256_prefix"],
            backend_version="model_v1",
            alignment_version=sig["alignment_version"],
            threshold_version=sig["threshold_version"],
            extra=[("topic_vocab_version", sig["topic_vocab_version"])],
        )
        cached = cache.get(namespace, key) if cache is not None else None
        if cached is not None and "cosine" in cached and "embedding" in cached:
            entry = dict(cached)
            entry["cached"] = True
            results[idx] = entry
            cached_embeddings[idx] = list(cached["embedding"])
        else:
            pending.append((idx, text, key))

    fresh_embeddings: np.ndarray | None = None
    if pending:
        model, _ = _load_topic_model()
        pending_texts = [normalize_text(t) for _, t, _ in pending]
        fresh_embeddings = np.asarray(
            model.encode(
                pending_texts,
                normalize_embeddings=True,
                show_progress_bar=False,
                batch_size=_topic_batch_size(),
            )
        )
        topic_vec = _topic_vector()
        cosines = fresh_embeddings @ topic_vec
        for (idx, text, key), cosine, emb in zip(
            pending, cosines, fresh_embeddings, strict=True
        ):
            payload: dict[str, Any] = {
                "text_sha256": hashlib.sha256(
                    normalize_text(text).encode("utf-8")
                ).hexdigest(),
                "cosine": float(cosine),
                "embedding": [float(x) for x in emb],
            }
            if cache is not None:
                cache.put(namespace, key, payload)
            entry = dict(payload)
            entry["cached"] = False
            results[idx] = entry

    # Reconstruct full embeddings array preserving original order, mixing
    # cache hits and fresh computations.
    full = np.zeros((len(texts), len(_topic_vector())), dtype="float32")
    fresh_iter = iter(range(len(pending)))
    for idx in range(len(texts)):
        if idx in cached_embeddings:
            full[idx] = np.asarray(cached_embeddings[idx], dtype="float32")
        else:
            assert fresh_embeddings is not None
            full[idx] = fresh_embeddings[next(fresh_iter)]

    final = [r for r in results if r is not None]
    assert len(final) == len(texts)
    return final, full


# ---------------------------------------------------------------------------
# Emotional arc backend (zero-shot NLI via mDeBERTa).
# ---------------------------------------------------------------------------

EMOTION_HYPOTHESES: dict[str, str] = {
    "calm": "这句话表达的是平静、正常办理业务，没有明显焦虑或愤怒。",
    "anxious": "这句话表达的是担心、着急、焦虑、害怕办不成的情绪。",
    "angry": "这句话表达的是愤怒、不满、抱怨、要投诉或辱骂的情绪。",
}
EMOTION_LABELS: tuple[str, ...] = ("calm", "anxious", "angry")
EMOTION_SCORE_MAP: dict[str, int] = {"calm": 0, "anxious": 1, "angry": 2}


@functools.lru_cache(maxsize=1)
def _load_emotion_pipeline() -> tuple[Pipeline, str]:
    from transformers import pipeline

    path = _local_path(TARGET_EMOTIONAL_ARC_BACKEND)
    if not path.exists():
        raise FileNotFoundError(
            f"Local NLI emotion model snapshot not found at {path}. "
            "Re-download or set AGENTIC_GOV_U9_BACKEND=rules_v1."
        )
    device = -1 if _device() == "cpu" else 0
    pipe = pipeline(
        "zero-shot-classification",
        model=str(path),
        tokenizer=str(path),
        device=device,
    )
    return pipe, _file_hash_prefix(path)


def emotion_model_signature() -> dict[str, str]:
    path = _local_path(TARGET_EMOTIONAL_ARC_BACKEND)
    return {
        "emotional_arc_backend": TARGET_EMOTIONAL_ARC_BACKEND,
        "model_path": str(path),
        "model_file_sha256_prefix": _file_hash_prefix(path) if path.exists() else "missing",
        "alignment_version": EMOTIONAL_ARC_ALIGNMENT_VERSION,
        "threshold_version": EMOTIONAL_ARC_THRESHOLD_VERSION,
    }


def score_emotion_batch(
    texts: Sequence[str],
    *,
    cache: TaggerCache | None,
) -> list[dict[str, Any]]:
    """Score a flat list of texts in one batched pipeline call.

    The HF zero-shot pipeline accepts a list of input texts; passing the full
    pending list lets it use ``batch_size`` for the underlying tokenizer + model
    forward. ``AGENTIC_GOV_U9_EMOTION_BATCH_SIZE`` controls the inner batch size.
    """
    if not texts:
        return []

    sig = emotion_model_signature()
    namespace = "emotional_arc_v1"
    results: list[dict[str, Any] | None] = [None] * len(texts)
    pending: list[tuple[int, str, str]] = []

    for idx, text in enumerate(texts):
        key = derive_key(
            text=text,
            model_id=sig["emotional_arc_backend"],
            model_file_sha256_prefix=sig["model_file_sha256_prefix"],
            backend_version="model_v1",
            alignment_version=sig["alignment_version"],
            threshold_version=sig["threshold_version"],
            extra=[("hypotheses", "calm|anxious|angry")],
        )
        cached = cache.get(namespace, key) if cache is not None else None
        if cached is not None and "probs" in cached:
            entry = dict(cached)
            entry["cached"] = True
            results[idx] = entry
        else:
            pending.append((idx, text, key))

    if pending:
        pipe, _ = _load_emotion_pipeline()
        pending_texts = [normalize_text(t) for _, t, _ in pending]
        candidate_labels = list(EMOTION_HYPOTHESES.values())
        outputs = pipe(
            pending_texts,
            candidate_labels=candidate_labels,
            multi_label=False,
            hypothesis_template="{}",
            batch_size=_emotion_batch_size(),
        )
        if isinstance(outputs, dict):
            outputs = [outputs]
        hyp_to_label = {v: k for k, v in EMOTION_HYPOTHESES.items()}
        for (idx, text, key), output in zip(pending, outputs, strict=True):
            probs: dict[str, float] = {label: 0.0 for label in EMOTION_LABELS}
            for hyp, score in zip(output["labels"], output["scores"], strict=True):
                label = hyp_to_label.get(hyp)
                if label is not None:
                    probs[label] = float(score)
            ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
            top_label, top_prob = ranked[0]
            margin = top_prob - ranked[1][1]
            score_value = EMOTION_SCORE_MAP[top_label]
            payload: dict[str, Any] = {
                "text_sha256": hashlib.sha256(
                    normalize_text(text).encode("utf-8")
                ).hexdigest(),
                "probs": probs,
                "score": score_value,
                "margin": margin,
                "low_confidence": margin < NLI_MARGIN_FLOOR,
            }
            if cache is not None:
                cache.put(namespace, key, payload)
            entry = dict(payload)
            entry["cached"] = False
            results[idx] = entry

    final = [r for r in results if r is not None]
    assert len(final) == len(texts)
    return final
