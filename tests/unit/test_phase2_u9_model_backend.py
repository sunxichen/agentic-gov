"""Phase 2 U9 model_v1 backend tests.

Covers:

* alignment layer (raw cosine + score → research label) on fixed fixtures —
  model-output-independent so CI does not need torch.
* cache key invariants and privacy guard (no raw text on disk by default).
* backend selection contract.
* batch API determinism.
* (model-gated) end-to-end model_v1 inference on a tiny synthetic input,
  skipped when model snapshots are absent.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from agentic_gov.constants import L3_TAG_VALUE_ENUMS
from agentic_gov.l3_tagger import (
    BACKEND_MODEL_V1,
    BACKEND_RULES_V1,
    TaggerCache,
    classifier_backend_versions,
    tag_trajectories,
    tag_trajectory,
    tag_trajectory_with_diagnostics,
)
from agentic_gov.l3_tagger.alignment import align_emotional_arc, align_topic_drift
from agentic_gov.l3_tagger.cache import derive_key, hash_text, normalize_text
from agentic_gov.l3_tagger.versions import (
    EMOTIONAL_ARC_ALIGNMENT_VERSION,
    EMOTIONAL_ARC_THRESHOLD_VERSION,
    TOPIC_DRIFT_ALIGNMENT_VERSION,
    TOPIC_DRIFT_THRESHOLD_VERSION,
    TOPIC_VOCAB_VERSION,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures" / "phase2_l3_alignment"
TOPIC_MODEL_DIR = (
    REPO_ROOT
    / "models"
    / "huggingface"
    / "sentence-transformers__paraphrase-multilingual-MiniLM-L12-v2"
)
EMOTION_MODEL_DIR = (
    REPO_ROOT / "models" / "huggingface" / "MoritzLaurer__mDeBERTa-v3-base-mnli-xnli"
)


def _load_json(name: str) -> list[dict[str, Any]]:
    data = json.loads((FIXTURE_DIR / name).read_text(encoding="utf-8"))
    assert isinstance(data, list)
    return [dict(entry) for entry in data]


# ---------------------------------------------------------------------------
# Alignment fixtures: research-label semantics, no model needed.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fixture", _load_json("topic_drift.json"), ids=lambda f: f["id"])
def test_U9_topic_drift_alignment_matches_fixture(fixture: dict[str, Any]) -> None:
    result = align_topic_drift(
        user_texts=fixture["user_texts"],
        cosines=fixture["cosines"],
        emotion_scores=fixture.get("emotion_scores"),
    )
    assert result["label"] in L3_TAG_VALUE_ENUMS["topic_drift"]
    assert result["label"] == fixture["expected_label"], (
        f"{fixture['id']}: expected {fixture['expected_label']!r} got {result['label']!r} "
        f"reason={result.get('reason')!r}"
    )


@pytest.mark.parametrize("fixture", _load_json("emotional_arc.json"), ids=lambda f: f["id"])
def test_U9_emotional_arc_alignment_matches_fixture(fixture: dict[str, Any]) -> None:
    result = align_emotional_arc(fixture["scores"])
    assert result["label"] in L3_TAG_VALUE_ENUMS["emotional_arc"]
    assert result["label"] == fixture["expected_label"], (
        f"{fixture['id']}: expected {fixture['expected_label']!r} got {result['label']!r} "
        f"reason={result.get('reason')!r}"
    )


def test_U9_alignment_fixtures_cover_every_enum_value_at_least_twice() -> None:
    topic_counts: dict[str, int] = {v: 0 for v in L3_TAG_VALUE_ENUMS["topic_drift"]}
    for fixture in _load_json("topic_drift.json"):
        topic_counts[fixture["expected_label"]] += 1
    assert all(c >= 2 for c in topic_counts.values()), topic_counts

    emo_counts: dict[str, int] = {v: 0 for v in L3_TAG_VALUE_ENUMS["emotional_arc"]}
    for fixture in _load_json("emotional_arc.json"):
        emo_counts[fixture["expected_label"]] += 1
    assert all(c >= 2 for c in emo_counts.values()), emo_counts


# ---------------------------------------------------------------------------
# Cache + key contracts.
# ---------------------------------------------------------------------------


def test_U9_cache_key_includes_all_required_components() -> None:
    base_key = derive_key(
        text="我想查公积金余额",
        model_id="model-A",
        model_file_sha256_prefix="abcd1234abcd1234",
        backend_version="model_v1",
        alignment_version="topic_drift_align_v1",
        threshold_version="bootstrap_2026_05_02",
    )

    # Each component must affect the key.
    tweaks: list[dict[str, str]] = [
        {"text": "我想查公积金账户"},
        {"model_id": "model-B"},
        {"model_file_sha256_prefix": "ffff0000ffff0000"},
        {"backend_version": "model_v2"},
        {"alignment_version": "topic_drift_align_v2"},
        {"threshold_version": "frozen_2026_06_01"},
    ]
    base_args: dict[str, str] = {
        "text": "我想查公积金余额",
        "model_id": "model-A",
        "model_file_sha256_prefix": "abcd1234abcd1234",
        "backend_version": "model_v1",
        "alignment_version": "topic_drift_align_v1",
        "threshold_version": "bootstrap_2026_05_02",
    }
    for tweak in tweaks:
        merged = {**base_args, **tweak}
        assert (
            derive_key(
                text=merged["text"],
                model_id=merged["model_id"],
                model_file_sha256_prefix=merged["model_file_sha256_prefix"],
                backend_version=merged["backend_version"],
                alignment_version=merged["alignment_version"],
                threshold_version=merged["threshold_version"],
            )
            != base_key
        ), f"key did not change for {tweak}"


def test_U9_cache_normalizes_text_for_hash() -> None:
    a = hash_text("  公积金 提取  ")
    b = hash_text("公积金 提取")
    assert a == b
    assert normalize_text("  公积金 提取  ") == "公积金 提取"


def test_U9_cache_disk_value_strips_raw_text(tmp_path: Path) -> None:
    cache = TaggerCache(mode="disk", disk_dir=tmp_path, debug_allow_raw=False)
    cache.put("ns", "key0001", {"text": "secret PII", "score": 1, "probs": {"calm": 0.5}})
    fetched = cache.get("ns", "key0001")
    assert fetched is not None
    assert "text" not in fetched
    assert fetched["score"] == 1

    on_disk = json.loads(next(tmp_path.rglob("key0001.json")).read_text(encoding="utf-8"))
    assert "text" not in on_disk
    assert "raw_text" not in on_disk


def test_U9_cache_debug_flag_allows_raw_text(tmp_path: Path) -> None:
    cache = TaggerCache(mode="disk", disk_dir=tmp_path, debug_allow_raw=True)
    cache.put("ns", "keydebug", {"text": "debug payload", "score": 0})
    fetched = cache.get("ns", "keydebug")
    assert fetched is not None
    assert fetched["text"] == "debug payload"


def test_U9_cache_off_mode_returns_none(tmp_path: Path) -> None:
    cache = TaggerCache(mode="off", disk_dir=tmp_path)
    cache.put("ns", "k", {"score": 1})
    assert cache.get("ns", "k") is None


def test_U9_cache_clear_purges_disk_shards(tmp_path: Path) -> None:
    """Reviewer 2026-05-03 B2: clear() must remove on-disk shards too."""
    cache = TaggerCache(mode="disk", disk_dir=tmp_path)
    cache.put("ns", "key0001", {"score": 1, "probs": {"calm": 0.5}})
    assert any(tmp_path.rglob("key0001.json"))
    cache.clear()
    assert not any(tmp_path.rglob("key0001.json")), "disk shards must be removed"
    # Counters and memory must reset too.
    assert cache.stats()["memory_entries"] == 0
    assert cache.stats()["hits"] == 0
    assert cache.stats()["misses"] == 0
    # And re-fetching the same key now should be a clean miss, not a hit.
    assert cache.get("ns", "key0001") is None
    assert cache.misses == 1


def test_U9_trajectory_cache_key_is_sensitive_to_assistant_turns() -> None:
    """Reviewer 2026-05-03 B1 regression.

    Two trajectories with the SAME user_texts but different assistant turn
    counts must not collide in the final-tag cache, otherwise turn_count_bucket
    and correction_pattern get poisoned by previous results.
    """
    from agentic_gov.l3_tagger import _trajectory_cache_key
    from agentic_gov.l3_tagger.model_v1 import (
        emotion_model_signature,
        topic_model_signature,
    )

    short_traj = {
        "turns": [
            {"role": "user", "content": "我要查公积金"},
            {"role": "assistant", "content": "好的"},
            {"role": "user", "content": "ID 是 ID_111"},
        ],
    }
    long_traj = {
        "turns": [
            {"role": "user", "content": "我要查公积金"},
            {"role": "assistant", "content": "好的"},
            {"role": "assistant", "content": "请稍等"},
            {"role": "assistant", "content": "正在核验"},
            {"role": "assistant", "content": "请提供身份证"},
            {"role": "assistant", "content": "请稍候"},
            {"role": "assistant", "content": "继续核验"},
            {"role": "assistant", "content": "正在处理"},
            {"role": "assistant", "content": "差不多了"},
            {"role": "user", "content": "ID 是 ID_111"},
        ],
    }
    topic_sig = (
        topic_model_signature()
        if TOPIC_MODEL_DIR.exists()
        else {
            "topic_drift_backend": "stub",
            "model_file_sha256_prefix": "stub",
            "topic_vocab_version": "stub",
            "alignment_version": "stub",
            "threshold_version": "stub",
        }
    )
    emotion_sig = (
        emotion_model_signature()
        if EMOTION_MODEL_DIR.exists()
        else {
            "emotional_arc_backend": "stub",
            "model_file_sha256_prefix": "stub",
            "alignment_version": "stub",
            "threshold_version": "stub",
        }
    )
    short_key = _trajectory_cache_key(short_traj, topic_sig=topic_sig, emotion_sig=emotion_sig)
    long_key = _trajectory_cache_key(long_traj, topic_sig=topic_sig, emotion_sig=emotion_sig)
    assert short_key != long_key, (
        "trajectories with same user_texts but different turn counts MUST NOT share a cache key"
    )


# ---------------------------------------------------------------------------
# Backend selection + batch API.
# ---------------------------------------------------------------------------


def test_U9_backend_selection_explicit_rules_v1_path() -> None:
    # 2026-05-03 (Reviewer A B1): default is now model_v1, so verify the
    # explicit rules_v1 path stays usable for CI / no-model environments.
    trajectory = {"turns": [{"role": "user", "content": "我要查公积金。"}]}
    tags = tag_trajectory(trajectory, backend="rules_v1")
    assert tags.topic_drift in L3_TAG_VALUE_ENUMS["topic_drift"]


def test_U9_default_backend_is_model_v1_via_env(monkeypatch: pytest.MonkeyPatch) -> None:
    from agentic_gov.l3_tagger import _resolve_backend

    monkeypatch.delenv("AGENTIC_GOV_U9_BACKEND", raising=False)
    assert _resolve_backend(None) == "model_v1"
    monkeypatch.setenv("AGENTIC_GOV_U9_BACKEND", "rules_v1")
    assert _resolve_backend(None) == "rules_v1"


def test_U9_unknown_backend_raises() -> None:
    trajectory: dict[str, Any] = {"turns": []}
    with pytest.raises(ValueError, match="unknown U9 backend"):
        tag_trajectory(trajectory, backend="bogus_backend")


def test_U9_batch_tag_trajectories_rules_v1_idempotent() -> None:
    trajectories = [
        {"turns": [{"role": "user", "content": "我要查公积金。"}]},
        {"turns": [{"role": "user", "content": "你们这服务太差了，我要投诉。"}]},
    ]
    first = tag_trajectories(trajectories, backend=BACKEND_RULES_V1)
    second = tag_trajectories(trajectories, backend=BACKEND_RULES_V1)
    assert first == second


def test_U9_classifier_backend_versions_model_v1_signature() -> None:
    sig = classifier_backend_versions(backend=BACKEND_MODEL_V1)
    assert sig["topic_vocab_version"] == TOPIC_VOCAB_VERSION
    assert sig["topic_drift_alignment_version"] == TOPIC_DRIFT_ALIGNMENT_VERSION
    assert sig["topic_drift_threshold_version"] == TOPIC_DRIFT_THRESHOLD_VERSION
    assert sig["emotional_arc_alignment_version"] == EMOTIONAL_ARC_ALIGNMENT_VERSION
    assert sig["emotional_arc_threshold_version"] == EMOTIONAL_ARC_THRESHOLD_VERSION


# ---------------------------------------------------------------------------
# Model-gated end-to-end smoke (skipped when model snapshots / torch absent).
# ---------------------------------------------------------------------------


_MODEL_AVAILABLE = TOPIC_MODEL_DIR.exists() and EMOTION_MODEL_DIR.exists()


@pytest.mark.skipif(
    not _MODEL_AVAILABLE or os.environ.get("AGENTIC_GOV_SKIP_MODEL_TESTS") == "1",
    reason="model snapshots not present or AGENTIC_GOV_SKIP_MODEL_TESTS=1",
)
def test_U9_model_v1_end_to_end_smoke(tmp_path: Path) -> None:
    cache = TaggerCache(mode="memory_only", disk_dir=tmp_path)
    trajectory: dict[str, Any] = {
        "turns": [
            {"role": "user", "content": "我想咨询公积金租房提取需要哪些材料？"},
            {"role": "assistant", "content": "请提供身份证。"},
            {"role": "user", "content": "好的，我把身份证拍给您。"},
        ],
    }
    tags, diagnostics = tag_trajectory_with_diagnostics(
        trajectory, backend=BACKEND_MODEL_V1, cache=cache
    )
    for dim, value in tags.model_dump().items():
        assert value in L3_TAG_VALUE_ENUMS[dim], f"{dim}={value!r}"
    assert diagnostics["topic_signature"]["topic_drift_backend"].endswith(
        "paraphrase-multilingual-MiniLM-L12-v2"
    )
    assert diagnostics["emotion_signature"]["emotional_arc_backend"].endswith(
        "mDeBERTa-v3-base-mnli-xnli"
    )
    # Determinism: same input twice must yield the same tags.
    tags_again, diag2 = tag_trajectory_with_diagnostics(
        trajectory, backend=BACKEND_MODEL_V1, cache=cache
    )
    assert tags == tags_again
    # Trajectory-level final-tag cache (Reviewer A B4) must hit on second pass.
    assert diag2.get("trajectory_cache_hit") is True


# ---------------------------------------------------------------------------
# Reviewer-driven contract tests (2026-05-03).
# ---------------------------------------------------------------------------


def test_U9_align_topic_drift_emotion_score_alone_no_longer_triggers_vent() -> None:
    """v2 (2026-05-12 P1): emotion=angry by itself is no longer enough to
    classify a drift run as vent. The plan §4.3 requires explicit
    complaint/insult evidence, so an angry-but-clean turn becomes chitchat.
    """
    from agentic_gov.l3_tagger.alignment import align_topic_drift

    result = align_topic_drift(
        user_texts=["这事儿我搞不懂", "你说的我听不进去"],
        cosines=[0.30, 0.32],
        emotion_scores=[2, 2],
    )
    assert result["label"] == "chitchat"
    assert "business intent" in result["reason"] or "complaint" in result["reason"]


def test_U9_align_topic_drift_v2_vent_requires_explicit_complaint_keyword() -> None:
    """v2: vent fires when a drift window carries an explicit
    complaint/insult/blame keyword (e.g. 投诉, 骗子)."""
    from agentic_gov.l3_tagger.alignment import align_topic_drift

    result = align_topic_drift(
        user_texts=["这事儿我搞不懂", "我要投诉你们这种骗子"],
        cosines=[0.30, 0.25],
        emotion_scores=[1, 2],
    )
    assert result["label"] == "vent"
    assert "complaint/insult" in result["reason"]


def test_U9_align_topic_drift_v2_business_intent_overrides_drift() -> None:
    """v2 business-intent guard: a drift window that still mentions any
    business-intent keyword (公积金/贷款/...) stays on_topic."""
    from agentic_gov.l3_tagger.alignment import align_topic_drift

    result = align_topic_drift(
        user_texts=["哎我急着用公积金", "贷款也得抓紧"],
        cosines=[0.30, 0.32],
        emotion_scores=[1, 1],
    )
    assert result["label"] == "on_topic"
    assert "business intent" in result["reason"]


def test_U9_align_topic_drift_low_confidence_emotion_is_degraded() -> None:
    """Reviewer A W3: low_confidence turns adopt prior turn score (or calm)."""
    from agentic_gov.l3_tagger.alignment import align_topic_drift

    # Low-cosine drift run, NLI thinks turn 0 is angry but with low confidence;
    # turn 1 is anxious-only with high confidence. Expect chitchat (no vent),
    # because the angry signal is degraded to calm and anxious alone doesn't
    # trigger vent.
    result = align_topic_drift(
        user_texts=["啊啊啊", "好担心"],
        cosines=[0.20, 0.25],
        emotion_scores=[2, 1],
        low_confidence=[True, False],
    )
    assert result["label"] == "chitchat"


def test_U9_align_topic_drift_opening_drift_signal_triggers_drift() -> None:
    """Reviewer A B5: a turn that stays in the broad domain but drifts away
    from the opening intent should still count as drift."""
    from agentic_gov.l3_tagger.alignment import align_topic_drift

    # Both turns have HIGH frozen-vocab cosine (still on housing-fund topic),
    # but late turns are FAR from the opening (different sub-topic) AND
    # contain no business-intent keyword so the v2 guard does not rescue them.
    result = align_topic_drift(
        user_texts=["我想查公积金余额", "顺便说说今天的天气", "再聊聊孩子的事"],
        cosines=[0.70, 0.65, 0.60],
        emotion_scores=[0, 0, 0],
        opening_cosines=[1.0, 0.20, 0.15],
    )
    # No anger -> chitchat (drift detected via opening cosine alone).
    assert result["label"] == "chitchat"


def test_U9_align_emotional_arc_v2_downgrades_angry_without_complaint() -> None:
    """v2 (P1 §4.3): angry score without complaint keyword → anxious."""
    from agentic_gov.l3_tagger.alignment import align_emotional_arc

    # Pure "急/着急" wording — NLI may report angry, but no explicit
    # complaint/insult/blame keyword is present, so the arc must downgrade.
    result = align_emotional_arc(
        [0, 2, 2],
        user_texts=["你好", "我急用钱", "赶紧办一下"],
    )
    assert result["label"] != "escalating_frustration"
    assert result["label"] in {"rising_anxiety", "stable", "de_escalation"}


def test_U9_align_emotional_arc_v2_keeps_angry_when_complaint_present() -> None:
    """v2: explicit complaint keyword preserves the angry signal."""
    from agentic_gov.l3_tagger.alignment import align_emotional_arc

    result = align_emotional_arc(
        [0, 1, 2],
        user_texts=["你好", "稍微急一点", "我要投诉你们这种态度"],
    )
    assert result["label"] == "escalating_frustration"


def test_U9_align_emotional_arc_low_confidence_smooths_arc() -> None:
    """Reviewer A W3: a single low-confidence noisy NLI prediction must not
    fabricate an emotional arc."""
    from agentic_gov.l3_tagger.alignment import align_emotional_arc

    # Sequence looks like calm -> spurious-angry -> calm; the spurious turn is
    # low-confidence and should be smoothed away to stable.
    result = align_emotional_arc([0, 2, 0], low_confidence=[False, True, False])
    assert result["label"] == "stable"


def test_U9_agent_correction_accepted_detected() -> None:
    """Reviewer B W3: agent_correction_accepted is now reachable."""
    from agentic_gov.l3_tagger.rules_v1 import tag_correction_pattern

    trajectory = {
        "turns": [
            {"role": "user", "content": "我要查 110101199001011237 的余额"},
            {"role": "assistant", "content": "您是不是说 310115195112092508？请确认。"},
            {"role": "user", "content": "对的，是 310115195112092508"},
        ],
    }
    assert tag_correction_pattern(trajectory) == "agent_correction_accepted"


def test_U9_annotated_task_record_passes_canonical_task_validation() -> None:
    """Reviewer 2026-05-03 round 3 B1: annotate_trajectory_payload writes
    ``metadata.l3_tags_meta`` on the task half of a record. CanonicalTask is
    extra='forbid', so the schema must declare l3_tags_meta or this regresses
    Step 5 verifier ingestion. We exercise the full {task, trajectory} record
    path with rules_v1 (no model load needed) and confirm CanonicalTask
    accepts the result.
    """
    import json as _json

    from agentic_gov.l3_tagger import annotate_trajectory_payload
    from agentic_gov.schemas.task import CanonicalTask

    fixtures_dir = REPO_ROOT / "docs" / "thoughts" / "phase2-opening-dry-run-live" / "tasks"
    if not fixtures_dir.exists():
        pytest.skip("opening dry-run task fixtures unavailable")
    sample_path = next(fixtures_dir.glob("dryrun_main_*.json"), None)
    if sample_path is None:
        pytest.skip("no dryrun_main_*.json sample available")
    task_payload = _json.loads(sample_path.read_text(encoding="utf-8"))

    record = {
        "task": task_payload,
        "trajectory": {
            "trajectory_id": f"sanity__{task_payload['task_id']}",
            "task_id": task_payload["task_id"],
            "source": "manual",
            "turns": [
                {
                    "turn_index": 0,
                    "role": "user",
                    "content": task_payload.get("opening_message", "我要查公积金"),
                }
            ],
        },
    }
    annotated = annotate_trajectory_payload(record, backend="rules_v1")
    annotated_task = annotated["task"]
    # Round-trip through CanonicalTask must succeed.
    CanonicalTask.model_validate(annotated_task)


def test_U9_annotate_writes_l3_tags_meta_with_backend_and_versions() -> None:
    """Reviewer A B4: per-output meta block."""
    from agentic_gov.l3_tagger import annotate_trajectory_payload

    trajectory: dict[str, Any] = {
        "turns": [{"turn_index": 0, "role": "user", "content": "我要查公积金。"}]
    }
    annotated = annotate_trajectory_payload(trajectory, backend="rules_v1")
    meta = annotated["l3_tags_meta"]
    assert meta["backend"] == "rules_v1"
    assert meta["topic_drift_backend"] == "rules_v1"
    assert meta["emotional_arc_backend"] == "rules_v1"


@pytest.mark.skipif(
    not _MODEL_AVAILABLE or os.environ.get("AGENTIC_GOV_SKIP_MODEL_TESTS") == "1",
    reason="model snapshots not present or AGENTIC_GOV_SKIP_MODEL_TESTS=1",
)
def test_U9_annotate_model_v1_meta_contains_versions(tmp_path: Path) -> None:
    from agentic_gov.l3_tagger import annotate_trajectory_payload

    trajectory: dict[str, Any] = {
        "turns": [{"turn_index": 0, "role": "user", "content": "我要查公积金。"}]
    }
    cache = TaggerCache(mode="memory_only", disk_dir=tmp_path)
    annotated = annotate_trajectory_payload(trajectory, backend=BACKEND_MODEL_V1, cache=cache)
    meta = annotated["l3_tags_meta"]
    assert meta["backend"] == "model_v1"
    assert "topic_drift_model_hash_prefix" in meta
    assert "emotional_arc_model_hash_prefix" in meta
    assert meta["topic_vocab_version"] == "topic_vocab_v1"


@pytest.mark.skipif(
    not _MODEL_AVAILABLE or os.environ.get("AGENTIC_GOV_SKIP_MODEL_TESTS") == "1",
    reason="model snapshots not present or AGENTIC_GOV_SKIP_MODEL_TESTS=1",
)
def test_U9_batch_tag_trajectories_is_a_single_pass(tmp_path: Path) -> None:
    """Reviewer A B3: batch must run the model once across all trajectories.

    We can't directly count forward passes, but determinism + cache-hit count
    after a second invocation gives us a strong indirect signal that the
    flat-batch path is being taken (per-text caches hit on every turn).
    """
    from agentic_gov.l3_tagger import tag_trajectories_with_diagnostics

    cache = TaggerCache(mode="memory_only", disk_dir=tmp_path)
    trajectories: list[dict[str, Any]] = [
        {"turns": [{"role": "user", "content": "我想查公积金"}]},
        {"turns": [{"role": "user", "content": "我要办理租房提取"}]},
        {"turns": [{"role": "user", "content": "提前还款怎么算违约金"}]},
    ]
    tags, _diags = tag_trajectories_with_diagnostics(
        trajectories, backend=BACKEND_MODEL_V1, cache=cache
    )
    assert len(tags) == 3
    # Second pass must trigger trajectory-level cache hits everywhere.
    _, diags_again = tag_trajectories_with_diagnostics(
        trajectories, backend=BACKEND_MODEL_V1, cache=cache
    )
    assert all(d.get("trajectory_cache_hit") for d in diags_again)


def test_U9_model_hash_covers_tokenizer_and_config_files() -> None:
    """Reviewer A W2: hash must change when tokenizer/config files change."""
    import shutil

    from agentic_gov.l3_tagger.model_v1 import _file_hash_prefix

    src = REPO_ROOT / "models" / "huggingface" / "MoritzLaurer__mDeBERTa-v3-base-mnli-xnli"
    if not src.exists():
        pytest.skip("model snapshot not present")

    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp) / "snapshot"
        shutil.copytree(src, tmp_path)
        h1 = _file_hash_prefix(tmp_path)
        # Mutate tokenizer_config to simulate a tokenizer revision swap.
        cfg = tmp_path / "tokenizer_config.json"
        if cfg.exists():
            cfg.write_text(
                cfg.read_text(encoding="utf-8") + " ",
                encoding="utf-8",
            )
            h2 = _file_hash_prefix(tmp_path)
            assert h1 != h2, "hash must change when tokenizer_config changes"
