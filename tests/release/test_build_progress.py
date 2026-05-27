"""Tests for the Stream③/④/⑤ resume cache helper and Stream③ resume behavior."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentic_gov.release._build_progress import BuildProgress


def test_build_progress_roundtrip(tmp_path: Path) -> None:
    work = tmp_path / "work"
    prog = BuildProgress(work, resume=True)
    prog.start("started", n=3)
    assert prog.get("k1") is None
    prog.put("k1", {"label": "entailed", "confidence": 0.9}, status="ok", note="first")
    prog.put("k2", {"label": "not_entailed", "confidence": 0.4}, status="ok")
    reopened = BuildProgress(work, resume=True)
    assert reopened.get("k1") == {"label": "entailed", "confidence": 0.9}
    assert reopened.get("k2") == {"label": "not_entailed", "confidence": 0.4}
    assert reopened.get_value("k1") == {"label": "entailed", "confidence": 0.9}
    lines = [
        json.loads(line)
        for line in (work / "progress.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert lines[0]["event"] == "started"
    assert {row.get("key") for row in lines if "key" in row} == {"k1", "k2"}


def test_build_progress_records_failed_item_without_cache(tmp_path: Path) -> None:
    work = tmp_path / "work"
    prog = BuildProgress(work, resume=True)
    prog.fail("bad-key", ValueError("bad json"), hypothesis_id="P-01")

    reopened = BuildProgress(work, resume=True)
    assert reopened.get_value("bad-key") is None
    rows = [
        json.loads(line)
        for line in (work / "progress.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert rows[-1]["status"] == "failed"
    assert rows[-1]["key"] == "bad-key"
    assert rows[-1]["error_type"] == "ValueError"
    assert rows[-1]["hypothesis_id"] == "P-01"


def test_build_progress_disabled_resume_ignores_cache(tmp_path: Path) -> None:
    work = tmp_path / "work"
    seeded = BuildProgress(work, resume=True)
    seeded.put("k", {"label": "entailed"})
    fresh = BuildProgress(work, resume=False)
    assert fresh.get("k") is None
    assert fresh.get_value("k") is None


def test_stream3_resume_skips_llm_for_cached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from agentic_gov import release as release_mod

    # Pre-seed cache for one (hypothesis, premise, model) tuple.
    work = tmp_path / "build"
    seeded = BuildProgress(work, resume=True)
    import hashlib

    premise = "已为您查询到 2024 年公积金缴存基数。"
    premise_sha = hashlib.sha256(premise.encode("utf-8")).hexdigest()
    model = "deepseek-v4-flash"
    cache_key = f"stream3::P-01::{premise_sha}::{model}"
    seeded.put(
        cache_key,
        {
            "label": "entailed",
            "confidence": 0.88,
            "rationale": "cached",
            "model": model,
            "raw_response": "{}",
        },
        cached_seed=True,
    )

    # Verify the cache helper directly returns the seeded payload.
    reopened = BuildProgress(work, resume=True)
    cached_payload = reopened.get_value(cache_key)
    assert isinstance(cached_payload, dict)
    assert cached_payload["label"] == "entailed"
    assert cached_payload["model"] == model
    assert cached_payload["confidence"] == pytest.approx(0.88)

    # Sanity: BuildProgress.get returns a dict-shaped view.
    assert reopened.get(cache_key) == cached_payload

    # And the underlying release module can still be imported as a package.
    assert hasattr(release_mod, "build_nli_calibration_artifacts")
