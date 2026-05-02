from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from agentic_gov.task_factory import entrypoints
from agentic_gov.task_factory.expression import OpeningGenerationError
from agentic_gov.task_factory.opening_batch import (
    MainOpeningBatchSpec,
    OpeningBatchSpec,
    run_opening_batch,
)


def _spec(job_id: str, *, concept_id: str = "DC-01") -> MainOpeningBatchSpec:
    return MainOpeningBatchSpec(
        job_id=job_id,
        label=job_id,
        task_type="withdrawal_for_rent",
        concept_id=concept_id,
        persona={
            "age_group": "middle_30_50",
            "knowledge_level": "medium",
            "patience_turns": 5,
            "style": "colloquial",
            "cooperation_level": "compliant",
            "digital_literacy": "medium",
            "emotional_state": "calm",
            "vulnerability_flag": "none",
            "language_clarity": "clear",
        },
        rng_seed=42,
    )


def test_batch_runner_writes_checkpoint_and_diagnose_pool(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("AGENTIC_GOV_OPENING_MODE", "offline_test")
    real_build_task = entrypoints.build_task

    def fake_build_task(*args: Any, task_id: str | None = None, **kwargs: Any) -> Any:
        if task_id == "dryrun_fail":
            raise OpeningGenerationError(
                "simulated network failure",
                category="network",
                retryable=True,
                mode="offline_test",
                source="llm",
            )
        return real_build_task(*args, task_id=task_id, **kwargs)

    monkeypatch.setattr(
        "agentic_gov.task_factory.opening_batch.build_task",
        fake_build_task,
    )

    specs: list[OpeningBatchSpec] = [_spec("dryrun_ok"), _spec("dryrun_fail")]
    report = run_opening_batch(
        specs=specs,
        output_dir=tmp_path,
    )

    assert report["metrics"]["success_count"] == 1
    assert report["metrics"]["failure_count"] == 1
    assert (tmp_path / "checkpoint.json").exists()
    assert (tmp_path / "diagnose_pool" / "opening_failures.jsonl").exists()
    assert (tmp_path / "diagnose_pool" / "dryrun_fail.json").exists()


def test_batch_runner_skips_successful_checkpoint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("AGENTIC_GOV_OPENING_MODE", "offline_test")
    real_build_task = entrypoints.build_task
    calls = {"n": 0}

    def fake_build_task(*args: Any, task_id: str | None = None, **kwargs: Any) -> Any:
        calls["n"] += 1
        return real_build_task(*args, task_id=task_id, **kwargs)

    monkeypatch.setattr(
        "agentic_gov.task_factory.opening_batch.build_task",
        fake_build_task,
    )

    specs: list[OpeningBatchSpec] = [_spec("dryrun_cached")]
    first = run_opening_batch(specs=specs, output_dir=tmp_path)
    second = run_opening_batch(specs=specs, output_dir=tmp_path)

    assert first["metrics"]["success_count"] == 1
    assert second["metrics"]["checkpoint_skipped_count"] == 1
    assert calls["n"] == 1
