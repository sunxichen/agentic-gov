from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from agentic_gov.cli.run_phase2_stage_d_synth import (
    StageDConfigError,
    _load_accepted_from_run,
    _plan_naturalized_completion,
    _plan_pair_completion,
)


def _pair(pair_id: str) -> tuple[SimpleNamespace, SimpleNamespace]:
    return (
        SimpleNamespace(task_id=f"{pair_id}_A", metadata=SimpleNamespace(pair_id=pair_id)),
        SimpleNamespace(task_id=f"{pair_id}_B", metadata=SimpleNamespace(pair_id=pair_id)),
    )


def test_p1_naturalized_completion_repairs_orphans_then_adds_pairs() -> None:
    canonical_pairs = [_pair(f"pair_{idx:03d}") for idx in range(20)]
    accepted = {
        "pair_000": frozenset({"A", "B"}),
        "pair_001": frozenset({"A"}),
        "pair_002": frozenset({"B"}),
        "pair_003": frozenset({"A"}),
        "pair_004": frozenset({"B"}),
        "pair_005": frozenset({"A"}),
    }

    plan = _plan_naturalized_completion(
        canonical_pairs=canonical_pairs,  # type: ignore[arg-type]
        accepted_sides_by_canonical_pair=accepted,
        target_rows_to_add=31,
    )

    assert plan.orphan_missing_sides == {
        "pair_001": frozenset({"B"}),
        "pair_002": frozenset({"A"}),
        "pair_003": frozenset({"B"}),
        "pair_004": frozenset({"A"}),
        "pair_005": frozenset({"B"}),
    }
    assert len(plan.new_pair_ids) == 13
    assert "pair_000" not in plan.new_pair_ids
    assert plan.expected_rows_to_add == 31


def test_p1_naturalized_completion_rejects_odd_unpaired_remainder() -> None:
    canonical_pairs = [_pair(f"pair_{idx:03d}") for idx in range(20)]

    with pytest.raises(StageDConfigError, match="remaining rows"):
        _plan_naturalized_completion(
            canonical_pairs=canonical_pairs,  # type: ignore[arg-type]
            accepted_sides_by_canonical_pair={},
            target_rows_to_add=31,
        )


def test_p6_naturalized_completion_can_add_new_pairs_without_orphans() -> None:
    canonical_pairs = [_pair(f"pair_{idx:03d}") for idx in range(20)]
    accepted = {
        "pair_000": frozenset({"A", "B"}),
        "pair_001": frozenset({"A", "B"}),
    }

    plan = _plan_naturalized_completion(
        canonical_pairs=canonical_pairs,  # type: ignore[arg-type]
        accepted_sides_by_canonical_pair=accepted,
        target_rows_to_add=2,
    )

    assert plan.orphan_missing_sides == {}
    assert plan.new_pair_ids == ("pair_002",)
    assert plan.expected_rows_to_add == 2


def test_stage_c_merge_source_respects_usage_train_candidate(tmp_path: Path) -> None:
    run_dir = tmp_path / "stage_c"
    usage_rows = [
        {
            "task_id": "train_ok",
            "usage_intent": "train_candidate",
            "eligible_for_training": True,
        },
        {
            "task_id": "cal_ok",
            "usage_intent": "calibration",
            "eligible_for_training": True,
        },
    ]
    usage_path = run_dir / "usage_metadata.jsonl"
    usage_path.parent.mkdir(parents=True)
    usage_path.write_text(
        "\n".join(json.dumps(row) for row in usage_rows) + "\n",
        encoding="utf-8",
    )
    verifier_dir = run_dir / "step7_minigate" / "verifier"
    verifier_dir.mkdir(parents=True)
    for task_id in ("train_ok", "cal_ok"):
        (verifier_dir / f"{task_id}.json").write_text(
            json.dumps(
                {
                    "candidate_eligible": True,
                    "task": {"task_id": task_id},
                    "trajectory": {
                        "trajectory_id": task_id,
                        "task_id": task_id,
                        "turns": [
                            {"role": "user", "content": "hello"},
                            {"role": "assistant", "raw_output": "ok"},
                        ],
                    },
                }
            ),
            encoding="utf-8",
        )

    rows = _load_accepted_from_run(run_dir)

    assert [row["task"]["task_id"] for row in rows] == ["train_ok"]
    assert rows[0]["trajectory"]["turns"]


def test_p2_contrast_completion_repairs_orphans_then_adds_pairs() -> None:
    pair_ids = [f"pair_{idx:03d}" for idx in range(132)]
    accepted = {
        "pair_000": frozenset({"A", "B"}),
        "pair_001": frozenset({"A"}),
        "pair_002": frozenset({"B"}),
        "pair_003": frozenset({"A"}),
    }

    plan = _plan_pair_completion(
        pair_ids=pair_ids,
        accepted_sides_by_pair=accepted,
        target_rows_to_add=207,
        label="contrast",
    )

    assert plan.orphan_missing_sides == {
        "pair_001": frozenset({"B"}),
        "pair_002": frozenset({"A"}),
        "pair_003": frozenset({"B"}),
    }
    assert len(plan.new_pair_ids) == 102
    assert plan.expected_rows_to_add == 207
