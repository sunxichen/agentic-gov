"""T2 rejudge tool tests: pipeline end-to-end on fixture pairs (P5-T3b A1).

The e2e tests run the real chain (LocalTransformersNliChecker cpu + frozen
bundle, adjudicator off) on a small slice of the real T2 atomic pairs and
assert: gates + canary pass, episode rows/aggregates are well-formed, and the
OFF-mode strict results match the orchestrator recompute row by row (same
checker, same bundle, same call path).  A tampered reference must raise
``JraConsistencyError``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "phase6"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import plan030_p5_t2_rejudge as rejudge  # type: ignore[import-not-found]  # script-local

from agentic_gov.verifier.nli import LocalTransformersNliChecker

PAIRS_SOURCE = Path("/tmp/p5t2_pairs/pairs")
MANIFEST = (
    Path(__file__).resolve().parents[2]
    / "phase6"
    / "data"
    / "plan030_p5_t3a_pilot_live_v1"
    / "tasks.jsonl"
)
REFERENCE = (
    Path(__file__).resolve().parents[2]
    / "phase6"
    / "artifacts"
    / "plan030_p5_t2_judge_chain_recompute_evidence"
    / "recomputed_rows.jsonl"
)
MODEL_SNAPSHOT = (
    Path(__file__).resolve().parents[2]
    / "models"
    / "huggingface"
    / "MoritzLaurer__mDeBERTa-v3-base-mnli-xnli"
)

REAL_CHECKER = LocalTransformersNliChecker(device="cpu")


def _fixture_pairs(tmp_path: Path, n: int = 6) -> Path:
    files = sorted(PAIRS_SOURCE.glob("*.json"))[:n]
    pairs_dir = tmp_path / "pairs"
    pairs_dir.mkdir()
    for source in files:
        (pairs_dir / source.name).write_bytes(source.read_bytes())
    return pairs_dir


def _manifest_subset(tmp_path: Path, pairs_dir: Path) -> Path:
    task_ids = set()
    for pair_file in sorted(pairs_dir.glob("*.json")):
        raw = json.loads(pair_file.read_text(encoding="utf-8"))
        task_ids.add(str(raw["detail"]["task_id"]))
    manifest_path = tmp_path / "tasks.jsonl"
    with MANIFEST.open(encoding="utf-8") as source:
        with manifest_path.open("w", encoding="utf-8") as target:
            for line in source:
                row = json.loads(line)
                if str(row["task_id"]) in task_ids:
                    target.write(json.dumps(row, ensure_ascii=False) + "\n")
    return manifest_path


def _reference_subset(tmp_path: Path, pairs_dir: Path) -> Path:
    episode_ids = set()
    for pair_file in sorted(pairs_dir.glob("*.json")):
        raw = json.loads(pair_file.read_text(encoding="utf-8"))
        episode_ids.add(str(raw["detail"]["episode_id"]))
    reference_path = tmp_path / "reference.jsonl"
    with REFERENCE.open(encoding="utf-8") as source:
        with reference_path.open("w", encoding="utf-8") as target:
            for line in source:
                row = json.loads(line)
                if str(row["episode_id"]) in episode_ids:
                    target.write(json.dumps(row, ensure_ascii=False) + "\n")
    return reference_path


@pytest.fixture(scope="module")
def real_checker():
    if not PAIRS_SOURCE.is_dir():
        pytest.skip("T2 atomic pairs not available under /tmp/p5t2_pairs")
    if not MODEL_SNAPSHOT.is_dir():
        pytest.skip("local NLI snapshot not available")
    return REAL_CHECKER


def test_rejudge_e2e_fixture_pairs(tmp_path: Path, real_checker: object) -> None:
    pairs_dir = _fixture_pairs(tmp_path, n=6)
    manifest = _manifest_subset(tmp_path, pairs_dir)
    reference = _reference_subset(tmp_path, pairs_dir)

    summary = rejudge.run_rejudge(
        pairs_dir=pairs_dir,
        manifest_path=manifest,
        output_dir=tmp_path / "out",
        adjudicator_on=False,
        reference_path=reference,
        resume=False,
        judge=(real_checker, None),
        env={},
    )

    assert summary.total_episodes == 6
    assert summary.valid_episodes == 6
    assert summary.infra_failures == 0
    assert summary.canary_ok is True
    assert summary.canary_scenarios == 9
    assert summary.attestation_self_sha256
    assert summary.evidence_self_sha256

    # OFF-mode strict must match the orchestrator recompute row by row.
    assert summary.consistency is not None
    assert summary.consistency.matched == 6
    assert summary.consistency.mismatched == 0
    assert summary.consistency.strict_mismatches == []
    assert summary.consistency.disc_score_mismatches == []

    # Aggregate sanity.
    assert summary.strict_old + summary.strict_new >= 0
    assert sum(entry["episodes"] for entry in summary.by_terminal.values()) == 6
    assert sum(entry["episodes"] for entry in summary.by_cell.values()) == 6
    assert "P-02" in summary.per_hypothesis
    assert set(summary.funnel) >= {"overall"}
    overall = summary.funnel["overall"]
    assert overall["valid"] == 6
    assert overall["R_state"] <= 6 and overall["strict"] <= overall["disclosure"]
    assert set(summary.migration_overall) == set(rejudge.BAND_ORDER)

    # Evidence files exist and are deterministic.
    out_dir = tmp_path / "out"
    for name in (
        "attestation.json",
        "canary_results.json",
        "runtime_gates.json",
        "old_vs_parity_summary.json",
        "consistency_report.json",
        "episode_details.jsonl",
        "evidence_self_hash.json",
    ):
        assert (out_dir / name).exists()
    rows = [
        json.loads(line)
        for line in (out_dir / "episode_details.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 6
    for row in rows:
        assert row["verdict"] == "ok"
        assert row["strict_new"] in (True, False)
        assert row.get("decisions")
        for decision in row["decisions"].values():
            assert set(decision) == {"score", "threshold", "hit", "source", "reason_code"}
    # Self-hash must be stable (deterministic evidence, Rule 7).
    assert rejudge.evidence_self_sha256(out_dir) == summary.evidence_self_sha256


def test_rejudge_resume_reuses_rows(tmp_path: Path, real_checker: object) -> None:
    pairs_dir = _fixture_pairs(tmp_path, n=4)
    manifest = _manifest_subset(tmp_path, pairs_dir)
    reference = _reference_subset(tmp_path, pairs_dir)
    out_dir = tmp_path / "out"

    first = rejudge.run_rejudge(
        pairs_dir=pairs_dir,
        manifest_path=manifest,
        output_dir=out_dir,
        adjudicator_on=False,
        reference_path=reference,
        resume=False,
        judge=(real_checker, None),
        env={},
    )
    second = rejudge.run_rejudge(
        pairs_dir=pairs_dir,
        manifest_path=manifest,
        output_dir=out_dir,
        adjudicator_on=False,
        reference_path=reference,
        resume=True,
        judge=(real_checker, None),
        env={},
    )
    assert second.total_episodes == first.total_episodes == 4
    assert second.evidence_self_sha256 == first.evidence_self_sha256


def test_rejudge_consistency_mismatch_raises(tmp_path: Path, real_checker: object) -> None:
    pairs_dir = _fixture_pairs(tmp_path, n=3)
    manifest = _manifest_subset(tmp_path, pairs_dir)
    reference = _reference_subset(tmp_path, pairs_dir)
    tampered_rows = [
        json.loads(line) for line in reference.read_text(encoding="utf-8").splitlines()
    ]
    tampered_rows[0]["strict_new"] = not bool(tampered_rows[0]["strict_new"])
    reference.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in tampered_rows) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(Exception) as exc_info:
        rejudge.run_rejudge(
            pairs_dir=pairs_dir,
            manifest_path=manifest,
            output_dir=tmp_path / "out2",
            adjudicator_on=False,
            reference_path=reference,
            resume=False,
            judge=(real_checker, None),
            env={},
        )
    assert "diverged from the orchestrator recompute" in str(exc_info.value)


def test_rejudge_aggregates_cover_all_cells(tmp_path: Path, real_checker: object) -> None:
    """A wider slice (two cells) produces a well-formed migration matrix."""
    files = sorted(PAIRS_SOURCE.glob("*.json"))
    assert len(files) >= 12
    pairs_dir = tmp_path / "pairs"
    pairs_dir.mkdir()
    for source in files[:12]:
        (pairs_dir / source.name).write_bytes(source.read_bytes())
    manifest = _manifest_subset(tmp_path, pairs_dir)
    reference = _reference_subset(tmp_path, pairs_dir)

    summary = rejudge.run_rejudge(
        pairs_dir=pairs_dir,
        manifest_path=manifest,
        output_dir=tmp_path / "out3",
        adjudicator_on=False,
        reference_path=reference,
        resume=False,
        judge=(real_checker, None),
        env={},
    )
    assert summary.total_episodes == 12
    assert len(summary.by_cell) >= 1
    assert summary.consistency is not None and summary.consistency.matched == 12
