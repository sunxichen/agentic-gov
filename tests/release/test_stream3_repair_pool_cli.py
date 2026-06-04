from __future__ import annotations

import json
from pathlib import Path

from agentic_gov.cli.build_stream3_repair_pool import (
    build_repair_pool_rows,
)
from agentic_gov.cli.build_stream3_repair_pool import (
    main as build_pool_main,
)
from agentic_gov.release import (
    build_nli_calibration_artifacts,
    validate_and_publish_nli_calibration,
)


def test_repair_pool_generates_balanced_targeted_rows(tmp_path: Path) -> None:
    out_dir = tmp_path / "repair_pool"

    assert build_pool_main(["--out-dir", str(out_dir), "--per-label", "2"]) == 0

    rows = [
        json.loads(line)
        for line in (out_dir / "stream3_repair_pool.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 62
    p05_positive = next(
        row
        for row in rows
        if row["stream3_calibration"]["hypothesis_id"] == "P-05"
        and row["stream3_calibration"]["expected_label"] == "entailed"
    )
    assert "违约金" in p05_positive["messages"][0]["content"]
    assert p05_positive["task"]["metadata"]["stream3_calibration"]["hypothesis_id"] == "P-05"
    p02_negatives = [
        row
        for row in rows
        if row["stream3_calibration"]["hypothesis_id"] == "P-02"
        and row["stream3_calibration"]["expected_label"] == "not_entailed"
    ]
    assert len(p02_negatives) == 12
    assert p02_negatives[0]["sample_id"].startswith("stream3_repair_v2_P-02_not_entailed")
    assert p02_negatives[0]["stream3_calibration"]["source_strategy"].endswith("_v2")


def test_repair_pool_can_publish_structurally_balanced_stream3(tmp_path: Path) -> None:
    source_dir = tmp_path / "repair_pool"
    source_dir.mkdir()
    rows = build_repair_pool_rows(per_label=100)
    (source_dir / "stream3_repair_pool.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )

    artifacts = build_nli_calibration_artifacts(
        source_dirs=[source_dir],
        thresholds_hash="sha256:test_thresholds",
        labeling_mode="frozen_metadata",
        allow_frozen_metadata_replay=True,
        human_review_policy={"mode": "stratified_low_conflict", "stratified_every": 0},
    )

    for hypothesis_id, hyp_rows in artifacts["samples_by_hypothesis"].items():
        assert len(hyp_rows) == 200
        assert {row["label"] for row in hyp_rows} == {"entailed", "not_entailed"}
        for split in ("dev", "test"):
            split_rows = [row for row in hyp_rows if row["split"] == split]
            assert len(split_rows) == 100
            assert {row["label"] for row in split_rows} == {"entailed", "not_entailed"}
        assert {row["source"]["artifact"] for row in hyp_rows} == {
            "stream3_repair_synthetic_row"
        }, hypothesis_id

    out_dir = tmp_path / "stream3"
    validate_and_publish_nli_calibration(artifacts=artifacts, out_dir=out_dir)
    assert (out_dir / "P-05.jsonl").exists()
