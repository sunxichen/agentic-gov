"""Stream③ NLI Calibration validate/publish — T-HC-14a/b, 15, 16, 59."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tests.helpers.release_imports import STREAM3_MODULES, require_attr


def _frozen_artifacts(tmp_path: Path, hypotheses: tuple[str, ...] | None = None, total_per: int = 200) -> dict[str, Any]:
    if hypotheses is None:
        hypotheses = (
            "P-01", "P-02", "P-03", "P-04", "P-05", "P-06", "P-07", "P-08",
            "N1-01", "N1-02", "N1-03", "N1-04",
        )
    artifacts: dict[str, Any] = {
        "frozen_dir": tmp_path,
        "hypotheses": list(hypotheses),
        "thresholds_hash": "sha256:deadbeef",
        "nli_stage": "frozen",
        "samples_by_hypothesis": {
            h: [
                {"split": "dev" if i < total_per // 2 else "test", "hypothesis_id": h}
                for i in range(total_per)
            ]
            for h in hypotheses
        },
    }
    return artifacts


def test_stream3_total_2400_and_no_train_split(tmp_path: Path) -> None:
    """T-HC-14a / HC-14, HC-15: total = 12 × 200 = 2400; only dev/test."""
    publish = require_attr("validate_and_publish_nli_calibration", STREAM3_MODULES)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    artifacts = _frozen_artifacts(tmp_path)
    publish(artifacts=artifacts, out_dir=out_dir)
    total = 0
    for jf in sorted(out_dir.glob("*.jsonl")):
        rows = [line for line in jf.read_text().splitlines() if line.strip()]
        total += len(rows)
        for line in rows:
            import json

            r = json.loads(line)
            assert r["split"] in {"dev", "test"}, f"unexpected split {r['split']}"
    assert total == 2400


def test_stream3_blocked_when_nli_stage_not_frozen(tmp_path: Path) -> None:
    """T-HC-14b / HC-14, HC-37: nli_stage='bootstrap' must raise."""
    publish = require_attr("validate_and_publish_nli_calibration", STREAM3_MODULES)
    artifacts = _frozen_artifacts(tmp_path)
    artifacts["nli_stage"] = "bootstrap"
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    with pytest.raises(Exception):
        publish(artifacts=artifacts, out_dir=out_dir)


def test_stream3_hypothesis_enum_and_split_balance(tmp_path: Path) -> None:
    """T-HC-15 / HC-15: each hypothesis dev=100/test=100; P-09..P-12 not present."""
    publish = require_attr("validate_and_publish_nli_calibration", STREAM3_MODULES)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    publish(artifacts=_frozen_artifacts(tmp_path), out_dir=out_dir)
    import json

    for jf in out_dir.glob("*.jsonl"):
        rows = [json.loads(l) for l in jf.read_text().splitlines() if l.strip()]
        dev = sum(1 for r in rows if r["split"] == "dev")
        test_n = sum(1 for r in rows if r["split"] == "test")
        assert dev == 100 and test_n == 100, f"{jf.name}: dev={dev} test={test_n}"
    # Ensure P-09..P-12 hypothesis files do NOT exist.
    for forbidden in ("P-09.jsonl", "P-10.jsonl", "P-11.jsonl", "P-12.jsonl"):
        assert not (out_dir / forbidden).exists()


def test_stream3_directory_layout_and_metadata(tmp_path: Path) -> None:
    """T-HC-16 / HC-16: 12 jsonl + hypotheses.yaml + version.yaml present."""
    publish = require_attr("validate_and_publish_nli_calibration", STREAM3_MODULES)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    publish(artifacts=_frozen_artifacts(tmp_path), out_dir=out_dir)
    jsonls = sorted(p.name for p in out_dir.glob("*.jsonl"))
    expected = sorted([f"P-0{i}.jsonl" for i in range(1, 9)] + [f"N1-0{i}.jsonl" for i in range(1, 5)])
    assert jsonls == expected
    assert (out_dir / "hypotheses.yaml").exists()
    assert (out_dir / "version.yaml").exists()


def test_stream3_consumes_u10_frozen_artifacts_without_recalibrating(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """T-HC-59 / HC-14, HC-59: U17 must not call calibration / labeling functions."""
    publish = require_attr("validate_and_publish_nli_calibration", STREAM3_MODULES)

    def _trap_call(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("U17 must not invoke labeling/calibration paths")

    # Best-effort monkeypatch of common calibration entry points if present.
    import importlib

    for path in (
        "agentic_gov.verifier.nli",
        "agentic_gov.release.nli_calibration",
        "agentic_gov.release.stream3",
    ):
        try:
            mod = importlib.import_module(path)
        except ImportError:
            continue
        for name in ("calibrate_thresholds", "run_nli_labeling", "label_calibration_set"):
            if hasattr(mod, name):
                monkeypatch.setattr(mod, name, _trap_call)

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    publish(artifacts=_frozen_artifacts(tmp_path), out_dir=out_dir)

    # Bootstrap artifact input must raise.
    bs = _frozen_artifacts(tmp_path)
    bs["nli_stage"] = "bootstrap"
    out_dir2 = tmp_path / "out2"
    out_dir2.mkdir()
    with pytest.raises(Exception):
        publish(artifacts=bs, out_dir=out_dir2)
