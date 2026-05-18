"""Stream③ NLI Calibration validate/publish — T-HC-14a/b, 15, 16, 59."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import pytest

from tests.helpers.release_imports import STREAM3_MODULES, require_attr

_HYPOTHESES = (
    "P-01",
    "P-02",
    "P-03",
    "P-04",
    "P-05",
    "P-06",
    "P-07",
    "P-08",
    "P-09",
    "N1-01",
    "N1-02",
    "N1-03",
    "N1-04",
)


def _frozen_artifacts(
    tmp_path: Path,
    hypotheses: tuple[str, ...] | None = None,
    total_per: int = 200,
    thresholds_hash: str = "sha256:deadbeef",
    nli_stage: str = "frozen",
) -> dict[str, Any]:
    if hypotheses is None:
        hypotheses = _HYPOTHESES
    artifacts: dict[str, Any] = {
        "frozen_dir": tmp_path,
        "hypotheses": list(hypotheses),
        "thresholds_hash": thresholds_hash,
        "nli_stage": nli_stage,
        "samples_by_hypothesis": {
            h: [
                {
                    "split": "dev" if i < total_per // 2 else "test",
                    "hypothesis_id": h,
                    "hypothesis_category": h.split("-")[0],
                }
                for i in range(total_per)
            ]
            for h in hypotheses
        },
    }
    return artifacts


def test_stream3_total_2600_and_no_train_split(tmp_path: Path) -> None:
    """T-HC-14a / HC-14, HC-15: total = 13 x 200; only dev/test and P/N1."""
    publish = require_attr("validate_and_publish_nli_calibration", STREAM3_MODULES)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    publish(artifacts=_frozen_artifacts(tmp_path), out_dir=out_dir)
    import json

    total = 0
    for jf in sorted(out_dir.glob("*.jsonl")):
        rows = [json.loads(line) for line in jf.read_text().splitlines() if line.strip()]
        total += len(rows)
        for r in rows:
            assert r["split"] in {"dev", "test"}, f"unexpected split {r['split']}"
            assert r["hypothesis_category"] in {"P", "N1"}, (
                f"hypothesis_category must be P or N1, got {r['hypothesis_category']}"
            )
    assert total == 2600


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
    """T-HC-15 / HC-15: each hypothesis dev=100/test=100; only frozen set exists."""
    publish = require_attr("validate_and_publish_nli_calibration", STREAM3_MODULES)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    publish(artifacts=_frozen_artifacts(tmp_path), out_dir=out_dir)
    import json

    for jf in out_dir.glob("*.jsonl"):
        rows = [json.loads(line) for line in jf.read_text().splitlines() if line.strip()]
        dev = sum(1 for r in rows if r["split"] == "dev")
        test_n = sum(1 for r in rows if r["split"] == "test")
        assert dev == 100 and test_n == 100, f"{jf.name}: dev={dev} test={test_n}"
        # hypothesis_category must be in the frozen enum {P, N1}
        for r in rows:
            assert r.get("hypothesis_category") in {"P", "N1"}, (
                f"unexpected category {r.get('hypothesis_category')}"
            )
    # Ensure removed conversational-quality hypotheses do NOT exist.
    for forbidden in ("P-10.jsonl", "P-11.jsonl", "P-12.jsonl"):
        assert not (out_dir / forbidden).exists()


def test_stream3_directory_layout_and_metadata(tmp_path: Path) -> None:
    """T-HC-16 / HC-16: files exist and thresholds_hash/nli_stage are consistent."""
    publish = require_attr("validate_and_publish_nli_calibration", STREAM3_MODULES)
    frozen = _frozen_artifacts(tmp_path, thresholds_hash="sha256:expected_hash", nli_stage="frozen")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    publish(artifacts=frozen, out_dir=out_dir)
    jsonls = sorted(p.name for p in out_dir.glob("*.jsonl"))
    expected = sorted(
        [f"P-0{i}.jsonl" for i in range(1, 10)] + [f"N1-0{i}.jsonl" for i in range(1, 5)]
    )
    assert jsonls == expected
    assert (out_dir / "hypotheses.yaml").exists()
    assert (out_dir / "version.yaml").exists()

    # thresholds_hash and nli_stage must match the U10 frozen artifact
    import yaml

    vy = yaml.safe_load((out_dir / "version.yaml").read_text())
    assert vy.get("nli_stage") == "frozen", "version.yaml nli_stage must match frozen artifact"
    assert vy.get("thresholds_hash") == "sha256:expected_hash", (
        "version.yaml thresholds_hash must match U10 frozen artifact"
    )
    # hypothesis set must match the frozen artifacts
    hyp_yaml = yaml.safe_load((out_dir / "hypotheses.yaml").read_text())
    hyp_ids = {h["id"] if isinstance(h, dict) else h for h in hyp_yaml}
    assert hyp_ids == set(_HYPOTHESES), "hypothesis set must match frozen artifact"


def test_stream3_consumes_u10_frozen_artifacts_without_recalibrating(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T-HC-59 / HC-14, HC-59: U17 must not call calibration / labeling functions.

    Exhaustively monkeypatches all discoverable calibration/labeling entry
    points across known module paths. Any call is a contract violation.
    """
    publish = require_attr("validate_and_publish_nli_calibration", STREAM3_MODULES)

    _calibration_called: dict[str, Any] = {"flag": False, "calls": []}

    def _trap_call(name: str) -> Any:
        def _inner(*args: Any, **kwargs: Any) -> Any:
            _calibration_called["flag"] = True
            _calibration_called["calls"].append(name)
            raise AssertionError(f"U17 must not invoke {name}")

        return _inner

    # Exhaustive monkeypatch of explicit calibration/labeling entry points
    # across known module paths, including already-bound aliases in the
    # publish modules themselves. Pure validation helpers are intentionally
    # not trapped here.
    calibration_names = (
        "calibrate_thresholds",
        "run_nli_labeling",
        "label_calibration_set",
        "compute_nli_thresholds",
        "reannotate_hypothesis",
        "tune_nli_thresholds",
        "run_threshold_calibration",
        "compute_nli_scores",
        "train_nli_model",
        "fit_nli_thresholds",
    )
    module_paths: tuple[str, ...] = (
        "agentic_gov.verifier.nli",
        "agentic_gov.release.nli_calibration",
        "agentic_gov.release.stream3",
        "agentic_gov.nli.calibration",
        "agentic_gov.nli.threshold",
        "agentic_gov.nli",
        "agentic_gov.verifier",
        "agentic_gov.release",
    )
    for mod_name in STREAM3_MODULES:
        try:
            module_paths = (*module_paths, importlib.import_module(mod_name).__name__)
        except ImportError:
            continue
    for path in module_paths:
        try:
            mod = importlib.import_module(path)
        except ImportError:
            continue
        trapped_object_ids: set[int] = set()
        for name in calibration_names:
            if hasattr(mod, name):
                original = getattr(mod, name)
                trapped_object_ids.add(id(original))
                monkeypatch.setattr(mod, name, _trap_call(name))
        for attr_name, attr_value in vars(mod).items():
            if (
                callable(attr_value)
                and id(attr_value) in trapped_object_ids
                and attr_name not in calibration_names
            ):
                monkeypatch.setattr(mod, attr_name, _trap_call(attr_name))

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    publish(artifacts=_frozen_artifacts(tmp_path), out_dir=out_dir)
    assert not _calibration_called["flag"], (
        f"U17 Stream③ writer called a calibration/labeling function — "
        f"violates HC-59. Called: {_calibration_called['calls']}"
    )

    # Bootstrap artifact input must raise.
    bs = _frozen_artifacts(tmp_path)
    bs["nli_stage"] = "bootstrap"
    out_dir2 = tmp_path / "out2"
    out_dir2.mkdir()
    with pytest.raises(Exception):
        publish(artifacts=bs, out_dir=out_dir2)
