from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
GATE_PATH = PROJECT_ROOT / "phase5/eval/phase5_release_gate.py"
REPORT_JSON = PROJECT_ROOT / "phase5/release_gate/report.json"
G2_PASS_THRESHOLD = 0.90


def _gate_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("phase5_release_gate", GATE_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_phase5_release_gate_g1_g3_offline() -> None:
    """Offline release-gate smoke: same-source assertions + pure reward determinism."""

    gate = _gate_module()
    evaluate_g1 = cast(Any, getattr(gate, "evaluate_g1"))
    evaluate_g3_programmatic = cast(Any, getattr(gate, "evaluate_g3_programmatic"))

    g1 = evaluate_g1("deepseek-v4-flash")
    g3 = evaluate_g3_programmatic()

    assert g1.passed, g1.to_dict()
    assert g3.passed, g3.to_dict()


def test_phase5_release_cached_report_if_available() -> None:
    """CI stays offline: only validate a previously produced cached G2 report."""

    report_path = Path(REPORT_JSON)
    if not report_path.exists():
        pytest.skip("phase5 release report not generated yet")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    g2 = report.get("G2_hybrid_pr")
    if g2 is None:
        pytest.skip("phase5 release report has no G2 live/cache run")

    assert report["G1_same_source"]["passed"] is True
    assert report["G3_programmatic"]["passed"] is True
    assert report["G3_cache_replay"]["passed"] is True
    assert g2["passed"] is True
    for row in g2["per_hypothesis"]:
        assert row["split"] == "test"
        assert row["precision"] >= G2_PASS_THRESHOLD
        assert row["recall"] >= G2_PASS_THRESHOLD
