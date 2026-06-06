"""Phase 4 simulator SFT release-gate decision logic."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class GateDecision:
    passed: bool
    fail_reasons: list[str]
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "fail_reasons": self.fail_reasons,
            "warnings": self.warnings,
        }


THRESHOLDS = {
    "instruction_following_rate": (0.95, ">="),
    "rpcr_leak_free_rate": (0.90, ">="),
    "persona_consistency_rate": (0.90, ">="),
    "premature_termination_rate": (0.05, "<="),
    "topic_drift_rate": (0.05, "<="),
}


def evaluate_phase4_exit_gate(eval_report: dict[str, Any]) -> GateDecision:
    """Evaluate the Phase 4 hard gate plus non-blocking observability warnings."""

    metrics = eval_report.get("metrics", eval_report)
    fail_reasons: list[str] = []
    warnings: list[str] = []

    for key, (threshold, direction) in THRESHOLDS.items():
        default = 1.0 if direction == "<=" else 0.0
        value = float(metrics.get(key, default))
        if direction == ">=" and value < threshold:
            fail_reasons.append(f"{key} {value:.3f} < {threshold:.3f}")
        if direction == "<=" and value > threshold:
            fail_reasons.append(f"{key} {value:.3f} > {threshold:.3f}")

    breakdown = eval_report.get("breakdown", {})
    if isinstance(breakdown, dict):
        for phase, value in _items(breakdown.get("rpcr_by_phase")):
            rate = _as_float(value)
            if rate < 0.85:
                warnings.append(f"rpcr phase {phase} leak_free {rate:.3f} < 0.850")

        for subgroup, value in _items(breakdown.get("persona_by_subgroup")):
            rate = _as_float(value)
            if rate < 0.85:
                warnings.append(f"persona subgroup {subgroup} consistency {rate:.3f} < 0.850")

        for task_type, value in _items(breakdown.get("instruction_by_task_type")):
            rate = _as_float(value)
            if rate < 0.90:
                warnings.append(
                    f"task_type {task_type} instruction_following {rate:.3f} < 0.900"
                )

    return GateDecision(passed=not fail_reasons, fail_reasons=fail_reasons, warnings=warnings)


def _items(raw: Any) -> list[tuple[str, Any]]:
    if not isinstance(raw, dict):
        return []
    return [(str(key), value) for key, value in raw.items()]


def _as_float(raw: Any) -> float:
    if isinstance(raw, dict):
        for key in (
            "rate",
            "leak_free_rate",
            "persona_consistency_rate",
            "instruction_following_rate",
        ):
            if key in raw:
                return float(raw[key])
    return float(raw)


def _read_json(path: str) -> dict[str, Any]:
    loaded = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"report must be a JSON object: {path}")
    return loaded


def _cli() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Phase 4 simulator SFT exit gate.")
    parser.add_argument("--eval-report", required=True)
    parser.add_argument("--out", default="phase4_exit_gate_report.json")
    args = parser.parse_args()

    report = _read_json(args.eval_report)
    decision = evaluate_phase4_exit_gate(report)
    out = {**decision.to_dict(), "metrics": report.get("metrics", report)}
    Path(args.out).write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(decision.to_dict(), ensure_ascii=False))
    return 0 if decision.passed else 2


if __name__ == "__main__":
    raise SystemExit(_cli())
